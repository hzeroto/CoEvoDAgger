"""Tier 0 Frozen Core — Task-Agnostic 20Hz PandaOmron OSC Control, RGB-D Calibration, and Stage Runner."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import select
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ._locking import file_lock
from .linter import validate_non_privileged_python
from .program_worker import MAX_MESSAGE

API_VERSION = "autodagger-feedback-v1"
PANDA_SCOPE = {"task": "*", "robot": "PandaOmron", "control": "panda-eef-osc-v1"}
CONTROL_VERSION = "panda-osc-v3"
IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


def jsonable(value: Any) -> Any:
    """Convert NumPy scalars/arrays and nested structures into strict JSON-serializable objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float {value!r} cannot be serialized")
        return f
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    raise TypeError(f"Unsupported value type {type(value).__name__} in JSON payload")


def _canonical_sha(value: Any) -> str:
    raw = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _check_int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _check_vec(value: Any, name: str, size: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (size,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite {size}D vector")
    return arr


def quat_matrix(quaternion_xyzw: Any) -> np.ndarray:
    q = _check_vec(quaternion_xyzw, "quaternion_xyzw", 4)
    norm = float(np.linalg.norm(q))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("quaternion_xyzw must have unit norm")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_quat(matrix: Any) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    k = np.array(
        [
            [m[0, 0] - m[1, 1] - m[2, 2], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[2, 1] - m[1, 2]],
            [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], m[1, 2] + m[2, 1], m[0, 2] - m[2, 0]],
            [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], m[1, 0] - m[0, 1]],
            [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)],
        ],
        dtype=np.float64,
    )
    _, eigenvectors = np.linalg.eigh(k)
    q = eigenvectors[:, -1]
    return q if q[3] >= 0 else -q


def rotvec(matrix: Any) -> np.ndarray:
    q = matrix_quat(matrix)
    norm = float(np.linalg.norm(q[:3]))
    return 2.0 * q[:3] if norm < 1e-10 else q[:3] * (2.0 * np.arctan2(norm, q[3]) / norm)


def _base_motion_disabled() -> bool:
    return os.environ.get("AUTORESCUE_DISABLE_BASE_MOTION", "").strip().lower() in ("1", "true", "yes")


def _arm_max_slew() -> float:
    raw = os.environ.get("AUTORESCUE_ARM_MAX_SLEW", "0.06").strip()
    try:
        val = float(raw)
    except ValueError:
        return 0.06
    return val if math.isfinite(val) and val >= 0.0 else 0.06


def _session_prev_arm_cmd(session: Any, start: int, end: int) -> np.ndarray:
    trace = getattr(session, "trace", None)
    if isinstance(trace, dict):
        acts = trace.get("actions")
        if acts:
            last = np.asarray(acts[-1], dtype=np.float64)
            if last.ndim == 1 and last.shape[0] >= end:
                return last[start:end].copy()
    return np.zeros(end - start, dtype=np.float64)


def smooth_arm_actions(
    session: Any,
    actions: Any,
    *,
    arm_start: int = 0,
    arm_end: int = 6,
    explicit_env_only: bool = False,
) -> list[np.ndarray]:
    """Apply rewind-safe 20Hz arm slew-rate cap (and optional base-lock) to a sequence of 12D actions."""
    if explicit_env_only and "AUTORESCUE_ARM_MAX_SLEW" not in os.environ and not _base_motion_disabled():
        return [np.asarray(a, dtype=np.float64).copy() for a in actions]
    max_slew = _arm_max_slew()
    disable_base = _base_motion_disabled()
    prev_arm = _session_prev_arm_cmd(session, arm_start, arm_end)
    out: list[np.ndarray] = []
    for raw_act in actions:
        act = np.asarray(raw_act, dtype=np.float64).copy()
        if act.ndim == 1 and act.shape[0] >= arm_end and max_slew > 0.0:
            arm_cmd = act[arm_start:arm_end]
            delta = arm_cmd - prev_arm
            d_norm = float(np.linalg.norm(delta))
            if d_norm > max_slew:
                arm_cmd = prev_arm + delta * (max_slew / d_norm)
            act[arm_start:arm_end] = np.clip(arm_cmd, -1.0, 1.0)
            prev_arm = act[arm_start:arm_end].copy()
        if disable_base and act.ndim == 1 and act.shape[0] >= 12:
            act[7:11] = 0.0
            act[11] = -1.0
        out.append(act)
    return out


def limit_norm(value: np.ndarray, maximum: float) -> np.ndarray:
    return value * min(1.0, maximum / max(float(np.linalg.norm(value)), 1e-15))


class PandaArmControl:
    """Task-agnostic 20Hz PandaOmron delta/base `OSC_POSE` controller across all RoboCasa tasks."""

    def __init__(self, backend: Any) -> None:
        if backend.spec.get("kind") != "robosuite" or backend.env is None:
            raise ValueError("PandaArmControl requires a live RoboSuite backend")
        self.env = backend.env
        if len(self.env.robots) != 1:
            raise ValueError("Expected single-robot RoboSuite environment")
        self.robot = self.env.robots[0]
        self.cc = self.robot.composite_controller
        if (
            type(self.robot.robot_model).__name__ != "PandaOmron"
            or type(self.cc).__name__ != "HybridMobileBase"
            or self.env.control_freq != 20
        ):
            raise ValueError("Expected PandaOmron/HybridMobileBase at 20 Hz")
        self.arm = self.cc.part_controllers["right"]
        expected = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=np.float64)
        if (
            self.arm.name != "OSC_POSE"
            or self.arm.input_type != "delta"
            or self.arm.input_ref_frame != "base"
            or self.arm.impedance_mode != "fixed"
        ):
            raise ValueError("Expected fixed-impedance delta/base OSC_POSE arm controller")
        self.slices = self.cc._action_split_indexes
        self.scale = expected

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        site = self.robot.eef_site_id["right"]
        position = np.array(self.env.sim.data.site_xpos[site], dtype=np.float64, copy=True)
        orientation = np.array(self.env.sim.data.site_xmat[site], dtype=np.float64, copy=True).reshape(3, 3)
        return position, orientation

    def description(self) -> dict[str, Any]:
        position, orientation = self.pose()
        joints = self.arm.joint_index
        measured = self.env.sim.data.qpos[self.arm.qpos_index]
        limits = self.env.sim.model.jnt_range[joints]
        margins = np.minimum(measured - limits[:, 0], limits[:, 1] - measured)
        return {
            "version": CONTROL_VERSION,
            "task": type(self.env).__name__,
            "robot": "PandaOmron",
            "control_hz": 20,
            "frame": "world",
            "position_units": "metres",
            "orientation": "quaternion_xyzw",
            "eef_position": position,
            "eef_quaternion_xyzw": matrix_quat(orientation),
            "eef_reference_site": self.arm.ref_name,
            "arm_joints": [
                {
                    "name": name,
                    "position_rad": float(q),
                    "lower_rad": float(bounds[0]),
                    "upper_rad": float(bounds[1]),
                    "margin_rad": float(margin),
                    "near_limit": bool(margin < 0.02),
                }
                for name, q, bounds, margin in zip(
                    self.arm.joint_names, measured, limits, margins, strict=True
                )
            ],
            "joint_limit_warning_margin_rad": 0.02,
            "native_slices": dict(self.slices),
            "native_delta_scale": self.scale,
        }

    def command(
        self,
        reference_position: np.ndarray,
        reference_orientation: np.ndarray,
        gripper: float,
        *,
        base_vel: np.ndarray | None = None,
        torso_cmd: float = 0.0,
    ) -> np.ndarray:
        position, current = self.pose()
        _, base_rotation = self.cc.get_controller_base_pose("right")
        translation = base_rotation.T @ limit_norm(reference_position - position, float(self.scale[0]))
        rotation = base_rotation.T @ limit_norm(
            rotvec(reference_orientation @ current.T), float(self.scale[3])
        )
        action = np.zeros(12, dtype=np.float64)
        start, end = self.slices["right"]
        action[start:end] = np.clip(np.concatenate((translation, rotation)) / self.scale, -1.0, 1.0)
        g_start, g_end = self.slices["right_gripper"]
        action[g_start:g_end] = float(gripper)
        use_base_or_torso = base_vel is not None or abs(float(torso_cmd)) > 1e-6
        if use_base_or_torso:
            bv = _check_vec(base_vel if base_vel is not None else [0.0, 0.0, 0.0], "base_vel", 3)
            b_start, b_end = self.slices["base"]
            action[b_start:b_end] = np.clip(bv, -1.0, 1.0)
            t_start, t_end = self.slices["torso"]
            action[t_start:t_end] = np.clip(float(torso_cmd), -1.0, 1.0)
            action[-1] = 1.0
        else:
            action[-1] = -1.0  # achieved-pose mode, base stationary
        return action


def execute_eef_chunk(
    session: Any,
    *,
    expected_control_step: int,
    position: Any,
    quaternion_xyzw: Any,
    gripper: str,
    steps: int,
    reason: str,
    base_vel: Any = None,
    torso_cmd: float = 0.0,
) -> dict[str, Any]:
    """Execute 1..5 bounded 20Hz native OSC (+ optional mobile-base/torso) steps without any privileged state."""
    _check_int(expected_control_step, "expected_control_step", 0, 2**62)
    _check_int(steps, "steps", 1, 5)
    if expected_control_step != session.total_steps:
        raise ValueError(
            f"Stale correction: expected_control_step={expected_control_step} != live {session.total_steps}"
        )
    if gripper not in ("open", "close", "keep"):
        raise ValueError("gripper must be 'open', 'close', or 'keep'")
    if not isinstance(reason, str) or not (1 <= len(reason.strip()) <= 200):
        raise ValueError("reason must be a 1..200 char string")
    if session.total_steps + steps > session.max_steps:
        raise ValueError("Episode control-step budget exceeded")

    bv_checked = _check_vec(base_vel, "base_vel", 3) if base_vel is not None else None
    if _base_motion_disabled() and bv_checked is not None and float(np.linalg.norm(bv_checked)) > 1e-6:
        raise ValueError(
            "Base motion is disabled (in-place on-manifold mode); keep the mobile base stationary and solve with arm reach only."
        )
    t_cmd = float(torso_cmd)
    if not math.isfinite(t_cmd) or abs(t_cmd) > 1.0:
        raise ValueError("torso_cmd must be a finite float in [-1.0, 1.0]")

    control = PandaArmControl(session.backend)
    cur_pos, cur_ori = control.pose()
    target_pos = _check_vec(position, "position", 3)
    target_ori = quat_matrix(quaternion_xyzw)

    pos_delta = float(np.linalg.norm(target_pos - cur_pos))
    ang_delta = float(np.linalg.norm(rotvec(target_ori @ cur_ori.T)))
    if pos_delta > 0.15:
        raise ValueError(f"Single-chunk position step ({pos_delta:.3f}m) exceeds 0.15m safety bound")
    if ang_delta > 1.05:
        raise ValueError(f"Single-chunk orientation step ({ang_delta:.3f}rad) exceeds 1.05rad safety bound")

    grip_cmd = {"open": -1.0, "close": 1.0}.get(gripper, float(session._last_grip_cmd))
    max_slew = _arm_max_slew()
    arm_start, arm_end = control.slices["right"] if hasattr(control, "slices") else (0, 6)
    prev_arm = _session_prev_arm_cmd(session, arm_start, arm_end)
    executed = 0
    feedback: list[dict[str, Any]] = []
    for _ in range(steps):
        action = control.command(
            target_pos,
            target_ori,
            grip_cmd,
            base_vel=bv_checked,
            torso_cmd=t_cmd,
        )
        if max_slew > 0.0:
            arm_cmd = np.asarray(action[arm_start:arm_end], dtype=np.float64)
            delta = arm_cmd - prev_arm
            d_norm = float(np.linalg.norm(delta))
            if d_norm > max_slew:
                arm_cmd = prev_arm + delta * (max_slew / d_norm)
            action[arm_start:arm_end] = np.clip(arm_cmd, -1.0, 1.0)
            prev_arm = action[arm_start:arm_end].copy()
        step_res = session.step_actions("df_branch", [action])
        executed += int(step_res["executed"])
        meas_pos, meas_ori = control.pose()
        feedback.append(
            {
                "control_step": session.total_steps,
                "eef_position": meas_pos,
                "eef_quaternion_xyzw": matrix_quat(meas_ori),
                "position_error_m": float(np.linalg.norm(target_pos - meas_pos)),
                "angular_error_rad": float(np.linalg.norm(rotvec(target_ori @ meas_ori.T))),
            }
        )
        if step_res["halted"]:
            break

    desc = control.description()
    final_fb = feedback[-1] if feedback else {
        "eef_position": cur_pos,
        "eef_quaternion_xyzw": matrix_quat(cur_ori),
        "position_error_m": pos_delta,
        "angular_error_rad": ang_delta,
    }
    return {
        "executed": executed,
        "halted": bool(session._branch.halted),
        "success": bool(session.terminal_reason == "success"),
        "control_step": session.total_steps,
        "eef_position": final_fb["eef_position"],
        "eef_quaternion_xyzw": final_fb["eef_quaternion_xyzw"],
        "arm_joints": desc["arm_joints"],
        "position_error_m": final_fb["position_error_m"],
        "angular_error_rad": final_fb["angular_error_rad"],
        "feedback": feedback,
    }


def rgbd_observe(backend: Any, camera: str, pixels: list[list[int]]) -> dict[str, Any]:
    """Live calibrated RGB-D observation at archived camera resolution (strictly non-privileged)."""
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
        get_real_depth_map,
    )

    observation = backend.observe()
    if camera not in observation.rgb:
        raise ValueError(f"Unknown camera {camera!r}; available: {list(observation.rgb)}")
    height, width = observation.rgb[camera].shape[:2]
    if not isinstance(pixels, list) or not (0 <= len(pixels) <= 32):
        raise ValueError("pixels must be a list of 0..32 [u, v] integer pairs")
    selected: list[tuple[int, int]] = []
    for px in pixels:
        if not isinstance(px, (list, tuple)) or len(px) != 2:
            raise ValueError("Each pixel must be [u, v] in top-left image coordinates")
        u = _check_int(px[0], "u", 0, width - 1)
        v = _check_int(px[1], "v", 0, height - 1)
        selected.append((u, v))

    rgb, depth = backend.env.sim.render(camera_name=camera, width=width, height=height, depth=True)
    rgb, depth = np.flipud(rgb).copy(), np.flipud(depth).copy()
    depth_m = get_real_depth_map(backend.env.sim, depth)
    intrinsic = get_camera_intrinsic_matrix(backend.env.sim, camera, height, width)
    camera_to_world = get_camera_extrinsic_matrix(backend.env.sim, camera)

    points: list[dict[str, Any]] = []
    for u, v in selected:
        valid = bool(np.isfinite(depth_m[v, u]) and depth_m[v, u] > 0 and depth[v, u] < 1.0 - 1e-7)
        pos_world = None
        if valid:
            cam_pt = np.linalg.solve(intrinsic, [u, v, 1.0]) * float(depth_m[v, u])
            pos_world = (camera_to_world @ np.r_[cam_pt, 1.0])[:3]
        points.append(
            {
                "pixel_uv": [u, v],
                "valid": valid,
                "world_position_m": pos_world,
                "depth_m": float(depth_m[v, u]) if valid else None,
            }
        )

    return {
        "rgb": rgb,
        "depth_m": depth_m,
        "intrinsic": intrinsic,
        "camera_to_world": camera_to_world,
        "points": points,
        "camera": camera,
        "image_origin": "top_left",
        "resolution_hw": [height, width],
        "access": "simulated_rgbd_and_calibration; no object ground-truth",
    }


class ProgramStore:
    """Immutable SHA-256 content-addressed store of validated stage programs."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _validate_name(self, name: str) -> None:
        if not isinstance(name, str) or IDENT_RE.match(name) is None:
            raise ValueError(f"Invalid program identifier {name!r}")

    def define(
        self,
        name: str,
        source: str,
        scope: dict[str, str],
        supersedes: str | None = None,
    ) -> dict[str, Any]:
        self._validate_name(name)
        validate_non_privileged_python(source)
        content = {
            "schema_version": 1,
            "api_version": API_VERSION,
            "name": name,
            "source": source,
            "scope": dict(scope),
            "supersedes": supersedes,
        }
        version = _canonical_sha(content)
        record = {"version": version, **content}
        lock_path = self.root / "write.lock"
        with file_lock(lock_path, exclusive=True):
            path = self.root / f"{version}.json"
            if not path.exists():
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                os.replace(tmp, path)
        return record

    def read(self, version: str) -> dict[str, Any]:
        if not isinstance(version, str) or len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
            raise ValueError(f"Expected 64-char hex SHA-256 version, got {version!r}")
        path = self.root / f"{version}.json"
        if not path.is_file():
            raise KeyError(f"Program version {version!r} not found")
        record = json.loads(path.read_text(encoding="utf-8"))
        content = {k: v for k, v in record.items() if k != "version"}
        if record.get("version") != version or _canonical_sha(content) != version:
            raise ValueError("Program content changed after registration")
        validate_non_privileged_python(record["source"])
        return record


def run_stage_program(
    service: Any,
    *,
    version: str,
    expected_control_step: int,
    max_calls: int = 160,
    max_steps: int = 220,
    timeout_seconds: float = 480.0,
    prelude: str | None = None,
    tools_map: dict[str, str] | None = None,
    worker_path: Path | None = None,
) -> dict[str, Any]:
    """Execute a validated stage program inside the isolated `program_worker.py` subprocess."""
    if os.name != "posix":
        raise RuntimeError("Isolated stage-program runner requires POSIX")
    pstore = getattr(service, "_program_store", None) or service.program_store
    program = pstore.read(version)
    if expected_control_step != service.session.total_steps:
        raise ValueError("Stale stage program execution boundary")
    if service.session.program_context is not None:
        raise ValueError("Nested stage programs are forbidden")

    start_step = service.session.total_steps
    run_id = uuid.uuid4().hex
    run_dir = service.root / "program_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    record_path = run_dir / "run.json"

    tools_map = tools_map if tools_map is not None else {
        "observe": "branch_observation",
        "robot_capabilities": "robot_capabilities",
        "observe_geometry": "observe_geometry",
        "correct_eef": "correct_eef",
    }
    worker_py = worker_path or Path(__file__).with_name("program_worker.py")
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    deadline = time.monotonic() + float(timeout_seconds)

    record: dict[str, Any] = {
        "run_id": run_id,
        "program_version": version,
        "program_name": program["name"],
        "start_control_step": start_step,
        "status": "running",
        "program_ok": False,
        "calls": [],
        "result": None,
    }

    def handle_rpc(tool_name: str, arguments: dict[str, Any], idx: int) -> dict[str, Any]:
        if tool_name not in tools_map or not isinstance(arguments, dict) or "branch_id" in arguments:
            raise ValueError(f"Tool {tool_name!r} is not permitted inside stage programs")
        cost = int(arguments.get("steps", 0)) if tool_name == "correct_eef" else 0
        if service.session.total_steps - start_step + cost > max_steps:
            raise ValueError(f"Stage program step budget ({max_steps}) exceeded")
        service.session.program_context = {"run_id": run_id, "version": version, "call_index": idx}
        try:
            res = service.dispatch(tools_map[tool_name], dict(arguments))
        finally:
            service.session.program_context = None
        if isinstance(res.get("data"), dict):
            res["data"] = {
                k: v for k, v in res["data"].items() if k not in ("content", "environment_success")
            }
        return res

    process: subprocess.Popen[bytes] | None = None
    try:
        with (run_dir / "stderr.txt").open("wb") as err_stream:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", str(worker_py)],
                cwd=run_dir,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_stream,
            )
            assert process.stdin is not None and process.stdout is not None
            eff_prelude = prelude
            if eff_prelude is None and "def move_eef(" not in str(program.get("source", "")):
                from ..nodes.rescue_node import COMPRESSED_BASE_PRIMITIVES_PY, VERIFY_HELPER_PY

                eff_prelude = VERIFY_HELPER_PY.strip() + "\n" + COMPRESSED_BASE_PRIMITIVES_PY
            init_msg = json.dumps(
                {
                    "prelude": eff_prelude or "",
                    "source": program["source"],
                    "tools": list(tools_map),
                    "max_events": 25_000,
                }
            ) + "\n"
            process.stdin.write(init_msg.encode("utf-8"))
            process.stdin.flush()

            pending = b""
            done = False
            while not done:
                if not service.session.before_action():
                    raise TimeoutError("Episode budget or completion triggered")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Stage program wall-time budget exhausted")
                ready, _, _ = select.select([process.stdout], [], [], min(remaining, 0.1))
                if not ready:
                    continue
                chunk = os.read(process.stdout.fileno(), 65_536)
                if not chunk:
                    raise RuntimeError(f"Program worker exited unexpectedly (code={process.poll()})")
                pending += chunk
                if len(pending) > MAX_MESSAGE:
                    raise ValueError("Program worker output exceeded bounded message size")
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    msg = json.loads(line)
                    if msg.get("type") == "done":
                        record.update({k: v for k, v in msg.items() if k != "type"})
                        done = True
                        break
                    idx = len(record["calls"]) + 1
                    if msg.get("type") != "call" or msg.get("id") != idx:
                        raise ValueError("Malformed RPC sequence from program worker")
                    if idx > max_calls:
                        raise ValueError(f"Stage program RPC call budget ({max_calls}) exceeded")
                    try:
                        rpc_res = handle_rpc(msg["tool"], msg["arguments"], idx)
                    except (ValueError, TypeError, RuntimeError, KeyError) as exc:
                        rpc_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    record["calls"].append(
                        {
                            "index": idx,
                            "tool": msg["tool"],
                            "arguments": msg["arguments"],
                            "result": jsonable(rpc_res),
                            "end_control_step": service.session.total_steps,
                        }
                    )
                    reply = json.dumps({"id": idx, **jsonable(rpc_res)}, allow_nan=False).encode("utf-8") + b"\n"
                    process.stdin.write(reply)
                    process.stdin.flush()
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        record["status"] = "completed"
    except BaseException as exc:
        record.update(status="failed", program_ok=False, error=f"{type(exc).__name__}: {exc}")
        if not isinstance(exc, Exception):
            raise
    finally:
        service.session.program_context = None
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            with contextlib.suppress(OSError):
                if process.stdin:
                    process.stdin.close()
                if process.stdout:
                    process.stdout.close()
        record["end_control_step"] = service.session.total_steps
        record["executed"] = service.session.total_steps - start_step
        record_path.write_text(json.dumps(jsonable(record), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record
