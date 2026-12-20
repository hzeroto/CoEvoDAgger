"""Contrastive reflective skill coach (`inspect visuals + source -> snapshot dry-run -> propose -> verify`)."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.linter import assert_no_privileged_leak
from ..core.rewind_tree import (
    CANONICAL_SYMPTOM_TAGS,
    VALID_SYMPTOM_TAGS,
    canonicalize_symptom_tags,
    classify_attempt_symptoms,
    infer_hand_state,
)
from ..core.robot_control import (
    PANDA_SCOPE,
    PandaArmControl,
    ProgramStore,
    execute_eef_chunk,
    jsonable,
    rgbd_observe,
    run_stage_program,
)
from ..core.sim_io import (
    configure_sim_environment,
    create_fresh_eval_backend,
    ensure_initial_bundle,
    ensure_upstream_autodagger_on_path,
    extract_proprio_summary,
    load_initial_bundle,
    new_trace,
    public_observation,
    record_step,
    render_top_left_views,
    resolve_camera,
    restore_backend_state,
    snapshot_backend_state,
    write_json_atomic,
)
from ..nodes.rescue_node import (
    BASE_PRIMITIVE_NAMES,
    RAW_BASE_PRIMITIVES_PY,
    InnerLoopStore,
    compose_stage_program,
)
from ..nodes.rewind_head import TrajectoryCleanlinessScorer
from .round_manifest import DEFAULT_TEACHER_MODEL

BASE_PRIMITIVES_RETURN_SCHEMAS: dict[str, str] = {
    "observe_geometry(camera, pixels=[[u, v], ...])": (
        '{"intrinsic": 3x3, "camera_to_world": 4x4, "resolution_hw": [H, W], '
        '"points": [{"pixel_uv": [u, v], "valid": bool, "world_position_m": [x, y, z]|None, "depth_m": float|None}]}'
    ),
    "triangulate(cam_a, [u_a, v_a], cam_b, [u_b, v_b])": '{"point_xyz": [x, y, z], "ray_gap_m": float}',
    "project(points_xyz, camera='left')": '{"xyz": [x, y, z], "uv": [u, v]|None, "depth_m": float, "in_frame": bool}',
    "local_surface_frame(target_xyz, peer_xyz=None, eef_pos=None, top_mounted=False, pitch_deg=20.0)": (
        '{"outward_normal": [nx, ny, nz], "shaft_axis": [ax, ay, az], "approach_axis": [zx, zy, zz], '
        '"approach_quat": [qx, qy, qz, qw], "top_mounted": bool}'
    ),
    "gripper_state(act=None)": (
        '{"control_step": int, "eef_position": [x, y, z], "eef_quaternion_xyzw": [qx, qy, qz, qw], '
        '"finger_opening_m": float|None, "grasp_confirmed": bool, "zero_gap_closed": bool, '
        '"near_limit_joints": list[str], "wrist_roll_rad": float, "wrist_pos_margin_rad": float, '
        '"wrist_neg_margin_rad": float, "halted": bool}'
    ),
    "assert_contact_window(state=None, min_open_m=0.002, max_open_m=0.075, min_disp_m=0.0, ref_pos=None)": (
        '{"assertion_passed": bool, "contact_verdict": "GRASP_SOLID"|"EMPTY_PINCH"|"SLIPPED_OR_AIR", '
        '"finger_opening_m": float|None, "displacement_m": float, "near_limit_joints": list[str], "control_step": int}'
    ),
    "move_eef(goal_pos, goal_quat='keep', gripper='keep', max_steps=45, tolerance=0.004)": (
        '{"stop_reason": "target_reached"|"stalled"|"step_limit"|"environment_halted", "motion_reached": bool, '
        '"executed_steps": int, "eef_position": [x, y, z], "eef_quaternion_xyzw": [qx, qy, qz, qw], '
        '"position_error_m": float, "rotation_error_rad": float, "finger_opening_m": float|None, '
        '"grasp_confirmed": bool, "near_limit_joints": list[str], "halted": bool}'
    ),
    "guarded_grasp(goal_pos, goal_quat='keep', clearance=0.06, lift=0.06, direct=False)": (
        'Returns gripper_state/move_eef dict; sets stop_reason="unreached_before_pinch" if approach stops >2.5cm short.'
    ),
    "bounded_rotate(axis_world, total_angle_rad, pivot_pos=None, step_deg=15.0, gripper='close', max_steps=45)": (
        '{"stop_reason": "rotation_completed"|"rotation_budget_reached"|"jaw_slipped_empty"|"wrist_limit_reached"|'
        '"environment_halted", "commanded_angle_rad": float, "achieved_angle_rad": float, "executed_steps": int, ...}'
    ),
    "place_point(goal_pos, goal_quat='level', feature_xyz=None, clearance=0.06, retract_m=0.18)": (
        '{"released": bool, "verified_success": bool, "eef_position": [x, y, z], "finger_opening_m": float|None, ...}'
    ),
    "swing_hinge_arc(hinge_pos, total_angle_rad, axis_world=None, gripper='close', max_steps=170, retract_clear_m=0.0)": (
        '{"stop_reason": "rotation_completed"|"rotation_budget_reached"|"jaw_slipped_empty"|"wrist_limit_reached"|'
        '"arc_stalled", "commanded_angle_rad": float, "achieved_angle_rad": float, "executed_steps": int, '
        '"finger_opening_m": float|None, "near_limit_joints": list[str], ...}'
    ),
}

SPECIALIST_SKILL_COACH_GUIDE = """You are the Multimodal Reflective Specialist-Skill Coach for CoEvoDAgger (Unified Agent Skill Library: `code` + `strategy` Skills, 0-Token Preconditions, Trigger Refinement, & Task-Probation Promotion).

Your job is to inspect completed wave episodes (`list_wave_episodes`, `extract_contrastive_rewind_pairs`, `read_episode_trace`, `inspect_episode_visuals`, `read_base_primitives`, `read_current_playbook`), diagnose WHY Base Primitives failed on unrescued dead seeds AND multi-retry bottleneck anchors, and submit **focused, high-leverage Specialist Agent Skill updates** via `propose_wave_update(rationale=..., specialist_skills=[...], trigger_refinements=[...], retire_skills=[...])`.

### Critical Architecture Rules (Unified Agent Skill Standard)
1. **Two Composable Skill Types Under ONE Agent Skill Spec (Zero Global Prompt Mutation)**:
   - Do NOT pass `playbook_contracts` or `dispatch_hints`! Global prose rules are DISABLED (`Attempt #1` stays 100% pure base).
   - Every Specialist Skill follows the unified **Agent Skill** specification (mirrored to `agent_skills/<name>/SKILL.md` + optional `skill.py`):
     * `skill_kind="code"`: attaches an AST-safe 20Hz Python helper (`source`) PLUS trigger spec (`trigger_symptoms`, `preconditions`, `use_when`, `avoid_when`, optional `guidance`). Requires empirical real-physics `dry_run_on_snapshot` pass (`>= 2` distinct snapshots when available).
     * `skill_kind="strategy"`: pure tactical/boundary recovery strategy (`source` omitted/empty, concise actionable `guidance >= 15 chars`, `use_when`, `avoid_when`, `preconditions`). Requires NO dry-run — use when the fix is a visual/geometric diagnosis, contact-order rule, or failure-avoidance pattern that does not warrant a new Python wrapper!
   - **Task-Local Probation -> Cross-Task Promotion**:
     * Newly registered skills start in `scope="task_probation"` (scoped to THIS task so unverified helpers never pollute other tasks) and automatically promote to `task="*"` (`scope="cross_task"`) once they prove `>= 2` stage advances AND `>= 1` winning rescue in real episodes.
     * Superseding an already cross-task (`task="*"`) skill preserves `cross_task` ONLY after passing pinned prior-task regression snapshots.
2. **4 Orthogonal Physical `trigger_symptoms` (`1..3` tags per skill)**:
   - `"grasp_failure"`: jaws closed empty (`<2mm`) or slipped/collapsed under load during grasp, lift, pull, or transport.
   - `"kinematic_limit"`: arm/wrist joint limit saturation (`near_limit_joints`) or unreachable approach (`unreached_before_pinch`).
   - `"collision_stall"`: approach, insertion, or actuation stalled against obstacle/rim/panel (`stalled`, `arc_stalled`, `rotation_budget_reached`, or high idle stall).
   - `"progress_stall"`: executed motion produced negligible physical displacement/rotation or failed release/seating despite unobstructed motion.
3. **0-Token `preconditions` + Explicit `use_when` / `avoid_when` Boundaries**:
   - Always set `preconditions` (`{"hand_state": "any"|"empty"|"holding", "require_near_limit": bool}`):
     * Use `hand_state="empty"` for grasp/acquisition skills so they NEVER trigger while carrying an object.
     * Use `hand_state="holding"` for transport/seating/placement skills so they NEVER trigger with empty jaws.
     * Use `require_near_limit=true` for joint/wrist-margin relief skills.
   - Always specify crisp `use_when` and `avoid_when` (e.g., avoid vertical clearance inside enclosed cavities/under shelves).
4. **Contrastive Trigger Refinement BEFORE Retiring or Duplicating (`trigger_refinements`)**:
   - Inspect `read_current_playbook()["active_specialist_skills"]` AND `read_current_playbook()["mismatched_cross_task_skills"]`!
   - If a cross-task skill won on other tasks yet failed (`>= 2` calls, `0` advances) on THIS task, prefer `trigger_refinements=[{"name": ..., "rationale": ..., "preconditions": ..., "use_when": ..., "avoid_when": ..., "trigger_symptoms": ...}]` to narrow its trigger boundaries without breaking its proven Python code!
   - Use `supersedes="<name>"` to upgrade code only when backward compatibility passes pinned prior-task regression snapshots; use `retire_skills=["<name>"]` for broken or strictly redundant skills. Never duplicate an existing skill bucket!
5. **Mine Evidence & Build Bounded Noun-Blind Skills**:
   - Call `list_wave_episodes` + `extract_contrastive_rewind_pairs` + `read_current_playbook` + `read_base_primitives(include_full_source=True)` FIRST; inspect visuals (`inspect_episode_visuals`) on 1–2 failed/bottleneck episodes.
   - **100% Noun-Blind Naming**: Function/skill names MUST describe generic mechanics (e.g. `verified_adaptive_grasp`, `cavity_approach_strategy`, `margin_relief_transit`), NEVER appliance nouns (`cabinet`, `stove`, `blender`, `drawer`, `microwave`, etc.).
   - For `code` skills: keep internal total steps `<= 120` via explicit `max_steps` budgets; verify via `dry_run_on_snapshot` (`program_ok=True`, `executed_steps>=6`, substantive physical motion, `allow_commit_end=True`, zero target-symptom recurrence).
   - Finalize `propose_wave_update` within **<= 22 tool calls**.
"""


_PUBLIC_ACTION_FEEDBACK_KEYS: frozenset[str] = frozenset(
    {
        "selected_frame_index",
        "s0_step",
        "vlm_progress",
        "remaining_steps",
        "version",
        "name",
        "reused_inner_loop_skills",
        "executed_steps",
        "task_success",
        "start_progress",
        "end_progress",
        "available_substeps",
        "pending_rewind_decision",
        "cleanliness",
        "program_result",
        "op",
        "active_anchor_id",
        "kept_steps",
        "discarded_tail_steps",
        "popped_poisoned_anchors",
        "k_std",
        "end_spread_cm",
        "cos_6d",
        "net_disp_cm",
        "rot_net_deg",
        "rot_dominant_axis",
        "grip_votes_close",
        "wrist_tip_gap_mm",
        "vla_4_predictions",
        "sim_return_rollback_enabled",
        "return_outcome",
        "vla_steps_executed",
    }
)


class _DryRunBranchStub:
    def __init__(self, initial_step: int = 0) -> None:
        self.steps = int(initial_step)
        self.finished = False
        self.halted = False
        self.last_observation = None


class _DryRunSession:
    """Lightweight 0-Token physics session for `execute_snapshot_dry_run` (zero VLA/VLM progress RPCs)."""

    def __init__(self, backend: Any, max_steps: int) -> None:
        self.backend = backend
        self.max_steps = int(max_steps)
        self.program_context: dict[str, Any] | None = None
        self._branch = _DryRunBranchStub(int(getattr(backend, "steps", 0)))
        self.terminal_reason: str | None = None
        self.trace = new_trace(backend)
        self._last_grip_cmd: float = -1.0
        self.executed_actions: list[np.ndarray] = []
        self.eef_positions: list[np.ndarray] = []
        self.eef_quats: list[np.ndarray] = []
        self.opening_trace_m: list[float] = []

        prop0 = extract_proprio_summary(backend)
        self.eef_positions.append(np.asarray(prop0["eef_pos"], dtype=np.float64))
        self.eef_quats.append(np.asarray(prop0["eef_quat"], dtype=np.float64))
        self.opening_trace_m.append(float(prop0["opening_m"]))

    @property
    def total_steps(self) -> int:
        return int(self._branch.steps)

    def before_action(self) -> bool:
        return not self._branch.halted and self.total_steps < self.max_steps

    def step_actions(self, branch_id: str, actions: list[Any]) -> dict[str, Any]:
        executed = 0
        for act in actions:
            if self._branch.halted or self.total_steps >= self.max_steps:
                break
            res = record_step(self.backend, act, self.trace)
            actual = self.trace["actions"][-1]
            self._last_grip_cmd = float(actual[6])
            self._branch.steps = int(self.backend.steps)
            self._branch.last_observation = res.observation
            self.executed_actions.append(actual.copy())
            prop = extract_proprio_summary(self.backend)
            self.eef_positions.append(np.asarray(prop["eef_pos"], dtype=np.float64))
            self.eef_quats.append(np.asarray(prop["eef_quat"], dtype=np.float64))
            self.opening_trace_m.append(float(prop["opening_m"]))
            executed += 1
            if bool(res.success) or bool(self.backend.env._check_success()):
                self.terminal_reason = "success"
                self._branch.halted = True
                break
        return {"executed": executed, "halted": self._branch.halted}


class _DryRunService:
    """Minimal non-privileged `run_stage_program` host backed by a reconstructed `S_0` RoboCasa state."""

    def __init__(self, backend: Any, work_dir: Path, max_episode_steps: int) -> None:
        self.backend = backend
        self.root = work_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.session = _DryRunSession(backend, max_steps=max_episode_steps)
        self.program_store = ProgramStore(self.root / "programs")

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "branch_observation":
            obs = public_observation(self.backend.observe(), self.session.total_steps)
            obs["halted"] = bool(self.session._branch.halted)
            obs["success"] = bool(self.session.terminal_reason == "success" or self.backend.env._check_success())
            return {"ok": True, "data": jsonable(obs)}
        if tool_name == "robot_capabilities":
            ctrl = PandaArmControl(self.backend)
            caps = {
                **ctrl.description(),
                "control_step": self.session.total_steps,
                "remaining_control_steps": self.session.max_steps - self.session.total_steps,
                "task_success": bool(self.backend.env._check_success()),
            }
            return {"ok": True, "data": jsonable(caps)}
        if tool_name == "observe_geometry":
            cam = resolve_camera(str(arguments["camera"]), self.backend.observe().rgb)
            pts = list(arguments.get("pixels") or [])
            geom = rgbd_observe(self.backend, cam, pts)
            pub_geom = {k: v for k, v in geom.items() if k not in ("rgb", "depth_m")}
            return {"ok": True, "data": jsonable(pub_geom)}
        if tool_name == "correct_eef":
            res = execute_eef_chunk(
                self.session,
                expected_control_step=int(arguments["expected_control_step"]),
                position=arguments["position"],
                quaternion_xyzw=arguments["quaternion_xyzw"],
                gripper=str(arguments["gripper"]),
                steps=int(arguments["steps"]),
                reason=str(arguments.get("reason", "dry_run")),
                base_vel=arguments.get("base_vel"),
                torso_cmd=float(arguments.get("torso_cmd", 0.0)),
            )
            obs = public_observation(self.backend.observe(), self.session.total_steps)
            res["observation"] = obs
            return {"ok": True, "data": jsonable(res)}
        raise ValueError(f"Unsupported dry-run RPC tool: {tool_name!r}")


def _render_dry_run_strip(
    start_views: dict[str, np.ndarray],
    end_views: dict[str, np.ndarray],
    *,
    source_id: str,
    executed_steps: int,
    task_ok: bool,
) -> np.ndarray:
    """Render a compact 2x2 (`Start Left/Wrist` -> `End Left/Wrist`) visual diagnostic card for Coach."""
    tile_sz = 224
    pad = 8
    hdr = 28
    canvas = Image.new("RGB", (tile_sz * 2 + pad * 3, hdr + tile_sz * 2 + pad * 3), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    status_txt = "TASK_SUCCESS" if task_ok else f"exec={executed_steps} steps"
    draw.text((pad, 6), f"DryRun {source_id} | {status_txt} (Top: Start L/W | Bot: End L/W)", fill=(220, 240, 255))
    panels = [
        (start_views["left"], pad, hdr + pad, "Start:Left"),
        (start_views["wrist"], tile_sz + pad * 2, hdr + pad, "Start:Wrist"),
        (end_views["left"], pad, hdr + tile_sz + pad * 2, "End:Left"),
        (end_views["wrist"], tile_sz + pad * 2, hdr + tile_sz + pad * 2, "End:Wrist"),
    ]
    for arr, x0, y0, lbl in panels:
        im = Image.fromarray(np.asarray(arr, dtype=np.uint8)).resize((tile_sz, tile_sz))
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + 96, y0 + 18], fill=(10, 12, 16))
        draw.text((x0 + 4, y0 + 2), lbl, fill=(0, 255, 160))
    return np.asarray(canvas, dtype=np.uint8)


def resolve_coach_run_dir(
    run_dir: str | Path,
    trigger_index: int,
    *,
    layout: str = "adaptive",
) -> Path:
    """Resolve the report directory for one coach update."""
    run_path = Path(run_dir).resolve()
    idx = int(trigger_index)
    return run_path / "coach_runs" / f"trigger_{idx:02d}"


def resolve_coach_dry_runs_dir(
    run_dir: str | Path,
    *,
    layout: str = "adaptive",
) -> Path:
    """Resolve the Coach CEGIS sandbox dry-run workspace directory."""
    run_path = Path(run_dir).resolve()
    return run_path / "coach_runs" / "dry_runs"


def execute_snapshot_dry_run(
    *,
    run_dir: Path,
    task: str,
    source_id: str,
    test_code: str,
    skill_name: str | None = None,
    skill_source: str | None = None,
    registered_skills: list[dict[str, Any]] | None = None,
    max_steps: int = 90,
    replay_to: str = "S_0",
    out_dir: Path | None = None,
    sources_root: Path | None = None,
    backend_cache: dict[tuple[str, str], tuple[Any, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Deterministically reconstruct `S_0` (or deepest committed `tip`) of `source_id` (0 Teacher Tokens) and execute `test_code`."""
    ep_exec = Path(run_dir).resolve() / "episodes" / source_id / "execution"
    sum_path = ep_exec / "autorescue_v3_summary.json"
    trunk_path = ep_exec / "winning_trunk_sft.npz"
    if not sum_path.is_file() or not trunk_path.is_file():
        raise ValueError(f"Saved S_0 artifacts not found for episode {source_id!r}")

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    seed = int(summary["seed"])
    with np.load(trunk_path, allow_pickle=False) as z:
        all_acts = np.asarray(z["actions"], dtype=np.float32).reshape(-1, 12)
        s0_steps = int(z["student_prefix_steps"])
    prefix_acts = all_acts if str(replay_to).strip().lower() == "tip" else all_acts[:s0_steps]

    skills_list = [s for s in (registered_skills or []) if str(s.get("source") or "").strip()]
    if skill_source is not None:
        sname = (skill_name or "").strip()
        if not sname:
            for line in str(skill_source).splitlines():
                ls = line.strip()
                if ls.startswith("def ") and "(" in ls:
                    sname = ls[4 : ls.index("(")].strip()
                    break
        if not sname:
            raise ValueError("Could not infer `def <name>(...):` from `skill_source`")
        skills_list = [s for s in skills_list if s.get("name") != sname] + [
            {"name": sname, "source": str(skill_source)}
        ]

    composed_src, reused_skills = compose_stage_program(test_code, registered_skills=skills_list)

    import os as _os

    configure_sim_environment()
    cache_key = (source_id, str(replay_to or "S_0").strip().lower())
    work_dir = (out_dir or resolve_coach_dry_runs_dir(run_dir, layout="adaptive")) / f"{source_id}_{int(time.time() * 1000)}"
    work_dir.mkdir(parents=True, exist_ok=True)

    reused_cached_backend = False
    if backend_cache is not None and cache_key in backend_cache:
        backend, anchor_snap = backend_cache[cache_key]
        restore_backend_state(backend, anchor_snap)
        reused_cached_backend = True
    else:
        src_base = (
            Path(sources_root)
            if sources_root is not None
            else Path(_os.environ.get("AUTORESCUE_SOURCES_DIR", "runs/sources"))
        )
        init_bundle_dir = src_base / source_id / "initial"
        if not (init_bundle_dir / "manifest.json").is_file():
            try:
                init_bundle_dir = ensure_initial_bundle(src_base / source_id, task=task, seed=seed)
            except Exception:
                init_bundle_dir = Path("")
        if init_bundle_dir.name and (init_bundle_dir / "manifest.json").is_file():
            backend, _ = load_initial_bundle(init_bundle_dir)
        else:
            backend = create_fresh_eval_backend(task=task, split="pretrain", seed=seed)

    try:
        if not reused_cached_backend:
            # Fast pure-physics replay to S_0 with camera observables temporarily disabled
            cam_obs = [
                obs_obj
                for name, obs_obj in (getattr(backend.env, "_observables", {}) or {}).items()
                if "image" in str(name) and hasattr(obs_obj, "set_enabled")
            ]
            for co in cam_obs:
                co.set_enabled(False)
            try:
                for act in prefix_acts:
                    backend.step(np.asarray(act, dtype=np.float32))
            finally:
                for co in cam_obs:
                    co.set_enabled(True)
            if hasattr(backend.env, "_get_observations"):
                backend._last_obs = backend.env._get_observations(force_update=True)
            if backend_cache is not None:
                while len(backend_cache) >= 3:
                    old_k = next(iter(backend_cache))
                    old_b, _ = backend_cache.pop(old_k)
                    try:
                        old_b.close()
                    except Exception:
                        pass
                backend_cache[cache_key] = (backend, snapshot_backend_state(backend))

        start_views = render_top_left_views(backend)
        start_prop = extract_proprio_summary(backend)
        ctrl_start = PandaArmControl(backend).description()
        start_near_joints = [
            j["name"].replace("robot0_", "")
            for j in ctrl_start.get("arm_joints", [])
            if j.get("near_limit")
        ]
        start_open_m = float(start_prop["opening_m"])
        pre_runtime_context = {
            "hand_state": infer_hand_state(start_open_m),
            "near_limit": bool(start_near_joints),
            "finger_opening_m": round(start_open_m, 5),
            "near_limit_joints": start_near_joints,
        }
        step_cap = max(10, min(220, int(max_steps)))
        svc = _DryRunService(backend, work_dir, max_episode_steps=int(backend.steps) + step_cap + 5)
        prog_rec = svc.program_store.define("dry_run_stage", composed_src, PANDA_SCOPE)
        run_rec = run_stage_program(
            svc,
            version=prog_rec["version"],
            expected_control_step=svc.session.total_steps,
            max_calls=160,
            max_steps=step_cap,
            timeout_seconds=120.0,
        )
        end_views = render_top_left_views(backend)
        task_ok = bool(backend.env._check_success()) or (svc.session.terminal_reason == "success")
        ctrl_end = PandaArmControl(backend).description()
        end_prop = extract_proprio_summary(backend)
        scorer = TrajectoryCleanlinessScorer()
        clean_rep = scorer.score_attempt(
            actions=svc.session.executed_actions,
            eef_positions=svc.session.eef_positions,
            eef_quats=svc.session.eef_quats,
            opening_trace_m=svc.session.opening_trace_m,
            start_progress=0.0,
            end_progress=1.0 if task_ok else 0.0,
            micro_snapshots=None,
            task_succeeded=task_ok,
            stage_result=run_rec.get("result"),
            progress_available=False,
        )
        strip_rgb = _render_dry_run_strip(
            start_views,
            end_views,
            source_id=source_id,
            executed_steps=len(svc.session.executed_actions),
            task_ok=task_ok,
        )
        strip_path = work_dir / f"dry_run_{source_id}.png"
        Image.fromarray(strip_rgb).save(strip_path, format="PNG", optimize=True)

        near_joints = [
            j["name"].replace("robot0_", "")
            for j in ctrl_end.get("arm_joints", [])
            if j.get("near_limit")
        ]
        dry_run_symptoms = (
            []
            if task_ok
            else classify_attempt_symptoms(
                opening_trace_m=svc.session.opening_trace_m,
                end_opening_m=float(end_prop["opening_m"]),
                empty_pinch_steps=clean_rep.empty_pinch_steps,
                idle_stall_steps=clean_rep.idle_stall_steps,
                delta_progress=0.0,
                executed_steps=len(svc.session.executed_actions),
                stage_result=run_rec.get("result"),
                near_limit_joints=near_joints,
                progress_available=False,
                net_disp_m=clean_rep.net_disp_m,
                total_rot_deg=clean_rep.total_rot_deg,
            )
        )
        out = {
            "source_id": source_id,
            "seed": seed,
            "s0_step": s0_steps,
            "program_ok": bool(run_rec.get("program_ok")),
            "error": run_rec.get("error"),
            "error_lines": run_rec.get("error_lines", []),
            "stdout": str(run_rec.get("stdout", ""))[:2000],
            "result": jsonable(run_rec.get("result")),
            "reused_skills": reused_skills,
            "executed_steps": len(svc.session.executed_actions),
            "rpc_calls_used": len(run_rec.get("calls") or []),
            "task_success": task_ok,
            "symptoms": dry_run_symptoms,
            "pre_runtime_context": pre_runtime_context,
            "post_gripper_state": {
                "eef_position": [round(float(x), 4) for x in end_prop["eef_pos"]],
                "eef_quaternion_xyzw": [round(float(x), 5) for x in end_prop["eef_quat"]],
                "finger_opening_m": round(float(end_prop["opening_m"]), 5),
                "fingers_stopped": bool(end_prop["fingers_stopped"]),
                "near_limit_joints": near_joints,
            },
            "cleanliness": {
                "path_length_m": clean_rep.path_length_m,
                "net_disp_m": clean_rep.net_disp_m,
                "total_rot_deg": clean_rep.total_rot_deg,
                "idle_stall_steps": clean_rep.idle_stall_steps,
                "empty_pinch_steps": clean_rep.empty_pinch_steps,
                "cleanliness_score": clean_rep.cleanliness_score,
                "allow_commit_end": clean_rep.allow_commit_end,
            },
            "_vision_png_paths": [str(strip_path)],
        }
        assert_no_privileged_leak({k: v for k, v in out.items() if k != "_vision_png_paths"})
        return out
    finally:
        if backend_cache is None or cache_key not in backend_cache:
            backend.close()


class WaveCoachTools:
    """Multimodal evidence inspection + 0-Token CEGIS snapshot dry-run + iterative proposal toolset."""

    def __init__(
        self,
        *,
        run_dir: str | Path,
        inner_store: InnerLoopStore,
        task: str,
        wave_index: int,
        wave_results: list[dict[str, Any]],
        author: str = "skill-coach",
        student_policy_version: str = "pi05-baseline",
        require_skill_when_empty: bool = False,
        enforce_noun_blind: bool = True,
        require_dry_run_for_skill: bool = False,
        min_dry_run_snapshots: int | None = None,
        specialist_mode: bool = False,
        snapshot_dry_runner: Callable[..., dict[str, Any]] | None = None,
        dry_runs_dir: str | Path | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.inner_store = inner_store
        self.task = str(task)
        self.wave_index = int(wave_index)
        self.wave_results = list(wave_results)
        self.author = str(author)
        self.student_policy_version = str(student_policy_version)
        self.require_skill_when_empty = bool(require_skill_when_empty)
        self.enforce_noun_blind = bool(enforce_noun_blind)
        self.require_dry_run_for_skill = bool(require_dry_run_for_skill)
        self.specialist_mode = bool(specialist_mode)
        self.snapshot_dry_runner = snapshot_dry_runner
        self.dry_runs_dir = Path(dry_runs_dir).resolve() if dry_runs_dir is not None else None
        if min_dry_run_snapshots is not None:
            self.min_dry_run_snapshots = max(1, int(min_dry_run_snapshots))
        else:
            saved_trunks = [
                str(r.get("source_id", ""))
                for r in self.wave_results
                if r.get("source_id")
                and (self.run_dir / "episodes" / str(r.get("source_id", "")) / "execution" / "winning_trunk_sft.npz").is_file()
            ]
            self.min_dry_run_snapshots = 2 if (self.specialist_mode and len(set(saved_trunks)) >= 2) else 1
        self.proposal: dict[str, Any] | None = None
        self.proposal_attempts: int = 0
        self.dry_run_history: list[dict[str, Any]] = []
        self._verified_dry_run_skill_shas: set[str] = set()
        self._verified_dry_run_sources_by_sha: dict[str, set[str]] = {}
        self._verified_dry_run_records_by_sha: dict[str, dict[str, dict[str, Any]]] = {}
        self._dry_run_backend_cache: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}

    def _is_snapshot_reachable(self, snap: dict[str, Any]) -> bool:
        sid = str(snap.get("source_id") or "").strip()
        rdir = str(snap.get("run_dir") or "").strip()
        if not sid or not rdir:
            return False
        if self.snapshot_dry_runner is not None:
            return True
        return (Path(rdir) / "episodes" / sid / "execution" / "winning_trunk_sft.npz").is_file()

    def _resolve_regression_snapshot(self, source_id: str) -> dict[str, str] | None:
        for sp in self.inner_store.list_specialist_skills(self.task, include_retired=False):
            for snap in sp.get("verified_snapshots") or []:
                if str(snap.get("source_id") or "").strip() == source_id and self._is_snapshot_reachable(snap):
                    return {
                        "task": str(snap.get("task") or self.task),
                        "source_id": source_id,
                        "run_dir": str(snap["run_dir"]),
                        "replay_to": str(snap.get("replay_to") or "S_0"),
                    }
        return None

    def close(self) -> None:
        """Close any cached MuJoCo backends opened for fast `dry_run_on_snapshot` iterations."""
        for backend, _ in list(self._dry_run_backend_cache.values()):
            try:
                backend.close()
            except Exception:
                pass
        self._dry_run_backend_cache.clear()

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "name": "list_wave_episodes",
                "description": "List public outcomes, anchor chains, rewind counts, health reports, and reused skills for all episodes in the completed batch.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "read_episode_trace",
                "description": "Read non-privileged decision history (`decisions`), paginated tool feedback (`actions`), or defined stage code (`programs`) for one completed episode.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "section": {
                            "type": "string",
                            "enum": ["decisions", "actions", "programs"],
                        },
                        "start": {"type": "integer"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["source_id"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "inspect_episode_visuals",
                "description": "Inspect the 5-frame Call Head filmstrip (`F_0..F_4`) and saved attempt process contact strips (`Start -> tau_k -> End`) for an episode so you can visually diagnose control orientation, active burner indicators, lid tilt, or joint-limit stalls.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "max_attempt_strips": {"type": "integer"},
                    },
                    "required": ["source_id"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "read_base_primitives",
                "description": "Read exact function signatures, return-dict schemas, and full Python source of `RAW_BASE_PRIMITIVES_PY` pre-loaded in every `define_program` stage.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "include_full_source": {"type": "boolean"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "extract_contrastive_rewind_pairs",
                "description": "Mine physics-verified Contrastive Rewind Pairs across wave episodes: whenever `RewindTree` rewound a failed/stalled attempt at an anchor `S_k` and later committed a winning stage from that SAME `S_k`, returns both full Python stage programs and their stall/progress telemetry.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_pairs": {"type": "integer"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "read_current_playbook",
                "description": "Read active 4-Node Playbook (`Rescue` Python skills + `Call/Rewind/Return` contracts), primitive return schemas, cross-generation recalibration references, health reports, and recent Post-Wave Specialist Coach ledger events.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "dry_run_on_snapshot",
                "description": "0-Token CEGIS Physics Sandbox: deterministically replay `source_id` to its `S_0` anchor and execute `test_code` (plus optional candidate `skill_source`) in the real `program_worker` sandbox. Catches `KeyError`/`TypeError`/stalls and returns a `Start -> End` visual strip.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "test_code": {"type": "string"},
                        "skill_name": {"type": "string"},
                        "skill_source": {"type": "string"},
                        "max_steps": {"type": "integer"},
                        "replay_to": {
                            "type": "string",
                            "enum": ["S_0", "tip"],
                        },
                    },
                    "required": ["source_id", "test_code"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "propose_wave_update",
                "description": "Submit or revise the Playbook / Specialist Skill update (`no_change=True`, or `specialist_skills` / `rescue_skill`, plus optional `playbook_contracts` in legacy mode). Can be called again to revise if validation or a dry-run reveals an issue.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rationale": {"type": "string"},
                        "no_change": {"type": "boolean"},
                        "specialist_skills": {
                            "type": "array",
                            "maxItems": 2,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "skill_kind": {
                                        "type": "string",
                                        "enum": ["code", "strategy"],
                                        "description": "'code' attaches an AST-safe Python helper (requires dry_run_on_snapshot); 'strategy' is a pure tactical/boundary Agent Skill (no Python source, requires guidance >= 15 chars).",
                                    },
                                    "description": {"type": "string"},
                                    "source": {
                                        "type": "string",
                                        "description": "Python helper function source (required for skill_kind='code'; omit or empty for skill_kind='strategy').",
                                    },
                                    "use_when": {
                                        "type": "string",
                                        "description": "Concise positive applicability boundary (when to apply this skill).",
                                    },
                                    "avoid_when": {
                                        "type": "string",
                                        "description": "Concise negative boundary (when NOT to apply this skill, e.g. enclosed cavity / tight ceiling).",
                                    },
                                    "guidance": {
                                        "type": "string",
                                        "description": "Actionable recovery guidance (required >= 15 chars for strategy skills; optional usage checklist for code skills).",
                                    },
                                    "preconditions": {
                                        "type": "object",
                                        "description": "0-Token hard filter checked before surfacing this skill.",
                                        "properties": {
                                            "hand_state": {
                                                "type": "string",
                                                "enum": ["any", "empty", "holding"],
                                            },
                                            "require_near_limit": {"type": "boolean"},
                                        },
                                        "additionalProperties": False,
                                    },
                                    "trigger_symptoms": {
                                        "type": "array",
                                        "description": f"1..3 orthogonal physical symptom tags (canonical: {sorted(CANONICAL_SYMPTOM_TAGS)}).",
                                        "items": {
                                            "type": "string",
                                            "enum": sorted(VALID_SYMPTOM_TAGS),
                                        },
                                        "minItems": 1,
                                        "maxItems": 3,
                                    },
                                    "supersedes": {"type": ["string", "null"]},
                                },
                                "required": ["name", "description", "trigger_symptoms"],
                                "additionalProperties": False,
                            },
                        },
                        "trigger_refinements": {
                            "type": "array",
                            "description": "Refine trigger_symptoms, 0-Token preconditions, use_when/avoid_when, or guidance on existing active Specialist Skills without mutating Python code.",
                            "maxItems": 4,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "rationale": {"type": "string"},
                                    "trigger_symptoms": {
                                        "type": "array",
                                        "items": {
                                            "type": "string",
                                            "enum": sorted(VALID_SYMPTOM_TAGS),
                                        },
                                        "minItems": 1,
                                        "maxItems": 3,
                                    },
                                    "preconditions": {
                                        "type": "object",
                                        "properties": {
                                            "hand_state": {
                                                "type": "string",
                                                "enum": ["any", "empty", "holding"],
                                            },
                                            "require_near_limit": {"type": "boolean"},
                                        },
                                        "additionalProperties": False,
                                    },
                                    "use_when": {"type": "string"},
                                    "avoid_when": {"type": "string"},
                                    "guidance": {"type": "string"},
                                    "description": {"type": "string"},
                                },
                                "required": ["name", "rationale"],
                                "additionalProperties": False,
                            },
                        },
                        "retire_skills": {
                            "type": "array",
                            "description": "Optional list of active specialist skill names to explicitly retire during this Coach optimization step.",
                            "items": {"type": "string"},
                            "maxItems": 4,
                        },
                        "rescue_skill": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "description": {"type": "string"},
                                "source": {"type": "string"},
                                "trigger_symptoms": {
                                    "type": "array",
                                    "items": {
                                        "type": "string",
                                        "enum": sorted(VALID_SYMPTOM_TAGS),
                                    },
                                    "minItems": 1,
                                    "maxItems": 3,
                                },
                                "supersedes": {"type": ["string", "null"]},
                            },
                            "required": ["name", "description", "source"],
                            "additionalProperties": False,
                        },
                        "playbook_contracts": {
                            "type": "object",
                            "properties": {
                                "call_contract": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "maxItems": 2,
                                },
                                "rescue_contract": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "maxItems": 2,
                                },
                                "rewind_contract": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "maxItems": 2,
                                },
                                "return_contract": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "maxItems": 2,
                                },
                            },
                            "additionalProperties": False,
                        },
                        "dispatch_hints": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 4,
                        },
                        "target_failed_seeds": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "maxItems": 4,
                        },
                    },
                    "required": ["rationale"],
                    "additionalProperties": False,
                },
            },
        ]

    def list_wave_episodes(self) -> dict[str, Any]:
        rows = []
        for r in self.wave_results:
            rows.append(
                {
                    "source_id": r.get("source_id"),
                    "seed": r.get("seed"),
                    "stage_tag": r.get("stage_tag", "adaptive"),
                    "task_language": r.get("task_language", ""),
                    "status": r.get("status", "completed"),
                    "success": bool(r.get("success")),
                    "clean_banked": bool(r.get("clean_banked")),
                    "wake_step": r.get("wake_step"),
                    "wake_reasons": r.get("wake_reasons", []),
                    "selected_f_idx": r.get("selected_f_idx"),
                    "s0_step": r.get("s0_step"),
                    "anchor_chain": r.get("anchor_chain", []),
                    "segment_kinds": r.get("segment_kinds", []),
                    "abandoned_anchors": r.get("abandoned_anchors", []),
                    "attempt_count": r.get("attempt_count", 0),
                    "rewind_ops_count": r.get("rewind_ops_count", 0),
                    "substep_commits_count": r.get("substep_commits_count", 0),
                    "return_inspections": r.get("return_inspections", 0),
                    "return_executions": r.get("return_executions", 0),
                    "return_succeeded": bool(r.get("return_succeeded", False)),
                    "skills_reused_in_ep": r.get("skills_reused_in_ep", []),
                    "playbook_health_reports": r.get("playbook_health_reports", []),
                    "total_exported_steps": r.get("total_exported_steps", 0),
                    "stop_reason": r.get("stop_reason"),
                }
            )
        out = {
            "task": self.task,
            "student_policy_version": self.student_policy_version,
            "wave_index": self.wave_index,
            "episodes_count": len(rows),
            "verified_rescues_count": sum(1 for x in rows if x["clean_banked"]),
            "episodes": rows,
        }
        assert_no_privileged_leak(out)
        return out

    def _validate_source_id(self, source_id: str) -> str:
        sid = str(source_id).strip()
        if not sid or "/" in sid or "\\" in sid or ".." in sid:
            raise ValueError(f"Invalid `source_id` {source_id!r}")
        return sid

    def read_episode_trace(
        self,
        source_id: str,
        section: str = "decisions",
        start: int = 0,
        limit: int = 40,
    ) -> dict[str, Any]:
        if not isinstance(start, int) or start < 0 or not isinstance(limit, int) or limit < 1:
            raise ValueError("`start` must be >= 0 and `limit` must be >= 1")
        sid = self._validate_source_id(source_id)
        limit = min(int(limit), 80)
        ep_dir = self.run_dir / "episodes" / sid / "execution"
        if not ep_dir.is_dir():
            raise ValueError(f"Episode execution directory not found for {source_id!r}")

        if section == "decisions":
            sum_path = ep_dir / "autorescue_v3_summary.json"
            if not sum_path.is_file():
                raise ValueError(f"Missing summary for {source_id!r}")
            raw = json.loads(sum_path.read_text(encoding="utf-8"))
            out = {
                "source_id": sid,
                "stage_tag": raw.get("stage_tag"),
                "status": raw.get("status"),
                "s0_step": raw.get("s0_step"),
                "wake_step": raw.get("wake_step"),
                "wake_reasons": raw.get("wake_reasons"),
                "anchor_chain": raw.get("anchor_chain"),
                "abandoned_anchors": raw.get("abandoned_anchors"),
                "memory_ops_log": raw.get("memory_ops_log", []),
                "attempt_cleanliness_history": raw.get("attempt_cleanliness_history", []),
                "episodic_notes_in_ep": raw.get("episodic_notes_in_ep", []),
                "playbook_health_reports": raw.get("playbook_health_reports", []),
                "skills_reused_in_ep": raw.get("skills_reused_in_ep", []),
            }
            assert_no_privileged_leak(out)
            return out

        if section == "programs":
            prog_dir = ep_dir / "programs"
            progs = []
            if prog_dir.is_dir():
                for p in sorted(prog_dir.glob("*.json"))[start : start + limit]:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    src_lines = str(obj.get("source", "")).splitlines()
                    progs.append(
                        {
                            "version": obj.get("version", p.stem),
                            "name": obj.get("name", ""),
                            "source": "\n".join(src_lines[:220]),
                            "tail_source": "\n".join(src_lines[-35:]),
                        }
                    )
            out = {"source_id": sid, "programs": progs}
            assert_no_privileged_leak(out)
            return out

        if section == "actions":
            log_path = ep_dir / "agent_log.jsonl"
            if not log_path.is_file():
                return {"source_id": sid, "total": 0, "start": start, "rows": []}
            external_rows = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("internal_program_call"):
                    continue
                res = row.get("result") or {}
                fdata = res.get("data") if isinstance(res.get("data"), dict) else {}
                external_rows.append(
                    {
                        "call": row.get("call"),
                        "tool": row.get("tool"),
                        "arguments": row.get("arguments"),
                        "ok": bool(res.get("ok")),
                        "error": res.get("error"),
                        "feedback": {
                            k: v for k, v in fdata.items() if k in _PUBLIC_ACTION_FEEDBACK_KEYS
                        },
                    }
                )
            out = {
                "source_id": sid,
                "total": len(external_rows),
                "start": start,
                "rows": external_rows[start : start + limit],
            }
            assert_no_privileged_leak(out)
            return out

        raise ValueError(f"Unknown section {section!r}; choose 'decisions', 'actions', or 'programs'")

    def inspect_episode_visuals(
        self,
        source_id: str,
        max_attempt_strips: int = 2,
    ) -> dict[str, Any]:
        """Return multimodal visual evidence (`call_head_5frame_filmstrip.png` + `attempt_strips/*.png`)."""
        sid = self._validate_source_id(source_id)
        ep_root = self.run_dir / "episodes" / sid
        if not ep_root.is_dir():
            raise ValueError(f"Episode directory not found for {source_id!r}")

        png_paths: list[str] = []
        labels: list[str] = []
        film_p = ep_root / "call_head" / "call_head_5frame_filmstrip.png"
        if film_p.is_file():
            png_paths.append(str(film_p))
            labels.append("call_head_5frame_filmstrip")

        strips_dir = ep_root / "execution" / "attempt_strips"
        cap = max(0, min(4, int(max_attempt_strips)))
        if strips_dir.is_dir() and cap > 0:
            for sp in sorted(strips_dir.glob("attempt_*.png"))[-cap:]:
                png_paths.append(str(sp))
                labels.append(sp.stem)

        ret_dir = ep_root / "execution" / "return_cards"
        if ret_dir.is_dir() and len(png_paths) < 4:
            for rp in sorted(ret_dir.glob("*.png"))[-1:]:
                png_paths.append(str(rp))
                labels.append(f"return_card:{rp.stem}")

        req_p = ep_root / "request.json"
        req_meta = json.loads(req_p.read_text(encoding="utf-8")) if req_p.is_file() else {}
        out = {
            "source_id": sid,
            "task_language": req_meta.get("task_language", ""),
            "wake_step": req_meta.get("wake_step"),
            "default_s0_step": req_meta.get("default_s0_step"),
            "visual_panels_returned": labels,
            "_vision_png_paths": png_paths,
        }
        assert_no_privileged_leak({k: v for k, v in out.items() if k != "_vision_png_paths"})
        return out

    def read_base_primitives(self, include_full_source: bool = True) -> dict[str, Any]:
        """Expose exact `RAW_BASE_PRIMITIVES_PY` signatures, return schemas, and full source to Coach."""
        out: dict[str, Any] = {
            "primitive_names": list(BASE_PRIMITIVE_NAMES),
            "return_schemas": dict(BASE_PRIMITIVES_RETURN_SCHEMAS),
        }
        if include_full_source:
            out["raw_base_primitives_py"] = RAW_BASE_PRIMITIVES_PY.strip()
        assert_no_privileged_leak(out)
        return out

    def extract_contrastive_rewind_pairs(self, max_pairs: int = 8) -> dict[str, Any]:
        """Extract `(Anchor S_k: Rewound Failed Stage  -->  Committed Winning Stage)` pairs from `RewindTree` logs."""
        cap = max(1, min(16, int(max_pairs)))
        pairs: list[dict[str, Any]] = []
        failed_stagnant_patterns: list[dict[str, Any]] = []

        for r in self.wave_results:
            sid = str(r.get("source_id") or "").strip()
            if not sid:
                continue
            ep_dir = self.run_dir / "episodes" / sid / "execution"
            log_path = ep_dir / "agent_log.jsonl"
            sum_path = ep_dir / "autorescue_v3_summary.json"
            if not log_path.is_file():
                continue

            ep_succeeded = bool(r.get("clean_banked")) or bool(r.get("success"))
            winning_chain = (
                set(
                    (json.loads(sum_path.read_text(encoding="utf-8")).get("anchor_chain") or [])
                    if sum_path.is_file()
                    else (r.get("anchor_chain") or [])
                )
                if ep_succeeded
                else set()
            )
            prog_map: dict[Any, str] = {}
            prog_dir = ep_dir / "programs"
            if prog_dir.is_dir():
                for pf in sorted(prog_dir.glob("*.json")):
                    pobj = json.loads(pf.read_text(encoding="utf-8"))
                    ver = pobj.get("version", pf.stem)
                    src_txt = "\n".join(str(pobj.get("source", "")).splitlines()[:120])
                    prog_map[ver] = src_txt
                    prog_map[str(ver)] = src_txt

            cur_anchor = "S_0"
            anchor_open_map: dict[str, float] = {}
            pending_run: dict[str, Any] | None = None
            attempts_by_anchor: dict[str, list[dict[str, Any]]] = {}

            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("internal_program_call"):
                    continue
                tname = row.get("tool")
                args = row.get("arguments") or {}
                res = row.get("result") or {}
                fdata = res.get("data") if isinstance(res.get("data"), dict) else {}

                if tname == "define_program":
                    ver_def = fdata.get("version") or args.get("version")
                    src_def = str(args.get("source") or "").strip()
                    if ver_def is not None and src_def:
                        src_clip = "\n".join(src_def.splitlines()[:120])
                        prog_map[ver_def] = src_clip
                        prog_map[str(ver_def)] = src_clip

                elif tname in ("run_feedback_program", "run_program"):
                    if pending_run is not None:
                        # Flush previous 0-step/exception attempt that did not require decide_rewind
                        attempts_by_anchor.setdefault(pending_run["anchor_before"], []).append(
                            {
                                **pending_run,
                                "decision_op": "PROGRAM_ERROR_OR_ZERO_STEPS",
                                "anchor_after": cur_anchor,
                                "on_winning_spine": False,
                            }
                        )
                        pending_run = None

                    ver = args.get("version") or fdata.get("version")
                    inline_src = str(args.get("source") or "").strip()
                    resolved_src = (
                        "\n".join(inline_src.splitlines()[:120])
                        if inline_src
                        else prog_map.get(ver, prog_map.get(str(ver), ""))
                    )
                    clean_d = fdata.get("cleanliness") if isinstance(fdata.get("cleanliness"), dict) else {}
                    prog_res_d = fdata.get("result")
                    post_st_d = fdata.get("post_state") if isinstance(fdata.get("post_state"), dict) else {}
                    end_open_m = None
                    if isinstance(prog_res_d, dict) and prog_res_d.get("finger_opening_m") is not None:
                        end_open_m = float(prog_res_d["finger_opening_m"])
                    elif isinstance(post_st_d, dict) and post_st_d.get("opening_m") is not None:
                        end_open_m = float(post_st_d["opening_m"])
                    err_msg = res.get("error") or fdata.get("error")
                    exec_st = int(fdata.get("executed_steps", 0) or 0)
                    d_prog = round(
                        float(fdata.get("end_progress", 0.0) or 0.0) - float(fdata.get("start_progress", 0.0) or 0.0),
                        4,
                    )
                    idle_st = int(clean_d.get("idle_stall_steps", 0) or 0)
                    empty_st = int(clean_d.get("empty_pinch_steps", 0) or 0)
                    open_trace_est = (
                        [anchor_open_map[cur_anchor], anchor_open_map[cur_anchor], anchor_open_map[cur_anchor], end_open_m, end_open_m, end_open_m]
                        if (cur_anchor in anchor_open_map and end_open_m is not None)
                        else None
                    )
                    if isinstance(fdata.get("symptoms"), list):
                        att_syms = [str(s) for s in fdata["symptoms"] if s]
                    elif bool(fdata.get("task_success")):
                        att_syms = []
                    else:
                        prog_avail = (
                            bool(fdata["progress_available"])
                            if "progress_available" in fdata
                            else (
                                float(fdata.get("start_progress", 0.0) or 0.0) != 0.0
                                or float(fdata.get("end_progress", 0.0) or 0.0) != 0.0
                            )
                        )
                        att_syms = classify_attempt_symptoms(
                            opening_trace_m=open_trace_est,
                            end_opening_m=end_open_m,
                            empty_pinch_steps=empty_st,
                            idle_stall_steps=idle_st,
                            delta_progress=d_prog,
                            executed_steps=exec_st,
                            stage_result=prog_res_d,
                            progress_available=prog_avail,
                            net_disp_m=clean_d.get("net_disp_m"),
                            total_rot_deg=clean_d.get("total_rot_deg"),
                        )
                    run_info = {
                        "anchor_before": cur_anchor,
                        "version": ver or args.get("name") or "inline_stage",
                        "source": resolved_src,
                        "ok": bool(res.get("ok")) and bool(fdata.get("program_ok", res.get("ok"))),
                        "error": err_msg,
                        "executed_steps": exec_st,
                        "task_success": bool(fdata.get("task_success")),
                        "delta_progress": d_prog,
                        "idle_stall_steps": idle_st,
                        "empty_pinch_steps": empty_st,
                        "end_open_m": end_open_m,
                        "symptoms": att_syms,
                    }
                    if run_info["task_success"]:
                        comm_anc = str(fdata.get("committed_anchor_id") or cur_anchor)
                        attempts_by_anchor.setdefault(cur_anchor, []).append(
                            {
                                **run_info,
                                "decision_op": "AUTO_COMMIT_TASK_SUCCESS",
                                "anchor_after": comm_anc,
                                "on_winning_spine": True,
                            }
                        )
                        cur_anchor = comm_anc
                    elif run_info["executed_steps"] == 0:
                        attempts_by_anchor.setdefault(cur_anchor, []).append(
                            {
                                **run_info,
                                "decision_op": "PROGRAM_ERROR_OR_ZERO_STEPS",
                                "anchor_after": cur_anchor,
                                "on_winning_spine": False,
                            }
                        )
                    else:
                        pending_run = run_info

                elif tname in ("decide_rewind", "rewind_or_commit"):
                    op = str(fdata.get("op") or args.get("op") or "")
                    new_anchor = str(fdata.get("active_anchor_id") or cur_anchor)
                    if pending_run is not None:
                        if op in ("COMMIT_END", "COMMIT_SUBSTEP") and pending_run.get("end_open_m") is not None:
                            anchor_open_map[new_anchor] = float(pending_run["end_open_m"])
                        rec_att = {
                            **pending_run,
                            "decision_op": op,
                            "anchor_after": new_anchor,
                            "on_winning_spine": (
                                op in ("COMMIT_END", "COMMIT_SUBSTEP")
                                and (new_anchor in winning_chain or bool(pending_run.get("task_success")))
                            ),
                        }
                        attempts_by_anchor.setdefault(pending_run["anchor_before"], []).append(rec_att)
                        pending_run = None
                    cur_anchor = new_anchor

                elif tname == "execute_vla_return":
                    if fdata.get("committed_anchor_id"):
                        cur_anchor = str(fdata["committed_anchor_id"])
                    elif fdata.get("restored_anchor_id"):
                        cur_anchor = str(fdata["restored_anchor_id"])

            if pending_run is not None:
                attempts_by_anchor.setdefault(pending_run["anchor_before"], []).append(
                    {
                        **pending_run,
                        "decision_op": "UNDECIDED_AT_EPISODE_END",
                        "anchor_after": cur_anchor,
                        "on_winning_spine": False,
                    }
                )
                pending_run = None

            for anc_id, att_list in attempts_by_anchor.items():
                losers = [a for a in att_list if not a["on_winning_spine"]]
                winners = [a for a in att_list if a["on_winning_spine"]]
                if losers and winners and len(pairs) < cap:
                    bad = losers[0]
                    good = winners[-1]
                    all_loser_syms = sorted({sym for a in losers for sym in (a.get("symptoms") or [])})
                    pairs.append(
                        {
                            "source_id": sid,
                            "anchor_id": anc_id,
                            "failed_retries_before_win": len(losers),
                            "observed_symptoms": all_loser_syms,
                            "rewound_attempt": {
                                "version": bad["version"],
                                "decision_op": bad["decision_op"],
                                "error": bad["error"],
                                "executed_steps": bad["executed_steps"],
                                "delta_progress": bad["delta_progress"],
                                "idle_stall_steps": bad["idle_stall_steps"],
                                "empty_pinch_steps": bad["empty_pinch_steps"],
                                "symptoms": list(bad.get("symptoms") or []),
                                "source": bad["source"],
                            },
                            "winning_attempt": {
                                "version": good["version"],
                                "decision_op": good["decision_op"],
                                "executed_steps": good["executed_steps"],
                                "delta_progress": good["delta_progress"],
                                "task_success": good["task_success"],
                                "source": good["source"],
                            },
                        }
                    )
                elif losers and not winners and not bool(r.get("clean_banked")) and len(failed_stagnant_patterns) < 10:
                    bad = losers[-1]
                    all_loser_syms = sorted({sym for a in losers for sym in (a.get("symptoms") or [])})
                    failed_stagnant_patterns.append(
                        {
                            "source_id": sid,
                            "anchor_id": anc_id,
                            "repeated_attempts": len(losers),
                            "observed_symptoms": all_loser_syms,
                            "decision_ops": [x["decision_op"] for x in losers[-4:]],
                            "last_error": bad["error"],
                            "idle_stall_steps": bad["idle_stall_steps"],
                            "empty_pinch_steps": bad["empty_pinch_steps"],
                            "delta_progress": bad["delta_progress"],
                            "first_failed_source": losers[0]["source"],
                            "last_source": bad["source"],
                        }
                    )

        symptom_freq: dict[str, int] = {}
        for p_item in pairs:
            for s_tag in p_item.get("observed_symptoms") or []:
                symptom_freq[s_tag] = symptom_freq.get(s_tag, 0) + 1
        for u_item in failed_stagnant_patterns:
            for s_tag in u_item.get("observed_symptoms") or []:
                symptom_freq[s_tag] = symptom_freq.get(s_tag, 0) + 1

        out = {
            "task": self.task,
            "wave_index": self.wave_index,
            "symptom_frequency_summary": dict(sorted(symptom_freq.items(), key=lambda kv: -kv[1])),
            "contrastive_pairs_count": len(pairs),
            "contrastive_pairs": pairs,
            "unrescued_anchor_bottlenecks": failed_stagnant_patterns,
        }
        assert_no_privileged_leak(out)
        return out

    def read_current_playbook(self) -> dict[str, Any]:
        promoted_skills = self.inner_store.resolve_active_skills(self.task, include_candidates=False)
        active_specialists = self.inner_store.list_specialist_skills(self.task, include_retired=False)
        promoted_hints = self.inner_store.resolve_active_dispatch_hints(
            self.task, include_candidates=False
        )
        active_pb = self.inner_store.resolve_active_playbook(self.task, include_candidates=False)
        recal_refs = self.inner_store.list_recalibration_references(self.task)
        health_tail = self.inner_store.read_playbook_health_reports(self.task)[-12:]
        ledger_tail = self.inner_store.read_coach_ledger()[-10:]
        out = {
            "task": self.task,
            "student_policy_version": self.student_policy_version,
            "max_active_skills": self.inner_store.MAX_ACTIVE_SKILLS_PER_TASK,
            "max_dispatch_bullets": self.inner_store.MAX_DISPATCH_BULLETS,
            "max_dispatch_tokens": self.inner_store.MAX_DISPATCH_TOKENS,
            "max_playbook_bullets_per_node": self.inner_store.MAX_PLAYBOOK_BULLETS_PER_NODE,
            "max_playbook_words": self.inner_store.MAX_PLAYBOOK_WORDS,
            "max_playbook_chars": self.inner_store.MAX_PLAYBOOK_CHARS,
            "primitive_return_schemas": dict(BASE_PRIMITIVES_RETURN_SCHEMAS),
            "promoted_rescue_skills": [
                {
                    "id": s.get("id"),
                    "name": s["name"],
                    "description": s["description"],
                    "source": s["source"],
                    "verified_in_wave": s.get("verified_in_wave"),
                }
                for s in promoted_skills
            ],
            "active_specialist_skills": [
                {
                    "id": s.get("id"),
                    "name": s["name"],
                    "skill_kind": str(s.get("skill_kind") or ("code" if str(s.get("source") or "").strip() else "strategy")),
                    "scope": str(s.get("scope") or ("cross_task" if s.get("task") == "*" else "task_probation")),
                    "task": s.get("task"),
                    "origin_task": s.get("origin_task") or s.get("task"),
                    "author": s.get("author"),
                    "status": s.get("status"),
                    "trigger_symptoms": canonicalize_symptom_tags(s.get("trigger_symptoms") or []),
                    "preconditions": self.inner_store.validate_skill_preconditions(s.get("preconditions")),
                    "use_when": str(s.get("use_when") or ""),
                    "avoid_when": str(s.get("avoid_when") or ""),
                    "guidance": str(s.get("guidance") or ""),
                    "suppressed_tasks": list(s.get("suppressed_tasks") or []),
                    "description": s["description"],
                    "source": s.get("source", ""),
                    "stats": dict(s.get("stats") or {}),
                    "current_task_stats": dict(((s.get("stats") or {}).get("by_task") or {}).get(self.task, {})),
                    "verified_snapshots": [
                        {
                            "task": str(sn.get("task") or ""),
                            "source_id": str(sn.get("source_id") or ""),
                            "replay_to": str(sn.get("replay_to") or "S_0"),
                            "available": self._is_snapshot_reachable(sn),
                            **(
                                {"runtime_context": dict(sn["runtime_context"])}
                                if isinstance(sn.get("runtime_context"), dict)
                                else {}
                            ),
                        }
                        for sn in (s.get("verified_snapshots") or [])
                    ],
                }
                for s in active_specialists
            ],
            "mismatched_cross_task_skills": [
                {
                    "name": s["name"],
                    "skill_kind": str(s.get("skill_kind") or ("code" if str(s.get("source") or "").strip() else "strategy")),
                    "trigger_symptoms": canonicalize_symptom_tags(s.get("trigger_symptoms") or []),
                    "preconditions": self.inner_store.validate_skill_preconditions(s.get("preconditions")),
                    "use_when": str(s.get("use_when") or ""),
                    "avoid_when": str(s.get("avoid_when") or ""),
                    "global_stage_advances": int((s.get("stats") or {}).get("stage_advances", 0) or 0),
                    "current_task_invocations": int(
                        (((s.get("stats") or {}).get("by_task") or {}).get(self.task) or {}).get("invocations", 0) or 0
                    ),
                    "current_task_advances": int(
                        (((s.get("stats") or {}).get("by_task") or {}).get(self.task) or {}).get("stage_advances", 0) or 0
                    ),
                    "suppressed_on_current_task": self.task in (s.get("suppressed_tasks") or []),
                    "recommended_action": "Refine trigger_symptoms, preconditions, or use_when/avoid_when via `trigger_refinements` instead of retiring or duplicating.",
                }
                for s in active_specialists
                if s.get("task") == "*"
                and int((s.get("stats") or {}).get("stage_advances", 0) or 0) > 0
                and (
                    self.task in (s.get("suppressed_tasks") or [])
                    or (
                        int((((s.get("stats") or {}).get("by_task") or {}).get(self.task) or {}).get("invocations", 0) or 0) >= 2
                        and int((((s.get("stats") or {}).get("by_task") or {}).get(self.task) or {}).get("stage_advances", 0) or 0) == 0
                    )
                )
            ],
            "promoted_dispatch_hints": (
                {
                    "id": promoted_hints["id"],
                    "bullets": promoted_hints["bullets"],
                    "call_contract": promoted_hints.get("call_contract", []),
                    "rescue_contract": promoted_hints.get("rescue_contract", []),
                    "rewind_contract": promoted_hints.get("rewind_contract", []),
                    "return_contract": promoted_hints.get("return_contract", []),
                    "student_policy_version": promoted_hints.get("student_policy_version"),
                    "estimated_tokens": promoted_hints.get("estimated_tokens"),
                    "verified_in_wave": promoted_hints.get("verified_in_wave"),
                }
                if promoted_hints
                else None
            ),
            "active_playbook": {
                "playbook_sha256": active_pb["playbook_sha256"],
                "frozen": active_pb["frozen"],
                "call_contract": active_pb["call_contract"],
                "rescue_contract": active_pb.get("rescue_contract", []),
                "rewind_contract": active_pb["rewind_contract"],
                "return_contract": active_pb["return_contract"],
                "student_policy_version": active_pb["student_policy_version"],
            },
            "recalibration_references": [
                {
                    "id": r["id"],
                    "student_policy_version": r.get("student_policy_version"),
                    "call_contract": r.get("call_contract", []),
                    "return_contract": r.get("return_contract", []),
                }
                for r in recal_refs
            ],
            "health_reports_summary": health_tail,
            "recent_coach_events": ledger_tail,
        }
        assert_no_privileged_leak(out)
        return out

    @staticmethod
    def _evaluate_dry_run_empirical_pass(res: dict[str, Any]) -> tuple[bool, str]:
        """Empirical admission gate for snapshot dry-runs: reject syntax-only, zero-step, or failed-contact runs."""
        if not bool(res.get("program_ok")):
            return False, "program_error"
        if bool(res.get("task_success")):
            return True, "task_success"
        exec_steps = int(res.get("executed_steps", 0) or 0)
        if exec_steps < 6:
            return False, f"insufficient_executed_steps({exec_steps}<6)"
        verdict = TrajectoryCleanlinessScorer.extract_stage_assertion_verdict(res.get("result"))
        if verdict is not None:
            v_ok = verdict.get("assertion_passed")
            v_str = str(verdict.get("contact_verdict") or "").upper()
            if v_ok is False or v_str in {"SLIPPED_OR_AIR", "EMPTY_PINCH", "STALLED", "FAILED_ASSERTION"}:
                return False, f"assertion_failed({v_str or 'FAILED_ASSERTION'})"
        clean = res.get("cleanliness")
        if isinstance(clean, dict):
            if clean.get("allow_commit_end") is False:
                return False, "cleanliness_blocked_stall_or_no_gain"
            verdict_passed = bool(verdict is not None and verdict.get("assertion_passed") is True)
            net_disp = clean.get("net_disp_m")
            rot_deg = clean.get("total_rot_deg")
            if not verdict_passed and isinstance(net_disp, (int, float)):
                rot_val = float(rot_deg) if isinstance(rot_deg, (int, float)) else 0.0
                if float(net_disp) < 0.008 and rot_val < 3.0:
                    return (
                        False,
                        f"negligible_physical_motion(net_disp_m={float(net_disp):.4f},rot_deg={rot_val:.1f})",
                    )
        return True, "empirical_physical_pass"

    def dry_run_on_snapshot(
        self,
        source_id: str,
        test_code: str,
        skill_name: str | None = None,
        skill_source: str | None = None,
        max_steps: int = 90,
        replay_to: str = "S_0",
    ) -> dict[str, Any]:
        """Run candidate Python skill / stage snippet on an archived `S_0` or `tip` physics snapshot (0 Teacher Tokens)."""
        sid = self._validate_source_id(source_id)
        prior_tasks = {
            str(sn.get("task"))
            for sp in self.inner_store.list_specialist_skills(self.task, include_retired=False)
            for sn in (sp.get("verified_snapshots") or [])
            if str(sn.get("task") or "") and str(sn.get("task")) != self.task and self._is_snapshot_reachable(sn)
        }
        max_dry_runs = min(14, 8 + 2 * len(prior_tasks))
        if len(self.dry_run_history) >= max_dry_runs:
            raise ValueError(
                f"Dry-run budget ({max_dry_runs} per Coach session) reached; finalize `propose_wave_update` now"
            )
        active_skills = [
            s
            for s in (
                self.inner_store.resolve_active_skills(self.task, include_candidates=False)
                + self.inner_store.list_specialist_skills(self.task, include_retired=False)
            )
            if str(s.get("source") or "").strip()
        ]

        eff_run_dir = self.run_dir
        eff_task = self.task
        eff_replay = str(replay_to or "S_0")
        wave_sids = {str(r.get("source_id") or "") for r in self.wave_results}
        if sid not in wave_sids and not (self.run_dir / "episodes" / sid).is_dir():
            reg_snap = self._resolve_regression_snapshot(sid)
            if reg_snap is not None:
                eff_run_dir = Path(reg_snap["run_dir"]).resolve()
                eff_task = reg_snap["task"]
                if not replay_to:
                    eff_replay = reg_snap["replay_to"]

        validated_cand: dict[str, Any] | None = None
        if skill_source is not None:
            inferred_name = (skill_name or "").strip()
            if not inferred_name:
                for ln in str(skill_source).splitlines():
                    ls = ln.strip()
                    if ls.startswith("def ") and "(" in ls:
                        inferred_name = ls[4 : ls.index("(")].strip()
                        break
            validated_cand = self.inner_store.validate_skill_candidate(
                name=inferred_name,
                source=str(skill_source),
                description="Dry-run candidate validation",
                task=self.task,
                enforce_noun_blind=self.enforce_noun_blind,
            )

        runner = self.snapshot_dry_runner or execute_snapshot_dry_run
        run_kwargs: dict[str, Any] = {
            "run_dir": eff_run_dir,
            "task": eff_task,
            "source_id": sid,
            "test_code": str(test_code),
            "skill_name": validated_cand["name"] if validated_cand else skill_name,
            "skill_source": validated_cand["source"] if validated_cand else skill_source,
            "registered_skills": active_skills,
            "max_steps": max(10, min(220, int(max_steps))),
        }
        if runner is execute_snapshot_dry_run:
            run_kwargs["replay_to"] = eff_replay
            run_kwargs["backend_cache"] = self._dry_run_backend_cache
            if self.dry_runs_dir is not None:
                run_kwargs["out_dir"] = self.dry_runs_dir
        res = runner(**run_kwargs)
        emp_ok, emp_reason = self._evaluate_dry_run_empirical_pass(res)
        res = {
            **dict(res),
            "empirical_gate_passed": emp_ok,
            "empirical_gate_reason": emp_reason,
        }
        if validated_cand is not None and emp_ok:
            sha = validated_cand["sha256"]
            self._verified_dry_run_skill_shas.add(sha)
            self._verified_dry_run_sources_by_sha.setdefault(sha, set()).add(sid)
            snap_entry: dict[str, Any] = {
                "task": eff_task,
                "source_id": sid,
                "run_dir": str(eff_run_dir),
                "replay_to": eff_replay,
                "symptoms": canonicalize_symptom_tags([str(s) for s in (res.get("symptoms") or []) if s]),
                "task_success": bool(res.get("task_success")),
            }
            if isinstance(res.get("pre_runtime_context"), dict):
                snap_entry["runtime_context"] = dict(res["pre_runtime_context"])
            self._verified_dry_run_records_by_sha.setdefault(sha, {})[sid] = snap_entry

        self.dry_run_history.append(
            {
                "task": eff_task,
                "source_id": sid,
                "replay_to": eff_replay,
                "skill_name": validated_cand["name"] if validated_cand else skill_name,
                "program_ok": bool(res.get("program_ok")),
                "empirical_gate_passed": emp_ok,
                "empirical_gate_reason": emp_reason,
                "error": res.get("error"),
                "executed_steps": res.get("executed_steps", 0),
                "task_success": bool(res.get("task_success")),
                "symptoms": [str(s) for s in (res.get("symptoms") or []) if s],
                "post_gripper_state": res.get("post_gripper_state"),
                "cleanliness": res.get("cleanliness"),
                "result": res.get("result"),
            }
        )
        return res

    def propose_wave_update(
        self,
        rationale: str,
        specialist_skills: list[dict[str, Any]] | None = None,
        trigger_refinements: list[dict[str, Any]] | None = None,
        retire_skills: list[str] | None = None,
        rescue_skill: dict[str, Any] | None = None,
        playbook_contracts: dict[str, Any] | None = None,
        dispatch_hints: list[str] | None = None,
        target_failed_seeds: list[int] | None = None,
        no_change: bool = False,
    ) -> dict[str, Any]:
        if self.proposal_attempts >= 4:
            raise ValueError("Maximum `propose_wave_update` revision attempts (4) reached")
        if not isinstance(rationale, str) or len(rationale.strip()) < 8:
            raise ValueError("`rationale` must be a non-empty explanation (>= 8 chars)")

        evidence_eps = [
            str(r.get("source_id", f"{self.task}_s{r.get('seed')}")) for r in self.wave_results
        ]
        cleaned_retire_skills = [
            str(n).strip() for n in (retire_skills or []) if str(n).strip()
        ]
        if len(cleaned_retire_skills) > 4:
            raise ValueError("Retire at most 4 `retire_skills` per wave")
        cleaned_refinements: list[dict[str, Any]] = [
            dict(item) for item in (trigger_refinements or []) if isinstance(item, dict)
        ]
        if len(cleaned_refinements) > 4:
            raise ValueError("Refine at most 4 `trigger_refinements` per wave")
        if no_change:
            if (
                specialist_skills is not None
                or cleaned_refinements
                or cleaned_retire_skills
                or rescue_skill is not None
                or playbook_contracts is not None
                or dispatch_hints is not None
            ):
                raise ValueError(
                    "When `no_change=True`, omit `specialist_skills`, `trigger_refinements`, `retire_skills`, `rescue_skill`, `playbook_contracts`, and `dispatch_hints`"
                )
            self.proposal_attempts += 1
            self.proposal = {
                "no_change": True,
                "rationale": rationale.strip()[:500],
                "registered_specialist_skills": [],
                "refined_specialist_triggers": [],
                "retired_specialist_skills": [],
                "staged_rescue_skill": None,
                "staged_dispatch_hints": None,
                "staged_playbook_contracts": None,
                "target_failed_seeds": [],
                "dry_runs_executed": len(self.dry_run_history),
            }
            return self.proposal

        if self.specialist_mode and (playbook_contracts is not None or dispatch_hints is not None):
            raise ValueError(
                "Global `playbook_contracts` and `dispatch_hints` are disabled in `specialist_mode` "
                "(Attempt #1 stays 100% pure base). Submit `specialist_skills=[...]`, `trigger_refinements=[...]`, and/or `retire_skills=[...]` instead!"
            )

        spec_inputs: list[dict[str, Any]] = list(specialist_skills or [])
        if self.specialist_mode and rescue_skill is not None and not spec_inputs:
            if not rescue_skill.get("trigger_symptoms"):
                raise ValueError(
                    "In `specialist_mode`, each proposed skill must specify `trigger_symptoms` "
                    f"(1..3 tags from {sorted(CANONICAL_SYMPTOM_TAGS)})"
                )
            spec_inputs = [rescue_skill]
            rescue_skill = None

        if playbook_contracts is not None and dispatch_hints is not None:
            raise ValueError(
                "Pass either structured `playbook_contracts` OR legacy `dispatch_hints`, not both"
            )
        if (
            not spec_inputs
            and not cleaned_refinements
            and not cleaned_retire_skills
            and rescue_skill is None
            and playbook_contracts is None
            and dispatch_hints is None
        ):
            raise ValueError(
                "Provide `specialist_skills`, `trigger_refinements`, `retire_skills` (or `rescue_skill` / `playbook_contracts` in legacy mode), or pass `no_change=True`"
            )

        cleaned_target_seeds: list[int] = []
        if target_failed_seeds is not None:
            if not isinstance(target_failed_seeds, list) or len(target_failed_seeds) > 4:
                raise ValueError("`target_failed_seeds` must be a list of <= 4 integer seeds")
            for raw_s in target_failed_seeds:
                if isinstance(raw_s, bool) or not isinstance(raw_s, int):
                    raise ValueError(f"`target_failed_seeds` entries must be integers, got {raw_s!r}")
                if raw_s not in cleaned_target_seeds:
                    cleaned_target_seeds.append(int(raw_s))

        if self.inner_store.is_playbook_frozen(self.task):
            raise RuntimeError(f"Playbook for task {self.task!r} is SHA-256 frozen and cannot accept updates")

        current_promoted_skills = self.inner_store.resolve_active_skills(
            self.task, include_candidates=False
        )
        has_verified_rescue = any(bool(r.get("clean_banked")) for r in self.wave_results)
        if (
            self.require_skill_when_empty
            and len(current_promoted_skills) == 0
            and len(self.inner_store.list_specialist_skills(self.task, include_retired=False)) == 0
            and has_verified_rescue
            and rescue_skill is None
            and not spec_inputs
        ):
            raise ValueError(
                f"Task {self.task!r} currently has 0 promoted Python rescue skills while verified rescue(s) exist in this wave. "
                "Include a concise, reusable `rescue_skill` alongside your contracts!"
            )

        projected_skill_descs = [s["description"] for s in current_promoted_skills]
        validated_sk: dict[str, Any] | None = None
        if rescue_skill is not None:
            validated_sk = self.inner_store.validate_skill_candidate(
                name=str(rescue_skill["name"]),
                source=str(rescue_skill["source"]),
                description=str(rescue_skill["description"]),
                task=self.task,
                supersedes=rescue_skill.get("supersedes"),
                enforce_noun_blind=self.enforce_noun_blind,
            )
            if (
                self.require_dry_run_for_skill
                and validated_sk["sha256"] not in self._verified_dry_run_skill_shas
            ):
                raise ValueError(
                    f"Candidate skill {validated_sk['name']!r} has NOT been tested via `dry_run_on_snapshot` yet! "
                    "Call `dry_run_on_snapshot(source_id=..., skill_name=..., skill_source=..., test_code=...)` on a failed "
                    "episode snapshot and verify `program_ok=True` before calling `propose_wave_update`."
                )
            sup = validated_sk["supersedes"]
            if sup is None and any(s["name"] == validated_sk["name"] for s in current_promoted_skills):
                sup = validated_sk["name"]
            if sup is not None:
                if not any(s["name"] == sup or s.get("id") == sup for s in current_promoted_skills):
                    raise ValueError(
                        f"`supersedes={sup!r}` does not match any currently promoted skill "
                        f"({[s['name'] for s in current_promoted_skills]})"
                    )
                projected_skill_descs = [
                    s["description"]
                    for s in current_promoted_skills
                    if not (s["name"] == sup or s.get("id") == sup)
                ] + [validated_sk["description"]]
            elif len(current_promoted_skills) >= self.inner_store.MAX_ACTIVE_SKILLS_PER_TASK:
                raise ValueError(
                    f"Task {self.task!r} already has {self.inner_store.MAX_ACTIVE_SKILLS_PER_TASK} promoted skills "
                    f"({[s['name'] for s in current_promoted_skills]}); pass `supersedes` to replace one."
                )
            else:
                projected_skill_descs.append(validated_sk["description"])

        if playbook_contracts is not None:
            if not isinstance(playbook_contracts, dict):
                raise ValueError("`playbook_contracts` must be an object")
            self.inner_store.validate_playbook_contracts(
                task=self.task,
                call_contract=playbook_contracts.get("call_contract"),
                rescue_contract=playbook_contracts.get("rescue_contract"),
                rewind_contract=playbook_contracts.get("rewind_contract"),
                return_contract=playbook_contracts.get("return_contract"),
                student_policy_version=self.student_policy_version,
                extra_skill_descriptions=projected_skill_descs,
            )
        elif dispatch_hints is not None:
            self.inner_store.validate_dispatch_hints(list(dispatch_hints), task=self.task)

        registered_specs: list[dict[str, Any]] = []
        refined_triggers: list[dict[str, Any]] = []
        retired_specs: list[dict[str, Any]] = []
        active_specs = self.inner_store.list_specialist_skills(self.task, include_retired=False)
        if cleaned_retire_skills:
            proposed_names = (
                {str(sp.get("name", "")).strip() for sp in spec_inputs}
                | {str(sp.get("supersedes") or "").strip() for sp in spec_inputs}
                | {str(rf.get("name", "")).strip() for rf in cleaned_refinements}
            )
            overlap = sorted(set(cleaned_retire_skills) & proposed_names)
            if overlap:
                raise ValueError(
                    f"Skills {overlap!r} cannot appear in both `retire_skills` and `specialist_skills`/`trigger_refinements`"
                )
        # Validate trigger_refinements before mutating disk state (including precondition safety on pinned positive snapshots)
        if cleaned_refinements:
            active_by_key: dict[str, dict[str, Any]] = {}
            for sk in active_specs:
                active_by_key[str(sk["name"])] = sk
                if sk.get("id"):
                    active_by_key[str(sk["id"])] = sk
            for rf in cleaned_refinements:
                rname = str(rf.get("name") or "").strip()
                rrat = str(rf.get("rationale") or "").strip()
                if not rname or rname not in active_by_key:
                    raise ValueError(
                        f"`trigger_refinements` references unknown/inactive specialist skill {rname!r} "
                        f"(active={[s['name'] for s in active_specs]})"
                    )
                if len(rrat) < 4:
                    raise ValueError(f"`trigger_refinements` for {rname!r} requires a non-empty `rationale`")
                target_sk = active_by_key[rname]
                if rf.get("trigger_symptoms") is not None:
                    self.inner_store.validate_trigger_symptoms(list(rf["trigger_symptoms"]))
                if rf.get("preconditions") is not None:
                    new_precond = self.inner_store.validate_skill_preconditions(rf["preconditions"])
                    for snap in target_sk.get("verified_snapshots") or []:
                        snap_ctx = snap.get("runtime_context")
                        if isinstance(snap_ctx, dict) and not self.inner_store.evaluate_skill_preconditions(
                            new_precond, snap_ctx
                        ):
                            raise ValueError(
                                f"Trigger refinement precondition gate blocked updating {rname!r}: "
                                f"new preconditions {new_precond!r} would reject pinned positive snapshot "
                                f"{snap.get('task', '')}:{snap.get('source_id', '')} with runtime_context={snap_ctx!r}."
                            )
                sk_kind_rf = str(
                    target_sk.get("skill_kind")
                    or ("code" if str(target_sk.get("source") or "").strip() else "strategy")
                )
                self.inner_store._validate_agent_skill_texts(
                    skill_kind=sk_kind_rf,
                    use_when=target_sk.get("use_when", "") if rf.get("use_when") is None else str(rf["use_when"]),
                    avoid_when=target_sk.get("avoid_when", "") if rf.get("avoid_when") is None else str(rf["avoid_when"]),
                    guidance=target_sk.get("guidance", "") if rf.get("guidance") is None else str(rf["guidance"]),
                )

        if spec_inputs:
            if len(spec_inputs) > 2:
                raise ValueError("Propose at most 2 `specialist_skills` per wave")
            prepared_specs: list[dict[str, Any]] = []
            for sp_item in spec_inputs:
                raw_src = str(sp_item.get("source") or "")
                sk_kind = str(
                    sp_item.get("skill_kind") or ("code" if raw_src.strip() else "strategy")
                ).strip().lower()
                if sk_kind not in self.inner_store.VALID_SKILL_KINDS:
                    raise ValueError(
                        f"Invalid `skill_kind` {sk_kind!r}; expected one of {sorted(self.inner_store.VALID_SKILL_KINDS)}"
                    )
                cleaned_trigs = self.inner_store.validate_trigger_symptoms(list(sp_item.get("trigger_symptoms") or []))
                precond = self.inner_store.validate_skill_preconditions(sp_item.get("preconditions"))
                uw, aw, gd = self.inner_store._validate_agent_skill_texts(
                    skill_kind=sk_kind,
                    use_when=str(sp_item.get("use_when") or ""),
                    avoid_when=str(sp_item.get("avoid_when") or ""),
                    guidance=str(sp_item.get("guidance") or ""),
                )
                sup_raw = sp_item.get("supersedes")
                sup_target = sup_raw or (
                    str(sp_item["name"]) if any(s["name"] == str(sp_item["name"]) for s in active_specs) else None
                )
                prev_matches = (
                    [s for s in active_specs if s["name"] == sup_target or s.get("id") == sup_target]
                    if sup_target is not None
                    else []
                )
                supersedes_cross_task = any(p.get("task") == "*" for p in prev_matches)
                target_scope = "cross_task" if supersedes_cross_task else "task_probation"
                spec_task_scope = "*" if target_scope == "cross_task" else self.task

                sp_sha = ""
                if sk_kind == "code":
                    if not raw_src.strip():
                        raise ValueError(
                            f"Code specialist skill {sp_item.get('name')!r} must provide non-empty Python `source`"
                        )
                    v_sp = self.inner_store.validate_skill_candidate(
                        name=str(sp_item["name"]),
                        source=raw_src,
                        description=str(sp_item["description"]),
                        task=spec_task_scope,
                        supersedes=sup_raw,
                        enforce_noun_blind=self.enforce_noun_blind,
                    )
                    sp_sha = v_sp["sha256"]
                    if self.require_dry_run_for_skill:
                        verified_sids = self._verified_dry_run_sources_by_sha.get(sp_sha, set())
                        verified_recs = self._verified_dry_run_records_by_sha.get(sp_sha, {})
                        if sp_sha not in self._verified_dry_run_skill_shas or len(verified_sids) < self.min_dry_run_snapshots:
                            raise ValueError(
                                f"Specialist skill {v_sp['name']!r} has NOT been tested via `dry_run_on_snapshot` on enough distinct snapshots "
                                f"({len(verified_sids)}/{self.min_dry_run_snapshots} required empirical passes)! "
                                "Call `dry_run_on_snapshot(source_id=..., skill_name=..., skill_source=..., test_code=...)` on distinct failed/bottleneck "
                                "episode snapshots and verify empirical physical pass (`program_ok=True`, `executed_steps>=6`, no failed assertion/stall) before calling `propose_wave_update`."
                            )
                        # Empirical symptom non-recurrence gate: verified snapshots must NOT reproduce the skill's own target symptoms
                        trig_set = set(cleaned_trigs)
                        non_recurring_sids = [
                            sid_k
                            for sid_k, rec_v in verified_recs.items()
                            if not (trig_set & set(canonicalize_symptom_tags(rec_v.get("symptoms") or [])))
                        ]
                        if len(non_recurring_sids) < self.min_dry_run_snapshots:
                            repro = sorted(
                                {
                                    sym
                                    for rec_v in verified_recs.values()
                                    for sym in canonicalize_symptom_tags(rec_v.get("symptoms") or [])
                                    if sym in trig_set
                                }
                            )
                            raise ValueError(
                                f"Empirical admission gate blocked specialist skill {v_sp['name']!r}: "
                                f"dry-run reproduced its own target symptom(s) {repro!r} "
                                f"({len(non_recurring_sids)}/{self.min_dry_run_snapshots} symptom-free snapshots). "
                                "Fix the skill so it resolves the symptom in real physics before registering."
                            )
                        # Cross-task regression gate: superseding a cross-task skill must pass pinned prior-task snapshot(s)
                        if sup_target is not None:
                            req_prior_snaps = [
                                sn
                                for prev in prev_matches
                                for sn in (prev.get("verified_snapshots") or [])
                                if str(sn.get("task") or "") not in ("", self.task)
                                and self._is_snapshot_reachable(sn)
                            ]
                            if req_prior_snaps:
                                has_curr_task = any(
                                    r.get("task") == self.task for r in verified_recs.values()
                                )
                                missing_prior = [
                                    f"{sn['task']}:{sn['source_id']}"
                                    for sn in req_prior_snaps
                                    if str(sn["source_id"]) not in verified_sids
                                ]
                                if (not has_curr_task) or missing_prior:
                                    raise ValueError(
                                        f"Cross-task regression gate blocked superseding {sup_target!r}: "
                                        f"candidate sha256 has not passed `dry_run_on_snapshot` on current task {self.task!r} "
                                        f"(passed={has_curr_task}) AND pinned prior-task regression snapshot(s) missing={missing_prior}. "
                                        "Either pass `dry_run_on_snapshot` on those prior-task snapshot(s) with the exact same source "
                                        f"to prove backward compatibility, OR register a new orthogonal specialist skill (omit `supersedes`) "
                                        f"instead of mutating {sup_target!r}!"
                                    )
                else:
                    if raw_src.strip():
                        raise ValueError(
                            f"Strategy specialist skill {sp_item.get('name')!r} (`skill_kind='strategy'`) must omit Python `source`"
                        )
                    self.inner_store.validate_strategy_skill_candidate(
                        name=str(sp_item["name"]),
                        description=str(sp_item["description"]),
                        guidance=gd,
                        use_when=uw,
                        avoid_when=aw,
                        preconditions=precond,
                        task=spec_task_scope,
                        supersedes=sup_raw,
                        enforce_noun_blind=self.enforce_noun_blind,
                    )

                prepared_specs.append(
                    {
                        "item": sp_item,
                        "skill_kind": sk_kind,
                        "sha": sp_sha,
                        "scope": target_scope,
                        "task_scope": spec_task_scope,
                        "preconditions": precond,
                        "use_when": uw,
                        "avoid_when": aw,
                        "guidance": gd,
                    }
                )

            # Pre-validate batch-wide uniqueness, cumulative task/symptom/byte caps, and all refinements/retirements
            # BEFORE mutating `skills.json` so a 2nd invalid item never leaves the 1st item half-committed!
            seen_batch_names: set[str] = set()
            sim_active = list(
                self.inner_store.list_specialist_skills(self.task, include_retired=False)
            )
            sim_by_name = {str(s["name"]): dict(s) for s in sim_active}
            sim_bytes = sum(
                len(str(s.get("source") or "").encode("utf-8"))
                + len(str(s.get("guidance") or "").encode("utf-8"))
                for s in sim_active
            )
            for prep in prepared_specs:
                sp_item = prep["item"]
                p_name = str(sp_item["name"]).strip()
                if p_name in seen_batch_names:
                    raise ValueError(f"Duplicate specialist skill name {p_name!r} inside one propose_wave_update batch")
                seen_batch_names.add(p_name)
                sup_k = sp_item.get("supersedes")
                if sup_k is None and p_name in sim_by_name:
                    sup_k = p_name
                cleaned_syms = self.inner_store.validate_trigger_symptoms(list(sp_item["trigger_symptoms"]))
                if sup_k is not None:
                    matched_key = next(
                        (k for k, v in sim_by_name.items() if k == sup_k or str(v.get("id") or "") == str(sup_k)),
                        None,
                    )
                    if matched_key is None:
                        raise ValueError(
                            f"`supersedes={sup_k!r}` does not match any active specialist skill ({sorted(sim_by_name)})"
                        )
                    old_v = sim_by_name.pop(matched_key)
                    sim_bytes -= len(str(old_v.get("source") or "").encode("utf-8")) + len(
                        str(old_v.get("guidance") or "").encode("utf-8")
                    )
                else:
                    if len(sim_by_name) >= self.inner_store.MAX_SPECIALIST_SKILLS_PER_TASK:
                        raise ValueError(
                            f"Task {self.task!r} would exceed {self.inner_store.MAX_SPECIALIST_SKILLS_PER_TASK} "
                            f"active specialist skills; pass `supersedes` to replace one."
                        )
                    for sym in cleaned_syms:
                        b_cnt = sum(
                            1
                            for v in sim_by_name.values()
                            if sym in self.inner_store.validate_trigger_symptoms(v.get("trigger_symptoms") or ["progress_stall"])
                        )
                        if b_cnt >= self.inner_store.MAX_SPECIALIST_SKILLS_PER_SYMPTOM:
                            raise ValueError(
                                f"Symptom bucket {sym!r} for task {self.task!r} would exceed "
                                f"{self.inner_store.MAX_SPECIALIST_SKILLS_PER_SYMPTOM} active specialist skills; "
                                "pass `supersedes` to replace one."
                            )
                add_b = len(str(sp_item.get("source") or "").encode("utf-8")) + len(
                    str(prep["guidance"] or "").encode("utf-8")
                )
                if sim_bytes + add_b > self.inner_store.MAX_SPECIALIST_REGISTERED_BYTES:
                    raise ValueError("Specialist SkillRegistry byte budget would be exceeded by this batch")
                sim_bytes += add_b
                sim_by_name[p_name] = {
                    "name": p_name,
                    "source": str(sp_item.get("source") or ""),
                    "guidance": str(prep["guidance"] or ""),
                    "trigger_symptoms": cleaned_syms,
                }

            for rf in cleaned_refinements:
                rf_name = str(rf["name"]).strip()
                if rf_name not in sim_by_name:
                    raise ValueError(
                        f"`trigger_refinements` target {rf_name!r} is not an active specialist skill ({sorted(sim_by_name)})"
                    )
                if rf.get("trigger_symptoms") is not None:
                    self.inner_store.validate_trigger_symptoms(list(rf["trigger_symptoms"]))
                if rf.get("preconditions") is not None:
                    self.inner_store.validate_skill_preconditions(rf["preconditions"])

            # Snapshot skills.json bytes before multi-item commit so any unexpected error rolls back atomically
            skills_backup: bytes | None = (
                self.inner_store.skills_path.read_bytes()
                if self.inner_store.skills_path.is_file()
                else None
            )
            try:
                for prep in prepared_specs:
                    sp_item = prep["item"]
                    verified_snaps = (
                        list(self._verified_dry_run_records_by_sha.get(prep["sha"], {}).values())
                        if prep["skill_kind"] == "code" and prep["sha"]
                        else []
                    )
                    rec_sp = self.inner_store.propose_specialist_skill(
                        name=str(sp_item["name"]),
                        source=str(sp_item.get("source") or "") if prep["skill_kind"] == "code" else "",
                        description=str(sp_item["description"]),
                        trigger_symptoms=list(sp_item["trigger_symptoms"]),
                        task=prep["task_scope"],
                        proposed_after_wave=self.wave_index,
                        evidence_episodes=evidence_eps,
                        author=self.author,
                        supersedes=sp_item.get("supersedes"),
                        enforce_noun_blind=self.enforce_noun_blind,
                        verified_snapshots=verified_snaps,
                        skill_kind=prep["skill_kind"],
                        use_when=prep["use_when"],
                        avoid_when=prep["avoid_when"],
                        guidance=prep["guidance"],
                        preconditions=prep["preconditions"],
                        scope=prep["scope"],
                        origin_task=self.task,
                    )
                    registered_specs.append(
                        {
                            "id": rec_sp["id"],
                            "name": rec_sp["name"],
                            "skill_kind": rec_sp.get("skill_kind", prep["skill_kind"]),
                            "scope": rec_sp.get("scope", prep["scope"]),
                            "task_scope": rec_sp["task"],
                            "status": rec_sp["status"],
                            "trigger_symptoms": rec_sp["trigger_symptoms"],
                            "preconditions": rec_sp.get("preconditions"),
                            "supersedes": rec_sp["supersedes"],
                            "verified_snapshots": [
                                {"task": sn["task"], "source_id": sn["source_id"]}
                                for sn in (rec_sp.get("verified_snapshots") or [])
                            ],
                        }
                    )
            except Exception:
                if skills_backup is not None:
                    self.inner_store.skills_path.write_bytes(skills_backup)
                    try:
                        restored = json.loads(skills_backup.decode("utf-8"))
                        if isinstance(restored, list):
                            self.inner_store._sync_agent_skill_files_unlocked(restored)
                    except Exception:
                        pass
                raise

        if cleaned_refinements:
            for rf in cleaned_refinements:
                rec_rf = self.inner_store.refine_specialist_trigger(
                    name=str(rf["name"]).strip(),
                    task=self.task,
                    rationale=str(rf["rationale"]).strip(),
                    trigger_symptoms=list(rf["trigger_symptoms"]) if rf.get("trigger_symptoms") is not None else None,
                    preconditions=rf.get("preconditions"),
                    use_when=rf.get("use_when"),
                    avoid_when=rf.get("avoid_when"),
                    guidance=rf.get("guidance"),
                    description=rf.get("description"),
                    wave_index=self.wave_index,
                    author=self.author,
                )
                refined_triggers.append(
                    {
                        "id": rec_rf.get("id"),
                        "name": rec_rf["name"],
                        "trigger_symptoms": rec_rf.get("trigger_symptoms", []),
                        "preconditions": rec_rf.get("preconditions"),
                        "use_when": rec_rf.get("use_when", ""),
                        "avoid_when": rec_rf.get("avoid_when", ""),
                    }
                )

        if cleaned_retire_skills:
            ret_recs = self.inner_store.retire_specialist_skills(
                skill_names=cleaned_retire_skills,
                task=self.task,
                reason=rationale,
                wave_index=self.wave_index,
                author=self.author,
            )
            retired_specs = [
                {
                    "id": r.get("id"),
                    "name": r["name"],
                    "status": r.get("status"),
                    "retire_reason": r.get("retire_reason"),
                }
                for r in ret_recs
            ]

        staged_skill = None
        staged_hints = None
        if rescue_skill is not None:
            staged_skill = self.inner_store.propose_skill_candidate(
                name=str(rescue_skill["name"]),
                source=str(rescue_skill["source"]),
                description=str(rescue_skill["description"]),
                task=self.task,
                proposed_after_wave=self.wave_index,
                evidence_episodes=evidence_eps,
                author=self.author,
                supersedes=rescue_skill.get("supersedes"),
                enforce_noun_blind=self.enforce_noun_blind,
            )
        if playbook_contracts is not None:
            staged_hints = self.inner_store.propose_playbook_candidate(
                task=self.task,
                rationale=rationale,
                proposed_after_wave=self.wave_index,
                evidence_episodes=evidence_eps,
                call_contract=playbook_contracts.get("call_contract"),
                rescue_contract=playbook_contracts.get("rescue_contract"),
                rewind_contract=playbook_contracts.get("rewind_contract"),
                return_contract=playbook_contracts.get("return_contract"),
                student_policy_version=self.student_policy_version,
                author=self.author,
            )
        elif dispatch_hints is not None:
            staged_hints = self.inner_store.propose_dispatch_hints_candidate(
                task=self.task,
                bullets=list(dispatch_hints),
                rationale=rationale,
                proposed_after_wave=self.wave_index,
                evidence_episodes=evidence_eps,
                author=self.author,
                student_policy_version=self.student_policy_version,
            )

        staged_contract_summary = (
            {
                "id": staged_hints["id"],
                "status": staged_hints["status"],
                "supersedes": staged_hints["supersedes"],
                "bullets": staged_hints["bullets"],
                "call_contract": staged_hints.get("call_contract", []),
                "rescue_contract": staged_hints.get("rescue_contract", []),
                "rewind_contract": staged_hints.get("rewind_contract", []),
                "return_contract": staged_hints.get("return_contract", []),
                "student_policy_version": staged_hints.get("student_policy_version"),
                "estimated_tokens": staged_hints["estimated_tokens"],
            }
            if staged_hints
            else None
        )

        self.proposal_attempts += 1
        self.proposal = {
            "no_change": False,
            "rationale": rationale.strip()[:500],
            "registered_specialist_skills": registered_specs,
            "refined_specialist_triggers": refined_triggers,
            "retired_specialist_skills": retired_specs,
            "staged_rescue_skill": (
                {
                    "id": staged_skill["id"],
                    "name": staged_skill["name"],
                    "status": staged_skill["status"],
                    "supersedes": staged_skill["supersedes"],
                }
                if staged_skill
                else None
            ),
            "staged_dispatch_hints": staged_contract_summary,
            "staged_playbook_contracts": staged_contract_summary,
            "target_failed_seeds": cleaned_target_seeds,
            "dry_runs_executed": len(self.dry_run_history),
        }
        return self.proposal

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        table: dict[str, Callable[..., Any]] = {
            "list_wave_episodes": self.list_wave_episodes,
            "extract_contrastive_rewind_pairs": self.extract_contrastive_rewind_pairs,
            "read_episode_trace": self.read_episode_trace,
            "inspect_episode_visuals": self.inspect_episode_visuals,
            "read_base_primitives": self.read_base_primitives,
            "read_current_playbook": self.read_current_playbook,
            "dry_run_on_snapshot": self.dry_run_on_snapshot,
            "propose_wave_update": self.propose_wave_update,
        }
        if name not in table:
            raise ValueError(f"Unknown WaveCoach tool: {name!r}")
        return table[name](**(arguments or {}))


def _build_multimodal_coach_content_items(
    result: dict[str, Any],
    workspace: Path,
    call_idx: int,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Pop `_vision_png_paths`, save copies under `workspace/evidence_images/`, and emit `inputImage` items."""
    clean_res = dict(result)
    data = clean_res.get("data")
    visual_items: list[dict[str, str]] = []
    if isinstance(data, dict) and "_vision_png_paths" in data:
        data_copy = dict(data)
        raw_paths = list(data_copy.pop("_vision_png_paths") or [])
        saved_rel: list[str] = []
        img_dir = workspace / "evidence_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for idx, p_str in enumerate(raw_paths[:4]):
            src_p = Path(p_str)
            if not src_p.is_file():
                continue
            dst_p = img_dir / f"{call_idx:03d}_{idx}_{src_p.name}"
            shutil.copy2(src_p, dst_p)
            saved_rel.append(str(dst_p.relative_to(workspace)))
            b64 = base64.b64encode(src_p.read_bytes()).decode("ascii")
            visual_items.append({"type": "inputText", "text": f"[Image: {src_p.name}]"})
            visual_items.append({"type": "inputImage", "imageUrl": f"data:image/png;base64,{b64}"})
        data_copy["workspace_image_files"] = saved_rel
        clean_res["data"] = data_copy
    text_item = {"type": "inputText", "text": json.dumps(clean_res, ensure_ascii=False, sort_keys=True)}
    return clean_res, [text_item, *visual_items]


def _run_multimodal_codex_coach_session(
    cs_dir: Path,
    *,
    model: str,
    instructions: str,
    tools_schemas: list[dict[str, Any]],
    task_payload: dict[str, Any],
    dispatch_fn: Callable[[str, dict[str, Any]], Any],
    codex_bin: str,
    reasoning_effort: str,
    timeout_seconds: int,
    max_calls: int,
) -> dict[str, Any]:
    """Run `CodexSession` with full `inputImage` multimodal support for `inspect_episode_visuals` & `dry_run_on_snapshot`."""
    ensure_upstream_autodagger_on_path()
    import uuid

    from autodagger.codex_agent import NATIVE_ITEMS, PROVIDER
    from autodagger.codex_session import CodexSession
    from autodagger.workflow import durable_json, lock_file

    from ..core.codex_runner import managed_server_launch as server_launch

    eff_auth_mode = "api_key"
    session = CodexSession(
        cs_dir,
        model=model,
        instructions=instructions,
        tools=tools_schemas,
        auth_mode=eff_auth_mode,
        codex=str(codex_bin),
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
        max_calls=max(int(max_calls), 40),
    )
    with lock_file(session.root / "session.lock"):
        argv, env, config, secret = server_launch(session.workspace, session.home, **session.options)
        report: dict[str, Any] = {
            "status": "starting",
            "backend": "codex-app-server",
            "model": session.profile["model"],
            "service_calls": 0,
            "native_calls": 0,
            "usage": {},
            "text": "",
        }
        report_path = session.root / "turns" / (uuid.uuid4().hex + ".json")
        thread_path = session.root / "thread.json"
        transport = None
        durable_json(session.workspace / "task.json", task_payload)
        durable_json(session.root / "runtime.json", {"provider": config["model_provider"]})
        deadline = time.monotonic() + session.timeout_seconds
        try:
            transport = session.transport_factory(
                argv,
                session.workspace,
                env,
                secret="__AUTORESCUE_NO_SECRET_REDACTION__" if not secret else secret,
            )
            report["server_identity"] = transport.request(
                "initialize",
                {
                    "clientInfo": {"name": "coevodagger_coach", "version": "0.1.0"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            transport.send({"method": "initialized", "params": {}})
            params = {
                "model": session.profile["model"],
                "modelProvider": config["model_provider"],
                "cwd": str(session.workspace),
                "approvalPolicy": "never",
                "permissions": PROVIDER,
                "config": {"model_reasoning_effort": session.profile["reasoning_effort"]},
            }
            response = transport.request(
                "thread/start",
                {
                    **params,
                    "ephemeral": False,
                    "baseInstructions": "You are the multimodal Reflective Coach. Use the supplied instructions and registered tools.",
                    "developerInstructions": session.profile["instructions"],
                    "dynamicTools": [
                        {
                            "type": "namespace",
                            "name": "experiment",
                            "description": "Multimodal wave evidence, snapshot dry-run sandbox, and playbook staging",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": tool["name"],
                                    "description": tool["description"],
                                    "inputSchema": tool["parameters"],
                                    "deferLoading": False,
                                }
                                for tool in session.profile["tools"]
                            ],
                        }
                    ],
                },
            )
            thread = response["thread"]["id"]
            report["resumed"] = False
            durable_json(thread_path, {"thread_id": thread})
            report.update(thread_id=thread, status="running")
            durable_json(report_path, report)
            turn = transport.request(
                "turn/start",
                {
                    "threadId": thread,
                    "cwd": str(session.workspace),
                    "model": session.profile["model"],
                    "effort": session.profile["reasoning_effort"],
                    "approvalPolicy": "never",
                    "permissions": PROVIDER,
                    "input": [{"type": "text", "text": json.dumps(task_payload, ensure_ascii=False)}],
                },
            )["turn"]["id"]
            report["turn_id"] = turn
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Coach decision turn exceeded its time budget")
                try:
                    event = transport.next_event(timeout=min(30, remaining))
                except TimeoutError:
                    continue
                method, ev_params = event.get("method"), event.get("params", {})
                if ev_params.get("threadId") not in (None, thread):
                    raise RuntimeError("Codex event belongs to another thread")
                if method == "item/tool/call":
                    if ev_params.get("turnId") != turn or ev_params.get("namespace") not in (None, "experiment"):
                        raise RuntimeError("Stale turn or unknown tool namespace")
                    if report["service_calls"] + report["native_calls"] >= session.max_calls:
                        raise RuntimeError("Coach tool budget exhausted")
                    call_id = ev_params["callId"]
                    call_path = session.root / "calls" / (hashlib.sha256(call_id.encode()).hexdigest() + ".json")
                    if call_path.exists():
                        raise RuntimeError("Duplicate tool call; refusing re-execution")
                    durable_json(call_path, {"call_id": call_id, "tool": ev_params["tool"], "status": "started"})
                    arguments = ev_params["arguments"]
                    try:
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                        raw_res = {"ok": True, "data": dispatch_fn(ev_params["tool"], arguments)}
                    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                        raw_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    report["service_calls"] += 1
                    clean_res, content_items = _build_multimodal_coach_content_items(
                        raw_res, session.workspace, int(report["service_calls"])
                    )
                    durable_json(
                        call_path,
                        {
                            "call_id": call_id,
                            "tool": ev_params["tool"],
                            "arguments": arguments,
                            "status": "completed",
                            "result": clean_res,
                        },
                    )
                    durable_json(session.workspace / "evidence" / call_path.name, clean_res)
                    transport.send(
                        {
                            "id": event["id"],
                            "result": {"success": clean_res["ok"], "contentItems": content_items},
                        }
                    )
                elif method == "thread/tokenUsage/updated":
                    report["usage"] = ev_params.get("tokenUsage", {})
                elif method == "item/completed":
                    item = ev_params.get("item", {})
                    if item.get("type") == "agentMessage":
                        report["text"] = item.get("text", "")
                    elif item.get("type") in NATIVE_ITEMS:
                        report["native_calls"] += 1
                elif method == "turn/completed":
                    if ev_params.get("turn", {}).get("id") != turn or ev_params["turn"].get("status") != "completed":
                        raise RuntimeError("Codex Coach turn failed/interrupted")
                    report["status"] = "completed"
                    return report
                elif method == "error" and not ev_params.get("willRetry", False):
                    raise RuntimeError("Codex Coach reported a terminal error")
                durable_json(report_path, report)
        finally:
            if transport is not None:
                transport.close()
            durable_json(report_path, report)


def _extract_coach_effective_tokens(agent_report: dict[str, Any] | None) -> int:
    if not isinstance(agent_report, dict):
        return 0
    if isinstance(agent_report.get("effective_tokens"), (int, float)):
        return int(agent_report["effective_tokens"])
    usage = agent_report.get("usage")
    if isinstance(usage, dict):
        if isinstance(usage.get("effective_tokens"), (int, float)):
            return int(usage["effective_tokens"])
        tot = usage.get("total") if isinstance(usage.get("total"), dict) else usage
        in_tok = int(tot.get("inputTokens") or tot.get("input_tokens") or tot.get("prompt_tokens") or 0)
        cached_tok = int(tot.get("cachedInputTokens") or tot.get("cached_input_tokens") or 0)
        out_tok = int(tot.get("outputTokens") or tot.get("output_tokens") or tot.get("completion_tokens") or 0)
        uncached = max(0, in_tok - cached_tok)
        return int(round(uncached + 0.1 * cached_tok + 4.0 * out_tok))
    return 0


def run_post_wave_coach(
    *,
    run_dir: str | Path,
    inner_store: InnerLoopStore,
    task: str,
    wave_index: int,
    wave_results: list[dict[str, Any]],
    model: str = DEFAULT_TEACHER_MODEL,
    student_policy_version: str = "pi05-baseline",
    codex_bin: str = "codex",
    reasoning_effort: str = "high",
    max_calls: int = 40,
    timeout_seconds: int = 600,
    require_skill_when_empty: bool = False,
    enforce_noun_blind: bool = True,
    require_dry_run_for_skill: bool | None = None,
    specialist_mode: bool = False,
    snapshot_dry_runner: Callable[..., dict[str, Any]] | None = None,
    session_runner: Callable[[dict[str, Any], Callable[[str, dict[str, Any]], Any]], dict[str, Any]] | None = None,
    coach_layout: str = "adaptive",
    coach_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the multimodal Reflective Coach after an adaptive symptom trigger."""
    run_path = Path(run_dir).resolve()
    eff_layout = str(coach_layout).strip().lower()
    resolved_coach_dir = (
        Path(coach_dir).resolve()
        if coach_dir is not None
        else resolve_coach_run_dir(run_path, wave_index, layout=eff_layout)
    )
    resolved_coach_dir.mkdir(parents=True, exist_ok=True)
    coach_dir = resolved_coach_dir
    dry_runs_dir = resolve_coach_dry_runs_dir(run_path, layout=eff_layout)

    # Enable mandatory dry-run gate automatically in real simulation runs (when saved S_0 trunks exist on disk)
    has_saved_s0_trunks = any(
        (run_path / "episodes" / str(r.get("source_id", "")) / "execution" / "winning_trunk_sft.npz").is_file()
        for r in wave_results
        if r.get("source_id")
    )
    eff_require_dry_run = (
        bool(snapshot_dry_runner is not None or (session_runner is None and has_saved_s0_trunks))
        if require_dry_run_for_skill is None
        else bool(require_dry_run_for_skill)
    )

    author_tag = f"coach:trigger_{int(wave_index):02d}"
    tools = WaveCoachTools(
        run_dir=run_path,
        inner_store=inner_store,
        task=task,
        wave_index=wave_index,
        wave_results=wave_results,
        author=author_tag,
        student_policy_version=student_policy_version,
        require_skill_when_empty=require_skill_when_empty,
        enforce_noun_blind=enforce_noun_blind,
        require_dry_run_for_skill=eff_require_dry_run,
        specialist_mode=specialist_mode,
        snapshot_dry_runner=snapshot_dry_runner,
        dry_runs_dir=dry_runs_dir,
    )
    failed_seeds = [
        int(r["seed"])
        for r in wave_results
        if r.get("seed") is not None
        and r.get("clean_banked") is not True
        and r.get("status") not in ("skipped_unreachable", "skipped_student_succeeded")
    ]
    obj_text = (
        f"Inspect Wave/Phase {wave_index} outcomes for task {task!r} "
        "(both unrescued dead seeds and multi-retry contrastive winners), diagnose recurring physical "
        "failure symptoms (`grasp_failure`, `kinematic_limit`, `collision_stall`, `progress_stall`), "
        "check `mismatched_cross_task_skills` for `trigger_refinements`, propose 1–2 noun-blind Specialist "
        "Agent Skills (`skill_kind='code'` dry-run verified on failed snapshots, OR `skill_kind='strategy'` "
        "with crisp `preconditions` / `use_when` / `avoid_when` / `guidance`), and submit "
        "`propose_wave_update(rationale=..., specialist_skills=[...], trigger_refinements=[...], retire_skills=[...])` (NO global contracts!)."
        if specialist_mode
        else (
            f"Inspect Wave/Phase {wave_index} recovery outcomes for task {task!r} "
            f"(student_policy_version={student_policy_version!r}, both Strict-Replay verified successes "
            "and failed/stalled episodes), inspect visuals (`inspect_episode_visuals`) and primitive schemas "
            "(`read_base_primitives`), dry-run any proposed Python `rescue_skill` via `dry_run_on_snapshot`, "
            "and finalize `propose_wave_update` within <= 18 tool calls."
        )
    )
    task_payload = {
        "objective": obj_text,
        "specialist_mode": bool(specialist_mode),
        "task": task,
        "student_policy_version": str(student_policy_version),
        "wave_index": int(wave_index),
        "episodes_in_wave": len(wave_results),
        "verified_rescues_in_wave": sum(1 for r in wave_results if r.get("clean_banked") is True),
        "failed_seeds_in_wave": failed_seeds,
    }

    try:
        if session_runner is not None:
            agent_report = session_runner(task_payload, tools.dispatch)
        else:
            cs_dir = coach_dir / "codex_session"
            if cs_dir.exists():
                shutil.rmtree(cs_dir)
            try:
                agent_report = _run_multimodal_codex_coach_session(
                    cs_dir,
                    model=model,
                    instructions=SPECIALIST_SKILL_COACH_GUIDE,
                    tools_schemas=tools.schemas(),
                    task_payload=task_payload,
                    dispatch_fn=tools.dispatch,
                    codex_bin=codex_bin,
                    reasoning_effort=reasoning_effort,
                    timeout_seconds=timeout_seconds,
                    max_calls=max_calls,
                )
            except Exception as exc:
                agent_report = {
                    "status": "fallback_on_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                }
    finally:
        tools.close()

    if tools.proposal is None:
        tools.proposal = {
            "no_change": True,
            "rationale": "Coach finished turn without calling propose_wave_update; defaulting to no_change.",
            "staged_rescue_skill": None,
            "staged_dispatch_hints": None,
            "staged_playbook_contracts": None,
            "target_failed_seeds": [],
            "dry_runs_executed": len(tools.dry_run_history),
        }

    output = {
        "task": task,
        "student_policy_version": str(student_policy_version),
        "coach_layout": eff_layout,
        "trigger_index": int(wave_index),
        "wave_index": int(wave_index),
        "robot_actions": 0,
        "independently_verified": False,
        "effective_tokens": _extract_coach_effective_tokens(agent_report),
        "dry_run_history": tools.dry_run_history,
        "proposal": tools.proposal,
        "agent_report": agent_report,
    }
    write_json_atomic(coach_dir / "coach_report.json", output)
    return output


def run_adaptive_coach(
    *,
    run_dir: str | Path,
    inner_store: InnerLoopStore,
    task: str,
    trigger_index: int,
    window_results: list[dict[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Non-wave entrypoint for `adaptive_symptom` Coach runs (writes under `coach_runs/trigger_XX`)."""
    kwargs.setdefault("coach_layout", "adaptive")
    return run_post_wave_coach(
        run_dir=run_dir,
        inner_store=inner_store,
        task=task,
        wave_index=int(trigger_index),
        wave_results=window_results,
        **kwargs,
    )


def analyze_wave_diagnostics(run_dir: str | Path) -> dict[str, Any]:
    """Compute the 5-Probe Automated Diagnostic Report (Causal Funnel + 4-Node Health) for a run directory."""
    from collections import Counter

    root = Path(run_dir).resolve()
    eps_dir = root / "episodes"
    stop_counts: Counter[str] = Counter()
    symptom_counts: Counter[str] = Counter()
    surfaced_counts: Counter[str] = Counter()
    invoked_counts: Counter[str] = Counter()
    advanced_counts: Counter[str] = Counter()
    winning_trunk_counts: Counter[str] = Counter()

    n_attempted = 0
    n_clean_banked = 0
    n_s0_zero = 0
    total_backsteps = 0
    total_attempts = 0
    total_rewinds = 0
    total_return_insp = 0
    total_return_exec = 0
    total_return_ok = 0
    tokens_all: list[int] = []
    tokens_win: list[int] = []
    ep_rows: list[dict[str, Any]] = []

    if eps_dir.is_dir():
        for ep in sorted(eps_dir.iterdir()):
            res_p = ep / "result.json"
            if not res_p.is_file():
                continue
            r = json.loads(res_p.read_text(encoding="utf-8"))
            if r.get("status") in ("skipped_student_succeeded", "skipped_unreachable"):
                continue
            n_attempted += 1
            clean = bool(r.get("clean_banked"))
            if clean:
                n_clean_banked += 1
            stop_counts[str(r.get("stop_reason") or r.get("status") or "unknown")] += 1
            tok = int(r.get("effective_tokens", 0) or 0)
            tokens_all.append(tok)
            if clean:
                tokens_win.append(tok)
            if int(r.get("s0_step", -1) or 0) == 0:
                n_s0_zero += 1
            total_attempts += int(r.get("attempt_count", 0) or 0)
            total_rewinds += int(r.get("rewind_ops_count", 0) or 0)
            total_return_insp += int(r.get("return_inspections", 0) or 0)
            total_return_exec += int(r.get("return_executions", 0) or 0)
            if r.get("return_succeeded"):
                total_return_ok += 1

            sum_p = ep / "execution" / "autorescue_v3_summary.json"
            tel_p = ep / "execution" / "skill_telemetry.json"
            s_data = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
            t_data = json.loads(tel_p.read_text(encoding="utf-8")) if tel_p.is_file() else {}
            total_backsteps += int(s_data.get("root_backstep_count", 0) or 0)

            for item in t_data.get("symptoms_by_attempt", []):
                for sym in item.get("symptoms") or []:
                    symptom_counts[str(sym)] += 1
            for item in t_data.get("specialist_skills_surfaced", []):
                for sk in item.get("surfaced_skills") or []:
                    surfaced_counts[str(sk)] += 1
            for item in t_data.get("specialist_invocations", []):
                for sk in item.get("skill_names") or []:
                    invoked_counts[str(sk)] += 1
                    if item.get("stage_advanced"):
                        advanced_counts[str(sk)] += 1
            win_sks = list(t_data.get("winning_trunk_skills") or s_data.get("winning_trunk_skills") or [])
            if clean:
                for sk in win_sks:
                    winning_trunk_counts[str(sk)] += 1

            ep_rows.append(
                {
                    "source_id": ep.name,
                    "seed": r.get("seed"),
                    "clean_banked": clean,
                    "stop_reason": r.get("stop_reason"),
                    "wake_step": r.get("wake_step"),
                    "s0_step": r.get("s0_step"),
                    "root_backstep_count": int(s_data.get("root_backstep_count", 0) or 0),
                    "attempt_count": int(r.get("attempt_count", 0) or 0),
                    "rewind_ops_count": int(r.get("rewind_ops_count", 0) or 0),
                    "effective_tokens": tok,
                    "skills_reused": list(r.get("skills_reused_in_ep") or []),
                    "winning_trunk_skills": win_sks,
                }
            )

    return {
        "run_dir": str(root),
        "episodes_attempted": n_attempted,
        "clean_banked": n_clean_banked,
        "rescue_sr_pct": round(100.0 * n_clean_banked / max(1, n_attempted), 2),
        "mean_effective_tokens_all": round(sum(tokens_all) / max(1, len(tokens_all)), 1),
        "mean_effective_tokens_win": round(sum(tokens_win) / max(1, len(tokens_win)), 1) if tokens_win else None,
        "stop_reasons": dict(stop_counts),
        "four_node_health": {
            "call_head_s0_zero_rate": round(n_s0_zero / max(1, n_attempted), 3),
            "call_head_auto_root_backsteps": total_backsteps,
            "mean_attempts_per_ep": round(total_attempts / max(1, n_attempted), 2),
            "mean_rewinds_per_ep": round(total_rewinds / max(1, n_attempted), 2),
            "return_head_inspections": total_return_insp,
            "return_head_executions": total_return_exec,
            "return_head_successes": total_return_ok,
        },
        "causal_funnel": {
            "symptoms_observed": dict(symptom_counts),
            "skills_surfaced": dict(surfaced_counts),
            "skills_invoked": dict(invoked_counts),
            "skills_stage_advanced": dict(advanced_counts),
            "skills_winning_trunk_rescued": dict(winning_trunk_counts),
        },
        "episodes": ep_rows,
    }
