"""Tier 0 Frozen Core — Bitwise-Exact MuJoCo State Save/Restore, Trace I/O, and `t=0` Strict Replay."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image

from .linter import file_sha256

INITIAL_BUNDLE_SCHEMA = "coevodagger-initial-bundle-v1"
MAIN_TASKS = (
    "TurnOffStove",
    "CloseBlenderLid",
    "OpenCabinet",
    "CloseCabinet",
    "OpenDrawer",
    "CloseDrawer",
    "TurnOnMicrowave",
    "CloseMicrowave",
    "TurnOnSinkFaucet",
    "TurnOnElectricKettle",
    "PickPlaceDrawerToCounter",
    "PickPlaceCounterToMicrowave",
    "CoffeeSetupMug",
    "StackBowlsInSink",
    "HeatMug",
    "SnackSorting",
    "PrepareCoffee",
    "AdjustHeat",
    "RestockBowls",
    # Additional RoboCasa365 transfer tasks
    "PickPlaceCounterToCabinet",
    "CloseFridge",
    "KettleBoiling",
    "SteamInMicrowave",
)

# Official RoboCasa365 per-task episode horizons (matches `robocasa.utils.dataset_registry`).
# RoboSuite defaults to `horizon=1000` unless explicitly passed to `create_env(..., horizon=H)`.
OFFICIAL_ROBOCASA_HORIZONS: dict[str, int] = {
    "OpenCabinet": 1050,
    "CloseCabinet": 750,
    "OpenDrawer": 750,
    "CloseDrawer": 450,
    "PickPlaceDrawerToCounter": 750,
    "PickPlaceCounterToMicrowave": 1050,
    "TurnOnMicrowave": 450,
    "CloseMicrowave": 450,
    "TurnOnSinkFaucet": 600,
    "TurnOnElectricKettle": 450,
    "CoffeeSetupMug": 600,
    "TurnOffStove": 750,
    "CloseBlenderLid": 900,
    "StackBowlsInSink": 1350,
    "HeatMug": 1800,
    "SnackSorting": 1950,
    "PrepareCoffee": 1800,
    "AdjustHeat": 2250,
    "RestockBowls": 3600,
    # Additional RoboCasa365 transfer tasks
    "PickPlaceCounterToCabinet": 750,
    "CloseFridge": 900,
    "KettleBoiling": 1500,
    "SteamInMicrowave": 2100,
}


def resolve_official_task_horizon(task: str, *, default: int = 1000) -> int:
    """Return the official RoboCasa365 horizon for `task` via `dataset_registry` or fallback map."""
    task_name = str(task).strip()
    try:
        from robocasa.utils import dataset_registry as dr

        for attr in dir(dr):
            obj = getattr(dr, attr, None)
            if isinstance(obj, dict) and task_name in obj:
                entry = obj[task_name]
                if isinstance(entry, dict) and entry.get("horizon"):
                    return int(entry["horizon"])
    except Exception:
        pass
    if task_name in OFFICIAL_ROBOCASA_HORIZONS:
        return int(OFFICIAL_ROBOCASA_HORIZONS[task_name])
    return int(default)


def resolve_horizon_scaled_token_budget(
    task: str,
    *,
    base_tokens: int = 1_500_000,
    ref_horizon: int = 1800,
    horizon: int | None = None,
) -> int:
    """Scale per-episode effective-token budget proportionally with task horizon (floor = `base_tokens`).

    Tasks with `horizon <= ref_horizon` (1800) keep `base_tokens` (1,500,000); longer-horizon tasks
    such as `AdjustHeat` (2250 -> 1,875,000) and `RestockBowls` (3600 -> 3,000,000) scale linearly.
    """
    eff_h = int(horizon) if (horizon is not None and int(horizon) > 0) else resolve_official_task_horizon(task)
    eff_base = max(100_000, int(base_tokens))
    eff_ref = max(1, int(ref_horizon))
    if eff_h <= eff_ref:
        return eff_base
    return max(eff_base, int(round(eff_base * (float(eff_h) / float(eff_ref)))))


def resolve_horizon_scaled_wall_seconds(
    task: str,
    *,
    base_seconds: int = 3200,
    ref_horizon: int = 1800,
    horizon: int | None = None,
) -> int:
    """Scale per-episode wall-clock timeout proportionally with task horizon (floor = `base_seconds`).

    Prevents long-horizon multi-cycle tasks such as `RestockBowls` (3600 -> 6400s) and `AdjustHeat`
    (2250 -> 4000s) from being prematurely aborted by the fixed 3200s ceiling before reaching their
    horizon-scaled token budget.
    """
    eff_h = int(horizon) if (horizon is not None and int(horizon) > 0) else resolve_official_task_horizon(task)
    eff_base = max(60, int(base_seconds))
    eff_ref = max(1, int(ref_horizon))
    if eff_h <= eff_ref:
        return eff_base
    return max(eff_base, int(round(eff_base * (float(eff_h) / float(eff_ref)))))

PHYSICS_NUMERICAL_ENV: dict[str, str] = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell",
}

NUMERICAL_ENV: dict[str, str] = {
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    **PHYSICS_NUMERICAL_ENV,
}

PUBLIC_OBSERVATION_FIELDS: frozenset[str] = frozenset(
    {
        "robot0_joint_pos",
        "robot0_joint_pos_cos",
        "robot0_joint_pos_sin",
        "robot0_joint_vel",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
        "robot0_gripper_qvel",
        "robot0_base_pos",
        "robot0_base_quat",
        "robot0_base_to_eef_pos",
        "robot0_base_to_eef_quat",
    }
)


def ensure_upstream_autodagger_on_path() -> Path:
    """Ensure the sibling or configured `autodagger` package is importable."""
    candidates: list[Path] = [Path(__file__).resolve().parents[2]]
    env_root = os.environ.get("AUTODAGGER_PROJECT_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root) / "src")
    for src_dir in candidates:
        if (src_dir / "autodagger").is_dir():
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            return src_dir / "autodagger"
    raise RuntimeError(f"Could not locate upstream autodagger package in {candidates}")


def configure_codex_proxy(proxy_url: str | None = None) -> dict[str, Any]:
    """Configure optional HTTP(S) proxy for `autodagger.codex_agent` idempotently."""
    ensure_upstream_autodagger_on_path()
    url = (proxy_url if proxy_url is not None else os.environ.get("AUTODAGGER_PROXY_URL", "")).strip()
    if url:
        for env_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[env_key] = url
        # Never route loopback OpenPI/VLM progress RPC sockets through the outbound HTTP proxy.
        for np_key in ("NO_PROXY", "no_proxy"):
            existing = [x.strip() for x in os.environ.get(np_key, "").split(",") if x.strip()]
            for host in ("127.0.0.1", "localhost", "::1"):
                if host not in existing:
                    existing.append(host)
            os.environ[np_key] = ",".join(existing)
    return {"proxy_configured": bool(url), "respect_system_proxy": True}


def _has_nvidia_gpu() -> bool:
    return Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists()


def configure_sim_environment(
    *,
    gl_backend: str | None = None,
    egl_device_id: int | None = None,
) -> dict[str, str]:
    """Configure deterministic CPU physics BLAS + fast hardware `EGL` (or fallback `osmesa`) rendering."""
    for name, expected in PHYSICS_NUMERICAL_ENV.items():
        os.environ[name] = expected

    chosen_gl = (gl_backend or os.environ.get("MUJOCO_GL") or "").strip().lower()
    if chosen_gl not in ("egl", "osmesa"):
        chosen_gl = "egl" if _has_nvidia_gpu() else "osmesa"

    os.environ["MUJOCO_GL"] = chosen_gl
    os.environ["PYOPENGL_PLATFORM"] = chosen_gl
    if chosen_gl == "osmesa":
        os.environ.setdefault("LP_NUM_THREADS", "1")
    elif egl_device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(egl_device_id))

    return {
        "MUJOCO_GL": os.environ["MUJOCO_GL"],
        "PYOPENGL_PLATFORM": os.environ["PYOPENGL_PLATFORM"],
        **{k: os.environ[k] for k in PHYSICS_NUMERICAL_ENV},
    }


def require_numerical_environment() -> None:
    """Ensure deterministic CPU physics BLAS environment and valid `egl`/`osmesa` rendering backend."""
    for name, expected in PHYSICS_NUMERICAL_ENV.items():
        actual = os.environ.get(name)
        if actual is None:
            os.environ[name] = expected
        elif actual != expected:
            raise ValueError(f"Frozen physics numerical environment mismatch for {name}: {actual!r} != {expected!r}")

    gl = os.environ.get("MUJOCO_GL")
    if gl is None:
        configure_sim_environment()
        gl = os.environ.get("MUJOCO_GL")
    if gl not in ("egl", "osmesa"):
        raise ValueError(f"Unsupported MUJOCO_GL backend: {gl!r}; expected 'egl' or 'osmesa'")
    os.environ.setdefault("PYOPENGL_PLATFORM", gl)
    if gl == "osmesa":
        os.environ.setdefault("LP_NUM_THREADS", "1")


def patch_robocasa_counter_reset_regions() -> None:
    """Ensure `Counter.get_reset_regions` orders multi-geom reset regions deterministically."""
    try:
        from robocasa.models.fixtures.counter import Counter
    except ImportError:
        return
    if getattr(Counter.get_reset_regions, "_autorescue_deterministic_patched", False):
        return
    orig_fn = Counter.get_reset_regions

    def _deterministic_get_reset_regions(self: Any, *args: Any, **kwargs: Any) -> Any:
        regions = orig_fn(self, *args, **kwargs)
        if isinstance(regions, dict) and len(regions) > 1:
            sorted_vals = sorted(
                regions.values(),
                key=lambda v: (
                    tuple(round(float(x), 6) for x in v.get("offset", ())),
                    tuple(round(float(x), 6) for x in v.get("size", ())),
                ),
            )
            return {f"geom_{i}": val for i, val in enumerate(sorted_vals)}
        return regions

    _deterministic_get_reset_regions._autorescue_deterministic_patched = True  # type: ignore[attr-defined]
    Counter.get_reset_regions = _deterministic_get_reset_regions


def validate_train_dev_case(case: dict[str, Any]) -> None:
    """Enforce strict RoboCasa365 seed/pool isolation (always sealing Hidden-Final).

    `Train-Dev`/`Screen` permits `seed 0..29`, `100..199`, or `250..999` on `split="pretrain"`.
    """
    seed = case.get("seed")
    if case.get("split") != "pretrain" or type(seed) is not int:
        raise ValueError(f"Only explicit pretrain integer seeds are permitted: {case!r}")
    if case.get("task") not in MAIN_TASKS:
        raise ValueError(f"Case {case!r} uses unsupported task outside MAIN_TASKS")
    in_legal_dev = (0 <= seed < 30) or (100 <= seed < 200) or (seed >= 250)
    if case.get("partition") not in ("Train-Dev", "Screen") or not in_legal_dev:
        raise ValueError(
            f"Case {case!r} violates Train-Dev seed isolation (seed 0..29, 100..199, or >=250)"
        )


def write_json_exclusive(path: str | Path, value: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_json_atomic(path: str | Path, value: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, p)


def append_jsonl(path: str | Path, value: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def state_digest(backend: Any) -> str:
    """Fast (<20us) bitwise SHA-256 over MuJoCo integration state and control step (zero RGB render/hash overhead)."""
    snap_int = np.ascontiguousarray(backend.snapshot()["integration"], dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(f"state_v2:{int(getattr(backend, 'steps', 0))}:{snap_int.shape}:".encode())
    digest.update(snap_int.tobytes())
    return digest.hexdigest()


def observation_digest(backend: Any) -> str:
    """Bitwise SHA-256 digest over all rendered RGB cameras, observation vectors, and metadata."""
    observation = backend.observe()
    digest = hashlib.sha256()
    for group_name, group in (("rgb", observation.rgb), ("values", observation.values)):
        for name, value in sorted(group.items()):
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([group_name, name, array.dtype.str, array.shape]).encode("utf-8"))
            digest.update(array.tobytes())
    digest.update(json.dumps(observation.metadata, sort_keys=True, allow_nan=False).encode("utf-8"))
    return digest.hexdigest()


def require_exact(actual: Any, expected: Any, label: str) -> None:
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        diff = None
        if a.shape == b.shape and a.size and a.dtype.kind in "fiu":
            diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        raise AssertionError(f"{label} is not bitwise exact; max_abs_diff={diff}")


def new_trace(backend: Any) -> dict[str, list[Any]]:
    trace = {
        "actions": [],
        "integration": [backend.snapshot()["integration"].copy()],
        "observations": [state_digest(backend)],
        "success": [],
        "terminated": [],
        "truncated": [],
    }
    return trace


def record_step(backend: Any, action: Any, trace: dict[str, list[Any]]) -> Any:
    act = np.asarray(action, dtype=np.float32)
    if act.shape != (12,) or not np.all(np.isfinite(act)):
        raise ValueError(f"Expected finite 12D executed action, got shape={act.shape}")
    if str(getattr(backend, "action_bounds", "strict")) != "controller":
        act = np.clip(act, *backend.env.action_spec).astype(np.float32)
    result = backend.step(act)
    trace["actions"].append(act.copy())
    trace["integration"].append(backend.snapshot()["integration"].copy())
    trace["observations"].append(state_digest(backend))
    trace["success"].append(bool(result.success))
    trace["terminated"].append(bool(result.terminated))
    trace["truncated"].append(bool(result.truncated))
    return result


def trace_arrays(trace: dict[str, list[Any]]) -> dict[str, np.ndarray]:
    arrays = {
        "actions": np.asarray(trace["actions"], dtype=np.float32).reshape(-1, 12),
        "integration": np.asarray(trace["integration"], dtype=np.float64),
        "observations": np.asarray(trace["observations"], dtype="U64"),
        "success": np.asarray(trace["success"], dtype=np.bool_),
        "terminated": np.asarray(trace["terminated"], dtype=np.bool_),
        "truncated": np.asarray(trace["truncated"], dtype=np.bool_),
    }
    return arrays


def save_trace(path: str | Path, trace_dict: dict[str, np.ndarray]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as handle:
        np.savez_compressed(handle, **trace_dict)


def clone_trace_prefix(trace: dict[str, list[Any]], steps: int) -> dict[str, list[Any]]:
    """Clone `trace` lists truncated to exact control step `steps`."""
    out: dict[str, list[Any]] = {}
    for k, vals in trace.items():
        limit = steps + 1 if k in ("integration", "observations") else steps
        sliced = vals[:limit]
        out[k] = [
            v
            if isinstance(v, (str, bool, int, float))
            else (np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v))
            for v in sliced
        ]
    return out


def snapshot_backend_state(backend: Any) -> dict[str, Any]:
    """Capture complete MuJoCo physics, visual, controller, observable, and RNG state."""
    import mujoco

    env = backend.env
    sim = env.sim
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    state_spec = (
        int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
        | int(mujoco.mjtState.mjSTATE_USER)
        | int(mujoco.mjtState.mjSTATE_INTEGRATION)
    )
    mj_int = np.empty(mujoco.mj_stateSize(model, state_spec), dtype=np.float64)
    mujoco.mj_getState(model, data, mj_int, state_spec)

    ctrl_arr = np.array(sim.data.ctrl, dtype=np.float64, copy=True)
    qacc_arr = np.array(sim.data.qacc, dtype=np.float64, copy=True)
    qacc_ws = np.array(sim.data.qacc_warmstart, dtype=np.float64, copy=True)
    qfrc_act = np.array(sim.data.qfrc_actuator, dtype=np.float64, copy=True)
    sim_flat = np.asarray(sim.get_state().flatten(), dtype=np.float64).copy()

    visual_state = {
        name: np.array(getattr(data, name), copy=True)
        for name in (
            "xpos",
            "xquat",
            "xmat",
            "xipos",
            "ximat",
            "geom_xpos",
            "geom_xmat",
            "site_xpos",
            "site_xmat",
            "cam_xpos",
            "cam_xmat",
            "light_xpos",
            "light_xdir",
        )
        if hasattr(data, name)
    }
    model_visual_state = {
        name: np.array(getattr(model, name), copy=True)
        for name in ("site_rgba", "geom_rgba", "mat_rgba", "light_active")
        if hasattr(model, name)
    }

    obs_dict_copy = {
        k: np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)
        for k, v in backend._last_obs.items()
    }
    obs_cache_copy = {
        k: np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)
        for k, v in getattr(env, "_obs_cache", {}).items()
    }

    observables_state: dict[str, dict[str, Any]] = {}
    for obs_name, obs_obj in getattr(env, "_observables", {}).items():
        st = {}
        for k, v in obs_obj.__dict__.items():
            if callable(v) or k.startswith("_sensor"):
                continue
            if isinstance(v, np.ndarray):
                st[k] = np.array(v, copy=True)
            elif isinstance(v, (int, float, bool, str, list, tuple, dict, np.number, type(None))):
                st[k] = copy.deepcopy(v)
        observables_state[obs_name] = st

    controllers_state: dict[str, dict[str, Any]] = {}
    grippers_state: dict[str, Any] = {}
    if getattr(env, "robots", None):
        comp_ctrl = getattr(env.robots[0], "composite_controller", None)
        part_ctrls = getattr(comp_ctrl, "part_controllers", {}) if comp_ctrl is not None else {}
        for p_name, c_obj in part_ctrls.items():
            cst = {}
            for k, v in c_obj.__dict__.items():
                if k in ("sim", "model", "data") or callable(v):
                    continue
                if isinstance(v, np.ndarray):
                    cst[k] = np.array(v, copy=True)
                elif isinstance(v, (int, float, bool, str, list, tuple, dict, np.number, type(None))):
                    cst[k] = copy.deepcopy(v)
            controllers_state[p_name] = cst
        grippers = getattr(comp_ctrl, "grippers", {}) if comp_ctrl is not None else {}
        for g_name, g_obj in grippers.items():
            if hasattr(g_obj, "current_action"):
                ca = g_obj.current_action
                grippers_state[g_name] = (
                    np.array(ca, copy=True) if isinstance(ca, np.ndarray) else copy.deepcopy(ca)
                )

    fixture_state: dict[str, Any] = {}
    if hasattr(env, "blender") and env.blender is not None:
        fixture_state["blender_lid_on"] = getattr(env.blender, "_lid_on_blender", False)
        fixture_state["blender_turned_on"] = getattr(env.blender, "_turned_on", False)
        fixture_state["blender_btn_prev"] = getattr(
            env.blender, "_button_contact_prev_timestep", False
        )
    all_fixtures_state: dict[str, dict[str, bool]] = {}
    for fx_name, fx_obj in (getattr(env, "fixtures", None) or {}).items():
        if fx_obj is None:
            continue
        bool_attrs = {
            k: bool(v)
            for k, v in vars(fx_obj).items()
            if k.startswith("_") and not k.startswith("__") and isinstance(v, (bool, np.bool_))
        }
        if bool_attrs:
            all_fixtures_state[str(fx_name)] = bool_attrs
    if all_fixtures_state:
        fixture_state["fixtures_bool_attrs"] = all_fixtures_state

    return {
        "mj_integration": mj_int,
        "ctrl": ctrl_arr,
        "qacc": qacc_arr,
        "qacc_warmstart": qacc_ws,
        "qfrc_actuator": qfrc_act,
        "sim_flat": sim_flat,
        "visual_state": visual_state,
        "model_visual_state": model_visual_state,
        "backend_steps": int(backend.steps),
        "backend_seed": int(backend.seed),
        "last_obs": obs_dict_copy,
        "np_rng": copy.deepcopy(backend._np_rng),
        "py_rng": copy.deepcopy(backend._py_rng),
        "env_timestep": int(env.timestep),
        "env_cur_time": float(env.cur_time),
        "env_done": bool(env.done),
        "obs_cache": obs_cache_copy,
        "observables_state": observables_state,
        "controllers_state": controllers_state,
        "grippers_state": grippers_state,
        "fixture_state": fixture_state,
    }


def restore_backend_state(backend: Any, snap: dict[str, Any]) -> None:
    """Restore a RoboSuiteBackend bit-exactly to a snapshot from `snapshot_backend_state`."""
    import mujoco

    env = backend.env
    sim = env.sim
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)

    for name, values in snap.get("model_visual_state", {}).items():
        if hasattr(model, name):
            getattr(model, name)[:] = values

    state_spec = (
        int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
        | int(mujoco.mjtState.mjSTATE_USER)
        | int(mujoco.mjtState.mjSTATE_INTEGRATION)
    )
    mujoco.mj_setState(model, data, np.asarray(snap["mj_integration"], dtype=np.float64), state_spec)
    sim.data.ctrl[:] = np.asarray(snap["ctrl"], dtype=np.float64)
    if "qacc" in snap:
        sim.data.qacc[:] = np.asarray(snap["qacc"], dtype=np.float64)
    sim.data.qacc_warmstart[:] = np.asarray(snap["qacc_warmstart"], dtype=np.float64)
    if "qfrc_actuator" in snap:
        sim.data.qfrc_actuator[:] = np.asarray(snap["qfrc_actuator"], dtype=np.float64)
    sim.forward()
    sim.data.ctrl[:] = np.asarray(snap["ctrl"], dtype=np.float64)
    if "qacc" in snap:
        sim.data.qacc[:] = np.asarray(snap["qacc"], dtype=np.float64)
    sim.data.qacc_warmstart[:] = np.asarray(snap["qacc_warmstart"], dtype=np.float64)
    if "qfrc_actuator" in snap:
        sim.data.qfrc_actuator[:] = np.asarray(snap["qfrc_actuator"], dtype=np.float64)

    for name, values in snap.get("visual_state", {}).items():
        if hasattr(data, name):
            getattr(data, name)[:] = values
    for name, values in snap.get("model_visual_state", {}).items():
        if hasattr(model, name):
            getattr(model, name)[:] = values

    backend.steps = int(snap["backend_steps"])
    backend.seed = int(snap["backend_seed"])
    backend._last_obs = {
        k: np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)
        for k, v in snap["last_obs"].items()
    }
    backend._np_rng = copy.deepcopy(snap["np_rng"])
    backend._py_rng = copy.deepcopy(snap["py_rng"])

    env.timestep = int(snap["env_timestep"])
    env.cur_time = float(snap["env_cur_time"])
    env.done = bool(snap["env_done"])
    env._obs_cache = {
        k: np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)
        for k, v in snap["obs_cache"].items()
    }

    for obs_name, st in snap.get("observables_state", {}).items():
        obs_obj = env._observables.get(obs_name)
        if obs_obj is not None:
            for k, v in st.items():
                setattr(
                    obs_obj,
                    k,
                    np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v),
                )

    if getattr(env, "robots", None):
        comp_ctrl = getattr(env.robots[0], "composite_controller", None)
        part_ctrls = getattr(comp_ctrl, "part_controllers", {}) if comp_ctrl is not None else {}
        for p_name, cst in snap.get("controllers_state", {}).items():
            c_obj = part_ctrls.get(p_name)
            if c_obj is not None:
                for k, v in cst.items():
                    setattr(
                        c_obj,
                        k,
                        np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v),
                    )
        grippers = getattr(comp_ctrl, "grippers", {}) if comp_ctrl is not None else {}
        for g_name, gst in snap.get("grippers_state", {}).items():
            g_obj = grippers.get(g_name)
            if g_obj is not None and hasattr(g_obj, "current_action"):
                g_obj.current_action = np.array(gst, copy=True) if isinstance(gst, np.ndarray) else copy.deepcopy(gst)

    fx = snap.get("fixture_state", {})
    if hasattr(env, "blender") and env.blender is not None and fx:
        env.blender._lid_on_blender = fx.get("blender_lid_on", False)
        env.blender._turned_on = fx.get("blender_turned_on", False)
        env.blender._button_contact_prev_timestep = fx.get("blender_btn_prev", False)
    env_fixtures = getattr(env, "fixtures", None) or {}
    for fx_name, bool_attrs in fx.get("fixtures_bool_attrs", {}).items():
        fx_obj = env_fixtures.get(fx_name)
        if fx_obj is not None and isinstance(bool_attrs, dict):
            for k, v in bool_attrs.items():
                setattr(fx_obj, k, bool(v))


def make_full_snapshot(
    backend: Any,
    trace: dict[str, list[Any]],
    step_actions_log: list[np.ndarray],
    last_grip_cmd: float,
) -> dict[str, Any]:
    steps = int(backend.steps)
    return {
        "backend_snap": snapshot_backend_state(backend),
        "trace": clone_trace_prefix(trace, steps),
        "step_actions_log": [np.array(a, copy=True) for a in step_actions_log[:steps]],
        "last_grip_cmd": float(last_grip_cmd),
        "control_step": steps,
    }


def restore_full_snapshot(backend: Any, session: Any, full_snap: dict[str, Any]) -> None:
    restore_backend_state(backend, full_snap["backend_snap"])
    steps = int(full_snap["control_step"])
    session.trace = clone_trace_prefix(full_snap["trace"], steps)
    session.step_actions_log = [np.array(a, copy=True) for a in full_snap["step_actions_log"]]
    session._last_grip_cmd = float(full_snap["last_grip_cmd"])
    session._branch.writer.steps = steps
    session._branch.last_observation = backend.observe()
    if state_digest(backend) != session.trace["observations"][-1]:
        raise AssertionError("Bitwise physics state digest mismatch after restore_full_snapshot")


def load_snapshot_bundle(
    directory: str | Path,
    *,
    require_train_dev: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load an immutable `initial/` or `fork_k/` snapshot bundle and verify bitwise physics + state16 equality."""
    require_numerical_environment()
    ensure_upstream_autodagger_on_path()
    patch_robocasa_counter_reset_regions()

    import mujoco
    from robosuite.utils.binding_utils import MjSim

    from autodagger.backends import create_backend
    from autodagger.integrations.openpi import robocasa_policy_input

    bundle_dir = Path(directory)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if require_train_dev:
        validate_train_dev_case(manifest["case"])
    bundle_num_env = manifest.get("numerical_environment") or {}
    if manifest.get("schema") != INITIAL_BUNDLE_SCHEMA or any(
        bundle_num_env.get(k) != v for k, v in PHYSICS_NUMERICAL_ENV.items()
    ):
        raise ValueError("Unsupported snapshot bundle schema or physics numerical environment")
    if manifest["mujoco_version"] != mujoco.__version__:
        raise ValueError(f"MuJoCo version mismatch: {manifest['mujoco_version']} != {mujoco.__version__}")
    for fname, expected_sha in manifest["files"].items():
        if file_sha256(bundle_dir / fname) != expected_sha:
            raise ValueError(f"Bundle file SHA-256 mismatch for {fname}")

    backend = create_backend(manifest["backend_spec"])
    try:
        with patch.object(
            MjSim,
            "from_xml_string",
            side_effect=lambda xml: MjSim(mujoco.MjModel.from_binary_path(str(bundle_dir / "model.mjb"))),
        ):
            backend.reset(manifest["case"]["seed"])
        if backend.fingerprint() != manifest["fingerprint"]:
            raise ValueError("Compiled MuJoCo model fingerprint differs from manifest")

        with np.load(bundle_dir / "state.npz", allow_pickle=False) as saved:
            snap = pickle.loads(saved["serialized_state_u8"].tobytes())
            saved_sim_flat = np.asarray(saved["sim_state_flattened"], dtype=np.float64)
            saved_state16 = np.asarray(saved["raw_state16"], dtype=np.float32)
            saved_mj_int = np.asarray(saved["mj_integration"], dtype=np.float64)

        restore_backend_state(backend, snap)
        obs = backend.observe()
        if obs.metadata.get("image_origin") is None:
            obs.metadata["image_origin"] = "top_left"
        req = robocasa_policy_input(obs)

        restored_sim_flat = np.asarray(backend.env.sim.get_state().flatten(), dtype=np.float64)
        sim_flat_diff = float(np.max(np.abs(restored_sim_flat - saved_sim_flat)))
        state16_diff = float(np.max(np.abs(req["observation/state"] - saved_state16)))
        if sim_flat_diff != 0.0 or state16_diff != 0.0:
            raise AssertionError(
                f"Snapshot bundle bitwise physics restore failed: sim={sim_flat_diff}, state16={state16_diff}"
            )
        if backend.steps != manifest["control_step"]:
            raise ValueError("Restored control_step mismatch")
        require_exact(backend.snapshot()["integration"], saved_mj_int, "restored mj_integration")

        # Refresh camera images under active GL backend (`egl` or `osmesa`) while preserving exact RNG state
        active_gl = os.environ.get("MUJOCO_GL", "egl")
        bundle_gl = bundle_num_env.get("MUJOCO_GL", "osmesa")
        if active_gl != bundle_gl and hasattr(backend.env, "_get_observations"):
            np_rng_saved = copy.deepcopy(backend._np_rng)
            py_rng_saved = copy.deepcopy(backend._py_rng)
            fresh_obs = backend.env._get_observations(force_update=True)
            backend._last_obs = {
                k: np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)
                for k, v in fresh_obs.items()
            }
            backend._np_rng = np_rng_saved
            backend._py_rng = py_rng_saved

        verification = {
            "sim_flat_max_abs_diff": sim_flat_diff,
            "state16_max_abs_diff": state16_diff,
            "gl_backend": active_gl,
            "physics_bitwise_identical": True,
        }
        return backend, {"manifest": manifest, "verification": verification}
    except BaseException:
        backend.close()
        raise


def load_initial_bundle(directory: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load an immutable `Train-Dev` `initial/` source bundle and verify bitwise physics + state16 equality."""
    return load_snapshot_bundle(directory, require_train_dev=True)


def create_fresh_eval_backend(
    *,
    task: str,
    split: str,
    seed: int,
    horizon: int | None = None,
) -> Any:
    """Create and deterministically reset a RoboCasa evaluation backend with official task horizon."""
    require_numerical_environment()
    ensure_upstream_autodagger_on_path()
    patch_robocasa_counter_reset_regions()
    from autodagger.backends import create_backend

    eff_horizon = (
        int(horizon)
        if (horizon is not None and int(horizon) > 0)
        else resolve_official_task_horizon(str(task))
    )
    spec = {
        "kind": "robosuite",
        "config": {
            "factory": "autodagger.backends.robosuite:create_robocasa",
            "factory_kwargs": {
                "camera_depths": False,
                "camera_heights": 256,
                "camera_names": [
                    "robot0_agentview_left",
                    "robot0_agentview_right",
                    "robot0_eye_in_hand",
                ],
                "camera_widths": 256,
                "env_name": str(task),
                "horizon": eff_horizon,
                "render_onscreen": False,
                "robots": "PandaOmron",
                "split": str(split),
            },
        },
    }
    backend = create_backend(spec)
    try:
        backend.reset(int(seed))
        return backend
    except BaseException:
        backend.close()
        raise


def ensure_initial_bundle(
    source_dir: str | Path,
    *,
    task: str,
    seed: int,
    horizon: int | None = None,
) -> Path:
    """Materialize an immutable `Train-Dev` `initial/` bundle on first touch for legal dev seeds (`0..29`, `100..199`, `>=250`)."""
    src_path = Path(source_dir)
    init_dir = src_path / "initial"
    if (init_dir / "manifest.json").is_file():
        return init_dir

    case = {
        "partition": "Train-Dev",
        "seed": int(seed),
        "split": "pretrain",
        "task": str(task),
    }
    validate_train_dev_case(case)
    require_numerical_environment()
    ensure_upstream_autodagger_on_path()
    patch_robocasa_counter_reset_regions()

    import shutil

    import mujoco

    from autodagger.integrations.openpi import robocasa_policy_input

    src_path.mkdir(parents=True, exist_ok=True)
    tmp_dir = src_path / f".initial.tmp_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    backend = create_fresh_eval_backend(
        task=str(task),
        split="pretrain",
        seed=int(seed),
        horizon=horizon,
    )
    spec = copy.deepcopy(backend.spec)
    try:
        model = getattr(backend.env.sim.model, "_model", backend.env.sim.model)
        model_mjb = tmp_dir / "model.mjb"
        mujoco.mj_saveModel(model, str(model_mjb), None)

        snap = snapshot_backend_state(backend)
        obs = backend.observe()
        if obs.metadata.get("image_origin") is None:
            obs.metadata["image_origin"] = "top_left"
        req = robocasa_policy_input(obs)

        state_npz = tmp_dir / "state.npz"
        np.savez_compressed(
            state_npz,
            serialized_state_u8=np.frombuffer(pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL), dtype=np.uint8),
            sim_state_flattened=np.asarray(backend.env.sim.get_state().flatten(), dtype=np.float64),
            raw_state16=np.asarray(req["observation/state"], dtype=np.float32),
            mj_integration=np.asarray(backend.snapshot()["integration"], dtype=np.float64),
        )

        active_gl = os.environ.get("MUJOCO_GL", "egl")
        num_env = {
            "MUJOCO_GL": active_gl,
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", active_gl),
            **PHYSICS_NUMERICAL_ENV,
        }
        if active_gl == "osmesa":
            num_env["LP_NUM_THREADS"] = os.environ.get("LP_NUM_THREADS", "1")

        manifest = {
            "backend_spec": spec,
            "case": case,
            "control_step": int(backend.steps),
            "failure_mode": "initial",
            "files": {
                "model.mjb": file_sha256(model_mjb),
                "state.npz": file_sha256(state_npz),
            },
            "fingerprint": backend.fingerprint(),
            "mujoco_version": mujoco.__version__,
            "numerical_environment": num_env,
            "observation_sha256": observation_digest(backend),
            "schema": INITIAL_BUNDLE_SCHEMA,
            "task_language": str(obs.metadata["task_language"]),
        }
        write_json_exclusive(tmp_dir / "manifest.json", manifest)
        if not init_dir.exists():
            os.replace(tmp_dir, init_dir)
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return init_dir
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        backend.close()


def strict_replay_from_t0(
    initial_dir: str | Path | None,
    reference: dict[str, np.ndarray],
    *,
    backend: Any = None,
    t0_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fast pure-physics open-loop replay from `t=0`, asserting zero physics drift & `final_success`."""
    owns_backend = backend is None
    if t0_snapshot is not None:
        if backend is None:
            raise ValueError("strict_replay_from_t0(t0_snapshot=...) requires an open backend")
        snap = t0_snapshot.get("backend_snap", t0_snapshot)
        restore_backend_state(backend, snap)
        sim_flat_diff = 0.0
        saved_sim_flat = snap.get("sim_state_flattened") if isinstance(snap, dict) else None
        if saved_sim_flat is not None:
            saved_arr = np.asarray(saved_sim_flat, dtype=np.float64)
            restored_sim_flat = np.asarray(backend.env.sim.get_state().flatten(), dtype=np.float64)
            sim_flat_diff = float(np.max(np.abs(restored_sim_flat - saved_arr)))
            if sim_flat_diff != 0.0:
                raise AssertionError(f"t=0 restore sim_flat_diff={sim_flat_diff} != 0.0")
        restoration = {
            "verification": {
                "sim_flat_max_abs_diff": sim_flat_diff,
                "physics_bitwise_identical": True,
                "reused_compiled_backend": True,
                "source": "t0_snapshot",
            }
        }
    elif owns_backend:
        if initial_dir is None:
            raise ValueError("strict_replay_from_t0 requires initial_dir when backend is None")
        backend, restoration = load_initial_bundle(Path(initial_dir))
    else:
        if initial_dir is None:
            raise ValueError("strict_replay_from_t0 requires initial_dir or t0_snapshot")
        bundle_dir = Path(initial_dir)
        with np.load(bundle_dir / "state.npz", allow_pickle=False) as saved:
            snap = pickle.loads(saved["serialized_state_u8"].tobytes())
            saved_sim_flat = np.asarray(saved["sim_state_flattened"], dtype=np.float64)
            saved_mj_int = np.asarray(saved["mj_integration"], dtype=np.float64)
        restore_backend_state(backend, snap)
        restored_sim_flat = np.asarray(backend.env.sim.get_state().flatten(), dtype=np.float64)
        sim_flat_diff = float(np.max(np.abs(restored_sim_flat - saved_sim_flat)))
        if sim_flat_diff != 0.0:
            raise AssertionError(f"t=0 restore sim_flat_diff={sim_flat_diff} != 0.0")
        require_exact(backend.snapshot()["integration"], saved_mj_int, "restored mj_integration")
        restoration = {
            "verification": {
                "sim_flat_max_abs_diff": sim_flat_diff,
                "physics_bitwise_identical": True,
                "reused_compiled_backend": True,
            }
        }

    observables = getattr(backend.env, "_observables", {}) or {}
    prev_enabled: dict[str, bool] = {}
    try:
        require_exact(backend.snapshot()["integration"], reference["integration"][0], "t=0 integration")
        for obs_name, obs_obj in observables.items():
            if hasattr(obs_obj, "set_enabled"):
                prev_enabled[obs_name] = bool(getattr(obs_obj, "_enabled", True))
                obs_obj.set_enabled(False)

        spec_low, spec_high = backend.env.action_spec
        use_controller_bounds = str(getattr(backend, "action_bounds", "strict")) == "controller"
        ref_actions = np.asarray(reference["actions"], dtype=np.float32)
        ref_success = np.asarray(reference["success"], dtype=np.bool_)
        ref_terminated = np.asarray(reference["terminated"], dtype=np.bool_)
        ref_truncated = np.asarray(reference["truncated"], dtype=np.bool_)

        for idx, action in enumerate(ref_actions):
            raw_act = np.asarray(action, dtype=np.float32)
            act = (
                raw_act
                if use_controller_bounds
                else np.clip(raw_act, spec_low, spec_high).astype(np.float32)
            )
            res = backend.step(act)
            require_exact(
                backend.snapshot()["integration"],
                reference["integration"][idx + 1],
                f"step {idx + 1} integration",
            )
            if bool(res.success) != bool(ref_success[idx]):
                raise AssertionError(f"Step {idx + 1} success mismatch: {res.success} != {ref_success[idx]}")
            if bool(res.terminated) != bool(ref_terminated[idx]):
                raise AssertionError(
                    f"Step {idx + 1} terminated mismatch: {res.terminated} != {ref_terminated[idx]}"
                )
            if bool(res.truncated) != bool(ref_truncated[idx]):
                raise AssertionError(
                    f"Step {idx + 1} truncated mismatch: {res.truncated} != {ref_truncated[idx]}"
                )

        return {
            "strict_replay_passed": True,
            "max_abs_diff": 0.0,
            "fresh_backend": bool(owns_backend),
            "physics_bitwise_exact": True,
            "observations_bitwise_exact": False,
            "steps": int(len(ref_actions)),
            "restoration": restoration["verification"],
            "final_success": bool(backend.verify()),
        }
    finally:
        for obs_name, was_enabled in prev_enabled.items():
            obs_obj = observables.get(obs_name)
            if obs_obj is not None and hasattr(obs_obj, "set_enabled"):
                obs_obj.set_enabled(was_enabled)
        if owns_backend:
            backend.close()


def extract_proprio_summary(backend_or_env: Any) -> dict[str, Any]:
    """Extract strictly non-privileged robot proprioception (EEF pose, qpos, opening_m, fingers_stopped)."""
    from .robot_control import matrix_quat

    env = backend_or_env.env if hasattr(backend_or_env, "env") else backend_or_env
    robot = env.robots[0]
    site = robot.eef_site_id["right"]
    pos = np.array(env.sim.data.site_xpos[site], dtype=np.float64, copy=True)
    rot = np.array(env.sim.data.site_xmat[site], dtype=np.float64, copy=True).reshape(3, 3)
    quat = matrix_quat(rot)
    arm_ctrl = robot.composite_controller.part_controllers["right"]
    arm_qpos = np.array(env.sim.data.qpos[arm_ctrl.qpos_index], dtype=np.float64, copy=True)
    g_pos_idx = getattr(robot, "_ref_gripper_joint_pos_indexes", {}).get("right")
    g_vel_idx = getattr(robot, "_ref_gripper_joint_vel_indexes", {}).get("right")
    if g_pos_idx is not None and g_vel_idx is not None:
        g_qpos = np.array(env.sim.data.qpos[g_pos_idx], dtype=np.float64, copy=True)
        g_qvel = np.array(env.sim.data.qvel[g_vel_idx], dtype=np.float64, copy=True)
    else:
        raw_obs = getattr(backend_or_env, "_last_obs", None) or env._get_observations()
        g_qpos = np.asarray(raw_obs.get("robot0_gripper_qpos", [0.02, 0.02]), dtype=np.float64)
        g_qvel = np.asarray(raw_obs.get("robot0_gripper_qvel", [0.0, 0.0]), dtype=np.float64)
    opening_m = float(np.sum(np.abs(g_qpos)))
    vel_norm = float(np.linalg.norm(g_qvel))
    fingers_stopped = bool(vel_norm < 0.015 and 0.002 < opening_m < 0.075)
    return {
        "eef_pos": [round(float(x), 5) for x in pos],
        "eef_quat": [round(float(x), 5) for x in quat],
        "arm_qpos": [round(float(x), 5) for x in arm_qpos],
        "opening_m": round(float(opening_m), 5),
        "gripper_vel_norm": round(float(vel_norm), 5),
        "fingers_stopped": bool(fingers_stopped),
    }


def public_observation(observation: Any, step: int) -> dict[str, Any]:
    """Filter observation values to strictly non-privileged proprioceptive fields."""
    return {
        "control_step": int(step),
        "values": {k: v for k, v in observation.values.items() if k in PUBLIC_OBSERVATION_FIELDS},
        "metadata": {
            k: v
            for k, v in observation.metadata.items()
            if k in {"task", "task_language", "image_origin"}
        },
        "cameras": list(observation.rgb),
    }


def resolve_camera(camera: str, cameras: Any) -> str:
    cam_list = list(cameras)
    if camera in cam_list:
        return camera
    suffix = {
        "left": "agentview_left",
        "head": "agentview_left",
        "right": "agentview_right",
        "wrist": "eye_in_hand",
        "hand": "eye_in_hand",
    }.get(str(camera))
    matches = [name for name in cam_list if suffix and name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Camera {camera!r} must uniquely match one of {cam_list}")
    return matches[0]


def render_top_left_views(backend: Any) -> dict[str, np.ndarray]:
    """Return top-left uint8 RGB images for `left`, `right`, `wrist` from current observation."""
    obs = backend.observe()
    flip = obs.metadata.get("image_origin") == "bottom_left"
    out: dict[str, np.ndarray] = {}
    for key, alias in (
        ("robot0_agentview_left", "left"),
        ("robot0_agentview_right", "right"),
        ("robot0_eye_in_hand", "wrist"),
    ):
        img = np.asarray(obs.rgb[key], dtype=np.uint8)
        out[alias] = np.flipud(img).copy() if flip else img.copy()
    return out


def annotate_pixel_ruler(
    rgb: np.ndarray,
    *,
    step: int = 32,
    markers: list[tuple[float, float, str]] | None = None,
) -> np.ndarray:
    """Overlay exact 1:1 coordinate ticks (`u` top, `v` left) & subtle 32px cross-dots without changing HxW."""
    from PIL import ImageDraw

    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    base = Image.fromarray(arr.copy()).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Subtle 3px cross-dots at interior grid intersections (minimal occlusion, exact pixel alignment)
    for y in range(step, h, step):
        for x in range(step, w, step):
            draw.line([(x - 2, y), (x + 2, y)], fill=(255, 255, 255, 95), width=1)
            draw.line([(x, y - 2), (x, y + 2)], fill=(255, 255, 255, 95), width=1)

    # Compact edge ticks + numeric coordinate pills along top (u) and left (v) borders
    for x in range(step, w, step):
        draw.line([(x, 0), (x, 4)], fill=(255, 230, 80, 220), width=1)
        lbl = str(x)
        lx = max(2, min(w - 22, x - (len(lbl) * 3)))
        draw.rectangle([(lx - 1, 4), (lx + len(lbl) * 6, 13)], fill=(0, 0, 0, 145))
        draw.text((lx, 3), lbl, fill=(255, 240, 120, 235))
    for y in range(step, h, step):
        draw.line([(0, y), (4, y)], fill=(255, 230, 80, 220), width=1)
        lbl = str(y)
        ly = max(14, min(h - 11, y - 5))
        draw.rectangle([(4, ly), (5 + len(lbl) * 6, ly + 9)], fill=(0, 0, 0, 145))
        draw.text((5, ly - 1), lbl, fill=(255, 240, 120, 235))

    # Optional probed pixel markers (used by `observe_geometry` for instant visual verification)
    if markers:
        for mx, my, tag in markers:
            ix, iy = int(round(float(mx))), int(round(float(my)))
            if 0 <= ix < w and 0 <= iy < h:
                draw.line([(max(0, ix - 6), iy), (min(w - 1, ix + 6), iy)], fill=(255, 50, 50, 245), width=1)
                draw.line([(ix, max(0, iy - 6)), (ix, min(h - 1, iy + 6))], fill=(255, 50, 50, 245), width=1)
                draw.ellipse([(ix - 2, iy - 2), (ix + 2, iy + 2)], outline=(255, 255, 80, 255))
                if tag:
                    tx = min(w - 24, ix + 5)
                    ty = max(14, iy - 10)
                    draw.rectangle([(tx - 1, ty), (tx + len(tag) * 6, ty + 10)], fill=(0, 0, 0, 185))
                    draw.text((tx, ty - 1), tag, fill=(255, 255, 100, 255))

    merged = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(merged, dtype=np.uint8)


def make_dual_256(left_rgb: np.ndarray, wrist_rgb: np.ndarray) -> np.ndarray:
    l256 = np.asarray(
        Image.fromarray(left_rgb).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8
    )
    w256 = np.asarray(
        Image.fromarray(wrist_rgb).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8
    )
    return np.concatenate([l256, w256], axis=1)


def open_pi05_client(port: int) -> Any:
    """Connect to the local OpenPI `pi0.5` policy server and verify metadata."""
    ensure_upstream_autodagger_on_path()
    from autodagger.integrations.openpi import _LocalOpenPIClient

    client = _LocalOpenPIClient(int(port))
    metadata = client.get_server_metadata()
    if (
        metadata.get("supports_explicit_noise") is not True
        or metadata.get("action_horizon") != 50
        or metadata.get("num_denoising_steps") != 10
    ):
        client.close()
        raise ValueError(f"Unexpected OpenPI policy server metadata on port {port}: {metadata}")
    return client
