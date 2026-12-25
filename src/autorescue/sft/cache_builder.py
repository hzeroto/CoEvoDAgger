"""Replay simulator trajectories and build the OpenPI training cache.

Handles isolated simulation and policy virtual environments cleanly:
  - **Stage 1 (`sim-venv`: MuJoCo + RoboCasa + EGL/OSMesa)**:
    Replays `clean_bank/<source_id>/trajectory.npz` from `SAMPLING_SOURCES_DIR/<source_id>/initial`,
    asserting bitwise MuJoCo integration state equality (`max_abs_diff == 0.0`)
    at every step `t = 0..T`, and writes intermediate `raw_replay/<episode_uid>.raw.npz` containing
    exact `robocasa_policy_input(obs)` RGB/state/prompt + `native_to_policy_action` 12D actions.
  - **Stage 2 (`pi05-venv`: OpenPI + JAX CPU + SentencePiece)**:
    Transforms `raw_replay/<episode_uid>.raw.npz` through `RobocasaInputs -> Normalize ->
    ResizeImages(224,224) -> TokenizePrompt -> PadStatesAndActions(32)` into final training cache
    `episodes/<episode_uid>.npz` + `index.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .config import PROMPT_MAX_TOKENS, RAW_ACTION_DIM, STATE_PAD_DIM, assert_seed_in_split
from .dataset import (
    discover_clean_bank_records,
    read_npz_identity_metadata,
    resolve_verified_episode_identity,
)
from .sanitizer import canonicalize_native_action_12d, reconstruct_step_segments

DEFAULT_CKPT_DIR = Path(
    os.environ.get("AUTODAGGER_PI05_CKPT_DIR", "checkpoints/pi05_pretrain_human300/multitask_learning/75000")
)
DEFAULT_SOURCES_DIR = Path(os.environ.get("AUTORESCUE_SOURCES_DIR", "runs/sources"))
DEFAULT_SIM_PYTHON = Path(os.environ.get("AUTODAGGER_SIM_PYTHON", sys.executable))
DEFAULT_PI05_PYTHON = Path(os.environ.get("AUTODAGGER_PI05_PYTHON", sys.executable))
DEFAULT_OPENPI_DATA_HOME = os.environ.get(
    "OPENPI_DATA_HOME",
    ".cache/openpi",
)

_WORKER_STEP_TRANSFORM: Any = None
_WORKER_CKPT_DIR: str = ""


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _get_openpi_step_transform(ckpt_dir: Path) -> Any:
    global _WORKER_STEP_TRANSFORM, _WORKER_CKPT_DIR
    ckpt_str = str(ckpt_dir.resolve())
    if _WORKER_STEP_TRANSFORM is not None and _WORKER_CKPT_DIR == ckpt_str:
        return _WORKER_STEP_TRANSFORM

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)

    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.policies.robocasa_policy import RobocasaInputs
    from openpi.shared import normalize

    config = Pi0Config(pi05=True, max_token_len=PROMPT_MAX_TOKENS)
    norm_stats = normalize.load(ckpt_dir / "assets")
    _WORKER_STEP_TRANSFORM = transforms.compose(
        [
            RobocasaInputs(config.action_dim, config.model_type),
            transforms.Normalize(norm_stats, use_quantiles=False),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(
                PaligemmaTokenizer(config.max_token_len),
                discrete_state_input=True,
            ),
            transforms.PadStatesAndActions(config.action_dim),
        ]
    )
    _WORKER_CKPT_DIR = ckpt_str
    return _WORKER_STEP_TRANSFORM


def replay_raw_one_episode(job: dict[str, Any]) -> dict[str, Any]:
    """Stage 1 (`sim-venv`): Replay from `t=0`, verify zero drift, and write `.raw.npz`."""
    from ..core.sim_io import (
        ensure_initial_bundle,
        ensure_upstream_autodagger_on_path,
        load_initial_bundle,
        new_trace,
        record_step,
        require_exact,
        require_numerical_environment,
    )

    require_numerical_environment()
    if os.environ.get("MUJOCO_GL") == "egl" and not os.environ.get("MUJOCO_EGL_DEVICE_ID"):
        gpu_devs = resolve_visible_gpu_ids()
        if gpu_devs:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_devs[int(job.get("seed", 0)) % len(gpu_devs)])
    ensure_upstream_autodagger_on_path()
    from autodagger.integrations.openpi import (
        native_to_policy_action,
        policy_action_indices,
        robocasa_policy_input,
    )

    out_npz = Path(job["out_npz"])
    raw_npz = Path(job["raw_npz"])
    if (out_npz.is_file() or raw_npz.is_file()) and not bool(job.get("overwrite", False)):
        return {"episode_uid": job["episode_uid"], "raw_npz": str(raw_npz), "reused": True}

    assert_seed_in_split(int(job["seed"]), "train_dev", env_split="pretrain")
    with np.load(job["trajectory_npz"], allow_pickle=False) as tr:
        ref_actions = np.asarray(tr["actions"], dtype=np.float32)
        ref_integration = np.asarray(tr["integration"], dtype=np.float64)

    summary = json.loads(Path(job["summary_json"]).read_text(encoding="utf-8"))
    t_total = int(ref_actions.shape[0])
    if t_total < 1:
        raise ValueError(f"Empty trajectory in {job['trajectory_npz']}")

    is_self_cotrain = (
        bool(job.get("is_cotrain", False))
        or bool(summary.get("student_self_succeeded", False))
        or (
            int(summary.get("teacher_trunk_steps", -1)) == 0
            and int(summary.get("vla_handback_steps", 0)) == 0
        )
    )
    prov = reconstruct_step_segments(summary, t_total, is_cotrain=is_self_cotrain)

    obs_img_list: list[np.ndarray] = []
    obs_wrist_list: list[np.ndarray] = []
    obs_right_list: list[np.ndarray] = []
    obs_state = np.zeros((t_total, 16), dtype=np.float32)
    raw_policy_actions = np.zeros((t_total, RAW_ACTION_DIM), dtype=np.float32)
    prompt_str = ""

    init_dir = Path(job["initial_dir"])
    if not init_dir.is_dir():
        ensure_initial_bundle(
            init_dir.parent,
            task=str(job["task"]),
            seed=int(job["seed"]),
        )
    backend, _ = load_initial_bundle(init_dir)
    try:
        order = policy_action_indices(backend.env)
        live_trace = new_trace(backend)
        require_exact(live_trace["integration"][0], ref_integration[0], "t=0 integration")

        for t in range(t_total):
            obs = backend.observe()
            if obs.metadata.get("image_origin") is None:
                obs.metadata["image_origin"] = "top_left"
            inp = robocasa_policy_input(obs)
            if t == 0:
                prompt_str = str(inp["prompt"])
            obs_img_list.append(np.asarray(inp["observation/image"], dtype=np.uint8))
            obs_wrist_list.append(np.asarray(inp["observation/wrist_image"], dtype=np.uint8))
            obs_right_list.append(np.asarray(inp["observation/right_image"], dtype=np.uint8))
            obs_state[t] = np.asarray(inp["observation/state"], dtype=np.float32)
            raw_policy_actions[t] = canonicalize_native_action_12d(
                ref_actions[t, order],
                to_policy_fn=native_to_policy_action,
            )

            record_step(backend, ref_actions[t], live_trace)
            require_exact(live_trace["integration"][-1], ref_integration[t + 1], f"step {t + 1} integration")

        if not bool(backend.verify()):
            raise AssertionError(f"Replayed trajectory {job['source_id']} did not satisfy backend.verify() at end")
    finally:
        backend.close()

    raw_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = raw_npz.with_name(f".{raw_npz.stem}.tmp_{os.getpid()}.npz")
    raw_extra: dict[str, Any] = {}
    if job.get("task"):
        raw_extra["task"] = np.asarray([str(job["task"])])
    if job.get("split"):
        raw_extra["split"] = np.asarray([str(job["split"]).strip().lower()])
    if job.get("seed") is not None:
        raw_extra["seed"] = np.int64(int(job["seed"]))
    np.savez_compressed(
        tmp_raw,
        obs_image=np.stack(obs_img_list, axis=0),
        obs_wrist_image=np.stack(obs_wrist_list, axis=0),
        obs_right_image=np.stack(obs_right_list, axis=0),
        obs_state=obs_state,
        prompt=np.asarray(prompt_str),
        raw_policy_actions=raw_policy_actions,
        step_segments=prov.step_segments,
        s0_step=np.int32(prov.s0_step),
        call_steps=np.asarray(prov.call_steps, dtype=np.int32),
        handback_steps=np.asarray(prov.handback_steps, dtype=np.int32),
        **raw_extra,
    )
    tmp_raw.replace(raw_npz)
    return {"episode_uid": job["episode_uid"], "raw_npz": str(raw_npz), "steps": t_total, "reused": False}


def tokenize_raw_one_episode(
    job: dict[str, Any],
    *,
    step_transform_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stage 2 (`pi05-venv`): Transform `.raw.npz` into tokenized `224x224` OpenPI cache `.npz`."""
    out_npz = Path(job["out_npz"])
    raw_npz = Path(job["raw_npz"])

    summary_path = Path(job["summary_json"])
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    ep_label = str(job.get("episode_uid") or out_npz.stem)

    if out_npz.is_file() and not bool(job.get("overwrite", False)):
        with np.load(out_npz, allow_pickle=False) as existing_npz:
            existing_meta = read_npz_identity_metadata(existing_npz, ep_label)
        ep_task, ep_split, ep_seed = resolve_verified_episode_identity(
            job,
            summary_obj=summary,
            npz_meta=existing_meta,
            require_explicit_split=True,
            require_seed=True,
            require_task=True,
        )
        assert_seed_in_split(ep_seed, "train_dev", env_split=ep_split)
        task_display = str(job.get("task") or summary.get("task") or ep_task)
        return {
            "episode_uid": job["episode_uid"],
            "round_index": int(job["round_index"]),
            "source_id": job["source_id"],
            "task": task_display,
            "seed": ep_seed,
            "split": ep_split,
            "is_cotrain": bool(job.get("is_cotrain", False)),
            "npz_path": str(out_npz),
            "summary_json": str(job["summary_json"]),
            "s0_step": int(summary.get("s0_step", summary.get("student_prefix_steps", 0))),
            "steps": int(summary.get("total_exported_steps", 0)),
            "file_sha256": _file_sha256(out_npz),
            "reused_existing": True,
        }

    step_transform = step_transform_override or _get_openpi_step_transform(Path(job["ckpt_dir"]))
    with np.load(raw_npz, allow_pickle=False) as raw_data:
        raw_meta = read_npz_identity_metadata(raw_data, ep_label)
        ep_task, ep_split, ep_seed = resolve_verified_episode_identity(
            job,
            summary_obj=summary,
            npz_meta=raw_meta,
            require_explicit_split=True,
            require_seed=True,
            require_task=True,
        )
        assert_seed_in_split(ep_seed, "train_dev", env_split=ep_split)
        task_display = str(job.get("task") or summary.get("task") or ep_task)
        obs_img = raw_data["obs_image"]
        obs_wrist = raw_data["obs_wrist_image"]
        obs_right = raw_data["obs_right_image"]
        obs_state = raw_data["obs_state"]
        prompt_str = str(raw_data["prompt"].item())
        raw_policy_actions = raw_data["raw_policy_actions"].astype(np.float32).copy()
        step_segments = raw_data["step_segments"].copy()
        s0_step = int(np.asarray(raw_data["s0_step"]).reshape(-1)[0])
        call_steps = np.asarray(raw_data["call_steps"], dtype=np.int32).copy()
        handback_steps = np.asarray(raw_data["handback_steps"], dtype=np.int32).copy()

        t_total = int(raw_policy_actions.shape[0])
        base_rgb = np.zeros((t_total, 224, 224, 3), dtype=np.uint8)
        left_rgb = np.zeros((t_total, 224, 224, 3), dtype=np.uint8)
        right_rgb = np.zeros((t_total, 224, 224, 3), dtype=np.uint8)
        norm_state = np.zeros((t_total, STATE_PAD_DIM), dtype=np.float32)
        tok_prompt = np.zeros((t_total, PROMPT_MAX_TOKENS), dtype=np.int32)
        tok_mask = np.zeros((t_total, PROMPT_MAX_TOKENS), dtype=np.bool_)

        for t in range(t_total):
            inp = {
                "observation/image": obs_img[t],
                "observation/wrist_image": obs_wrist[t],
                "observation/right_image": obs_right[t],
                "observation/state": obs_state[t],
                "prompt": prompt_str,
            }
            transformed = step_transform(inp)
            base_rgb[t] = np.asarray(transformed["image"]["base_0_rgb"], dtype=np.uint8)
            left_rgb[t] = np.asarray(transformed["image"]["left_wrist_0_rgb"], dtype=np.uint8)
            right_rgb[t] = np.asarray(transformed["image"]["right_wrist_0_rgb"], dtype=np.uint8)
            norm_state[t] = np.asarray(transformed["state"], dtype=np.float32)
            tok_prompt[t] = np.asarray(transformed["tokenized_prompt"], dtype=np.int32)
            tok_mask[t] = np.asarray(transformed["tokenized_prompt_mask"], dtype=np.bool_)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(f".{out_npz.stem}.tmp_{os.getpid()}.npz")
    np.savez_compressed(
        tmp_npz,
        base_0_rgb=base_rgb,
        left_wrist_0_rgb=left_rgb,
        right_wrist_0_rgb=right_rgb,
        norm_state=norm_state,
        tokenized_prompt=tok_prompt,
        tokenized_prompt_mask=tok_mask,
        raw_policy_actions=raw_policy_actions,
        step_segments=step_segments,
        s0_step=np.int32(s0_step),
        call_steps=call_steps,
        handback_steps=handback_steps,
        task=np.asarray([task_display]),
        split=np.asarray([ep_split]),
        seed=np.int64(ep_seed),
    )
    tmp_npz.replace(out_npz)

    if not bool(job.get("keep_raw_replay", False)) and raw_npz.is_file():
        raw_npz.unlink(missing_ok=True)

    return {
        "episode_uid": job["episode_uid"],
        "round_index": int(job["round_index"]),
        "source_id": job["source_id"],
        "task": task_display,
        "seed": ep_seed,
        "split": ep_split,
        "is_cotrain": bool(job.get("is_cotrain", False)),
        "npz_path": str(out_npz),
        "summary_json": str(job["summary_json"]),
        "s0_step": int(s0_step),
        "call_steps": [int(x) for x in call_steps.tolist()],
        "handback_steps": [int(x) for x in handback_steps.tolist()],
        "steps": t_total,
        "file_sha256": _file_sha256(out_npz),
        "reused_existing": False,
    }


def _run_stage_batch_in_process(
    stage_name: str,
    jobs: list[dict[str, Any]],
    workers: int,
) -> list[dict[str, Any]]:
    fn = replay_raw_one_episode if stage_name == "replay_raw" else tokenize_raw_one_episode
    if int(workers) <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        futs = {pool.submit(fn, j): j["episode_uid"] for j in jobs}
        for fut in as_completed(futs):
            out.append(fut.result())
    return out


def resolve_visible_gpu_ids(env: Mapping[str, str] | None = None) -> list[int]:
    """Return physical GPU IDs strictly within `AUTORESCUE_EGL_DEVICES` / `CUDA_VISIBLE_DEVICES`."""
    src = os.environ if env is None else env
    explicit = str(src.get("AUTORESCUE_EGL_DEVICES", "")).strip()
    if explicit:
        return [int(tok.strip()) for tok in explicit.split(",") if tok.strip().isdigit()]
    if "CUDA_VISIBLE_DEVICES" in src:
        cuda_vis = str(src.get("CUDA_VISIBLE_DEVICES", "")).strip()
        if not cuda_vis or cuda_vis.lower() in ("none", "-1"):
            return []
        ids = [int(tok.strip()) for tok in cuda_vis.split(",") if tok.strip().isdigit()]
        if ids:
            return ids
    return sorted(
        int(p.name.replace("nvidia", ""))
        for p in Path("/dev").glob("nvidia[0-9]*")
        if p.name.replace("nvidia", "").isdigit()
    )


def _invoke_stage_subprocess(
    python_exe: Path,
    stage_name: str,
    jobs_json_path: Path,
    results_json_path: Path,
    workers: int,
) -> list[dict[str, Any]]:
    repo_src = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    cur_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}:{cur_pp}" if cur_pp else repo_src

    if stage_name == "replay_raw":
        default_gl = "egl" if resolve_visible_gpu_ids(env) else "osmesa"
        env.setdefault("MUJOCO_GL", default_gl)
        env.setdefault("PYOPENGL_PLATFORM", default_gl)
        if env.get("MUJOCO_GL") == "osmesa":
            env.setdefault("LP_NUM_THREADS", "1")
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_CORETYPE"] = "Haswell"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["JAX_PLATFORMS"] = "cpu"
        env.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)

    code = (
        "import json, sys; "
        "from pathlib import Path; "
        "from autorescue.sft.cache_builder import _run_stage_batch_in_process; "
        "jobs = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')); "
        "res = _run_stage_batch_in_process(sys.argv[2], jobs, int(sys.argv[3])); "
        "Path(sys.argv[4]).write_text(json.dumps(res, indent=2), encoding='utf-8')"
    )
    subprocess.run(
        [
            str(python_exe),
            "-u",
            "-c",
            code,
            str(jobs_json_path),
            stage_name,
            str(int(workers)),
            str(results_json_path),
        ],
        env=env,
        check=True,
    )
    return json.loads(results_json_path.read_text(encoding="utf-8"))


def materialize_clean_banks_to_cache(
    bank_or_run_dirs: Sequence[str | Path],
    out_cache_dir: str | Path,
    *,
    sources_dir: str | Path = DEFAULT_SOURCES_DIR,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    sim_python: str | Path = DEFAULT_SIM_PYTHON,
    pi05_python: str | Path = DEFAULT_PI05_PYTHON,
    workers: int = 8,
    overwrite: bool = False,
    keep_raw_replay: bool = False,
    bank_subdir: str = "clean_bank",
    require_strict_replay: bool = True,
    worker_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Materialize cumulative `clean_bank` (or `self_success_bank`) dirs into `out_cache_dir/episodes/*.npz` + `index.json`."""
    discovered = discover_clean_bank_records(
        bank_or_run_dirs,
        require_strict_replay=require_strict_replay,
        bank_subdir=bank_subdir,
    )
    if not discovered:
        raise ValueError(f"No verified {bank_subdir} episodes found in {[str(x) for x in bank_or_run_dirs]}")

    src_root = Path(sources_dir)
    out_root = Path(out_cache_dir)
    ep_out_dir = out_root / "episodes"
    raw_out_dir = out_root / "_raw_replay"
    ep_out_dir.mkdir(parents=True, exist_ok=True)
    raw_out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    for rec in discovered:
        init_dir = src_root / rec["source_id"] / "initial"
        jobs.append(
            {
                **rec,
                "initial_dir": str(init_dir),
                "ckpt_dir": str(ckpt_dir),
                "raw_npz": str(raw_out_dir / f"{rec['episode_uid']}.raw.npz"),
                "out_npz": str(ep_out_dir / f"{rec['episode_uid']}.npz"),
                "overwrite": bool(overwrite),
                "keep_raw_replay": bool(keep_raw_replay),
            }
        )

    if worker_fn is not None:
        results = [worker_fn(j) for j in jobs]
    else:
        jobs_file = raw_out_dir / "_jobs.json"
        s1_res_file = raw_out_dir / "_stage1_results.json"
        s2_res_file = raw_out_dir / "_stage2_results.json"
        jobs_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

        sim_py = Path(sim_python) if Path(sim_python).is_file() else Path(sys.executable)
        pi05_py = Path(pi05_python) if Path(pi05_python).is_file() else Path(sys.executable)

        _invoke_stage_subprocess(sim_py, "replay_raw", jobs_file, s1_res_file, workers=workers)
        results = _invoke_stage_subprocess(pi05_py, "tokenize_raw", jobs_file, s2_res_file, workers=workers)

        if not keep_raw_replay:
            for tmp_f in (jobs_file, s1_res_file, s2_res_file):
                tmp_f.unlink(missing_ok=True)
            try:
                raw_out_dir.rmdir()
            except OSError:
                pass

    results.sort(key=lambda r: (int(r["round_index"]), str(r["task"]).lower(), int(r["seed"])))
    manifest = {
        "schema": "autodagger_sft_cache_v3",
        "episode_count": len(results),
        "bank_dirs": [str(d) for d in bank_or_run_dirs],
        "records": results,
    }
    index_path = out_root / "index.json"
    tmp_index = out_root / f".index.tmp_{os.getpid()}.json"
    tmp_index.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_index.replace(index_path)
    return manifest


def collect_cotrain_cache(
    tasks: Sequence[str],
    seeds: Sequence[int],
    out_cache_dir: str | Path,
    *,
    openpi_port: int = 8765,
    max_successes_per_task: int | None = None,
    sources_dir: str | Path = DEFAULT_SOURCES_DIR,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    sim_python: str | Path = DEFAULT_SIM_PYTHON,
    pi05_python: str | Path = DEFAULT_PI05_PYTHON,
    workers: int = 8,
    overwrite: bool = False,
    keep_raw_replay: bool = False,
) -> dict[str, Any]:
    """Roll out the base student policy (`G0`) from `t=0` and materialize successful rollouts into a co-train/anchor cache.

    Enforces `split="pretrain"` `train_dev` seed isolation (`0..29`, `100..199`, or `>=250`) so Dev-Val (`30..79`)
    and Hidden-Final (`200..249` / `split="target"`) remain strictly sealed.
    """
    from contextlib import closing

    from ..core.sim_io import (
        ensure_initial_bundle,
        ensure_upstream_autodagger_on_path,
        load_initial_bundle,
        new_trace,
        open_pi05_client,
        record_step,
        require_numerical_environment,
        resolve_official_task_horizon,
        save_trace,
        trace_arrays,
        write_json_atomic,
    )

    if not tasks:
        raise ValueError("collect_cotrain_cache requires at least one task")
    if not seeds:
        raise ValueError("collect_cotrain_cache requires at least one seed")
    for s in seeds:
        assert_seed_in_split(int(s), "train_dev", env_split="pretrain")

    require_numerical_environment()
    ensure_upstream_autodagger_on_path()
    from autodagger.integrations.openpi import panda_omron_action, robocasa_policy_input

    out_root = Path(out_cache_dir)
    bank_root = out_root / "self_success_bank"
    bank_root.mkdir(parents=True, exist_ok=True)
    src_root = Path(sources_dir)

    collected_per_task: dict[str, int] = {}
    with closing(open_pi05_client(int(openpi_port))) as client:
        if str(client.get_server_metadata().get("delta_npz", "")).upper() != "G0":
            raise ValueError("Co-training requires the G0 base policy server")
        for task in tasks:
            task_name = str(task).strip()
            succ_count = 0
            horizon = resolve_official_task_horizon(task_name)
            for s in seeds:
                if max_successes_per_task is not None and succ_count >= int(max_successes_per_task):
                    break
                seed_i = int(s)
                source_id = f"{task_name}_s{seed_i:03d}"
                ep_dir = bank_root / source_id
                if (ep_dir / "trajectory.npz").is_file() and (ep_dir / "autorescue_v3_summary.json").is_file() and not overwrite:
                    succ_count += 1
                    continue
                src_dir = src_root / source_id
                ensure_initial_bundle(src_dir, task=task_name, seed=seed_i)
                backend, _ = load_initial_bundle(src_dir / "initial")
                try:
                    if getattr(backend, "env", None) is not None and int(getattr(backend.env, "horizon", 0) or 0) < horizon:
                        backend.env.horizon = int(horizon)
                    trace = new_trace(backend)
                    succeeded = False
                    step_t = 0
                    while step_t < horizon:
                        req = robocasa_policy_input(backend.observe())
                        resp = client.infer({**req, "_return_siglip_grid": False})
                        actions = np.asarray(resp["actions"], dtype=np.float32)
                        if actions.shape != (50, 12) or not np.isfinite(actions).all():
                            raise ValueError("Expected a finite (50, 12) base policy action chunk")
                        chunk = actions[:16]
                        for a_pol in chunk:
                            if step_t >= horizon:
                                break
                            a_nat, _ = panda_omron_action(backend.env, a_pol, clip_continuous=True)
                            sr = record_step(backend, a_nat, trace)
                            step_t += 1
                            if sr.success or backend.verify():
                                succeeded = True
                                break
                        if succeeded:
                            break
                    if succeeded:
                        ep_dir.mkdir(parents=True, exist_ok=True)
                        tmp = ep_dir / f".trajectory-{os.getpid()}.npz"
                        try:
                            save_trace(tmp, trace_arrays(trace))
                            os.replace(tmp, ep_dir / "trajectory.npz")
                        finally:
                            tmp.unlink(missing_ok=True)
                        write_json_atomic(
                            ep_dir / "autorescue_v3_summary.json",
                            {
                                "task": task_name,
                                "seed": seed_i,
                                "split": "pretrain",
                                "student_self_succeeded": True,
                                "s0_step": 0,
                                "student_prefix_steps": step_t,
                                "teacher_trunk_steps": 0,
                                "vla_handback_steps": 0,
                                "total_exported_steps": step_t,
                            },
                        )
                        succ_count += 1
                finally:
                    backend.close()
            collected_per_task[task_name] = succ_count

    if sum(collected_per_task.values()) == 0:
        raise RuntimeError(
            f"No successful G0 rollouts collected across tasks={list(tasks)} seeds={list(seeds)}"
        )

    manifest = materialize_clean_banks_to_cache(
        [out_root],
        out_root,
        sources_dir=sources_dir,
        ckpt_dir=ckpt_dir,
        sim_python=sim_python,
        pi05_python=pi05_python,
        workers=workers,
        overwrite=overwrite,
        keep_raw_replay=keep_raw_replay,
        bank_subdir="self_success_bank",
        require_strict_replay=False,
    )
    manifest["collected_per_task"] = collected_per_task
    return manifest
