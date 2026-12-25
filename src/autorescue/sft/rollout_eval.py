"""Paired student rollouts with shared noise seeds and per-episode caching."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .cache_builder import (
    DEFAULT_CKPT_DIR,
    DEFAULT_OPENPI_DATA_HOME,
    DEFAULT_PI05_PYTHON,
    resolve_visible_gpu_ids,
)
from .evaluator import mcnemar_exact_two_sided

DEFAULT_MAX_T0_STEPS: int = 0
SETTLED_SUCCESS_STEPS: int = 15


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp_{os.getpid()}_{time.monotonic_ns()}.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_base_ckpt_fingerprint(ckpt_dir: str | Path) -> str:
    """Compute a deterministic fingerprint binding eval caches to the base checkpoint directory and weights."""
    p = Path(ckpt_dir)
    resolved = str(p.resolve()) if p.exists() else str(p)
    h = hashlib.sha256()
    h.update(f"ckpt_dir:{resolved}\n".encode())
    if p.is_dir():
        entries: list[Path] = []
        for sub in sorted(p.rglob("*")):
            if sub.is_file():
                entries.append(sub)
        for fp in entries:
            rel = str(fp.relative_to(p))
            st = fp.stat()
            h.update(f"file:{rel}|size:{st.st_size}|mtime_ns:{st.st_mtime_ns}\n".encode())
            # Hash small metadata/stats files in full and larger weight shards via head+tail samples.
            if st.st_size <= 2 * 1024 * 1024:
                with fp.open("rb") as fh:
                    h.update(fh.read())
            else:
                with fp.open("rb") as fh:
                    h.update(fh.read(65536))
                    fh.seek(max(0, st.st_size - 65536))
                    h.update(fh.read(65536))
    elif p.is_file():
        st = p.stat()
        h.update(f"single_file|size:{st.st_size}|mtime_ns:{st.st_mtime_ns}\n".encode())
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def compute_model_delta_sha256(delta_npz: str | Path) -> str:
    """Return `'G0'` for base policy or SHA-256 hex digest of the `.npz` delta checkpoint."""
    s = str(delta_npz).strip()
    if s.upper() in ("", "G0", "NONE"):
        return "G0"
    p = Path(s)
    if not p.is_file():
        return f"unresolved:{s}"
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_gpu_slots(raw: str | None) -> tuple[tuple[int, int], ...]:
    """Parse `'3:8771,4:8772,5:8773'` into `((3, 8771), (4, 8772), (5, 8773))`."""
    text = str(raw or "").strip()
    if not text:
        cuda_vis = str(os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
        if cuda_vis:
            vis_ids = [int(tok.strip()) for tok in cuda_vis.split(",") if tok.strip().isdigit()]
            if vis_ids:
                return tuple((gid, 8771 + idx) for idx, gid in enumerate(vis_ids))
        return ((0, 8771),)
    out: list[tuple[int, int]] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid gpu slot {tok!r}; expected GPU_ID:PORT")
        g_s, p_s = tok.split(":", 1)
        out.append((int(g_s.strip()), int(p_s.strip())))
    if not out:
        raise ValueError("gpu_slots must contain at least one GPU_ID:PORT entry")
    return tuple(out)


def _parse_exact_cache_int(val: Any) -> int | None:
    """Parse an exact integer from cached JSON without truncating non-integer floats or accepting booleans."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return None


def is_valid_cached_rollout(cached: Mapping[str, Any], job: Mapping[str, Any]) -> bool:
    """Return True iff cached rollout JSON matches model SHA-256, base ckpt fingerprint, episode identity, success protocol, horizon, and noise_seed."""
    if not isinstance(cached, Mapping) or not isinstance(job, Mapping):
        return False
    try:
        expected_sha = str(job.get("model_sha256", "")).strip()
        if expected_sha and str(cached.get("model_sha256", "")).strip() != expected_sha:
            return False
        expected_base = str(job.get("base_ckpt_sha256", "")).strip()
        if expected_base and str(cached.get("base_ckpt_sha256", "")).strip() != expected_base:
            return False
        expected_settled = job.get("settled_success_steps")
        if expected_settled is not None:
            c_settled = _parse_exact_cache_int(cached.get("settled_success_steps"))
            if c_settled is None or c_settled != int(expected_settled):
                return False
        for id_key in ("job_id", "kind", "task", "split", "fork_id"):
            if job.get(id_key) is not None and str(job[id_key]).strip():
                if str(cached.get(id_key, "")).strip().lower() != str(job[id_key]).strip().lower():
                    return False
        if job.get("seed") is not None:
            c_seed = _parse_exact_cache_int(cached.get("seed"))
            if c_seed is None or c_seed != int(job["seed"]):
                return False
        job_max = int(job.get("max_steps", DEFAULT_MAX_T0_STEPS))
        c_req = _parse_exact_cache_int(cached.get("requested_max_steps", cached.get("max_steps")))
        if c_req is None or c_req != job_max:
            return False
        if job_max <= 0:
            task_name = str(job.get("task") or cached.get("task") or "").strip()
            if task_name:
                from ..core.sim_io import resolve_official_task_horizon

                expected_h = resolve_official_task_horizon(task_name)
                c_max = _parse_exact_cache_int(cached.get("max_steps"))
                if c_max is None or c_max != expected_h:
                    return False
        c_noise = _parse_exact_cache_int(cached.get("noise_seed"))
        if c_noise is None or c_noise != int(job.get("noise_seed", -2)):
            return False
        return True
    except (TypeError, ValueError, OverflowError):
        return False


def build_same_seed_rollout_templates(
    task: str,
    seeds: Sequence[int],
    *,
    split: str = "pretrain",
    max_steps: int = DEFAULT_MAX_T0_STEPS,
    noise_seed_base: int = 100_000,
    kind: str = "same_seed_t0",
) -> list[dict[str, Any]]:
    """Build bitwise-paired `t=0` rollout templates sharing identical `noise_seed` per kitchen seed."""
    sp = str(split).strip().lower()
    if sp not in ("pretrain", "target"):
        raise ValueError(f"Unsupported RoboCasa split {split!r}; expected 'pretrain' or 'target'")
    templates: list[dict[str, Any]] = []
    for s in seeds:
        s_int = int(s)
        if s_int < 0:
            raise ValueError(f"Seed must be non-negative, got {s_int}")
        templates.append(
            {
                "job_id": f"{task}_{sp}_s{s_int:03d}_t0",
                "kind": str(kind),
                "task": str(task),
                "split": sp,
                "seed": s_int,
                "fork_id": "t0_r0",
                "bundle_dir": None,
                "noise_seed": int(noise_seed_base) + s_int,
                "max_steps": int(max_steps),
            }
        )
    return templates


def compute_forgetting_decomposition(
    base_rows: Sequence[Mapping[str, Any]],
    cand_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Decompose paired `G0` vs candidate rollouts into `0->1` new solves and `1->0` regressions."""
    b_map = {(str(r.get("split", "pretrain")), int(r["seed"])): bool(r["success"]) for r in base_rows}
    c_map = {(str(r.get("split", "pretrain")), int(r["seed"])): bool(r["success"]) for r in cand_rows}
    keys = sorted(set(b_map.keys()) & set(c_map.keys()))
    if not keys:
        raise ValueError("No overlapping (split, seed) pairs between base_rows and cand_rows")

    b_arr = np.array([1.0 if b_map[k] else 0.0 for k in keys], dtype=np.float64)
    c_arr = np.array([1.0 if c_map[k] else 0.0 for k in keys], dtype=np.float64)
    diff = c_arr - b_arr

    improved = [s for (_, s) in keys if (not b_map[(_, s)]) and c_map[(_, s)]]
    regressed = [s for (_, s) in keys if b_map[(_, s)] and (not c_map[(_, s)])]
    both_succ = [s for (_, s) in keys if b_map[(_, s)] and c_map[(_, s)]]

    rng = np.random.default_rng(int(seed))
    n = len(keys)
    boot_idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[boot_idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    mc = mcnemar_exact_two_sided(b_arr, c_arr)
    return {
        "n_seeds": n,
        "base_successes": int(b_arr.sum()),
        "cand_successes": int(c_arr.sum()),
        "base_sr": round(float(b_arr.mean()), 4),
        "cand_sr": round(float(c_arr.mean()), 4),
        "sr_delta": round(float(diff.mean()), 4),
        "sr_delta_pp": round(100.0 * float(diff.mean()), 2),
        "bootstrap_ci95_pp": [round(100.0 * float(ci_lo), 2), round(100.0 * float(ci_hi), 2)],
        "improved_0_to_1_seeds": improved,
        "regressed_1_to_0_seeds": regressed,
        "both_succeeded_seeds": both_succ,
        "mcnemar_p_two_sided": round(float(mc["p_value"]), 4),
    }


def _warmup_openpi_server(
    port: int,
    *,
    timeout_sec: float = 900.0,
    proc: subprocess.Popen[Any] | None = None,
) -> dict[str, Any]:
    from ..core.sim_io import open_pi05_client

    deadline = time.monotonic() + float(timeout_sec)
    last_err: Exception | None = None
    client = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"OpenPI server subprocess on port {port} exited prematurely with code {proc.returncode}"
            )
        try:
            client = open_pi05_client(int(port))
            break
        except Exception as exc:
            last_err = exc
            time.sleep(2.0)
    if client is None:
        raise RuntimeError(f"OpenPI server on port {port} not ready within {timeout_sec}s: {last_err}")

    try:
        t0 = time.monotonic()
        dummy = {
            "observation/image": np.zeros((256, 256, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((256, 256, 3), dtype=np.uint8),
            "observation/right_image": np.zeros((256, 256, 3), dtype=np.uint8),
            "observation/state": np.zeros((16,), dtype=np.float32),
            "prompt": "Turn off the stove.",
            "_autodagger_noise": np.zeros((50, 32), dtype=np.float32),
        }
        resp = client.infer(dummy)
        jit_sec = time.monotonic() - t0
        return {"port": int(port), "jit_seconds": round(jit_sec, 3), "shape": list(np.asarray(resp["actions"]).shape)}
    finally:
        client.close()


class ManagedDeltaServer:
    """Context manager launching `run_autodagger_sft.py serve-delta` on a pinned GPU & WebSocket port."""

    def __init__(
        self,
        *,
        delta_npz: str | Path,
        port: int,
        gpu_id: int,
        log_path: Path,
        ckpt_dir: Path = DEFAULT_CKPT_DIR,
        pi05_python: Path = DEFAULT_PI05_PYTHON,
    ) -> None:
        self.delta_npz = str(delta_npz)
        self.port = int(port)
        self.gpu_id = int(gpu_id)
        self.log_path = Path(log_path)
        self.ckpt_dir = Path(ckpt_dir)
        self.pi05_python = Path(pi05_python)
        self.proc: subprocess.Popen[Any] | None = None
        self._log_fp: Any = None

    def __enter__(self) -> int:
        repo_root = Path(__file__).resolve().parents[3]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = self.log_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["OPENPI_DATA_HOME"] = DEFAULT_OPENPI_DATA_HOME
        env["PYTHONHASHSEED"] = "0"
        env["OMP_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "4"
        cur_pp = env.get("PYTHONPATH", "")
        src_p = str(repo_root / "src")
        env["PYTHONPATH"] = f"{src_p}:{cur_pp}" if cur_pp else src_p

        cmd = [
            str(self.pi05_python),
            "-u",
            str(repo_root / "scripts" / "run_autodagger_sft.py"),
            "serve-delta",
            "--delta-npz",
            self.delta_npz,
            "--port",
            str(self.port),
            "--host",
            "127.0.0.1",
            "--ckpt-dir",
            str(self.ckpt_dir),
        ]
        self.proc = subprocess.Popen(cmd, stdout=self._log_fp, stderr=subprocess.STDOUT, env=env)
        try:
            _warmup_openpi_server(self.port, timeout_sec=900.0, proc=self.proc)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self.port

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
            self.proc = None
        if self._log_fp is not None:
            self._log_fp.close()
            self._log_fp = None


def _eval_one_rollout_job(job: dict[str, Any]) -> dict[str, Any]:
    out_path = Path(job["out_json"])
    if out_path.is_file() and not bool(job.get("overwrite", False)):
        try:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if is_valid_cached_rollout(cached, job):
                return cached
        except Exception:
            pass

    from ..core.sim_io import (
        configure_sim_environment,
        create_fresh_eval_backend,
        ensure_upstream_autodagger_on_path,
        load_snapshot_bundle,
        open_pi05_client,
        resolve_official_task_horizon,
    )

    if "egl_device_id" in job and job["egl_device_id"] is not None:
        egl_dev = int(job["egl_device_id"])
    else:
        vis_gpus = resolve_visible_gpu_ids()
        egl_dev = vis_gpus[int(job["seed"]) % len(vis_gpus)] if vis_gpus else (int(job["seed"]) % 2)
    configure_sim_environment(gl_backend="egl", egl_device_id=egl_dev)
    ensure_upstream_autodagger_on_path()
    from autodagger.integrations.openpi import (
        StudentChunk,
        panda_omron_action,
        robocasa_policy_input,
    )

    t0_wall = time.monotonic()
    requested_max_steps = int(job["max_steps"])
    official_horizon = resolve_official_task_horizon(str(job["task"]))
    target_env_horizon = official_horizon if requested_max_steps <= 0 else max(requested_max_steps, official_horizon)
    bundle_dir = job.get("bundle_dir")
    if bundle_dir:
        backend, _ = load_snapshot_bundle(Path(bundle_dir), require_train_dev=False)
        if getattr(backend, "env", None) is not None and int(getattr(backend.env, "horizon", 0) or 0) < target_env_horizon:
            backend.env.horizon = int(target_env_horizon)
    else:
        backend = create_fresh_eval_backend(
            task=str(job["task"]),
            split=str(job["split"]),
            seed=int(job["seed"]),
            horizon=target_env_horizon,
        )

    client = None
    try:
        client = open_pi05_client(int(job["port"]))
        rng = np.random.Generator(np.random.PCG64(int(job["noise_seed"])))
        chunk = StudentChunk(replan_steps=16, action_horizon=50)
        max_steps = official_horizon if requested_max_steps <= 0 else requested_max_steps

        calls = 0
        steps_run = 0
        consec_succ = 0
        any_succ = False

        for _ in range(max_steps):
            if not chunk.pending:
                obs = backend.observe()
                if obs.metadata.get("image_origin") is None:
                    obs.metadata["image_origin"] = "top_left"
                req = robocasa_policy_input(obs)
                noise = rng.standard_normal((50, 32), dtype=np.float32)
                resp = client.infer({**req, "_autodagger_noise": noise})
                chunk.load(resp["actions"], calls)
                calls += 1

            pred, _, _ = chunk.pop()
            act, _ = panda_omron_action(backend.env, pred, clip_continuous=True)
            backend.step(act)
            steps_run += 1

            if bool(backend.verify()):
                any_succ = True
                consec_succ += 1
                if consec_succ >= SETTLED_SUCCESS_STEPS:
                    break
            else:
                consec_succ = 0

        final_success = bool(consec_succ >= SETTLED_SUCCESS_STEPS)
        rec = {
            "job_id": str(job["job_id"]),
            "kind": str(job["kind"]),
            "task": str(job["task"]),
            "split": str(job["split"]),
            "seed": int(job["seed"]),
            "fork_id": str(job["fork_id"]),
            "noise_seed": int(job["noise_seed"]),
            "requested_max_steps": requested_max_steps,
            "max_steps": max_steps,
            "model_sha256": str(job.get("model_sha256", "")),
            "base_ckpt_sha256": str(job.get("base_ckpt_sha256", "")),
            "settled_success_steps": int(SETTLED_SUCCESS_STEPS),
            "steps_run": steps_run,
            "inference_calls": calls,
            "any_step_success": any_succ,
            "success": final_success,
            "wall_seconds": round(time.monotonic() - t0_wall, 3),
        }
        _atomic_write_json(out_path, rec)
        return rec
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        backend.close()


def _bind_jobs(
    templates: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    port: int,
    fixed_egl_gpu: int,
    model_sha256: str,
    base_ckpt_sha256: str = "",
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        {
            **dict(t),
            "port": int(port),
            "egl_device_id": int(fixed_egl_gpu),
            "model_sha256": str(model_sha256),
            "base_ckpt_sha256": str(base_ckpt_sha256),
            "settled_success_steps": int(SETTLED_SUCCESS_STEPS),
            "out_json": str(out_dir / f"{t['job_id']}.json"),
        }
        for t in templates
    ]


def _partition_cached_jobs(
    jobs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pending: list[dict[str, Any]] = []
    cached: list[dict[str, Any]] = []
    for j in jobs:
        p = Path(j["out_json"])
        if p.is_file():
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                if is_valid_cached_rollout(rec, j):
                    cached.append(rec)
                    continue
            except Exception:
                pass
        pending.append(dict(j))
    return pending, cached


def _run_rollout_pool(label: str, jobs: list[dict[str, Any]], *, workers: int) -> list[dict[str, Any]]:
    pending, cached = _partition_cached_jobs(jobs)
    if not pending:
        return sorted(cached, key=lambda r: (r["kind"], int(r["seed"]), r["fork_id"]))

    results = list(cached)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as pool:
        futs = {pool.submit(_eval_one_rollout_job, j): j["job_id"] for j in pending}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: (r["kind"], int(r["seed"]), r["fork_id"]))
    return results


def evaluate_models_parallel(
    model_specs: Sequence[Mapping[str, Any]],
    templates: Sequence[Mapping[str, Any]],
    *,
    eval_root: Path,
    logs_dir: Path,
    workers_per_server: int = 6,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    pi05_python: Path = DEFAULT_PI05_PYTHON,
    server_slots: Sequence[tuple[int, int]] = ((0, 8771), (1, 8772), (0, 8773), (1, 8774)),
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate models concurrently across up to `len(server_slots)` OpenPI servers across GPUs."""
    slots = list(server_slots)
    out_map: dict[str, list[dict[str, Any]]] = {}
    base_ckpt_sha = compute_base_ckpt_fingerprint(ckpt_dir)

    def _run_one(
        m_spec: Mapping[str, Any],
        gpu_id: int,
        port: int,
        stagger_sec: float = 0.0,
        shard_templates: Sequence[Mapping[str, Any]] | None = None,
        shard_tag: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        m_name = str(m_spec["name"])
        delta_p = str(m_spec["delta_npz"])
        m_sha = compute_model_delta_sha256(delta_p)
        m_dir = Path(eval_root) / m_name
        eff_templates = list(shard_templates) if shard_templates is not None else list(templates)
        pre_jobs = _bind_jobs(
            eff_templates,
            out_dir=m_dir,
            port=port,
            fixed_egl_gpu=gpu_id,
            model_sha256=m_sha,
            base_ckpt_sha256=base_ckpt_sha,
        )
        pending, _ = _partition_cached_jobs(pre_jobs)
        if pending:
            if stagger_sec > 0.0:
                time.sleep(stagger_sec)
            log_suffix = f"_{shard_tag}" if shard_tag else ""
            with ManagedDeltaServer(
                delta_npz=delta_p,
                port=port,
                gpu_id=gpu_id,
                log_path=Path(logs_dir) / f"serve_{Path(eval_root).name}_{m_name}{log_suffix}.log",
                ckpt_dir=ckpt_dir,
                pi05_python=pi05_python,
            ) as active_p:
                jobs = _bind_jobs(
                    eff_templates,
                    out_dir=m_dir,
                    port=active_p,
                    fixed_egl_gpu=gpu_id,
                    model_sha256=m_sha,
                    base_ckpt_sha256=base_ckpt_sha,
                )
                recs = _run_rollout_pool(f"{Path(eval_root).name}:{m_name}{log_suffix}", jobs, workers=workers_per_server)
        else:
            recs = _run_rollout_pool(f"{Path(eval_root).name}:{m_name}", pre_jobs, workers=1)
        return m_name, recs

    cached_specs = []
    uncached_specs = []
    for m_s in model_specs:
        m_dir = Path(eval_root) / str(m_s["name"])
        m_sha = compute_model_delta_sha256(str(m_s["delta_npz"]))
        probe_jobs = _bind_jobs(
            templates,
            out_dir=m_dir,
            port=slots[0][1],
            fixed_egl_gpu=slots[0][0],
            model_sha256=m_sha,
            base_ckpt_sha256=base_ckpt_sha,
        )
        pending, _ = _partition_cached_jobs(probe_jobs)
        if pending:
            uncached_specs.append(m_s)
        else:
            cached_specs.append(m_s)

    for m_s in cached_specs:
        k, v = _run_one(m_s, slots[0][0], slots[0][1], 0.0)
        out_map[k] = v

    # Intra-task multi-GPU seed sharding: when 1 uncached model is handed K>=2 GPU slots
    # (e.g. LPT heavy tasks RestockBowls/AdjustHeat), shard seeds round-robin across all K servers!
    if len(uncached_specs) == 1 and len(slots) >= 2 and len(templates) >= 2:
        m_s = uncached_specs[0]
        k_shards = min(len(slots), len(templates))
        shards = [[t for j, t in enumerate(templates) if j % k_shards == i] for i in range(k_shards)]
        merged_recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=k_shards) as pool:
            futs = [
                pool.submit(
                    _run_one,
                    m_s,
                    slots[i][0],
                    slots[i][1],
                    float(i) * 5.0,
                    shards[i],
                    f"s{i}_g{slots[i][0]}",
                )
                for i in range(k_shards)
            ]
            for fut in as_completed(futs):
                _, shard_recs = fut.result()
                merged_recs.extend(shard_recs)
        merged_recs.sort(key=lambda r: (r["kind"], int(r["seed"]), r["fork_id"]))
        out_map[str(m_s["name"])] = merged_recs
        return out_map

    batch_sz = max(1, len(slots))
    for idx in range(0, len(uncached_specs), batch_sz):
        batch = uncached_specs[idx : idx + batch_sz]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futs = [
                pool.submit(_run_one, m_s, slots[i][0], slots[i][1], float(i) * 8.0)
                for i, m_s in enumerate(batch)
            ]
            for fut in as_completed(futs):
                k, v = fut.result()
                out_map[k] = v
    return out_map
