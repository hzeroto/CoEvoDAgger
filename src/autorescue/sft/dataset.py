"""Cumulative recovery data, task-stratified sampling and co-training anchors."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import zlib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .config import RAW_ACTION_DIM, RAW_STATE_DIM, SFTConfig, assert_seed_in_split
from .sanitizer import build_shd_episode_tensors

_SOURCE_ID_RE = re.compile(r"^(?P<task>[A-Za-z0-9]+)_s(?P<seed>\d+)$")


def _extract_stat_array(stat_entry: Any, field: str, dim: int) -> np.ndarray:
    if isinstance(stat_entry, Mapping):
        raw = stat_entry[field]
    else:
        raw = getattr(stat_entry, field)
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.shape[0] < dim:
        raise ValueError(f"norm_stats.{field} has length {arr.shape[0]} < required {dim}")
    return arr[:dim].copy()


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_source_id(source_id: str) -> tuple[str, int]:
    """Parse `<Task>_s<NNN>` (e.g. `TurnOffStove_s004`) into `('TurnOffStove', 4)`."""
    m = _SOURCE_ID_RE.match(str(source_id).strip())
    if not m:
        raise ValueError(f"Invalid source_id {source_id!r}; expected '<Task>_s<NNN>'")
    return m.group("task"), int(m.group("seed"))


def _parse_strict_int_seed(raw_val: Any, label: str) -> int:
    """Parse an exact integer seed, rejecting booleans and non-integer floats."""
    if isinstance(raw_val, (bool, np.bool_)):
        raise ValueError(f"Seed firewall violation: invalid boolean seed {raw_val!r} for record {label!r}")
    if isinstance(raw_val, (int, np.integer)):
        return int(raw_val)
    if isinstance(raw_val, (float, np.floating)):
        if not np.isfinite(raw_val) or not float(raw_val).is_integer():
            raise ValueError(f"Seed firewall violation: non-integer float seed {raw_val!r} for record {label!r}")
        return int(raw_val)
    text = str(raw_val).strip()
    if not text or not re.fullmatch(r"-?\d+", text):
        raise ValueError(f"Seed firewall violation: non-integer seed {raw_val!r} for record {label!r}")
    return int(text)


def read_npz_identity_metadata(npz_data: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Read and validate scalar/single-element `(task, split, seed)` identity fields from an `.npz` archive."""
    meta: dict[str, Any] = {}
    files = set(npz_data.files) if hasattr(npz_data, "files") else set(npz_data.keys())
    for str_key in ("task", "split"):
        if str_key in files:
            arr = np.asarray(npz_data[str_key]).reshape(-1)
            if arr.size == 0:
                continue
            vals = {str(v).strip().lower() for v in arr.tolist() if str(v).strip()}
            if len(vals) > 1:
                raise ValueError(
                    f"Seed firewall violation: multi-valued NPZ {str_key} metadata {sorted(vals)} for record {label!r}"
                )
            if vals:
                meta[str_key] = next(iter(vals))
    if "seed" in files:
        arr = np.asarray(npz_data["seed"]).reshape(-1)
        if arr.size > 0:
            parsed_vals = {_parse_strict_int_seed(v, label) for v in arr.tolist()}
            if len(parsed_vals) > 1:
                raise ValueError(
                    f"Seed firewall violation: multi-valued NPZ seed metadata {sorted(parsed_vals)} for record {label!r}"
                )
            meta["seed"] = next(iter(parsed_vals))
    return meta


def resolve_verified_episode_identity(
    rec_obj: Mapping[str, Any],
    *,
    summary_obj: Mapping[str, Any] | None = None,
    npz_meta: Mapping[str, Any] | None = None,
    require_explicit_split: bool = True,
    require_seed: bool = True,
    require_task: bool = True,
) -> tuple[str, str, int]:
    """Cross-verify `(task, split, seed)` across index, summary, NPZ metadata, and `<Task>_s<NNN>` IDs (fail-closed)."""
    label = str(
        rec_obj.get("episode_uid")
        or rec_obj.get("branch_id")
        or rec_obj.get("source_id")
        or rec_obj.get("npz_path")
        or rec_obj.get("task")
        or "<unknown>"
    )
    s_map = summary_obj if isinstance(summary_obj, Mapping) else {}
    n_map = npz_meta if isinstance(npz_meta, Mapping) else {}

    # 1. Task consistency across explicit fields and `<Task>_s<NNN>` IDs
    tasks = {
        str(t).strip().lower()
        for t in (rec_obj.get("task"), s_map.get("task"), n_map.get("task"))
        if t is not None and str(t).strip()
    }

    # 2. Environment split presence & consistency (never silently default missing split on external indices)
    splits = {
        str(s).strip().lower()
        for s in (rec_obj.get("split"), s_map.get("split"), n_map.get("split"))
        if s is not None and str(s).strip()
    }
    if len(splits) > 1:
        raise ValueError(
            f"Seed firewall violation: conflicting split metadata {sorted(splits)} for record {label!r}"
        )
    if not splits:
        if require_explicit_split:
            raise ValueError(
                f"Seed firewall violation: missing verifiable environment split for record {label!r}"
            )
        ep_split = "pretrain"
    else:
        ep_split = next(iter(splits))
    if ep_split != "pretrain":
        raise ValueError(
            f"Seed firewall violation: non-pretrain split={ep_split!r} data is forbidden in SFT/anchor datasets "
            f"(record={label!r})"
        )

    # 3. Multi-source seed & task consistency across explicit fields and parseable `<Task>_s<NNN>` IDs
    explicit_seeds: set[int] = set()
    for src in (rec_obj.get("seed"), s_map.get("seed"), n_map.get("seed")):
        if src is not None and str(src).strip() != "":
            val = _parse_strict_int_seed(src, label)
            if val >= 0 or require_seed:
                explicit_seeds.add(val)

    id_seeds: set[int] = set()
    id_tasks: set[str] = set()
    for raw_id in (rec_obj.get("source_id"), rec_obj.get("branch_id"), rec_obj.get("episode_uid")):
        raw_str = str(raw_id or "").strip()
        if raw_str:
            try:
                p_task, p_seed = parse_source_id(raw_str)
                id_seeds.add(int(p_seed))
                clean_task = re.sub(r"^r\d+_", "", p_task).strip().lower()
                if clean_task:
                    id_tasks.add(clean_task)
            except Exception:
                pass
    if not explicit_seeds and not id_seeds and rec_obj.get("npz_path"):
        try:
            p_task, p_seed = parse_source_id(Path(str(rec_obj["npz_path"])).stem)
            id_seeds.add(int(p_seed))
            clean_task = re.sub(r"^r\d+_", "", p_task).strip().lower()
            if clean_task:
                id_tasks.add(clean_task)
        except Exception:
            pass

    all_tasks = tasks | id_tasks
    if len(all_tasks) > 1:
        raise ValueError(
            f"Seed firewall violation: conflicting task metadata {sorted(all_tasks)} for record {label!r}"
        )
    if not all_tasks:
        if require_task:
            raise ValueError(f"Seed firewall violation: missing verifiable task for record {label!r}")
        task_key = ""
    else:
        task_key = next(iter(all_tasks))

    all_seeds = explicit_seeds | id_seeds
    if len(all_seeds) > 1:
        raise ValueError(
            f"Seed firewall violation: conflicting seed metadata {sorted(all_seeds)} for record {label!r}"
        )
    if not all_seeds:
        if require_seed:
            raise ValueError(
                f"Seed firewall violation: record is missing a verifiable non-negative seed (record={label!r})"
            )
        seed_val = -1
    else:
        seed_val = next(iter(all_seeds))
        if seed_val < 0 and require_seed:
            raise ValueError(
                f"Seed firewall violation: invalid negative seed {seed_val} for record {label!r}"
            )

    return task_key, ep_split, seed_val


def assert_disjoint_dataset_keys(
    training_keys: Sequence[tuple[str, str, int]] | set[tuple[str, str, int]],
    anchor_keys: Sequence[tuple[str, str, int]] | set[tuple[str, str, int]],
) -> None:
    """Reject any `(task, split, seed)` overlap between verified training episodes and held-out anchors."""
    norm_train = {(str(t).strip().lower(), str(sp).strip().lower(), int(sd)) for t, sp, sd in training_keys}
    norm_anchor = {(str(t).strip().lower(), str(sp).strip().lower(), int(sd)) for t, sp, sd in anchor_keys}
    overlap = sorted(norm_train & norm_anchor)
    if overlap:
        raise ValueError(
            f"Seed firewall violation: held-out anchor overlaps the training pool on {overlap[:5]} "
            f"(total_overlap={len(overlap)})"
        )


def write_training_manifest(
    dataset: AutoDaggerSFTDataset,
    out_dir: str | Path,
    *,
    round_id: str | None = None,
) -> Path:
    """Persist verified training episode keys & task counts from the loaded dataset (single source of truth)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "training_manifest.json"
    payload = {
        "schema": "autodagger_training_manifest_v1",
        "round_id": str(round_id if round_id is not None else dataset.cfg.round_id),
        "dataset_sha256": dataset.dataset_sha256,
        "rescue_episode_count": int(dataset.rescue_episode_count),
        "cotrain_episode_count": int(dataset.cotrain_episode_count),
        "task_episode_counts": dict(dataset.verified_task_counts),
        "training_episode_keys": [list(k) for k in dataset.verified_episode_keys],
    }
    tmp = out_path / f".training_manifest.tmp_{os.getpid()}.json"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path


def discover_clean_bank_records(
    bank_or_run_dirs: Sequence[str | Path],
    *,
    require_strict_replay: bool = True,
    bank_subdir: str = "clean_bank",
) -> list[dict[str, Any]]:
    """Discover and validate cumulative `Train-Dev` (`0..29` or `100..199`) bank directories across rounds."""
    records: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()

    for round_idx, raw_dir in enumerate(bank_or_run_dirs):
        base = Path(raw_dir).resolve()
        bank_dir = (base / bank_subdir) if (base / bank_subdir).is_dir() else base
        if not bank_dir.is_dir():
            raise FileNotFoundError(f"Bank directory does not exist: {bank_dir}")

        run_root = bank_dir.parent if bank_dir.name == bank_subdir else bank_dir
        for ep_dir in sorted(d for d in bank_dir.iterdir() if d.is_dir()):
            ep_resolved = ep_dir.resolve()
            if ep_resolved in seen_dirs:
                continue
            seen_dirs.add(ep_resolved)

            traj_path = ep_resolved / "trajectory.npz"
            summary_path = ep_resolved / "autorescue_v3_summary.json"
            if not traj_path.is_file() or not summary_path.is_file():
                continue

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            task = str(summary.get("task") or parse_source_id(ep_resolved.name)[0])
            seed = int(summary.get("seed", parse_source_id(ep_resolved.name)[1]))
            env_split = str(summary.get("split") or "pretrain")
            assert_seed_in_split(seed, "train_dev", env_split=env_split)

            is_self_succ = (
                bank_subdir == "self_success_bank"
                or bool(summary.get("student_self_succeeded", False))
                or (
                    int(summary.get("teacher_trunk_steps", -1)) == 0
                    and int(summary.get("vla_handback_steps", 0)) == 0
                )
            )

            if require_strict_replay and not is_self_succ:
                cand_dirs = [ep_resolved]
                for sub in sorted(run_root.glob("rerun_*"), reverse=True):
                    if sub.is_dir():
                        cand_dirs.append(sub / ep_resolved.name)
                cand_dirs.append(run_root / "episodes" / ep_resolved.name)

                found_res_files: list[Path] = []
                for c_dir in cand_dirs:
                    for fname in ("episode_result.json", "result.json"):
                        cand_p = c_dir / fname
                        if cand_p.is_file() and cand_p not in found_res_files:
                            found_res_files.append(cand_p)

                if not found_res_files:
                    raise ValueError(
                        f"Episode {ep_resolved} is missing a Strict Replay certificate "
                        f"(episode_result.json or result.json) while require_strict_replay=True"
                    )
                passed_any = False
                last_sr: Any = None
                last_path: Path = found_res_files[0]
                for res_p in found_res_files:
                    ep_res = json.loads(res_p.read_text(encoding="utf-8"))
                    sr = ep_res.get("strict_replay") or {}
                    last_sr = sr
                    last_path = res_p
                    if (
                        sr.get("strict_replay_passed") is True
                        and sr.get("final_success") is True
                        and sr.get("max_abs_diff") == 0.0
                    ):
                        passed_any = True
                        break
                if not passed_any:
                    raise ValueError(
                        f"Episode {ep_resolved} failed Strict Replay gate in {last_path}: {last_sr}"
                    )

            uid_prefix = f"sd{round_idx}" if is_self_succ else f"r{round_idx}"
            records.append(
                {
                    "episode_uid": f"{uid_prefix}_{ep_resolved.name}",
                    "round_index": round_idx,
                    "source_id": ep_resolved.name,
                    "task": task,
                    "seed": seed,
                    "split": env_split,
                    "is_cotrain": bool(is_self_succ),
                    "bank_episode_dir": str(ep_resolved),
                    "trajectory_npz": str(traj_path),
                    "summary_json": str(summary_path),
                    "s0_step": int(summary.get("s0_step", summary.get("student_prefix_steps", 0))),
                    "total_exported_steps": int(summary.get("total_exported_steps", 0)),
                }
            )
    return records


def select_nested_subset(
    records: Sequence[Mapping[str, Any]],
    subset_limit: int | None,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a deterministic, task-balanced nested prefix so `S_8 c S_16 c S_all` strictly holds."""
    canonical = sorted(
        (dict(r) for r in records),
        key=lambda r: (
            int(r.get("round_index", 0)),
            str(r.get("task", "")).lower(),
            int(r.get("seed", -1)),
            str(r.get("episode_uid", r.get("branch_id", ""))),
        ),
    )
    if subset_limit is not None and int(subset_limit) < 1:
        raise ValueError(f"subset_limit must be >= 1, got {subset_limit}")
    if not canonical:
        return []

    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in canonical:
        t_key = str(rec["task"]).strip().lower()
        by_task.setdefault(t_key, []).append(rec)

    shuffled_queues: list[list[dict[str, Any]]] = []
    for t_key in sorted(by_task.keys()):
        t_hash = int.from_bytes(hashlib.sha256(t_key.encode("utf-8")).digest()[:4], "little")
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1_000_003 + t_hash))
        bucket = list(by_task[t_key])
        perm = rng.permutation(len(bucket))
        shuffled_queues.append([bucket[int(i)] for i in perm])

    # Round-robin interleave across shuffled task queues: prefix [:K] is always balanced & strictly nested!
    interleaved: list[dict[str, Any]] = []
    cursor = 0
    while len(interleaved) < len(canonical):
        progressed = False
        for q in shuffled_queues:
            if cursor < len(q):
                interleaved.append(q[cursor])
                progressed = True
        if not progressed:
            break
        cursor += 1

    if subset_limit is None or int(subset_limit) >= len(interleaved):
        return interleaved
    return interleaved[: int(subset_limit)]


def _read_materialized_episode_npz(job: dict[str, Any]) -> dict[str, Any]:
    npz_path = Path(job["npz_path"])
    sum_dict = job.get("summary_dict")
    if sum_dict is None and job.get("summary_json"):
        sum_p = Path(str(job["summary_json"]))
        if sum_p.is_file():
            try:
                sum_dict = json.loads(sum_p.read_text(encoding="utf-8"))
            except Exception:
                sum_dict = None
    with np.load(npz_path, allow_pickle=False) as data:
        compress_rgb = bool(job.get("compress_rgb_in_ram", False))
        if compress_rgb:
            rgb_shape, base_rgb = _compress_rgb_frames(data["base_0_rgb"])
            _, lw_rgb = _compress_rgb_frames(data["left_wrist_0_rgb"])
            _, rw_rgb = _compress_rgb_frames(data["right_wrist_0_rgb"])
            rgb_fields: dict[str, Any] = {
                "rgb_compressed": True,
                "rgb_frame_shape": rgb_shape,
                "base_0_rgb": base_rgb,
                "left_wrist_0_rgb": lw_rgb,
                "right_wrist_0_rgb": rw_rgb,
            }
        else:
            rgb_fields = {
                "rgb_compressed": False,
                "base_0_rgb": data["base_0_rgb"].copy(),
                "left_wrist_0_rgb": data["left_wrist_0_rgb"].copy(),
                "right_wrist_0_rgb": data["right_wrist_0_rgb"].copy(),
            }
        npz_meta = read_npz_identity_metadata(data, str(job.get("episode_uid") or npz_path.stem))
        task_key, resolved_split, resolved_seed = resolve_verified_episode_identity(
            job,
            summary_obj=sum_dict,
            npz_meta=npz_meta,
            require_explicit_split=True,
            require_seed=True,
            require_task=True,
        )
        out: dict[str, Any] = {
            "episode_uid": str(job.get("episode_uid") or job.get("branch_id") or npz_path.stem),
            "task": task_key,
            "seed": resolved_seed,
            "split": resolved_split,
            "is_cotrain": bool(job["is_cotrain"]),
            "episode_weight": float(job.get("episode_weight", 1.0)),
            "npz_path": str(npz_path),
            "file_sha256": _file_sha256(npz_path),
            **rgb_fields,
            "norm_state": data["norm_state"].copy(),
            "tokenized_prompt": data["tokenized_prompt"].copy(),
            "tokenized_prompt_mask": data["tokenized_prompt_mask"].copy(),
            "raw_policy_actions": data["raw_policy_actions"].copy(),
            "summary_dict": sum_dict,
        }
        if "step_segments" in data.files:
            out["step_segments"] = data["step_segments"].copy()
        if "s0_step" in data.files:
            out["s0_step"] = int(np.asarray(data["s0_step"]).reshape(-1)[0])
        if "call_steps" in data.files:
            out["call_steps"] = [int(x) for x in np.asarray(data["call_steps"]).reshape(-1)]
        if "handback_steps" in data.files:
            out["handback_steps"] = [int(x) for x in np.asarray(data["handback_steps"]).reshape(-1)]
        if "surprise_scores" in data.files:
            out["surprise_scores"] = data["surprise_scores"].astype(np.float32).copy()
        return out


def _compress_rgb_frames(arr: np.ndarray) -> tuple[tuple[int, ...], list[bytes]]:
    """Compress `(T, H, W, C)` uint8 frames losslessly with fast zlib level=1."""
    if arr.shape[0] == 0:
        return tuple(int(x) for x in arr.shape[1:]), []
    frame_shape = tuple(int(x) for x in arr.shape[1:])
    bufs = [zlib.compress(np.ascontiguousarray(arr[i], dtype=np.uint8).tobytes(), level=1) for i in range(arr.shape[0])]
    return frame_shape, bufs


def _decode_rgb_frame(ep: Mapping[str, Any], key: str, t: int) -> np.ndarray:
    if ep.get("rgb_compressed"):
        shape = tuple(ep["rgb_frame_shape"])
        return np.frombuffer(zlib.decompress(ep[key][t]), dtype=np.uint8).reshape(shape)
    return ep[key][t]


class AutoDaggerSFTDataset:
    """In-memory `S x H x D` Flow-Matching SFT dataset with boundary-weighted Rescue + Co-Train sampling."""

    def __init__(
        self,
        *,
        episodes: Iterable[Mapping[str, Any]],
        norm_stats: Mapping[str, Any],
        cfg: SFTConfig,
        prune_zero_weight_frames: bool = True,
        compress_rgb_in_ram: bool | None = None,
        require_verified_identity: bool = False,
    ) -> None:
        self.cfg = cfg
        if compress_rgb_in_ram is None:
            self.compress_rgb_in_ram = os.environ.get("AUTORESCUE_COMPRESSED_RGB", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
        else:
            self.compress_rgb_in_ram = bool(compress_rgb_in_ram)
        self.act_mean12 = _extract_stat_array(norm_stats["actions"], "mean", RAW_ACTION_DIM)
        self.act_std12 = _extract_stat_array(norm_stats["actions"], "std", RAW_ACTION_DIM)
        self.state_mean16 = _extract_stat_array(norm_stats["state"], "mean", RAW_STATE_DIM)
        self.state_std16 = _extract_stat_array(norm_stats["state"], "std", RAW_STATE_DIM)

        self.episodes: list[dict[str, Any]] = []
        self.rescue_pools: dict[str, dict[str, np.ndarray]] = {}
        self.cotrain_pools: dict[str, dict[str, np.ndarray]] = {}

        rescue_Accumulator: dict[str, list[tuple[int, int, float]]] = {}
        cotrain_Accumulator: dict[str, list[tuple[int, int, float]]] = {}

        self.total_rescue_raw_steps = 0
        self.total_rescue_kept_steps = 0
        self.total_rescue_supervised_steps = 0
        self.total_truncated_chunks = 0
        self.rescue_episode_count = 0
        self.cotrain_episode_count = 0
        self.hook_sha256s: dict[str, str] = {}

        sample_weight_hook = None
        action_mask_hook = None
        if cfg.sample_weight_hook_path or cfg.action_mask_hook_path:
            from .plugin_hooks import load_hook_callable

            if cfg.sample_weight_hook_path:
                sample_weight_hook, sw_sha = load_hook_callable(
                    cfg.sample_weight_hook_path, hook_kind="sample_weight"
                )
                self.hook_sha256s["sample_weight"] = sw_sha
            if cfg.action_mask_hook_path:
                action_mask_hook, am_sha = load_hook_callable(
                    cfg.action_mask_hook_path, hook_kind="action_mask"
                )
                self.hook_sha256s["action_mask"] = am_sha

        hasher = hashlib.sha256()
        for h_k, h_sha in sorted(self.hook_sha256s.items()):
            hasher.update(f"hook:{h_k}:{h_sha};".encode())
        verified_keys_list: list[tuple[str, str, int]] = []
        verified_task_counts: dict[str, int] = {}
        for raw_ep in episodes:
            is_cotrain = bool(raw_ep.get("is_cotrain", False))
            raw_summary = raw_ep.get("summary_dict") or {}
            task_key, ep_split, seed_val = resolve_verified_episode_identity(
                raw_ep,
                summary_obj=raw_summary if isinstance(raw_summary, Mapping) else None,
                require_explicit_split=bool(require_verified_identity),
                require_seed=bool(require_verified_identity),
                require_task=True,
            )
            if seed_val >= 0:
                assert_seed_in_split(seed_val, "train_dev", env_split=ep_split)
                verified_keys_list.append((task_key, ep_split, seed_val))
            verified_task_counts[task_key] = verified_task_counts.get(task_key, 0) + 1

            raw_actions = np.asarray(raw_ep["raw_policy_actions"], dtype=np.float32)
            norm_state = np.asarray(raw_ep["norm_state"], dtype=np.float32)
            t_raw = int(raw_actions.shape[0])

            ep_sha = str(raw_ep.get("file_sha256") or "")
            if not ep_sha:
                ep_sha = hashlib.sha256(raw_actions.tobytes() + norm_state.tobytes()).hexdigest()
            hasher.update(f"{raw_ep.get('episode_uid', task_key)}:{is_cotrain}:{ep_sha};".encode())

            shd = build_shd_episode_tensors(
                raw_policy_actions=raw_actions,
                norm_state=norm_state,
                act_mean12=self.act_mean12,
                act_std12=self.act_std12,
                state_mean16=self.state_mean16,
                state_std16=self.state_std16,
                cfg=cfg,
                is_cotrain=is_cotrain,
                summary_dict=raw_ep.get("summary_dict"),
                step_segments_override=raw_ep.get("step_segments"),
                s0_step_override=raw_ep.get("s0_step"),
                call_steps_override=raw_ep.get("call_steps"),
                handback_steps_override=raw_ep.get("handback_steps"),
                surprise_scores=raw_ep.get("surprise_scores"),
                sample_weight_hook=sample_weight_hook,
                action_mask_hook=action_mask_hook,
                task=task_key,
                seed=seed_val,
                episode_uid=str(raw_ep.get("episode_uid") or ""),
            )
            kept = shd.kept_indices
            t_c = int(kept.shape[0])

            ep_w = float(raw_ep.get("episode_weight", 1.0))
            if ep_w <= 0.0:
                raise ValueError(f"episode_weight must be > 0, got {ep_w}")

            # Prune unsampled zero-weight frames (e.g. failing student prefix before `s0 - lead_in`)
            # AFTER `build_shd_episode_tensors` so action chunks & sampling probabilities stay 100% exact
            # while cutting RGB host-RAM usage by ~20-35% on long rescue episodes.
            pos_local = np.flatnonzero(shd.sample_weights > 0.0)
            if prune_zero_weight_frames and pos_local.shape[0] < t_c:
                store_orig_idx = kept[pos_local]
                store_chunks = shd.action_chunks[pos_local].copy()
                store_masks = shd.loss_masks[pos_local].copy()
                store_weights = shd.sample_weights[pos_local].copy()
                store_segs = shd.step_segments[pos_local].copy()
            else:
                store_orig_idx = kept
                store_chunks = shd.action_chunks
                store_masks = shd.loss_masks
                store_weights = shd.sample_weights
                store_segs = shd.step_segments

            t_store = int(store_orig_idx.shape[0])
            tok_prompt = np.asarray(raw_ep["tokenized_prompt"], dtype=np.int32)
            tok_mask = np.asarray(raw_ep["tokenized_prompt_mask"], dtype=np.bool_)
            # Support both per-step (T, 200) and episode-constant (200,) prompt tensors cleanly
            if tok_prompt.ndim == 1:
                tok_prompt_c = np.broadcast_to(tok_prompt[None, :], (t_store, tok_prompt.shape[0])).copy()
                tok_mask_c = np.broadcast_to(tok_mask[None, :], (t_store, tok_mask.shape[0])).copy()
            else:
                tok_prompt_c = tok_prompt[store_orig_idx].copy()
                tok_mask_c = tok_mask[store_orig_idx].copy()

            full_identity = t_store == t_raw and (t_store == 0 or np.array_equal(store_orig_idx, np.arange(t_raw)))
            ep_idx = len(self.episodes)
            if bool(raw_ep.get("rgb_compressed", False)):
                idx_list = [int(i) for i in store_orig_idx]
                rgb_payload: dict[str, Any] = {
                    "rgb_compressed": True,
                    "rgb_frame_shape": tuple(raw_ep["rgb_frame_shape"]),
                    "base_0_rgb": list(raw_ep["base_0_rgb"]) if full_identity else [raw_ep["base_0_rgb"][i] for i in idx_list],
                    "left_wrist_0_rgb": list(raw_ep["left_wrist_0_rgb"]) if full_identity else [raw_ep["left_wrist_0_rgb"][i] for i in idx_list],
                    "right_wrist_0_rgb": list(raw_ep["right_wrist_0_rgb"]) if full_identity else [raw_ep["right_wrist_0_rgb"][i] for i in idx_list],
                }
            else:
                base_arr = np.asarray(raw_ep["base_0_rgb"], dtype=np.uint8)
                lw_arr = np.asarray(raw_ep["left_wrist_0_rgb"], dtype=np.uint8)
                rw_arr = np.asarray(raw_ep["right_wrist_0_rgb"], dtype=np.uint8)
                base_kept = base_arr if full_identity else base_arr[store_orig_idx]
                lw_kept = lw_arr if full_identity else lw_arr[store_orig_idx]
                rw_kept = rw_arr if full_identity else rw_arr[store_orig_idx]
                if self.compress_rgb_in_ram:
                    rgb_shape, base_store = _compress_rgb_frames(base_kept)
                    _, lw_store = _compress_rgb_frames(lw_kept)
                    _, rw_store = _compress_rgb_frames(rw_kept)
                    rgb_payload = {
                        "rgb_compressed": True,
                        "rgb_frame_shape": rgb_shape,
                        "base_0_rgb": base_store,
                        "left_wrist_0_rgb": lw_store,
                        "right_wrist_0_rgb": rw_store,
                    }
                else:
                    rgb_payload = {
                        "rgb_compressed": False,
                        "base_0_rgb": base_kept if full_identity else base_kept.copy(),
                        "left_wrist_0_rgb": lw_kept if full_identity else lw_kept.copy(),
                        "right_wrist_0_rgb": rw_kept if full_identity else rw_kept.copy(),
                    }
            self.episodes.append(
                {
                    "episode_uid": str(raw_ep.get("episode_uid", f"ep_{ep_idx}")),
                    "task": task_key,
                    "seed": seed_val,
                    "is_cotrain": is_cotrain,
                    **rgb_payload,
                    "norm_state": norm_state[store_orig_idx].astype(np.float32).copy(),
                    "tokenized_prompt": tok_prompt_c,
                    "tokenized_prompt_mask": tok_mask_c,
                    "action_chunks": store_chunks,
                    "loss_masks": store_masks,
                    "sample_weights": store_weights,
                    "step_segments": store_segs,
                    "kept_indices": store_orig_idx,
                }
            )

            if is_cotrain:
                self.cotrain_episode_count += 1
                target_acc = cotrain_Accumulator
            else:
                self.rescue_episode_count += 1
                self.total_rescue_raw_steps += t_raw
                self.total_rescue_kept_steps += t_c
                self.total_rescue_supervised_steps += int(pos_local.shape[0])
                self.total_truncated_chunks += shd.truncated_chunk_count
                target_acc = rescue_Accumulator

            for s_idx in range(t_store):
                w = float(store_weights[s_idx]) * ep_w
                if w > 0.0:
                    target_acc.setdefault(task_key, []).append((ep_idx, s_idx, w))

        self.dataset_sha256 = hasher.hexdigest()
        self.verified_episode_keys: list[tuple[str, str, int]] = sorted(set(verified_keys_list))
        self.verified_task_counts: dict[str, int] = dict(sorted(verified_task_counts.items()))

        for t_key, items in sorted(rescue_Accumulator.items()):
            w_arr = np.asarray([x[2] for x in items], dtype=np.float64)
            ep_ids = np.asarray([x[0] for x in items], dtype=np.int32)
            n_eps = max(1, len(set(ep_ids.tolist())))
            probs = w_arr / np.sum(w_arr)
            self.rescue_pools[t_key] = {
                "ep_idx": ep_ids,
                "step_idx": np.asarray([x[1] for x in items], dtype=np.int32),
                "probs": probs,
                "task_weight": np.asarray([float(np.sum(w_arr)) / float(n_eps)], dtype=np.float64),
            }

        for t_key, items in sorted(cotrain_Accumulator.items()):
            w_arr = np.asarray([x[2] for x in items], dtype=np.float64)
            ep_ids = np.asarray([x[0] for x in items], dtype=np.int32)
            n_eps = max(1, len(set(ep_ids.tolist())))
            probs = w_arr / np.sum(w_arr)
            self.cotrain_pools[t_key] = {
                "ep_idx": ep_ids,
                "step_idx": np.asarray([x[1] for x in items], dtype=np.int32),
                "probs": probs,
                "task_weight": np.asarray([float(np.sum(w_arr)) / float(n_eps)], dtype=np.float64),
            }

        rec_n, cot_n = self.cfg.batch_split_counts()
        if rec_n > 0 and not self.rescue_pools:
            raise ValueError("AutoDaggerSFTDataset requires >= 1 rescue episode with positive supervised steps")
        if cot_n > 0 and not self.cotrain_pools:
            raise ValueError(
                f"cotrain_ratio={self.cfg.effective_cotrain_ratio} requires Co-Train episodes, "
                "but cotrain_pools is empty"
            )
        for pool_lbl, pools in (("rescue", self.rescue_pools), ("cotrain", self.cotrain_pools)):
            if not pools:
                continue
            t_keys = sorted(pools.keys())
            raw_w = np.asarray([float(pools[k]["task_weight"][0]) for k in t_keys], dtype=np.float64)
            w_sum = float(np.sum(raw_w))
            active = (
                bool(self.cfg.sample_weight_hook_path)
                and len(t_keys) >= 2
                and float(np.min(raw_w)) >= 0.0
                and w_sum > 0.0
                and (
                    float(np.min(raw_w)) == 0.0
                    or (float(np.max(raw_w)) / max(1e-12, float(np.min(raw_w)))) > 1.05
                )
            )
            probs_t = (
                raw_w / max(1e-12, w_sum)
                if active
                else np.full((len(t_keys),), 1.0 / float(len(t_keys)), dtype=np.float64)
            )
            summary_str = ", ".join(f"{k}={100.0 * p:.1f}%" for k, p in zip(t_keys, probs_t, strict=True))
            print(
                f"[AutoDaggerSFTDataset] {pool_lbl} weighted_tasks={active} probs: {summary_str}",
                flush=True,
            )

    @staticmethod
    def _allocate_task_quotas(
        rng: np.random.Generator,
        task_keys: Sequence[str],
        total_count: int,
    ) -> list[tuple[str, int]]:
        n_tasks = len(task_keys)
        if total_count <= 0 or n_tasks == 0:
            return []
        base_q = total_count // n_tasks
        rem = total_count % n_tasks
        extra_order = rng.permutation(n_tasks)[:rem] if rem > 0 else np.zeros((0,), dtype=np.int64)
        extra_set = {int(i) for i in extra_order}
        out: list[tuple[str, int]] = []
        for idx, tk in enumerate(task_keys):
            cnt = base_q + (1 if idx in extra_set else 0)
            if cnt > 0:
                out.append((tk, cnt))
        return out

    def _draw_from_pools(
        self,
        rng: np.random.Generator,
        pools: Mapping[str, Mapping[str, np.ndarray]],
        count: int,
    ) -> list[tuple[int, int]]:
        if count <= 0:
            return []
        t_keys = sorted(pools.keys())
        use_weighted_tasks = False
        if self.cfg.sample_weight_hook_path and len(t_keys) >= 2:
            tw = np.asarray([float(pools[tk]["task_weight"][0]) for tk in t_keys], dtype=np.float64)
            tw_sum = float(np.sum(tw))
            if (
                float(np.min(tw)) >= 0.0
                and tw_sum > 0.0
                and (
                    float(np.min(tw)) == 0.0
                    or (float(np.max(tw)) / max(1e-12, float(np.min(tw)))) > 1.05
                )
            ):
                use_weighted_tasks = True
                t_probs = tw / tw_sum
                picked_tasks = rng.choice(len(t_keys), size=count, replace=True, p=t_probs)
                quotas = [
                    (t_keys[idx], int(np.sum(picked_tasks == idx)))
                    for idx in range(len(t_keys))
                    if int(np.sum(picked_tasks == idx)) > 0
                ]
        if not use_weighted_tasks:
            quotas = self._allocate_task_quotas(rng, t_keys, count)
        picks: list[tuple[int, int]] = []
        for tk, q_cnt in quotas:
            bucket = pools[tk]
            chosen = rng.choice(len(bucket["ep_idx"]), size=q_cnt, replace=True, p=bucket["probs"])
            for c_i in chosen:
                picks.append((int(bucket["ep_idx"][int(c_i)]), int(bucket["step_idx"][int(c_i)])))
        return picks

    def _collate_picks(
        self,
        picks: Sequence[tuple[int, int]],
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        bsz = len(picks)
        if bsz == 0:
            raise ValueError("Cannot collate an empty batch")

        base_imgs = np.stack(
            [_decode_rgb_frame(self.episodes[e], "base_0_rgb", t) for e, t in picks], axis=0
        ).astype(np.float32) / 127.5 - 1.0
        lw_imgs = np.stack(
            [_decode_rgb_frame(self.episodes[e], "left_wrist_0_rgb", t) for e, t in picks], axis=0
        ).astype(np.float32) / 127.5 - 1.0
        rw_imgs = np.stack(
            [_decode_rgb_frame(self.episodes[e], "right_wrist_0_rgb", t) for e, t in picks], axis=0
        ).astype(np.float32) / 127.5 - 1.0

        states = np.stack([self.episodes[e]["norm_state"][t] for e, t in picks], axis=0)
        prompts = np.stack([self.episodes[e]["tokenized_prompt"][t] for e, t in picks], axis=0)
        pmasks = np.stack([self.episodes[e]["tokenized_prompt_mask"][t] for e, t in picks], axis=0)
        actions = np.stack([self.episodes[e]["action_chunks"][t] for e, t in picks], axis=0)
        lmasks = np.stack([self.episodes[e]["loss_masks"][t] for e, t in picks], axis=0)

        obs_dict: dict[str, Any] = {
            "image": {
                "base_0_rgb": base_imgs,
                "left_wrist_0_rgb": lw_imgs,
                "right_wrist_0_rgb": rw_imgs,
            },
            "image_mask": {
                "base_0_rgb": np.ones((bsz,), dtype=np.bool_),
                "left_wrist_0_rgb": np.ones((bsz,), dtype=np.bool_),
                "right_wrist_0_rgb": np.ones((bsz,), dtype=np.bool_),
            },
            "state": states,
            "tokenized_prompt": prompts,
            "tokenized_prompt_mask": pmasks,
        }
        return obs_dict, actions, lmasks

    def sample_microbatches(
        self,
        rng: np.random.Generator,
        *,
        batch_size: int | None = None,
        grad_accum_steps: int = 1,
    ) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray]]:
        """Draw one global `(Rescue, Co-Train)` batch and slice into `grad_accum_steps` microbatches.

        Splitting Rescue vs Co-Train at the global `batch_size` level (e.g. `32`) instead of per
        microbatch (e.g. `micro_bsz=2`) eliminates rounding distortion where `cotrain_ratio=0.25`
        silently rounded to `0/2` (`no_cotrain`) or `0.375` silently rounded to `1/2` (`0.50`), and
        preserves stratified multi-task quotas across the full optimizer step.
        """
        g_bsz = int(self.cfg.batch_size if batch_size is None else batch_size)
        k_acc = max(1, int(grad_accum_steps))
        if g_bsz % k_acc != 0:
            raise ValueError(f"batch_size ({g_bsz}) must be divisible by grad_accum_steps ({k_acc})")
        micro_bsz = g_bsz // k_acc
        rec_n, cot_n = self.cfg.batch_split_counts(batch_size=g_bsz)
        picks = self._draw_from_pools(rng, self.rescue_pools, rec_n) if rec_n > 0 else []
        if cot_n > 0:
            active_cot_pools: Mapping[str, Mapping[str, np.ndarray]] = self.cotrain_pools
            if self.cfg.match_cotrain_to_rescue_tasks and self.rescue_pools:
                matched = {tk: self.cotrain_pools[tk] for tk in self.rescue_pools if tk in self.cotrain_pools}
                if matched:
                    active_cot_pools = matched
            picks.extend(self._draw_from_pools(rng, active_cot_pools, cot_n))
        rng.shuffle(picks)
        return [
            self._collate_picks(picks[i * micro_bsz : (i + 1) * micro_bsz])
            for i in range(k_acc)
        ]

    def sample_single_task_microbatches(
        self,
        rng: np.random.Generator,
        task_key: str,
        *,
        batch_size: int | None = None,
        grad_accum_steps: int = 1,
    ) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray]]:
        """Draw one global single-task `(Rescue, Co-Train)` batch sliced across `grad_accum_steps`."""
        tk = str(task_key).strip().lower()
        if tk not in self.rescue_pools:
            raise KeyError(f"Task {tk!r} not in rescue_pools ({sorted(self.rescue_pools)})")
        g_bsz = int(self.cfg.batch_size if batch_size is None else batch_size)
        k_acc = max(1, int(grad_accum_steps))
        if g_bsz % k_acc != 0:
            raise ValueError(f"batch_size ({g_bsz}) must be divisible by grad_accum_steps ({k_acc})")
        micro_bsz = g_bsz // k_acc
        rec_n, cot_n = self.cfg.batch_split_counts(batch_size=g_bsz)
        picks: list[tuple[int, int]] = []
        if rec_n > 0:
            picks.extend(self._draw_from_pools(rng, {tk: self.rescue_pools[tk]}, rec_n))
        if cot_n > 0 and self.cotrain_pools:
            if self.cfg.match_cotrain_to_rescue_tasks and tk in self.cotrain_pools:
                cot_pool: Mapping[str, Mapping[str, np.ndarray]] = {tk: self.cotrain_pools[tk]}
            else:
                cot_pool = self.cotrain_pools
            picks.extend(self._draw_from_pools(rng, cot_pool, cot_n))
        rng.shuffle(picks)
        return [
            self._collate_picks(picks[i * micro_bsz : (i + 1) * micro_bsz])
            for i in range(k_acc)
        ]

    def sample_batch(
        self,
        rng: np.random.Generator,
        *,
        batch_size: int | None = None,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """Draw one mixed `(Rescue, Co-Train)` mini-batch according to `cfg.batch_split_counts()`."""
        rec_n, cot_n = self.cfg.batch_split_counts(batch_size=batch_size)
        picks = self._draw_from_pools(rng, self.rescue_pools, rec_n) if rec_n > 0 else []
        if cot_n > 0:
            active_cot_pools: Mapping[str, Mapping[str, np.ndarray]] = self.cotrain_pools
            if self.cfg.match_cotrain_to_rescue_tasks and self.rescue_pools:
                matched = {tk: self.cotrain_pools[tk] for tk in self.rescue_pools if tk in self.cotrain_pools}
                if matched:
                    active_cot_pools = matched
            picks.extend(self._draw_from_pools(rng, active_cot_pools, cot_n))
        rng.shuffle(picks)
        return self._collate_picks(picks)

    def sample_single_task_batch(
        self,
        rng: np.random.Generator,
        task_key: str,
        *,
        batch_size: int | None = None,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """Draw one mixed `(Rescue, Co-Train)` mini-batch for `task_key` (Cross-Task PCGrad).

        Rescue frames are restricted to `task_key`, while Co-Train anchor frames draw from the full
        multi-task `cotrain_pools` by default (preventing untouched-task forgetting) unless
        `cfg.match_cotrain_to_rescue_tasks` is explicitly enabled.
        """
        tk = str(task_key).strip().lower()
        if tk not in self.rescue_pools:
            raise KeyError(f"Task {tk!r} not in rescue_pools ({sorted(self.rescue_pools)})")
        rec_n, cot_n = self.cfg.batch_split_counts(batch_size=batch_size)
        picks: list[tuple[int, int]] = []
        if rec_n > 0:
            picks.extend(self._draw_from_pools(rng, {tk: self.rescue_pools[tk]}, rec_n))
        if cot_n > 0 and self.cotrain_pools:
            if self.cfg.match_cotrain_to_rescue_tasks and tk in self.cotrain_pools:
                cot_pool: Mapping[str, Mapping[str, np.ndarray]] = {tk: self.cotrain_pools[tk]}
            else:
                cot_pool = self.cotrain_pools
            picks.extend(self._draw_from_pools(rng, cot_pool, cot_n))
        rng.shuffle(picks)
        return self._collate_picks(picks)

    def build_fixed_cotrain_anchor_batch(
        self,
        *,
        batch_size: int = 16,
        seed: int = 42,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray] | None:
        """Build a deterministic `Co-Train` batch for noise-free anchor-loss drift monitoring."""
        if not self.cotrain_pools:
            return None
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        picks = self._draw_from_pools(rng, self.cotrain_pools, int(batch_size))
        return self._collate_picks(picks)


def load_autodagger_sft_dataset(
    *,
    rescue_records: Sequence[Mapping[str, Any]],
    cotrain_cache_dir: str | Path | None,
    norm_stats: Mapping[str, Any],
    cfg: SFTConfig,
    extra_cotrain_records: Sequence[Mapping[str, Any]] | None = None,
    cotrain_task_filter: set[str] | None = None,
    max_workers: int = 6,
) -> AutoDaggerSFTDataset:
    """Load materialized rescue `.npz`s + `Co-Train` `.npz`s from disk and apply nested subsetting."""
    def _load_summary_opt(rec_obj: Mapping[str, Any]) -> Mapping[str, Any] | None:
        s_d = rec_obj.get("summary_dict")
        if s_d is None and rec_obj.get("summary_json") and Path(str(rec_obj["summary_json"])).is_file():
            s_d = json.loads(Path(str(rec_obj["summary_json"])).read_text(encoding="utf-8"))
        return s_d if isinstance(s_d, Mapping) else None

    def _resolve_verified_task_for_filter(
        rec_obj: Mapping[str, Any],
        sum_obj: Mapping[str, Any] | None = None,
    ) -> str:
        npz_meta: dict[str, Any] | None = None
        npz_raw = rec_obj.get("npz_path")
        if npz_raw and Path(str(npz_raw)).is_file():
            with np.load(Path(str(npz_raw)), allow_pickle=False) as d_peek:
                npz_meta = read_npz_identity_metadata(d_peek, str(rec_obj.get("episode_uid") or Path(str(npz_raw)).stem))
        t_k, _, _ = resolve_verified_episode_identity(
            rec_obj,
            summary_obj=sum_obj,
            npz_meta=npz_meta,
            require_explicit_split=False,
            require_seed=False,
            require_task=True,
        )
        return t_k

    filtered_rescue: list[Mapping[str, Any]] = list(rescue_records)
    inc_set = {str(t).strip().lower() for t in cfg.rescue_tasks_include if str(t).strip()}
    exc_set = {str(t).strip().lower() for t in cfg.rescue_tasks_exclude if str(t).strip()}
    if inc_set or exc_set:
        kept_rescue: list[Mapping[str, Any]] = []
        for rec in filtered_rescue:
            r_tk = _resolve_verified_task_for_filter(rec, _load_summary_opt(rec))
            if (not inc_set or r_tk in inc_set) and (r_tk not in exc_set):
                kept_rescue.append(rec)
        filtered_rescue = kept_rescue
        print(
            f"[AutoDaggerSFTDataset] rescue_task_filter kept {len(filtered_rescue)}/{len(rescue_records)} "
            f"episodes (include={sorted(inc_set)}, exclude={sorted(exc_set)})",
            flush=True,
        )

    selected_rescue = (
        []
        if cfg.data_mode == "cotrain_only"
        else select_nested_subset(filtered_rescue, cfg.subset_limit, seed=cfg.seed)
    )
    jobs: list[dict[str, Any]] = []

    for rec in selected_rescue:
        summary_dict = _load_summary_opt(rec)
        # Pre-check index/summary consistency; full non-empty `(task, split, seed)` is enforced after reading NPZ metadata
        rec_task, _, rec_seed = resolve_verified_episode_identity(
            rec,
            summary_obj=summary_dict,
            require_explicit_split=False,
            require_seed=False,
            require_task=False,
        )
        raw_rec_split = rec.get("split") or (summary_dict.get("split") if isinstance(summary_dict, Mapping) else None)
        jobs.append(
            {
                "episode_uid": rec.get("episode_uid") or rec.get("branch_id") or Path(str(rec["npz_path"])).stem,
                "source_id": rec.get("source_id"),
                "branch_id": rec.get("branch_id"),
                "npz_path": str(rec["npz_path"]),
                "task": rec_task or None,
                "seed": rec_seed if rec_seed >= 0 else None,
                "split": raw_rec_split,
                "is_cotrain": False,
                "episode_weight": float(rec.get("episode_weight", 1.0)),
                "summary_dict": summary_dict,
            }
        )

    norm_filter = {str(t).strip().lower() for t in cotrain_task_filter} if cotrain_task_filter else None

    if extra_cotrain_records:
        for crec in extra_cotrain_records:
            csum = _load_summary_opt(crec)
            if norm_filter is not None:
                c_tk = _resolve_verified_task_for_filter(crec, csum)
                if c_tk not in norm_filter:
                    continue
            ctk, _, crec_seed = resolve_verified_episode_identity(
                crec,
                summary_obj=csum,
                require_explicit_split=False,
                require_seed=False,
                require_task=False,
            )
            raw_csplit = crec.get("split") or (csum.get("split") if isinstance(csum, Mapping) else None)
            jobs.append(
                {
                    "episode_uid": crec.get("episode_uid") or Path(str(crec["npz_path"])).stem,
                    "source_id": crec.get("source_id"),
                    "branch_id": crec.get("branch_id"),
                    "npz_path": str(crec["npz_path"]),
                    "task": ctk or None,
                    "seed": crec_seed if crec_seed >= 0 else None,
                    "split": raw_csplit,
                    "is_cotrain": True,
                    "episode_weight": float(crec.get("episode_weight", 1.0)),
                    "summary_dict": csum,
                }
            )

    if cotrain_cache_dir is not None and cfg.cotrain_count > 0:
        c_root = Path(cotrain_cache_dir)
        cot_jobs: list[dict[str, Any]] = []
        ct0_index = c_root / "cotrain_t0" / "index.json"
        if ct0_index.is_file():
            for cm in json.loads(ct0_index.read_text(encoding="utf-8")):
                if not bool(cm.get("success", False)):
                    continue
                cm_sum = _load_summary_opt(cm)
                if norm_filter is not None:
                    cm_tk = _resolve_verified_task_for_filter(cm, cm_sum)
                    if cm_tk not in norm_filter:
                        continue
                ctk, _, c_seed = resolve_verified_episode_identity(
                    cm, summary_obj=cm_sum, require_explicit_split=False, require_seed=False, require_task=False
                )
                cot_jobs.append(
                    {
                        "episode_uid": str(cm.get("branch_id", "cotrain_t0")),
                        "source_id": cm.get("source_id"),
                        "branch_id": cm.get("branch_id"),
                        "npz_path": str(cm["npz_path"]),
                        "task": ctk or None,
                        "seed": c_seed if c_seed >= 0 else None,
                        "split": cm.get("split") or (cm_sum.get("split") if isinstance(cm_sum, Mapping) else None),
                        "is_cotrain": True,
                        "episode_weight": 1.0,
                        "summary_dict": cm_sum,
                    }
                )

        rc40_index = c_root / "cotrain_robocasa_pretrain40" / "index.json"
        rem_needed = max(0, int(cfg.cotrain_count) - len(cot_jobs))
        if rem_needed > 0 and rc40_index.is_file():
            rc_meta = json.loads(rc40_index.read_text(encoding="utf-8"))
            rc_resolved: list[tuple[str, Mapping[str, Any], Mapping[str, Any] | None]] = []
            for x in rc_meta:
                x_sum = _load_summary_opt(x)
                x_tk = (
                    _resolve_verified_task_for_filter(x, x_sum)
                    if norm_filter is not None
                    else str(x.get("task") or "").strip().lower()
                )
                if norm_filter is None or x_tk in norm_filter:
                    rc_resolved.append((x_tk, x, x_sum))
            rc_tasks = sorted({tk for tk, _, _ in rc_resolved})
            per_task = max(1, rem_needed // max(1, len(rc_tasks))) if norm_filter is None else rem_needed
            for tk in rc_tasks:
                t_items = [(x, x_sum) for x_tk, x, x_sum in rc_resolved if x_tk == tk][:per_task]
                for cm, cm_sum in t_items:
                    if len(cot_jobs) >= int(cfg.cotrain_count):
                        break
                    ctk, _, c_seed = resolve_verified_episode_identity(
                        cm, summary_obj=cm_sum, require_explicit_split=False, require_seed=False, require_task=False
                    )
                    cot_jobs.append(
                        {
                            "episode_uid": str(cm.get("branch_id", "cotrain_rc40")),
                            "source_id": cm.get("source_id"),
                            "branch_id": cm.get("branch_id"),
                            "npz_path": str(cm["npz_path"]),
                            "task": ctk or None,
                            "seed": c_seed if c_seed >= 0 else None,
                            "split": cm.get("split") or (cm_sum.get("split") if isinstance(cm_sum, Mapping) else None),
                            "is_cotrain": True,
                            "episode_weight": 1.0,
                            "summary_dict": cm_sum,
                        }
                    )

        if norm_filter is None and len(cot_jobs) != int(cfg.cotrain_count):
            raise ValueError(
                f"Expected {cfg.cotrain_count} Co-Train episodes under {c_root}, found {len(cot_jobs)}"
            )
        jobs.extend(cot_jobs)

    compress_env = os.environ.get("AUTORESCUE_COMPRESSED_RGB", "").strip().lower() in ("1", "true", "yes")
    if compress_env:
        for j in jobs:
            j["compress_rgb_in_ram"] = True

    def _iter_loaded_episodes() -> Iterable[dict[str, Any]]:
        chunk_sz = max(1, min(int(max_workers), 6))
        total_n = len(jobs)
        loaded_n = 0
        with ThreadPoolExecutor(max_workers=chunk_sz) as pool:
            for start in range(0, total_n, chunk_sz):
                batch_jobs = jobs[start : start + chunk_sz]
                batch_loaded = list(pool.map(_read_materialized_episode_npz, batch_jobs))
                while batch_loaded:
                    loaded_n += 1
                    yield batch_loaded.pop(0)
                del batch_loaded
                if loaded_n % 24 == 0 or loaded_n == total_n:
                    print(
                        f"[AutoDaggerSFTDataset] loaded {loaded_n}/{total_n} episodes "
                        f"(compressed_rgb={os.environ.get('AUTORESCUE_COMPRESSED_RGB', '0')})",
                        flush=True,
                    )
                if (start // chunk_sz) % 4 == 3:
                    gc.collect()

    ds = AutoDaggerSFTDataset(
        episodes=_iter_loaded_episodes(),
        norm_stats=norm_stats,
        cfg=cfg,
        require_verified_identity=True,
    )
    gc.collect()
    return ds
