#!/usr/bin/env python3
"""CoEvoDAgger — Outer-Loop SFT, Modality-Specific WiSE-FT, & Evaluation CLI.

Subcommands:
  1. `build-cache`:
     Replay verified rescue `clean_bank` trajectories from `t=0` (asserting exact
     replay) and materialize tokenized 224x224 OpenPI `.npz` caches.
  2. `collect-cotrain-cache`:
     Roll out the base student policy (`G0`) on `split="pretrain"` training seeds and
     materialize successful rollouts into `cotrain_cache` or `heldout_anchor_cache`.
  3. `train`:
     Train fresh from `G0` over cumulative rescue caches + co-training data using the
     default paper recipe (VLM LoRA r=16 + Action Expert, selective supervision, L2-SP, EMA).
  4. `soup-ckpts`:
     Build an exact rank-r LoRA-aware checkpoint soup (`.npz`) across saved training steps.
  5. `wise-bridge`:
     Synthesize modality-specific LoRA-aware WiSE-FT interpolations between `G0` and SFT.
  6. `serve-delta`:
     Serve `G0` overlaid with any SFT / WiSE-FT `.npz` delta over an OpenPI WebSocket port.
  7. `eval-rollout`:
     Run parallel same-seed closed-loop rollouts (`Dev-Val 30..79`, `Hidden-Final 200..249`,
     or `split="target"` OOD) with paired acquisition vs. forgetting decomposition.
  8. `select-ckpt`:
     Run paired cluster bootstrap + Wilcoxon + McNemar checkpoint selection on `Dev-Val`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    _re_env = os.environ.copy()
    _re_env["PYTHONHASHSEED"] = "0"
    os.execve(sys.executable, [sys.executable, *sys.argv], _re_env)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autorescue.sft import (  # noqa: E402
    DEFAULT_CKPT_DIR,
    DEFAULT_COTRAIN_CACHE_DIR,
    DEFAULT_MAX_T0_STEPS,
    DEFAULT_PI05_PYTHON,
    DEFAULT_SIM_PYTHON,
    DEFAULT_SOURCES_DIR,
    DEFAULT_WISE_ALPHA_GRID,
    HIDDEN_FINAL_SEED_RANGE,
    VALID_FREEZE_MODES,
    SFTConfig,
    assert_disjoint_dataset_keys,
    assert_seed_in_split,
    build_lora_aware_soup_npz,
    build_same_seed_rollout_templates,
    collect_cotrain_cache,
    compute_forgetting_decomposition,
    evaluate_models_parallel,
    load_autodagger_sft_dataset,
    materialize_clean_banks_to_cache,
    parse_gpu_slots,
    resolve_verified_episode_identity,
    select_best_checkpoint,
    serve_sft_checkpoint,
    synthesize_nsp_variants,
    synthesize_wise_ft_sweep,
    train_autodagger_sft,
    validate_heldout_anchor_records,
)

DEFAULT_SELECTIVE_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "selective_supervision.py"


def _parse_save_steps(raw: str) -> tuple[int, ...]:
    vals = sorted({int(x.strip()) for x in str(raw).split(",") if x.strip()})
    if not vals:
        raise ValueError("save_steps must contain at least one positive integer")
    return tuple(vals)


def _parse_float_grid(raw: str) -> tuple[float, ...]:
    vals = tuple(round(float(x.strip()), 4) for x in str(raw).split(",") if x.strip())
    if not vals:
        raise ValueError("alpha grid must contain at least one float in [0, 1]")
    return vals


def _load_forbidden_training_keys(
    sft_npz_path: Path,
    manifest_override: Path | None = None,
    *,
    allow_unverified: bool = False,
) -> set[tuple[str, str, int]] | None:
    """Load verified `(task, split, seed)` training keys from `training_manifest.json` (fail-closed)."""
    explicit = manifest_override is not None
    cand = Path(manifest_override) if explicit else (Path(sft_npz_path).parent / "training_manifest.json")
    if not cand.is_file():
        if explicit:
            raise FileNotFoundError(
                f"Seed firewall violation: explicit --training-manifest not found: {cand}"
            )
        if allow_unverified:
            return None
        raise FileNotFoundError(
            f"Seed firewall violation: training_manifest.json not found next to {sft_npz_path}; "
            "pass --training-manifest <path> or explicitly opt in with --allow-unverified-manifest"
        )
    payload = json.loads(cand.read_text(encoding="utf-8"))
    raw_keys = payload.get("training_episode_keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise ValueError(
            f"Seed firewall violation: training manifest {cand} is missing a non-empty 'training_episode_keys' list"
        )
    keys: set[tuple[str, str, int]] = set()
    for item in raw_keys:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"Seed firewall violation: malformed key {item!r} in training manifest {cand}")
        raw_task, raw_split, raw_seed = item
        if (
            not isinstance(raw_task, str)
            or not raw_task.strip()
            or not isinstance(raw_split, str)
            or not raw_split.strip()
            or type(raw_seed) is not int
        ):
            raise ValueError(f"Seed firewall violation: invalid identity {item!r} in training manifest {cand}")
        tk, sp, sd = resolve_verified_episode_identity(
            {"task": raw_task, "split": raw_split, "seed": raw_seed},
            require_explicit_split=True,
            require_seed=True,
            require_task=True,
        )
        assert_seed_in_split(sd, "train_dev", env_split=sp)
        keys.add((tk, sp, sd))
    return keys


def _load_cache_records(cache_index_paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_npz: set[str] = set()
    for idx_i, p in enumerate(cache_index_paths):
        p_res = (p / "index.json") if p.is_dir() else p
        data = json.loads(p_res.read_text(encoding="utf-8"))
        items = data["records"] if isinstance(data, dict) and "records" in data else data
        for item in items:
            npz_key = str(Path(item["npz_path"]).resolve())
            if npz_key in seen_npz:
                continue
            seen_npz.add(npz_key)
            rec_copy = dict(item)
            rec_copy.setdefault("round_index", idx_i)
            records.append(rec_copy)
    if not records:
        raise ValueError(f"No cache records found in {[str(p) for p in cache_index_paths]}")
    return records


def _cmd_build_cache(args: argparse.Namespace) -> int:
    manifest = materialize_clean_banks_to_cache(
        args.bank_dirs,
        args.out_cache_dir,
        sources_dir=args.sources_dir,
        ckpt_dir=args.ckpt_dir,
        sim_python=args.sim_python,
        pi05_python=args.pi05_python,
        workers=args.workers,
        overwrite=args.overwrite,
        keep_raw_replay=args.keep_raw_replay,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "episode_count": manifest["episode_count"],
                "index_json": str(Path(args.out_cache_dir) / "index.json"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_collect_cotrain_cache(args: argparse.Namespace) -> int:
    if args.seed_list:
        seeds = [int(tok.strip()) for tok in str(args.seed_list).split(",") if tok.strip()]
    else:
        seeds = list(range(int(args.start_seed), int(args.start_seed) + int(args.num_seeds)))
    manifest = collect_cotrain_cache(
        tasks=args.tasks,
        seeds=seeds,
        out_cache_dir=args.out_cache_dir,
        openpi_port=args.openpi_port,
        max_successes_per_task=args.max_successes_per_task,
        sources_dir=args.sources_dir,
        ckpt_dir=args.ckpt_dir,
        sim_python=args.sim_python,
        pi05_python=args.pi05_python,
        workers=args.workers,
        overwrite=args.overwrite,
        keep_raw_replay=args.keep_raw_replay,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "episode_count": manifest["episode_count"],
                "collected_per_task": manifest.get("collected_per_task", {}),
                "index_json": str(Path(args.out_cache_dir) / "index.json"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    records = _load_cache_records(args.cache_index)
    extra_cotrain = _load_cache_records(args.extra_cotrain_index) if args.extra_cotrain_index else None

    raw_hook = str(args.sample_weight_hook or "").strip()
    eff_sample_hook: str | None
    if raw_hook.lower() in {"none", "off", "false"}:
        eff_sample_hook = None
    elif raw_hook:
        eff_sample_hook = raw_hook
    else:
        eff_sample_hook = str(DEFAULT_SELECTIVE_HOOK_PATH) if DEFAULT_SELECTIVE_HOOK_PATH.is_file() else None

    cfg = SFTConfig(
        round_id=args.round_id,
        data_mode="clean_trunk",
        freeze_mode=args.freeze_mode,
        vlm_lora_rank=args.vlm_lora_rank,
        vision_lr_scale=args.vision_lr_scale,
        action_expert_lr_scale=args.action_expert_lr_scale,
        grad_accum_steps=args.grad_accum_steps,
        cotrain_count=args.cotrain_count,
        cotrain_ratio=args.cotrain_ratio,
        match_cotrain_to_rescue_tasks=bool(args.match_cotrain_to_rescue_tasks),
        mask_teacher_base_dims=True,
        truncate_at_controller_switches=bool(args.truncate_at_controller_switches),
        batch_size=args.batch_size,
        subset_limit=args.subset_limit,
        lead_in_steps=args.lead_in_steps,
        boundary_weight=args.boundary_weight,
        steps=args.steps,
        lr_schedule_horizon=args.lr_schedule_horizon,
        save_steps=_parse_save_steps(args.save_steps),
        lr=args.lr,
        l2sp_weight_decay=args.l2sp_weight_decay,
        ema_decay=args.ema_decay,
        ema_warmup=bool(args.ema_warmup),
        seed=args.seed,
        max_cotrain_loss_drift=args.max_cotrain_loss_drift,
        max_t0_drop_pp=args.max_t0_drop_pp,
        sample_weight_hook_path=eff_sample_hook,
        action_mask_hook_path=str(args.action_mask_hook) if args.action_mask_hook else None,
        loss_modifier_hook_path=str(args.loss_modifier_hook) if args.loss_modifier_hook else None,
    )

    dataset = None
    heldout_batch = None
    if extra_cotrain or args.heldout_anchor_index:
        from openpi.shared import normalize

        norm_stats = normalize.load(Path(args.ckpt_dir) / "assets")
        dataset = load_autodagger_sft_dataset(
            rescue_records=records,
            cotrain_cache_dir=args.cotrain_cache_dir if cfg.cotrain_count > 0 else None,
            norm_stats=norm_stats,
            cfg=cfg,
            extra_cotrain_records=extra_cotrain,
        )
        if args.heldout_anchor_index:
            heldout_recs = _load_cache_records(args.heldout_anchor_index)
            heldout_ds = load_autodagger_sft_dataset(
                rescue_records=[],
                cotrain_cache_dir=None,
                norm_stats=norm_stats,
                cfg=SFTConfig(
                    round_id=f"{args.round_id}_heldout_anchor",
                    data_mode="cotrain_only",
                    cotrain_count=0,
                    batch_size=32,
                    grad_accum_steps=1,
                    compact_stationary=False,
                ),
                extra_cotrain_records=heldout_recs,
            )
            assert_disjoint_dataset_keys(dataset.verified_episode_keys, heldout_ds.verified_episode_keys)
            heldout_batch = heldout_ds.build_fixed_cotrain_anchor_batch(batch_size=32, seed=42)
            del heldout_ds
            import gc

            gc.collect()

    summary = train_autodagger_sft(
        cfg,
        out_dir=args.out_dir,
        rescue_records=None if dataset is not None else records,
        dataset=dataset,
        heldout_anchor_batch=heldout_batch,
        ckpt_dir=args.ckpt_dir,
        cotrain_cache_dir=args.cotrain_cache_dir if cfg.cotrain_count > 0 else None,
        stage_a_abort_step=args.stage_a_abort_step,
        stage_a_max_drift=args.stage_a_max_drift,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "round_id": summary["round_id"],
                "data_mode": summary["data_mode"],
                "rescue_episode_count": summary["rescue_episode_count"],
                "config_sha256": summary["config_sha256"],
                "saved_checkpoints": summary["saved_checkpoints"],
                "train_summary": str(Path(args.out_dir) / "train_summary.json"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_wise_bridge(args: argparse.Namespace) -> int:
    heldout_recs = _load_cache_records(args.heldout_anchor_index)
    forbidden = _load_forbidden_training_keys(
        args.sft_npz,
        getattr(args, "training_manifest", None),
        allow_unverified=bool(getattr(args, "allow_unverified_manifest", False)),
    )
    validate_heldout_anchor_records(heldout_recs, forbidden_keys=forbidden)
    alphas = _parse_float_grid(args.alphas)
    const_alphas = _parse_float_grid(args.save_constant_alphas) if args.save_constant_alphas else ()
    summary = synthesize_wise_ft_sweep(
        args.sft_npz,
        out_dir=args.out_dir,
        heldout_anchor_records=heldout_recs,
        source_tag=args.source_tag,
        alphas=alphas,
        constant_alphas_to_save=const_alphas,
        anchor_num_batches=args.anchor_batches,
        ckpt_dir=args.ckpt_dir,
        merge_hook_path=args.merge_hook,
        alpha_lora=args.alpha_lora,
        alpha_act=args.alpha_act,
        alpha_img=args.alpha_img,
        forbidden_training_keys=forbidden,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_nsp_proj(args: argparse.Namespace) -> int:
    heldout_recs = _load_cache_records(args.heldout_anchor_index)
    forbidden = _load_forbidden_training_keys(
        args.sft_npz,
        getattr(args, "training_manifest", None),
        allow_unverified=bool(getattr(args, "allow_unverified_manifest", False)),
    )
    validate_heldout_anchor_records(heldout_recs, forbidden_keys=forbidden)
    summary = synthesize_nsp_variants(
        args.sft_npz,
        heldout_anchor_records=heldout_recs,
        out_dir=args.out_dir,
        ckpt_dir=args.ckpt_dir,
        variants=args.variants,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        seed=args.seed,
        forbidden_training_keys=forbidden,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_soup_ckpts(args: argparse.Namespace) -> int:
    weights = _parse_float_grid(args.weights) if args.weights else None
    summary = build_lora_aware_soup_npz(
        args.ckpt_npz,
        args.out_npz,
        weights=weights,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_serve_delta(args: argparse.Namespace) -> int:
    serve_sft_checkpoint(
        args.delta_npz,
        port=args.port,
        host=args.host,
        ckpt_dir=args.ckpt_dir,
        return_siglip_grid=bool(args.return_siglip_grid),
    )
    return 0


def _cmd_eval_rollout(args: argparse.Namespace) -> int:
    if args.seed_list:
        seeds = [int(tok.strip()) for tok in str(args.seed_list).split(",") if tok.strip()]
    else:
        if args.start_seed is None:
            raise ValueError("Specify either --start-seed or --seed-list")
        seeds = list(range(int(args.start_seed), int(args.start_seed) + int(args.num_seeds)))
    lo_hid, hi_hid = HIDDEN_FINAL_SEED_RANGE
    touches_hidden = args.split == "target" or any(lo_hid <= s <= hi_hid for s in seeds)
    if touches_hidden:
        if not args.allow_hidden_final:
            raise ValueError(
                f"Evaluating sealed Hidden-Final / OOD split (split={args.split!r}, seeds={seeds[0]}..{seeds[-1]}) "
                "requires explicit --allow-hidden-final flag."
            )
        for s in seeds:
            assert_seed_in_split(s, "hidden_final", env_split=args.split)
    elif args.split == "pretrain" and not args.allow_train_dev:
        for s in seeds:
            assert_seed_in_split(s, "dev_val", env_split=args.split)
    templates = build_same_seed_rollout_templates(
        args.task,
        seeds,
        split=args.split,
        max_steps=args.max_steps,
    )
    model_specs: list[dict[str, str]] = [{"name": "G0_baseline", "delta_npz": "G0"}]
    for entry in args.model or []:
        if "=" not in entry:
            raise ValueError(f"Expected NAME=DELTA_NPZ_PATH in --model, got {entry!r}")
        name, npz_p = entry.split("=", 1)
        if name.strip() == "G0_baseline":
            continue
        model_specs.append({"name": name.strip(), "delta_npz": npz_p.strip()})

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = parse_gpu_slots(args.gpu_slots)
    t0_eval = time.monotonic()
    res_map = evaluate_models_parallel(
        model_specs,
        templates,
        eval_root=out_dir / f"eval_{args.task.lower()}_{args.split}",
        logs_dir=out_dir / "logs",
        workers_per_server=args.workers_per_server,
        ckpt_dir=args.ckpt_dir,
        pi05_python=args.pi05_python,
        server_slots=slots,
    )
    eval_wall_s = round(time.monotonic() - t0_eval, 2)
    g0_rows = res_map["G0_baseline"]
    comparisons: dict[str, Any] = {}
    for m in model_specs[1:]:
        mn = m["name"]
        comparisons[mn] = compute_forgetting_decomposition(g0_rows, res_map[mn])

    report = {
        "schema": "autodagger_same_seed_rollout_eval_v1",
        "task": args.task,
        "split": args.split,
        "seeds": [seeds[0], seeds[-1]],
        "seed_list": seeds,
        "num_seeds": len(seeds),
        "requested_max_steps": int(args.max_steps),
        "wall_seconds": eval_wall_s,
        "g0_successes": sum(1 for r in g0_rows if r["success"]),
        "g0_sr": round(sum(1 for r in g0_rows if r["success"]) / max(1, len(g0_rows)), 4),
        "comparisons_vs_g0": comparisons,
    }
    report_path = out_dir / "rollout_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _cmd_select_ckpt(args: argparse.Namespace) -> int:
    spec = json.loads(args.eval_spec.read_text(encoding="utf-8"))
    report = select_best_checkpoint(
        baseline_forks=spec["baseline_forks"],
        baseline_t0=spec["baseline_t0"],
        candidates=spec["candidates"],
        max_t0_drop_pp=float(spec.get("max_t0_drop_pp", args.max_t0_drop_pp)),
        max_cotrain_loss_drift=float(spec.get("max_cotrain_loss_drift", args.max_cotrain_loss_drift)),
        bootstrap_resamples=int(spec.get("bootstrap_resamples", 10_000)),
        seed=int(spec.get("seed", 42)),
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cache = sub.add_parser("build-cache", help="Materialize clean_bank directories into OpenPI NPZ cache")
    p_cache.add_argument("--bank-dirs", type=Path, nargs="+", required=True)
    p_cache.add_argument("--out-cache-dir", type=Path, required=True)
    p_cache.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    p_cache.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_cache.add_argument("--sim-python", type=Path, default=DEFAULT_SIM_PYTHON)
    p_cache.add_argument("--pi05-python", type=Path, default=DEFAULT_PI05_PYTHON)
    p_cache.add_argument("--workers", type=int, default=8)
    p_cache.add_argument("--overwrite", action="store_true")
    p_cache.add_argument("--keep-raw-replay", action="store_true")
    p_cache.set_defaults(func=_cmd_build_cache)

    p_cotrain = sub.add_parser(
        "collect-cotrain-cache",
        help="Roll out base policy G0 on pretrain training seeds to build a co-train or held-out anchor cache",
    )
    p_cotrain.add_argument("--tasks", type=str, nargs="+", required=True, help="RoboCasa365 task names")
    p_cotrain.add_argument("--out-cache-dir", type=Path, required=True)
    p_cotrain.add_argument("--start-seed", type=int, default=0)
    p_cotrain.add_argument("--num-seeds", type=int, default=30)
    p_cotrain.add_argument("--seed-list", type=str, default=None, help="Optional comma-separated explicit seed list")
    p_cotrain.add_argument("--max-successes-per-task", type=int, default=None)
    p_cotrain.add_argument("--openpi-port", type=int, default=8765)
    p_cotrain.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    p_cotrain.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_cotrain.add_argument("--sim-python", type=Path, default=DEFAULT_SIM_PYTHON)
    p_cotrain.add_argument("--pi05-python", type=Path, default=DEFAULT_PI05_PYTHON)
    p_cotrain.add_argument("--workers", type=int, default=8)
    p_cotrain.add_argument("--overwrite", action="store_true")
    p_cotrain.add_argument("--keep-raw-replay", action="store_true")
    p_cotrain.set_defaults(func=_cmd_collect_cotrain_cache)

    p_train = sub.add_parser("train", help="Train policy fresh from G0 over cumulative cache + Co-Train")
    p_train.add_argument("--cache-index", type=Path, nargs="+", required=True)
    p_train.add_argument("--extra-cotrain-index", type=Path, nargs="*", default=None)
    p_train.add_argument("--heldout-anchor-index", type=Path, nargs="*", default=None)
    p_train.add_argument("--out-dir", type=Path, required=True)
    p_train.add_argument("--round-id", type=str, default="r1")
    p_train.add_argument(
        "--freeze-mode",
        choices=list(VALID_FREEZE_MODES),
        default="vlm_lora_and_action_expert",
    )
    p_train.add_argument(
        "--vlm-lora-rank",
        type=int,
        default=16,
        help="VLM PaliGemma LoRA rank (default: 16).",
    )
    p_train.add_argument("--vision-lr-scale", type=float, default=0.2)
    p_train.add_argument(
        "--action-expert-lr-scale",
        type=float,
        default=1.0,
        help="Optional LR multiplier on Action Expert weights (default: 1.0).",
    )
    p_train.add_argument("--grad-accum-steps", type=int, default=16)
    p_train.add_argument("--subset-limit", type=int, default=None)
    p_train.add_argument("--cotrain-count", type=int, default=0)
    p_train.add_argument("--cotrain-ratio", type=float, default=0.5)
    p_train.add_argument(
        "--match-cotrain-to-rescue-tasks",
        action="store_true",
        help="Restrict co-training sampling to tasks present in the rescue pool.",
    )
    p_train.add_argument(
        "--truncate-at-controller-switches",
        action="store_true",
        default=False,
        help="Strictly truncate action chunks at controller switch boundaries (default: False, protecting handover transitions).",
    )
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lead-in-steps", type=int, default=16)
    p_train.add_argument("--boundary-weight", type=float, default=2.0)
    p_train.add_argument("--steps", type=int, default=2400)
    p_train.add_argument("--lr-schedule-horizon", type=int, default=None)
    p_train.add_argument("--save-steps", type=str, default="1600,2000,2400")
    p_train.add_argument("--lr", type=float, default=2.0e-5)
    p_train.add_argument("--l2sp-weight-decay", type=float, default=1.0e-4)
    p_train.add_argument("--ema-decay", type=float, default=0.99)
    p_train.add_argument("--ema-warmup", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--max-cotrain-loss-drift", type=float, default=0.025)
    p_train.add_argument("--max-t0-drop-pp", type=float, default=0.05)
    p_train.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_train.add_argument("--cotrain-cache-dir", type=Path, default=DEFAULT_COTRAIN_CACHE_DIR)
    p_train.add_argument(
        "--sample-weight-hook",
        type=str,
        default=str(DEFAULT_SELECTIVE_HOOK_PATH),
        help="Path to sample-weighting hook (default: examples/hooks/selective_supervision.py; pass 'none' to disable).",
    )
    p_train.add_argument("--action-mask-hook", type=Path, default=None)
    p_train.add_argument("--loss-modifier-hook", type=Path, default=None)
    p_train.add_argument(
        "--stage-a-abort-step",
        type=int,
        default=None,
        help="Optional early-gate step: abort training if held-out anchor drift exceeds --stage-a-max-drift.",
    )
    p_train.add_argument("--stage-a-max-drift", type=float, default=None)
    p_train.set_defaults(func=_cmd_train)

    p_wise = sub.add_parser("wise-bridge", help="Synthesize LoRA-Aware WiSE-FT checkpoints & select zero-rollout alpha*")
    p_wise.add_argument("--sft-npz", type=Path, required=True)
    p_wise.add_argument("--heldout-anchor-index", type=Path, nargs="+", required=True)
    p_wise.add_argument("--training-manifest", type=Path, default=None)
    p_wise.add_argument("--allow-unverified-manifest", action="store_true")
    p_wise.add_argument("--out-dir", type=Path, required=True)
    p_wise.add_argument("--source-tag", type=str, default="sft_ckpt")
    p_wise.add_argument(
        "--alphas",
        type=str,
        default=",".join(f"{a:.2f}" for a in DEFAULT_WISE_ALPHA_GRID),
    )
    p_wise.add_argument("--save-constant-alphas", type=str, default="0.40")
    p_wise.add_argument("--anchor-batches", type=int, default=4)
    p_wise.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_wise.add_argument("--merge-hook", type=Path, default=None)
    p_wise.add_argument(
        "--alpha-lora",
        type=float,
        default=None,
        help="Optional modality-specific override for VLM Gemma-2B LoRA alpha in [0, 1] (paper default: 0.75).",
    )
    p_wise.add_argument(
        "--alpha-act",
        type=float,
        default=None,
        help="Optional modality-specific override for Action Expert alpha in [0, 1] (paper default: 0.30).",
    )
    p_wise.add_argument(
        "--alpha-img",
        type=float,
        default=None,
        help="Optional modality-specific override for SigLIP vision encoder alpha in [0, 1] (default: sweep alpha).",
    )
    p_wise.set_defaults(func=_cmd_wise_bridge)

    p_nsp = sub.add_parser(
        "nsp-proj",
        help="Synthesize Prior-Anchored Null-Space Projected (NSP) checkpoints (Table 2b ablation)",
    )
    p_nsp.add_argument("--sft-npz", type=Path, required=True)
    p_nsp.add_argument("--heldout-anchor-index", type=Path, nargs="+", required=True)
    p_nsp.add_argument("--training-manifest", type=Path, default=None)
    p_nsp.add_argument("--allow-unverified-manifest", action="store_true")
    p_nsp.add_argument("--out-dir", type=Path, required=True)
    p_nsp.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_nsp.add_argument("--num-batches", type=int, default=16)
    p_nsp.add_argument("--batch-size", type=int, default=8)
    p_nsp.add_argument("--seed", type=int, default=20261203)
    p_nsp.add_argument(
        "--variants",
        nargs="+",
        default=["NSP_r16_g70_L75:16:0.70:0.75"],
        help="Each entry: NAME:NULL_RANK:GAMMA_AE:ALPHA_LORA",
    )
    p_nsp.set_defaults(func=_cmd_nsp_proj)

    p_soup = sub.add_parser(
        "soup-ckpts",
        help="Build an exact rank-r LoRA-Aware multi-checkpoint weight soup (.npz) with zero retraining",
    )
    p_soup.add_argument("--ckpt-npz", type=Path, nargs="+", required=True)
    p_soup.add_argument("--out-npz", type=Path, required=True)
    p_soup.add_argument("--weights", type=str, default="", help="Optional comma-separated positive weights")
    p_soup.set_defaults(func=_cmd_soup_ckpts)

    p_serve = sub.add_parser("serve-delta", help="Serve G0 + SFT/WiSE-FT delta over WebSocket")
    p_serve.add_argument("--delta-npz", type=str, required=True)
    p_serve.add_argument("--port", type=int, required=True)
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_serve.add_argument(
        "--return-siglip-grid",
        action="store_true",
        help="Return 4x4 pooled PaliGemma SigLIP grid features (3, 16, 2048) fp16 by default for callhead12.",
    )
    p_serve.set_defaults(func=_cmd_serve_delta)

    p_eval = sub.add_parser("eval-rollout", help="Run parallel same-seed closed-loop rollouts vs G0")
    p_eval.add_argument("--task", type=str, required=True)
    p_eval.add_argument("--split", choices=["pretrain", "target"], default="pretrain")
    p_eval.add_argument("--start-seed", type=int, default=None, help="Explicit starting seed (e.g. 30 for Dev-Val, 200 for Hidden-Final)")
    p_eval.add_argument("--seed-list", type=str, default=None, help="Optional comma-separated explicit seed list")
    p_eval.add_argument("--num-seeds", type=int, default=30)
    p_eval.add_argument(
        "--allow-hidden-final",
        action="store_true",
        help="Explicit unlock required when evaluating sealed Hidden-Final (200..249) or split='target' OOD.",
    )
    p_eval.add_argument(
        "--allow-train-dev",
        action="store_true",
        help="Explicit unlock to evaluate pretrain seeds outside Dev-Val (30..79), e.g. Train-Dev diagnostic seeds.",
    )
    p_eval.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_T0_STEPS,
        help="Max steps per episode (set 0 to inherit each task's official RoboCasa env.horizon).",
    )
    p_eval.add_argument("--model", type=str, action="append", default=[], help="NAME=DELTA_NPZ_PATH (repeatable; omit to run G0 only)")
    p_eval.add_argument(
        "--gpu-slots",
        type=str,
        default="",
        help="Comma-separated GPU_ID:PORT slots, e.g. '0:8771,1:8772'",
    )
    p_eval.add_argument("--workers-per-server", type=int, default=8)
    p_eval.add_argument("--out-dir", type=Path, required=True)
    p_eval.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_eval.add_argument("--pi05-python", type=Path, default=DEFAULT_PI05_PYTHON)
    p_eval.set_defaults(func=_cmd_eval_rollout)

    p_sel = sub.add_parser("select-ckpt", help="Select best SFT checkpoint on Dev-Val (seed 30..79)")
    p_sel.add_argument("--eval-spec", type=Path, required=True)
    p_sel.add_argument("--out-json", type=Path, default=None)
    p_sel.add_argument("--max-t0-drop-pp", type=float, default=0.05)
    p_sel.add_argument("--max-cotrain-loss-drift", type=float, default=0.025)
    p_sel.set_defaults(func=_cmd_select_ckpt)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
