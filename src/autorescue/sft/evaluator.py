"""AutoDagger × AutoRescue v3 — Paired Statistical Evaluator & `Dev-Val` Checkpoint Selector.

Implements strict split-isolated evaluation (`Dev-Val = seed 30..49` for model/dose selection;
`Hidden-Final = seed 200..249` & `split="target"` strictly reserved for frozen final test):
  1. Paired `L1` (per-fork rescue rate) & `L2` (seed-clustered mean fork rescue rate `s(f)`).
  2. Seed-clustered non-parametric bootstrap 95% confidence intervals (`10,000` resamples).
  3. Exact finite-sample / tie-corrected Wilcoxon signed-rank test on paired `L2` seed scores.
  4. Exact two-sided binomial McNemar test on paired `t=0` full-episode outcomes.
  5. Guardrail-enforced checkpoint selection (`max Dev-Val L2` subject to `t=0` drop `<= 5pp`
     and `Co-Train` anchor-loss drift `<= 2.5%`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .config import assert_seed_in_split


def _average_tie_ranks(abs_vals: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Assign 1-based average ranks to `abs_vals` and return `(ranks, tie_group_sizes)`."""
    n = int(abs_vals.shape[0])
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_vals = abs_vals[order]
    ranks = np.empty((n,), dtype=np.float64)
    tie_sizes: list[int] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(sorted_vals[j]) - float(sorted_vals[i])) <= 1.0e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if (j - i) > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def wilcoxon_signed_rank_two_sided(paired_deltas: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on paired cluster differences `cand - base`.

    Uses the exact `2^n` sign-flip distribution on tie-averaged ranks for `1 <= n_nonzero <= 16`,
    and tie-corrected normal approximation with continuity correction for `n_nonzero > 16`.
    """
    arr = np.asarray(paired_deltas, dtype=np.float64).reshape(-1)
    nz = arr[np.abs(arr) > 1.0e-12]
    n_nz = int(nz.shape[0])
    if n_nz == 0:
        return {"w_plus": 0.0, "w_stat": 0.0, "p_value": 1.0, "n_nonzero": 0.0}

    ranks, tie_sizes = _average_tie_ranks(np.abs(nz))
    signs = np.sign(nz)
    w_plus = float(np.sum(ranks[signs > 0]))
    w_minus = float(np.sum(ranks[signs < 0]))
    w_stat = min(w_plus, w_minus)
    mean_w = 0.25 * n_nz * (n_nz + 1)

    if n_nz <= 16:
        # Vectorized exact 2^n sign-flip distribution over the observed ranks
        bits = ((np.arange(1 << n_nz, dtype=np.uint32)[:, None] >> np.arange(n_nz, dtype=np.uint32)) & 1).astype(
            np.float64
        )
        all_w_plus = bits @ ranks
        obs_dev = abs(w_plus - mean_w)
        extreme = np.sum(np.abs(all_w_plus - mean_w) >= obs_dev - 1.0e-12)
        p_val = float(extreme) / float(1 << n_nz)
        return {
            "w_plus": round(w_plus, 6),
            "w_stat": round(w_stat, 6),
            "p_value": float(np.clip(p_val, 0.0, 1.0)),
            "n_nonzero": float(n_nz),
        }

    tie_term = sum(t * (t - 1) * (t + 1) for t in tie_sizes)
    var_w = (n_nz * (n_nz + 1) * (2 * n_nz + 1) - 0.5 * tie_term) / 24.0
    if var_w <= 1.0e-12:
        return {"w_plus": round(w_plus, 6), "w_stat": round(w_stat, 6), "p_value": 1.0, "n_nonzero": float(n_nz)}

    z = (max(0.0, abs(w_plus - mean_w) - 0.5)) / math.sqrt(var_w)
    p_val = math.erfc(z / math.sqrt(2.0))
    return {
        "w_plus": round(w_plus, 6),
        "w_stat": round(w_stat, 6),
        "p_value": float(np.clip(p_val, 0.0, 1.0)),
        "n_nonzero": float(n_nz),
    }


def mcnemar_exact_two_sided(
    baseline_outcomes: Sequence[bool | int | float],
    candidate_outcomes: Sequence[bool | int | float],
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary outcomes."""
    b_arr = np.asarray(baseline_outcomes, dtype=np.float64).reshape(-1) >= 0.5
    c_arr = np.asarray(candidate_outcomes, dtype=np.float64).reshape(-1) >= 0.5
    if b_arr.shape != c_arr.shape:
        raise ValueError(f"McNemar length mismatch: {b_arr.shape} vs {c_arr.shape}")

    n_improve = int(np.sum((~b_arr) & c_arr))
    n_regress = int(np.sum(b_arr & (~c_arr)))
    n_disc = n_improve + n_regress
    if n_disc == 0:
        return {
            "improved_0_to_1": 0,
            "regressed_1_to_0": 0,
            "discordant_pairs": 0,
            "p_value": 1.0,
        }

    k_min = min(n_improve, n_regress)
    log_half_n = -n_disc * math.log(2.0)
    log_fact_n = math.lgamma(n_disc + 1)
    tail_prob = 0.0
    for k in range(k_min + 1):
        log_choose = log_fact_n - math.lgamma(k + 1) - math.lgamma(n_disc - k + 1)
        tail_prob += math.exp(log_choose + log_half_n)
    p_val = min(1.0, 2.0 * tail_prob)
    return {
        "improved_0_to_1": n_improve,
        "regressed_1_to_0": n_regress,
        "discordant_pairs": n_disc,
        "p_value": float(np.clip(p_val, 0.0, 1.0)),
    }


def cluster_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric cluster bootstrap `(1 - alpha)` confidence interval of the mean."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.shape[0])
    if n == 0:
        raise ValueError("cluster_bootstrap_ci requires >= 1 cluster value")
    if n == 1:
        v = float(arr[0])
        return (v, v)

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def _align_fork_records(
    records: Sequence[Mapping[str, Any]],
    *,
    split_role: str | None,
) -> dict[tuple[str, int, str], float]:
    out: dict[tuple[str, int, str], float] = {}
    for rec in records:
        task = str(rec["task"]).strip().lower()
        seed = int(rec["seed"])
        env_split = str(rec.get("split", "pretrain")).strip().lower()
        if split_role is not None:
            assert_seed_in_split(seed, split_role, env_split=env_split)
        fork_id = str(rec.get("fork_id", rec.get("branch_id", "f0")))
        key = (task, seed, fork_id)
        if key in out:
            raise ValueError(f"Duplicate fork evaluation key {key}")
        out[key] = float(rec["success"])
    if not out:
        raise ValueError("Empty fork evaluation records")
    return out


def compute_paired_fork_metrics(
    baseline_forks: Sequence[Mapping[str, Any]],
    candidate_forks: Sequence[Mapping[str, Any]],
    *,
    split_role: str | None = "dev_val",
    bootstrap_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired `L1` (per-fork) and `L2` (per-seed cluster) metrics + CI + Wilcoxon `p`."""
    base_map = _align_fork_records(baseline_forks, split_role=split_role)
    cand_map = _align_fork_records(candidate_forks, split_role=split_role)

    if set(base_map.keys()) != set(cand_map.keys()):
        missing = sorted(set(base_map.keys()) - set(cand_map.keys()))[:5]
        extra = sorted(set(cand_map.keys()) - set(base_map.keys()))[:5]
        raise ValueError(f"Paired fork keys mismatch: missing={missing}, extra={extra}")

    ordered_keys = sorted(base_map.keys())
    base_fork_vals = np.asarray([base_map[k] for k in ordered_keys], dtype=np.float64)
    cand_fork_vals = np.asarray([cand_map[k] for k in ordered_keys], dtype=np.float64)

    l1_base = float(np.mean(base_fork_vals))
    l1_cand = float(np.mean(cand_fork_vals))
    l1_delta = l1_cand - l1_base

    clusters: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for (task, s_val, _fid) in ordered_keys:
        clusters.setdefault((task, s_val), []).append(
            (base_map[(task, s_val, _fid)], cand_map[(task, s_val, _fid)])
        )

    ordered_clusters = sorted(clusters.keys())
    s_base = np.asarray([np.mean([p[0] for p in clusters[c]]) for c in ordered_clusters], dtype=np.float64)
    s_cand = np.asarray([np.mean([p[1] for p in clusters[c]]) for c in ordered_clusters], dtype=np.float64)
    s_delta = s_cand - s_base

    l2_base = float(np.mean(s_base))
    l2_cand = float(np.mean(s_cand))
    l2_delta = float(np.mean(s_delta))
    ci_lo, ci_hi = cluster_bootstrap_ci(s_delta, n_resamples=bootstrap_resamples, seed=seed)
    wilcoxon = wilcoxon_signed_rank_two_sided(s_delta)

    return {
        "fork_count": len(ordered_keys),
        "seed_cluster_count": len(ordered_clusters),
        "l1_baseline": round(l1_base, 6),
        "l1_candidate": round(l1_cand, 6),
        "l1_delta": round(l1_delta, 6),
        "l2_baseline": round(l2_base, 6),
        "l2_candidate": round(l2_cand, 6),
        "l2_delta": round(l2_delta, 6),
        "l2_delta_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "wilcoxon_l2": wilcoxon,
    }


def compute_paired_t0_guardrail(
    baseline_t0: Sequence[Mapping[str, Any]],
    candidate_t0: Sequence[Mapping[str, Any]],
    *,
    split_role: str | None = "dev_val",
    max_t0_drop_pp: float = 0.05,
    bootstrap_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired `t=0` full-episode success rate, McNemar exact `p`, and guardrail verdict."""
    base_map = _align_fork_records(baseline_t0, split_role=split_role)
    cand_map = _align_fork_records(candidate_t0, split_role=split_role)

    if set(base_map.keys()) != set(cand_map.keys()):
        missing = sorted(set(base_map.keys()) - set(cand_map.keys()))[:5]
        extra = sorted(set(cand_map.keys()) - set(base_map.keys()))[:5]
        raise ValueError(f"Paired t=0 keys mismatch: missing={missing}, extra={extra}")

    ordered_keys = sorted(base_map.keys())
    b_vals = np.asarray([base_map[k] for k in ordered_keys], dtype=np.float64)
    c_vals = np.asarray([cand_map[k] for k in ordered_keys], dtype=np.float64)

    sr_base = float(np.mean(b_vals))
    sr_cand = float(np.mean(c_vals))
    sr_delta = sr_cand - sr_base

    clusters: dict[tuple[str, int], list[float]] = {}
    for (task, s_val, _fid) in ordered_keys:
        clusters.setdefault((task, s_val), []).append(
            cand_map[(task, s_val, _fid)] - base_map[(task, s_val, _fid)]
        )
    cluster_deltas = np.asarray(
        [np.mean(clusters[c]) for c in sorted(clusters.keys())], dtype=np.float64
    )
    ci_lo, ci_hi = cluster_bootstrap_ci(cluster_deltas, n_resamples=bootstrap_resamples, seed=seed)
    mcnemar = mcnemar_exact_two_sided(b_vals, c_vals)
    passes = bool(sr_delta >= -float(max_t0_drop_pp) - 1.0e-9)

    return {
        "episode_count": len(ordered_keys),
        "seed_cluster_count": len(clusters),
        "t0_sr_baseline": round(sr_base, 6),
        "t0_sr_candidate": round(sr_cand, 6),
        "t0_sr_delta": round(sr_delta, 6),
        "t0_sr_delta_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "mcnemar": mcnemar,
        "max_t0_drop_pp": float(max_t0_drop_pp),
        "passes_t0_guardrail": passes,
    }


def select_best_checkpoint(
    *,
    baseline_forks: Sequence[Mapping[str, Any]],
    baseline_t0: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    max_t0_drop_pp: float = 0.05,
    max_cotrain_loss_drift: float = 0.025,
    bootstrap_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Select the optimal SFT checkpoint strictly on `Dev-Val` (`seed 30..49`).

    Each entry in `candidates` must provide:
      - `step`: int
      - `path`: str
      - `forks`: Sequence[Mapping] (paired with `baseline_forks`, all in `seed 30..49`)
      - `t0`: Sequence[Mapping] (paired with `baseline_t0`, all in `seed 30..49`)
      - `cotrain_anchor_drift`: optional float (defaults to `0.0`)
    """
    if not candidates:
        raise ValueError("select_best_checkpoint requires >= 1 candidate checkpoint")

    evaluated: list[dict[str, Any]] = []
    for cand in candidates:
        step = int(cand["step"])
        path = str(cand["path"])
        anchor_drift = float(cand.get("cotrain_anchor_drift", 0.0))

        fork_rep = compute_paired_fork_metrics(
            baseline_forks,
            cand["forks"],
            split_role="dev_val",
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        t0_rep = compute_paired_t0_guardrail(
            baseline_t0,
            cand["t0"],
            split_role="dev_val",
            max_t0_drop_pp=max_t0_drop_pp,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        passes_anchor = bool(anchor_drift <= float(max_cotrain_loss_drift) + 1.0e-9)
        eligible = bool(t0_rep["passes_t0_guardrail"] and passes_anchor)

        evaluated.append(
            {
                "step": step,
                "path": path,
                "cotrain_anchor_drift": round(anchor_drift, 6),
                "passes_anchor_guardrail": passes_anchor,
                "passes_t0_guardrail": t0_rep["passes_t0_guardrail"],
                "eligible": eligible,
                "fork_metrics": fork_rep,
                "t0_metrics": t0_rep,
            }
        )

    eligible_list = [e for e in evaluated if e["eligible"]]
    if not eligible_list:
        return {
            "decision": "fallback_to_g0_guardrail_blocked",
            "selected_step": None,
            "selected_path": None,
            "selected_report": None,
            "candidates": evaluated,
        }

    # Maximize Dev-Val L2, tie-break by higher Dev-Val t=0 SR, lower anchor drift, smaller step (milder dose)
    best = max(
        eligible_list,
        key=lambda e: (
            round(float(e["fork_metrics"]["l2_candidate"]), 8),
            round(float(e["t0_metrics"]["t0_sr_candidate"]), 8),
            -round(float(e["cotrain_anchor_drift"]), 8),
            -int(e["step"]),
        ),
    )
    return {
        "decision": "selected_best_dev_val_checkpoint",
        "selected_step": best["step"],
        "selected_path": best["path"],
        "selected_report": best,
        "candidates": evaluated,
    }
