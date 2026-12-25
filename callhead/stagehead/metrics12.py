"""Soft-risk metrics with TARGET-only cell macro and explicit success AUROC."""
from __future__ import annotations

import numpy as np


def _bce(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auroc(score, positive):
    """Mann-Whitney AUC with average ranks for ties; undefined -> NaN."""
    positive = np.asarray(positive, bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if not n1 or not n0:
        return float("nan")
    order = np.argsort(score)
    sorted_score = np.asarray(score)[order]
    _, first, counts = np.unique(sorted_score, return_index=True, return_counts=True)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.repeat(first + (counts + 1) / 2, counts)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores(p, y, k):
    if len(p) == 0:
        return {"n": 0, "bce_soft": None, "brier_soft": None, "auroc_success_k_ge_4": None}
    # k>=4 is success, so the matching score is 1-risk.
    auc = auroc(1 - p, k >= 4)
    return {"n": len(p), "bce_soft": _bce(p, y),
            "brier_soft": float(np.mean((p - y) ** 2)),
            "auroc_success_k_ge_4": float(auc) if np.isfinite(auc) else None}


def full_report(p, d, idx):
    p = np.asarray(p, dtype=np.float64)
    y, k, cell = d["risk"][idx], d["k"][idx], d["cell"][idx]
    target, task = d["is_target"][idx], d["task"][idx]

    def group(mask):
        r = scores(p[mask], y[mask], k[mask])
        eligible = mask & target
        bces = [_bce(p[eligible & (cell == c)], y[eligible & (cell == c)])
                for c in np.unique(cell[eligible])]
        r["target_macro_bce"] = float(np.mean(bces)) if bces else None
        r["n_target_cells"] = len(bces)
        return r

    truncated, source = d["truncated"][idx], d["source"][idx]
    return {
        "target_macro_bce": group(target)["target_macro_bce"],
        "target": group(target), "all": group(np.ones(len(idx), bool)),
        "by_task": {d["tasks"][t]: group(task == t) for t in np.unique(task)},
        "by_cell": {d["cells"][c]: group(cell == c) for c in np.unique(cell)},
        "by_truncation": {"truncated": group(truncated), "untruncated": group(~truncated)},
        "by_source": {s: group(source == s) for s in ("old7", "new12")},
        "by_source_truncation": {f"{s}/{name}": group((source == s) & mask)
                                 for s in ("old7", "new12")
                                 for name, mask in (("truncated", truncated), ("untruncated", ~truncated))},
    }
