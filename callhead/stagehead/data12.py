"""Load only train/val snapshot12 rows and ordered, read-only SigLIP caches."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

try:
    from .spec12 import TARGET, TASKS, PRIMS, cells_from_rows, priv_matrix, time_matrix
except ImportError:
    from spec12 import TARGET, TASKS, PRIMS, cells_from_rows, priv_matrix, time_matrix

OUT = Path(os.environ.get("CALLHEAD12_TRAIN_ROOT", "runs/callhead12-training"))
FEATURE_DIRS = tuple(map(Path, os.environ.get("CALLHEAD12_FEATURE_DIRS", str(OUT / "features")).split(os.pathsep)))


def resolve_snapshot(snap):
    root = OUT / "snapshots"
    p = Path(snap or (root / "LATEST").read_text().strip())
    return p if p.is_absolute() else root / p


def load_features(sids, vis, feat_dirs=None):
    if vis == "none":
        return None
    if vis not in ("mean", "grid"):
        raise ValueError(f"Unknown visual mode: {vis}")
    where, wanted = {}, set(sids)
    for directory in FEATURE_DIRS if feat_dirs is None else feat_dirs:
        for path in sorted(Path(directory).glob("siglip-part-*.npz")):
            with np.load(path, allow_pickle=False) as f:
                for i, sid in enumerate(f["sample_ids"].tolist()):
                    if sid in wanted:
                        where.setdefault(sid, (path, i))
        if len(where) == len(wanted):
            break
    missing = sorted(wanted - where.keys())
    if missing:
        raise ValueError(f"{len(missing)} points have no SigLIP features: {missing}")
    grouped = {}
    for dst, sid in enumerate(sids):
        path, src = where[sid]
        grouped.setdefault(path, []).append((dst, src))
    out = None
    expected = (3, 2048) if vis == "mean" else (3, 16, 2048)
    for path, pairs in grouped.items():
        with np.load(path, allow_pickle=False) as f:
            arr = f[vis]
            if arr.shape[0] != len(f["sample_ids"]):
                raise ValueError(
                    f"Feature row count differs from sample_ids in {path}: {arr.shape[0]} vs {len(f['sample_ids'])}"
                )
            if arr.shape[1:] != expected:
                raise ValueError(f"Bad {vis} feature shape: {path}: {arr.shape}; expected (N, *{expected})")
            if out is None:
                out = np.empty((len(sids),) + expected, np.float16)
            dst, src = zip(*pairs)
            out[list(dst)] = arr[list(src)]
    return out


def load(snapshot, vis="mean", raw_mode="curated", exclude_tasks=()):
    sdir = resolve_snapshot(snapshot)
    with (sdir / "labels.jsonl").open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not (rows and all(r["split"] in ("train", "val") for r in rows)):
        raise ValueError("snapshot must contain only train/val, no test points")
    with np.load(sdir / "table.npz", allow_pickle=False) as f:
        tab = dict(f)
    sids = [r["sample_id"] for r in rows]
    if sids != tab["sample_id"].tolist():
        raise ValueError("labels.jsonl / table.npz row order differs")
    if len(sids) != len(set(sids)):
        raise ValueError("duplicate sample IDs")
    if not all(r["task_short"] in TASKS for r in rows):
        raise ValueError("unknown or unlabelled task")
    excluded = {t for val in (exclude_tasks or ()) for t in str(val).split(",") if t}
    unknown = excluded - set(TASKS)
    if unknown:
        raise ValueError(f"unknown excluded tasks: {sorted(unknown)}")
    if excluded:
        n_orig = len(rows)
        keep_mask = np.array([r["task_short"] not in excluded for r in rows], dtype=bool)
        rows = [r for r, use in zip(rows, keep_mask) if use]
        sids = [r["sample_id"] for r in rows]
        tab = {
            k: (v[keep_mask] if isinstance(v, np.ndarray) and v.ndim and len(v) == n_orig else v)
            for k, v in tab.items()
        }
        if not rows:
            raise ValueError("all snapshot rows were excluded by exclude_tasks")
    source = np.array([r["source"] for r in rows])
    if not np.isin(source, ["old7", "new12"]).all():
        raise ValueError("unknown source")
    for key in ("op_index", "n_ops"):
        if not np.array_equal(tab[key], [r[key] for r in rows]):
            raise ValueError(f"row/table {key} mismatch")
    if not ((tab["op_index"] >= 0) & (tab["op_index"] < tab["n_ops"])).all():
        raise ValueError("invalid operation index")
    if not ((tab["m"] == 8) & (tab["k"] >= 0) & (tab["k"] <= tab["m"])).all():
        raise ValueError("invalid K=8 labels")
    cells = cells_from_rows(rows)
    ci = {name: i for i, name in enumerate(cells)}
    priv, pn = priv_matrix(tab, raw_mode, source)
    tm, tn = time_matrix(tab)
    d = {
        "rows": rows, "snapshot": str(sdir), "sample_id": np.array(sids),
        "split": np.array([r["split"] for r in rows]),
        "task": np.array([TASKS.index(r["task_short"]) for r in rows]),
        "prim": np.array([PRIMS.index(r["stage"]) for r in rows]),
        "cell": np.array([ci[f"{r['task_short']}/{r['stage_key']}"] for r in rows]),
        "prim_cell": np.array([f"{r['task_short']}/{r['stage']}" for r in rows]),
        "is_target": np.array([r["task_short"] in TARGET for r in rows], dtype=bool),
        "source": source, "stage_key": np.array([r["stage_key"] for r in rows]),
        "tasks": TASKS, "prims": PRIMS, "cells": cells,
        "state": tab["state"].astype(np.float32), "queue": tab["queue"].astype(np.float32),
        "mask": tab["mask"].astype(np.float32), "time": tm, "priv": priv,
        "k": tab["k"].astype(np.int64), "m": tab["m"].astype(np.int64),
        "stage_budget": tab["stage_budget"], "B": tab["B"],
        "truncated": tab["stage_budget"] < tab["B"],
        "names": {"priv": pn, "time": tn},
    }
    d["risk"] = (1 - d["k"] / d["m"]).astype(np.float32)
    d["vis"] = load_features(sids, vis)
    return d
