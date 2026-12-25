"""Train snapshot12 stage heads. Defaults: five members, TARGET-cell validation BCE.

Smoke only: python callhead/stagehead/train12.py --name smoke12 --members 1 --epochs 3
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

try:
    from . import data12 as D
    from .metrics12 import full_report
    from .model import Cfg, StageHead
    from .spec12 import AUX, TARGET, Normalizer
except ImportError:
    import data12 as D
    from metrics12 import full_report
    from model import Cfg, StageHead
    from spec12 import AUX, TARGET, Normalizer

Cfg12 = Cfg


class StageHead12(StageHead):
    """Snapshot-sized stage head alias compatible with `Cfg(n_tasks, n_prims, n_cells, ...)`."""

    def __init__(self, cfg: Cfg):
        super().__init__(cfg)


def fit_norm(d, tr):
    norm = Normalizer()
    for key in ("state", "time", "priv"):
        norm.fit(key, d[key][tr])
    valid = d["queue"][tr][d["mask"][tr] > 0]
    # No valid queued actions: zeros are the only values the masked model sees.
    norm.fit("queue", valid if len(valid) else np.zeros((1, 12), np.float32))
    return norm


def batch_np(d, norm, idx):
    b = {key: norm.apply(key, d[key][idx]) for key in ("state", "time", "priv")}
    b["queue"] = (norm.apply("queue", d["queue"][idx].reshape(-1, 12)).reshape(-1, 16, 12)
                  * d["mask"][idx][..., None])
    b["mask"] = d["mask"][idx]
    for key in ("task", "prim", "cell"):
        b[key] = d[key][idx]
    if d["vis"] is not None:
        b["vis"] = d["vis"][idx].astype(np.float32)
    return b


def to_t(b, device):
    return {key: torch.from_numpy(np.ascontiguousarray(value)).to(device) for key, value in b.items()}


def predict(models, batch):
    with torch.no_grad():
        return np.mean([torch.sigmoid(model(batch)).cpu().numpy() for model in models], axis=0)


def task_weight_shares(d, idx, w):
    total = float(np.sum(w, dtype=np.float64))
    return {name: float(np.sum(w[d["task"][idx] == t], dtype=np.float64) / total)
            for t, name in enumerate(d["tasks"])}


BALANCE = "task"  # set from --balance in main()


def weights(d, idx, cap=3.0, aux_weight=0.5):
    """Task mode preserves exact task totals; cap clips within each task before renormalizing.

    Cell mode retains the historical inverse-cell / global-cap recipe.
    """
    if not np.isfinite(cap) or cap <= 0 or not np.isfinite(aux_weight) or aux_weight <= 0:
        raise ValueError("weight-cap and aux-weight must be finite and positive")
    cell = d["cell"][idx]
    if not len(cell):
        raise ValueError("empty training split")
    if BALANCE in ("task", "task-legacy"):
        # Two-level balance: every TARGET task gets the same total weight (so single-stage tasks
        # are not under-weighted), split equally over that task's cells; each AUX task gets aux_weight x a
        # TARGET task's total. Cap relative to each task mean, then restore that task's total.
        task = d["task"][idx]
        w = np.zeros(len(idx))
        for t in np.unique(task):
            in_t = task == t
            cells_t, inv_t, cnt_t = np.unique(cell[in_t], return_inverse=True, return_counts=True)
            w[in_t] = 1.0 / (len(cells_t) * cnt_t[inv_t])          # task total = 1
        w *= np.where(d["is_target"][idx], 1.0, aux_weight)
        w /= w.mean()
        if BALANCE == "task-legacy":
            w = np.minimum(w, cap)
        else:
            for t in np.unique(task):
                in_t = task == t
                total = w[in_t].sum()
                clipped = np.minimum(w[in_t], cap * w[in_t].mean())
                w[in_t] = clipped * (total / clipped.sum())
        w /= w.mean()
    else:
        _, inv, count = np.unique(cell, return_inverse=True, return_counts=True)
        w = 1.0 / count[inv]
        w /= w.mean()
        w = np.minimum(w, cap)
        w *= np.where(d["is_target"][idx], 1.0, aux_weight)
        w /= w.mean()
    shares = task_weight_shares(d, idx, w)
    targets = {t: shares[t] for t in TARGET if t in d["tasks"]}
    auxiliary = {t: shares[t] for t in AUX if t in d["tasks"]}
    if not targets:
        raise ValueError("training split has no TARGET tasks")
    if auxiliary and not (max(auxiliary.values()) < min(targets.values())):
        raise ValueError(
            "Every AUX task must have less total weight than every TARGET task; "
            f"shares={shares}. Reduce --aux-weight if needed."
        )
    return w.astype(np.float32)


def macro_bce(logit, y, cell, is_target):
    """Average BCE within each observed TARGET cell, then equally across cells."""
    assert bool(is_target.any()), "validation split has no TARGET cells"
    loss = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    return torch.stack([loss[is_target & (cell == c)].mean()
                        for c in torch.unique(cell[is_target])]).mean()


def task_names(values):
    """Accept space-separated and comma-separated CLI task names."""
    return tuple(dict.fromkeys(t for value in (values or ()) for t in value.split(",") if t))


def config_args(a):
    """Keep legacy default config output unchanged; record opt-in ablations only."""
    args = vars(a).copy()
    for key, default in (("seed_base", 1000), ("exclude_tasks", []), ("es_tasks", []),
                         ("norm_exclude_tasks", []), ("restock_own_prims", False)):
        if args[key] == default:
            del args[key]
    return args


def prepare_data(d, exclude_tasks=(), restock_own_prims=False):
    """In-memory ablations; the default is a literal no-op, including vocabularies."""
    excluded = set(task_names(exclude_tasks))
    unknown = excluded - set(d["tasks"])
    if unknown:
        raise ValueError(f"unknown excluded tasks: {sorted(unknown)}")
    if excluded:
        keep = ~np.isin(d["task"], [d["tasks"].index(t) for t in excluded])
        n = len(keep)
        out = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v)
               for k, v in d.items()}
        out["rows"] = [r for r, use in zip(d["rows"], keep) if use]
        for key, vocab in (("task", "tasks"), ("cell", "cells")):
            names = tuple(name for name in d[vocab]
                          if (name if key == "task" else name.split("/")[0]) not in excluded)
            out[key] = np.array([names.index(d[vocab][i]) for i in out[key]], dtype=np.int64)
            out[vocab] = names
        d = out
    if restock_own_prims:
        d = dict(d)
        own = np.array([d["tasks"][t] == "restock" for t in d["task"]])
        if not own.any():
            raise ValueError("--restock-own-prims requires Restock rows")
        used = sorted(set(d["prim"][own].tolist()))
        d["prims"] = tuple(d["prims"]) + tuple("restock:" + d["prims"][i] for i in used)
        prim = d["prim"].copy()
        for j, i in enumerate(used):
            prim[own & (prim == i)] = len(d["prims"]) - len(used) + j
        d["prim"] = prim
    return d


def selection_masks(d, tr, va, es_tasks=(), norm_exclude_tasks=()):
    es, excluded = task_names(es_tasks), task_names(norm_exclude_tasks)
    if set(es) - (set(TARGET) & set(d["tasks"])):
        raise ValueError("--es-tasks must name available TARGET tasks")
    if set(excluded) - set(d["tasks"]):
        raise ValueError("--norm-exclude-tasks contains unknown tasks")
    target_va = d["is_target"][va]
    if es:
        target_va = target_va & np.isin(d["task"][va], [d["tasks"].index(t) for t in es])
    norm_tr = tr
    if excluded:
        norm_tr = tr[~np.isin(d["task"][tr], [d["tasks"].index(t) for t in excluded])]
    if not len(norm_tr) or not target_va.any():
        raise ValueError("normalization train rows and early-stop TARGET val rows must be nonempty")
    return norm_tr, target_va


def train_member(cfg, btr, ytr, wtr, bva, yva, target_va, seed, a, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StageHead12(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_state, best_ep, bad, hist = float("inf"), None, 0, 0, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(ytr), device=device)
        loss_sum = 0.0
        for i in range(0, len(ytr), a.batch):
            j = perm[i:i + a.batch]
            l = nn.functional.binary_cross_entropy_with_logits(
                model({k: v[j] for k, v in btr.items()}), ytr[j], reduction="none")
            loss = (l * wtr[j]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = macro_bce(model(bva), yva, bva["cell"], target_va).item()
        if not np.isfinite(vl):
            raise RuntimeError("non-finite TARGET validation BCE")
        hist.append({"epoch": ep, "train_weighted_bce": loss_sum / len(ytr), "val_target_macro_bce": vl})
        print(f"seed {seed} epoch {ep + 1}: val_target_macro_bce={vl:.6f}", flush=True)
        if vl < best - 1e-4:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"seed": seed, "best_epoch": best_ep, "best_val_target_macro_bce": best,
                   "epochs_run": len(hist), "history": hist}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--snapshot")
    p.add_argument("--vis", default="mean", choices=["none", "mean", "grid"])
    p.add_argument("--raw", default="curated", choices=["none", "curated", "all"])
    for name in ("priv", "state", "queue", "time", "cond"):
        p.add_argument(f"--no-{name}", action="store_true")
    p.add_argument("--cond-mode", default="film", choices=["film", "concat"])
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    for name, default in (("pd", 64), ("dv", 128), ("n-q", 4), ("batch", 64),
                          ("epochs", 300), ("patience", 40), ("members", 5)):
        p.add_argument(f"--{name}", type=int, default=default)
    for name, default in (("dropout", .2), ("input-dropout", .1), ("token-dropout", .1),
                          ("modality-dropout", .1), ("weight-cap", 3.), ("aux-weight", .5),
                          ("lr", 1e-3), ("wd", 1e-2)):
        p.add_argument(f"--{name}", type=float, default=default)
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--frac-seed", type=int, default=0)
    p.add_argument("--balance", default="task", choices=["task", "task-legacy", "cell"], help="task: task-local soft cap; task-legacy: pre-task-18 global cap; cell: inverse cell count")
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--exclude-tasks", nargs="+", default=[])
    p.add_argument("--es-tasks", nargs="+", default=[])
    p.add_argument("--norm-exclude-tasks", nargs="+", default=[])
    p.add_argument("--restock-own-prims", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true")
    return p


def main():
    a = parser().parse_args()
    if Path(a.name).name != a.name or a.name in (".", ".."):
        raise ValueError("--name must be a single directory name")
    if min(a.members, a.epochs, a.batch, a.patience) < 1:
        raise ValueError("members, epochs, batch, patience must be positive")
    device = torch.device(a.device)  # one device only; no DataParallel/DDP
    d = prepare_data(
        D.load(a.snapshot, a.vis, a.raw, exclude_tasks=a.exclude_tasks),
        a.exclude_tasks,
        a.restock_own_prims,
    )
    tr, va = np.flatnonzero(d["split"] == "train"), np.flatnonzero(d["split"] == "val")
    if a.train_frac < 1:  # learning curve ablation: keep a fraction of train scene seeds per task (val untouched)
        rng = np.random.default_rng(a.frac_seed)
        seeds = np.array([d["rows"][i]["scene_seed"] for i in tr]); tk = d["task"][tr]; keep = np.zeros(len(tr), bool)
        for t in np.unique(tk):
            u = np.unique(seeds[tk == t]); sel = set(rng.choice(u, max(1, int(round(a.train_frac * len(u)))), replace=False).tolist())
            keep |= (tk == t) & np.isin(seeds, list(sel))
        tr = tr[keep]
    if not (len(tr) and len(va) and d["is_target"][va].any()):
        raise ValueError("need train and TARGET validation points")
    missing_cells = set(d["cell"][va]) - set(d["cell"][tr])
    if missing_cells:
        raise ValueError(f"validation cells lack train prior: {[d['cells'][c] for c in sorted(missing_cells)]}")
    global BALANCE
    BALANCE = a.balance
    w = weights(d, tr, a.weight_cap, a.aux_weight)
    shares = task_weight_shares(d, tr, w)
    norm_tr, target_va_np = selection_masks(d, tr, va, a.es_tasks, a.norm_exclude_tasks)
    norm = fit_norm(d, norm_tr)
    cfg = Cfg12(vis=a.vis, use_state=not a.no_state, use_queue=not a.no_queue, use_time=not a.no_time,
                use_priv=not a.no_priv, use_cond=not a.no_cond, cond_mode=a.cond_mode,
                n_tasks=len(d["tasks"]), n_prims=len(d["prims"]), n_cells=len(d["cells"]),
                n_priv=d["priv"].shape[1], n_time=d["time"].shape[1], pd=a.pd, dv=a.dv, n_q=a.n_q,
                hidden=a.hidden, dropout=a.dropout, input_dropout=a.input_dropout,
                token_dropout=a.token_dropout, modality_dropout=a.modality_dropout)
    out = D.OUT / "runs" / a.name
    if out.exists() and a.overwrite and list(out.glob("member-*.pt")):
        raise FileExistsError("Use a new run name; refusing to mix existing ensemble checkpoints")
    out.mkdir(parents=True, exist_ok=a.overwrite)
    active_targets = [t for t in TARGET if t in d["tasks"]]
    active_aux = [t for t in AUX if t in d["tasks"]]
    train_rows_by_task = {
        d["tasks"][int(t)]: int(np.sum(d["task"][tr] == t))
        for t in np.unique(d["task"][tr])
    }
    val_rows_by_task = {
        d["tasks"][int(t)]: int(np.sum(d["task"][va] == t))
        for t in np.unique(d["task"][va])
    }
    weight_recipes = {
        "task": "inverse task-cell count -> AUX factor -> task-local soft cap -> restore task totals",
        "task-legacy": "inverse task-cell count -> AUX factor -> sample mean 1 -> global cap -> sample mean 1",
        "cell": "inverse cell count -> sample mean 1 -> global cap -> AUX factor -> sample mean 1",
    }
    config = {"cfg": asdict(cfg), "args": config_args(a), "snapshot": d["snapshot"], "names": d["names"],
              "tasks": d["tasks"], "prims": d["prims"], "cells": d["cells"],
              "target_tasks": active_targets, "aux_tasks": active_aux,
              "observed_train_tasks": [t for t in d["tasks"] if t in train_rows_by_task],
              "observed_val_tasks": [t for t in d["tasks"] if t in val_rows_by_task],
              "train_rows_by_task": train_rows_by_task, "val_rows_by_task": val_rows_by_task,
              "task_weight_shares": shares,
              "selection_metric": "val.target_macro_bce",
              "weight_recipe": weight_recipes[a.balance],
              "auroc_definition": "success = k >= 4; score = 1 - predicted risk",
              "truncation_definition": "stage_budget < B; NaN B (last stage) is untruncated"}
    if a.es_tasks:
        config["selection_metric"] = "val.es_target_macro_bce"
        config["es_tasks"] = list(task_names(a.es_tasks))
        config["es_cells"] = [d["cells"][c] for c in np.unique(d["cell"][va][target_va_np])]
        config["history_metric_definition"] = "val_target_macro_bce in member history uses only es_cells; full val metrics still include all targets"
    if a.norm_exclude_tasks:
        config["normalization_train_rows"] = len(norm_tr)
    (out / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False))
    (out / "norm.json").write_text(json.dumps(norm.stats, allow_nan=False))
    btr, bva = to_t(batch_np(d, norm, tr), device), to_t(batch_np(d, norm, va), device)
    ytr, yva = (torch.from_numpy(d["risk"][idx]).to(device) for idx in (tr, va))
    wtr = torch.from_numpy(w).to(device)
    target_va = torch.from_numpy(target_va_np).to(device)
    t0, models, logs = time.time(), [], []
    for s in range(a.members):
        model, log = train_member(cfg, btr, ytr, wtr, bva, yva, target_va, a.seed_base + s, a, device)
        torch.save(model.state_dict(), out / f"member-{s}.pt")
        models.append(model)
        logs.append(log)
    ptr, pva = predict(models, btr), predict(models, bva)
    np.savez(out / "val_pred.npz", pred=pva,
             **{key: d[key][va] for key in ("sample_id", "risk", "k", "m", "cell", "prim", "task",
                                            "is_target", "source", "stage_key", "prim_cell",
                                            "stage_budget", "B", "truncated")})
    prior_vals = [
        (float(d["risk"][tr][d["cell"][tr] == c].mean()) if np.any(d["cell"][tr] == c) else None)
        for c in range(len(d["cells"]))
    ]
    prior = np.array([v if v is not None else float("nan") for v in prior_vals], dtype=np.float64)
    result = {"name": a.name, "snapshot": d["snapshot"], "n_train": len(tr), "n_val": len(va),
              "n_params_per_member": sum(q.numel() for q in models[0].parameters()),
              "train_seconds": time.time() - t0, "members": logs,
              "train": full_report(ptr, d, tr), "val": full_report(pva, d, va),
              "prior_train_cell_mean_risk": dict(zip(d["cells"], prior_vals)),
              "val_prior_baseline": full_report(prior[d["cell"][va]], d, va)}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({"name": a.name, "val_target": result["val"]["target"],
                      "prior_val_target": result["val_prior_baseline"]["target"]}), flush=True)


if __name__ == "__main__":
    main()
