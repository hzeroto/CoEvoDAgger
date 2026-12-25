"""Instance-aware inputs for snapshot12; the legacy spec remains unchanged."""
from __future__ import annotations

import re
import numpy as np

try:
    from .spec import RAW_CURATED, Normalizer, time_matrix  # noqa: F401
except ImportError:
    from spec import RAW_CURATED, Normalizer, time_matrix  # noqa: F401

TARGET = ("oc", "ppdc", "tom", "csm", "tos", "cbl", "sbs", "heatmug", "snack", "prepcoffee", "adjheat", "restock")
AUX = ("od", "ppcd", "ppcm", "cserve")
TASKS = TARGET[:-1] + AUX + ("restock",)  # preserve every existing task index
PRIMS = ("GRASP", "LIFT", "PLACE", "PULL", "ROTATE", "PRESS", "SWING")

PRIV_SLOTS = (
    ("touch", ("grip_touch", "handle_touch", "knob_touch", "touch")),
    ("eef_target", ("eef_obj", "eef_handle", "eef_knob", "handle_dist", "button_dist")),
    *((s, (s,)) for s in ("held", "on_src", "resting", "placed", "dz", "dxy", "v_lin", "finger_q",
                           "open_m", "d_open", "door_state", "fx_touch", "gap", "d_gap")),
    ("knob_sin", ("knob:sin", "knob_sin")), ("knob_cos", ("knob:cos", "knob_cos")),
    ("other_knob_dmax", ("other_knob_dmax",)),
    ("door_q", ("q",)), ("door_qmax", ("qmax",)), ("door_progress", ("progress",)),
    ("button_far", ("far",)),
)


def cells_from_rows(rows):
    """Vocabulary is local to a snapshot, never a hard-coded global."""
    cells = {f"{r['task_short']}/{r['stage_key']}" for r in rows}
    return tuple(sorted(c for c in cells if not c.startswith("restock/")) +
                 sorted(c for c in cells if c.startswith("restock/")))


def select_measurements(table, source=None):
    """Select current operation before alias mapping; never fall back to another op.

    Source disambiguates old/new rows in a union table, even if every measurement
    on a new row is missing. Without it, any non-NaN prefixed value marks a new row.
    """
    arr = np.asarray(table["meas"], dtype=np.float64)
    names = [str(n) for n in table["meas_names"]]
    prefixed = [(j, re.fullmatch(r"(\d+)__(.+)", name)) for j, name in enumerate(names)]
    prefixed = [(j, int(m[1]), m[2]) for j, m in prefixed if m]
    new = (np.asarray(source) == "new12") if source is not None else (
        np.any(~np.isnan(arr[:, [j for j, _, _ in prefixed]]), axis=1)
        if prefixed else np.zeros(len(arr), bool))
    selected = {}
    for j, name in enumerate(names):
        if not re.fullmatch(r"\d+__.+", name):
            selected[name] = np.where(new, np.nan, arr[:, j])
    for j, op, name in prefixed:
        selected.setdefault(name, np.full(len(arr), np.nan))
        use = new & (np.asarray(table["op_index"]) == op)
        selected[name][use] = arr[use, j]
    return selected


def priv_matrix(table, raw_mode="curated", source=None):
    if raw_mode not in ("none", "curated", "all"):
        raise ValueError(f"Unknown raw mode: {raw_mode}")
    meas = select_measurements(table, source)
    n = len(table["meas"])
    missing = np.full(n, np.nan)
    knob = meas.get("knob", missing)
    meas["knob:sin"], meas["knob:cos"] = np.sin(knob), np.cos(knob)
    cols, names = [], []
    for slot, recipe in PRIV_SLOTS:
        v = missing.copy()
        for name in recipe:
            c = meas.get(name, missing)
            if slot == "eef_target":
                c = np.where(np.isinf(c), np.nan, c)
            v = np.where(np.isnan(v), c, v)
        cols.append(v)
        names.append(f"meas:{slot}")
    denom = np.maximum(1, np.asarray(table["n_ops"]) - 1)
    for slot, key in (("ops_done_frac", "ops_done"), ("op_pos", "op_index")):
        cols.append(np.asarray(table[key]) / denom)
        names.append(f"meas:{slot}")
    rn = [str(n) for n in table["raw_names"]]
    raw = np.asarray(table["raw"], dtype=np.float64)
    want = RAW_CURATED if raw_mode == "curated" else (rn if raw_mode == "all" else ())
    for name in want:
        cols.append(raw[:, rn.index(name)] if name in rn else missing.copy())
        names.append(f"raw:{name}")
    return np.stack(cols, axis=1).astype(np.float32), names
