"""Instance-aware inputs for historical stage-head snapshots and v19."""

from __future__ import annotations

import re

import numpy as np

from .spec import RAW_CURATED, Normalizer, time_matrix  # noqa: F401 - shared API

OLD_TARGET = (
    "oc",
    "ppdc",
    "tom",
    "csm",
    "tos",
    "cbl",
    "sbs",
    "heatmug",
    "snack",
    "prepcoffee",
    "adjheat",
    "restock",
)
NEW_TASK_IDS = {
    "PickPlaceCounterToCabinet": "ppctc",
    "CloseFridge": "cfridge",
    "KettleBoiling": "kettle",
    "SteamInMicrowave": "steam",
}
NEW_STAGE_KEYS = {
    "ppctc": ("0:GRASP", "0:LIFT", "0:PLACE"),
    "cfridge": ("0:GRASP", "0:SWING"),
    "kettle": ("0:GRASP", "0:LIFT", "0:PLACE", "1:GRASP", "1:ROTATE"),
    "steam": (
        "0:GRASP",
        "0:LIFT",
        "0:PLACE",
        "1:GRASP",
        "1:LIFT",
        "1:PLACE",
        "2:GRASP",
        "2:SWING",
        "3:PRESS",
    ),
}
NEW_TRACE_VERSION = "stagegt12-trace-v1.6-new4"
TARGET = OLD_TARGET + tuple(NEW_TASK_IDS.values())
AUX = ("od", "ppcd", "ppcm", "cserve")
OLD_TASKS = OLD_TARGET[:-1] + AUX + ("restock",)
TASKS = OLD_TASKS + tuple(NEW_TASK_IDS.values())
PRIMS = ("GRASP", "LIFT", "PLACE", "PULL", "ROTATE", "PRESS", "SWING")

PRIV_SLOTS = (
    ("touch", ("grip_touch", "handle_touch", "knob_touch", "touch")),
    ("eef_target", ("eef_obj", "eef_handle", "eef_knob", "handle_dist", "button_dist")),
    *(
        (s, (s,))
        for s in (
            "held",
            "on_src",
            "resting",
            "placed",
            "dz",
            "dxy",
            "v_lin",
            "finger_q",
            "open_m",
            "d_open",
            "door_state",
            "fx_touch",
            "gap",
            "d_gap",
        )
    ),
    ("knob_sin", ("knob:sin", "knob_sin")),
    ("knob_cos", ("knob:cos", "knob_cos")),
    ("other_knob_dmax", ("other_knob_dmax",)),
    ("door_q", ("q",)),
    ("door_qmax", ("qmax",)),
    ("door_progress", ("progress",)),
    ("button_far", ("far",)),
)

# Current-operation fields from privileged12, followed by the two global
# measurements and the Kettle burner distance/binding from BurnerKnobOp12.
NEW_OP_PRIV = (
    "rel_v",
    "co_move",
    "tilt",
    "target_dist",
    "steps_since_held",
    "steps_since_touch",
    "q_norm",
    "linear",
    "dq16",
    "steps_since_progress",
    "press_depth",
    "btn_touch",
    "steps_near",
    "press_depth_is_joint",
    "dgap16",
    "burner_dist",
    "knob_bound",
)
NEW_GLOBAL_PRIV = ("eef_speed", "grip_open")


def cells_from_rows(rows):
    """Retain the historical observed cell order, then append the C2 routes."""
    cells = {f"{r['task_short']}/{r['stage_key']}" for r in rows}
    old = sorted(
        c for c in cells if c.split("/", 1)[0] in OLD_TASKS and not c.startswith("restock/")
    )
    old += sorted(c for c in cells if c.startswith("restock/"))
    extended = any(r["task_short"] in NEW_STAGE_KEYS for r in rows)
    new = (
        [f"{task}/{key}" for task, keys in NEW_STAGE_KEYS.items() for key in keys]
        if extended
        else []
    )
    if cells - set(old + new):
        raise ValueError(f"Unknown cells: {sorted(cells - set(old + new))}")
    return tuple(old + new)


def select_measurements(table, source=None):
    """Select current operation before alias mapping; never fall back to another op.

    Source disambiguates old/new rows in a union table, even if every measurement
    on a new row is missing. Without it, any non-NaN prefixed value marks a new row.
    """
    arr = np.asarray(table["meas"], dtype=np.float64)
    names = [str(n) for n in table["meas_names"]]
    prefixed = [(j, re.fullmatch(r"(\d+)__(.+)", name)) for j, name in enumerate(names)]
    prefixed = [(j, int(m[1]), m[2]) for j, m in prefixed if m]
    new = (
        np.isin(source, ("new12", "new16"))
        if source is not None
        else (
            np.any(~np.isnan(arr[:, [j for j, _, _ in prefixed]]), axis=1)
            if prefixed
            else np.zeros(len(arr), bool)
        )
    )
    selected = {}
    for j, name in enumerate(names):
        if not re.fullmatch(r"\d+__.+", name):
            selected[name] = (
                arr[:, j].copy() if name in NEW_GLOBAL_PRIV else np.where(new, np.nan, arr[:, j])
            )
    for j, op, name in prefixed:
        selected.setdefault(name, np.full(len(arr), np.nan))
        use = new & (np.asarray(table["op_index"]) == op)
        selected[name][use] = arr[use, j]
    return selected


def priv_matrix(table, raw_mode="curated", source=None, *, extended=False):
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
    if extended:
        use = np.asarray(source) == "new16"
        for name in NEW_OP_PRIV + NEW_GLOBAL_PRIV:
            value = meas.get(name, missing)
            cols.append(np.where(use & np.isfinite(value), value, np.nan))
            names.append(f"meas:{name}")
    return np.stack(cols, axis=1).astype(np.float32), names
