"""Shared constants and input construction for the stage call head (numpy only).

Inputs of one state point (all available online in sim; the StageTracker runs online anyway):
  vis    frozen pi05 SigLIP features: mean [3,2048] or grid [3,16,2048]
  state  pi05 state (16)
  queue  remaining planned native actions (16x12) + mask (16)
  time   step/H, (H-t)/H, stage budget left (deadline-t)/H, time in stage /H, fraction of stage budget used,
         is-last-stage
  priv   privileged sim state (user decision 2026-11-18): StageTracker live measurements mapped onto shared
         semantic slots (contact / eef-to-target distance are shared by all tasks) + curated raw observations
  cond   task id (7), primitive id (5), task x stage cell (17)
"""

from __future__ import annotations

import numpy as np

TASKS = ("od", "tos", "ppdc", "ppcd", "ppcm", "csm", "cserve")
PRIMS = ("GRASP", "LIFT", "PLACE", "PULL", "ROTATE")
SEQ = {
    "od": ("GRASP", "PULL"),
    "tos": ("GRASP", "ROTATE"),
    "ppdc": ("GRASP", "LIFT", "PLACE"),
    "ppcd": ("GRASP", "LIFT", "PLACE"),
    "ppcm": ("GRASP", "PLACE"),
    "csm": ("GRASP", "LIFT", "PLACE"),
    "cserve": ("GRASP", "PLACE"),
}
CELLS = tuple(f"{t}/{s}" for t in TASKS for s in SEQ[t])

RAW_CURATED = (
    [f"robot0_gripper_qpos[{i}]" for i in range(2)]
    + [f"robot0_gripper_qvel[{i}]" for i in range(2)]
    + [f"robot0_base_to_eef_pos[{i}]" for i in range(3)]
    + [f"robot0_base_to_eef_quat[{i}]" for i in range(4)]
    + [f"robot0_joint_vel[{i}]" for i in range(7)]
    + [f"obj_to_robot0_eef_pos[{i}]" for i in range(3)]
    + [f"obj_quat[{i}]" for i in range(4)]
)


def time_matrix(table):
    t, H = table["step"].astype(np.float64), table["H"].astype(np.float64)
    left = table["deadline_step"] - t
    ins = t - table["stage_entered_at"]
    last = np.isnan(table["B"]).astype(np.float64)
    names = [
        "t/H",
        "(H-t)/H",
        "budget_left/H",
        "in_stage/H",
        "frac_budget_used",
        "is_last_stage",
        "log_budget_left",
    ]
    cols = [
        t / H,
        (H - t) / H,
        left / H,
        ins / H,
        ins / np.maximum(ins + left, 1),
        last,
        np.log1p(np.maximum(left, 0)) / np.log(1000),
    ]
    return np.stack(cols, 1).astype(np.float32), names


class Normalizer:
    """mean/std per column on train, NaN-aware; after normalising NaN -> 0 (= train mean) and |z| <= 6."""

    def __init__(self, stats=None):
        self.stats = stats or {}

    def fit(self, name, x):
        x = x.reshape(len(x), -1).astype(np.float64)
        mu = np.nanmean(x, 0) if x.shape[1] else np.zeros(0)
        sd = np.nanstd(x, 0) if x.shape[1] else np.zeros(0)
        mu, sd = np.nan_to_num(mu), np.nan_to_num(sd)
        self.stats[name] = (mu.tolist(), (sd + 1e-4).tolist())

    def apply(self, name, x):
        mu, sd = (np.asarray(v, np.float32) for v in self.stats[name])
        shp = x.shape
        z = (x.reshape(len(x), -1) - mu) / sd
        return np.clip(np.nan_to_num(z, nan=0.0), -6, 6).reshape(shp).astype(np.float32)
