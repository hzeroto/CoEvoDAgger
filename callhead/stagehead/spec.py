"""Normalization and time features for the frozen failure monitor."""

import numpy as np

RAW_CURATED = (
    [f"robot0_gripper_qpos[{i}]" for i in range(2)] + [f"robot0_gripper_qvel[{i}]" for i in range(2)]
    + [f"robot0_base_to_eef_pos[{i}]" for i in range(3)] + [f"robot0_base_to_eef_quat[{i}]" for i in range(4)]
    + [f"robot0_joint_vel[{i}]" for i in range(7)]
    + [f"obj_to_robot0_eef_pos[{i}]" for i in range(3)] + [f"obj_quat[{i}]" for i in range(4)]
)


def time_matrix(table):
    t, H = table["step"].astype(np.float64), table["H"].astype(np.float64)
    left = table["deadline_step"] - t
    ins = t - table["stage_entered_at"]
    last = np.isnan(table["B"]).astype(np.float64)
    names = ["t/H", "(H-t)/H", "budget_left/H", "in_stage/H", "frac_budget_used", "is_last_stage", "log_budget_left"]
    cols = [t / H, (H - t) / H, left / H, ins / H, ins / np.maximum(ins + left, 1), last, np.log1p(np.maximum(left, 0)) / np.log(1000)]
    return np.stack(cols, 1).astype(np.float32), names


class Normalizer:
    """mean/std per column on train, NaN-aware; after normalising NaN -> 0 (= train mean) and |z| <= 6."""

    def __init__(self, stats=None):
        self.stats = stats or {}

    def apply(self, name, x):
        mu, sd = (np.asarray(v, np.float32) for v in self.stats[name])
        shp = x.shape
        z = (x.reshape(len(x), -1) - mu) / sd
        return np.clip(np.nan_to_num(z, nan=0.0), -6, 6).reshape(shp).astype(np.float32)
