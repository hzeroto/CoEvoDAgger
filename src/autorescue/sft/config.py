"""CoEvoDAgger — SFT Configuration & Split Firewall Constants.

Implements the outer-loop DAgger SFT protocol:
  1. Retrain fresh from the base checkpoint (`G0`) over cumulative rescue trajectories
     mixed 1:1 with base-policy co-training (`cotrain_ratio = 0.5`).
  2. Trajectory sanitization with selective supervision, active-DoF masking on inactive
     teacher base channels, and non-boundary arm-reversal horizon gating.
  3. Default adaptation updates VLM LoRA (`r=16`) + Action Expert with decoupled L2-SP
     regularization (`1e-4`) and EMA warmup (`0.99`).
  4. 3-tier RoboCasa365 seed firewall (`Train-Dev 0..29`, `Dev-Val 30..79`,
     `Hidden-Final 200..249` / `split="target"`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

ACTION_HORIZON: int = 50
ACTION_DIM: int = 32
RAW_ACTION_DIM: int = 12
STATE_PAD_DIM: int = 32
RAW_STATE_DIM: int = 16
PROMPT_MAX_TOKENS: int = 200

# D-axis Active-DoF Masks in 12D RoboCasa Policy Action Space:
#   [0..5]  6D arm EEF delta (dx, dy, dz, droll, dpitch, dyaw)
#   [6]     discrete gripper (-1 open / +1 close)
#   [7..9]  3D mobile base velocity (vx, vy, wz)
#   [10]    unused torso channel (zero-std padded 0.0 in OpenPI Normalize)
#   [11]    discrete base-mode toggle (-1 arm / +1 base; constant -1 during fixed-base teacher steps)
#   [12..31] OpenPI PadStatesAndActions(32) zero-padding channels (supervised 0.0 in pi0.py)
STUDENT_ACTIVE_DIMS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11)
TEACHER_ACTIVE_DIMS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
TEACHER_MASKED_BASE_DIMS: tuple[int, ...] = (7, 8, 9, 11)
CONTINUOUS_ARM_DIMS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
DISCRETE_ACTION_DIMS: tuple[int, ...] = (6, 11)

# Parameter-freeze regexes:
#   1. action_expert_only: excludes all vision (`img`) & VLM (`_0`) weights, matching ONLY Action Expert
#   2. vlm_lora_only: freezes SigLIP + base Gemma-2B + Action Expert, trains ONLY Gemma-2B LoRA (preserves G0 motion manifold)
#   3. vlm_lora_and_action_expert: freezes SigLIP + base Gemma-2B, trains Gemma-2B LoRA + full Action Expert
#   4. siglip_and_vlm_lora_and_action_expert: trains SigLIP + Gemma-2B LoRA + full Action Expert (OpenPI official)
ACTION_EXPERT_PATH_REGEX: str = r"^(?!.*img).*(_1|action_in_proj|action_out_proj|time_mlp).*"
VLM_LORA_ONLY_PATH_REGEX: str = r"^(?!.*img).*lora.*"
VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX: str = (
    r"^(?!.*img).*(lora|_1|action_in_proj|action_out_proj|time_mlp).*"
)
SIGLIP_AND_VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX: str = (
    r".*(img|lora|_1|action_in_proj|action_out_proj|time_mlp).*"
)

VALID_FREEZE_MODES: tuple[str, ...] = (
    "action_expert_only",
    "vlm_lora_only",
    "vlm_lora_and_action_expert",
    "siglip_and_vlm_lora_and_action_expert",
)

VALID_DATA_MODES: tuple[str, ...] = (
    "clean_trunk",   # Standard CoEvoDAgger SFT (selective supervision + active-DoF masking + 1:1 co-train)
    "cotrain_only",  # Internal mode for held-out anchor loss evaluation (100% co-train / anchor batches)
)

# Canonical 3-Tier Seed Isolation Ranges (split="pretrain") & OOD Target Protocol Range (split="target")
TRAIN_DEV_SEED_RANGE: tuple[int, int] = (0, 29)
DEV_VAL_SEED_RANGE: tuple[int, int] = (30, 79)
INDEP_RECOVERY_SEED_RANGE: tuple[int, int] = (80, 99)
HIDDEN_FINAL_SEED_RANGE: tuple[int, int] = (200, 249)
HIDDEN_FINAL_TARGET_SEED_RANGE: tuple[int, int] = (0, 49)


def assert_seed_in_split(
    seed: int,
    split_role: str,
    *,
    env_split: str = "pretrain",
    allow_extended_target_seeds: bool = False,
) -> None:
    """Check seed membership for `train_dev`, `dev_val`, and `hidden_final`."""
    role = str(split_role).strip().lower()
    sp = str(env_split).strip().lower()
    s_val = int(seed)

    if role == "train_dev":
        lo, hi = TRAIN_DEV_SEED_RANGE
        in_expanded_dev = (100 <= s_val <= 199) or (s_val >= 250)
        if sp != "pretrain" or not ((lo <= s_val <= hi) or in_expanded_dev):
            raise ValueError(
                f"Seed firewall violation: train_dev requires split='pretrain' and seed in [{lo}, {hi}], "
                f"[100, 199], or >= 250, got split={env_split!r}, seed={s_val}"
            )
    elif role == "dev_val":
        lo, hi = DEV_VAL_SEED_RANGE
        if sp != "pretrain" or not (lo <= s_val <= hi):
            raise ValueError(
                f"Seed firewall violation: dev_val checkpoint selection requires split='pretrain' and "
                f"seed in [{lo}, {hi}], got split={env_split!r}, seed={s_val}"
            )
    elif role == "hidden_final":
        if sp == "target":
            t_lo, t_hi = HIDDEN_FINAL_TARGET_SEED_RANGE
            if s_val < 0:
                raise ValueError(f"Invalid negative seed {s_val} for split='target'")
            if (not allow_extended_target_seeds) and not (t_lo <= s_val <= t_hi):
                raise ValueError(
                    f"Seed firewall violation: hidden_final OOD protocol restricts split='target' to "
                    f"[{t_lo}, {t_hi}], got seed={s_val} (pass allow_extended_target_seeds=True to override)"
                )
            return
        lo, hi = HIDDEN_FINAL_SEED_RANGE
        if sp != "pretrain" or not (lo <= s_val <= hi):
            raise ValueError(
                f"Seed firewall violation: hidden_final requires (split='target', seed in "
                f"{list(HIDDEN_FINAL_TARGET_SEED_RANGE)}) or (split='pretrain', seed in [{lo}, {hi}]), "
                f"got split={env_split!r}, seed={s_val}"
            )
    else:
        raise ValueError(f"Unknown split_role {split_role!r}; expected 'train_dev', 'dev_val', or 'hidden_final'")


@dataclass(frozen=True)
class SFTConfig:
    """Immutable specification for an outer-loop CoEvoDAgger SFT training run."""

    round_id: str = "r1"
    data_mode: str = "clean_trunk"

    # Data Mixing & Scaling Subset
    cotrain_count: int = 0
    cotrain_ratio: float = 0.5
    batch_size: int = 32
    subset_limit: int | None = None
    match_cotrain_to_rescue_tasks: bool = False
    rescue_tasks_include: tuple[str, ...] = ()
    rescue_tasks_exclude: tuple[str, ...] = ()

    # Fork Windowing & Default Boundary Sampling Weights (overridden by selective_supervision.py hook)
    lead_in_steps: int = 16
    unrewound_drift_cut_steps: int = 24
    breakout_pre_steps: int = 8
    breakout_post_steps: int = 32
    handback_pre_steps: int = 8
    handback_post_steps: int = 16
    boundary_weight: float = 2.0
    use_surprise_weighting: bool = False

    # Stationary Compaction & Non-Boundary Discontinuity Horizon Gating
    compact_stationary: bool = False
    stationary_max_run: int = 5
    stationary_keep: int = 2
    preserve_tail_steps: int = 30
    jump_sigma_threshold: float = 3.5
    jump_raw_arm_threshold: float = 1.5
    truncate_at_controller_switches: bool = False

    # Active-DoF Masking & Optional Teacher Action Clamping
    mask_teacher_base_dims: bool = True
    teacher_max_abs_z: float | None = None

    # Action Chunk Geometry
    action_horizon: int = ACTION_HORIZON
    action_dim: int = ACTION_DIM

    # Optimization & Regularization (Aligned with CoEvoDAgger Paper Final Recipe)
    freeze_mode: str = "vlm_lora_and_action_expert"
    vlm_lora_rank: int = 16
    vision_lr_scale: float = 0.2
    action_expert_lr_scale: float = 1.0
    grad_accum_steps: int = 16
    use_cross_task_pcgrad: bool = False
    steps: int = 2400
    warmup_steps: int | None = None
    lr_schedule_horizon: int | None = None
    save_steps: tuple[int, ...] = (1600, 2000, 2400)
    lr: float = 2.0e-5
    grad_clip_norm: float = 1.0
    adamw_weight_decay: float = 1.0e-10
    l2sp_weight_decay: float = 1.0e-4
    ema_decay: float = 0.99
    ema_warmup: bool = True
    seed: int = 42

    # Guardrails for 0-Token Held-Out Anchor Drift & Dev-Val Selection
    max_cotrain_loss_drift: float = 0.025
    max_t0_drop_pp: float = 0.05

    # Optional Level-2 Research Plugin Hooks (default None -> zero behavioral change)
    sample_weight_hook_path: str | None = None
    action_mask_hook_path: str | None = None
    loss_modifier_hook_path: str | None = None

    def __post_init__(self) -> None:
        if self.data_mode not in VALID_DATA_MODES:
            raise ValueError(
                f"Invalid data_mode {self.data_mode!r}; expected one of {VALID_DATA_MODES}"
            )
        if self.freeze_mode not in VALID_FREEZE_MODES:
            raise ValueError(
                f"Invalid freeze_mode {self.freeze_mode!r}; expected one of {VALID_FREEZE_MODES}"
            )
        if int(self.vlm_lora_rank) < 1:
            raise ValueError(f"vlm_lora_rank must be >= 1, got {self.vlm_lora_rank}")
        if not (0.0 < float(self.vision_lr_scale) <= 1.0):
            raise ValueError(f"vision_lr_scale must be in (0.0, 1.0], got {self.vision_lr_scale}")
        if not (0.0 < float(self.action_expert_lr_scale) <= 1.0):
            raise ValueError(
                f"action_expert_lr_scale must be in (0.0, 1.0], got {self.action_expert_lr_scale}"
            )
        if self.grad_accum_steps < 1 or self.batch_size % self.grad_accum_steps != 0:
            raise ValueError(
                f"grad_accum_steps ({self.grad_accum_steps}) must be >= 1 and divide batch_size ({self.batch_size})"
            )
        if (self.batch_size // self.grad_accum_steps) < 2:
            raise ValueError(
                f"microbatch size batch_size // grad_accum_steps must be >= 2, got {self.batch_size // self.grad_accum_steps}"
            )
        if self.data_mode == "cotrain_only":
            if not (0.0 <= self.cotrain_ratio <= 1.0):
                raise ValueError(f"cotrain_ratio must be in [0.0, 1.0], got {self.cotrain_ratio}")
        elif not (0.0 <= self.cotrain_ratio < 1.0):
            raise ValueError(f"cotrain_ratio must be in [0.0, 1.0), got {self.cotrain_ratio}")
        if self.batch_size < 2:
            raise ValueError(f"batch_size must be >= 2, got {self.batch_size}")
        if self.subset_limit is not None and self.subset_limit < 1:
            raise ValueError(f"subset_limit must be >= 1 or None, got {self.subset_limit}")
        if self.lead_in_steps < 0:
            raise ValueError(f"lead_in_steps must be >= 0, got {self.lead_in_steps}")
        if self.boundary_weight < 1.0:
            raise ValueError(f"boundary_weight must be >= 1.0, got {self.boundary_weight}")
        if self.stationary_keep < 1 or self.stationary_max_run < self.stationary_keep:
            raise ValueError(
                f"Require 1 <= stationary_keep <= stationary_max_run, got "
                f"keep={self.stationary_keep}, max_run={self.stationary_max_run}"
            )
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0.0, 1.0), got {self.ema_decay}")
        if self.teacher_max_abs_z is not None and float(self.teacher_max_abs_z) <= 0.0:
            raise ValueError(f"teacher_max_abs_z must be > 0 or None, got {self.teacher_max_abs_z}")

    @property
    def effective_cotrain_ratio(self) -> float:
        if self.data_mode == "cotrain_only":
            return 1.0
        return float(self.cotrain_ratio)

    @property
    def effective_compact_stationary(self) -> bool:
        return bool(self.compact_stationary)

    @property
    def effective_mask_teacher_base(self) -> bool:
        return bool(self.mask_teacher_base_dims)

    @property
    def effective_teacher_max_abs_z(self) -> float | None:
        if self.teacher_max_abs_z is None:
            return None
        return float(self.teacher_max_abs_z)

    @property
    def trainable_path_regex(self) -> str:
        if self.freeze_mode == "action_expert_only":
            return ACTION_EXPERT_PATH_REGEX
        if self.freeze_mode == "vlm_lora_only":
            return VLM_LORA_ONLY_PATH_REGEX
        if self.freeze_mode == "vlm_lora_and_action_expert":
            return VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX
        if self.freeze_mode == "siglip_and_vlm_lora_and_action_expert":
            return SIGLIP_AND_VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX
        raise ValueError(f"Unsupported freeze_mode {self.freeze_mode!r}")

    @property
    def uses_vlm_lora(self) -> bool:
        return self.freeze_mode in (
            "vlm_lora_only",
            "vlm_lora_and_action_expert",
            "siglip_and_vlm_lora_and_action_expert",
        )

    @property
    def effective_lr_horizon(self) -> int:
        return int(self.lr_schedule_horizon or self.steps)

    def batch_split_counts(self, *, batch_size: int | None = None) -> tuple[int, int]:
        """Return `(rescue_count, cotrain_count)` summing to `batch_size` (or `self.batch_size`)."""
        bsz = int(self.batch_size if batch_size is None else batch_size)
        if self.data_mode == "cotrain_only":
            return 0, bsz
        cot_n = int(round(bsz * self.effective_cotrain_ratio))
        cot_n = max(0, min(bsz - 1, cot_n))
        rec_n = bsz - cot_n
        return rec_n, cot_n

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["save_steps"] = list(self.save_steps)
        payload["rescue_tasks_include"] = list(self.rescue_tasks_include)
        payload["rescue_tasks_exclude"] = list(self.rescue_tasks_exclude)
        return payload

    def config_sha256(self, *, dataset_sha256: str = "") -> str:
        payload = self.to_dict()
        payload["dataset_sha256"] = str(dataset_sha256)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
