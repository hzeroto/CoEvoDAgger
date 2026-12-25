"""CoEvoDAgger — Trajectory Sanitizer & Selective-Supervision Tensor Builder (Pure NumPy).

Responsible for:
  - Reconstructing exact per-step controller provenance (`ROOT`, `TEACHER`, `VLA`, `COTRAIN`)
    across multi-segment `RewindTree` trajectories (including multi-cycle Return -> VLA -> re-Call);
  - Optional stationary pause compaction (`>5` identical zero-motion frames keep `2`);
  - Per-step Active-DoF masking (fixed-base teacher steps mask inactive mobile-base channels
    `[7, 8, 9, 11]` while keeping active arm + gripper dimensions supervised);
  - Non-boundary discontinuity horizon gating (exempting smooth call/handback handover boundaries
    ±1 step while truncating lookahead across abrupt non-boundary continuous 6D arm reversals);
  - Fork-focused sample weighting (and pluggable selective-supervision hooks).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import (
    CONTINUOUS_ARM_DIMS,
    DISCRETE_ACTION_DIMS,
    RAW_ACTION_DIM,
    RAW_STATE_DIM,
    TEACHER_MASKED_BASE_DIMS,
    SFTConfig,
)

COMMIT_MEMORY_OPS: frozenset[str] = frozenset(
    {"COMMIT_END", "COMMIT_SUBSTEP", "COMMIT_VLA_SEGMENT"}
)


@dataclass(frozen=True)
class SegmentProvenance:
    """Per-step segment provenance and transition indices in original episode coordinates."""

    step_segments: np.ndarray       # shape (T,), dtype '<U8' ('ROOT'|'TEACHER'|'VLA'|'COTRAIN')
    s0_step: int                    # first takeover index into TEACHER (or student_prefix_steps)
    call_steps: tuple[int, ...]     # all transitions into TEACHER (ROOT->TEACHER or VLA->TEACHER)
    handback_steps: tuple[int, ...] # all transitions from TEACHER into VLA (TEACHER->VLA)


@dataclass(frozen=True)
class SanitizedEpisodeTensors:
    """Compacted and `S x H x D`-masked training arrays for one episode."""

    kept_indices: np.ndarray    # shape (T_c,), int64 indices into original [0..T)
    step_segments: np.ndarray   # shape (T_c,), '<U8'
    action_chunks: np.ndarray   # shape (T_c, H, D), float32 normalized & padded
    loss_masks: np.ndarray      # shape (T_c, H, D), float32 in {0.0, 1.0}
    sample_weights: np.ndarray  # shape (T_c,), float32 >= 0.0
    s0_orig_step: int
    call_orig_steps: tuple[int, ...]
    handback_orig_steps: tuple[int, ...]
    truncated_chunk_count: int


def canonicalize_native_action_12d(
    act: np.ndarray | Sequence[float],
    *,
    to_policy_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Validate finite 12D native action, clip continuous [-1, 1], discretize gripper & base-mode."""
    arr = np.asarray(act, dtype=np.float32).copy()
    if arr.shape != (RAW_ACTION_DIM,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite ({RAW_ACTION_DIM},) action, got shape={arr.shape}")
    arr = np.clip(arr, -1.0, 1.0)
    arr[6] = -1.0 if float(arr[6]) <= 0.0 else 1.0
    arr[11] = -1.0 if float(arr[11]) <= 0.0 else 1.0
    if to_policy_fn is not None:
        out = np.asarray(to_policy_fn(arr), dtype=np.float32)
        if out.shape != (RAW_ACTION_DIM,) or not np.all(np.isfinite(out)):
            raise ValueError(f"to_policy_fn returned invalid action shape={out.shape}")
        return out
    return arr


def reconstruct_step_segments(
    summary_dict: dict[str, Any] | None,
    total_steps: int,
    *,
    is_cotrain: bool = False,
) -> SegmentProvenance:
    """Reconstruct exact per-step `ROOT | TEACHER | VLA | COTRAIN` provenance across `0..total_steps-1`."""
    n = int(total_steps)
    if n < 0:
        raise ValueError(f"total_steps must be >= 0, got {n}")
    if n == 0:
        return SegmentProvenance(
            step_segments=np.zeros((0,), dtype="<U8"),
            s0_step=0,
            call_steps=(),
            handback_steps=(),
        )

    if is_cotrain:
        segs = np.full((n,), "COTRAIN", dtype="<U8")
        return SegmentProvenance(
            step_segments=segs,
            s0_step=0,
            call_steps=(),
            handback_steps=(),
        )

    if not summary_dict:
        segs = np.full((n,), "TEACHER", dtype="<U8")
        return SegmentProvenance(
            step_segments=segs,
            s0_step=0,
            call_steps=(0,),
            handback_steps=(),
        )

    prefix_steps = int(summary_dict.get("student_prefix_steps", summary_dict.get("s0_step", 0)))
    if prefix_steps < 0 or prefix_steps > n:
        raise ValueError(f"Invalid student_prefix_steps={prefix_steps} for total_steps={n}")

    segs_list: list[str] = []
    anchor_chain = [str(x) for x in (summary_dict.get("anchor_chain") or [])]
    mem_ops = list(summary_dict.get("memory_ops_log") or [])

    reconstructed_from_ops = False
    if len(anchor_chain) >= 1 and mem_ops:
        commit_by_anchor: dict[str, tuple[str, int]] = {}
        for rec in mem_ops:
            if not isinstance(rec, dict) or rec.get("auto_cleanup"):
                continue
            op_name = str(rec.get("op", "")).strip().upper()
            aid = str(rec.get("active_anchor_id", "")).strip()
            if op_name in COMMIT_MEMORY_OPS and aid and "kept_steps" in rec:
                kind = str(rec.get("segment_kind", "VLA" if op_name == "COMMIT_VLA_SEGMENT" else "TEACHER")).upper()
                if kind not in {"TEACHER", "VLA"}:
                    raise ValueError(f"Unexpected segment_kind {kind!r} in memory_ops_log for {aid}")
                commit_by_anchor[aid] = (kind, int(rec["kept_steps"]))

        child_anchors = anchor_chain[1:]
        if all(aid in commit_by_anchor for aid in child_anchors):
            cand_steps = prefix_steps + sum(commit_by_anchor[aid][1] for aid in child_anchors)
            if cand_steps == n:
                segs_list.extend(["ROOT"] * prefix_steps)
                for aid in child_anchors:
                    kind, k_steps = commit_by_anchor[aid]
                    if k_steps < 0:
                        raise ValueError(f"Negative kept_steps={k_steps} for anchor {aid}")
                    segs_list.extend([kind] * k_steps)
                reconstructed_from_ops = True

    if not reconstructed_from_ops:
        teacher_steps = int(summary_dict.get("teacher_trunk_steps", 0))
        vla_steps = int(summary_dict.get("vla_handback_steps", 0))
        if teacher_steps < 0 or vla_steps < 0:
            raise ValueError(
                f"Negative segment counts: prefix={prefix_steps}, teacher={teacher_steps}, vla={vla_steps}"
            )
        if prefix_steps + teacher_steps + vla_steps != n:
            raise ValueError(
                f"Segment step sum mismatch: prefix({prefix_steps}) + teacher({teacher_steps}) + "
                f"vla({vla_steps}) != total_steps({n})"
            )
        segs_list = (["ROOT"] * prefix_steps) + (["TEACHER"] * teacher_steps) + (["VLA"] * vla_steps)

    segs = np.asarray(segs_list, dtype="<U8")
    call_steps: list[int] = []
    handback_steps: list[int] = []
    for t in range(n):
        cur = str(segs[t])
        prev = str(segs[t - 1]) if t > 0 else ""
        if cur == "TEACHER" and (t == 0 or prev in {"ROOT", "VLA"}):
            call_steps.append(t)
        elif cur == "VLA" and prev == "TEACHER":
            handback_steps.append(t)

    s0_val = int(summary_dict.get("s0_step", call_steps[0] if call_steps else prefix_steps))
    s0_val = max(0, min(n, s0_val))
    return SegmentProvenance(
        step_segments=segs,
        s0_step=s0_val,
        call_steps=tuple(call_steps),
        handback_steps=tuple(handback_steps),
    )


def compact_stationary_frames(
    raw_actions: np.ndarray,
    norm_state: np.ndarray,
    state_mean16: np.ndarray,
    state_std16: np.ndarray,
    *,
    max_run: int = 5,
    keep: int = 2,
    preserve_tail_steps: int = 30,
    protected_steps: Sequence[int] = (),
) -> np.ndarray:
    """Compact consecutive zero-motion, zero-command runs `> max_run` down to `keep` frames.

    Preserves physical state continuity (`s_{t+keep} == s_end`), never drops the final
    `preserve_tail_steps` completion hold, and never drops Call/Return transition boundaries.
    """
    acts = np.asarray(raw_actions, dtype=np.float32)
    st_norm = np.asarray(norm_state, dtype=np.float32)
    t_len = int(acts.shape[0])
    if t_len == 0:
        return np.zeros((0,), dtype=np.bool_)
    if st_norm.shape[0] != t_len or st_norm.shape[1] < RAW_STATE_DIM:
        raise ValueError(
            f"norm_state shape {st_norm.shape} incompatible with raw_actions length {t_len}"
        )

    mean16 = np.asarray(state_mean16, dtype=np.float32)[:RAW_STATE_DIM]
    std16 = np.asarray(state_std16, dtype=np.float32)[:RAW_STATE_DIM]
    raw_s = st_norm[:, :RAW_STATE_DIM] * (std16[None, :] + 1.0e-6) + mean16[None, :]

    eef_pos = raw_s[:, 0:3]
    grip_qpos = raw_s[:, 14:16]

    pos_delta = np.zeros((t_len,), dtype=np.float32)
    grip_delta = np.zeros((t_len,), dtype=np.float32)
    state_delta = np.zeros((t_len,), dtype=np.float32)
    if t_len >= 2:
        pos_delta[1:] = np.linalg.norm(eef_pos[1:] - eef_pos[:-1], axis=1)
        grip_delta[1:] = np.max(np.abs(grip_qpos[1:] - grip_qpos[:-1]), axis=1)
        state_delta[1:] = np.max(np.abs(raw_s[1:] - raw_s[:-1]), axis=1)

    act_mag = np.linalg.norm(acts[:, :6], axis=1) + np.linalg.norm(acts[:, 7:10], axis=1)
    is_stationary = (
        (pos_delta < 1.0e-6)
        & (grip_delta < 1.0e-6)
        & (state_delta < 1.0e-6)
        & (act_mag < 1.0e-6)
    )
    # Frame 0 has no predecessor delta; never treat frame 0 itself as redundant
    is_stationary[0] = False

    if preserve_tail_steps > 0:
        tail_start = max(0, t_len - int(preserve_tail_steps))
        is_stationary[tail_start:] = False

    for p_idx in protected_steps:
        idx = int(p_idx)
        if 0 <= idx < t_len:
            is_stationary[idx] = False

    keep_mask = np.ones((t_len,), dtype=np.bool_)
    t = 0
    while t < t_len:
        if is_stationary[t]:
            e = t + 1
            while e < t_len and is_stationary[e]:
                e += 1
            if (e - t) > int(max_run):
                keep_mask[t + int(keep) : e] = False
            t = e
        else:
            t += 1
    return keep_mask


def build_step_col_mask(
    step_segments: np.ndarray | Sequence[str],
    *,
    action_dim: int = 32,
    mask_teacher_base: bool = True,
    raw_policy_actions: np.ndarray | None = None,
) -> np.ndarray:
    """Build `(T, action_dim)` per-step `D`-axis Active-DoF mask aligned with official OpenPI.

    - `ROOT`, `VLA`, `COTRAIN` supervise all `action_dim` (`0..31`) channels (including zero-padded
      `[10, 12..31]`), matching official `robocasa-openpi` `pi0.py:compute_loss` so padded channels
      stay anchored to `0.0` across all 10 Euler `action_in_proj(x_t)` denoising steps.
    - `TEACHER` rescue steps mask the 4 mobile-base channels `TEACHER_MASKED_BASE_DIMS` (`[7, 8, 9, 11]`)
      when `mask_teacher_base=True` ONLY on steps where the mobile base was actually inactive
      (`act[11] <= 0` and `||act[7:10]|| < 1e-4`), preserving mobile-base supervision whenever Teacher
      actively drove `step_base()` while still preventing stationary fixed-base rescues from erasing
      the student's navigation prior.
    """
    segs = np.asarray(step_segments, dtype="<U8")
    t_len = int(segs.shape[0])
    if action_dim < RAW_ACTION_DIM:
        raise ValueError(f"action_dim must be >= {RAW_ACTION_DIM}, got {action_dim}")

    if t_len == 0:
        return np.zeros((0, int(action_dim)), dtype=np.float32)

    col_mask = np.ones((t_len, int(action_dim)), dtype=np.float32)
    if mask_teacher_base:
        is_teacher = segs == "TEACHER"
        if np.any(is_teacher):
            if raw_policy_actions is not None:
                acts = np.asarray(raw_policy_actions, dtype=np.float32)
                if acts.ndim == 2 and acts.shape[0] == t_len and acts.shape[1] >= RAW_ACTION_DIM:
                    base_active = (acts[:, 11] > 0.0) | (np.linalg.norm(acts[:, 7:10], axis=1) >= 1.0e-4)
                    mask_rows = is_teacher & (~base_active)
                else:
                    mask_rows = is_teacher
            else:
                mask_rows = is_teacher
            if np.any(mask_rows):
                col_mask[np.ix_(mask_rows, TEACHER_MASKED_BASE_DIMS)] = 0.0
    return col_mask


def compute_boundary_sample_weights(
    orig_steps: np.ndarray,
    *,
    is_cotrain: bool,
    cfg: SFTConfig,
    s0_step: int,
    call_steps: Sequence[int],
    handback_steps: Sequence[int],
    surprise_scores_orig: np.ndarray | None = None,
    summary_dict: dict[str, Any] | None = None,
    step_segments_c: np.ndarray | None = None,
    sample_weight_hook: Any | None = None,
    task: str = "",
    seed: int = -1,
    episode_uid: str = "",
) -> np.ndarray:
    """Compute `S`-axis sampling weights over compacted frame indices `orig_steps`.

    - Co-training uses uniform weights. Recovery weighting before the optional hook follows these rules.
        * `[0 .. S_0 - lead_in_steps)` -> `0.0` (suboptimal failing student prefix excluded);
        * Call breakout windows `[t_call - breakout_pre, t_call + breakout_post]` -> `cfg.boundary_weight` (default `2.0x`);
        * Return handback seams `[t_hb - handback_pre, t_hb + handback_post]` -> `cfg.boundary_weight` (default `2.0x`);
        * Remaining kept steps -> `1.0x`;
        * Optional bounded `G0` surprise multiplier `clip(surprise, 0.5, 2.0)`.
    """
    steps = np.asarray(orig_steps, dtype=np.int64)
    n_c = int(steps.shape[0])
    if n_c == 0:
        return np.zeros((0,), dtype=np.float32)

    if is_cotrain:
        weights = np.ones((n_c,), dtype=np.float32)
    else:
        weights = np.ones((n_c,), dtype=np.float32)
        win_start = max(0, int(s0_step) - int(cfg.lead_in_steps))
        weights = np.where(steps >= win_start, weights, 0.0).astype(np.float32)

        active_mask = steps >= win_start
        in_boundary = np.zeros((n_c,), dtype=np.bool_)
        effective_calls = tuple(call_steps) if len(call_steps) > 0 else (int(s0_step),)
        for t_call in effective_calls:
            lo = int(t_call) - int(cfg.breakout_pre_steps)
            hi = int(t_call) + int(cfg.breakout_post_steps)
            in_boundary |= (steps >= lo) & (steps <= hi)

        for t_hb in handback_steps:
            lo = int(t_hb) - int(cfg.handback_pre_steps)
            hi = int(t_hb) + int(cfg.handback_post_steps)
            in_boundary |= (steps >= lo) & (steps <= hi)

        weights[active_mask & in_boundary] = float(cfg.boundary_weight)

        if cfg.use_surprise_weighting and surprise_scores_orig is not None:
            s_arr = np.asarray(surprise_scores_orig, dtype=np.float32)
            max_req_idx = int(np.max(steps))
            if s_arr.ndim != 1 or s_arr.shape[0] <= max_req_idx or not np.all(np.isfinite(s_arr)):
                raise ValueError(
                    f"Invalid surprise_scores_orig shape={s_arr.shape} (need finite 1D length > {max_req_idx})"
                )
            if np.any(s_arr < 0.0):
                raise ValueError("surprise_scores_orig must be non-negative (>= 0.0)")
            active_indices = steps[active_mask]
            if active_indices.size > 0:
                active_mean = float(np.mean(s_arr[active_indices]))
                if active_mean > 1.0e-6:
                    rel_surprise = s_arr[steps] / active_mean
                    mult = np.clip(rel_surprise, 0.5, 2.0)
                    weights = np.where(active_mask, weights * mult, 0.0)

    weights = weights.astype(np.float32)
    if sample_weight_hook is not None:
        from .plugin_hooks import apply_sample_weight_hook

        weights = apply_sample_weight_hook(
            sample_weight_hook,
            steps,
            weights,
            {
                "task": str(task).strip().lower(),
                "seed": int(seed),
                "episode_uid": str(episode_uid),
                "is_cotrain": bool(is_cotrain),
                "s0_step": int(s0_step),
                "call_steps": tuple(int(x) for x in call_steps),
                "handback_steps": tuple(int(x) for x in handback_steps),
                "step_segments": step_segments_c,
                "data_mode": str(cfg.data_mode),
            },
        )
    return weights.astype(np.float32)


def build_shd_episode_tensors(
    *,
    raw_policy_actions: np.ndarray,
    norm_state: np.ndarray,
    act_mean12: np.ndarray,
    act_std12: np.ndarray,
    state_mean16: np.ndarray,
    state_std16: np.ndarray,
    cfg: SFTConfig,
    is_cotrain: bool = False,
    summary_dict: dict[str, Any] | None = None,
    step_segments_override: np.ndarray | None = None,
    s0_step_override: int | None = None,
    call_steps_override: Sequence[int] | None = None,
    handback_steps_override: Sequence[int] | None = None,
    surprise_scores: np.ndarray | None = None,
    sample_weight_hook: Any | None = None,
    action_mask_hook: Any | None = None,
    task: str = "",
    seed: int = -1,
    episode_uid: str = "",
) -> SanitizedEpisodeTensors:
    """Construct compacted, normalized, `S x H x D`-masked episode tensors ready for Flow-Matching SFT."""
    raw_acts = np.asarray(raw_policy_actions, dtype=np.float32)
    t_orig = int(raw_acts.shape[0])
    if t_orig < 1 or raw_acts.ndim != 2 or raw_acts.shape[1] != RAW_ACTION_DIM:
        raise ValueError(f"Expected non-empty (T, {RAW_ACTION_DIM}) raw_policy_actions, got {raw_acts.shape}")

    if step_segments_override is not None:
        segs_orig = np.asarray(step_segments_override, dtype="<U8")
        if segs_orig.shape != (t_orig,):
            raise ValueError(f"step_segments_override shape {segs_orig.shape} != ({t_orig},)")
        if call_steps_override is not None and handback_steps_override is not None and s0_step_override is not None:
            s0_orig = int(s0_step_override)
            call_orig = tuple(int(x) for x in call_steps_override)
            hb_orig = tuple(int(x) for x in handback_steps_override)
        else:
            calls_tmp: list[int] = []
            hbs_tmp: list[int] = []
            for idx in range(t_orig):
                cur = str(segs_orig[idx])
                prv = str(segs_orig[idx - 1]) if idx > 0 else ""
                if cur == "TEACHER" and (idx == 0 or prv in {"ROOT", "VLA"}):
                    calls_tmp.append(idx)
                elif cur == "VLA" and prv == "TEACHER":
                    hbs_tmp.append(idx)
            call_orig = tuple(calls_tmp) if call_steps_override is None else tuple(int(x) for x in call_steps_override)
            hb_orig = tuple(hbs_tmp) if handback_steps_override is None else tuple(int(x) for x in handback_steps_override)
            s0_orig = int(s0_step_override) if s0_step_override is not None else (call_orig[0] if call_orig else 0)
    else:
        prov = reconstruct_step_segments(summary_dict, t_orig, is_cotrain=is_cotrain)
        segs_orig = prov.step_segments
        s0_orig = prov.s0_step
        call_orig = prov.call_steps
        hb_orig = prov.handback_steps

    protected_boundaries = set(call_orig) | set(hb_orig) | {s0_orig}
    if not is_cotrain and cfg.effective_compact_stationary:
        keep_mask = compact_stationary_frames(
            raw_acts,
            norm_state,
            state_mean16,
            state_std16,
            max_run=cfg.stationary_max_run,
            keep=cfg.stationary_keep,
            preserve_tail_steps=cfg.preserve_tail_steps,
            protected_steps=tuple(sorted(protected_boundaries)),
        )
    else:
        keep_mask = np.ones((t_orig,), dtype=np.bool_)

    kept_indices = np.flatnonzero(keep_mask).astype(np.int64)
    if kept_indices.size == 0:
        kept_indices = np.array([0], dtype=np.int64)

    t_c = int(kept_indices.shape[0])
    seg_c = segs_orig[kept_indices]

    # Normalize & slice chunks on the ORIGINAL continuous 20Hz timeline [0 .. t_orig)
    # so frame compaction only restricts starting-frame sampling without warping chunk phase.
    mean12 = np.asarray(act_mean12, dtype=np.float32)[:RAW_ACTION_DIM]
    std12 = np.asarray(act_std12, dtype=np.float32)[:RAW_ACTION_DIM]
    safe_std12 = np.where(std12 > 1.0e-5, std12 + 1.0e-6, 1.0).astype(np.float32)
    norm_act12_orig = np.where(
        std12[None, :] > 1.0e-5,
        (raw_acts - mean12[None, :]) / safe_std12[None, :],
        0.0,
    ).astype(np.float32)

    # Identify abrupt continuous 6D arm reversals on the continuous timeline BEFORE
    # applying any teacher z-clamping so jump gating sees raw reversal magnitudes.
    # Default (`truncate_at_controller_switches=False`, matching paper experiments): protect
    # handover neighborhoods so action chunks learn smooth cross-handover transitions while
    # truncating non-boundary reversals. When `truncate_at_controller_switches=True`, also
    # truncate action chunks strictly at every controller switch transition.
    is_jump_orig = np.zeros((t_orig,), dtype=np.bool_)
    if (not is_cotrain) and t_orig >= 2:
        protected_neighborhood: set[int] = set()
        if not bool(cfg.truncate_at_controller_switches):
            for b_step in protected_boundaries:
                protected_neighborhood.update((b_step - 1, b_step, b_step + 1))

        raw_arm_diff = np.max(np.abs(np.diff(raw_acts[:, CONTINUOUS_ARM_DIMS], axis=0)), axis=1)
        norm_arm_diff = np.max(np.abs(np.diff(norm_act12_orig[:, CONTINUOUS_ARM_DIMS], axis=0)), axis=1)
        cand_jumps = (raw_arm_diff > float(cfg.jump_raw_arm_threshold)) & (
            norm_arm_diff > float(cfg.jump_sigma_threshold)
        )
        for t_prev in np.flatnonzero(cand_jumps):
            t_cur = int(t_prev) + 1
            if t_cur not in protected_neighborhood:
                is_jump_orig[t_cur] = True

        if bool(cfg.truncate_at_controller_switches):
            for t_cur in range(1, t_orig):
                if segs_orig[t_cur] != segs_orig[t_cur - 1]:
                    is_jump_orig[t_cur] = True

    z_cap = cfg.effective_teacher_max_abs_z
    if (not is_cotrain) and z_cap is not None:
        is_teacher_orig = segs_orig == "TEACHER"
        if np.any(is_teacher_orig):
            teacher_arm_idx = np.ix_(is_teacher_orig, CONTINUOUS_ARM_DIMS)
            norm_act12_orig[teacher_arm_idx] = np.clip(
                norm_act12_orig[teacher_arm_idx], -float(z_cap), float(z_cap)
            )

    d_dim = int(cfg.action_dim)
    h_len = int(cfg.action_horizon)
    norm_act_padded_orig = np.zeros((t_orig, d_dim), dtype=np.float32)
    norm_act_padded_orig[:, :RAW_ACTION_DIM] = norm_act12_orig

    # Official RoboCasa GrootDataset end-of-episode padding:
    # relative delta channels pad with raw 0.0 (stop motion after completion),
    # while absolute discrete channels [6, 11] repeat final step raw_acts[t_orig - 1].
    raw_term12 = np.zeros((RAW_ACTION_DIM,), dtype=np.float32)
    for d_disc in DISCRETE_ACTION_DIMS:
        raw_term12[d_disc] = raw_acts[t_orig - 1, d_disc]
    norm_term12 = np.where(
        std12 > 1.0e-5,
        (raw_term12 - mean12) / safe_std12,
        0.0,
    ).astype(np.float32)
    terminal_pad_norm = np.zeros((d_dim,), dtype=np.float32)
    terminal_pad_norm[:RAW_ACTION_DIM] = norm_term12

    step_col_mask_orig = build_step_col_mask(
        segs_orig,
        action_dim=d_dim,
        mask_teacher_base=(not is_cotrain) and cfg.effective_mask_teacher_base,
        raw_policy_actions=raw_acts,
    )

    action_chunks = np.zeros((t_c, h_len, d_dim), dtype=np.float32)
    loss_masks = np.zeros((t_c, h_len, d_dim), dtype=np.float32)
    truncated_chunks = 0
    h_offsets = np.arange(h_len, dtype=np.int64)

    for c in range(t_c):
        orig_t = int(kept_indices[c])
        valid_len = min(h_len, t_orig - orig_t)
        action_chunks[c, :valid_len] = norm_act_padded_orig[orig_t : orig_t + valid_len]
        if valid_len < h_len:
            action_chunks[c, valid_len:] = terminal_pad_norm

        full_row_gate = np.ones((h_len,), dtype=np.float32)
        if valid_len >= 2:
            rel_jumps = np.flatnonzero(is_jump_orig[orig_t + 1 : orig_t + valid_len])
            if rel_jumps.size > 0:
                h_cut = int(rel_jumps[0]) + 1
                full_row_gate[h_cut:] = 0.0
                truncated_chunks += 1

        clamped_idx = np.minimum(orig_t + h_offsets, t_orig - 1)
        loss_masks[c] = full_row_gate[:, None] * step_col_mask_orig[clamped_idx, :]

    if action_mask_hook is not None:
        from .plugin_hooks import apply_action_mask_hook

        loss_masks = apply_action_mask_hook(
            action_mask_hook,
            action_chunks,
            loss_masks,
            {
                "task": str(task).strip().lower(),
                "seed": int(seed),
                "episode_uid": str(episode_uid),
                "is_cotrain": bool(is_cotrain),
                "s0_step": int(s0_orig),
                "call_steps": tuple(int(x) for x in call_orig),
                "handback_steps": tuple(int(x) for x in hb_orig),
                "kept_indices": kept_indices,
                "step_segments": seg_c,
                "data_mode": str(cfg.data_mode),
            },
        )

    sample_weights = compute_boundary_sample_weights(
        kept_indices,
        is_cotrain=is_cotrain,
        cfg=cfg,
        s0_step=s0_orig,
        call_steps=call_orig,
        handback_steps=hb_orig,
        surprise_scores_orig=surprise_scores,
        summary_dict=summary_dict,
        step_segments_c=seg_c,
        sample_weight_hook=sample_weight_hook,
        task=task,
        seed=seed,
        episode_uid=episode_uid,
    )
    # Guarantee zero-loss-mask chunks can never be drawn by the weighted sampler
    valid_mask_sum = np.sum(loss_masks, axis=(1, 2))
    sample_weights = np.where(valid_mask_sum > 0.0, sample_weights, 0.0).astype(np.float32)

    return SanitizedEpisodeTensors(
        kept_indices=kept_indices,
        step_segments=seg_c,
        action_chunks=action_chunks,
        loss_masks=loss_masks,
        sample_weights=sample_weights,
        s0_orig_step=s0_orig,
        call_orig_steps=call_orig,
        handback_orig_steps=hb_orig,
        truncated_chunk_count=truncated_chunks,
    )
