"""Node `c. Rewind Head` — Non-Privileged Trajectory Cleanliness Scorer & Explicit Rewind Gate.

Prevents dirty exploratory segments (dead-air stalls, severe jitter, overshoots past a peak `tau_k`
sub-snapshot, or repeated empty pinches) from polluting the SFT winning trunk.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..core.rewind_tree import MicroSnapshot, anchor_sort_key


@dataclass
class CleanlinessReport:
    """Non-privileged kinematic & progress cleanliness diagnostics for an attempt or trunk."""

    steps: int
    path_length_m: float
    net_disp_m: float
    detour_ratio: float
    total_rot_deg: float
    action_jerk_rms: float
    empty_pinch_steps: int
    idle_stall_steps: int
    start_progress: float
    end_progress: float
    delta_progress: float
    best_substep_ref: str | None
    best_substep_progress: float | None
    cleanliness_score: float
    allow_commit_end: bool
    recommended_op: str
    recommendation_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrajectoryCleanlinessScorer:
    """Scores attempt / trunk cleanliness using only proprioception, executed actions, and visual progress."""

    def __init__(
        self,
        *,
        min_cleanliness_for_bank: float = 0.55,
        substep_overshoot_drop: float = 0.06,
    ) -> None:
        self.min_cleanliness_for_bank = float(min_cleanliness_for_bank)
        self.substep_overshoot_drop = float(substep_overshoot_drop)

    @staticmethod
    def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
        a = np.asarray(q1, dtype=np.float64)
        b = np.asarray(q2, dtype=np.float64)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        dot = min(1.0, abs(float(np.dot(a / na, b / nb))))
        return float(math.degrees(2.0 * math.acos(dot)))

    @staticmethod
    def extract_stage_assertion_verdict(stage_result: Any) -> dict[str, Any] | None:
        """Extract explicit proprioceptive contact assertion (`assert_contact_window`) from stage `result`."""
        if not isinstance(stage_result, dict):
            return None
        cand: dict[str, Any] | None = None
        if "contact_verdict" in stage_result or "assertion_passed" in stage_result:
            cand = stage_result
        else:
            for sub_key in ("assertion", "contact_assertion"):
                sub = stage_result.get(sub_key)
                if isinstance(sub, dict) and ("contact_verdict" in sub or "assertion_passed" in sub):
                    cand = sub
                    break
        if cand is None:
            return None
        passed = cand.get("assertion_passed")
        verdict = str(cand.get("contact_verdict", "")).strip().upper()
        return {
            "assertion_passed": bool(passed) if isinstance(passed, bool) else None,
            "contact_verdict": verdict or ("PASSED" if passed is True else ("FAILED_ASSERTION" if passed is False else "")),
        }

    def score_attempt(
        self,
        *,
        actions: list[np.ndarray] | np.ndarray,
        eef_positions: list[np.ndarray],
        eef_quats: list[np.ndarray],
        opening_trace_m: list[float],
        start_progress: float,
        end_progress: float,
        micro_snapshots: dict[str, MicroSnapshot] | None = None,
        task_succeeded: bool = False,
        stage_result: Any = None,
        progress_available: bool = True,
    ) -> CleanlinessReport:
        acts = np.asarray(actions, dtype=np.float64).reshape(-1, 12) if len(actions) > 0 else np.zeros((0, 12))
        n = int(len(acts))
        if n == 0:
            return CleanlinessReport(
                steps=0,
                path_length_m=0.0,
                net_disp_m=0.0,
                detour_ratio=1.0,
                total_rot_deg=0.0,
                action_jerk_rms=0.0,
                empty_pinch_steps=0,
                idle_stall_steps=0,
                start_progress=round(float(start_progress), 4),
                end_progress=round(float(end_progress), 4),
                delta_progress=0.0,
                best_substep_ref=None,
                best_substep_progress=None,
                cleanliness_score=0.0,
                allow_commit_end=False,
                recommended_op="REWIND_CURRENT",
                recommendation_reason="zero_executed_steps",
            )

        if len(eef_positions) >= 2:
            pts = np.asarray(eef_positions, dtype=np.float64)
            step_dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            path_len = float(np.sum(step_dists))
            net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
        else:
            step_dists = np.zeros((0,), dtype=np.float64)
            path_len = 0.0
            net_disp = 0.0

        detour_ratio = float(path_len / max(net_disp, 0.025)) if path_len >= 0.04 else 1.0

        total_rot_deg = 0.0
        step_rots_deg: list[float] = []
        if len(eef_quats) >= 2:
            for i in range(len(eef_quats) - 1):
                rd = self._quat_angle_deg(eef_quats[i], eef_quats[i + 1])
                step_rots_deg.append(rd)
                total_rot_deg += rd

        if n >= 2:
            diffs = np.diff(acts[:, :6], axis=0)
            jerk_rms = float(np.sqrt(np.mean(diffs ** 2)))
        else:
            jerk_rms = 0.0

        empty_pinch_steps = 0
        for idx in range(min(n, len(opening_trace_m))):
            if float(acts[idx, 6]) >= 0.2 and float(opening_trace_m[idx]) < 0.0015:
                empty_pinch_steps += 1

        idle_stall_steps = 0
        grip_changes = (
            np.abs(np.diff(np.asarray(opening_trace_m, dtype=np.float64)))
            if len(opening_trace_m) >= 2
            else np.zeros((0,))
        )
        for idx in range(len(step_dists)):
            d_m = float(step_dists[idx])
            r_d = step_rots_deg[idx] if idx < len(step_rots_deg) else 0.0
            g_m = float(grip_changes[idx]) if idx < len(grip_changes) else 0.0
            if d_m < 0.0006 and r_d < 0.35 and g_m < 0.0004:
                idle_stall_steps += 1

        delta_p = float(end_progress) - float(start_progress)

        best_ref: str | None = None
        best_ref_p: float | None = None
        if micro_snapshots:
            for ref in sorted(micro_snapshots.keys(), key=anchor_sort_key):
                sp = float(micro_snapshots[ref].progress_score)
                if best_ref_p is None or sp > best_ref_p:
                    best_ref = ref
                    best_ref_p = sp

        # Penalize detour oscillation, action jerk, dead-air stalls, and sustained empty pinches
        detour_pen = max(0.0, min(0.30, 0.08 * max(0.0, detour_ratio - 2.2)))
        jerk_pen = max(0.0, min(0.25, 0.40 * max(0.0, jerk_rms - 0.35)))
        stall_ratio = idle_stall_steps / float(max(1, n))
        stall_pen = max(0.0, min(0.30, 0.45 * max(0.0, stall_ratio - 0.35)))
        empty_pen = 0.15 if empty_pinch_steps >= 10 else 0.0
        score = float(np.clip(1.0 - detour_pen - jerk_pen - stall_pen - empty_pen, 0.0, 1.0))

        grip_net_change = (
            abs(float(opening_trace_m[-1]) - float(opening_trace_m[0]))
            if len(opening_trace_m) >= 2
            else 0.0
        )
        newly_grasped = bool(
            len(opening_trace_m) >= 2
            and float(opening_trace_m[0]) >= 0.040
            and 0.002 <= float(opening_trace_m[-1]) <= 0.076
            and (float(opening_trace_m[0]) - float(opening_trace_m[-1])) >= 0.003
        )
        clean_approach = bool(
            net_disp >= 0.045
            and detour_ratio <= 1.75
            and ((not progress_available) or delta_p >= -0.015)
        )
        clean_release = bool(
            len(opening_trace_m) >= 2
            and (float(opening_trace_m[-1]) - float(opening_trace_m[0])) >= 0.010
            and float(opening_trace_m[-1]) >= 0.030
        )
        is_dead_stall = bool(
            not task_succeeded
            and n >= 15
            and path_len < 0.004
            and total_rot_deg < 3.0
            and grip_net_change < 0.002
            and ((not progress_available) or delta_p <= 0.005)
        )
        grasped_transport = bool(
            len(opening_trace_m) >= 2
            and 0.002 <= float(opening_trace_m[-1]) <= 0.076
            and empty_pinch_steps <= 4
            and net_disp >= 0.030
        )
        meaningful_physical_motion = bool(net_disp >= 0.015 or total_rot_deg >= 8.0)
        # Hard-block ONLY objective physical failures (dead stall, sustained empty pinch, or zero-motion no-op).
        # Never hard-block valid physical grasps/lifts/placements solely on a noisy VLM `delta_p` dip!
        is_physical_no_gain_block = bool(
            not task_succeeded
            and not newly_grasped
            and not grasped_transport
            and not (not progress_available and clean_release)
            and (
                (empty_pinch_steps >= 10 and ((not progress_available) or delta_p < 0.02))
                or (not meaningful_physical_motion and ((not progress_available) or delta_p < 0.015))
            )
        )
        is_vlm_dip_advisory = bool(
            progress_available
            and not task_succeeded
            and not newly_grasped
            and not grasped_transport
            and meaningful_physical_motion
            and delta_p < -0.025
        )
        allow_commit_end = not (is_dead_stall or is_physical_no_gain_block)

        if task_succeeded:
            rec_op = "COMMIT_END"
            rec_reason = "task_success_reached"
        elif is_dead_stall:
            rec_op = "REWIND_CURRENT"
            rec_reason = "dead_air_zero_motion_stall_blocked"
        elif (
            progress_available
            and best_ref is not None
            and best_ref_p is not None
            and (best_ref_p - float(end_progress)) >= self.substep_overshoot_drop
            and (best_ref_p - float(start_progress)) >= 0.025
        ):
            rec_op = "COMMIT_SUBSTEP"
            rec_reason = f"mid_attempt_peak_at_{best_ref}(P={best_ref_p:.2f}>end={end_progress:.2f})"
        elif is_physical_no_gain_block:
            rec_op = "REWIND_CURRENT"
            rec_reason = f"no_gain_or_slipped_drift_blocked(delta_p={delta_p:+.3f})"
        elif is_vlm_dip_advisory:
            rec_op = "REWIND_CURRENT"
            rec_reason = f"vlm_progress_dip_advisory(delta_p={delta_p:+.3f})"
        elif (
            (progress_available and delta_p >= 0.018)
            or newly_grasped
            or grasped_transport
            or clean_approach
            or (not progress_available and clean_release and empty_pinch_steps < 6)
            or (
                not progress_available
                and meaningful_physical_motion
                and empty_pinch_steps < 6
                and detour_ratio <= 3.0
                and stall_ratio <= 0.65
            )
        ):
            rec_op = "COMMIT_END"
            rec_reason = "clean_forward_substage" if progress_available else "clean_physical_substage"
        else:
            rec_op = "REWIND_CURRENT"
            rec_reason = f"marginal_substage_prefer_retry(delta_p={delta_p:+.3f})"

        verdict_info = self.extract_stage_assertion_verdict(stage_result)
        if not task_succeeded and verdict_info is not None:
            v_str = verdict_info["contact_verdict"]
            v_ok = verdict_info["assertion_passed"]
            end_open = float(opening_trace_m[-1]) if opening_trace_m else 0.0
            if v_ok is False or v_str in {"SLIPPED_OR_AIR", "EMPTY_PINCH", "STALLED", "FAILED_ASSERTION"}:
                allow_commit_end = False
                if rec_op != "COMMIT_SUBSTEP":
                    rec_op = "REWIND_CURRENT"
                rec_reason = f"executable_assertion_blocked({v_str or 'FAILED_ASSERTION'})"
            elif v_str == "GRASP_SOLID" and v_ok is not False:
                if end_open < 0.0015 or end_open > 0.076:
                    allow_commit_end = False
                    if rec_op != "COMMIT_SUBSTEP":
                        rec_op = "REWIND_CURRENT"
                    rec_reason = f"false_grasp_solid_hardware_mismatch(open={end_open*1000.0:.1f}mm)"
                elif not is_dead_stall:
                    allow_commit_end = True
                    if rec_op == "REWIND_CURRENT":
                        rec_op = "COMMIT_END"
                        rec_reason = "verified_grasp_solid_assertion"

        return CleanlinessReport(
            steps=n,
            path_length_m=round(path_len, 4),
            net_disp_m=round(net_disp, 4),
            detour_ratio=round(detour_ratio, 3),
            total_rot_deg=round(total_rot_deg, 2),
            action_jerk_rms=round(jerk_rms, 4),
            empty_pinch_steps=empty_pinch_steps,
            idle_stall_steps=idle_stall_steps,
            start_progress=round(float(start_progress), 4),
            end_progress=round(float(end_progress), 4),
            delta_progress=round(delta_p, 4),
            best_substep_ref=best_ref,
            best_substep_progress=round(best_ref_p, 4) if best_ref_p is not None else None,
            cleanliness_score=round(score, 4),
            allow_commit_end=allow_commit_end,
            recommended_op=rec_op,
            recommendation_reason=rec_reason,
        )

    def score_trunk_actions(
        self,
        actions: np.ndarray,
        *,
        boundary_steps: list[int] | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Compute global smoothness, SFT handoff boundary continuity, & length cleanliness summary."""
        acts = np.asarray(actions, dtype=np.float64).reshape(-1, 12)
        n = int(len(acts))
        if n < 2:
            return {
                "total_steps": n,
                "action_jerk_rms": 0.0,
                "gripper_toggles": 0,
                "max_step_action_delta": 0.0,
                "boundary_max_action_jump": 0.0,
                "stationary_step_ratio": 0.0,
                "clean_trunk": n > 0,
            }
        diffs = np.diff(acts[:, :6], axis=0)
        step_norms = np.linalg.norm(diffs, axis=1)
        jerk_rms = float(np.sqrt(np.mean(diffs ** 2)))
        max_delta = float(np.max(step_norms)) if len(step_norms) > 0 else 0.0
        stationary_ratio = float(np.mean(np.linalg.norm(acts[:, :6], axis=1) < 0.015))
        b_jumps: list[float] = []
        for b_idx in boundary_steps or []:
            if 1 <= int(b_idx) < n:
                b_jumps.append(float(np.linalg.norm(acts[int(b_idx), :6] - acts[int(b_idx) - 1, :6])))
        boundary_jump = max(b_jumps) if b_jumps else 0.0
        grip_sign = acts[:, 6] >= 0.0
        toggles = int(np.sum(grip_sign[1:] != grip_sign[:-1]))
        within_horizon = True if (max_steps is None or int(max_steps) <= 0) else (n <= int(max_steps))
        clean = bool(within_horizon and jerk_rms <= 0.65 and toggles <= 16)
        return {
            "total_steps": n,
            "action_jerk_rms": round(jerk_rms, 4),
            "gripper_toggles": toggles,
            "max_step_action_delta": round(max_delta, 4),
            "boundary_max_action_jump": round(boundary_jump, 4),
            "stationary_step_ratio": round(stationary_ratio, 4),
            "clean_trunk": clean,
        }
