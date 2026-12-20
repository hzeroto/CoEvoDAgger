"""Tier 0 Frozen Core — Multi-Segment Agentic RewindTree (`[VLA] ⊕ [TEACHER] ⊕ [VLA]`).

Supports:
  - Named tree anchors (`S_0, S_1, ...`) with `segment_kind: "ROOT" | "TEACHER" | "VLA"`;
  - Intra-attempt 20-step micro-snapshots (`tau_1, tau_2, ...`) for mid-attempt sub-slicing (`COMMIT_SUBSTEP`);
  - Multi-cycle `Return -> VLA -> re-Call` via `COMMIT_VLA_SEGMENT`;
  - Exact boundary-weighted SFT trunk export (`3x` on Teacher rescue segments + 16-step Teacher->VLA
    transition boundaries; `1x` on VLA prefix and remaining VLA native steps).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

VALID_MEMORY_OPS: frozenset[str] = frozenset(
    {
        "COMMIT_END",
        "COMMIT_SUBSTEP",
        "REWIND_CURRENT",
        "REWIND_TO",
    }
)

CANONICAL_SYMPTOM_TAGS: frozenset[str] = frozenset(
    {
        "grasp_failure",
        "kinematic_limit",
        "collision_stall",
        "progress_stall",
    }
)

LEGACY_SYMPTOM_ALIASES: dict[str, str] = {
    "slip_under_load": "grasp_failure",
    "empty_pinch": "grasp_failure",
    "wrist_near_limit": "kinematic_limit",
    "workspace_clearance_blocked": "kinematic_limit",
    "approach_stalled": "collision_stall",
    "placement_or_actuation_stalled": "progress_stall",
    "zero_progress_motion": "progress_stall",
}

VALID_SYMPTOM_TAGS: frozenset[str] = CANONICAL_SYMPTOM_TAGS | frozenset(LEGACY_SYMPTOM_ALIASES)

# Canonical single source of truth for Panda parallel-jaw holding window (meters).
# Fully closed empty jaws < 2mm; fully open Panda jaws ~ 78..80mm.
HAND_HOLDING_MIN_M: float = 0.002
HAND_HOLDING_MAX_M: float = 0.074


def infer_hand_state(opening_m: float | None) -> str:
    """Deterministically infer `'holding'` vs `'empty'` from gripper jaw opening in meters."""
    if opening_m is None:
        return "empty"
    val = float(opening_m)
    return "holding" if (HAND_HOLDING_MIN_M <= val <= HAND_HOLDING_MAX_M) else "empty"


def canonicalize_symptom_tag(raw_tag: str) -> str:
    """Map canonical or legacy symptom tags into the 4 orthogonal physical categories."""
    tag = str(raw_tag or "").strip().lower()
    if tag in CANONICAL_SYMPTOM_TAGS:
        return tag
    if tag in LEGACY_SYMPTOM_ALIASES:
        return LEGACY_SYMPTOM_ALIASES[tag]
    raise ValueError(
        f"Unknown trigger symptom {raw_tag!r}; expected one of {sorted(CANONICAL_SYMPTOM_TAGS)}"
    )


def canonicalize_symptom_tags(raw_tags: Any) -> list[str]:
    """Deduplicate and canonicalize an iterable of symptom tags (preserving order)."""
    out: list[str] = []
    for raw in raw_tags or []:
        c = canonicalize_symptom_tag(str(raw))
        if c not in out:
            out.append(c)
    return out


def classify_attempt_symptoms(
    *,
    opening_trace_m: list[float] | None = None,
    end_opening_m: float | None = None,
    empty_pinch_steps: int = 0,
    idle_stall_steps: int = 0,
    delta_progress: float = 0.0,
    executed_steps: int = 0,
    stage_result: Any = None,
    near_limit_joints: list[str] | None = None,
    progress_available: bool = True,
    net_disp_m: float | None = None,
    total_rot_deg: float | None = None,
) -> list[str]:
    """Deterministically classify 0-Token orthogonal physical failure symptoms (4 canonical categories).

    Categories:
      1. `grasp_failure`: slipped under load OR empty pinch during an actual grasping attempt
         (closed-fist push/press attempts that never open/close jaws are excluded).
      2. `kinematic_limit`: any shoulder/elbow/wrist joint near limit or unreached before pinch.
      3. `collision_stall`: sustained physical stall or blocked arc during motion.
      4. `progress_stall`: fallback when executed motions stalled actuation or made negligible
         progress without triggering one of the 3 concrete physical failure modes above.
    """
    symptoms: list[str] = []
    res_str = str(stage_result or "").lower()
    openings = [float(x) for x in (opening_trace_m or []) if x is not None]
    has_opening_measurement = (end_opening_m is not None) or bool(openings)
    final_open = (
        float(end_opening_m)
        if end_opening_m is not None
        else (openings[-1] if openings else 0.0)
    )
    peak_open = max(openings, default=final_open)
    peak_mid_open = max(openings[1:], default=final_open) if len(openings) > 1 else final_open

    # 1. Grasp failure: steady loaded hold slipped empty OR empty pinch during actual grasp closure
    steady_loaded_pairs = sum(
        1
        for i in range(max(0, len(openings) - 1))
        if 0.015 <= openings[i] <= 0.068
        and 0.015 <= openings[i + 1] <= 0.068
        and abs(openings[i + 1] - openings[i]) <= 0.004
    )
    slipped = (
        "jaw_slipped_empty" in res_str
        or "slipped_or_air" in res_str
        or (steady_loaded_pairs >= 2 and final_open < 0.006)
        or (steady_loaded_pairs >= 1 and peak_mid_open >= 0.018 and final_open < 0.006 and int(empty_pinch_steps) >= 1)
    )
    # Guard against closed-fist push/press tasks: only treat final_open < 2mm as empty pinch
    # when the gripper actually underwent a closing transition (peak_open >= 6mm) or explicit empty_pinch!
    had_grasp_close = (peak_open >= 0.006) or (not openings and end_opening_m is not None)
    empty_pinch = (
        "empty_pinch" in res_str
        or (had_grasp_close and int(empty_pinch_steps) >= 4)
        or (had_grasp_close and has_opening_measurement and executed_steps >= 6 and final_open < 0.002)
    )
    if slipped or empty_pinch:
        symptoms.append("grasp_failure")

    # 2. Kinematic limit / reachability blockage (shoulder, elbow, or wrist limit; unreached target)
    joints = list(near_limit_joints or [])
    if isinstance(stage_result, dict):
        v = stage_result.get("near_limit_joints")
        if isinstance(v, list):
            joints.extend(str(x) for x in v if x)
    joints_lower = [str(j).lower() for j in joints]
    has_kinematic_limit = (
        bool(joints_lower)
        or "wrist_limit_reached" in res_str
        or "unreached_before_pinch" in res_str
        or any(tok in res_str for tok in ("joint2", "joint4", "joint6", "joint7"))
    )
    if has_kinematic_limit:
        symptoms.append("kinematic_limit")

    # 3. Collision / transit stall against obstacle, rim, or panel
    if (
        int(idle_stall_steps) >= 10
        or "'stalled'" in res_str
        or '"stalled"' in res_str
        or "arc_stalled" in res_str
    ):
        symptoms.append("collision_stall")

    # 4. Progress / actuation stall (explicit actuation stall OR fallback when no concrete physical trap fired)
    holding_obj = has_opening_measurement and (infer_hand_state(final_open) == "holding")
    physically_stalled = (
        int(idle_stall_steps) >= max(8, int(executed_steps) // 2)
        or (
            net_disp_m is not None
            and total_rot_deg is not None
            and float(net_disp_m) < 0.010
            and float(total_rot_deg) < 5.0
        )
    )
    explicit_actuation_stall = (
        "rotation_budget_reached" in res_str
        or "'released': false" in res_str
        or '"released": false' in res_str
        or (
            not symptoms
            and holding_obj
            and int(executed_steps) >= 20
            and (
                (progress_available and float(delta_progress) < 0.018)
                or ((not progress_available) and physically_stalled)
            )
        )
    )
    if explicit_actuation_stall:
        symptoms.append("progress_stall")
    elif not symptoms and int(executed_steps) > 0:
        if progress_available:
            if float(delta_progress) < 0.018:
                symptoms.append("progress_stall")
        else:
            physically_idle = (
                int(idle_stall_steps) >= max(6, int(executed_steps) // 2)
                or (
                    int(executed_steps) >= 12
                    and net_disp_m is not None
                    and total_rot_deg is not None
                    and float(net_disp_m) < 0.012
                    and float(total_rot_deg) < 6.0
                )
            )
            if physically_idle:
                symptoms.append("progress_stall")

    return symptoms


def anchor_sort_key(anchor_id: str) -> tuple[int, str]:
    parts = str(anchor_id).rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return (int(parts[1]), parts[0])
    return (10**9, str(anchor_id))


@dataclass
class MicroSnapshot:
    """Lightweight intra-attempt snapshot captured every `subslice_every_steps`."""

    ref_id: str
    offset_steps: int
    global_step: int
    sim_state: Any
    prefix_actions: list[np.ndarray]
    progress_score: float = 0.0
    opening_m: float = 0.0
    fingers_stopped: bool = False
    rgb_side: np.ndarray | None = None
    rgb_wrist: np.ndarray | None = None


@dataclass
class AnchorNode:
    """Named checkpoint node in `RewindTree` (`S_0, S_1, ...`)."""

    anchor_id: str
    parent_id: str | None
    global_step: int
    sim_state: Any
    segment_kind: str = "TEACHER"  # "ROOT" | "TEACHER" | "VLA"
    segment_actions: list[np.ndarray] = field(default_factory=list)
    progress_score: float = 0.0
    opening_m: float = 0.0
    tag: str = ""
    retries_used: int = 0
    abandoned: bool = False
    failed_attempts: list[dict[str, Any]] = field(default_factory=list)
    reused_skills: list[str] = field(default_factory=list)


@dataclass
class AttemptTrace:
    """Buffered execution trace of the most recent uncommitted rescue attempt."""

    base_anchor_id: str
    start_step: int
    end_step: int
    end_sim_state: Any
    all_actions: list[np.ndarray]
    micro_snapshots: dict[str, MicroSnapshot]
    end_progress_score: float = 0.0
    end_opening_m: float = 0.0
    start_rgb_side: np.ndarray | None = None
    end_rgb_side: np.ndarray | None = None
    eef_positions: list[np.ndarray] = field(default_factory=list)
    eef_quats: list[np.ndarray] = field(default_factory=list)
    opening_trace_m: list[float] = field(default_factory=list)
    cleanliness: dict[str, Any] = field(default_factory=dict)
    reused_skills: list[str] = field(default_factory=list)
    symptoms: list[str] = field(default_factory=list)


@dataclass
class WinningTrunkExport:
    """Clean, contiguous trajectory exported along the unique root->leaf winning path."""

    anchor_chain: list[str]
    segment_kinds: list[str]
    actions: np.ndarray
    sft_weights: np.ndarray
    student_prefix_steps: int
    teacher_trunk_steps: int
    vla_handback_steps: int
    is_teacher: np.ndarray | None = None


class RewindTree:
    """Multi-slot tree checkpoint manager supporting interleaved Teacher & VLA segments."""

    def __init__(
        self,
        *,
        subslice_every_steps: int = 20,
        max_micro_snapshots: int = 4,
        rescue_loss_weight: float = 3.0,
        handback_transition_steps: int = 16,
        max_root_retries: int = 3,
        max_child_retries: int = 3,
        max_anchor_depth: int | None = None,
    ) -> None:
        self.subslice_every_steps = max(5, int(subslice_every_steps))
        self.max_micro_snapshots = max(1, int(max_micro_snapshots))
        self.rescue_loss_weight = float(rescue_loss_weight)
        self.handback_transition_steps = int(handback_transition_steps)
        self.max_root_retries = max(1, int(max_root_retries))
        self.max_child_retries = max(1, int(max_child_retries))
        self.max_anchor_depth = (
            max(1, int(max_anchor_depth))
            if max_anchor_depth is not None and int(max_anchor_depth) > 0
            else None
        )

        self.nodes: dict[str, AnchorNode] = {}
        self.active_anchor_id: str | None = None
        self.student_prefix_actions: list[np.ndarray] = []
        self.last_attempt: AttemptTrace | None = None
        self._next_anchor_index: int = 0
        self.history_log: list[dict[str, Any]] = []

    def anchor_retry_limit(self, anchor_id: str) -> int:
        return self.max_root_retries if str(anchor_id) == "S_0" else self.max_child_retries

    @property
    def root_exhausted(self) -> bool:
        root = self.nodes.get("S_0")
        return bool(root is not None and root.retries_used >= self.max_root_retries)

    def init_root(
        self,
        sim_state: Any,
        *,
        fork_step: int,
        student_prefix_actions: list[np.ndarray] | None = None,
        progress_score: float = 0.0,
        opening_m: float = 0.0,
        tag: str = "healthy_fork_anchor",
    ) -> str:
        """Initialize root anchor `S_0` at the chosen pre-failure healthy state."""
        self.nodes.clear()
        self.history_log.clear()
        self.last_attempt = None
        self._next_anchor_index = 1
        self.student_prefix_actions = [
            np.asarray(a, dtype=np.float64).copy() for a in (student_prefix_actions or [])
        ]
        root = AnchorNode(
            anchor_id="S_0",
            parent_id=None,
            global_step=int(fork_step),
            sim_state=copy.deepcopy(sim_state),
            segment_kind="ROOT",
            segment_actions=[],
            progress_score=float(progress_score),
            opening_m=float(opening_m),
            tag=str(tag),
        )
        self.nodes["S_0"] = root
        self.active_anchor_id = "S_0"
        self.history_log.append(
            {"op": "INIT_ROOT", "anchor_id": "S_0", "step": int(fork_step), "tag": tag}
        )
        return "S_0"

    @property
    def active_node(self) -> AnchorNode:
        if self.active_anchor_id is None or self.active_anchor_id not in self.nodes:
            raise RuntimeError("RewindTree has not been initialized with init_root()")
        return self.nodes[self.active_anchor_id]

    def active_ancestor_chain(self) -> list[AnchorNode]:
        """Return ordered root-to-active-tip chain `[S_0, ..., S_active]`."""
        chain: list[AnchorNode] = []
        cur_id = self.active_anchor_id
        while cur_id is not None:
            node = self.nodes[cur_id]
            chain.append(node)
            cur_id = node.parent_id
        chain.reverse()
        return chain

    def record_attempt_trace(
        self,
        *,
        step_actions: list[np.ndarray],
        step_states: list[Any],
        step_progress: list[float] | None = None,
        step_opening_m: list[float] | None = None,
        step_fingers_stopped: list[bool] | None = None,
        step_rgb_side: list[np.ndarray | None] | None = None,
        step_rgb_wrist: list[np.ndarray | None] | None = None,
        start_rgb_side: np.ndarray | None = None,
        eef_positions: list[np.ndarray] | None = None,
        eef_quats: list[np.ndarray] | None = None,
        cleanliness: dict[str, Any] | None = None,
    ) -> AttemptTrace:
        """Buffer an attempt's step trace and extract evenly spaced micro-snapshots `tau_1..tau_m`."""
        base = self.active_node
        n_steps = len(step_actions)
        if len(step_states) != n_steps:
            raise ValueError("step_states must have the same length as step_actions")

        acts_copy = [np.asarray(a, dtype=np.float64).copy() for a in step_actions]
        micro: dict[str, MicroSnapshot] = {}

        if n_steps > self.subslice_every_steps:
            raw_offsets = list(range(self.subslice_every_steps, n_steps, self.subslice_every_steps))
            raw_offsets = [off for off in raw_offsets if bool(step_states[off - 1])]
            if len(raw_offsets) > self.max_micro_snapshots:
                idxs = np.linspace(0, len(raw_offsets) - 1, self.max_micro_snapshots).round().astype(int)
                raw_offsets = [raw_offsets[i] for i in sorted(set(idxs))]
            for k, off in enumerate(raw_offsets, start=1):
                ref_id = f"tau_{k}"
                s_idx = off - 1
                micro[ref_id] = MicroSnapshot(
                    ref_id=ref_id,
                    offset_steps=off,
                    global_step=base.global_step + off,
                    sim_state=copy.deepcopy(step_states[s_idx]),
                    prefix_actions=[a.copy() for a in acts_copy[:off]],
                    progress_score=float(step_progress[s_idx]) if step_progress else base.progress_score,
                    opening_m=float(step_opening_m[s_idx]) if step_opening_m else base.opening_m,
                    fingers_stopped=bool(step_fingers_stopped[s_idx]) if step_fingers_stopped else False,
                    rgb_side=step_rgb_side[s_idx].copy()
                    if (step_rgb_side and step_rgb_side[s_idx] is not None)
                    else None,
                    rgb_wrist=step_rgb_wrist[s_idx].copy()
                    if (step_rgb_wrist and step_rgb_wrist[s_idx] is not None)
                    else None,
                )

        end_state = copy.deepcopy(step_states[-1]) if n_steps > 0 else copy.deepcopy(base.sim_state)
        end_prog = float(step_progress[-1]) if (step_progress and n_steps > 0) else base.progress_score
        end_open = float(step_opening_m[-1]) if (step_opening_m and n_steps > 0) else base.opening_m
        end_rgb = (
            step_rgb_side[-1].copy()
            if (step_rgb_side and n_steps > 0 and step_rgb_side[-1] is not None)
            else None
        )

        trace = AttemptTrace(
            base_anchor_id=base.anchor_id,
            start_step=base.global_step,
            end_step=base.global_step + n_steps,
            end_sim_state=end_state,
            all_actions=acts_copy,
            micro_snapshots=micro,
            end_progress_score=end_prog,
            end_opening_m=end_open,
            start_rgb_side=start_rgb_side.copy() if start_rgb_side is not None else None,
            end_rgb_side=end_rgb,
            eef_positions=[np.asarray(p, dtype=np.float64).copy() for p in (eef_positions or [])],
            eef_quats=[np.asarray(q, dtype=np.float64).copy() for q in (eef_quats or [])],
            opening_trace_m=[float(x) for x in (step_opening_m or [])],
            cleanliness=dict(cleanliness or {}),
        )
        self.last_attempt = trace
        return trace

    def commit_vla_segment(
        self,
        *,
        sim_state: Any,
        vla_actions: list[np.ndarray],
        progress_score: float,
        opening_m: float,
        tag: str = "vla_return_segment",
    ) -> dict[str, Any]:
        """Commit a closed-loop `[VLA]` segment into the tree (supporting Return -> VLA -> re-Call)."""
        if self.last_attempt is not None:
            raise RuntimeError("Cannot commit VLA segment while an Teacher attempt is still pending")
        base = self.active_node
        acts_copy = [np.asarray(a, dtype=np.float64).copy() for a in vla_actions]
        new_id = f"S_{self._next_anchor_index}"
        self._next_anchor_index += 1
        node = AnchorNode(
            anchor_id=new_id,
            parent_id=base.anchor_id,
            global_step=base.global_step + len(acts_copy),
            sim_state=copy.deepcopy(sim_state),
            segment_kind="VLA",
            segment_actions=acts_copy,
            progress_score=float(progress_score),
            opening_m=float(opening_m),
            tag=tag,
        )
        self.nodes[new_id] = node
        self.active_anchor_id = new_id
        res = {
            "op": "COMMIT_VLA_SEGMENT",
            "active_anchor_id": new_id,
            "segment_kind": "VLA",
            "global_step": node.global_step,
            "kept_steps": len(acts_copy),
        }
        self.history_log.append(res)
        return res

    def _cascade_exhausted_child_anchors(self) -> list[str]:
        """Auto-pop any active child anchor whose `retries_used >= max_child_retries` back to its parent."""
        auto_popped: list[str] = []
        while (
            self.active_anchor_id is not None
            and self.active_anchor_id != "S_0"
            and self.nodes[self.active_anchor_id].retries_used >= self.max_child_retries
        ):
            exhausted_node = self.nodes[self.active_anchor_id]
            parent_id = exhausted_node.parent_id or "S_0"
            exhausted_node.abandoned = True
            exhausted_node.sim_state = None
            exhausted_node.segment_actions.clear()
            auto_popped.append(exhausted_node.anchor_id)
            self.active_anchor_id = parent_id
            self.nodes[parent_id].retries_used += 1
        return auto_popped

    def apply_memory_op(
        self,
        memory_op: str,
        *,
        target_ref: str | None = None,
        checkpoint_tag: str = "",
        restore_fn: Callable[[Any], None] | None = None,
        allow_terminal_commit: bool = False,
        count_retry: bool = True,
    ) -> dict[str, Any]:
        """Execute one of the 4 atomic Rewind Head memory operations with bounded per-anchor retry quotas."""
        op = str(memory_op).strip().upper()
        if op not in VALID_MEMORY_OPS:
            raise ValueError(f"Unsupported memory_op {memory_op!r}; expected one of {sorted(VALID_MEMORY_OPS)}")

        cur_depth = max(0, len(self.active_ancestor_chain()) - 1)
        if (
            self.max_anchor_depth is not None
            and op in ("COMMIT_END", "COMMIT_SUBSTEP")
            and not allow_terminal_commit
            and cur_depth >= self.max_anchor_depth
        ):
            raise ValueError(
                f"Max checkpoint stage depth ({self.max_anchor_depth}) reached without task completion! "
                "Call `REWIND_CURRENT` to retry from the current anchor, or `REWIND_TO` an earlier anchor "
                "(e.g. `S_0` / `S_1`) instead of stacking deeper sub-stages."
            )

        if op == "COMMIT_END":
            if self.last_attempt is None:
                raise RuntimeError("COMMIT_END requires a pending attempt trace")
            att = self.last_attempt
            new_id = f"S_{self._next_anchor_index}"
            self._next_anchor_index += 1
            node = AnchorNode(
                anchor_id=new_id,
                parent_id=att.base_anchor_id,
                global_step=att.end_step,
                sim_state=copy.deepcopy(att.end_sim_state),
                segment_kind="TEACHER",
                segment_actions=[a.copy() for a in att.all_actions],
                progress_score=att.end_progress_score,
                opening_m=att.end_opening_m,
                tag=checkpoint_tag or f"committed_end_+{len(att.all_actions)}",
                reused_skills=list(att.reused_skills),
            )
            self.nodes[new_id] = node
            self.active_anchor_id = new_id
            self.last_attempt = None
            if restore_fn is not None:
                restore_fn(copy.deepcopy(node.sim_state))
            res = {
                "op": op,
                "active_anchor_id": new_id,
                "segment_kind": "TEACHER",
                "global_step": node.global_step,
                "kept_steps": len(node.segment_actions),
                "chain_depth": len(self.active_ancestor_chain()) - 1,
                "max_anchor_depth": self.max_anchor_depth,
            }

        elif op == "COMMIT_SUBSTEP":
            if self.last_attempt is None:
                raise RuntimeError("COMMIT_SUBSTEP requires a pending attempt trace")
            ref = str(target_ref or "").strip()
            if ref not in self.last_attempt.micro_snapshots:
                avail = sorted(self.last_attempt.micro_snapshots.keys(), key=anchor_sort_key)
                raise KeyError(f"Unknown micro-snapshot {ref!r}; available: {avail}")
            snap = self.last_attempt.micro_snapshots[ref]
            new_id = f"S_{self._next_anchor_index}"
            self._next_anchor_index += 1
            node = AnchorNode(
                anchor_id=new_id,
                parent_id=self.last_attempt.base_anchor_id,
                global_step=snap.global_step,
                sim_state=copy.deepcopy(snap.sim_state),
                segment_kind="TEACHER",
                segment_actions=[a.copy() for a in snap.prefix_actions],
                progress_score=snap.progress_score,
                opening_m=snap.opening_m,
                tag=checkpoint_tag or f"substep_{ref}_+{snap.offset_steps}",
                reused_skills=list(self.last_attempt.reused_skills),
            )
            self.nodes[new_id] = node
            self.active_anchor_id = new_id
            discarded = len(self.last_attempt.all_actions) - snap.offset_steps
            self.last_attempt = None
            if restore_fn is not None:
                restore_fn(copy.deepcopy(node.sim_state))
            res = {
                "op": op,
                "active_anchor_id": new_id,
                "segment_kind": "TEACHER",
                "substep_ref": ref,
                "global_step": node.global_step,
                "kept_steps": snap.offset_steps,
                "discarded_tail_steps": discarded,
                "chain_depth": len(self.active_ancestor_chain()) - 1,
                "max_anchor_depth": self.max_anchor_depth,
            }

        elif op == "REWIND_CURRENT":
            cur = self.active_node
            discarded = len(self.last_attempt.all_actions) if self.last_attempt is not None else 0
            if self.last_attempt is not None:
                att_f = self.last_attempt
                cl_f = att_f.cleanliness or {}
                end_xyz = (
                    [round(float(v), 3) for v in att_f.eef_positions[-1]]
                    if att_f.eef_positions
                    else None
                )
                cur.failed_attempts.append(
                    {
                        "op": op,
                        "tag": checkpoint_tag or "rewound_current",
                        "discarded_steps": discarded,
                        "end_progress": round(float(att_f.end_progress_score), 3),
                        "end_opening_mm": round(float(att_f.end_opening_m) * 1000.0, 1),
                        "empty_pinch_steps": int(cl_f.get("empty_pinch_steps", 0) or 0),
                        "idle_stall_steps": int(cl_f.get("idle_stall_steps", 0) or 0),
                        "end_eef_xyz": end_xyz,
                        "symptoms": list(att_f.symptoms),
                        "reused_skills": list(att_f.reused_skills),
                        "reason": str(cl_f.get("recommendation_reason") or ""),
                    }
                )
                cur.failed_attempts = cur.failed_attempts[-6:]
            self.last_attempt = None
            auto_popped: list[str] = []
            if count_retry:
                cur.retries_used += 1
                auto_popped = self._cascade_exhausted_child_anchors()
            active_now = self.active_node
            if auto_popped:
                active_now.failed_attempts.append(
                    {
                        "op": "AUTO_BACKTRACK_CHILD",
                        "tag": checkpoint_tag or ",".join(auto_popped),
                        "popped_anchors": list(auto_popped),
                    }
                )
                active_now.failed_attempts = active_now.failed_attempts[-6:]
            if restore_fn is not None:
                restore_fn(copy.deepcopy(active_now.sim_state))
            res = {
                "op": op,
                "active_anchor_id": active_now.anchor_id,
                "global_step": active_now.global_step,
                "discarded_steps": discarded,
                "anchor_retries_used": active_now.retries_used,
                "anchor_retry_limit": self.anchor_retry_limit(active_now.anchor_id),
                "auto_backtracked_from": auto_popped,
                "failed_attempts_at_anchor": list(active_now.failed_attempts),
                "root_exhausted": self.root_exhausted,
            }

        else:  # REWIND_TO
            ref = str(target_ref or "S_0").strip()
            if ref not in self.nodes:
                known = sorted(self.nodes.keys(), key=anchor_sort_key)
                raise KeyError(f"Unknown target anchor {ref!r}; known anchors: {known}")
            chain_ids = [n.anchor_id for n in self.active_ancestor_chain()]
            if ref not in chain_ids:
                raise ValueError(
                    f"Target anchor {ref!r} belongs to an abandoned branch; "
                    f"choose from active ancestor chain {chain_ids}"
                )
            cut_idx = chain_ids.index(ref)
            popped_ids = chain_ids[cut_idx + 1 :]
            popped_tags = [self.nodes[pid].tag for pid in popped_ids]
            for pid in popped_ids:
                self.nodes[pid].abandoned = True
                self.nodes[pid].sim_state = None
                self.nodes[pid].segment_actions.clear()
            self.active_anchor_id = ref
            self.last_attempt = None
            auto_popped_to: list[str] = []
            if count_retry and popped_ids:
                self.nodes[ref].retries_used += 1
                auto_popped_to = self._cascade_exhausted_child_anchors()
            target_node = self.active_node
            if popped_ids or auto_popped_to:
                target_node.failed_attempts.append(
                    {
                        "op": op,
                        "tag": checkpoint_tag or "rewound_to_ancestor",
                        "popped_anchors": popped_ids + auto_popped_to,
                        "popped_child_tags": popped_tags,
                    }
                )
                target_node.failed_attempts = target_node.failed_attempts[-6:]
            if restore_fn is not None:
                restore_fn(copy.deepcopy(target_node.sim_state))
            res = {
                "op": op,
                "active_anchor_id": target_node.anchor_id,
                "global_step": target_node.global_step,
                "popped_poisoned_anchors": popped_ids + auto_popped_to,
                "anchor_retries_used": target_node.retries_used,
                "anchor_retry_limit": self.anchor_retry_limit(target_node.anchor_id),
                "auto_backtracked_from": auto_popped_to,
                "failed_attempts_at_anchor": list(target_node.failed_attempts),
                "root_exhausted": self.root_exhausted,
            }

        self.history_log.append(res)
        return res

    def format_anchor_table_for_prompt(self) -> str:
        """Render concise text summary of active anchors + retry budgets + micro-snapshots."""
        chain = self.active_ancestor_chain()
        cur_depth = max(0, len(chain) - 1)
        depth_str = (
            f"depth={cur_depth}/{self.max_anchor_depth} max stages"
            if self.max_anchor_depth is not None
            else f"depth={cur_depth}, unbounded forward stages"
        )
        lines = [
            f"Active Checkpoint Chain ({depth_str}):"
        ]
        for node in chain:
            tip_mark = "  <-- CURRENT TIP" if node.anchor_id == self.active_anchor_id else ""
            lim = self.anchor_retry_limit(node.anchor_id)
            lines.append(
                f"  - {node.anchor_id} [{node.segment_kind}]: step={node.global_step}, "
                f"P={node.progress_score:.2f}, grip={node.opening_m * 1000.0:.1f}mm, "
                f"retries={node.retries_used}/{lim}, tag={node.tag!r}{tip_mark}"
            )
            if node.anchor_id == self.active_anchor_id and node.failed_attempts:
                lines.append(f"    Prior Failed/Rewound Branches at {node.anchor_id} (change geometry/approach, do NOT repeat):")
                for f_rec in node.failed_attempts[-4:]:
                    lines.append(f"      * {f_rec}")
        if self.last_attempt is not None:
            att = self.last_attempt
            lines.append(
                f"PENDING UNCOMMITTED ATTEMPT from {att.base_anchor_id}: +{len(att.all_actions)} steps "
                f"(end step={att.end_step}, P={att.end_progress_score:.2f}, grip={att.end_opening_m * 1000.0:.1f}mm) "
                "--> MUST call `decide_rewind(op=...)` before next action!"
            )
            if att.micro_snapshots:
                lines.append("Intra-Attempt Micro-Snapshots (eligible for COMMIT_SUBSTEP):")
                for ref, s in sorted(att.micro_snapshots.items(), key=lambda kv: kv[1].offset_steps):
                    lines.append(
                        f"  - {ref}: +{s.offset_steps} steps (step={s.global_step}), "
                        f"P={s.progress_score:.2f}, grip={s.opening_m * 1000.0:.1f}mm, "
                        f"stopped={int(s.fingers_stopped)}"
                    )
        return "\n".join(lines)

    def render_attempt_strip(self, tile_size: int = 168) -> np.ndarray | None:
        """Render `[Start -> tau_1 -> ... -> End]` RGB process filmstrip for intra-attempt slicing."""
        if self.last_attempt is None:
            return None
        att = self.last_attempt
        tiles: list[tuple[str, np.ndarray]] = []
        if att.start_rgb_side is not None:
            tiles.append((f"Start ({att.base_anchor_id})", att.start_rgb_side))
        for ref, snap in sorted(att.micro_snapshots.items(), key=lambda kv: kv[1].offset_steps):
            if snap.rgb_side is not None:
                lbl = f"{ref} (+{snap.offset_steps}st | P={snap.progress_score:.2f} | {snap.opening_m*1000:.0f}mm)"
                tiles.append((lbl, snap.rgb_side))
        if att.end_rgb_side is not None:
            lbl = f"End (+{len(att.all_actions)}st | P={att.end_progress_score:.2f} | {att.end_opening_m*1000:.0f}mm)"
            tiles.append((lbl, att.end_rgb_side))
        if not tiles:
            return None

        eff_tile = min(int(tile_size), max(96, (1024 - 4 * (len(tiles) - 1)) // len(tiles)))
        rendered_panels = []
        for title, rgb in tiles:
            pil_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(
                (eff_tile, eff_tile), Image.Resampling.BILINEAR
            )
            panel = Image.new("RGB", (eff_tile, eff_tile + 28), (24, 28, 36))
            panel.paste(pil_img, (0, 28))
            draw = ImageDraw.Draw(panel)
            draw.text((6, 7), title[:36], fill=(238, 242, 255))
            rendered_panels.append(np.asarray(panel, dtype=np.uint8))

        sep = np.full((eff_tile + 28, 4, 3), 15, dtype=np.uint8)
        out = rendered_panels[0]
        for p in rendered_panels[1:]:
            out = np.hstack([out, sep, p])
        return out

    def winning_trunk_skills(self) -> list[str]:
        """Return unique ordered specialist/stage skill names that survived on the active root->tip trunk."""
        seen: list[str] = []
        for node in self.active_ancestor_chain()[1:]:
            for sk_name in node.reused_skills:
                if sk_name and sk_name not in seen:
                    seen.append(sk_name)
        return seen

    def export_winning_trunk(
        self,
        vla_suffix_actions: list[np.ndarray] | None = None,
    ) -> WinningTrunkExport:
        """Stitch `[student_prefix 0..S_0] + [interleaved TEACHER/VLA tree chain] + [optional VLA suffix]`."""
        chain = self.active_ancestor_chain()
        anchor_ids = [n.anchor_id for n in chain]
        segment_kinds = [n.segment_kind for n in chain]

        prefix_list = [a.copy() for a in self.student_prefix_actions]
        all_actions: list[np.ndarray] = list(prefix_list)
        all_weights: list[float] = [1.0] * len(prefix_list)
        all_is_teacher: list[bool] = [False] * len(prefix_list)

        n_teacher = 0
        n_vla_post = 0
        prev_was_teacher = False

        for node in chain[1:]:
            seg = [a.copy() for a in node.segment_actions]
            if not seg:
                continue
            if node.segment_kind == "TEACHER":
                all_actions.extend(seg)
                all_weights.extend([self.rescue_loss_weight] * len(seg))
                all_is_teacher.extend([True] * len(seg))
                n_teacher += len(seg)
                prev_was_teacher = True
            else:  # "VLA"
                all_actions.extend(seg)
                n_trans = min(len(seg), self.handback_transition_steps) if prev_was_teacher else 0
                all_weights.extend([self.rescue_loss_weight] * n_trans)
                all_weights.extend([1.0] * (len(seg) - n_trans))
                all_is_teacher.extend([False] * len(seg))
                n_vla_post += len(seg)
                prev_was_teacher = False

        suffix_list = [np.asarray(a, dtype=np.float64).copy() for a in (vla_suffix_actions or [])]
        if suffix_list:
            all_actions.extend(suffix_list)
            n_trans = min(len(suffix_list), self.handback_transition_steps) if prev_was_teacher else 0
            all_weights.extend([self.rescue_loss_weight] * n_trans)
            all_weights.extend([1.0] * (len(suffix_list) - n_trans))
            all_is_teacher.extend([False] * len(suffix_list))
            n_vla_post += len(suffix_list)

        if not all_actions:
            return WinningTrunkExport(
                anchor_chain=anchor_ids,
                segment_kinds=segment_kinds,
                actions=np.zeros((0, 12), dtype=np.float64),
                sft_weights=np.zeros((0,), dtype=np.float32),
                student_prefix_steps=0,
                teacher_trunk_steps=0,
                vla_handback_steps=0,
                is_teacher=np.zeros((0,), dtype=np.bool_),
            )

        return WinningTrunkExport(
            anchor_chain=anchor_ids,
            segment_kinds=segment_kinds,
            actions=np.stack(all_actions, axis=0),
            sft_weights=np.asarray(all_weights, dtype=np.float32),
            student_prefix_steps=len(prefix_list),
            teacher_trunk_steps=n_teacher,
            vla_handback_steps=n_vla_post,
            is_teacher=np.asarray(all_is_teacher, dtype=np.bool_),
        )
