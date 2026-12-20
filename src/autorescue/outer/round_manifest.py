"""Tier 2 AutoDagger Outer Loop — `RoundManifest` (In-Round Frozen Slow Variables)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from ..core.linter import json_sha256
from ..core.student_adapter import VALID_STUDENT_MODES

DEFAULT_TEACHER_MODEL = "gpt-6.1-sol"
VALID_PIPELINE_MODES: frozenset[str] = frozenset({"adaptive_symptom"})
VALID_CALL_HEAD_MODES: frozenset[str] = frozenset({"callhead12", "sentinel"})


@dataclass(frozen=True)
class RoundManifest:
    """Immutable outer-loop configuration frozen within a single AutoDagger round `r`."""

    round_id: str
    experiment: str
    task: str
    split: str = "pretrain"
    partition: str = "Train-Dev"

    # Outer-Loop Data Quota & Co-Train Ratios (Slow Variables)
    target_clean_trajectories: int = 10
    max_trial_budget: int = 16
    cotrain_rescue_ratio: float = 0.50
    rescue_loss_weight: float = 3.0
    handback_transition_steps: int = 16

    # Student VLA & Perception Endpoints (Frozen within Round r)
    student_policy_version: str = "pi05-baseline"
    student_mode: str = "openpi"
    openpi_port: int = 8765
    progress_url: str = "none"

    # Teacher & Task-Agnostic Checkpoint-Tree Retry Quotas
    # - `max_episode_steps=None` natively inherits `backend.env.horizon` per task (zero magic constants)
    # - `max_anchor_depth=None` & `max_total_attempts=None` place zero artificial cap on forward stages
    # - Stalled branches terminate solely via per-anchor retry limits (`max_root_retries=3`, `max_child_retries=3`)
    #   or the single-episode billing-token safety ceiling (`max_effective_tokens=1_500_000`)
    teacher_model: str = DEFAULT_TEACHER_MODEL
    reasoning_effort: str = "high"
    max_turns: int = 80
    max_episode_steps: int | None = None
    max_effective_tokens: int = 1_500_000
    wall_seconds: int = 3200
    compact_at: int | None = None
    recall_handoff_tokens: int | None = None
    recall_handoff_ctx_fraction: float | None = 0.55
    max_root_retries: int = 3
    max_child_retries: int = 3
    max_anchor_depth: int | None = None
    max_total_attempts: int | None = None

    # Calibrated Head Thresholds & 0-Token Workspace Pre-Screen (Frozen within Round r)
    call_head_mode: str = "callhead12"
    callhead12_operating_point: str = "v18-grid-t95"
    max_wake_step: int = 224
    sentinel_k_std_threshold: float = 0.055
    sentinel_cliff_drop: float = 0.13
    min_vla_return_keep_gain: float = 0.08
    min_vla_return_keep_steps: int = 32
    max_return_partial_recalls: int | None = None
    allow_sim_return_rollback: bool = True
    auto_probe_return: bool = True
    auto_probe_return_max_steps: int | None = None
    auto_probe_retain_partial_progress: bool = True
    auto_probe_on_substep: bool = False
    min_cleanliness_for_bank: float = 0.55
    enable_s0_reachability_guard: bool = False
    max_ik_residual_m: float = 0.08

    # Rescue Evolution Pipeline & Specialist Coach Settings
    # Default `adaptive_symptom`: concurrent rolling collection with dynamic anomaly-window Level-1 Coach
    # pacing (progressive trigger schedule `[5, 8, 12]`, verification cooldown `6` episodes, tail & 15% token-share
    # guards, marginal-gain stopping). `max_coach_triggers_per_round=None` lets dynamic
    # pacing govern triggers; pass an explicit integer to impose a hard trigger ceiling.
    pipeline_mode: str = "adaptive_symptom"
    symptom_trigger_threshold: int = 3
    max_coach_triggers_per_round: int | None = None
    adaptive_trigger_schedule: list[int] = field(default_factory=lambda: [5, 8, 12])
    adaptive_cooldown_episodes: int = 6
    adaptive_max_coach_token_share: float = 0.15
    adaptive_min_remaining_capacity: int = 6
    adaptive_max_consecutive_no_gain: int = 2
    parallel_workers: int = 5
    enable_failed_seed_retry: bool = True
    wrong_circuit_breaker_threshold: int = 2
    prior_playbook_store_dir: str = ""
    skill_hub_dir: str = ""
    enable_wave_coach: bool = True
    specialist_coach_mode: bool = True
    include_specialist_catalog: bool = False
    enable_auto_root_backstep: bool = True
    require_skill_when_empty: bool = True
    coach_max_calls: int = 40
    coach_timeout_seconds: int = 600

    # Provenance & Seed List
    codebase_sha256: str = ""
    candidate_seeds: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.pipeline_mode not in VALID_PIPELINE_MODES:
            raise ValueError(
                f"Invalid pipeline_mode {self.pipeline_mode!r}; expected one of {sorted(VALID_PIPELINE_MODES)}"
            )
        if self.student_mode not in VALID_STUDENT_MODES:
            raise ValueError(
                f"Invalid student_mode {self.student_mode!r}; expected one of {sorted(VALID_STUDENT_MODES)}"
            )
        if self.call_head_mode not in VALID_CALL_HEAD_MODES:
            raise ValueError(
                f"Invalid call_head_mode {self.call_head_mode!r}; expected one of {sorted(VALID_CALL_HEAD_MODES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        return json_sha256(self.to_dict())

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["manifest_sha256"] = self.sha256()
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> RoundManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw.pop("manifest_sha256", None)
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)
