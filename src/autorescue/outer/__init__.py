"""CoEvoDAgger Outer Loop — RoundManifest, and Contrastive Reflective Coach."""

from .round_manifest import VALID_PIPELINE_MODES, RoundManifest
from .wave_coach import (
    SPECIALIST_SKILL_COACH_GUIDE,
    WaveCoachTools,
    resolve_coach_dry_runs_dir,
    resolve_coach_run_dir,
    run_adaptive_coach,
    run_post_wave_coach,
)

__all__ = [
    "SPECIALIST_SKILL_COACH_GUIDE",
    "RoundManifest",
    "VALID_PIPELINE_MODES",
    "WaveCoachTools",
    "resolve_coach_dry_runs_dir",
    "resolve_coach_run_dir",
    "run_adaptive_coach",
    "run_post_wave_coach",
]
