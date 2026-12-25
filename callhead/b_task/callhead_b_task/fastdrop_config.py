"""Configuration for the opt-in fastdrop rules; independent of legacy RuleConfig."""

import math
from dataclasses import dataclass

NEW_RULES = ("R-release-far", "R-fall")


@dataclass(frozen=True)
class FastDropConfig:
    held_version: str = "v6"
    held_steps: int = 5
    release_steps: int = 2
    release_distance: float = 0.12
    fall_speed: float = 0.4
    fall_distance: float = 0.12
    move_distance: float = 0.02

    def __post_init__(self):
        if self.held_version not in ("v5", "v6"):
            raise ValueError("held_version must be v5 or v6")
        for k in ("held_steps", "release_steps"):
            v = getattr(self, k)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{k} must be a positive integer")
        for k in ("release_distance", "fall_speed", "fall_distance", "move_distance"):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError(f"{k} must be finite and positive")
