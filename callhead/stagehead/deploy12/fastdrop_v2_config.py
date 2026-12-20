"""Opt-in short release window, with parameters selected per task on val A."""
import math
from dataclasses import dataclass

V2_RULE = 'R-release-v2'
GUARDS = ('any', 'resting', 'offsource', 'tilt', 'rel_v', 'co_move', 'eef_obj')


@dataclass(frozen=True)
class ReleaseV2Config:
    held_version: str = 'v5'
    held_steps: int = 5
    move_distance: float = .02
    release_steps: int = 3
    distance: float = .03
    guard: str = 'offsource'
    threshold: float | None = 0.

    def __post_init__(self):
        if self.held_version not in ('v5', 'v6'):
            raise ValueError('held_version must be v5 or v6')
        for key in ('held_steps', 'release_steps'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.release_steps > 4:
            raise ValueError('release_steps must be <= 4 (fixed causal window)')
        for key in ('move_distance', 'distance'):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f'{key} must be finite')
        if self.move_distance < 0 or (self.distance < 0 and self.distance != -1):
            raise ValueError('move_distance >= 0; distance >= 0 or -1 (no distance cutoff)')
        if self.guard not in GUARDS:
            raise ValueError('Unknown release guard')
        if self.guard == 'any':
            if self.threshold is not None:
                raise ValueError('any guard requires threshold=None')
        elif self.threshold is None or isinstance(self.threshold, bool) or not math.isfinite(self.threshold):
            raise ValueError('guard threshold must be finite')
        elif self.guard in ('resting', 'offsource') and self.threshold != (1 if self.guard == 'resting' else 0):
            raise ValueError('resting requires 1; offsource requires 0')


def task_configs(config):
    if set(config) - {'tasks'}:
        raise ValueError('fastdrop_v2 accepts only tasks')
    return {task: ReleaseV2Config(**value) for task, value in config.get('tasks', {}).items()}
