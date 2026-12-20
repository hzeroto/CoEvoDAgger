from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class Observation:
    """RGB images and numeric signals at one control boundary, before the next action."""

    rgb: dict[str, np.ndarray]
    values: dict[str, np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    success: bool
    info: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    spec: dict[str, Any]
    restore_mode: str

    def reset(self, seed: int) -> Observation: ...
    def observe(self) -> Observation: ...
    def step(self, action: np.ndarray) -> StepResult: ...
    def snapshot(self) -> dict[str, np.ndarray]: ...
    def fingerprint(self) -> str: ...
    def verify(self) -> bool: ...
    def close(self) -> None: ...
