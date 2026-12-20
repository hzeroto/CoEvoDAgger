"""Tier 1 Base Protocols (`ContextProvider`, `HeadScorer`) and KV-Cache-Aware Budget Observer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..core.sim_io import append_jsonl


@runtime_checkable
class ContextProvider(Protocol):
    """Team-extensible pluggable context provider for any of the 4 AutoRescue nodes."""

    name: str

    def build_context(self, state: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class HeadScorer(Protocol):
    """Team-extensible pluggable head scorer (`Call`, `Rewind`, or `Return`)."""

    name: str

    def score(self, observation: dict[str, Any]) -> dict[str, Any]: ...


class EffectiveTokenObserver:
    """KV-cache-aware budget tracker (`effective = uncached_in + 0.1*cached_in + 3.0*out`)."""

    def __init__(
        self,
        directory: str | Path,
        *,
        max_effective_tokens: int = 3_000_000,
        timeout_seconds: int = 3200,
    ) -> None:
        self.directory = Path(directory)
        self.max_effective_tokens = int(max_effective_tokens)
        self.timeout_seconds = int(timeout_seconds)

        self.total_tokens: int = 0
        self.uncached_input_tokens: int = 0
        self.cached_input_tokens: int = 0
        self.output_tokens: int = 0
        self.effective_tokens: int = 0
        self.turn_count: int = 0
        self.last_context_tokens: int = 0

        # Cumulative prior-thread counters for exact multi-thread episodic handoff accounting
        self._prior_total_tokens: int = 0
        self._prior_uncached_input_tokens: int = 0
        self._prior_cached_input_tokens: int = 0
        self._prior_output_tokens: int = 0
        self._cur_total_tokens: int = 0
        self._cur_uncached_input_tokens: int = 0
        self._cur_cached_input_tokens: int = 0
        self._cur_output_tokens: int = 0

        self.reason: str | None = None
        self.started: float | None = None
        self.deadline: float = float("inf")
        self.model_reroutes: list[Any] = []

    def begin_new_thread(self) -> None:
        """Roll active thread usage into cumulative prior totals before starting a fresh handoff thread."""
        self._prior_total_tokens += self._cur_total_tokens
        self._prior_uncached_input_tokens += self._cur_uncached_input_tokens
        self._prior_cached_input_tokens += self._cur_cached_input_tokens
        self._prior_output_tokens += self._cur_output_tokens
        self._cur_total_tokens = 0
        self._cur_uncached_input_tokens = 0
        self._cur_cached_input_tokens = 0
        self._cur_output_tokens = 0
        self.last_context_tokens = 0

    def start(self) -> None:
        if self.started is None:
            self.started = time.monotonic()
            self.deadline = self.started + self.timeout_seconds

    def stop(self, reason: str) -> None:
        if self.reason is None:
            self.reason = str(reason)

    def before_action(self) -> bool:
        if self.effective_tokens >= self.max_effective_tokens:
            self.stop("effective_token_budget")
        if time.monotonic() >= self.deadline:
            self.stop("wall_time_budget")
        return self.reason is None

    def observe_usage(self, usage: dict[str, Any]) -> None:
        tot = usage.get("total", {}) if isinstance(usage, dict) else {}
        total_raw = tot.get("totalTokens")
        if type(total_raw) is not int or total_raw < 0:
            self.stop("unrecognized_token_usage")
            raise ValueError(f"Unexpected teacher token usage payload: {usage!r}")
        inp = int(tot.get("inputTokens", 0) or 0)
        cac = int(tot.get("cachedInputTokens", 0) or 0)
        out = int(tot.get("outputTokens", 0) or 0)
        unc = max(0, inp - cac)
        last = usage.get("last", {}) if isinstance(usage, dict) else {}
        last_in = int(last.get("inputTokens", 0) or 0) if isinstance(last, dict) else 0
        if last_in > 0:
            self.last_context_tokens = last_in

        self.turn_count += 1
        self._cur_total_tokens = max(self._cur_total_tokens, total_raw)
        self._cur_cached_input_tokens = max(self._cur_cached_input_tokens, cac)
        self._cur_uncached_input_tokens = max(self._cur_uncached_input_tokens, unc)
        self._cur_output_tokens = max(self._cur_output_tokens, out)

        self.total_tokens = self._prior_total_tokens + self._cur_total_tokens
        self.cached_input_tokens = self._prior_cached_input_tokens + self._cur_cached_input_tokens
        self.uncached_input_tokens = self._prior_uncached_input_tokens + self._cur_uncached_input_tokens
        self.output_tokens = self._prior_output_tokens + self._cur_output_tokens
        self.effective_tokens = (
            self.uncached_input_tokens
            + int(round(0.1 * self.cached_input_tokens))
            + 3 * self.output_tokens
        )

        append_jsonl(
            self.directory / "usage.jsonl",
            {
                "turn": self.turn_count,
                "reported_at": time.time(),
                "effective_tokens": self.effective_tokens,
                "uncached_input_tokens": self.uncached_input_tokens,
                "cached_input_tokens": self.cached_input_tokens,
                "output_tokens": self.output_tokens,
                "last_context_tokens": self.last_context_tokens,
                "usage": usage,
            },
        )
        self.before_action()
