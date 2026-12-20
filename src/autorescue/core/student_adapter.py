"""OpenPI pi0.5 Student VLA adapter for closed-loop failure monitoring and handback."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from .sim_io import ensure_upstream_autodagger_on_path, open_pi05_client

_OPENPI_LOCK = threading.Lock()
VALID_STUDENT_MODES: frozenset[str] = frozenset({"openpi"})
DEFAULT_ROLLOUT_NOISE_OFFSET: int = 100_000
DEFAULT_RETURN_SAMPLE_SEED: int = 42_000


@dataclass(frozen=True)
class StudentAdapterConfig:
    """Configuration for the OpenPI pi0.5 Student VLA endpoint."""

    mode: str = "openpi"
    openpi_port: int | None = 8765
    replan: int = 16

    def __post_init__(self) -> None:
        if self.mode not in VALID_STUDENT_MODES:
            raise ValueError(
                f"Invalid student mode {self.mode!r}; expected one of {sorted(VALID_STUDENT_MODES)}"
            )

    def is_available(self) -> bool:
        return self.openpi_port is not None

    def policy_version_label(self) -> str:
        return "openpi-pi05"

    @classmethod
    def from_manifest(
        cls,
        manifest: Any,
        *,
        openpi_port_override: int | None = None,
    ) -> StudentAdapterConfig:
        port = (
            openpi_port_override
            if openpi_port_override is not None
            else getattr(manifest, "openpi_port", 8765)
        )
        return cls(
            mode="openpi",
            openpi_port=int(port) if port is not None else None,
        )


class StudentRolloutHandle:
    """Context-managed closed-loop student rollout session (`CallHead` or `ReturnHead`)."""

    def __init__(
        self,
        config: StudentAdapterConfig,
        backend: Any,
        *,
        seed: int,
        task: str,
        instruction: str | None = None,
        start_step: int = 0,
        prefix_views: list[list[np.ndarray]] | None = None,
        episode_index: int = 0,
        openpi_client_factory: Any = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.seed = int(seed)
        self.task = str(task)
        self.start_step = max(0, int(start_step))
        self.episode_index = int(episode_index)
        self._closed = False
        self._openpi_calls: int = 0

        if config.openpi_port is None:
            raise RuntimeError("`openpi_port` is None; cannot open OpenPI student rollout")
        ensure_upstream_autodagger_on_path()
        from autodagger.integrations.openpi import (
            StudentChunk,
            panda_omron_action,
            robocasa_policy_input,
        )

        factory = openpi_client_factory or open_pi05_client
        self._openpi_client: Any = factory(int(config.openpi_port))
        self._openpi_chunk: Any = StudentChunk(replan_steps=int(config.replan), action_horizon=50)
        self._openpi_rng = np.random.Generator(
            np.random.PCG64(DEFAULT_ROLLOUT_NOISE_OFFSET + self.seed * 100 + self.start_step)
        )
        self._robocasa_policy_input_fn: Any = robocasa_policy_input
        self._panda_omron_action_fn: Any = panda_omron_action

    def next_action(
        self,
        backend: Any | None = None,
        *,
        compute_k_std: bool = False,
        return_siglip_grid: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Query the Student VLA for the next 20 Hz native 12D action."""
        b = backend if backend is not None else self.backend
        cur_k_std: float | None = None
        is_decision_point = not self._openpi_chunk.pending
        pi05_request: dict[str, Any] | None = None
        siglip_grid_fp16: np.ndarray | None = None
        remaining_native_actions: np.ndarray | None = None
        if is_decision_point:
            obs = b.observe()
            if isinstance(getattr(obs, "metadata", None), dict) and obs.metadata.get("image_origin") is None:
                obs.metadata["image_origin"] = "top_left"
            req = self._robocasa_policy_input_fn(obs)
            pi05_request = req
            n1 = self._openpi_rng.standard_normal((50, 32), dtype=np.float32)
            infer_req: dict[str, Any] = {**req, "_autodagger_noise": n1}
            if return_siglip_grid:
                infer_req["_return_siglip_grid"] = True
            with _OPENPI_LOCK:
                r1 = self._openpi_client.infer(infer_req)
                if compute_k_std:
                    n2 = self._openpi_rng.standard_normal((50, 32), dtype=np.float32)
                    r2 = self._openpi_client.infer({**req, "_autodagger_noise": n2})
                    a1 = np.asarray(r1["actions"], dtype=np.float64)[:16, :3]
                    a2 = np.asarray(r2["actions"], dtype=np.float64)[:16, :3]
                    cur_k_std = round(float(np.mean(np.std(np.stack([a1, a2], axis=0), axis=0))), 5)
            acts_arr = np.asarray(r1["actions"], dtype=np.float64)
            if return_siglip_grid:
                raw_grid = r1.get("siglip_grid_fp16")
                if raw_grid is not None:
                    siglip_grid_fp16 = np.asarray(raw_grid, dtype=np.float16)
                q_len = min(16, len(acts_arr))
                if q_len > 0:
                    remaining_native_actions = np.stack(
                        [
                            np.asarray(
                                self._panda_omron_action_fn(b.env, acts_arr[qi], clip_continuous=True)[0],
                                dtype=np.float32,
                            )
                            for qi in range(q_len)
                        ],
                        axis=0,
                    )
            self._openpi_chunk.load(acts_arr, self._openpi_calls)
            self._openpi_calls += 1
        pred, _, _ = self._openpi_chunk.pop()
        act_arr, conv = self._panda_omron_action_fn(b.env, pred, clip_continuous=True)
        return np.asarray(act_arr, dtype=np.float64), {
            "student_mode": "openpi",
            "k_std": cur_k_std,
            "conversion": conv,
            "is_decision_point": is_decision_point,
            "pi05_request": pi05_request,
            "siglip_grid_fp16": siglip_grid_fp16,
            "remaining_native_actions": remaining_native_actions,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._openpi_client is not None:
            try:
                self._openpi_client.close()
            except Exception:
                pass
            self._openpi_client = None

    def __enter__(self) -> StudentRolloutHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class StudentAdapter:
    """Factory for OpenPI pi0.5 health checks, lookahead chunk sampling, and closed-loop rollouts."""

    def __init__(self, config: StudentAdapterConfig, *, openpi_client_factory: Any = None) -> None:
        self.config = config
        self.openpi_client_factory = openpi_client_factory

    def validate_health(self, *, timeout: float = 5.0) -> dict[str, Any]:
        """Verify OpenPI pi0.5 server readiness."""
        if self.config.openpi_port is None:
            return {"ok": False, "mode": "openpi", "reason": "openpi_port is None"}
        factory = self.openpi_client_factory or open_pi05_client
        client = factory(int(self.config.openpi_port))
        try:
            return {"ok": True, "mode": "openpi", "openpi_port": int(self.config.openpi_port)}
        finally:
            client.close()

    def sample_k_chunks(
        self,
        backend: Any,
        *,
        k: int = 4,
        seed_base: int = DEFAULT_RETURN_SAMPLE_SEED,
        task: str = "",
        prefix_views: list[list[np.ndarray]] | None = None,
        current_step: int = 0,
    ) -> dict[str, Any]:
        """Sample `k` lookahead 50x12 action chunks at the current anchor without stepping the simulator."""
        n_draws = max(1, int(k))
        if self.config.openpi_port is None:
            raise RuntimeError("`openpi_port` is None; cannot sample OpenPI return chunks")
        ensure_upstream_autodagger_on_path()
        from autodagger.integrations.openpi import robocasa_policy_input

        obs = backend.observe()
        if isinstance(getattr(obs, "metadata", None), dict) and obs.metadata.get("image_origin") is None:
            obs.metadata["image_origin"] = "top_left"
        req = robocasa_policy_input(obs)
        rng = np.random.Generator(np.random.PCG64(int(seed_base)))
        factory = self.openpi_client_factory or open_pi05_client
        client = factory(int(self.config.openpi_port))
        try:
            chunks = []
            for _ in range(n_draws):
                noise = rng.standard_normal((50, 32), dtype=np.float32)
                with _OPENPI_LOCK:
                    resp = client.infer({**req, "_autodagger_noise": noise})
                chunks.append(np.asarray(resp["actions"], dtype=np.float64))
            student_k = np.stack(chunks, axis=0)
        finally:
            client.close()
        k_std = (
            round(float(np.mean(np.std(student_k[:, :16, :3], axis=0))), 5)
            if n_draws > 1
            else 0.0
        )
        return {
            "student_mode": "openpi",
            "chunks": student_k,
            "k_std": k_std,
        }

    def open_rollout(
        self,
        backend: Any,
        *,
        seed: int,
        task: str,
        instruction: str | None = None,
        start_step: int = 0,
        prefix_views: list[list[np.ndarray]] | None = None,
        episode_index: int = 0,
    ) -> StudentRolloutHandle:
        return StudentRolloutHandle(
            self.config,
            backend,
            seed=seed,
            task=task,
            instruction=instruction,
            start_step=start_step,
            prefix_views=prefix_views,
            episode_index=episode_index,
            openpi_client_factory=self.openpi_client_factory,
        )
