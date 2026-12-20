from __future__ import annotations

import hashlib
import importlib
import json
import random
import threading
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..types import Observation, StepResult

_RNG_LOCK = threading.RLock()


def create_robocasa(*, seed: int, **kwargs):
    """Construct a raw RoboCasa environment without external Gym wrappers."""
    import robocasa  # noqa: F401
    from robocasa.utils.env_utils import create_env

    return create_env(seed=seed, **kwargs)


class RoboSuiteBackend:
    """Restore by deterministic prefix replay, then verify physics and observed state.

    Replay reconstructs task/controller history instead of guessing which Python
    fields a particular RoboSuite controller requires. Fast arbitrary snapshots
    are deliberately not advertised for this backend.
    """

    restore_mode = "verified_prefix_replay"
    ACTION_BOUNDS = ("strict", "controller")

    def __init__(
        self, factory: str, factory_kwargs: dict | None = None, action_bounds: str = "strict"
    ):
        module, separator, attribute = factory.partition(":")
        if not separator or not module or not attribute:
            raise ValueError("factory must have the form package.module:function")
        if action_bounds not in self.ACTION_BOUNDS:
            raise ValueError(f"action_bounds must be one of {self.ACTION_BOUNDS}")
        self.factory = factory
        self.factory_kwargs = dict(factory_kwargs or {})
        # "strict" rejects commands outside action_spec. "controller" passes finite
        # commands through unchanged, as RoboCasa's Gym wrapper does. Each part
        # controller then bounds them in its own frame; the mobile base rotates the
        # raw command before clipping, so pre-clipping would change base motion.
        self.action_bounds = action_bounds
        config = {"factory": factory, "factory_kwargs": self.factory_kwargs}
        if action_bounds != "strict":
            # Omitted when strict so existing archives keep their spec and fingerprint.
            config["action_bounds"] = action_bounds
        self.spec = {"kind": "robosuite", "config": config}
        self.env = None
        self.steps = 0
        self.seed = 0
        self._last_obs: dict[str, Any] = {}
        self.last_raw_result = None
        self._np_rng = np.random.RandomState(0).get_state()
        self._py_rng = random.Random(0).getstate()

    @contextmanager
    def _rng(self):
        # RoboSuite releases can use process-global RNGs during reset/step.
        # Keep branch construction from perturbing another env in this process.
        with _RNG_LOCK:
            outside_np, outside_py = np.random.get_state(), random.getstate()
            np.random.set_state(self._np_rng)
            random.setstate(self._py_rng)
            try:
                yield
            finally:
                self._np_rng, self._py_rng = np.random.get_state(), random.getstate()
                np.random.set_state(outside_np)
                random.setstate(outside_py)

    def reset(self, seed: int):
        self.close()
        self.seed = int(seed)
        self._np_rng = np.random.RandomState(seed).get_state()
        self._py_rng = random.Random(seed).getstate()
        module, _, attribute = self.factory.partition(":")
        factory = getattr(importlib.import_module(module), attribute)
        kwargs = {**self.factory_kwargs, "seed": seed}
        with self._rng():
            self.env = factory(**kwargs)
            raw = self.env.reset()
        self._last_obs = raw[0] if isinstance(raw, tuple) else raw
        self.steps = 0
        return self.observe()

    def fingerprint(self):
        if self.env is None:
            raise RuntimeError("Reset the environment first")
        import mujoco

        model = getattr(self.env.sim.model, "_model", self.env.sim.model)
        # mj_saveLastXML changes mesh content_type attributes after MuJoCo's
        # asset cache warms up. Hash the complete compiled model instead: MJB
        # includes mesh/texture data and dynamics, not just their file paths.
        binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=binary)
        payload = (
            f"robosuite_mjb_v1\n{mujoco.__version__}\n{json.dumps(self.spec, sort_keys=True)}\n"
        )
        digest = hashlib.sha256(payload.encode())
        digest.update(binary)
        return "mjb-v1:" + digest.hexdigest()

    def observe(self):
        rgb, values = {}, {}
        for key, value in self._last_obs.items():
            array = np.asarray(value)
            if key.endswith("_image") and array.ndim == 3 and array.shape[-1] == 3:
                rgb[key.removesuffix("_image")] = array.astype(np.uint8, copy=True)
            elif array.dtype.kind in "biuf":
                values[key] = array.copy()
        language = None
        if hasattr(self.env, "get_ep_meta"):
            language = self.env.get_ep_meta().get("lang")
        return Observation(
            rgb,
            values,
            {
                "image_origin": "bottom_left",
                "action_space": "native_robosuite",
                "action_low": np.asarray(self.env.action_spec[0]).tolist(),
                "action_high": np.asarray(self.env.action_spec[1]).tolist(),
                "action_semantics": "Requires task/controller documentation; bounds alone do not specify units or normalization.",
                "task": str(self.factory_kwargs.get("env_name", "robosuite")),
                "task_language": language,
            },
        )

    def snapshot(self):
        if self.env is None:
            raise RuntimeError("Reset the environment first")
        import mujoco

        sim = self.env.sim
        model = getattr(sim.model, "_model", sim.model)
        data = getattr(sim.data, "_data", sim.data)
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(model, state_spec))
        mujoco.mj_getState(model, data, state, state_spec)
        return {"integration": state, "control_step": np.array(self.steps)}

    def step(self, action):
        if self.env is None:
            raise RuntimeError("Reset the environment first")
        action = np.asarray(action)
        low, high = self.env.action_spec
        if action.shape != np.shape(low) or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected finite action shape {np.shape(low)}, got {action.shape}")
        if self.action_bounds == "strict" and (np.any(action < low) or np.any(action > high)):
            raise ValueError("Action outside the environment's declared action_spec")
        with self._rng():
            raw = self.env.step(action)
        self.last_raw_result = raw
        if len(raw) == 4:
            self._last_obs, reward, done, info = raw
            terminated, truncated = bool(done), False
        else:
            self._last_obs, reward, terminated, truncated, info = raw
        self.steps += 1
        return StepResult(
            self.observe(),
            float(reward),
            bool(terminated),
            bool(truncated),
            self.verify(),
            {"environment_info_keys": sorted(info)},
        )

    def verify(self):
        if self.env is None or not hasattr(self.env, "_check_success"):
            raise RuntimeError("Raw environment must provide _check_success()")
        with self._rng():
            result = self.env._check_success()
        if not isinstance(result, (bool, np.bool_)):
            raise TypeError(
                "_check_success must return a boolean; adapt multi-component tasks explicitly"
            )
        return bool(result)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
