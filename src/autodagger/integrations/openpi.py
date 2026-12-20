"""Dependency-light contract for RoboCasa's official pi05 Human300 policy.

Inference uses upstream OpenPI; this module adapts RoboCasa observations,
actions, and chunk boundaries for closed-loop evaluation and data collection.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..types import Observation

STATE_FIELDS = (
    ("robot0_base_to_eef_pos", 3),
    ("robot0_base_to_eef_quat", 4),
    ("robot0_base_pos", 3),
    ("robot0_base_quat", 4),
    ("robot0_gripper_qpos", 2),
)
CAMERAS = {
    "observation/image": "robot0_agentview_left",
    "observation/wrist_image": "robot0_eye_in_hand",
    "observation/right_image": "robot0_agentview_right",
}


def robocasa_policy_input(observation: Observation) -> dict:
    """Match official Gym/client float32 state and vertical image flip.

    Images retain their native resolution; upstream ResizeImages applies the
    official 224x224 resize before tokenization. No camera is zero-filled.
    """
    prompt = observation.metadata.get("task_language")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("RoboCasa episode language is required")
    origin = observation.metadata.get("image_origin")
    if origin not in {"bottom_left", "top_left"}:
        raise ValueError("Explicit image origin is required")
    fields = []
    for key, size in STATE_FIELDS:
        value = np.asarray(observation.values[key], dtype=np.float32)
        if value.shape != (size,) or not np.all(np.isfinite(value)):
            raise ValueError(f"Expected finite {key} with shape {(size,)}")
        fields.append(value)
    result = {"observation/state": np.concatenate(fields), "prompt": prompt}
    for key, camera in CAMERAS.items():
        image = np.asarray(observation.rgb[camera])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected uint8 HWC RGB for {camera}")
        result[key] = (image[::-1] if origin == "bottom_left" else image).copy()
    return result


def policy_action_indices(env) -> np.ndarray:
    """Indices that read a native PandaOmron command in the policy's dataset order."""
    if len(env.robots) != 1 or type(env.robots[0].robot_model).__name__ != "PandaOmron":
        raise ValueError("Expected a single PandaOmron robot")
    controller = env.robots[0].composite_controller
    widths = {"right": 6, "right_gripper": 1, "base": 3, "torso": 1}
    if set(controller.part_controllers) != set(widths):
        raise ValueError("Unexpected PandaOmron controller parts")
    indices = []
    for part, width in widths.items():
        start, end = controller._action_split_indexes[part]
        if end - start != width or not 0 <= start < end <= 11:
            raise ValueError(f"Unexpected controller slice for {part}")
        indices.extend(range(start, end))
    if sorted(indices) != list(range(11)):
        raise ValueError("Controller slices overlap or leave unassigned native actions")
    return np.asarray([*indices, 11], dtype=np.intp)


def panda_omron_action(env, policy_action, *, clip_continuous=False):
    """Map dataset-order actions using the live composite-controller layout.

    Discrete gripper and mode use the official 0.5 threshold. Clipping is opt-in
    and reported; the official part controllers clip normalized continuous
    commands internally. Archives must store the bounded command actually sent.
    """
    action = np.asarray(policy_action, dtype=np.float64)
    if action.shape != (12,) or not np.all(np.isfinite(action)):
        raise ValueError("Expected a finite 12D RoboCasa policy action")
    low, high = (np.asarray(value) for value in env.action_spec)
    if low.shape != (12,) or not np.array_equal(low, -np.ones(12)):
        raise ValueError("Expected normalized 12D action limits")
    if not np.array_equal(high, np.ones(12)):
        raise ValueError("Expected normalized 12D action limits")
    native = np.empty(12, dtype=np.float64)
    order = policy_action_indices(env)
    native[order] = action
    native[order[6]] = -1.0 if action[6] < 0.5 else 1.0
    native[order[11]] = -1.0 if action[11] < 0.5 else 1.0
    bounded = np.clip(native, low, high)
    clipped = np.flatnonzero(native != bounded).tolist()
    if clipped and not clip_continuous:
        raise ValueError(f"Policy action outside declared bounds at native indices {clipped}")
    return bounded, {"unclipped_native_action": native, "clipped_native_indices": clipped}


def native_to_policy_action(action) -> np.ndarray:
    """Validate dataset-ordered Human300 targets, including -1/+1 channels.

    Continuous native commands are already normalized OSC deltas/velocities.
    They are not joint positions and must not receive an additional delta transform.
    """
    action = np.asarray(action)
    if action.shape != (12,) or not np.all(np.isfinite(action)):
        raise ValueError("Expected a finite native PandaOmron 12D action")
    if np.any(np.abs(action) > 1):
        raise ValueError("Native actions must be the bounded commands actually executed")
    if not np.all(np.isin(action[[6, 11]], [-1, 1])):
        raise ValueError("Expected discrete native gripper/base-mode channels at 6 and 11")
    return action.astype(np.float32, copy=True)


class StudentChunk:
    """Execute a short prefix, discarding unexecuted predictions on every reset."""

    def __init__(self, replan_steps=5, action_horizon=50):
        if not 1 <= replan_steps <= action_horizon:
            raise ValueError("Expected 1 <= replan_steps <= action_horizon")
        self.replan_steps = replan_steps
        self.action_horizon = action_horizon
        self.pending = deque()
        self.reset()

    def reset(self):
        self.pending.clear()

    def load(self, actions, call_id):
        actions = np.asarray(actions)
        if self.pending:
            raise RuntimeError("Cannot replace a partly executed chunk; reset at handover")
        if actions.shape != (self.action_horizon, 12) or not np.all(np.isfinite(actions)):
            raise ValueError(f"Expected finite action chunk {(self.action_horizon, 12)}")
        self.pending.extend(
            (action.copy(), call_id, index)
            for index, action in enumerate(actions[: self.replan_steps])
        )

    def pop(self):
        return self.pending.popleft()


class _LocalOpenPIClient:
    """Official msgpack protocol with bounded localhost connection/read times."""

    def __init__(self, port):
        import websockets.sync.client
        from openpi_client import msgpack_numpy

        self.codec = msgpack_numpy
        self.packer = msgpack_numpy.Packer()
        self.connection = websockets.sync.client.connect(
            f"ws://127.0.0.1:{port}",
            compression=None,
            max_size=None,
            open_timeout=10,
            ping_interval=120,
            ping_timeout=180,
        )
        try:
            self.metadata = self.codec.unpackb(self.connection.recv(timeout=10))
        except BaseException:
            self.connection.close()
            raise

    def get_server_metadata(self):
        return self.metadata

    def infer(self, observation):
        from websockets.exceptions import ConnectionClosed

        try:
            self.connection.send(self.packer.pack(observation))
            response = self.connection.recv(timeout=180)
        except (OSError, TimeoutError, ConnectionClosed) as exc:
            raise RuntimeError("Student connection failed or timed out") from exc
        if isinstance(response, str):
            raise RuntimeError(f"Student inference failed: {response}")
        return self.codec.unpackb(response)

    def close(self):
        self.connection.close()
