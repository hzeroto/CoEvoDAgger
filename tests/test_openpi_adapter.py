from types import SimpleNamespace

import numpy as np
import pytest

from autodagger.integrations.openpi import (
    CAMERAS,
    STATE_FIELDS,
    StudentChunk,
    native_to_policy_action,
    panda_omron_action,
    robocasa_policy_input,
)
from autodagger.types import Observation


def observation():
    return Observation(
        {camera: np.arange(18, dtype=np.uint8).reshape(2, 3, 3) for camera in CAMERAS.values()},
        {name: np.arange(size, dtype=np.float64) for name, size in STATE_FIELDS},
        {"image_origin": "bottom_left", "task_language": "Open the right drawer."},
    )


def test_policy_inputs_preserve_source_and_require_all_three_cameras():
    source = observation()
    packed = robocasa_policy_input(source)
    np.testing.assert_array_equal(
        packed["observation/image"][0], source.rgb[CAMERAS["observation/image"]][-1]
    )
    assert packed["observation/state"].shape == (16,)
    assert packed["observation/state"].dtype == np.float32
    packed["observation/image"][:] = 0
    assert source.rgb[CAMERAS["observation/image"]].max() == 17
    del source.rgb["robot0_agentview_right"]
    with pytest.raises(KeyError):
        robocasa_policy_input(source)


@pytest.mark.parametrize("missing", ["task_language", "image_origin"])
def test_policy_requires_explicit_language_and_image_origin(missing):
    source = observation()
    del source.metadata[missing]
    with pytest.raises(ValueError):
        robocasa_policy_input(source)


def test_policy_rejects_invalid_proprioception():
    source = observation()
    source.values["robot0_base_to_eef_quat"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        robocasa_policy_input(source)


def env_with_reordered_parts():
    # Deliberately unlike the common native layout: catch fixed-index packing.
    model = type("PandaOmron", (), {})()
    slices = {"base": (0, 3), "torso": (3, 4), "right_gripper": (4, 5), "right": (5, 11)}
    cc = SimpleNamespace(part_controllers=dict.fromkeys(slices), _action_split_indexes=slices)
    return SimpleNamespace(
        robots=[SimpleNamespace(robot_model=model, composite_controller=cc)],
        action_spec=(-np.ones(12), np.ones(12)),
    )


def test_live_controller_order_discrete_threshold_and_explicit_clipping():
    env = env_with_reordered_parts()
    action = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.499, -0.2, -0.3, -0.4, -0.5, 0.5])
    native, conversion = panda_omron_action(env, action)
    np.testing.assert_array_equal(
        native, [-0.2, -0.3, -0.4, -0.5, -1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1]
    )
    assert conversion["clipped_native_indices"] == []
    action[0] = 2.0
    with pytest.raises(ValueError, match="outside"):
        panda_omron_action(env, action)
    native, conversion = panda_omron_action(env, action, clip_continuous=True)
    assert native[5] == 1
    assert conversion["unclipped_native_action"][5] == 2
    assert conversion["clipped_native_indices"] == [5]


def test_chunk_handover_discards_stale_predictions_and_keeps_provenance():
    chunk = StudentChunk(replan_steps=5)
    actions = np.ones((50, 12))
    chunk.load(actions, 7)
    assert chunk.pop()[1:] == (7, 0)
    with pytest.raises(RuntimeError):
        chunk.load(actions * 2, 8)
    chunk.reset()
    chunk.load(actions * 2, 8)
    action, call_id, index = chunk.pop()
    np.testing.assert_array_equal(action, np.full(12, 2))
    assert (call_id, index) == (8, 0)
    assert len(chunk.pending) == 4
    chunk.reset()
    with pytest.raises(ValueError, match="finite action chunk"):
        chunk.load(np.full((50, 12), np.nan), 9)


def test_action_rejects_changed_controller_layout():
    env = env_with_reordered_parts()
    env.robots[0].composite_controller._action_split_indexes["torso"] = (2, 3)
    with pytest.raises(ValueError, match="overlap"):
        panda_omron_action(env, np.zeros(12))


def test_native_actions_preserve_human300_targets_including_discrete_channels():
    action = np.linspace(-0.8, 0.8, 12)
    action[[6, 11]] = [-1, 1]
    converted = native_to_policy_action(action)
    np.testing.assert_array_equal(converted[[6, 11]], [-1, 1])
    np.testing.assert_allclose(converted[:6], action[:6], atol=1e-7)
    assert action[6] == -1
    for invalid in (np.zeros(12), np.full(12, np.nan), np.ones(7), np.full(12, 2)):
        with pytest.raises(ValueError):
            native_to_policy_action(invalid)


def test_cotrain_records_one_step_per_action(tmp_path, monkeypatch):
    from autorescue.core import sim_io
    from autorescue.sft import cache_builder
    from autorescue.sft.dataset import discover_clean_bank_records

    class Backend:
        def __init__(self):
            self.env = env_with_reordered_parts()
            self.actions = []
            self.closed = False

        def snapshot(self):
            return {"integration": np.array([len(self.actions)], dtype=np.float64)}

        def observe(self):
            return observation()

        def step(self, action):
            self.actions.append(action)
            return SimpleNamespace(success=self.verify(), terminated=False, truncated=False)

        def verify(self):
            return len(self.actions) == 2

        def close(self):
            self.closed = True

    class Client:
        closed = False
        model = "G0"

        def get_server_metadata(self):
            return {"delta_npz": self.model}

        def infer(self, request):
            assert request["observation/state"].shape == (16,)
            chunk = np.zeros((50, 12))
            chunk[:, 0] = 0.25
            chunk[:, 7] = -0.75
            return {"actions": chunk}

        def close(self):
            self.closed = True

    def inspect_bank(dirs, out, **kwargs):
        records = discover_clean_bank_records(dirs, bank_subdir=kwargs["bank_subdir"])
        assert len(records) == 1 and records[0]["is_cotrain"]
        with np.load(records[0]["trajectory_npz"]) as saved:
            np.testing.assert_array_equal(saved["actions"], backend.actions)
            np.testing.assert_array_equal(saved["integration"][:, 0], [0, 1, 2])
            np.testing.assert_array_equal(saved["success"], [False, True])
        replay = Backend()
        monkeypatch.setattr(sim_io, "load_initial_bundle", lambda path: (replay, {}))
        raw = tmp_path / "episode.raw.npz"
        cache_builder.replay_raw_one_episode({
            **records[0], "initial_dir": tmp_path, "raw_npz": raw, "out_npz": tmp_path / "episode.npz"
        })
        assert len(replay.actions) == 2 and replay.closed
        with np.load(raw) as data:
            np.testing.assert_array_equal(data["step_segments"], ["COTRAIN", "COTRAIN"])
            np.testing.assert_array_equal(
                data["raw_policy_actions"][:, [0, 6, 7, 11]], [[0.25, -1, -0.75, -1]] * 2
            )
        return {"records": records}

    backend, client = Backend(), Client()
    monkeypatch.setattr(sim_io, "require_numerical_environment", lambda: None)
    monkeypatch.setattr(sim_io, "ensure_initial_bundle", lambda *a, **kw: None)
    monkeypatch.setattr(sim_io, "load_initial_bundle", lambda path: (backend, {}))
    monkeypatch.setattr(sim_io, "open_pi05_client", lambda port: client)
    monkeypatch.setattr(cache_builder, "materialize_clean_banks_to_cache", inspect_bank)
    result = cache_builder.collect_cotrain_cache(["CloseBlenderLid"], [0], tmp_path)
    assert result["collected_per_task"] == {"CloseBlenderLid": 1}
    assert len(backend.actions) == 2 and backend.closed and client.closed
    client.model = "fine_tuned.npz"
    with pytest.raises(ValueError, match="G0"):
        cache_builder.collect_cotrain_cache(["CloseBlenderLid"], [1], tmp_path)
