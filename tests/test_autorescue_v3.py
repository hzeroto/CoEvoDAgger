"""Regression tests for recovery, replay and skill learning."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from autorescue import AutoRescueService, InnerLoopStore, RewindTree, RoundManifest
from autorescue.core.linter import (
    assert_no_privileged_leak,
    compute_codebase_sha256,
    validate_non_privileged_python,
)
from autorescue.core.sim_io import make_full_snapshot, new_trace
from autorescue.harness import build_autorescue_task_prompt, png_image_content
from autorescue.nodes.call_head import (
    CallHeadStageInfo,
    OrthogonalDualSentinel,
    render_5frame_filmstrip,
    select_5_key_frames,
)
from autorescue.nodes.rescue_node import (
    COMPRESSED_BASE_PRIMITIVES_PY,
    build_autorescue_skill_bundle,
    compose_stage_program,
)
from autorescue.nodes.return_head import (
    compute_6d_vla_trajectory_stats,
    evaluate_return_readiness,
    render_6d_handback_card,
)
from autorescue.nodes.rewind_head import TrajectoryCleanlinessScorer
from autorescue.outer.wave_coach import run_post_wave_coach


# ---------------------------------------------------------------------------
# Upstream `autodagger.agent.function_output` replica for exact wire-format test
# ---------------------------------------------------------------------------
def upstream_function_output(result: dict[str, Any]) -> list[dict[str, Any]]:
    summary = dict(result)
    images = []
    if isinstance(summary.get("data"), dict):
        summary["data"] = dict(summary["data"])
        images = summary["data"].pop("content", [])
    return [{"type": "input_text", "text": json.dumps(summary, ensure_ascii=False)}, *images]


# ---------------------------------------------------------------------------
# 1. AST Firewall & Non-Privileged Guard
# ---------------------------------------------------------------------------
def test_linter_accepts_base_primitives_and_rejects_privileged_access() -> None:
    validate_non_privileged_python(COMPRESSED_BASE_PRIMITIVES_PY)
    composed, reused = compose_stage_program(
        "st = gripper_state()\nresult = {'open': st['finger_opening_m'], 'ok': verify()}\n"
    )
    assert reused == []
    validate_non_privileged_python(composed)

    for bad_code in (
        "import os\nx = 1\n",
        "from math import sin\nx = sin(1.0)\n",
        "x = sim.data.body_xpos[0]\n",
        "x = env.get_knobs_state()\n",
        "x = ().__class__\n",
    ):
        with pytest.raises(ValueError):
            validate_non_privileged_python(bad_code)

    with pytest.raises(AssertionError):
        assert_no_privileged_leak({"ok": True, "nested": [{"target_pos_world": [0.1, 0.2, 0.8]}]})

    sha = compute_codebase_sha256()
    assert len(sha) == 64


# ---------------------------------------------------------------------------
# 2. Vision Wire Contract
# ---------------------------------------------------------------------------
def test_vision_wire_format_extracts_images_with_zero_base64_in_json_text() -> None:
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[30:90, 40:100] = (40, 220, 120)
    wire_reply = {
        "ok": True,
        "data": {
            "active_anchor_id": "S_0",
            "s0_step": 64,
            "content": png_image_content(rgb, "robot0_agentview_left"),
        },
    }
    items = upstream_function_output(wire_reply)
    json_text = items[0]["text"]
    assert "data:image/png;base64," not in json_text
    assert len(json_text.encode("utf-8")) < 512

    img_items = [it for it in items[1:] if it.get("type") == "input_image"]
    assert len(img_items) == 1
    assert img_items[0]["image_url"].startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# 3. RewindTree Interleaved `[ROOT -> TEACHER -> VLA -> TEACHER]` & Substep Slicing
# ---------------------------------------------------------------------------
def test_rewind_tree_interleaved_segments_and_substep_weights() -> None:
    tree = RewindTree(
        subslice_every_steps=20,
        rescue_loss_weight=3.0,
        handback_transition_steps=16,
    )
    prefix = [np.full(12, 0.1) for _ in range(32)]
    tree.init_root({"step": 32}, fork_step=32, student_prefix_actions=prefix, progress_score=0.30)

    # Attempt 1: 45 steps -> slice at `tau_1` (+20 steps) via COMMIT_SUBSTEP
    acts_1 = [np.full(12, 0.2) for _ in range(45)]
    states_1 = [{"step": 32 + i + 1} if (i + 1) in (20, 40, 45) else {} for i in range(45)]
    progs_1 = [0.65 if (i + 1) == 20 else 0.40 for i in range(45)]
    rgb_dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    tree.record_attempt_trace(
        step_actions=acts_1,
        step_states=states_1,
        step_progress=progs_1,
        step_opening_m=[0.04] * 45,
        step_rgb_side=[rgb_dummy if (i + 1) in (20, 40, 45) else None for i in range(45)],
        start_rgb_side=rgb_dummy,
    )
    strip = tree.render_attempt_strip()
    assert strip is not None and strip.ndim == 3

    res_sub = tree.apply_memory_op("COMMIT_SUBSTEP", target_ref="tau_1", checkpoint_tag="grasp_ok")
    assert res_sub["active_anchor_id"] == "S_1"
    assert res_sub["kept_steps"] == 20
    assert res_sub["discarded_tail_steps"] == 25

    # Poisoned branch S_2 committed then popped via REWIND_TO S_1
    tree.record_attempt_trace(
        step_actions=[np.full(12, 0.9) for _ in range(10)],
        step_states=[{}] * 9 + [{"step": 62}],
        step_progress=[0.20] * 10,
    )
    res_bad = tree.apply_memory_op("COMMIT_END", checkpoint_tag="bad_branch")
    assert res_bad["active_anchor_id"] == "S_2"

    res_rew = tree.apply_memory_op("REWIND_TO", target_ref="S_1", checkpoint_tag="pop_bad")
    assert res_rew["active_anchor_id"] == "S_1"
    assert res_rew["popped_poisoned_anchors"] == ["S_2"]
    assert tree.nodes["S_2"].abandoned is True

    # Multi-Cycle VLA segment (+24 steps) -> 16 steps get 3.0 weight, remaining 8 steps get 1.0!
    vla_acts = [np.full(12, 0.3) for _ in range(24)]
    res_vla = tree.commit_vla_segment(
        sim_state={"step": 76},
        vla_actions=vla_acts,
        progress_score=0.78,
        opening_m=0.035,
    )
    assert res_vla["active_anchor_id"] == "S_3"

    # Final Teacher completion (+12 steps) -> all 12 steps get 3.0 weight
    tree.record_attempt_trace(
        step_actions=[np.full(12, 0.4) for _ in range(12)],
        step_states=[{}] * 11 + [{"step": 88}],
        step_progress=[1.0] * 12,
    )
    res_fin = tree.apply_memory_op("COMMIT_END", checkpoint_tag="done")
    assert res_fin["active_anchor_id"] == "S_4"

    win = tree.export_winning_trunk()
    assert win.anchor_chain == ["S_0", "S_1", "S_3", "S_4"]
    assert win.segment_kinds == ["ROOT", "TEACHER", "VLA", "TEACHER"]
    assert win.student_prefix_steps == 32
    assert win.teacher_trunk_steps == 20 + 12
    assert win.vla_handback_steps == 24
    assert win.actions.shape == (88, 12)

    expected_weights = np.array(
        [1.0] * 32 + [3.0] * 20 + [3.0] * 16 + [1.0] * 8 + [3.0] * 12,
        dtype=np.float32,
    )
    assert np.array_equal(win.sft_weights, expected_weights)


# ---------------------------------------------------------------------------
# 4. Call Head, Rewind Head, & Return Head Scorers
# ---------------------------------------------------------------------------
def test_call_rewind_return_heads() -> None:
    # Call Head sentinel triggers on progress cliff + k_std spike
    sentinel = OrthogonalDualSentinel(warmup_steps=16, cooldown_steps=16)
    d0 = sentinel.update(
        step=16,
        progress_score=0.55,
        k_std=0.02,
        eef_pos=np.array([0.0, 0.0, 0.9]),
        opening_m=0.07,
        fingers_stopped=False,
        commanded_close=False,
    )
    assert not d0.should_wake_teacher
    d1 = sentinel.update(
        step=32,
        progress_score=0.35,
        k_std=0.075,
        eef_pos=np.array([0.0, 0.0, 0.9]),
        opening_m=0.001,
        fingers_stopped=True,
        commanded_close=True,
    )
    assert d1.should_wake_teacher
    assert any("k_std_spike" in r for r in d1.reasons)
    assert any("progress_cliff" in r for r in d1.reasons)
    assert d1.peak_anchor_step == 16

    # Anti-hair-trigger guard: default warmup=64 blocks t=32 wakeup, and isolated 1-chunk k_std spike
    # without cliff/plateau/empty_grasp requires 2 consecutive chunks!
    anti_ht = OrthogonalDualSentinel()
    assert not anti_ht.update(
        step=32,
        progress_score=0.25,
        k_std=0.072,
        eef_pos=np.array([0.0, 0.0, 0.9]),
        opening_m=0.07,
        fingers_stopped=False,
        commanded_close=False,
    ).should_wake_teacher
    anti_ht.reset()
    assert not anti_ht.update(
        step=64,
        progress_score=0.35,
        k_std=0.068,
        eef_pos=np.array([0.1, 0.0, 0.9]),
        opening_m=0.07,
        fingers_stopped=False,
        commanded_close=False,
    ).should_wake_teacher
    d_sustained = anti_ht.update(
        step=80,
        progress_score=0.37,
        k_std=0.066,
        eef_pos=np.array([0.15, 0.0, 0.9]),
        opening_m=0.07,
        fingers_stopped=False,
        commanded_close=False,
    )
    assert d_sustained.should_wake_teacher and any("consec=2" in r for r in d_sustained.reasons)

    dummy_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    recs = [
        {
            "step": i * 16,
            "progress": 0.1 * i if i <= 3 else 0.15,
            "opening_mm": 75.0,
            "k_std": 0.03,
            "rgb_side": dummy_rgb,
            "rgb_wrist": dummy_rgb,
        }
        for i in range(7)
    ]
    key5 = select_5_key_frames(recs, 5)
    assert len(key5) == 5
    assert any(f["step"] == 48 for f in key5)  # peak included
    film = render_5frame_filmstrip(key5, task_lang="turn off the front-left burner")
    assert film.ndim == 3 and film.shape[1] <= 850

    # Mobile-Base Navigation Guard: suppresses wakeup while VLA drives mobile base & anchors post-settle!
    nav_sentinel = OrthogonalDualSentinel()
    for nav_step, nav_p in ((0, 0.20), (16, 0.42), (32, 0.38), (48, 0.34)):
        d_nav = nav_sentinel.update(
            step=nav_step,
            progress_score=nav_p,
            k_std=0.095,  # high variance during base transit MUST NOT wake Teacher!
            eef_pos=np.array([0.05 * (nav_step // 16), 0.0, 0.9]),
            opening_m=0.075,
            fingers_stopped=False,
            commanded_close=False,
            base_cmd_norm=0.32 if nav_step > 0 else 0.0,
            base_disp_m=0.04 if nav_step > 0 else 0.0,
        )
        assert not d_nav.should_wake_teacher
    # Step 64: base just stopped (48 -> 64 == base_settle_steps=16), healthy settled anchor P=0.45
    d_settle = nav_sentinel.update(
        step=64,
        progress_score=0.45,
        k_std=0.025,
        eef_pos=np.array([0.20, 0.0, 0.9]),
        opening_m=0.075,
        fingers_stopped=False,
        commanded_close=False,
        base_cmd_norm=0.0,
        base_disp_m=0.0,
    )
    assert not d_settle.should_wake_teacher
    assert d_settle.peak_anchor_step == 64
    # Step 80: post-navigation arm failure -> wakes Teacher & anchors at settled step 64 (NOT mid-nav step 16!)
    d_post = nav_sentinel.update(
        step=80,
        progress_score=0.28,
        k_std=0.080,
        eef_pos=np.array([0.20, 0.0, 0.9]),
        opening_m=0.001,
        fingers_stopped=True,
        commanded_close=True,
        base_cmd_norm=0.0,
        base_disp_m=0.0,
    )
    assert d_post.should_wake_teacher
    assert d_post.peak_anchor_step == 64

    nav_recs = [
        {
            "step": s,
            "progress": p,
            "base_moving": mv,
            "opening_mm": 75.0,
            "k_std": 0.03,
            "rgb_side": dummy_rgb,
            "rgb_wrist": dummy_rgb,
        }
        for s, p, mv in (
            (0, 0.50, False),
            (16, 0.60, True),
            (32, 0.55, True),
            (48, 0.52, True),
            (64, 0.44, False),
            (80, 0.30, False),
        )
    ]
    settled_frames = select_5_key_frames(nav_recs, 5)
    assert all(f["step"] >= 64 for f in settled_frames)

    # Rewind Head: blocks dead-air zero-motion stall
    scorer = TrajectoryCleanlinessScorer()
    rep_stall = scorer.score_attempt(
        actions=[np.zeros(12) for _ in range(25)],
        eef_positions=[np.array([0.4, -0.2, 0.9]) for _ in range(26)],
        eef_quats=[np.array([0.0, 0.7071, 0.7071, 0.0]) for _ in range(26)],
        opening_trace_m=[0.078] * 26,
        start_progress=0.30,
        end_progress=0.30,
        task_succeeded=False,
    )
    assert rep_stall.allow_commit_end is False
    assert rep_stall.recommended_op == "REWIND_CURRENT"

    # Return Head: 6D card & readiness verdict
    sk = np.zeros((4, 16, 7), dtype=np.float64)
    sk[:, :, 0] = 0.25
    sk[:, :, 3] = 0.45
    sk[:, :, 6] = 1.0
    stats = compute_6d_vla_trajectory_stats(
        sk,
        np.array([0.25, 0.0, 0.0, 0.45, 0.0, 0.0, 1.0]),
        np.array([0.4, -0.2, 0.92]),
        np.eye(3),
    )
    assert stats.k_std == pytest.approx(0.0)
    assert stats.rot_net_deg > 10.0

    k_mat = np.array([[180.0, 0.0, 112.0], [0.0, 180.0, 112.0], [0.0, 0.0, 1.0]])
    c2w = np.eye(4)
    c2w[:3, 3] = [0.4, -0.2, 0.835]  # EEF is +85mm along wrist cam +Z
    depth_engaged = np.full((224, 224), 0.093, dtype=np.float64)  # TipGap = +8mm -> ENGAGED_CLOSE
    views = [
        ("View 1: Left Camera", {"rgb": np.zeros((224, 224, 3), dtype=np.uint8), "intrinsic": k_mat, "camera_to_world": c2w, "camera": "robot0_agentview_left"}),
        ("View 2: Right Camera", {"rgb": np.zeros((224, 224, 3), dtype=np.uint8), "intrinsic": k_mat, "camera_to_world": c2w, "camera": "robot0_agentview_right"}),
        ("View 3: Wrist Camera", {"rgb": np.zeros((224, 224, 3), dtype=np.uint8), "depth_m": depth_engaged, "intrinsic": k_mat, "camera_to_world": c2w, "camera": "robot0_eye_in_hand"}),
    ]
    card_rgb, meta = render_6d_handback_card(views, stats, task_lang="turn off burner")
    assert card_rgb.shape[1] <= 980
    assert "readiness" not in meta
    assert "wrist_depth_tag" not in meta
    assert meta["wrist_tip_gap_mm"] == pytest.approx(8.0)
    assert len(meta["vla_4_predictions"]) == 4
    assert meta["vla_4_predictions"][0]["grip_vote"] == "CLOSE"
    facts_only = evaluate_return_readiness(meta)
    assert facts_only["decision_mode"] == "pure_facts_teacher_decides"
    assert "return_ready" not in facts_only
    assert "verdict" not in facts_only


# ---------------------------------------------------------------------------
# 5. InnerLoopStore + RoundManifest + Atomic Budget Ledger
# ---------------------------------------------------------------------------
def test_inner_loop_store_manifest(tmp_path: Path) -> None:
    store = InnerLoopStore(tmp_path / "inner_loop")
    entry = store.register_skill(
        name="step_and_check",
        source="def step_and_check(dz):\n st = nudge([0.0, 0.0, dz], gripper='open', steps=3)\n return st['control_step']\n",
        description="Nudge along Z by dz metres and return updated control_step.",
        task="TurnOffStove",
        source_episode="TurnOffStove_s004",
    )
    assert entry["name"] == "step_and_check"

    # Reject shadowing core primitive or privileged attribute
    with pytest.raises(ValueError):
        store.register_skill(
            name="move_eef",
            source="def move_eef(p):\n return p\n",
            description="Illegal shadow of frozen base primitive",
        )
    with pytest.raises(ValueError):
        store.register_skill(
            name="cheat_helper",
            source="def cheat_helper():\n return sim.data.body_xpos\n",
            description="Illegal privileged simulator read",
        )

    store.record_episodic_experience(
        {
            "task": "TurnOffStove",
            "source_episode": "TurnOffStove_s004",
            "total_steps": 148,
            "anchor_chain": ["S_0", "S_1", "S_2"],
            "lesson": "Horizontal symmetric grasp + two same-sign rotary strokes cleanly reaches neutral.",
        }
    )
    bundle = build_autorescue_skill_bundle("TurnOffStove", store)
    assert "step_and_check" in bundle["content"]
    assert bundle["episodic_lessons_loaded"] == 1

    composed, reused = compose_stage_program(
        "result = step_and_check(0.01)\n",
        registered_skills=store.list_skills("TurnOffStove"),
    )
    assert reused == ["step_and_check"]
    validate_non_privileged_python(composed)

    manifest = RoundManifest(
        round_id="r0_clean10",
        experiment="autorescue_v3_turnoffstove_clean10",
        task="TurnOffStove",
        candidate_seeds=[0, 1, 2, 3, 4],
    )
    m_path = manifest.save(tmp_path / "round_manifest.json")
    reloaded = RoundManifest.load(m_path)
    assert reloaded == manifest


# ---------------------------------------------------------------------------
# 6. Live Sandboxed Stage-Worker & Rewind-Gate Integration Test (Mock Sim)
# ---------------------------------------------------------------------------
class _FakePartCtrl:
    name = "OSC_POSE"
    input_type = "delta"
    input_ref_frame = "base"
    impedance_mode = "fixed"
    ref_name = "gripper0_right_grip_site"
    joint_index = list(range(7))
    qpos_index = list(range(7))
    joint_names = [f"robot0_joint{i+1}" for i in range(7)]


class _FakeCompositeCtrl:
    def __init__(self) -> None:
        self.part_controllers = {"right": _FakePartCtrl()}
        self.grippers: dict[str, Any] = {}
        self._action_split_indexes = {"right": (0, 6), "right_gripper": (6, 7)}

    def get_controller_base_pose(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.eye(3)


def _make_fake_panda_omron() -> Any:
    PandaOmron = type("PandaOmron", (), {})
    HybridMobileBase = type("HybridMobileBase", (), {"__init__": _FakeCompositeCtrl.__init__, "get_controller_base_pose": _FakeCompositeCtrl.get_controller_base_pose})
    robot = SimpleNamespace(
        robot_model=PandaOmron(),
        composite_controller=HybridMobileBase(),
        eef_site_id={"right": 0},
        _ref_gripper_joint_pos_indexes={"right": [7, 8]},
        _ref_gripper_joint_vel_indexes={"right": [7, 8]},
    )
    return robot


class _FakeSimBackend:
    """Minimal deterministic mock RoboSuiteBackend exercising real `AutoRescueService` + `program_worker.py`."""

    def __init__(self) -> None:
        self.spec = {"kind": "robosuite"}
        self.steps = 0
        self.seed = 4
        self._np_rng = np.random.default_rng(4)
        self._py_rng = 4
        self._eef_pos = np.array([0.40, -0.20, 0.90], dtype=np.float64)
        self._grip_open = 0.04
        self._succeeded = False

        data = SimpleNamespace(
            site_xpos=np.array([self._eef_pos.copy()], dtype=np.float64),
            site_xmat=np.eye(3, dtype=np.float64).reshape(1, 9),
            qpos=np.array([0.0] * 7 + [0.02, -0.02], dtype=np.float64),
            qvel=np.zeros(9, dtype=np.float64),
            ctrl=np.zeros(9, dtype=np.float64),
            qacc=np.zeros(9, dtype=np.float64),
            qacc_warmstart=np.zeros(9, dtype=np.float64),
            qfrc_actuator=np.zeros(9, dtype=np.float64),
        )
        model = SimpleNamespace(
            jnt_range=np.tile([-2.7, 2.7], (7, 1)),
        )
        sim = SimpleNamespace(
            model=model,
            data=data,
            get_state=lambda: SimpleNamespace(flatten=lambda: np.r_[self._eef_pos, self._grip_open]),
            forward=lambda: None,
        )
        self.env = SimpleNamespace(
            robots=[_make_fake_panda_omron()],
            control_freq=20,
            action_spec=(np.full(12, -1.0, dtype=np.float32), np.full(12, 1.0, dtype=np.float32)),
            sim=sim,
            timestep=0,
            cur_time=0.0,
            done=False,
            _obs_cache={},
            _observables={},
            _check_success=lambda: bool(self._succeeded),
        )
        self._last_obs: dict[str, Any] = {}

    def observe(self) -> Any:
        rgb_img = np.full((64, 64, 3), int(self.steps % 200), dtype=np.uint8)
        return SimpleNamespace(
            rgb={
                "robot0_agentview_left": rgb_img,
                "robot0_agentview_right": rgb_img,
                "robot0_eye_in_hand": rgb_img,
            },
            values={
                "robot0_eef_pos": self._eef_pos.copy(),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_joint_pos": np.zeros(7),
                "robot0_gripper_qpos": np.array([self._grip_open / 2.0, -self._grip_open / 2.0]),
            },
            metadata={"task": "TurnOffStove", "task_language": "turn off front-left burner", "image_origin": "top_left"},
        )

    def snapshot(self) -> dict[str, np.ndarray]:
        return {"integration": np.r_[float(self.steps), self._eef_pos, self._grip_open]}

    def step(self, action: np.ndarray) -> Any:
        act = np.asarray(action, dtype=np.float64)
        self._eef_pos = self._eef_pos + act[:3] * 0.05
        self._grip_open = 0.005 if act[6] > 0 else 0.078
        self.env.sim.data.site_xpos[0] = self._eef_pos.copy()
        self.env.sim.data.qpos[7:9] = [self._grip_open / 2.0, -self._grip_open / 2.0]
        self.steps += 1
        self.env.timestep = self.steps
        return SimpleNamespace(
            observation=self.observe(),
            success=bool(self._succeeded),
            terminated=False,
            truncated=False,
        )


def test_autorescue_service_end_to_end_stage_worker_and_rewind_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autorescue.core.sim_io as sim_io

    # Lightweight deterministic state save/restore for _FakeSimBackend without needing MuJoCo C bindings
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {
            "steps": b.steps,
            "eef_pos": b._eef_pos.copy(),
            "grip_open": b._grip_open,
            "succeeded": b._succeeded,
        },
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    s1_info = CallHeadStageInfo(
        wake_step=0,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=0,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[{"step": 0, "progress": 0.25, "opening_m": 0.04, "k_std": 0.02, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.25, "opening_mm": 40.0, "k_std": 0.02}],
    )
    store = InnerLoopStore(tmp_path / "store")
    # Stage Specialist Coach candidate Rescue Skill + candidate Dispatch Hints from Wave 1 Coach
    store.propose_skill_candidate(
        name="advance_five_chunks",
        source=(
            "def advance_five_chunks():\n"
            " for i in range(5):\n"
            "  nudge([0.015, 0.0, 0.0], gripper='open', steps=5)\n"
            " return gripper_state()['control_step']\n"
        ),
        description="Advance +1.5cm in X over five 5-step chunks (25 steps total).",
        task="TurnOffStove",
        proposed_after_wave=1,
        evidence_episodes=["TurnOffStove_s009"],
    )
    store.propose_dispatch_hints_candidate(
        task="TurnOffStove",
        bullets=[
            "[Rewind] After two consecutive failed attempts on the same anchor, pop via REWIND_TO instead of repeating REWIND_CURRENT.",
            "[Return] Hand back via execute_vla_return only when View 3 shows ENGAGED_CLOSE.",
        ],
        rationale="Prevent poisoned-anchor spinning observed in Wave 1.",
        proposed_after_wave=1,
        evidence_episodes=["TurnOffStove_s009", "TurnOffStove_s004"],
    )
    # Candidate is NOT promoted yet!
    assert store.list_skills("TurnOffStove", include_candidates=False) == []
    assert store.resolve_active_dispatch_hints("TurnOffStove", include_candidates=False) is None

    svc = AutoRescueService(
        backend,
        tmp_path / "exec",
        task="TurnOffStove",
        seed=4,
        stage1_info=s1_info,
        inner_store=store,
        progress_fn=lambda task, imgs, lang: [0.55 for _ in imgs],
    )
    # Strict Executor/Coach separation: `register_skill` is no longer exposed to the in-episode Executor!
    assert "register_skill" not in {s["name"] for s in svc.schemas()}
    assert svc.skill_bundle["loaded_skill_names"] == ["advance_five_chunks"]
    assert svc.skill_bundle["loaded_dispatch_hints_status"] == "candidate"

    prompt = build_autorescue_task_prompt("turn off front-left burner", s1_info)
    assert "[Call Head]" in prompt and "[Rewind Head]" in prompt and "[Return Head]" in prompt

    # 1. Call Head: branch_observation delivers 5-frame filmstrip + 3 RGB views via result["data"]["content"]
    r_obs = svc.dispatch("branch_observation", {})
    assert r_obs["ok"] is True
    f_out = upstream_function_output(r_obs)
    assert "data:image/png;base64," not in f_out[0]["text"]
    assert sum(1 for it in f_out[1:] if it.get("type") == "input_image") == 4  # 1 filmstrip + 3 views

    # 2. Reuse mounted Specialist Coach candidate skill inside a real sandboxed stage program!
    r_def = svc.dispatch(
        "define_program",
        {"name": "stage1_approach", "source": "result = {'end_step': advance_five_chunks()}\n"},
    )
    assert r_def["ok"] is True
    assert r_def["data"]["reused_inner_loop_skills"] == ["advance_five_chunks"]
    ver = r_def["data"]["version"]

    r_run = svc.dispatch("run_feedback_program", {"version": ver})
    assert r_run["ok"] is True
    assert r_run["data"]["executed_steps"] == 25
    assert r_run["data"]["pending_rewind_decision"] is True
    assert "tau_1" in r_run["data"]["available_substeps"]

    # 3. Rewind Gate: calling run_feedback_program again BEFORE `decide_rewind` MUST be blocked!
    r_blocked = svc.dispatch("run_feedback_program", {"version": ver})
    assert r_blocked["ok"] is False
    assert "decide_rewind" in r_blocked["error"]

    # 4. Slice cleanly at `tau_1` (+20 steps) -> active step becomes 20!
    r_sub = svc.dispatch(
        "decide_rewind",
        {"op": "COMMIT_SUBSTEP", "target_ref": "tau_1", "tag": "clean_approach_tau1"},
    )
    assert r_sub["ok"] is True
    assert r_sub["data"]["active_anchor_id"] == "S_1"
    assert svc.session.total_steps == 20

    # 5. Stage 2 achieves task_success -> settled hold runs and winning trunk matches trajectory.npz!
    backend._succeeded = True
    r_def2 = svc.dispatch(
        "define_program",
        {"name": "stage2_turn", "source": "st = nudge([0.01, 0.0, 0.0], gripper='close', steps=5)\nresult = verify()\n"},
    )
    r_run2 = svc.dispatch("run_feedback_program", {"version": r_def2["data"]["version"]})
    assert r_run2["ok"] is True
    assert r_run2["data"]["task_success"] is True
    assert svc.status == "succeeded"

    summary = svc.save_artifacts()
    assert summary["status"] == "succeeded"
    assert summary["skills_reused_in_ep"] == ["advance_five_chunks"]
    assert summary["trunk_cleanliness"]["clean_trunk"] is True
    # Before Fresh-Seed Wave Adjudication, candidate stays unpromoted!
    assert store.list_skills("TurnOffStove", include_candidates=False) == []

    ep_mem = svc.persist_verified_experience(summary)
    assert ep_mem is not None
    assert len(store.retrieve_lessons("TurnOffStove")) == 1

    # Fresh-Seed Adjudication after Wave 2 promotes both candidate skill and dispatch hints!
    adj = store.adjudicate_wave_candidates(
        task="TurnOffStove",
        wave_index=2,
        wave_results=[
            {
                "source_id": "TurnOffStove_s004",
                "seed": 4,
                "clean_banked": True,
                "skills_reused_in_ep": summary["skills_reused_in_ep"],
                "loaded_dispatch_hints_id": summary["loaded_dispatch_hints_id"],
            }
        ],
    )
    assert adj["promoted_skills"] == ["advance_five_chunks"]
    assert adj["promoted_dispatch_hints"] is not None
    assert [s["name"] for s in store.list_skills("TurnOffStove", include_candidates=False)] == [
        "advance_five_chunks"
    ]
    assert store.resolve_active_dispatch_hints("TurnOffStove", include_candidates=False) is not None


# ---------------------------------------------------------------------------
# 7. Post-Wave Specialist Coach Dual-Slot Anti-Overfitting Guards, Supersedes, & Retirement Fallback
# ---------------------------------------------------------------------------
def test_specialist_coach_dual_slot_anti_overfitting_and_supersedes(tmp_path: Path) -> None:
    store = InnerLoopStore(tmp_path / "coach_store")

    # 1. Dispatch Hints anti-overfitting firewall
    with pytest.raises(ValueError, match="1..4 bullets"):
        store.validate_dispatch_hints(["[Call] a"] * 5, task="TurnOffStove")
    with pytest.raises(ValueError, match="must start with one of"):
        store.validate_dispatch_hints(["Always rewind immediately"], task="TurnOffStove")
    with pytest.raises(ValueError, match="hardcoded 3D coordinates"):
        store.validate_dispatch_hints(
            ["[Call] Move directly to [0.412, -0.185, 0.903] on wakeup"],
            task="TurnOffStove",
        )
    with pytest.raises(ValueError, match="frozen 0-Token sensor thresholds"):
        store.validate_dispatch_hints(
            ["[Call] Set k_std_threshold = 0.038 for earlier wake"],
            task="TurnOffStove",
        )
    with pytest.raises(ValueError, match="token cap"):
        store.validate_dispatch_hints(
            ["[Rewind] " + ("w " * 260)],
            task="TurnOffStove",
        )
    with pytest.raises(ValueError, match="exceed 1000 characters"):
        store.validate_dispatch_hints(
            ["[Rewind] " + ("longidentifier" * 80)],
            task="TurnOffStove",
        )

    # 2. Promote 2 skills -> 3rd proposal MUST require `supersedes`!
    store.register_skill(
        name="skill_one",
        source="def skill_one():\n return gripper_state()['control_step']\n",
        description="First promoted helper.",
        task="TurnOffStove",
        source_episode="TurnOffStove_s006",
    )
    store.register_skill(
        name="skill_two",
        source="def skill_two():\n return gripper_state()['finger_opening_m']\n",
        description="Second promoted helper.",
        task="TurnOffStove",
        source_episode="TurnOffStove_s009",
    )
    with pytest.raises(ValueError, match="already has 2 promoted skills"):
        store.propose_skill_candidate(
            name="skill_three",
            source="def skill_three():\n return verify()\n",
            description="Third helper without supersedes must be rejected.",
            task="TurnOffStove",
            proposed_after_wave=1,
            evidence_episodes=["TurnOffStove_s011"],
        )

    # Passing `supersedes="skill_one"` shadows `skill_one` during verification wave
    cand = store.propose_skill_candidate(
        name="skill_one_v2",
        source="def skill_one_v2():\n st = nudge([0.0, 0.0, 0.01], steps=3)\n return st['control_step']\n",
        description="Refined replacement for skill_one.",
        task="TurnOffStove",
        proposed_after_wave=1,
        evidence_episodes=["TurnOffStove_s011"],
        supersedes="skill_one",
    )
    active_for_wave2 = [s["name"] for s in store.resolve_active_skills("TurnOffStove", include_candidates=True)]
    assert active_for_wave2 == ["skill_two", "skill_one_v2"]

    # If Wave 2 fails to verify `skill_one_v2`, it retires cleanly and restores `skill_one`!
    adj_fail = store.adjudicate_wave_candidates(
        task="TurnOffStove",
        wave_index=2,
        wave_results=[{"source_id": "TurnOffStove_s017", "seed": 17, "clean_banked": False, "skills_reused_in_ep": ["skill_one_v2"]}],
    )
    assert adj_fail["retired_skills"] == ["skill_one_v2"]
    assert [s["name"] for s in store.resolve_active_skills("TurnOffStove", include_candidates=True)] == [
        "skill_one",
        "skill_two",
    ]
    assert cand["id"] in {e.get("skill_id") for e in store.read_coach_ledger()}


# ---------------------------------------------------------------------------
# 8. Post-Wave Read-Only Specialist Coach & Strict-Replay-Only Banking Gate
# ---------------------------------------------------------------------------
def test_post_wave_coach_distillation_and_strict_replay_only_banking(tmp_path: Path) -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from run_autorescue_round import is_banked_clean_rescue

    # Banking gate checks ONLY `success=True` + bitwise `t=0 Strict Replay` (clean_trunk=False does NOT reject!)
    long_valid_ep = {
        "status": "completed",
        "success": True,
        "trunk_cleanliness": {"total_steps": 598, "clean_trunk": False},
        "strict_replay": {
            "strict_replay_passed": True,
            "final_success": True,
            "max_abs_diff": 0.0,
            "observations_bitwise_exact": True,
        },
    }
    assert is_banked_clean_rescue(long_valid_ep) is True
    assert is_banked_clean_rescue({**long_valid_ep, "strict_replay": {**long_valid_ep["strict_replay"], "max_abs_diff": 1e-5}}) is False

    # Prepare Wave 1 artifacts (1 succeeded + 1 stalled with 7 rewinds) for Read-Only Coach inspection
    run_dir = tmp_path / "round_run"
    store = InnerLoopStore(run_dir / "inner_loop")
    for sid, st, rewinds in (("TurnOffStove_s009", "succeeded", 0), ("TurnOffStove_s004", "abandoned", 7)):
        ep_exec = run_dir / "episodes" / sid / "execution"
        (ep_exec / "programs").mkdir(parents=True, exist_ok=True)
        (ep_exec / "autorescue_v3_summary.json").write_text(
            json.dumps(
                {
                    "status": st,
                    "s0_step": 16,
                    "wake_step": 32,
                    "wake_reasons": ["progress_cliff"],
                    "anchor_chain": ["S_0", "S_1"] if st == "succeeded" else ["S_0"],
                    "abandoned_anchors": [] if st == "succeeded" else ["S_1", "S_2"],
                    "memory_ops_log": [{"op": "REWIND_CURRENT"}] * rewinds,
                    "attempt_cleanliness_history": [],
                    "episodic_notes_in_ep": ["Horizontal pinch + two same-sign strokes succeeded."],
                    "skills_reused_in_ep": [],
                }
            ),
            encoding="utf-8",
        )
        (ep_exec / "agent_log.jsonl").write_text(
            json.dumps(
                {
                    "call": 1,
                    "tool": "decide_rewind",
                    "arguments": {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "retry"},
                    "internal_program_call": False,
                    "result": {"ok": True, "data": {"op": "REWIND_CURRENT", "active_anchor_id": "S_0"}},
                }
            )
            + "\n",
            encoding="utf-8",
        )

    wave1_results = [
        {"source_id": "TurnOffStove_s009", "seed": 9, "success": True, "clean_banked": True, "rewind_ops_count": 0, "total_exported_steps": 192},
        {"source_id": "TurnOffStove_s004", "seed": 4, "success": False, "clean_banked": False, "rewind_ops_count": 7, "total_exported_steps": 48},
    ]

    def _mock_coach_session(task_payload: dict[str, Any], dispatch: Any) -> dict[str, Any]:
        eps = dispatch("list_wave_episodes", {})
        assert eps["verified_rescues_count"] == 1
        dec = dispatch("read_episode_trace", {"source_id": "TurnOffStove_s004", "section": "decisions"})
        assert len(dec["memory_ops_log"]) == 7
        acts = dispatch("read_episode_trace", {"source_id": "TurnOffStove_s004", "section": "actions"})
        assert acts["total"] == 1
        pb = dispatch("read_current_playbook", {})
        assert pb["promoted_rescue_skills"] == []

        prop = dispatch(
            "propose_wave_update",
            {
                "rationale": "s004 spun 7 times with REWIND_CURRENT on a bad grasp; stage clean probe helper + Rewind pop rule.",
                "rescue_skill": {
                    "name": "deeper_shaft_reclose",
                    "description": "Open jaws, step +2.2cm along tool +Z and -1.2cm in Z, then re-close.",
                    "source": (
                        "def deeper_shaft_reclose():\n"
                        " open_gripper(steps=12)\n"
                        " st = gripper_state()\n"
                        " fwd = quat_rotate_vec(st['eef_quaternion_xyzw'], [0.0, 0.0, 0.022])\n"
                        " nudge([fwd[0], fwd[1], fwd[2] - 0.012], gripper='open', steps=6)\n"
                        " return close_gripper(steps=15)\n"
                    ),
                },
                "dispatch_hints": [
                    "[Rewind] After two consecutive failed attempts from the same anchor, call REWIND_TO an earlier anchor and re-triangulate.",
                    "[Call] If the wake frame already shows jammed contact near joint limits, call select_initial_anchor to step back before grasping.",
                ],
            },
        )
        assert prop["staged_rescue_skill"]["status"] == "candidate"
        assert prop["staged_dispatch_hints"]["status"] == "candidate"

        # Iterative CEGIS revision up to 4 valid proposals is supported, then bounded at 4!
        for _ in range(3):
            dispatch(
                "propose_wave_update",
                {
                    "rationale": "Iterative CEGIS refinement preserving deeper_shaft_reclose.",
                    "rescue_skill": {
                        "name": "deeper_shaft_reclose",
                        "description": "Open jaws, step +2.2cm along tool +Z and -1.2cm in Z, then re-close.",
                        "source": (
                            "def deeper_shaft_reclose():\n"
                            " open_gripper(steps=12)\n"
                            " st = gripper_state()\n"
                            " fwd = quat_rotate_vec(st['eef_quaternion_xyzw'], [0.0, 0.0, 0.022])\n"
                            " nudge([fwd[0], fwd[1], fwd[2] - 0.012], gripper='open', steps=6)\n"
                            " return close_gripper(steps=15)\n"
                        ),
                    },
                    "dispatch_hints": [
                        "[Rewind] After two consecutive failed attempts from the same anchor, call REWIND_TO an earlier anchor and re-triangulate.",
                        "[Call] If the wake frame already shows jammed contact near joint limits, call select_initial_anchor to step back before grasping.",
                    ],
                },
            )
        with pytest.raises(ValueError, match="Maximum `propose_wave_update` revision attempts"):
            dispatch("propose_wave_update", {"rationale": "fifth proposal blocked", "no_change": True})
        return {"status": "completed", "service_calls": 5}

    coach_out = run_post_wave_coach(
        run_dir=run_dir,
        inner_store=store,
        task="TurnOffStove",
        wave_index=1,
        wave_results=wave1_results,
        session_runner=_mock_coach_session,
    )
    assert coach_out["robot_actions"] == 0
    assert coach_out["independently_verified"] is False
    assert store.list_skills("TurnOffStove", include_candidates=False) == []
    assert [s["name"] for s in store.list_skills("TurnOffStove", include_candidates=True)] == ["deeper_shaft_reclose"]



# ---------------------------------------------------------------------------
# 9. v3.2 Bounded Anchor Retry Quotas, Anti-Drift Rewind Head, & Inline Stage Run
# ---------------------------------------------------------------------------
def test_v32_bounded_anchor_retry_quotas_anti_drift_and_inline_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autorescue.core.sim_io as sim_io

    # 1. RoundManifest officially defaults to `gpt-6.1-sol` [high] + task-agnostic horizon/stage rules
    m = RoundManifest(round_id="r_v32", experiment="exp_v32", task="TurnOffStove")
    assert m.teacher_model == "gpt-6.1-sol"
    assert m.reasoning_effort == "high"
    assert m.max_episode_steps is None
    assert m.max_root_retries == 3
    assert m.max_child_retries == 3
    assert m.max_anchor_depth is None
    assert m.max_total_attempts is None
    assert m.max_effective_tokens == 1_500_000

    # 1b. Task-agnostic default RewindTree allows arbitrary forward progress depth (>10 stages)
    unbounded_tree = RewindTree()
    unbounded_tree.init_root(
        {"step": 0},
        fork_step=0,
        student_prefix_actions=[],
        progress_score=0.10,
    )
    for stage_idx in range(1, 12):
        unbounded_tree.record_attempt_trace(
            step_actions=[np.ones(12, dtype=np.float32) for _ in range(5)],
            step_states=[{}] * 4 + [{"step": stage_idx * 5}],
            step_progress=[0.10 + 0.05 * stage_idx] * 5,
        )
        res_u = unbounded_tree.apply_memory_op("COMMIT_END", checkpoint_tag=f"stage_{stage_idx}")
        assert res_u["chain_depth"] == stage_idx
        assert res_u["max_anchor_depth"] is None
    assert "unbounded forward stages" in unbounded_tree.format_anchor_table_for_prompt()

    # 2. RewindTree: child anchor auto-backtracks after 3 retries, depth cap = 4, root cap = 5
    state = {"step": 10}

    def snap_fn(step: int) -> dict[str, Any]:
        return {"step": step}

    def restore_fn(snap: dict[str, Any]) -> None:
        state["step"] = int(snap["step"])

    tree = RewindTree(
        max_root_retries=2,
        max_child_retries=3,
        max_anchor_depth=4,
    )
    tree.init_root(
        snap_fn(10),
        fork_step=10,
        student_prefix_actions=[np.zeros(12, dtype=np.float32) for _ in range(10)],
        progress_score=0.30,
    )
    # Commit S_1
    tree.record_attempt_trace(
        step_actions=[np.ones(12, dtype=np.float32) for _ in range(5)],
        step_states=[{}] * 4 + [snap_fn(15)],
        step_progress=[0.45] * 5,
    )
    tree.apply_memory_op("COMMIT_END", checkpoint_tag="grasp_s1", restore_fn=restore_fn)
    assert tree.active_anchor_id == "S_1"

    # 3 failed REWIND_CURRENT attempts on S_1: 1st & 2nd stay on S_1; 3rd auto-pops S_1 -> S_0 & increments S_0 retries!
    for retry_i in (1, 2, 3):
        tree.record_attempt_trace(
            step_actions=[np.zeros(12, dtype=np.float32) for _ in range(5)],
            step_states=[{}] * 4 + [snap_fn(20)],
            step_progress=[0.44] * 5,
        )
        r_op = tree.apply_memory_op("REWIND_CURRENT", checkpoint_tag=f"fail_{retry_i}", restore_fn=restore_fn)
        if retry_i < 3:
            assert r_op["active_anchor_id"] == "S_1"
            assert r_op["auto_backtracked_from"] == []
        else:
            assert r_op["active_anchor_id"] == "S_0"
            assert r_op["auto_backtracked_from"] == ["S_1"]
            assert tree.nodes["S_1"].abandoned is True
            assert tree.nodes["S_0"].retries_used == 1
            assert tree.root_exhausted is False

    # 1 more failed REWIND_CURRENT at S_0 hits max_root_retries=2 -> root_exhausted=True!
    tree.record_attempt_trace(
        step_actions=[np.zeros(12, dtype=np.float32) for _ in range(5)],
        step_states=[{}] * 4 + [snap_fn(15)],
        step_progress=[0.28] * 5,
    )
    r_root = tree.apply_memory_op("REWIND_CURRENT", checkpoint_tag="fail_root_2", restore_fn=restore_fn)
    assert r_root["root_exhausted"] is True
    assert tree.root_exhausted is True

    # 3. Anti-drift Rewind Head blocks zero-gain COMMIT_END & 1-call inline `run_feedback_program(source=...)` works!
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    s1_info = CallHeadStageInfo(
        wake_step=0,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=0,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[{"step": 0, "progress": 0.40, "opening_m": 0.04, "k_std": 0.02, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.40, "opening_mm": 40.0, "k_std": 0.02}],
    )
    svc = AutoRescueService(
        backend,
        tmp_path / "exec_v32",
        task="TurnOffStove",
        seed=4,
        stage1_info=s1_info,
        max_root_retries=2,
        max_child_retries=2,
        progress_fn=lambda task, imgs, lang: [0.35 for _ in imgs],  # delta_p = -0.05 (regressive!)
    )
    svc.dispatch("branch_observation", {})

    # 1-call inline `run_feedback_program(name=..., source=...)` without separate `define_program`
    r_inline = svc.dispatch(
        "run_feedback_program",
        {"name": "inline_regressive", "source": "st = nudge([0.0, 0.0, 0.0], gripper='open', steps=5)\nresult = st['control_step']\n"},
    )
    assert r_inline["ok"] is True
    assert r_inline["data"]["cleanliness"]["allow_commit_end"] is False
    assert r_inline["data"]["cleanliness"]["recommended_op"] == "REWIND_CURRENT"

    # Attempting COMMIT_END without `force=True` on regressive attempt is blocked!
    r_bad_commit = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "bad_drift"})
    assert r_bad_commit["ok"] is False
    assert "REWIND_CURRENT" in r_bad_commit["error"]

    # REWIND_CURRENT on already-seen S_0 skips duplicate 3-camera PNG payload (`content` omitted!)
    r_rew = svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "discard_drift"})
    assert r_rew["ok"] is True
    assert "content" not in r_rew["data"]
    assert r_rew["data"]["anchor_retries_used"] == 1
    assert r_rew["data"]["anchor_retry_limit"] == 2


# ---------------------------------------------------------------------------
# 10. 4-Node Playbook, Executable Assertions, Paired Blind Verifier, Freeze & Circuit Breaker
# ---------------------------------------------------------------------------
def test_four_node_playbook_executable_assertions_and_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autorescue.core.sim_io as sim_io
    from autorescue.outer.wave_coach import WaveCoachTools

    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    # A. Live sandboxed `assert_contact_window` + Rewind Head anti-spoofing guard
    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    s1_info = CallHeadStageInfo(
        wake_step=0,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=0,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[{"step": 0, "progress": 0.40, "opening_m": 0.04, "k_std": 0.02, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.40, "opening_mm": 40.0, "k_std": 0.02}],
    )
    store = InnerLoopStore(tmp_path / "pb_store")
    svc = AutoRescueService(
        backend,
        tmp_path / "exec_assert",
        task="TurnOffStove",
        seed=14,
        stage1_info=s1_info,
        inner_store=store,
        stage_tag="adaptive",
        progress_fn=lambda task, imgs, lang: [0.44 for _ in imgs],  # positive VLM progress (+0.04)
    )
    svc.dispatch("branch_observation", {})

    # Even with +0.04 visual progress, open-gripper `assert_contact_window()` returns SLIPPED_OR_AIR -> COMMIT_END blocked!
    r_air = svc.dispatch(
        "run_feedback_program",
        {
            "name": "open_air_attempt",
            "source": "st = nudge([0.02, 0.0, 0.0], gripper='open', steps=5)\nresult = assert_contact_window(st)\n",
        },
    )
    assert r_air["ok"] is True
    assert r_air["data"]["result"]["contact_verdict"] == "SLIPPED_OR_AIR"
    assert r_air["data"]["cleanliness"]["allow_commit_end"] is False
    assert "SLIPPED_OR_AIR" in r_air["data"]["cleanliness"]["recommendation_reason"]
    r_blk = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "bad_air"})
    assert r_blk["ok"] is False
    svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "discard_air"})

    # Anti-spoofing guard: stage program claims GRASP_SOLID while hardware jaws are wide open (78mm) -> blocked!
    r_spoof = svc.dispatch(
        "run_feedback_program",
        {
            "name": "spoof_solid",
            "source": "nudge([0.02, 0.0, 0.0], gripper='open', steps=5)\nresult = {'assertion_passed': True, 'contact_verdict': 'GRASP_SOLID'}\n",
        },
    )
    assert r_spoof["ok"] is True
    assert r_spoof["data"]["cleanliness"]["allow_commit_end"] is False
    assert "false_grasp_solid_hardware_mismatch" in r_spoof["data"]["cleanliness"]["recommendation_reason"]
    svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "discard_spoof"})

    # Real solid grasp (`gripper='close'` -> opening 5mm in 2..70mm) -> GRASP_SOLID -> COMMIT_END allowed!
    r_solid = svc.dispatch(
        "run_feedback_program",
        {
            "name": "solid_grasp",
            "source": "st = nudge([0.01, 0.0, 0.0], gripper='close', steps=5)\nresult = assert_contact_window(st)\n",
        },
    )
    assert r_solid["ok"] is True
    assert r_solid["data"]["result"]["contact_verdict"] == "GRASP_SOLID"
    assert r_solid["data"]["cleanliness"]["allow_commit_end"] is True
    r_ok = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "solid_s1"})
    assert r_ok["ok"] is True and r_ok["data"]["active_anchor_id"] == "S_1"
    sum_out = svc.save_artifacts()
    assert "boundary_max_action_jump" in sum_out["trunk_cleanliness"]
    assert "max_step_action_delta" in sum_out["trunk_cleanliness"]

    # B. Atomic Coach validation (zero partial mutation if contracts fail!) & 400-word Playbook cap
    coach_tools = WaveCoachTools(
        run_dir=tmp_path,
        inner_store=store,
        task="TurnOffStove",
        wave_index=1,
        wave_results=[{"source_id": "TurnOffStove_s004", "seed": 4, "clean_banked": False}],
    )
    with pytest.raises(ValueError, match="at most 2"):
        coach_tools.propose_wave_update(
            rationale="Too many Call rules should fail atomically before writing skill.",
            rescue_skill={
                "name": "atomic_test_skill",
                "description": "Valid helper that must NOT be written if contracts fail.",
                "source": "def atomic_test_skill():\n return assert_contact_window()\n",
            },
            playbook_contracts={
                "call_contract": ["Rule 1", "Rule 2", "Rule 3"],
            },
        )
    assert store.list_skills("TurnOffStove", include_candidates=True) == []

    with pytest.raises(ValueError, match="400 word cap"):
        store.validate_playbook_contracts(
            task="TurnOffStove",
            call_contract=["w " * 205],
            rewind_contract=["w " * 205],
        )

    store.propose_skill_candidate(
        name="verified_knob_reclose",
        source="def verified_knob_reclose():\n st = close_gripper(steps=12)\n return assert_contact_window(st)\n",
        description="Close jaws and assert solid contact window.",
        task="TurnOffStove",
        proposed_after_wave=1,
        evidence_episodes=["TurnOffStove_s004"],
    )
    c3 = store.propose_playbook_candidate(
        task="TurnOffStove",
        rationale="Verified 4-node playbook contracts.",
        proposed_after_wave=1,
        evidence_episodes=["TurnOffStove_s004"],
        call_contract=["Re-anchor to earlier filmstrip frame when wake frame shows cocked collision."],
        rewind_contract=["Pop poisoned anchor via REWIND_TO after two empty-pinch retries."],
        return_contract=["Call execute_vla_return only when View 3 shows ENGAGED_CLOSE."],
    )
    adj_ok = store.adjudicate_wave_candidates(
        task="TurnOffStove",
        wave_index=2, wave_results=[
            {"source_id": "TurnOffStove_s004", "seed": 4, "clean_banked": True, "skills_reused_in_ep": ["verified_knob_reclose"], "loaded_dispatch_hints_id": c3["id"]},
            {"source_id": "TurnOffStove_s009", "seed": 9, "clean_banked": True, "skills_reused_in_ep": [], "loaded_dispatch_hints_id": c3["id"]},
        ],
    )
    assert adj_ok["promoted_skills"] == ["verified_knob_reclose"]
    assert adj_ok["promoted_dispatch_hints"] == c3["id"]

    freeze_rec = store.freeze_playbook("TurnOffStove", student_policy_version="pi05-baseline")
    assert store.is_playbook_frozen("TurnOffStove") is True
    store.verify_frozen_integrity("TurnOffStove", expected_sha256=freeze_rec["playbook_sha256"])

    # Frozen Playbook blocks any mutation!
    with pytest.raises(RuntimeError, match="SHA-256 frozen"):
        store.propose_playbook_candidate(
            task="TurnOffStove",
            rationale="Illegal mid-retry edit",
            proposed_after_wave=2,
            evidence_episodes=["TurnOffStove_s020"],
            call_contract=["Illegal mutation"],
        )

    # Bitwise prompt determinism across retry workers even as `episodic_memory.json` grows!
    b_before = build_autorescue_skill_bundle("TurnOffStove", store)
    store.record_episodic_experience(
        {"task": "TurnOffStove", "source_episode": "TurnOffStove_s020", "total_steps": 140, "lesson": "New retry note"}
    )
    b_after = build_autorescue_skill_bundle("TurnOffStove", store)
    assert b_before["sha256"] == b_after["sha256"]
    assert b_after["episodic_lessons_loaded"] == 0
    assert b_after["playbook_frozen"] is True

    # D. Circuit Breaker ignores initial/retired reports & duplicate calls from same episode, trips at >= 2 distinct retry episodes!
    store.record_playbook_health_report(
        task="TurnOffStove",
        source_episode="TurnOffStove_s001",
        grade="wrong",
        stage_tag="adaptive",
        playbook_sha256=freeze_rec["playbook_sha256"],
    )
    store.record_playbook_health_report(
        task="TurnOffStove",
        source_episode="TurnOffStove_s020",
        grade="wrong",
        stage_tag="rerun_02",
        playbook_sha256=freeze_rec["playbook_sha256"],
    )
    store.record_playbook_health_report(
        task="TurnOffStove",
        source_episode="TurnOffStove_s020",
        grade="wrong",
        stage_tag="rerun_02",
        playbook_sha256=freeze_rec["playbook_sha256"],
    )
    cb1 = store.check_wrong_circuit_breaker(
        "TurnOffStove",
        threshold=2,
        playbook_sha256=freeze_rec["playbook_sha256"],
        stage_tags=("rerun_02",),
    )
    assert cb1["tripped"] is False
    store.record_playbook_health_report(
        task="TurnOffStove",
        source_episode="TurnOffStove_s021",
        grade="wrong",
        stage_tag="rerun_02",
        playbook_sha256=freeze_rec["playbook_sha256"],
    )
    cb2 = store.check_wrong_circuit_breaker(
        "TurnOffStove",
        threshold=2,
        playbook_sha256=freeze_rec["playbook_sha256"],
        stage_tags=("rerun_02",),
    )
    assert cb2["tripped"] is True
    assert cb2["wrong_episodes"] == ["rerun_02:TurnOffStove_s020", "rerun_02:TurnOffStove_s021"]


# ---------------------------------------------------------------------------
# 11. Cross-Generation Recalibration (`G0 -> G1` Preserves Rescue Skills, Recalibrates Call/Return)
# ---------------------------------------------------------------------------
def test_cross_generation_recalibration_preserves_skills_and_recalibrates_call_return(
    tmp_path: Path,
) -> None:
    from autorescue.outer.wave_coach import WaveCoachTools

    g0_store = InnerLoopStore(tmp_path / "g0_inner_loop")
    g0_store.register_skill(
        name="physical_shaft_grasp",
        source="def physical_shaft_grasp():\n st = close_gripper(steps=12)\n return assert_contact_window(st)\n",
        description="Task-invariant physical shaft grasp + contact window check.",
        task="TurnOffStove",
        source_episode="TurnOffStove_s004",
    )
    c_g0 = g0_store.propose_playbook_candidate(
        task="TurnOffStove",
        rationale="G0 baseline student contracts.",
        proposed_after_wave=1,
        evidence_episodes=["TurnOffStove_s004"],
        call_contract=["G0 student jams early; step back 2 filmstrip frames on wakeup."],
        rewind_contract=["Pop poisoned anchor via REWIND_TO after two empty pinches."],
        return_contract=["G0 student cannot finish second stroke; hand back only within 15 deg of neutral."],
        student_policy_version="pi05-g0",
    )
    g0_store.adjudicate_wave_candidates(
        task="TurnOffStove",
        wave_index=2, wave_results=[
            {
                "source_id": "TurnOffStove_s004",
                "seed": 4,
                "clean_banked": True,
                "skills_reused_in_ep": ["physical_shaft_grasp"],
                "loaded_dispatch_hints_id": c_g0["id"],
            }
        ],
    )
    g0_store.freeze_playbook("TurnOffStove", student_policy_version="pi05-g0")

    # Transition to Generation 1 (`pi05-sft-g1`) in a new round store
    g1_store = InnerLoopStore(tmp_path / "g1_inner_loop")
    trans = g1_store.begin_new_student_generation(
        "TurnOffStove",
        new_student_policy_version="pi05-sft-g1",
        prior_store_dir=g0_store.store_dir,
    )
    assert trans["inherited_rescue_skills"] == ["physical_shaft_grasp"]
    assert len(trans["carried_rewind_contract"]) == 1
    assert len(trans["recalibrating_call_return_bullets"]) == 2
    assert g1_store.is_playbook_frozen("TurnOffStove") is False

    # Active G1 Playbook keeps physical Rescue skill + [Rewind], while [Call]/[Return] are empty awaiting G1 calibration!
    pb_g1 = g1_store.resolve_active_playbook("TurnOffStove", include_candidates=False)
    assert [s["name"] for s in pb_g1["rescue_skills"]] == ["physical_shaft_grasp"]
    assert pb_g1["call_contract"] == []
    assert len(pb_g1["rewind_contract"]) == 1
    assert pb_g1["return_contract"] == []

    # Coach in G1 collection can inspect archived G0 Call/Return references via `read_current_playbook`!
    coach_g1 = WaveCoachTools(
        run_dir=tmp_path,
        inner_store=g1_store,
        task="TurnOffStove",
        wave_index=1,
        wave_results=[],
        student_policy_version="pi05-sft-g1",
    )
    pb_view = coach_g1.read_current_playbook()
    assert len(pb_view["recalibration_references"]) == 1
    assert pb_view["recalibration_references"][0]["student_policy_version"] == "pi05-g0"

    # Freeze G1, then verify `begin_new_student_generation` is 100% idempotent on resume (does NOT unfreeze G1!)
    g1_store.freeze_playbook("TurnOffStove", student_policy_version="pi05-sft-g1")
    assert g1_store.is_playbook_frozen("TurnOffStove") is True
    trans_resume = g1_store.begin_new_student_generation(
        "TurnOffStove",
        new_student_policy_version="pi05-sft-g1",
        prior_store_dir=g0_store.store_dir,
    )
    assert trans_resume["new_student_policy_version"] == "pi05-sft-g1"
    assert g1_store.is_playbook_frozen("TurnOffStove") is True


# ---------------------------------------------------------------------------
# 12. End-to-End 3-Phase Zero-Waste SFT Pipeline & Resume Idempotency
# ---------------------------------------------------------------------------

def test_fast_egl_state_digest_physics_replay_and_playbook_char_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import pickle

    from autorescue.core import sim_io

    # 1. Playbook contracts up to 400 words / 3200 chars (e.g. ~2200 chars) are accepted cleanly
    store = InnerLoopStore(tmp_path / "pb_store")
    long_c1 = "[Call] " + ("When mobile base settles near stove panel, step back to highest pre-stall progress frame on filmstrip. " * 4).strip()
    long_c2 = "[Call] " + ("If wrist camera already shows centered knob at default S_0, stay on S_0 without extra rewind overhead. " * 4).strip()
    long_rw1 = "[Rewind] " + ("Slice via COMMIT_SUBSTEP at tau_k whenever rotary progress peaks mid-program before wrist slip occurs. " * 4).strip()
    long_rw2 = "[Rewind] " + ("After two failed rotary strokes on the same anchor, pop via REWIND_TO instead of repeating REWIND_CURRENT. " * 4).strip()
    long_rt1 = "[Return] " + ("Invoke execute_vla_return only when 6D Return Card shows ENGAGED_CLOSE and low k_std dispersion. " * 4).strip()
    joined_len = sum(len(x) for x in (long_c1, long_c2, long_rw1, long_rw2, long_rt1)) + 4
    assert 1_850 < joined_len < 3_200
    validated = store.validate_playbook_contracts(
        task="TurnOffStove",
        call_contract=[long_c1, long_c2],
        rewind_contract=[long_rw1, long_rw2],
        return_contract=[long_rt1],
    )
    assert len(validated["bullets"]) == 5

    # 2. Fast pure-physics `strict_replay_from_t0(..., backend=backend)` disables observables during replay & restores them
    class _ToggleObs:
        def __init__(self) -> None:
            self._enabled = True
            self.disable_calls = 0
            self.enable_calls = 0

        def set_enabled(self, flag: bool) -> None:
            self._enabled = bool(flag)
            if flag:
                self.enable_calls += 1
            else:
                self.disable_calls += 1

    class _ReplayBackend:
        def __init__(self) -> None:
            self.steps = 0
            self.state_vec = np.array([0.0, 1.0, 2.0], dtype=np.float64)
            self.obs_cam = _ToggleObs()
            self.env = SimpleNamespace(
                action_spec=(-np.ones(12, dtype=np.float32), np.ones(12, dtype=np.float32)),
                _observables={"robot0_agentview_left_image": self.obs_cam},
                sim=SimpleNamespace(get_state=lambda: SimpleNamespace(flatten=lambda: self.state_vec.copy())),
            )

        def snapshot(self) -> dict[str, np.ndarray]:
            return {"integration": np.r_[float(self.steps), self.state_vec]}

        def step(self, action: np.ndarray) -> Any:
            assert self.obs_cam._enabled is False, "Camera observable must be disabled during pure-physics replay!"
            self.steps += 1
            self.state_vec = self.state_vec + np.asarray(action[:3], dtype=np.float64) * 0.1
            return SimpleNamespace(
                observation=None,
                success=(self.steps == 3),
                terminated=False,
                truncated=False,
            )

        def verify(self) -> bool:
            return bool(self.steps == 3)

    b = _ReplayBackend()
    init_dir = tmp_path / "initial"
    init_dir.mkdir()
    snap_payload = {"steps": 0, "state_vec": b.state_vec.copy()}
    np.savez(
        init_dir / "state.npz",
        serialized_state_u8=np.frombuffer(pickle.dumps(snap_payload), dtype=np.uint8),
        sim_state_flattened=b.state_vec.copy(),
        mj_integration=b.snapshot()["integration"].copy(),
    )

    def _restore_replay(backend_obj: _ReplayBackend, snap_dict: dict[str, Any]) -> None:
        backend_obj.steps = int(snap_dict["steps"])
        backend_obj.state_vec = np.asarray(snap_dict["state_vec"], dtype=np.float64).copy()

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_replay)

    # Record 3 steps using fast `state_digest` (no `.observe()` call required!)
    tr = sim_io.new_trace(b)
    b.obs_cam.set_enabled(False)
    for k in range(3):
        act = np.zeros(12, dtype=np.float32)
        act[0] = 0.5 * (k + 1)
        sim_io.record_step(b, act, tr)
    b.obs_cam.set_enabled(True)
    ref = sim_io.trace_arrays(tr)

    sr = sim_io.strict_replay_from_t0(init_dir, ref, backend=b)
    assert sr["strict_replay_passed"] is True
    assert sr["max_abs_diff"] == 0.0
    assert sr["physics_bitwise_exact"] is True
    assert sr["final_success"] is True
    assert b.obs_cam._enabled is True  # restored after replay!

    # 3. `is_banked_clean_rescue` accepts both legacy OSMesa & new fast-EGL physics-verified successes
    spec = importlib.util.spec_from_file_location(
        "run_autorescue_round_check",
        Path(__file__).resolve().parents[1] / "scripts" / "run_autorescue_round.py",
    )
    assert spec is not None and spec.loader is not None
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)

    assert rr.is_banked_clean_rescue({"status": "completed", "success": True, "strict_replay": sr}) is True
    assert (
        rr.is_banked_clean_rescue(
            {
                "status": "completed",
                "success": False,
                "strict_replay": {"strict_replay_passed": None, "skipped_reason": "episode_not_succeeded"},
            }
        )
        is False
    )


def test_rolling_worker_pool_straggler_refill_and_dual_openpi_sharding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import threading

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_autorescue_round as rr

    # 1. Sharding requires an explicit port list, even if an adjacent port is open.
    monkeypatch.delenv("AUTORESCUE_OPENPI_PORTS", raising=False)
    monkeypatch.setattr(rr, "_is_local_port_open", lambda port, timeout_s=0.08: False)
    assert rr._resolve_worker_openpi_port(8765, 100) == 8765
    assert rr._resolve_worker_openpi_port(8765, 101) == 8765

    monkeypatch.setattr(rr, "_is_local_port_open", lambda port, timeout_s=0.08: int(port) == 8766)
    assert rr._resolve_worker_openpi_port(8765, 100) == 8765
    assert rr._resolve_worker_openpi_port(8765, 101) == 8765
    monkeypatch.setenv("AUTORESCUE_OPENPI_PORTS", "8765,8766")
    assert rr._resolve_worker_openpi_port(8765, 101) == 8766

    # 2. Rolling worker pool refills fast/0-token slots immediately while a straggler (seed 0) is still blocked!
    straggler_started = threading.Event()
    refill_finished_while_straggler_blocked = threading.Event()

    run_dir = tmp_path / "rolling_run"
    run_dir.mkdir()
    inner_store = InnerLoopStore(run_dir / "inner_loop")
    freeze_rec = inner_store.freeze_playbook("TurnOffStove")
    mf = RoundManifest(
        round_id="rolling_test",
        experiment="rolling_test",
        task="TurnOffStove",
        target_clean_trajectories=4,
        max_trial_budget=3,
        parallel_workers=2,
        codebase_sha256="a" * 64,
        candidate_seeds=[0, 1, 2, 3, 4],
    )
    mf_path = run_dir / "round_manifest.json"
    mf.save(mf_path)

    def _mock_worker(
        manifest_path: Path,
        task: str,
        seed: int,
        wave_index: int,
        *,
        stage_tag: str = "rerun_02",
    ) -> dict[str, Any]:
        sid = f"{task}_s{seed:03d}"
        if seed == 0:
            straggler_started.set()
            assert refill_finished_while_straggler_blocked.wait(timeout=2.0), (
                "Rolling pool failed to refill slot while straggler seed 0 was still running!"
            )
            return {
                "source_id": sid,
                "seed": 0,
                "wave_index": wave_index,
                "stage_tag": stage_tag,
                "status": "completed",
                "teacher_started": True,
                "success": True,
                "clean_banked": True,
                "newly_banked_unique": True,
                "effective_tokens": 100,
            }
        straggler_started.wait(timeout=2.0)
        if seed == 1:
            # 0-Token self-success -> must NOT consume max_trial_budget=3, freeing slot for seed 2 -> seed 3!
            return {
                "source_id": sid,
                "seed": 1,
                "wave_index": wave_index,
                "stage_tag": stage_tag,
                "status": "skipped_student_succeeded",
                "teacher_started": False,
                "success": False,
                "clean_banked": False,
                "newly_banked_unique": False,
                "effective_tokens": 0,
            }
        if seed == 3:
            refill_finished_while_straggler_blocked.set()
        return {
            "source_id": sid,
            "seed": seed,
            "wave_index": wave_index,
            "stage_tag": stage_tag,
            "status": "completed",
            "teacher_started": True,
            "success": True,
            "clean_banked": True,
            "newly_banked_unique": True,
            "effective_tokens": 100,
        }

    monkeypatch.setattr(rr, "_spawn_worker_subprocess", _mock_worker)
    all_res: list[dict[str, Any]] = []
    rows, cursor, cb = rr._run_rolling_seed_pool(
        manifest_path=mf_path,
        manifest=mf,
        run_dir=run_dir,
        inner_store=inner_store,
        pool_seeds=[0, 1, 2, 3, 4],
        wave_index=2,
        stage_tag="rerun_02",
        max_workers=2,
        all_results=all_res,
        wave_adjudications={},
        wave_coach_reports={},
        frozen_playbook_sha256=freeze_rec["playbook_sha256"],
    )
    assert not cb["tripped"]
    # Seeds 0 (teacher #1), 1 (0-token skip), 2 (teacher #2), 3 (teacher #3) ran; seed 4 blocked by max_trial_budget=3!
    assert cursor == 4
    assert sorted(int(r["seed"]) for r in rows) == [0, 1, 2, 3]
    assert sum(1 for r in all_res if r.get("teacher_started") is True) == 3


def test_return_head_pure_facts_and_rollback_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pure-facts Return Head (no pending_attempt block) and switchable sim rollback vs physical brake."""
    import sys
    import types

    import autorescue.harness as hmod

    mf = RoundManifest(
        round_id="r_test",
        experiment="test_exp",
        task="TurnOffStove",
        allow_sim_return_rollback=False,
    )
    assert mf.allow_sim_return_rollback is False

    # Stub upstream autodagger.integrations.openpi for offline unit testing
    fake_autodagger = types.ModuleType("autodagger")
    fake_integrations = types.ModuleType("autodagger.integrations")
    fake_openpi = types.ModuleType("autodagger.integrations.openpi")

    class _FakeStudentChunk:
        def __init__(self, replan_steps: int = 16, action_horizon: int = 50) -> None:
            self.replan_steps = replan_steps
            self.pending: list[np.ndarray] = []

        def load(self, actions: np.ndarray, call_idx: int) -> None:
            self.pending = [np.asarray(actions[i], dtype=np.float64) for i in range(self.replan_steps)]

        def pop(self) -> tuple[np.ndarray, int, int]:
            act = self.pending.pop(0)
            return act, 0, 0

    fake_openpi.StudentChunk = _FakeStudentChunk
    fake_openpi.robocasa_policy_input = lambda obs: {"obs": True}
    fake_openpi.panda_omron_action = lambda env, pred, clip_continuous=True: (np.zeros(12, dtype=np.float64), {})
    monkeypatch.setitem(sys.modules, "autodagger", fake_autodagger)
    monkeypatch.setitem(sys.modules, "autodagger.integrations", fake_integrations)
    monkeypatch.setitem(sys.modules, "autodagger.integrations.openpi", fake_openpi)
    monkeypatch.setattr(hmod, "ensure_upstream_autodagger_on_path", lambda: None)

    class _FakeClient:
        def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
            acts = np.zeros((50, 7), dtype=np.float64)
            acts[:, 0] = 0.2
            acts[:, 6] = 1.0
            return {"actions": acts}

        def close(self) -> None:
            pass

    monkeypatch.setattr(hmod, "open_pi05_client", lambda port: _FakeClient())

    k_mat = np.array([[180.0, 0.0, 112.0], [0.0, 180.0, 112.0], [0.0, 0.0, 1.0]])
    c2w = np.eye(4)
    c2w[:3, 3] = [0.4, -0.2, 0.835]
    dummy_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    dummy_depth = np.full((224, 224), 0.095, dtype=np.float64)

    monkeypatch.setattr(
        hmod,
        "rgbd_observe",
        lambda backend, cam, projs: {
            "rgb": dummy_rgb,
            "depth_m": dummy_depth,
            "intrinsic": k_mat,
            "camera_to_world": c2w,
            "camera": cam,
        },
    )
    monkeypatch.setattr(
        hmod,
        "render_top_left_views",
        lambda backend: {"left": dummy_rgb, "right": dummy_rgb, "wrist": dummy_rgb},
    )
    monkeypatch.setattr(
        hmod,
        "extract_proprio_summary",
        lambda backend: {
            "eef_pos": [0.4, -0.2, 0.92],
            "eef_quat": [0.0, 0.7071, 0.7071, 0.0],
            "opening_m": 0.04,
            "fingers_stopped": False,
        },
    )
    monkeypatch.setattr(hmod, "make_full_snapshot", lambda backend, trace, log, grip: {"snap_step": len(log)})
    monkeypatch.setattr(hmod, "state_digest", lambda backend: {"obs_id": 1})
    monkeypatch.setattr(hmod, "public_observation", lambda obs, steps: {"control_step": steps})

    restore_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        hmod,
        "restore_full_snapshot",
        lambda backend, session, snap: restore_calls.append(snap),
    )

    class _FakeCC:
        def get_controller_base_pose(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros(3), np.eye(3)

    class _FakeArmCtrl:
        def __init__(self, backend: Any) -> None:
            self.cc = _FakeCC()

        def pose(self) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0.4, -0.2, 0.92]), np.array([0.0, 0.7071, 0.7071, 0.0])

    monkeypatch.setattr(hmod, "PandaArmControl", _FakeArmCtrl)

    def _make_stub_service(allow_rollback: bool) -> Any:
        svc = object.__new__(hmod.AutoRescueService)
        svc.root = tmp_path / ("sim" if allow_rollback else "real")
        svc.root.mkdir(parents=True, exist_ok=True)
        svc.seed = 7
        svc.task_lang = "turn off the front burner"
        svc.openpi_port = 8765
        svc.allow_sim_return_rollback = allow_rollback
        svc.min_vla_return_keep_gain = 0.08
        svc.return_inspections = 0
        svc.return_executions = 0
        svc.return_partial_recalls = 0
        svc.return_succeeded = False
        svc.pending_attempt = True  # verify inspect does NOT block when pending_attempt=True!
        svc.memory_ops_log = []
        svc._query_progress = lambda imgs: [0.31 for _ in imgs]  # no progress gain (+0.01 < 0.08)
        svc.current_images = lambda: []

        svc.tree = RewindTree()
        svc.tree.init_root(
            {"snap_step": 0},
            fork_step=16,
            student_prefix_actions=[np.zeros(12, dtype=np.float64) for _ in range(16)],
            progress_score=0.30,
            opening_m=0.04,
        )

        class _FakeEnv:
            def _check_success(self) -> bool:
                return False

        class _FakeBackend:
            env = _FakeEnv()

            def observe(self) -> dict[str, Any]:
                return {}

        class _FakeSession:
            def __init__(self) -> None:
                self.max_steps = 200
                self.total_steps = 16
                self.trace: dict[str, Any] = {
                    "observations": [{"obs_id": 1}],
                    "actions": [np.zeros(12, dtype=np.float64)],
                }
                self.step_actions_log = [np.zeros(12, dtype=np.float64)]
                self._last_grip_cmd = -1.0

            def step_actions(self, branch_id: str, acts: list[np.ndarray]) -> dict[str, Any]:
                for a in acts:
                    self.total_steps += 1
                    self.trace["actions"].append(np.asarray(a, dtype=np.float64))
                    self.step_actions_log.append(np.asarray(a, dtype=np.float64))
                return {"executed": len(acts)}

        svc.backend = _FakeBackend()
        svc.session = _FakeSession()
        return svc

    # 1. inspect_vla_return_card succeeds even when pending_attempt=True, returning pure objective facts
    svc_sim = _make_stub_service(allow_rollback=True)
    meta, imgs = svc_sim._handle_inspect_return_card()
    assert meta["pending_rewind_decision"] is True
    assert meta["sim_return_rollback_enabled"] is True
    assert "readiness" not in meta
    assert len(meta["vla_4_predictions"]) == 4
    assert len(imgs) == 2

    # 2. Simulation mode (`allow_sim_return_rollback=True`): stalls -> restores pre_vla_snap (`S_0`)
    svc_sim.pending_attempt = False
    restore_calls.clear()
    res_sim, _ = svc_sim._handle_execute_vla_return(max_steps=16)
    assert res_sim["return_outcome"] == "STALLED_REWOUND_TO_ANCHOR"
    assert res_sim["sim_return_rollback_enabled"] is True
    assert len(restore_calls) == 1
    assert svc_sim.tree.active_anchor_id == "S_0"

    # 3. Real-robot mode (`allow_sim_return_rollback=False`): stalls -> NEVER calls restore_full_snapshot, commits physical brake!
    svc_real = _make_stub_service(allow_rollback=False)
    svc_real.pending_attempt = False
    restore_calls.clear()
    res_real, _ = svc_real._handle_execute_vla_return(max_steps=16)
    assert res_real["return_outcome"] == "PHYSICAL_BRAKE_RECALL"
    assert res_real["sim_return_rollback_enabled"] is False
    assert len(restore_calls) == 0
    assert res_real["kept_vla_steps"] == 16
    assert svc_real.tree.active_anchor_id == "S_1"


def test_v35_coach_requires_skill_and_clone_library(tmp_path: Path) -> None:
    """Verify v3.5 Coach requires a Python rescue_skill on cold start and InnerLoopStore clones for a frozen library."""
    from autorescue.outer.wave_coach import WaveCoachTools

    mf_fp = RoundManifest(
        round_id="r_probe",
        experiment="probe_exp",
        task="CloseBlenderLid",
        pipeline_mode="adaptive_symptom",
    )
    assert mf_fp.pipeline_mode == "adaptive_symptom"

    store = InnerLoopStore(tmp_path / "run1" / "inner_loop")
    wave_res = [{"source_id": "CloseBlenderLid_s003", "seed": 3, "clean_banked": True}]
    tools = WaveCoachTools(
        run_dir=tmp_path / "run1",
        inner_store=store,
        task="CloseBlenderLid",
        wave_index=1,
        wave_results=wave_res,
        require_skill_when_empty=True,
    )

    # Contracts-only proposal MUST be rejected when `require_skill_when_empty=True` and task has 0 promoted skills!
    with pytest.raises(ValueError, match="0 promoted Python rescue skills"):
        tools.propose_wave_update(
            rationale="Only proposing text bullets without a Python skill.",
            playbook_contracts={
                "call_contract": ["[Call] Keep default S_0 unless collision precedes wake."],
                "rewind_contract": ["[Rewind] Commit only contact-asserted grasps."],
                "return_contract": ["[Return] Hand back when 4 VLA samples align."],
            },
            target_failed_seeds=[6],
        )

    # Including an AST-clean Python rescue_skill succeeds!
    prop = tools.propose_wave_update(
        rationale="Distill grounded lid grasp helper + 4-node contracts.",
        rescue_skill={
            "name": "grasp_lid_with_assertion",
            "description": "Approach lid target, close gripper, lift slightly, and return contact assertion.",
            "source": (
                "def grasp_lid_with_assertion(lid_xyz):\n"
                "    st = guarded_grasp(lid_xyz, goal_quat='level', clearance=0.06, lift=0.05)\n"
                "    return assert_contact_window(st, min_open_m=0.002, max_open_m=0.075, min_disp_m=0.03)\n"
            ),
        },
        playbook_contracts={
            "call_contract": ["[Call] Keep default S_0 unless collision precedes wake."],
            "rewind_contract": ["[Rewind] Commit only contact-asserted grasps."],
            "return_contract": ["[Return] Hand back when 4 VLA samples align."],
        },
        target_failed_seeds=[6],
    )
    assert prop["staged_rescue_skill"]["name"] == "grasp_lid_with_assertion"

    adj = store.adjudicate_wave_candidates(
        task="CloseBlenderLid",
        wave_index=2, wave_results=[
            {"seed": 3, "source_id": "CloseBlenderLid_s003", "clean_banked": True, "skills_reused_in_ep": ["grasp_lid_with_assertion"]},
            {"seed": 6, "source_id": "CloseBlenderLid_s006", "clean_banked": True, "skills_reused_in_ep": ["grasp_lid_with_assertion"]},
        ],
    )
    assert adj["promoted_skills"] == ["grasp_lid_with_assertion"]

    # Clone into a new store and verify SHA-256 freeze!
    probe_store = InnerLoopStore(tmp_path / "probe_h1" / "inner_loop")
    clone_rec = probe_store.clone_promoted_from(tmp_path / "run1", "CloseBlenderLid")
    assert clone_rec["cloned_skills"] == ["grasp_lid_with_assertion"]
    freeze_rec = probe_store.freeze_playbook("CloseBlenderLid")
    assert freeze_rec["frozen"] is True
    bundle = build_autorescue_skill_bundle("CloseBlenderLid", probe_store)
    assert "grasp_lid_with_assertion" in bundle["loaded_skill_names"]
    assert "Prefer Calling First" in bundle["content"]


def test_v36_inner_loop_cegis_dry_run_and_surface_frame(tmp_path: Path) -> None:
    """Verify all 4 AutoRescue v3.6 inner-loop upgrades:
    1) Layout-invariant `local_surface_frame`, idempotent `gripper_state(state)`, 73mm `newly_grasped` & purged world-Y poison;
    2) Multimodal `inspect_episode_visuals`, `read_base_primitives` schema visibility, & mandatory CEGIS `dry_run_on_snapshot`;
    3) Noun-blind atomic skill enforcement (`require_skill_when_empty=False`, rejects `blender_cap_stage`) & multi-try proposal;
    4) Decoupled skill vs contract Verifier attribution + `N>=3` guard net-gain gate (`#0->1 > #1->0`).
    """
    from PIL import Image

    from autorescue.nodes.rescue_node import AUTORESCUE_V3_SKILL_MD, RAW_BASE_PRIMITIVES_PY
    from autorescue.nodes.rewind_head import TrajectoryCleanlinessScorer
    from autorescue.outer.wave_coach import WaveCoachTools, _build_multimodal_coach_content_items

    # --- 1. Static poison purged + local_surface_frame + gripper_state(state) idempotence + 73mm grasp ---
    assert "axis_world=[0, 1, 0]" not in AUTORESCUE_V3_SKILL_MD
    assert "local_surface_frame" in AUTORESCUE_V3_SKILL_MD

    ns: dict[str, Any] = {}
    ns["robot_capabilities"] = lambda: {
        "control_step": 12,
        "eef_position": [2.20, -1.00, 0.92],
        "eef_quaternion_xyzw": [0.0, 0.707107, 0.707107, 0.0],
        "arm_joints": [
            {"name": f"robot0_joint{i}", "position_rad": 0.1, "lower_rad": -2.7, "upper_rad": 2.7, "margin_rad": 1.2, "near_limit": False}
            for i in range(1, 8)
        ],
    }
    ns["observe"] = lambda: {"control_step": 12, "values": {"robot0_gripper_qpos": [0.0365, -0.0365]}}
    exec(RAW_BASE_PRIMITIVES_PY, ns, ns)

    # Idempotent `gripper_state(state)` preserves wrist_pos_margin_rad & 73mm grasp_confirmed (fixes s195 crash!)
    st1 = ns["gripper_state"]()
    st2 = ns["gripper_state"](st1)
    assert st2["finger_opening_m"] == pytest.approx(0.073, abs=1e-4)
    assert st2["grasp_confirmed"] is True
    assert st2["wrist_pos_margin_rad"] > 2.0
    assert ns["assert_contact_window"](st2)["assertion_passed"] is True

    # Layout-invariant `local_surface_frame`: side-mounted stove along Y at X=2.41 -> shaft_axis = [+1, 0, 0]!
    frm_side = ns["local_surface_frame"]([2.41, -1.00, 0.88], peer_xyz=[2.41, -0.90, 0.88], eef_pos=[2.10, -1.00, 0.92], pitch_deg=0.0)
    assert frm_side["shaft_axis"] == [1.0, 0.0, 0.0]
    assert ns["quat_rotate_vec"](frm_side["approach_quat"], [0.0, 0.0, 1.0]) == pytest.approx([1.0, 0.0, 0.0], abs=1e-4)

    # Top-mounted horizontal cooktop -> shaft_axis = [0, 0, 1], approach_axis = [0, 0, -1]!
    frm_top = ns["local_surface_frame"]([2.41, -1.00, 0.94], top_mounted=True)
    assert frm_top["shaft_axis"] == [0.0, 0.0, 1.0]
    assert frm_top["approach_axis"] == [0.0, 0.0, -1.0]

    # 73mm Blender cap lift with slight VLM progress dip (-0.04) is recognized as `newly_grasped` & allowed to COMMIT_END!
    scorer = TrajectoryCleanlinessScorer()
    rep_73mm = scorer.score_attempt(
        actions=np.tile(np.array([[0.0, 0.0, 0.2, 0, 0, 0, 1.0, 0, 0, 0, 0, -1.0]]), (16, 1)),
        eef_positions=[np.array([0.0, 0.0, 0.95 + 0.005 * i]) for i in range(17)],
        eef_quats=[np.array([0.7071, 0.7071, 0.0, 0.0]) for _ in range(17)],
        opening_trace_m=[0.079] * 4 + [0.073] * 13,
        start_progress=0.45,
        end_progress=0.41,
        stage_result={"assertion_passed": True, "contact_verdict": "GRASP_SOLID"},
    )
    assert rep_73mm.allow_commit_end is True
    assert rep_73mm.recommended_op == "COMMIT_END"

    # --- 2 & 3. Multimodal visuals + schema visibility + noun-blind firewall + CEGIS dry-run + multi-try proposal ---
    run_root = tmp_path / "v36_run"
    ep_dir = run_root / "episodes" / "TurnOffStove_s189"
    (ep_dir / "call_head").mkdir(parents=True)
    (ep_dir / "execution" / "attempt_strips").mkdir(parents=True)
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(ep_dir / "call_head" / "call_head_5frame_filmstrip.png")
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(ep_dir / "execution" / "attempt_strips" / "attempt_01.png")

    store = InnerLoopStore(run_root / "inner_loop")

    def _mock_dry_runner(**kwargs: Any) -> dict[str, Any]:
        src = str(kwargs.get("skill_source") or "") + "\n" + str(kwargs.get("test_code") or "")
        if "point_world" in src:
            return {"program_ok": False, "error": "KeyError: 'point_world'", "executed_steps": 0, "task_success": False}
        return {"program_ok": True, "error": None, "executed_steps": 25, "task_success": False}

    coach = WaveCoachTools(
        run_dir=run_root,
        inner_store=store,
        task="TurnOffStove",
        wave_index=1,
        wave_results=[
            {"source_id": "TurnOffStove_s180", "seed": 180, "clean_banked": True},
            {"source_id": "TurnOffStove_s189", "seed": 189, "clean_banked": False},
        ],
        require_dry_run_for_skill=True,
        snapshot_dry_runner=_mock_dry_runner,
    )

    # Schema visibility exposes exact `point_xyz` key
    prims = coach.read_base_primitives(include_full_source=True)
    assert '"point_xyz"' in prims["return_schemas"]["triangulate(cam_a, [u_a, v_a], cam_b, [u_b, v_b])"]

    # Multimodal visual inspection emits `inputImage` items without leaking base64 into clean JSON
    vis_raw = {"ok": True, "data": coach.inspect_episode_visuals("TurnOffStove_s189")}
    clean_json, content_items = _build_multimodal_coach_content_items(vis_raw, tmp_path / "ws", 1)
    assert "_vision_png_paths" not in clean_json["data"]
    assert len(clean_json["data"]["workspace_image_files"]) == 2
    assert sum(1 for it in content_items if it["type"] == "inputImage") == 2

    # Contracts-only proposal succeeds cleanly (`require_skill_when_empty=False` default), AND can be revised later!
    p_contracts_only = coach.propose_wave_update(
        rationale="Initial contract-only draft before testing skill.",
        playbook_contracts={"call_contract": ["[Call] Keep default S_0 when active ridge is clear."]},
        target_failed_seeds=[189],
    )
    assert p_contracts_only["staged_rescue_skill"] is None

    # Task-noun skill name (`blender_cap_stage` / `stove_knob_macro`) is blocked by `enforce_noun_blind=True`!
    with pytest.raises(ValueError, match="appliance noun"):
        coach.dry_run_on_snapshot(
            source_id="TurnOffStove_s189",
            skill_name="stove_knob_macro",
            skill_source="def stove_knob_macro(p):\n    return gripper_state()\n",
            test_code="result = stove_knob_macro([0, 0, 0])",
        )

    # Buggy skill using `point_world` fails dry-run -> blocked from `propose_wave_update`!
    bad_src = "def normal_aligned_pinch(uv_l, uv_r):\n    pt = triangulate('left', uv_l, 'right', uv_r)['point_world']\n    return guarded_grasp(pt)\n"
    dr_bad = coach.dry_run_on_snapshot(
        source_id="TurnOffStove_s189",
        skill_name="normal_aligned_pinch",
        skill_source=bad_src,
        test_code="result = normal_aligned_pinch([120, 120], [120, 120])",
    )
    assert dr_bad["program_ok"] is False
    with pytest.raises(ValueError, match="NOT been tested via `dry_run_on_snapshot`"):
        coach.propose_wave_update(
            rationale="Try staging broken skill before fixing KeyError.",
            rescue_skill={"name": "normal_aligned_pinch", "description": "Stereo ground and pinch along local normal.", "source": bad_src},
        )

    # Fixed skill using `point_xyz` passes dry-run -> multi-try `propose_wave_update` succeeds!
    good_src = (
        "def normal_aligned_pinch(uv_l, uv_r):\n"
        "    pt = triangulate('left', uv_l, 'right', uv_r)['point_xyz']\n"
        "    frm = local_surface_frame(pt)\n"
        "    st = guarded_grasp(pt, goal_quat=frm['approach_quat'], lift=0.0)\n"
        "    return assert_contact_window(st)\n"
    )
    dr_good = coach.dry_run_on_snapshot(
        source_id="TurnOffStove_s189",
        skill_name="normal_aligned_pinch",
        skill_source=good_src,
        test_code="result = normal_aligned_pinch([120, 120], [120, 120])",
    )
    assert dr_good["program_ok"] is True
    p_final = coach.propose_wave_update(
        rationale="Promote dry-run verified normal_aligned_pinch + contracts.",
        rescue_skill={"name": "normal_aligned_pinch", "description": "Stereo ground and pinch along local normal.", "source": good_src},
        playbook_contracts={"call_contract": ["[Call] Keep default S_0 when active ridge is clear."]},
        target_failed_seeds=[189],
    )
    assert p_final["staged_rescue_skill"]["name"] == "normal_aligned_pinch"



def test_v37_contrastive_rewind_mining_and_rescue_contract_slot(tmp_path: Path) -> None:
    """Verify v3.7 Contrastive Rewind Mining (`S_k: Rewound Failed -> Committed Winner`), `[Rescue]` contract slot, and self-succeeded wave filtering."""
    from autorescue.outer.wave_coach import WaveCoachTools

    run_dir = tmp_path / "run_v37"
    ep_exec = run_dir / "episodes" / "OpenDrawer_s012" / "execution"
    prog_dir = ep_exec / "programs"
    prog_dir.mkdir(parents=True)

    (prog_dir / "001_pull_shallow.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "pull_shallow",
                "source": "pt = triangulate('left', [120, 140], 'right', [118, 140])['point_xyz']\nguarded_grasp(pt, clearance=0.08, lift=0.0)\n",
                "syntax_ok": True,
                "linter_ok": True,
            }
        ),
        encoding="utf-8",
    )
    (prog_dir / "002_pull_deep_normal.json").write_text(
        json.dumps(
            {
                "version": 2,
                "name": "pull_deep_normal",
                "source": "pt = triangulate('left', [120, 140], 'right', [118, 140])['point_xyz']\nfrm = local_surface_frame(pt)\nguarded_grasp(pt, goal_quat=frm['approach_quat'], clearance=0.04, lift=0.0)\nnudge(vec_scale(frm['normal_outward'], 0.16), gripper='close', steps=25)\n",
                "syntax_ok": True,
                "linter_ok": True,
            }
        ),
        encoding="utf-8",
    )

    events = [
        {
            "tool": "run_program",
            "arguments": {"version": 1},
            "result": {
                "ok": True,
                "data": {
                    "executed_steps": 35,
                    "task_success": False,
                    "start_progress": 0.42,
                    "end_progress": 0.41,
                    "cleanliness": {"idle_stall_steps": 6, "empty_pinch_steps": 14},
                },
            },
        },
        {
            "tool": "rewind_or_commit",
            "arguments": {"op": "REWIND_CURRENT", "reason": "shallow grasp slipped off handle"},
            "result": {"ok": True, "data": {"op": "REWIND_CURRENT", "active_anchor_id": "S_0"}},
        },
        {
            "tool": "run_program",
            "arguments": {"version": 2},
            "result": {
                "ok": True,
                "data": {
                    "executed_steps": 55,
                    "task_success": True,
                    "start_progress": 0.42,
                    "end_progress": 0.96,
                    "cleanliness": {"idle_stall_steps": 0, "empty_pinch_steps": 0},
                },
            },
        },
        {
            "tool": "rewind_or_commit",
            "arguments": {"op": "COMMIT_END", "reason": "drawer opened cleanly along outward normal"},
            "result": {"ok": True, "data": {"op": "COMMIT_END", "active_anchor_id": "S_1"}},
        },
    ]
    (ep_exec / "agent_log.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    store = InnerLoopStore(run_dir / "inner_loop")
    wave_rows = [
        {
            "source_id": "OpenDrawer_s012",
            "seed": 12,
            "status": "completed",
            "teacher_started": True,
            "success": True,
            "clean_banked": True,
            "anchor_chain": ["S_0", "S_1"],
            "attempt_count": 2,
            "effective_tokens": 210000,
        }
    ]
    coach = WaveCoachTools(
        run_dir=run_dir,
        inner_store=store,
        task="OpenDrawer",
        wave_index=1,
        wave_results=wave_rows,
        student_policy_version="pi05-baseline",
        require_dry_run_for_skill=False,
    )

    mined = coach.extract_contrastive_rewind_pairs()
    assert mined["contrastive_pairs_count"] == 1
    pair = mined["contrastive_pairs"][0]
    assert pair["anchor_id"] == "S_0"
    assert pair["rewound_attempt"]["version"] == 1
    assert pair["rewound_attempt"]["empty_pinch_steps"] == 14
    assert pair["winning_attempt"]["version"] == 2
    assert "normal_outward" in pair["winning_attempt"]["source"]

    prop = coach.propose_wave_update(
        rationale="Distill outward-normal pull contract from S_0 contrastive rewind pair.",
        playbook_contracts={
            "rescue_contract": [
                "[Rescue] Align pinch quaternion with local_surface_frame(pt)['approach_quat'] and pull along normal_outward.",
            ],
            "rewind_contract": [
                "[Rewind] Rewind immediately via REWIND_CURRENT if finger_opening_m < 0.0012 after handle close.",
            ],
        },
    )
    cid = prop["staged_playbook_contracts"]["id"]

    # Verify self-succeeded rows do NOT dilute wave_rate in adjudicate_wave_candidates!
    adj_w2 = store.adjudicate_wave_candidates(
        task="OpenDrawer",
        wave_index=2,
        wave_results=[
            {"seed": 20, "status": "skipped_student_succeeded", "teacher_started": False, "clean_banked": False},
            {"seed": 21, "status": "skipped_student_succeeded", "teacher_started": False, "clean_banked": False},
            {"seed": 22, "source_id": "OpenDrawer_s022", "status": "completed", "teacher_started": True, "clean_banked": True, "loaded_dispatch_hints_id": cid},
            {"seed": 23, "source_id": "OpenDrawer_s023", "status": "completed", "teacher_started": True, "clean_banked": False, "loaded_dispatch_hints_id": cid},
        ],
        prior_rescue_rate=0.60,
    )
    assert adj_w2["promoted_dispatch_hints"] == cid

    # Verify `[Rescue]` + `[Rewind]` contracts carry cleanly across VLA generations (`G0 -> G1_WiSE`) without recalibration flag!
    gen2_store = InnerLoopStore(tmp_path / "run_v37_r2" / "inner_loop")
    gen2_meta = gen2_store.begin_new_student_generation(
        "OpenDrawer",
        new_student_policy_version="pi05-g1-wise",
        prior_store_dir=store.store_dir,
    )
    assert len(gen2_meta["carried_rescue_contract"]) == 1
    assert len(gen2_meta["carried_rewind_contract"]) == 1
    bundle_r2 = build_autorescue_skill_bundle("OpenDrawer", gen2_store)
    assert any(b.startswith("[Rescue]") for b in bundle_r2["dispatch_hints"]["bullets"])
    assert any(b.startswith("[Rewind]") for b in bundle_r2["dispatch_hints"]["bullets"])
    assert "[Rescue]" in bundle_r2["content"]


def test_recovery_regressions(tmp_path: Path) -> None:
    """End-to-end regression suite locking down tree, skill, and replay invariants."""
    import math

    from autorescue.nodes.rescue_node import RAW_BASE_PRIMITIVES_PY
    from autorescue.outer.wave_coach import WaveCoachTools

    # 1. Bug #1: `extract_contrastive_rewind_pairs` with real v3 `run_feedback_program` (inline `source`),
    #    `decide_rewind`, `AUTO_COMMIT_TASK_SUCCESS` (no trailing decide_rewind!), AND unrescued bottlenecks!
    run_dir = tmp_path / "run_v40"
    ep_win = run_dir / "episodes" / "OpenCabinet_s014" / "execution"
    ep_fail = run_dir / "episodes" / "OpenCabinet_s125" / "execution"
    ep_win.mkdir(parents=True)
    ep_fail.mkdir(parents=True)

    (ep_win / "autorescue_v3_summary.json").write_text(
        json.dumps({"anchor_chain": ["S_0", "S_2"]}), encoding="utf-8"
    )
    win_logs = [
        {
            "tool": "run_feedback_program",
            "arguments": {"name": "shallow_try", "source": "close_gripper(steps=12)"},
            "result": {
                "ok": True,
                "data": {
                    "program_ok": True,
                    "executed_steps": 30,
                    "task_success": False,
                    "start_progress": 0.12,
                    "end_progress": 0.11,
                    "cleanliness": {"idle_stall_steps": 4, "empty_pinch_steps": 18},
                },
            },
        },
        {
            "tool": "decide_rewind",
            "arguments": {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "slipped"},
            "result": {"ok": True, "data": {"op": "REWIND_CURRENT", "active_anchor_id": "S_0"}},
        },
        {
            "tool": "run_feedback_program",
            "arguments": {"name": "deep_pocket_arc", "source": "swing_hinge_arc([0.42, -3.55, 1.60], -1.58)"},
            "result": {
                "ok": True,
                "data": {
                    "program_ok": True,
                    "executed_steps": 91,
                    "task_success": True,
                    "committed_anchor_id": "S_2",
                    "start_progress": 0.12,
                    "end_progress": 1.0,
                    "cleanliness": {"idle_stall_steps": 0, "empty_pinch_steps": 0},
                },
            },
        },
    ]
    (ep_win / "agent_log.jsonl").write_text("\n".join(json.dumps(x) for x in win_logs), encoding="utf-8")

    fail_logs = [
        {
            "tool": "run_feedback_program",
            "arguments": {"name": "bad_arc_1", "source": "move_eef([4.9, -5.0, 1.6])"},
            "result": {
                "ok": True,
                "data": {
                    "program_ok": True,
                    "executed_steps": 45,
                    "task_success": False,
                    "start_progress": 0.2,
                    "end_progress": 0.35,
                    "cleanliness": {"idle_stall_steps": 22, "empty_pinch_steps": 0},
                },
            },
        },
        {
            "tool": "decide_rewind",
            "arguments": {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "stalled"},
            "result": {"ok": True, "data": {"op": "REWIND_CURRENT", "active_anchor_id": "S_0"}},
        },
    ]
    (ep_fail / "agent_log.jsonl").write_text("\n".join(json.dumps(x) for x in fail_logs), encoding="utf-8")

    store = InnerLoopStore(run_dir / "inner_loop")
    coach_tools = WaveCoachTools(
        run_dir=run_dir,
        inner_store=store,
        task="OpenCabinet",
        wave_index=1,
        wave_results=[
            {"source_id": "OpenCabinet_s014", "seed": 14, "clean_banked": True, "anchor_chain": ["S_0", "S_2"]},
            {"source_id": "OpenCabinet_s125", "seed": 125, "clean_banked": False, "anchor_chain": ["S_0"]},
        ],
    )
    mined = coach_tools.extract_contrastive_rewind_pairs()
    assert mined["contrastive_pairs_count"] == 1
    p0 = mined["contrastive_pairs"][0]
    assert p0["source_id"] == "OpenCabinet_s014" and p0["anchor_id"] == "S_0"
    assert "close_gripper" in p0["rewound_attempt"]["source"]
    assert "swing_hinge_arc" in p0["winning_attempt"]["source"]
    assert p0["winning_attempt"]["decision_op"] == "AUTO_COMMIT_TASK_SUCCESS"
    assert len(mined["unrescued_anchor_bottlenecks"]) == 1
    assert mined["unrescued_anchor_bottlenecks"][0]["source_id"] == "OpenCabinet_s125"
    assert "move_eef" in mined["unrescued_anchor_bottlenecks"][0]["last_source"]

    # 2. Bug #5: `RewindTree` records `failed_attempts` ledger on REWIND_CURRENT & REWIND_TO!
    tree = RewindTree(max_root_retries=9, max_child_retries=4)
    tree.init_root({"s": 0}, fork_step=100, progress_score=0.1, opening_m=0.08)
    tree.record_attempt_trace(
        step_actions=[np.zeros(12) for _ in range(25)],
        step_states=[{"s": k + 1} for k in range(25)],
        step_progress=[0.09] * 25,
        step_opening_m=[0.001] * 25,
        eef_positions=[np.array([1.0, -1.0, 1.5])],
        cleanliness={"empty_pinch_steps": 15, "idle_stall_steps": 0, "recommendation_reason": "empty_pinch"},
    )
    rew_res = tree.apply_memory_op("REWIND_CURRENT", checkpoint_tag="shallow_slip")
    assert len(rew_res["failed_attempts_at_anchor"]) == 1
    assert rew_res["failed_attempts_at_anchor"][0]["empty_pinch_steps"] == 15
    prompt_tbl = tree.format_anchor_table_for_prompt()
    assert "Prior Failed/Rewound Branches at S_0" in prompt_tbl
    assert "shallow_slip" in prompt_tbl

    # 3. Bug #4 & #6: Rigid circular hinge simulator (`R_true = 0.48m` around `[0.40, -1.70]`)
    #    where Agent passes a 14cm WRONG hinge `[0.50, -1.60]` AND passes `eef_pos` behind the handle!
    true_hx, true_hy, true_r = 0.40, -1.70, 0.48
    door_theta = 0.0  # 0 rad closed -> +1.55 rad open; handle starts at [0.40, -1.22, 1.58]
    sim_state = {
        "step": 200,
        "eef_p": [true_hx, true_hy + true_r, 1.58],
        "eef_q": [0.0, -0.707107, -0.707107, 0.0],
        "base_p": [0.40, -0.55, 0.0],
        "open_m": 0.024,
        "success": False,
    }

    def mock_caps():
        return {
            "control_step": sim_state["step"],
            "eef_position": list(sim_state["eef_p"]),
            "eef_quaternion_xyzw": list(sim_state["eef_q"]),
            "arm_joints": [{"name": f"robot0_joint{i+1}", "position_rad": 0.0, "lower_rad": -2.7, "upper_rad": 2.7, "margin_rad": 2.7, "near_limit": False} for i in range(7)],
            "halted": sim_state["success"],
            "success": sim_state["success"],
        }

    def mock_obs():
        return {
            "control_step": sim_state["step"],
            "values": {
                "robot0_gripper_qpos": [sim_state["open_m"] / 2.0, -sim_state["open_m"] / 2.0],
                "robot0_base_pos": list(sim_state["base_p"]),
                "robot0_base_quat": [0.0, 0.0, 0.0, 1.0],
            },
            "halted": sim_state["success"],
            "success": sim_state["success"],
        }

    def mock_correct_eef(expected_control_step, position, quaternion_xyzw, gripper, steps, reason, base_vel=None, torso_cmd=0.0):
        nonlocal door_theta
        assert expected_control_step == sim_state["step"]
        sim_state["step"] += int(steps)
        sim_state["eef_q"] = list(quaternion_xyzw)
        if gripper == "open":
            sim_state["open_m"] = 0.080
            sim_state["eef_p"] = list(position)
        else:
            # Rigid steel hinge physics: handle ONLY moves via tangential torque; radial pull produces 0 motion!
            rx = sim_state["eef_p"][0] - true_hx
            ry = sim_state["eef_p"][1] - true_hy
            rn = math.hypot(rx, ry)
            tx, ty = -ry / rn, rx / rn  # +Z tangent
            dx, dy = position[0] - sim_state["eef_p"][0], position[1] - sim_state["eef_p"][1]
            tang_push = dx * tx + dy * ty
            door_theta = max(0.0, min(1.62, door_theta + tang_push / true_r))
            sim_state["eef_p"] = [
                true_hx - true_r * math.sin(door_theta),
                true_hy + true_r * math.cos(door_theta),
                position[2],
            ]
            if door_theta >= 1.42:  # >= 0.90 normalized (~81.4 deg)
                sim_state["success"] = True
        return {
            **mock_caps(),
            "executed": int(steps),
            "observation": mock_obs(),
        }

    ns: dict[str, Any] = {
        "robot_capabilities": mock_caps,
        "observe": mock_obs,
        "observe_geometry": lambda camera, pixels: {"intrinsic": [[200,0,128],[0,200,128],[0,0,1]], "camera_to_world": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
        "project": lambda pts, camera="left": [],
        "correct_eef": mock_correct_eef,
    }
    exec(RAW_BASE_PRIMITIVES_PY, ns)

    # Bug #4a: `local_surface_frame` MUST NOT flip 180 deg even when `eef_pos` is explicitly passed behind handle!
    frm = ns["local_surface_frame"]([0.40, -1.22, 1.58], eef_pos=[0.40, -1.25, 1.58], pitch_deg=0.0)
    assert frm["outward_normal"][1] > 0.95, f"Normal flipped backward: {frm}"

    # Bug #4b: `swing_hinge_arc` with 14cm WRONG hinge `[0.50, -1.60]` smoothly opens rigid door past 81.4 deg!
    arc_res = ns["swing_hinge_arc"]([0.50, -1.60, 1.58], total_angle_rad=1.56, max_steps=160, retract_clear_m=0.10)
    assert sim_state["success"] is True, f"Door stalled before 81.4 deg: theta={door_theta}, res={arc_res}"
    cal_hx, cal_hy = arc_res["calibrated_hinge_xy"]
    assert math.hypot(cal_hx - true_hx, cal_hy - true_hy) < 0.04, f"Online 3-pt hinge calibration inaccurate: {arc_res['calibrated_hinge_xy']}"


def test_v42_rewind_symptom_gated_specialists_and_independent_scoreboard(tmp_path: Path) -> None:
    """Verify Design 3 (zero Attempt-#1 pollution + symptom-matched Rewind mounting) & Design 4 (per-skill scoreboard)."""
    from autorescue.core.rewind_tree import classify_attempt_symptoms
    from autorescue.nodes.rescue_node import (
        InnerLoopStore,
        build_autorescue_skill_bundle,
        compose_stage_program,
    )
    from autorescue.outer.wave_coach import WaveCoachTools

    # 1. Symptom classifier emits the 4 orthogonal canonical tags (`grasp_failure`, `kinematic_limit`, `collision_stall`, `progress_stall`)
    syms_slip = classify_attempt_symptoms(
        opening_trace_m=[0.040, 0.038, 0.036, 0.035, 0.012, 0.003, 0.002],
        end_opening_m=0.002,
        empty_pinch_steps=2,
        executed_steps=28,
    )
    assert "grasp_failure" in syms_slip

    syms_limit = classify_attempt_symptoms(
        opening_trace_m=[0.050] * 10,
        end_opening_m=0.050,
        idle_stall_steps=12,
        executed_steps=20,
        near_limit_joints=["joint6"],
    )
    assert "kinematic_limit" in syms_limit
    assert "collision_stall" in syms_limit

    # 2. Specialist skills NEVER pollute Attempt #1 `content`, yet remain executable in `compose_stage_program`
    store = InnerLoopStore(tmp_path / "inner_loop")
    good_src = (
        "def load_verified_normal_pinch(goal_pos, normal_vec, pull_m=0.02):\n"
        " st = guarded_grasp(goal_pos, goal_quat='keep', clearance=0.06, lift=0.0, direct=True)\n"
        " p0 = st['eef_position']\n"
        " st2 = move_eef(vec_add(p0, vec_scale(vec_unit(normal_vec), pull_m)), goal_quat='keep', gripper='close', max_steps=18)\n"
        " return assert_contact_window(st2, min_open_m=0.008, max_open_m=0.075, min_disp_m=0.008, ref_pos=p0)\n"
    )
    dud_src = (
        "def dud_wrist_helper(goal_pos):\n"
        " return move_eef(goal_pos, goal_quat='keep', gripper='open', max_steps=12)\n"
    )
    store.propose_specialist_skill(
        name="load_verified_normal_pinch",
        source=good_src,
        description="Proof-pull verified grasp for shallow handles that slip on initial pull.",
        trigger_symptoms=["slip_under_load", "empty_pinch"],
        task="OpenCabinet",
        proposed_after_wave=1,
        evidence_episodes=["OpenCabinet_s009"],
    )
    store.propose_specialist_skill(
        name="dud_wrist_helper",
        source=dud_src,
        description="Candidate wrist helper.",
        trigger_symptoms=["wrist_near_limit"],
        task="OpenCabinet",
        proposed_after_wave=1,
        evidence_episodes=["OpenCabinet_s112"],
    )

    bundle = build_autorescue_skill_bundle("OpenCabinet", store)
    assert "load_verified_normal_pinch" not in bundle["content"]  # Zero Attempt-#1 prompt pollution!
    assert "load_verified_normal_pinch" in bundle["loaded_specialist_skill_names"]
    composed, reused = compose_stage_program(
        "result = load_verified_normal_pinch([0.4, -0.3, 1.1], [0.0, 1.0, 0.0])\n",
        registered_skills=bundle["registered_skills"],
    )
    assert reused == ["load_verified_normal_pinch"]
    assert "def load_verified_normal_pinch" in composed

    # 3. Symptom-matched routing returns ONLY the skill matching observed failure symptoms
    matched_slip = store.match_specialist_skills("OpenCabinet", ["slip_under_load"])
    assert [m["name"] for m in matched_slip] == ["load_verified_normal_pinch"]

    # 4. Scoreboard: `good` auto-promotes at 2 stage advances while `dud` is soft-demoted on OpenCabinet (never silently deleted)
    store.record_specialist_skill_outcome(
        task="OpenCabinet",
        source_episode="OpenCabinet_s108",
        skill_names=["load_verified_normal_pinch"],
        stage_advanced=True,
        episode_rescued=False,
    )
    store.record_specialist_skill_outcome(
        task="OpenCabinet",
        source_episode="OpenCabinet_s110",
        skill_names=["load_verified_normal_pinch"],
        stage_advanced=True,
        episode_rescued=True,
    )
    for idx in range(4):
        store.record_specialist_skill_outcome(
            task="OpenCabinet",
            source_episode=f"OpenCabinet_s20{idx}",
            skill_names=["dud_wrist_helper"],
            stage_advanced=False,
        )

    assert store.match_specialist_skills("OpenCabinet", ["wrist_near_limit"]) == []
    active_by_name = {s["name"]: s for s in store.list_specialist_skills("OpenCabinet", include_retired=False)}
    assert active_by_name["load_verified_normal_pinch"]["status"] == "promoted"
    assert active_by_name["load_verified_normal_pinch"]["stats"]["stage_advances"] == 2
    assert active_by_name["load_verified_normal_pinch"]["stats"]["episode_rescues"] == 1
    assert active_by_name["dud_wrist_helper"]["status"] == "active"
    assert "OpenCabinet" in active_by_name["dud_wrist_helper"]["suppressed_tasks"]

    # 5. WaveCoach `specialist_mode=True` rejects global contracts, requires empirical dry-run, and unifies add + retire!
    coach_tools = WaveCoachTools(
        run_dir=tmp_path,
        inner_store=store,
        task="OpenCabinet",
        wave_index=2,
        wave_results=[{"source_id": "OpenCabinet_s009", "seed": 9, "clean_banked": False}],
        specialist_mode=True,
        require_dry_run_for_skill=True,
        snapshot_dry_runner=lambda **kw: {"program_ok": True, "executed_steps": 30, "task_success": False},
    )
    with pytest.raises(ValueError, match="disabled in `specialist_mode`"):
        coach_tools.propose_wave_update(
            rationale="Attempt global contract mutation",
            playbook_contracts={"rescue_contract": ["[Rescue] Global override rule."]},
        )
    new_sp_src = (
        "def pitched_margin_grasp(goal_pos, normal_vec):\n"
        " frm = local_surface_frame(goal_pos, pitch_deg=25.0)\n"
        " return guarded_grasp(goal_pos, goal_quat=frm['approach_quat'], clearance=0.07, lift=0.0, direct=True)\n"
    )
    coach_tools.dry_run_on_snapshot(
        source_id="OpenCabinet_s009",
        skill_name="pitched_margin_grasp",
        skill_source=new_sp_src,
        test_code="result = pitched_margin_grasp([0.4, -0.3, 1.4], [0.0, 1.0, 0.0])",
    )
    prop = coach_tools.propose_wave_update(
        rationale="Add wrist-margin pitched grasp specialist and retire unhelpful dud helper.",
        specialist_skills=[
            {
                "name": "pitched_margin_grasp",
                "description": "Pitched approach grasp avoiding wrist roll saturation on elevated handles.",
                "trigger_symptoms": ["wrist_near_limit", "approach_stalled"],
                "source": new_sp_src,
            }
        ],
        retire_skills=["dud_wrist_helper"],
    )
    assert len(prop["registered_specialist_skills"]) == 1
    assert [r["name"] for r in prop["retired_specialist_skills"]] == ["dud_wrist_helper"]
    assert prop["staged_playbook_contracts"] is None
    all_after = store.list_specialist_skills("OpenCabinet", include_retired=True)
    dud_rec = [s for s in all_after if s["name"] == "dud_wrist_helper"][0]
    assert dud_rec["status"] == "retired"
    assert "coach_retired" in dud_rec["retire_reason"]


def test_v5_lean_architecture_prelude_physics_rewind_root_backstep_and_cross_task_evolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify AutoRescue v5 surgeries:
    1) Runtime prelude separation (`compose_stage_program` stays tiny < 2KB, zero 48KB crashes);
    2) Physics-only RewindHead hard vetoes (valid 73mm/88mm lift NOT vetoed by noisy VLM progress -0.091 dip);
    3) Auto root backstep (`F_2 -> F_0`) instead of premature `root_anchor_retries_exhausted` death;
    4) Cross-task (`task="*"`) specialist library + Tier-1 catalog + WinningTrunk attribution + frozen telemetry + multi-snapshot CEGIS.
    """
    import ast

    from autorescue.core import sim_io
    from autorescue.core.rewind_tree import classify_attempt_symptoms
    from autorescue.nodes.rescue_node import (
        InnerLoopStore,
        build_autorescue_skill_bundle,
        compose_stage_program,
        compress_python_indent,
    )
    from autorescue.nodes.rewind_head import TrajectoryCleanlinessScorer
    from autorescue.outer.wave_coach import WaveCoachTools, analyze_wave_diagnostics

    # 1. Runtime prelude separation keeps composed program tiny (<2KB) & compress_python_indent is idempotent at depth >= 4
    deep_py = (
        "def deep_helper(x):\n"
        "    if x:\n"
        "        for i in range(2):\n"
        "            if i == 0:\n"
        "                return 1\n"
        "    return 0\n"
    )
    once = compress_python_indent(deep_py)
    twice = compress_python_indent(once)
    assert once == twice
    ast.parse(twice)

    composed_tiny, _ = compose_stage_program(
        "st = gripper_state()\nresult = assert_contact_window(st)\n"
    )
    assert len(composed_tiny.encode("utf-8")) < 1024
    assert "def move_eef(" not in composed_tiny

    # 2. RewindHead does NOT veto a real 73mm/88mm physical lift on noisy VLM progress delta_p = -0.091!
    scorer = TrajectoryCleanlinessScorer()
    acts_lift = [np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0]) for _ in range(30)]
    eef_lift = [np.array([1.42, -2.067, 0.961 + 0.088 * (i / 29.0)]) for i in range(30)]
    quat_lift = [np.array([0.7071, 0.7071, 0.0, 0.0]) for _ in range(30)]
    open_lift = [0.079] * 5 + [0.073] * 25
    rep_cb006 = scorer.score_attempt(
        actions=acts_lift,
        eef_positions=eef_lift,
        eef_quats=quat_lift,
        opening_trace_m=open_lift,
        start_progress=0.45,
        end_progress=0.359,  # delta_p = -0.091 noisy VLM dip!
        stage_result={"assertion_passed": True, "contact_verdict": "GRASP_SOLID"},
    )
    assert rep_cb006.allow_commit_end is True
    assert rep_cb006.recommended_op == "COMMIT_END"

    # Also verify canonical universal physical symptoms
    syms_place = classify_attempt_symptoms(
        opening_trace_m=[0.055] * 25,
        end_opening_m=0.055,
        delta_progress=0.002,
        executed_steps=25,
        stage_result={"released": False},
        near_limit_joints=["joint4"],
    )
    assert "progress_stall" in syms_place
    assert "kinematic_limit" in syms_place

    # 3. Auto root backstep (F_2 -> F_0) + WinningTrunk attribution + frozen read-only telemetry
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    store = InnerLoopStore(tmp_path / "unified_store")
    sp_src = (
        "def adaptive_lift_grasp(goal_pos):\n"
        " st = nudge([0.0, 0.0, 0.01], gripper='close', steps=5)\n"
        " return assert_contact_window(st, min_open_m=0.002, max_open_m=0.078)\n"
    )
    store.propose_specialist_skill(
        name="adaptive_lift_grasp",
        source=sp_src,
        description="Adaptive verified lift grasp.",
        trigger_symptoms=["empty_pinch", "placement_or_actuation_stalled"],
        task="*",
        proposed_after_wave=1,
        evidence_episodes=["CloseBlenderLid_s101"],
    )
    # Tier-1 catalog includes 1-line index when opted in, and works cross-task (`OpenCabinet` sees `*` skill!)
    bundle_cat = build_autorescue_skill_bundle("OpenCabinet", store, include_specialist_catalog=True)
    assert "adaptive_lift_grasp" in bundle_cat["content"]
    assert "def adaptive_lift_grasp(goal_pos):" in bundle_cat["content"]
    assert "nudge([0.0, 0.0, 0.01]" not in bundle_cat["content"]  # 1-line catalog only, NOT full Python body!

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    # Create 3 film frames (F_0 at step 0, F_1 at step 16, F_2 at step 32) and start at F_2
    s1_info = CallHeadStageInfo(
        wake_step=32,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=32,
        default_frame_index=2,
        default_s0_step=32,
        film_frames=[
            {"step": 0, "progress": 0.10, "opening_m": 0.075, "k_std": 0.01, "full_snap": snap0},
            {"step": 16, "progress": 0.25, "opening_m": 0.075, "k_std": 0.02, "full_snap": snap0},
            {"step": 32, "progress": 0.30, "opening_m": 0.075, "k_std": 0.03, "full_snap": snap0},
        ],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[
            {"frame_index": 0, "step": 0, "vlm_progress": 0.10, "opening_mm": 75.0, "k_std": 0.01},
            {"frame_index": 1, "step": 16, "vlm_progress": 0.25, "opening_mm": 75.0, "k_std": 0.02},
            {"frame_index": 2, "step": 32, "vlm_progress": 0.30, "opening_mm": 75.0, "k_std": 0.03},
        ],
    )
    store.freeze_playbook("CloseBlenderLid")
    ep_exec = tmp_path / "run_v5" / "episodes" / "CloseBlenderLid_s101" / "execution"
    svc = AutoRescueService(
        backend,
        ep_exec,
        task="CloseBlenderLid",
        seed=101,
        stage1_info=s1_info,
        inner_store=store,
        max_root_retries=2,
        max_child_retries=2,
        include_specialist_catalog=True,
        enable_auto_root_backstep=True,
        progress_fn=lambda task, imgs, lang: [0.30 for _ in imgs],
    )
    svc.dispatch("branch_observation", {})
    # Exhaust 2 retries at F_2 -> should auto-backstep to F_0 instead of abandoning!
    for i in range(2):
        r_p = svc.dispatch(
            "run_feedback_program",
            {"name": f"try_{i}", "source": "st = adaptive_lift_grasp([0.0, 0.0, 0.9])\nresult = st\n"},
        )
        assert r_p["ok"] is True
        r_w = svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": f"retry_{i}"})
        assert r_w["ok"] is True
    assert svc.status == "active"
    assert svc.root_backstep_count == 1
    assert svc.selected_f_idx == 0
    assert svc.s0_step == 0

    summary = svc.save_artifacts()
    assert summary["root_backstep_count"] == 1
    tel_file = ep_exec / "skill_telemetry.json"
    assert tel_file.is_file()
    tel = json.loads(tel_file.read_text(encoding="utf-8"))
    assert tel["playbook_frozen"] is True
    assert len(tel["specialist_invocations"]) == 2

    # 4. Multi-snapshot CEGIS gate enforces >=2 distinct snapshots when min_dry_run_snapshots=2
    store2 = InnerLoopStore(tmp_path / "coach_store")
    coach_multi = WaveCoachTools(
        run_dir=tmp_path,
        inner_store=store2,
        task="CloseBlenderLid",
        wave_index=1,
        wave_results=[
            {"source_id": "CloseBlenderLid_s101", "seed": 101, "clean_banked": False},
            {"source_id": "CloseBlenderLid_s102", "seed": 102, "clean_banked": False},
        ],
        specialist_mode=True,
        require_dry_run_for_skill=True,
        min_dry_run_snapshots=2,
        snapshot_dry_runner=lambda **kw: {"program_ok": True, "executed_steps": 20, "task_success": False},
    )
    coach_multi.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s101",
        skill_name="adaptive_lift_grasp",
        skill_source=sp_src,
        test_code="result = adaptive_lift_grasp([0.0, 0.0, 0.9])",
    )
    with pytest.raises(ValueError, match="1/2 required"):
        coach_multi.propose_wave_update(
            rationale="Attempt proposal after only 1 snapshot",
            specialist_skills=[
                {
                    "name": "adaptive_lift_grasp",
                    "description": "Adaptive verified lift grasp.",
                    "trigger_symptoms": ["empty_pinch"],
                    "source": sp_src,
                }
            ],
        )
    coach_multi.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s102",
        skill_name="adaptive_lift_grasp",
        skill_source=sp_src,
        test_code="result = adaptive_lift_grasp([0.0, 0.0, 0.9])",
    )
    prop_ok = coach_multi.propose_wave_update(
        rationale="Propose skill verified on 2 distinct snapshots (starts in task_probation until proven).",
        specialist_skills=[
            {
                "name": "adaptive_lift_grasp",
                "description": "Adaptive verified lift grasp.",
                "trigger_symptoms": ["grasp_failure"],
                "source": sp_src,
            }
        ],
    )
    assert prop_ok["registered_specialist_skills"][0]["scope"] == "task_probation"
    assert prop_ok["registered_specialist_skills"][0]["task_scope"] == "CloseBlenderLid"
    assert len(store2.list_specialist_skills("OpenCabinet")) == 0  # Isolated during task probation!
    # Once proven with >=2 advances + >=1 rescue on origin task, auto-promotes to cross-task (`*`)!
    store2.record_specialist_skill_outcome(
        task="CloseBlenderLid",
        source_episode="CloseBlenderLid_s101",
        skill_names=["adaptive_lift_grasp"],
        stage_advanced=True,
        episode_rescued=False,
    )
    store2.record_specialist_skill_outcome(
        task="CloseBlenderLid",
        source_episode="CloseBlenderLid_s102",
        skill_names=["adaptive_lift_grasp"],
        stage_advanced=True,
        episode_rescued=True,
    )
    assert len(store2.list_specialist_skills("OpenCabinet")) == 1  # Now cross-task visible!

    # 5. Automated 5-probe diagnostic report works on saved episode directory
    ep_res_p = tmp_path / "run_v5" / "episodes" / "CloseBlenderLid_s101" / "result.json"
    ep_res_p.write_text(
        json.dumps(
            {
                "seed": 101,
                "status": "completed",
                "clean_banked": False,
                "stop_reason": "agent_model_finished",
                "wake_step": 32,
                "s0_step": 0,
                "attempt_count": 2,
                "rewind_ops_count": 2,
                "effective_tokens": 120000,
                "skills_reused_in_ep": ["adaptive_lift_grasp"],
            }
        ),
        encoding="utf-8",
    )
    diag = analyze_wave_diagnostics(tmp_path / "run_v5")
    assert diag["episodes_attempted"] == 1
    assert diag["four_node_health"]["call_head_auto_root_backsteps"] == 1
    assert diag["causal_funnel"]["skills_invoked"]["adaptive_lift_grasp"] == 2


def test_v6_pixel_ruler_f0_retry_relaxation_and_task_agnostic_skill_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v6 lean upgrades: exact 1:1 pixel ruler, F_0 retry relaxation, winning_trunk gating, task-agnostic prompt."""
    import autorescue.core.sim_io as sim_io
    from autorescue.core.sim_io import annotate_pixel_ruler
    from autorescue.nodes.rescue_node import AUTORESCUE_V3_SKILL_MD

    # 1. Exact 1:1 256x256 pixel ruler preserves dimensions while drawing coordinate ticks & markers
    raw = np.full((256, 256, 3), 40, dtype=np.uint8)
    ruled = annotate_pixel_ruler(raw, markers=[(128.0, 96.0, "P0")])
    assert ruled.shape == (256, 256, 3)
    assert ruled.dtype == np.uint8
    assert not np.array_equal(ruled, raw)
    # Marker drawn at exact (128, 96) without any border offset
    assert int(ruled[96, 128, 0]) > 150

    # 2. Task-specific legacy recipes are deleted from base AUTORESCUE_V3_SKILL_MD
    assert "Pick-and-Seat Lid" not in AUTORESCUE_V3_SKILL_MD
    assert "Hinged Cabinet & Appliance Door" not in AUTORESCUE_V3_SKILL_MD
    assert "Rotary Manipulation & Physical Contact Rules" not in AUTORESCUE_V3_SKILL_MD
    assert "1:1 Visual Pixel Ruler" in AUTORESCUE_V3_SKILL_MD

    # 3. F_0 retry relaxation prevents premature att=4 kill when max_total_attempts=20, and winning_trunk_skills gates on succeeded
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    s1_f0 = CallHeadStageInfo(
        wake_step=160,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=0,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[{"step": 0, "progress": 0.10, "opening_m": 0.075, "k_std": 0.01, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.10, "opening_mm": 75.0, "k_std": 0.01}],
    )
    svc = AutoRescueService(
        backend,
        tmp_path / "exec_v6_f0",
        task="CloseBlenderLid",
        seed=115,
        stage1_info=s1_f0,
        max_root_retries=4,
        max_child_retries=3,
        max_total_attempts=20,
        enable_auto_root_backstep=True,
        progress_fn=lambda task, imgs, lang: [0.10 for _ in imgs],
    )
    assert svc.tree.max_root_retries == 10
    prompt = build_autorescue_task_prompt(
        "Close the lid.",
        s1_f0,
        max_root_retries=4,
        max_child_retries=3,
        max_anchor_depth=6,
        max_total_attempts=20,
    )
    assert "up to 6 stages" in prompt
    assert "NOT cumulative across rewound attempts" in prompt
    assert "IS ONLINE" in prompt
    summary = svc.save_artifacts()
    assert summary["winning_trunk_skills"] == []


def test_v62_cross_task_regression_gate_and_specialist_playbook_visibility(tmp_path: Path) -> None:
    """Verify v6.2 WaveCoach upgrades: active_specialist_skills visibility + cross-task regression gate for supersedes."""
    from autorescue.outer.wave_coach import WaveCoachTools

    store = InnerLoopStore(tmp_path / "unified_inner_loop")
    run_bl = tmp_path / "run_blender_w1"
    run_oc = tmp_path / "run_cabinet_w2"
    (run_bl / "episodes").mkdir(parents=True)
    (run_oc / "episodes").mkdir(parents=True)

    dry_calls: list[tuple[str, str, str]] = []

    def _fake_dry_runner(**kwargs: Any) -> dict[str, Any]:
        dry_calls.append((str(kwargs["task"]), str(kwargs["source_id"]), str(Path(kwargs["run_dir"]).name)))
        return {"program_ok": True, "executed_steps": 30, "task_success": False, "rpc_calls_used": 12}

    skill_v1 = (
        "def verified_adaptive_grasp(goal_pos, lift_m=0.06):\n"
        " move_eef(goal_pos, gripper='open', max_steps=20)\n"
        " return close_gripper(steps=15)\n"
    )
    skill_v2 = (
        "def verified_adaptive_grasp(goal_pos, lift_m=0.06, load_delta=None):\n"
        " move_eef(goal_pos, gripper='open', max_steps=20)\n"
        " close_gripper(steps=15)\n"
        " return gripper_state()\n"
    )
    orth_skill = (
        "def articulated_arc_grasp(goal_pos, pivot_pos=None):\n"
        " move_eef(goal_pos, gripper='open', max_steps=20)\n"
        " return close_gripper(steps=15)\n"
    )

    # Wave 1 on CloseBlenderLid registers skill_v1 and pins CloseBlenderLid_s101 as regression snapshot
    tools_w1 = WaveCoachTools(
        run_dir=run_bl,
        inner_store=store,
        task="CloseBlenderLid",
        wave_index=1,
        wave_results=[{"source_id": "CloseBlenderLid_s101", "seed": 101, "clean_banked": False}],
        enforce_noun_blind=True,
        require_dry_run_for_skill=True,
        min_dry_run_snapshots=1,
        specialist_mode=True,
        snapshot_dry_runner=_fake_dry_runner,
    )
    tools_w1.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s101",
        skill_name="verified_adaptive_grasp",
        skill_source=skill_v1,
        test_code="verified_adaptive_grasp([0.0, 0.0, 0.9])",
    )
    p1 = tools_w1.propose_wave_update(
        rationale="Wave 1 verified grasp skill on CloseBlenderLid.",
        specialist_skills=[
            {
                "name": "verified_adaptive_grasp",
                "description": "Bounded verified pinch with load check.",
                "source": skill_v1,
                "trigger_symptoms": ["empty_pinch", "slip_under_load"],
            }
        ],
    )
    assert p1["registered_specialist_skills"][0]["scope"] == "task_probation"
    assert p1["registered_specialist_skills"][0]["verified_snapshots"] == [
        {"task": "CloseBlenderLid", "source_id": "CloseBlenderLid_s101"}
    ]
    # Prove skill_v1 on CloseBlenderLid (>=2 advances + >=1 rescue) so it promotes from task_probation to cross_task (`*`)
    store.record_specialist_skill_outcome(
        task="CloseBlenderLid",
        source_episode="CloseBlenderLid_s101",
        skill_names=["verified_adaptive_grasp"],
        stage_advanced=True,
        episode_rescued=False,
    )
    store.record_specialist_skill_outcome(
        task="CloseBlenderLid",
        source_episode="CloseBlenderLid_s103",
        skill_names=["verified_adaptive_grasp"],
        stage_advanced=True,
        episode_rescued=True,
    )

    # Wave 2 on OpenCabinet: read_current_playbook exposes active_specialist_skills + sanitized verified_snapshots (no path leak!)
    tools_w2 = WaveCoachTools(
        run_dir=run_oc,
        inner_store=store,
        task="OpenCabinet",
        wave_index=2,
        wave_results=[{"source_id": "OpenCabinet_s102", "seed": 102, "clean_banked": False}],
        enforce_noun_blind=True,
        require_dry_run_for_skill=True,
        min_dry_run_snapshots=1,
        specialist_mode=True,
        snapshot_dry_runner=_fake_dry_runner,
    )
    pb = tools_w2.read_current_playbook()
    assert len(pb["active_specialist_skills"]) == 1
    sp_view = pb["active_specialist_skills"][0]
    assert sp_view["name"] == "verified_adaptive_grasp"
    assert "def verified_adaptive_grasp" in sp_view["source"]
    assert sp_view["verified_snapshots"] == [
        {"task": "CloseBlenderLid", "source_id": "CloseBlenderLid_s101", "replay_to": "S_0", "available": True}
    ]
    assert "run_dir" not in sp_view["verified_snapshots"][0]

    # 1. Dry-running ONLY on OpenCabinet_s102 must BLOCK superseding verified_adaptive_grasp (cross-task regression gate!)
    tools_w2.dry_run_on_snapshot(
        source_id="OpenCabinet_s102",
        skill_name="verified_adaptive_grasp",
        skill_source=skill_v2,
        test_code="verified_adaptive_grasp([0.0, 0.0, 0.9], load_delta=[0.0, -0.05, 0.0])",
    )
    with pytest.raises(ValueError, match="Cross-task regression gate blocked superseding"):
        tools_w2.propose_wave_update(
            rationale="Upgrade verified_adaptive_grasp without prior-task regression dry-run.",
            specialist_skills=[
                {
                    "name": "verified_adaptive_grasp",
                    "description": "Upgraded grasp with load_delta.",
                    "source": skill_v2,
                    "trigger_symptoms": ["empty_pinch", "slip_under_load"],
                    "supersedes": "verified_adaptive_grasp",
                }
            ],
        )

    # 2. Registering a NEW orthogonal specialist skill (omit supersedes) succeeds cleanly on OpenCabinet alone
    tools_w2.dry_run_on_snapshot(
        source_id="OpenCabinet_s102",
        skill_name="articulated_arc_grasp",
        skill_source=orth_skill,
        test_code="articulated_arc_grasp([0.0, 0.0, 0.9])",
    )
    p_orth = tools_w2.propose_wave_update(
        rationale="Add orthogonal articulated arc grasp when regimes diverge.",
        specialist_skills=[
            {
                "name": "articulated_arc_grasp",
                "description": "Hinged pivot arc grasp for constrained handles.",
                "source": orth_skill,
                "trigger_symptoms": ["placement_or_actuation_stalled"],
            }
        ],
    )
    assert p_orth["registered_specialist_skills"][0]["name"] == "articulated_arc_grasp"

    # 3. Now dry-running skill_v2 on the pinned CloseBlenderLid_s101 snapshot auto-routes across run_dir/task and unlocks supersedes!
    dry_calls.clear()
    tools_w2.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s101",
        skill_name="verified_adaptive_grasp",
        skill_source=skill_v2,
        test_code="verified_adaptive_grasp([0.0, 0.0, 0.9])",
    )
    assert dry_calls == [("CloseBlenderLid", "CloseBlenderLid_s101", "run_blender_w1")]
    p_sup = tools_w2.propose_wave_update(
        rationale="Upgrade verified_adaptive_grasp after passing both OpenCabinet and pinned CloseBlenderLid regression.",
        specialist_skills=[
            {
                "name": "verified_adaptive_grasp",
                "description": "Backward-compatible verified pinch across free and constrained loads.",
                "source": skill_v2,
                "trigger_symptoms": ["empty_pinch", "slip_under_load"],
                "supersedes": "verified_adaptive_grasp",
            }
        ],
    )
    snaps_by_task = {sn["task"]: sn["source_id"] for sn in p_sup["registered_specialist_skills"][0]["verified_snapshots"]}
    assert snaps_by_task == {"CloseBlenderLid": "CloseBlenderLid_s101", "OpenCabinet": "OpenCabinet_s102"}


def test_execute_eef_chunk_slew_rate_smoothing_and_disable_base_motion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify execute_eef_chunk bounds per-step arm action jerk across chunks and honors AUTORESCUE_DISABLE_BASE_MOTION."""
    from autorescue.core import robot_control as rc

    class _FakeControl:
        slices = {"right": (0, 6)}

        def __init__(self, backend: Any) -> None:
            self.pos = np.array([0.0, 0.0, 0.5], dtype=np.float64)
            self.ori = np.eye(3, dtype=np.float64)

        def pose(self) -> tuple[np.ndarray, np.ndarray]:
            return self.pos.copy(), self.ori.copy()

        def command(
            self,
            reference_position: np.ndarray,
            reference_orientation: np.ndarray,
            gripper: float,
            *,
            base_vel: np.ndarray | None = None,
            torso_cmd: float = 0.0,
        ) -> np.ndarray:
            act = np.zeros(12, dtype=np.float64)
            act[:3] = np.clip((np.asarray(reference_position) - self.pos) / 0.05, -1.0, 1.0)
            act[-1] = 1.0 if base_vel is not None else -1.0
            return act

        def description(self) -> dict[str, Any]:
            return {"arm_joints": []}

    class _FakeBranch:
        halted = False

    class _FakeSession:
        def __init__(self) -> None:
            self.backend = object()
            self.total_steps = 0
            self.max_steps = 50
            self._last_grip_cmd = -1.0
            self._branch = _FakeBranch()
            self.terminal_reason = None
            self.trace: dict[str, Any] = {"actions": []}

        def step_actions(self, branch_id: str, acts: list[np.ndarray]) -> dict[str, Any]:
            for a in acts:
                self.trace["actions"].append(np.asarray(a, dtype=np.float64).copy())
                self.total_steps += 1
            return {"executed": len(acts), "halted": False}

    monkeypatch.setattr(rc, "PandaArmControl", _FakeControl)
    sess = _FakeSession()
    # Two consecutive chunks in opposite directions: jerk must stay <= 0.06 even across the boundary!
    rc.execute_eef_chunk(
        sess,
        expected_control_step=0,
        position=[0.05, 0.0, 0.5],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper="keep",
        steps=5,
        reason="slew_fwd",
    )
    rc.execute_eef_chunk(
        sess,
        expected_control_step=5,
        position=[-0.05, 0.0, 0.5],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper="keep",
        steps=5,
        reason="slew_rev",
    )
    acts = np.asarray(sess.trace["actions"])
    assert acts.shape == (10, 12)
    step_deltas = np.linalg.norm(np.diff(acts[:, :6], axis=0), axis=-1)
    assert float(step_deltas.max()) <= 0.06 + 1e-9
    assert float(np.linalg.norm(acts[0, :6])) <= 0.06 + 1e-9

    monkeypatch.setenv("AUTORESCUE_DISABLE_BASE_MOTION", "1")
    with pytest.raises(ValueError, match="Base motion is disabled"):
        rc.execute_eef_chunk(
            sess,
            expected_control_step=10,
            position=[0.05, 0.0, 0.5],
            quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
            gripper="keep",
            steps=1,
            reason="blocked_base",
            base_vel=[0.2, 0.0, 0.0],
        )
    out = rc.execute_eef_chunk(
        sess,
        expected_control_step=10,
        position=[0.05, 0.0, 0.5],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper="keep",
        steps=1,
        reason="zero_base_ok",
        base_vel=[0.0, 0.0, 0.0],
    )
    assert out["executed"] == 1


def test_codex_runner_api_key_custom_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify api_key mode honors AUTODAGGER_API_BASE_URL/AUTODAGGER_API_KEY."""
    from autodagger.codex_agent import PROVIDER, TOKEN_ENV
    from autorescue.core.codex_runner import managed_server_launch
    from autorescue.core.sim_io import configure_codex_proxy

    configure_codex_proxy()
    monkeypatch.setenv("AUTODAGGER_API_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("AUTODAGGER_API_KEY", "sk-unit-test-only")

    argv, env, cfg, cred = managed_server_launch(
        tmp_path / "ws",
        tmp_path / "home",
        auth_mode="api_key",
    )
    assert cfg[f"model_providers.{PROVIDER}.base_url"] == "https://example.invalid/v1"
    assert env[TOKEN_ENV] == "sk-unit-test-only"
    assert cred == "sk-unit-test-only"
    assert any("https://example.invalid/v1" in tok for tok in argv)



def test_pack_tool_output_images_rewrites_image_files_and_resolves_camera_aliases(
    tmp_path: Path,
) -> None:
    """Verify multi-view tool PNGs pack into 1 lossless composite on disk and rewrite focused.image_files."""
    import base64
    import io

    from PIL import Image

    from autorescue.core.codex_runner import pack_tool_output_images

    def _mk_uri(w: int, h: int, color: tuple[int, int, int]) -> str:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), color=color).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    raw_files = [f"evidence/0001-{i}.png" for i in range(4)]
    items = [
        {"type": "inputText", "text": json.dumps({"ok": True, "image_files": raw_files})},
        {"type": "inputImage", "imageUrl": _mk_uri(830, 500, (10, 20, 30))},
        {"type": "inputImage", "imageUrl": _mk_uri(256, 256, (40, 50, 60))},
        {"type": "inputImage", "imageUrl": _mk_uri(256, 256, (70, 80, 90))},
        {"type": "inputImage", "imageUrl": _mk_uri(256, 256, (100, 110, 120))},
    ]
    packed, n_added = pack_tool_output_images(
        items, remaining_image_budget=10, workspace=tmp_path, call_index=1
    )
    assert n_added == 1
    assert len([x for x in packed if x["type"] == "inputImage"]) == 1
    focused = json.loads(packed[0]["text"])
    assert focused["image_files"] == ["evidence/0001-packed.png"]
    assert focused["raw_view_files"] == raw_files
    assert len(focused["packed_image_layout"]) == 4
    packed_disk = tmp_path / "evidence/0001-packed.png"
    assert packed_disk.exists()
    with Image.open(packed_disk) as im:
        assert im.size == (830, 760)

    # V2.3.3: strip_inline_images=True persists lossless composite on disk while omitting base64 from tool output
    packed_stripped, n_added_stripped = pack_tool_output_images(
        items, remaining_image_budget=0, workspace=tmp_path, call_index=2, strip_inline_images=True
    )
    assert n_added_stripped == 0
    assert all(x["type"] != "inputImage" for x in packed_stripped)
    assert "data:image/png;base64" not in json.dumps(packed_stripped)
    focused_s = json.loads(packed_stripped[0]["text"])
    assert focused_s["image_files"] == ["evidence/0002-packed.png"]
    assert (tmp_path / "evidence/0002-packed.png").exists()

    # Single-image tool output is also stripped cleanly when workspace is provided
    single_items = [
        {"type": "inputText", "text": json.dumps({"ok": True, "image_files": ["evidence/0003-0.png"]})},
        {"type": "inputImage", "imageUrl": _mk_uri(256, 256, (12, 34, 56))},
    ]
    single_stripped, n_single = pack_tool_output_images(
        single_items, remaining_image_budget=10, workspace=tmp_path, call_index=3, strip_inline_images=True
    )
    assert n_single == 0
    assert len(single_stripped) == 1 and single_stripped[0]["type"] == "inputText"
    assert "data:image/png;base64" not in json.dumps(single_stripped)


def test_callhead12_integration_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the 12-task registry, fallback tables and RestockBowls risk head."""
    from autorescue.core.sim_io import MAIN_TASKS, validate_train_dev_case
    from autorescue.nodes.call_head import (
        CallHead12Runtime,
        build_callhead12_tables,
        ensure_callhead12_on_path,
    )

    deploy12_tasks = (
        "OpenCabinet",
        "PickPlaceDrawerToCounter",
        "TurnOnMicrowave",
        "CoffeeSetupMug",
        "TurnOffStove",
        "CloseBlenderLid",
        "StackBowlsInSink",
        "HeatMug",
        "SnackSorting",
        "PrepareCoffee",
        "AdjustHeat",
        "RestockBowls",
    )
    for t in deploy12_tasks:
        assert t in MAIN_TASKS, f"{t} missing from MAIN_TASKS"
    validate_train_dev_case(
        {"task": "RestockBowls", "split": "pretrain", "partition": "Train-Dev", "seed": 28001}
    )

    ch_root = ensure_callhead12_on_path("v18-grid-t95")
    assert (ch_root / "stagegt12" / "privileged12.py").is_file()
    from stagehead.deploy12._shared import load_config

    cfg_v18 = load_config()
    assert cfg_v18["n"] == 1
    assert cfg_v18["head_every_steps"] == 16

    # Fallback table synthesis for v5-reused tasks (`ppdc`, `csm`, `tos`) missing from default.json
    sample_route = [
        {"stage_index": 0, "stage_key": "0:GRASP", "group": 0, "op_index": 0, "op_key": "tos", "primitive": "GRASP"},
        {"stage_index": 1, "stage_key": "0:ROTATE", "group": 0, "op_index": 0, "op_key": "tos", "primitive": "ROTATE"},
    ]
    tbl_tos, fb_tos = build_callhead12_tables("TurnOffStove", cfg_v18, sample_route, 750)
    assert fb_tos is True
    assert tbl_tos["H"] == 750
    assert tbl_tos["budget_B"] == {"0:GRASP": None, "0:ROTATE": None}

    tbl_cbl, fb_cbl = build_callhead12_tables(
        "CloseBlenderLid",
        cfg_v18,
        [{"stage_index": 0, "stage_key": "0:GRASP", "group": 0, "op_index": 0, "op_key": "lid", "primitive": "GRASP"}],
        900,
    )
    assert fb_cbl is False
    assert tbl_cbl["H"] == 900

    # Mock Tracker12 + fake head with real v18-grid-small task vocab to verify RestockBowls & TOS routing
    v18_model_cfg = json.loads((ch_root / "weights" / "v18-grid-small" / "config.json").read_text(encoding="utf-8"))

    class _FakeHead:
        def __init__(self) -> None:
            self.config = v18_model_cfg

        def score(self, *args: Any, **kwargs: Any) -> dict[str, float]:
            return {"risk": 0.42, "risk_std": 0.05}

    class _FakeTracker:
        def __init__(self, task: str, held_rule: str = "v5") -> None:
            self.task = task
            self.route = sample_route

        def init(self, env: Any) -> dict[str, Any]:
            return {}

        def measure(self, env: Any) -> dict[str, Any]:
            return {"env_success": False, "0__held": False}

        def step(self, x: dict[str, Any]) -> dict[str, Any]:
            return {
                "raw": 0,
                "stage": 0,
                "op_index": 0,
                "op_key": "k",
                "primitive": "GRASP",
                "stage_index": 0,
                "op_stage": [0],
                "op_completed": [False],
                "events": [],
                "done": False,
            }

    import stagegt12.primitives12 as p12

    monkeypatch.setattr(p12, "Tracker12", _FakeTracker)

    class _DummyEnv:
        horizon = 750

    rt_tos = CallHead12Runtime(
        "TurnOffStove",
        _DummyEnv(),
        operating_point="v18-grid-t95",
        head_override=_FakeHead(),
    )
    assert rt_tos.head_enabled is True
    assert rt_tos.used_tables_fallback is True
    step0 = rt_tos.on_step(0, _DummyEnv())
    assert step0["call"] is False

    rt_restock = CallHead12Runtime(
        "RestockBowls",
        _DummyEnv(),
        operating_point="v18-grid-t95",
        head_override=_FakeHead(),
    )
    assert rt_restock.head_enabled is True
    assert rt_restock.used_tables_fallback is False
    step0_r = rt_restock.on_step(0, _DummyEnv())
    assert step0_r["call"] is False
    dec0_r = rt_restock.on_decision(0, {"observation/state": np.zeros(16)}, np.zeros((3, 16, 2048), dtype=np.float16), np.zeros((16, 12), dtype=np.float32), {})
    assert dec0_r["call"] is False

    # RoundManifest validates call_head_mode cleanly
    rm = RoundManifest(
        round_id="r_ch12",
        experiment="exp_ch12",
        task="RestockBowls",
        call_head_mode="callhead12",
        callhead12_operating_point="v18-grid-t95",
    )
    assert rm.call_head_mode == "callhead12"
    with pytest.raises(ValueError, match="Invalid call_head_mode"):
        RoundManifest(round_id="r_bad", experiment="exp_bad", task="OpenCabinet", call_head_mode="invalid")


def test_frozen_rerun_02_monotonic_specialist_auto_retire_preserves_sha256(tmp_path: Path) -> None:
    """Frozen retry blocks mutations/promotions while still tracking telemetry & task-local soft demotion without altering SHA-256."""
    store = InnerLoopStore(tmp_path / "inner_loop")
    dud_src = (
        "def bad_surface_press(target_xyz):\n"
        " return move_eef(target_xyz, goal_quat='keep', gripper='open', max_steps=20)\n"
    )
    good_src = (
        "def good_clearance_move(target_xyz):\n"
        " return move_eef(target_xyz, goal_quat='keep', gripper='open', max_steps=20)\n"
    )
    store.propose_specialist_skill(
        name="bad_surface_press",
        source=dud_src,
        description="Dud press helper for testing frozen soft demotion.",
        trigger_symptoms=["empty_pinch", "approach_stalled"],
        task="*",
    )
    store.propose_specialist_skill(
        name="good_clearance_move",
        source=good_src,
        description="Good helper for testing frozen telemetry without auto-promote.",
        trigger_symptoms=["workspace_clearance_blocked", "approach_stalled"],
        task="*",
    )
    freeze_rec = store.freeze_playbook("TurnOnMicrowave", student_policy_version="pi05-baseline")
    assert store.is_playbook_frozen("TurnOnMicrowave") is True

    # Under frozen retry, winning skill logs telemetry/WT without mutating active->promoted status
    for idx in range(2):
        store.record_specialist_skill_outcome(
            task="TurnOnMicrowave",
            source_episode=f"TurnOnMicrowave_s10{idx}",
            skill_names=["good_clearance_move"],
            stage_advanced=True,
            episode_rescued=True,
        )
    store.record_winning_trunk_rescue(
        task="TurnOnMicrowave",
        source_episode="TurnOnMicrowave_s105",
        skill_names=["good_clearance_move"],
    )
    # 1) Single-episode correlation protection: 6 failures inside the SAME episode count as 1 episode -> NOT demoted!
    for _ in range(6):
        store.record_specialist_skill_outcome(
            task="TurnOnMicrowave",
            source_episode="TurnOnMicrowave_s200",
            skill_names=["bad_surface_press"],
            stage_advanced=False,
        )
    assert any(
        m["name"] == "bad_surface_press"
        for m in store.match_specialist_skills("TurnOnMicrowave", ["empty_pinch"])
    )

    # 2) Across 4 DISTINCT zero-advance episodes (`0/4`), dud is soft-demoted on TurnOnMicrowave (NOT deleted globally!)
    for idx in range(1, 4):
        store.record_specialist_skill_outcome(
            task="TurnOnMicrowave",
            source_episode=f"TurnOnMicrowave_s20{idx}",
            skill_names=["bad_surface_press"],
            stage_advanced=False,
        )
    assert store.match_specialist_skills("TurnOnMicrowave", ["empty_pinch"]) == []

    # 3) Explicit Coach retirement is blocked while frozen (strict read-only lock)
    with pytest.raises(RuntimeError, match="SHA-256 frozen"):
        store.retire_specialist_skills(
            skill_names=["bad_surface_press"],
            task="TurnOnMicrowave",
            reason="Frozen lock must reject mutation",
        )

    # 4) Low-rate drag (`1/10`) naturally sinks below winning skill in Laplace win-rate ranking!
    store.unfreeze_playbook_for_repair("TurnOnMicrowave", reason="test_drag_skill")
    store.propose_specialist_skill(
        name="drag_low_rate_helper",
        source=dud_src.replace("bad_surface_press", "drag_low_rate_helper"),
        description="Low-rate 10% drag skill.",
        trigger_symptoms=["approach_stalled"],
        task="*",
    )
    store.freeze_playbook("TurnOnMicrowave", student_policy_version="pi05-baseline")
    store.record_specialist_skill_outcome(
        task="TurnOnMicrowave",
        source_episode="TurnOnMicrowave_s400",
        skill_names=["drag_low_rate_helper"],
        stage_advanced=True,
    )
    for idx in range(1, 10):
        store.record_specialist_skill_outcome(
            task="TurnOnMicrowave",
            source_episode=f"TurnOnMicrowave_s40{idx}",
            skill_names=["drag_low_rate_helper"],
            stage_advanced=False,
        )
    ranked = store.match_specialist_skills("TurnOnMicrowave", ["approach_stalled"], max_matches=2)
    assert ranked[0]["name"] == "good_clearance_move"  # Proven winner ranks strictly ahead of 1/10 drag

    # Frozen Playbook SHA-256 integrity remains 100% valid!
    store.verify_frozen_integrity("TurnOnMicrowave", expected_sha256=freeze_rec["playbook_sha256"])

    # Unfreezing lets Coach explicitly retire both underperforming skills cleanly
    store.unfreeze_playbook_for_repair("TurnOnMicrowave", reason="coach_cleanup")
    store.retire_specialist_skills(
        skill_names=["bad_surface_press", "drag_low_rate_helper"],
        task="TurnOnMicrowave",
        reason="Coach pruned zero-advance and low-win-rate helpers after symptom review",
        wave_index=2,
    )
    active = store.list_specialist_skills("TurnOnMicrowave", include_retired=False)
    assert [s["name"] for s in active] == ["good_clearance_move"]
    assert active[0]["status"] == "active"  # not promoted while frozen
    assert active[0]["stats"]["stage_advances"] == 2
    assert active[0]["stats"]["winning_trunk_uses"] == 1

    all_sp = {s["name"]: s for s in store.list_specialist_skills("TurnOnMicrowave", include_retired=True)}
    assert all_sp["bad_surface_press"]["status"] == "retired"
    assert "coach_retired" in all_sp["bad_surface_press"]["retire_reason"]
    assert all_sp["drag_low_rate_helper"]["status"] == "retired"
    assert "coach_retired" in all_sp["drag_low_rate_helper"]["retire_reason"]


def test_adaptive_symptom_manifest_defaults_and_roundtrip(tmp_path):
    """Verify adaptive-symptom RoundManifest defaults and round-trip serialization."""
    mf = RoundManifest(round_id="r_adapt", experiment="exp_adapt", task="TurnOnMicrowave")
    assert mf.pipeline_mode == "adaptive_symptom"
    assert mf.symptom_trigger_threshold == 3
    assert mf.max_coach_triggers_per_round is None
    assert mf.adaptive_trigger_schedule == [5, 8, 12]
    assert mf.adaptive_cooldown_episodes == 6

    mp = tmp_path / "manifest.json"
    mf.save(mp)
    reloaded = RoundManifest.load(mp)
    assert reloaded.pipeline_mode == "adaptive_symptom"
    assert reloaded.symptom_trigger_threshold == 3
    assert reloaded.max_coach_triggers_per_round is None
    assert reloaded.adaptive_trigger_schedule == [5, 8, 12]
    assert reloaded.adaptive_cooldown_episodes == 6


def test_adaptive_symptom_trigger_unit_rules():
    """Verify symptom-clustered Level-1 trigger ignores sparse noise & 0-token timeouts, fires on >=3 same symptom."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autorescue_round.py"
    spec = importlib.util.spec_from_file_location("run_autorescue_round_unit", script_path)
    assert spec is not None and spec.loader is not None
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)

    def _row(seed: int, *, banked: bool, syms: list[str], rewinds: int = 0, status: str = "completed", tokens: int = 5000, attempts: int = 2):
        return {
            "source_id": f"TurnOffStove_s{seed:03d}",
            "seed": seed,
            "status": status,
            "success": banked,
            "clean_banked": banked,
            "rewind_ops_count": rewinds,
            "effective_tokens": tokens,
            "attempt_count": attempts,
            "symptoms_by_attempt": [{"attempt": 1, "symptoms": syms}, {"attempt": 2, "symptoms": syms}],
        }

    # 1. Sparse noise: 3 failed episodes with 3 DIFFERENT orthogonal symptoms -> must NOT trigger
    sparse = [
        _row(1, banked=False, syms=["empty_pinch"]),  # legacy alias -> grasp_failure
        _row(2, banked=False, syms=["wrist_near_limit"]),  # legacy alias -> kinematic_limit
        _row(3, banked=False, syms=["approach_stalled"]),  # legacy alias -> collision_stall
        _row(4, banked=True, syms=["grasp_failure"], rewinds=0),  # clean 0-rewind success does not count
        _row(5, banked=False, syms=["grasp_failure"], status="error", tokens=0, attempts=0),  # 0-token init timeout excluded
    ]
    verdict_sparse = rr._evaluate_symptom_coach_trigger(sparse, symptom_threshold=3)
    assert verdict_sparse["trigger"] is False
    assert verdict_sparse["dominant_symptom"] is None
    assert verdict_sparse["symptom_episode_counts"] == {
        "collision_stall": 1,
        "grasp_failure": 1,
        "kinematic_limit": 1,
    }

    # 2. Same-symptom cluster across 2 failed + 1 high-rewind (>=3) bottleneck = 3 DISTINCT episodes -> FIRES!
    # Notice legacy aliases (`empty_pinch`, `slip_under_load`) canonicalize into `grasp_failure` and count ONCE per ep.
    clustered = [
        _row(10, banked=False, syms=["empty_pinch"]),
        _row(11, banked=False, syms=["slip_under_load", "approach_stalled"]),
        _row(12, banked=True, syms=["grasp_failure"], rewinds=3),
    ]
    verdict_fire = rr._evaluate_symptom_coach_trigger(clustered, symptom_threshold=3)
    assert verdict_fire["trigger"] is True
    assert verdict_fire["dominant_symptom"] == "grasp_failure"
    assert verdict_fire["dominant_symptom_count"] == 3
    assert verdict_fire["symptom_episode_seeds"]["grasp_failure"] == [10, 11, 12]


def test_adaptive_symptom_pipeline_smooth_skip_and_trigger_reset_rerun_resume(tmp_path, monkeypatch):
    """End-to-end verification of `adaptive_symptom` mode:
    (A) Smooth task incurs 0 Coach triggers;
    (B) Repeating `empty_pinch` triggers Level-1 Specialist Coach immediately without waiting for 10 episodes,
        resets counter, reruns earlier failed seeds (`rerun_02`), and is 100% resume-idempotent.
    """
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autorescue_round.py"
    spec = importlib.util.spec_from_file_location("run_autorescue_round_adapt", script_path)
    assert spec is not None and spec.loader is not None
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)

    # --- Case A: Smooth task -> 0 Coach triggers ---
    smooth_dir = tmp_path / "smooth_run"
    smooth_coach_calls = {"count": 0}

    def fake_worker_smooth(manifest_path, task, seed, wave_index, *, stage_tag="adaptive"):
        sid = f"{task}_s{seed:03d}"
        res = {
            "source_id": sid,
            "seed": seed,
            "wave_index": wave_index,
            "stage_tag": stage_tag,
            "status": "completed",
            "teacher_started": True,
            "success": True,
            "clean_banked": True,
            "newly_banked_unique": True,
            "rewind_ops_count": 0,
            "attempt_count": 1,
            "effective_tokens": 1200,
            "total_wall_seconds": 1.0,
            "symptoms_by_attempt": [],
            "strict_replay": {"strict_replay_passed": True, "final_success": True, "max_abs_diff": 0.0},
        }
        out = smooth_dir / "episodes" / sid / "result.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res), encoding="utf-8")
        return res

    def fake_coach_never(**kwargs):
        smooth_coach_calls["count"] += 1
        return {"proposal": {"no_change": True}, "effective_tokens": 0}

    monkeypatch.setattr(rr, "_spawn_worker_subprocess", fake_worker_smooth)
    monkeypatch.setattr(rr, "run_post_wave_coach", fake_coach_never)
    monkeypatch.setattr(rr, "configure_codex_proxy", lambda: {})

    sum_smooth = rr.run_outer_collection_round(
        smooth_dir,
        task="TurnOnMicrowave",
        target_clean=4,
        max_trials=10,
        pipeline_mode="adaptive_symptom",
        parallel_workers=1,
        candidate_seeds=[0, 1, 2, 3, 4],
        specialist_coach_mode=True,
    )
    assert sum_smooth["totals"]["clean_banked_count"] == 4
    assert smooth_coach_calls["count"] == 0
    assert sum_smooth["adaptive_symptom_metrics"]["triggers_used"] == 0

    # --- Case B: Hard task with 3 repeating `empty_pinch` failures triggers Level-1 immediately! ---
    hard_dir = tmp_path / "hard_run"
    worker_calls = {"count": 0}
    coach_calls = {"count": 0}

    def fake_worker_hard(manifest_path, task, seed, wave_index, *, stage_tag="adaptive"):
        sid = f"{task}_s{seed:03d}"
        out_dir = hard_dir / ("rerun_02" if stage_tag == "rerun_02" else "episodes") / sid
        res_file = out_dir / "result.json"
        if res_file.is_file():
            return json.loads(res_file.read_text(encoding="utf-8"))
        worker_calls["count"] += 1
        store = InnerLoopStore(hard_dir / "inner_loop")
        has_new_skill = len(store.list_specialist_skills(task, include_retired=False)) > 0
        # Before Specialist Coach promotes a skill, seeds 0, 1, 2 fail with `empty_pinch`; once promoted, all succeed!
        ok = has_new_skill
        res = {
            "source_id": sid,
            "seed": seed,
            "wave_index": wave_index,
            "stage_tag": stage_tag,
            "status": "completed",
            "teacher_started": True,
            "success": ok,
            "clean_banked": ok,
            "newly_banked_unique": ok,
            "rewind_ops_count": 0 if ok else 2,
            "attempt_count": 1 if ok else 3,
            "effective_tokens": 1500,
            "total_wall_seconds": 1.0,
            "symptoms_by_attempt": [] if ok else [{"attempt": 1, "symptoms": ["empty_pinch"]}],
            "strict_replay": {"strict_replay_passed": ok, "final_success": ok, "max_abs_diff": 0.0 if ok else None},
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        res_file.write_text(json.dumps(res), encoding="utf-8")
        return res

    def fake_coach_promote(**kwargs):
        from autorescue.outer import resolve_coach_run_dir

        coach_calls["count"] += 1
        assert kwargs.get("coach_layout") == "adaptive"
        store = kwargs["inner_store"]
        w_idx = kwargs["wave_index"]
        store.propose_specialist_skill(
            name="verified_adaptive_pinch",
            source="def verified_adaptive_pinch():\n    return gripper_state()\n",
            description="Closed-loop contact-verified grasp recovery.",
            trigger_symptoms=["empty_pinch"],
            task="*",
        )
        rep = {"proposal": {"no_change": False, "specialist_skills": ["verified_adaptive_pinch"]}, "effective_tokens": 900}
        rep_p = resolve_coach_run_dir(kwargs["run_dir"], w_idx, layout="adaptive") / "coach_report.json"
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(json.dumps(rep), encoding="utf-8")
        return rep

    monkeypatch.setattr(rr, "_spawn_worker_subprocess", fake_worker_hard)
    monkeypatch.setattr(rr, "run_post_wave_coach", fake_coach_promote)

    sum_hard = rr.run_outer_collection_round(
        hard_dir,
        task="CloseBlenderLid",
        target_clean=5,
        max_trials=12,
        pipeline_mode="adaptive_symptom",
        symptom_trigger_threshold=3,
        max_coach_triggers_per_round=2,
        parallel_workers=1,
        candidate_seeds=[0, 1, 2, 3, 4],
        specialist_coach_mode=True,
    )
    # Triggered right after seed 2 (3 episodes, NOT waiting for 10!), then seeds 3 & 4 succeeded,
    # then rerun_02 rescued seeds 0, 1, 2 -> target_clean=5 met with ONLY 1 Coach call!
    assert coach_calls["count"] == 1
    assert sum_hard["adaptive_symptom_metrics"]["triggers_used"] == 1
    assert sum_hard["adaptive_symptom_metrics"]["trigger_events"][0]["dominant_symptom"] == "grasp_failure"
    assert sum_hard["adaptive_symptom_metrics"]["trigger_events"][0]["window_seeds"] == [0, 1, 2]
    assert sum_hard["totals"]["clean_banked_count"] == 5
    # Verify non-wave canonical directory layout (`coach_runs/trigger_01` + `coach_runs/adaptive_state.json`, NO `coach_waves/`)
    assert (hard_dir / "coach_runs" / "adaptive_state.json").is_file()
    assert (hard_dir / "coach_runs" / "trigger_01" / "coach_report.json").is_file()
    assert not (hard_dir / "coach_waves").exists()

    # Resume idempotency: re-running spawns ZERO new workers or Coach calls!
    w_before = worker_calls["count"]
    c_before = coach_calls["count"]
    sum_resumed = rr.run_outer_collection_round(
        hard_dir,
        task="CloseBlenderLid",
        target_clean=5,
        max_trials=12,
        pipeline_mode="adaptive_symptom",
        symptom_trigger_threshold=3,
        max_coach_triggers_per_round=2,
        parallel_workers=1,
        candidate_seeds=[0, 1, 2, 3, 4],
        specialist_coach_mode=True,
    )
    assert worker_calls["count"] == w_before
    assert coach_calls["count"] == c_before
    assert sum_resumed["totals"]["clean_banked_count"] == 5



def test_cross_task_no_vlm_progress_available_guards_symptoms_and_rewind() -> None:
    """When VLM progress is disabled (`progress_url='none'` / `callhead12`), physics governs symptoms & rewind."""
    from autorescue.core.rewind_tree import classify_attempt_symptoms
    from autorescue.nodes.rewind_head import TrajectoryCleanlinessScorer

    # 1. Active 25-step held-object transit with delta_progress=0.0 is NOT a stall when progress_available=False
    syms_transit = classify_attempt_symptoms(
        opening_trace_m=[0.042] * 25,
        end_opening_m=0.042,
        empty_pinch_steps=0,
        idle_stall_steps=0,
        delta_progress=0.0,
        executed_steps=25,
        progress_available=False,
        net_disp_m=0.09,
        total_rot_deg=6.0,
    )
    assert syms_transit == []

    # Genuinely stuck held-object attempt IS still caught without VLM progress
    syms_stuck = classify_attempt_symptoms(
        opening_trace_m=[0.042] * 25,
        end_opening_m=0.042,
        empty_pinch_steps=0,
        idle_stall_steps=16,
        delta_progress=0.0,
        executed_steps=25,
        progress_available=False,
        net_disp_m=0.004,
        total_rot_deg=1.5,
    )
    assert "collision_stall" in syms_stuck

    # 2. RewindHead commits pure rotation (knob turn), short 3cm press/insertion, and clean release without VLM
    scorer = TrajectoryCleanlinessScorer()
    # Pure 45-deg knob turn around Z (quaternion interpolation from 0 to 45 deg)
    quats_turn = [
        np.array([np.cos(np.deg2rad(22.5 * i / 19.0)), 0.0, 0.0, np.sin(np.deg2rad(22.5 * i / 19.0))])
        for i in range(20)
    ]
    rep_turn = scorer.score_attempt(
        actions=[np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0]) for _ in range(19)],
        eef_positions=[np.array([0.4, -0.2, 0.92]) for _ in range(20)],
        eef_quats=quats_turn,
        opening_trace_m=[0.028] * 20,
        start_progress=0.0,
        end_progress=0.0,
        progress_available=False,
    )
    assert rep_turn.allow_commit_end is True
    assert rep_turn.recommended_op == "COMMIT_END"
    assert rep_turn.recommendation_reason == "clean_physical_substage"

    # Clean 3cm button press / insertion
    rep_press = scorer.score_attempt(
        actions=[np.array([0.0, 0.2, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0]) for _ in range(16)],
        eef_positions=[np.array([0.4, -0.2 + 0.030 * (i / 16.0), 0.92]) for i in range(17)],
        eef_quats=[np.array([1.0, 0.0, 0.0, 0.0]) for _ in range(17)],
        opening_trace_m=[0.078] * 17,
        start_progress=0.0,
        end_progress=0.0,
        progress_available=False,
    )
    assert rep_press.allow_commit_end is True
    assert rep_press.recommended_op == "COMMIT_END"

    # Clean release onto target surface
    rep_release = scorer.score_attempt(
        actions=[np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0]) for _ in range(10)],
        eef_positions=[np.array([0.4, -0.2, 0.92]) for _ in range(11)],
        eef_quats=[np.array([1.0, 0.0, 0.0, 0.0]) for _ in range(11)],
        opening_trace_m=[0.032] * 3 + [0.078] * 8,
        start_progress=0.0,
        end_progress=0.0,
        progress_available=False,
    )
    assert rep_release.allow_commit_end is True
    assert rep_release.recommended_op == "COMMIT_END"

    # Dead-air stall and sustained empty pinch remain strictly blocked when progress_available=False
    rep_stall = scorer.score_attempt(
        actions=[np.zeros(12) for _ in range(20)],
        eef_positions=[np.array([0.4, -0.2, 0.92]) for _ in range(21)],
        eef_quats=[np.array([1.0, 0.0, 0.0, 0.0]) for _ in range(21)],
        opening_trace_m=[0.078] * 21,
        start_progress=0.0,
        end_progress=0.0,
        progress_available=False,
    )
    assert rep_stall.allow_commit_end is False
    assert rep_stall.recommended_op == "REWIND_CURRENT"


def test_cross_task_thin_object_grasp_not_flagged_as_empty_pinch_or_slip() -> None:
    """Thin 3-5mm utensils/bowl rims/lids must not trigger false `empty_pinch` or `slip_under_load`."""
    from autorescue.core.rewind_tree import classify_attempt_symptoms

    # Wide-open approach closing onto a 3.5mm utensil or bowl rim
    syms_thin = classify_attempt_symptoms(
        opening_trace_m=[0.078] * 10 + [0.0035] * 10,
        end_opening_m=0.0035,
        empty_pinch_steps=0,
        idle_stall_steps=0,
        delta_progress=0.0,
        executed_steps=20,
        progress_available=False,
        net_disp_m=0.06,
        total_rot_deg=5.0,
    )
    assert "grasp_failure" not in syms_thin
    assert syms_thin == []

    # Closed-fist pushing/pressing (never opened wide to grasp) must NOT trigger false `grasp_failure`!
    syms_closed_push = classify_attempt_symptoms(
        opening_trace_m=[0.001] * 20,
        end_opening_m=0.001,
        empty_pinch_steps=0,
        idle_stall_steps=0,
        delta_progress=0.0,
        executed_steps=20,
        progress_available=False,
        net_disp_m=0.06,
        total_rot_deg=2.0,
    )
    assert "grasp_failure" not in syms_closed_push
    assert syms_closed_push == []

    # True empty jaw closure (<2mm after opening wide) IS still caught as grasp_failure
    syms_empty = classify_attempt_symptoms(
        opening_trace_m=[0.078, 0.050, 0.020, 0.0012, 0.0012],
        end_opening_m=0.0012,
        empty_pinch_steps=2,
        executed_steps=10,
        progress_available=False,
    )
    assert "grasp_failure" in syms_empty


def test_cross_task_specialist_library_capacity_and_per_symptom_bucket_cap(tmp_path: Path) -> None:
    """Shared `task='*'` library scales across the 4 orthogonal symptoms (>6 skills) while capping each bucket at 4."""
    store = InnerLoopStore(tmp_path / "inner_loop")
    max_per_sym = store.MAX_SPECIALIST_SKILLS_PER_SYMPTOM
    buckets = [
        ("grasp_failure", max_per_sym),
        ("kinematic_limit", 3),
        ("collision_stall", 2),
        ("progress_stall", 1),
    ]
    idx = 0
    for sym, count in buckets:
        for _ in range(count):
            idx += 1
            name = f"helper_{sym}_{idx}"
            store.propose_specialist_skill(
                name=name,
                source=f"def {name}(p):\n return move_eef(p, goal_quat='keep', gripper='open', max_steps=10)\n",
                description=f"Cross-task helper #{idx} for {sym}.",
                trigger_symptoms=[sym],
                task="*",
                evidence_episodes=[f"TaskA_s{idx:03d}"],
            )
    expected_total = sum(c for _, c in buckets)
    active = store.list_specialist_skills("*", include_retired=False)
    assert len(active) == expected_total

    # (max_per_sym + 1)th skill in `grasp_failure` bucket hits per-symptom cap unless `supersedes` is provided
    with pytest.raises(ValueError, match="Symptom bucket 'grasp_failure'"):
        store.propose_specialist_skill(
            name="helper_grasp_overflow",
            source="def helper_grasp_overflow(p):\n return move_eef(p, goal_quat='keep', gripper='open', max_steps=10)\n",
            description="Overflow grasp helper.",
            trigger_symptoms=["slip_under_load"],  # legacy alias canonicalizes to grasp_failure!
            task="*",
        )
    # Superseding one skill in that bucket works cleanly
    store.propose_specialist_skill(
        name="helper_grasp_v2",
        source="def helper_grasp_v2(p):\n return move_eef(p, goal_quat='keep', gripper='open', max_steps=10)\n",
        description="Improved grasp helper.",
        trigger_symptoms=["grasp_failure"],
        task="*",
        supersedes="helper_grasp_failure_1",
    )
    assert len(store.list_specialist_skills("*", include_retired=False)) == expected_total


def test_cross_task_per_task_suppression_preserves_proven_winners(tmp_path: Path) -> None:
    """Task-local soft demotion isolates mismatched tasks while leaving explicit retirement to Coach."""
    from autorescue.nodes.rescue_node import build_autorescue_skill_bundle
    from autorescue.outer.wave_coach import WaveCoachTools

    store = InnerLoopStore(tmp_path / "inner_loop")
    store.propose_specialist_skill(
        name="pull_axis_helper",
        source="def pull_axis_helper(p):\n return move_eef(p, goal_quat='keep', gripper='close', max_steps=12)\n",
        description="Axis-aligned pull helper proven on articulated pulls.",
        trigger_symptoms=["slip_under_load"],
        task="*",
    )
    store.propose_specialist_skill(
        name="global_dud_helper",
        source="def global_dud_helper(p):\n return move_eef(p, goal_quat='keep', gripper='open', max_steps=12)\n",
        description="Unproven dud across tasks.",
        trigger_symptoms=["approach_stalled"],
        task="*",
    )

    # 1. `pull_axis_helper` proves itself on `OpenDrawer` (2 advances -> promoted)
    for ep in ("OpenDrawer_s001", "OpenDrawer_s002"):
        store.record_specialist_skill_outcome(
            task="OpenDrawer",
            source_episode=ep,
            skill_names=["pull_axis_helper"],
            stage_advanced=True,
            episode_rescued=True,
        )

    # 2. `pull_axis_helper` fails 0/4 on `RestockBowls` -> soft-demoted ONLY on `RestockBowls` (never deleted!)
    for i in range(4):
        store.record_specialist_skill_outcome(
            task="RestockBowls",
            source_episode=f"RestockBowls_s01{i}",
            skill_names=["pull_axis_helper"],
            stage_advanced=False,
        )
    all_specs = {s["name"]: s for s in store.list_specialist_skills("*", include_retired=True)}
    assert all_specs["pull_axis_helper"]["status"] == "promoted"
    assert all_specs["pull_axis_helper"]["suppressed_tasks"] == ["RestockBowls"]

    # Excluded from matching & Tier-1 catalog on `RestockBowls`, preserved on `OpenDrawer` & unseen `OpenCabinet`!
    assert store.match_specialist_skills("RestockBowls", ["slip_under_load"]) == []
    assert [m["name"] for m in store.match_specialist_skills("OpenDrawer", ["slip_under_load"])] == ["pull_axis_helper"]
    assert [m["name"] for m in store.match_specialist_skills("OpenCabinet", ["slip_under_load"])] == ["pull_axis_helper"]

    bundle_bowls = build_autorescue_skill_bundle("RestockBowls", store, include_specialist_catalog=True)
    bundle_drawer = build_autorescue_skill_bundle("OpenDrawer", store, include_specialist_catalog=True)
    assert "pull_axis_helper" not in bundle_bowls["content"]
    assert "pull_axis_helper" in bundle_drawer["content"]

    # 3. Coach sees `suppressed_tasks` & `current_task_stats` and retires `global_dud_helper` cleanly via `retire_skills`
    coach = WaveCoachTools(
        run_dir=tmp_path,
        inner_store=store,
        task="RestockBowls",
        wave_index=1,
        wave_results=[{"source_id": "RestockBowls_s010", "seed": 10, "clean_banked": False}],
        specialist_mode=True,
        require_dry_run_for_skill=True,
    )
    pb = coach.read_current_playbook()
    pb_by_name = {s["name"]: s for s in pb["active_specialist_skills"]}
    assert pb_by_name["pull_axis_helper"]["suppressed_tasks"] == ["RestockBowls"]
    assert pb_by_name["pull_axis_helper"]["current_task_stats"]["invocations"] == 4

    prop_ret = coach.propose_wave_update(
        rationale="Retire ineffective approach helper after inspecting symptom cluster.",
        retire_skills=["global_dud_helper"],
    )
    assert [r["name"] for r in prop_ret["retired_specialist_skills"]] == ["global_dud_helper"]
    all_specs_after = {s["name"]: s for s in store.list_specialist_skills("*", include_retired=True)}
    assert all_specs_after["global_dud_helper"]["status"] == "retired"
    assert "coach_retired" in all_specs_after["global_dud_helper"]["retire_reason"]
    assert all_specs_after["pull_axis_helper"]["status"] == "promoted"


def test_empirical_dry_run_admission_gate_rejects_noop_failed_assertion_stall_and_symptom_recurrence(
    tmp_path: Path,
) -> None:
    """Empirical dry-run gate blocks syntax-only no-ops, failed assertions, stalls, and target-symptom recurrence."""
    from autorescue.outer.wave_coach import WaveCoachTools

    store = InnerLoopStore(tmp_path / "inner_loop")
    dry_outcomes: dict[str, dict[str, Any]] = {}

    def _mock_runner(**kwargs: Any) -> dict[str, Any]:
        return dict(dry_outcomes[str(kwargs["skill_name"])])

    coach = WaveCoachTools(
        run_dir=tmp_path,
        inner_store=store,
        task="CloseBlenderLid",
        wave_index=1,
        wave_results=[{"source_id": "CloseBlenderLid_s001", "seed": 1, "clean_banked": False}],
        specialist_mode=True,
        require_dry_run_for_skill=True,
        min_dry_run_snapshots=1,
        snapshot_dry_runner=_mock_runner,
    )

    # 1. Zero-step no-op (`program_ok=True, executed_steps=0`) is REJECTED by empirical gate
    src_noop = "def noop_pinch_helper(p):\n return {'ok': True}\n"
    dry_outcomes["noop_pinch_helper"] = {"program_ok": True, "executed_steps": 0, "task_success": False}
    r_noop = coach.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s001",
        skill_name="noop_pinch_helper",
        skill_source=src_noop,
        test_code="result = noop_pinch_helper([0.4, -0.2, 0.9])",
    )
    assert r_noop["empirical_gate_passed"] is False
    assert "insufficient_executed_steps" in r_noop["empirical_gate_reason"]

    # 2. Failed contact assertion (`assertion_passed=False, EMPTY_PINCH`) is REJECTED
    src_bad_assert = "def bad_assert_helper(p):\n return move_eef(p, gripper='close', max_steps=15)\n"
    dry_outcomes["bad_assert_helper"] = {
        "program_ok": True,
        "executed_steps": 15,
        "task_success": False,
        "result": {"assertion_passed": False, "contact_verdict": "EMPTY_PINCH"},
    }
    r_assert = coach.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s001",
        skill_name="bad_assert_helper",
        skill_source=src_bad_assert,
        test_code="result = bad_assert_helper([0.4, -0.2, 0.9])",
    )
    assert r_assert["empirical_gate_passed"] is False
    assert "assertion_failed" in r_assert["empirical_gate_reason"]

    # 3. Cleanliness blocked (`allow_commit_end=False`) is REJECTED
    src_stall = "def dead_stall_helper(p):\n return move_eef(p, gripper='open', max_steps=20)\n"
    dry_outcomes["dead_stall_helper"] = {
        "program_ok": True,
        "executed_steps": 20,
        "task_success": False,
        "cleanliness": {"allow_commit_end": False},
    }
    r_stall = coach.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s001",
        skill_name="dead_stall_helper",
        skill_source=src_stall,
        test_code="result = dead_stall_helper([0.4, -0.2, 0.9])",
    )
    assert r_stall["empirical_gate_passed"] is False
    assert "cleanliness_blocked" in r_stall["empirical_gate_reason"]

    # 4. Dry-run executes cleanly yet REPRODUCES its own claimed target symptom -> BLOCKED at propose_wave_update!
    src_repro = "def leaky_pinch_helper(p):\n return move_eef(p, gripper='close', max_steps=20)\n"
    dry_outcomes["leaky_pinch_helper"] = {
        "program_ok": True,
        "executed_steps": 20,
        "task_success": False,
        "cleanliness": {"allow_commit_end": True},
        "symptoms": ["empty_pinch"],
    }
    r_repro = coach.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s001",
        skill_name="leaky_pinch_helper",
        skill_source=src_repro,
        test_code="result = leaky_pinch_helper([0.4, -0.2, 0.9])",
    )
    assert r_repro["empirical_gate_passed"] is True
    with pytest.raises(ValueError, match="reproduced its own target symptom"):
        coach.propose_wave_update(
            rationale="Attempt to admit helper that still triggers empty_pinch.",
            specialist_skills=[
                {
                    "name": "leaky_pinch_helper",
                    "description": "Helper claiming to fix empty_pinch.",
                    "trigger_symptoms": ["empty_pinch"],
                    "source": src_repro,
                }
            ],
        )

    # 5. Genuine symptom-free physical pass is ADMITTED cleanly!
    src_solid = "def solid_pinch_helper(p):\n return guarded_grasp(p, clearance=0.05, lift=0.04)\n"
    dry_outcomes["solid_pinch_helper"] = {
        "program_ok": True,
        "executed_steps": 24,
        "task_success": False,
        "cleanliness": {"allow_commit_end": True},
        "symptoms": [],
        "result": {"assertion_passed": True, "contact_verdict": "GRASP_SOLID"},
    }
    r_solid = coach.dry_run_on_snapshot(
        source_id="CloseBlenderLid_s001",
        skill_name="solid_pinch_helper",
        skill_source=src_solid,
        test_code="result = solid_pinch_helper([0.4, -0.2, 0.9])",
    )
    assert r_solid["empirical_gate_passed"] is True
    prop_ok = coach.propose_wave_update(
        rationale="Admit empirically verified symptom-free grasp helper.",
        specialist_skills=[
            {
                "name": "solid_pinch_helper",
                "description": "Verified closed-loop grasp helper eliminating empty pinch.",
                "trigger_symptoms": ["empty_pinch"],
                "source": src_solid,
            }
        ],
    )
    assert [s["name"] for s in prop_ok["registered_specialist_skills"]] == ["solid_pinch_helper"]


def test_pipeline_audit_fixes_progress_callhead12_calibration_egl_isolation_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify end-to-end audit fixes:
    1) `callhead12` preserves `progress_url` and calibrates `S_0` progress onto the VLM progress scale (no `1-risk` vs VLM progress dip);
    2) `adaptive_symptom` defaults `specialist_coach_mode=True`;
    3) `_resolve_visible_egl_device_ids` strictly respects `CUDA_VISIBLE_DEVICES` / `AUTORESCUE_EGL_DEVICES`;
    4) `decide_rewind` skill refresh never leaks unpromoted candidate skills when `include_candidates=False`.
    """
    import importlib.util

    from autorescue.core import sim_io

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autorescue_round.py"
    spec = importlib.util.spec_from_file_location("run_autorescue_round_audit", script_path)
    assert spec is not None and spec.loader is not None
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)

    # 1. EGL GPU isolation strictly honors CUDA_VISIBLE_DEVICES & AUTORESCUE_EGL_DEVICES (never touches GPU 0/1!)
    assert rr._resolve_visible_egl_device_ids({"CUDA_VISIBLE_DEVICES": "4,5"}) == ["4", "5"]
    assert rr._resolve_visible_egl_device_ids({"CUDA_VISIBLE_DEVICES": "2,3", "AUTORESCUE_EGL_DEVICES": "6,7"}) == ["6", "7"]
    assert rr._resolve_visible_egl_device_ids({"CUDA_VISIBLE_DEVICES": "none"}) == []

    # 2. `RoundManifest` & `run_outer_collection_round` preserve `progress_url` under `callhead12` & set `specialist_coach_mode=True`
    mf_default = RoundManifest(
        round_id="r_audit",
        experiment="exp_audit",
        task="OpenCabinet",
        call_head_mode="callhead12",
    )
    assert mf_default.specialist_coach_mode is True
    assert mf_default.progress_url == "none"

    # 3. `AutoRescueService` calibrates `callhead12` S_0 progress (`1-risk=0.88`) onto real VLM progress scale (`0.22`)
    #    and `decide_rewind` never leaks unpromoted candidate skills when `include_candidates=False`!
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    store = InnerLoopStore(tmp_path / "inner_loop")
    store.propose_skill_candidate(
        name="unpromoted_candidate_only",
        source="def unpromoted_candidate_only():\n return gripper_state()\n",
        description="Unpromoted legacy candidate that must stay hidden when include_candidates=False.",
        task="OpenCabinet",
        proposed_after_wave=1,
        evidence_episodes=["OpenCabinet_s001"],
    )
    store.propose_specialist_skill(
        name="verified_nudge_helper",
        source="def verified_nudge_helper():\n return nudge([0.02, 0.0, 0.0], gripper='open', steps=8)\n",
        description="Simple specialist helper.",
        trigger_symptoms=["approach_stalled"],
        task="*",
    )

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    s1_ch12 = CallHeadStageInfo(
        wake_step=32,
        wake_reasons=["callhead12:head(risk=0.12)"],
        sentinel_peak_step=32,
        default_frame_index=0,
        default_s0_step=32,
        film_frames=[{"step": 32, "progress": 0.88, "opening_m": 0.075, "k_std": 0.01, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 32, "vlm_progress": 0.88, "opening_mm": 75.0, "k_std": 0.01}],
    )
    prog_calls = {"n": 0}

    def _fake_progress(task: str, imgs: list[np.ndarray], lang: str) -> list[float]:
        prog_calls["n"] += 1
        # S_0 calibration returns 0.22 (NOT 0.88!), subsequent stage returns 0.40 (+0.18 gain!)
        val = 0.22 if prog_calls["n"] == 1 else 0.40
        return [val for _ in imgs]

    svc = AutoRescueService(
        backend,
        tmp_path / "exec_audit",
        task="OpenCabinet",
        seed=5,
        stage1_info=s1_ch12,
        inner_store=store,
        include_candidates=False,
        progress_fn=_fake_progress,
    )
    assert svc.tree.nodes["S_0"].progress_score == pytest.approx(0.22)
    assert "unpromoted_candidate_only" not in {s["name"] for s in svc.skill_bundle["registered_skills"]}

    r_run = svc.dispatch(
        "run_feedback_program",
        {"name": "call_spec", "source": "result = verified_nudge_helper()\n"},
    )
    assert r_run["ok"] is True
    # Positive delta_progress (+0.18 = 0.40 - 0.22), NOT fake -0.48 (0.40 - 0.88)!
    assert r_run["data"]["cleanliness"]["delta_progress"] == pytest.approx(0.18, abs=1e-3)
    assert r_run["data"]["cleanliness"]["recommended_op"] == "COMMIT_END"

    r_dec = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "", "tag": "moved_forward"})
    assert r_dec["ok"] is True, r_dec
    assert "unpromoted_candidate_only" not in {s["name"] for s in svc.skill_bundle["registered_skills"]}


def test_pass2_runtime_and_sentinel_audit_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Pass-2 bug fixes: empty_grasp contradiction + push-task safety, DryRun base forwarding,
    reachability guard default, VLM progress health preflight, and layout-invariant place_point retract."""

    from autorescue.nodes.rescue_node import RAW_BASE_PRIMITIVES_PY
    from autorescue.outer import wave_coach as wc

    # 1. OrthogonalDualSentinel empty_grasp: catches real <2mm empty stall even with fingers_stopped=False,
    # ignores thin 3mm grasps, and does NOT false-alarm on closed-fist pushing while progress rises!
    s_empty = OrthogonalDualSentinel(warmup_steps=16, cooldown_steps=16)
    assert s_empty.empty_grasp_opening_m == pytest.approx(0.002)
    s_empty.update(
        step=16,
        progress_score=0.40,
        k_std=0.01,
        eef_pos=np.array([0.0, 0.0, 0.9]),
        opening_m=0.0005,
        fingers_stopped=False,  # real extract_proprio_summary returns False for opening_m <= 0.002!
        commanded_close=True,
    )
    d_empty = s_empty.update(
        step=32,
        progress_score=0.38,
        k_std=0.01,
        eef_pos=np.array([0.0, 0.0, 0.9]),
        opening_m=0.0004,
        fingers_stopped=False,
        commanded_close=True,
    )
    assert d_empty.should_wake_teacher
    assert any("empty_grasp" in r for r in d_empty.reasons)

    # Thin 3mm object grasp must NOT trigger empty_grasp
    s_thin = OrthogonalDualSentinel(warmup_steps=16, cooldown_steps=16)
    for st_i in (16, 32, 48):
        d_thin = s_thin.update(
            step=st_i,
            progress_score=0.40,
            k_std=0.01,
            eef_pos=np.array([0.0, 0.0, 0.9]),
            opening_m=0.003,
            fingers_stopped=True,
            commanded_close=True,
        )
        assert not any("empty_grasp" in r for r in d_thin.reasons)

    # Closed-fist pushing/pressing with rising progress must NOT trigger empty_grasp
    s_push = OrthogonalDualSentinel(warmup_steps=16, cooldown_steps=16)
    for st_i, prog_v in ((16, 0.25), (32, 0.45), (48, 0.65)):
        d_push = s_push.update(
            step=st_i,
            progress_score=prog_v,
            k_std=0.01,
            eef_pos=np.array([0.02 * (st_i // 16), 0.0, 0.9]),
            opening_m=0.0004,
            fingers_stopped=False,
            commanded_close=True,
        )
        assert not d_push.should_wake_teacher

    # 2. Coach `_DryRunService.dispatch("correct_eef")` must forward `base_vel` and `torso_cmd`
    captured: dict[str, Any] = {}

    def _fake_exec_eef(session: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"executed": 2, "halted": False, "control_step": 2}

    monkeypatch.setattr(wc, "execute_eef_chunk", _fake_exec_eef)
    monkeypatch.setattr(wc, "public_observation", lambda obs, step: {"control_step": step})
    dummy_svc = object.__new__(wc._DryRunService)
    dummy_svc.session = type("_S", (), {"total_steps": 2})()
    dummy_svc.backend = type("_B", (), {"observe": lambda self: {}})()
    r_dry = dummy_svc.dispatch(
        "correct_eef",
        {
            "expected_control_step": 0,
            "position": [0.1, 0.2, 0.9],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "gripper": "keep",
            "steps": 2,
            "reason": "step_base_test",
            "base_vel": [0.3, -0.1, 0.0],
            "torso_cmd": 0.2,
        },
    )
    assert r_dry["ok"] is True
    assert captured["base_vel"] == [0.3, -0.1, 0.0]
    assert captured["torso_cmd"] == pytest.approx(0.2)

    # 3. `RoundManifest` defaults fixed-base reachability guard OFF when mobile base `step_base` is active
    mf_default = RoundManifest(round_id="r_chk", experiment="e_chk", task="AdjustHeat")
    assert mf_default.enable_s0_reachability_guard is False

    # 5. `place_point` preserves default 0.18 retract without forced >=0.17 override or hardcoded world -X sweep
    assert "max(0.17, float(retract_m))" not in RAW_BASE_PRIMITIVES_PY
    assert "else (-1.0, 0.0)" not in RAW_BASE_PRIMITIVES_PY
    assert "descent_unreached_before_release" in RAW_BASE_PRIMITIVES_PY


def test_auto_probe_return_succeeds_on_commit_and_losslessly_rewinds_on_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 0-Token Auto-Probe Return: immediate SUCCEEDED on pass, lossless restore on stall, off in real-robot mode."""
    import contextlib

    import autorescue.core.sim_io as sim_io

    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    class _FakeStudentRun:
        def __init__(self, succeed_after: int | None) -> None:
            self._succeed_after = succeed_after
            self._n = 0
            self.trace: list[dict[str, Any]] = []

        def next_action(self, backend: Any, *, compute_k_std: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
            self._n += 1
            if self._succeed_after is not None and self._n >= self._succeed_after:
                backend._succeeded = True
            act = np.zeros(12, dtype=np.float32)
            act[11] = -1.0
            return act, {"k_std": 0.02 if compute_k_std else None}

    class _FakeStudentAdapter:
        def __init__(self, succeed_after: int | None) -> None:
            self._succeed_after = succeed_after

        @contextlib.contextmanager
        def open_rollout(self, backend: Any, **kwargs: Any):
            yield _FakeStudentRun(self._succeed_after)

    def _make_svc(subdir: str, *, succeed_after: int | None, allow_rollback: bool = True) -> tuple[_FakeSimBackend, AutoRescueService]:
        b = _FakeSimBackend()
        tr0 = new_trace(b)
        snap0 = make_full_snapshot(b, tr0, [], -1.0)
        s1 = CallHeadStageInfo(
            wake_step=0,
            wake_reasons=["smoke_wake"],
            sentinel_peak_step=0,
            default_frame_index=0,
            default_s0_step=0,
            film_frames=[{"step": 0, "progress": 0.40, "opening_m": 0.04, "k_std": 0.02, "full_snap": snap0}],
            filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
            film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.40, "opening_mm": 40.0, "k_std": 0.02}],
        )
        svc = AutoRescueService(
            b,
            tmp_path / subdir,
            task="TurnOffStove",
            seed=11,
            stage1_info=s1,
            allow_sim_return_rollback=allow_rollback,
            auto_probe_return=True,
            auto_probe_return_max_steps=24,
            progress_fn=lambda task, imgs, lang: [0.55 for _ in imgs],
        )
        svc.student_adapter = _FakeStudentAdapter(succeed_after)  # type: ignore[assignment]
        return b, svc

    # Case 1: Auto-probe SUCCEEDS immediately on COMMIT_END -> episode finishes as SUCCEEDED with [VLA] tail
    b1, svc1 = _make_svc("probe_pass", succeed_after=4)
    svc1.dispatch("branch_observation", {})
    r_prog1 = svc1.dispatch(
        "run_feedback_program",
        {"name": "clear_bottleneck", "source": "st = nudge([0.04, 0.0, 0.0], gripper='open', steps=5)\nresult = st['control_step']\n"},
    )
    assert r_prog1["ok"] is True
    r_cm1 = svc1.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "bottleneck_cleared"})
    assert r_cm1["ok"] is True
    assert r_cm1["data"]["task_success"] is True
    assert r_cm1["data"]["status"] == "succeeded"
    assert r_cm1["data"]["auto_probe_return"]["vla_can_finish"] is True
    assert svc1.status == "succeeded"
    assert svc1.return_succeeded is True
    assert svc1.auto_probe_attempts == 1
    assert svc1.auto_probe_successes == 1
    assert svc1.return_probe_labels[0]["vla_can_finish"] is True
    summary1 = svc1.save_artifacts()
    assert summary1["vla_handback_steps"] > 0
    assert summary1["auto_probe_successes"] == 1
    assert (svc1.root / "return_probe_labels.json").is_file()

    # Case 2: Auto-probe STALLS -> exact lossless restore to committed anchor, status remains active, negative label logged
    b2, svc2 = _make_svc("probe_stall", succeed_after=None)
    svc2.dispatch("branch_observation", {})
    r_prog2 = svc2.dispatch(
        "run_feedback_program",
        {"name": "partial_stage", "source": "st = nudge([0.04, 0.0, 0.0], gripper='open', steps=5)\nresult = st['control_step']\n"},
    )
    assert r_prog2["ok"] is True
    steps_after_teacher = b2.steps
    eef_after_teacher = b2._eef_pos.copy()
    r_cm2 = svc2.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "partial_progress"})
    assert r_cm2["ok"] is True
    assert r_cm2["data"].get("task_success") is not True
    assert r_cm2["data"]["auto_probe_return"]["probed"] is True
    assert r_cm2["data"]["auto_probe_return"]["vla_can_finish"] is False
    assert r_cm2["data"]["auto_probe_return"]["return_outcome"] == "STALLED_REWOUND_TO_ANCHOR"
    assert svc2.status == "active"
    assert svc2.auto_probe_attempts == 1
    assert svc2.auto_probe_successes == 0
    assert b2.steps == steps_after_teacher
    assert np.allclose(b2._eef_pos, eef_after_teacher)
    assert svc2.return_probe_labels[0]["vla_can_finish"] is False

    # Case 3: Real-robot no-rollback mode forces auto_probe_return_enabled=False; RoundManifest defaults ON
    _, svc3 = _make_svc("probe_real_robot", succeed_after=4, allow_rollback=False)
    assert svc3.auto_probe_return_enabled is False
    assert RoundManifest(round_id="r_ap", experiment="e_ap", task="TurnOffStove").auto_probe_return is True
    p_txt = build_autorescue_task_prompt("Turn off the stove", svc1.stage1_info, allow_sim_return_rollback=True)
    assert "0-Token Auto-Probe Return is ACTIVE" in p_txt


def test_unified_agent_skill_code_and_strategy_with_skill_md_and_preconditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unified Agent Skill architecture (`code` + `strategy`), SKILL.md mirror, 0-Token preconditions, and rewind routing."""
    import autorescue.core.sim_io as sim_io
    from autorescue.nodes.rescue_node import build_autorescue_skill_bundle

    store = InnerLoopStore(tmp_path / "inner_loop")
    code_src = (
        "def adaptive_retry_grasp(goal_pos):\n"
        " return guarded_grasp(goal_pos, clearance=0.05, lift=0.04)\n"
    )
    # 1. Register a `code` Agent Skill (`hand_state='empty'`) and a `strategy` Agent Skill (`hand_state='holding'`)
    rec_code = store.propose_specialist_skill(
        name="adaptive_retry_grasp",
        skill_kind="code",
        source=code_src,
        description="Contact-verified pinch with bounded offset retry.",
        use_when="Empty jaws missed an exposed handle or rim.",
        avoid_when="Already holding an object or inside a tight ceiling cavity.",
        guidance="Ground target with triangulate before invoking.",
        preconditions={"hand_state": "empty", "require_near_limit": False},
        trigger_symptoms=["grasp_failure"],
        task="*",
    )
    rec_strat = store.propose_specialist_skill(
        name="cavity_horizontal_retract_strategy",
        skill_kind="strategy",
        source="",
        description="Tactical boundary for extracting or seating inside enclosed cavities.",
        use_when="Holding an object stalled under an upper shelf or overhang.",
        avoid_when="Open tabletop transit where vertical clearance is unobstructed.",
        guidance="Retract horizontally along the outward surface normal before lifting vertically; avoid vertical clearance > 4cm under overhangs.",
        preconditions={"hand_state": "holding", "require_near_limit": False},
        trigger_symptoms=["collision_stall"],
        task="*",
    )
    assert rec_code["skill_kind"] == "code"
    assert rec_strat["skill_kind"] == "strategy"
    assert rec_strat["source"] == ""

    # 2. Verify readable Agent Skill SKILL.md (+ optional skill.py) mirror on disk
    code_dir = store.agent_skills_dir / "adaptive_retry_grasp"
    strat_dir = store.agent_skills_dir / "cavity_horizontal_retract_strategy"
    assert (code_dir / "SKILL.md").is_file()
    assert (code_dir / "skill.py").is_file()
    assert "skill_kind: code" in (code_dir / "SKILL.md").read_text(encoding="utf-8")
    assert (strat_dir / "SKILL.md").is_file()
    assert not (strat_dir / "skill.py").exists()
    strat_md = (strat_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "skill_kind: strategy" in strat_md
    assert "## Avoid When" in strat_md
    assert "## Guidance" in strat_md

    # 3. Bundle excludes strategy skills from executable `registered_skills` while listing `[STRATEGY]` in catalog
    bundle = build_autorescue_skill_bundle("CoffeeSetupMug", store, include_specialist_catalog=True)
    reg_names = [s["name"] for s in bundle["registered_skills"]]
    assert "adaptive_retry_grasp" in reg_names
    assert "cavity_horizontal_retract_strategy" not in reg_names
    assert "[STRATEGY] `cavity_horizontal_retract_strategy`" in bundle["content"]
    assert "AVOID:" in bundle["content"]

    # 4. 0-Token preconditions strictly filter mismatched runtime hand_state / near_limit
    assert [
        m["name"]
        for m in store.match_specialist_skills(
            "CoffeeSetupMug",
            ["grasp_failure", "collision_stall"],
            runtime_context={"hand_state": "empty", "near_limit": False},
        )
    ] == ["adaptive_retry_grasp"]
    assert [
        m["name"]
        for m in store.match_specialist_skills(
            "CoffeeSetupMug",
            ["grasp_failure", "collision_stall"],
            runtime_context={"hand_state": "holding", "near_limit": False},
        )
    ] == ["cavity_horizontal_retract_strategy"]

    # Strategy skill with `require_near_limit=True` is filtered when `near_limit=False`
    store.propose_specialist_skill(
        name="wrist_unwind_strategy",
        skill_kind="strategy",
        description="Unwind wrist joint saturation via base step before rotating.",
        guidance="Step base laterally 8cm and level EEF quaternion before re-entering rotary stroke.",
        preconditions={"hand_state": "any", "require_near_limit": True},
        trigger_symptoms=["kinematic_limit"],
        task="*",
    )
    assert (
        store.match_specialist_skills(
            "CoffeeSetupMug",
            ["kinematic_limit"],
            runtime_context={"hand_state": "empty", "near_limit": False},
        )
        == []
    )
    assert [
        m["name"]
        for m in store.match_specialist_skills(
            "CoffeeSetupMug",
            ["kinematic_limit"],
            runtime_context={"hand_state": "empty", "near_limit": True},
        )
    ] == ["wrist_unwind_strategy"]

    # 5. Live Rewind surfaces strategy Agent Skill card & attributes reuse on next attempt
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    backend._grip_open = 0.036  # Holding an object!
    backend.env.sim.data.qpos[7:9] = [0.018, -0.018]
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], 1.0)
    s1 = CallHeadStageInfo(
        wake_step=16,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=16,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[{"step": 0, "progress": 0.4, "opening_m": 0.036, "k_std": 0.01, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.4, "opening_mm": 36.0, "k_std": 0.01}],
    )
    svc = AutoRescueService(
        backend,
        tmp_path / "exec_strat",
        task="CoffeeSetupMug",
        seed=5,
        stage1_info=s1,
        inner_store=store,
        allow_sim_return_rollback=True,
        auto_probe_return=False,
        progress_fn=lambda task, imgs, lang: [0.4 for _ in imgs],
    )
    svc.dispatch("branch_observation", {})
    # Stalled attempt while holding object -> collision_stall + hand_state='holding'
    r_run1 = svc.dispatch(
        "run_feedback_program",
        {"name": "stalled_hold", "source": "st = nudge([0.0, 0.0, 0.0], gripper='close', steps=16)\nresult = {'stop_reason': 'stalled'}\n"},
    )
    assert r_run1["ok"] is True
    r_rew = svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "stall_rewind"})
    assert r_rew["ok"] is True
    surfaced = r_rew["data"].get("matched_specialist_skills") or []
    assert [s["name"] for s in surfaced] == ["cavity_horizontal_retract_strategy"]
    assert surfaced[0]["skill_kind"] == "strategy"
    assert "Retract horizontally" in surfaced[0]["guidance"]
    assert "source" not in surfaced[0]

    # Next attempt moves cleanly and commits -> attributes surfaced strategy skill to stage_advances!
    r_run2 = svc.dispatch(
        "run_feedback_program",
        {"name": "clean_retract", "source": "st = nudge([0.05, 0.0, 0.0], gripper='close', steps=8)\nresult = st\n"},
    )
    assert r_run2["ok"] is True
    r_cm = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "retracted_clear"})
    assert r_cm["ok"] is True
    strat_after = {s["name"]: s for s in store.list_specialist_skills("CoffeeSetupMug")}[
        "cavity_horizontal_retract_strategy"
    ]
    assert strat_after["stats"]["stage_advances"] == 1


def test_coach_strategy_skill_trigger_refinements_and_substantive_motion_gate(tmp_path: Path) -> None:
    """Verify Coach can propose strategy skills (0 dry-run), detect mismatched cross-task skills,
    refine triggers safely without breaking pinned snapshot preconditions, and block near-zero-motion code dry-runs."""
    from autorescue.outer.wave_coach import WaveCoachTools

    store = InnerLoopStore(tmp_path / "inner_loop")
    src_clear = (
        "def clearance_preposition(goal_pos):\n"
        " return move_eef(goal_pos, goal_quat='keep', gripper='open', max_steps=16)\n"
    )
    # Seed a proven cross-task code skill with pinned snapshot runtime_context (hand_state='empty')
    store.propose_specialist_skill(
        name="clearance_preposition",
        skill_kind="code",
        source=src_clear,
        description="Raise EEF clear above tabletop obstacles before approach.",
        use_when="Open tabletop approach obstructed by foreground items.",
        avoid_when="",
        preconditions={"hand_state": "any", "require_near_limit": False},
        trigger_symptoms=["collision_stall"],
        task="*",
        verified_snapshots=[
            {
                "task": "SnackSorting",
                "source_id": "SnackSorting_s001",
                "run_dir": str(tmp_path / "run_snack"),
                "replay_to": "S_0",
                "runtime_context": {"hand_state": "empty", "near_limit": False},
            }
        ],
    )
    # Proven winner on SnackSorting, yet fails 0/2 on CoffeeSetupMug
    for ep in ("SnackSorting_s001", "SnackSorting_s002"):
        store.record_specialist_skill_outcome(
            task="SnackSorting",
            source_episode=ep,
            skill_names=["clearance_preposition"],
            stage_advanced=True,
            episode_rescued=True,
        )
    for ep in ("CoffeeSetupMug_s001", "CoffeeSetupMug_s002"):
        store.record_specialist_skill_outcome(
            task="CoffeeSetupMug",
            source_episode=ep,
            skill_names=["clearance_preposition"],
            stage_advanced=False,
        )

    coach = WaveCoachTools(
        run_dir=tmp_path / "run_coffee",
        inner_store=store,
        task="CoffeeSetupMug",
        wave_index=1,
        wave_results=[{"source_id": "CoffeeSetupMug_s001", "seed": 1, "clean_banked": False}],
        specialist_mode=True,
        require_dry_run_for_skill=True,
        min_dry_run_snapshots=1,
        snapshot_dry_runner=lambda **kw: {
            "program_ok": True,
            "executed_steps": 12,
            "task_success": False,
            "cleanliness": {"allow_commit_end": True, "net_disp_m": 0.002, "total_rot_deg": 1.0},
        },
    )

    # 1. `read_current_playbook()` surfaces `mismatched_cross_task_skills` directly to Coach!
    pb = coach.read_current_playbook()
    assert [m["name"] for m in pb["mismatched_cross_task_skills"]] == ["clearance_preposition"]

    # 2. Substantive-motion dry-run guard rejects near-zero displacement/rotation (`0.002m / 1.0 deg`)
    r_tiny = coach.dry_run_on_snapshot(
        source_id="CoffeeSetupMug_s001",
        skill_name="tiny_jitter_helper",
        skill_source="def tiny_jitter_helper(p):\n return move_eef(p, max_steps=12)\n",
        test_code="result = tiny_jitter_helper([0.4, -0.2, 0.9])",
    )
    assert r_tiny["empirical_gate_passed"] is False
    assert "negligible_physical_motion" in r_tiny["empirical_gate_reason"]

    # 3. `trigger_refinements` rejecting pinned positive snapshot (`hand_state='holding'` conflicts with pinned `empty`) is BLOCKED!
    with pytest.raises(ValueError, match="would reject pinned positive snapshot"):
        coach.propose_wave_update(
            rationale="Attempt incompatible hand_state tightening.",
            trigger_refinements=[
                {
                    "name": "clearance_preposition",
                    "rationale": "Wrongly restrict to holding only.",
                    "preconditions": {"hand_state": "holding", "require_near_limit": False},
                }
            ],
        )

    # 4. Valid `trigger_refinements` + new `strategy` Agent Skill (0 dry-runs!) succeed in one proposal!
    prop = coach.propose_wave_update(
        rationale="Refine clearance_preposition boundaries for cavities and add cavity alignment strategy.",
        specialist_skills=[
            {
                "name": "low_ceiling_entry_strategy",
                "skill_kind": "strategy",
                "description": "Horizontal entry strategy under low overhangs or cavities.",
                "use_when": "Approach stalled below an overhang or appliance roof.",
                "avoid_when": "Open tabletop pickup with free overhead space.",
                "guidance": "Keep vertical clearance <= 3cm and enter horizontally along outward normal before lowering.",
                "preconditions": {"hand_state": "holding", "require_near_limit": False},
                "trigger_symptoms": ["collision_stall"],
            }
        ],
        trigger_refinements=[
            {
                "name": "clearance_preposition",
                "rationale": "Restrict clearance_preposition to empty hand and explicitly exclude enclosed cavities.",
                "preconditions": {"hand_state": "empty", "require_near_limit": False},
                "avoid_when": "Inside enclosed cavities or beneath overhangs where vertical lift hits ceiling.",
            }
        ],
    )
    assert [s["name"] for s in prop["registered_specialist_skills"]] == ["low_ceiling_entry_strategy"]
    assert prop["registered_specialist_skills"][0]["skill_kind"] == "strategy"
    assert prop["registered_specialist_skills"][0]["scope"] == "task_probation"
    assert [r["name"] for r in prop["refined_specialist_triggers"]] == ["clearance_preposition"]
    updated_clear = {s["name"]: s for s in store.list_specialist_skills("CoffeeSetupMug")}["clearance_preposition"]
    assert updated_clear["preconditions"]["hand_state"] == "empty"
    assert "enclosed cavities" in updated_clear["avoid_when"]
    assert updated_clear["source"].strip().startswith("def clearance_preposition")

    # 5. Lifecycle check: supersede & retire work on `strategy` skills, and cross-generation inheritance syncs SKILL.md!
    prop_sup_strat = coach.propose_wave_update(
        rationale="Supersede cavity strategy with tighter 2.5cm vertical ceiling guidance.",
        specialist_skills=[
            {
                "name": "low_ceiling_entry_strategy",
                "skill_kind": "strategy",
                "description": "Horizontal entry strategy v2 under low overhangs or cavities.",
                "use_when": "Approach stalled below an overhang or appliance roof.",
                "avoid_when": "Open tabletop pickup with free overhead space.",
                "guidance": "Keep vertical clearance <= 2.5cm and withdraw horizontally along outward normal before lifting.",
                "preconditions": {"hand_state": "holding", "require_near_limit": False},
                "trigger_symptoms": ["collision_stall"],
                "supersedes": "low_ceiling_entry_strategy",
            }
        ],
    )
    assert prop_sup_strat["registered_specialist_skills"][0]["supersedes"] == "low_ceiling_entry_strategy"
    assert "2.5cm" in (store.agent_skills_dir / "low_ceiling_entry_strategy" / "SKILL.md").read_text(encoding="utf-8")

    # Cross-generation inheritance (`begin_new_student_generation` & `clone_promoted_from`) mirrors `agent_skills/SKILL.md`
    child_store = InnerLoopStore(tmp_path / "child_inner_loop")
    child_store.begin_new_student_generation(
        "CoffeeSetupMug",
        new_student_policy_version="pi05-loop2",
        prior_store_dir=store.store_dir,
    )
    assert (child_store.agent_skills_dir / "clearance_preposition" / "SKILL.md").is_file()
    assert (child_store.agent_skills_dir / "clearance_preposition" / "skill.py").is_file()
    assert (child_store.agent_skills_dir / "low_ceiling_entry_strategy" / "SKILL.md").is_file()

    # Retiring a `strategy` skill removes its `agent_skills/<name>/` directory cleanly
    prop_ret_strat = coach.propose_wave_update(
        rationale="Retire superseded strategy skill cleanly.",
        retire_skills=["low_ceiling_entry_strategy"],
    )
    assert [r["name"] for r in prop_ret_strat["retired_specialist_skills"]] == ["low_ceiling_entry_strategy"]
    assert not (store.agent_skills_dir / "low_ceiling_entry_strategy").exists()


def test_dynamic_l1_pacing_cooldown_tail_token_share_and_marginal_gain_l2() -> None:
    """Verify dynamic L1 pacing ([5, 8, 12], cooldown=6, tail & 15% token share guards, marginal-gain breaker -> L2)."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autorescue_round.py"
    spec = importlib.util.spec_from_file_location("run_autorescue_round_dyn", script_path)
    assert spec is not None and spec.loader is not None
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)

    def _ep(seed: int, banked: bool, rewinds: int = 0, sym: str = "collision_stall") -> dict[str, Any]:
        return {
            "source_id": f"Task_s{seed:03d}",
            "seed": seed,
            "status": "completed",
            "teacher_started": True,
            "clean_banked": banked,
            "rewind_ops_count": rewinds,
            "effective_tokens": 10000,
            "attempt_count": 3 if not banked else 1,
            "symptoms_by_attempt": [{"attempt": 1, "symptoms": [sym]}] if (not banked or rewinds >= 3) else [],
        }

    # 1. Trigger #1 progressive schedule [5, 8, 12]: 4 scattered anomalies (no 3-in-a-row failure) does NOT fire; 5th fires!
    scattered_4 = [
        _ep(0, False),
        _ep(1, True, rewinds=3),
        _ep(2, False),
        _ep(3, True, rewinds=3),
        _ep(4, True, rewinds=0),
    ]
    v4 = rr._evaluate_symptom_coach_trigger(
        scattered_4,
        triggers_used=0,
        trigger_schedule=[5, 8, 12],
        cooldown_episodes=6,
        remaining_capacity=15,
        min_remaining_capacity=6,
        remaining_needed_clean=6,
    )
    assert v4["trigger"] is False
    assert v4["anomaly_count"] == 4
    assert v4["anomaly_threshold"] == 5

    scattered_5 = [*scattered_4, _ep(5, False)]
    v5 = rr._evaluate_symptom_coach_trigger(
        scattered_5,
        triggers_used=0,
        trigger_schedule=[5, 8, 12],
        cooldown_episodes=6,
        remaining_capacity=15,
        min_remaining_capacity=6,
        remaining_needed_clean=6,
    )
    assert v5["trigger"] is True
    assert "anomaly_window(5>=5)" in str(v5["trigger_reason"])

    # 2. Verification cooldown blocks Trigger #2 until >= 6 completed episodes have run in the new window
    consec_3 = [_ep(10, False), _ep(11, False), _ep(12, False)]
    v_cool = rr._evaluate_symptom_coach_trigger(
        consec_3,
        triggers_used=1,
        trigger_schedule=[5, 8, 12],
        cooldown_episodes=6,
        remaining_capacity=15,
        min_remaining_capacity=6,
        remaining_needed_clean=6,
    )
    assert v_cool["trigger"] is False
    assert "verification_cooldown" in str(v_cool["block_reason"])

    # 3. Tail guards & 15% Coach token-share cap block wasteful late triggers
    v_tail_cap = rr._evaluate_symptom_coach_trigger(
        scattered_5,
        triggers_used=0,
        trigger_schedule=[5, 8, 12],
        remaining_capacity=5,
        min_remaining_capacity=6,
        remaining_needed_clean=6,
    )
    assert v_tail_cap["trigger"] is False
    assert "tail_remaining_capacity" in str(v_tail_cap["block_reason"])

    v_tail_need = rr._evaluate_symptom_coach_trigger(
        scattered_5,
        triggers_used=0,
        trigger_schedule=[5, 8, 12],
        remaining_capacity=12,
        min_remaining_capacity=6,
        remaining_needed_clean=2,
    )
    assert v_tail_need["trigger"] is False
    assert "tail_nearly_complete" in str(v_tail_need["block_reason"])

    v_tok = rr._evaluate_symptom_coach_trigger(
        scattered_5,
        triggers_used=0,
        trigger_schedule=[5, 8, 12],
        remaining_capacity=12,
        min_remaining_capacity=6,
        remaining_needed_clean=6,
        coach_tokens_so_far=2000,
        total_tokens_so_far=10000,
        max_coach_token_share=0.15,
    )
    assert v_tok["trigger"] is False
    assert "coach_token_share_cap" in str(v_tok["block_reason"])

    # 4. Marginal-gain circuit breaker halts L1 after 2 consecutive no-gain triggers (with max_coach_triggers=None!)
    v_mg = rr._evaluate_symptom_coach_trigger(
        scattered_5,
        triggers_used=2,
        trigger_schedule=[5, 8, 12],
        cooldown_episodes=0,
        consecutive_no_gain=2,
        max_consecutive_no_gain=2,
    )
    assert v_mg["trigger"] is False
    assert "marginal_gain_breaker" in str(v_mg["block_reason"])



def test_audit_fixes_pre_rewind_near_limit_hand_state_and_strategy_promotion_bar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P0/P1 teacher fixes:
    1. Unified `infer_hand_state` across rewind_tree, harness, and wave_coach.
    2. `require_near_limit=True` skills still surface after REWIND_CURRENT restores a safe anchor S_0.
    3. Passive-attribution `strategy` skills require stricter proof (`>=4 advances, >=2 rescues, >=50% WR`)
       before promoting from `task_probation` to global `cross_task`.
    """
    from autorescue.core import sim_io
    from autorescue.core.rewind_tree import infer_hand_state
    from autorescue.core.robot_control import PandaArmControl
    from autorescue.core.sim_io import make_full_snapshot, new_trace
    from autorescue.harness import AutoRescueService
    from autorescue.nodes.call_head import CallHeadStageInfo

    # 1. Unified hand_state bounds
    assert infer_hand_state(0.001) == "empty"
    assert infer_hand_state(0.002) == "holding"
    assert infer_hand_state(0.036) == "holding"
    assert infer_hand_state(0.074) == "holding"
    assert infer_hand_state(0.078) == "empty"

    # 2. Stricter strategy probation promotion bar vs code skill
    store = InnerLoopStore(tmp_path / "inner_loop")
    store.propose_specialist_skill(
        name="wrist_relief_strategy",
        skill_kind="strategy",
        description="Unwind wrist roll before elevated insertion.",
        guidance="Call step_base lateral relief then re-align wrist pitch before retrying insertion.",
        trigger_symptoms=["kinematic_limit"],
        preconditions={"hand_state": "any", "require_near_limit": True},
        task="CoffeeSetupMug",
        scope="task_probation",
        origin_task="CoffeeSetupMug",
    )
    # 2 advances + 1 rescue is NOT enough for a passive strategy skill to go cross_task
    for i in range(2):
        store.record_specialist_skill_outcome(
            task="CoffeeSetupMug",
            source_episode=f"CoffeeSetupMug_s{i:03d}",
            skill_names=["wrist_relief_strategy"],
            stage_advanced=True,
            episode_rescued=(i == 1),
        )
    sk_mid = {s["name"]: s for s in store.list_specialist_skills("CoffeeSetupMug")}["wrist_relief_strategy"]
    assert sk_mid["scope"] == "task_probation"
    assert sk_mid["task"] == "CoffeeSetupMug"

    # 4 advances + 2 rescues with >=50% WR promotes strategy skill to cross_task
    for i in (2, 3):
        store.record_specialist_skill_outcome(
            task="CoffeeSetupMug",
            source_episode=f"CoffeeSetupMug_s{i:03d}",
            skill_names=["wrist_relief_strategy"],
            stage_advanced=True,
            episode_rescued=(i == 3),
        )
    sk_prom = {s["name"]: s for s in store.list_specialist_skills("CoffeeSetupMug")}["wrist_relief_strategy"]
    assert sk_prom["scope"] == "cross_task"
    assert sk_prom["task"] == "*"

    # 3. Live Rewind: anchor S_0 is safe (near_limit=False), failed attempt hits joint limit (near_limit=True),
    #    REWIND_CURRENT restores safe S_0 -> `require_near_limit=True` skill MUST still surface!
    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    backend._grip_open = 0.078
    backend.env.sim.data.qpos[7:9] = [0.039, -0.039]
    # Simulate near_limit=True ONLY when steps > 0 (during failed attempt), False at S_0 (steps == 0)!
    orig_desc = PandaArmControl.description

    def _patched_desc(ctrl_self: Any) -> dict[str, Any]:
        d = dict(orig_desc(ctrl_self))
        d["arm_joints"] = [{"name": "robot0_joint6", "near_limit": bool(backend.steps > 0)}]
        return d

    monkeypatch.setattr(PandaArmControl, "description", _patched_desc)
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], 1.0)
    s1 = CallHeadStageInfo(
        wake_step=10,
        wake_reasons=["smoke_wake"],
        sentinel_peak_step=10,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[{"step": 0, "progress": 0.2, "opening_m": 0.078, "k_std": 0.01, "full_snap": snap0}],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.2, "opening_mm": 78.0, "k_std": 0.01}],
    )
    svc = AutoRescueService(
        backend,
        tmp_path / "exec_near_limit",
        task="CoffeeSetupMug",
        seed=9,
        stage1_info=s1,
        inner_store=store,
        allow_sim_return_rollback=True,
        auto_probe_return=False,
        progress_fn=lambda task, imgs, lang: [0.2 for _ in imgs],
    )
    svc.dispatch("branch_observation", {})
    r_att = svc.dispatch(
        "run_feedback_program",
        {"name": "hit_wrist_limit", "source": "st = nudge([0.0, 0.0, 0.0], gripper='open', steps=8)\nresult = {'stop_reason': 'wrist_limit_reached'}\n"},
    )
    assert r_att["ok"] is True
    assert r_att["data"].get("task_success") is False
    assert "kinematic_limit" in (r_att["data"].get("symptoms") or [])
    # REWIND_CURRENT resets backend.steps -> 0 (post-rewind anchor has near_limit=False!),
    # yet pre_rewind_near_limit=True preserves matching of `wrist_relief_strategy`!
    r_rew = svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": "unwind_retry"})
    assert r_rew["ok"] is True
    assert backend.steps == 0
    surfaced = r_rew["data"].get("matched_specialist_skills") or []
    assert [s["name"] for s in surfaced] == ["wrist_relief_strategy"]


def test_architecture_b_multi_cycle_callhead12_return_prewake_rewind_and_scaleup_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Architecture B Multi-Cycle DAgger + all scale-up invariants end-to-end:
    1) Unified CallHead12 monitor during VLA handback (Boundary Lock #1 t_clean >= t_hb + Boundary Lock #2 timer reset);
    2) monitor-only `auto_probe_return` retains genuine sub-stage advance (cutting stall tail) -> Call 2 -> VLA_2 SUCCEEDED;
    3) Holding-drop invariant: rejects partial retention if student dropped held object without stage advance;
    4) Anti-spam cooldown skips redundant auto-probe when state barely moved after a failed probe;
    5) Multi-cycle `ROOT -> TEACHER_1 -> VLA_1 -> TEACHER_2 -> VLA_2` exports cleanly into `sanitizer.py` multi-call weights!
    """
    import contextlib
    import copy

    import autorescue.core.sim_io as sim_io
    from autorescue.sft.config import SFTConfig
    from autorescue.sft.sanitizer import compute_boundary_sample_weights

    monkeypatch.setattr(
        sim_io,
        "snapshot_backend_state",
        lambda b: {"steps": b.steps, "eef_pos": b._eef_pos.copy(), "grip_open": b._grip_open, "succeeded": b._succeeded},
    )

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    class _FakeCallHead12:
        """Minimal faithful CallHead12Runtime double testing stage advance, Pre-Wake Rewind, & Boundary Lock #2."""

        def __init__(self, *, trigger_at_vla_step: int = 80, advance_stage_at_vla_step: int = 32, num_stages: int = 4) -> None:
            self.num_stages = num_stages
            self.stage_index = 0
            self.op_stage_sum = 0
            self.vla_steps_since_hb = 0
            self.trigger_at = trigger_at_vla_step
            self.advance_at = advance_stage_at_vla_step
            self.prepare_calls: list[int] = []
            self.teacher_steps = 0

        def current_stage_summary(self) -> dict[str, Any]:
            return {
                "stage": self.stage_index,
                "stage_index": self.stage_index,
                "op_index": self.stage_index,
                "stage_key": f"op{self.stage_index}:MOVE",
                "op_stage": [1] * self.stage_index,
                "op_stage_sum": self.op_stage_sum,
                "num_stages": self.num_stages,
            }

        def snapshot_state(self) -> dict[str, Any]:
            return copy.deepcopy(
                {
                    "stage_index": self.stage_index,
                    "op_stage_sum": self.op_stage_sum,
                    "vla_steps_since_hb": self.vla_steps_since_hb,
                    "teacher_steps": self.teacher_steps,
                }
            )

        def restore_state(self, snap: dict[str, Any] | None) -> None:
            if not snap:
                return
            self.stage_index = int(snap["stage_index"])
            self.op_stage_sum = int(snap["op_stage_sum"])
            self.vla_steps_since_hb = int(snap["vla_steps_since_hb"])
            self.teacher_steps = int(snap["teacher_steps"])

        def advance_during_teacher(self, env: Any, t_step: int) -> dict[str, Any]:
            self.teacher_steps += 1
            return self.current_stage_summary()

        def prepare_for_vla_return(self, t_hb: int) -> dict[str, Any]:
            self.prepare_calls.append(int(t_hb))
            self.vla_steps_since_hb = 0
            return self.current_stage_summary()

        def on_step(self, t: int, env: Any) -> dict[str, Any]:
            self.vla_steps_since_hb += 1
            if self.advance_at > 0 and self.vla_steps_since_hb == self.advance_at:
                self.stage_index += 1
                self.op_stage_sum += 1
            return {"call": False, "reason": None, "t": int(t), "events": []}

        def on_decision(
            self, t: int, req: dict[str, Any], siglip: Any, queue: Any, raw_obs: Any
        ) -> dict[str, Any]:
            if self.vla_steps_since_hb >= self.trigger_at:
                return {"call": True, "reason": "head", "risk": 0.94, "threshold": 0.90, "t": int(t), "events": []}
            # Healthy pre-surge band up to `trigger_at - 16`, rising slightly before trigger
            risk = 0.25 if self.vla_steps_since_hb <= (self.trigger_at - 32) else 0.80
            return {"call": False, "reason": None, "risk": risk, "threshold": 0.90, "t": int(t), "events": []}

    class _ScriptedStudentRun:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self._n = 0
            self.trace: list[dict[str, Any]] = []

        def next_action(
            self,
            backend: Any,
            *,
            compute_k_std: bool = False,
            return_siglip_grid: bool = False,
        ) -> tuple[np.ndarray, dict[str, Any]]:
            is_dp = (self._n % 16) == 0
            self._n += 1
            act = np.zeros(12, dtype=np.float64)
            act[11] = -1.0
            if self.mode == "advance_then_stall":
                # Smooth forward EEF motion for first 48 steps, then stall tail
                if self._n <= 48:
                    act[0] = 0.20
                act[6] = 1.0  # keep holding
            elif self.mode == "drop_object":
                act[0] = 0.20
                act[6] = -1.0  # release/drop object!
                backend._grip_open = 0.079
                backend.env.sim.data.qpos[7:9] = [0.0395, -0.0395]
            elif self.mode == "succeed_fast":
                act[0] = 0.15
                if self._n >= 20:
                    backend._succeeded = True
            return act, {
                "student_mode": "openpi",
                "k_std": 0.02 if compute_k_std else None,
                "is_decision_point": is_dp,
                "pi05_request": {"obs": True} if (is_dp and return_siglip_grid) else None,
                "siglip_grid_fp16": np.zeros((3, 16, 2048), dtype=np.float16) if (is_dp and return_siglip_grid) else None,
                "remaining_native_actions": np.zeros((16, 12), dtype=np.float32) if (is_dp and return_siglip_grid) else None,
            }

    class _ScriptedStudentAdapter:
        def __init__(self, modes: list[str]) -> None:
            self._modes = list(modes)
            self._idx = 0

        @contextlib.contextmanager
        def open_rollout(self, backend: Any, **kwargs: Any):
            m = self._modes[min(self._idx, len(self._modes) - 1)]
            self._idx += 1
            yield _ScriptedStudentRun(m)

    # --- Test A: Full Multi-Cycle ROOT -> TEACHER_1 -> VLA_1 (auto_probe retained & tail-cut!) -> TEACHER_2 -> VLA_2 (SUCCEEDED) ---
    b = _FakeSimBackend()
    b._grip_open = 0.040  # holding object
    b.env.sim.data.qpos[7:9] = [0.020, -0.020]
    tr0 = new_trace(b)
    snap0 = make_full_snapshot(b, tr0, [], 1.0)
    ch12 = _FakeCallHead12(trigger_at_vla_step=80, advance_stage_at_vla_step=32, num_stages=4)
    s1 = CallHeadStageInfo(
        wake_step=16,
        wake_reasons=["callhead12:head(risk=0.92)"],
        sentinel_peak_step=16,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[
            {
                "step": 0,
                "progress": 0.80,
                "opening_m": 0.040,
                "k_std": 0.0,
                "full_snap": snap0,
                "ch12_state_snap": ch12.snapshot_state(),
                "ch12_stage": ch12.current_stage_summary(),
            }
        ],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.80, "opening_mm": 40.0, "k_std": 0.0}],
        callhead12_runtime=ch12,
    )
    svc = AutoRescueService(
        b,
        tmp_path / "arch_b_multicycle",
        task="AdjustHeat",
        seed=5,
        stage1_info=s1,
        progress_url="none",  # Pure monitor-only + CallHead12!
        allow_sim_return_rollback=True,
        auto_probe_return=True,
        auto_probe_return_max_steps=None,  # Unbounded (Fix #2)!
        auto_probe_retain_partial_progress=True,
        max_return_partial_recalls=None,  # Unbounded (zero hardcoding)!
    )
    svc.student_adapter = _ScriptedStudentAdapter(["advance_then_stall", "succeed_fast"])  # type: ignore[assignment]

    svc.dispatch("branch_observation", {})
    # Call 1: TEACHER_1 fixes bottleneck 1 -> COMMIT_END -> auto_probe runs VLA_1 -> advances stage 0->1 -> CallHead12 recalls at step 80!
    r_p1 = svc.dispatch(
        "run_feedback_program",
        {"name": "rescue_call1", "source": "st = nudge([0.04, 0.0, 0.0], gripper='close', steps=10)\nresult = st['control_step']\n"},
    )
    assert r_p1["ok"] is True
    exec1 = int(r_p1["data"]["executed_steps"])
    assert exec1 > 0
    assert ch12.teacher_steps == exec1
    r_cm1 = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "call1_fixed"})
    assert r_cm1["ok"] is True
    # Must retain clean VLA_1 segment (trimming high-risk tail after step 48!) and enter Call 2!
    assert r_cm1["data"]["return_outcome"] == "PARTIAL_PROGRESS_RETAINED_RECALL"
    assert r_cm1["data"]["auto_probe_return"]["vla_local_progress_ok"] is True
    assert r_cm1["data"]["kept_vla_steps"] == 48  # Cut off steps 48..80 (risk=0.80/0.94 tail)!
    assert svc.auto_probe_partial_recalls == 1
    assert svc.callhead12_return_recalls == 1
    assert ch12.prepare_calls == [exec1]  # Boundary Lock #2 called at exact handback step!
    assert ch12.stage_index == 1  # Restored cleanly to t_clean stage=1!

    # Call 2: TEACHER_2 fixes bottleneck 2 -> COMMIT_END -> auto_probe runs VLA_2 -> SUCCEEDED!
    r_p2 = svc.dispatch(
        "run_feedback_program",
        {"name": "rescue_call2", "source": "st = nudge([0.03, 0.0, 0.0], gripper='close', steps=10)\nresult = st['control_step']\n"},
    )
    assert r_p2["ok"] is True
    exec2 = int(r_p2["data"]["executed_steps"])
    r_cm2 = svc.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "call2_fixed"})
    assert r_cm2["ok"] is True
    assert r_cm2["data"]["task_success"] is True
    assert svc.status == "succeeded"

    summary = svc.save_artifacts()
    assert summary["segment_kinds"] == ["ROOT", "TEACHER", "VLA", "TEACHER", "VLA"]
    assert summary["multi_cycle_count"] == 2
    assert summary["teacher_trunk_steps"] == exec1 + exec2
    assert summary["vla_handback_steps"] == 48 + 20 + 8

    # Verify sanitizer handles multi-cycle call_steps & handback_steps cleanly
    orig_steps = np.arange(summary["total_exported_steps"], dtype=np.int64)
    w_s = compute_boundary_sample_weights(
        orig_steps,
        is_cotrain=False,
        cfg=SFTConfig(data_mode="clean_trunk"),
        s0_step=0,
        call_steps=(0, exec1 + 48),
        handback_steps=(exec1, exec1 + 48 + exec2),
    )
    assert w_s.shape == orig_steps.shape
    assert float(w_s[exec1 + 48]) >= 2.0 and float(w_s[exec1 + 48 + exec2]) >= 2.0

    # --- Test B: Holding-drop rejection + Anti-spam cooldown ---
    b2 = _FakeSimBackend()
    b2._grip_open = 0.040  # holding object!
    b2.env.sim.data.qpos[7:9] = [0.020, -0.020]
    tr2 = new_trace(b2)
    snap2 = make_full_snapshot(b2, tr2, [], 1.0)
    ch12_drop = _FakeCallHead12(trigger_at_vla_step=64, advance_stage_at_vla_step=-1, num_stages=4)  # NO stage advance!
    s2 = CallHeadStageInfo(
        wake_step=16,
        wake_reasons=["callhead12:head(risk=0.92)"],
        sentinel_peak_step=16,
        default_frame_index=0,
        default_s0_step=0,
        film_frames=[
            {
                "step": 0,
                "progress": 0.80,
                "opening_m": 0.040,
                "k_std": 0.0,
                "full_snap": snap2,
                "ch12_state_snap": ch12_drop.snapshot_state(),
                "ch12_stage": ch12_drop.current_stage_summary(),
            }
        ],
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[{"frame_index": 0, "step": 0, "vlm_progress": 0.80, "opening_mm": 40.0, "k_std": 0.0}],
        callhead12_runtime=ch12_drop,
    )
    svc2 = AutoRescueService(
        b2,
        tmp_path / "arch_b_drop_guard",
        task="AdjustHeat",
        seed=6,
        stage1_info=s2,
        progress_url="none",
        allow_sim_return_rollback=True,
        auto_probe_return=True,
        auto_probe_retain_partial_progress=True,
    )
    svc2.student_adapter = _ScriptedStudentAdapter(["drop_object"])  # type: ignore[assignment]
    svc2.dispatch("branch_observation", {})
    r_hold = svc2.dispatch(
        "run_feedback_program",
        {"name": "hold_move", "source": "st = nudge([0.04, 0.0, 0.0], gripper='close', steps=8)\nresult = st['control_step']\n"},
    )
    exec_hold = int(r_hold["data"]["executed_steps"])
    r_drop = svc2.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "still_holding"})
    assert r_drop["ok"] is True
    # Dropped object without advancing stage -> MUST reject & rollback to S_1!
    assert r_drop["data"]["auto_probe_return"]["return_outcome"] == "STALLED_REWOUND_TO_ANCHOR"
    assert svc2.return_partial_recalls == 0
    assert b2.steps == exec_hold

    # Tiny 1cm micro-nudge forced commit after failed probe -> Fix #5 cooldown (<3cm) MUST skip redundant probe!
    svc2.dispatch(
        "run_feedback_program",
        {"name": "micro_nudge", "source": "st = nudge([0.01, 0.0, 0.0], gripper='close', steps=5)\nresult = st['control_step']\n"},
    )
    r_cool = svc2.dispatch("decide_rewind", {"op": "COMMIT_END", "target_ref": "end", "tag": "micro", "force": True})
    assert r_cool["ok"] is True
    assert r_cool["data"]["auto_probe_return"]["probed"] is False
    assert r_cool["data"]["auto_probe_return"]["skipped_reason"] == "cooldown_tier1_escalated"


def test_architecture_b_v21_dead_stall_tail_trim_and_same_stage_drift_guard() -> None:
    """Verify V2.1 first-principles guards:
    1. `vla_dead_stall` strips full 4 chunks (64 frozen steps), rejecting pure 64-step frozen segments.
    2. `R-release-v2` without `ch12_stage` advance rejects pure-physical drift retention.
    3. Same-stage pure-physical anti-drift lock allows 1 clean transit per stage, blocks a 2nd
       pure-physical retain at the same stage, and unlocks immediately upon stage advance.
    """
    from autorescue.harness import AutoRescueService
    from autorescue.nodes.call_head import select_callhead12_return_cut_index

    def _mk_rec(off: int, *, stage: int = 1, op_sum: int = 1, x: float = 0.0, risk: float = 0.2, open_m: float = 0.08):
        return {
            "step": 100 + off,
            "vla_offset": off,
            "progress": 0.0,
            "opening_m": open_m,
            "eef_pos": np.array([x, 0.0, 0.2], dtype=np.float64),
            "base_pos": np.array([0.0, 0.0, 0.0], dtype=np.float64),
            "base_moving": False,
            "callhead_risk": risk,
            "ch12_stage": {"stage_index": stage, "op_stage_sum": op_sum},
        }

    # 1. Pure 64-step frozen segment (0,16,32,48,64) on `vla_dead_stall` -> MUST cut to idx=0 (kept=0!)
    frozen_64 = [_mk_rec(i * 16) for i in range(5)]
    assert select_callhead12_return_cut_index(frozen_64, abort_reason="sentinel_reclaim:vla_dead_stall") == 0

    # 2. 128-step segment with 64 moving steps + 64 dead-stall tail -> MUST cut all 64 tail steps (idx=4 -> 64 steps)
    move_then_stall = [_mk_rec(i * 16, x=0.06 * min(i, 4)) for i in range(9)]
    cut_stall = select_callhead12_return_cut_index(move_then_stall, abort_reason="sentinel_reclaim:vla_dead_stall")
    assert cut_stall == 4 and move_then_stall[cut_stall]["vla_offset"] == 64

    # 3. `R-release-v2` without stage advance -> pure-physical drift MUST be rejected
    svc = object.__new__(AutoRescueService)
    svc._vla_pure_phys_retain_stages = {}

    class _FakeNode:
        def __init__(self, aid: str) -> None:
            self.anchor_id = aid

    class _FakeTree:
        def __init__(self) -> None:
            self.nodes = [_FakeNode("S_0")]

        def active_ancestor_chain(self):
            return list(self.nodes)

    svc.tree = _FakeTree()  # type: ignore[assignment]
    recs_drift = [_mk_rec(i * 16, stage=1, op_sum=1, x=0.06 * i) for i in range(7)]  # 96 steps, eef=0.36m
    ev_drop = svc._evaluate_vla_return_partial_progress(
        chunk_records=recs_drift,
        p_start=0.0,
        abort_reason="callhead12_recall:R-release-v2",
        progress_signals_enabled=False,
        use_ch12_monitor=True,
        ch12_triggered_by_rule=True,
        ch12_num_stages=6,
    )
    assert ev_drop["should_retain"] is False
    assert ev_drop["reason"] == "drop_release_without_stage_advance"

    # 4. Same-stage pure-physical anti-drift lock: 1st clean transit in (1,1) passes, 2nd in (1,1) blocked!
    ev_phys1 = svc._evaluate_vla_return_partial_progress(
        chunk_records=move_then_stall,
        p_start=0.0,
        abort_reason="sentinel_reclaim:vla_dead_stall",
        progress_signals_enabled=False,
        use_ch12_monitor=True,
        ch12_num_stages=6,
    )
    assert ev_phys1["should_retain"] is True
    assert ev_phys1["is_pure_physical_only"] is True
    assert ev_phys1["kept_steps"] == 64

    # Record anchors S_2 & S_3 as pure-physical retains at stage (1,1); 3rd pure-physical at (1,1) MUST block!
    svc.tree.nodes.append(_FakeNode("S_2"))
    svc._vla_pure_phys_retain_stages["S_2"] = ev_phys1["clean_stage_rank"]
    ev_phys_ok2 = svc._evaluate_vla_return_partial_progress(
        chunk_records=move_then_stall,
        p_start=0.0,
        abort_reason="sentinel_reclaim:vla_dead_stall",
        progress_signals_enabled=False,
        use_ch12_monitor=True,
        ch12_num_stages=6,
    )
    assert ev_phys_ok2["should_retain"] is True

    svc.tree.nodes.append(_FakeNode("S_3"))
    svc._vla_pure_phys_retain_stages["S_3"] = ev_phys1["clean_stage_rank"]
    ev_phys3 = svc._evaluate_vla_return_partial_progress(
        chunk_records=move_then_stall,
        p_start=0.0,
        abort_reason="sentinel_reclaim:vla_dead_stall",
        progress_signals_enabled=False,
        use_ch12_monitor=True,
        ch12_num_stages=6,
    )
    assert ev_phys3["should_retain"] is False
    assert "same_stage_drift_blocked" in ev_phys3["reason"]

    # Verify `_sync_rules_clock` keeps FastDropRules & FastDropV2Rules contiguous across non-monotonic rewinds!
    from types import SimpleNamespace

    from autorescue.nodes.call_head import CallHead12Runtime

    rt = object.__new__(CallHead12Runtime)
    fd_st = {"held_run": 9, "released": 3, "emitted": True, "onset": 50}
    fd2_st = {"held_run": 7, "released": 2, "emitted": True, "onset": 51}
    rt.rules = SimpleNamespace(
        last_t=200,
        fastdrop=SimpleNamespace(last_t=200, states={0: fd_st}),
        fastdrop_v2=SimpleNamespace(last_t=200, states={0: fd2_st}),
    )
    rt._sync_rules_clock(120, clear_release_state=True)
    assert rt.rules.last_t == 119
    assert rt.rules.fastdrop.last_t == 119
    assert rt.rules.fastdrop_v2.last_t == 119
    assert fd_st["held_run"] == 0 and fd_st["released"] == 0 and fd_st["emitted"] is False
    assert fd2_st["held_run"] == 0 and fd2_st["released"] == 0 and fd2_st["emitted"] is False

    # Advancing to stage (2,2) immediately unlocks transit for the new stage!
    move_stage2 = [_mk_rec(i * 16, stage=2, op_sum=2, x=0.06 * min(i, 4)) for i in range(9)]
    ev_stage2 = svc._evaluate_vla_return_partial_progress(
        chunk_records=move_stage2,
        p_start=0.0,
        abort_reason="sentinel_reclaim:vla_dead_stall",
        progress_signals_enabled=False,
        use_ch12_monitor=True,
        ch12_num_stages=6,
    )
    assert ev_stage2["should_retain"] is True
    assert ev_stage2["clean_stage_rank"] == (2, 2)


def test_selective_supervision_hook_ast_and_balance() -> None:
    """Verify selective_supervision hook passes AST security validation & balances Call_1 vs Call_2."""
    from autorescue.sft.plugin_hooks import (
        dry_run_sft_hook,
        load_hook_callable,
        validate_hook_source,
    )

    hook_path = Path(__file__).resolve().parents[1] / "examples" / "hooks" / "selective_supervision.py"
    src = hook_path.read_text(encoding="utf-8")
    val = validate_hook_source(src, hook_kind="sample_weight")
    assert val["entrypoint"] == "sample_weight_fn"
    dr = dry_run_sft_hook(hook_path, hook_kind="sample_weight")
    assert dr["ok"] is True

    fn, _ = load_hook_callable(hook_path, hook_kind="sample_weight")
    # Build multi-cycle episode: ROOT(50) + TEACHER_1(200) + VLA_1(400) + TEACHER_2(40) + VLA_2(100) = 790 steps
    segs = np.array(
        (["ROOT"] * 50) + (["TEACHER"] * 200) + (["VLA"] * 400) + (["TEACHER"] * 40) + (["VLA"] * 100),
        dtype="<U8",
    )
    orig = np.arange(len(segs), dtype=np.int64)
    base_w = np.ones_like(orig, dtype=np.float32)
    w = fn(
        orig,
        base_w,
        {
            "is_cotrain": False,
            "s0_step": 50,
            "call_steps": (50, 650),
            "handback_steps": (250, 690),
            "step_segments": segs,
        },
    )
    assert w.shape == orig.shape
    assert np.all(np.isfinite(w)) and float(np.max(w)) <= 1.0 and float(np.min(w)) >= 0.0
    assert float(np.sum(w)) == pytest.approx(1.0, rel=1e-4)
    # Failing prefix [0..50) must be zeroed
    assert float(np.sum(w[:50])) == 0.0
    # Short precision Call_2 (40 steps) gets equal total mass to long Call_1 (200 steps)
    mass_c1 = float(np.sum(w[50:250]))
    mass_c2 = float(np.sum(w[650:690]))
    assert mass_c2 == pytest.approx(mass_c1, rel=1e-3)
    # Co-train must stay uniform 1.0
    w_co = fn(orig, base_w, {"is_cotrain": True, "step_segments": segs})
    assert np.allclose(w_co, 1.0)


def test_v23_multithread_token_observer_and_adaptive_probe_cooldown(tmp_path: Path) -> None:
    """Verify V2.3 multi-thread cumulative token accounting & 3-tier zero-hardcoding adaptive handback cooldown."""
    from autorescue.nodes.base import EffectiveTokenObserver

    # 1) EffectiveTokenObserver exact additive accounting across episodic thread handoffs
    obs = EffectiveTokenObserver(tmp_path / "obs", max_effective_tokens=1_000_000)
    obs.observe_usage(
        {
            "total": {"totalTokens": 120_000, "inputTokens": 115_000, "cachedInputTokens": 80_000, "outputTokens": 5_000},
            "last": {"inputTokens": 55_000},
        }
    )
    assert obs.last_context_tokens == 55_000
    assert obs.effective_tokens == 35_000 + 8_000 + 15_000  # 58,000

    obs.begin_new_thread()
    assert obs.last_context_tokens == 0
    obs.observe_usage(
        {
            "total": {"totalTokens": 22_000, "inputTokens": 20_000, "cachedInputTokens": 10_000, "outputTokens": 2_000},
            "last": {"inputTokens": 12_000},
        }
    )
    assert obs.total_tokens == 142_000
    assert obs.uncached_input_tokens == 45_000
    assert obs.cached_input_tokens == 90_000
    assert obs.output_tokens == 7_000
    assert obs.effective_tokens == 45_000 + 9_000 + 21_000  # 75,000 (exact sum: 58k + 17k!)
    assert obs.last_context_tokens == 12_000

    # 2) RoundManifest carries V2.3 defaults cleanly & AutoRescueSession proxies begin_new_thread/total_tokens
    from autorescue.harness import AutoRescueSession

    assert hasattr(AutoRescueSession, "begin_new_thread")
    assert hasattr(AutoRescueSession, "total_tokens")
    m = RoundManifest(round_id="r_v23", experiment="e_v23", task="AdjustHeat")
    assert m.compact_at is None
    assert m.recall_handoff_tokens is None
    assert m.recall_handoff_ctx_fraction == 0.55

    # 3) Zero-hardcoding 3-tier Adaptive Handback Cooldown on AutoRescueService._maybe_run_auto_probe_return
    svc = AutoRescueService.__new__(AutoRescueService)
    svc.auto_probe_return_enabled = True
    svc.allow_sim_return_rollback = True
    svc.auto_probe_return_max_steps = None
    svc.probe_cooldown_skips = 0
    svc._last_failed_probe_state = None
    svc.callhead12_runtime = None
    svc.session = SimpleNamespace(max_steps=1000, total_steps=100, trace={}, step_actions_log=[], _last_grip_cmd=1.0)
    svc.tree = SimpleNamespace(active_anchor_id="S_1")
    svc._get_student_config = lambda: SimpleNamespace(is_available=lambda: True)

    state = {"eef": np.array([0.0, 0.0, 0.8]), "base": np.array([0.0, 0.0, 0.0]), "open": 0.08}

    class _FakeBackend:
        def observe(self) -> dict[str, Any]:
            return {
                "robot0_eef_pos": state["eef"].copy(),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array([state["open"] / 2.0, -state["open"] / 2.0]),
                "robot0_base_pos": state["base"].copy(),
            }

    svc.backend = _FakeBackend()
    probe_calls = {"n": 0}

    def _fake_return(**_kw: Any) -> tuple[dict[str, Any], list[dict[str, str]]]:
        probe_calls["n"] += 1
        return (
            {
                "return_outcome": "STALLED_REWOUND_TO_ANCHOR",
                "task_success": False,
                "kept_vla_steps": 0,
                "attempted_vla_steps_discarded": 16,
            },
            [],
        )

    svc._handle_execute_vla_return = _fake_return

    # Patch snapshot helpers on harness module? No — mock make_full_snapshot only via monkeypatch? Use simple state:
    import autorescue.harness as harness_mod

    orig_snap = harness_mod.make_full_snapshot
    orig_prop = harness_mod.extract_proprio_summary
    harness_mod.make_full_snapshot = lambda *a, **k: {"trace": {"observations": [0]}}
    harness_mod.extract_proprio_summary = lambda _b: {
        "eef_pos": state["eef"].copy(),
        "opening_m": state["open"],
    }
    try:
        # Tier 0: first probe runs immediately -> fails -> enters Tier 1 (consec_fails=1)
        meta1, _ = svc._maybe_run_auto_probe_return(commit_op="COMMIT_END", commit_tag="c1")
        assert meta1["probed"] is True and probe_calls["n"] == 1
        assert svc._last_failed_probe_state["consec_fails"] == 1

        # Tier 1: tiny 4cm nudge & +20 steps -> SKIPPED by cooldown_tier1_escalated!
        state["eef"] = np.array([0.04, 0.0, 0.8])
        svc.session.total_steps = 120
        meta2, _ = svc._maybe_run_auto_probe_return(commit_op="COMMIT_END", commit_tag="c2")
        assert meta2["probed"] is False and meta2["skipped_reason"] == "cooldown_tier1_escalated"
        assert probe_calls["n"] == 1 and svc.probe_cooldown_skips == 1

        # Tier 1 -> substantial 10cm move -> probe runs -> fails #2 -> enters Tier 2 (consec_fails=2)
        state["eef"] = np.array([0.10, 0.0, 0.8])
        svc.session.total_steps = 150
        meta3, _ = svc._maybe_run_auto_probe_return(commit_op="COMMIT_END", commit_tag="c3")
        assert meta3["probed"] is True and probe_calls["n"] == 2
        assert svc._last_failed_probe_state["consec_fails"] == 2

        # Tier 2: another 10cm move (<18cm) without gripper flip -> PAUSED by cooldown_tier2_bottleneck_paused!
        state["eef"] = np.array([0.20, 0.0, 0.8])
        svc.session.total_steps = 210
        meta4, _ = svc._maybe_run_auto_probe_return(commit_op="COMMIT_END", commit_tag="c4")
        assert meta4["probed"] is False and meta4["skipped_reason"] == "cooldown_tier2_bottleneck_paused"
        assert probe_calls["n"] == 2 and svc.probe_cooldown_skips == 2

        # Breakthrough: gripper closes to hold object (empty -> holding) -> IMMEDIATELY resets cooldown & probes!
        state["open"] = 0.032
        meta5, _ = svc._maybe_run_auto_probe_return(commit_op="COMMIT_END", commit_tag="c5_grasped")
        assert meta5["probed"] is True and probe_calls["n"] == 3
        assert svc._last_failed_probe_state["consec_fails"] == 1  # reset to 0 before probe, then 1 after fail
    finally:
        harness_mod.make_full_snapshot = orig_snap
        harness_mod.extract_proprio_summary = orig_prop


def test_v234_horizon_scaled_token_budget_and_run_dir_lock(tmp_path: Path) -> None:
    """Verify proportional horizon-scaled effective token budgets & non-blocking run_dir exclusive flock."""
    import importlib.util

    from autorescue.core.sim_io import (
        resolve_horizon_scaled_token_budget,
        resolve_horizon_scaled_wall_seconds,
    )

    # 1) Proportional horizon scaling (floor = 1.5M / 3200s for horizon <= 1800, linear above)
    assert resolve_horizon_scaled_token_budget("TurnOnMicrowave") == 1_500_000
    assert resolve_horizon_scaled_token_budget("HeatMug") == 1_500_000
    assert resolve_horizon_scaled_token_budget("SnackSorting") == 1_625_000
    assert resolve_horizon_scaled_token_budget("AdjustHeat") == 1_875_000
    assert resolve_horizon_scaled_token_budget("RestockBowls") == 3_000_000
    assert resolve_horizon_scaled_token_budget("CustomLongTask", horizon=4500) == 3_750_000
    assert resolve_horizon_scaled_wall_seconds("HeatMug") == 3200
    assert resolve_horizon_scaled_wall_seconds("SnackSorting") == 3467
    assert resolve_horizon_scaled_wall_seconds("AdjustHeat") == 4000
    assert resolve_horizon_scaled_wall_seconds("RestockBowls") == 6400

    # 2) Non-blocking exclusive run_dir lock rejects concurrent round writers cleanly
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autorescue_round.py"
    spec = importlib.util.spec_from_file_location("_test_round_runner", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    run_dir = tmp_path / "round_lock_test"
    with mod._run_dir_exclusive_lock(run_dir):
        assert (run_dir / ".round.lock").is_file()
        with pytest.raises(RuntimeError, match="already holds lock"):
            with mod._run_dir_exclusive_lock(run_dir):
                pass
    # After clean release, re-acquisition succeeds immediately
    with mod._run_dir_exclusive_lock(run_dir):
        assert (run_dir / ".round.lock").is_file()


def test_callhead12_v18_grid_t95_bundle_routing_and_handback_cadence_alignment() -> None:
    """Verify `v18-grid-t95` routes to `callhead/`, enables RestockBowls head, and aligns post-handback cadence."""
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script = r"""
import numpy as np
from pathlib import Path
from autorescue.nodes.call_head import (
    CALLHEAD12_GRID_OPERATING_POINT,
    DEFAULT_CALLHEAD12_OPERATING_POINT,
    CallHead12Runtime,
    ensure_callhead12_on_path,
)
from autorescue.outer.round_manifest import RoundManifest

assert DEFAULT_CALLHEAD12_OPERATING_POINT == "v18-grid-t95"
assert RoundManifest(round_id="r_def", experiment="exp_def", task="RestockBowls").callhead12_operating_point == "v18-grid-t95"
ch_root = ensure_callhead12_on_path()
assert ch_root.name == "callhead", ch_root

from stagegt12 import primitives12

orig_init = primitives12.Tracker12.init
orig_measure = primitives12.Tracker12.measure
orig_step = primitives12.Tracker12.step

def _fake_init(self, env):
    self.route = [
        {"op_index": 0, "op_key": "0", "primitive": "SWING", "stage_key": "0:SWING", "stage_index": 0},
    ]

def _fake_measure(self, env):
    return {"env_success": False}

def _fake_step(self, x):
    return {
        "stage": 0,
        "op_index": 0,
        "op_key": "0",
        "primitive": "SWING",
        "stage_key": "0:SWING",
        "stage_index": 0,
        "op_stage": [0],
        "done": False,
    }

primitives12.Tracker12.init = _fake_init
primitives12.Tracker12.measure = _fake_measure
primitives12.Tracker12.step = _fake_step

class _FakeGridHead:
    def __init__(self):
        self.config = {"tasks": ["restock", "tos"]}
        self.calls = []
        self.next_risk = 0.25

    def score(self, obs, out, measure, t, H, stage_entered_at, deadline_step):
        assert obs["siglip_features"].shape == (3, 16, 2048)
        self.calls.append((int(t), int(stage_entered_at), int(deadline_step)))
        return {"risk": float(self.next_risk), "risk_std": 0.02}

class _DummyEnv:
    horizon = 3600

head = _FakeGridHead()
rt = CallHead12Runtime(
    "RestockBowls",
    _DummyEnv(),
    operating_point=CALLHEAD12_GRID_OPERATING_POINT,
    head_override=head,
)
assert rt.head_enabled is True
assert rt.tracker.held_rule == "v6"
assert rt.tracker.trace_version == "stagegt12-trace-v1.5-restock"
assert rt.policy.head_every_steps == 16
assert rt.policy.n == 1
assert rt.policy.theta["SWING"] == 0.95

grid = np.zeros((3, 16, 2048), dtype=np.float16)
q = np.zeros((16, 12), dtype=np.float32)

# Missing siglip_grid_fp16 must fail fast under v18-grid-t95
rt.on_step(0, _DummyEnv())
try:
    rt.on_decision(0, {"observation/state": np.zeros(16)}, None, q, {})
    raise AssertionError("Expected ValueError for missing siglip_grid_fp16")
except ValueError as exc:
    assert "siglip_grid_fp16" in str(exc)

# Cycle 0: scores at t=0, skips t=5, scores at t=16
d0 = rt.on_decision(0, {"observation/state": np.zeros(16)}, grid, q, {})
assert d0["call"] is False and d0["risk"] == 0.25
for st in range(1, 17):
    rt.on_step(st, _DummyEnv())
    if st in (5, 16):
        rt.on_decision(st, {"observation/state": np.zeros(16)}, grid, q, {})
assert [c[0] for c in head.calls] == [0, 16], head.calls

snap_c0 = rt.snapshot_state()
assert snap_c0["head_cadence_anchor_t"] == 0

# Handback at non-16-aligned step t_hb=213: scores at 213 and 229 (real t), skips off-cadence 224!
rt.prepare_for_vla_return(213)
assert rt._head_cadence_anchor_t == 213
for st in range(213, 230):
    rt.on_step(st, _DummyEnv())
    if st == 213:
        d213 = rt.on_decision(st, {"observation/state": np.zeros(16)}, grid, q, {})
        assert d213["risk"] == 0.25 and d213["call"] is False
        assert rt.policy.head_every_steps == 16
    elif st == 224:
        d224 = rt.on_decision(st, {"observation/state": np.zeros(16)}, grid, q, {})
        assert "risk" not in d224 and d224["call"] is False
        assert rt.policy.head_every_steps == 16
    elif st == 229:
        head.next_risk = 0.96
        d229 = rt.on_decision(st, {"observation/state": np.zeros(16)}, grid, q, {})
        assert d229["call"] is True and d229["reason"] == "head" and d229["risk"] == 0.96
        assert rt.policy.head_every_steps == 16

assert [c[0] for c in head.calls] == [0, 16, 213, 229], head.calls
assert head.calls[2][1] == 213  # stage_entered_at refreshed to t_hb=213

# Rewind back to Cycle 0 restores anchor_t == 0
rt.restore_state(snap_c0)
assert rt._head_cadence_anchor_t == 0
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
