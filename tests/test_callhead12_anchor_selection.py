"""Unit tests for `callhead12` healthy pre-surge anchor selection and smooth auto root backstep."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autorescue.core.sim_io import make_full_snapshot, new_trace  # noqa: E402
from autorescue.harness import AutoRescueService  # noqa: E402
from autorescue.nodes.call_head import (  # noqa: E402
    CallHeadStageInfo,
    choose_callhead12_default_frame_index,
    find_progressive_history_backstep,
    resolve_callhead12_safe_risk_cutoff,
    select_5_key_frames,
    select_5_key_frames_near_anchor,
    select_callhead12_pre_surge_step,
)
from autorescue.nodes.rescue_node import InnerLoopStore  # noqa: E402


def _make_record(step: int, risk: float, *, base_moving: bool = False) -> dict[str, Any]:
    return {
        "step": step,
        "callhead_risk": risk,
        "progress": round(1.0 - risk, 4),
        "opening_m": 0.075,
        "k_std": 0.0,
        "base_moving": base_moving,
    }


def test_callhead12_default_anchor_picks_latest_healthy_pre_surge_frame_not_t0() -> None:
    """Monotonic risk climb must select the latest pre-surge healthy frame (F_2), NOT F_0(step=0)."""
    frames = [
        _make_record(0, 0.25),
        _make_record(160, 0.32),
        _make_record(320, 0.58),
        _make_record(448, 0.84),
        _make_record(480, 0.92),
    ]
    assert resolve_callhead12_safe_risk_cutoff(0.90) == 0.75
    idx = choose_callhead12_default_frame_index(frames, wake_threshold=0.90)
    assert idx == 2
    assert frames[idx]["step"] == 320


def test_callhead12_default_anchor_picks_f3_on_sudden_wake_spike() -> None:
    """When risk stays low until the final wake frame, default S_0 should land right before wake (F_3)."""
    frames = [
        _make_record(0, 0.25),
        _make_record(160, 0.26),
        _make_record(320, 0.30),
        _make_record(448, 0.42),
        _make_record(480, 0.93),
    ]
    idx = choose_callhead12_default_frame_index(frames, wake_threshold=0.90)
    assert idx == 3
    assert frames[idx]["step"] == 448


def test_callhead12_default_anchor_falls_back_to_lowest_risk_nonzero_when_all_high() -> None:
    """Even if all non-zero frames exceed safe_cutoff, pick the lowest-risk non-zero frame before falling back to t=0."""
    frames = [
        _make_record(0, 0.25),
        _make_record(160, 0.81),
        _make_record(320, 0.87),
        _make_record(448, 0.91),
        _make_record(480, 0.95),
    ]
    idx = choose_callhead12_default_frame_index(frames, wake_threshold=0.90)
    assert idx == 1
    assert frames[idx]["step"] == 160


def test_callhead12_pre_surge_step_and_select_5_key_frames_preserve_cliff_frame() -> None:
    """`select_callhead12_pre_surge_step` + `select_5_key_frames` must surface the exact pre-surge cliff frame."""
    recs = [
        _make_record(0, 0.25),
        _make_record(64, 0.28),
        _make_record(128, 0.31),
        _make_record(192, 0.40),
        _make_record(256, 0.68),  # latest healthy frame before surge!
        _make_record(320, 0.82),
        _make_record(384, 0.88),
        _make_record(448, 0.91),
        _make_record(480, 0.94),
    ]
    pre_step = select_callhead12_pre_surge_step(recs, len(recs) - 1, wake_threshold=0.90)
    assert pre_step == 256
    frames = select_5_key_frames(recs, len(recs) - 1, preferred_anchor_step=pre_step)
    steps = [f["step"] for f in frames]
    assert 0 in steps
    assert 256 in steps
    assert 480 in steps
    idx = choose_callhead12_default_frame_index(frames, wake_threshold=0.90)
    assert frames[idx]["step"] == 256


def test_callhead12_default_anchor_single_frame_or_all_zero_returns_zero() -> None:
    assert choose_callhead12_default_frame_index([_make_record(0, 0.25)], wake_threshold=0.90) == 0
    assert choose_callhead12_default_frame_index([], wake_threshold=0.90) == 0


def test_smooth_auto_root_backstep_steps_through_intermediate_healthy_frames(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """On a real 5-frame CallHead strip [0, 160, 320, 448, 480], backstep must go F_3 -> F_2 -> F_1 -> F_0."""
    from autorescue.core import sim_io
    from tests.test_autorescue_v3 import _FakeSimBackend

    def _snap_fake(b: _FakeSimBackend) -> dict[str, Any]:
        return {
            "steps": int(b.steps),
            "eef_pos": b._eef_pos.copy(),
            "grip_open": float(b._grip_open),
            "succeeded": bool(b._succeeded),
        }

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "snapshot_backend_state", _snap_fake)
    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    frames = [
        {"step": st, "progress": round(1.0 - r, 4), "callhead_risk": r, "opening_m": 0.075, "k_std": 0.0, "full_snap": snap0}
        for st, r in [(0, 0.25), (160, 0.35), (320, 0.55), (448, 0.65), (480, 0.92)]
    ]
    s1_info = CallHeadStageInfo(
        wake_step=480,
        wake_reasons=["callhead12:head(risk=0.92)"],
        sentinel_peak_step=448,
        default_frame_index=3,
        default_s0_step=448,
        film_frames=frames,
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[
            {"frame_index": i, "step": f["step"], "vlm_progress": f["progress"], "callhead_risk": f["callhead_risk"], "opening_mm": 75.0, "k_std": 0.0}
            for i, f in enumerate(frames)
        ],
    )
    store = InnerLoopStore(tmp_path / "inner_store")
    svc = AutoRescueService(
        backend,
        tmp_path / "ep_exec",
        task="PickPlaceDrawerToCounter",
        seed=1,
        stage1_info=s1_info,
        inner_store=store,
        max_root_retries=1,
        max_child_retries=1,
        enable_auto_root_backstep=True,
        progress_fn=lambda task, imgs, lang: [0.5 for _ in imgs],
    )
    svc.dispatch("branch_observation", {})
    assert svc.selected_f_idx == 3 and svc.s0_step == 448

    expected = [(2, 320), (1, 160), (0, 0)]
    for step_idx, (exp_f, exp_step) in enumerate(expected):
        r_p = svc.dispatch("run_feedback_program", {"name": f"try_{step_idx}", "source": "result = gripper_state()\n"})
        assert r_p["ok"] is True
        r_w = svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": f"r_{step_idx}"})
        assert r_w["ok"] is True
        assert svc.status == "active"
        assert svc.selected_f_idx == exp_f
        assert svc.s0_step == exp_step
    assert svc.root_backstep_count == 3


def test_select_5_key_frames_near_anchor_densifies_long_horizon_pre_failure_window() -> None:
    """On a 1712-step rollout with pre_surge=1600, 5 frames must cluster near failure (~1280..1712)."""
    recs = [_make_record(st, 0.25 if st <= 1600 else 0.92) for st in range(0, 1713, 16)]
    frames = select_5_key_frames_near_anchor(recs, len(recs) - 1, anchor_step=1600)
    steps = [f["step"] for f in frames]
    assert steps == [1280, 1440, 1536, 1600, 1712]
    idx = choose_callhead12_default_frame_index(frames, wake_threshold=0.90)
    assert frames[idx]["step"] == 1600


def test_find_progressive_history_backstep_schedule_and_skips_base_moving() -> None:
    """Bounded 2-hop auto backstep does 1 medium local rewind (-96, skipping `base_moving`) then jumps cleanly to t=0."""
    hist = [_make_record(st, 0.30, base_moving=(st == 1504)) for st in range(0, 1713, 16)]
    # Hop 0 (backstep_count=0): target=1600-96=1504 (base_moving=True) -> skips to 1488 or 1520
    b0 = find_progressive_history_backstep(hist, 1600, 0)
    assert b0 is not None and b0["step"] in (1488, 1520) and not b0["base_moving"]
    # Hop 1 (backstep_count=1 >= max_local_backsteps=1): decisive fallback straight to t=0 (caps rbc <= 2!)
    b1 = find_progressive_history_backstep(hist, int(b0["step"]), 1)
    assert b1 is not None and b1["step"] == 0
    # Explicit Teacher rewind still allows arbitrary fine-grained local step-back even after backsteps
    b_exp = find_progressive_history_backstep(hist, 1520, 2, explicit_rewind_steps=64)
    assert b_exp is not None and b_exp["step"] == 1456
    # Near t=0 falls back cleanly to step=0 on Hop 0
    b_end = find_progressive_history_backstep(hist, 48, 0)
    assert b_end is not None and b_end["step"] == 0


def test_service_fast_2_retry_backstep_and_local_history_rewind(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify fast 2-retry auto backstep walks smoothly through 16-step history past F_0 and supports active rewind_steps."""
    from autorescue.core import sim_io
    from tests.test_autorescue_v3 import _FakeSimBackend

    def _snap_fake(b: _FakeSimBackend) -> dict[str, Any]:
        return {
            "steps": int(b.steps),
            "eef_pos": b._eef_pos.copy(),
            "grip_open": float(b._grip_open),
            "succeeded": bool(b._succeeded),
        }

    def _restore_fake(b: _FakeSimBackend, snap: dict[str, Any]) -> None:
        b.steps = int(snap["steps"])
        b.env.timestep = b.steps
        b._eef_pos = snap["eef_pos"].copy()
        b._grip_open = float(snap["grip_open"])
        b._succeeded = bool(snap["succeeded"])
        b.env.sim.data.site_xpos[0] = b._eef_pos.copy()
        b.env.sim.data.qpos[7:9] = [b._grip_open / 2.0, -b._grip_open / 2.0]

    monkeypatch.setattr(sim_io, "snapshot_backend_state", _snap_fake)
    monkeypatch.setattr(sim_io, "restore_backend_state", _restore_fake)

    backend = _FakeSimBackend()
    tr0 = new_trace(backend)
    snap0 = make_full_snapshot(backend, tr0, [], -1.0)
    hist = [
        {
            "step": st,
            "progress": round(1.0 - (0.30 if st <= 1600 else 0.92), 4),
            "callhead_risk": 0.30 if st <= 1600 else 0.92,
            "opening_m": 0.075,
            "k_std": 0.0,
            "base_moving": False,
            "full_snap": snap0,
        }
        for st in range(0, 1713, 16)
    ]
    film_frames = select_5_key_frames_near_anchor(hist, len(hist) - 1, anchor_step=1600)
    assert [f["step"] for f in film_frames] == [1280, 1440, 1536, 1600, 1712]
    s1_info = CallHeadStageInfo(
        wake_step=1712,
        wake_reasons=["callhead12:head(risk=0.92)"],
        sentinel_peak_step=1600,
        default_frame_index=3,
        default_s0_step=1600,
        film_frames=film_frames,
        filmstrip_rgb=np.zeros((160, 480, 3), dtype=np.uint8),
        film_summary=[
            {"frame_index": i, "step": f["step"], "vlm_progress": f["progress"], "callhead_risk": f["callhead_risk"], "opening_mm": 75.0, "k_std": 0.0}
            for i, f in enumerate(film_frames)
        ],
        history_records=hist,
    )
    store = InnerLoopStore(tmp_path / "inner_store")
    svc = AutoRescueService(
        backend,
        tmp_path / "ep_exec",
        task="AdjustHeat",
        seed=12,
        stage1_info=s1_info,
        inner_store=store,
        max_root_retries=3,  # non-zero root with earlier history tightens to fast 2-retry!
        max_child_retries=2,
        enable_auto_root_backstep=True,
        progress_fn=lambda task, imgs, lang: [0.5 for _ in imgs],
    )
    svc.dispatch("branch_observation", {})
    assert svc.s0_step == 1600
    assert svc.tree.max_root_retries == 2

    # 1. Active Teacher local rewind via `rewind_steps=64` -> lands cleanly at 1536!
    sel_res = svc.dispatch("select_initial_anchor", {"rewind_steps": 64, "diagnosis": "object slightly bumped, rewind 3.2s"})
    assert sel_res["ok"] is True
    assert svc.s0_step == 1536
    assert sel_res["data"]["selection_mode"] == "history_rewind"

    # 2. Exhaust 2 fast retries at 1536 -> Hop 0 passive backstep walks 1536 -> 1440 (-96)!
    for i in range(2):
        assert svc.dispatch("run_feedback_program", {"name": f"try_a_{i}", "source": "result = gripper_state()\n"})["ok"]
        assert svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": f"ra_{i}"})["ok"]
    assert svc.s0_step == 1440
    assert svc.root_backstep_count == 1

    # 3. Active `target_step=1280` (at F_0 of dense filmstrip) STILL allows passive backstep into earlier history,
    #    and because Hop 0 already ran (`root_backstep_count == 1`), Hop 1 decisively falls back to t=0 (`rbc <= 2`)!
    sel2 = svc.dispatch("select_initial_anchor", {"target_step": 1280, "diagnosis": "step back to F_0"})
    assert sel2["ok"] is True and svc.s0_step == 1280
    assert svc._has_earlier_root_anchor() is True
    for i in range(2):
        assert svc.dispatch("run_feedback_program", {"name": f"try_b_{i}", "source": "result = gripper_state()\n"})["ok"]
        assert svc.dispatch("decide_rewind", {"op": "REWIND_CURRENT", "target_ref": "current", "tag": f"rb_{i}"})["ok"]
    assert svc.s0_step == 0
    assert svc.root_backstep_count == 2

