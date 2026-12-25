"""Comprehensive Unit & Integration Tests for `AutoDagger × AutoRescue v3` Outer-Loop SFT (`src/autorescue/sft`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from autorescue.sft import (  # noqa: E402
    STUDENT_ACTIVE_DIMS,
    TEACHER_ACTIVE_DIMS,
    AutoDaggerSFTDataset,
    SFTConfig,
    assert_seed_in_split,
    build_shd_episode_tensors,
    compute_paired_fork_metrics,
    compute_paired_t0_guardrail,
    decoupled_l2sp_step_np,
    discover_clean_bank_records,
    ema_warmup_decay,
    is_action_expert_param_path,
    load_autodagger_sft_dataset,
    load_flat_trainable_dict_npz,
    masked_mse_per_sample_np,
    materialize_clean_banks_to_cache,
    mcnemar_exact_two_sided,
    reconstruct_step_segments,
    save_flat_trainable_dict_npz,
    select_best_checkpoint,
    select_nested_subset,
    tokenize_raw_one_episode,
    wilcoxon_signed_rank_two_sided,
)


def _dummy_norm_stats() -> dict[str, dict[str, np.ndarray]]:
    act_std = np.full((32,), 0.35, dtype=np.float32)
    act_std[10] = 0.0  # Unused torso channel has zero variance in RoboCasa
    return {
        "actions": {
            "mean": np.zeros((32,), dtype=np.float32),
            "std": act_std,
        },
        "state": {
            "mean": np.zeros((32,), dtype=np.float32),
            "std": np.ones((32,), dtype=np.float32),
        },
    }


def _make_synthetic_episode(
    *,
    episode_uid: str,
    task: str,
    seed: int,
    is_cotrain: bool = False,
    total_steps: int = 120,
    s0_step: int = 40,
    teacher_steps: int = 40,
) -> dict:
    rng = np.random.Generator(np.random.PCG64(1000 + max(0, seed) * 17 + len(episode_uid)))
    t_arr = np.linspace(0.0, 4.0, total_steps, dtype=np.float32)
    raw_actions = np.zeros((total_steps, 12), dtype=np.float32)
    raw_actions[:, 0] = 0.25 * np.sin(t_arr)
    raw_actions[:, 1] = 0.20 * np.cos(t_arr)
    raw_actions[:, 6] = -1.0
    raw_actions[:, 11] = -1.0

    norm_state = np.zeros((total_steps, 32), dtype=np.float32)
    norm_state[:, 0] = np.linspace(0.1, 0.5, total_steps, dtype=np.float32)
    norm_state[:, 14:16] = 0.03

    vla_steps = max(0, total_steps - s0_step - teacher_steps)
    summary_dict = (
        None
        if is_cotrain
        else {
            "task": task,
            "seed": seed,
            "s0_step": s0_step,
            "student_prefix_steps": s0_step,
            "teacher_trunk_steps": teacher_steps,
            "vla_handback_steps": vla_steps,
            "total_exported_steps": total_steps,
        }
    )
    return {
        "episode_uid": episode_uid,
        "task": task,
        "seed": seed,
        "is_cotrain": is_cotrain,
        "base_0_rgb": rng.integers(0, 255, size=(total_steps, 224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": rng.integers(0, 255, size=(total_steps, 224, 224, 3), dtype=np.uint8),
        "right_wrist_0_rgb": rng.integers(0, 255, size=(total_steps, 224, 224, 3), dtype=np.uint8),
        "norm_state": norm_state,
        "tokenized_prompt": np.ones((total_steps, 200), dtype=np.int32),
        "tokenized_prompt_mask": np.ones((total_steps, 200), dtype=np.bool_),
        "raw_policy_actions": raw_actions,
        "summary_dict": summary_dict,
    }


def test_seed_firewall_enforces_three_tier_isolation() -> None:
    assert_seed_in_split(0, "train_dev")
    assert_seed_in_split(29, "train_dev")
    for bad_train in (-1, 30, 48, 200):
        with pytest.raises(ValueError, match="Seed firewall violation"):
            assert_seed_in_split(bad_train, "train_dev")
    with pytest.raises(ValueError, match="Seed firewall violation"):
        assert_seed_in_split(5, "train_dev", env_split="target")

    assert_seed_in_split(30, "dev_val")
    assert_seed_in_split(79, "dev_val")
    for bad_val in (0, 29, 80, 100, 200):
        with pytest.raises(ValueError, match="Seed firewall violation"):
            assert_seed_in_split(bad_val, "dev_val")

    assert_seed_in_split(200, "hidden_final", env_split="pretrain")
    assert_seed_in_split(249, "hidden_final", env_split="pretrain")
    assert_seed_in_split(3, "hidden_final", env_split="target")
    for bad_final in (15, 35, 110, 250):
        with pytest.raises(ValueError, match="Seed firewall violation"):
            assert_seed_in_split(bad_final, "hidden_final", env_split="pretrain")


def test_reconstruct_interleaved_multi_cycle_segments_with_abandoned_branches() -> None:
    summary = {
        "s0_step": 48,
        "student_prefix_steps": 48,
        "teacher_trunk_steps": 50,
        "vla_handback_steps": 40,
        "anchor_chain": ["S_0", "S_2", "S_3", "S_4", "S_5"],
        "abandoned_anchors": ["S_1"],
        "memory_ops_log": [
            {"op": "COMMIT_END", "active_anchor_id": "S_1", "segment_kind": "TEACHER", "kept_steps": 25},
            {"op": "REWIND_TO", "active_anchor_id": "S_0", "popped_poisoned_anchors": ["S_1"]},
            {"op": "COMMIT_SUBSTEP", "active_anchor_id": "S_2", "segment_kind": "TEACHER", "kept_steps": 30},
            {"op": "COMMIT_VLA_SEGMENT", "active_anchor_id": "S_3", "segment_kind": "VLA", "kept_steps": 16},
            {"op": "COMMIT_END", "active_anchor_id": "S_4", "segment_kind": "TEACHER", "kept_steps": 20},
            {"op": "COMMIT_VLA_SEGMENT", "active_anchor_id": "S_5", "segment_kind": "VLA", "kept_steps": 24},
            {"auto_cleanup": True, "op": "REWIND_CURRENT", "active_anchor_id": "S_5"},
        ],
    }
    prov = reconstruct_step_segments(summary, total_steps=138, is_cotrain=False)
    assert prov.s0_step == 48
    assert prov.call_steps == (48, 94)
    assert prov.handback_steps == (78, 114)
    assert np.all(prov.step_segments[:48] == "ROOT")
    assert np.all(prov.step_segments[48:78] == "TEACHER")
    assert np.all(prov.step_segments[78:94] == "VLA")
    assert np.all(prov.step_segments[94:114] == "TEACHER")
    assert np.all(prov.step_segments[114:138] == "VLA")

    with pytest.raises(ValueError, match="mismatch"):
        reconstruct_step_segments(
            {"student_prefix_steps": 20, "teacher_trunk_steps": 10, "vla_handback_steps": 5},
            total_steps=50,
        )


def test_cross_boundary_chunk_d_axis_mask_eliminates_zero_wheel_leakage() -> None:
    stats = _dummy_norm_stats()
    ep = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s004",
        task="TurnOffStove",
        seed=4,
        total_steps=120,
        s0_step=40,
        teacher_steps=40,
    )
    cfg = SFTConfig(compact_stationary=False)
    shd = build_shd_episode_tensors(
        raw_policy_actions=ep["raw_policy_actions"],
        norm_state=ep["norm_state"],
        act_mean12=stats["actions"]["mean"][:12],
        act_std12=stats["actions"]["std"][:12],
        state_mean16=stats["state"]["mean"][:16],
        state_std16=stats["state"]["std"][:16],
        cfg=cfg,
        is_cotrain=False,
        summary_dict=ep["summary_dict"],
    )

    # Chunk at c=32 (S_0 - 8): h=0..7 are ROOT (all 32 dims supervised per OpenPI pi0.py),
    # h=8..47 are TEACHER (mobile base [7,8,9,11] NULL, [0..6] & zero-padded [10,12..31] anchored),
    # h=48..49 are VLA (all 32 dims supervised)!
    assert TEACHER_ACTIVE_DIMS == (0, 1, 2, 3, 4, 5, 6)
    chunk_mask = shd.loss_masks[32]
    for h in range(0, 8):
        for d in STUDENT_ACTIVE_DIMS:
            assert chunk_mask[h, d] == 1.0
        assert np.all(chunk_mask[h, :] == 1.0)
    for h in range(8, 48):
        for d in TEACHER_ACTIVE_DIMS:
            assert chunk_mask[h, d] == 1.0
        assert np.all(chunk_mask[h, [7, 8, 9, 11]] == 0.0), f"Mobile base / mode leaked at TEACHER offset h={h}"
        assert np.all(chunk_mask[h, 12:32] == 1.0), f"OpenPI 32D zero-padding unanchored at h={h}"
    for h in range(48, 50):
        assert np.all(chunk_mask[h, [7, 8, 9, 11]] == 1.0), f"VLA handback base should be supervised at h={h}"
        assert np.all(chunk_mask[h, :] == 1.0)

    # Verify unused zero-std torso dim 10 is normalized strictly to 0.0
    assert np.all(shd.action_chunks[:, :, 10] == 0.0)

    # Verify official GrootDataset end-of-episode padding at t=110 (valid_len=10):
    # h>=10 pads continuous delta dims with raw 0.0, repeats final discrete [6, 11], and stays supervised!
    ep["raw_policy_actions"][-1, 0] = 0.70
    ep["raw_policy_actions"][-1, 6] = 1.0
    shd_tail = build_shd_episode_tensors(
        raw_policy_actions=ep["raw_policy_actions"],
        norm_state=ep["norm_state"],
        act_mean12=stats["actions"]["mean"][:12],
        act_std12=stats["actions"]["std"][:12],
        state_mean16=stats["state"]["mean"][:16],
        state_std16=stats["state"]["std"][:16],
        cfg=cfg,
        is_cotrain=False,
        summary_dict=ep["summary_dict"],
    )
    assert np.allclose(shd_tail.action_chunks[110, 10:, 0], 0.0, atol=1.0e-6)
    assert np.allclose(shd_tail.action_chunks[110, 10:, 6], 1.0 / (0.35 + 1.0e-6), atol=1.0e-5)
    assert np.all(shd_tail.loss_masks[110, 10:, :] == 1.0)


def test_stationary_compaction_preserves_boundaries_and_tail_and_full_lookahead() -> None:
    stats = _dummy_norm_stats()
    ep = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s001",
        task="TurnOffStove",
        seed=1,
        total_steps=130,
        s0_step=30,
        teacher_steps=70,
    )
    # Create a 12-frame stationary pause at t=50..61 (inside TEACHER, well before final 30 tail)
    ep["raw_policy_actions"][50:62, :10] = 0.0
    ep["norm_state"][49:62] = ep["norm_state"][49]

    # Also make final 20 frames stationary -> must NOT be dropped due to preserve_tail_steps=30
    ep["raw_policy_actions"][110:130, :10] = 0.0
    ep["norm_state"][109:130] = ep["norm_state"][109]

    cfg = SFTConfig(compact_stationary=True, stationary_max_run=5, stationary_keep=2, preserve_tail_steps=30)
    shd = build_shd_episode_tensors(
        raw_policy_actions=ep["raw_policy_actions"],
        norm_state=ep["norm_state"],
        act_mean12=stats["actions"]["mean"][:12],
        act_std12=stats["actions"]["std"][:12],
        state_mean16=stats["state"]["mean"][:16],
        state_std16=stats["state"]["std"][:16],
        cfg=cfg,
        is_cotrain=False,
        summary_dict=ep["summary_dict"],
    )
    # 12 stationary frames at 50..61 keep 2 -> 10 dropped -> 130 - 10 = 120 kept frames
    assert len(shd.kept_indices) == 120
    assert 30 in set(shd.kept_indices.tolist())
    assert 100 in set(shd.kept_indices.tolist())
    assert set(range(100, 130)).issubset(set(shd.kept_indices.tolist()))

    # Crucial regression check: frame right before the pause (orig 49) still gets full 50-step lookahead
    # AND slices continuous 20Hz future [49..98] WITHOUT skipping dropped frames [52..61]!
    c_before_pause = int(np.flatnonzero(shd.kept_indices == 49)[0])
    assert np.all(shd.loss_masks[c_before_pause, :, 0] == 1.0)
    expected_orig_chunk_0 = ep["raw_policy_actions"][49:99, 0] / (0.35 + 1.0e-6)
    assert np.allclose(shd.action_chunks[c_before_pause, :, 0], expected_orig_chunk_0, atol=1.0e-5)


def test_horizon_jump_gating_ignores_gripper_and_s0_but_cuts_wrist_reset() -> None:
    stats = _dummy_norm_stats()
    ep = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s006",
        task="TurnOffStove",
        seed=6,
        total_steps=110,
        s0_step=35,
        teacher_steps=55,
    )
    # 1. Intentional S_0 takeover reversal (+0.9 -> -0.9 at t=35): MUST NOT truncate [S_0 - 8 ..]
    ep["raw_policy_actions"][34, 0] = 0.9
    ep["raw_policy_actions"][35, 0] = -0.9

    # 2. Normal discrete gripper close at t=45 (-1 -> +1 on dim 6): MUST NOT truncate
    ep["raw_policy_actions"][45:, 6] = 1.0

    # 3. Violent mid-stage wrist reset at t=65 (+0.95 -> -0.95 on dim 3): MUST truncate lookahead!
    ep["raw_policy_actions"][64, 3] = 0.95
    ep["raw_policy_actions"][65, 3] = -0.95

    cfg = SFTConfig(compact_stationary=False)
    shd = build_shd_episode_tensors(
        raw_policy_actions=ep["raw_policy_actions"],
        norm_state=ep["norm_state"],
        act_mean12=stats["actions"]["mean"][:12],
        act_std12=stats["actions"]["std"][:12],
        state_mean16=stats["state"]["mean"][:16],
        state_std16=stats["state"]["std"][:16],
        cfg=cfg,
        is_cotrain=False,
        summary_dict=ep["summary_dict"],
    )

    # Chunk at t=27 (S_0 - 8) crosses S_0=35 (h=8) and gripper close t=45 (h=18), hits wrist reset at t=65 (h=38)
    m27 = shd.loss_masks[27]
    assert np.all(m27[:38, 0] == 1.0), "Should NOT truncate at S_0 takeover (h=8) or gripper close (h=18)"
    assert np.all(m27[38:, :] == 0.0), "MUST truncate across mid-stage wrist reset at t=65 (h=38)"
    # Chunk starting right at t=64 still supervises h=0 (immediate action) and masks h>=1
    assert shd.loss_masks[64, 0, 0] == 1.0
    assert np.all(shd.loss_masks[64, 1:, :] == 0.0)


def test_fork_windowing_and_surprise_weighting() -> None:
    stats = _dummy_norm_stats()
    ep = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s009",
        task="TurnOffStove",
        seed=9,
        total_steps=120,
        s0_step=50,
        teacher_steps=40,  # handback at t=90
    )
    # Raw small-scale L2 discrepancy (~0.10 baseline, 0.30 spike at t=75)
    surprise = np.full((120,), 0.10, dtype=np.float32)
    surprise[75] = 0.30

    cfg = SFTConfig(
        compact_stationary=False,
        lead_in_steps=16,
        boundary_weight=3.0,
        use_surprise_weighting=True,
    )
    shd = build_shd_episode_tensors(
        raw_policy_actions=ep["raw_policy_actions"],
        norm_state=ep["norm_state"],
        act_mean12=stats["actions"]["mean"][:12],
        act_std12=stats["actions"]["std"][:12],
        state_mean16=stats["state"]["mean"][:16],
        state_std16=stats["state"]["std"][:16],
        cfg=cfg,
        is_cotrain=False,
        summary_dict=ep["summary_dict"],
        surprise_scores=surprise,
    )
    # Failing prefix [0 .. 34) strictly zeroed out
    assert np.all(shd.sample_weights[:34] == 0.0)
    assert np.all(shd.sample_weights[34:] > 0.0)
    # Breakout [42..82] and handback [82..106] boosted above non-boundary step 36
    assert shd.sample_weights[50] > 2.5 * shd.sample_weights[36]
    assert shd.sample_weights[90] > 2.5 * shd.sample_weights[36]
    # Surprise spike at t=75 boosted relative to neighboring breakout step t=70
    assert shd.sample_weights[75] > 1.8 * shd.sample_weights[70]


def test_single_task_dataset_nested_subsets_and_bank_discovery(tmp_path: Path) -> None:
    stats = _dummy_norm_stats()
    rec_eps = [
        _make_synthetic_episode(episode_uid=f"r0_TurnOffStove_s{s:03d}", task="TurnOffStove", seed=s)
        for s in (1, 4, 5)
    ]
    cot_eps = [
        _make_synthetic_episode(episode_uid=f"cot_{i}", task=tk, seed=-1, is_cotrain=True)
        for i, tk in enumerate(("turnoffstove", "closeblenderlid", "turnoffstove", "closeblenderlid"))
    ]

    # Single-task rescue must not crash.
    ds = AutoDaggerSFTDataset(episodes=rec_eps + cot_eps, norm_stats=stats, cfg=SFTConfig(batch_size=16, grad_accum_steps=1))
    rng = np.random.Generator(np.random.PCG64(42))
    obs_b, act_b, mask_b = ds.sample_batch(rng)
    assert obs_b["image"]["base_0_rgb"].shape == (16, 224, 224, 3)
    assert -1.0001 <= float(np.min(obs_b["image"]["base_0_rgb"])) <= float(np.max(obs_b["image"]["base_0_rgb"])) <= 1.0001
    assert act_b.shape == (16, 50, 32)
    assert mask_b.shape == (16, 50, 32)
    assert np.all(np.sum(mask_b, axis=(1, 2)) > 0.0)

    # Fixed Co-Train anchor batch is 100% deterministic across calls AND available even in no_cotrain mode!
    ds_nocot = AutoDaggerSFTDataset(
        episodes=rec_eps + cot_eps,
        norm_stats=stats,
        cfg=SFTConfig(cotrain_ratio=0.0, batch_size=8, grad_accum_steps=1),
    )
    a1 = ds_nocot.build_fixed_cotrain_anchor_batch(batch_size=8, seed=99)
    a2 = ds_nocot.build_fixed_cotrain_anchor_batch(batch_size=8, seed=99)
    assert a1 is not None and a2 is not None
    assert np.array_equal(a1[1], a2[1])

    # Strict nested subset property S_8 == S_16[:8] == S_all[:8]
    pool_20 = [
        {"episode_uid": f"r{i // 10}_{tk}_s{i % 10:03d}", "round_index": i // 10, "task": tk, "seed": i % 10}
        for i, tk in [(k, "TurnOffStove" if k % 2 == 0 else "CloseBlenderLid") for k in range(20)]
    ]
    s8 = [r["episode_uid"] for r in select_nested_subset(pool_20, 8, seed=42)]
    s16 = [r["episode_uid"] for r in select_nested_subset(pool_20, 16, seed=42)]
    sall = [r["episode_uid"] for r in select_nested_subset(pool_20, None, seed=42)]
    assert len(s8) == 8 and len(s16) == 16 and len(sall) == 20
    assert s8 == s16[:8] and s16 == sall[:16]

    # Bank discovery & Strict Replay / seed firewall rejection
    bank_dir = tmp_path / "run_r1" / "clean_bank"
    ep_good = bank_dir / "TurnOffStove_s004"
    ep_good.mkdir(parents=True)
    np.savez_compressed(ep_good / "trajectory.npz", actions=np.zeros((10, 12), dtype=np.float32))
    (ep_good / "autorescue_v3_summary.json").write_text(
        json.dumps({"task": "TurnOffStove", "seed": 4, "s0_step": 2, "student_prefix_steps": 2, "teacher_trunk_steps": 8, "vla_handback_steps": 0, "total_exported_steps": 10}),
        encoding="utf-8",
    )
    (ep_good / "episode_result.json").write_text(
        json.dumps({"strict_replay": {"strict_replay_passed": True, "final_success": True, "max_abs_diff": 0.0, "observations_bitwise_exact": True}}),
        encoding="utf-8",
    )

    manifest = materialize_clean_banks_to_cache(
        [tmp_path / "run_r1"],
        tmp_path / "cache_out",
        worker_fn=lambda job: {
            "episode_uid": job["episode_uid"],
            "round_index": job["round_index"],
            "source_id": job["source_id"],
            "task": job["task"],
            "seed": job["seed"],
            "npz_path": job["out_npz"],
            "steps": 10,
        },
    )
    assert manifest["episode_count"] == 1

    # Verify a successful retry supersedes an earlier failed episodes/<id>/result.json
    ep_ver_bank = bank_dir / "TurnOffStove_s110"
    ep_ver_bank.mkdir(parents=True)
    np.savez_compressed(ep_ver_bank / "trajectory.npz", actions=np.zeros((10, 12), dtype=np.float32))
    (ep_ver_bank / "autorescue_v3_summary.json").write_text(
        json.dumps({"task": "TurnOffStove", "seed": 110, "s0_step": 2, "student_prefix_steps": 2, "teacher_trunk_steps": 8, "vla_handback_steps": 0, "total_exported_steps": 10}),
        encoding="utf-8",
    )
    p1_fail = tmp_path / "run_r1" / "episodes" / "TurnOffStove_s110"
    p1_fail.mkdir(parents=True)
    (p1_fail / "result.json").write_text(
        json.dumps({"strict_replay": {"strict_replay_passed": None, "final_success": False, "max_abs_diff": None}}),
        encoding="utf-8",
    )
    ver_pass = tmp_path / "run_r1" / "rerun_02" / "TurnOffStove_s110"
    ver_pass.mkdir(parents=True)
    (ver_pass / "result.json").write_text(
        json.dumps({"strict_replay": {"strict_replay_passed": True, "final_success": True, "max_abs_diff": 0.0}}),
        encoding="utf-8",
    )
    recs_3p = discover_clean_bank_records([bank_dir])
    assert sorted(r["seed"] for r in recs_3p) == [4, 110]

    # Add leaked Dev-Val seed 31 -> must fail closed!
    ep_leak = bank_dir / "TurnOffStove_s031"
    ep_leak.mkdir(parents=True)
    np.savez_compressed(ep_leak / "trajectory.npz", actions=np.zeros((5, 12), dtype=np.float32))
    (ep_leak / "autorescue_v3_summary.json").write_text(
        json.dumps({"task": "TurnOffStove", "seed": 31, "total_exported_steps": 5}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        discover_clean_bank_records([bank_dir])


def test_action_expert_parameter_freeze_regex_and_delta_npz_roundtrip(tmp_path: Path) -> None:
    # Frozen Vision & VLM paths MUST be False
    for frozen_key in (
        "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel",
        "PaliGemma/img/block_1/kernel",  # even with _1, 'img' negative lookahead must block!
        "PaliGemma/llm/layers/attn/q_einsum/w",
        "PaliGemma/llm/layers/mlp/gating_einsum",
        "PaliGemma/llm/embedder/input_embedding",
    ):
        assert not is_action_expert_param_path(frozen_key), f"Leaked frozen path: {frozen_key}"

    # Action Expert paths MUST be True
    for expert_key in (
        "PaliGemma/llm/layers/attn/q_einsum_1/w",
        "PaliGemma/llm/layers/mlp_1/linear",
        "action_in_proj/kernel",
        "action_out_proj/bias",
        "time_mlp_in/kernel",
        "time_mlp_out/kernel",
    ):
        assert is_action_expert_param_path(expert_key), f"Missed Action Expert path: {expert_key}"

    delta_file = tmp_path / "step_000600.npz"
    orig_w = np.linspace(-0.5, 0.5, 64, dtype=np.float32).reshape(8, 8)
    sha = save_flat_trainable_dict_npz({"action_out_proj/kernel": orig_w}, delta_file)
    assert len(sha) == 64
    restored = load_flat_trainable_dict_npz(delta_file)
    assert np.array_equal(restored["action_out_proj/kernel"], orig_w)

    with pytest.raises(ValueError, match="non-Action-Expert"):
        save_flat_trainable_dict_npz({"PaliGemma/img/kernel": orig_w}, tmp_path / "bad.npz")

    # Verify EMA warmup prevents early lag (step 1 is ~0.18, step 1000 approaches 0.991)
    assert 0.15 < ema_warmup_decay(1, 0.995) < 0.25
    assert 0.98 < ema_warmup_decay(1000, 0.995) <= 0.995

    # Verify fixed per-step L2-SP pulls toward G0 (base_param) independent of lr_t!
    p_base = np.array([2.0, -2.0], dtype=np.float32)
    p_cur = np.array([2.5, -2.5], dtype=np.float32)
    p_next = decoupled_l2sp_step_np(
        p_cur, np.zeros_like(p_cur), p_base, lr_t=1.0e-5, l2sp_weight_decay=2.0e-4
    )
    assert np.allclose(p_next[0], 2.5 - 2.0e-4 * (2.5 - 2.0), atol=1.0e-6)

    # Verify cotrain_only (A0 control) works with 0 rescue episodes
    cot_only_ds = AutoDaggerSFTDataset(
        episodes=[_make_synthetic_episode(episode_uid="cot_only_0", task="turnoffstove", seed=-1, is_cotrain=True)],
        norm_stats=_dummy_norm_stats(),
        cfg=SFTConfig(data_mode="cotrain_only", batch_size=4, grad_accum_steps=1),
    )
    _, act_c0, mask_c0 = cot_only_ds.sample_batch(np.random.Generator(np.random.PCG64(11)))
    assert act_c0.shape == (4, 50, 32) and np.all(np.sum(mask_c0, axis=(1, 2)) > 0.0)
    assert masked_mse_per_sample_np(np.ones((2, 4, 3)), np.zeros((2, 4, 3)), np.zeros((2, 4, 3))) == 0.0


def test_paired_evaluator_wilcoxon_mcnemar_and_dev_val_selector() -> None:
    # All-tied zero differences -> p=1.0 without error
    assert wilcoxon_signed_rank_two_sided([0.0, 0.0, 0.0])["p_value"] == 1.0
    # 10 unanimous positive improvements -> exact p = 2 / 1024 = 0.001953125
    w_res = wilcoxon_signed_rank_two_sided([0.5] * 10)
    assert abs(w_res["p_value"] - (2.0 / 1024.0)) < 1.0e-9
    # Large sample (>16) tie-corrected normal path
    w_large = wilcoxon_signed_rank_two_sided([0.25] * 20)
    assert w_large["p_value"] < 1.0e-4

    # McNemar exact: 8 improved (0->1), 0 regressed (1->0) -> 2 * (0.5^8) = 1/128 = 0.0078125
    mc = mcnemar_exact_two_sided([0] * 8 + [1] * 12, [1] * 8 + [1] * 12)
    assert mc["improved_0_to_1"] == 8 and mc["regressed_1_to_0"] == 0
    assert abs(mc["p_value"] - (2.0 / 256.0)) < 1.0e-9

    # Dev-Val (seed 30..39) paired checkpoint selection
    base_forks = [
        {"task": "TurnOffStove", "seed": s, "fork_id": f"f{k}", "success": 0.0}
        for s in range(30, 40)
        for k in (0, 1)
    ]
    base_t0 = [{"task": "TurnOffStove", "seed": s, "fork_id": "t0", "success": 0.5} for s in range(30, 40)]

    # ckpt 600: L2 = 0.60, t0 drop = 0.0, anchor_drift = 0.012 (ELIGIBLE & BEST!)
    cand_600_forks = [
        {"task": "TurnOffStove", "seed": s, "fork_id": f"f{k}", "success": 1.0 if s < 36 else 0.0}
        for s in range(30, 40)
        for k in (0, 1)
    ]
    # ckpt 1500: higher L2 = 0.80, BUT t0 drops by -0.20 (> 5pp guardrail!) -> REJECTED!
    cand_1500_forks = [
        {"task": "TurnOffStove", "seed": s, "fork_id": f"f{k}", "success": 1.0 if s < 38 else 0.0}
        for s in range(30, 40)
        for k in (0, 1)
    ]
    cand_1500_t0 = [{"task": "TurnOffStove", "seed": s, "fork_id": "t0", "success": 0.3} for s in range(30, 40)]

    sel = select_best_checkpoint(
        baseline_forks=base_forks,
        baseline_t0=base_t0,
        candidates=[
            {"step": 600, "path": "step_000600.npz", "cotrain_anchor_drift": 0.012, "forks": cand_600_forks, "t0": base_t0},
            {"step": 1500, "path": "step_001500.npz", "cotrain_anchor_drift": 0.018, "forks": cand_1500_forks, "t0": cand_1500_t0},
        ],
    )
    assert sel["decision"] == "selected_best_dev_val_checkpoint"
    assert sel["selected_step"] == 600

    # Passing a Train-Dev seed (seed=5) into Dev-Val selector MUST fail closed!
    with pytest.raises(ValueError, match="Seed firewall violation"):
        compute_paired_fork_metrics(
            [{"task": "TurnOffStove", "seed": 5, "fork_id": "f0", "success": 0.0}],
            [{"task": "TurnOffStove", "seed": 5, "fork_id": "f0", "success": 1.0}],
            split_role="dev_val",
        )
    # Hidden-Final role accepts seed=205
    hf = compute_paired_t0_guardrail(
        [{"task": "TurnOffStove", "seed": 205, "fork_id": "t0", "success": 0.0}],
        [{"task": "TurnOffStove", "seed": 205, "fork_id": "t0", "success": 1.0}],
        split_role="hidden_final",
    )
    assert hf["t0_sr_delta"] == 1.0


def test_cli_collect_cotrain_firewall_and_defaults(tmp_path: Path) -> None:
    from autorescue.sft.cache_builder import collect_cotrain_cache

    with pytest.raises(ValueError, match="Seed firewall violation"):
        collect_cotrain_cache(
            tasks=["TurnOffStove"],
            seeds=[35],  # Dev-Val seed must be rejected!
            out_cache_dir=tmp_path / "bad_cotrain",
        )



def test_two_stage_raw_replay_to_openpi_cache_handoff(tmp_path: Path) -> None:
    """Verify Stage-1 `.raw.npz` -> Stage-2 `tokenize_raw_one_episode` -> `load_autodagger_sft_dataset`."""
    raw_npz = tmp_path / "r0_TurnOffStove_s001.raw.npz"
    out_npz = tmp_path / "episodes" / "r0_TurnOffStove_s001.npz"
    summary_json = tmp_path / "autorescue_v3_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "task": "TurnOffStove",
                "seed": 1,
                "split": "pretrain",
                "s0_step": 10,
                "student_prefix_steps": 10,
                "teacher_trunk_steps": 14,
                "vla_handback_steps": 6,
                "total_exported_steps": 30,
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        raw_npz,
        obs_image=np.zeros((30, 128, 128, 3), dtype=np.uint8),
        obs_wrist_image=np.zeros((30, 128, 128, 3), dtype=np.uint8),
        obs_right_image=np.zeros((30, 128, 128, 3), dtype=np.uint8),
        obs_state=np.linspace(0.0, 1.0, 30 * 16, dtype=np.float32).reshape(30, 16),
        prompt=np.asarray("turn off the front right burner of the stove"),
        raw_policy_actions=np.full((30, 12), 0.15, dtype=np.float32),
        step_segments=np.asarray((["ROOT"] * 10) + (["TEACHER"] * 14) + (["VLA"] * 6), dtype="<U8"),
        s0_step=np.int32(10),
        call_steps=np.asarray([10], dtype=np.int32),
        handback_steps=np.asarray([24], dtype=np.int32),
    )

    def fake_step_transform(inp: dict) -> dict:
        assert inp["prompt"] == "turn off the front right burner of the stove"
        st32 = np.zeros((32,), dtype=np.float32)
        st32[:16] = inp["observation/state"]
        return {
            "image": {
                "base_0_rgb": np.full((224, 224, 3), 128, dtype=np.uint8),
                "left_wrist_0_rgb": np.full((224, 224, 3), 64, dtype=np.uint8),
                "right_wrist_0_rgb": np.full((224, 224, 3), 192, dtype=np.uint8),
            },
            "state": st32,
            "tokenized_prompt": np.ones((200,), dtype=np.int32),
            "tokenized_prompt_mask": np.ones((200,), dtype=np.bool_),
        }

    rec = tokenize_raw_one_episode(
        {
            "episode_uid": "r0_TurnOffStove_s001",
            "round_index": 0,
            "source_id": "TurnOffStove_s001",
            "task": "TurnOffStove",
            "seed": 1,
            "raw_npz": str(raw_npz),
            "out_npz": str(out_npz),
            "summary_json": str(summary_json),
            "ckpt_dir": str(tmp_path),
            "overwrite": True,
            "keep_raw_replay": False,
        },
        step_transform_override=fake_step_transform,
    )
    assert out_npz.is_file()
    assert not raw_npz.exists(), "Intermediate .raw.npz should be cleaned up automatically"

    ds = load_autodagger_sft_dataset(
        rescue_records=[rec],
        cotrain_cache_dir=None,
        norm_stats=_dummy_norm_stats(),
        cfg=SFTConfig(cotrain_ratio=0.0, batch_size=4, grad_accum_steps=1, compact_stationary=False),
    )
    obs_b, act_b, mask_b = ds.sample_batch(np.random.Generator(np.random.PCG64(7)))
    assert act_b.shape == (4, 50, 32)
    assert mask_b.shape == (4, 50, 32)


def test_teacher_z_cap_protects_flow_velocity_without_touching_student_or_cotrain(tmp_path: Path) -> None:
    stats = _dummy_norm_stats()
    # Set tiny std on dyaw (dim 5) to reproduce 18x Teacher dyaw z-spike
    stats["actions"]["std"][5] = 0.05
    ep = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s108",
        task="TurnOffStove",
        seed=108,
        total_steps=100,
        s0_step=30,
        teacher_steps=40,  # TEACHER is [30..70), VLA is [70..100)
    )
    # Inject +0.90 dyaw (~18 sigma) in ROOT (t=10), TEACHER (t=45), and VLA (t=80)
    ep["raw_policy_actions"][10, 5] = 0.90
    ep["raw_policy_actions"][45, 5] = 0.90
    ep["raw_policy_actions"][80, 5] = -0.90

    cfg = SFTConfig(data_mode="clean_trunk", compact_stationary=False, teacher_max_abs_z=4.0)
    shd = build_shd_episode_tensors(
        raw_policy_actions=ep["raw_policy_actions"],
        norm_state=ep["norm_state"],
        act_mean12=stats["actions"]["mean"][:12],
        act_std12=stats["actions"]["std"][:12],
        state_mean16=stats["state"]["mean"][:16],
        state_std16=stats["state"]["std"][:16],
        cfg=cfg,
        is_cotrain=False,
        summary_dict=ep["summary_dict"],
    )
    # ROOT (t=10) and VLA (t=80) preserve full un-clamped student z (~18.0), while TEACHER (t=45) is capped at 4.0!
    assert float(shd.action_chunks[10, 0, 5]) > 15.0
    assert abs(float(shd.action_chunks[45, 0, 5]) - 4.0) < 1.0e-5
    assert float(shd.action_chunks[80, 0, 5]) < -15.0

    # Also verify self_success_bank discovery on seed 106 marks is_cotrain=True and preserves mobile-base dims!
    sb_dir = tmp_path / "run_v34" / "self_success_bank" / "TurnOffStove_s106"
    sb_dir.mkdir(parents=True)
    np.savez_compressed(sb_dir / "trajectory.npz", actions=np.zeros((20, 12), dtype=np.float32))
    (sb_dir / "autorescue_v3_summary.json").write_text(
        json.dumps(
            {
                "task": "TurnOffStove",
                "seed": 106,
                "student_self_succeeded": True,
                "s0_step": 0,
                "student_prefix_steps": 20,
                "teacher_trunk_steps": 0,
                "vla_handback_steps": 0,
                "total_exported_steps": 20,
            }
        ),
        encoding="utf-8",
    )
    sb_recs = discover_clean_bank_records(
        [tmp_path / "run_v34"],
        require_strict_replay=False,
        bank_subdir="self_success_bank",
    )
    assert len(sb_recs) == 1
    assert sb_recs[0]["seed"] == 106
    assert sb_recs[0]["is_cotrain"] is True


def test_lora_aware_wise_ft_and_forgetting_decomposition(tmp_path: Path) -> None:
    """Verify exact bilinear LoRA scaling in WiSE-FT, lora_b zeroing, cache SHA-256 verification."""
    import run_autodagger_sft as sft_cli

    from autorescue.sft import (
        build_same_seed_rollout_templates,
        compute_forgetting_decomposition,
        compute_model_delta_sha256,
        interpolate_wise_lora_aware,
        is_valid_cached_rollout,
        select_zero_rollout_alpha_star,
        zero_lora_b_in_flat_params,
    )

    rng = np.random.default_rng(7)
    a_kaiming_g0 = rng.standard_normal((8, 4), dtype=np.float32)
    b_nonzero_openpi_g0 = rng.standard_normal((4, 6), dtype=np.float32) * 0.01
    a_sft = rng.standard_normal((8, 4), dtype=np.float32)
    b_sft = rng.standard_normal((4, 6), dtype=np.float32)

    raw_g0_flat = {
        "PaliGemma/img/block_0/kernel": np.ones((4, 4), dtype=np.float32) * 2.0,
        "PaliGemma/llm/layers/attn/q_einsum/lora_a": a_kaiming_g0,
        "PaliGemma/llm/layers/attn/q_einsum/lora_b": b_nonzero_openpi_g0,
        "action_out_proj/kernel": np.ones((4, 4), dtype=np.float32) * 1.0,
    }
    g0_flat = zero_lora_b_in_flat_params(raw_g0_flat)
    assert float(np.max(np.abs(g0_flat["PaliGemma/llm/layers/attn/q_einsum/lora_b"]))) == 0.0
    assert float(np.max(np.abs(g0_flat["PaliGemma/llm/layers/attn/q_einsum/lora_a"]))) > 0.0

    sft_flat = {
        "PaliGemma/img/block_0/kernel": np.ones((4, 4), dtype=np.float32) * 6.0,
        "PaliGemma/llm/layers/attn/q_einsum/lora_a": a_sft,
        "PaliGemma/llm/layers/attn/q_einsum/lora_b": b_sft,
        "action_out_proj/kernel": np.ones((4, 4), dtype=np.float32) * 5.0,
    }

    blended = interpolate_wise_lora_aware(
        g0_flat,
        sft_flat,
        alpha_img=0.25,
        alpha_lora=0.35,
        alpha_act=0.40,
    )
    # Full weights interpolate linearly
    np.testing.assert_allclose(blended["PaliGemma/img/block_0/kernel"], 3.0, atol=1e-6)
    np.testing.assert_allclose(blended["action_out_proj/kernel"], 2.6, atol=1e-6)
    # LoRA bilinear product equals exact `0.35 * (a_sft @ b_sft)` with zero `a_kaiming_g0` contamination!
    eff_lora = blended["PaliGemma/llm/layers/attn/q_einsum/lora_a"] @ blended["PaliGemma/llm/layers/attn/q_einsum/lora_b"]
    np.testing.assert_allclose(eff_lora, 0.35 * (a_sft @ b_sft), atol=1e-5)

    # Zero-rollout U-curve selector picks valley minimum (and breaks ties toward smaller alpha)
    u_curve = [
        {"alpha": 0.20, "heldout_anchor_loss": 0.0891},
        {"alpha": 0.30, "heldout_anchor_loss": 0.0842},
        {"alpha": 0.35, "heldout_anchor_loss": 0.0842},
        {"alpha": 0.45, "heldout_anchor_loss": 0.0915},
    ]
    best = select_zero_rollout_alpha_star(u_curve)
    assert best["alpha"] == 0.30

    # Rollout templates + paired forgetting decomposition (`0->1` vs `1->0`)
    tmpls = build_same_seed_rollout_templates("TurnOffStove", [50, 51, 52, 53], split="target")
    assert len(tmpls) == 4
    assert tmpls[0]["split"] == "target"
    assert tmpls[1]["noise_seed"] - tmpls[0]["noise_seed"] == 1

    g0_rows = [
        {"split": "pretrain", "seed": 50, "success": True},
        {"split": "pretrain", "seed": 51, "success": False},
        {"split": "pretrain", "seed": 52, "success": False},
        {"split": "pretrain", "seed": 53, "success": True},
    ]
    cand_rows = [
        {"split": "pretrain", "seed": 50, "success": True},
        {"split": "pretrain", "seed": 51, "success": True},
        {"split": "pretrain", "seed": 52, "success": True},
        {"split": "pretrain", "seed": 53, "success": False},
    ]
    decomp = compute_forgetting_decomposition(g0_rows, cand_rows, n_boot=500)
    assert decomp["improved_0_to_1_seeds"] == [51, 52]
    assert decomp["regressed_1_to_0_seeds"] == [53]
    assert decomp["both_succeeded_seeds"] == [50]
    assert decomp["sr_delta_pp"] == 25.0

    # Verify rollout cache invalidation when model SHA-256 or max_steps changes
    assert compute_model_delta_sha256("G0") == "G0"
    sample_job = {"model_sha256": "abc123", "max_steps": 300, "noise_seed": 2026500050}
    assert is_valid_cached_rollout({"model_sha256": "abc123", "max_steps": 300, "noise_seed": 2026500050}, sample_job)
    assert not is_valid_cached_rollout({"model_sha256": "def456", "max_steps": 300, "noise_seed": 2026500050}, sample_job)
    assert not is_valid_cached_rollout({"model_sha256": "abc123", "max_steps": 250, "noise_seed": 2026500050}, sample_job)

    # Verify unified CLI parser exposes `wise-bridge`, `train` paper defaults, and `collect-cotrain-cache`
    parser = sft_cli.build_arg_parser()
    parsed = parser.parse_args(
        [
            "wise-bridge",
            "--sft-npz",
            "dummy.npz",
            "--heldout-anchor-index",
            "anchor_index.json",
            "--out-dir",
            "out_wise",
        ]
    )
    assert parsed.subcommand == "wise-bridge"
    parsed_train = parser.parse_args(
        [
            "train",
            "--cache-index",
            "idx.json",
            "--out-dir",
            "out_tr",
        ]
    )
    assert parsed_train.freeze_mode == "vlm_lora_and_action_expert"
    assert parsed_train.steps == 2400
    assert parsed_train.grad_accum_steps == 16
    assert parsed_train.l2sp_weight_decay == pytest.approx(1e-4)
    assert parsed_train.ema_warmup is True
    assert parsed_train.save_steps == "1600,2000,2400"
    assert parsed_train.sample_weight_hook.endswith("selective_supervision.py")
    parsed_cot = parser.parse_args(
        [
            "collect-cotrain-cache",
            "--tasks",
            "TurnOffStove",
            "CloseBlenderLid",
            "--start-seed",
            "0",
            "--num-seeds",
            "10",
            "--out-cache-dir",
            "out_cot",
        ]
    )
    assert parsed_cot.subcommand == "collect-cotrain-cache"
    assert parsed_cot.tasks == ["TurnOffStove", "CloseBlenderLid"]


def test_sample_single_task_batch_preserves_cross_task_cotrain_anchors() -> None:
    """Regression tests:
    1. `_allocate_task_quotas` must sum to EXACTLY `total_count` even when `total_count % n_tasks != 0`
       or `total_count < n_tasks` (multi-task 3-task / 10-task exact batch-size invariant).
    2. `sample_single_task_batch` (Cross-Task PCGrad) must preserve untouched Co-Train tasks by default.
    """
    from autorescue.sft.config import SFTConfig
    from autorescue.sft.dataset import AutoDaggerSFTDataset

    # 1. Exact task-quota sum invariant across 3-task & 10-task non-divisible batch counts
    rng_q = np.random.default_rng(123)
    for n_tasks in (1, 3, 4, 10):
        t_keys = [f"task_{i}" for i in range(n_tasks)]
        for total in (1, 5, 6, 10, 16, 20, 32):
            quotas = AutoDaggerSFTDataset._allocate_task_quotas(rng_q, t_keys, total)
            assert sum(cnt for _, cnt in quotas) == total, (
                f"Quota sum mismatch for n_tasks={n_tasks}, total={total}: {quotas}"
            )
            counts = [cnt for _, cnt in quotas]
            assert max(counts) - min(counts) <= 1

    def _make_ep(tag_val: float, n: int = 8) -> dict[str, np.ndarray]:
        img = np.zeros((n, 2, 2, 3), dtype=np.uint8)
        return {
            "base_0_rgb": img,
            "left_wrist_0_rgb": img,
            "right_wrist_0_rgb": img,
            "norm_state": np.full((n, 4), tag_val, dtype=np.float32),
            "tokenized_prompt": np.zeros((n, 4), dtype=np.int32),
            "tokenized_prompt_mask": np.ones((n, 4), dtype=np.bool_),
            "action_chunks": np.zeros((n, 2, 4), dtype=np.float32),
            "loss_masks": np.ones((n, 2, 4), dtype=np.float32),
        }

    episodes = [
        _make_ep(1.0),  # 0: rescue turnonmicrowave
        _make_ep(2.0),  # 1: cotrain turnonmicrowave
        _make_ep(3.0),  # 2: cotrain coffeesetupmug (untouched task!)
    ]
    rescue_pools = {
        "turnonmicrowave": {
            "ep_idx": np.array([0, 0], dtype=np.int32),
            "step_idx": np.array([0, 1], dtype=np.int32),
            "probs": np.array([0.5, 0.5], dtype=np.float64),
        }
    }
    cotrain_pools = {
        "turnonmicrowave": {
            "ep_idx": np.array([1, 1], dtype=np.int32),
            "step_idx": np.array([0, 1], dtype=np.int32),
            "probs": np.array([0.5, 0.5], dtype=np.float64),
        },
        "coffeesetupmug": {
            "ep_idx": np.array([2, 2], dtype=np.int32),
            "step_idx": np.array([0, 1], dtype=np.int32),
            "probs": np.array([0.5, 0.5], dtype=np.float64),
        },
    }

    def _build_ds(match_flag: bool) -> AutoDaggerSFTDataset:
        ds = AutoDaggerSFTDataset.__new__(AutoDaggerSFTDataset)
        ds.cfg = SFTConfig(batch_size=16, grad_accum_steps=1, cotrain_ratio=0.5, match_cotrain_to_rescue_tasks=match_flag)
        ds.episodes = episodes
        ds.rescue_pools = rescue_pools
        ds.cotrain_pools = cotrain_pools
        return ds

    # 2. Default (`match_cotrain_to_rescue_tasks=False`): MUST sample untouched coffeesetupmug (tag 3.0)
    ds_all = _build_ds(False)
    obs, act, mask = ds_all.sample_single_task_batch(np.random.default_rng(7), "turnonmicrowave", batch_size=32)
    assert obs["state"].shape[0] == 32 and act.shape[0] == 32 and mask.shape[0] == 32
    tags = set(np.round(obs["state"][:, 0], 1).tolist())
    assert 1.0 in tags and 3.0 in tags, f"Expected untouched Co-Train tag 3.0 in batch, got {tags}"

    # 3. Explicit opt-in (`match_cotrain_to_rescue_tasks=True`): restricts Co-Train to task_key
    ds_matched = _build_ds(True)
    obs_m, _, _ = ds_matched.sample_single_task_batch(np.random.default_rng(7), "turnonmicrowave", batch_size=32)
    assert obs_m["state"].shape[0] == 32
    tags_m = set(np.round(obs_m["state"][:, 0], 1).tolist())
    assert tags_m == {1.0, 2.0}, f"Expected matched-only tags {{1.0, 2.0}}, got {tags_m}"


def test_parse_gpu_slots_horizon_cache_and_extended_train_seeds() -> None:
    """Verify multi-GPU slot parsing, official RoboCasa365 horizon caching, and >=250 train_dev seed firewall."""
    from autorescue.core.sim_io import OFFICIAL_ROBOCASA_HORIZONS, resolve_official_task_horizon
    from autorescue.sft import is_valid_cached_rollout, parse_gpu_slots

    assert parse_gpu_slots("") == ((0, 8771),)
    assert parse_gpu_slots("3:8771,4:8772,5:8773") == ((3, 8771), (4, 8772), (5, 8773))
    with pytest.raises(ValueError, match="Invalid gpu slot"):
        parse_gpu_slots("3-8771")

    # Official RoboCasa365 horizons must resolve accurately for all registered MAIN_TASKS
    assert len(OFFICIAL_ROBOCASA_HORIZONS) == 23
    assert resolve_official_task_horizon("TurnOnMicrowave") == 450
    assert resolve_official_task_horizon("CloseMicrowave") == 450
    assert resolve_official_task_horizon("CloseDrawer") == 450
    assert resolve_official_task_horizon("TurnOnElectricKettle") == 450
    assert resolve_official_task_horizon("CoffeeSetupMug") == 600
    assert resolve_official_task_horizon("TurnOnSinkFaucet") == 600
    assert resolve_official_task_horizon("TurnOffStove") == 750
    assert resolve_official_task_horizon("CloseCabinet") == 750
    assert resolve_official_task_horizon("OpenDrawer") == 750
    assert resolve_official_task_horizon("PickPlaceDrawerToCounter") == 750
    assert resolve_official_task_horizon("CloseBlenderLid") == 900
    assert resolve_official_task_horizon("OpenCabinet") == 1050
    assert resolve_official_task_horizon("PickPlaceCounterToMicrowave") == 1050
    assert resolve_official_task_horizon("StackBowlsInSink") == 1350
    assert resolve_official_task_horizon("HeatMug") == 1800
    assert resolve_official_task_horizon("PrepareCoffee") == 1800
    assert resolve_official_task_horizon("SnackSorting") == 1950
    assert resolve_official_task_horizon("AdjustHeat") == 2250
    assert resolve_official_task_horizon("RestockBowls") == 3600

    # max_steps=0 (inherit official horizon) must reject stale fixed-300 AND wrong-1000 RoboSuite-default caches
    job_h = {"task": "HeatMug", "model_sha256": "G0", "max_steps": 0, "noise_seed": 42}
    assert is_valid_cached_rollout({"task": "HeatMug", "model_sha256": "G0", "max_steps": 300, "noise_seed": 42}, job_h) is False
    assert (
        is_valid_cached_rollout(
            {"task": "HeatMug", "model_sha256": "G0", "max_steps": 1000, "requested_max_steps": 0, "noise_seed": 42},
            job_h,
        )
        is False
    )
    assert (
        is_valid_cached_rollout(
            {"task": "HeatMug", "model_sha256": "G0", "max_steps": 1800, "requested_max_steps": 0, "noise_seed": 42},
            job_h,
        )
        is True
    )
    # Backward compatibility for fixed max_steps=300 caches without requested_max_steps
    job_300 = {"task": "TurnOffStove", "model_sha256": "G0", "max_steps": 300, "noise_seed": 42}
    assert is_valid_cached_rollout({"task": "TurnOffStove", "model_sha256": "G0", "max_steps": 300, "noise_seed": 42}, job_300) is True

    # Extended train_dev seeds (>=250, e.g. 21001) permitted while Dev-Val (30..49) & Hidden-Final (200..249) stay sealed
    assert_seed_in_split(21001, "train_dev")
    for sealed in (30, 49, 50, 99, 200, 249):
        with pytest.raises(ValueError, match="Seed firewall violation"):
            assert_seed_in_split(sealed, "train_dev")


def test_pass2_sft_audit_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rerun_02 Strict Replay discovery, shared-GPU isolation, dynamic TEACHER base masking, and defaults."""
    from autorescue.sft import (
        DEFAULT_MAX_T0_STEPS,
        DEFAULT_WISE_ALPHA_GRID,
        parse_gpu_slots,
    )
    from autorescue.sft.cache_builder import resolve_visible_gpu_ids
    from autorescue.sft.sanitizer import TEACHER_MASKED_BASE_DIMS, build_step_col_mask

    # 1. `discover_clean_bank_records` must scan `rerun_02/` when initial `episodes/` failed
    run_root = tmp_path / "round_r1"
    sid = "OpenCabinet_s007"
    bank_ep = run_root / "clean_bank" / sid
    bank_ep.mkdir(parents=True)
    np.savez(bank_ep / "trajectory.npz", actions=np.zeros((10, 12), dtype=np.float32))
    (bank_ep / "autorescue_v3_summary.json").write_text(
        json.dumps(
            {
                "task": "OpenCabinet",
                "seed": 7,
                "s0_step": 4,
                "teacher_trunk_steps": 6,
                "vla_handback_steps": 0,
                "total_exported_steps": 10,
            }
        ),
        encoding="utf-8",
    )
    ep_failed = run_root / "episodes" / sid
    ep_failed.mkdir(parents=True)
    (ep_failed / "result.json").write_text(
        json.dumps({"clean_banked": False, "strict_replay": {}}),
        encoding="utf-8",
    )
    # Without rerun_02 passing record, gate must still reject
    with pytest.raises(ValueError, match="failed Strict Replay gate"):
        discover_clean_bank_records([run_root / "clean_bank"])

    # Once rerun_02 has a passing Strict Replay record, discovery must succeed!
    rerun_ok = run_root / "rerun_02" / sid
    rerun_ok.mkdir(parents=True)
    (rerun_ok / "result.json").write_text(
        json.dumps(
            {
                "clean_banked": True,
                "strict_replay": {
                    "strict_replay_passed": True,
                    "final_success": True,
                    "max_abs_diff": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    recs = discover_clean_bank_records([run_root / "clean_bank"])
    assert len(recs) == 1 and recs[0]["source_id"] == sid

    # 2. Shared-GPU isolation: `resolve_visible_gpu_ids` & `parse_gpu_slots` honor CUDA_VISIBLE_DEVICES
    assert resolve_visible_gpu_ids({"CUDA_VISIBLE_DEVICES": "4,5"}) == [4, 5]
    assert resolve_visible_gpu_ids({"AUTORESCUE_EGL_DEVICES": "6", "CUDA_VISIBLE_DEVICES": "4,5"}) == [6]
    assert resolve_visible_gpu_ids({"CUDA_VISIBLE_DEVICES": ""}) == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    assert parse_gpu_slots("") == ((4, 8771), (5, 8772))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert parse_gpu_slots("") == ((0, 8771),)

    # 3. Dynamic base masking: masks stationary fixed-base TEACHER steps, preserves active `step_base()` steps!
    segs = np.array(["ROOT", "TEACHER", "TEACHER", "VLA"], dtype="<U8")
    raw_acts = np.zeros((4, 12), dtype=np.float32)
    raw_acts[:, 11] = -1.0
    raw_acts[2, 7] = 0.25  # step 2: active Teacher mobile-base motion (`step_base`)
    raw_acts[2, 11] = 1.0
    cm = build_step_col_mask(segs, action_dim=32, mask_teacher_base=True, raw_policy_actions=raw_acts)
    for d in TEACHER_MASKED_BASE_DIMS:
        assert cm[0, d] == 1.0  # ROOT preserved
        assert cm[1, d] == 0.0  # stationary TEACHER base masked
        assert cm[2, d] == 1.0  # active step_base() TEACHER step preserved!
        assert cm[3, d] == 1.0  # VLA preserved

    # 4. Safe long-horizon & WiSE-FT defaults
    assert DEFAULT_MAX_T0_STEPS == 0
    assert 0.50 in DEFAULT_WISE_ALPHA_GRID and 0.80 in DEFAULT_WISE_ALPHA_GRID


def test_zero_weight_ram_compaction() -> None:
    """Verify zero-weight frame compaction produces bit-identical batches while dropping failing-prefix RGB frames."""
    stats = _dummy_norm_stats()
    ep = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s008",
        task="TurnOffStove",
        seed=8,
        total_steps=120,
        s0_step=60,
        teacher_steps=60,
    )
    cfg = SFTConfig(
        data_mode="clean_trunk",
        batch_size=8,
        grad_accum_steps=1,
        cotrain_ratio=0.0,
        compact_stationary=False,
        lead_in_steps=16,
    )
    ds_pruned = AutoDaggerSFTDataset(episodes=[ep], norm_stats=stats, cfg=cfg, prune_zero_weight_frames=True)
    ds_full = AutoDaggerSFTDataset(episodes=[ep], norm_stats=stats, cfg=cfg, prune_zero_weight_frames=False)
    assert ds_pruned.episodes[0]["base_0_rgb"].shape[0] == 120 - (60 - 16)  # 44 unsampled prefix frames dropped!
    assert ds_full.episodes[0]["base_0_rgb"].shape[0] == 120
    assert ds_pruned.dataset_sha256 == ds_full.dataset_sha256
    o1, a1, m1 = ds_pruned.sample_batch(np.random.Generator(np.random.PCG64(777)))
    o2, a2, m2 = ds_full.sample_batch(np.random.Generator(np.random.PCG64(777)))
    assert np.array_equal(o1["image"]["base_0_rgb"], o2["image"]["base_0_rgb"])
    assert np.array_equal(a1, a2) and np.array_equal(m1, m2)


def test_data_parallel_device_selection_and_pmap_microbatch_stacking() -> None:
    """Verify AutoSFT v7 multi-GPU pmap divisor selection & exact microbatch stacking."""
    from autorescue.sft.jax_trainer import (
        select_data_parallel_device_count,
        stack_microbatches_for_pmap,
    )

    assert select_data_parallel_device_count(1, 16) == 1
    assert select_data_parallel_device_count(2, 16) == 2
    assert select_data_parallel_device_count(3, 16) == 2  # largest divisor of 16 <= 3
    assert select_data_parallel_device_count(4, 16) == 4
    assert select_data_parallel_device_count(3, 12) == 3
    assert select_data_parallel_device_count(4, 16, enable_pcgrad=True) == 1
    assert select_data_parallel_device_count(4, 16, disable_pmap=True) == 1

    # Generate 16 microbatches of micro_bsz=2 via sample_microbatches and stack for n_dp=4 (4 rounds x 4 GPUs)
    stats = _dummy_norm_stats()
    ep_r = _make_synthetic_episode(
        episode_uid="r0_TurnOffStove_s009", task="TurnOffStove", seed=9, total_steps=60, s0_step=10, teacher_steps=50
    )
    ep_c = _make_synthetic_episode(
        episode_uid="cot_0", task="TurnOffStove", seed=-1, total_steps=60, s0_step=0, teacher_steps=0, is_cotrain=True
    )
    cfg = SFTConfig(
        data_mode="clean_trunk",
        batch_size=32,
        grad_accum_steps=16,
        cotrain_ratio=0.25,
        compact_stationary=False,
    )
    ds = AutoDaggerSFTDataset(episodes=[ep_r, ep_c], norm_stats=stats, cfg=cfg)
    mbs = ds.sample_microbatches(np.random.Generator(np.random.PCG64(99)), batch_size=32, grad_accum_steps=16)
    assert len(mbs) == 16

    rounds_4 = stack_microbatches_for_pmap(mbs, n_dp=4)
    assert len(rounds_4) == 4
    for r_idx, (obs_r, act_r, mask_r) in enumerate(rounds_4):
        assert obs_r["image"]["base_0_rgb"].shape == (4, 2, 224, 224, 3)
        assert obs_r["state"].shape == (4, 2, 32)
        assert act_r.shape == (4, 2, 50, 32)
        assert mask_r.shape == (4, 2, 50, 32)
        for d in range(4):
            orig_obs, orig_act, orig_mask = mbs[r_idx * 4 + d]
            assert np.array_equal(act_r[d], orig_act)
            assert np.array_equal(mask_r[d], orig_mask)
            assert np.array_equal(obs_r["state"][d], orig_obs["state"])

    with pytest.raises(ValueError, match="multiple of n_dp"):
        stack_microbatches_for_pmap(mbs, n_dp=3)


def test_modality_wise_selective_supervision_and_firewall(tmp_path: Path) -> None:
    """Verify release fixes:
    1. `wise-bridge` CLI exposes `--alpha-lora / --alpha-act / --alpha-img` and `modality_specific_wise_merge.py`
       matches `interpolate_wise_lora_aware(alpha_lora=0.75, alpha_act=0.30, alpha_img=0.50)` bit-for-bit.
    2. `examples/hooks/selective_supervision.py` assigns 0% to ROOT / failing intVLA, 85% to teacher, 15% to finVLA,
       and normalizes each episode's total weight mass to 1.0 (uniform episode and uniform task mass).
    3. `eval-rollout` enforces `Dev-Val (30..79)` on `split="pretrain"` by default (blocking `0..29` unless
       `--allow-train-dev` is set) and `AutoDaggerSFTDataset` rejects `split="target"` / Dev-Val co-train leaks.
    """
    import importlib.util

    from autorescue.sft.config import SFTConfig
    from autorescue.sft.dataset import AutoDaggerSFTDataset
    from autorescue.sft.wise_ft import interpolate_wise_lora_aware

    repo_root = Path(__file__).resolve().parents[1]
    cli_path = repo_root / "scripts" / "run_autodagger_sft.py"
    spec = importlib.util.spec_from_file_location("run_autodagger_sft_audit_r2", cli_path)
    assert spec is not None and spec.loader is not None
    sft_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sft_cli)

    # 1. Modality-specific WiSE-FT CLI flags + reference merge hook
    parser = sft_cli.build_arg_parser()
    parsed_wise = parser.parse_args(
        [
            "wise-bridge",
            "--sft-npz",
            "dummy.npz",
            "--heldout-anchor-index",
            "anchor.json",
            "--out-dir",
            "out_wise",
            "--alphas",
            "0.50",
            "--alpha-lora",
            "0.75",
            "--alpha-act",
            "0.30",
            "--alpha-img",
            "0.50",
        ]
    )
    assert parsed_wise.alpha_lora == pytest.approx(0.75)
    assert parsed_wise.alpha_act == pytest.approx(0.30)
    assert parsed_wise.alpha_img == pytest.approx(0.50)

    merge_hook_path = repo_root / "examples" / "hooks" / "modality_specific_wise_merge.py"
    m_spec = importlib.util.spec_from_file_location("modality_wise_hook", merge_hook_path)
    assert m_spec is not None and m_spec.loader is not None
    m_mod = importlib.util.module_from_spec(m_spec)
    m_spec.loader.exec_module(m_mod)

    g0_flat = {
        "PaliGemma/img/kernel": np.ones((4, 4), dtype=np.float32) * 2.0,
        "PaliGemma/llm/layers/lora_a": np.zeros((4, 2), dtype=np.float32),
        "PaliGemma/llm/layers/lora_b": np.zeros((2, 4), dtype=np.float32),
        "PaliGemma/llm/layers/mlp_1/kernel": np.ones((4, 4), dtype=np.float32) * 10.0,
    }
    sft_flat = {
        "PaliGemma/img/kernel": np.ones((4, 4), dtype=np.float32) * 6.0,
        "PaliGemma/llm/layers/lora_a": np.ones((4, 2), dtype=np.float32) * 3.0,
        "PaliGemma/llm/layers/lora_b": np.ones((2, 4), dtype=np.float32) * 4.0,
        "PaliGemma/llm/layers/mlp_1/kernel": np.ones((4, 4), dtype=np.float32) * 20.0,
    }
    ref_blend = interpolate_wise_lora_aware(
        g0_flat, sft_flat, alpha_img=0.50, alpha_lora=0.75, alpha_act=0.30
    )
    hook_blend = m_mod.merge_fn(g0_flat, sft_flat, 0.50, {})
    for k in ref_blend:
        assert np.allclose(hook_blend[k], ref_blend[k])
    assert np.allclose(hook_blend["PaliGemma/llm/layers/lora_a"], 3.0)
    assert np.allclose(hook_blend["PaliGemma/llm/layers/lora_b"], 3.0)
    assert np.allclose(hook_blend["PaliGemma/llm/layers/mlp_1/kernel"], 13.0)

    # 2. selective_supervision hook matches paper specification (dynamic unit-mass per episode, zero magic constants)
    cp85_path = repo_root / "examples" / "hooks" / "selective_supervision.py"
    c_spec = importlib.util.spec_from_file_location("selective_supervision_hook", cp85_path)
    assert c_spec is not None and c_spec.loader is not None
    c_mod = importlib.util.module_from_spec(c_spec)
    c_spec.loader.exec_module(c_mod)

    steps = np.arange(200, dtype=np.int64)
    segs = ["ROOT"] * 40 + ["TEACHER"] * 40 + ["VLA"] * 60 + ["TEACHER"] * 20 + ["VLA"] * 40
    weights = c_mod.sample_weight_fn(
        steps,
        np.ones(200, dtype=np.float32),
        {
            "is_cotrain": False,
            "task": "CloseBlenderLid",
            "step_segments": segs,
            "s0_step": 40,
            "call_steps": (40, 140),
        },
    )
    assert float(np.sum(weights[:40])) == 0.0  # 0% ROOT
    assert float(np.sum(weights[92:140])) == 0.0  # 0% pre-call drift [t_call-48, t_call)
    teacher_mass = float(np.sum(weights[40:80]) + np.sum(weights[140:160]))
    vla_mass = float(np.sum(weights[80:140]) + np.sum(weights[160:200]))
    assert teacher_mass / (teacher_mass + vla_mass) == pytest.approx(0.85, abs=1e-3)
    assert float(np.sum(weights)) == pytest.approx(1.0, rel=1e-4)

    # Verify per-episode unit mass preserves exact uniform task balance across different episode lengths
    stats_bal = _dummy_norm_stats()
    ep_short = _make_synthetic_episode(
        episode_uid="short_ep", task="TurnOnMicrowave", seed=1, total_steps=80, s0_step=20, teacher_steps=40
    )
    ep_long = _make_synthetic_episode(
        episode_uid="long_ep", task="SnackSorting", seed=2, total_steps=200, s0_step=40, teacher_steps=120
    )
    ds_bal = AutoDaggerSFTDataset(
        episodes=[ep_short, ep_long],
        norm_stats=stats_bal,
        cfg=SFTConfig(
            round_id="r_bal",
            data_mode="clean_trunk",
            cotrain_count=0,
            cotrain_ratio=0.0,
            compact_stationary=False,
            sample_weight_hook_path=str(cp85_path),
        ),
    )
    w_short = float(ds_bal.rescue_pools["turnonmicrowave"]["task_weight"][0])
    w_long = float(ds_bal.rescue_pools["snacksorting"]["task_weight"][0])
    assert w_short == pytest.approx(1.0, rel=1e-3)
    assert w_long == pytest.approx(1.0, rel=1e-3)

    # 3. eval-rollout blocks Train-Dev seeds unless --allow-train-dev is set
    eval_args = parser.parse_args(
        [
            "eval-rollout",
            "--task",
            "CloseBlenderLid",
            "--split",
            "pretrain",
            "--start-seed",
            "0",
            "--num-seeds",
            "5",
            "--out-dir",
            str(tmp_path / "eval_out"),
        ]
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        sft_cli._cmd_eval_rollout(eval_args)

    # Dataset blocks split="target" and Dev-Val seeds even on training co-train records
    stats = _dummy_norm_stats()
    bad_target_cotrain = _make_synthetic_episode(
        episode_uid="cot_bad_target", task="CloseBlenderLid", seed=-1, is_cotrain=True
    )
    bad_target_cotrain["split"] = "target"
    with pytest.raises(ValueError, match="Seed firewall violation"):
        AutoDaggerSFTDataset(
            episodes=[
                _make_synthetic_episode(episode_uid="r0", task="CloseBlenderLid", seed=1),
                bad_target_cotrain,
            ],
            norm_stats=stats,
            cfg=SFTConfig(round_id="r_test", cotrain_count=0, compact_stationary=False),
        )
    bad_devval_cotrain = _make_synthetic_episode(
        episode_uid="cot_bad_devval", task="CloseBlenderLid", seed=35, is_cotrain=True
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        AutoDaggerSFTDataset(
            episodes=[
                _make_synthetic_episode(episode_uid="r0", task="CloseBlenderLid", seed=1),
                bad_devval_cotrain,
            ],
            norm_stats=stats,
            cfg=SFTConfig(round_id="r_test", cotrain_count=0, compact_stationary=False),
        )
