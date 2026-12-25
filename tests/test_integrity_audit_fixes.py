"""Regression tests for data firewall, eval cache binding, settled success, controller switch toggle, NSP, and CallHead bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autorescue.nodes.base import EffectiveTokenObserver
from autorescue.nodes.call_head import (
    CALLHEAD_BTASK_OPERATING_POINT,
    CALLHEAD_P4B_OPERATING_POINT,
    ensure_callhead12_on_path,
)
from autorescue.outer.wave_coach import _extract_coach_effective_tokens
from autorescue.sft import (
    SFTConfig,
    apply_nsp_projection_to_flat_params,
    assert_disjoint_anchor_records,
    assert_disjoint_dataset_keys,
    assert_seed_in_split,
    build_shd_episode_tensors,
    compute_base_ckpt_fingerprint,
    discover_clean_bank_records,
    is_valid_cached_rollout,
    load_autodagger_sft_dataset,
    parse_nsp_variant_specs,
    project_tensor_orthogonal,
    resolve_verified_episode_identity,
    synthesize_nsp_variants,
    tokenize_raw_one_episode,
    validate_heldout_anchor_records,
    write_training_manifest,
)


def _dummy_norm_stats() -> dict[str, Any]:
    return {
        "actions": {"mean": np.zeros((32,), dtype=np.float32), "std": np.ones((32,), dtype=np.float32)},
        "state": {"mean": np.zeros((16,), dtype=np.float32), "std": np.ones((16,), dtype=np.float32)},
    }


def _write_minimal_cached_npz(path: Path, t_len: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        base_0_rgb=np.zeros((t_len, 4, 4, 3), dtype=np.uint8),
        left_wrist_0_rgb=np.zeros((t_len, 4, 4, 3), dtype=np.uint8),
        right_wrist_0_rgb=np.zeros((t_len, 4, 4, 3), dtype=np.uint8),
        norm_state=np.zeros((t_len, 16), dtype=np.float32),
        tokenized_prompt=np.ones((t_len, 4), dtype=np.int32),
        tokenized_prompt_mask=np.ones((t_len, 4), dtype=np.bool_),
        raw_policy_actions=np.zeros((t_len, 12), dtype=np.float32),
        step_segments=np.array(["TEACHER"] * t_len),
        s0_step=np.array([0], dtype=np.int64),
    )
    return path


def test_dataset_firewall_blocks_target_split_and_cotrain_hidden_final(tmp_path: Path) -> None:
    npz_p = _write_minimal_cached_npz(tmp_path / "ep.npz")
    stats = _dummy_norm_stats()
    cfg = SFTConfig(batch_size=4, grad_accum_steps=1, cotrain_count=0)

    # 1. External rescue record explicitly marked split='target', seed=0 MUST be rejected
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[{"task": "CloseBlenderLid", "seed": 0, "split": "target", "npz_path": str(npz_p)}],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )

    # 2. Extra co-train record explicitly marked split='target', seed=0 MUST be rejected
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=SFTConfig(data_mode="cotrain_only", batch_size=4, grad_accum_steps=1, cotrain_count=0),
            extra_cotrain_records=[{"task": "CloseBlenderLid", "seed": 0, "split": "target", "npz_path": str(npz_p)}],
        )

    # 3. cotrain_cache_dir/cotrain_t0/index.json with split='target' or Hidden-Final seed 205 MUST be rejected
    cot_dir = tmp_path / "cot_cache"
    ct0 = cot_dir / "cotrain_t0"
    ct0.mkdir(parents=True)
    (ct0 / "index.json").write_text(
        json.dumps([{"task": "CloseBlenderLid", "branch_id": "CloseBlenderLid_s000", "split": "target", "success": True, "npz_path": str(npz_p)}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[],
            cotrain_cache_dir=cot_dir,
            norm_stats=stats,
            cfg=SFTConfig(data_mode="cotrain_only", batch_size=4, grad_accum_steps=1, cotrain_count=1),
        )

    (ct0 / "index.json").write_text(
        json.dumps([{"task": "CloseBlenderLid", "branch_id": "CloseBlenderLid_s205", "split": "pretrain", "success": True, "npz_path": str(npz_p)}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[],
            cotrain_cache_dir=cot_dir,
            norm_stats=stats,
            cfg=SFTConfig(data_mode="cotrain_only", batch_size=4, grad_accum_steps=1, cotrain_count=1),
        )

    # 4. External record missing a verifiable non-negative seed MUST be rejected
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[{"task": "CloseBlenderLid", "split": "pretrain", "npz_path": str(npz_p)}],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )

    # 5. Conflicting split metadata (index='pretrain' vs summary='target' or npz='target') MUST be rejected
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[
                {
                    "task": "CloseBlenderLid",
                    "seed": 1,
                    "split": "pretrain",
                    "summary_dict": {"split": "target"},
                    "npz_path": str(npz_p),
                }
            ],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )

    npz_target = tmp_path / "ep_target.npz"
    np.savez_compressed(
        npz_target,
        base_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        left_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        right_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        norm_state=np.zeros((8, 16), dtype=np.float32),
        tokenized_prompt=np.ones((8, 4), dtype=np.int32),
        tokenized_prompt_mask=np.ones((8, 4), dtype=np.bool_),
        raw_policy_actions=np.zeros((8, 12), dtype=np.float32),
        step_segments=np.array(["TEACHER"] * 8),
        s0_step=np.array([0], dtype=np.int64),
        split=np.array(["target"]),
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        load_autodagger_sft_dataset(
            rescue_records=[{"task": "CloseBlenderLid", "seed": 1, "split": "pretrain", "npz_path": str(npz_target)}],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )

    # 6. External record missing verifiable split MUST be rejected (never silently defaulted to pretrain)
    with pytest.raises(ValueError, match="missing verifiable environment split"):
        load_autodagger_sft_dataset(
            rescue_records=[{"task": "CloseBlenderLid", "seed": 1, "npz_path": str(npz_p)}],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )

    # 7. Conflicting multi-source seed metadata MUST be rejected
    with pytest.raises(ValueError, match="conflicting seed metadata"):
        load_autodagger_sft_dataset(
            rescue_records=[
                {
                    "task": "CloseBlenderLid",
                    "seed": 1,
                    "source_id": "CloseBlenderLid_s205",
                    "split": "pretrain",
                    "npz_path": str(npz_p),
                }
            ],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )

    npz_seed_mismatch = tmp_path / "ep_seed205.npz"
    np.savez_compressed(
        npz_seed_mismatch,
        base_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        left_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        right_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        norm_state=np.zeros((8, 16), dtype=np.float32),
        tokenized_prompt=np.ones((8, 4), dtype=np.int32),
        tokenized_prompt_mask=np.ones((8, 4), dtype=np.bool_),
        raw_policy_actions=np.zeros((8, 12), dtype=np.float32),
        step_segments=np.array(["TEACHER"] * 8),
        s0_step=np.array([0], dtype=np.int64),
        split=np.array(["pretrain"]),
        seed=np.int64(205),
    )
    with pytest.raises(ValueError, match="conflicting seed metadata"):
        load_autodagger_sft_dataset(
            rescue_records=[
                {"task": "CloseBlenderLid", "seed": 1, "split": "pretrain", "npz_path": str(npz_seed_mismatch)}
            ],
            cotrain_cache_dir=None,
            norm_stats=stats,
            cfg=cfg,
        )


def test_discover_clean_bank_fails_closed_when_replay_certificate_missing(tmp_path: Path) -> None:
    bank_dir = tmp_path / "run_missing_cert" / "clean_bank"
    ep = bank_dir / "CloseBlenderLid_s003"
    ep.mkdir(parents=True)
    np.savez_compressed(ep / "trajectory.npz", actions=np.zeros((10, 12), dtype=np.float32))
    (ep / "autorescue_v3_summary.json").write_text(
        json.dumps(
            {
                "task": "CloseBlenderLid",
                "seed": 3,
                "split": "pretrain",
                "s0_step": 2,
                "student_prefix_steps": 2,
                "teacher_trunk_steps": 8,
                "vla_handback_steps": 0,
                "total_exported_steps": 10,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing a Strict Replay certificate"):
        discover_clean_bank_records([bank_dir], require_strict_replay=True)

    recs = discover_clean_bank_records([bank_dir], require_strict_replay=False)
    assert len(recs) == 1
    assert recs[0]["split"] == "pretrain"


def test_hidden_final_target_seed_range_and_anchor_validation() -> None:
    assert_seed_in_split(0, "hidden_final", env_split="target")
    assert_seed_in_split(49, "hidden_final", env_split="target")
    with pytest.raises(ValueError, match="Seed firewall violation"):
        assert_seed_in_split(50, "hidden_final", env_split="target")
    assert_seed_in_split(50, "hidden_final", env_split="target", allow_extended_target_seeds=True)

    validate_heldout_anchor_records([{"task": "HeatMug", "seed": 105, "split": "pretrain"}])
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([])
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([{"task": "HeatMug", "seed": 105}])  # missing split
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([{"task": "HeatMug", "seed": 0, "split": "target"}])
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([{"task": "HeatMug", "seed": 45, "split": "pretrain"}])  # Dev-Val 30..79
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([{"task": "HeatMug", "seed": 85, "split": "pretrain"}])  # Indep-Rec 80..99
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([{"task": "HeatMug", "seed": 210, "split": "pretrain"}])
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records([{"task": "HeatMug", "split": "pretrain"}])
    with pytest.raises(ValueError, match="Seed firewall violation"):
        validate_heldout_anchor_records(
            [{"task": "HeatMug", "seed": 105, "split": "pretrain", "summary_dict": {"split": "target"}}]
        )
    with pytest.raises(ValueError, match="conflicting seed metadata"):
        validate_heldout_anchor_records(
            [{"task": "HeatMug", "seed": 105, "source_id": "HeatMug_s210", "split": "pretrain"}]
        )

    # Disjointness between training pool and held-out anchor pool MUST be enforced
    train_pool = [{"task": "HeatMug", "seed": 3, "split": "pretrain"}]
    disjoint_anchor = [{"task": "HeatMug", "seed": 105, "split": "pretrain"}]
    assert_disjoint_anchor_records(train_pool, disjoint_anchor)
    with pytest.raises(ValueError, match="overlaps the training pool"):
        assert_disjoint_anchor_records(train_pool, [{"task": "HeatMug", "seed": 3, "split": "pretrain"}])


def test_rollout_eval_cache_invalidates_when_base_ckpt_changes(tmp_path: Path) -> None:
    ckpt_a = tmp_path / "base_a"
    ckpt_b = tmp_path / "base_b"
    (ckpt_a / "params").mkdir(parents=True)
    (ckpt_b / "params").mkdir(parents=True)
    (ckpt_a / "params" / "weights.bin").write_bytes(b"base-weights-A")
    (ckpt_b / "params" / "weights.bin").write_bytes(b"base-weights-B")

    fp_a = compute_base_ckpt_fingerprint(ckpt_a)
    fp_b = compute_base_ckpt_fingerprint(ckpt_b)
    assert fp_a != fp_b

    cached_from_a = {
        "task": "CloseBlenderLid",
        "model_sha256": "G0",
        "base_ckpt_sha256": fp_a,
        "requested_max_steps": 300,
        "max_steps": 300,
        "noise_seed": 123,
    }
    job_a = {"task": "CloseBlenderLid", "model_sha256": "G0", "base_ckpt_sha256": fp_a, "max_steps": 300, "noise_seed": 123}
    job_b = {"task": "CloseBlenderLid", "model_sha256": "G0", "base_ckpt_sha256": fp_b, "max_steps": 300, "noise_seed": 123}

    assert is_valid_cached_rollout(cached_from_a, job_a) is True
    assert is_valid_cached_rollout(cached_from_a, job_b) is False

    # Mutating weights inside ckpt_a also invalidates the cache
    (ckpt_a / "params" / "weights.bin").write_bytes(b"base-weights-A-mutated")
    fp_a_mut = compute_base_ckpt_fingerprint(ckpt_a)
    assert fp_a_mut != fp_a
    assert is_valid_cached_rollout(cached_from_a, {**job_a, "base_ckpt_sha256": fp_a_mut}) is False

    # Legacy cached JSON missing `base_ckpt_sha256` or `settled_success_steps` MUST be rejected
    legacy_missing_base = {
        "task": "CloseBlenderLid",
        "model_sha256": "G0",
        "requested_max_steps": 300,
        "max_steps": 300,
        "noise_seed": 123,
    }
    assert is_valid_cached_rollout(legacy_missing_base, job_a) is False
    assert is_valid_cached_rollout(cached_from_a, {**job_a, "settled_success_steps": 15}) is False
    assert is_valid_cached_rollout({**cached_from_a, "settled_success_steps": 15}, {**job_a, "settled_success_steps": 15}) is True

    # Episode identity mismatch (task / split / seed) MUST invalidate cached rollout
    full_cached = {**cached_from_a, "settled_success_steps": 15, "split": "pretrain", "seed": 30, "kind": "t0", "fork_id": "t0"}
    full_job = {**job_a, "settled_success_steps": 15, "split": "pretrain", "seed": 30, "kind": "t0", "fork_id": "t0"}
    assert is_valid_cached_rollout(full_cached, full_job) is True
    assert is_valid_cached_rollout(full_cached, {**full_job, "split": "target"}) is False
    assert is_valid_cached_rollout(full_cached, {**full_job, "seed": 31}) is False
    assert is_valid_cached_rollout(full_cached, {**full_job, "task": "HeatMug"}) is False

    # Corrupt/null/non-integer/non-mapping cache fields MUST return False cleanly
    assert is_valid_cached_rollout({**full_cached, "settled_success_steps": None}, full_job) is False
    assert is_valid_cached_rollout({**full_cached, "noise_seed": None}, full_job) is False
    assert is_valid_cached_rollout({**full_cached, "seed": "not_an_int"}, full_job) is False
    assert is_valid_cached_rollout({**full_cached, "seed": 30.5}, full_job) is False
    assert is_valid_cached_rollout({**full_cached, "noise_seed": float("inf")}, full_job) is False
    assert is_valid_cached_rollout(["not", "a", "mapping"], full_job) is False  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("succ_pattern", "expected_any", "expected_final"),
    [
        ([False] * 19 + [True], True, False),             # final-frame-only transient success
        ([False] * 6 + [True] * 14, True, False),         # 14 consecutive frames (< 15)
        ([False] * 5 + [True] * 15, True, True),          # exact 15 consecutive frames
        ([True] * 10 + [False] + [True] * 10, True, False),  # 10 pass, 1 fail, 10 pass (reset)
    ],
)
def test_rollout_eval_requires_settled_15_consecutive_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    succ_pattern: list[bool],
    expected_any: bool,
    expected_final: bool,
) -> None:
    from types import SimpleNamespace

    from autodagger.integrations import openpi as openpi_mod
    from autorescue.core import sim_io
    from autorescue.sft import rollout_eval

    class _PatternBackend:
        def __init__(self, pattern: list[bool]) -> None:
            self.pattern = pattern
            self.env = SimpleNamespace(horizon=len(pattern))
            self.steps = 0

        def observe(self) -> Any:
            return SimpleNamespace(metadata={"image_origin": "top_left"})

        def step(self, action: Any) -> None:
            self.steps += 1

        def verify(self) -> bool:
            idx = self.steps - 1
            return bool(self.pattern[idx]) if 0 <= idx < len(self.pattern) else False

        def close(self) -> None:
            pass

    class _FakeClient:
        def infer(self, req: dict[str, Any]) -> dict[str, Any]:
            return {"actions": np.zeros((50, 12), dtype=np.float32)}

        def close(self) -> None:
            pass

    monkeypatch.setattr(sim_io, "configure_sim_environment", lambda *a, **kw: None)
    monkeypatch.setattr(sim_io, "ensure_upstream_autodagger_on_path", lambda: None)
    monkeypatch.setattr(sim_io, "create_fresh_eval_backend", lambda **kw: _PatternBackend(succ_pattern))
    monkeypatch.setattr(sim_io, "open_pi05_client", lambda port: _FakeClient())
    monkeypatch.setattr(openpi_mod, "robocasa_policy_input", lambda obs: {"observation/state": np.zeros(16)})
    monkeypatch.setattr(openpi_mod, "panda_omron_action", lambda env, pred, clip_continuous=True: (np.zeros(12), None))

    out_json = tmp_path / f"eval_rec_{len(succ_pattern)}_{int(expected_final)}.json"
    rec = rollout_eval._eval_one_rollout_job(
        {
            "job_id": "t0_s0",
            "kind": "t0",
            "task": "CloseBlenderLid",
            "split": "pretrain",
            "seed": 30,
            "fork_id": "t0",
            "noise_seed": 42,
            "max_steps": len(succ_pattern),
            "port": 8771,
            "egl_device_id": 0,
            "model_sha256": "G0",
            "base_ckpt_sha256": "fp_test",
            "out_json": str(out_json),
        }
    )
    assert rec["any_step_success"] is expected_any
    assert rec["success"] is expected_final
    assert rec["base_ckpt_sha256"] == "fp_test"
    assert rec["settled_success_steps"] == 15


def test_sanitizer_controller_switch_truncation_toggle() -> None:
    t_len = 24
    raw_acts = np.zeros((t_len, 12), dtype=np.float32)
    # Large arm jump at step 12 (TEACHER -> VLA handover) and same jump at step 18 (within VLA)
    raw_acts[12:, 0] = 4.0
    raw_acts[18:, 0] = 0.0
    norm_state = np.zeros((t_len, 16), dtype=np.float32)
    segs = np.array(["TEACHER"] * 12 + ["VLA"] * 12)
    act_mean = np.zeros((12,), dtype=np.float32)
    act_std = np.ones((12,), dtype=np.float32)
    st_mean = np.zeros((16,), dtype=np.float32)
    st_std = np.ones((16,), dtype=np.float32)

    # Default: protects handover at step 12, truncates non-boundary jump at step 18
    cfg_default = SFTConfig(action_horizon=8, truncate_at_controller_switches=False)
    out_def = build_shd_episode_tensors(
        raw_policy_actions=raw_acts,
        norm_state=norm_state,
        act_mean12=act_mean,
        act_std12=act_std,
        state_mean16=st_mean,
        state_std16=st_std,
        is_cotrain=False,
        cfg=cfg_default,
        step_segments_override=segs,
    )
    # Chunk starting at step 10 crosses step 12 (offset 2) smoothly -> mask=1.0
    assert float(out_def.loss_masks[10, 2, 0]) == 1.0
    # Chunk starting at step 16 hits non-boundary jump at step 18 (offset 2) -> truncated to 0.0
    assert float(out_def.loss_masks[16, 1, 0]) == 1.0
    assert float(out_def.loss_masks[16, 2, 0]) == 0.0

    # Strict switch truncation: truncates right at step 12 switch
    cfg_trunc = SFTConfig(action_horizon=8, truncate_at_controller_switches=True)
    out_tr = build_shd_episode_tensors(
        raw_policy_actions=raw_acts,
        norm_state=norm_state,
        act_mean12=act_mean,
        act_std12=act_std,
        state_mean16=st_mean,
        state_std16=st_std,
        is_cotrain=False,
        cfg=cfg_trunc,
        step_segments_override=segs,
    )
    assert float(out_tr.loss_masks[10, 1, 0]) == 1.0
    assert float(out_tr.loss_masks[10, 2, 0]) == 0.0

    # Smooth-action trajectory with controller switch at step 12: strict mode still truncates right at switch
    smooth_acts = np.zeros((t_len, 12), dtype=np.float32)
    out_smooth_def = build_shd_episode_tensors(
        raw_policy_actions=smooth_acts,
        norm_state=norm_state,
        act_mean12=act_mean,
        act_std12=act_std,
        state_mean16=st_mean,
        state_std16=st_std,
        is_cotrain=False,
        cfg=cfg_default,
        step_segments_override=segs,
    )
    out_smooth_tr = build_shd_episode_tensors(
        raw_policy_actions=smooth_acts,
        norm_state=norm_state,
        act_mean12=act_mean,
        act_std12=act_std,
        state_mean16=st_mean,
        state_std16=st_std,
        is_cotrain=False,
        cfg=cfg_trunc,
        step_segments_override=segs,
    )
    assert float(out_smooth_def.loss_masks[10, 2, 0]) == 1.0
    assert float(out_smooth_tr.loss_masks[10, 1, 0]) == 1.0
    assert float(out_smooth_tr.loss_masks[10, 2, 0]) == 0.0


def test_nsp_orthogonal_projection_and_lora_scaling() -> None:
    rng = np.random.default_rng(7)
    d_in, d_out = 12, 10
    # Rank-2 prior gradient subspace
    u_true, _ = np.linalg.qr(rng.standard_normal((d_in, 2)))
    v_true, _ = np.linalg.qr(rng.standard_normal((d_out, 2)))
    grads = [
        (u_true @ rng.standard_normal((2, 2)) @ v_true.T).astype(np.float32)
        for _ in range(6)
    ]
    dw = rng.standard_normal((d_in, d_out)).astype(np.float32)

    dw_perp, ratio = project_tensor_orthogonal(dw, grads, null_rank=2)
    assert 0.0 < ratio < 1.0
    # Orthogonal to both left and right prior-sensitive subspaces
    assert float(np.max(np.abs(u_true.T @ dw_perp))) < 1e-5
    assert float(np.max(np.abs(dw_perp @ v_true))) < 1e-5

    # Full flat param synthesis checks AE scaling and LoRA lora_b scaling
    w0 = rng.standard_normal((d_in, d_out)).astype(np.float32)
    la = rng.standard_normal((8, 4)).astype(np.float32)
    lb = rng.standard_normal((4, 8)).astype(np.float32)
    g0_flat = {"action_expert/proj/kernel": w0, "vlm/lora_a": la, "vlm/lora_b": np.zeros_like(lb)}
    sft_flat = {"action_expert/proj/kernel": w0 + dw, "vlm/lora_a": la * 2.0, "vlm/lora_b": lb}
    nsp_flat, mean_r = apply_nsp_projection_to_flat_params(
        g0_flat,
        sft_flat,
        {"action_expert/proj/kernel": grads},
        null_rank=2,
        gamma_ae=0.70,
        alpha_lora=0.75,
    )
    assert 0.0 < mean_r < 1.0
    np.testing.assert_allclose(nsp_flat["action_expert/proj/kernel"], w0 + 0.70 * dw_perp, atol=1e-5)
    np.testing.assert_allclose(nsp_flat["vlm/lora_a"], la * 2.0, atol=1e-6)
    np.testing.assert_allclose(nsp_flat["vlm/lora_b"], 0.75 * lb, atol=1e-6)

    parsed = parse_nsp_variant_specs(["NSP_r16:16:0.70:0.75"])
    assert parsed == [("NSP_r16", 16, 0.70, 0.75)]
    with pytest.raises(ValueError, match="Duplicate NSP variant name"):
        parse_nsp_variant_specs(["dup:16:0.70:0.75", "dup:8:0.50:0.50"])
    with pytest.raises(ValueError, match="must be finite"):
        parse_nsp_variant_specs(["bad:16:nan:0.75"])
    with pytest.raises(ValueError, match="num_batches must be > 0"):
        synthesize_nsp_variants(
            "dummy.npz",
            heldout_anchor_records=[{"task": "HeatMug", "seed": 105, "split": "pretrain"}],
            out_dir="dummy_out",
            num_batches=0,
        )

    # Verify default NSP anchor SFTConfig (batch_size=8, grad_accum_steps=1) constructs cleanly
    anchor_cfg = SFTConfig(
        round_id="nsp_prior_anchor",
        data_mode="cotrain_only",
        cotrain_count=0,
        batch_size=8,
        grad_accum_steps=1,
        compact_stationary=False,
    )
    assert anchor_cfg.batch_size == 8 and anchor_cfg.grad_accum_steps == 1

    # Verify 3D multi-slice orthogonal projection with DISTINCT subspaces per slice
    u_true2, _ = np.linalg.qr(rng.standard_normal((d_in, 2)))
    v_true2, _ = np.linalg.qr(rng.standard_normal((d_out, 2)))
    grads2 = [
        (u_true2 @ rng.standard_normal((2, 2)) @ v_true2.T).astype(np.float32)
        for _ in range(6)
    ]
    dw_3d = rng.standard_normal((2, d_in, d_out)).astype(np.float32)
    grads_3d = [np.stack([g1, g2], axis=0) for g1, g2 in zip(grads, grads2, strict=True)]
    dw_perp_3d, ratio_3d = project_tensor_orthogonal(dw_3d, grads_3d, null_rank=2)
    assert dw_perp_3d.shape == (2, d_in, d_out)
    assert 0.0 < ratio_3d < 1.0
    assert float(np.max(np.abs(u_true.T @ dw_perp_3d[0]))) < 1e-5
    assert float(np.max(np.abs(dw_perp_3d[0] @ v_true))) < 1e-5
    assert float(np.max(np.abs(u_true2.T @ dw_perp_3d[1]))) < 1e-5
    assert float(np.max(np.abs(dw_perp_3d[1] @ v_true2))) < 1e-5


def test_callhead_gold8_p4b_btask_train12_and_runtime_lifecycle() -> None:
    import importlib
    import sys
    from types import SimpleNamespace

    from autorescue.nodes.call_head import CallHead12Runtime

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Round 2 strict Gold-8 CallHead (zero retention tasks)
    p4b_root = ensure_callhead12_on_path(CALLHEAD_P4B_OPERATING_POINT)
    p4b_cfg = json.loads((p4b_root / "weights" / "config.json").read_text(encoding="utf-8"))
    assert sorted(p4b_cfg["tasks"]) == ["adjheat", "cbl", "csm", "heatmug", "ppdc", "snack", "tom", "tos"]
    assert p4b_cfg.get("aux_tasks") == []
    for ret_short in ("oc", "sbs", "restock", "prepcoffee"):
        assert ret_short not in p4b_cfg["tasks"]
        assert all(not c.startswith(f"{ret_short}/") for c in p4b_cfg["cells"])
    assert len(list((p4b_root / "weights").glob("member-*.pt"))) == 15

    # 2. H2 4-task transfer CallHead
    bt_root = ensure_callhead12_on_path(CALLHEAD_BTASK_OPERATING_POINT)
    bt_cfg = json.loads((bt_root / "weights" / "config.json").read_text(encoding="utf-8"))
    assert sorted(bt_cfg["tasks"]) == ["cfridge", "kettle", "ppctc", "steam"]
    assert len(list((bt_root / "weights").glob("member-*.pt"))) == 15

    # 3. CallHead training modules import cleanly (both package and script paths) & Normalizer.fit works
    ch_dir = str(repo_root / "callhead")
    ch_model_dir = str(repo_root / "callhead" / "model")
    for p_str in (ch_dir, ch_model_dir):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)
    spec_mod = importlib.import_module("stagehead.spec")
    spec12_mod = importlib.import_module("stagehead.spec12")
    importlib.import_module("stagehead.data12")
    importlib.import_module("stagehead.metrics12")
    enc_mod = importlib.import_module("callhead.encoder")
    assert hasattr(enc_mod, "CAMERA_KEYS") and hasattr(enc_mod, "_verify_checkpoint")
    assert "oc" in spec12_mod.TARGET and "od" in spec12_mod.AUX
    norm = spec_mod.Normalizer()
    norm.fit("x", np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    assert np.allclose(norm.apply("x", np.array([[2.0, 3.0]], dtype=np.float32)), 0.0, atol=1e-4)
    assert (repo_root / "callhead" / "stagehead" / "train12.py").is_file()

    # 4. Runtime adapter lifecycle with real EpisodePolicy and synthetic tracker/head (p4b-l2)
    from callhead_p4b import EpisodePolicy as P4bEpisodePolicy

    p4b_seen_shapes: list[tuple[int, ...]] = []

    class _FakeP4bHead:
        config = {"cfg": {"vis": "mean"}}

        def score(self, obs_payload, context, measure, t, h, entered, deadline):
            p4b_seen_shapes.append(tuple(np.asarray(obs_payload["siglip_features"]).shape))
            return {"risk": 0.99, "risk_std": 0.01}

    p4b_route = [{"stage_index": 0, "op_index": 0, "op_key": "0", "stage_key": "0:GRASP", "primitive": "GRASP"}]
    p4b_rt = CallHead12Runtime.__new__(CallHead12Runtime)
    p4b_rt.operating_point = CALLHEAD_P4B_OPERATING_POINT
    p4b_rt._is_p4b = True
    p4b_rt._is_btask = True
    p4b_rt.task = "CloseBlenderLid"
    p4b_rt.head = _FakeP4bHead()
    p4b_rt.policy = P4bEpisodePolicy("CloseBlenderLid", p4b_route, p4b_rt.head)
    p4b_rt.short_task = str(p4b_rt.policy.task)
    p4b_rt.tables = {**p4b_rt.policy.tables, "route": p4b_route}
    p4b_rt.horizon = int(p4b_rt.tables["H"])
    p4b_rt.rules = p4b_rt.policy.rules
    p4b_rt.head_enabled = True
    p4b_rt._btask_exec_chunk = 16
    p4b_rt._btask_threshold = float(p4b_rt.policy.work["theta"])
    p4b_rt._p4b_min_n = int(p4b_rt.policy.work.get("n", 1))
    p4b_rt._head_cadence_anchor_t = 0
    p4b_rt.last_measure = {}
    p4b_rt.last_tracker_out = {}
    p4b_rt.last_risk = None
    p4b_rt.decision_scores = 0
    p4b_rt.step_count = 0
    p4b_rt.tracker = SimpleNamespace(
        measure=lambda env: {
            "env_success": False,
            "0__held": 0.0,
            "0__placed": 0.0,
            "0__resting": 1.0,
            "0__grip_touch": 0.0,
            "0__on_src": 1.0,
            "0__obj_x": 0.0,
            "0__obj_y": 0.0,
            "0__obj_z": 0.9,
            "0__target_dist": 0.25,
        },
        step=lambda x: {
            "stage": 0,
            "stage_index": 0,
            "op_index": 0,
            "op_stage": [0],
            "op_completed": [False],
            "done": False,
            "events": [],
        },
    )
    grid_fp16 = np.ones((3, 16, 2048), dtype=np.float16)
    p4b_rt.on_step(0, None)
    dec0 = p4b_rt.on_decision(0, {"observation/state": np.zeros(16)}, grid_fp16, np.zeros((16, 12)), {})
    assert p4b_seen_shapes == [(3, 2048)], "p4b-l2 must average [3,16,2048] grid to [3,2048] mean"
    assert dec0["above_run"] == 1
    assert dec0["call"] == (p4b_rt._p4b_min_n <= 1)
    # Snapshot BEFORE advancing contiguously through steps 1..16, mutate state, restore, and replay deterministically
    snap = p4b_rt.snapshot_state()
    for step_t in range(1, 17):
        p4b_rt.on_step(step_t, None)
    dec1 = p4b_rt.on_decision(16, {"observation/state": np.zeros(16)}, grid_fp16, np.zeros((16, 12)), {})
    if p4b_rt._p4b_min_n >= 2:
        assert dec1["above_run"] == 2 and dec1["call"] is True
    p4b_rt.restore_state(snap)
    assert int(p4b_rt.policy.above) == 1
    for step_t in range(1, 17):
        p4b_rt.on_step(step_t, None)
    dec1_replay = p4b_rt.on_decision(16, {"observation/state": np.zeros(16)}, grid_fp16, np.zeros((16, 12)), {})
    assert dec1_replay["above_run"] == dec1["above_run"] and dec1_replay["call"] == dec1["call"]
    assert p4b_rt.current_stage_summary()["stage_key"] == "0:GRASP"

    # 5. Runtime adapter lifecycle with real EpisodePolicy and synthetic tracker/head (b-task-v19)
    from callhead_b_task import EpisodePolicy as BTaskEpisodePolicy

    bt_seen_shapes: list[tuple[int, ...]] = []

    class _FakeBTaskHead:
        config = {"cfg": {"vis": "grid"}}

        def score(self, obs_payload, context, measure, t, h, entered, deadline):
            bt_seen_shapes.append(tuple(np.asarray(obs_payload["siglip_features"]).shape))
            return {"risk": 0.99, "risk_std": 0.01}

    bt_route = [{"stage_index": 0, "op_index": 0, "op_key": "0", "stage_key": "0:GRASP", "primitive": "GRASP"}]
    bt_rt = CallHead12Runtime.__new__(CallHead12Runtime)
    bt_rt.operating_point = CALLHEAD_BTASK_OPERATING_POINT
    bt_rt._is_p4b = False
    bt_rt._is_btask = True
    bt_rt.task = "CloseFridge"
    bt_rt.head = _FakeBTaskHead()
    bt_rt.policy = BTaskEpisodePolicy("CloseFridge", bt_route, bt_rt.head)
    bt_rt.short_task = str(bt_rt.policy.task)
    bt_rt.tables = {**bt_rt.policy.tables, "route": bt_route}
    bt_rt.horizon = int(bt_rt.tables["H"])
    bt_rt.rules = bt_rt.policy.rules
    bt_rt.head_enabled = True
    bt_rt._btask_exec_chunk = 16
    bt_rt._btask_threshold = 0.85
    bt_rt._p4b_min_n = 1
    bt_rt._head_cadence_anchor_t = 0
    bt_rt.last_measure = {}
    bt_rt.last_tracker_out = {}
    bt_rt.last_risk = None
    bt_rt.decision_scores = 0
    bt_rt.step_count = 0
    bt_rt.tracker = SimpleNamespace(
        measure=lambda env: {"env_success": False, "0__held": 0.0},
        step=lambda x: {
            "stage": 0,
            "stage_index": 0,
            "op_index": 0,
            "op_stage": [0],
            "op_completed": [False],
            "done": False,
            "events": [],
        },
    )
    bt_rt.on_step(0, None)
    bt_snap = bt_rt.snapshot_state()
    dec_bt = bt_rt.on_decision(0, {"observation/state": np.zeros(16)}, grid_fp16, np.zeros((16, 12)), {})
    assert bt_seen_shapes == [(3, 16, 2048)], "b-task-v19 must pass [3,16,2048] spatial grid unchanged"
    assert dec_bt["call"] is True and dec_bt["reason"] == "head"
    assert bt_rt.policy.first_call == 0
    bt_rt.restore_state(bt_snap)
    assert bt_rt.policy.first_call is None
    dec_bt_replay = bt_rt.on_decision(0, {"observation/state": np.zeros(16)}, grid_fp16, np.zeros((16, 12)), {})
    assert dec_bt_replay["call"] == dec_bt["call"] and dec_bt_replay["reason"] == dec_bt["reason"]
    assert bt_rt.current_stage_summary()["stage_key"] == "0:GRASP"


def test_worker_and_coach_effective_token_weights_match(tmp_path: Path) -> None:
    obs = EffectiveTokenObserver(tmp_path / "tok", max_effective_tokens=1_000_000)
    obs.observe_usage(
        {
            "total": {
                "totalTokens": 100_000,
                "inputTokens": 90_000,
                "cachedInputTokens": 40_000,
                "outputTokens": 10_000,
            }
        }
    )
    coach_eff = _extract_coach_effective_tokens(
        {
            "usage": {
                "total": {
                    "inputTokens": 90_000,
                    "cachedInputTokens": 40_000,
                    "outputTokens": 10_000,
                }
            }
        }
    )
    expected = 50_000 + int(round(0.1 * 40_000)) + 3 * 10_000
    assert obs.effective_tokens == expected
    assert coach_eff == expected


def test_callhead_train12_subprocess_gold8_smoke(tmp_path: Path) -> None:
    """End-to-end subprocess verification of `callhead/stagehead/train12.py` with Gold-8 exclusion (requires torch)."""
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    repo_root = Path(__file__).resolve().parents[1]
    train_script = repo_root / "callhead" / "stagehead" / "train12.py"

    snap = tmp_path / "snap"
    snap.mkdir()
    rows = []
    for split in ("train", "val"):
        for t_short, stage, sk in [
            ("cbl", "GRASP", "0:GRASP"),
            ("tom", "PRESS", "0:PRESS"),
            ("oc", "GRASP", "0:GRASP"),
            ("od", "GRASP", "0:GRASP"),
        ]:
            for idx in range(4):
                rows.append(
                    {
                        "sample_id": f"{split}_{t_short}_{idx}",
                        "split": split,
                        "task_short": t_short,
                        "stage": stage,
                        "stage_key": sk,
                        "source": "new12",
                        "op_index": 0,
                        "n_ops": 1,
                        "scene_seed": idx,
                    }
                )
    (snap / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    n = len(rows)
    np.savez(
        snap / "table.npz",
        sample_id=np.array([r["sample_id"] for r in rows]),
        op_index=np.zeros(n, dtype=np.int64),
        n_ops=np.ones(n, dtype=np.int64),
        ops_done=np.zeros(n, dtype=np.int64),
        m=np.full(n, 8, dtype=np.int64),
        k=np.array([i % 9 for i in range(n)], dtype=np.int64),
        step=np.full(n, 16, dtype=np.int64),
        H=np.full(n, 500, dtype=np.int64),
        stage_entered_at=np.zeros(n, dtype=np.int64),
        deadline_step=np.full(n, 200, dtype=np.int64),
        stage_budget=np.full(n, 184.0, dtype=np.float32),
        B=np.full(n, 200.0, dtype=np.float32),
        state=np.zeros((n, 16), dtype=np.float32),
        queue=np.zeros((n, 16, 12), dtype=np.float32),
        mask=np.ones((n, 16), dtype=np.float32),
        meas=np.zeros((n, 2), dtype=np.float32),
        meas_names=np.array(["0__held", "0__grip_touch"]),
        raw=np.zeros((n, 1), dtype=np.float32),
        raw_names=np.array(["robot0_gripper_qpos[0]"]),
    )

    out_root = tmp_path / "train_root"
    cmd = [
        sys.executable,
        str(train_script),
        "--snapshot",
        str(snap.resolve()),
        "--name",
        "gold8_smoke",
        "--exclude-tasks",
        "oc",
        "sbs",
        "restock",
        "prepcoffee",
        "od",
        "ppcd",
        "ppcm",
        "cserve",
        "--vis",
        "none",
        "--members",
        "1",
        "--epochs",
        "2",
        "--batch",
        "4",
        "--device",
        "cpu",
    ]
    subprocess.run(cmd, env={**os.environ, "CALLHEAD12_TRAIN_ROOT": str(out_root)}, check=True)
    run_dir = out_root / "runs" / "gold8_smoke"
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    expected_gold8 = ["ppdc", "tom", "csm", "tos", "cbl", "heatmug", "snack", "adjheat"]
    assert cfg["tasks"] == expected_gold8
    assert cfg["target_tasks"] == expected_gold8
    assert cfg["aux_tasks"] == []
    assert cfg["observed_train_tasks"] == ["tom", "cbl"]
    assert cfg["train_rows_by_task"] == {"tom": 4, "cbl": 4}
    assert (run_dir / "member-0.pt").is_file()

    ch_stagehead = str(repo_root / "callhead" / "stagehead")
    if ch_stagehead not in sys.path:
        sys.path.insert(0, ch_stagehead)
    from model import Cfg, StageHead

    m = StageHead(Cfg(**cfg["cfg"]))
    m.load_state_dict(torch.load(run_dir / "member-0.pt", map_location="cpu", weights_only=True))


def test_tokenize_rejects_unknown_split_on_create_and_reuse(tmp_path: Path) -> None:
    """F1: Materialization MUST reject unknown split on both fresh creation and existing cache reuse."""
    raw_npz = tmp_path / "r0_HeatMug_s001.raw.npz"
    out_npz = tmp_path / "r0_HeatMug_s001.npz"
    sum_json = tmp_path / "summary.json"
    sum_json.write_text(
        json.dumps({"task": "HeatMug", "seed": 1, "s0_step": 0, "total_exported_steps": 4}),
        encoding="utf-8",
    )
    np.savez_compressed(
        raw_npz,
        obs_image=np.zeros((4, 8, 8, 3), dtype=np.uint8),
        obs_wrist_image=np.zeros((4, 8, 8, 3), dtype=np.uint8),
        obs_right_image=np.zeros((4, 8, 8, 3), dtype=np.uint8),
        obs_state=np.zeros((4, 16), dtype=np.float32),
        prompt=np.asarray("heat mug"),
        raw_policy_actions=np.zeros((4, 12), dtype=np.float32),
        step_segments=np.asarray(["TEACHER"] * 4, dtype="<U8"),
        s0_step=np.int32(0),
        call_steps=np.asarray([0], dtype=np.int32),
        handback_steps=np.asarray([], dtype=np.int32),
    )

    def _fake_transform(inp: dict[str, Any]) -> dict[str, Any]:
        return {
            "image": {
                "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                "right_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
            },
            "state": np.zeros((32,), dtype=np.float32),
            "tokenized_prompt": np.ones((200,), dtype=np.int32),
            "tokenized_prompt_mask": np.ones((200,), dtype=np.bool_),
        }

    base_job = {
        "episode_uid": "r0_HeatMug_s001",
        "round_index": 0,
        "source_id": "HeatMug_s001",
        "task": "HeatMug",
        "seed": 1,
        "raw_npz": str(raw_npz),
        "out_npz": str(out_npz),
        "summary_json": str(sum_json),
        "ckpt_dir": str(tmp_path),
        "overwrite": True,
        "keep_raw_replay": True,
    }
    # 1. Fresh creation without split MUST fail
    with pytest.raises(ValueError, match="missing verifiable environment split"):
        tokenize_raw_one_episode(base_job, step_transform_override=_fake_transform)
    assert not out_npz.exists()

    # 2. Reuse of an existing NPZ lacking split MUST also fail
    _write_minimal_cached_npz(out_npz, t_len=4)
    with pytest.raises(ValueError, match="missing verifiable environment split"):
        tokenize_raw_one_episode({**base_job, "overwrite": False}, step_transform_override=_fake_transform)

    # 3. With explicit split='pretrain', fresh creation succeeds and writes verifiable metadata
    rec = tokenize_raw_one_episode({**base_job, "split": "pretrain"}, step_transform_override=_fake_transform)
    assert rec["split"] == "pretrain"
    with np.load(out_npz, allow_pickle=False) as d_out:
        assert str(d_out["split"][0]) == "pretrain"
        assert int(d_out["seed"]) == 1


def test_identity_rejects_missing_or_conflicting_task() -> None:
    """F2: Missing task, ID/task mismatch, or non-integer float seeds MUST be rejected."""
    with pytest.raises(ValueError, match="missing verifiable task"):
        resolve_verified_episode_identity({"task": "", "split": "pretrain", "seed": 105})
    with pytest.raises(ValueError, match="conflicting task metadata"):
        resolve_verified_episode_identity(
            {"task": "CloseBlenderLid", "source_id": "HeatMug_s003", "seed": 3, "split": "pretrain"}
        )
    with pytest.raises(ValueError, match="non-integer float seed"):
        resolve_verified_episode_identity({"task": "HeatMug", "seed": 3.5, "split": "pretrain"})
    # Round-prefixed episode_uid matching task succeeds
    assert resolve_verified_episode_identity(
        {"task": "TurnOffStove", "episode_uid": "r0_TurnOffStove_s001", "seed": 1, "split": "pretrain"}
    ) == ("turnoffstove", "pretrain", 1)


def test_anchor_disjointness_uses_materialized_identity(tmp_path: Path) -> None:
    """F2+F3: Index omitting task while NPZ holds task='HeatMug' still catches exact overlap via materialized keys."""
    npz_p = tmp_path / "ep_shared.npz"
    np.savez_compressed(
        npz_p,
        base_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        left_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        right_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
        norm_state=np.zeros((8, 16), dtype=np.float32),
        tokenized_prompt=np.ones((8, 4), dtype=np.int32),
        tokenized_prompt_mask=np.ones((8, 4), dtype=np.bool_),
        raw_policy_actions=np.zeros((8, 12), dtype=np.float32),
        step_segments=np.array(["TEACHER"] * 8),
        s0_step=np.array([0], dtype=np.int64),
        task=np.array(["HeatMug"]),
        split=np.array(["pretrain"]),
        seed=np.int64(105),
    )
    stats = _dummy_norm_stats()
    train_ds = load_autodagger_sft_dataset(
        rescue_records=[{"task": "HeatMug", "split": "pretrain", "seed": 105, "npz_path": str(npz_p)}],
        cotrain_cache_dir=None,
        norm_stats=stats,
        cfg=SFTConfig(cotrain_ratio=0.0, batch_size=2, grad_accum_steps=1, compact_stationary=False),
    )
    anchor_ds = load_autodagger_sft_dataset(
        rescue_records=[],
        cotrain_cache_dir=None,
        norm_stats=stats,
        cfg=SFTConfig(data_mode="cotrain_only", cotrain_count=0, batch_size=2, grad_accum_steps=1, compact_stationary=False),
        extra_cotrain_records=[{"task": "", "split": "pretrain", "seed": 105, "npz_path": str(npz_p)}],
    )
    assert train_ds.verified_episode_keys == [("heatmug", "pretrain", 105)]
    assert anchor_ds.verified_episode_keys == [("heatmug", "pretrain", 105)]
    with pytest.raises(ValueError, match="overlaps the training pool"):
        assert_disjoint_dataset_keys(train_ds.verified_episode_keys, anchor_ds.verified_episode_keys)


def test_training_manifest_includes_directory_cotrain(tmp_path: Path) -> None:
    """F3: Directory-loaded `cotrain_t0` and `cotrain_robocasa_pretrain40` MUST appear in `training_manifest.json`."""
    stats = _dummy_norm_stats()
    r_npz = _write_minimal_cached_npz(tmp_path / "rec.npz")
    ct0_npz = _write_minimal_cached_npz(tmp_path / "ct0.npz")
    rc40_npz = _write_minimal_cached_npz(tmp_path / "rc40.npz")

    cot_root = tmp_path / "cot_dir"
    (cot_root / "cotrain_t0").mkdir(parents=True)
    (cot_root / "cotrain_robocasa_pretrain40").mkdir(parents=True)
    (cot_root / "cotrain_t0" / "index.json").write_text(
        json.dumps([{"task": "HeatMug", "branch_id": "HeatMug_s105", "split": "pretrain", "success": True, "npz_path": str(ct0_npz)}]),
        encoding="utf-8",
    )
    (cot_root / "cotrain_robocasa_pretrain40" / "index.json").write_text(
        json.dumps([{"task": "SnackSorting", "branch_id": "SnackSorting_s106", "split": "pretrain", "npz_path": str(rc40_npz)}]),
        encoding="utf-8",
    )

    ds = load_autodagger_sft_dataset(
        rescue_records=[{"task": "CloseBlenderLid", "seed": 1, "split": "pretrain", "npz_path": str(r_npz)}],
        cotrain_cache_dir=cot_root,
        norm_stats=stats,
        cfg=SFTConfig(cotrain_count=2, cotrain_ratio=0.5, batch_size=2, grad_accum_steps=1, compact_stationary=False),
    )
    m_path = write_training_manifest(ds, tmp_path / "out_dir", round_id="r_dir_cotrain")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    keys = {tuple(k) for k in manifest["training_episode_keys"]}
    assert ("closeblenderlid", "pretrain", 1) in keys
    assert ("heatmug", "pretrain", 105) in keys
    assert ("snacksorting", "pretrain", 106) in keys
    with pytest.raises(ValueError, match="overlaps the training pool"):
        assert_disjoint_dataset_keys(ds.verified_episode_keys, [("heatmug", "pretrain", 105)])


def test_training_manifest_matches_selected_subset(tmp_path: Path) -> None:
    """F3: `training_manifest.json` MUST reflect task filters / `subset_limit`, excluding unselected rescue episodes."""
    stats = _dummy_norm_stats()
    npz_a = _write_minimal_cached_npz(tmp_path / "a.npz")
    npz_b = _write_minimal_cached_npz(tmp_path / "b.npz")
    ds = load_autodagger_sft_dataset(
        rescue_records=[
            {"task": "CloseBlenderLid", "seed": 1, "split": "pretrain", "npz_path": str(npz_a)},
            {"task": "HeatMug", "seed": 2, "split": "pretrain", "npz_path": str(npz_b)},
        ],
        cotrain_cache_dir=None,
        norm_stats=stats,
        cfg=SFTConfig(
            cotrain_ratio=0.0,
            batch_size=2,
            grad_accum_steps=1,
            compact_stationary=False,
            rescue_tasks_include=("CloseBlenderLid",),
        ),
    )
    m_path = write_training_manifest(ds, tmp_path / "out_sub", round_id="r_sub")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["training_episode_keys"] == [["closeblenderlid", "pretrain", 1]]
    assert manifest["task_episode_counts"] == {"closeblenderlid": 1}


def test_wise_nsp_reject_missing_or_empty_manifest(tmp_path: Path) -> None:
    """F4: `wise-bridge` and `nsp-proj` MUST fail closed on missing/empty training manifest unless explicitly opted out."""
    import importlib.util

    cli_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autodagger_sft.py"
    spec = importlib.util.spec_from_file_location("run_autodagger_sft_cli_f4", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    sft_npz = tmp_path / "step_002400.npz"
    sft_npz.write_bytes(b"")
    anchor_idx = tmp_path / "anchor_index.json"
    anchor_idx.write_text(
        json.dumps({"records": [{"task": "HeatMug", "seed": 105, "split": "pretrain", "npz_path": "a.npz"}]}),
        encoding="utf-8",
    )
    parser = cli_mod.build_arg_parser()

    # 1. Auto-discovered manifest missing -> MUST fail for both wise-bridge and nsp-proj
    wise_args = parser.parse_args(
        ["wise-bridge", "--sft-npz", str(sft_npz), "--heldout-anchor-index", str(anchor_idx), "--out-dir", str(tmp_path / "w")]
    )
    with pytest.raises(FileNotFoundError, match="training_manifest.json not found"):
        cli_mod._cmd_wise_bridge(wise_args)

    nsp_args = parser.parse_args(
        ["nsp-proj", "--sft-npz", str(sft_npz), "--heldout-anchor-index", str(anchor_idx), "--out-dir", str(tmp_path / "n")]
    )
    with pytest.raises(FileNotFoundError, match="training_manifest.json not found"):
        cli_mod._cmd_nsp_proj(nsp_args)

    # 2. Explicit --training-manifest pointing to missing file -> MUST fail even with --allow-unverified-manifest
    with pytest.raises(FileNotFoundError, match="explicit --training-manifest not found"):
        cli_mod._load_forbidden_training_keys(sft_npz, tmp_path / "nope.json", allow_unverified=True)

    # 3. Present manifest with empty training_episode_keys -> MUST fail
    empty_manifest = tmp_path / "training_manifest.json"
    empty_manifest.write_text(json.dumps({"training_episode_keys": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing a non-empty 'training_episode_keys'"):
        cli_mod._cmd_wise_bridge(wise_args)
    with pytest.raises(ValueError, match="missing a non-empty 'training_episode_keys'"):
        cli_mod._cmd_nsp_proj(nsp_args)

    # 4. Valid manifest containing overlapping anchor key -> rejected before GPU execution
    empty_manifest.write_text(
        json.dumps({"training_episode_keys": [["heatmug", "pretrain", 105]]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="overlaps the training pool"):
        cli_mod._cmd_wise_bridge(wise_args)
    with pytest.raises(ValueError, match="overlaps the training pool"):
        cli_mod._cmd_nsp_proj(nsp_args)


def test_callhead_data12_excludes_tasks_before_loading_visual_features(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R3+R4: `data12.load` skips excluded tasks BEFORE loading SigLIP feature files & raises ValueError on bad shape."""
    import importlib
    import sys

    ch_dir = str(Path(__file__).resolve().parents[1] / "callhead")
    if ch_dir not in sys.path:
        sys.path.insert(0, ch_dir)
    data12 = importlib.import_module("stagehead.data12")

    snap = tmp_path / "snap_vis"
    snap.mkdir()
    rows = [
        {"sample_id": "s_cbl", "split": "train", "task_short": "cbl", "stage": "GRASP", "stage_key": "0:GRASP", "source": "new12", "op_index": 0, "n_ops": 1},
        {"sample_id": "s_oc", "split": "train", "task_short": "oc", "stage": "GRASP", "stage_key": "0:GRASP", "source": "new12", "op_index": 0, "n_ops": 1},
    ]
    (snap / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.savez(
        snap / "table.npz",
        sample_id=np.array(["s_cbl", "s_oc"]),
        op_index=np.zeros(2, dtype=np.int64),
        n_ops=np.ones(2, dtype=np.int64),
        ops_done=np.zeros(2, dtype=np.int64),
        m=np.full(2, 8, dtype=np.int64),
        k=np.array([4, 2], dtype=np.int64),
        step=np.full(2, 16, dtype=np.int64),
        H=np.full(2, 500, dtype=np.int64),
        stage_entered_at=np.zeros(2, dtype=np.int64),
        deadline_step=np.full(2, 200, dtype=np.int64),
        stage_budget=np.full(2, 184.0, dtype=np.float32),
        B=np.full(2, 200.0, dtype=np.float32),
        state=np.zeros((2, 16), dtype=np.float32),
        queue=np.zeros((2, 16, 12), dtype=np.float32),
        mask=np.ones((2, 16), dtype=np.float32),
        meas=np.zeros((2, 1), dtype=np.float32),
        meas_names=np.array(["0__held"]),
        raw=np.zeros((2, 1), dtype=np.float32),
        raw_names=np.array(["robot0_gripper_qpos[0]"]),
    )
    feat_dir = tmp_path / "feats"
    feat_dir.mkdir()
    # Provide visual feature ONLY for Gold-8 `s_cbl` (NOT for excluded retention task `s_oc`)
    np.savez(feat_dir / "siglip-part-0.npz", sample_ids=np.array(["s_cbl"]), mean=np.zeros((1, 3, 2048), dtype=np.float16))
    monkeypatch.setattr(data12, "FEATURE_DIRS", (feat_dir,))

    loaded = data12.load(str(snap), vis="mean", exclude_tasks=("oc",))
    assert loaded["sample_id"].tolist() == ["s_cbl"]
    assert loaded["vis"].shape == (1, 3, 2048)

    # Bad feature shape raises explicit ValueError (not AssertionError)
    bad_dir = tmp_path / "bad_feats"
    bad_dir.mkdir()
    np.savez(bad_dir / "siglip-part-0.npz", sample_ids=np.array(["s_cbl"]), mean=np.zeros((1, 2, 2048), dtype=np.float16))
    with pytest.raises(ValueError, match="Bad mean feature shape"):
        data12.load_features(["s_cbl"], "mean", feat_dirs=(bad_dir,))


def test_task_filter_uses_materialized_task_identity(tmp_path: Path) -> None:
    """F3-final: Missing index `task=''` with NPZ `task='HeatMug'` MUST still be excluded by task filters & manifest."""
    stats = _dummy_norm_stats()
    npz_cbl = tmp_path / "ep_cbl.npz"
    npz_hm = tmp_path / "ep_hm.npz"
    for p_out, tk_name, sd_val in ((npz_cbl, "CloseBlenderLid", 1), (npz_hm, "HeatMug", 105)):
        np.savez_compressed(
            p_out,
            base_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
            left_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
            right_wrist_0_rgb=np.zeros((8, 4, 4, 3), dtype=np.uint8),
            norm_state=np.zeros((8, 16), dtype=np.float32),
            tokenized_prompt=np.ones((8, 4), dtype=np.int32),
            tokenized_prompt_mask=np.ones((8, 4), dtype=np.bool_),
            raw_policy_actions=np.zeros((8, 12), dtype=np.float32),
            step_segments=np.array(["TEACHER"] * 8),
            s0_step=np.array([0], dtype=np.int64),
            task=np.array([tk_name]),
            split=np.array(["pretrain"]),
            seed=np.int64(sd_val),
        )

    # 1. cotrain_task_filter MUST exclude `task=""` index record whose NPZ is `HeatMug`
    ds_cot = load_autodagger_sft_dataset(
        rescue_records=[{"task": "CloseBlenderLid", "split": "pretrain", "seed": 1, "npz_path": str(npz_cbl)}],
        cotrain_cache_dir=None,
        norm_stats=stats,
        cfg=SFTConfig(cotrain_ratio=0.5, batch_size=2, grad_accum_steps=1, compact_stationary=False),
        extra_cotrain_records=[
            {"task": "CloseBlenderLid", "split": "pretrain", "seed": 1, "npz_path": str(npz_cbl)},
            {"task": "", "split": "pretrain", "seed": 105, "npz_path": str(npz_hm)},
        ],
        cotrain_task_filter={"closeblenderlid"},
    )
    assert ds_cot.verified_episode_keys == [("closeblenderlid", "pretrain", 1)]
    m_path = write_training_manifest(ds_cot, tmp_path / "m_cot", round_id="r_f3")
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    assert m_data["training_episode_keys"] == [["closeblenderlid", "pretrain", 1]]

    # 2. rescue_tasks_exclude / rescue_tasks_include MUST also resolve materialized task before filtering
    ds_rec = load_autodagger_sft_dataset(
        rescue_records=[
            {"task": "CloseBlenderLid", "split": "pretrain", "seed": 1, "npz_path": str(npz_cbl)},
            {"task": "", "split": "pretrain", "seed": 105, "npz_path": str(npz_hm)},
        ],
        cotrain_cache_dir=None,
        norm_stats=stats,
        cfg=SFTConfig(
            cotrain_ratio=0.0,
            batch_size=2,
            grad_accum_steps=1,
            compact_stationary=False,
            rescue_tasks_exclude=("HeatMug",),
        ),
    )
    assert ds_rec.verified_episode_keys == [("closeblenderlid", "pretrain", 1)]


@pytest.mark.parametrize(
    "bad_key",
    [
        [None, "pretrain", 105],
        ["HeatMug", None, 105],
        ["HeatMug", "target", 1],
        ["HeatMug", "pretrain", True],
        ["HeatMug", "pretrain", 105.9],
        ["HeatMug", "pretrain", 205],
    ],
)
def test_wise_nsp_reject_invalid_manifest_identities(tmp_path: Path, bad_key: list[Any]) -> None:
    """F4-final: Corrupt/non-pretrain/bool/float/forbidden-seed manifest keys MUST be rejected by wise-bridge and nsp-proj."""
    import importlib.util

    cli_path = Path(__file__).resolve().parents[1] / "scripts" / "run_autodagger_sft.py"
    spec = importlib.util.spec_from_file_location("run_autodagger_sft_cli_f4_final", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    sft_npz = tmp_path / "step_002400.npz"
    sft_npz.write_bytes(b"")
    (tmp_path / "training_manifest.json").write_text(
        json.dumps({"schema": "autodagger_training_manifest_v1", "training_episode_keys": [bad_key]}),
        encoding="utf-8",
    )
    anchor_idx = tmp_path / "anchor_index.json"
    anchor_idx.write_text(
        json.dumps({"records": [{"task": "HeatMug", "seed": 105, "split": "pretrain", "npz_path": "a.npz"}]}),
        encoding="utf-8",
    )
    parser = cli_mod.build_arg_parser()

    wise_args = parser.parse_args(
        ["wise-bridge", "--sft-npz", str(sft_npz), "--heldout-anchor-index", str(anchor_idx), "--out-dir", str(tmp_path / "w")]
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        cli_mod._cmd_wise_bridge(wise_args)

    nsp_args = parser.parse_args(
        ["nsp-proj", "--sft-npz", str(sft_npz), "--heldout-anchor-index", str(anchor_idx), "--out-dir", str(tmp_path / "n")]
    )
    with pytest.raises(ValueError, match="Seed firewall violation"):
        cli_mod._cmd_nsp_proj(nsp_args)
