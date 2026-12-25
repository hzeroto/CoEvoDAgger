"""Prior-Anchored Null-Space Projection (NSP) for OpenPI pi0.5 post-training.

Given base `G0` weights `theta_0`, fine-tuned weights `theta_sft`, and held-out prior
anchor trajectories `D_prior^val` (strictly `split="pretrain"` outside Hidden-Final
seeds `200..249`), computes per-batch prior Flow-Matching gradients `G^(1..M)` on the
Action Expert weights, extracts the top-k left/right prior-sensitive subspaces
`(U_k, V_k)` via exact Gram eigendecomposition, and projects `Delta_W = W_sft - W_0`
onto their orthogonal complement:

    Delta_W_perp = (I - U_k U_k^T) Delta_W (I - V_k V_k^T)
    W_NSP = W_0 + gamma_ae * Delta_W_perp

VLM Gemma-2B LoRA `lora_b` factors are optionally scaled by `alpha_lora` while
keeping `lora_a` unchanged (exact rank-r bilinear scaling).
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .cache_builder import DEFAULT_CKPT_DIR
from .config import (
    ACTION_DIM,
    ACTION_EXPERT_PATH_REGEX,
    ACTION_HORIZON,
    PROMPT_MAX_TOKENS,
    SFTConfig,
    assert_seed_in_split,
)
from .dataset import (
    assert_disjoint_dataset_keys,
    load_autodagger_sft_dataset,
    resolve_verified_episode_identity,
)
from .jax_trainer import (
    DEFAULT_OPENPI_DATA_HOME,
    compute_masked_flow_loss_jax,
    infer_vlm_lora_rank_from_flat,
    load_flat_trainable_dict_npz,
    override_openpi_vlm_lora_rank,
    save_flat_trainable_dict_npz,
)
from .wise_ft import zero_lora_b_in_flat_params


def validate_heldout_anchor_records(
    records: Sequence[Mapping[str, Any]],
    *,
    forbidden_keys: set[tuple[str, str, int]] | None = None,
) -> list[tuple[str, str, int]]:
    """Fail-closed validation of held-out anchor records.

    Enforces explicit `split='pretrain'`, consistent non-negative `seed` inside the pretrain
    non-evaluation pool (rejecting Dev-Val `30..79`, Indep-Recovery `80..99`, Hidden-Final `200..249`,
    and OOD `split!='pretrain'`), and optional disjointness from `forbidden_keys`.
    """
    if not records:
        raise ValueError("Seed firewall violation: heldout_anchor_records must contain at least one record")
    verified: list[tuple[str, str, int]] = []
    for rec in records:
        raw_sum = rec.get("summary_dict") if isinstance(rec.get("summary_dict"), Mapping) else None
        if raw_sum is None and rec.get("summary_json") and Path(str(rec["summary_json"])).is_file():
            raw_sum = json.loads(Path(str(rec["summary_json"])).read_text(encoding="utf-8"))
        task_k, ep_split, s_int = resolve_verified_episode_identity(
            rec,
            summary_obj=raw_sum,
            require_explicit_split=True,
            require_seed=True,
        )
        assert_seed_in_split(s_int, "train_dev", env_split=ep_split)
        key = (task_k, ep_split, s_int)
        if forbidden_keys and key in forbidden_keys:
            raise ValueError(
                f"Seed firewall violation: held-out anchor {key!r} overlaps the training pool"
            )
        verified.append(key)
    return verified


def assert_disjoint_anchor_records(
    training_records: Sequence[Mapping[str, Any]],
    anchor_records: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, str, int]], list[tuple[str, str, int]]]:
    """Verify training & anchor identities and reject any `(task, split, seed)` overlap."""
    train_keys: list[tuple[str, str, int]] = []
    for rec in training_records:
        raw_sum = rec.get("summary_dict") if isinstance(rec.get("summary_dict"), Mapping) else None
        if raw_sum is None and rec.get("summary_json") and Path(str(rec["summary_json"])).is_file():
            raw_sum = json.loads(Path(str(rec["summary_json"])).read_text(encoding="utf-8"))
        t_k, sp, sd = resolve_verified_episode_identity(
            rec,
            summary_obj=raw_sum,
            require_explicit_split=True,
            require_seed=True,
        )
        assert_seed_in_split(sd, "train_dev", env_split=sp)
        train_keys.append((t_k, sp, sd))
    anchor_keys = validate_heldout_anchor_records(anchor_records, forbidden_keys=set(train_keys))
    return train_keys, anchor_keys


def _top_k_eigvecs_sym(mat_np: np.ndarray, k: int) -> np.ndarray | None:
    """Extract top-k orthonormal eigenvectors of a symmetric Gram matrix."""
    d = int(mat_np.shape[0])
    k_eff = min(int(k), d - 1) if d > 1 else 0
    if k_eff <= 0:
        return None
    try:
        import jax.numpy as jnp

        m_j = jnp.asarray(mat_np, dtype=jnp.float32)
        sym = 0.5 * (m_j + m_j.T)
        evals_j, evecs_j = jnp.linalg.eigh(sym)
        evals = np.asarray(evals_j, dtype=np.float32)
        top_idx = np.argsort(evals)[::-1][:k_eff]
        top_vals = evals[top_idx]
        keep = top_vals > 1e-7 * max(1.0, float(top_vals[0]) if len(top_vals) else 1.0)
        if not np.any(keep):
            return None
        return np.asarray(evecs_j[:, top_idx[keep]], dtype=np.float32)
    except Exception:
        sym = 0.5 * (np.asarray(mat_np, dtype=np.float32) + np.asarray(mat_np, dtype=np.float32).T)
        evals, evecs = np.linalg.eigh(sym)
        idx = np.argsort(evals)[::-1][:k_eff]
        top_vals = evals[idx]
        keep = top_vals > 1e-7 * max(1.0, float(top_vals[0]) if len(top_vals) else 1.0)
        if not np.any(keep):
            return None
        return evecs[:, idx[keep]].astype(np.float32)


def project_tensor_orthogonal(
    delta: np.ndarray,
    grad_list: Sequence[np.ndarray],
    null_rank: int,
    *,
    subspace_cache: dict[tuple[int, int], tuple[list[np.ndarray | None], list[np.ndarray | None]]] | None = None,
) -> tuple[np.ndarray, float]:
    """Project `delta` onto the orthogonal complement of top-`null_rank` left/right prior gradient subspaces."""
    delta_f = np.asarray(delta, dtype=np.float32)
    orig_norm = float(np.linalg.norm(delta_f))
    if orig_norm < 1e-12 or int(null_rank) <= 0 or not grad_list:
        return delta_f.copy(), 1.0

    if delta_f.ndim == 1:
        g_mean = np.mean([np.asarray(g, dtype=np.float32) for g in grad_list], axis=0)
        gn = float(np.linalg.norm(g_mean))
        if gn < 1e-12:
            return delta_f.copy(), 1.0
        u = g_mean / gn
        proj = delta_f - float(np.dot(delta_f, u)) * u
        return proj.astype(np.float32), float(np.linalg.norm(proj)) / orig_norm

    batch_shape = delta_f.shape[:-2]
    d_in, d_out = int(delta_f.shape[-2]), int(delta_f.shape[-1])
    n_slices = int(np.prod(batch_shape)) if batch_shape else 1
    d_mat = delta_f.reshape(n_slices, d_in, d_out)

    cache_key = (id(grad_list), int(null_rank))
    if subspace_cache is not None and cache_key in subspace_cache:
        u_list, v_list = subspace_cache[cache_key]
    else:
        g_stack = np.stack(
            [np.asarray(g, dtype=np.float32).reshape(n_slices, d_in, d_out) for g in grad_list],
            axis=0,
        )
        u_list = []
        v_list = []
        try:
            import jax.numpy as jnp

            for s in range(n_slices):
                gs = jnp.asarray(g_stack[:, s, :, :], dtype=jnp.float32)
                s_left = jnp.einsum("mij,mkj->ik", gs, gs)
                s_right = jnp.einsum("mij,mik->jk", gs, gs)
                u_list.append(_top_k_eigvecs_sym(s_left, int(null_rank)))
                v_list.append(_top_k_eigvecs_sym(s_right, int(null_rank)))
        except Exception:
            u_list = []
            v_list = []
            for s in range(n_slices):
                gs = g_stack[:, s, :, :].astype(np.float32)
                s_left = np.einsum("mij,mkj->ik", gs, gs)
                s_right = np.einsum("mij,mik->jk", gs, gs)
                u_list.append(_top_k_eigvecs_sym(s_left, int(null_rank)))
                v_list.append(_top_k_eigvecs_sym(s_right, int(null_rank)))
        if subspace_cache is not None:
            subspace_cache[cache_key] = (u_list, v_list)

    out = np.empty_like(d_mat)
    for s in range(n_slices):
        p = d_mat[s]
        u_k = u_list[s]
        v_k = v_list[s]
        if u_k is not None:
            p = p - u_k @ (u_k.T @ p)
        if v_k is not None:
            p = p - (p @ v_k) @ v_k.T
        out[s] = p

    proj_full = out.reshape(delta_f.shape)
    return proj_full.astype(np.float32), float(np.linalg.norm(proj_full)) / orig_norm


def apply_nsp_projection_to_flat_params(
    g0_full_flat: Mapping[str, np.ndarray],
    sft_flat: Mapping[str, np.ndarray],
    grad_bank: Mapping[str, Sequence[np.ndarray]],
    *,
    null_rank: int = 16,
    gamma_ae: float = 0.70,
    alpha_lora: float = 0.75,
    subspace_cache: dict[tuple[int, int], tuple[list[np.ndarray | None], list[np.ndarray | None]]] | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Pure-NumPy NSP synthesis across Action Expert (`W_0 + gamma_ae * Delta_W_perp`) and VLM LoRA (`alpha_lora`)."""
    ae_keys = sorted(k for k in sft_flat if "lora" not in k)
    lora_keys = sorted(k for k in sft_flat if "lora" in k)

    nsp_flat: dict[str, np.ndarray] = {}
    ratios: list[float] = []
    for k in ae_keys:
        w0 = np.asarray(g0_full_flat[k], dtype=np.float32)
        dw = np.asarray(sft_flat[k], dtype=np.float32) - w0
        dw_perp, ratio = project_tensor_orthogonal(
            dw,
            grad_bank.get(k, ()),
            int(null_rank),
            subspace_cache=subspace_cache,
        )
        ratios.append(float(ratio))
        nsp_flat[k] = (w0 + float(gamma_ae) * dw_perp).astype(np.float32)

    for k in lora_keys:
        arr = np.asarray(sft_flat[k], dtype=np.float32)
        nsp_flat[k] = (float(alpha_lora) * arr).astype(np.float32) if k.endswith("lora_b") else arr.copy()

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    return nsp_flat, mean_ratio


def parse_nsp_variant_specs(variants: Sequence[str]) -> list[tuple[str, int, float, float]]:
    """Parse `NAME:NULL_RANK:GAMMA_AE:ALPHA_LORA` variant specifications."""
    parsed: list[tuple[str, int, float, float]] = []
    seen_names: set[str] = set()
    for raw in variants:
        parts = str(raw).split(":")
        if len(parts) != 4:
            raise ValueError(
                f"Invalid NSP variant spec {raw!r}; expected NAME:NULL_RANK:GAMMA_AE:ALPHA_LORA"
            )
        name, r_str, g_str, al_str = parts
        clean_name = name.strip()
        if not clean_name or "/" in clean_name or "\\" in clean_name:
            raise ValueError(f"Invalid NSP variant name {clean_name!r}")
        if clean_name in seen_names:
            raise ValueError(f"Duplicate NSP variant name {clean_name!r}")
        seen_names.add(clean_name)
        r_val = int(r_str)
        g_val = float(g_str)
        al_val = float(al_str)
        if r_val < 0:
            raise ValueError(f"null_rank must be >= 0, got {r_val}")
        if not (np.isfinite(g_val) and np.isfinite(al_val)):
            raise ValueError(f"gamma_ae and alpha_lora must be finite, got {g_val}, {al_val}")
        parsed.append((clean_name, r_val, g_val, al_val))
    if not parsed:
        raise ValueError("variants must contain at least one NSP variant specification")
    return parsed


def synthesize_nsp_variants(
    sft_npz_path: str | Path,
    *,
    heldout_anchor_records: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    variants: Sequence[str] = ("NSP_r16_g70_L75:16:0.70:0.75",),
    num_batches: int = 16,
    batch_size: int = 8,
    seed: int = 20261203,
    forbidden_training_keys: set[tuple[str, str, int]] | None = None,
) -> dict[str, Any]:
    """Compute prior-anchor gradients at `G0` and emit NSP-projected delta `.npz` checkpoints."""
    if int(num_batches) <= 0:
        raise ValueError(f"num_batches must be > 0, got {num_batches}")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    validate_heldout_anchor_records(heldout_anchor_records, forbidden_keys=forbidden_training_keys)
    parsed_variants = parse_nsp_variant_specs(variants)

    os.environ.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import flax.nnx as nnx
    import flax.traverse_util as traverse_util
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import nnx_utils, normalize
    from openpi.training import weight_loaders

    t0 = time.monotonic()
    sft_path = Path(sft_npz_path)
    ckpt_path = Path(ckpt_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sft_flat = load_flat_trainable_dict_npz(sft_path, dtype=np.float32, allowed_path_regex=None)
    lora_rank = infer_vlm_lora_rank_from_flat(sft_flat, default=16)
    ae_keys = sorted(k for k in sft_flat if "lora" not in k)

    pi0_cfg = Pi0Config(
        pi05=True,
        action_dim=ACTION_DIM,
        action_horizon=ACTION_HORIZON,
        max_token_len=PROMPT_MAX_TOKENS,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m",
    )
    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev), override_openpi_vlm_lora_rank(lora_rank):
        init_model = pi0_cfg.create(jax.random.key(0))
        graphdef, init_st = nnx.split(init_model)
        merged_pure = weight_loaders.CheckpointWeightLoader(str(ckpt_path / "params")).load(
            init_st.to_pure_dict()
        )
        g0_full_flat = zero_lora_b_in_flat_params(traverse_util.flatten_dict(merged_pure, sep="/"))
        del merged_pure, init_model

    norm_stats = normalize.load(ckpt_path / "assets")
    heldout_ds = load_autodagger_sft_dataset(
        rescue_records=[],
        cotrain_cache_dir=None,
        norm_stats=norm_stats,
        cfg=SFTConfig(
            round_id="nsp_prior_anchor",
            data_mode="cotrain_only",
            cotrain_count=0,
            batch_size=int(batch_size),
            grad_accum_steps=1,
            compact_stationary=False,
        ),
        extra_cotrain_records=list(heldout_anchor_records),
    )
    if forbidden_training_keys:
        assert_disjoint_dataset_keys(forbidden_training_keys, heldout_ds.verified_episode_keys)

    non_cpu = [d for d in jax.devices() if d.platform != "cpu"]
    dev = non_cpu[0] if non_cpu else cpu_dev

    anchor_batches = []
    for bi in range(int(num_batches)):
        obs_d, act_np, mask_np = heldout_ds.build_fixed_cotrain_anchor_batch(
            batch_size=int(batch_size), seed=int(seed) + bi * 97
        )
        obs_jax = model_lib.Observation(
            images={k: jax.device_put(jnp.asarray(v, dtype=jnp.float32), dev) for k, v in obs_d["image"].items()},
            image_masks={k: jax.device_put(jnp.asarray(v, dtype=jnp.bool_), dev) for k, v in obs_d["image_mask"].items()},
            state=jax.device_put(jnp.asarray(obs_d["state"], dtype=jnp.float32), dev),
            tokenized_prompt=jax.device_put(jnp.asarray(obs_d["tokenized_prompt"], dtype=jnp.int32), dev),
            tokenized_prompt_mask=jax.device_put(jnp.asarray(obs_d["tokenized_prompt_mask"], dtype=jnp.bool_), dev),
        )
        anchor_batches.append(
            (
                obs_jax,
                jax.device_put(jnp.asarray(act_np, dtype=jnp.float32), dev),
                jax.device_put(jnp.asarray(mask_np, dtype=jnp.float32), dev),
            )
        )
    del heldout_ds
    gc.collect()

    action_expert_filter = nnx.All(nnx.Param, nnx_utils.PathRegex(ACTION_EXPERT_PATH_REGEX))
    diff_state = nnx.DiffState(0, action_expert_filter)

    @jax.jit
    def grad_step(st, rng, obs, act, mask):
        m = nnx.merge(graphdef, st)
        m.eval()

        def _loss(mod):
            return compute_masked_flow_loss_jax(
                mod, rng, obs, act, mask, train=False, stop_prefix_grad=True
            )

        return nnx.value_and_grad(_loss, argnums=diff_state)(m)

    @jax.jit
    def eval_loss_fn(st, rng, obs, act, mask):
        m = nnx.merge(graphdef, st)
        m.eval()
        return compute_masked_flow_loss_jax(m, rng, obs, act, mask, train=False)

    with jax.default_device(cpu_dev):
        g0_bf16 = {k: jnp.asarray(v, dtype=jnp.bfloat16) for k, v in g0_full_flat.items()}
        st_g0 = jax.tree.map(lambda x: x, init_st)
        st_g0.replace_by_pure_dict(traverse_util.unflatten_dict(g0_bf16, sep="/"))
    st_g0_gpu = jax.device_put(st_g0, dev)

    base_rng = jax.random.key(int(seed))
    grad_bank: dict[str, list[np.ndarray]] = {k: [] for k in ae_keys}
    g0_losses: list[float] = []
    for bi, (obs_j, act_j, mask_j) in enumerate(anchor_batches):
        loss_val, grads_st = grad_step(st_g0_gpu, jax.random.fold_in(base_rng, bi), obs_j, act_j, mask_j)
        g0_losses.append(float(loss_val))
        g_flat = traverse_util.flatten_dict(grads_st.to_pure_dict(), sep="/")
        for k in ae_keys:
            if k in g_flat:
                grad_bank[k].append(np.asarray(jax.device_get(g_flat[k]), dtype=np.float32))

    missing_grad_keys = [k for k in ae_keys if len(grad_bank[k]) != int(num_batches)]
    if not ae_keys or missing_grad_keys:
        raise ValueError(
            f"NSP gradient coverage incomplete: {len(missing_grad_keys)}/{len(ae_keys)} AE tensors "
            f"missing full {num_batches}-batch gradients (sample={missing_grad_keys[:5]})"
        )

    eval_batches = anchor_batches[: min(8, len(anchor_batches))]

    def eval_delta_loss(delta_d: Mapping[str, np.ndarray]) -> float:
        with jax.default_device(cpu_dev):
            fl = dict(g0_bf16)
            for k, arr in delta_d.items():
                fl[k] = jnp.asarray(arr, dtype=jnp.bfloat16)
            st_c = jax.tree.map(lambda x: x, init_st)
            st_c.replace_by_pure_dict(traverse_util.unflatten_dict(fl, sep="/"))
        st_g = jax.device_put(st_c, dev)
        ls = [
            float(eval_loss_fn(st_g, jax.random.fold_in(base_rng, bi), o, a, m))
            for bi, (o, a, m) in enumerate(eval_batches)
        ]
        return float(np.mean(ls))

    raw_loss = eval_delta_loss(sft_flat)
    summary: dict[str, Any] = {
        "sft_npz": str(sft_path),
        "prior_loss_scope": "projection_calibration_subset",
        "num_ae_tensors": len(ae_keys),
        "num_gradient_covered_tensors": len(ae_keys) - len(missing_grad_keys),
        "g0_prior_loss": float(np.mean(g0_losses[: len(eval_batches)])),
        "raw_sft_prior_loss": raw_loss,
        "elapsed_seconds": 0.0,
        "variants": {},
    }

    subspace_cache: dict[tuple[int, int], tuple[list[np.ndarray | None], list[np.ndarray | None]]] = {}
    for name, null_rank, gamma_ae, alpha_lora in parsed_variants:
        nsp_flat, mean_ratio = apply_nsp_projection_to_flat_params(
            g0_full_flat,
            sft_flat,
            grad_bank,
            null_rank=null_rank,
            gamma_ae=gamma_ae,
            alpha_lora=alpha_lora,
            subspace_cache=subspace_cache,
        )
        out_npz = out_root / f"{name}.npz"
        save_flat_trainable_dict_npz(nsp_flat, out_npz, allowed_path_regex=".*")
        v_loss = eval_delta_loss(nsp_flat)
        summary["variants"][name] = {
            "npz": str(out_npz),
            "null_rank": int(null_rank),
            "gamma_ae": float(gamma_ae),
            "alpha_lora": float(alpha_lora),
            "mean_perp_norm_ratio": round(mean_ratio, 4),
            "prior_anchor_loss": round(v_loss, 5),
        }

    summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    (out_root / "nsp_synthesis_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
