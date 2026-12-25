"""AutoDagger × AutoRescue — Prior-Anchored `LoRA-Aware WiSE-FT` Basin Bridging.

Implements §3.3 Prior-Anchored Flow-Matching Basin Bridging:
  1. `interpolate_wise_lora_aware`:
     Exact effective-weight-space convex interpolation `(1 - alpha) * G0 + alpha * SFT` across
     mixed full-parameter (`SigLIP` vision + `gemma_300m` Action Expert) and bilinear LoRA
     (`gemma_2b_lora`) parameter trees. Deployed `G0` uses `gemma_2b` with zero LoRA delta
     (`Delta_W_lora(G0) == 0`), whereas OpenPI's `lora.py` initializes both `lora_a` and `lora_b`
     with `normal(0.01)`. Zeroing `lora_b` on the `G0` reference and scaling ONLY
     `lora_b = alpha_lora * sft[lora_b]` with `lora_a = sft[lora_a]` realizes exact
     `W_base + A_sft @ (alpha * B_sft) = (1 - alpha) * W_G0 + alpha * W_sft` with zero
     random-initialization noise contamination.
  2. `select_zero_rollout_alpha_star`:
     Zero-simulation offline Flow-Loss U-curve selector:
       `alpha* = argmin_{alpha in grid} L_FM(theta(alpha); D_prior^val)`
  3. `synthesize_wise_ft_sweep`:
     End-to-end JAX/OpenPI offline basin sweep over deterministic held-out prior anchor batches.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .cache_builder import DEFAULT_CKPT_DIR, DEFAULT_OPENPI_DATA_HOME
from .config import (
    ACTION_DIM,
    ACTION_HORIZON,
    PROMPT_MAX_TOKENS,
    SIGLIP_AND_VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX,
    SFTConfig,
)
from .dataset import load_autodagger_sft_dataset
from .jax_trainer import (
    compute_masked_flow_loss_jax,
    infer_vlm_lora_rank_from_flat,
    load_flat_trainable_dict_npz,
    override_openpi_vlm_lora_rank,
    save_flat_trainable_dict_npz,
)

DEFAULT_WISE_ALPHA_GRID: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def zero_lora_b_in_flat_params(flat_params: Mapping[str, Any]) -> dict[str, Any]:
    """Zero out `lora_b` tensors so a `gemma_2b_lora` tree at `alpha=0` matches deployed `gemma_2b` `G0`."""
    out: dict[str, Any] = {}
    for k, arr in flat_params.items():
        if "lora" in str(k) and str(k).endswith("lora_b"):
            out[str(k)] = np.zeros_like(np.asarray(arr))
        else:
            out[str(k)] = arr
    return out


def _project_lora_soup_slice(
    a_list: Sequence[np.ndarray],
    b_list: Sequence[np.ndarray],
    weights: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Eckart-Young optimal rank-`r` factorization of `sum_i w_i * (A_i @ B_i)`.

    Uses reduced QR on `U = [sqrt(w_i) A_i]` and `V = [sqrt(w_i) B_i^T]` followed by SVD on the
    tiny `(Kr x Kr)` core matrix `R_U @ R_V^T`, avoiding cross-term errors from naive `(A, B)`
    averaging while running in microseconds even for `2048 x 16384` Gemma MLP projections.
    """
    r = int(a_list[0].shape[1])
    d_in = int(a_list[0].shape[0])
    d_out = int(b_list[0].shape[1])
    u_blocks = []
    v_blocks = []
    for a_i, b_i, w_i in zip(a_list, b_list, weights, strict=True):
        sw = float(np.sqrt(max(0.0, float(w_i))))
        if sw <= 0.0:
            continue
        u_blocks.append(sw * np.asarray(a_i, dtype=np.float32))
        v_blocks.append(sw * np.asarray(b_i, dtype=np.float32).T)
    if not u_blocks:
        return np.zeros((d_in, r), dtype=np.float32), np.zeros((r, d_out), dtype=np.float32)

    u_mat = np.concatenate(u_blocks, axis=1)  # (d_in, Kr)
    v_mat = np.concatenate(v_blocks, axis=1)  # (d_out, Kr)
    q_u, r_u = np.linalg.qr(u_mat, mode="reduced")
    q_v, r_v = np.linalg.qr(v_mat, mode="reduced")
    core = r_u @ r_v.T  # tiny (m, n), m, n <= Kr
    u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)

    k_eff = min(r, int(s_c.shape[0]))
    s_root = np.sqrt(np.maximum(s_c[:k_eff], 0.0)).astype(np.float32)
    a_eff = (q_u @ u_c[:, :k_eff]).astype(np.float32) * s_root[None, :]
    b_eff = s_root[:, None] * (vt_c[:k_eff, :] @ q_v.T).astype(np.float32)

    if k_eff < r:
        a_out = np.zeros((d_in, r), dtype=np.float32)
        b_out = np.zeros((r, d_out), dtype=np.float32)
        a_out[:, :k_eff] = a_eff
        b_out[:k_eff, :] = b_eff
        return a_out, b_out
    return a_eff, b_eff


def soup_checkpoints_lora_aware(
    ckpt_flats: Sequence[Mapping[str, np.ndarray]],
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """Exact effective-weight-space convex soup across `K >= 2` SFT checkpoints.

    Full-parameter tensors (`Action Expert`, optional `SigLIP`) are combined via exact weighted
    average `sum_i w_i * W_i`. Paired LoRA adapters (`(*batch, d_in, r)` and `(*batch, r, d_out)`)
    are combined via optimal rank-`r` projection of `sum_i w_i * (A_i @ B_i)` so checkpoints with
    different `lora_a` subspaces merge cleanly without cross-term interference.
    """
    n_ckpts = len(ckpt_flats)
    if n_ckpts < 1:
        raise ValueError("ckpt_flats must contain at least 1 checkpoint")
    if weights is None:
        w_norm = [1.0 / float(n_ckpts)] * n_ckpts
    else:
        if len(weights) != n_ckpts:
            raise ValueError(f"weights length ({len(weights)}) must match ckpt_flats ({n_ckpts})")
        w_raw = [float(w) for w in weights]
        if any(w < 0.0 for w in w_raw) or sum(w_raw) <= 0.0:
            raise ValueError(f"weights must be non-negative with positive sum, got {w_raw}")
        total_w = float(sum(w_raw))
        w_norm = [w / total_w for w in w_raw]

    ref_keys = set(ckpt_flats[0].keys())
    for idx, fl in enumerate(ckpt_flats[1:], start=1):
        if set(fl.keys()) != ref_keys:
            raise ValueError(f"Checkpoint {idx} key set differs from checkpoint 0")

    if n_ckpts == 1:
        return {k: np.asarray(v, dtype=np.float32).copy() for k, v in ckpt_flats[0].items()}

    out: dict[str, np.ndarray] = {}
    handled_lora: set[str] = set()
    for k in sorted(ref_keys):
        if k in handled_lora:
            continue
        if "lora" in k and k.endswith("lora_a"):
            k_b = k[:-6] + "lora_b"
            if k_b not in ref_keys:
                raise KeyError(f"Paired LoRA key {k_b!r} missing for {k!r}")
            a0 = np.asarray(ckpt_flats[0][k], dtype=np.float32)
            b0 = np.asarray(ckpt_flats[0][k_b], dtype=np.float32)
            if a0.ndim < 2 or b0.ndim < 2 or a0.shape[:-2] != b0.shape[:-2] or a0.shape[-1] != b0.shape[-2]:
                raise ValueError(
                    f"Incompatible LoRA pair shapes for {k!r}: A={a0.shape}, B={b0.shape}"
                )
            batch_shape = a0.shape[:-2]
            d_in, r = int(a0.shape[-2]), int(a0.shape[-1])
            d_out = int(b0.shape[-1])
            n_slices = int(np.prod(batch_shape)) if batch_shape else 1
            a_flat_list = [
                np.asarray(fl[k], dtype=np.float32).reshape(n_slices, d_in, r) for fl in ckpt_flats
            ]
            b_flat_list = [
                np.asarray(fl[k_b], dtype=np.float32).reshape(n_slices, r, d_out) for fl in ckpt_flats
            ]
            a_out = np.empty((n_slices, d_in, r), dtype=np.float32)
            b_out = np.empty((n_slices, r, d_out), dtype=np.float32)
            for s_i in range(n_slices):
                a_s, b_s = _project_lora_soup_slice(
                    [arr[s_i] for arr in a_flat_list],
                    [arr[s_i] for arr in b_flat_list],
                    w_norm,
                )
                a_out[s_i] = a_s
                b_out[s_i] = b_s
            out[k] = a_out.reshape(*batch_shape, d_in, r)
            out[k_b] = b_out.reshape(*batch_shape, r, d_out)
            handled_lora.add(k)
            handled_lora.add(k_b)
        elif "lora" in k and k.endswith("lora_b"):
            # Processed together with its paired `lora_a` key.
            continue
        else:
            acc = np.zeros_like(np.asarray(ckpt_flats[0][k], dtype=np.float32))
            for fl, w_i in zip(ckpt_flats, w_norm, strict=True):
                if w_i > 0.0:
                    acc += float(w_i) * np.asarray(fl[k], dtype=np.float32)
            out[k] = acc.astype(np.float32)

    missing = ref_keys - set(out.keys())
    if missing:
        raise ValueError(f"Unpaired LoRA keys left unhandled during soup: {sorted(missing)[:5]}")
    return out


def build_lora_aware_soup_npz(
    ckpt_paths: Sequence[str | Path],
    out_npz_path: str | Path,
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Load `K` saved SFT `.npz` checkpoints, build their LoRA-Aware soup, and save to `out_npz_path`."""
    t0 = time.monotonic()
    resolved = [Path(p) for p in ckpt_paths]
    if len(resolved) < 2:
        raise ValueError(f"build_lora_aware_soup_npz requires >= 2 checkpoints, got {len(resolved)}")
    for p in resolved:
        if not p.is_file():
            raise FileNotFoundError(f"Soup source checkpoint not found: {p}")
    flats = [
        load_flat_trainable_dict_npz(p, dtype=np.float32, allowed_path_regex=None)
        for p in resolved
    ]
    souped = soup_checkpoints_lora_aware(flats, weights=weights)
    del flats
    out_p = Path(out_npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_flat_trainable_dict_npz(
        souped,
        out_p,
        allowed_path_regex=SIGLIP_AND_VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX,
    )
    n_keys = len(souped)
    del souped
    eff_w = (
        [round(1.0 / len(resolved), 4)] * len(resolved)
        if weights is None
        else [round(float(w) / sum(float(x) for x in weights), 4) for w in weights]
    )
    return {
        "schema": "autodagger_lora_soup_v1",
        "source_ckpts": [str(p) for p in resolved],
        "weights": eff_w,
        "out_npz": str(out_p),
        "num_keys": n_keys,
        "sha256": _sha256_file(out_p),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def interpolate_wise_lora_aware(
    g0_flat: Mapping[str, np.ndarray],
    sft_flat: Mapping[str, np.ndarray],
    *,
    alpha_img: float,
    alpha_lora: float,
    alpha_act: float,
) -> dict[str, np.ndarray]:
    """Exact effective-weight-space WiSE-FT interpolation `(1 - alpha) * G0 + alpha * SFT`."""
    for name, val in (("alpha_img", alpha_img), ("alpha_lora", alpha_lora), ("alpha_act", alpha_act)):
        if not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"{name} must lie in [0.0, 1.0], got {val}")

    out: dict[str, np.ndarray] = {}
    for k, s_arr in sft_flat.items():
        s_f32 = np.asarray(s_arr, dtype=np.float32)
        if "lora" in k:
            if k.endswith("lora_a"):
                out[k] = s_f32.copy()
            elif k.endswith("lora_b"):
                out[k] = (float(alpha_lora) * s_f32).astype(np.float32)
            else:
                raise ValueError(f"Unexpected LoRA parameter key: {k!r}")
        elif "img" in k:
            if k not in g0_flat:
                raise KeyError(f"Missing vision base key {k!r} in g0_flat")
            g_f32 = np.asarray(g0_flat[k], dtype=np.float32)
            out[k] = ((1.0 - float(alpha_img)) * g_f32 + float(alpha_img) * s_f32).astype(np.float32)
        else:
            if k not in g0_flat:
                raise KeyError(f"Missing Action-Expert base key {k!r} in g0_flat")
            g_f32 = np.asarray(g0_flat[k], dtype=np.float32)
            out[k] = ((1.0 - float(alpha_act)) * g_f32 + float(alpha_act) * s_f32).astype(np.float32)
    return out


def select_zero_rollout_alpha_star(
    grid_rows: Sequence[Mapping[str, Any]],
    *,
    loss_key: str = "heldout_anchor_loss",
    min_alpha: float = 0.10,
    max_alpha: float = 0.80,
) -> dict[str, Any]:
    """Select `alpha*` minimizing offline held-out prior Flow-Matching loss within `[min_alpha, max_alpha]`.

    Bounding `alpha*` away from `0.0` (no-op pure G0) and `1.0` (undamped raw SFT) prevents
    degenerate selection when SFT has slight positive drift (`alpha=0.0` trivially wins) or
    monotonic anchor decrease (`alpha=1.0` loses WiSE-FT damping). Falls back to full grid
    only if no candidate lies inside `[min_alpha, max_alpha]`.
    """
    if not grid_rows:
        raise ValueError("grid_rows must be non-empty")
    bounded = [
        row
        for row in grid_rows
        if float(min_alpha) - 1e-9 <= float(row["alpha"]) <= float(max_alpha) + 1e-9
    ]
    pool = bounded if bounded else grid_rows
    best = min(
        pool,
        key=lambda row: (float(row[loss_key]), float(row["alpha"])),
    )
    return dict(best)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp_{os.getpid()}_{time.monotonic_ns()}.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def synthesize_wise_ft_sweep(
    sft_npz_path: str | Path,
    *,
    out_dir: str | Path,
    heldout_anchor_records: Sequence[Mapping[str, Any]],
    source_tag: str = "sft_ckpt",
    alphas: Sequence[float] = DEFAULT_WISE_ALPHA_GRID,
    constant_alphas_to_save: Sequence[float] = (0.40,),
    anchor_num_batches: int = 4,
    anchor_batch_size: int = 32,
    anchor_seed: int = 42,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    merge_hook_path: str | Path | None = None,
    alpha_lora: float | None = None,
    alpha_act: float | None = None,
    alpha_img: float | None = None,
    forbidden_training_keys: set[tuple[str, str, int]] | None = None,
) -> dict[str, Any]:
    """Evaluate offline prior Flow-Loss across `alphas`, select `alpha*`, and write bridged `.npz` deltas."""
    from .nsp import validate_heldout_anchor_records

    validate_heldout_anchor_records(heldout_anchor_records, forbidden_keys=forbidden_training_keys)
    os.environ.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import flax.nnx as nnx
    import flax.traverse_util as traverse_util
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import normalize
    from openpi.training import weight_loaders

    t0 = time.monotonic()
    ckpt_path = Path(ckpt_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    alpha_list = [round(float(a), 4) for a in alphas]
    if not alpha_list:
        raise ValueError("alphas must contain at least one interpolation weight")
    for _ov_name, _ov_val in (("alpha_img", alpha_img), ("alpha_lora", alpha_lora), ("alpha_act", alpha_act)):
        if _ov_val is not None and not (0.0 <= float(_ov_val) <= 1.0):
            raise ValueError(f"{_ov_name} must lie in [0.0, 1.0], got {_ov_val}")

    sft_path = Path(sft_npz_path)
    sft_flat = load_flat_trainable_dict_npz(sft_path, dtype=np.float32, allowed_path_regex=None)
    inferred_lora_rank = infer_vlm_lora_rank_from_flat(sft_flat, default=16)

    pi0_cfg = Pi0Config(
        pi05=True,
        action_dim=ACTION_DIM,
        action_horizon=ACTION_HORIZON,
        max_token_len=PROMPT_MAX_TOKENS,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m",
    )
    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev), override_openpi_vlm_lora_rank(inferred_lora_rank):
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
            round_id=f"{source_tag}_wise_heldout",
            data_mode="cotrain_only",
            cotrain_count=0,
            batch_size=int(anchor_batch_size),
            grad_accum_steps=1,
            compact_stationary=False,
        ),
        extra_cotrain_records=list(heldout_anchor_records),
    )
    if forbidden_training_keys:
        from .dataset import assert_disjoint_dataset_keys

        assert_disjoint_dataset_keys(forbidden_training_keys, heldout_ds.verified_episode_keys)

    non_cpu = [d for d in jax.devices() if d.platform != "cpu"]
    eval_dev = non_cpu[0] if non_cpu else cpu_dev

    anchor_batches = []
    for b_idx in range(int(anchor_num_batches)):
        obs_d, act_np, mask_np = heldout_ds.build_fixed_cotrain_anchor_batch(
            batch_size=int(anchor_batch_size),
            seed=int(anchor_seed) + b_idx * 97,
        )
        obs_jax = model_lib.Observation(
            images={k: jax.device_put(jnp.asarray(v, dtype=jnp.float32), eval_dev) for k, v in obs_d["image"].items()},
            image_masks={k: jax.device_put(jnp.asarray(v, dtype=jnp.bool_), eval_dev) for k, v in obs_d["image_mask"].items()},
            state=jax.device_put(jnp.asarray(obs_d["state"], dtype=jnp.float32), eval_dev),
            tokenized_prompt=jax.device_put(jnp.asarray(obs_d["tokenized_prompt"], dtype=jnp.int32), eval_dev),
            tokenized_prompt_mask=jax.device_put(jnp.asarray(obs_d["tokenized_prompt_mask"], dtype=jnp.bool_), eval_dev),
        )
        act_jax = jax.device_put(jnp.asarray(act_np, dtype=jnp.float32), eval_dev)
        mask_jax = jax.device_put(jnp.asarray(mask_np, dtype=jnp.float32), eval_dev)
        anchor_batches.append((b_idx, obs_jax, act_jax, mask_jax))
    del heldout_ds
    import gc

    gc.collect()

    @jax.jit
    def eval_loss_fn(st, rng, obs, actions, loss_mask):
        m = nnx.merge(graphdef, st)
        m.eval()
        return compute_masked_flow_loss_jax(m, rng, obs, actions, loss_mask, train=False)

    base_rng = jax.random.key(int(anchor_seed))
    micro_step = min(16, int(anchor_batch_size))

    def _eval_anchor(delta_dict: Mapping[str, np.ndarray] | None) -> float:
        with jax.default_device(cpu_dev):
            fl = {k: jnp.asarray(v, dtype=jnp.bfloat16) for k, v in g0_full_flat.items()}
            if delta_dict is not None:
                for k, arr in delta_dict.items():
                    fl[k] = jnp.asarray(arr, dtype=jnp.bfloat16)
            st_c = jax.tree.map(lambda x: x, init_st)
            st_c.replace_by_pure_dict(traverse_util.unflatten_dict(fl, sep="/"))
        st_g = jax.device_put(st_c, eval_dev)
        vals = []
        for b_idx, obs_j, act_j, mask_j in anchor_batches:
            for idx_s in range(0, int(anchor_batch_size), micro_step):
                idx_e = min(idx_s + micro_step, int(anchor_batch_size))
                sub_o = jax.tree.map(lambda x, _s=idx_s, _e=idx_e: x[_s:_e], obs_j)
                sub_r = jax.random.fold_in(base_rng, b_idx * 100 + idx_s)
                vals.append(float(eval_loss_fn(st_g, sub_r, sub_o, act_j[idx_s:idx_e], mask_j[idx_s:idx_e])))
        del st_g, st_c
        return float(np.mean(vals))

    base_loss = _eval_anchor(None)
    g0_subset = {k: np.asarray(g0_full_flat[k], dtype=np.float32) for k in sft_flat if k in g0_full_flat}

    raw_sft_loss = _eval_anchor(sft_flat)
    raw_sft_drift = (raw_sft_loss - base_loss) / max(1e-8, abs(base_loss))

    merge_hook_fn = None
    merge_hook_sha: str | None = None
    if merge_hook_path is not None:
        from .plugin_hooks import apply_merge_hook, load_hook_callable

        merge_hook_fn, merge_hook_sha = load_hook_callable(merge_hook_path, hook_kind="merge")
    else:
        apply_merge_hook = None  # type: ignore[assignment]

    def _resolve_modal_alphas(a_val: float) -> tuple[float, float, float]:
        return (
            float(a_val) if alpha_img is None else float(alpha_img),
            float(a_val) if alpha_lora is None else float(alpha_lora),
            float(a_val) if alpha_act is None else float(alpha_act),
        )

    def _merge_weights(a_val: float) -> dict[str, np.ndarray]:
        eff_img, eff_lora, eff_act = _resolve_modal_alphas(a_val)
        if merge_hook_fn is not None and apply_merge_hook is not None:
            return apply_merge_hook(
                merge_hook_fn,
                g0_subset,
                sft_flat,
                a_val,
                {
                    "source_tag": source_tag,
                    "alpha": float(a_val),
                    "alpha_img": eff_img,
                    "alpha_lora": eff_lora,
                    "alpha_act": eff_act,
                },
            )
        return interpolate_wise_lora_aware(
            g0_subset,
            sft_flat,
            alpha_img=eff_img,
            alpha_lora=eff_lora,
            alpha_act=eff_act,
        )

    grid_rows: list[dict[str, Any]] = []
    alpha_set = {round(float(a), 4) for a in alpha_list}
    print(
        f"[WiSE-FT:{source_tag}] base_anchor={base_loss:.6f} raw_sft={raw_sft_loss:.6f} "
        f"(drift={raw_sft_drift:+.4f}) sweeping {alpha_list}",
        flush=True,
    )
    for a in alpha_list:
        w_dict = _merge_weights(a)
        l_a = _eval_anchor(w_dict)
        del w_dict
        dr_a = (l_a - base_loss) / max(1e-8, abs(base_loss))
        print(
            f"[WiSE-FT:{source_tag}] alpha={a:.2f} -> heldout_anchor={l_a:.6f} (drift={dr_a:+.4f})",
            flush=True,
        )
        eff_img, eff_lora, eff_act = _resolve_modal_alphas(a)
        grid_rows.append(
            {
                "alpha": a,
                "alpha_img": round(eff_img, 4),
                "alpha_lora": round(eff_lora, 4),
                "alpha_act": round(eff_act, 4),
                "heldout_anchor_loss": round(l_a, 6),
                "heldout_anchor_drift": round(dr_a, 6),
            }
        )

    best_row = select_zero_rollout_alpha_star(grid_rows)
    a_star = float(best_row["alpha"])

    target_alphas = {a_star}
    for ca in constant_alphas_to_save:
        ca_r = round(float(ca), 4)
        if ca_r in alpha_set:
            target_alphas.add(ca_r)

    saved_models: list[dict[str, Any]] = []
    for a in sorted(target_alphas):
        a_int = int(round(a * 100))
        m_name = f"WiSE_{source_tag}_a{a_int:03d}"
        m_dir = out_root / m_name
        m_dir.mkdir(parents=True, exist_ok=True)
        npz_p = m_dir / "wise_delta.npz"
        w_save = _merge_weights(a)
        save_flat_trainable_dict_npz(
            w_save,
            npz_p,
            allowed_path_regex=SIGLIP_AND_VLM_LORA_AND_ACTION_EXPERT_PATH_REGEX,
        )
        del w_save
        row_match = next(r for r in grid_rows if abs(float(r["alpha"]) - a) < 1e-6)
        saved_models.append(
            {
                "name": m_name,
                "source_tag": source_tag,
                "alpha": a,
                "alpha_img": row_match["alpha_img"],
                "alpha_lora": row_match["alpha_lora"],
                "alpha_act": row_match["alpha_act"],
                "is_zero_rollout_star": abs(a - a_star) < 1e-6,
                "heldout_anchor_loss": row_match["heldout_anchor_loss"],
                "heldout_anchor_drift": row_match["heldout_anchor_drift"],
                "delta_npz": str(npz_p),
                "sha256": _sha256_file(npz_p),
            }
        )

    summary = {
        "schema": "autodagger_wise_ft_sweep_v1",
        "source_tag": source_tag,
        "sft_npz": str(sft_path),
        "merge_hook_sha256": merge_hook_sha,
        "alpha_overrides": {
            "alpha_img": alpha_img,
            "alpha_lora": alpha_lora,
            "alpha_act": alpha_act,
        },
        "base_anchor_loss": round(base_loss, 6),
        "raw_sft_anchor_loss": round(raw_sft_loss, 6),
        "raw_sft_anchor_drift": round(raw_sft_drift, 6),
        "selected_alpha_star": a_star,
        "grid": grid_rows,
        "saved_models": saved_models,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(out_root / "wise_synthesis_summary.json", summary)
    return summary
