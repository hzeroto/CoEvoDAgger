"""Flow-matching fine-tuning, checkpoint export and OpenPI policy serving.

The default configuration freezes SigLIP and adapts the language backbone
with LoRA while training the action expert. JAX imports are deferred."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .cache_builder import DEFAULT_CKPT_DIR, DEFAULT_OPENPI_DATA_HOME
from .config import (
    ACTION_DIM,
    ACTION_EXPERT_PATH_REGEX,
    ACTION_HORIZON,
    PROMPT_MAX_TOKENS,
    SFTConfig,
)
from .dataset import AutoDaggerSFTDataset, load_autodagger_sft_dataset, write_training_manifest

_ACTION_EXPERT_RE = re.compile(ACTION_EXPERT_PATH_REGEX)

DEFAULT_COTRAIN_CACHE_DIR = Path(
    os.environ.get("AUTODAGGER_COTRAIN_CACHE_DIR", "runs/cotrain_dataset_cache")
)


def infer_vlm_lora_rank_from_flat(
    flat_params: Mapping[str, Any] | None,
    *,
    default: int = 16,
) -> int:
    """Infer PaliGemma VLM LoRA rank from saved flat parameter tensors (`*lora_a` trailing dim)."""
    if not flat_params:
        return int(default)
    for k, v in flat_params.items():
        if "lora" in str(k) and str(k).endswith("lora_a"):
            shp = getattr(v, "shape", None)
            if shp is None:
                shp = np.asarray(v).shape
            if len(shp) >= 2 and int(shp[-1]) >= 1:
                return int(shp[-1])
    return int(default)


@contextmanager
def override_openpi_vlm_lora_rank(rank: int) -> Iterator[None]:
    """Temporarily override OpenPI `gemma_2b_lora` LoRA rank (`alpha=float(rank)`) during model creation."""
    r = int(rank)
    if r == 16:
        yield
        return
    if r < 1:
        raise ValueError(f"vlm_lora_rank must be >= 1, got {r}")
    from openpi.models import gemma as _openpi_gemma
    from openpi.models import lora as _openpi_lora

    orig_get_config = _openpi_gemma.get_config

    def _patched_get_config(variant: Any) -> Any:
        cfg_g = orig_get_config(variant)
        if variant == "gemma_2b_lora":
            return _openpi_gemma.Config(
                width=cfg_g.width,
                depth=cfg_g.depth,
                mlp_dim=cfg_g.mlp_dim,
                num_heads=cfg_g.num_heads,
                num_kv_heads=cfg_g.num_kv_heads,
                head_dim=cfg_g.head_dim,
                lora_configs={
                    "attn": _openpi_lora.LoRAConfig(rank=r, alpha=float(r)),
                    "ffn": _openpi_lora.LoRAConfig(rank=r, alpha=float(r)),
                },
            )
        return cfg_g

    _openpi_gemma.get_config = _patched_get_config
    try:
        yield
    finally:
        _openpi_gemma.get_config = orig_get_config


def is_action_expert_param_path(path_str: str) -> bool:
    """Return True iff `/` parameter path belongs exclusively to the trainable Action Expert."""
    return bool(_ACTION_EXPERT_RE.search(str(path_str)))


def ema_warmup_decay(step: int, target_decay: float) -> float:
    """Diffusers-style EMA warmup `min(decay, (1 + step) / (10 + step))` preventing early lag."""
    d = float(target_decay)
    if d <= 0.0:
        return 0.0
    s = max(1.0, float(step))
    return float(min(d, (1.0 + s) / (10.0 + s)))


def decoupled_l2sp_step_np(
    param: np.ndarray,
    adam_update: np.ndarray,
    base_param: np.ndarray,
    *,
    lr_t: float = 0.0,
    l2sp_weight_decay: float,
) -> np.ndarray:
    """Reference NumPy implementation of fixed per-step `L2-SP` pull anchored at `G0` (`base_param`)."""
    del lr_t  # Retained in signature for caller backward-compatibility; pull is fixed per step
    p = np.asarray(param, dtype=np.float32)
    u = np.asarray(adam_update, dtype=np.float32)
    b = np.asarray(base_param, dtype=np.float32)
    out = p + u
    if float(l2sp_weight_decay) > 0.0:
        out = out - float(l2sp_weight_decay) * (p - b)
    return out.astype(np.float32)


def masked_mse_per_sample_np(
    v_pred: np.ndarray,
    u_target: np.ndarray,
    loss_mask: np.ndarray,
) -> float:
    """Reference NumPy implementation of `S x H x D` masked flow-matching MSE loss."""
    v = np.asarray(v_pred, dtype=np.float32)
    u = np.asarray(u_target, dtype=np.float32)
    m = np.asarray(loss_mask, dtype=np.float32)
    sq_err = np.square(v - u) * m
    denom = np.maximum(np.sum(m, axis=(-2, -1)), 1.0)
    per_sample = np.sum(sq_err, axis=(-2, -1)) / denom
    return float(np.mean(per_sample))


def select_data_parallel_device_count(
    num_devices: int,
    grad_accum_steps: int,
    *,
    enable_pcgrad: bool = False,
    disable_pmap: bool = False,
) -> int:
    """Choose largest data-parallel GPU count `d <= num_devices` dividing `grad_accum_steps`.

    Guarantees exact global-batch mathematical equivalence with single-device gradient accumulation
    (zero dropped or re-weighted microbatches). Falls back to 1 on single-GPU hosts or PCGrad.
    """
    n_dev = max(1, int(num_devices))
    acc = max(1, int(grad_accum_steps))
    if disable_pmap or enable_pcgrad or n_dev <= 1 or acc <= 1:
        return 1
    for d in range(min(n_dev, acc), 1, -1):
        if acc % d == 0:
            return d
    return 1


def stack_microbatches_for_pmap(
    microbatches: Sequence[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    n_dp: int,
) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray]]:
    """Group `K * n_dp` NumPy microbatches into `K` pmap rounds with leading axis `n_dp`."""
    d = int(n_dp)
    if d <= 1:
        return list(microbatches)
    if len(microbatches) == 0 or len(microbatches) % d != 0:
        raise ValueError(
            f"stack_microbatches_for_pmap requires len(microbatches) ({len(microbatches)}) "
            f"to be a positive multiple of n_dp={d}"
        )
    rounds: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    for start in range(0, len(microbatches), d):
        chunk = microbatches[start : start + d]
        first_obs = chunk[0][0]
        stacked_obs = {
            "image": {
                cam: np.stack([mb[0]["image"][cam] for mb in chunk], axis=0)
                for cam in first_obs["image"]
            },
            "image_mask": {
                cam: np.stack([mb[0]["image_mask"][cam] for mb in chunk], axis=0)
                for cam in first_obs["image_mask"]
            },
            "state": np.stack([mb[0]["state"] for mb in chunk], axis=0),
            "tokenized_prompt": np.stack([mb[0]["tokenized_prompt"] for mb in chunk], axis=0),
            "tokenized_prompt_mask": np.stack([mb[0]["tokenized_prompt_mask"] for mb in chunk], axis=0),
        }
        stacked_act = np.stack([mb[1] for mb in chunk], axis=0)
        stacked_mask = np.stack([mb[2] for mb in chunk], axis=0)
        rounds.append((stacked_obs, stacked_act, stacked_mask))
    return rounds


def save_flat_trainable_dict_npz(
    flat_params: Mapping[str, Any],
    out_path: str | Path,
    *,
    allowed_path_regex: str = ACTION_EXPERT_PATH_REGEX,
) -> str:
    """Atomically write flattened trainable `float32` master tensors losslessly to `.npz`."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    allow_re = (
        _ACTION_EXPERT_RE
        if allowed_path_regex == ACTION_EXPERT_PATH_REGEX
        else re.compile(str(allowed_path_regex))
    )
    np_dict = {str(k): np.asarray(v, dtype=np.float32) for k, v in flat_params.items()}
    for k in np_dict:
        if not allow_re.search(k):
            if allowed_path_regex == ACTION_EXPERT_PATH_REGEX:
                raise ValueError(f"Refusing to save non-Action-Expert parameter key {k!r} into SFT delta")
            raise ValueError(f"Parameter key {k!r} violates allowed_path_regex {allowed_path_regex!r}")
    tmp_path = target.with_name(f".{target.stem}.tmp_{os.getpid()}.npz")
    np.savez(tmp_path, **np_dict)
    tmp_path.replace(target)

    h = hashlib.sha256()
    with target.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_flat_trainable_dict_npz(
    npz_path: str | Path,
    *,
    dtype: Any = np.float32,
    allowed_path_regex: str | None = ACTION_EXPERT_PATH_REGEX,
) -> dict[str, np.ndarray]:
    """Load flattened trainable tensors from `.npz` and validate key firewall when requested."""
    allow_re = None
    if allowed_path_regex is not None:
        allow_re = (
            _ACTION_EXPERT_RE
            if allowed_path_regex == ACTION_EXPERT_PATH_REGEX
            else re.compile(str(allowed_path_regex))
        )
    with np.load(Path(npz_path), allow_pickle=False) as saved:
        out: dict[str, np.ndarray] = {}
        for k in saved.files:
            if allow_re is not None and not allow_re.search(k):
                if allowed_path_regex == ACTION_EXPERT_PATH_REGEX:
                    raise ValueError(f"Delta file {npz_path} contains non-Action-Expert key {k!r}")
                raise ValueError(f"Delta file {npz_path} key {k!r} violates {allowed_path_regex!r}")
            out[k] = np.asarray(saved[k], dtype=dtype)
        return out


def _get_git_commit(repo_root: Path | None = None) -> str:
    cwd = str(repo_root or Path(__file__).resolve().parents[3])
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def compute_masked_flow_loss_jax(
    model: Any,
    rng: Any,
    observation: Any,
    actions: Any,
    loss_mask: Any,
    *,
    train: bool = False,
    stop_prefix_grad: bool = False,
) -> Any:
    """Compute OpenPI `pi0.5` conditional flow-matching loss under `(B, H=50, D=32)` `loss_mask`."""
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.models import pi0

    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    observation = model_lib.preprocess_observation(preprocess_rng, observation, train=train)

    batch_shape = actions.shape[:-2]
    noise = jax.random.normal(noise_rng, actions.shape)
    time_t = jax.random.beta(time_rng, 1.5, 1.0, batch_shape) * 0.999 + 0.001
    time_expanded = time_t[..., None, None]
    x_t = time_expanded * noise + (1.0 - time_expanded) * actions
    u_t = noise - actions

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    if stop_prefix_grad:
        prefix_tokens = jax.lax.stop_gradient(prefix_tokens)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
        observation, x_t, time_t
    )
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = pi0.make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=attn_mask,
        positions=positions,
        adarms_cond=[None, adarms_cond],
    )
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
    sq_err = jnp.square(v_t - u_t) * loss_mask
    per_sample_loss = jnp.sum(sq_err, axis=(-2, -1)) / jnp.maximum(
        jnp.sum(loss_mask, axis=(-2, -1)), 1.0
    )
    return jnp.mean(per_sample_loss)


def train_autodagger_sft(
    cfg: SFTConfig,
    *,
    out_dir: str | Path,
    rescue_records: Sequence[Mapping[str, Any]] | None = None,
    dataset: AutoDaggerSFTDataset | None = None,
    heldout_anchor_batch: tuple[dict[str, Any], np.ndarray, np.ndarray] | None = None,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    cotrain_cache_dir: str | Path | None = DEFAULT_COTRAIN_CACHE_DIR,
    stage_a_abort_step: int | None = None,
    stage_a_max_drift: float | None = None,
) -> dict[str, Any]:
    """Fine-tune G0 with cumulative recoveries and successful base rollouts."""
    os.environ.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import flax.nnx as nnx
    import flax.traverse_util as traverse_util
    import jax
    import jax.numpy as jnp
    import optax
    from openpi.models import model as model_lib
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import nnx_utils, normalize

    t0 = time.monotonic()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(ckpt_dir)

    norm_stats = normalize.load(ckpt_path / "assets")
    if dataset is None:
        if rescue_records is None:
            raise ValueError("Either `dataset` or `rescue_records` must be provided")
        dataset = load_autodagger_sft_dataset(
            rescue_records=rescue_records,
            cotrain_cache_dir=cotrain_cache_dir,
            norm_stats=norm_stats,
            cfg=cfg,
        )

    from openpi.training import weight_loaders

    active_regex_str = cfg.trainable_path_regex
    active_re = re.compile(active_regex_str)
    trainable_filter = nnx.All(
        nnx.Param,
        nnx_utils.PathRegex(active_regex_str),
    )

    pi0_cfg = Pi0Config(
        pi05=True,
        action_dim=ACTION_DIM,
        action_horizon=ACTION_HORIZON,
        max_token_len=PROMPT_MAX_TOKENS,
        paligemma_variant="gemma_2b_lora" if cfg.uses_vlm_lora else "gemma_2b",
        action_expert_variant="gemma_300m",
    )

    gpu_devs_active = [d for d in jax.devices() if d.platform != "cpu"]
    train_dev = gpu_devs_active[0] if gpu_devs_active else jax.devices("cpu")[0]
    cpu_dev_host = jax.devices("cpu")[0]

    rescue_task_keys = sorted(dataset.rescue_pools.keys())
    enable_pcgrad = bool(cfg.use_cross_task_pcgrad and len(rescue_task_keys) >= 2)
    accum_steps = int(cfg.grad_accum_steps)
    micro_bsz = int(cfg.batch_size) // accum_steps
    disable_pmap = os.environ.get("AUTORESCUE_DISABLE_PMAP", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    n_dp = select_data_parallel_device_count(
        len(gpu_devs_active),
        accum_steps,
        enable_pcgrad=enable_pcgrad,
        disable_pmap=disable_pmap,
    )
    use_pmap = n_dp >= 2
    dp_devs = gpu_devs_active[:n_dp]

    if cfg.uses_vlm_lora:
        with jax.default_device(cpu_dev_host), override_openpi_vlm_lora_rank(cfg.vlm_lora_rank):
            init_model = pi0_cfg.create(jax.random.key(cfg.seed))
            graphdef, init_st = nnx.split(init_model)
            merged_pure = weight_loaders.CheckpointWeightLoader(str(ckpt_path / "params")).load(
                init_st.to_pure_dict()
            )
            flat_merged = traverse_util.flatten_dict(merged_pure, sep="/")
            for k, arr in list(flat_merged.items()):
                target_dt = jnp.float32 if active_re.search(k) else jnp.bfloat16
                if "lora" in str(k) and str(k).endswith("lora_b"):
                    flat_merged[k] = jnp.zeros_like(jnp.asarray(arr, dtype=target_dt))
                else:
                    flat_merged[k] = jnp.asarray(arr, dtype=target_dt)
            init_st.replace_by_pure_dict(traverse_util.unflatten_dict(flat_merged, sep="/"))
            del merged_pure, flat_merged, init_model
        if use_pmap:
            state = init_st
        else:
            state = jax.device_put(init_st, train_dev) if gpu_devs_active else init_st
        del init_st
    else:
        raw_params = model_lib.restore_params(ckpt_path / "params", dtype=jnp.bfloat16)
        model = pi0_cfg.load(raw_params)
        del raw_params
        graphdef, state = nnx.split(model)
        state = nnx_utils.state_map(
            state,
            trainable_filter,
            lambda p: p.replace(p.value.astype(jnp.float32)),
        )

    l2sp_wd = float(cfg.l2sp_weight_decay)
    loss_modifier_fn = None
    hook_sha256s: dict[str, str] = dict(getattr(dataset, "hook_sha256s", {}) or {})
    if cfg.loss_modifier_hook_path:
        from .plugin_hooks import apply_loss_modifier_hook, load_hook_callable

        loss_modifier_fn, lm_sha = load_hook_callable(
            cfg.loss_modifier_hook_path, hook_kind="loss_modifier"
        )
        hook_sha256s["loss_modifier"] = lm_sha
    else:
        apply_loss_modifier_hook = None  # type: ignore[assignment]

    offload_ema_to_cpu = os.environ.get("AUTORESCUE_CPU_EMA", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    _cpu_sync_env = os.environ.get("AUTORESCUE_CPU_SYNC_EVERY", "").strip()
    cpu_sync_every = max(1, int(_cpu_sync_env)) if _cpu_sync_env.isdigit() else 1

    init_trainable = state.filter(trainable_filter)
    ema_trainable = (
        jax.device_put(jax.tree.map(lambda x: x.copy(), init_trainable), cpu_dev_host)
        if offload_ema_to_cpu
        else jax.tree.map(lambda x: x.copy(), init_trainable)
    )
    offload_base_to_cpu = bool(offload_ema_to_cpu and loss_modifier_fn is None and l2sp_wd > 0.0)
    if l2sp_wd > 0.0 or loss_modifier_fn is not None:
        if offload_base_to_cpu:
            # G0 weights on disk are native bfloat16 (and LoRA lora_b is exact 0.0), so storing the
            # CPU-offloaded L2-SP anchor in bfloat16 is lossless while halving PCIe transfer volume.
            with jax.default_device(cpu_dev_host):
                base_trainable = jax.tree.map(
                    lambda x: jax.device_put(x, cpu_dev_host).astype(jnp.bfloat16),
                    init_trainable,
                )
        else:
            base_trainable = jax.tree.map(lambda x: x.copy(), init_trainable)
    else:
        base_trainable = None
    base_trainable_flat = (
        traverse_util.flatten_dict(base_trainable.to_pure_dict(), sep="/")
        if (loss_modifier_fn is not None and base_trainable is not None)
        else None
    )

    # Double-verify parameter firewall on live model keys
    flat_check = traverse_util.flatten_dict(ema_trainable.to_pure_dict(), sep="/")
    if not flat_check:
        raise RuntimeError("trainable_filter matched 0 parameters on Pi0 model!")
    for k in flat_check:
        if not active_re.search(k):
            raise AssertionError(f"Unexpected parameter leaked through trainable_filter ({cfg.freeze_mode}): {k}")
    n_trainable_params = int(sum(int(np.prod(v.shape)) for v in flat_check.values()))
    freeze_prefix_grad = cfg.freeze_mode != "siglip_and_vlm_lora_and_action_expert"
    print(
        f"[AutoDaggerSFT:{cfg.round_id}] freeze_mode={cfg.freeze_mode} | "
        f"trainable_tensors={len(flat_check)} | trainable_params={n_trainable_params:,} | "
        f"stop_prefix_grad={freeze_prefix_grad} | cpu_ema={offload_ema_to_cpu} | "
        f"cpu_l2sp_base={offload_base_to_cpu} | cpu_sync_every={cpu_sync_every} | "
        f"data_parallel_gpus={n_dp}/{max(1, len(gpu_devs_active))}",
        flush=True,
    )
    del flat_check

    lr_horizon = cfg.effective_lr_horizon
    if cfg.warmup_steps is not None and int(cfg.warmup_steps) >= 1:
        warmup_steps = min(int(cfg.warmup_steps), max(1, lr_horizon - 1))
    else:
        warmup_steps = max(1, min(100, lr_horizon // 10)) if lr_horizon < 200 else max(20, min(100, lr_horizon // 10))
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=cfg.lr / float(warmup_steps + 1),
        peak_value=cfg.lr,
        warmup_steps=warmup_steps,
        decay_steps=lr_horizon,
        end_value=cfg.lr * 0.1,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adamw(
            learning_rate=lr_sched,
            b1=0.9,
            b2=0.95,
            eps=1.0e-8,
            weight_decay=float(cfg.adamw_weight_decay),
        ),
    )
    if use_pmap:
        with jax.default_device(cpu_dev_host):
            opt_state = jax.tree.map(
                lambda x: jnp.asarray(x),
                tx.init(jax.device_put(init_trainable, cpu_dev_host)),
            )
    else:
        opt_state = jax.tree.map(lambda x: jnp.asarray(x), tx.init(init_trainable))
    del init_trainable

    target_ema = float(cfg.ema_decay)
    use_ema_warmup = bool(cfg.ema_warmup)
    vis_lr_scale = float(cfg.vision_lr_scale)
    scale_vision_updates = (
        cfg.freeze_mode == "siglip_and_vlm_lora_and_action_expert" and abs(vis_lr_scale - 1.0) > 1.0e-8
    )
    vision_filter = nnx.All(nnx.Param, nnx_utils.PathRegex(r".*img.*"))
    act_lr_scale = float(cfg.action_expert_lr_scale)
    scale_action_updates = cfg.freeze_mode != "vlm_lora_only" and abs(act_lr_scale - 1.0) > 1.0e-8
    action_expert_filter = nnx.All(nnx.Param, nnx_utils.PathRegex(ACTION_EXPERT_PATH_REGEX))

    from functools import partial

    dp_mesh = jax.sharding.Mesh(np.array(dp_devs), axis_names=("data",)) if use_pmap else None
    dp_sharding = (
        jax.sharding.NamedSharding(dp_mesh, jax.sharding.PartitionSpec("data")) if use_pmap else None
    )

    def _replicate_to_dp(tree: Any) -> Any:
        if tree is None:
            return None

        def _rep_leaf(x: Any) -> Any:
            if hasattr(x, "devices") and cpu_dev_host in x.devices():
                with jax.default_device(cpu_dev_host):
                    arr = x[jnp.newaxis, ...]
                shards = [jax.device_put(arr, d) for d in dp_devs]
                return jax.make_array_from_single_device_arrays(
                    (n_dp, *arr.shape[1:]), dp_sharding, shards
                )
            arr = np.asarray(x)[np.newaxis, ...]
            shards = [jax.device_put(arr, d) for d in dp_devs]
            return jax.make_array_from_single_device_arrays(
                (n_dp, *arr.shape[1:]), dp_sharding, shards
            )

        return jax.tree.map(_rep_leaf, tree)

    def _shard_np_to_dp(arr: np.ndarray, *, dtype: Any) -> Any:
        a = np.asarray(arr, dtype=dtype)
        shards = [jax.device_put(a[i : i + 1], d) for i, d in enumerate(dp_devs)]
        return jax.make_array_from_single_device_arrays(a.shape, dp_sharding, shards)

    def _extract_dev0_to_cpu(sharded_tree: Any) -> Any:
        with jax.default_device(cpu_dev_host):
            return jax.tree.map(
                lambda x: jax.device_put(x.addressable_shards[0].data, cpu_dev_host)[0],
                sharded_tree,
            )

    def _make_dp_rngs(step_rng_key: Any, base_offset: int) -> Any:
        shards = [
            jax.device_put(jax.random.fold_in(step_rng_key, base_offset + d)[None], dev)
            for d, dev in enumerate(dp_devs)
        ]
        return jax.make_array_from_single_device_arrays((n_dp,), dp_sharding, shards)

    def _to_jax_pmap_batch(batch_tuple):
        obs_d, act_np, mask_np = batch_tuple
        obs_jax = model_lib.Observation(
            images={
                k: _shard_np_to_dp(v, dtype=np.float32) for k, v in obs_d["image"].items()
            },
            image_masks={
                k: _shard_np_to_dp(v, dtype=np.bool_) for k, v in obs_d["image_mask"].items()
            },
            state=_shard_np_to_dp(obs_d["state"], dtype=np.float32),
            tokenized_prompt=_shard_np_to_dp(obs_d["tokenized_prompt"], dtype=np.int32),
            tokenized_prompt_mask=_shard_np_to_dp(obs_d["tokenized_prompt_mask"], dtype=np.bool_),
        )
        return (
            obs_jax,
            _shard_np_to_dp(act_np, dtype=np.float32),
            _shard_np_to_dp(mask_np, dtype=np.float32),
        )

    state_rep: Any = None
    opt_state_rep: Any = None
    ema_rep: Any = None
    base_tr_rep_static: Any = None
    base_tr_flat_rep: Any = None
    if use_pmap:
        state_rep = _replicate_to_dp(state)
        del state
        state = None  # type: ignore[assignment]
        opt_state_rep = _replicate_to_dp(opt_state)
        del opt_state
        opt_state = None  # type: ignore[assignment]
        if not offload_ema_to_cpu:
            ema_rep = _replicate_to_dp(ema_trainable)
            del ema_trainable
            ema_trainable = None  # type: ignore[assignment]
        if not offload_base_to_cpu and base_trainable is not None:
            base_tr_rep_static = _replicate_to_dp(base_trainable)
            del base_trainable
            base_trainable = None
        if base_trainable_flat is not None:
            base_tr_flat_rep = _replicate_to_dp(base_trainable_flat)
            del base_trainable_flat
            base_trainable_flat = None

    @jax.jit
    def micro_grad_fn(st, rng, obs, actions, loss_mask):
        m = nnx.merge(graphdef, st)
        m.train()

        def loss_fn(mod):
            base_loss = compute_masked_flow_loss_jax(
                mod,
                rng,
                obs,
                actions,
                loss_mask,
                train=True,
                stop_prefix_grad=freeze_prefix_grad,
            )
            if loss_modifier_fn is not None and apply_loss_modifier_hook is not None:
                cur_tr_flat = traverse_util.flatten_dict(
                    nnx.state(mod, trainable_filter).to_pure_dict(), sep="/"
                )
                return apply_loss_modifier_hook(
                    loss_modifier_fn,
                    base_loss,
                    actions,
                    loss_mask,
                    cur_tr_flat,
                    base_trainable_flat,
                )
            return base_loss

        diff_state = nnx.DiffState(0, trainable_filter)
        return nnx.value_and_grad(loss_fn, argnums=diff_state)(m)

    @partial(jax.jit, donate_argnums=(0, 1, 2, 4))
    def apply_grads_fn(st, ema_tr, opt_st, step_zero_based, grads, base_tr):
        trainable_params = st.filter(trainable_filter)
        updates, new_opt_st = tx.update(grads, opt_st, trainable_params)
        if scale_vision_updates:
            updates = nnx_utils.state_map(
                updates,
                vision_filter,
                lambda p: p.replace(p.value * jnp.float32(vis_lr_scale)),
            )
        if scale_action_updates:
            updates = nnx_utils.state_map(
                updates,
                action_expert_filter,
                lambda p: p.replace(p.value * jnp.float32(act_lr_scale)),
            )
        new_trainable = optax.apply_updates(trainable_params, updates)

        lr_t = lr_sched(step_zero_based)
        if l2sp_wd > 0.0 and base_tr is not None:
            lr_scale = lr_t / jnp.float32(max(cfg.lr, 1.0e-12))
            pull = jnp.float32(l2sp_wd) * lr_scale
            new_trainable = jax.tree.map(
                lambda p_new, p_old, p_base: p_new - pull * (p_old - p_base.astype(jnp.float32)),
                new_trainable,
                trainable_params,
                base_tr,
            )

        m = nnx.merge(graphdef, st)
        nnx.update(m, new_trainable)
        new_st = nnx.state(m)

        if target_ema > 0.0:
            if use_ema_warmup:
                s_f = jnp.float32(step_zero_based + 1)
                eff_d = jnp.minimum(jnp.float32(target_ema), (1.0 + s_f) / (10.0 + s_f))
            else:
                eff_d = jnp.float32(target_ema)
            new_ema = jax.tree.map(
                lambda e_val, c_val: eff_d * e_val + (1.0 - eff_d) * c_val,
                ema_tr,
                new_trainable,
            )
        else:
            new_ema = new_trainable

        return new_st, new_ema, new_opt_st, optax.global_norm(grads), lr_t

    @partial(jax.jit, donate_argnums=(0, 1, 3))
    def apply_grads_no_ema_fn(st, opt_st, step_zero_based, grads, base_tr, l2sp_mult):
        trainable_params = st.filter(trainable_filter)
        updates, new_opt_st = tx.update(grads, opt_st, trainable_params)
        if scale_vision_updates:
            updates = nnx_utils.state_map(
                updates,
                vision_filter,
                lambda p: p.replace(p.value * jnp.float32(vis_lr_scale)),
            )
        if scale_action_updates:
            updates = nnx_utils.state_map(
                updates,
                action_expert_filter,
                lambda p: p.replace(p.value * jnp.float32(act_lr_scale)),
            )
        new_trainable = optax.apply_updates(trainable_params, updates)

        lr_t = lr_sched(step_zero_based)
        if l2sp_wd > 0.0 and base_tr is not None:
            lr_scale = lr_t / jnp.float32(max(cfg.lr, 1.0e-12))
            pull = jnp.float32(l2sp_wd) * lr_scale * jnp.float32(l2sp_mult)
            new_trainable = jax.tree.map(
                lambda p_new, p_old, p_base: p_new - pull * (p_old - p_base.astype(jnp.float32)),
                new_trainable,
                trainable_params,
                base_tr,
            )

        m = nnx.merge(graphdef, st)
        nnx.update(m, new_trainable)
        new_st = nnx.state(m)
        return new_st, new_opt_st, optax.global_norm(grads), lr_t

    if use_pmap:
        @partial(jax.pmap, axis_name="data", devices=dp_devs)
        def pmap_micro_grad_fn(st, rng, obs, actions, loss_mask, base_tr_flat):
            m = nnx.merge(graphdef, st)
            m.train()

            def loss_fn(mod):
                base_loss = compute_masked_flow_loss_jax(
                    mod,
                    rng,
                    obs,
                    actions,
                    loss_mask,
                    train=True,
                    stop_prefix_grad=freeze_prefix_grad,
                )
                if loss_modifier_fn is not None and apply_loss_modifier_hook is not None:
                    cur_tr_flat = traverse_util.flatten_dict(
                        nnx.state(mod, trainable_filter).to_pure_dict(), sep="/"
                    )
                    return apply_loss_modifier_hook(
                        loss_modifier_fn,
                        base_loss,
                        actions,
                        loss_mask,
                        cur_tr_flat,
                        base_tr_flat,
                    )
                return base_loss

            diff_state = nnx.DiffState(0, trainable_filter)
            return nnx.value_and_grad(loss_fn, argnums=diff_state)(m)

        @partial(jax.pmap, axis_name="data", devices=dp_devs, in_axes=(0, None), donate_argnums=(0,))
        def pmap_scale_grads(grads, scale):
            return jax.tree.map(lambda g: g * scale, grads)

        @partial(jax.pmap, axis_name="data", devices=dp_devs, in_axes=(0, 0, None), donate_argnums=(0, 1))
        def pmap_accum_grads(acc_g, grads, scale):
            return jax.tree.map(lambda a, g: a + g * scale, acc_g, grads)

        @partial(
            jax.pmap,
            axis_name="data",
            devices=dp_devs,
            in_axes=(0, 0, None, 0, 0, 0, None),
            donate_argnums=(0, 1, 3),
        )
        def pmap_apply_grads_no_ema_fn(
            st, opt_st, step_zero_based, local_grads, local_loss, base_tr, l2sp_mult
        ):
            grads = jax.tree.map(
                lambda g: jax.lax.pmean(g.astype(jnp.bfloat16), axis_name="data").astype(jnp.float32),
                local_grads,
            )
            mean_loss = jax.lax.pmean(local_loss, axis_name="data")
            trainable_params = st.filter(trainable_filter)
            updates, new_opt_st = tx.update(grads, opt_st, trainable_params)
            if scale_vision_updates:
                updates = nnx_utils.state_map(
                    updates,
                    vision_filter,
                    lambda p: p.replace(p.value * jnp.float32(vis_lr_scale)),
                )
            if scale_action_updates:
                updates = nnx_utils.state_map(
                    updates,
                    action_expert_filter,
                    lambda p: p.replace(p.value * jnp.float32(act_lr_scale)),
                )
            new_trainable = optax.apply_updates(trainable_params, updates)

            lr_t = lr_sched(step_zero_based)
            if l2sp_wd > 0.0 and base_tr is not None:
                lr_scale = lr_t / jnp.float32(max(cfg.lr, 1.0e-12))
                pull = jnp.float32(l2sp_wd) * lr_scale * jnp.float32(l2sp_mult)
                new_trainable = jax.tree.map(
                    lambda p_new, p_old, p_base: p_new - pull * (p_old - p_base.astype(jnp.float32)),
                    new_trainable,
                    trainable_params,
                    base_tr,
                )

            m = nnx.merge(graphdef, st)
            nnx.update(m, new_trainable)
            new_st = nnx.state(m)
            return new_st, new_opt_st, optax.global_norm(grads), lr_t, mean_loss

        @partial(
            jax.pmap,
            axis_name="data",
            devices=dp_devs,
            in_axes=(0, 0, None, 0, 0),
            donate_argnums=(0, 1, 3),
        )
        def pmap_apply_grads_no_ema_nol2sp_fn(st, opt_st, step_zero_based, local_grads, local_loss):
            grads = jax.tree.map(
                lambda g: jax.lax.pmean(g.astype(jnp.bfloat16), axis_name="data").astype(jnp.float32),
                local_grads,
            )
            mean_loss = jax.lax.pmean(local_loss, axis_name="data")
            trainable_params = st.filter(trainable_filter)
            updates, new_opt_st = tx.update(grads, opt_st, trainable_params)
            if scale_vision_updates:
                updates = nnx_utils.state_map(
                    updates,
                    vision_filter,
                    lambda p: p.replace(p.value * jnp.float32(vis_lr_scale)),
                )
            if scale_action_updates:
                updates = nnx_utils.state_map(
                    updates,
                    action_expert_filter,
                    lambda p: p.replace(p.value * jnp.float32(act_lr_scale)),
                )
            new_trainable = optax.apply_updates(trainable_params, updates)
            lr_t = lr_sched(step_zero_based)
            m = nnx.merge(graphdef, st)
            nnx.update(m, new_trainable)
            new_st = nnx.state(m)
            return new_st, new_opt_st, optax.global_norm(grads), lr_t, mean_loss

        @partial(
            jax.pmap,
            axis_name="data",
            devices=dp_devs,
            in_axes=(0, 0, 0, None, 0, 0, 0),
            donate_argnums=(0, 1, 2, 4),
        )
        def pmap_apply_grads_fn(st, ema_tr, opt_st, step_zero_based, local_grads, local_loss, base_tr):
            grads = jax.tree.map(
                lambda g: jax.lax.pmean(g.astype(jnp.bfloat16), axis_name="data").astype(jnp.float32),
                local_grads,
            )
            mean_loss = jax.lax.pmean(local_loss, axis_name="data")
            trainable_params = st.filter(trainable_filter)
            updates, new_opt_st = tx.update(grads, opt_st, trainable_params)
            if scale_vision_updates:
                updates = nnx_utils.state_map(
                    updates,
                    vision_filter,
                    lambda p: p.replace(p.value * jnp.float32(vis_lr_scale)),
                )
            if scale_action_updates:
                updates = nnx_utils.state_map(
                    updates,
                    action_expert_filter,
                    lambda p: p.replace(p.value * jnp.float32(act_lr_scale)),
                )
            new_trainable = optax.apply_updates(trainable_params, updates)

            lr_t = lr_sched(step_zero_based)
            if l2sp_wd > 0.0 and base_tr is not None:
                lr_scale = lr_t / jnp.float32(max(cfg.lr, 1.0e-12))
                pull = jnp.float32(l2sp_wd) * lr_scale
                new_trainable = jax.tree.map(
                    lambda p_new, p_old, p_base: p_new - pull * (p_old - p_base.astype(jnp.float32)),
                    new_trainable,
                    trainable_params,
                    base_tr,
                )

            m = nnx.merge(graphdef, st)
            nnx.update(m, new_trainable)
            new_st = nnx.state(m)

            if target_ema > 0.0:
                if use_ema_warmup:
                    s_f = jnp.float32(step_zero_based + 1)
                    eff_d = jnp.minimum(jnp.float32(target_ema), (1.0 + s_f) / (10.0 + s_f))
                else:
                    eff_d = jnp.float32(target_ema)
                new_ema = jax.tree.map(
                    lambda e_val, c_val: eff_d * e_val + (1.0 - eff_d) * c_val,
                    ema_tr,
                    new_trainable,
                )
            else:
                new_ema = new_trainable

            return new_st, new_ema, new_opt_st, optax.global_norm(grads), lr_t, mean_loss

        @partial(jax.pmap, axis_name="data", devices=dp_devs)
        def pmap_eval_loss_fn(st_base, eval_tr, rng, obs, actions, loss_mask):
            m = nnx.merge(graphdef, st_base)
            nnx.update(m, eval_tr)
            m.eval()
            return compute_masked_flow_loss_jax(m, rng, obs, actions, loss_mask, train=False)

    @jax.jit
    def _eval_loss_jit(st_base, eval_tr, rng, obs, actions, loss_mask):
        m = nnx.merge(graphdef, st_base)
        nnx.update(m, eval_tr)
        m.eval()
        return compute_masked_flow_loss_jax(m, rng, obs, actions, loss_mask, train=False)

    def eval_loss_with_trainable(st_base, eval_tr, rng, obs, actions, loss_mask) -> float:
        total_n = int(actions.shape[0])
        if total_n <= micro_bsz:
            return float(_eval_loss_jit(st_base, eval_tr, rng, obs, actions, loss_mask))
        weighted_sum = 0.0
        for idx_s in range(0, total_n, micro_bsz):
            idx_e = min(total_n, idx_s + micro_bsz)
            sub_obs = jax.tree.map(lambda x, _s=idx_s, _e=idx_e: x[_s:_e], obs)
            sub_rng = jax.random.fold_in(rng, idx_s)
            sub_l = float(
                _eval_loss_jit(st_base, eval_tr, sub_rng, sub_obs, actions[idx_s:idx_e], loss_mask[idx_s:idx_e])
            )
            weighted_sum += sub_l * float(idx_e - idx_s)
        return weighted_sum / float(total_n)

    def to_jax_batch(batch_tuple):
        obs_d, act_np, mask_np = batch_tuple
        obs_jax = model_lib.Observation(
            images={
                k: jnp.asarray(v, dtype=jnp.float32) for k, v in obs_d["image"].items()
            },
            image_masks={
                k: jnp.asarray(v, dtype=jnp.bool_) for k, v in obs_d["image_mask"].items()
            },
            state=jnp.asarray(obs_d["state"], dtype=jnp.float32),
            tokenized_prompt=jnp.asarray(obs_d["tokenized_prompt"], dtype=jnp.int32),
            tokenized_prompt_mask=jnp.asarray(obs_d["tokenized_prompt_mask"], dtype=jnp.bool_),
        )
        return obs_jax, jnp.asarray(act_np, dtype=jnp.float32), jnp.asarray(mask_np, dtype=jnp.float32)

    train_anchor_raw = dataset.build_fixed_cotrain_anchor_batch(batch_size=cfg.batch_size, seed=42)
    anchor_source = "heldout_g0" if heldout_anchor_batch is not None else "train_cotrain_fallback"
    anchor_raw = heldout_anchor_batch if heldout_anchor_batch is not None else train_anchor_raw
    anchor_rng = jax.random.key(42)

    def _eval_raw_anchor(st_base, eval_tr, raw_b) -> float:
        if use_pmap:
            obs_d, act_np, mask_np = raw_b
            total_n = int(act_np.shape[0])
            eval_tr_rep = _replicate_to_dp(eval_tr) if offload_ema_to_cpu else eval_tr
            step_n = n_dp * micro_bsz
            weighted_sum = 0.0
            try:
                for idx_s in range(0, total_n, step_n):
                    idx_e = min(total_n, idx_s + step_n)
                    c_n = idx_e - idx_s
                    if c_n >= n_dp and c_n % n_dp == 0:
                        dev_b = c_n // n_dp
                        sub_obs_d = {
                            "image": {
                                k: v[idx_s:idx_e].reshape(n_dp, dev_b, *v.shape[1:])
                                for k, v in obs_d["image"].items()
                            },
                            "image_mask": {
                                k: v[idx_s:idx_e].reshape(n_dp, dev_b, *v.shape[1:])
                                for k, v in obs_d["image_mask"].items()
                            },
                            "state": obs_d["state"][idx_s:idx_e].reshape(n_dp, dev_b, *obs_d["state"].shape[1:]),
                            "tokenized_prompt": obs_d["tokenized_prompt"][idx_s:idx_e].reshape(
                                n_dp, dev_b, *obs_d["tokenized_prompt"].shape[1:]
                            ),
                            "tokenized_prompt_mask": obs_d["tokenized_prompt_mask"][idx_s:idx_e].reshape(
                                n_dp, dev_b, *obs_d["tokenized_prompt_mask"].shape[1:]
                            ),
                        }
                        sub_act = act_np[idx_s:idx_e].reshape(n_dp, dev_b, *act_np.shape[1:])
                        sub_mask = mask_np[idx_s:idx_e].reshape(n_dp, dev_b, *mask_np.shape[1:])
                        aj_sh = _to_jax_pmap_batch((sub_obs_d, sub_act, sub_mask))
                        r_sh = _make_dp_rngs(anchor_rng, idx_s)
                        losses_dp = pmap_eval_loss_fn(st_base, eval_tr_rep, r_sh, *aj_sh)
                        weighted_sum += float(np.mean(np.asarray(losses_dp))) * float(c_n)
                        del aj_sh, r_sh, losses_dp
                    else:
                        for i_single in range(idx_s, idx_e):
                            one_obs_d = {
                                "image": {
                                    k: np.repeat(v[i_single : i_single + 1][None, ...], n_dp, axis=0)
                                    for k, v in obs_d["image"].items()
                                },
                                "image_mask": {
                                    k: np.repeat(v[i_single : i_single + 1][None, ...], n_dp, axis=0)
                                    for k, v in obs_d["image_mask"].items()
                                },
                                "state": np.repeat(obs_d["state"][i_single : i_single + 1][None, ...], n_dp, axis=0),
                                "tokenized_prompt": np.repeat(
                                    obs_d["tokenized_prompt"][i_single : i_single + 1][None, ...], n_dp, axis=0
                                ),
                                "tokenized_prompt_mask": np.repeat(
                                    obs_d["tokenized_prompt_mask"][i_single : i_single + 1][None, ...], n_dp, axis=0
                                ),
                            }
                            one_act = np.repeat(act_np[i_single : i_single + 1][None, ...], n_dp, axis=0)
                            one_mask = np.repeat(mask_np[i_single : i_single + 1][None, ...], n_dp, axis=0)
                            aj_sh = _to_jax_pmap_batch((one_obs_d, one_act, one_mask))
                            r_sh = _make_dp_rngs(anchor_rng, i_single)
                            losses_dp = pmap_eval_loss_fn(st_base, eval_tr_rep, r_sh, *aj_sh)
                            weighted_sum += float(np.asarray(losses_dp)[0])
                            del aj_sh, r_sh, losses_dp
            finally:
                if offload_ema_to_cpu:
                    del eval_tr_rep
            return weighted_sum / float(max(1, total_n))
        aj = to_jax_batch(raw_b)
        eval_tr_dev = jax.device_put(eval_tr, train_dev) if offload_ema_to_cpu else eval_tr
        val = float(eval_loss_with_trainable(st_base, eval_tr_dev, anchor_rng, *aj))
        del aj, eval_tr_dev
        return val

    cotrain_anchor_loss_0: float | None = None
    if anchor_raw is not None:
        cotrain_anchor_loss_0 = _eval_raw_anchor(
            state_rep if use_pmap else state,
            ema_trainable if (offload_ema_to_cpu or not use_pmap) else ema_rep,
            anchor_raw,
        )
    train_anchor_loss_0: float | None = None
    if heldout_anchor_batch is not None and train_anchor_raw is not None:
        train_anchor_loss_0 = _eval_raw_anchor(
            state_rep if use_pmap else state,
            ema_trainable if (offload_ema_to_cpu or not use_pmap) else ema_rep,
            train_anchor_raw,
        )

    np_rng = np.random.Generator(np.random.PCG64(cfg.seed))
    jax_rng = jax.random.key(cfg.seed)
    save_set = set(int(s) for s in cfg.save_steps if 1 <= int(s) <= cfg.steps) | {int(cfg.steps)}
    _log_every_env = os.environ.get("AUTORESCUE_LOG_EVERY", "").strip()
    log_every = (
        max(1, int(_log_every_env))
        if _log_every_env.isdigit() and int(_log_every_env) >= 1
        else max(25, cfg.steps // 20)
    )

    history: list[dict[str, Any]] = []
    saved_checkpoints: list[dict[str, Any]] = []
    train_t0 = time.monotonic()

    @partial(jax.jit, donate_argnums=(0,))
    def _scale_grads_jit(grads, scale):
        return jax.tree.map(lambda g: g * scale, grads)

    @partial(jax.jit, donate_argnums=(0, 1))
    def _accum_grads_jit(acc_g, grads, scale):
        return jax.tree.map(lambda a, g: a + g * scale, acc_g, grads)

    @partial(jax.jit, backend="cpu", donate_argnums=(0,))
    def _cpu_ema_step_jit(ema_tr, cur_tr, d_f32, od_f32):
        return jax.tree.map(lambda e_val, c_val: d_f32 * e_val + od_f32 * c_val, ema_tr, cur_tr)

    @jax.jit
    def _pcgrad_combine_jit(grad_trees):
        def _proj_leaf(*gs):
            n_t = len(gs)
            proj = []
            for i in range(n_t):
                gi_p = gs[i]
                for j in range(n_t):
                    if i == j:
                        continue
                    gj = gs[j]
                    dot = jnp.sum(gi_p * gj)
                    denom = jnp.sum(gj * gj) + jnp.float32(1.0e-12)
                    gi_p = jnp.where(dot < 0.0, gi_p - (dot / denom) * gj, gi_p)
                proj.append(gi_p)
            acc = proj[0]
            for k in range(1, n_t):
                acc = acc + proj[k]
            return acc * jnp.float32(1.0 / float(n_t))

        return jax.tree.map(_proj_leaf, *grad_trees)

    g_rec_n, g_cot_n = cfg.batch_split_counts(batch_size=cfg.batch_size)
    print(
        f"[AutoDaggerSFT:{cfg.round_id}] global_batch_split: batch_size={cfg.batch_size} "
        f"(rescue={g_rec_n}, cotrain={g_cot_n}, cotrain_ratio={cfg.effective_cotrain_ratio:.3f}) "
        f"across grad_accum_steps={accum_steps} (micro_bsz={micro_bsz}, dp_gpus={n_dp}, "
        f"passes_per_gpu={accum_steps // n_dp})",
        flush=True,
    )
    if enable_pcgrad:
        print(
            f"[AutoDaggerSFT:{cfg.round_id}] Cross-Task PCGrad ENABLED across {len(rescue_task_keys)} tasks: {rescue_task_keys}",
            flush=True,
        )

    aborted_stage_a = False
    last_l2sp_step = 0
    last_ema_step = 0
    for step in range(1, cfg.steps + 1):
        step_rng = jax.random.fold_in(jax_rng, step)
        do_cpu_sync = (
            (cpu_sync_every <= 1)
            or (step == 1)
            or (step % cpu_sync_every == 0)
            or (step in save_set)
        )
        if use_pmap:
            passes_per_dev = accum_steps // n_dp
            inv_p = jnp.float32(1.0 / float(passes_per_dev))
            step_microbatches = dataset.sample_microbatches(
                np_rng,
                batch_size=cfg.batch_size,
                grad_accum_steps=accum_steps,
            )
            pmap_rounds = stack_microbatches_for_pmap(step_microbatches, n_dp)
            acc_grads = None
            acc_loss = None
            for p_idx, raw_round in enumerate(pmap_rounds):
                obs_sh, act_sh, mask_sh = _to_jax_pmap_batch(raw_round)
                round_rngs = _make_dp_rngs(step_rng, p_idx * n_dp)
                m_loss, m_grads = pmap_micro_grad_fn(
                    state_rep, round_rngs, obs_sh, act_sh, mask_sh, base_tr_flat_rep
                )
                if acc_grads is None:
                    acc_loss = m_loss * inv_p if passes_per_dev > 1 else m_loss
                    acc_grads = pmap_scale_grads(m_grads, inv_p) if passes_per_dev > 1 else m_grads
                else:
                    acc_loss = acc_loss + m_loss * inv_p
                    acc_grads = pmap_accum_grads(acc_grads, m_grads, inv_p)
                del obs_sh, act_sh, mask_sh, round_rngs, m_loss, m_grads

            if offload_ema_to_cpu:
                if offload_base_to_cpu and base_trainable is not None:
                    if do_cpu_sync:
                        l2sp_mult_val = float(max(1, step - last_l2sp_step))
                        base_tr_step = _replicate_to_dp(base_trainable)
                        state_rep, opt_state_rep, grad_norm_rep, lr_now_rep, loss_rep = (
                            pmap_apply_grads_no_ema_fn(
                                state_rep,
                                opt_state_rep,
                                jnp.asarray(step - 1, dtype=jnp.int32),
                                acc_grads,
                                acc_loss,
                                base_tr_step,
                                jnp.float32(l2sp_mult_val),
                            )
                        )
                        del base_tr_step
                        last_l2sp_step = step
                    else:
                        state_rep, opt_state_rep, grad_norm_rep, lr_now_rep, loss_rep = (
                            pmap_apply_grads_no_ema_nol2sp_fn(
                                state_rep,
                                opt_state_rep,
                                jnp.asarray(step - 1, dtype=jnp.int32),
                                acc_grads,
                                acc_loss,
                            )
                        )
                elif base_tr_rep_static is not None and l2sp_wd > 0.0:
                    state_rep, opt_state_rep, grad_norm_rep, lr_now_rep, loss_rep = (
                        pmap_apply_grads_no_ema_fn(
                            state_rep,
                            opt_state_rep,
                            jnp.asarray(step - 1, dtype=jnp.int32),
                            acc_grads,
                            acc_loss,
                            base_tr_rep_static,
                            jnp.float32(1.0),
                        )
                    )
                else:
                    state_rep, opt_state_rep, grad_norm_rep, lr_now_rep, loss_rep = (
                        pmap_apply_grads_no_ema_nol2sp_fn(
                            state_rep,
                            opt_state_rep,
                            jnp.asarray(step - 1, dtype=jnp.int32),
                            acc_grads,
                            acc_loss,
                        )
                    )
                del acc_grads, acc_loss
                if do_cpu_sync:
                    cur_tr_cpu = _extract_dev0_to_cpu(state_rep.filter(trainable_filter))
                    if target_ema > 0.0:
                        eff_d_f = (
                            min(target_ema, (1.0 + float(step)) / (10.0 + float(step)))
                            if use_ema_warmup
                            else target_ema
                        )
                        ema_steps = max(1, step - last_ema_step)
                        eff_d_k = eff_d_f ** float(ema_steps)
                        _d_f32 = np.float32(eff_d_k)
                        _one_m_d_f32 = np.float32(1.0 - eff_d_k)
                        ema_trainable = _cpu_ema_step_jit(ema_trainable, cur_tr_cpu, _d_f32, _one_m_d_f32)
                    else:
                        ema_trainable = cur_tr_cpu
                    del cur_tr_cpu
                    last_ema_step = step
            else:
                base_tr_step = (
                    _replicate_to_dp(base_trainable)
                    if (offload_base_to_cpu and base_trainable is not None)
                    else base_tr_rep_static
                )
                state_rep, ema_rep, opt_state_rep, grad_norm_rep, lr_now_rep, loss_rep = pmap_apply_grads_fn(
                    state_rep,
                    ema_rep,
                    opt_state_rep,
                    jnp.asarray(step - 1, dtype=jnp.int32),
                    acc_grads,
                    acc_loss,
                    base_tr_step,
                )
                del acc_grads, acc_loss, base_tr_step
            loss = loss_rep[0]
            grad_norm = grad_norm_rep[0]
            lr_now = lr_now_rep[0]
        else:
            acc_grads = None
            acc_loss = jnp.float32(0.0)
            if enable_pcgrad:
                per_task_passes = max(1, accum_steps // len(rescue_task_keys))
                per_task_bsz = micro_bsz * per_task_passes
                inv_tp = jnp.float32(1.0 / float(per_task_passes))
                inv_total = jnp.float32(1.0 / float(len(rescue_task_keys) * per_task_passes))
                task_grad_trees = []
                m_counter = 0
                for tk in rescue_task_keys:
                    tk_grads = None
                    tk_microbatches = dataset.sample_single_task_microbatches(
                        np_rng,
                        tk,
                        batch_size=per_task_bsz,
                        grad_accum_steps=per_task_passes,
                    )
                    for raw_mb in tk_microbatches:
                        obs_jax, act_jax, mask_jax = to_jax_batch(raw_mb)
                        m_rng = jax.random.fold_in(step_rng, m_counter)
                        m_counter += 1
                        m_loss, m_grads = micro_grad_fn(state, m_rng, obs_jax, act_jax, mask_jax)
                        acc_loss = acc_loss + m_loss * inv_total
                        if tk_grads is None:
                            tk_grads = _scale_grads_jit(m_grads, inv_tp) if per_task_passes > 1 else m_grads
                        else:
                            tk_grads = _accum_grads_jit(tk_grads, m_grads, inv_tp)
                    task_grad_trees.append(tk_grads)
                acc_grads = _pcgrad_combine_jit(task_grad_trees)
                del task_grad_trees
            else:
                inv_k = jnp.float32(1.0 / float(accum_steps))
                step_microbatches = dataset.sample_microbatches(
                    np_rng,
                    batch_size=cfg.batch_size,
                    grad_accum_steps=accum_steps,
                )
                for m_idx, raw_mb in enumerate(step_microbatches):
                    obs_jax, act_jax, mask_jax = to_jax_batch(raw_mb)
                    m_rng = jax.random.fold_in(step_rng, m_idx)
                    m_loss, m_grads = micro_grad_fn(state, m_rng, obs_jax, act_jax, mask_jax)
                    acc_loss = acc_loss + m_loss * inv_k
                    if acc_grads is None:
                        acc_grads = _scale_grads_jit(m_grads, inv_k) if accum_steps > 1 else m_grads
                    else:
                        acc_grads = _accum_grads_jit(acc_grads, m_grads, inv_k)

            if offload_ema_to_cpu:
                if offload_base_to_cpu and base_trainable is not None:
                    if do_cpu_sync:
                        l2sp_mult_val = float(max(1, step - last_l2sp_step))
                        base_tr_step = jax.device_put(base_trainable, train_dev)
                        last_l2sp_step = step
                    else:
                        l2sp_mult_val = 0.0
                        base_tr_step = None
                else:
                    l2sp_mult_val = 1.0
                    base_tr_step = base_trainable
                state, opt_state, grad_norm, lr_now = apply_grads_no_ema_fn(
                    state,
                    opt_state,
                    jnp.asarray(step - 1, dtype=jnp.int32),
                    acc_grads,
                    base_tr_step,
                    jnp.float32(l2sp_mult_val),
                )
                del acc_grads, base_tr_step
                if do_cpu_sync:
                    cur_tr_cpu = jax.device_put(state.filter(trainable_filter), cpu_dev_host)
                    if target_ema > 0.0:
                        eff_d_f = (
                            min(target_ema, (1.0 + float(step)) / (10.0 + float(step)))
                            if use_ema_warmup
                            else target_ema
                        )
                        ema_steps = max(1, step - last_ema_step)
                        eff_d_k = eff_d_f ** float(ema_steps)
                        _d_f32 = np.float32(eff_d_k)
                        _one_m_d_f32 = np.float32(1.0 - eff_d_k)
                        ema_trainable = _cpu_ema_step_jit(ema_trainable, cur_tr_cpu, _d_f32, _one_m_d_f32)
                    else:
                        ema_trainable = cur_tr_cpu
                    del cur_tr_cpu
                    last_ema_step = step
            else:
                state, ema_trainable, opt_state, grad_norm, lr_now = apply_grads_fn(
                    state,
                    ema_trainable,
                    opt_state,
                    jnp.asarray(step - 1, dtype=jnp.int32),
                    acc_grads,
                    base_trainable,
                )
                del acc_grads
            loss = acc_loss

        if step in save_set:
            ema_for_save = (
                _extract_dev0_to_cpu(ema_rep) if (use_pmap and not offload_ema_to_cpu) else ema_trainable
            )
            flat_ema = traverse_util.flatten_dict(ema_for_save.to_pure_dict(), sep="/")
            c_path = out_root / f"step_{step:06d}.npz"
            c_sha = save_flat_trainable_dict_npz(
                flat_ema,
                c_path,
                allowed_path_regex=active_regex_str,
            )

            anchor_loss_k: float | None = None
            anchor_drift: float = 0.0
            eval_state_cur = state_rep if use_pmap else state
            eval_ema_cur = ema_trainable if (offload_ema_to_cpu or not use_pmap) else ema_rep
            if anchor_raw is not None and cotrain_anchor_loss_0 is not None:
                anchor_loss_k = _eval_raw_anchor(eval_state_cur, eval_ema_cur, anchor_raw)
                anchor_drift = (anchor_loss_k - cotrain_anchor_loss_0) / max(
                    abs(cotrain_anchor_loss_0), 1.0e-6
                )

            tr_loss_k: float | None = None
            tr_drift: float | None = None
            if heldout_anchor_batch is not None and train_anchor_raw is not None and train_anchor_loss_0 is not None:
                tr_loss_k = _eval_raw_anchor(eval_state_cur, eval_ema_cur, train_anchor_raw)
                tr_drift = (tr_loss_k - train_anchor_loss_0) / max(abs(train_anchor_loss_0), 1.0e-6)

            saved_checkpoints.append(
                {
                    "step": step,
                    "path": str(c_path),
                    "sha256": c_sha,
                    "anchor_source": anchor_source,
                    "cotrain_anchor_loss": round(anchor_loss_k, 6) if anchor_loss_k is not None else None,
                    "cotrain_anchor_drift": round(float(anchor_drift), 6),
                    "train_cotrain_loss": round(tr_loss_k, 6) if tr_loss_k is not None else None,
                    "train_cotrain_drift": round(float(tr_drift), 6) if tr_drift is not None else None,
                    "passes_anchor_guardrail": bool(anchor_drift <= cfg.max_cotrain_loss_drift),
                }
            )
            prog_tmp = out_root / f".checkpoints_progress.tmp_{os.getpid()}.json"
            prog_tmp.write_text(
                json.dumps(
                    {
                        "round_id": cfg.round_id,
                        "freeze_mode": cfg.freeze_mode,
                        "cotrain_anchor_loss_0": cotrain_anchor_loss_0,
                        "saved_checkpoints": saved_checkpoints,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            prog_tmp.replace(out_root / "checkpoints_progress.json")

        if step == 1 or step % log_every == 0 or step in save_set:
            lv = float(loss)
            gv = float(grad_norm)
            lrv = float(lr_now)
            el = time.monotonic() - train_t0
            history.append(
                {
                    "step": step,
                    "loss": round(lv, 5),
                    "grad_norm": round(gv, 4),
                    "lr": float(f"{lrv:.3e}"),
                    "elapsed_sec": round(el, 1),
                }
            )
            print(
                f"[AutoDaggerSFT:{cfg.round_id}:{cfg.data_mode}] "
                f"step {step:4d}/{cfg.steps} | loss={lv:.5f} | grad={gv:.4f} | "
                f"lr={lrv:.2e} | elapsed={el:.1f}s",
                flush=True,
            )

        if (
            stage_a_abort_step is not None
            and stage_a_max_drift is not None
            and step == int(stage_a_abort_step)
            and saved_checkpoints
            and saved_checkpoints[-1]["step"] == step
            and saved_checkpoints[-1].get("cotrain_anchor_loss") is not None
            and float(saved_checkpoints[-1]["cotrain_anchor_drift"]) > float(stage_a_max_drift)
        ):
            aborted_stage_a = True
            print(
                f"[AutoDaggerSFT:{cfg.round_id}] STAGE-A EARLY ABORT at step {step}: "
                f"anchor_drift={saved_checkpoints[-1]['cotrain_anchor_drift']:+.4f} > "
                f"max={float(stage_a_max_drift):+.4f}",
                flush=True,
            )
            break

    wall_s = time.monotonic() - t0
    summary = {
        "schema": "autodagger_sft_train_summary_v3",
        "round_id": cfg.round_id,
        "data_mode": cfg.data_mode,
        "config": cfg.to_dict(),
        "config_sha256": cfg.config_sha256(dataset_sha256=dataset.dataset_sha256),
        "dataset_sha256": dataset.dataset_sha256,
        "code_commit": _get_git_commit(),
        "base_checkpoint_dir": str(ckpt_path),
        "rescue_episode_count": dataset.rescue_episode_count,
        "cotrain_episode_count": dataset.cotrain_episode_count,
        "verified_task_counts": dict(dataset.verified_task_counts),
        "rescue_seed_list": sorted(
            {int(ep["seed"]) for ep in dataset.episodes if not ep["is_cotrain"] and ep["seed"] >= 0}
        ),
        "total_rescue_raw_steps": dataset.total_rescue_raw_steps,
        "total_rescue_kept_steps": dataset.total_rescue_kept_steps,
        "total_rescue_supervised_steps": dataset.total_rescue_supervised_steps,
        "total_truncated_chunks": dataset.total_truncated_chunks,
        "cotrain_anchor_loss_0": round(cotrain_anchor_loss_0, 6)
        if cotrain_anchor_loss_0 is not None
        else None,
        "saved_checkpoints": saved_checkpoints,
        "history": history,
        "aborted_stage_a": aborted_stage_a,
        "hook_sha256s": hook_sha256s,
        "num_train_gpus": int(n_dp),
        "gpu_hours": round(wall_s * float(n_dp) / 3600.0, 4),
        "wall_seconds": round(wall_s, 2),
    }
    summary_path = out_root / "train_summary.json"
    tmp_sum = out_root / f".train_summary.tmp_{os.getpid()}.json"
    tmp_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp_sum.replace(summary_path)
    write_training_manifest(dataset, out_root, round_id=cfg.round_id)
    return summary


def load_sft_policy(
    delta_npz_path: str | Path | None,
    *,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
) -> Any:
    """Load `G0` (`pi0.5`) and optionally overlay SFT / LoRA / MIT-WSP weights from `delta_npz_path`."""
    os.environ.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import flax.nnx as nnx
    import flax.traverse_util as traverse_util
    import jax
    import jax.numpy as jnp
    from openpi import transforms
    from openpi.models import model as model_lib
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.policies.policy import Policy
    from openpi.policies.robocasa_policy import RobocasaInputs, RobocasaOutputs
    from openpi.shared import normalize
    from openpi.training import weight_loaders

    ckpt_path = Path(ckpt_dir)
    is_pure_g0 = delta_npz_path is None or str(delta_npz_path).strip().upper() in ("", "G0", "NONE")

    has_lora_keys = False
    loaded_flat: dict[str, np.ndarray] = {}
    if not is_pure_g0:
        print(f"[load_sft_policy] Loading delta npz: {delta_npz_path}", flush=True)
        loaded_flat = load_flat_trainable_dict_npz(
            Path(delta_npz_path),
            dtype=np.float32,
            allowed_path_regex=None,
        )
        if not loaded_flat:
            raise ValueError(f"Empty delta checkpoint: {delta_npz_path}")
        has_lora_keys = any("lora" in k for k in loaded_flat)
        print(
            f"[load_sft_policy] Loaded {len(loaded_flat)} tensors (has_lora={has_lora_keys}); merging with base G0...",
            flush=True,
        )

    pi0_cfg = Pi0Config(
        pi05=True,
        action_dim=ACTION_DIM,
        action_horizon=ACTION_HORIZON,
        max_token_len=PROMPT_MAX_TOKENS,
        paligemma_variant="gemma_2b_lora" if has_lora_keys else "gemma_2b",
        action_expert_variant="gemma_300m",
    )

    if has_lora_keys:
        inferred_lora_rank = infer_vlm_lora_rank_from_flat(loaded_flat, default=16)
        cpu_dev = jax.devices("cpu")[0]
        with jax.default_device(cpu_dev), override_openpi_vlm_lora_rank(inferred_lora_rank):
            init_model = pi0_cfg.create(jax.random.key(0))
            graphdef, init_st = nnx.split(init_model)
            merged_pure = weight_loaders.CheckpointWeightLoader(str(ckpt_path / "params")).load(
                init_st.to_pure_dict()
            )
            full_flat = traverse_util.flatten_dict(merged_pure, sep="/")
            for k, arr in list(full_flat.items()):
                if "lora" in str(k) and str(k).endswith("lora_b"):
                    full_flat[k] = np.zeros_like(np.asarray(arr))
            extra = sorted(set(loaded_flat.keys()) - set(full_flat.keys()))
            if extra:
                raise ValueError(f"Unknown LoRA delta keys in {delta_npz_path}: {extra[:5]}")
            for k, arr in loaded_flat.items():
                if tuple(arr.shape) != tuple(full_flat[k].shape):
                    raise ValueError(
                        f"Shape mismatch on {k} in {delta_npz_path}: got {arr.shape}, expected {full_flat[k].shape}"
                    )
                full_flat[k] = arr
            for k in list(full_flat.keys()):
                full_flat[k] = jnp.asarray(full_flat[k], dtype=jnp.bfloat16)
            init_st.replace_by_pure_dict(traverse_util.unflatten_dict(full_flat, sep="/"))
            del merged_pure, full_flat, loaded_flat, init_model
        gpu_devs = [d for d in jax.devices() if d.platform != "cpu"]
        st_gpu = jax.device_put(init_st, gpu_devs[0]) if gpu_devs else init_st
        del init_st
        model = nnx.merge(graphdef, st_gpu)
    else:
        raw_params = model_lib.restore_params(ckpt_path / "params", dtype=jnp.bfloat16)
        model = pi0_cfg.load(raw_params)
        del raw_params
        if not is_pure_g0:
            graphdef, st = nnx.split(model)
            full_flat = traverse_util.flatten_dict(st.to_pure_dict(), sep="/")
            extra = sorted(set(loaded_flat.keys()) - set(full_flat.keys()))
            if extra:
                raise ValueError(f"Unknown delta keys in {delta_npz_path}: {extra[:5]}")
            for k, arr in loaded_flat.items():
                if tuple(arr.shape) != tuple(full_flat[k].shape):
                    raise ValueError(
                        f"Shape mismatch on {k} in {delta_npz_path}: got {arr.shape}, expected {full_flat[k].shape}"
                    )
                full_flat[k] = jnp.asarray(arr, dtype=jnp.bfloat16)
            st.replace_by_pure_dict(traverse_util.unflatten_dict(full_flat, sep="/"))
            del full_flat, loaded_flat
            model = nnx.merge(graphdef, st)
    model.eval()

    norm_stats = normalize.load(ckpt_path / "assets")
    return Policy(
        model,
        transforms=[
            RobocasaInputs(pi0_cfg.action_dim, pi0_cfg.model_type),
            transforms.Normalize(norm_stats, use_quantiles=False),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(
                PaligemmaTokenizer(pi0_cfg.max_token_len),
                discrete_state_input=True,
            ),
            transforms.PadStatesAndActions(pi0_cfg.action_dim),
        ],
        output_transforms=[
            transforms.Unnormalize(norm_stats, use_quantiles=False),
            RobocasaOutputs(),
        ],
    )


SIGLIP_CAMERA_KEYS: tuple[str, str, str] = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


def build_siglip_grid_encoder_fn(policy: Any) -> Any:
    """Build a jitted 4x4 pooled PaliGemma SigLIP grid extractor for the CallHead ensemble.

    Returns a callable `(obs_dict) -> np.ndarray` of shape `(3, 16, 2048)` and dtype `float16`.
    Parameters are passed as jit arguments (never closed over) to avoid XLA constant-folding OOM.
    """
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib

    graphdef, state = nnx.split(policy._model)
    input_transform = policy._input_transform

    def _encode_siglip_grid(st: Any, batch_dict: dict[str, Any]) -> Any:
        m = nnx.merge(graphdef, st)
        obs = model_lib.preprocess_observation(None, model_lib.Observation.from_dict(batch_dict), train=False)
        grids = []
        for cam_key in SIGLIP_CAMERA_KEYS:
            tok = m.PaliGemma.img(obs.images[cam_key], train=False)[0].astype(jnp.float32)  # [B, 256, 2048]
            bsz = tok.shape[0]
            pooled = tok.reshape(bsz, 4, 4, 4, 4, -1).mean(axis=(2, 4)).reshape(bsz, 16, -1)
            grids.append(pooled)
        return jnp.stack(grids, axis=1)  # [B, 3, 16, 2048]

    jitted_encode = jax.jit(_encode_siglip_grid)

    def _extract_one(raw_obs: Mapping[str, Any]) -> np.ndarray:
        transformed = input_transform(dict(raw_obs))
        batch_jax = jax.tree.map(lambda x: jnp.asarray(x)[jnp.newaxis, ...], transformed)
        grid = jitted_encode(state, batch_jax)
        return np.asarray(grid[0], dtype=np.float16)

    return _extract_one


def serve_sft_checkpoint(
    delta_npz_path: str | Path | None,
    *,
    port: int,
    host: str = "127.0.0.1",
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    return_siglip_grid: bool = False,
) -> None:
    """Serve `G0` or `G0 + delta_npz_path` over OpenPI `WebsocketPolicyServer` with explicit noise & SigLIP grid support."""
    os.environ.setdefault("OPENPI_DATA_HOME", DEFAULT_OPENPI_DATA_HOME)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from openpi.serving import websocket_policy_server

    policy = load_sft_policy(delta_npz_path, ckpt_dir=ckpt_dir)
    siglip_extractor_box: dict[str, Any] = {
        "fn": build_siglip_grid_encoder_fn(policy) if return_siglip_grid else None
    }
    metadata = {
        "policy_version": "pi05-sft-v3" if delta_npz_path and str(delta_npz_path).upper() != "G0" else "pi05-baseline",
        "delta_npz": str(delta_npz_path) if delta_npz_path is not None else "G0",
        "base_ckpt": str(ckpt_dir),
        "action_horizon": ACTION_HORIZON,
        "model_action_dim": ACTION_DIM,
        "native_policy_action_dim": 12,
        "max_token_len": PROMPT_MAX_TOKENS,
        "num_denoising_steps": 10,
        "supports_explicit_noise": True,
        "supports_siglip_grid": True,
        "default_return_siglip_grid": bool(return_siglip_grid),
    }

    class CountedExplicitNoisePolicy:
        calls = 0

        def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
            obs_copy = dict(observation)
            noise = obs_copy.pop("_autodagger_noise", None)
            want_siglip = bool(obs_copy.pop("_return_siglip_grid", return_siglip_grid))
            if noise is not None:
                noise_arr = np.asarray(noise)
                if (
                    noise_arr.dtype != np.float32
                    or noise_arr.shape != (ACTION_HORIZON, ACTION_DIM)
                    or not np.all(np.isfinite(noise_arr))
                ):
                    raise ValueError(
                        f"Expected finite float32 explicit noise with shape ({ACTION_HORIZON}, {ACTION_DIM})"
                    )
                response = policy.infer(obs_copy, noise=noise_arr)
                response["noise_sha256"] = hashlib.sha256(noise_arr.tobytes()).hexdigest()
            else:
                response = policy.infer(obs_copy)
            if want_siglip:
                if siglip_extractor_box["fn"] is None:
                    siglip_extractor_box["fn"] = build_siglip_grid_encoder_fn(policy)
                response["siglip_grid_fp16"] = siglip_extractor_box["fn"](obs_copy)
            response["call_id"] = self.calls
            self.calls += 1
            return response

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=CountedExplicitNoisePolicy(),
        host=str(host),
        port=int(port),
        metadata=metadata,
    )
    print(
        f"[AutoDaggerSFT] Serving {delta_npz_path} on ws://{host}:{port} "
        f"(siglip_grid_default={bool(return_siglip_grid)})",
        flush=True,
    )
    server.serve_forever()
