"""Frozen pi05 feature encoder for the call head (runs in the OpenPI JAX GPU environment).

Uses the pinned pi05 Human300 checkpoint and the same input transforms as OpenPI's
RoboCasa policy server (RobocasaInputs -> Normalize -> Resize 224 -> Tokenize
with discrete state -> Pad), so the features match what pi05 itself perceives.

Feature modes (all mean-pooled, float32 out):
  siglip  : per-camera SigLIP So400m tokens projected to 2048 (PaliGemma image embedding),
            mean over 256 tokens -> [3, 2048]. Cheapest; default for high-frequency calls.
  prefix  : full PaliGemma (Gemma-2B) forward over the pi05 prefix (3x256 image tokens +
            prompt with discrete state), last hidden layer, mean over each camera's tokens
            and over valid text tokens -> [4, 2048]. One extra 2B forward per call.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CHECKPOINT = Path(os.environ.get(
    "CALLHEAD12_PI05_CHECKPOINT",
    os.environ.get(
        "AUTODAGGER_PI05_CKPT_DIR",
        str(REPO / "checkpoints/pi05_pretrain_human300/multitask_learning/75000"),
    ),
))
MANIFEST = Path(os.environ.get(
    "CALLHEAD12_PI05_MANIFEST", str(REPO / "runs/pi05-checkpoint-verified.json"),
))
CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
CAMERA_NAMES = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
MODES = ("siglip", "prefix")


def _verify_checkpoint(checkpoint: Path):
    if MANIFEST.is_file():
        expected = json.loads(MANIFEST.read_text())["files"]
        # Hash only the small files; size-check the large parameter blobs (full hashing is ~1 min).
        for rel, info in expected.items():
            path = checkpoint / rel
            if path.stat().st_size != info["bytes"]:
                raise ValueError(f"checkpoint file size differs: {rel}")
            if info["bytes"] < 1 << 20:
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                        raise ValueError(f"checkpoint file hash differs: {rel}")
        return {"files": len(expected), "norm_stats_sha256": expected["assets/norm_stats.json"]["sha256"]}
    norm_stats = checkpoint / "assets" / "norm_stats.json"
    if not (checkpoint / "params").exists() or not norm_stats.is_file():
        raise FileNotFoundError(f"Expected OpenPI checkpoint with params/ and assets/norm_stats.json at {checkpoint}")
    with norm_stats.open("rb") as f:
        norm_sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {"files": None, "norm_stats_sha256": norm_sha}


class Pi05FeatureEncoder:
    def __init__(self, checkpoint: Path = CHECKPOINT, modes=("siglip",)):
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp
        from openpi import transforms
        from openpi.models import model as model_lib
        from openpi.models.pi0 import make_attn_mask
        from openpi.models.pi0_config import Pi0Config
        from openpi.models.tokenizer import PaligemmaTokenizer
        from openpi.policies.robocasa_policy import RobocasaInputs
        from openpi.shared import normalize

        if not set(modes) <= set(MODES):
            raise ValueError(f"modes must be subset of {MODES}")
        if any(d.platform != "gpu" for d in jax.devices()):
            raise RuntimeError("Expected GPU JAX")
        self.modes = tuple(modes)
        self.checkpoint_check = _verify_checkpoint(checkpoint)
        config = Pi0Config(pi05=True, max_token_len=200)
        norm_stats = normalize.load(checkpoint / "assets")
        self.transform = transforms.compose([
            RobocasaInputs(config.action_dim, config.model_type),
            transforms.Normalize(norm_stats, use_quantiles=False),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(PaligemmaTokenizer(config.max_token_len), discrete_state_input=True),
            transforms.PadStatesAndActions(config.action_dim),
        ])
        t0 = time.monotonic()
        self.model = config.load(model_lib.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
        self.load_seconds = time.monotonic() - t0

        Observation = model_lib.Observation
        preprocess = model_lib.preprocess_observation
        # Params are passed as jit ARGUMENTS to avoid embedding 3B params as compile-time constants.
        graphdef, state = nnx.split(self.model)

        def siglip(st, d):
            model = nnx.merge(graphdef, st)
            obs = preprocess(None, Observation.from_dict(d), train=False)
            return jnp.stack([jnp.mean(model.PaliGemma.img(obs.images[k], train=False)[0], axis=1)
                              for k in CAMERA_KEYS], axis=1).astype(jnp.float32)

        def prefix(st, d):
            model = nnx.merge(graphdef, st)
            obs = preprocess(None, Observation.from_dict(d), train=False)
            tokens, mask, ar = model.embed_prefix(obs)
            attn = make_attn_mask(mask, ar)
            positions = jnp.cumsum(mask, axis=1) - 1
            (out, _), _ = model.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
            n_img = 256
            feats = [jnp.mean(out[:, i * n_img:(i + 1) * n_img], axis=1) for i in range(3)]
            text, tmask = out[:, 3 * n_img:], mask[:, 3 * n_img:].astype(out.dtype)[..., None]
            feats.append(jnp.sum(text * tmask, axis=1) / jnp.maximum(jnp.sum(tmask, axis=1), 1))
            return jnp.stack(feats, axis=1).astype(jnp.float32)

        jitted = {"siglip": jax.jit(siglip), "prefix": jax.jit(prefix)}
        self._state = state
        self._fns = {m: (lambda d, f=jitted[m]: f(self._state, d)) for m in self.modes}
        self._jax, self._jnp = jax, jnp

    def encode(self, requests: list[dict], pad_to: int | None = None) -> dict[str, np.ndarray]:
        """requests: pi05 request dicts (observation/state, observation/{image,wrist_image,right_image}, prompt).
        pad_to: pad the batch (by repeating the last item) to a fixed size to avoid recompiling."""
        items = [self.transform({k: v for k, v in r.items() if not k.startswith("_")}) for r in requests]
        n = len(items)
        if pad_to and n < pad_to:
            items += [items[-1]] * (pad_to - n)
        batch = self._jax.tree.map(lambda *xs: self._jnp.asarray(np.stack([np.asarray(x) for x in xs])), *items)
        return {m: np.asarray(fn(batch))[:n] for m, fn in self._fns.items()}

    def info(self):
        return {"checkpoint": str(CHECKPOINT), "checkpoint_check": self.checkpoint_check, "modes": self.modes,
                "camera_order": dict(zip(CAMERA_KEYS, CAMERA_NAMES)), "pooling": "mean",
                "transforms": "RobocasaInputs, Normalize(mean_std), ResizeImages(224), TokenizePrompt(discrete_state), Pad"}
