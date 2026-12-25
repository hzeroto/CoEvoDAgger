"""Optional raw-image encoder for the recorded pi05 Human300 checkpoint."""

import hashlib
import json
from pathlib import Path

import numpy as np

CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
MANIFEST = Path(__file__).with_name("encoder-manifest.json")


def _verify_checkpoint(checkpoint: Path, manifest: Path = MANIFEST):
    expected = json.loads(manifest.read_text())["files"]
    # Hash only the small files; size-check the large parameter blobs (full hashing is ~1 min).
    for rel, info in expected.items():
        path = checkpoint / rel
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"checkpoint file size differs: {rel}")
        if info["bytes"] < 1 << 20:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                    raise ValueError(f"checkpoint file hash differs: {rel}")
    return {
        "files": len(expected),
        "norm_stats_sha256": expected["assets/norm_stats.json"]["sha256"],
    }


class SiglipGridEncoder:
    def __init__(
        self, checkpoint: Path, checkpoint_manifest: Path = MANIFEST, *, require_gpu=False
    ):
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp
        from openpi import transforms
        from openpi.models import model as model_lib
        from openpi.models.pi0_config import Pi0Config
        from openpi.models.tokenizer import PaligemmaTokenizer
        from openpi.policies.robocasa_policy import RobocasaInputs
        from openpi.shared import normalize

        if require_gpu and not any(d.platform == "gpu" for d in jax.devices()):
            raise RuntimeError("SigLIP encoding requires a visible JAX GPU")
        checkpoint = Path(checkpoint)
        self.checkpoint_check = _verify_checkpoint(checkpoint, checkpoint_manifest)
        config = Pi0Config(pi05=True, max_token_len=200)
        self.transform = transforms.compose(
            [
                RobocasaInputs(config.action_dim, config.model_type),
                transforms.Normalize(normalize.load(checkpoint / "assets"), use_quantiles=False),
                transforms.ResizeImages(224, 224),
                transforms.TokenizePrompt(
                    PaligemmaTokenizer(config.max_token_len), discrete_state_input=True
                ),
                transforms.PadStatesAndActions(config.action_dim),
            ]
        )
        model = config.load(model_lib.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
        graphdef, state = nnx.split(
            model
        )  # params as jit ARGUMENTS (see HANDOFF: closure -> 85 GB OOM)
        Observation, preprocess = model_lib.Observation, model_lib.preprocess_observation

        def fn(st, d):
            m = nnx.merge(graphdef, st)
            obs = preprocess(None, Observation.from_dict(d), train=False)
            means, grids = [], []
            for k in CAMERA_KEYS:
                tok = m.PaliGemma.img(obs.images[k], train=False)[0].astype(
                    jnp.float32
                )  # [B,256,2048]
                b = tok.shape[0]
                g = (
                    tok.reshape(b, 4, 4, 4, 4, -1).mean(axis=(2, 4)).reshape(b, 16, -1)
                )  # 16x16 -> 4x4
                means.append(tok.mean(axis=1))
                grids.append(g)
            return jnp.stack(means, 1), jnp.stack(grids, 1)

        jitted = jax.jit(fn)
        self._run = lambda d: jitted(state, d)
        self._jax, self._jnp = jax, jnp

    def encode(self, requests, pad_to):
        items = [self.transform(dict(r)) for r in requests]
        n = len(items)
        items += [items[-1]] * (pad_to - n)
        batch = self._jax.tree.map(
            lambda *xs: self._jnp.asarray(np.stack([np.asarray(x) for x in xs])), *items
        )
        mean, grid = self._run(batch)
        return np.asarray(mean)[:n], np.asarray(grid)[:n]
