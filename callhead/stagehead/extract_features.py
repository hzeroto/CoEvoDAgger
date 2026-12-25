"""Frozen pi05 SigLIP features for stage-label points (run with $AUTODAGGER_PI05_PYTHON).

One SigLIP pass per point gives two poolings of the 16x16 patch grid (per camera, PaliGemma
image embedding, 2048-d):
  mean  [3, 2048]       mean over the 256 tokens (same as callhead v2 'siglip')
  grid  [3, 16, 2048]   4x4 average pooling -> 16 tokens per camera (fine spatial detail)
Risk labels are not used for feature extraction. When `--ids-from` is specified, only `sample_id`
identifiers are read from the snapshot label index; test splits remain untouched unless requested.

Incremental cache: $OUT/features/siglip-part-<UTC>.npz {sample_ids, mean, grid} (float16).
Points already in any part are skipped, so a new snapshot only encodes the new points.

  python stagehead/extract_features.py --labels-root LABELS --out FEATURES
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
from callhead.encoder import CAMERA_KEYS, CHECKPOINT, _verify_checkpoint  # noqa: E402

OBS_KEYS = ("observation/state", "observation/image", "observation/wrist_image", "observation/right_image")


class SiglipGridEncoder:
    def __init__(self, checkpoint: Path = CHECKPOINT):
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp
        from openpi import transforms
        from openpi.models import model as model_lib
        from openpi.models.pi0_config import Pi0Config
        from openpi.models.tokenizer import PaligemmaTokenizer
        from openpi.policies.robocasa_policy import RobocasaInputs
        from openpi.shared import normalize

        self.checkpoint_check = _verify_checkpoint(checkpoint)
        config = Pi0Config(pi05=True, max_token_len=200)
        self.transform = transforms.compose([
            RobocasaInputs(config.action_dim, config.model_type),
            transforms.Normalize(normalize.load(checkpoint / "assets"), use_quantiles=False),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(PaligemmaTokenizer(config.max_token_len), discrete_state_input=True),
            transforms.PadStatesAndActions(config.action_dim),
        ])
        model = config.load(model_lib.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
        graphdef, state = nnx.split(model)  # pass params as jit arguments to avoid closure OOM
        Observation, preprocess = model_lib.Observation, model_lib.preprocess_observation

        def fn(st, d):
            m = nnx.merge(graphdef, st)
            obs = preprocess(None, Observation.from_dict(d), train=False)
            means, grids = [], []
            for k in CAMERA_KEYS:
                tok = m.PaliGemma.img(obs.images[k], train=False)[0].astype(jnp.float32)  # [B,256,2048]
                b = tok.shape[0]
                g = tok.reshape(b, 4, 4, 4, 4, -1).mean(axis=(2, 4)).reshape(b, 16, -1)  # 16x16 -> 4x4
                means.append(tok.mean(axis=1)); grids.append(g)
            return jnp.stack(means, 1), jnp.stack(grids, 1)

        jitted = jax.jit(fn)
        self._run = lambda d: jitted(state, d)
        self._jax, self._jnp = jax, jnp

    def encode(self, requests, pad_to):
        items = [self.transform(dict(r)) for r in requests]
        n = len(items)
        items += [items[-1]] * (pad_to - n)
        batch = self._jax.tree.map(lambda *xs: self._jnp.asarray(np.stack([np.asarray(x) for x in xs])), *items)
        mean, grid = self._run(batch)
        return np.asarray(mean)[:n], np.asarray(grid)[:n]


def load_request(sdir: Path):
    x = np.load(sdir / "input.npz")
    return {**{k: x[k] for k in OBS_KEYS}, "prompt": json.loads((sdir / "meta.json").read_text())["prompt"]}


def cached_ids(feat_dir: Path):
    ids = set()
    for f in sorted(feat_dir.glob("siglip-part-*.npz")):
        ids |= set(np.load(f)["sample_ids"].tolist())
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--ids-from", type=Path, help="labels.jsonl of a snapshot: encode exactly these ids")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in open(a.labels_root / "manifest/samples.jsonl")]
    if a.ids_from:
        want = {json.loads(l)["sample_id"] for l in open(a.ids_from)}
        sids = sorted(r["sample_id"] for r in man if r["sample_id"] in want)
        assert len(sids) == len(want), "ids missing from manifest"
    else:  # points whose collection finished (label.json exists; its content is not read)
        sids = sorted(r["sample_id"] for r in man if r["split"] in a.splits
                      and (a.labels_root / "samples" / r["sample_id"] / "label.json").exists())
    done = cached_ids(a.out)
    todo = [s for s in sids if s not in done][: a.limit]
    print(f"requested {len(sids)}, cached {len(sids) - len([s for s in sids if s not in done])}, encoding {len(todo)}", flush=True)
    if not todo:
        return
    t0 = time.monotonic()
    enc = SiglipGridEncoder()
    load_s = time.monotonic() - t0
    means, grids = [], []
    for i in range(0, len(todo), a.batch):
        m, g = enc.encode([load_request(a.labels_root / "samples" / s) for s in todo[i:i + a.batch]], a.batch)
        assert np.isfinite(m).all() and np.isfinite(g).all()
        means.append(m.astype(np.float16)); grids.append(g.astype(np.float16))
        print(f"{i + len(m)}/{len(todo)} {time.monotonic() - t0:.0f}s", flush=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = a.out / f"siglip-part-{stamp}.npz"
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, sample_ids=np.array(todo), mean=np.concatenate(means), grid=np.concatenate(grids))
    tmp.rename(out)
    rep = {"part": out.name, "n": len(todo), "seconds": time.monotonic() - t0, "model_load_seconds": load_s,
           "checkpoint": str(CHECKPOINT), "checkpoint_check": enc.checkpoint_check, "camera_order": CAMERA_KEYS,
           "pooling": {"mean": "mean over 16x16 tokens", "grid": "4x4 avg pool, row-major"},
           "labels_root": str(a.labels_root), "splits": a.splits, "ids_from": str(a.ids_from)}
    (a.out / f"siglip-part-{stamp}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("part", "n", "seconds")}))


if __name__ == "__main__":
    main()
