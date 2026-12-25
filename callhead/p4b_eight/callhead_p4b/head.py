"""Frozen ensemble inference; spec12 and train12 own all feature transforms."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np


class CallHead:
    """Frozen Arm21 eight-task ensemble. Supply cached grid features or the paired image encoder."""

    def __init__(self, run_dir=None, device="cpu", *, encoder=None, jax_device=None):
        import torch

        from .model import Cfg12, StageHead12, batch_np, to_t
        from .spec12 import Normalizer, priv_matrix, time_matrix

        self.run_dir = (
            Path(run_dir)
            if run_dir is not None
            else Path(__file__).resolve().parents[1] / "weights"
        )
        self.config = json.loads((self.run_dir / "config.json").read_text())
        self.norm = Normalizer(json.loads((self.run_dir / "norm.json").read_text()))
        self.device = torch.device(device)
        self._torch, self._priv, self._time = torch, priv_matrix, time_matrix
        self._batch, self._to_t = batch_np, to_t
        self.models = []
        paths = sorted(self.run_dir.glob("member-*.pt"))
        if not paths:
            raise FileNotFoundError(f"No member-*.pt in {run_dir}")
        expected = self.config.get("args", {}).get("members")
        if expected is not None and len(paths) != expected:
            raise ValueError(
                f"Incomplete ensemble: expected {expected}, found {len(paths)}"
            )
        for path in paths:
            model = StageHead12(Cfg12(**self.config["cfg"]))
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            self.models.append(model.to(self.device).eval())
        self.encoder, self.jax_device = encoder, jax_device

    def _visual(self, obs):
        mode = self.config["cfg"]["vis"]
        if mode == "none":
            return None
        cached = obs.get("siglip_features")
        if cached is not None:
            arr = np.asarray(
                cached[mode] if isinstance(cached, dict) else cached, dtype=np.float16
            )
        else:
            if self.encoder is None:
                raise ValueError(
                    "Supply siglip_features or initialize the head with a SiglipGridEncoder"
                )
            if self.jax_device is not None:
                import jax

                scope = jax.default_device(self.jax_device)
            else:
                scope = nullcontext()
            with scope:
                mean, grid = self.encoder.encode([obs], pad_to=1)
            # Training/replay caches store float16; preserve that quantization.
            arr = np.asarray(grid[0] if mode == "grid" else mean[0], dtype=np.float16)
        expected = (3, 16, 2048) if mode == "grid" else (3, 2048)
        if arr.shape != expected or not np.isfinite(arr).all():
            raise ValueError(
                f"Expected finite {mode} SigLIP features {expected}, got {arr.shape}"
            )
        return arr[None].astype(np.float32)

    def features(
        self, obs, tracker_out, measure, t, H, stage_entered_at, deadline_step
    ):
        """Build a one-row train12 input using current measurements only."""
        out, cfg = tracker_out, self.config
        op = int(out["op_index"])
        nops = int(out["n_ops"]) if "n_ops" in out else len(out["op_stage"])
        if not 0 <= op < nops or H <= 0 or not 0 <= stage_entered_at <= t:
            raise ValueError("Invalid active operation or timing")
        task = out["task_short"]
        primitive, key = out["primitive"], out["stage_key"]
        names = sorted(
            k for k, v in measure.items() if np.isscalar(v) and k != "env_success"
        )
        # Schema assembly only: selection, aliasing, trigonometry and time
        # arithmetic are performed by spec12, not duplicated here.
        raw = obs["raw"]
        if isinstance(raw, dict):
            raw_names = list(
                obs.get(
                    "raw_names",
                    [n[4:] for n in cfg["names"]["priv"] if n.startswith("raw:")],
                )
            )
            vals = []
            for name in raw_names:
                if name in raw:
                    vals.append(raw[name])
                else:
                    base, idx = name[:-1].rsplit("[", 1)
                    vals.append(
                        np.asarray(raw[base]).ravel()[int(idx)]
                        if base in raw
                        else np.nan
                    )
            raw = np.asarray(vals, np.float32)
        else:
            raw_names = list(obs["raw_names"])
            raw = np.asarray(raw, np.float32)
        if raw.shape != (len(raw_names),):
            raise ValueError("raw and raw_names disagree")
        # Frozen snapshot recipe counts OTHER instances' measured done flags,
        # not scheduler op_completed. ops_done allows exact table-row replay.
        done = out.get(
            "ops_done",
            sum(
                i != op and bool(measure.get(f"{i}__done", False)) for i in range(nops)
            ),
        )
        B = out["B"]
        tab = dict(
            meas=np.array([[measure[k] for k in names]], np.float32),
            meas_names=names,
            raw=raw[None],
            raw_names=raw_names,
            op_index=np.array([op]),
            n_ops=np.array([nops]),
            ops_done=np.array([done]),
            step=np.array([t]),
            H=np.array([H]),
            stage_entered_at=np.array([stage_entered_at]),
            deadline_step=np.array([deadline_step]),
            B=np.array([np.nan if B is None else B]),
        )
        priv, pn = self._priv(
            tab, cfg["args"]["raw"], np.array(["new12"]), extended=False
        )
        tm, tn = self._time(tab)
        if pn != cfg["names"]["priv"] or tn != cfg["names"]["time"]:
            raise ValueError("Feature vocabulary differs from frozen model config")
        q = np.asarray(obs["queue_native"], np.float32)
        if q.ndim != 2 or q.shape[1] != 12 or not 0 <= len(q) <= 16:
            raise ValueError(
                "queue_native must have shape [0..16, 12] in executed native units"
            )
        mask = np.asarray(obs.get("queue_mask", np.ones(len(q))), np.float32)
        if mask.shape != (len(q),) or not np.isin(mask, [0, 1]).all():
            raise ValueError("queue_mask must be binary and match queue_native length")
        queue = np.zeros((16, 12), np.float32)
        padded_mask = np.zeros(16, np.float32)
        queue[: len(q)], padded_mask[: len(q)] = q, mask
        state = np.asarray(obs["observation/state"], np.float32)
        if (
            state.shape != (16,)
            or not np.isfinite(state).all()
            or not np.isfinite(queue).all()
        ):
            raise ValueError("state must be finite [16]; queue must be finite")
        return dict(
            priv=priv,
            time=tm,
            state=state[None],
            queue=queue[None],
            mask=padded_mask[None],
            task=np.array([cfg["tasks"].index(task)], np.int64),
            prim=np.array([cfg["prims"].index(primitive)], np.int64),
            cell=np.array([cfg["cells"].index(f"{task}/{key}")], np.int64),
            vis=self._visual(obs),
        )

    def score(self, obs, tracker_out, measure, t, H, stage_entered_at, deadline_step):
        d = self.features(
            obs, tracker_out, measure, t, H, stage_entered_at, deadline_step
        )
        b = self._to_t(self._batch(d, self.norm, np.array([0])), self.device)
        with self._torch.inference_mode():
            pred = np.stack(
                [self._torch.sigmoid(m(b)).cpu().numpy() for m in self.models]
            )
        return {"risk": float(pred.mean(0)[0]), "risk_std": float(pred.std(0)[0])}
