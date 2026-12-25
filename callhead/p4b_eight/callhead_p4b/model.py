"""Stage call head: frozen SigLIP features + proprio/queue/time/privileged state, conditioned on task x primitive.

  vis  'mean': per-camera LN -> Linear(2048, pd) -> GELU, flattened (3*pd)           [v2 style]
       'grid': 48 tokens (3 cams x 4x4) -> LN -> Linear(2048, dv) + camera/position embedding
               -> attention pooling with n_q learned queries offset by the condition embedding
               (so GRASP can look at the gripper/handle, PLACE at the target region) -> Linear(n_q*dv, 3*pd)
  low  [state, queue*mask, mask, time, priv] -> Linear -> GELU (dl)
  cond e = Emb(task) + Emb(prim)  (dc)
  trunk concat(vis, low, e) -> [Linear -> FiLM(e) -> GELU -> Dropout] x len(hidden) -> Linear(1)
        + per-cell bias (task x stage prior, zero-init)
  cond_mode 'concat' disables FiLM (one-hot style baseline); 'film' is the default.
Output: logit of stage risk (1 - k/8).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .spec import CELLS, PRIMS, TASKS


@dataclass
class Cfg:
    vis: str = "mean"  # none | mean | grid
    use_state: bool = True
    use_queue: bool = True
    use_time: bool = True
    use_priv: bool = True
    use_cond: bool = True
    cond_mode: str = "film"  # film | concat
    n_priv: int = 0
    n_time: int = 7
    pd: int = 64  # per-camera visual width
    dv: int = 128  # grid token width
    n_q: int = 4
    dl: int = 128
    dc: int = 32
    hidden: list = field(default_factory=lambda: [256, 128])
    dropout: float = 0.2
    input_dropout: float = 0.1
    token_dropout: float = 0.1  # grid: drop whole tokens during training
    modality_dropout: float = 0.1  # zero the whole vis / priv block during training


class FiLM(nn.Module):
    def __init__(self, dc, h):
        super().__init__()
        self.lin = nn.Linear(dc, 2 * h)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, e):
        g, b = self.lin(e).chunk(2, -1)
        return x * (1 + g) + b


class StageHead(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = c = cfg
        d = 0
        if c.vis == "mean":
            self.vproj = nn.Sequential(
                nn.LayerNorm(2048), nn.Linear(2048, c.pd), nn.GELU(approximate="tanh")
            )
            d += 3 * c.pd
        elif c.vis == "grid":
            self.tproj = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, c.dv))
            self.pos = nn.Parameter(torch.randn(48, c.dv) * 0.02)
            self.q = nn.Parameter(torch.randn(c.n_q, c.dv) * 0.02)
            self.qcond = nn.Linear(c.dc, c.n_q * c.dv)
            self.attn = nn.MultiheadAttention(c.dv, 4, batch_first=True, dropout=0.0)
            self.vout = nn.Sequential(
                nn.LayerNorm(c.n_q * c.dv),
                nn.Linear(c.n_q * c.dv, 3 * c.pd),
                nn.GELU(approximate="tanh"),
            )
            d += 3 * c.pd
        nlow = (
            (16 if c.use_state else 0)
            + (16 * 12 + 16 if c.use_queue else 0)
            + (c.n_time if c.use_time else 0)
            + (c.n_priv if c.use_priv else 0)
        )
        self.low = (
            nn.Sequential(
                nn.Dropout(c.input_dropout), nn.Linear(nlow, c.dl), nn.GELU(approximate="tanh")
            )
            if nlow
            else None
        )
        d += c.dl if nlow else 0
        if c.use_cond:
            self.etask, self.eprim = nn.Embedding(len(TASKS), c.dc), nn.Embedding(len(PRIMS), c.dc)
            self.cell_bias = nn.Embedding(len(CELLS), 1)
            nn.init.zeros_(self.cell_bias.weight)
            d += c.dc
        self.lins, self.films = nn.ModuleList(), nn.ModuleList()
        for h in c.hidden:
            self.lins.append(nn.Linear(d, h))
            self.films.append(FiLM(c.dc, h) if (c.use_cond and c.cond_mode == "film") else None)
            d = h
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(d, 1)

    def _modality_mask(self, x):
        if not self.training or self.cfg.modality_dropout <= 0:
            return x
        keep = (torch.rand(x.shape[0], 1, device=x.device) >= self.cfg.modality_dropout).float()
        return x * keep

    def forward(self, b):
        c, xs = self.cfg, []
        e = self.etask(b["task"]) + self.eprim(b["prim"]) if c.use_cond else None
        if c.vis == "mean":
            xs.append(self._modality_mask(self.vproj(b["vis"]).flatten(1)))
        elif c.vis == "grid":
            tok = self.tproj(b["vis"].flatten(1, 2)) + self.pos  # [B,48,dv]
            kpm = None
            if self.training and c.token_dropout > 0:
                kpm = torch.rand(tok.shape[:2], device=tok.device) < c.token_dropout
                kpm[:, 0] = False  # never mask every token
            q = self.q.unsqueeze(0).expand(tok.shape[0], -1, -1)
            if e is not None:
                q = q + self.qcond(e).view(-1, c.n_q, c.dv)
            pooled, _ = self.attn(q, tok, tok, key_padding_mask=kpm, need_weights=False)
            xs.append(self._modality_mask(self.vout(pooled.flatten(1))))
        low = []
        if c.use_state:
            low.append(b["state"])
        if c.use_queue:
            low += [b["queue"].flatten(1), b["mask"]]
        if c.use_time:
            low.append(b["time"])
        if c.use_priv and c.n_priv:
            low.append(self._modality_mask(b["priv"]))
        if low:
            xs.append(self.low(torch.cat(low, 1)))
        if e is not None:
            xs.append(e)
        h = torch.cat(xs, 1)
        for lin, film in zip(self.lins, self.films, strict=False):
            h = lin(h)
            if film is not None:
                h = film(h, e)
            h = self.drop(nn.functional.gelu(h, approximate="tanh"))
        logit = self.out(h).squeeze(1)
        if c.use_cond:
            logit = logit + self.cell_bias(b["cell"]).squeeze(1)
        return logit


@dataclass
class Cfg12(Cfg):
    n_tasks: int = 0
    n_prims: int = 0
    n_cells: int = 0


class StageHead12(StageHead):
    """Legacy architecture/forward, with snapshot-sized conditioning embeddings.

    No mutation of model.py globals: legacy training in this process stays intact.
    Reload with StageHead12(Cfg12(**config['cfg'])) then load_state_dict.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.use_cond:
            self.etask = nn.Embedding(cfg.n_tasks, cfg.dc)
            self.eprim = nn.Embedding(cfg.n_prims, cfg.dc)
            self.cell_bias = nn.Embedding(cfg.n_cells, 1)
            nn.init.zeros_(self.cell_bias.weight)


def batch_np(d, norm, idx):
    b = {key: norm.apply(key, d[key][idx]) for key in ("state", "time", "priv")}
    b["queue"] = (
        norm.apply("queue", d["queue"][idx].reshape(-1, 12)).reshape(-1, 16, 12)
        * d["mask"][idx][..., None]
    )
    b["mask"] = d["mask"][idx]
    for key in ("task", "prim", "cell"):
        b[key] = d[key][idx]
    if d["vis"] is not None:
        b["vis"] = d["vis"][idx].astype(np.float32)
    return b


def to_t(b, device):
    return {
        key: torch.from_numpy(np.ascontiguousarray(value)).to(device) for key, value in b.items()
    }
