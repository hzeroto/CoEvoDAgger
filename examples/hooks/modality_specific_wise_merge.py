"""Modality-Specific LoRA-Aware WiSE-FT Merge Hook (Paper Default: alpha_lora=0.75, alpha_act=0.30).

Pass to `scripts/run_autodagger_sft.py wise-bridge --merge-hook examples/hooks/modality_specific_wise_merge.py`
or use the equivalent built-in CLI flags `--alpha-lora 0.75 --alpha-act 0.30 --alpha-img 0.50`.
"""

from __future__ import annotations

import numpy as np

ALPHA_LORA = 0.75
ALPHA_ACT = 0.30
ALPHA_IMG = 0.50


def merge_fn(
    g0_flat: dict[str, np.ndarray],
    sft_flat: dict[str, np.ndarray],
    alpha: float,
    meta: dict,
) -> dict[str, np.ndarray]:
    """Exact effective-weight-space modality-specific LoRA-Aware WiSE-FT merge.

    Preserves `lora_a` verbatim and scales only `lora_b` by `alpha_lora` (exact bilinear
    interpolation since deployed G0 has `lora_b == 0`), while conservatively blending the
    Action Expert with `alpha_act` to protect the continuous 20 Hz motor manifold.
    """
    a_lora = float(meta.get("alpha_lora", ALPHA_LORA))
    a_act = float(meta.get("alpha_act", ALPHA_ACT))
    a_img = float(meta.get("alpha_img", ALPHA_IMG))
    out: dict[str, np.ndarray] = {}
    for k, s_arr in sft_flat.items():
        s_f32 = np.asarray(s_arr, dtype=np.float32)
        if "lora" in k:
            if k.endswith("lora_a"):
                out[k] = s_f32.copy()
            elif k.endswith("lora_b"):
                out[k] = (a_lora * s_f32).astype(np.float32)
            else:
                raise ValueError(f"Unexpected LoRA parameter key: {k!r}")
        elif "img" in k:
            g_f32 = np.asarray(g0_flat[k], dtype=np.float32)
            out[k] = ((1.0 - a_img) * g_f32 + a_img * s_f32).astype(np.float32)
        else:
            g_f32 = np.asarray(g0_flat[k], dtype=np.float32)
            out[k] = ((1.0 - a_act) * g_f32 + a_act * s_f32).astype(np.float32)
    return out
