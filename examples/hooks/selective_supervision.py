"""CoEvoDAgger Selective-Supervision Sample-Weighting Hook.

Assigns supervision to clean teacher recovery spans and verified post-handback
student continuations while masking out pre-failure student drift:
  - 0% pre-failure student prefix (`ROOT`, `t < first_call`)
  - 0% intermediate stalled student segments and pre-call drift `[t_call - 48, t_call)`
  - 85% contiguous teacher recovery spans (equal mass per recovery call, 1.5x breakout emphasis
    at offsets 0 through 32 of each call)
  - 15% verified final student continuation (`[last_handback, T_end)`) plus crisp 32-step
    post-handback transition seams (`min(t_start + 32, t_end - 48)`)
  - Normalized to exact unit mass (`sum(w) == 1.0`) per episode so every episode contributes
    uniform `1 / N` sampling probability regardless of horizon length, with uniform task balance.
"""

from __future__ import annotations

import numpy as np

TEACHER_SHARE = 0.85
STUDENT_CONTINUATION_SHARE = 0.15
BREAKOUT_STEPS = 32
BREAKOUT_WEIGHT = 1.5
PRE_CALL_DRIFT_CUT_STEPS = 48
SEAM_MAX_STEPS = 32


def sample_weight_fn(orig_steps: np.ndarray, base_weights: np.ndarray, meta: dict) -> np.ndarray:
    """Compute equalized-episode selective-supervision frame weights."""
    if bool(meta.get("is_cotrain", False)):
        return np.asarray(base_weights, dtype=np.float32)

    steps = np.asarray(orig_steps, dtype=np.int64)
    n = int(steps.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    segs = meta.get("step_segments")
    if segs is None or len(segs) != n:
        return np.asarray(base_weights, dtype=np.float32)

    segs_arr = np.asarray(segs, dtype="<U8").copy()
    s0 = int(meta.get("s0_step", 0))
    call_steps = tuple(sorted(int(x) for x in (meta.get("call_steps") or ())))
    first_call = call_steps[0] if call_steps else s0
    if first_call > 0:
        segs_arr[steps < first_call] = "ROOT"

    is_teacher = segs_arr == "TEACHER"
    is_vla = segs_arr == "VLA"

    def _spans(mask: np.ndarray) -> list[tuple[int, int]]:
        out_s: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if mask[i]:
                j = i + 1
                while j < n and mask[j]:
                    j += 1
                out_s.append((i, j))
                i = j
            else:
                i += 1
        return out_s

    eff_calls = call_steps if call_steps else (s0,)
    teacher_spans = _spans(is_teacher)
    teacher_bal = np.zeros((n,), dtype=np.float64)
    if teacher_spans:
        per_call = 1.0 / float(len(teacher_spans))
        for lo, hi in teacher_spans:
            sw = np.ones((hi - lo,), dtype=np.float64)
            st_s = steps[lo:hi]
            t0_s = int(st_s[0])
            sw[st_s <= t0_s + BREAKOUT_STEPS] = BREAKOUT_WEIGHT
            for tc in eff_calls:
                sw[(st_s >= tc) & (st_s <= tc + BREAKOUT_STEPS)] = BREAKOUT_WEIGHT
            s_tot = float(np.sum(sw))
            if s_tot > 0.0:
                teacher_bal[lo:hi] += per_call * (sw / s_tot)

    last_teacher_t = int(steps[is_teacher][-1]) if np.any(is_teacher) else -1
    vla_clean = np.zeros((n,), dtype=np.float64)
    for lo, hi in _spans(is_vla):
        st_s = steps[lo:hi]
        t_start = int(st_s[0])
        t_end = int(st_s[-1])
        if t_start > last_teacher_t:
            vla_clean[lo:hi] = 1.0
        else:
            cutoff = min(t_start + SEAM_MAX_STEPS, t_end - PRE_CALL_DRIFT_CUT_STEPS)
            if cutoff > t_start:
                vla_clean[lo:hi] = (st_s < cutoff).astype(np.float64)

    shares: list[float] = []
    vecs: list[np.ndarray] = []
    if float(np.sum(teacher_bal)) > 0.0:
        shares.append(TEACHER_SHARE)
        vecs.append(teacher_bal)
    if float(np.sum(vla_clean)) > 0.0:
        shares.append(STUDENT_CONTINUATION_SHARE)
        vecs.append(vla_clean)

    if not shares:
        return np.asarray(base_weights, dtype=np.float32)

    share_sum = float(sum(shares))
    out = np.zeros((n,), dtype=np.float64)
    for sh, vec in zip(shares, vecs, strict=True):
        sv = float(np.sum(vec))
        if sv > 0.0:
            out += (sh / share_sum) * (vec / sv)

    cur_sum = float(np.sum(out))
    if cur_sum > 1e-12:
        out = out / cur_sum
    return np.clip(out, 0.0, 1.0).astype(np.float32)
