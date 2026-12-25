"""Node `a. Call Head` — 0-Token Orthogonal Dual Sentinel, VLM Progress, & 5-Frame Filmstrip."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.sim_io import (
    extract_proprio_summary,
    load_initial_bundle,
    make_dual_256,
    make_full_snapshot,
    new_trace,
    open_pi05_client,
    record_step,
    render_top_left_views,
    resolve_official_task_horizon,
    save_trace,
    trace_arrays,
)
from ..core.student_adapter import (
    _OPENPI_LOCK,
    StudentAdapterConfig,
)


@dataclass
class SentinelDecision:
    """Chunk-level decision emitted by `OrthogonalDualSentinel`."""

    should_wake_teacher: bool
    reasons: list[str]
    step: int
    progress_now: float
    progress_peak: float
    peak_anchor_step: int
    k_std: float
    base_moving: bool = False


@dataclass
class OrthogonalDualSentinel:
    """Non-privileged 0-Token Call Head combining `k_std`, VLM Progress, and proprioception."""

    k_std_threshold: float = 0.055
    k_std_consecutive_chunks: int = 2
    k_std_extreme_threshold: float = 0.095
    progress_cliff_drop: float = 0.13
    plateau_window_steps: int = 64
    plateau_min_gain: float = 0.035
    empty_grasp_opening_m: float = 0.002
    oscillation_min_path_m: float = 0.06
    oscillation_ratio: float = 4.0
    warmup_steps: int = 64
    cooldown_steps: int = 32
    base_cmd_threshold: float = 0.02
    base_disp_threshold_m: float = 0.004
    base_settle_steps: int = 16
    use_progress_signals: bool = True

    history: list[dict[str, Any]] = field(default_factory=list)
    _last_wake_step: int = -1000
    _last_base_motion_step: int = -1000
    _consecutive_empty_close: int = 0
    _consecutive_k_std_spikes: int = 0

    def reset(self) -> None:
        self.history.clear()
        self._last_wake_step = -1000
        self._last_base_motion_step = -1000
        self._consecutive_empty_close = 0
        self._consecutive_k_std_spikes = 0

    def update(
        self,
        *,
        step: int,
        progress_score: float,
        k_std: float,
        eef_pos: np.ndarray,
        opening_m: float,
        fingers_stopped: bool,
        commanded_close: bool,
        base_cmd_norm: float = 0.0,
        base_disp_m: float = 0.0,
    ) -> SentinelDecision:
        p_now = float(np.clip(progress_score, 0.0, 1.0))
        is_base_moving = bool(
            float(base_cmd_norm) > self.base_cmd_threshold
            or float(base_disp_m) > self.base_disp_threshold_m
        )
        if is_base_moving:
            self._last_base_motion_step = int(step)

        self.history.append(
            {
                "step": int(step),
                "progress": p_now,
                "k_std": float(k_std),
                "eef_pos": np.asarray(eef_pos, dtype=np.float64).copy(),
                "opening_m": float(opening_m),
                "fingers_stopped": bool(fingers_stopped),
                "base_moving": is_base_moving,
            }
        )

        nav_indices = [i for i, h in enumerate(self.history) if h.get("base_moving", False)]
        if nav_indices:
            last_nav_idx = nav_indices[-1]
            settled_hist = self.history[last_nav_idx + 1 :] or [self.history[-1]]
        else:
            settled_hist = self.history

        best_item = max(settled_hist, key=lambda h: h["progress"])
        p_peak = float(best_item["progress"])
        t_peak = int(best_item["step"])

        if is_base_moving:
            self._consecutive_empty_close = 0
        elif commanded_close and opening_m < self.empty_grasp_opening_m:
            self._consecutive_empty_close += 1
        else:
            self._consecutive_empty_close = 0

        in_base_nav_or_settle = is_base_moving or (
            (int(step) - self._last_base_motion_step) < self.base_settle_steps
        )
        if in_base_nav_or_settle or float(k_std) <= self.k_std_threshold:
            self._consecutive_k_std_spikes = 0
        else:
            self._consecutive_k_std_spikes += 1

        reasons: list[str] = []
        if (
            not in_base_nav_or_settle
            and step >= self.warmup_steps
            and (step - self._last_wake_step) >= self.cooldown_steps
        ):
            win = [h for h in settled_hist if h["step"] >= step - self.plateau_window_steps]
            if self.use_progress_signals:
                if (p_peak - p_now) >= self.progress_cliff_drop:
                    reasons.append(f"progress_cliff({p_peak:.2f}->{p_now:.2f},peak_step={t_peak})")

                if len(win) >= 3 and (step - win[0]["step"]) >= int(0.8 * self.plateau_window_steps):
                    gain = max(h["progress"] for h in win) - win[0]["progress"]
                    if gain < self.plateau_min_gain and p_now < 0.88:
                        reasons.append(f"progress_plateau(gain={gain:.3f}<{self.plateau_min_gain})")

            if self._consecutive_empty_close >= 2:
                no_forward_progress = True
                if self.use_progress_signals:
                    recent_gain = (
                        max(h["progress"] for h in win) - win[0]["progress"]
                        if len(win) >= 2
                        else (p_now - p_peak)
                    )
                    # Do not interrupt healthy closed-fist pushing/pressing when progress is actively rising
                    no_forward_progress = bool(
                        p_now < 0.88 and (p_now < p_peak - 0.01 or recent_gain < self.plateau_min_gain)
                    )
                elif len(win) >= 2:
                    recent_pts = np.stack([h["eef_pos"] for h in win[-3:]], axis=0)
                    recent_disp = float(np.linalg.norm(recent_pts[-1] - recent_pts[0]))
                    no_forward_progress = bool(recent_disp < 0.015)
                if no_forward_progress:
                    reasons.append(f"empty_grasp(open={opening_m*1000:.1f}mm)")

            if len(win) >= 4:
                pts = np.stack([h["eef_pos"] for h in win], axis=0)
                path_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
                net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
                if (
                    path_len >= self.oscillation_min_path_m
                    and (path_len / max(net_disp, 1e-4)) >= self.oscillation_ratio
                ):
                    reasons.append(f"oscillation(path={path_len*100:.1f}cm,net={net_disp*100:.1f}cm)")

            # Require sustained variance (>= k_std_consecutive_chunks), corroboration by a
            # physical/progress failure signal above, or extreme variance spike (>= k_std_extreme_threshold)
            if k_std > self.k_std_threshold and (
                self._consecutive_k_std_spikes >= max(1, int(self.k_std_consecutive_chunks))
                or len(reasons) > 0
                or k_std >= self.k_std_extreme_threshold
            ):
                reasons.insert(
                    0,
                    f"k_std_spike({k_std:.4f}>{self.k_std_threshold},consec={self._consecutive_k_std_spikes})",
                )

        wake = len(reasons) > 0
        if wake:
            self._last_wake_step = int(step)

        return SentinelDecision(
            should_wake_teacher=wake,
            reasons=reasons,
            step=int(step),
            progress_now=p_now,
            progress_peak=p_peak,
            peak_anchor_step=t_peak,
            k_std=float(k_std),
            base_moving=is_base_moving,
        )


DEFAULT_CALLHEAD12_OPERATING_POINT: str = "v18-grid-t95"
CALLHEAD12_GRID_OPERATING_POINT = "v18-grid-t95"
CALLHEAD_P4B_OPERATING_POINT = "p4b-l2"
CALLHEAD_BTASK_OPERATING_POINT = "b-task-v19"
_CALLHEAD12_HEAD_CACHE: dict[tuple[str, str], Any] = {}


def ensure_callhead12_on_path(operating_point: str = DEFAULT_CALLHEAD12_OPERATING_POINT) -> Path:
    """Locate the CallHead deployment package for `operating_point` (`v18-grid-t95`, `p4b-l2`, or `b-task-v19`)."""
    repo_root = Path(__file__).resolve().parents[3]
    env_root = os.environ.get("AUTODAGGER_PROJECT_ROOT", "").strip()

    if operating_point == CALLHEAD_P4B_OPERATING_POINT:
        candidates_p4b: list[Path] = []
        env_p4b = os.environ.get("AUTORESCUE_CALLHEAD_P4B_DIR", "").strip()
        if env_p4b:
            candidates_p4b.append(Path(env_p4b))
        candidates_p4b.append(repo_root / "callhead" / "p4b_eight")
        if env_root:
            candidates_p4b.append(Path(env_root) / "callhead" / "p4b_eight")
        for ch_root in candidates_p4b:
            if (ch_root / "callhead_p4b" / "policy.py").is_file():
                s_str = str(ch_root)
                if s_str not in sys.path:
                    sys.path.insert(0, s_str)
                return ch_root
        raise FileNotFoundError(
            f"Could not locate the Gold-8 CallHead (p4b_eight) deployment in {[str(p) for p in candidates_p4b]}"
        )

    if operating_point == CALLHEAD_BTASK_OPERATING_POINT:
        candidates_bt: list[Path] = []
        env_bt = os.environ.get("AUTORESCUE_CALLHEAD_BTASK_DIR", "").strip()
        if env_bt:
            candidates_bt.append(Path(env_bt))
        candidates_bt.append(repo_root / "callhead" / "b_task")
        if env_root:
            candidates_bt.append(Path(env_root) / "callhead" / "b_task")
        for ch_root in candidates_bt:
            if (ch_root / "callhead_b_task" / "policy.py").is_file():
                s_str = str(ch_root)
                if s_str not in sys.path:
                    sys.path.insert(0, s_str)
                return ch_root
        raise FileNotFoundError(
            f"Could not locate the transfer-task CallHead (b_task) deployment in {[str(p) for p in candidates_bt]}"
        )

    folder = "callhead"
    candidates = [repo_root / folder]
    if env_root:
        candidates.append(Path(env_root) / folder)
    for ch_root in candidates:
        if (ch_root / "stagehead" / "deploy12" / "policy.py").is_file():
            loaded = sys.modules.get("stagehead.deploy12.policy")
            if loaded is not None and Path(loaded.__file__).resolve() != (
                ch_root / "stagehead" / "deploy12" / "policy.py"
            ).resolve():
                raise RuntimeError("Use a fresh process to change the callhead12 deployment package")
            for sub in (
                ch_root,
                ch_root / "stagehead",
                ch_root / "stagegt12",
                ch_root / "stagegt",
            ):
                s_str = str(sub)
                if s_str not in sys.path:
                    sys.path.insert(0, s_str)
            return ch_root
    raise FileNotFoundError(f"Could not locate the callhead12 deployment in {[str(p) for p in candidates]}")


def build_callhead12_tables(
    task: str,
    cfg: dict[str, Any],
    route: list[dict[str, Any]],
    env_horizon: int,
    *,
    short_name: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Build `CallPolicy` / `LiveRules` tables, synthesizing safe fallbacks for tasks missing summary tables (`ppdc/csm/tos`)."""
    short = str(short_name or "").strip()
    if not short:
        try:
            from stagehead.deploy12._shared import short_task
        except ImportError:
            ensure_callhead12_on_path(str(cfg.get("operating_point") or DEFAULT_CALLHEAD12_OPERATING_POINT))
            from stagehead.deploy12._shared import short_task

        short = short_task(task)
    all_tables = cfg.get("tables") or {}
    if short in all_tables:
        t_cfg = copy.deepcopy(all_tables[short])
        t_cfg["route"] = list(route)
        t_cfg["H"] = int(t_cfg.get("H") or env_horizon)
        # Ensure every stage_key emitted by tracker.route exists in budget_B/reserve_R
        budget_b = dict(t_cfg.get("budget_B") or {})
        reserve_r = dict(t_cfg.get("reserve_R") or {})
        for row in route:
            sk = str(row["stage_key"])
            budget_b.setdefault(sk, None)
            reserve_r.setdefault(sk, 0)
        t_cfg["budget_B"] = budget_b
        t_cfg["reserve_R"] = reserve_r
        return t_cfg, False

    # Fallback for v5-reused tasks (`ppdc`, `csm`, `tos`) whose B/R/p95 tables are omitted from default.json:
    # CallHead + R-drop/R-placemiss/fastdrop operate normally while R-overrun naturally falls back to deadline=H.
    stage_keys = [str(row["stage_key"]) for row in route]
    fallback = {
        "task": str(task),
        "H": int(env_horizon),
        "route": list(route),
        "budget_B": {sk: None for sk in stage_keys},
        "reserve_R": {sk: 0 for sk in stage_keys},
        "A7_duration_success": {},
    }
    return fallback, True


class CallHead12Runtime:
    """Collection-time failure monitor using the student grid and simulator features."""

    def __init__(
        self,
        task: str,
        env: Any,
        *,
        operating_point: str = DEFAULT_CALLHEAD12_OPERATING_POINT,
        device: str = "cpu",
        head_override: Any = None,
    ) -> None:
        self.operating_point = str(operating_point or DEFAULT_CALLHEAD12_OPERATING_POINT)
        self._is_p4b: bool = self.operating_point == CALLHEAD_P4B_OPERATING_POINT
        self._is_btask: bool = self.operating_point in (
            CALLHEAD_BTASK_OPERATING_POINT,
            CALLHEAD_P4B_OPERATING_POINT,
        )
        self.task = str(task)
        self.last_measure: dict[str, Any] = {}
        self.last_tracker_out: dict[str, Any] = {}
        self.last_risk: float | None = None
        self.decision_scores: int = 0
        self.step_count: int = 0
        self._head_cadence_anchor_t: int = 0

        if self._is_btask:
            ch_root = ensure_callhead12_on_path(self.operating_point)
            if self._is_p4b:
                from callhead_p4b import CallHead as P4bCallHead
                from callhead_p4b import EpisodePolicy as P4bEpisodePolicy
                from callhead_p4b import Tracker12 as P4bTracker12
                from callhead_p4b.policy import EXEC_CHUNK

                self._btask_exec_chunk: int = int(EXEC_CHUNK)
                self.tracker = P4bTracker12(self.task)
                self.tracker.init(env)
                if head_override is not None:
                    head_inst = head_override
                else:
                    weights_dir = str((ch_root / "weights").resolve())
                    cache_key = (f"p4b:{weights_dir}", str(device))
                    head_inst = _CALLHEAD12_HEAD_CACHE.get(cache_key)
                    if head_inst is None:
                        head_inst = P4bCallHead(weights_dir, device=str(device))
                        _CALLHEAD12_HEAD_CACHE[cache_key] = head_inst
                self.head = head_inst
                self.policy = P4bEpisodePolicy(self.task, self.tracker.route, self.head)
                self._btask_threshold: float = float(self.policy.work["theta"])
                self._p4b_min_n: int = int(self.policy.work.get("n", 1))
            else:
                from callhead_b_task import CallHead as BTaskCallHead
                from callhead_b_task import EpisodePolicy as BTaskEpisodePolicy
                from callhead_b_task import Tracker12 as BTaskTracker12
                from callhead_b_task.policy import EXEC_CHUNK, THRESHOLD

                self._btask_threshold = float(THRESHOLD)
                self._btask_exec_chunk = int(EXEC_CHUNK)
                self._p4b_min_n = 1
                self.tracker = BTaskTracker12(self.task, held_rule="v6")
                self.tracker.init(env)
                if head_override is not None:
                    head_inst = head_override
                else:
                    weights_dir = str((ch_root / "weights").resolve())
                    cache_key = (f"btask:{weights_dir}", str(device))
                    head_inst = _CALLHEAD12_HEAD_CACHE.get(cache_key)
                    if head_inst is None:
                        head_inst = BTaskCallHead(weights_dir, device=str(device))
                        _CALLHEAD12_HEAD_CACHE[cache_key] = head_inst
                self.head = head_inst
                self.policy = BTaskEpisodePolicy(self.task, self.tracker.route, self.head)
            self.short_task = str(self.policy.task)
            self.tables = {**copy.deepcopy(self.policy.tables), "route": list(self.tracker.route)}
            self.used_tables_fallback = False
            self.horizon = int(self.tables["H"])
            self.rules = self.policy.rules
            self.cfg = {"operating_point": self.operating_point, "threshold": self._btask_threshold}
            self.head_enabled = self.head is not None
            return

        ensure_callhead12_on_path(self.operating_point)
        from stagehead.deploy12._shared import load_config, make_tracker, short_task
        from stagehead.deploy12.head import CallHead
        from stagehead.deploy12.policy import CallPolicy
        from stagehead.deploy12.rules_live import LiveRules

        self.short_task = short_task(self.task)
        self.cfg = load_config(operating_point=self.operating_point)
        self.operating_point = self.cfg["operating_point"]
        self.tracker = make_tracker(self.task, self.cfg)
        self.tracker.init(env)
        env_h = resolve_official_task_horizon(self.task, default=int(getattr(env, "horizon", 750) or 750))
        self.tables, self.used_tables_fallback = build_callhead12_tables(
            self.task,
            self.cfg,
            self.tracker.route,
            env_h,
            short_name=self.short_task,
        )
        self.horizon = int(self.tables["H"])

        if head_override is not None:
            head_inst = head_override
        else:
            cache_key = (str(self.cfg["model_run"]), str(device))
            head_inst = _CALLHEAD12_HEAD_CACHE.get(cache_key)
            if head_inst is None:
                head_inst = CallHead(self.cfg["model_run"], device=str(device))
                _CALLHEAD12_HEAD_CACHE[cache_key] = head_inst

        head_tasks = set((getattr(head_inst, "config", None) or {}).get("tasks") or [])
        if head_inst is not None and head_tasks and self.short_task not in head_tasks:
            self.head = None
        else:
            self.head = head_inst

        self.rules = LiveRules(self.task, self.cfg["rules"], self.tables)
        self.policy = CallPolicy(self.task, self.head, self.rules, self.cfg)
        self.head_enabled = getattr(self.policy, "head", self.head) is not None

    def _btask_step_rules(self, t_i: int, x: dict[str, Any], tr: dict[str, Any]) -> list[dict[str, Any]]:
        """Mirror `callhead_b_task` / `callhead_p4b` `EpisodePolicy.update` step-level state & rule evaluation."""
        pol = self.policy
        row = pol.route.get(int(tr["stage_index"]), pol.row)
        pol.ended = bool(tr.get("done") or x.get("env_success") or t_i >= self.horizon)
        active = row is not None and int(tr.get("stage", -1)) >= 0
        pol.last_t = t_i
        pair = (tr["stage"], tr["op_index"])
        if pol.previous is not None and pair != pol.previous:
            pol.entered = t_i
            if self._is_p4b:
                pol.above = 0
        pol.previous, pol.row = pair, row
        if pol.ended:
            if self._is_p4b:
                pol.above = 0
            return []
        if self._is_p4b and not active:
            pol.above = 0
        events = list(pol.rules.update(t_i, x, tr)) + list(pol._drop_events(t_i, x))
        if self._is_p4b:
            guard = getattr(pol, "adjustheat_guard", None)
            if guard is not None:
                events.extend(guard.update(t_i, x, row if active else None, events))
            disabled = getattr(pol, "disabled", frozenset())
            if disabled:
                events = [e for e in events if e["rule"] not in disabled]
        return events

    def on_step(self, t: int, env: Any) -> dict[str, Any]:
        t_i = int(t)
        x = self.tracker.measure(env)
        tr = self.tracker.step(x)
        if getattr(self, "_is_btask", False):
            events = self._btask_step_rules(t_i, x, tr)
            called = bool(events)
            if called and self.policy.first_call is None:
                self.policy.first_call = t_i
            reason = str(events[0].get("rule") or "rule") if events else None
            ans: dict[str, Any] = {
                "call": called,
                "reason": reason,
                "t": t_i,
                "events": events,
                "above_run": 0,
            }
        else:
            ans = self.policy.on_step(t_i, tr, x, H=self.horizon)
        self.last_measure = x
        self.last_tracker_out = tr
        self.step_count += 1
        return ans

    def on_decision(
        self,
        t: int,
        pi05_request: dict[str, Any],
        siglip_grid_fp16: np.ndarray | None,
        remaining_native_actions: np.ndarray,
        raw_env_obs: dict[str, Any],
    ) -> dict[str, Any]:
        if self.head_enabled and siglip_grid_fp16 is None:
            raise ValueError(
                f"{self.operating_point} requires siglip_grid_fp16 from the student policy server"
            )
        if not self.head_enabled or siglip_grid_fp16 is None:
            return {"call": False, "reason": None, "t": int(t), "events": [], "above_run": 0}
        q_arr = np.asarray(remaining_native_actions, dtype=np.float32).reshape(-1, 12)[:16]
        _sig_arr = np.asarray(siglip_grid_fp16, dtype=np.float16)
        if (
            getattr(self, "_is_p4b", False)
            and _sig_arr.ndim == 3
            and getattr(self.head, "config", {}).get("cfg", {}).get("vis") == "mean"
        ):
            _sig_arr = _sig_arr.astype(np.float32).mean(axis=1).astype(np.float16)
        obs_payload = {
            **pi05_request,
            "siglip_features": _sig_arr,
            "queue_native": q_arr,
            "queue_mask": np.ones((len(q_arr),), dtype=np.float32),
            "raw": raw_env_obs,
        }
        t_i = int(t)
        if getattr(self, "_is_btask", False):
            pol = self.policy
            tr = self.last_tracker_out
            row = pol.row
            active = (not pol.ended) and (row is not None) and int(tr.get("stage", -1)) >= 0
            anchor_i = int(getattr(self, "_head_cadence_anchor_t", 0))
            cad_i = max(1, int(self._btask_exec_chunk))
            if (not active) or ((t_i - anchor_i) % cad_i != 0):
                return {"call": False, "reason": None, "t": t_i, "events": [], "above_run": 0}
            key = row["stage_key"]
            budget = pol.tables["budget_B"].get(key)
            deadline = (
                self.horizon
                if budget is None
                else min(t_i + int(budget), self.horizon - int(pol.tables["reserve_R"].get(key) or 0))
            )
            context = {**tr, **row, "task_short": pol.task, "B": budget}
            score_out = self.head.score(
                obs_payload,
                context,
                self.last_measure,
                t_i,
                self.horizon,
                int(pol.entered),
                int(deadline),
            )
            risk = float(score_out["risk"])
            self.last_risk = risk
            self.decision_scores += 1
            if self._is_p4b:
                pol.above = (int(pol.above) + 1) if risk >= self._btask_threshold else 0
                called = int(pol.above) >= int(getattr(self, "_p4b_min_n", 1))
                above_out = int(pol.above)
            else:
                called = risk >= self._btask_threshold
                above_out = int(called)
            if called and pol.first_call is None:
                pol.first_call = t_i
            return {
                "call": called,
                "reason": "head" if called else None,
                "risk": risk,
                "risk_std": float(score_out["risk_std"]) if score_out.get("risk_std") is not None else None,
                "threshold": self._btask_threshold,
                "t": t_i,
                "events": [],
                "above_run": above_out,
            }
        cadence = getattr(self.policy, "head_every_steps", None)
        anchor_i = int(getattr(self, "_head_cadence_anchor_t", 0))
        override_cadence = False
        if cadence is not None and int(cadence) > 1:
            cad_i = int(cadence)
            rel_aligned = (t_i - anchor_i) % cad_i == 0
            abs_aligned = t_i % cad_i == 0
            if rel_aligned and not abs_aligned:
                # Post-handback VLA chunk boundary (t = t_hb + cadence*k with t_hb % cadence != 0):
                # score at exact real global `t_i` while honoring the cadence anchored at `t_hb`.
                self.policy.head_every_steps = None
                override_cadence = True
            elif (not rel_aligned) and abs_aligned and t_i > 0:
                # Off-cadence step that happens to divide `cad_i` globally: defer scoring cleanly.
                self.policy.head_every_steps = t_i + 1
                override_cadence = True
        try:
            ans = self.policy.on_decision(
                obs_payload,
                self.last_tracker_out,
                self.last_measure,
                t_i,
                H=self.horizon,
            )
        finally:
            if override_cadence:
                self.policy.head_every_steps = cadence
        if "risk" in ans and ans["risk"] is not None:
            self.last_risk = float(ans["risk"])
            self.decision_scores += 1
        return ans

    @property
    def num_stages(self) -> int:
        route = self.tables.get("route") or ()
        return max(1, len(route))

    def current_stage_summary(self) -> dict[str, Any]:
        """Return lightweight sub-stage progress summary for multi-cycle Return->Re-Call gating."""
        tr = self.last_tracker_out or {}
        if getattr(self, "_is_btask", False):
            row = getattr(self.policy, "row", None) or {}
        else:
            row = getattr(getattr(self.rules, "context", None), "row", None) or {}
        raw_op_stage = tr.get("op_stage")
        op_stage = [int(x) for x in raw_op_stage] if raw_op_stage is not None else []
        stage_index = int(tr.get("stage_index", -1))
        stage = int(tr.get("stage", -1))
        op_index = int(tr.get("op_index", row.get("op_index", -1)))
        stage_key = str(tr.get("stage_key") or row.get("stage_key") or "")
        return {
            "stage": stage,
            "stage_index": stage_index,
            "op_index": op_index,
            "stage_key": stage_key,
            "op_stage": op_stage,
            "op_stage_sum": int(sum(max(0, x) for x in op_stage)),
            "num_stages": self.num_stages,
        }

    def snapshot_state(self) -> dict[str, Any]:
        """Snapshot lightweight Python tracker/rules/policy state (excluding read-only neural `head`)."""
        if getattr(self, "_is_btask", False):
            pol = self.policy
            return {
                "is_btask": True,
                "tracker": copy.deepcopy(self.tracker),
                "rules": copy.deepcopy(pol.rules),
                "btask_state": {
                    "drops": copy.deepcopy(pol.drops),
                    "last_t": int(pol.last_t),
                    "previous": copy.deepcopy(pol.previous),
                    "row": copy.deepcopy(pol.row),
                    "entered": int(pol.entered),
                    "first_call": pol.first_call,
                    "ended": bool(pol.ended),
                    "above": int(getattr(pol, "above", 0)),
                    "adjustheat_guard": copy.deepcopy(getattr(pol, "adjustheat_guard", None)),
                },
                "last_measure": copy.deepcopy(self.last_measure),
                "last_tracker_out": copy.deepcopy(self.last_tracker_out),
                "last_risk": self.last_risk,
                "decision_scores": int(self.decision_scores),
                "step_count": int(self.step_count),
                "head_cadence_anchor_t": int(getattr(self, "_head_cadence_anchor_t", 0)),
            }
        return {
            "tracker": copy.deepcopy(self.tracker),
            "rules": copy.deepcopy(self.rules),
            "policy_state": {
                "above_run": int(getattr(self.policy, "above_run", 0)),
                "visit": copy.deepcopy(getattr(self.policy, "visit", None)),
                "deadline_step": getattr(self.policy, "deadline_step", None),
                "stage_entered_at": getattr(self.policy, "stage_entered_at", None),
                "last_decision": int(getattr(self.policy, "last_decision", -1)),
                "last_step": int(getattr(self.policy, "last_step", -1)),
                "step_result": copy.deepcopy(getattr(self.policy, "step_result", None)),
                "active": copy.deepcopy(getattr(self.policy, "active", None)),
            },
            "last_measure": copy.deepcopy(self.last_measure),
            "last_tracker_out": copy.deepcopy(self.last_tracker_out),
            "last_risk": self.last_risk,
            "decision_scores": int(self.decision_scores),
            "step_count": int(self.step_count),
            "head_cadence_anchor_t": int(getattr(self, "_head_cadence_anchor_t", 0)),
        }

    def restore_state(self, snap: dict[str, Any] | None) -> None:
        """Losslessly restore tracker/rules/policy state to an anchor or micro-snapshot."""
        if not snap:
            return
        if getattr(self, "_is_btask", False):
            self.tracker = copy.deepcopy(snap["tracker"])
            self.rules = copy.deepcopy(snap["rules"])
            self.policy.rules = self.rules
            bs = snap["btask_state"]
            self.policy.drops = copy.deepcopy(bs["drops"])
            self.policy.last_t = int(bs["last_t"])
            self.policy.previous = copy.deepcopy(bs["previous"])
            self.policy.row = copy.deepcopy(bs["row"])
            self.policy.entered = int(bs["entered"])
            self.policy.first_call = bs["first_call"]
            self.policy.ended = bool(bs["ended"])
            if self._is_p4b:
                self.policy.above = int(bs.get("above", 0))
                if "adjustheat_guard" in bs:
                    self.policy.adjustheat_guard = copy.deepcopy(bs["adjustheat_guard"])
            self.last_measure = copy.deepcopy(snap["last_measure"])
            self.last_tracker_out = copy.deepcopy(snap["last_tracker_out"])
            self.last_risk = snap["last_risk"]
            self.decision_scores = int(snap["decision_scores"])
            self.step_count = int(snap["step_count"])
            self._head_cadence_anchor_t = int(snap.get("head_cadence_anchor_t", 0))
            return
        self.tracker = copy.deepcopy(snap["tracker"])
        self.rules = copy.deepcopy(snap["rules"])
        self.policy.rules = self.rules
        ps = snap["policy_state"]
        self.policy.above_run = int(ps["above_run"])
        self.policy.visit = copy.deepcopy(ps["visit"])
        self.policy.deadline_step = ps["deadline_step"]
        self.policy.stage_entered_at = ps["stage_entered_at"]
        self.policy.last_decision = int(ps["last_decision"])
        self.policy.last_step = int(ps["last_step"])
        self.policy.step_result = copy.deepcopy(ps["step_result"])
        self.policy.active = copy.deepcopy(ps["active"])
        self.last_measure = copy.deepcopy(snap["last_measure"])
        self.last_tracker_out = copy.deepcopy(snap["last_tracker_out"])
        self.last_risk = snap["last_risk"]
        self.decision_scores = int(snap["decision_scores"])
        self.step_count = int(snap["step_count"])
        self._head_cadence_anchor_t = int(snap.get("head_cadence_anchor_t", 0))

    def _sync_rules_clock(self, t_step: int, *, clear_release_state: bool = False) -> None:
        """Keep `LiveRules`, `FastDropRules`, and `FastDropV2Rules` step clocks contiguous across rewinds."""
        t_i = int(t_step)
        if getattr(self, "_is_btask", False):
            self.policy.last_t = t_i - 1
            fast = getattr(self.policy.rules, "fast", None)
            if fast is not None:
                fast.last_t = t_i - 1
            if clear_release_state:
                self.policy.rules.reset()
                if fast is not None:
                    fast.last_t = t_i - 1
                for st_obj in self.policy.drops.values():
                    st_obj.update(held=0, free=0, armed=False)
                if self._is_p4b:
                    self.policy.above = 0
                    g = getattr(self.policy, "adjustheat_guard", None)
                    if g is not None:
                        g.pending.clear()
                        g.knob_op = None
                        g.best_gap = None
                        g.progress_at = None
                        g.touched = False
            return
        self.rules.last_t = t_i - 1
        for sub_name in ("fastdrop", "fastdrop_v2"):
            sub = getattr(self.rules, sub_name, None)
            if sub is None:
                continue
            sub.last_t = t_i - 1
            if clear_release_state and isinstance(getattr(sub, "states", None), dict):
                clear_fn = getattr(sub, "_clear_release", None)
                for st_obj in sub.states.values():
                    if callable(clear_fn):
                        clear_fn(st_obj)
                    elif isinstance(st_obj, dict):
                        st_obj.update(
                            held_run=0,
                            origin=None,
                            moved=0.0,
                            before_len=0,
                            before_move=0.0,
                            released=0,
                            onset=-1,
                            emitted=False,
                        )

    def advance_during_teacher(self, env: Any, t_step: int) -> dict[str, Any]:
        """Advance `Tracker12` & `LiveRules` step clock during TEACHER rescue (calls suppressed)."""
        t_i = int(t_step)
        self._sync_rules_clock(t_i, clear_release_state=False)
        x = self.tracker.measure(env)
        tr = self.tracker.step(x)
        if getattr(self, "_is_btask", False):
            self._btask_step_rules(t_i, x, tr)
        else:
            self.policy.on_step(t_i, tr, x, H=self.horizon)
            self.policy.above_run = 0
        self.last_measure = x
        self.last_tracker_out = tr
        self.step_count += 1
        return self.current_stage_summary()

    def prepare_for_vla_return(self, t_hb: int) -> dict[str, Any]:
        """Boundary Lock #2: refresh stage timer, sub-rule clocks, and release latches at handback `t_hb`."""
        t_i = int(t_hb)
        self._head_cadence_anchor_t = t_i
        if getattr(self, "_is_btask", False):
            self._sync_rules_clock(t_i, clear_release_state=True)
            self.policy.entered = t_i
            self.policy.first_call = None
            self.policy.ended = False
            return self.current_stage_summary()
        from stagehead.deploy12._shared import deadline

        self.policy.above_run = 0
        self.policy.last_step = t_i - 1
        self.policy.last_decision = t_i - 1
        self._sync_rules_clock(t_i, clear_release_state=True)
        self.rules.last_firing.clear()
        self.rules.history.clear()
        ctx = getattr(self.rules, "context", None)
        if ctx is not None:
            ctx.entered = t_i
            row = getattr(ctx, "row", None)
            if row is not None:
                key = row["stage_key"]
                self.policy.stage_entered_at = t_i
                self.policy.visit = (row["op_index"], key, t_i)
                self.policy.deadline_step = deadline(
                    t_i,
                    self.horizon,
                    self.rules.tables["budget_B"].get(key),
                    self.rules.tables["reserve_R"].get(key),
                )
        if self.rules.states:
            for st_d in self.rules.states:
                st_d["held"] = 0
                st_d["released"] = 0
                st_d["armed"] = False
                st_d["press"] = 0
                st_d["refreshed"] = t_i
                st_d["onset"] = -1
        return self.current_stage_summary()


def is_progress_server_enabled(progress_url: str | None) -> bool:
    """Return True iff a live VLM progress endpoint is configured."""
    url_norm = str(progress_url or "").strip().lower()
    return bool(url_norm) and url_norm not in ("none", "off", "disabled")


def query_vlm_dual_progress(
    task: str,
    dual_images_rgb: list[np.ndarray],
    *,
    instruction: str | None = None,
    progress_url: str = "none",
) -> list[float]:
    """Query the local GPU-1 `VLM progress` HTTP progress server using `(256, 512, 3)` dual RGB frames."""
    if not dual_images_rgb:
        return []
    if not is_progress_server_enabled(progress_url):
        return [0.0 for _ in dual_images_rgb]
    with tempfile.TemporaryDirectory(prefix="yh_q_") as td:
        paths: list[str] = []
        for idx, arr in enumerate(dual_images_rgb):
            p = Path(td) / f"q_{idx:03d}.jpg"
            Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(p, quality=95)
            paths.append(str(p))
        req_dict: dict[str, Any] = {"task": task, "dual_image_paths": paths}
        if instruction:
            req_dict["instruction"] = str(instruction)
        payload = json.dumps(req_dict).encode("utf-8")
        last_err: Exception | None = None
        for attempt_idx in range(3):
            try:
                req = urllib.request.Request(
                    progress_url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                if not res.get("ok"):
                    raise RuntimeError(f"VLM progress server error: {res}")
                return [float(x) for x in res["progress"]]
            except Exception as exc:
                last_err = exc
                if attempt_idx < 2:
                    time.sleep(0.3 * (2.5 ** attempt_idx))
        assert last_err is not None
        raise last_err


def render_5frame_filmstrip(
    frames: list[dict[str, Any]],
    *,
    task_lang: str = "",
    tile_size: int = 160,
) -> np.ndarray:
    """Render compact `5 cols x 2 rows` (`<= 850px` wide) Filmstrip + Progress curve highlighting `S_0`."""
    if not frames:
        raise ValueError("frames must be non-empty")
    cols = frames[-5:]
    n_cols = len(cols)
    progs = [float(c.get("progress", 0.0)) for c in cols]
    peak_idx = int(np.argmax(progs))

    col_imgs: list[np.ndarray] = []
    for idx, item in enumerate(cols):
        is_now = idx == n_cols - 1
        is_peak = idx == peak_idx
        border_col = (34, 197, 94) if is_peak else ((249, 115, 22) if is_now else (51, 65, 85))

        side = np.asarray(item["rgb_side"], dtype=np.uint8)
        wrist = np.asarray(item["rgb_wrist"], dtype=np.uint8)
        p_side = Image.fromarray(side).resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        p_wrist = Image.fromarray(wrist).resize((tile_size, tile_size), Image.Resampling.BILINEAR)

        col_h = 34 + tile_size + 4 + tile_size + 40
        canvas = Image.new("RGB", (tile_size + 6, col_h), border_col)
        inner = Image.new("RGB", (tile_size, col_h - 6), (20, 24, 34))
        inner.paste(p_side, (0, 32))
        inner.paste(p_wrist, (0, 32 + tile_size + 4))
        d = ImageDraw.Draw(inner)

        if is_peak and is_now:
            tag = " [NOW = PEAK S_0*]"
        elif is_peak:
            tag = " [PEAK S_0*]"
        elif is_now:
            tag = " [WAKE NOW]"
        else:
            tag = ""
        d.text(
            (6, 8),
            f"F_{idx} t={item['step']}{tag}",
            fill=(134, 239, 172) if is_peak else (248, 250, 252),
        )
        d.text(
            (6, 32 + 2 * tile_size + 8),
            f"P={item.get('progress', 0.0):.2f} | grip={item.get('opening_mm', 0.0):.0f}mm | "
            f"k={item.get('k_std', 0.0):.3f}",
            fill=(191, 219, 254),
        )
        canvas.paste(inner, (3, 3))
        col_imgs.append(np.asarray(canvas, dtype=np.uint8))

    grid_row = np.hstack(col_imgs)
    width_px = grid_row.shape[1]

    top = Image.new("RGB", (width_px, 34), (15, 23, 42))
    ImageDraw.Draw(top).text(
        (10, 9),
        f"Call Head 5-Frame Filmstrip & Progress Peak Anchor | {task_lang}"[:118],
        fill=(255, 255, 255),
    )

    spark_h = 68
    spark = Image.new("RGB", (width_px, spark_h), (15, 23, 42))
    sd = ImageDraw.Draw(spark)
    sd.line([(16, spark_h - 14), (width_px - 16, spark_h - 14)], fill=(71, 85, 105), width=1)
    col_w = width_px / float(n_cols)
    pts: list[tuple[int, int]] = []
    for idx, p in enumerate(progs):
        cx = int(round((idx + 0.5) * col_w))
        cy = int(round((spark_h - 16) - np.clip(p, 0.0, 1.0) * (spark_h - 30)))
        pts.append((cx, cy))
    if len(pts) >= 2:
        sd.line(pts, fill=(56, 189, 248), width=3)
    for idx, (cx, cy) in enumerate(pts):
        col = (34, 197, 94) if idx == peak_idx else (248, 250, 252)
        r = 6 if idx == peak_idx else 4
        sd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        sd.text((cx - 18, max(2, cy - 16)), f"P={progs[idx]:.2f}", fill=col)

    return np.vstack([np.asarray(top, dtype=np.uint8), grid_row, np.asarray(spark, dtype=np.uint8)])


def select_5_key_frames(
    records: list[dict[str, Any]],
    wake_idx: int,
    *,
    preferred_anchor_step: int | None = None,
) -> list[dict[str, Any]]:
    """Select 5 informative temporal frames up to `wake_idx` (settled post-base-navigation when applicable)."""
    upto_wake = records[: wake_idx + 1]
    nav_indices = [i for i, r in enumerate(upto_wake) if r.get("base_moving", False)]
    if nav_indices:
        last_nav = nav_indices[-1]
        pool = upto_wake[last_nav + 1 :] or [upto_wake[-1]]
    else:
        pool = upto_wake
    local_wake = len(pool) - 1
    if preferred_anchor_step is not None:
        peak_local_idx = min(
            range(len(pool)),
            key=lambda i: abs(int(pool[i]["step"]) - int(preferred_anchor_step)),
        )
    else:
        peak_local_idx = int(np.argmax([r["progress"] for r in pool]))
    if len(pool) <= 5:
        return list(pool)
    lin = [0, local_wake // 3, (2 * local_wake) // 3, max(0, local_wake - 1), local_wake]
    if peak_local_idx not in lin:
        lin[2] = peak_local_idx
    chosen = sorted(set(lin))
    while len(chosen) < 5:
        for cand in range(local_wake + 1):
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) == 5:
                    break
        chosen.sort()
    return [pool[i] for i in chosen[:5]]


def resolve_callhead12_safe_risk_cutoff(wake_threshold: float | None = None) -> float:
    """Compute the pre-surge healthy risk cutoff below `callhead12`'s wake threshold."""
    thresh = 0.85 if wake_threshold is None else float(wake_threshold)
    return float(np.clip(thresh - 0.15, 0.55, 0.75))


def select_callhead12_pre_surge_step(
    chunk_records: list[dict[str, Any]],
    wake_idx: int,
    *,
    wake_threshold: float | None = None,
) -> int | None:
    """Return the latest non-zero settled pre-wake step whose `callhead_risk` stayed in the healthy band."""
    if wake_idx <= 0 or not chunk_records:
        return None
    upto_wake = chunk_records[: wake_idx + 1]
    nav_indices = [i for i, r in enumerate(upto_wake) if r.get("base_moving", False)]
    pool = (upto_wake[nav_indices[-1] + 1 :] or [upto_wake[-1]]) if nav_indices else upto_wake
    pre_wake = [r for r in pool[:-1] if int(r["step"]) > 0]
    if not pre_wake:
        return None
    safe_cutoff = resolve_callhead12_safe_risk_cutoff(wake_threshold)

    def _risk(rec: dict[str, Any]) -> float:
        if "callhead_risk" in rec and rec["callhead_risk"] is not None:
            return float(rec["callhead_risk"])
        return float(np.clip(1.0 - float(rec.get("progress", 0.0)), 0.0, 1.0))

    healthy = [r for r in pre_wake if _risk(r) <= safe_cutoff]
    if healthy:
        return int(healthy[-1]["step"])
    best = min(pre_wake, key=lambda r: (round(_risk(r), 3), -int(r["step"])))
    return int(best["step"])


def choose_callhead12_default_frame_index(
    film_frames: list[dict[str, Any]],
    *,
    wake_threshold: float | None = None,
) -> int:
    """Pick the latest healthy non-zero pre-wake frame from `F_0..F_4` under `callhead12`.

    Under `callhead12`, `progress = 1 - risk` is highest at `t=0` and falls as failure risk climbs.
    Using `argmax(progress)` therefore collapsed ~60% of episodes to `F_0 (step=0)` or `F_1`.
    Instead, select the latest non-zero frame strictly before the wake frame whose risk stays within
    the healthy pre-surge band (falling back to the lowest-risk non-zero pre-wake frame, preferring
    later frames on ties, and only falling back to `F_0=0` if no non-zero frame exists).
    """
    if len(film_frames) <= 1:
        return 0
    non_zero = [i for i, f in enumerate(film_frames) if int(f.get("step", 0)) > 0]
    if not non_zero:
        return 0
    last_idx = len(film_frames) - 1
    pre_wake_nz = [i for i in non_zero if i < last_idx]
    candidates = pre_wake_nz if pre_wake_nz else non_zero
    safe_cutoff = resolve_callhead12_safe_risk_cutoff(wake_threshold)

    def _risk(idx: int) -> float:
        f = film_frames[idx]
        if "callhead_risk" in f and f["callhead_risk"] is not None:
            return float(f["callhead_risk"])
        return float(np.clip(1.0 - float(f.get("progress", 0.0)), 0.0, 1.0))

    healthy = [i for i in candidates if _risk(i) <= safe_cutoff]
    if healthy:
        return int(healthy[-1])
    return int(min(candidates, key=lambda i: (round(_risk(i), 3), -i)))


def select_callhead12_return_cut_index(
    chunk_records: list[dict[str, Any]],
    *,
    wake_threshold: float | None = None,
    was_triggered_by_rule: bool = False,
    started_holding: bool = False,
    abort_reason: str = "",
) -> int:
    """Bounded Pre-Wake Rewind for Multi-Cycle `Return -> VLA -> Re-Call` (strictly `idx >= 0`, i.e., `step >= t_hb`).

    Reuses the exact `callhead12` healthy pre-surge band from Call 1 while enforcing:
      1. Boundary Lock #1: never rewinds before `chunk_records[0]` (`t_hb`).
      2. Abort-aware tail trimming: strips the exact physical detection window of `vla_dead_stall`
         (4 chunks / 64 steps), `oscillation` (3 chunks / 48 steps), hard rule triggers / empty grasp
         (2 chunks / 32 steps), or risk head surge (1 chunk + healthy pre-surge band walk-back).
      3. Peak-stage preservation: prefers the latest healthy pre-surge frame in the highest
         reached `Tracker12` stage (preventing post-drop or post-regression slices).
      4. Holding preservation: if VLA started holding an object and did NOT advance to a new stage,
         excludes post-drop frames (`opening_m < 0.002` or `> 0.074`) so TEACHER resumes while still holding.
    """
    if len(chunk_records) <= 1:
        return 0

    safe_cutoff = resolve_callhead12_safe_risk_cutoff(wake_threshold)

    def _risk(rec: dict[str, Any]) -> float:
        if rec.get("callhead_risk") is not None:
            return float(rec["callhead_risk"])
        return 0.25

    def _stage_rank(rec: dict[str, Any]) -> tuple[int, int]:
        st = rec.get("ch12_stage") or {}
        return (int(st.get("stage_index", -1)), int(st.get("op_stage_sum", 0)))

    start_rank = _stage_rank(chunk_records[0])
    reason_l = str(abort_reason or "").lower()
    if "dead_stall" in reason_l:
        tail_drop_chunks = 4
    elif "oscillation" in reason_l:
        tail_drop_chunks = 3
    elif any(k in reason_l for k in ("empty_grasp", "k_std_spike", "plateau", "cliff")):
        tail_drop_chunks = 2
    elif was_triggered_by_rule:
        tail_drop_chunks = 2
    else:
        tail_drop_chunks = 1
    end_excl = max(1, len(chunk_records) - tail_drop_chunks)

    cands = list(range(1, end_excl))
    if not cands:
        return 0

    # Filter out post-drop frames when robot started holding and stage didn't advance
    def _holding_ok(i: int) -> bool:
        if not started_holding:
            return True
        if _stage_rank(chunk_records[i]) > start_rank:
            return True
        op = float(chunk_records[i].get("opening_m", 0.0))
        return 0.002 <= op <= 0.074

    valid = [i for i in cands if _holding_ok(i)]
    if not valid:
        return 0

    peak_rank = max(_stage_rank(chunk_records[i]) for i in valid)
    at_peak = [i for i in valid if _stage_rank(chunk_records[i]) == peak_rank]

    # Prefer latest settled healthy frame at peak stage; fall back to navigation frame if all moving
    healthy_peak = [i for i in at_peak if _risk(chunk_records[i]) <= safe_cutoff]
    if healthy_peak:
        settled = [i for i in healthy_peak if not chunk_records[i].get("base_moving", False)]
        return int(settled[-1] if settled else healthy_peak[-1])

    # Fallback: lowest-risk frame at peak stage (preferring later frames on ties)
    best_peak = min(at_peak, key=lambda i: (round(_risk(chunk_records[i]), 3), -i))
    return int(best_peak)


def select_5_key_frames_near_anchor(
    records: list[dict[str, Any]],
    wake_idx: int,
    *,
    anchor_step: int | None = None,
    offsets: tuple[int, int, int] = (320, 160, 64),
) -> list[dict[str, Any]]:
    """Select 5 frames densely concentrated around the pre-surge healthy anchor before `wake_idx`.

    Targets `[anchor - 320, anchor - 160, anchor - 64, anchor, wake]` (preferring settled
    `base_moving=False` frames), giving ~16s of fine-grained visual rewind right before failure
    even on 1500+ step horizons, while `CallHeadStageInfo.history_records` retains all 16-step
    snapshots back to `t=0` for progressive local rewind.
    """
    upto_wake = records[: wake_idx + 1]
    if len(upto_wake) <= 5:
        return list(upto_wake)
    wake_step = int(upto_wake[-1]["step"])
    eff_anchor = (
        int(anchor_step)
        if anchor_step is not None and 0 < int(anchor_step) < wake_step
        else int(upto_wake[-2]["step"])
    )
    settled_indices = [i for i, r in enumerate(upto_wake[:-1]) if not r.get("base_moving", False)]
    pool_pre = settled_indices if settled_indices else list(range(len(upto_wake) - 1))

    def _snap_idx(target_step: int, excluded: set[int]) -> int | None:
        cands = [i for i in pool_pre if i not in excluded]
        if not cands:
            cands = [i for i in range(len(upto_wake) - 1) if i not in excluded]
        if not cands:
            return None
        return min(cands, key=lambda i: (abs(int(upto_wake[i]["step"]) - target_step), -i))

    chosen_set: set[int] = {len(upto_wake) - 1}
    # Lock the exact anchor frame first, then populate near-failure offsets backwards
    for t_step in (eff_anchor, *(max(0, eff_anchor - off) for off in reversed(offsets))):
        picked = _snap_idx(int(t_step), chosen_set)
        if picked is not None:
            chosen_set.add(picked)
        if len(chosen_set) == 5:
            break
    # Fill any remaining slots with nearest pre-wake frames (preferring settled frames near anchor)
    if len(chosen_set) < 5:
        rem = [i for i in range(len(upto_wake) - 1) if i not in chosen_set]
        rem.sort(key=lambda i: (bool(upto_wake[i].get("base_moving", False)), abs(int(upto_wake[i]["step"]) - eff_anchor)))
        for idx in rem:
            chosen_set.add(idx)
            if len(chosen_set) == 5:
                break
    return [upto_wake[i] for i in sorted(chosen_set)[:5]]


def find_progressive_history_backstep(
    history_records: list[dict[str, Any]],
    current_step: int,
    backstep_count: int,
    *,
    explicit_rewind_steps: int | None = None,
    explicit_target_step: int | None = None,
    max_local_backsteps: int = 1,
) -> dict[str, Any] | None:
    """Pick the next earlier healthy snapshot from the 16-step `history_records` pool.

    - Explicit Teacher calls (`explicit_rewind_steps` / `explicit_target_step`) can select any
      earlier settled 16-step snapshot.
    - Automatic passive backsteps are bounded to 2 hops (`max_local_backsteps=1` -> `rbc <= 2`):
      * Hop 0 (`backstep_count < max_local_backsteps`): medium local rewind (`-96` steps, skipping
        `base_moving` frames when possible) to recover local pre-failure drift while preserving prefix.
      * Hop 1 (`backstep_count >= max_local_backsteps`): decisive fallback directly to the earliest
        clean anchor (`t=0`) to avoid burning tokens across 3-4 tiny hops on unrecoverable states.
    """
    if not history_records:
        return None
    cur = int(current_step)
    earlier = [r for r in history_records if int(r["step"]) < cur]
    if not earlier:
        return None

    if explicit_target_step is not None:
        target = max(0, min(cur - 1, int(explicit_target_step)))
        settled = [r for r in earlier if not r.get("base_moving", False)]
        pool = settled if settled else earlier
        return min(pool, key=lambda r: (abs(int(r["step"]) - target), abs(int(r["step"]) - cur)))

    if explicit_rewind_steps is not None:
        delta = max(16, int(explicit_rewind_steps))
        target = max(0, cur - delta)
    else:
        if int(backstep_count) >= max(0, int(max_local_backsteps)):
            return min(earlier, key=lambda r: int(r["step"]))
        schedule = (96, 160)
        delta = schedule[min(max(0, int(backstep_count)), len(schedule) - 1)]
        target = max(0, cur - delta)

    # Require moving back at least 32 steps when non-trivial snapshots exist, preferring settled frames.
    far_enough = [r for r in earlier if (cur - int(r["step"])) >= 32]
    pool = far_enough if far_enough else earlier
    settled_pool = [r for r in pool if not r.get("base_moving", False)]
    eff_pool = settled_pool if settled_pool else pool
    if target > 0:
        non_zero = [r for r in eff_pool if int(r["step"]) > 0]
        if non_zero:
            return min(non_zero, key=lambda r: (abs(int(r["step"]) - target), -int(r["step"])))
    return min(eff_pool, key=lambda r: (abs(int(r["step"]) - target), -int(r["step"])))


@dataclass
class CallHeadStageInfo:
    """Output of Node `a. Call Head` (`VLA -> Teacher` early intervention & healthy anchor selection)."""

    wake_step: int
    wake_reasons: list[str]
    sentinel_peak_step: int
    default_frame_index: int
    default_s0_step: int
    film_frames: list[dict[str, Any]]
    filmstrip_rgb: np.ndarray
    film_summary: list[dict[str, Any]]
    student_self_succeeded: bool = False
    student_mode: str = "openpi"
    t0_snapshot: dict[str, Any] | None = None
    history_records: list[dict[str, Any]] = field(default_factory=list)
    callhead12_runtime: Any = None
    callhead12_operating_point: str = DEFAULT_CALLHEAD12_OPERATING_POINT


def run_call_head_from_t0(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    task: str,
    progress_url: str = "none",
    openpi_port: int | None = 8765,
    student_config: StudentAdapterConfig | None = None,
    case_dir: str | Path | None = None,
    seed: int = 7,
    episode_index: int = 0,
    split: str = "pretrain",
    max_wake_step: int = 224,
    max_student_steps: int | None = 550,
    sentinel_cfg: dict[str, Any] | None = None,
    use_shared_callhead_cache: bool = True,
    call_head_mode: str = "sentinel",
    callhead12_operating_point: str = DEFAULT_CALLHEAD12_OPERATING_POINT,
) -> tuple[Any, CallHeadStageInfo]:
    """Roll out or replay student from `t=0`, trigger `OrthogonalDualSentinel` or `callhead12`, and build `F_0..F_4`."""
    eff_student_cfg = (
        student_config
        if student_config is not None
        else StudentAdapterConfig(mode="openpi", openpi_port=openpi_port)
    )
    use_callhead12 = str(call_head_mode).strip().lower() == "callhead12"

    src_path = Path(source_dir)
    out_path = Path(out_dir)
    backend, init_meta = load_initial_bundle(src_path / "initial")
    manifest_obj = init_meta.get("manifest", init_meta) if isinstance(init_meta, dict) else {}
    bundle_gl = str((manifest_obj.get("numerical_environment") or {}).get("MUJOCO_GL", "")).lower()
    active_gl = str(os.environ.get("MUJOCO_GL", "egl")).lower()

    trace_path = src_path / "trace.npz"
    shared_cache_env = (
        os.environ.get("AUTORESCUE_SHARED_CALLHEAD_CACHE_DIR", "").strip()
        if use_shared_callhead_cache
        else ""
    )
    shared_cache_dir = Path(shared_cache_env) if shared_cache_env else None
    if int(max_wake_step) != 224:
        cache_prefix = f"{src_path.name}_w{int(max_wake_step)}"
    else:
        cache_prefix = src_path.name
    cached_npz = (shared_cache_dir / f"{cache_prefix}_actions.npz") if shared_cache_dir else None
    cached_kstd = (shared_cache_dir / f"{cache_prefix}_kstd.json") if shared_cache_dir else None

    use_shared_cache = (
        (not use_callhead12)
        and bool(
            cached_npz is not None
            and cached_kstd is not None
            and cached_npz.is_file()
            and cached_kstd.is_file()
        )
    )
    need_live_rollout = (not use_shared_cache) and (
        use_callhead12
        or (not trace_path.is_file())
        or (bundle_gl == "osmesa" and active_gl == "egl" and int(max_wake_step) >= 64)
    )

    student_actions: np.ndarray | None = None
    if use_shared_cache and cached_npz is not None:
        with np.load(cached_npz, allow_pickle=False) as saved:
            student_actions = np.asarray(saved["actions"], dtype=np.float64).copy()
    elif not need_live_rollout and trace_path.is_file():
        with np.load(trace_path, allow_pickle=False) as saved:
            student_actions = np.asarray(saved["actions"], dtype=np.float64).copy()

    telem_k_std: dict[int, float] = {}
    if use_shared_cache and cached_kstd is not None:
        try:
            raw_k = json.loads(cached_kstd.read_text(encoding="utf-8"))
            telem_k_std = {int(k): float(v) for k, v in raw_k.items()}
        except Exception:
            telem_k_std = {}
    else:
        telem_path = src_path / "telemetry.json"
        if not need_live_rollout and telem_path.is_file():
            try:
                telem_obj = json.loads(telem_path.read_text(encoding="utf-8"))
                for item in telem_obj.get("records", []):
                    if "k_std" in item and "step" in item:
                        telem_k_std[int(item["step"])] = float(item["k_std"])
            except Exception:
                telem_k_std = {}

    openpi_client = None
    robocasa_policy_input_fn = None
    panda_omron_action_fn = None
    student_chunk_cls = None
    if (need_live_rollout or not telem_k_std) and eff_student_cfg.openpi_port is not None:
        try:
            from autodagger.integrations.openpi import (
                StudentChunk as _sc,
            )
            from autodagger.integrations.openpi import (
                panda_omron_action as _poa,
            )
            from autodagger.integrations.openpi import (
                robocasa_policy_input as _rpi,
            )

            openpi_client = open_pi05_client(int(eff_student_cfg.openpi_port))
            robocasa_policy_input_fn = _rpi
            panda_omron_action_fn = _poa
            student_chunk_cls = _sc
        except Exception:
            openpi_client = None
            if need_live_rollout and trace_path.is_file():
                with np.load(trace_path, allow_pickle=False) as saved:
                    student_actions = np.asarray(saved["actions"], dtype=np.float64).copy()
                need_live_rollout = False

    rng = np.random.Generator(np.random.PCG64(20269100 + int(backend.seed) * 1000))
    rollout_rng = np.random.Generator(np.random.PCG64(100_000 + int(backend.seed)))
    task_lang = str(backend.observe().metadata["task_language"])
    live_trace = new_trace(backend)
    step_actions_log: list[np.ndarray] = []
    last_grip = -1.0
    env_official_h = resolve_official_task_horizon(
        task,
        default=int(getattr(getattr(backend, "env", None), "horizon", 550) or 550),
    )
    if getattr(backend, "env", None) is not None and int(getattr(backend.env, "horizon", 0) or 0) < env_official_h:
        backend.env.horizon = int(env_official_h)
    eff_max_student_steps = (
        env_official_h
        if (max_student_steps is None or int(max_student_steps) <= 0)
        else int(max_student_steps)
    )
    horizon = (
        eff_max_student_steps
        if need_live_rollout
        else min(len(student_actions) if student_actions is not None else 0, int(max_wake_step))
    )
    chunk_records: list[dict[str, Any]] = []
    self_succeeded = False
    ch12_rt: CallHead12Runtime | None = None
    ch12_first_call: dict[str, Any] | None = None
    ch12_risk_by_step: dict[int, float] = {}
    if use_callhead12:
        ch12_rt = CallHead12Runtime(
            task,
            backend.env,
            operating_point=callhead12_operating_point,
            device="cpu",
        )
        if max_student_steps is None or int(max_student_steps) <= 0:
            horizon = min(env_official_h, ch12_rt.horizon)

    def sample_k_std(step_idx: int) -> float:
        if use_callhead12:
            return 0.0
        if step_idx in telem_k_std:
            return telem_k_std[step_idx]
        if openpi_client is not None and robocasa_policy_input_fn is not None:
            req = robocasa_policy_input_fn(backend.observe())
            n1 = rng.standard_normal((50, 32), dtype=np.float32)
            n2 = rng.standard_normal((50, 32), dtype=np.float32)
            with _OPENPI_LOCK:
                r1 = openpi_client.infer({**req, "_autodagger_noise": n1})
                r2 = openpi_client.infer({**req, "_autodagger_noise": n2})
            a1 = np.asarray(r1["actions"], dtype=np.float64)[:16, :3]
            a2 = np.asarray(r2["actions"], dtype=np.float64)[:16, :3]
            return round(float(np.mean(np.std(np.stack([a1, a2], axis=0), axis=0))), 5)
        return 0.030

    def record_boundary(step_idx: int) -> None:
        snap_now = make_full_snapshot(backend, live_trace, step_actions_log, last_grip)
        views = render_top_left_views(backend)
        prop = extract_proprio_summary(backend)
        obs_vals = backend.observe().values
        base_pos = np.asarray(obs_vals.get("robot0_base_pos", [0.0, 0.0, 0.0]), dtype=np.float64).copy()
        base_quat = np.asarray(obs_vals.get("robot0_base_quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64).copy()
        prev_step = int(chunk_records[-1]["step"]) if chunk_records else 0
        recent_acts = step_actions_log[prev_step:step_idx]
        gated_base_cmd = max(
            (
                float(np.linalg.norm(a[7:10]))
                for a in recent_acts
                if len(a) >= 10 and (len(a) < 12 or float(a[11]) >= 0.0)
            ),
            default=0.0,
        )
        if chunk_records:
            trans_disp = float(np.linalg.norm(base_pos - chunk_records[-1]["base_pos"]))
            q_prev = chunk_records[-1]["base_quat"]
            q_prev_n = float(np.linalg.norm(q_prev))
            q_now_n = float(np.linalg.norm(base_quat))
            if q_prev_n > 1e-8 and q_now_n > 1e-8:
                dot_q = float(np.clip(abs(np.dot(q_prev / q_prev_n, base_quat / q_now_n)), 0.0, 1.0))
                yaw_rad = 2.0 * float(np.arccos(dot_q))
            else:
                yaw_rad = 0.0
            base_disp_m = trans_disp + 0.5 * yaw_rad
        else:
            base_disp_m = 0.0

        chunk_records.append(
            {
                "step": step_idx,
                "full_snap": snap_now,
                "rgb_side": views["left"],
                "rgb_wrist": views["wrist"],
                "dual_256": make_dual_256(views["left"], views["wrist"]),
                "eef_pos": np.asarray(prop["eef_pos"], dtype=np.float64),
                "base_pos": base_pos,
                "base_quat": base_quat,
                "base_cmd_norm": round(float(gated_base_cmd), 5),
                "base_disp_m": round(float(base_disp_m), 5),
                "opening_m": float(prop["opening_m"]),
                "fingers_stopped": bool(prop["fingers_stopped"]),
                "commanded_close": bool(last_grip >= 0.2),
                "k_std": sample_k_std(step_idx),
                **(
                    {
                        "ch12_state_snap": ch12_rt.snapshot_state(),
                        "ch12_stage": ch12_rt.current_stage_summary(),
                    }
                    if ch12_rt is not None
                    else {}
                ),
            }
        )

    try:
        record_boundary(0)
        if need_live_rollout and use_callhead12 and ch12_rt is not None:
            assert (
                openpi_client is not None
                and robocasa_policy_input_fn is not None
                and panda_omron_action_fn is not None
                and student_chunk_cls is not None
            )
            chunk = student_chunk_cls(replan_steps=16, action_horizon=50)
            calls = 0
            consec_succ = 0
            for st in range(horizon):
                is_dec_pt = not chunk.pending
                req_now: dict[str, Any] | None = None
                siglip_now: np.ndarray | None = None
                native_queue_now: np.ndarray | None = None
                if is_dec_pt:
                    obs = backend.observe()
                    if obs.metadata.get("image_origin") is None:
                        obs.metadata["image_origin"] = "top_left"
                    req_now = robocasa_policy_input_fn(obs)
                    noise = rollout_rng.standard_normal((50, 32), dtype=np.float32)
                    infer_req: dict[str, Any] = {**req_now, "_autodagger_noise": noise}
                    if ch12_first_call is None and ch12_rt.head_enabled:
                        infer_req["_return_siglip_grid"] = True
                    with _OPENPI_LOCK:
                        resp = openpi_client.infer(infer_req)
                    siglip_raw = resp.get("siglip_grid_fp16")
                    if siglip_raw is not None:
                        siglip_now = np.asarray(siglip_raw, dtype=np.float16)
                    acts_arr = np.asarray(resp["actions"], dtype=np.float64)
                    chunk.load(acts_arr, calls)
                    calls += 1
                    if ch12_first_call is None and ch12_rt.head_enabled:
                        q_len = min(16, len(acts_arr))
                        native_queue_now = np.stack(
                            [
                                np.asarray(
                                    panda_omron_action_fn(backend.env, acts_arr[qi], clip_continuous=True)[0],
                                    dtype=np.float32,
                                )
                                for qi in range(q_len)
                            ],
                            axis=0,
                        )

                if ch12_first_call is None:
                    step_ans = ch12_rt.on_step(st, backend.env)
                    dec_ans = step_ans
                    if (not step_ans.get("call")) and is_dec_pt and req_now is not None and native_queue_now is not None:
                        raw_env_obs = getattr(backend, "_last_obs", None) or backend.observe().values
                        dec_ans = ch12_rt.on_decision(
                            st,
                            req_now,
                            siglip_now,
                            native_queue_now,
                            raw_env_obs,
                        )
                    if dec_ans.get("risk") is not None:
                        ch12_risk_by_step[st] = float(dec_ans["risk"])
                    if st > 0 and (st % 16 == 0 or dec_ans.get("call")):
                        if not chunk_records or int(chunk_records[-1]["step"]) != st:
                            record_boundary(st)
                    if dec_ans.get("call"):
                        ch12_first_call = {
                            "step": int(st),
                            "reason": str(dec_ans.get("reason") or "callhead12"),
                            "risk": float(dec_ans["risk"]) if dec_ans.get("risk") is not None else ch12_rt.last_risk,
                            "risk_std": float(dec_ans["risk_std"]) if dec_ans.get("risk_std") is not None else None,
                            "threshold": float(dec_ans["threshold"]) if dec_ans.get("threshold") is not None else None,
                            "above_run": int(dec_ans.get("above_run", 0)),
                            "triggered_by_rule": str(dec_ans.get("reason") or "") != "head",
                        }

                pred, _, _ = chunk.pop()
                act_arr, _ = panda_omron_action_fn(backend.env, pred, clip_continuous=True)
                act = np.asarray(act_arr, dtype=np.float64)
                record_step(backend, act, live_trace)
                executed_act = live_trace["actions"][-1].copy()
                last_grip = float(executed_act[6])
                step_actions_log.append(executed_act)
                if bool(backend.verify()):
                    consec_succ += 1
                    if consec_succ >= 15:
                        self_succeeded = True
                        record_boundary(st + 1)
                        break
                else:
                    consec_succ = 0
            if (not self_succeeded) and ch12_first_call is None:
                if not chunk_records or int(chunk_records[-1]["step"]) != len(step_actions_log):
                    record_boundary(len(step_actions_log))
        elif need_live_rollout:
            assert (
                openpi_client is not None
                and robocasa_policy_input_fn is not None
                and panda_omron_action_fn is not None
                and student_chunk_cls is not None
            )
            chunk = student_chunk_cls(replan_steps=16, action_horizon=50)
            calls = 0
            consec_succ = 0
            for st in range(horizon):
                if not chunk.pending:
                    obs = backend.observe()
                    if obs.metadata.get("image_origin") is None:
                        obs.metadata["image_origin"] = "top_left"
                    req = robocasa_policy_input_fn(obs)
                    noise = rollout_rng.standard_normal((50, 32), dtype=np.float32)
                    with _OPENPI_LOCK:
                        resp = openpi_client.infer({**req, "_autodagger_noise": noise})
                    chunk.load(resp["actions"], calls)
                    calls += 1
                pred, _, _ = chunk.pop()
                act_arr, _ = panda_omron_action_fn(backend.env, pred, clip_continuous=True)
                act = np.asarray(act_arr, dtype=np.float64)
                record_step(backend, act, live_trace)
                executed_act = live_trace["actions"][-1].copy()
                last_grip = float(executed_act[6])
                step_actions_log.append(executed_act)
                if bool(backend.verify()):
                    consec_succ += 1
                    if consec_succ >= 15:
                        self_succeeded = True
                        record_boundary(st + 1)
                        break
                else:
                    consec_succ = 0
                if (st + 1) <= int(max_wake_step) and (
                    (st + 1) % 16 == 0 or (st + 1) == int(max_wake_step)
                ):
                    record_boundary(st + 1)
        else:
            assert student_actions is not None
            for st in range(horizon):
                act = student_actions[st]
                record_step(backend, act, live_trace)
                executed_act = live_trace["actions"][-1].copy()
                last_grip = float(executed_act[6])
                step_actions_log.append(executed_act)
                if (st + 1) % 16 == 0 or (st + 1) == horizon:
                    record_boundary(st + 1)
    finally:
        if openpi_client is not None:
            openpi_client.close()

    if self_succeeded:
        out_path.mkdir(parents=True, exist_ok=True)
        self_succ_npz = out_path / "self_success_trajectory.npz"
        if not self_succ_npz.exists():
            save_trace(self_succ_npz, trace_arrays(live_trace))
        if use_callhead12 and ch12_rt is not None:
            (out_path / "callhead12_telemetry.json").write_text(
                json.dumps(
                    {
                        "task": task,
                        "short_task": ch12_rt.short_task,
                        "operating_point": ch12_rt.operating_point,
                        "head_enabled": ch12_rt.head_enabled,
                        "used_tables_fallback": ch12_rt.used_tables_fallback,
                        "horizon": ch12_rt.horizon,
                        "student_self_succeeded": True,
                        "steps_executed": len(step_actions_log),
                        "decision_scores": ch12_rt.decision_scores,
                        "first_call": ch12_first_call,
                        "false_positive_saved_by_self_success": ch12_first_call is not None,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
        stage_info = CallHeadStageInfo(
            wake_step=int(chunk_records[-1]["step"]),
            wake_reasons=["student_self_succeeded_live_egl"],
            sentinel_peak_step=int(chunk_records[-1]["step"]),
            default_frame_index=0,
            default_s0_step=int(chunk_records[-1]["step"]),
            film_frames=chunk_records[-1:],
            filmstrip_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
            film_summary=[],
            student_self_succeeded=True,
            student_mode=eff_student_cfg.mode,
        )
        return backend, stage_info

    if (
        not self_succeeded
        and not use_callhead12
        and not use_shared_cache
        and shared_cache_dir is not None
        and cached_npz is not None
        and cached_kstd is not None
        and step_actions_log
    ):
        shared_cache_dir.mkdir(parents=True, exist_ok=True)
        if not cached_npz.exists():
            tmp_npz = shared_cache_dir / f".{src_path.name}_{os.getpid()}.npz"
            np.savez_compressed(tmp_npz, actions=np.stack(step_actions_log, axis=0))
            os.replace(tmp_npz, cached_npz)
        if not cached_kstd.exists():
            k_map = {str(int(r["step"])): float(r["k_std"]) for r in chunk_records}
            tmp_k = shared_cache_dir / f".{cache_prefix}_{os.getpid()}.json"
            tmp_k.write_text(json.dumps(k_map, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_k, cached_kstd)

    ch12_wake_threshold: float | None = None
    ch12_preferred_anchor_step: int | None = None
    if use_callhead12 and ch12_rt is not None:
        # Map callhead12 risk trajectory onto filmstrip progress proxy (1 - risk).
        last_seen_risk = 0.25
        for rec in chunk_records:
            st_i = int(rec["step"])
            if st_i in ch12_risk_by_step:
                last_seen_risk = float(np.clip(ch12_risk_by_step[st_i], 0.0, 1.0))
            rec["callhead_risk"] = round(float(last_seen_risk), 4)
            rec["progress"] = round(float(np.clip(1.0 - last_seen_risk, 0.0, 1.0)), 4)
            rec["progress_raw"] = rec["progress"]
            rec["base_moving"] = bool(
                float(rec.get("base_cmd_norm", 0.0)) > 0.02
                or float(rec.get("base_disp_m", 0.0)) > 0.004
            )
        wake_idx = len(chunk_records) - 1
        if ch12_first_call is not None:
            r_name = str(ch12_first_call["reason"])
            r_risk = ch12_first_call.get("risk")
            if ch12_first_call.get("threshold") is not None:
                ch12_wake_threshold = float(ch12_first_call["threshold"])
            if r_name == "head" and r_risk is not None:
                wake_reasons = [f"callhead12:head(risk={float(r_risk):.2f})"]
            else:
                wake_reasons = [f"callhead12:{r_name}"]
            # Mark rule-triggered wake frame low so default anchor favors pre-drop settled frame when available
            if ch12_first_call.get("triggered_by_rule") and len(chunk_records) >= 2:
                chunk_records[wake_idx]["callhead_risk"] = 0.95
                chunk_records[wake_idx]["progress"] = 0.05
            ch12_preferred_anchor_step = select_callhead12_pre_surge_step(
                chunk_records,
                wake_idx,
                wake_threshold=ch12_wake_threshold,
            )
            peak_step = (
                int(ch12_preferred_anchor_step)
                if ch12_preferred_anchor_step is not None
                else int(chunk_records[max(0, wake_idx - 1)]["step"])
            )
        else:
            wake_reasons = ["callhead12:horizon_cap_wake"]
            ch12_preferred_anchor_step = select_callhead12_pre_surge_step(
                chunk_records,
                wake_idx,
                wake_threshold=ch12_wake_threshold,
            )
            peak_step = (
                int(ch12_preferred_anchor_step)
                if ch12_preferred_anchor_step is not None
                else int(chunk_records[wake_idx]["step"])
            )
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "callhead12_telemetry.json").write_text(
            json.dumps(
                {
                    "task": task,
                    "short_task": ch12_rt.short_task,
                    "operating_point": ch12_rt.operating_point,
                    "head_enabled": ch12_rt.head_enabled,
                    "used_tables_fallback": ch12_rt.used_tables_fallback,
                    "horizon": ch12_rt.horizon,
                    "student_self_succeeded": False,
                    "steps_executed": len(step_actions_log),
                    "decision_scores": ch12_rt.decision_scores,
                    "first_call": ch12_first_call,
                    "wake_step": int(chunk_records[wake_idx]["step"]),
                    "wake_reasons": wake_reasons,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        preds_raw = query_vlm_dual_progress(
            task,
            [r["dual_256"] for r in chunk_records],
            instruction=task_lang,
            progress_url=progress_url,
        )
        ema = preds_raw[0] if preds_raw else 0.0
        for rec, raw_p in zip(chunk_records, preds_raw, strict=False):
            ema = 0.65 * raw_p + 0.35 * ema
            rec["progress"] = round(float(ema), 4)
            rec["progress_raw"] = round(float(raw_p), 4)

        progress_active = is_progress_server_enabled(progress_url)
        sentinel_kwargs = dict(sentinel_cfg or {})
        sentinel_kwargs.setdefault("use_progress_signals", progress_active)
        sentinel = OrthogonalDualSentinel(**sentinel_kwargs)
        max_wake_idx = max(
            (i for i, r in enumerate(chunk_records) if int(r["step"]) <= int(max_wake_step)),
            default=len(chunk_records) - 1,
        )
        wake_idx = max_wake_idx
        wake_reasons = ["horizon_cap_wake"]
        peak_step = int(chunk_records[0]["step"])
        woke_cleanly = False
        for idx in range(max_wake_idx + 1):
            rec = chunk_records[idx]
            dec = sentinel.update(
                step=rec["step"],
                progress_score=rec["progress"],
                k_std=rec["k_std"],
                eef_pos=rec["eef_pos"],
                opening_m=rec["opening_m"],
                fingers_stopped=rec["fingers_stopped"],
                commanded_close=rec["commanded_close"],
                base_cmd_norm=rec["base_cmd_norm"],
                base_disp_m=rec["base_disp_m"],
            )
            rec["base_moving"] = bool(dec.base_moving)
            peak_step = dec.peak_anchor_step
            if dec.should_wake_teacher:
                future = chunk_records[idx + 1 : max_wake_idx + 1]
                future_gain = (
                    max(float(f["progress"]) for f in future) - float(rec["progress"])
                    if (future and progress_active)
                    else 0.0
                )
                if future_gain >= 0.065:
                    # Student subsequently recovered & achieved substantial new progress -> keep scanning to true bottleneck!
                    continue
                wake_idx = idx
                wake_reasons = list(dec.reasons)
                woke_cleanly = True
                break

        if not woke_cleanly and max_wake_idx >= 2 and progress_active:
            best_i = max(range(max_wake_idx + 1), key=lambda i: float(chunk_records[i]["progress"]))
            wake_idx = min(max_wake_idx, best_i + 2)
            peak_step = int(chunk_records[best_i]["step"])

    if use_callhead12:
        film_frames = select_5_key_frames_near_anchor(
            chunk_records,
            wake_idx,
            anchor_step=ch12_preferred_anchor_step,
        )
        prepended_t0 = False
    else:
        film_frames = select_5_key_frames(chunk_records, wake_idx)
        # Guarantee clean `t=0` fallback at F_0 when mobile-base filtering pushed all film frames late,
        # while still defaulting `default_f_idx` to the best settled post-navigation frame.
        prepended_t0 = False
        if film_frames and chunk_records and int(film_frames[0]["step"]) > 0 and int(chunk_records[0]["step"]) == 0:
            if len(film_frames) >= 5:
                film_frames = [chunk_records[0], *film_frames[1:]]
            else:
                film_frames = [chunk_records[0], *film_frames]
            prepended_t0 = True
    if use_callhead12 and len(film_frames) > 1:
        default_f_idx = choose_callhead12_default_frame_index(
            film_frames,
            wake_threshold=ch12_wake_threshold,
        )
    elif prepended_t0 and len(film_frames) > 1:
        non_zero_progs = [float(f["progress"]) for f in film_frames[1:]]
        if max(non_zero_progs, default=0.0) <= 0.0:
            default_f_idx = max(1, len(film_frames) - 2)
        else:
            default_f_idx = 1 + int(np.argmax(non_zero_progs))
    else:
        all_progs = [float(f["progress"]) for f in film_frames]
        if max(all_progs, default=0.0) <= 0.0 and len(film_frames) > 1:
            non_zero_idxs = [i for i, f in enumerate(film_frames) if int(f["step"]) > 0]
            pre_wake_nz = [i for i in non_zero_idxs if i < len(film_frames) - 1]
            default_f_idx = pre_wake_nz[-1] if pre_wake_nz else (non_zero_idxs[-1] if non_zero_idxs else 0)
        else:
            default_f_idx = int(np.argmax(all_progs))
    strip_payload = [
        {
            "step": int(f["step"]),
            "progress": float(f["progress"]),
            "opening_mm": float(f["opening_m"] * 1000.0),
            "k_std": float(f["k_std"]),
            "rgb_side": f["rgb_side"],
            "rgb_wrist": f["rgb_wrist"],
        }
        for f in film_frames
    ]
    filmstrip_rgb = render_5frame_filmstrip(
        strip_payload,
        task_lang=f"{task_lang} | Wake@{chunk_records[wake_idx]['step']} ({','.join(wake_reasons)})",
        tile_size=160,
    )
    out_path.mkdir(parents=True, exist_ok=True)
    Image.fromarray(filmstrip_rgb).save(out_path / "call_head_5frame_filmstrip.png")

    lightweight_history = [
        {
            "step": int(r["step"]),
            "progress": float(r.get("progress", 0.0)),
            **(
                {"callhead_risk": float(r["callhead_risk"])}
                if r.get("callhead_risk") is not None
                else {}
            ),
            "opening_m": float(r.get("opening_m", 0.0)),
            "k_std": float(r.get("k_std", 0.0)),
            "base_moving": bool(r.get("base_moving", False)),
            "full_snap": r["full_snap"],
            **(
                {
                    "ch12_state_snap": r["ch12_state_snap"],
                    "ch12_stage": r.get("ch12_stage"),
                }
                if r.get("ch12_state_snap") is not None
                else {}
            ),
        }
        for r in chunk_records[: wake_idx + 1]
        if "full_snap" in r
    ]

    stage_info = CallHeadStageInfo(
        wake_step=int(chunk_records[wake_idx]["step"]),
        wake_reasons=wake_reasons,
        sentinel_peak_step=int(peak_step),
        default_frame_index=default_f_idx,
        default_s0_step=int(film_frames[default_f_idx]["step"]),
        film_frames=film_frames,
        filmstrip_rgb=filmstrip_rgb,
        film_summary=[
            {
                "frame_index": idx,
                "step": int(f["step"]),
                "vlm_progress": float(f["progress"]),
                "opening_mm": round(float(f["opening_m"] * 1000.0), 1),
                "k_std": float(f["k_std"]),
                **(
                    {"callhead_risk": float(f["callhead_risk"])}
                    if f.get("callhead_risk") is not None
                    else {}
                ),
            }
            for idx, f in enumerate(film_frames)
        ],
        student_mode=eff_student_cfg.mode,
        t0_snapshot=chunk_records[0]["full_snap"] if chunk_records else None,
        history_records=lightweight_history,
        callhead12_runtime=ch12_rt,
        callhead12_operating_point=str(callhead12_operating_point),
    )
    return backend, stage_info
