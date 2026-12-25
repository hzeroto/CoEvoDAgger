"""Bounded-memory optional fastdrop detectors, independent of array reference.

Only measure fields at t or earlier are used. These detectors do not modify
legacy held/released counters, stage context, or any of the seven old rules.
"""

from __future__ import annotations

import logging
import math

from .fastdrop_config import NEW_RULES, FastDropConfig

LOG = logging.getLogger(__name__)


class FastDropRules:
    def __init__(self, cfg, route, enabled=NEW_RULES):
        self.cfg = cfg if isinstance(cfg, FastDropConfig) else FastDropConfig(**cfg)
        self.enabled = frozenset(enabled) & frozenset(NEW_RULES)
        # Object routes contain LIFT/PLACE; mechanism routes never do.
        self.objects = sorted(
            {int(r["op_index"]) for r in route if r["primitive"] in ("LIFT", "PLACE")}
        )
        self.reset()

    def reset(self):
        self.states = {
            i: dict(
                held_run=0,
                origin=None,
                moved=0.0,
                before_len=0,
                before_move=0.0,
                released=0,
                onset=-1,
                emitted=False,
                prev_dz=math.nan,
                prev_time=math.nan,
                falling=0,
                fall_firing=False,
            )
            for i in self.objects
        }
        self.warnings = []
        self._warned = set()
        self.last_t = -1

    def _value(self, measure, key, rule, op):
        try:
            v = float(measure.get(key, math.nan))
        except (TypeError, ValueError):
            v = math.nan
        if not math.isfinite(v):
            ident = (rule, op, key)
            if ident not in self._warned:
                self._warned.add(ident)
                record = dict(
                    rule=rule,
                    op_index=op,
                    field=key,
                    t=self.last_t,
                    warning="missing/nonfinite measurement; affected rule suppressed",
                )
                self.warnings.append(record)
                LOG.warning(
                    "%s op=%s field=%s at t=%s: missing/nonfinite measurement; affected rule suppressed",
                    rule,
                    op,
                    key,
                    self.last_t,
                )
        return v

    def _held(self, measure, op, rule):
        p = f"{op}__"
        version = self.cfg.held_version
        explicit = p + "held_" + version
        if explicit in measure:
            hv = self._value(measure, explicit, rule, op)
        else:
            # Released deployment uses Tracker12(..., held_rule='v5'). A caller
            # using v6 must declare it: v5 cannot be reconstructed from v6 held.
            if version == "v5" and measure.get("held_rule", "v5") != "v5":
                return self._value(measure, explicit, rule, op)
            hv = self._value(measure, p + "held", rule, op)
            if version == "v6":
                opening = self._value(measure, p + "finger_q", rule, op)
                if hv not in (0.0, 1.0) or not math.isfinite(opening):
                    return math.nan
                hv = float(hv == 1 and opening >= 0.0015)
        return hv if hv in (0.0, 1.0) else math.nan

    @staticmethod
    def _clear_release(st):
        st.update(
            held_run=0,
            origin=None,
            moved=0.0,
            before_len=0,
            before_move=0.0,
            released=0,
            onset=-1,
            emitted=False,
        )

    def update(self, t, row, measure):
        if t != self.last_t + 1:
            raise ValueError("FastDropRules requires contiguous steps from 0")
        self.last_t = t
        cfg = self.cfg
        events = []
        for op, st in self.states.items():
            p = f"{op}__"
            active = row is not None and int(row["op_index"]) == op
            for rule in NEW_RULES:
                if rule not in self.enabled:
                    continue
                hv = self._held(measure, op, rule)
                distance = self._value(measure, p + "target_dist", rule, op)
                placed = self._value(measure, p + "placed", rule, op)
                far = math.isfinite(distance) and placed == 0
                detail = None
                if rule == "R-release-far":
                    xyz = tuple(self._value(measure, p + "obj_" + axis, rule, op) for axis in "xyz")
                    if hv not in (0.0, 1.0) or not all(map(math.isfinite, xyz)):
                        self._clear_release(st)
                    elif hv == 1:
                        if st["held_run"] == 0:
                            self._clear_release(st)
                            st["origin"] = xyz
                        st["held_run"] += 1
                        delta = [a - b for a, b in zip(xyz, st["origin"], strict=False)]
                        st["moved"] = max(st["moved"], math.sqrt(sum(d * d for d in delta)))
                    else:
                        if st["held_run"]:
                            st["before_len"] = st["held_run"]
                            st["before_move"] = st["moved"]
                            st["held_run"] = 0
                            st["released"] = 1
                            st["onset"] = t
                        elif st["released"]:
                            st["released"] += 1
                        if (
                            active
                            and not st["emitted"]
                            and far
                            and distance > cfg.release_distance
                            and st["before_len"] >= cfg.held_steps
                            and st["before_move"] >= cfg.move_distance
                            and st["released"] >= cfg.release_steps
                        ):
                            st["emitted"] = True
                            detail = dict(
                                onset=st["onset"],
                                released_steps=st["released"],
                                held_steps=st["before_len"],
                                moved=st["before_move"],
                            )
                else:
                    dz = self._value(measure, p + "dz", rule, op)
                    sim = self._value(measure, "sim_time", rule, op)
                    dt = sim - st["prev_time"]
                    vz = (dz - st["prev_dz"]) / dt if math.isfinite(dt) and dt > 0 else math.nan
                    st["prev_dz"], st["prev_time"] = dz, sim
                    falling = hv == 0 and math.isfinite(vz) and vz < -cfg.fall_speed
                    st["falling"] = min(st["falling"] + 1, 2) if falling else 0
                    firing = active and far and distance > cfg.fall_distance and st["falling"] >= 2
                    if firing and not st["fall_firing"]:
                        detail = dict(vz=vz, falling_steps=2)
                    st["fall_firing"] = firing
                if detail is not None:
                    why = dict(
                        op_index=op, held_version=cfg.held_version, target_dist=distance, **detail
                    )
                    events.append(
                        dict(t=t, rule=rule, op_index=op, stage_key=row["stage_key"], why=why)
                    )
        return sorted(events, key=lambda e: (NEW_RULES.index(e["rule"]), e["op_index"]))
