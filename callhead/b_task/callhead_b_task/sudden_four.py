"""Causal alarms for the four v1.6 tasks; call once per native step after Tracker12.step."""

from collections import deque
from math import dist, isfinite

from .fastdrop_config import FastDropConfig
from .fastdrop_live import FastDropRules


class SuddenErrorRules:
    """Create once per episode from tracker.route; update(t, measurement, tracker_output)."""

    def __init__(self, route):
        self.fast = FastDropRules(FastDropConfig(), route)
        self.by_stage = {r["stage_index"]: r for r in route}
        self.objects = self.fast.objects
        self.reset()

    def reset(self):
        self.fast.reset()
        self.state = {
            i: dict(
                origin=None,
                held=0,
                carried=False,
                settled=0,
                heights=deque(maxlen=9),
                free=0,
                falling=False,
            )
            for i in self.objects
        }

    def update(self, t, measure, out):
        row = self.by_stage.get(int(out["stage_index"]))
        alarms = self.fast.update(t, row, measure)
        for op, s in self.state.items():
            p = f"{op}__"
            held, placed, rest, touch, on_src = (
                measure[p + k] for k in ("held", "placed", "resting", "grip_touch", "on_src")
            )
            xyz = tuple(measure[p + "obj_" + k] for k in "xyz")
            if held == 1 and all(map(isfinite, xyz)):
                if s["held"] == 0:
                    s["origin"] = xyz
                    s["carried"] = False
                s["held"] += 1
                if s["held"] >= 5 and dist(xyz, s["origin"]) >= 0.02:
                    s["carried"] = True
            else:
                s["held"] = 0
            s["free"] = s["free"] + 1 if held == 0 and touch == 0 else 0
            if placed == 1 and s["free"] and rest == 1:
                s["carried"] = False
            # Retain the carry latch across PLACE -> GRASP regression. This also
            # detects returning the object to the start instead of the destination.
            wrong = s["carried"] and s["free"] and rest == 1 and placed == 0
            s["settled"] = s["settled"] + 1 if wrong else 0
            if s["settled"] == 10:
                alarms.append(dict(t=t, rule="wrong-placement", op_index=op, settled_steps=10))
                s["carried"] = False
            # Also monitor a currently unattended object that is knocked down.
            z = xyz[2]
            if isfinite(z):
                s["heights"].append(z)
            else:
                s["heights"].clear()
            falling = (
                s["free"] >= 2
                and placed == 0
                and on_src == 0
                and measure[p + "target_dist"] > 0.04
                and len(s["heights"]) >= 2
                and z < s["heights"][-2]
                and max(s["heights"]) - z >= 0.10
            )
            if falling and not s["falling"]:
                alarms.append(
                    dict(t=t, rule="knocked-down", op_index=op, descent_m=max(s["heights"]) - z)
                )
            s["falling"] = falling
        for ev in out["events"]:
            if ev["kind"] in ("completed_object_lost", "completed_door_lost"):
                alarms.append(dict(t=t, rule=ev["kind"], operation=ev["operation"]))
        return alarms
