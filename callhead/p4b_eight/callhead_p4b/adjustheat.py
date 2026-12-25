"""Causal confirmations for vegetable placement and knob progress in AdjustHeat."""

from math import isfinite

RELEASE_EVENTS = {"R-drop", "R-release-far", "wrong-placement"}


class AdjustHeatGuard:
    def __init__(self, config):
        self.config = config
        self.pending = {}
        self.knob_op = None
        self.best_gap = None
        self.progress_at = None
        self.touched = False

    def update(self, t, measure, row, events):
        alarms = []
        for event in events:
            if event["rule"] in RELEASE_EVENTS:
                self.pending.setdefault(event["op_index"], []).append([t, 0, 0])
        for op in list(self.pending):
            p = f"{op}__"
            if measure[p + "held"] != 0 or measure[p + "placed"] != 0:
                del self.pending[op]
                continue
            free = measure[p + "grip_touch"] == 0
            far = free and measure[p + "target_dist"] >= self.config["pan_distance"]
            pending = [w for w in self.pending[op] if t - w[0] < 128]
            for w in pending:
                w[1] = w[1] + 1 if free else 0
                w[2] = w[2] + 1 if far else 0
            if any(
                w[1] >= self.config["free_steps"] or w[2] >= self.config["far_steps"]
                for w in pending
            ):
                alarms.append(
                    dict(t=t, op_index=op, rule="vegetable-release-unresolved")
                )
                pending = []
            if pending:
                self.pending[op] = pending
            else:
                del self.pending[op]
        if self.config.get("knob_stall_steps") is not None:
            knob = self.knob(t, measure, row)
            if knob:
                alarms.append(knob)
        return alarms

    def knob(self, t, measure, row):
        op = row["op_index"] if row and row["op_key"] == "stove:knob" else None
        if op is None or op != self.knob_op:
            self.knob_op, self.best_gap, self.touched = op, None, False
        if op is None:
            return
        p = f"{op}__"
        gap = measure[p + "gap"]
        if not isfinite(gap) or measure[p + "done"] != 0 or gap <= 0.05:
            self.best_gap, self.touched = None, False
            return
        self.touched |= bool(measure[p + "touch"] == 1)
        if self.best_gap is None or self.best_gap - gap >= 0.02:
            self.best_gap, self.progress_at = gap, t
        if t - self.progress_at >= self.config["knob_stall_steps"] and (
            self.touched or not self.config["require_touch"]
        ):
            return dict(t=t, op_index=op, rule="knob-no-progress")
