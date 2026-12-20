"""Continuation rules shared by Restock v1.5 collection, selection and A9.

Completion bits are already debounced by the tracker. Opening is an OR
dependency; closing GRASP also accepts its own no-op completion. No trace
bits, thresholds, or closing SWING rules are changed here.
"""

RESTOCK_TRACE_VERSION = "stagegt12-trace-v1.5-restock"


def restock_v15(task, trace_version):
    return task == "RestockBowls" and trace_version == RESTOCK_TRACE_VERSION


def opening_group_completed(completed, opening):
    """One independently confirmed opening leaf certifies cabinet access."""
    return any(completed[op] for op in opening)


class RestockStageRule:
    """One-point state machine; callers gate on task AND trace version.

    Native success and deadline are handled by the caller, in that order
    around update(). Own-instance regression wins over OR completion.
    """

    def __init__(self, route, stage_index, confirm):
        entry = next(e for e in route if e["stage_index"] == stage_index)
        self.op = int(entry["op_index"])
        seq = sorted((e for e in route if e["op_index"] == self.op),
                     key=lambda e: e["stage_index"])
        self.p = next(i for i, e in enumerate(seq) if e["stage_index"] == stage_index)
        self.last = self.p == len(seq) - 1
        self.only_success = self.last and self.op == max(e["op_index"] for e in route)
        self.opening = tuple(sorted({e["op_index"] for e in route if e["group"] == 0}))
        self.group = entry["group"]
        self.close_grasp = self.group == 2 and entry["primitive"] == "GRASP"
        self.by_key = {e["op_key"]: e["op_index"] for e in route}
        self.confirm, self.run = confirm, 0

    def update(self, out):
        for event in out.get("events") or ():
            kind = next((event[k] for k in ("kind", "type", "event", "name") if k in event), None)
            if kind != "completed_object_lost":
                continue
            op = event.get("op_index", event.get("op"))
            if op is None and "operation" in event:
                op = self.by_key.get(event["operation"])
            try:
                op = int(op)
            except (TypeError, ValueError):
                op = None
            if op in (None, self.op):
                return "regress"
        s = int(out["op_stage"][self.op])
        if self.group == 0 or self.close_grasp:
            if 0 <= s < self.p:
                return "regress"
            completed = out["op_completed"]
            if (self.group == 0 and opening_group_completed(completed, self.opening)
                    or self.close_grasp and completed[self.op]):
                return "stage_done"
        # Existing same-instance primitive rule, including neutral switches
        # and UNRESOLVED. In particular 2:SWING retains this exact behavior.
        if int(out["op_index"]) != self.op or s < 0:
            return None
        if s < self.p:
            return "regress"
        if self.only_success:
            return None
        if self.last:
            return "stage_done" if out["op_completed"][self.op] else None
        self.run = self.run + 1 if s > self.p else 0
        return "stage_done" if self.run >= self.confirm else None


def trace_outputs(rec, z):
    """Adapt saved tracker rows once; no simulator or source archive access."""
    events = {}
    for event in rec.get("events") or ():
        t = next((event[k] for k in ("t", "step", "step_index", "i") if k in event), -1)
        events.setdefault(t, []).append(event)
    return [{"op_index": z["operation"][t], "op_stage": z["op_stage"][t],
                 "op_completed": z["op_completed"][t], "events": events.get(t, ())}
            for t in range(len(z["operation"]))]


def continuation_event(stage_event, success, step, deadline, terminal=False):
    """Collector precedence: native success, stage event, deadline, truncation."""
    if success:
        return "env_success"
    if stage_event is not None:
        return stage_event
    if step >= deadline:
        return "deadline"
    if terminal:
        return "truncated"
    return None
