"""One combined decision per control step, with rule priority on ties."""

import json
from pathlib import Path

from .sudden_four import SuddenErrorRules
from .tracker.tasks12 import SHORT

TABLES = json.loads(Path(__file__).with_name("tasks.json").read_text())
THRESHOLD = 0.95
EXEC_CHUNK = 16


class EpisodePolicy:
    """Construct after tracker.init(env), once per episode. A CallHead can be shared."""

    def __init__(self, task, route, head):
        self.task = SHORT.get(task, task)
        self.tables = TABLES[self.task]
        self.head = head
        self.route = {int(row["stage_index"]): row for row in route}
        self.rules = SuddenErrorRules(route)
        self.drops = {op: {"held": 0, "free": 0, "armed": False} for op in self.rules.objects}
        self.last_t = -1
        self.previous = None
        self.row = None
        self.entered = 0
        self.first_call = None
        self.ended = False

    def _drop_events(self, t, measurement):
        events = []
        if self.row is None:
            return events
        for op, state in self.drops.items():
            prefix = f"{op}__"
            held = measurement[prefix + "held"]
            if held == 1:
                state["held"] += 1
                state["free"] = 0
                if state["held"] >= 5:
                    state["armed"] = True
            elif held == 0:
                state["held"] = 0
                state["free"] += 1
                placed = measurement[prefix + "placed"]
                on_source = measurement[prefix + "on_src"]
                if placed == 1 or on_source == 1:
                    state["armed"] = False
                elif state["armed"] and state["free"] >= 3 and placed == 0 and on_source == 0:
                    events.append(
                        {"t": t, "rule": "R-drop", "op_index": op, "onset": t - state["free"] + 1}
                    )
                    state["armed"] = False
            else:
                state.update(held=0, free=0, armed=False)
        return events

    def update(self, t, measurement, tracker_out, obs=None, *, terminal=False):
        """Return call, first_call, rule events and risk (when scored). t=0 is reset state."""
        if t != self.last_t + 1 or self.ended:
            raise ValueError(
                "Use one policy per episode and feed consecutive control steps starting at 0"
            )
        horizon = self.tables["H"]
        row = self.route.get(int(tracker_out["stage_index"]), self.row)
        self.ended = bool(
            terminal or tracker_out.get("done") or measurement["env_success"] or t >= horizon
        )
        active = row is not None and tracker_out["stage"] >= 0
        decision = not self.ended and active and t % EXEC_CHUNK == 0
        if decision and obs is None:
            raise ValueError(
                "A nonterminal active policy call requires the current policy observation"
            )
        self.last_t = t
        pair = (tracker_out["stage"], tracker_out["op_index"])
        if self.previous is not None and pair != self.previous:
            self.entered = t
        self.previous, self.row = pair, row
        events = []
        risk = None
        if not self.ended:
            events = self.rules.update(t, measurement, tracker_out) + self._drop_events(
                t, measurement
            )
            if decision and not events:
                key = row["stage_key"]
                budget = self.tables["budget_B"][key]
                deadline = (
                    horizon
                    if budget is None
                    else min(t + budget, horizon - (self.tables["reserve_R"].get(key) or 0))
                )
                context = {**tracker_out, **row, "task_short": self.task, "B": budget}
                risk = self.head.score(
                    obs, context, measurement, t, horizon, self.entered, deadline
                )["risk"]
        called = bool(events) or (risk is not None and risk >= THRESHOLD)
        if called and self.first_call is None:
            self.first_call = t
        return {"call": called, "first_call": self.first_call, "events": events, "risk": risk}
