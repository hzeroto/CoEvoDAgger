"""Per-control-step rules plus decision-point head persistence."""
from __future__ import annotations

import math

from ._shared import deadline, short_task


class CallPolicy:
    """Call on_step before on_decision at the same t. One policy per episode.

    Calls are notifications, not latched: the caller owns intervention/termination.
    reset() is required for a new episode (and resets the contained rules).
    """

    def __init__(self, task, head, rules, config):
        self.task, self.rules = short_task(task), rules
        model_tasks = (getattr(head, 'config', None) or {}).get('tasks')
        unsupported = (self.task in config.get('head_unsupported_tasks', ())
                       or model_tasks is not None and self.task not in model_tasks)
        self.head = None if unsupported else head
        if self.task != rules.task:
            raise ValueError('Policy task differs from rules task')
        self.config = config
        self.n = config.get('n', 2)
        self.head_every_steps = config.get('head_every_steps')
        self.theta = dict(config['theta'])
        # Per-rule task/stage scopes: a rule event is acted on
        # only if its primitive is in scopes[rule]['primitives'] (if given) and the task is not in ['exclude_tasks'].
        self.scopes = config.get('rule_scopes', {})
        if not isinstance(self.n, int) or self.n < 1:
            raise ValueError('n must be a positive integer')
        if self.head_every_steps is not None and (
            type(self.head_every_steps) is not int or self.head_every_steps < 1
        ):
            raise ValueError('head_every_steps must be a positive integer')
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.theta.values()):
            raise ValueError('theta must contain finite probabilities')
        self.reset()

    def _in_scope(self, e):
        sc = self.scopes.get(e['rule'])
        if not sc:
            return True
        prim = str(e.get('stage_key', ':')).split(':')[-1]
        if sc.get('primitives') and prim not in sc['primitives']:
            return False
        return self.task not in set(sc.get('exclude_tasks', ()))

    def reset(self):
        self.rules.reset()
        self.above_run = 0
        self.visit = None
        self.deadline_step = None
        self.stage_entered_at = None
        self.last_decision = -1
        self.last_step = -1
        self.step_result = None
        self.active = None

    def on_step(self, t, tracker_out, measure, H=None):
        H = self.rules.H if H is None else int(H)
        if H != self.rules.H:
            raise ValueError('H changed within episode')
        events = [e for e in self.rules.update(t, tracker_out, measure) if self._in_scope(e)]
        row = self.rules.context.row
        entry = self.rules.context.entered
        visit = None if row is None else (row['op_index'], row['stage_key'], entry)
        if visit != self.visit:
            self.above_run = 0
            self.visit = visit
            if row is not None:
                key = row['stage_key']
                self.stage_entered_at = entry
                self.deadline_step = deadline(entry, H, self.rules.tables['budget_B'][key],
                                              self.rules.tables['reserve_R'].get(key))
        terminal = t >= H or tracker_out.get('done', False) or measure.get('env_success', False)
        self.active = row if row is not None and tracker_out['stage'] >= 0 and not terminal else None
        if self.active is None:
            self.above_run = 0
        self.last_step = int(t)
        self.step_result = {'call': bool(events) and not terminal,
                            'reason': events[0]['rule'] if events and not terminal else None,
                            'events': events, 't': int(t)}
        return dict(self.step_result)

    def on_decision(self, obs, tracker_out, measure, t, H=None):
        if t != self.last_step:
            raise ValueError('Call on_step at this t before on_decision')
        if t <= self.last_decision:
            raise ValueError('Only one on_decision per control step')
        if H is not None and int(H) != self.rules.H:
            raise ValueError('H changed within episode')
        self.last_decision = int(t)
        if self.step_result['call']:
            return dict(self.step_result)  # rules have immediate priority
        if self.head is None or self.active is None:
            self.above_run = 0
            return {**self.step_result, 'above_run': 0}
        if self.head_every_steps is not None and t % self.head_every_steps != 0:
            return {**self.step_result, 'above_run': self.above_run}
        row = self.active
        out = {**tracker_out, **row, 'task_short': self.task,
               'B': self.rules.tables['budget_B'][row['stage_key']]}
        score = self.head.score(obs, out, measure, t, self.rules.H,
                                self.stage_entered_at, self.deadline_step)
        risk = score['risk']
        if not math.isfinite(risk) or not 0 <= risk <= 1:
            self.above_run = 0
            raise ValueError('Head returned invalid risk')
        threshold = self.theta[row['primitive']]
        self.above_run = self.above_run + 1 if risk >= threshold else 0
        call = self.above_run >= self.n
        return {**score, 'call': call, 'reason': 'head' if call else None,
                't': int(t), 'above_run': self.above_run, 'threshold': threshold,
                'deadline_step': self.deadline_step, 'events': []}
