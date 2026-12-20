"""Causal, bounded-memory equivalent of replay12.rules.detect."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from ._shared import StageContext, deadline, short_task
from .fastdrop_config import NEW_RULES, FastDropConfig
from .fastdrop_live import FastDropRules
from .fastdrop_v2_config import V2_RULE, task_configs


@dataclass
class RuleConfig:
    held_steps: int = 5
    drop_steps: int = 3
    release_steps: int = 10
    approach_steps: int = 64
    approach_distance: float = .06
    approach_decrease: float = .02
    stall_steps: int = 96
    stall_epsilon: float = 0.
    press_distance: float = .04
    press_steps: int = 32


RULES = ('R-drop', 'R-regress', 'R-overrun', 'R-placemiss', 'R-noapproach', 'R-stall', 'R-pressmiss')
DEFAULT_ENABLED = tuple(r for r in RULES if r != 'R-noapproach')
DISTANCES = ('eef_obj', 'eef_handle', 'eef_knob', 'handle_dist', 'button_dist')


class LiveRules:
    """One instance per episode; call update exactly once for each t starting at 0.

    tables = {H, route: tracker.route, budget_B, reserve_R, A7_duration_success}.
    cfg accepts RuleConfig or {enabled: [...], params: {...}}.
    Event why is the original detector's detail dict, including the affected op.
    """

    def __init__(self, task, cfg, tables):
        self.task = short_task(task)
        cfg = cfg if cfg is not None else {}
        self.fastdrop_config = FastDropConfig()
        self.fastdrop_v2_configs = {}
        if isinstance(cfg, RuleConfig):
            self.cfg, self.enabled = cfg, frozenset(DEFAULT_ENABLED)
        else:
            cfg = dict(cfg)
            self.enabled = frozenset(cfg.pop('enabled', DEFAULT_ENABLED))
            self.fastdrop_config = FastDropConfig(**cfg.pop('fastdrop', {}))
            self.fastdrop_v2_configs = task_configs(cfg.pop('fastdrop_v2', {}))
            self.cfg = RuleConfig(**(cfg.pop('params') if 'params' in cfg else cfg))
        if self.enabled - set(RULES + NEW_RULES + (V2_RULE,)):
            raise ValueError(f'Unknown rules: {self.enabled - set(RULES + NEW_RULES + (V2_RULE,))}')
        for k in ('held_steps', 'drop_steps', 'release_steps', 'approach_steps', 'stall_steps', 'press_steps'):
            v = getattr(self.cfg, k)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f'{k} must be a positive integer')
        self.tables = dict(tables)
        self.H = int(tables['H'])
        self.reset()

    def reset(self):
        self.context = StageContext(self.tables.get('route', ()))
        self.last_t = -1
        self.states = None
        self.history = deque(maxlen=self.cfg.approach_steps + 1)
        self.last_firing = set()
        self.previous_visit = None
        self.fastdrop = (FastDropRules(self.fastdrop_config, self.tables.get('route', ()), self.enabled)
                         if self.enabled.intersection(NEW_RULES) else None)
        self.fastdrop_v2 = (FastDropV2Rules(self.fastdrop_v2_configs[self.task], self.tables.get('route', ()))
                            if V2_RULE in self.enabled and self.task in self.fastdrop_v2_configs else None)

    def update(self, t, tracker_out, measure):
        t = int(t)
        if t != self.last_t + 1:
            raise ValueError('LiveRules requires contiguous steps from 0; reset for a new episode')
        self.last_t = t
        out, cfg = tracker_out, self.cfg
        stages = out['op_stage']
        if self.states is None:
            self.states = [{'held': 0, 'released': 0, 'armed': False, 'onset': -1, 'previous': -1,
                                'press': 0, 'maximum': -math.inf, 'refreshed': 0} for _ in stages]
        if len(stages) != len(self.states):
            raise ValueError('Operation count changed; initialize after tracker.init(env)')
        self.history.append({k: float(v) for k, v in measure.items()
                             if '__' in k and k.split('__', 1)[1] in DISTANCES})
        row, entered = self.context.update(t, out)
        extra_events = self.fastdrop.update(t, row, measure) if self.fastdrop is not None else []
        if self.fastdrop_v2 is not None:
            extra_events += self.fastdrop_v2.update(t, row, measure)
        if row is None:
            return []
        op, prim, key = int(row['op_index']), row['primitive'], row['stage_key']
        visit, age = (op, key, entered), t - entered
        firing = {}

        def value(i, name):
            return float(measure.get(f'{i}__{name}', math.nan))

        def truth(i, name):
            return value(i, name) == 1.

        for i, st in enumerate(self.states):
            hv = value(i, 'held')
            if hv == 1:
                st['held'] += 1
                st['released'] = 0
                if st['held'] >= cfg.held_steps:
                    st['armed'] = True
            elif hv == 0:
                st['held'] = 0
                st['released'] += 1
                if st['armed'] and st['released'] == 1:
                    st['onset'] = t
                if truth(i, 'placed') or truth(i, 'on_src'):
                    st['armed'] = False
                if (st['armed'] and st['released'] >= cfg.drop_steps
                        and value(i, 'placed') == 0 and value(i, 'on_src') == 0):
                    firing['R-drop'] = {'op_index': i, 'onset': st['onset']}
                    st['armed'] = False
            else:
                st['held'] = st['released'] = 0
                st['armed'] = False
            s = int(stages[i])
            if s >= 0:
                if i == op and st['previous'] >= 0 and s < st['previous']:
                    firing['R-regress'] = {'op_index': i, 'from': st['previous'], 'to': s}
                st['previous'] = s
        lost = [ev for ev in out.get('events', ())
                if ev.get('kind') == 'completed_object_lost' and int(ev['t']) == t]
        if lost:
            firing['R-regress'] = {'why': 'completed_object_lost', 'events': lost}
        B = self.tables['budget_B'][key]
        R = self.tables['reserve_R'].get(key) or 0
        stop = deadline(entered, self.H, B, R)
        p95 = (self.tables['A7_duration_success'].get(key) or {}).get('p95')
        if (p95 is not None and age > p95) or t >= stop:
            firing['R-overrun'] = {'age': age, 'p95': p95, 'deadline': stop}
        st = self.states[op]
        if prim == 'PLACE' and st['released'] >= cfg.release_steps and truth(op, 'resting') and value(op, 'placed') == 0:
            firing['R-placemiss'] = {'released_steps': st['released']}
        if prim in ('GRASP', 'PRESS') and age >= cfg.approach_steps:
            for name in DISTANCES:
                col = f'{op}__{name}'
                if col not in measure:
                    continue
                distance, before = value(op, name), self.history[0].get(col, math.nan)
                if (math.isfinite(distance) and math.isfinite(before)
                        and distance > cfg.approach_distance and before - distance < cfg.approach_decrease):
                    firing['R-noapproach'] = {'distance': distance, 'decrease': before - distance}
                break
        if visit != self.previous_visit:
            st['maximum'], st['refreshed'], st['press'] = -math.inf, t, 0
        if prim in ('SWING', 'PULL', 'ROTATE'):
            progress = (-value(op, 'gap') if prim == 'ROTATE' else
                        value(op, 'q') * (-1 if row['op_key'].endswith(':close') else 1))
            if math.isfinite(progress):
                if progress > st['maximum'] + cfg.stall_epsilon:
                    st['maximum'], st['refreshed'] = progress, t
                if t - st['refreshed'] >= cfg.stall_steps and not out['op_completed'][op] and not truth(op, 'done'):
                    firing['R-stall'] = {'since_refresh': t - st['refreshed'], 'progress': progress}
        if prim == 'PRESS':
            st['press'] = st['press'] + 1 if value(op, 'button_dist') < cfg.press_distance else 0
            if st['press'] >= cfg.press_steps and value(op, 'turned_on') == 0:
                firing['R-pressmiss'] = {'near_steps': st['press']}
        events = [{'t': t, 'rule': rule, 'op_index': op, 'stage_key': key, 'why': why}
                  for rule, why in firing.items() if rule in self.enabled and
                  (rule not in self.last_firing or visit != self.previous_visit or rule in ('R-drop', 'R-regress'))]
        self.last_firing, self.previous_visit = set(firing), visit
        return events + extra_events


class FastDropV2Rules(FastDropRules):
    """One notification per release in its first four unheld frames.

    Reuses only v1's input/warning helpers, never v1 counters or event logic.
    History is O(objects), updated while inactive; emission needs active object.
    Regrasp re-arms, missing held/xyz clears history, reset clears warnings too.
    """

    def __init__(self, cfg, route):
        self.cfg = cfg
        self.objects = sorted({int(r['op_index']) for r in route if r['primitive'] in ('LIFT', 'PLACE')})
        self.reset()

    def update(self, t, row, measure):
        if t != self.last_t + 1:
            raise ValueError('FastDropV2Rules requires contiguous steps from 0')
        self.last_t = t
        cfg = self.cfg
        events = []
        for op, st in self.states.items():
            p = f'{op}__'
            held = self._held(measure, op, V2_RULE)
            xyz = tuple(self._value(measure, p + 'obj_' + axis, V2_RULE, op) for axis in 'xyz')
            if held not in (0., 1.) or not all(map(math.isfinite, xyz)):
                self._clear_release(st)
                continue
            if held == 1:
                if st['held_run'] == 0:
                    self._clear_release(st)
                    st['origin'] = xyz
                st['held_run'] += 1
                st['moved'] = max(st['moved'], math.sqrt(sum((a-b)**2 for a, b in zip(xyz, st['origin']))))
                continue
            if st['held_run']:
                st['before_len'], st['before_move'] = st['held_run'], st['moved']
                st['held_run'], st['released'], st['onset'] = 0, 1, t
            elif st['released']:
                st['released'] += 1
            if (st['emitted'] or row is None or int(row['op_index']) != op or
                    not cfg.release_steps <= st['released'] <= 4 or
                    st['before_len'] < cfg.held_steps or st['before_move'] < cfg.move_distance):
                continue
            placed = self._value(measure, p + 'placed', V2_RULE, op)
            distance = self._value(measure, p + 'target_dist', V2_RULE, op)
            if placed != 0 or not math.isfinite(distance) or distance <= cfg.distance:
                continue
            guard_value = None
            if cfg.guard != 'any':
                field = 'on_src' if cfg.guard == 'offsource' else cfg.guard
                guard_value = self._value(measure, p + field, V2_RULE, op)
                if not math.isfinite(guard_value):
                    continue
                if cfg.guard in ('resting', 'offsource'):
                    passed = guard_value == cfg.threshold
                elif cfg.guard == 'co_move':
                    passed = guard_value < cfg.threshold
                else:
                    passed = guard_value > cfg.threshold
                if not passed:
                    continue
            st['emitted'] = True
            why = {'op_index': op, 'held_version': cfg.held_version, 'onset': st['onset'],
                       'released_steps': st['released'], 'held_steps': st['before_len'],
                       'moved': st['before_move'], 'target_dist': distance,
                       'guard': cfg.guard, 'guard_value': guard_value}
            events.append({'t': t, 'rule': V2_RULE, 'op_index': op, 'stage_key': row['stage_key'], 'why': why})
        return events
