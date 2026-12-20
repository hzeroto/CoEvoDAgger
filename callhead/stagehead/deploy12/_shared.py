"""Operating points, tracker construction and stage context."""
from __future__ import annotations

import json
import os
from pathlib import Path

from stagegt12.tasks12 import SHORT

FULL_TASK = {short: task for task, short in SHORT.items()}


def short_task(task):
    return SHORT.get(task, task)


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None, *, operating_point=None):
    """Resolve a named operating point and package-relative weights."""
    cfg = json.loads(Path(path or Path(__file__).parent / 'config/default.json').read_text())
    point_name = operating_point or cfg.get('default_operating_point')
    if point_name == 'default':
        point_name = cfg.get('default_operating_point')
    if point_name is not None:
        points = cfg['operating_points']
        if point_name not in points:
            raise ValueError(f'Unknown operating point {point_name!r}. Available: {", ".join(points)}')
        point = points[point_name]
        for key in ('model_run', 'head_unsupported_tasks', 'head_every_steps', 'tracker_held', 'n'):
            if key in point:
                cfg[key] = point[key]
        if 'theta' in point:
            theta = point['theta']
            cfg['theta'] = theta if isinstance(theta, dict) else dict.fromkeys(cfg['theta'], theta)
        if 'rules' in point:
            cfg['rules']['enabled'] = point['rules']
        for key in ('fastdrop', 'fastdrop_v2'):
            if key in point:
                cfg['rules'][key] = point[key]
        if 'rule_scopes' in point:
            cfg['rule_scopes'] = point['rule_scopes']
        if 'table_overrides' in point:
            cfg['tables'].update(point['table_overrides'])
        cfg['operating_point'] = point_name
    run = os.environ.get('CALLHEAD12_MODEL_RUN') or cfg['model_run']
    cfg['model_run'] = str(PACKAGE_ROOT / run)
    return cfg


def make_tracker(task, config):
    """Build the tracker for the selected operating point before init(env)."""
    from stagegt12.primitives12 import Tracker12

    short = short_task(task)
    task = FULL_TASK.get(short, task)
    held = config.get('tracker_held', {}).get(short, 'v5')
    return Tracker12(task, held_rule=held)


def deadline(t, H, B, R):
    return H if B is None else t + min(B, H - t - (R or 0))


class StageContext:
    """Incremental equivalent of replay12.common.context, including unresolved gaps."""

    def __init__(self, route=()):
        self.route = {int(r['stage_index']): dict(r) for r in route}
        self.previous = None
        self.row = None
        self.entered = 0

    def update(self, t, out):
        pair = (int(out['stage']), int(out['op_index']))
        if self.previous is not None and pair != self.previous:
            self.entered = t
        self.previous = pair
        si = int(out['stage_index'])
        if si in self.route:
            self.row = self.route[si]
        elif si >= 0 and 'stage_key' in out:
            self.row = {k: out[k] for k in ('op_index', 'op_key', 'primitive', 'stage_key', 'stage_index')}
        elif si >= 0:
            raise ValueError('Supply tracker.route in tables, or stage_key in tracker_out')
        return self.row, self.entered
