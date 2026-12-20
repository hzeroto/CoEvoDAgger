#!/usr/bin/env python3
"""Cross-Task Skill Hub CLI: initialize, batch-merge, inspect, and roll back shared Agent Skills."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autorescue.outer.skill_hub import SkillHub  # noqa: E402


def _cmd_init(args: argparse.Namespace) -> int:
    hub = SkillHub(args.hub_dir)
    res = hub.init_from_store(args.source_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    hub = SkillHub(args.hub_dir)
    res = hub.consolidate_task_stores(args.task_dirs)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    hub = SkillHub(args.hub_dir)
    ver = hub.read_version()
    skills = hub.read_skills()
    brief = [
        {
            "name": s.get("name"),
            "kind": s.get("skill_kind"),
            "hand_state": (s.get("preconditions") or {}).get("hand_state"),
            "trigger_symptoms": s.get("trigger_symptoms"),
            "use_when": s.get("use_when"),
            "avoid_when": s.get("avoid_when"),
            "tasks_seen": sorted((s.get("stats") or {}).get("by_task", {}).keys()),
        }
        for s in skills
    ]
    print(json.dumps({"version": ver, "skills": brief}, indent=2, ensure_ascii=False))
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    hub = SkillHub(args.hub_dir)
    res = hub.rollback(args.to_version)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a SkillHub from an existing inner_loop seed store")
    p_init.add_argument("--hub-dir", type=Path, required=True)
    p_init.add_argument("--source-dir", type=Path, required=True)
    p_init.set_defaults(func=_cmd_init)

    p_merge = sub.add_parser("merge", help="Batch-consolidate promoted skills & refinements from task run dirs")
    p_merge.add_argument("--hub-dir", type=Path, required=True)
    p_merge.add_argument("--task-dirs", type=Path, nargs="+", required=True)
    p_merge.set_defaults(func=_cmd_merge)

    p_ins = sub.add_parser("inspect", help="Inspect current SkillHub version and skills")
    p_ins.add_argument("--hub-dir", type=Path, required=True)
    p_ins.set_defaults(func=_cmd_inspect)

    p_rb = sub.add_parser("rollback", help="Roll back SkillHub to a previous snapshot version")
    p_rb.add_argument("--hub-dir", type=Path, required=True)
    p_rb.add_argument("--to-version", type=int, required=True)
    p_rb.set_defaults(func=_cmd_rollback)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
