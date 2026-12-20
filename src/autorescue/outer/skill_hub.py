"""Cross-Task Skill Hub (`SkillHub`): Skill Validation, Async PR Merger, & Versioned Sync.

Implements a single-writer cross-task skill library shared safely across concurrent tasks
and machines (e.g. multi-node PFS/GPFS) using atomic directory locking:
  1. Sub-tasks never write directly to the shared main library; they submit verified
     proposals (`new_or_update_skill` after `task_probation -> cross_task` promotion,
     or `trigger_refinement` after cooldown-window gain confirmation).
  2. Every proposal passes deterministic `lint_skill_entry` checks (explicit `hand_state`,
     `use_when` / `avoid_when` boundaries, noun-blind naming, AST safety, length caps,
     Current-Truth anti-bloat rules).
  3. Merge, Don't Append:
       - Same-name skills update in place (merging `stats.by_task` losslessly and
         archiving prior snapshots into `snapshots/vXXXX/` + `changelog.jsonl`).
       - Overlapping skills (same `hand_state` + symptom + high lexical overlap) trigger
         conflict arbitration (custom `conflict_resolver` callable or deterministic
         boundary tightening / merge) instead of piling up duplicates.
       - Orthogonal narrow-trigger skills coexist cleanly without artificial 4-per-symptom caps.
  4. Pull-on-next-episode sync: active tasks check `version.json` (<1ms) before starting a
     new episode and pull updated `cross_task` skills while preserving local `task_probation`
     skills untouched. Disabled automatically when `--skill-hub-dir` is omitted (Stage 2 eval).
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.linter import assert_no_privileged_leak
from ..nodes.rescue_node import (
    InnerLoopStore,
    canonicalize_symptom_tags,
    format_native_skill_description,
    render_agent_skill_markdown,
)

MAX_HUB_SKILLS_TOTAL: int = 48
MAX_HUB_SKILLS_PER_SYMPTOM: int = 12
ZOMBIE_PRUNE_MIN_TASKS: int = 2
ZOMBIE_PRUNE_MIN_INVOCATIONS: int = 6
OVERLAP_JACCARD_THRESHOLD: float = 0.55

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "when",
        "from",
        "that",
        "this",
        "into",
        "onto",
        "over",
        "under",
        "only",
        "after",
        "before",
        "avoid",
        "use",
        "already",
        "not",
        "still",
        "need",
        "needed",
    }
)

_HISTORY_BLOAT_RE = re.compile(
    r"(?i)\b(changelog|episode\s+\d+|seed[_\s]?\d{2,}|wave\s+\d+\s+tried|previously\s+we\s+tried)\b"
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp_{os.getpid()}_{time.monotonic_ns()}.json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    prefix = existing if (not existing or existing.endswith("\n")) else (existing + "\n")
    line = json.dumps(dict(record), ensure_ascii=False)
    tmp = path.with_name(f".{path.stem}.tmp_{os.getpid()}_{time.monotonic_ns()}.jsonl")
    tmp.write_text(prefix + line + "\n", encoding="utf-8")
    tmp.replace(path)


@contextlib.contextmanager
def atomic_dir_lock(
    lock_dir: Path,
    *,
    timeout_sec: float = 30.0,
    stale_sec: float = 120.0,
    poll_sec: float = 0.05,
) -> Iterator[None]:
    """Cross-node distributed-FS safe lock using atomic `os.mkdir` with stale-lock recovery."""
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + float(timeout_sec)
    acquired = False
    while True:
        try:
            os.mkdir(lock_dir)
            owner_file = lock_dir / "owner.json"
            owner_file.write_text(
                json.dumps({"pid": os.getpid(), "ts": time.time()}) + "\n",
                encoding="utf-8",
            )
            acquired = True
            break
        except FileExistsError:
            try:
                age = time.time() - lock_dir.stat().st_mtime
                if age > float(stale_sec):
                    shutil.rmtree(lock_dir, ignore_errors=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for SkillHub lock {lock_dir}") from None
            time.sleep(poll_sec)
    try:
        yield
    finally:
        if acquired:
            shutil.rmtree(lock_dir, ignore_errors=True)


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9_]{3,}", str(text or "").lower())
    return {t for t in toks if t not in _STOPWORDS}


def lint_skill_entry(
    skill: Mapping[str, Any],
    *,
    enforce_noun_blind: bool = True,
) -> tuple[bool, list[str]]:
    """Deterministic lint gate before admitting a skill to `SkillHub`."""
    errors: list[str] = []
    name = str(skill.get("name") or "").strip()
    if not name or not re.match(r"^[a-z][a-z0-9_]{2,63}$", name):
        errors.append(f"Invalid skill name {name!r} (must be lowercase snake_case 3..64 chars)")

    src = str(skill.get("source") or "").strip()
    kind = str(skill.get("skill_kind") or ("code" if src else "strategy")).strip().lower()
    if kind not in ("code", "strategy"):
        errors.append(f"Invalid skill_kind {kind!r}")

    trigs = canonicalize_symptom_tags(skill.get("trigger_symptoms") or [])
    if not trigs:
        errors.append("trigger_symptoms must contain at least one canonical physical symptom")

    pre = skill.get("preconditions")
    if not isinstance(pre, Mapping):
        errors.append("preconditions must be a dict specifying at least `hand_state`")
    else:
        hs = str(pre.get("hand_state") or "").strip().lower()
        if hs not in ("any", "empty", "holding"):
            errors.append(f"preconditions.hand_state must be 'any'|'empty'|'holding', got {hs!r}")

    desc = str(skill.get("description") or "").strip()
    uw = str(skill.get("use_when") or "").strip()
    aw = str(skill.get("avoid_when") or "").strip()
    gd = str(skill.get("guidance") or "").strip()

    if not (5 <= len(desc) <= 300):
        errors.append(f"description length must be 5..300 chars, got {len(desc)}")
    if not (8 <= len(uw) <= 300):
        errors.append(f"use_when length must be 8..300 chars, got {len(uw)}")
    if not (8 <= len(aw) <= 300):
        errors.append(f"avoid_when length must be 8..300 chars, got {len(aw)}")

    if kind == "strategy":
        if src:
            errors.append("strategy skill must not carry Python source")
        if not (15 <= len(gd) <= 1200):
            errors.append(f"strategy guidance length must be 15..1200 chars, got {len(gd)}")
    else:
        if not src:
            errors.append("code skill must provide non-empty Python source")
        elif len(src.encode("utf-8")) > InnerLoopStore.MAX_SKILL_CODE_BYTES:
            errors.append(f"code skill exceeds {InnerLoopStore.MAX_SKILL_CODE_BYTES} bytes")
        else:
            try:
                tree = ast.parse(src)
                fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
                if name not in fn_names:
                    errors.append(f"code skill source must define `def {name}(...)`")
            except SyntaxError as exc:
                errors.append(f"code skill syntax error: {exc}")

    # Current-Truth anti-bloat check (no raw seed/wave diary dumps in SKILL.md body)
    combined_text = f"{desc}\n{uw}\n{aw}\n{gd}"
    if _HISTORY_BLOAT_RE.search(combined_text):
        errors.append("skill text contains episode/seed/changelog history; keep Current Truth only")

    try:
        assert_no_privileged_leak({"name": name, "description": desc, "use_when": uw, "avoid_when": aw, "guidance": gd})
    except Exception as exc:
        errors.append(f"privileged leak check failed: {exc}")

    if enforce_noun_blind:
        for bad_noun in InnerLoopStore.FORBIDDEN_TASK_NOUN_TOKENS:
            if re.search(rf"(?<![a-z]){re.escape(bad_noun)}(?![a-z])", name.lower()):
                errors.append(f"skill name {name!r} leaks appliance/task noun {bad_noun!r}")
                break

    return (len(errors) == 0), errors


def detect_skill_overlap(
    candidate: Mapping[str, Any],
    existing_skills: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify candidate vs existing hub skills into CONFLICT_UPDATE, CONFLICT_OVERLAP, or ORTHOGONAL_NEW."""
    c_name = str(candidate.get("name") or "").strip()
    c_trigs = set(canonicalize_symptom_tags(candidate.get("trigger_symptoms") or []))
    c_hs = str((candidate.get("preconditions") or {}).get("hand_state") or "any").strip().lower()
    c_toks = _content_tokens(
        f"{candidate.get('use_when', '')} {candidate.get('description', '')}"
    )

    for ex in existing_skills:
        if str(ex.get("name") or "").strip() == c_name:
            return {
                "relation": "CONFLICT_UPDATE",
                "matched_name": c_name,
                "overlap_score": 1.0,
            }

    best_overlap = 0.0
    best_name: str | None = None
    for ex in existing_skills:
        e_trigs = set(canonicalize_symptom_tags(ex.get("trigger_symptoms") or []))
        if not (c_trigs & e_trigs):
            continue
        e_hs = str((ex.get("preconditions") or {}).get("hand_state") or "any").strip().lower()
        if c_hs != "any" and e_hs != "any" and c_hs != e_hs:
            continue
        e_toks = _content_tokens(f"{ex.get('use_when', '')} {ex.get('description', '')}")
        if not c_toks or not e_toks:
            continue
        jacc = float(len(c_toks & e_toks)) / float(len(c_toks | e_toks))
        if jacc > best_overlap:
            best_overlap = jacc
            best_name = str(ex.get("name") or "")

    if best_name and best_overlap >= OVERLAP_JACCARD_THRESHOLD:
        return {
            "relation": "CONFLICT_OVERLAP",
            "matched_name": best_name,
            "overlap_score": round(best_overlap, 4),
        }
    return {
        "relation": "ORTHOGONAL_NEW",
        "matched_name": None,
        "overlap_score": round(best_overlap, 4),
    }


def _merge_by_task_stats(
    base_stats: Mapping[str, Any] | None,
    inc_stats: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Losslessly merge per-task stats dicts using max per-task counters to avoid double counting."""
    b = dict(base_stats or {})
    inc = dict(inc_stats or {})
    by_task: dict[str, dict[str, Any]] = {}
    for src_map in (b.get("by_task") or {}, inc.get("by_task") or {}):
        if not isinstance(src_map, Mapping):
            continue
        for t_name, t_val in src_map.items():
            if not isinstance(t_val, Mapping):
                continue
            tk = str(t_name)
            cur = dict(by_task.get(tk) or {})
            inv_eps = sorted(set(cur.get("invoked_episodes") or []) | set(t_val.get("invoked_episodes") or []))
            adv_eps = sorted(set(cur.get("advanced_episodes") or []) | set(t_val.get("advanced_episodes") or []))
            by_task[tk] = {
                "invocations": max(int(cur.get("invocations", 0) or 0), int(t_val.get("invocations", 0) or 0)),
                "stage_advances": max(int(cur.get("stage_advances", 0) or 0), int(t_val.get("stage_advances", 0) or 0)),
                "winning_trunk_uses": max(
                    int(cur.get("winning_trunk_uses", 0) or 0), int(t_val.get("winning_trunk_uses", 0) or 0)
                ),
                "episode_rescues": max(
                    int(cur.get("episode_rescues", 0) or 0), int(t_val.get("episode_rescues", 0) or 0)
                ),
                "invoked_episodes": inv_eps[-100:],
                "advanced_episodes": adv_eps[-100:],
            }

    if by_task:
        tot_inv = sum(int(v["invocations"]) for v in by_task.values())
        tot_adv = sum(int(v["stage_advances"]) for v in by_task.values())
        tot_resc = sum(int(v["episode_rescues"]) for v in by_task.values())
        tot_wt = sum(int(v["winning_trunk_uses"]) for v in by_task.values())
    else:
        tot_inv = max(int(b.get("invocations", 0) or 0), int(inc.get("invocations", 0) or 0))
        tot_adv = max(int(b.get("stage_advances", 0) or 0), int(inc.get("stage_advances", 0) or 0))
        tot_resc = max(int(b.get("episode_rescues", 0) or 0), int(inc.get("episode_rescues", 0) or 0))
        tot_wt = max(int(b.get("winning_trunk_uses", 0) or 0), int(inc.get("winning_trunk_uses", 0) or 0))

    inv_eps_all = sorted(set(b.get("invoked_episodes") or []) | set(inc.get("invoked_episodes") or []))
    adv_eps_all = sorted(set(b.get("advanced_episodes") or []) | set(inc.get("advanced_episodes") or []))
    fail_eps_all = sorted(set(b.get("failed_episodes") or []) | set(inc.get("failed_episodes") or []))
    return {
        "invocations": tot_inv,
        "stage_advances": tot_adv,
        "episode_rescues": tot_resc,
        "winning_trunk_uses": tot_wt,
        "consecutive_failures": min(
            int(b.get("consecutive_failures", 0) or 0),
            int(inc.get("consecutive_failures", 0) or 0),
        ),
        "invoked_episodes": inv_eps_all[-150:],
        "advanced_episodes": adv_eps_all[-150:],
        "failed_episodes": fail_eps_all[-150:],
        "by_task": by_task,
    }


def _is_zombie_cross_task_skill(skill: Mapping[str, Any]) -> bool:
    """True iff skill failed across >= 2 distinct tasks with 0 advances and >= 6 total invocations."""
    st = skill.get("stats") or {}
    by_task = st.get("by_task") or {}
    if not isinstance(by_task, Mapping):
        return False
    zero_adv_tasks = 0
    total_adv = 0
    total_inv = 0
    for tv in by_task.values():
        if not isinstance(tv, Mapping):
            continue
        t_inv = int(tv.get("invocations", 0) or 0)
        t_adv = int(tv.get("stage_advances", 0) or 0)
        total_inv += t_inv
        total_adv += t_adv
        if t_inv >= 2 and t_adv == 0:
            zero_adv_tasks += 1
    return (
        zero_adv_tasks >= ZOMBIE_PRUNE_MIN_TASKS
        and total_adv == 0
        and total_inv >= ZOMBIE_PRUNE_MIN_INVOCATIONS
    )


def _normalize_hub_skill(skill: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(skill)
    src = str(out.get("source") or "").strip()
    kind = str(out.get("skill_kind") or ("code" if src else "strategy")).strip().lower()
    out["skill_kind"] = kind
    out["task"] = "*"
    out["scope"] = "cross_task"
    out["status"] = "promoted"
    out["mounting_mode"] = "rewind_symptom"
    out["trigger_symptoms"] = canonicalize_symptom_tags(out.get("trigger_symptoms") or [])
    pre = dict(out.get("preconditions") or {})
    out["preconditions"] = {
        "hand_state": str(pre.get("hand_state") or "any").strip().lower(),
        "require_near_limit": bool(pre.get("require_near_limit", False)),
    }
    out["suppressed_tasks"] = []
    if not out.get("id"):
        payload = f"{out.get('name')}:{kind}:{src}:{out.get('guidance', '')}".encode()
        out["id"] = hashlib.sha256(payload).hexdigest()[:16]
    return out


class SkillHub:
    """Versioned, single-writer cross-task Agent Skill Hub supporting async PRs and batch merges."""

    def __init__(self, hub_dir: str | Path) -> None:
        self.root = Path(hub_dir)
        self.inner_loop_dir = self.root / "inner_loop"
        self.main_skills_path = self.inner_loop_dir / "skills.json"
        self.agent_skills_dir = self.inner_loop_dir / "agent_skills"
        self.version_path = self.root / "version.json"
        self.proposals_dir = self.root / "proposals"
        self.snapshots_dir = self.root / "snapshots"
        self.changelog_path = self.root / "changelog.jsonl"
        self.lock_dir = self.root / ".hub.lock"

    def read_version(self) -> dict[str, Any]:
        if not self.version_path.is_file():
            return {"hub_version": 0, "skill_count": 0, "sha256": "", "updated_at_utc": None}
        return json.loads(self.version_path.read_text(encoding="utf-8"))

    def read_skills(self) -> list[dict[str, Any]]:
        if not self.main_skills_path.is_file():
            return []
        raw = json.loads(self.main_skills_path.read_text(encoding="utf-8"))
        return list(raw) if isinstance(raw, list) else list(raw.get("skills") or [])

    def _mirror_agent_skills_unlocked(self, skills: list[dict[str, Any]]) -> None:
        self.agent_skills_dir.mkdir(parents=True, exist_ok=True)
        keep_names = {str(s["name"]) for s in skills}
        for existing in list(self.agent_skills_dir.iterdir()):
            if existing.is_dir() and existing.name not in keep_names:
                shutil.rmtree(existing, ignore_errors=True)
        for sk in skills:
            name = str(sk["name"])
            sk_dir = self.agent_skills_dir / name
            sk_dir.mkdir(parents=True, exist_ok=True)
            md_text = render_agent_skill_markdown(sk)
            (sk_dir / "SKILL.md").write_text(md_text, encoding="utf-8")
            src = str(sk.get("source") or "").strip()
            if sk.get("skill_kind") == "code" and src:
                (sk_dir / "skill.py").write_text(src + "\n", encoding="utf-8")
            else:
                (sk_dir / "skill.py").unlink(missing_ok=True)

    def _commit_version_unlocked(
        self,
        skills: list[dict[str, Any]],
        *,
        event_kind: str,
        summary: str,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cur_v = int(self.read_version().get("hub_version", 0) or 0)
        new_v = cur_v + 1
        encoded = json.dumps(skills, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        sha = hashlib.sha256(encoded).hexdigest()

        self.inner_loop_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.main_skills_path, skills)
        self._mirror_agent_skills_unlocked(skills)

        # Immutable rollback snapshot
        snap_dir = self.snapshots_dir / f"v{new_v:04d}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(snap_dir / "skills.json", skills)

        ver_payload = {
            "hub_version": new_v,
            "skill_count": len(skills),
            "skill_names": [str(s["name"]) for s in skills],
            "sha256": sha,
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "last_event": event_kind,
        }
        _atomic_write_json(self.version_path, ver_payload)
        _atomic_append_jsonl(
            self.changelog_path,
            {
                "hub_version": new_v,
                "timestamp_utc": ver_payload["updated_at_utc"],
                "event_kind": event_kind,
                "summary": summary,
                "skill_count": len(skills),
                "sha256": sha,
                "meta": dict(meta or {}),
            },
        )
        return ver_payload

    def init_from_store(self, source_dir: str | Path) -> dict[str, Any]:
        """Initialize `SkillHub` v1 from an existing seed/inner_loop directory."""
        src_p = Path(source_dir)
        skills_file = src_p / "inner_loop" / "skills.json"
        if not skills_file.is_file():
            skills_file = src_p / "skills.json"
        if not skills_file.is_file():
            raise FileNotFoundError(f"No skills.json found under {source_dir}")
        raw = json.loads(skills_file.read_text(encoding="utf-8"))
        items = list(raw) if isinstance(raw, list) else list(raw.get("skills") or [])

        admitted: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for sk in items:
            if sk.get("status") not in ("active", "promoted"):
                continue
            if sk.get("scope", "cross_task") != "cross_task" and sk.get("task") != "*":
                continue
            norm = _normalize_hub_skill(sk)
            ok, errs = lint_skill_entry(norm, enforce_noun_blind=True)
            if ok:
                admitted.append(norm)
            else:
                skipped.append({"name": sk.get("name"), "errors": errs})

        with atomic_dir_lock(self.lock_dir):
            ver = self._commit_version_unlocked(
                admitted,
                event_kind="init_from_store",
                summary=f"Initialized SkillHub from {source_dir} ({len(admitted)} skills)",
                meta={"source_dir": str(source_dir), "skipped": skipped},
            )
        return {"ok": True, "version": ver, "admitted": len(admitted), "skipped": skipped}

    def submit_proposal(
        self,
        proposal: Mapping[str, Any],
        *,
        conflict_resolver: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None,
        enforce_noun_blind: bool = True,
    ) -> dict[str, Any]:
        """Gatekeep and merge an async PR proposal from a running/finished task into `SkillHub`.

        Supported `proposal["kind"]`:
          - `"new_or_update_skill"`: carries `"skill"` dict (must be promoted/cross_task) + `"source_task"`
          - `"trigger_refinement"`: carries `"name"`, `"source_task"`, `"rationale"`, and updated fields
            (`use_when`, `avoid_when`, `preconditions`, `trigger_symptoms`, `description`, `guidance`),
            plus `"verified_gain": True` (post-cooldown verification required!).
        """
        prop_kind = str(proposal.get("kind") or "new_or_update_skill").strip().lower()
        source_task = str(proposal.get("source_task") or "unknown").strip()
        prop_id = str(proposal.get("proposal_id") or f"pr_{int(time.time() * 1000)}_{os.getpid()}")

        def _record_pr(outcome: dict[str, Any]) -> dict[str, Any]:
            self.proposals_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(
                self.proposals_dir / f"{prop_id}.json",
                {
                    "proposal_id": prop_id,
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "proposal": dict(proposal),
                    "outcome": outcome,
                },
            )
            return outcome

        with atomic_dir_lock(self.lock_dir):
            skills = self.read_skills()

            if prop_kind == "trigger_refinement":
                if not bool(proposal.get("verified_gain", False)):
                    return _record_pr(
                        {
                            "accepted": False,
                            "action": "rejected_unverified",
                            "reason": "trigger_refinement requires verified_gain=True after cooldown window",
                            "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                        }
                    )
                target_name = str(proposal.get("name") or "").strip()
                idx = next((i for i, s in enumerate(skills) if str(s.get("name")) == target_name), None)
                if idx is None:
                    return _record_pr(
                        {
                            "accepted": False,
                            "action": "rejected_not_found",
                            "reason": f"Skill {target_name!r} not in SkillHub",
                            "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                        }
                    )
                existing = dict(skills[idx])
                updated = dict(existing)
                for fld in ("use_when", "avoid_when", "description", "guidance"):
                    if proposal.get(fld) is not None and str(proposal.get(fld)).strip():
                        updated[fld] = str(proposal[fld]).strip()
                if proposal.get("preconditions") is not None:
                    updated["preconditions"] = dict(proposal["preconditions"])
                if proposal.get("trigger_symptoms") is not None:
                    updated["trigger_symptoms"] = canonicalize_symptom_tags(proposal["trigger_symptoms"])
                if proposal.get("stats") is not None:
                    updated["stats"] = _merge_by_task_stats(existing.get("stats"), proposal.get("stats"))

                # If another task also refined this skill recently, invoke conflict_resolver if provided
                prev_refiner = str(existing.get("last_refined_by_task") or "")
                if (
                    conflict_resolver is not None
                    and prev_refiner
                    and prev_refiner != source_task
                    and (
                        existing.get("avoid_when") != updated.get("avoid_when")
                        or existing.get("use_when") != updated.get("use_when")
                    )
                ):
                    resolved = conflict_resolver(existing, updated, {"relation": "CONFLICT_REFINEMENT", "source_task": source_task})
                    if resolved is not None:
                        updated = _normalize_hub_skill(resolved)

                updated = _normalize_hub_skill(updated)
                updated["last_refined_by_task"] = source_task
                ok, errs = lint_skill_entry(updated, enforce_noun_blind=enforce_noun_blind)
                if not ok:
                    return _record_pr(
                        {
                            "accepted": False,
                            "action": "rejected_lint",
                            "errors": errs,
                            "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                        }
                    )
                skills[idx] = updated
                ver = self._commit_version_unlocked(
                    skills,
                    event_kind="merge_trigger_refinement",
                    summary=f"Refined {target_name} from {source_task}: {str(proposal.get('rationale', ''))[:120]}",
                    meta={"proposal_id": prop_id, "source_task": source_task, "name": target_name},
                )
                return _record_pr(
                    {
                        "accepted": True,
                        "action": "merged_refinement",
                        "name": target_name,
                        "hub_version": ver["hub_version"],
                    }
                )

            # Default: new_or_update_skill
            raw_sk = proposal.get("skill")
            if not isinstance(raw_sk, Mapping):
                return _record_pr(
                    {
                        "accepted": False,
                        "action": "rejected_invalid_payload",
                        "reason": "proposal['skill'] must be a dict",
                        "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                    }
                )

            # Empirical admission gate: must be promoted cross_task (or explicitly verified)
            is_promoted = (
                str(raw_sk.get("status") or "") == "promoted"
                and (str(raw_sk.get("scope") or "") == "cross_task" or str(raw_sk.get("task") or "") == "*")
            ) or bool(proposal.get("verified_gain", False))
            if not is_promoted:
                return _record_pr(
                    {
                        "accepted": False,
                        "action": "rejected_probation",
                        "reason": "Only promoted cross_task skills (or explicitly verified skills) may enter SkillHub",
                        "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                    }
                )

            cand = _normalize_hub_skill(raw_sk)
            ok, errs = lint_skill_entry(cand, enforce_noun_blind=enforce_noun_blind)
            if not ok:
                return _record_pr(
                    {
                        "accepted": False,
                        "action": "rejected_lint",
                        "errors": errs,
                        "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                    }
                )

            overlap = detect_skill_overlap(cand, skills)
            rel = overlap["relation"]
            action = "added_orthogonal"

            if rel == "CONFLICT_UPDATE":
                idx = next(i for i, s in enumerate(skills) if str(s["name"]) == str(cand["name"]))
                existing = dict(skills[idx])
                merged = dict(existing)
                merged["stats"] = _merge_by_task_stats(existing.get("stats"), cand.get("stats"))
                # Merge boundaries / source if changed
                text_changed = (
                    existing.get("use_when") != cand.get("use_when")
                    or existing.get("avoid_when") != cand.get("avoid_when")
                    or existing.get("guidance") != cand.get("guidance")
                    or existing.get("source") != cand.get("source")
                )
                if text_changed:
                    if conflict_resolver is not None:
                        res_sk = conflict_resolver(existing, cand, overlap)
                        if res_sk is not None:
                            merged = _normalize_hub_skill(res_sk)
                            merged["stats"] = _merge_by_task_stats(existing.get("stats"), cand.get("stats"))
                    else:
                        # Prefer incoming only if incoming carries verified refinement or richer boundaries
                        if cand.get("trigger_refined_at_wave") or len(str(cand.get("avoid_when", ""))) > len(
                            str(existing.get("avoid_when", ""))
                        ):
                            for fld in ("use_when", "avoid_when", "description", "guidance", "preconditions", "trigger_symptoms"):
                                if cand.get(fld):
                                    merged[fld] = cand[fld]
                            merged["last_refined_by_task"] = source_task
                merged = _normalize_hub_skill(merged)
                ok_m, errs_m = lint_skill_entry(merged, enforce_noun_blind=enforce_noun_blind)
                if not ok_m:
                    return _record_pr(
                        {
                            "accepted": False,
                            "action": "rejected_post_merge_lint",
                            "errors": errs_m,
                            "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                        }
                    )
                skills[idx] = merged
                action = "merged_update"

            elif rel == "CONFLICT_OVERLAP":
                matched_name = str(overlap["matched_name"])
                idx = next(i for i, s in enumerate(skills) if str(s["name"]) == matched_name)
                existing = dict(skills[idx])
                if conflict_resolver is not None:
                    res_sk = conflict_resolver(existing, cand, overlap)
                    if res_sk is None:
                        return _record_pr(
                            {
                                "accepted": False,
                                "action": "rejected_overlap",
                                "reason": f"Overlaps with {matched_name!r} (score={overlap['overlap_score']}) and resolver rejected",
                                "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                            }
                        )
                    merged = _normalize_hub_skill(res_sk)
                    merged["stats"] = _merge_by_task_stats(existing.get("stats"), cand.get("stats"))
                    ok_m, errs_m = lint_skill_entry(merged, enforce_noun_blind=enforce_noun_blind)
                    if not ok_m:
                        return _record_pr(
                            {
                                "accepted": False,
                                "action": "rejected_post_merge_lint",
                                "errors": errs_m,
                                "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                            }
                        )
                    skills[idx] = merged
                    action = "conflict_resolved_merge"
                else:
                    return _record_pr(
                        {
                            "accepted": False,
                            "action": "rejected_overlap_needs_merge",
                            "matched_name": matched_name,
                            "overlap_score": overlap["overlap_score"],
                            "reason": (
                                f"Candidate {cand['name']!r} overlaps with existing {matched_name!r} "
                                f"(jaccard={overlap['overlap_score']:.2f}); Merge, Don't Append: tighten "
                                "use_when/avoid_when to be orthogonal or supersede existing skill."
                            ),
                            "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                        }
                    )

            else:
                # ORTHOGONAL_NEW: check wide hub limits
                if len(skills) >= MAX_HUB_SKILLS_TOTAL:
                    return _record_pr(
                        {
                            "accepted": False,
                            "action": "rejected_hub_full",
                            "reason": f"SkillHub reached total cap ({MAX_HUB_SKILLS_TOTAL})",
                            "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                        }
                    )
                for sym in cand["trigger_symptoms"]:
                    cnt = sum(1 for s in skills if sym in canonicalize_symptom_tags(s.get("trigger_symptoms") or []))
                    if cnt >= MAX_HUB_SKILLS_PER_SYMPTOM:
                        return _record_pr(
                            {
                                "accepted": False,
                                "action": "rejected_symptom_cap",
                                "reason": f"SkillHub symptom {sym!r} reached cap ({MAX_HUB_SKILLS_PER_SYMPTOM})",
                                "hub_version": int(self.read_version().get("hub_version", 0) or 0),
                            }
                        )
                skills.append(cand)
                action = "added_orthogonal"

            # Prune clear cross-task zombie skills (0 advances across >=2 tasks & >=6 invocations)
            pruned_names: list[str] = []
            kept_skills: list[dict[str, Any]] = []
            for s in skills:
                if _is_zombie_cross_task_skill(s):
                    pruned_names.append(str(s["name"]))
                else:
                    kept_skills.append(s)

            ver = self._commit_version_unlocked(
                kept_skills,
                event_kind=action,
                summary=f"{action} {cand['name']} from {source_task} (pruned={pruned_names})",
                meta={
                    "proposal_id": prop_id,
                    "source_task": source_task,
                    "name": cand["name"],
                    "pruned": pruned_names,
                },
            )
            return _record_pr(
                {
                    "accepted": True,
                    "action": action,
                    "name": cand["name"],
                    "pruned": pruned_names,
                    "hub_version": ver["hub_version"],
                }
            )

    def pull_into_store(
        self,
        inner_store: InnerLoopStore,
        *,
        task: str,
        last_synced_version: int = 0,
    ) -> dict[str, Any]:
        """Lightweight pre-episode sync: read `version.json` (<1ms) and pull new `cross_task` skills if changed."""
        ver = self.read_version()
        hub_v = int(ver.get("hub_version", 0) or 0)
        if hub_v <= 0 or hub_v <= int(last_synced_version):
            return {"synced": False, "hub_version": hub_v}
        hub_skills = self.read_skills()
        sync_res = inner_store.sync_from_hub_skills(hub_skills, task=task, hub_version=hub_v)
        return {
            "synced": True,
            "hub_version": hub_v,
            "hub_sha256": ver.get("sha256", ""),
            **sync_res,
        }

    def consolidate_task_stores(
        self,
        task_run_dirs: Sequence[str | Path],
        *,
        conflict_resolver: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None,
        accept_unverified_refinements: bool = True,
    ) -> dict[str, Any]:
        """Batch-merge promoted skills & trigger refinements from completed task run directories."""
        outcomes: list[dict[str, Any]] = []
        for raw_dir in task_run_dirs:
            rd = Path(raw_dir)
            sk_path = rd / "inner_loop" / "skills.json"
            if not sk_path.is_file():
                sk_path = rd / "skills.json"
            if not sk_path.is_file():
                continue
            task_name = rd.name
            manifest_p = rd / "round_manifest.json"
            if manifest_p.is_file():
                try:
                    task_name = str(json.loads(manifest_p.read_text(encoding="utf-8")).get("task") or task_name)
                except Exception:
                    pass
            items = json.loads(sk_path.read_text(encoding="utf-8"))
            if isinstance(items, dict):
                items = items.get("skills") or []
            for sk in items:
                if not isinstance(sk, Mapping):
                    continue
                if sk.get("status") not in ("active", "promoted"):
                    continue
                is_cross = str(sk.get("scope") or "") == "cross_task" or str(sk.get("task") or "") == "*"
                if not is_cross:
                    continue
                if sk.get("trigger_refined_at_wave") and accept_unverified_refinements:
                    res = self.submit_proposal(
                        {
                            "kind": "trigger_refinement",
                            "name": sk["name"],
                            "source_task": task_name,
                            "rationale": str(sk.get("last_refinement_rationale") or "batch_consolidated_refinement"),
                            "use_when": sk.get("use_when"),
                            "avoid_when": sk.get("avoid_when"),
                            "description": sk.get("description"),
                            "guidance": sk.get("guidance"),
                            "preconditions": sk.get("preconditions"),
                            "trigger_symptoms": sk.get("trigger_symptoms"),
                            "stats": sk.get("stats"),
                            "verified_gain": True,
                        },
                        conflict_resolver=conflict_resolver,
                    )
                    if res.get("action") == "rejected_not_found":
                        res = self.submit_proposal(
                            {
                                "kind": "new_or_update_skill",
                                "source_task": task_name,
                                "skill": dict(sk),
                            },
                            conflict_resolver=conflict_resolver,
                        )
                    outcomes.append(res)
                else:
                    res = self.submit_proposal(
                        {
                            "kind": "new_or_update_skill",
                            "source_task": task_name,
                            "skill": dict(sk),
                        },
                        conflict_resolver=conflict_resolver,
                    )
                    outcomes.append(res)
        return {
            "ok": True,
            "version": self.read_version(),
            "outcomes": outcomes,
            "accepted_count": sum(1 for o in outcomes if o.get("accepted")),
            "rejected_count": sum(1 for o in outcomes if not o.get("accepted")),
        }

    def rollback(self, target_version: int) -> dict[str, Any]:
        """Restore `SkillHub` main skills from an immutable historical snapshot `vXXXX`."""
        snap_file = self.snapshots_dir / f"v{int(target_version):04d}" / "skills.json"
        if not snap_file.is_file():
            raise FileNotFoundError(f"Snapshot v{int(target_version):04d} not found at {snap_file}")
        snap_skills = json.loads(snap_file.read_text(encoding="utf-8"))
        with atomic_dir_lock(self.lock_dir):
            ver = self._commit_version_unlocked(
                snap_skills,
                event_kind="rollback",
                summary=f"Rolled back SkillHub to snapshot v{int(target_version):04d}",
                meta={"restored_from_version": int(target_version)},
            )
        return {"ok": True, "version": ver}


__all__ = [
    "MAX_HUB_SKILLS_PER_SYMPTOM",
    "MAX_HUB_SKILLS_TOTAL",
    "SkillHub",
    "atomic_dir_lock",
    "detect_skill_overlap",
    "format_native_skill_description",
    "lint_skill_entry",
]
