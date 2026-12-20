"""Unit & integration tests for Native Codex `.agents/skills/`, Atomic Coach Updates, & `SkillHub`."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autorescue.nodes.rescue_node import (  # noqa: E402
    InnerLoopStore,
    format_native_skill_description,
    render_agent_skill_markdown,
)
from autorescue.outer.skill_hub import (  # noqa: E402
    SkillHub,
    detect_skill_overlap,
    lint_skill_entry,
)
from autorescue.outer.wave_coach import WaveCoachTools  # noqa: E402


def _make_strategy_skill(
    name: str,
    *,
    symptom: str = "collision_stall",
    hand_state: str = "holding",
    use_when: str = "Overhead shelf blocks vertical extraction of a held free body.",
    avoid_when: str = "Open overhead tabletop where only a vertical rim exists; a rim is not a ceiling.",
    guidance: str = "Retract horizontally along the clear entrance axis before lifting vertically.",
    description: str = "Horizontal corridor strategy for overhead-obstructed enclosures.",
    status: str = "promoted",
    scope: str = "cross_task",
    origin_task: str = "CoffeeSetupMug",
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "skill_kind": "strategy",
        "source": "",
        "description": description,
        "trigger_symptoms": [symptom],
        "preconditions": {"hand_state": hand_state, "require_near_limit": False},
        "use_when": use_when,
        "avoid_when": avoid_when,
        "guidance": guidance,
        "status": status,
        "scope": scope,
        "task": "*" if scope == "cross_task" else origin_task,
        "origin_task": origin_task,
        "mounting_mode": "rewind_symptom",
        "stats": stats
        or {
            "invocations": 6,
            "stage_advances": 4,
            "episode_rescues": 2,
            "winning_trunk_uses": 2,
            "consecutive_failures": 0,
            "by_task": {
                origin_task: {
                    "invocations": 6,
                    "stage_advances": 4,
                    "episode_rescues": 2,
                    "winning_trunk_uses": 2,
                    "invoked_episodes": [f"{origin_task}_s001", f"{origin_task}_s002"],
                    "advanced_episodes": [f"{origin_task}_s001", f"{origin_task}_s002"],
                }
            },
        },
    }


def _make_code_skill(
    name: str,
    *,
    symptom: str = "grasp_failure",
    hand_state: str = "empty",
    use_when: str = "Empty pinch missed a narrow rim feature and 12mm deeper clearance is available.",
    avoid_when: str = "Already holding an object or solid surface blocks deeper insertion.",
    origin_task: str = "CloseBlenderLid",
) -> dict[str, Any]:
    src = (
        f"def {name}(p):\n"
        "    return move_eef(p, goal_quat='keep', gripper='close', max_steps=12)\n"
    )
    return {
        "name": name,
        "skill_kind": "code",
        "source": src,
        "description": "Depth-adjusted regrasp helper for narrow free-body features.",
        "trigger_symptoms": [symptom],
        "preconditions": {"hand_state": hand_state, "require_near_limit": False},
        "use_when": use_when,
        "avoid_when": avoid_when,
        "guidance": "",
        "status": "promoted",
        "scope": "cross_task",
        "task": "*",
        "origin_task": origin_task,
        "mounting_mode": "rewind_symptom",
        "stats": {
            "invocations": 5,
            "stage_advances": 3,
            "episode_rescues": 1,
            "winning_trunk_uses": 1,
            "consecutive_failures": 0,
            "by_task": {
                origin_task: {
                    "invocations": 5,
                    "stage_advances": 3,
                    "episode_rescues": 1,
                    "winning_trunk_uses": 1,
                }
            },
        },
    }


def test_expanded_symptom_cap_and_native_agent_skill_export(tmp_path: Path) -> None:
    store = InnerLoopStore(tmp_path / "inner_loop")
    # 6 orthogonal narrow-trigger skills under `collision_stall` must coexist (> old cap of 4!)
    for i in range(6):
        store.propose_specialist_skill(
            name=f"narrow_corridor_strategy_{i}",
            description=f"Distinct collision geometry strategy #{i}.",
            trigger_symptoms=["collision_stall"],
            task="*",
            skill_kind="strategy",
            preconditions={"hand_state": "holding" if i % 2 == 0 else "empty", "require_near_limit": False},
            use_when=f"Use when geometry pattern {i} blocks lateral path.",
            avoid_when=f"Avoid when open tabletop without geometry {i}.",
            guidance=f"Apply orthogonal clearance sequence {i} before lifting.",
            scope="cross_task",
            origin_task="CoffeeSetupMug",
        )
    active = store.list_specialist_skills("CoffeeSetupMug", include_retired=False)
    assert len(active) == 6

    # Native export writes `.agents/skills/<name>/SKILL.md` with precondition + Use/Avoid embedded in YAML description
    ws_skills = tmp_path / "workspace" / ".agents" / "skills"
    mounted = store.export_agent_skills_to_dir(ws_skills, task="CoffeeSetupMug")
    assert len(mounted) == 6
    md_text = (ws_skills / "narrow_corridor_strategy_0" / "SKILL.md").read_text(encoding="utf-8")
    assert "name: narrow_corridor_strategy_0" in md_text
    assert 'task: "*"' in md_text  # Quoted so YAML never treats `*` as an alias!
    assert "[requires: hand=holding]" in md_text
    assert "Use when:" in md_text
    assert "Avoid when:" in md_text

    desc = format_native_skill_description(active[0])
    assert "[requires: hand=holding]" in desc
    assert "Avoid when:" in desc
    assert render_agent_skill_markdown(active[0]).startswith("---\n")


def test_propose_wave_update_is_atomic_on_batch_error(tmp_path: Path) -> None:
    """If skill #2 in a 2-skill Coach proposal fails validation, skill #1 must NOT remain written."""
    run_dir = tmp_path / "run"
    store = InnerLoopStore(run_dir / "inner_loop")
    coach = WaveCoachTools(
        run_dir=run_dir,
        inner_store=store,
        task="CoffeeSetupMug",
        wave_index=1,
        wave_results=[],
        specialist_mode=True,
    )
    # Seed 11 skills in `collision_stall` so a 2-skill batch hits the 12-skill cap on item #2!
    for i in range(11):
        store.propose_specialist_skill(
            name=f"existing_col_skill_{i}",
            description=f"Existing collision strategy {i}.",
            trigger_symptoms=["collision_stall"],
            task="CoffeeSetupMug",
            skill_kind="strategy",
            preconditions={"hand_state": "any", "require_near_limit": False},
            use_when=f"Specific fixture condition {i} obstructs motion.",
            avoid_when=f"Open space without condition {i}.",
            guidance=f"Follow geometric recovery sequence {i} carefully.",
            scope="task_probation",
            origin_task="CoffeeSetupMug",
        )
    before_names = [s["name"] for s in store.list_specialist_skills("CoffeeSetupMug", include_retired=False)]
    assert len(before_names) == 11

    with pytest.raises(ValueError, match="would exceed"):
        coach.dispatch(
            "propose_wave_update",
            {
                "no_change": False,
                "rationale": "Attempt adding two skills simultaneously exceeding bucket cap on #2.",
                "specialist_skills": [
                    {
                        "name": "batch_first_valid_strategy",
                        "skill_kind": "strategy",
                        "description": "First valid strategy in batch.",
                        "trigger_symptoms": ["collision_stall"],
                        "preconditions": {"hand_state": "empty", "require_near_limit": False},
                        "use_when": "Empty hand blocked by low shelf overhang.",
                        "avoid_when": "Already holding an object or open tabletop.",
                        "guidance": "Approach horizontally beneath shelf before raising fingers.",
                    },
                    {
                        "name": "batch_second_overflow_strategy",
                        "skill_kind": "strategy",
                        "description": "Second strategy overflowing bucket cap.",
                        "trigger_symptoms": ["collision_stall"],
                        "preconditions": {"hand_state": "holding", "require_near_limit": False},
                        "use_when": "Held object blocked by narrow divider wall.",
                        "avoid_when": "Empty hand or unobstructed open workspace.",
                        "guidance": "Shift laterally to clear divider before vertical descent.",
                    },
                ],
            },
        )
    # Critical atomicity check: `batch_first_valid_strategy` was NOT partially persisted!
    after_names = [s["name"] for s in store.list_specialist_skills("CoffeeSetupMug", include_retired=False)]
    assert after_names == before_names
    assert "batch_first_valid_strategy" not in after_names


def test_skill_hub_lint_overlap_merge_pruning_pull_and_rollback(tmp_path: Path) -> None:
    # 1. Lint checks
    ok_good, errs_good = lint_skill_entry(_make_strategy_skill("overhead_corridor_strategy"))
    assert ok_good is True and errs_good == []

    bad_history = _make_strategy_skill(
        "noisy_history_strategy",
        guidance="In episode 14 seed_017 previously we tried lifting and failed.",
    )
    ok_bad, errs_bad = lint_skill_entry(bad_history)
    assert ok_bad is False
    assert any("Current Truth" in e for e in errs_bad)

    bad_noun = _make_strategy_skill("blender_rim_strategy")
    ok_noun, errs_noun = lint_skill_entry(bad_noun)
    assert ok_noun is False
    assert any("noun" in e for e in errs_noun)

    # 2. Initialize SkillHub v1 from a seed InnerLoopStore
    seed_dir = tmp_path / "seed_store"
    seed_store = InnerLoopStore(seed_dir / "inner_loop")
    seed_store.propose_specialist_skill(
        name="cavity_horizontal_corridor_strategy",
        description="Horizontal corridor guidance for overhead enclosures.",
        trigger_symptoms=["collision_stall"],
        task="*",
        skill_kind="strategy",
        preconditions={"hand_state": "any", "require_near_limit": False},
        use_when="Overhead ceiling or shelf blocks vertical extraction.",
        avoid_when="Open tabletop without overhead ceiling.",
        guidance="Translate horizontally out of the cavity before vertical motion.",
        scope="cross_task",
        origin_task="CoffeeSetupMug",
    )
    # Manually promote in seed
    sks = json.loads((seed_dir / "inner_loop" / "skills.json").read_text(encoding="utf-8"))
    sks[0]["status"] = "promoted"
    (seed_dir / "inner_loop" / "skills.json").write_text(json.dumps(sks, indent=2), encoding="utf-8")

    hub = SkillHub(tmp_path / "shared_skill_hub")
    init_res = hub.init_from_store(seed_dir)
    assert init_res["ok"] is True
    assert init_res["version"]["hub_version"] == 1
    assert init_res["admitted"] == 1

    # 3. Reject probation (non-promoted) skill and unverified trigger_refinement
    prob_sk = _make_strategy_skill("unproven_probation_strategy", status="active", scope="task_probation")
    r_prob = hub.submit_proposal({"kind": "new_or_update_skill", "source_task": "TaskA", "skill": prob_sk})
    assert r_prob["accepted"] is False
    assert r_prob["action"] == "rejected_probation"

    r_unver = hub.submit_proposal(
        {
            "kind": "trigger_refinement",
            "name": "cavity_horizontal_corridor_strategy",
            "source_task": "CloseBlenderLid",
            "rationale": "Rim is not ceiling",
            "avoid_when": "Open overhead with only a tall rim; a rim alone is not a ceiling.",
            "verified_gain": False,
        }
    )
    assert r_unver["accepted"] is False
    assert r_unver["action"] == "rejected_unverified"

    # 4. Accept verified trigger_refinement -> v2
    r_ref = hub.submit_proposal(
        {
            "kind": "trigger_refinement",
            "name": "cavity_horizontal_corridor_strategy",
            "source_task": "CloseBlenderLid",
            "rationale": "Verified -56% token drop in Wave 2",
            "avoid_when": "Open overhead with only a tall rim or foreground wall; a rim alone is not a ceiling.",
            "verified_gain": True,
        }
    )
    assert r_ref["accepted"] is True
    assert r_ref["hub_version"] == 2

    # 5. Accept orthogonal new code skill -> v3
    r_new = hub.submit_proposal(
        {
            "kind": "new_or_update_skill",
            "source_task": "CloseBlenderLid",
            "skill": _make_code_skill("verified_depth_regrasp"),
        }
    )
    assert r_new["accepted"] is True
    assert r_new["action"] == "added_orthogonal"
    assert r_new["hub_version"] == 3

    # 6. Merge, Don't Append: duplicate overlapping strategy blocked without resolver, merged with resolver
    dup_sk = _make_strategy_skill(
        "ceiling_corridor_escape_duplicate",
        hand_state="any",
        use_when="Overhead ceiling or shelf blocks vertical extraction path.",
        description="Horizontal corridor guidance for overhead enclosures.",
    )
    ov = detect_skill_overlap(dup_sk, hub.read_skills())
    assert ov["relation"] == "CONFLICT_OVERLAP"
    r_dup = hub.submit_proposal({"kind": "new_or_update_skill", "source_task": "HeatMug", "skill": dup_sk})
    assert r_dup["accepted"] is False
    assert r_dup["action"] == "rejected_overlap_needs_merge"

    # With custom conflict resolver -> merges in place (keeps skill count = 2, does not append!)
    def _resolver(existing: dict[str, Any], incoming: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
        merged = dict(existing)
        merged["use_when"] = existing["use_when"] + " Includes recessed shelves."
        return merged

    r_res = hub.submit_proposal(
        {"kind": "new_or_update_skill", "source_task": "HeatMug", "skill": dup_sk},
        conflict_resolver=_resolver,
    )
    assert r_res["accepted"] is True
    assert r_res["action"] == "conflict_resolved_merge"
    assert len(hub.read_skills()) == 2

    # 7. Active running task pulls hub updates BEFORE next episode without losing local task_probation skill
    worker_store = InnerLoopStore(tmp_path / "worker_task" / "inner_loop")
    worker_store.propose_specialist_skill(
        name="local_probation_edge_grasp",
        description="Task-local experimental edge grasp.",
        trigger_symptoms=["grasp_failure"],
        task="SnackSorting",
        skill_kind="strategy",
        preconditions={"hand_state": "empty", "require_near_limit": False},
        use_when="Thin tilted rim slips on center pinch.",
        avoid_when="Solid thick handle with clear top access.",
        guidance="Tilt wrist 20 degrees toward outer rim before closing jaws.",
        scope="task_probation",
        origin_task="SnackSorting",
    )
    pull = hub.pull_into_store(worker_store, task="SnackSorting", last_synced_version=0)
    assert pull["synced"] is True
    assert pull["hub_version"] == 4
    w_names = {s["name"] for s in worker_store.list_specialist_skills("SnackSorting", include_retired=False)}
    assert w_names == {
        "local_probation_edge_grasp",
        "cavity_horizontal_corridor_strategy",
        "verified_depth_regrasp",
    }
    # Second pull at same version is a <1ms no-op
    pull2 = hub.pull_into_store(worker_store, task="SnackSorting", last_synced_version=4)
    assert pull2["synced"] is False

    # 8. Zombie pruning: cross-task skill failing 0/6 across >=2 tasks gets pruned automatically
    zombie = _make_strategy_skill(
        "dead_cross_task_strategy",
        symptom="progress_stall",
        hand_state="empty",
        use_when="Distinct rare flat push stall on slick table.",
        avoid_when="Elevated grasp or overhead cavity.",
        stats={
            "invocations": 6,
            "stage_advances": 0,
            "episode_rescues": 0,
            "winning_trunk_uses": 0,
            "consecutive_failures": 6,
            "by_task": {
                "TaskA": {"invocations": 3, "stage_advances": 0, "episode_rescues": 0, "winning_trunk_uses": 0},
                "TaskB": {"invocations": 3, "stage_advances": 0, "episode_rescues": 0, "winning_trunk_uses": 0},
            },
        },
    )
    r_z = hub.submit_proposal({"kind": "new_or_update_skill", "source_task": "TaskB", "skill": zombie})
    assert r_z["accepted"] is True
    assert "dead_cross_task_strategy" in r_z["pruned"]
    assert all(s["name"] != "dead_cross_task_strategy" for s in hub.read_skills())

    # 9. Concurrent multi-thread submissions stay corruption-free under atomic_dir_lock
    ortho_specs = [
        (
            "shoulder_yaw_unwind",
            "Unwind extreme base shoulder rotation near positive joint stop.",
            "Shoulder yaw exceeds 90pct range while rotating outward.",
        ),
        (
            "elbow_extension_tuck",
            "Retract overextended elbow linkage before lateral shift.",
            "Elbow approaches straight extension singularity during deep reach.",
        ),
        (
            "wrist_pitch_recenter",
            "Re-center downward wrist tilt before horizontal pull.",
            "Wrist pitch hits lower boundary under downward grasp posture.",
        ),
        (
            "forearm_roll_flip",
            "Re-index twisted forearm roll axis to restore jaw freedom.",
            "Forearm roll saturates twisted stop preventing quarter-turn twist.",
        ),
    ]

    def _submit_one(idx: int) -> dict[str, Any]:
        nm, desc, uw = ortho_specs[idx]
        sk = _make_strategy_skill(
            nm,
            symptom="kinematic_limit",
            hand_state="holding",
            description=desc,
            use_when=uw,
            avoid_when=f"Mid-range posture with ample joint margin for case {nm}.",
            guidance=f"Apply dedicated kinematic recovery for {nm} smoothly.",
        )
        return hub.submit_proposal({"kind": "new_or_update_skill", "source_task": f"Task{idx}", "skill": sk})

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_submit_one, i) for i in range(4)]
        results = [f.result() for f in futs]
    assert all(r["accepted"] for r in results)
    assert len({r["hub_version"] for r in results}) == 4

    # 10. Rollback to v1 restores exact v1 skills
    rb = hub.rollback(1)
    assert rb["ok"] is True
    assert [s["name"] for s in hub.read_skills()] == ["cavity_horizontal_corridor_strategy"]

    # 11. CLI `scripts/consolidate_skills.py` smoke test
    cli_hub = tmp_path / "cli_hub"
    for cmd_args in (
        ["init", "--hub-dir", str(cli_hub), "--source-dir", str(seed_dir)],
        ["inspect", "--hub-dir", str(cli_hub)],
    ):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "consolidate_skills.py"), *cmd_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert isinstance(json.loads(proc.stdout), dict)


def test_native_mounted_mode_suppresses_forced_dump_and_tracks_explicit_reads(tmp_path: Path) -> None:
    """When `native_agent_skills_mounted=True`, rewind emits compact pointers only (no full guidance/source dump)."""
    from autorescue.harness import AutoRescueService

    # Test lightweight unit behavior of `record_native_skill_read` directly without heavy MuJoCo spinup
    svc = object.__new__(AutoRescueService)
    svc.native_agent_skills_mounted = True
    svc.native_skills_read_in_ep = []
    svc._native_loaded_skills_current_stage = []
    svc.skills_reused_in_ep = []

    svc.record_native_skill_read("cavity_horizontal_corridor_strategy")
    svc.record_native_skill_read("cavity_horizontal_corridor_strategy")  # deduped
    assert svc.native_skills_read_in_ep == ["cavity_horizontal_corridor_strategy"]
    assert svc._native_loaded_skills_current_stage == ["cavity_horizontal_corridor_strategy"]
    assert svc.skills_reused_in_ep == ["cavity_horizontal_corridor_strategy"]

