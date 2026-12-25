#!/usr/bin/env python3
"""CoEvoDAgger — Closed-Loop Failure-Aware Trajectory Collection & Smoke Runner.

Modes:
  1. `--smoke-only --run-dir <dir>`:
     0-teacher-token end-to-end verification exercising MuJoCo, pi0.5, CallHead,
     visual wire format, RewindTree, VLA Return, and exact t=0 Strict Replay.
  2. `--run-round --run-dir <dir>`:
     Concurrent outer-loop trajectory collection with dynamic symptom-triggered
     reflective skill coaching until `target_clean` verified trajectories are banked.
  3. `--worker-seed <seed> --manifest <manifest.json>`:
     Isolated single-episode worker subprocess invoked by `--run-round`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    _re_env = os.environ.copy()
    _re_env["PYTHONHASHSEED"] = "0"
    os.execve(sys.executable, [sys.executable, *sys.argv], _re_env)

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autorescue import (  # noqa: E402
    AutoRescueService,
    InnerLoopStore,
    RoundManifest,
    StudentAdapterConfig,
)
from autorescue.core.linter import compute_codebase_sha256  # noqa: E402
from autorescue.core.rewind_tree import (  # noqa: E402
    VALID_SYMPTOM_TAGS,
    canonicalize_symptom_tag,
)
from autorescue.core.robot_control import _base_motion_disabled  # noqa: E402
from autorescue.core.sim_io import (  # noqa: E402
    configure_codex_proxy,
    ensure_initial_bundle,
    ensure_upstream_autodagger_on_path,
    require_numerical_environment,
    resolve_horizon_scaled_token_budget,
    resolve_horizon_scaled_wall_seconds,
    state_digest,
    strict_replay_from_t0,
    write_json_atomic,
    write_json_exclusive,
)
from autorescue.harness import build_autorescue_task_prompt  # noqa: E402
from autorescue.nodes.call_head import (  # noqa: E402
    run_call_head_from_t0,
)
from autorescue.outer.round_manifest import DEFAULT_TEACHER_MODEL  # noqa: E402
from autorescue.outer.wave_coach import (  # noqa: E402
    resolve_coach_run_dir,
    run_post_wave_coach,
)

CODEX_BIN = os.environ.get("AUTODAGGER_CODEX_BIN", "codex")
SAMPLING_SOURCES_DIR = Path(os.environ.get("AUTORESCUE_SOURCES_DIR", "runs/sources"))

DEFAULT_CANDIDATE_SEEDS: list[int] = list(range(0, 30))


def _is_local_port_open(port: int, timeout_s: float = 0.08) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False



def _resolve_worker_openpi_port(default_port: int, seed: int) -> int:
    """Use additional policy servers only when explicitly configured."""
    raw_ports = os.environ.get("AUTORESCUE_OPENPI_PORTS", "").strip()
    if raw_ports:
        cand_ports = [int(tok.strip()) for tok in raw_ports.split(",") if tok.strip()]
    else:
        cand_ports = [int(default_port)]
    if len(cand_ports) <= 1:
        return int(default_port)
    picked = int(cand_ports[int(seed) % len(cand_ports)])
    if picked == int(default_port):
        return picked
    return picked if _is_local_port_open(picked) else int(default_port)


def is_banked_clean_rescue(result: dict[str, Any]) -> bool:
    """Require task success and exact replay from the initial state."""
    if result.get("status") != "completed" or result.get("success") is not True:
        return False
    sr = result.get("strict_replay") or {}
    return bool(
        sr.get("strict_replay_passed") is True
        and sr.get("final_success") is True
        and sr.get("max_abs_diff") == 0.0
    )


def _resolve_worker_student_config(
    manifest: RoundManifest,
    seed: int,
) -> tuple[int, StudentAdapterConfig]:
    worker_openpi_port = _resolve_worker_openpi_port(manifest.openpi_port, seed)
    cfg = StudentAdapterConfig.from_manifest(manifest, openpi_port_override=worker_openpi_port)
    return worker_openpi_port, cfg


def run_smoke_zero_token(
    run_dir: Path,
    *,
    task: str = "TurnOffStove",
    seed: int = 4,
    progress_url: str = "none",
    openpi_port: int = 8765,
    student_config: StudentAdapterConfig | None = None,
    call_head_mode: str = "callhead12",
    callhead12_operating_point: str = "v18-grid-t95",
) -> dict[str, Any]:
    """Live 0-Teacher-Token end-to-end simulation, wire-format, & Post-Wave Specialist Coach candidate-verify smoke test."""
    require_numerical_environment()
    ensure_upstream_autodagger_on_path()
    from autodagger.codex_agent import compact_tool_output

    source_id = f"{task}_s{seed:03d}"
    src_dir = SAMPLING_SOURCES_DIR / source_id
    eff_student_cfg = student_config
    ensure_initial_bundle(src_dir, task=task, seed=int(seed))
    smoke_dir = run_dir / "_smoke_zero_token"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = smoke_dir / "codex_ws_check"
    ws_dir.mkdir(parents=True, exist_ok=True)

    backend, stage1 = run_call_head_from_t0(
        src_dir,
        smoke_dir / "call_head",
        task=task,
        progress_url="none" if call_head_mode == "callhead12" else progress_url,
        openpi_port=openpi_port,
        student_config=eff_student_cfg,
        seed=int(seed),
        episode_index=0,
        max_wake_step=16,
        max_student_steps=16,
        use_shared_callhead_cache=False,
        call_head_mode=call_head_mode,
        callhead12_operating_point=callhead12_operating_point,
    )
    try:
        store = InnerLoopStore(smoke_dir / "inner_loop")
        # Stage Post-Wave Specialist Coach candidate Rescue Skill + candidate Dispatch Hints prior to episode mount
        store.propose_skill_candidate(
            name="hold_five_chunks",
            source=(
                "def hold_five_chunks():\n"
                " for i in range(5):\n"
                "  nudge([0.0, 0.0, 0.0], gripper='open', steps=5)\n"
                " return gripper_state()['control_step']\n"
            ),
            description="Execute five 5-step stationary open-gripper chunks (25 steps).",
            task=task,
            proposed_after_wave=1,
            evidence_episodes=[f"{task}_s009"],
        )
        store.propose_dispatch_hints_candidate(
            task=task,
            bullets=[
                "[Rewind] After two failed attempts from the same anchor, pop via REWIND_TO instead of repeating REWIND_CURRENT.",
                "[Return] Hand back via execute_vla_return only when View 3 shows ENGAGED_CLOSE.",
            ],
            rationale="Smoke test verification of bounded Call/Rewind/Return Dispatch Hints slot.",
            proposed_after_wave=1,
            evidence_episodes=[f"{task}_s009"],
        )

        svc = AutoRescueService(
            backend,
            smoke_dir / "execution",
            task=task,
            seed=seed,
            stage1_info=stage1,
            inner_store=store,
            openpi_port=openpi_port,
            student_config=eff_student_cfg,
            progress_url=progress_url,
        )
        assert svc.skill_bundle["loaded_skill_names"] == ["hold_five_chunks"]
        assert svc.skill_bundle["loaded_dispatch_hints_status"] == "candidate"

        # 1. Verify upstream `codex_agent.compact_tool_output` extracts real PNG vision items!
        r_obs = svc.dispatch("branch_observation", {})
        assert r_obs["ok"] is True, f"branch_observation failed: {r_obs}"
        items_obs = compact_tool_output(r_obs, "branch_observation", ws_dir, 1)
        json_txt_obs = items_obs[0]["text"]
        img_items_obs = [it for it in items_obs[1:] if it.get("type") == "inputImage"]
        assert "data:image/png;base64," not in json_txt_obs, "Raw base64 leaked into JSON text!"
        assert len(json_txt_obs.encode("utf-8")) < 12_000, f"JSON text too large: {len(json_txt_obs)}"
        assert len(img_items_obs) == 4, f"Expected 4 vision images (filmstrip + 3 views), got {len(img_items_obs)}"

        # 2. Verify `observe_geometry` preserves observation digest & records probe cache
        r_geom = svc.dispatch("observe_geometry", {"camera": "left", "pixels": [[112, 112]]})
        assert r_geom["ok"] is True and len(r_geom["data"]["points"]) == 1
        items_geom = compact_tool_output(r_geom, "observe_geometry", ws_dir, 2)
        assert sum(1 for it in items_geom[1:] if it.get("type") == "inputImage") == 1

        # 3. Verify mounted Specialist Coach candidate skill + `assert_contact_window` inside `define_program` + `run_feedback_program`
        r_def = svc.dispatch(
            "define_program",
            {
                "name": "smoke_stage",
                "source": "result = {'step': hold_five_chunks(), 'assertion': assert_contact_window()}\n",
            },
        )
        assert r_def["ok"] is True and r_def["data"]["reused_inner_loop_skills"] == ["hold_five_chunks"]
        ver = r_def["data"]["version"]

        r_run = svc.dispatch("run_feedback_program", {"version": ver})
        assert r_run["ok"] is True and "tau_1" in r_run["data"]["available_substeps"], f"tau_1 missing: {r_run}"
        assert r_run["data"]["cleanliness"]["allow_commit_end"] is False, (
            f"Open-gripper SLIPPED_OR_AIR assertion should block COMMIT_END: {r_run['data']['cleanliness']}"
        )

        # 4. Verify Rewind Gate blocks running another program before `decide_rewind`
        r_gate = svc.dispatch("run_feedback_program", {"version": ver})
        assert r_gate["ok"] is False and "decide_rewind" in r_gate["error"]

        # 5. Slice cleanly at `tau_1` (+20 steps)
        r_sub = svc.dispatch(
            "decide_rewind",
            {"op": "COMMIT_SUBSTEP", "target_ref": "tau_1", "tag": "smoke_tau1"},
        )
        assert r_sub["ok"] is True and r_sub["data"]["active_anchor_id"] == "S_1"

        # 6. Verify 6D Return Card (Pure Objective Facts) + upstream vision extraction
        r_card = svc.dispatch("inspect_vla_return_card", {})
        assert (
            r_card["ok"] is True
            and "vla_4_predictions" in r_card["data"]
            and "readiness" not in r_card["data"]
        ), f"6D card failed: {r_card}"
        items_card = compact_tool_output(r_card, "inspect_vla_return_card", ws_dir, 3)
        assert sum(1 for it in items_card[1:] if it.get("type") == "inputImage") == 1

        # 7. Verify closed-loop VLA Return (`execute_vla_return`)
        r_ret = svc.dispatch("execute_vla_return", {"max_steps": 16})
        assert r_ret["ok"] is True, f"execute_vla_return failed: {r_ret}"

        summary = svc.save_artifacts()

        # 8. Fast pure-physics `t=0 Strict Replay` reusing compiled backend!
        with np.load(smoke_dir / "execution" / "trajectory.npz", allow_pickle=False) as saved:
            trace_ref = {name: saved[name].copy() for name in saved.files}
        if stage1.t0_snapshot is not None:
            sr = strict_replay_from_t0(
                None,
                trace_ref,
                backend=backend,
                t0_snapshot=stage1.t0_snapshot,
            )
        else:
            sr = strict_replay_from_t0(src_dir / "initial", trace_ref, backend=backend)
        assert sr["strict_replay_passed"] is True and sr["max_abs_diff"] == 0.0, f"Strict replay failed: {sr}"
    finally:
        backend.close()

    # 9. Verify Post-Wave Specialist Coach Adjudication + SHA-256 Playbook Freeze!
    adj = store.adjudicate_wave_candidates(
        task=task,
        wave_index=2,
        wave_results=[
            {
                "source_id": source_id,
                "seed": seed,
                "clean_banked": True,
                "skills_reused_in_ep": summary["skills_reused_in_ep"],
                "loaded_dispatch_hints_id": summary["loaded_dispatch_hints_id"],
            }
        ],
    )
    assert adj["promoted_skills"] == ["hold_five_chunks"], f"Skill promotion failed: {adj}"
    assert adj["promoted_dispatch_hints"] is not None, f"Dispatch hints promotion failed: {adj}"
    freeze_rec = store.freeze_playbook(task)
    verified_freeze = store.verify_frozen_integrity(task, expected_sha256=freeze_rec["playbook_sha256"])
    assert verified_freeze["frozen"] is True

    smoke_report = {
        "smoke_ok": True,
        "source_id": source_id,
        "wake_step": stage1.wake_step,
        "s0_step": summary["s0_step"],
        "exported_steps": summary["total_exported_steps"],
        "vision_json_bytes": len(json_txt_obs.encode("utf-8")),
        "vision_images_extracted": len(img_items_obs),
        "return_card_meta": {k: v for k, v in r_card["data"].items() if k != "content"},
        "strict_replay": sr,
        "coach_adjudication": adj,
        "frozen_playbook_sha256": freeze_rec["playbook_sha256"],
    }
    write_json_atomic(smoke_dir / "smoke_report.json", smoke_report)
    return smoke_report


def check_s0_fixed_base_reachability(
    backend: Any,
    s0_snapshot: dict[str, Any],
    *,
    max_ik_residual_m: float = 0.08,
) -> dict[str, bool]:
    """0-Token harness-side fixed-base IK reachability pre-screen at `S_0` (boolean-only, never exposed to Agent)."""
    import mujoco

    from autorescue.core.sim_io import restore_backend_state

    digest_before = state_digest(backend)
    env = backend.env
    sim = env.sim
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)

    target_pos: np.ndarray | None = None
    knob_attr = getattr(env, "knob", None)
    if isinstance(knob_attr, str) and knob_attr:
        for s_idx in range(model.nsite):
            s_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s_idx) or ""
            if knob_attr in s_name:
                target_pos = np.array(data.site_xpos[s_idx], dtype=np.float64, copy=True)
                break
        if target_pos is None:
            for b_idx in range(model.nbody):
                b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_idx) or ""
                if knob_attr in b_name:
                    target_pos = np.array(data.xpos[b_idx], dtype=np.float64, copy=True)
                    break
        if target_pos is None:
            for j_idx in range(model.njnt):
                j_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_idx) or ""
                if knob_attr in j_name:
                    target_pos = np.array(data.xpos[model.jnt_bodyid[j_idx]], dtype=np.float64, copy=True)
                    break
    elif hasattr(env, "obj_body_id") and isinstance(env.obj_body_id, dict) and "blender_lid" in env.obj_body_id:
        lid_bid = int(env.obj_body_id["blender_lid"])
        target_pos = np.array(data.xpos[lid_bid], dtype=np.float64, copy=True)

    if target_pos is None:
        return {"checked": False, "reachable": True}

    robot = env.robots[0]
    eef_site = int(robot.eef_site_id["right"])
    arm_ctrl = robot.composite_controller.part_controllers["right"]
    qpos_idx = np.asarray(arm_ctrl.qpos_index, dtype=np.int64)
    qvel_idx = np.asarray(arm_ctrl.qvel_index, dtype=np.int64)

    jnt_low = np.full(len(qpos_idx), -2.89, dtype=np.float64)
    jnt_high = np.full(len(qpos_idx), 2.89, dtype=np.float64)
    for k, qp_i in enumerate(qpos_idx):
        for j_id in range(model.njnt):
            if int(model.jnt_qposadr[j_id]) == int(qp_i) and int(model.jnt_limited[j_id]):
                jnt_low[k] = float(model.jnt_range[j_id, 0])
                jnt_high[k] = float(model.jnt_range[j_id, 1])
                break

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    damping = 1e-2
    eye3 = np.eye(3, dtype=np.float64)
    min_residual = float("inf")
    try:
        for _ in range(45):
            mujoco.mj_forward(model, data)
            eef_now = np.array(data.site_xpos[eef_site], dtype=np.float64, copy=True)
            err = target_pos - eef_now
            res = float(np.linalg.norm(err))
            if res < min_residual:
                min_residual = res
            if res <= max_ik_residual_m * 0.5:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, eef_site)
            j_arm = jacp[:, qvel_idx]
            dq = j_arm.T @ np.linalg.solve(
                j_arm @ j_arm.T + (damping ** 2) * eye3,
                np.clip(err, -0.08, 0.08),
            )
            q_new = np.clip(np.asarray(data.qpos[qpos_idx], dtype=np.float64) + dq, jnt_low, jnt_high)
            data.qpos[qpos_idx] = q_new
    finally:
        restore_backend_state(backend, s0_snapshot)
        if state_digest(backend) != digest_before:
            raise AssertionError("S_0 reachability pre-screen failed to restore bitwise state_digest")

    return {
        "checked": True,
        "reachable": bool(min_residual <= float(max_ik_residual_m)),
    }


VALID_STAGE_TAGS: frozenset[str] = frozenset(
    {"adaptive", "rerun_02"}
)


def _resolve_stage_paths(
    run_dir: Path,
    source_id: str,
    stage_tag: str,
) -> dict[str, Any]:
    if stage_tag not in VALID_STAGE_TAGS:
        raise ValueError(f"Invalid stage_tag {stage_tag!r}; expected one of {sorted(VALID_STAGE_TAGS)}")
    if stage_tag == "adaptive":
        return {
            "case_out": run_dir / "episodes" / source_id,
            "log_file": run_dir / "worker_logs" / f"{source_id}.log",
            "include_candidates": False,
            "include_episodic_lessons": False,
            "require_frozen": False,
        }
    return {
        "case_out": run_dir / "rerun_02" / source_id,
        "log_file": run_dir / "worker_logs" / f"rerun_02_{source_id}.log",
        "include_candidates": False,
        "include_episodic_lessons": False,
        "require_frozen": True,
    }


def _unique_banked_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return unique `Strict Replay`-banked episodes keyed by `source_id` (first banked wins)."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for r in results:
        if r.get("clean_banked") is not True:
            continue
        sid = str(r.get("source_id", ""))
        if sid and sid not in seen:
            seen.add(sid)
            unique.append(r)
    return unique


def run_single_worker_episode(
    manifest_path: Path,
    seed: int,
    wave_index: int = 1,
    *,
    stage_tag: str = "adaptive",
) -> dict[str, Any]:
    """Execute one isolated `AutoRescue v3` Teacher episode + `t=0 Strict Replay` check."""
    require_numerical_environment()
    proxy_info = configure_codex_proxy()
    from autorescue.core.codex_runner import run_autorescue_codex_agent as run_codex_agent

    manifest = RoundManifest.load(manifest_path)
    run_dir = manifest_path.parent
    source_id = f"{manifest.task}_s{seed:03d}"
    src_dir = SAMPLING_SOURCES_DIR / source_id
    stage_cfg = _resolve_stage_paths(run_dir, source_id, stage_tag)
    case_out: Path = stage_cfg["case_out"]

    if case_out.exists():
        res_file = case_out / "result.json"
        if res_file.is_file():
            prev = json.loads(res_file.read_text(encoding="utf-8"))
            if prev.get("status") in ("completed", "skipped_unreachable", "skipped_student_succeeded"):
                return prev
        shutil.rmtree(case_out)
    case_out.mkdir(parents=True, exist_ok=True)

    inner_store = InnerLoopStore(run_dir / "inner_loop")
    if stage_cfg["require_frozen"]:
        inner_store.verify_frozen_integrity(manifest.task)
    skill_hub_version = 0
    if manifest.skill_hub_dir and not stage_cfg["require_frozen"]:
        try:
            from autorescue.outer.skill_hub import SkillHub

            pull_res = SkillHub(manifest.skill_hub_dir).pull_into_store(
                inner_store, task=manifest.task
            )
            skill_hub_version = int(pull_res.get("hub_version", 0) or 0)
        except Exception:
            skill_hub_version = 0

    pre_skills_count = len(
        inner_store.resolve_active_skills(
            manifest.task, include_candidates=stage_cfg["include_candidates"]
        )
    )
    pre_lessons_count = (
        len(inner_store.retrieve_lessons(manifest.task, limit=50))
        if stage_cfg["include_episodic_lessons"]
        else 0
    )

    result: dict[str, Any] = {
        "source_id": source_id,
        "task": manifest.task,
        "seed": int(seed),
        "wave_index": int(wave_index),
        "stage_tag": str(stage_tag),
        "teacher_model": manifest.teacher_model,
        "reasoning_effort": manifest.reasoning_effort,
        "round_id": manifest.round_id,
        "status": "error",
        "teacher_started": False,
        "success": False,
        "clean_banked": False,
        "newly_banked_unique": False,
        "pre_existing_skills_loaded": pre_skills_count,
        "pre_existing_lessons_loaded": pre_lessons_count,
        "skill_hub_version": skill_hub_version,
        "proxy": proxy_info,
    }
    t0 = time.monotonic()
    backend = None
    svc = None
    try:
        worker_openpi_port, worker_student_cfg = _resolve_worker_student_config(manifest, seed)
        result["openpi_port"] = worker_openpi_port
        result["student_mode"] = worker_student_cfg.mode
        ensure_initial_bundle(src_dir, task=manifest.task, seed=int(seed))
        src_res_path = src_dir / "result.json"
        init_manifest_path = src_dir / "initial" / "manifest.json"
        src_gl = (
            str(
                (json.loads(init_manifest_path.read_text(encoding="utf-8")).get("numerical_environment") or {}).get(
                    "MUJOCO_GL", ""
                )
            ).lower()
            if init_manifest_path.is_file()
            else ""
        )
        active_gl = str(os.environ.get("MUJOCO_GL", "egl")).lower()
        if src_res_path.is_file() and (not src_gl or src_gl == active_gl):
            src_res = json.loads(src_res_path.read_text(encoding="utf-8"))
            if src_res.get("success") is True:
                result["status"] = "skipped_student_succeeded"
                result["stop_reason"] = "student_already_succeeded_t0"
                return result

        backend, stage1 = run_call_head_from_t0(
            src_dir,
            case_out / "call_head",
            task=manifest.task,
            progress_url="none" if manifest.call_head_mode == "callhead12" else manifest.progress_url,
            openpi_port=worker_openpi_port,
            student_config=worker_student_cfg,
            seed=int(seed),
            episode_index=0,
            split=manifest.split,
            max_wake_step=manifest.max_wake_step,
            max_student_steps=0 if manifest.call_head_mode == "callhead12" else 550,
            sentinel_cfg={
                "k_std_threshold": manifest.sentinel_k_std_threshold,
                "progress_cliff_drop": manifest.sentinel_cliff_drop,
            },
            call_head_mode=manifest.call_head_mode,
            callhead12_operating_point=manifest.callhead12_operating_point,
        )
        if stage1.student_self_succeeded:
            self_succ_src = case_out / "call_head" / "self_success_trajectory.npz"
            if self_succ_src.is_file():
                ss_dir = run_dir / "self_success_bank" / source_id
                ss_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self_succ_src, ss_dir / "trajectory.npz")
                write_json_atomic(
                    ss_dir / "autorescue_v3_summary.json",
                    {
                        "task": manifest.task,
                        "seed": int(seed),
                        "s0_step": 0,
                        "student_prefix_steps": int(stage1.wake_step),
                        "teacher_trunk_steps": 0,
                        "vla_handback_steps": 0,
                        "total_exported_steps": int(stage1.wake_step),
                    },
                )
            result["wake_step"] = stage1.wake_step
            result["status"] = "skipped_student_succeeded"
            result["stop_reason"] = "student_self_succeeded_live_egl"
            return result
        service_kwargs = dict(
            task=manifest.task,
            seed=seed,
            stage1_info=stage1,
            inner_store=inner_store,
            include_candidates=stage_cfg["include_candidates"],
            include_episodic_lessons=stage_cfg["include_episodic_lessons"],
            include_specialist_catalog=bool(manifest.include_specialist_catalog),
            enable_auto_root_backstep=bool(manifest.enable_auto_root_backstep),
            stage_tag=stage_tag,
            openpi_port=worker_openpi_port,
            student_config=worker_student_cfg,
            progress_url=manifest.progress_url,
            max_episode_steps=manifest.max_episode_steps,
            max_effective_tokens=manifest.max_effective_tokens,
            wall_seconds=manifest.wall_seconds,
            max_root_retries=manifest.max_root_retries,
            max_child_retries=manifest.max_child_retries,
            max_anchor_depth=manifest.max_anchor_depth,
            max_total_attempts=manifest.max_total_attempts,
            min_vla_return_keep_gain=manifest.min_vla_return_keep_gain,
            min_vla_return_keep_steps=manifest.min_vla_return_keep_steps,
            max_return_partial_recalls=manifest.max_return_partial_recalls,
            allow_sim_return_rollback=manifest.allow_sim_return_rollback,
            auto_probe_return=manifest.auto_probe_return,
            auto_probe_return_max_steps=manifest.auto_probe_return_max_steps,
            auto_probe_retain_partial_progress=manifest.auto_probe_retain_partial_progress,
            auto_probe_on_substep=manifest.auto_probe_on_substep,
            min_cleanliness_for_bank=manifest.min_cleanliness_for_bank,
            rescue_loss_weight=manifest.rescue_loss_weight,
            handback_transition_steps=manifest.handback_transition_steps,
        )
        svc = AutoRescueService(
            backend,
            case_out / "execution",
            **service_kwargs,
        )

        task_language = str(backend.observe().metadata["task_language"])
        if manifest.enable_s0_reachability_guard:
            s0_backend_snap = stage1.film_frames[stage1.default_frame_index]["full_snap"]["backend_snap"]
            reach_verdict = check_s0_fixed_base_reachability(
                backend,
                s0_backend_snap,
                max_ik_residual_m=manifest.max_ik_residual_m,
            )
            if reach_verdict.get("checked") and not reach_verdict.get("reachable", True):
                result["task_language"] = task_language
                result["wake_step"] = stage1.wake_step
                result["s0_step"] = stage1.default_s0_step
                result["status"] = "skipped_unreachable"
                result["stop_reason"] = "s0_arm_unreachable"
                return result

        prompt = build_autorescue_task_prompt(
            task_language,
            stage1,
            allow_sim_return_rollback=manifest.allow_sim_return_rollback,
            auto_probe_return=manifest.auto_probe_return,
            max_root_retries=manifest.max_root_retries,
            max_child_retries=manifest.max_child_retries,
            max_anchor_depth=manifest.max_anchor_depth,
            max_total_attempts=manifest.max_total_attempts,
        )
        write_json_exclusive(
            case_out / "request.json",
            {
                "source_id": source_id,
                "wave_index": wave_index,
                "stage_tag": stage_tag,
                "task_language": task_language,
                "prompt": prompt,
                "model": manifest.teacher_model,
                "reasoning_effort": manifest.reasoning_effort,
                "wake_step": stage1.wake_step,
                "wake_reasons": stage1.wake_reasons,
                "default_s0_step": stage1.default_s0_step,
                "film_summary": stage1.film_summary,
                "skill_sha256": svc.task_skill["sha256"],
                "playbook_sha256": svc.skill_bundle["playbook_sha256"],
                "playbook_frozen": svc.skill_bundle["playbook_frozen"],
                "loaded_skill_names": svc.skill_bundle["loaded_skill_names"],
                "loaded_candidate_skill_ids": svc.skill_bundle["loaded_candidate_skill_ids"],
                "loaded_dispatch_hints_id": svc.skill_bundle["loaded_dispatch_hints_id"],
                "loaded_dispatch_hints_status": svc.skill_bundle["loaded_dispatch_hints_status"],
                "pre_existing_lessons_loaded": svc.skill_bundle["episodic_lessons_loaded"],
            },
        )

        timed_out_error: str | None = None
        if svc.status == "succeeded":
            result["teacher_started"] = False
            result["teacher_wall_seconds"] = 0.0
            result["teacher_report"] = {
                "status": "solved_by_frozen_strategy",
                "agent_turns": 0,
                "service_calls": svc.calls,
                "native_calls": 0,
                "compactions": 0,
            }
        else:
            result["teacher_started"] = True

            t_teacher = time.monotonic()
            try:
                teacher_report = run_codex_agent(
                    svc,
                    model=manifest.teacher_model,
                    auth_mode="api_key",
                    codex=CODEX_BIN,
                    episode_id=None,
                    max_turns=manifest.max_turns,
                    reasoning_effort=manifest.reasoning_effort,
                    task_instructions=prompt,
                    compact_at=manifest.compact_at,
                    recall_handoff_tokens=manifest.recall_handoff_tokens,
                    recall_handoff_ctx_fraction=manifest.recall_handoff_ctx_fraction,
                    max_total_tokens=None,
                    timeout_seconds=manifest.wall_seconds,
                )
            except TimeoutError as exc:
                timed_out_error = str(exc)
                teacher_report = {
                    "status": "wall_clock_timeout",
                    "agent_turns": None,
                    "service_calls": None,
                    "native_calls": None,
                    "compactions": None,
                    "recall_thread_handoffs": None,
                }
            result["teacher_wall_seconds"] = round(time.monotonic() - t_teacher, 2)
            result["teacher_report"] = {
                "status": teacher_report.get("status"),
                "agent_turns": teacher_report.get("agent_turns"),
                "service_calls": teacher_report.get("service_calls"),
                "native_calls": teacher_report.get("native_calls"),
                "compactions": teacher_report.get("compactions"),
                "recall_thread_handoffs": teacher_report.get("recall_thread_handoffs"),
            }
        if timed_out_error is not None:
            result["timeout_note"] = timed_out_error
        if svc.status == "active":
            svc.status = "abandoned"

        v3_summary = svc.save_artifacts()
        result.update(v3_summary)
        result["task_language"] = task_language
        result["success"] = bool(svc.status == "succeeded")
        result["stop_reason"] = svc.observer.reason or (
            "wall_clock_timeout" if timed_out_error is not None else None
        )

        if result["success"]:
            # Fast pure-physics `t=0 Strict Replay` ONLY on succeeded episodes (reusing open backend -> ~3s)
            with np.load(case_out / "execution" / "trajectory.npz", allow_pickle=False) as saved:
                full_trace = {name: saved[name].copy() for name in saved.files}
            sr = strict_replay_from_t0(src_dir / "initial", full_trace, backend=backend)
        else:
            sr = {
                "strict_replay_passed": None,
                "skipped_reason": "episode_not_succeeded",
                "max_abs_diff": None,
                "final_success": False,
            }
        result["strict_replay"] = sr

        backend.close()
        backend = None

        if result["success"] and not (sr.get("strict_replay_passed") and sr.get("final_success")):
            result["success"] = False
            result["status_note"] = "strict_replay_or_final_success_failed"

        is_zero_token_init_timeout = (
            timed_out_error is not None
            and not result["success"]
            and int(result.get("effective_tokens") or 0) == 0
            and int(result.get("attempt_count") or 0) == 0
        )
        if is_zero_token_init_timeout:
            result["status"] = "error"
            result["stop_reason"] = "codex_init_timeout_zero_token"
            result["clean_banked"] = False
        else:
            result["status"] = "completed"
            result["clean_banked"] = is_banked_clean_rescue(result)

        # Bank into `clean_bank/` AT MOST ONCE per unique `source_id` (never overwrite/double-bank `1 -> 1` guards!)
        if result["clean_banked"]:
            bank_case_dir = run_dir / "clean_bank" / source_id
            already_banked = (bank_case_dir / "winning_trunk_sft.npz").is_file()
            if not already_banked:
                ep_card = svc.persist_verified_experience(v3_summary)
                result["persisted_episodic_card"] = ep_card
                bank_case_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("winning_trunk_sft.npz", "trajectory.npz", "autorescue_v3_summary.json"):
                    shutil.copy2(case_out / "execution" / fname, bank_case_dir / fname)
                shutil.copy2(
                    case_out / "call_head" / "call_head_5frame_filmstrip.png",
                    bank_case_dir / "call_head_5frame_filmstrip.png",
                )
                result["newly_banked_unique"] = True
            else:
                result["newly_banked_unique"] = False

        # Async PR to shared SkillHub if any probation skill originating from this task just promoted to cross_task
        if manifest.skill_hub_dir and not stage_cfg["require_frozen"]:
            try:
                from autorescue.outer.skill_hub import SkillHub

                hub = SkillHub(manifest.skill_hub_dir)
                for sk in inner_store.list_specialist_skills(manifest.task, include_retired=False):
                    if (
                        sk.get("status") == "promoted"
                        and sk.get("scope") == "cross_task"
                        and sk.get("origin_task") == manifest.task
                    ):
                        hub.submit_proposal(
                            {
                                "kind": "new_or_update_skill",
                                "source_task": manifest.task,
                                "proposal_id": f"{manifest.task}_{source_id}_{sk['name']}",
                                "skill": dict(sk),
                            }
                        )
            except Exception:
                pass
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        if backend is not None:
            backend.close()
        if svc is not None:
            result.setdefault("reported_tokens", svc.observer.total_tokens)
            result.setdefault("effective_tokens", svc.observer.effective_tokens)
            result.setdefault("uncached_input_tokens", svc.observer.uncached_input_tokens)
            result.setdefault("cached_input_tokens", svc.observer.cached_input_tokens)
            result.setdefault("output_tokens", svc.observer.output_tokens)
        result["total_wall_seconds"] = round(time.monotonic() - t0, 2)
        write_json_atomic(case_out / "result.json", result)
    return result


def _resolve_visible_egl_device_ids(env: dict[str, str]) -> list[str]:
    """Resolve EGL GPU device IDs strictly within explicitly visible GPUs (never touching unallocated GPUs)."""
    explicit = str(env.get("AUTORESCUE_EGL_DEVICES", "")).strip()
    if explicit:
        return [tok.strip() for tok in explicit.split(",") if tok.strip()]
    cuda_vis = str(env.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if cuda_vis:
        if cuda_vis.lower() in ("none", "-1"):
            return []
        ids = [tok.strip() for tok in cuda_vis.split(",") if tok.strip().isdigit()]
        if ids:
            return ids
    return [str(idx) for idx in range(8) if Path(f"/dev/nvidia{idx}").exists()]


def _spawn_worker_subprocess(
    manifest_path: Path,
    task: str,
    seed: int,
    wave_index: int,
    *,
    stage_tag: str = "adaptive",
) -> dict[str, Any]:
    run_dir = manifest_path.parent
    source_id = f"{task}_s{seed:03d}"
    stage_cfg = _resolve_stage_paths(run_dir, source_id, stage_tag)
    res_json: Path = stage_cfg["case_out"] / "result.json"
    if res_json.is_file():
        existing = json.loads(res_json.read_text(encoding="utf-8"))
        if existing.get("status") in ("completed", "skipped_unreachable", "skipped_student_succeeded"):
            return existing

    log_file: Path = stage_cfg["log_file"]
    log_file.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    egl_devs = _resolve_visible_egl_device_ids(child_env)
    if egl_devs and child_env.get("MUJOCO_GL", "egl") != "osmesa":
        child_env["MUJOCO_GL"] = "egl"
        child_env["PYOPENGL_PLATFORM"] = "egl"
        child_env.setdefault("MUJOCO_EGL_DEVICE_ID", egl_devs[int(seed) % len(egl_devs)])
    child_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    child_env.setdefault("OMP_NUM_THREADS", "1")
    child_env.setdefault("OPENBLAS_CORETYPE", "Haswell")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--manifest",
        str(manifest_path),
        "--worker-seed",
        str(seed),
        "--wave-index",
        str(wave_index),
        "--stage-tag",
        str(stage_tag),
    ]
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=child_env, check=False)
    if res_json.is_file():
        return json.loads(res_json.read_text(encoding="utf-8"))
    return {
        "source_id": source_id,
        "seed": seed,
        "wave_index": wave_index,
        "stage_tag": stage_tag,
        "status": f"worker_exit_{proc.returncode}",
        "success": False,
        "clean_banked": False,
        "newly_banked_unique": False,
    }


def _is_zero_token_init_timeout(row: dict[str, Any]) -> bool:
    """Return True if a row is an infrastructure 0-token Codex init timeout (excluded from Coach stats)."""
    if row.get("stop_reason") == "codex_init_timeout_zero_token":
        return True
    return bool(
        row.get("status") == "error"
        and not row.get("success")
        and int(row.get("effective_tokens") or 0) == 0
        and int(row.get("attempt_count") or 0) == 0
    )


def _extract_episode_symptoms(row: dict[str, Any]) -> list[str]:
    """Extract deduplicated canonical physical symptoms from an episode result dict (0-Token)."""
    if _is_zero_token_init_timeout(row):
        return []
    if row.get("status") in ("skipped_student_succeeded", "skipped_unreachable"):
        return []
    seen: list[str] = []
    # 1. Explicit pre-extracted list (if present or provided by tests)
    for sym in row.get("episode_symptoms") or []:
        tag = str(sym).strip()
        if tag in VALID_SYMPTOM_TAGS:
            canon = canonicalize_symptom_tag(tag)
            if canon not in seen:
                seen.append(canon)
    # 2. Native per-attempt telemetry populated by AutoRescueService.save_artifacts()
    for att in row.get("symptoms_by_attempt") or []:
        if not isinstance(att, dict):
            continue
        for sym in att.get("symptoms") or []:
            tag = str(sym).strip()
            if tag in VALID_SYMPTOM_TAGS:
                canon = canonicalize_symptom_tag(tag)
                if canon not in seen:
                    seen.append(canon)
    return seen


def _evaluate_symptom_coach_trigger(
    window_rows: list[dict[str, Any]],
    *,
    symptom_threshold: int = 3,
    triggers_used: int = 0,
    trigger_schedule: list[int] | tuple[int, ...] | None = None,
    cooldown_episodes: int = 0,
    remaining_capacity: int | None = None,
    min_remaining_capacity: int = 0,
    remaining_needed_clean: int | None = None,
    coach_tokens_so_far: int = 0,
    total_tokens_so_far: int = 0,
    max_coach_token_share: float | None = None,
    consecutive_no_gain: int = 0,
    max_consecutive_no_gain: int | None = None,
) -> dict[str, Any]:
    """Level-1 adaptive trigger supporting both classic symptom-cluster checks and dynamic pacing.

    When `trigger_schedule` is omitted (`None`), triggers once any canonical symptom repeats in
    >= `symptom_threshold` distinct failed or high-rewind (`rewind_ops >= 3`) episodes.
    When `trigger_schedule` is provided (e.g. `[5, 8, 12]`), applies progressive anomaly-window
    pacing + consecutive-failure fast path (`>= 3`), verification cooldown, tail & token-share
    guardrails, and marginal-gain circuit breaking.
    """
    eff_threshold = max(1, int(symptom_threshold))
    symptom_ep_counts: dict[str, int] = {}
    symptom_ep_seeds: dict[str, list[int]] = {}
    eligible_sids: set[str] = set()
    valid_completed = 0
    failed_count = 0
    high_rewind_count = 0
    trailing_consecutive_failures = 0

    for row in window_rows:
        if _is_zero_token_init_timeout(row):
            continue
        if row.get("status") != "completed":
            continue
        valid_completed += 1
        sid = str(row.get("source_id") or f"seed_{row.get('seed')}")
        is_failed = row.get("clean_banked") is not True and not (
            int(row.get("effective_tokens") or 0) == 0 and int(row.get("attempt_count") or 0) == 0
        )
        is_high_rewind = row.get("clean_banked") is True and int(row.get("rewind_ops_count") or 0) >= 3
        if is_failed:
            trailing_consecutive_failures += 1
        else:
            trailing_consecutive_failures = 0
        if not (is_failed or is_high_rewind):
            continue
        if sid in eligible_sids:
            continue
        eligible_sids.add(sid)
        if is_failed:
            failed_count += 1
        elif is_high_rewind:
            high_rewind_count += 1
        ep_syms = _extract_episode_symptoms(row)
        for sym in ep_syms:
            symptom_ep_counts[sym] = symptom_ep_counts.get(sym, 0) + 1
            if row.get("seed") is not None:
                symptom_ep_seeds.setdefault(sym, []).append(int(row["seed"]))

    dominant_symptom: str | None = None
    dominant_count = 0
    if symptom_ep_counts:
        dominant_symptom, dominant_count = max(
            symptom_ep_counts.items(),
            key=lambda kv: (kv[1], kv[0]),
        )

    anomaly_count = len(eligible_sids)
    block_reason: str | None = None
    if (
        max_consecutive_no_gain is not None
        and int(max_consecutive_no_gain) > 0
        and int(consecutive_no_gain) >= int(max_consecutive_no_gain)
    ):
        block_reason = f"marginal_gain_breaker({consecutive_no_gain}>={max_consecutive_no_gain})"
    elif int(triggers_used) > 0 and int(cooldown_episodes) > 0 and valid_completed < int(cooldown_episodes):
        block_reason = f"verification_cooldown({valid_completed}/{cooldown_episodes})"
    elif (
        remaining_capacity is not None
        and int(min_remaining_capacity) > 0
        and int(remaining_capacity) < int(min_remaining_capacity)
    ):
        block_reason = f"tail_remaining_capacity({remaining_capacity}<{min_remaining_capacity})"
    elif remaining_needed_clean is not None and int(remaining_needed_clean) <= 2:
        block_reason = f"tail_nearly_complete(needed={remaining_needed_clean}<=2)"
    elif (
        max_coach_token_share is not None
        and float(max_coach_token_share) > 0.0
        and int(total_tokens_so_far) > 0
        and (float(coach_tokens_so_far) / float(total_tokens_so_far)) > float(max_coach_token_share)
    ):
        share = float(coach_tokens_so_far) / float(total_tokens_so_far)
        block_reason = f"coach_token_share_cap({share:.3f}>{float(max_coach_token_share):.2f})"

    anomaly_threshold: int | None = None
    trigger_reason: str | None = None
    triggered = False
    if block_reason is None:
        if trigger_schedule:
            sched = [max(1, int(x)) for x in trigger_schedule]
            anomaly_threshold = sched[min(max(0, int(triggers_used)), len(sched) - 1)]
            if anomaly_count >= anomaly_threshold:
                triggered = True
                trigger_reason = f"anomaly_window({anomaly_count}>={anomaly_threshold})"
            elif trailing_consecutive_failures >= 3:
                triggered = True
                trigger_reason = f"consecutive_failures({trailing_consecutive_failures}>=3)"
        elif dominant_symptom is not None and dominant_count >= eff_threshold:
            triggered = True
            trigger_reason = f"symptom_cluster({dominant_symptom}:{dominant_count}>={eff_threshold})"

    return {
        "trigger": bool(triggered),
        "trigger_reason": trigger_reason,
        "block_reason": block_reason,
        "dominant_symptom": dominant_symptom if triggered else None,
        "dominant_symptom_count": int(dominant_count),
        "symptom_threshold": eff_threshold,
        "anomaly_count": anomaly_count,
        "anomaly_threshold": anomaly_threshold,
        "consecutive_failures": trailing_consecutive_failures,
        "symptom_episode_counts": dict(sorted(symptom_ep_counts.items())),
        "symptom_episode_seeds": {k: sorted(v) for k, v in sorted(symptom_ep_seeds.items())},
        "window_completed_count": valid_completed,
        "window_failed_count": failed_count,
        "window_high_rewind_count": high_rewind_count,
    }


def _safe_mean(vals: list[float]) -> float | None:
    return round(float(statistics.mean(vals)), 2) if vals else None


def _safe_median(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 2) if vals else None


def build_round_summary(
    manifest: RoundManifest,
    results: list[dict[str, Any]],
    run_dir: Path,
    *,
    wave_adjudications: dict[int, dict[str, Any]] | None = None,
    wave_coach_reports: dict[int, dict[str, Any]] | None = None,
    initial_playbook_sha256: str | None = None,
    adaptive_symptom_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stage_order = {
        "adaptive": 1,
        "rerun_02": 2,
    }
    ordered = sorted(
        results,
        key=lambda r: (
            stage_order.get(str(r.get("stage_tag", "adaptive")), 5),
            int(r.get("wave_index", 1)),
            int(r.get("seed", 0)),
        ),
    )
    unique_banked = _unique_banked_rows(ordered)
    unique_raw_succ_sids = {
        str(r["source_id"]) for r in ordered if r.get("success") is True and r.get("source_id")
    }
    unique_seeds_attempted = {
        int(r["seed"])
        for r in ordered
        if r.get("seed") is not None and r.get("status") != "skipped_student_succeeded"
    }
    adjs = wave_adjudications or {}
    coaches = wave_coach_reports or {}

    def wave_stats(w_idx: int) -> dict[str, Any]:
        w_rows = [r for r in ordered if int(r.get("wave_index", 1)) == w_idx]
        w_banked = [r for r in w_rows if r.get("clean_banked") is True]
        return {
            "wave_index": w_idx,
            "episodes_run": len(w_rows),
            "clean_banked": len(w_banked),
            "clean_rescue_rate": round(len(w_banked) / len(w_rows), 4) if w_rows else 0.0,
            "mean_effective_tokens_success": _safe_mean(
                [float(r.get("effective_tokens", 0)) for r in w_banked]
            ),
            "median_effective_tokens_success": _safe_median(
                [float(r.get("effective_tokens", 0)) for r in w_banked]
            ),
            "mean_wall_seconds_success": _safe_mean(
                [float(r.get("total_wall_seconds", 0.0)) for r in w_banked]
            ),
            "mean_attempts_success": _safe_mean(
                [float(r.get("attempt_count", 0)) for r in w_banked]
            ),
            "mean_exported_steps_success": _safe_mean(
                [
                    float(r.get("total_exported_steps", 0))
                    for r in w_banked
                    if r.get("total_exported_steps") is not None
                ]
            ),
            "skills_loaded_at_start": max(
                (int(r.get("pre_existing_skills_loaded", 0)) for r in w_rows), default=0
            ),
            "lessons_loaded_at_start": max(
                (int(r.get("pre_existing_lessons_loaded", 0)) for r in w_rows), default=0
            ),
            "skills_reused_episodes": sum(1 for r in w_rows if r.get("skills_reused_in_ep")),
            "coach_adjudication": adjs.get(w_idx),
            "post_wave_coach_proposal": (coaches[w_idx].get("proposal") if w_idx in coaches else None),
        }

    waves_present = sorted({int(r.get("wave_index", 1)) for r in ordered})
    inner_store = InnerLoopStore(run_dir / "inner_loop")
    promoted_hints = inner_store.resolve_active_dispatch_hints(
        manifest.task, include_candidates=False
    )
    freeze_info = inner_store.get_playbook_freeze_info(manifest.task)
    cb_status = inner_store.check_wrong_circuit_breaker(
        manifest.task,
        threshold=manifest.wrong_circuit_breaker_threshold,
        playbook_sha256=(freeze_info or {}).get("playbook_sha256"),
        stage_tags=("rerun_02",),
    )

    def _row_tok_breakdown(rec: Mapping[str, Any]) -> dict[str, int]:
        unc = int(rec.get("uncached_input_tokens", 0) or 0)
        cac = int(rec.get("cached_input_tokens", 0) or 0)
        out = int(rec.get("output_tokens", 0) or 0)
        eff = int(rec.get("effective_tokens", 0) or 0)
        if unc == 0 and cac == 0 and out == 0:
            ar = rec.get("agent_report")
            usage = (ar.get("usage") if isinstance(ar, dict) else None) or rec.get("usage")
            if isinstance(usage, dict):
                tot = usage.get("total") if isinstance(usage.get("total"), dict) else usage
                inp = int(tot.get("inputTokens") or tot.get("input_tokens") or tot.get("prompt_tokens") or 0)
                cac = int(tot.get("cachedInputTokens") or tot.get("cached_input_tokens") or 0)
                out = int(tot.get("outputTokens") or tot.get("output_tokens") or tot.get("completion_tokens") or 0)
                unc = max(0, inp - cac)
        return {
            "input_tokens": unc + cac,
            "uncached_input_tokens": unc,
            "cached_input_tokens": cac,
            "output_tokens": out,
            "effective_tokens": eff,
        }

    def _sum_tok_breakdowns(items: list[dict[str, int]]) -> dict[str, int]:
        return {
            "input_tokens": sum(x["input_tokens"] for x in items),
            "uncached_input_tokens": sum(x["uncached_input_tokens"] for x in items),
            "cached_input_tokens": sum(x["cached_input_tokens"] for x in items),
            "output_tokens": sum(x["output_tokens"] for x in items),
            "effective_tokens": sum(x["effective_tokens"] for x in items),
        }

    worker_tok_rows = [_row_tok_breakdown(r) for r in ordered]
    clean_tok_rows = [_row_tok_breakdown(r) for r in unique_banked]
    coach_tok_rows = [_row_tok_breakdown(c) for c in coaches.values() if isinstance(c, dict)]
    worker_tok_sum = _sum_tok_breakdowns(worker_tok_rows)
    clean_tok_sum = _sum_tok_breakdowns(clean_tok_rows)
    coach_tok_sum = _sum_tok_breakdowns(coach_tok_rows)
    all_tok_sum = _sum_tok_breakdowns([worker_tok_sum, coach_tok_sum])

    worker_tokens_all = worker_tok_sum["effective_tokens"]
    coach_tokens_all = coach_tok_sum["effective_tokens"]
    all_inclusive_tokens = worker_tokens_all + coach_tokens_all

    def _stage_stats(tag: str) -> dict[str, Any]:
        s_rows = [r for r in ordered if r.get("stage_tag") == tag]
        s_banked = [r for r in s_rows if r.get("clean_banked") is True]
        s_new_unique = [r for r in s_rows if r.get("newly_banked_unique") is True]
        return {
            "stage_tag": tag,
            "episodes_run": len(s_rows),
            "clean_banked": len(s_banked),
            "newly_banked_unique": len(s_new_unique),
            "clean_rescue_rate": round(len(s_banked) / len(s_rows), 4) if s_rows else 0.0,
            "effective_tokens": int(sum(int(r.get("effective_tokens", 0)) for r in s_rows)),
        }


    episode_table = [
        {
            "source_id": r["source_id"],
            "seed": r["seed"],
            "wave_index": r.get("wave_index", 1),
            "stage_tag": r.get("stage_tag", "adaptive"),
            "teacher_model": r.get("teacher_model", manifest.teacher_model),
            "task_language": r.get("task_language", ""),
            "status": r.get("status"),
            "success": bool(r.get("success")),
            "clean_banked": bool(r.get("clean_banked")),
            "newly_banked_unique": bool(r.get("newly_banked_unique", r.get("clean_banked", False))),
            "playbook_sha256": r.get("playbook_sha256", ""),
            "playbook_frozen": bool(r.get("playbook_frozen", False)),
            "wake_step": r.get("wake_step"),
            "s0_step": r.get("s0_step"),
            "selected_f_idx": r.get("selected_f_idx"),
            "anchor_chain": r.get("anchor_chain", []),
            "segment_kinds": r.get("segment_kinds", []),
            "student_prefix_steps": r.get("student_prefix_steps"),
            "teacher_trunk_steps": r.get("teacher_trunk_steps"),
            "vla_handback_steps": r.get("vla_handback_steps"),
            "total_exported_steps": r.get("total_exported_steps"),
            "action_jerk_rms": (r.get("trunk_cleanliness") or {}).get("action_jerk_rms"),
            "max_step_action_delta": (r.get("trunk_cleanliness") or {}).get("max_step_action_delta"),
            "boundary_max_action_jump": (r.get("trunk_cleanliness") or {}).get("boundary_max_action_jump"),
            "stationary_step_ratio": (r.get("trunk_cleanliness") or {}).get("stationary_step_ratio"),
            "gripper_toggles": (r.get("trunk_cleanliness") or {}).get("gripper_toggles"),
            "attempt_count": r.get("attempt_count", 0),
            "rewind_ops_count": r.get("rewind_ops_count", 0),
            "episode_symptoms": _extract_episode_symptoms(r),
            "substep_commits_count": r.get("substep_commits_count", 0),
            "return_inspections": r.get("return_inspections", 0),
            "return_executions": r.get("return_executions", 0),
            "return_succeeded": bool(r.get("return_succeeded", False)),
            "return_partial_recalls": r.get("return_partial_recalls", 0),
            "loaded_skills": r.get("loaded_skill_names", []),
            "loaded_dispatch_hints_status": r.get("loaded_dispatch_hints_status"),
            "skills_reused": r.get("skills_reused_in_ep", []),
            "playbook_health_reports": r.get("playbook_health_reports", []),
            "agent_turns": r.get("agent_turns", 0),
            "reported_tokens": r.get("reported_tokens", 0),
            "input_tokens": int(r.get("uncached_input_tokens", 0) or 0)
            + int(r.get("cached_input_tokens", 0) or 0),
            "uncached_input_tokens": int(r.get("uncached_input_tokens", 0) or 0),
            "cached_input_tokens": int(r.get("cached_input_tokens", 0) or 0),
            "output_tokens": int(r.get("output_tokens", 0) or 0),
            "effective_tokens": r.get("effective_tokens", 0),
            "total_wall_seconds": r.get("total_wall_seconds", 0.0),
            "strict_replay_passed": bool((r.get("strict_replay") or {}).get("strict_replay_passed")),
            "strict_replay_max_abs_diff": (r.get("strict_replay") or {}).get("max_abs_diff"),
        }
        for r in ordered
    ]

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "manifest": manifest.to_dict(),
        "manifest_sha256": manifest.sha256(),
        "totals": {
            "episodes_attempted": len(ordered),
            "unique_seeds_attempted": len(unique_seeds_attempted),
            "raw_rescued_count": len(unique_raw_succ_sids),
            "clean_banked_count": len(unique_banked),
            "target_clean_trajectories": manifest.target_clean_trajectories,
            "target_met": len(unique_banked) >= manifest.target_clean_trajectories,
            "clean_rescue_rate": (
                round(len(unique_banked) / len(unique_seeds_attempted), 4)
                if unique_seeds_attempted
                else 0.0
            ),
            "strict_replay_100pct_exact": all(
                (r.get("strict_replay") or {}).get("strict_replay_passed") is True
                and (r.get("strict_replay") or {}).get("max_abs_diff") == 0.0
                for r in unique_banked
            ),
            "mean_exported_steps_clean": _safe_mean(
                [
                    float(r["total_exported_steps"])
                    for r in unique_banked
                    if r.get("total_exported_steps") is not None
                ]
            ),
            "mean_teacher_steps_clean": _safe_mean(
                [
                    float(r["teacher_trunk_steps"])
                    for r in unique_banked
                    if r.get("teacher_trunk_steps") is not None
                ]
            ),
            "mean_vla_handback_steps_clean": _safe_mean(
                [
                    float(r["vla_handback_steps"])
                    for r in unique_banked
                    if r.get("vla_handback_steps") is not None
                ]
            ),
            "mean_action_jerk_rms_clean": _safe_mean(
                [
                    float((r.get("trunk_cleanliness") or {})["action_jerk_rms"])
                    for r in unique_banked
                    if (r.get("trunk_cleanliness") or {}).get("action_jerk_rms") is not None
                ]
            ),
            "mean_effective_tokens_per_clean_rescue": _safe_mean(
                [float(r.get("effective_tokens", 0)) for r in unique_banked]
            ),
            "total_effective_tokens_all_trials": worker_tokens_all,
            "coach_effective_tokens_total": coach_tokens_all,
            "all_inclusive_effective_tokens": all_inclusive_tokens,
            "all_inclusive_effective_tokens_per_banked_rescue": (
                round(all_inclusive_tokens / float(len(unique_banked)), 2)
                if unique_banked
                else None
            ),
            "token_accounting": {
                "worker_all": worker_tok_sum,
                "worker_clean_only": clean_tok_sum,
                "coach_all": coach_tok_sum,
                "all_inclusive": all_tok_sum,
            },
            "mean_wall_seconds_clean": _safe_mean(
                [float(r.get("total_wall_seconds", 0.0)) for r in unique_banked]
            ),
            "vla_return_completed_count": sum(1 for r in unique_banked if r.get("return_succeeded")),
            "multi_cycle_partial_recalls_total": sum(
                int(r.get("return_partial_recalls", 0)) for r in ordered
            ),
            "total_rewind_ops": sum(int(r.get("rewind_ops_count", 0)) for r in ordered),
            "total_substep_commits": sum(int(r.get("substep_commits_count", 0)) for r in ordered),
            "promoted_round_skills": [
                s["name"] for s in inner_store.list_skills(manifest.task, include_candidates=False)
            ],
            "promoted_dispatch_hints": (promoted_hints["bullets"] if promoted_hints else []),
            "frozen_playbook_sha256": (freeze_info or {}).get("playbook_sha256"),
            "circuit_breaker_tripped": bool(cb_status["tripped"]),
            "coach_ledger_events": len(inner_store.read_coach_ledger()),
            "recorded_episodic_lessons": len(
                inner_store.retrieve_lessons(manifest.task, limit=50)
            ),
        },
        **(
            {"adaptive_symptom_metrics": adaptive_symptom_metrics}
            if adaptive_symptom_metrics is not None
            else {}
        ),
        "wave_progression": [wave_stats(w) for w in waves_present],
        "banked_clean_source_ids": [r["source_id"] for r in unique_banked],
        "episodes": episode_table,
        "initial_playbook_sha256": initial_playbook_sha256,
        "stage_breakdown": {tag: _stage_stats(tag) for tag in sorted(VALID_STAGE_TAGS)},
    }


def _run_rolling_seed_pool(
    *,
    manifest_path: Path,
    manifest: RoundManifest,
    run_dir: Path,
    inner_store: InnerLoopStore,
    pool_seeds: list[int],
    wave_index: int,
    stage_tag: str,
    max_workers: int,
    all_results: list[dict[str, Any]],
    wave_adjudications: dict[int, dict[str, Any]],
    wave_coach_reports: dict[int, dict[str, Any]],
    initial_playbook_sha256: str | None = None,
    frozen_playbook_sha256: str | None = None,
    stop_submit_predicate: Callable[[list[dict[str, Any]]], bool] | None = None,
    adaptive_symptom_metrics: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Sliding-window asynchronous worker pool eliminating batch-wave straggler stalls."""
    stage_rows: list[dict[str, Any]] = []
    cursor = 0
    cb_status: dict[str, Any] = {"tripped": False, "wrong_episodes": []}
    if stage_tag in ("rerun_02",) and frozen_playbook_sha256:
        cb_status = inner_store.check_wrong_circuit_breaker(
            manifest.task,
            threshold=manifest.wrong_circuit_breaker_threshold,
            playbook_sha256=frozen_playbook_sha256,
            stage_tags=("rerun_02",),
        )
    if not pool_seeds or cb_status["tripped"]:
        return stage_rows, 0, cb_status

    workers_n = max(1, min(int(max_workers), len(pool_seeds)))
    with ThreadPoolExecutor(max_workers=workers_n) as pool:
        in_flight: dict[Future[dict[str, Any]], int] = {}

        def _can_submit_more() -> bool:
            if cursor >= len(pool_seeds) or cb_status["tripped"]:
                return False
            if stop_submit_predicate is not None and stop_submit_predicate(stage_rows):
                return False
            in_flight_n = len(in_flight)
            if in_flight_n >= workers_n:
                return False
            unique_banked = len(_unique_banked_rows(all_results))
            if unique_banked >= manifest.target_clean_trajectories:
                return False
            consumed = sum(1 for r in all_results if r.get("teacher_started") is True)
            if consumed + in_flight_n >= manifest.max_trial_budget:
                return False
            needed = manifest.target_clean_trajectories - unique_banked
            if in_flight_n >= needed + 1:
                return False
            return True

        while True:
            newly_launched: list[int] = []
            while _can_submit_more():
                s = pool_seeds[cursor]
                cursor += 1
                fut = pool.submit(
                    _spawn_worker_subprocess,
                    manifest_path,
                    manifest.task,
                    s,
                    wave_index,
                    stage_tag=stage_tag,
                )
                in_flight[fut] = s
                newly_launched.append(s)
            if newly_launched:
                if stage_tag == "adaptive":
                    print(
                        f"[AutoRescue Adaptive | W{wave_index}] task={manifest.task} seeds={newly_launched} "
                        f"(in_flight={len(in_flight)})",
                        flush=True,
                    )
                else:
                    print(
                        f"[CoEvoDAgger | Retry] seeds={newly_launched} "
                        f"(in_flight={len(in_flight)})",
                        flush=True,
                    )
            if not in_flight:
                break

            done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in sorted(done, key=lambda f: in_flight[f]):
                s = in_flight.pop(fut)
                res = fut.result()
                stage_rows.append(res)
                all_results.append(res)
                cur_banked = len(_unique_banked_rows(all_results))
                print(
                    f"[{stage_tag} | W{wave_index}] {manifest.task}_s{s:03d} -> status={res.get('status')} "
                    f"clean_banked={res.get('clean_banked')} newly_unique={res.get('newly_banked_unique')} "
                    f"steps={res.get('total_exported_steps')} eff_tok={res.get('effective_tokens')} "
                    f"wall={res.get('total_wall_seconds')}s "
                    f"(Unique Banked: {cur_banked}/{manifest.target_clean_trajectories}, in_flight={len(in_flight)})",
                    flush=True,
                )
                write_json_atomic(
                    run_dir / "round_progress.json",
                    build_round_summary(
                        manifest,
                        all_results,
                        run_dir,
                        wave_adjudications=wave_adjudications,
                        wave_coach_reports=wave_coach_reports,
                        initial_playbook_sha256=initial_playbook_sha256,
                        adaptive_symptom_metrics=adaptive_symptom_metrics,
                    ),
                )

            if stage_tag in ("rerun_02",) and frozen_playbook_sha256:
                cb_status = inner_store.check_wrong_circuit_breaker(
                    manifest.task,
                    threshold=manifest.wrong_circuit_breaker_threshold,
                    playbook_sha256=frozen_playbook_sha256,
                    stage_tags=("rerun_02",),
                )
                if cb_status["tripped"]:
                    print(
                        f"[CoEvoDAgger | Pausing retries] wrong_episodes={cb_status['wrong_episodes']}",
                        flush=True,
                    )

    return stage_rows, cursor, cb_status



def _run_adaptive_symptom_pipeline(
    *,
    manifest_path: Path,
    manifest: RoundManifest,
    run_dir: Path,
    inner_store: InnerLoopStore,
    coach_session_runner: Any = None,
    parallel_workers_override: int | None = None,
) -> dict[str, Any]:
    """Execute the unified `Adaptive Symptom-Clustered` pipeline (Level 0 -> Level 1 Specialist Coach -> Level 2 signal).

    - Launches concurrent rolling episodes immediately (NO hardcoded 10-episode wait).
    - Fires Level-1 `Specialist Coach` as soon as any single physical symptom repeats across
      >= `manifest.symptom_trigger_threshold` distinct failed or high-rewind episodes, resets the
      window counter, and continues concurrent collection (up to `manifest.max_coach_triggers_per_round`).
    - Smooth tasks with no recurring symptom cluster incur 0 Coach triggers.
    - If new specialist skills/playbook updates land and target is not yet met, reruns earlier failed
      seeds after the skill library changes.
    """
    eff_workers = max(
        1,
        int(parallel_workers_override if parallel_workers_override is not None else manifest.parallel_workers),
    )
    (run_dir / "rerun_02").mkdir(exist_ok=True)

    if manifest.prior_playbook_store_dir:
        inner_store.begin_new_student_generation(
            manifest.task,
            new_student_policy_version=manifest.student_policy_version,
            prior_store_dir=manifest.prior_playbook_store_dir,
        )
    if manifest.skill_hub_dir:
        from autorescue.outer.skill_hub import SkillHub

        SkillHub(manifest.skill_hub_dir).pull_into_store(inner_store, task=manifest.task)

    candidates = list(dict.fromkeys(int(s) for s in manifest.candidate_seeds))
    all_results: list[dict[str, Any]] = []
    wave_adjudications: dict[int, dict[str, Any]] = {}
    wave_coach_reports: dict[int, dict[str, Any]] = {}
    trigger_events: list[dict[str, Any]] = []

    state_file = run_dir / "coach_runs" / "adaptive_state.json"
    saved_state = (
        json.loads(state_file.read_text(encoding="utf-8"))
        if state_file.is_file()
        else None
    )
    initial_playbook_sha256: str = (
        str(saved_state["initial_playbook_sha256"])
        if saved_state and "initial_playbook_sha256" in saved_state
        else inner_store.compute_playbook_sha256(manifest.task, include_candidates=False)
    )
    initial_specialist_sig: list[list[str]] = (
        list(saved_state["initial_specialist_sig"])
        if saved_state and "initial_specialist_sig" in saved_state
        else sorted(
            [str(s.get("name", "")), str(s.get("sha256", ""))]
            for s in inner_store.list_specialist_skills(manifest.task, include_retired=False)
        )
    )

    persisted_gain_history: dict[str, dict[str, Any]] = (
        {
            str(k): dict(v)
            for k, v in (saved_state.get("trigger_gain_history") or {}).items()
            if isinstance(v, dict)
        }
        if saved_state
        else {}
    )

    cand_cursor = 0
    triggers_used = 0
    consecutive_no_gain_l1 = 0
    last_trigger_meta: dict[str, Any] | None = None
    wave_index = 1
    cb_status: dict[str, Any] = {"tripped": False, "wrong_episodes": []}

    def _persist_adaptive_state() -> None:
        write_json_atomic(
            state_file,
            {
                "initial_playbook_sha256": initial_playbook_sha256,
                "initial_specialist_sig": initial_specialist_sig,
                "triggers_used": triggers_used,
                "consecutive_no_gain_l1": consecutive_no_gain_l1,
                "trigger_gain_history": persisted_gain_history,
                "trigger_events": trigger_events,
            },
        )

    def _snapshot_skill_advances() -> dict[str, int]:
        return {
            str(s.get("name", "")): int((s.get("stats") or {}).get("stage_advances", 0) or 0)
            for s in inner_store.list_specialist_skills(manifest.task, include_retired=False)
        }

    def _window_clean_rate(rows: list[dict[str, Any]]) -> tuple[int, int, float]:
        comp = [r for r in rows if r.get("status") == "completed" and not _is_zero_token_init_timeout(r)]
        banked = sum(1 for r in comp if r.get("clean_banked") is True)
        return len(comp), banked, (banked / float(len(comp))) if comp else 0.0

    def _assess_last_trigger_gain(post_rows: list[dict[str, Any]]) -> bool | None:
        nonlocal consecutive_no_gain_l1, last_trigger_meta
        if last_trigger_meta is None:
            return None
        n_comp, n_banked, post_rate = _window_clean_rate(post_rows)
        if n_comp == 0:
            return None
        trig_key = str(last_trigger_meta.get("trigger_index", ""))
        prev_persisted = persisted_gain_history.get(trig_key) or {}
        if last_trigger_meta.get("replayed") and isinstance(prev_persisted.get("measured_gain"), bool):
            # Resume replay safety: do NOT recompute `cur_adv > pre_adv` against post-hoc mutated `skills.json`!
            gained = bool(prev_persisted["measured_gain"])
        else:
            prev_rate = float(last_trigger_meta.get("baseline_clean_rate", 0.0))
            touched = set(last_trigger_meta.get("touched_skills") or [])
            pre_adv = dict(last_trigger_meta.get("pre_skill_advances") or {})
            cur_adv = _snapshot_skill_advances()
            skill_advanced = any(cur_adv.get(nm, 0) > int(pre_adv.get(nm, 0)) for nm in touched)
            rate_improved = (post_rate >= prev_rate + 0.05) or (prev_rate == 0.0 and n_banked > 0)
            had_change = not bool(last_trigger_meta.get("no_change", False))
            gained = bool(had_change and (rate_improved or skill_advanced))
        if gained:
            consecutive_no_gain_l1 = 0
            # Verified post-cooldown gain -> submit Coach trigger refinements to shared SkillHub!
            if manifest.skill_hub_dir and not last_trigger_meta.get("replayed"):
                try:
                    from autorescue.outer.skill_hub import SkillHub

                    hub = SkillHub(manifest.skill_hub_dir)
                    for rf in last_trigger_meta.get("refined_triggers") or []:
                        if isinstance(rf, dict) and rf.get("name"):
                            hub.submit_proposal(
                                {
                                    "kind": "trigger_refinement",
                                    "proposal_id": f"{manifest.task}_t{trig_key}_rf_{rf['name']}",
                                    "name": rf["name"],
                                    "source_task": manifest.task,
                                    "rationale": f"Verified post-cooldown gain on {manifest.task} (trigger #{trig_key})",
                                    "use_when": rf.get("use_when"),
                                    "avoid_when": rf.get("avoid_when"),
                                    "preconditions": rf.get("preconditions"),
                                    "trigger_symptoms": rf.get("trigger_symptoms"),
                                    "verified_gain": True,
                                }
                            )
                except Exception:
                    pass
        else:
            consecutive_no_gain_l1 += 1
        last_trigger_meta["post_window_completed"] = n_comp
        last_trigger_meta["post_window_clean_rate"] = round(post_rate, 4)
        last_trigger_meta["measured_gain"] = gained
        if trig_key:
            persisted_gain_history[trig_key] = {
                **prev_persisted,
                "pre_skill_advances": dict(last_trigger_meta.get("pre_skill_advances") or {}),
                "touched_skills": list(last_trigger_meta.get("touched_skills") or []),
                "baseline_clean_rate": round(float(last_trigger_meta.get("baseline_clean_rate", 0.0)), 4),
                "post_window_completed": n_comp,
                "post_window_clean_rate": round(post_rate, 4),
                "measured_gain": gained,
            }
            _persist_adaptive_state()
        last_trigger_meta = None
        return gained

    def _build_adaptive_metrics() -> dict[str, Any]:
        return {
            "pipeline_mode": "adaptive_symptom",
            "symptom_trigger_threshold": int(manifest.symptom_trigger_threshold),
            "max_coach_triggers_per_round": (
                int(manifest.max_coach_triggers_per_round)
                if manifest.max_coach_triggers_per_round is not None
                else None
            ),
            "adaptive_trigger_schedule": list(manifest.adaptive_trigger_schedule),
            "adaptive_cooldown_episodes": int(manifest.adaptive_cooldown_episodes),
            "triggers_used": int(triggers_used),
            "consecutive_no_gain_l1": int(consecutive_no_gain_l1),
            "trigger_events": list(trigger_events),
        }

    def _eval_dynamic_trigger(rows: list[dict[str, Any]], *, eff_no_gain: int | None = None) -> dict[str, Any]:
        consumed_now = sum(1 for r in all_results if r.get("teacher_started") is True)
        remaining_trials = max(0, int(manifest.max_trial_budget) - consumed_now)
        unique_now = len(_unique_banked_rows(all_results))
        remaining_needed = int(manifest.target_clean_trajectories) - unique_now
        worker_tok = sum(int(r.get("effective_tokens") or 0) for r in all_results)
        coach_tok = sum(int(c.get("effective_tokens") or 0) for c in wave_coach_reports.values())
        return _evaluate_symptom_coach_trigger(
            rows,
            symptom_threshold=int(manifest.symptom_trigger_threshold),
            triggers_used=triggers_used,
            trigger_schedule=list(manifest.adaptive_trigger_schedule or []),
            cooldown_episodes=int(manifest.adaptive_cooldown_episodes),
            remaining_capacity=remaining_trials,
            min_remaining_capacity=int(manifest.adaptive_min_remaining_capacity),
            remaining_needed_clean=remaining_needed,
            coach_tokens_so_far=coach_tok,
            total_tokens_so_far=worker_tok + coach_tok,
            max_coach_token_share=float(manifest.adaptive_max_coach_token_share),
            consecutive_no_gain=(consecutive_no_gain_l1 if eff_no_gain is None else int(eff_no_gain)),
            max_consecutive_no_gain=int(manifest.adaptive_max_consecutive_no_gain),
        )

    while cand_cursor < len(candidates):
        if len(_unique_banked_rows(all_results)) >= manifest.target_clean_trajectories:
            break
        consumed = sum(1 for r in all_results if r.get("teacher_started") is True)
        if consumed >= manifest.max_trial_budget:
            break

        under_trigger_cap = (
            manifest.max_coach_triggers_per_round is None
            or triggers_used < int(manifest.max_coach_triggers_per_round)
        )
        can_trigger_coach = (
            bool(manifest.enable_wave_coach)
            and under_trigger_cap
            and consecutive_no_gain_l1 < int(manifest.adaptive_max_consecutive_no_gain)
        )

        def _stop_on_symptom(
            rows: list[dict[str, Any]],
            *,
            _enabled: bool = can_trigger_coach,
        ) -> bool:
            if not _enabled:
                return False
            return bool(_eval_dynamic_trigger(rows)["trigger"])

        wave_rows, used_count, cb_status = _run_rolling_seed_pool(
            manifest_path=manifest_path,
            manifest=manifest,
            run_dir=run_dir,
            inner_store=inner_store,
            pool_seeds=candidates[cand_cursor:],
            wave_index=wave_index,
            stage_tag="adaptive",
            max_workers=eff_workers,
            all_results=all_results,
            wave_adjudications=wave_adjudications,
            wave_coach_reports=wave_coach_reports,
            initial_playbook_sha256=initial_playbook_sha256,
            stop_submit_predicate=_stop_on_symptom,
            adaptive_symptom_metrics=_build_adaptive_metrics(),
        )
        cand_cursor += used_count
        if used_count == 0:
            break

        # Measure real marginal gain of previous L1 trigger over this verification window before deciding next trigger
        if last_trigger_meta is not None:
            _assess_last_trigger_gain(wave_rows)

        trig = _eval_dynamic_trigger(wave_rows)
        consumed_now = sum(1 for r in all_results if r.get("teacher_started") is True)
        unique_now = len(_unique_banked_rows(all_results))
        if (
            trig["trigger"]
            and can_trigger_coach
            and consecutive_no_gain_l1 < int(manifest.adaptive_max_consecutive_no_gain)
            and unique_now < manifest.target_clean_trajectories
            and consumed_now < manifest.max_trial_budget
        ):
            trigger_idx = triggers_used + 1
            _, _, baseline_rate = _window_clean_rate(wave_rows)
            pre_adv_snapshot = _snapshot_skill_advances()
            if coach_session_runner is None:
                configure_codex_proxy()
            coach_report_file = resolve_coach_run_dir(run_dir, trigger_idx, layout="adaptive") / "coach_report.json"
            replayed_coach = coach_report_file.is_file()
            trig_key = str(trigger_idx)
            if replayed_coach and isinstance((persisted_gain_history.get(trig_key) or {}).get("pre_skill_advances"), dict):
                pre_adv_snapshot = dict(persisted_gain_history[trig_key]["pre_skill_advances"])
            if replayed_coach:
                coach_out = json.loads(coach_report_file.read_text(encoding="utf-8"))
            else:
                if inner_store.is_playbook_frozen(manifest.task):
                    inner_store.unfreeze_playbook_for_repair(
                        manifest.task,
                        reason=f"adaptive_symptom_trigger_{trigger_idx}_{trig['dominant_symptom'] or trig['trigger_reason']}",
                    )
                print(
                    f"[AutoRescue Adaptive | Level-1 Coach #{trigger_idx}] Triggered by {trig['trigger_reason']} "
                    f"(dominant_symptom={trig['dominant_symptom']}, anomalies={trig['anomaly_count']}, "
                    f"consec_fail={trig['consecutive_failures']}) across {trig['window_completed_count']} completed window episodes...",
                    flush=True,
                )
                coach_out = run_post_wave_coach(
                    run_dir=run_dir,
                    inner_store=inner_store,
                    task=manifest.task,
                    wave_index=trigger_idx,
                    wave_results=wave_rows,
                    model=manifest.teacher_model,
                    student_policy_version=manifest.student_policy_version,
                    codex_bin=CODEX_BIN,
                    reasoning_effort=manifest.reasoning_effort,
                    max_calls=manifest.coach_max_calls,
                    timeout_seconds=manifest.coach_timeout_seconds,
                    specialist_mode=bool(manifest.specialist_coach_mode),
                    require_skill_when_empty=(bool(manifest.require_skill_when_empty) and coach_session_runner is None),
                    session_runner=coach_session_runner,
                    coach_layout="adaptive",
                )
            wave_coach_reports[trigger_idx] = coach_out
            triggers_used += 1
            prop_d = coach_out.get("proposal") or {}
            touched_skills = [
                str(x.get("name")) if isinstance(x, dict) else str(x)
                for x in (
                    list(prop_d.get("registered_specialist_skills") or [])
                    + list(prop_d.get("refined_specialist_triggers") or [])
                    + list(prop_d.get("specialist_skills") or [])
                )
                if (isinstance(x, dict) and x.get("name")) or (isinstance(x, str) and x)
            ]
            last_trigger_meta = {
                "trigger_index": trigger_idx,
                "baseline_clean_rate": baseline_rate,
                "no_change": bool(prop_d.get("no_change", False)) and not touched_skills,
                "touched_skills": touched_skills,
                "refined_triggers": list(prop_d.get("refined_specialist_triggers") or []),
                "pre_skill_advances": pre_adv_snapshot,
                "replayed": replayed_coach,
            }
            if last_trigger_meta["no_change"]:
                consecutive_no_gain_l1 += 1
                persisted_gain_history[trig_key] = {
                    "pre_skill_advances": pre_adv_snapshot,
                    "touched_skills": touched_skills,
                    "baseline_clean_rate": round(baseline_rate, 4),
                    "measured_gain": False,
                    "no_change": True,
                }
                last_trigger_meta = None
            elif trig_key not in persisted_gain_history:
                persisted_gain_history[trig_key] = {
                    "pre_skill_advances": pre_adv_snapshot,
                    "touched_skills": touched_skills,
                    "baseline_clean_rate": round(baseline_rate, 4),
                }
            trigger_events.append(
                {
                    "trigger_index": trigger_idx,
                    "wave_index": wave_index,
                    "trigger_reason": trig["trigger_reason"],
                    "dominant_symptom": trig["dominant_symptom"],
                    "dominant_symptom_count": trig["dominant_symptom_count"],
                    "anomaly_count": trig["anomaly_count"],
                    "anomaly_threshold": trig["anomaly_threshold"],
                    "consecutive_failures": trig["consecutive_failures"],
                    "symptom_episode_counts": trig["symptom_episode_counts"],
                    "symptom_episode_seeds": trig["symptom_episode_seeds"],
                    "window_completed_count": trig["window_completed_count"],
                    "window_failed_count": trig["window_failed_count"],
                    "window_high_rewind_count": trig["window_high_rewind_count"],
                    "window_seeds": [int(r["seed"]) for r in wave_rows if r.get("seed") is not None],
                }
            )
            _persist_adaptive_state()
            wave_index += 1
            continue
        break

    # Optional end-of-round failed-seed rerun (`rerun_02`) when new specialist skills/playbook updates landed
    post_playbook_sha = inner_store.compute_playbook_sha256(manifest.task, include_candidates=False)
    post_specialist_sig = sorted(
        [str(s.get("name", "")), str(s.get("sha256", ""))]
        for s in inner_store.list_specialist_skills(manifest.task, include_retired=False)
    )
    playbook_changed = (
        post_playbook_sha != initial_playbook_sha256
        or post_specialist_sig != initial_specialist_sig
    )
    if (
        manifest.enable_failed_seed_retry
        and playbook_changed
        and not cb_status["tripped"]
        and len(_unique_banked_rows(all_results)) < manifest.target_clean_trajectories
        and sum(1 for r in all_results if r.get("teacher_started") is True) < manifest.max_trial_budget
    ):
        freeze_rec = (
            inner_store.verify_frozen_integrity(manifest.task)
            if inner_store.is_playbook_frozen(manifest.task)
            else inner_store.freeze_playbook(
                manifest.task,
                student_policy_version=manifest.student_policy_version,
            )
        )
        already_banked_sids = {r["source_id"] for r in _unique_banked_rows(all_results)}
        rerun_pool: list[int] = []
        seen_rerun: set[int] = set()
        for r in all_results:
            if (
                r.get("status") == "completed"
                and r.get("source_id") not in already_banked_sids
                and r.get("seed") is not None
                and int(r["seed"]) not in seen_rerun
            ):
                seen_rerun.add(int(r["seed"]))
                rerun_pool.append(int(r["seed"]))
        if rerun_pool:
            _, _, cb_status = _run_rolling_seed_pool(
                manifest_path=manifest_path,
                manifest=manifest,
                run_dir=run_dir,
                inner_store=inner_store,
                pool_seeds=rerun_pool,
                wave_index=wave_index + 1,
                stage_tag="rerun_02",
                max_workers=eff_workers,
                all_results=all_results,
                wave_adjudications=wave_adjudications,
                wave_coach_reports=wave_coach_reports,
                initial_playbook_sha256=initial_playbook_sha256,
                frozen_playbook_sha256=freeze_rec["playbook_sha256"],
                adaptive_symptom_metrics=_build_adaptive_metrics(),
            )

    adaptive_metrics = _build_adaptive_metrics()
    write_json_atomic(
        state_file,
        {
            "initial_playbook_sha256": initial_playbook_sha256,
            "initial_specialist_sig": initial_specialist_sig,
            "triggers_used": triggers_used,
            "trigger_events": trigger_events,
        },
    )
    final_summary = build_round_summary(
        manifest,
        all_results,
        run_dir,
        wave_adjudications=wave_adjudications,
        wave_coach_reports=wave_coach_reports,
        initial_playbook_sha256=initial_playbook_sha256,
        adaptive_symptom_metrics=adaptive_metrics,
    )
    write_json_atomic(run_dir / "round_summary.json", final_summary)
    print(
        f"[AutoRescue Adaptive] Round complete: unique_banked={final_summary['totals']['clean_banked_count']}/"
        f"{manifest.target_clean_trajectories} across {final_summary['totals']['episodes_attempted']} trials "
        f"(coach_triggers={triggers_used}).",
        flush=True,
    )
    return final_summary


@contextlib.contextmanager
def _run_dir_exclusive_lock(run_dir: Path) -> Iterator[Path]:
    """Acquire a non-blocking exclusive POSIX flock on `<run_dir>/.round.lock`.

    Prevents two concurrent `--run-round` processes from targeting the same `run_dir`
    and colliding on `episodes/<ep>/request.json`. Subprocess `--worker-seed` workers
    do not acquire this outer round lock.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".round.lock"
    try:
        import fcntl
    except ImportError:
        yield lock_path
        return
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.seek(0)
            holder = handle.read().strip() or "unknown"
            raise RuntimeError(
                f"Another AutoRescue round process already holds lock on {lock_path} ({holder}); "
                "refusing concurrent write to the same run_dir."
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} started={datetime.now(UTC).isoformat()}\n")
        handle.flush()
        yield lock_path
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def run_outer_collection_round(
    run_dir: Path,
    *,
    task: str = "TurnOffStove",
    partition: str = "Train-Dev",
    target_clean: int = 10,
    max_trials: int = 16,
    pipeline_mode: str = "adaptive_symptom",
    symptom_trigger_threshold: int = 3,
    max_coach_triggers_per_round: int | None = None,
    parallel_workers: int | None = None,
    student_policy_version: str = "pi05-baseline",
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    prior_playbook_store_dir: str = "",
    skill_hub_dir: str = "",
    enable_failed_seed_retry: bool = True,
    allow_sim_return_rollback: bool = True,
    auto_probe_return: bool = True,
    auto_probe_return_max_steps: int | None = None,
    max_effective_tokens: int | None = None,
    wall_seconds: int | None = None,
    compact_at: int | None = None,
    recall_handoff_tokens: int | None = None,
    recall_handoff_ctx_fraction: float | None = 0.55,
    enable_s0_reachability_guard: bool | None = None,
    candidate_seeds: list[int] | None = None,
    enable_wave_coach: bool = True,
    specialist_coach_mode: bool | None = None,
    progress_url: str = "none",
    openpi_port: int = 8765,
    call_head_mode: str = "callhead12",
    callhead12_operating_point: str = "v18-grid-t95",
    coach_session_runner: Any = None,
) -> dict[str, Any]:
    """Run outer-loop rescue trajectory collection (`adaptive_symptom` default)."""
    if partition == "Dev-Val":
        raise ValueError("partition='Dev-Val' is reserved for evaluation and cannot be used for trajectory collection")
    with _run_dir_exclusive_lock(run_dir):
        return _run_outer_collection_round_locked(
            run_dir,
            task=task,
            partition=partition,
            target_clean=target_clean,
            max_trials=max_trials,
            pipeline_mode=pipeline_mode,
            symptom_trigger_threshold=symptom_trigger_threshold,
            max_coach_triggers_per_round=max_coach_triggers_per_round,
            parallel_workers=parallel_workers,
            student_policy_version=student_policy_version,
            teacher_model=teacher_model,
            prior_playbook_store_dir=prior_playbook_store_dir,
            skill_hub_dir=skill_hub_dir,
            enable_failed_seed_retry=enable_failed_seed_retry,
            allow_sim_return_rollback=allow_sim_return_rollback,
            auto_probe_return=auto_probe_return,
            auto_probe_return_max_steps=auto_probe_return_max_steps,
            max_effective_tokens=max_effective_tokens,
            wall_seconds=wall_seconds,
            compact_at=compact_at,
            recall_handoff_tokens=recall_handoff_tokens,
            recall_handoff_ctx_fraction=recall_handoff_ctx_fraction,
            enable_s0_reachability_guard=enable_s0_reachability_guard,
            candidate_seeds=candidate_seeds,
            enable_wave_coach=enable_wave_coach,
            specialist_coach_mode=specialist_coach_mode,
            progress_url=progress_url,
            openpi_port=openpi_port,
            call_head_mode=call_head_mode,
            callhead12_operating_point=callhead12_operating_point,
            coach_session_runner=coach_session_runner,
        )


def _run_outer_collection_round_locked(
    run_dir: Path,
    *,
    task: str = "TurnOffStove",
    partition: str = "Train-Dev",
    target_clean: int = 10,
    max_trials: int = 16,
    pipeline_mode: str = "adaptive_symptom",
    symptom_trigger_threshold: int = 3,
    max_coach_triggers_per_round: int | None = None,
    parallel_workers: int | None = None,
    student_policy_version: str = "pi05-baseline",
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    prior_playbook_store_dir: str = "",
    skill_hub_dir: str = "",
    enable_failed_seed_retry: bool = True,
    allow_sim_return_rollback: bool = True,
    auto_probe_return: bool = True,
    auto_probe_return_max_steps: int | None = None,
    max_effective_tokens: int | None = None,
    wall_seconds: int | None = None,
    compact_at: int | None = None,
    recall_handoff_tokens: int | None = None,
    recall_handoff_ctx_fraction: float | None = 0.55,
    enable_s0_reachability_guard: bool | None = None,
    candidate_seeds: list[int] | None = None,
    enable_wave_coach: bool = True,
    specialist_coach_mode: bool | None = None,
    progress_url: str = "none",
    openpi_port: int = 8765,
    call_head_mode: str = "callhead12",
    callhead12_operating_point: str = "v18-grid-t95",
    coach_session_runner: Any = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "episodes").mkdir(exist_ok=True)
    (run_dir / "clean_bank").mkdir(exist_ok=True)
    inner_store = InnerLoopStore(run_dir / "inner_loop")

    seed_pool = (
        list(dict.fromkeys(int(s) for s in candidate_seeds))
        if candidate_seeds is not None
        else list(DEFAULT_CANDIDATE_SEEDS)
    )
    manifest_path = run_dir / "round_manifest.json"
    if manifest_path.is_file():
        manifest = RoundManifest.load(manifest_path)
    else:
        eff_max_tokens = (
            int(max_effective_tokens)
            if max_effective_tokens is not None and int(max_effective_tokens) > 0
            else resolve_horizon_scaled_token_budget(task)
        )
        eff_wall_seconds = (
            int(wall_seconds)
            if wall_seconds is not None and int(wall_seconds) > 0
            else resolve_horizon_scaled_wall_seconds(task)
        )
        manifest = RoundManifest(
            round_id=f"autorescue_v3_{task.lower()}_clean{target_clean}",
            experiment=run_dir.name,
            task=task,
            partition=partition,
            target_clean_trajectories=target_clean,
            max_trial_budget=max_trials,
            max_effective_tokens=eff_max_tokens,
            wall_seconds=eff_wall_seconds,
            student_policy_version=student_policy_version,
            teacher_model=teacher_model,
            student_mode="openpi",
            openpi_port=openpi_port,
            progress_url=progress_url,
            call_head_mode=call_head_mode,
            callhead12_operating_point=callhead12_operating_point,
            pipeline_mode=pipeline_mode,
            symptom_trigger_threshold=symptom_trigger_threshold,
            max_coach_triggers_per_round=max_coach_triggers_per_round,
            parallel_workers=(
                int(parallel_workers)
                if parallel_workers is not None
                else (12 if len(_resolve_visible_egl_device_ids(os.environ)) >= 2 else 5)
            ),
            enable_failed_seed_retry=enable_failed_seed_retry,
            allow_sim_return_rollback=allow_sim_return_rollback,
            auto_probe_return=bool(auto_probe_return and allow_sim_return_rollback),
            auto_probe_return_max_steps=(
                max(16, int(auto_probe_return_max_steps))
                if auto_probe_return_max_steps is not None and int(auto_probe_return_max_steps) > 0
                else None
            ),
            compact_at=(int(compact_at) if compact_at is not None and int(compact_at) > 0 else None),
            recall_handoff_tokens=(
                int(recall_handoff_tokens)
                if recall_handoff_tokens is not None and int(recall_handoff_tokens) > 0
                else None
            ),
            recall_handoff_ctx_fraction=(
                float(recall_handoff_ctx_fraction)
                if recall_handoff_ctx_fraction is not None and float(recall_handoff_ctx_fraction) > 0.0
                else None
            ),
            enable_s0_reachability_guard=(
                _base_motion_disabled()
                if enable_s0_reachability_guard is None
                else bool(enable_s0_reachability_guard)
            ),
            prior_playbook_store_dir=prior_playbook_store_dir,
            skill_hub_dir=skill_hub_dir,
            enable_wave_coach=enable_wave_coach,
            specialist_coach_mode=(
                (pipeline_mode == "adaptive_symptom")
                if specialist_coach_mode is None
                else bool(specialist_coach_mode)
            ),
            codebase_sha256=compute_codebase_sha256(),
            candidate_seeds=list(seed_pool),
        )
        manifest.save(manifest_path)

    return _run_adaptive_symptom_pipeline(
        manifest_path=manifest_path,
        manifest=manifest,
        run_dir=run_dir,
        inner_store=inner_store,
        coach_session_runner=coach_session_runner,
        parallel_workers_override=parallel_workers,
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="CoEvoDAgger Collection & Smoke Runner")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--task", type=str, default="TurnOffStove")
    parser.add_argument(
        "--partition",
        type=str,
        choices=["Train-Dev", "Dev-Val", "Screen"],
        default="Train-Dev",
    )
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--run-round", action="store_true")
    parser.add_argument(
        "--pipeline-mode",
        type=str,
        choices=["adaptive_symptom"],
        default="adaptive_symptom",
    )
    parser.add_argument(
        "--symptom-trigger-threshold",
        type=int,
        default=3,
        help="Adaptive Level-1 trigger: distinct failed/high-rewind episodes sharing one physical symptom (default: 3).",
    )
    parser.add_argument(
        "--max-coach-triggers",
        type=int,
        default=None,
        help="Optional hard ceiling on Level-1 Specialist Coach triggers per round (default: None = dynamic pacing + marginal-gain stopping; <=0 disables fixed cap).",
    )
    parser.add_argument("--parallel-workers", type=int, default=None)
    parser.add_argument("--student-policy-version", type=str, default="pi05-baseline")
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL, help="Teacher model identifier.")
    parser.add_argument("--prior-playbook-dir", type=str, default="")
    parser.add_argument(
        "--skill-hub-dir",
        type=str,
        default="",
        help="Optional shared Cross-Task SkillHub directory for async PR proposals & pre-episode version pull.",
    )
    parser.add_argument("--disable-failed-seed-retry", action="store_true")
    parser.add_argument(
        "--no-sim-return-rollback",
        action="store_true",
        help="Disable simulation snapshot rollback on VLA return (real-robot physical brake mode).",
    )
    parser.add_argument(
        "--auto-probe-return",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="0-Token Auto-Probe Return: automatically trial student VLA after each COMMIT_END/COMMIT_SUBSTEP in sim mode (default: enabled).",
    )
    parser.add_argument(
        "--auto-probe-return-max-steps",
        type=int,
        default=0,
        help="Max VLA rollout steps per 0-token auto-probe trial (0 = unbounded remaining task horizon, default: 0).",
    )
    parser.add_argument(
        "--max-effective-tokens",
        type=int,
        default=0,
        help="Per-episode effective-token budget ceiling (0 = auto scale linearly with task horizon above 1800 from 1.5M base, default: 0).",
    )
    parser.add_argument(
        "--wall-seconds",
        type=int,
        default=0,
        help="Per-episode wall-clock timeout seconds (0 = auto scale linearly with task horizon above 1800 from 3200s base, default: 0).",
    )
    parser.add_argument(
        "--compact-at",
        type=int,
        default=0,
        help="Optional Codex native auto-compaction context token ceiling (0 = disabled, default: 0).",
    )
    parser.add_argument(
        "--recall-handoff-tokens",
        type=int,
        default=0,
        help="Optional fixed token threshold for episodic thread handoff on PARTIAL_PROGRESS_RETAINED_RECALL (0 = use --recall-handoff-ctx-fraction).",
    )
    parser.add_argument(
        "--recall-handoff-ctx-fraction",
        type=float,
        default=0.55,
        help="Model-window-relative threshold for zero-inference episodic thread handoff on genuine cross-stage Recall (0 = disable, default: 0.55).",
    )
    parser.add_argument(
        "--enable-s0-reachability-guard",
        dest="s0_reachability_guard",
        action="store_true",
        default=None,
        help="Explicitly enable fixed-base S_0 IK reachability pre-screen (auto-enabled only when AUTORESCUE_DISABLE_BASE_MOTION=1).",
    )
    parser.add_argument(
        "--disable-s0-reachability-guard",
        dest="s0_reachability_guard",
        action="store_false",
        help="Explicitly disable fixed-base S_0 IK reachability pre-screen.",
    )
    parser.add_argument("--disable-wave-coach", action="store_true")
    parser.add_argument(
        "--specialist-coach",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable specialist skill updates (default: enabled).",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--worker-seed", type=int, default=None)
    parser.add_argument("--wave-index", type=int, default=1)
    parser.add_argument(
        "--stage-tag",
        type=str,
        choices=sorted(VALID_STAGE_TAGS),
        default="adaptive",
    )
    parser.add_argument("--target-clean", type=int, default=10)
    parser.add_argument("--max-trials", type=int, default=16)
    parser.add_argument(
        "--candidate-seeds",
        type=str,
        default=None,
        help="Comma-separated list of Train-Dev candidate seeds (e.g. '14,15,16,18,19')",
    )
    parser.add_argument(
        "--progress-url",
        dest="progress_url",
        type=str,
        default="none",
        help="Optional external VLM progress server URL (default: 'none'; used only with sentinel mode).",
    )
    parser.add_argument("--openpi-port", type=int, default=8765)
    parser.add_argument(
        "--call-head-mode",
        type=str,
        choices=["sentinel", "callhead12"],
        default="callhead12",
        help="Failure monitor backend: 'callhead12' (default v18-grid-t95 bundle) or 'sentinel'.",
    )
    parser.add_argument(
        "--callhead12-op",
        type=str,
        default="v18-grid-t95",
        help=(
            "CallHead operating point: 'v18-grid-t95' (Round 1 12-task bundle), "
            "'p4b-l2' (Round 2 Gold-8-only bundle, zero retention tasks), or "
            "'b-task-v19' (H2 transfer tasks, unseen by student post-training and initial teacher library)."
        ),
    )
    args = parser.parse_args()

    parsed_seeds: list[int] | None = None
    if args.candidate_seeds:
        parsed_seeds = [int(tok.strip()) for tok in args.candidate_seeds.split(",") if tok.strip()]

    cli_student_cfg = StudentAdapterConfig(mode="openpi", openpi_port=args.openpi_port)

    if args.worker_seed is not None:
        if args.manifest is None:
            raise SystemExit("--worker-seed requires --manifest")
        res = run_single_worker_episode(
            args.manifest,
            args.worker_seed,
            wave_index=args.wave_index,
            stage_tag=args.stage_tag,
        )
        print(
            json.dumps(
                {
                    "source_id": res["source_id"],
                    "stage_tag": res.get("stage_tag"),
                    "clean_banked": res["clean_banked"],
                }
            ),
            flush=True,
        )
        return

    if args.run_dir is None:
        raise SystemExit("--run-dir is required for --smoke-only or --run-round")

    smoke_seed = parsed_seeds[0] if parsed_seeds else 4
    if args.smoke_only:
        rep = run_smoke_zero_token(
            args.run_dir,
            task=args.task,
            seed=smoke_seed,
            progress_url=args.progress_url,
            openpi_port=args.openpi_port,
            student_config=cli_student_cfg,
            call_head_mode=args.call_head_mode,
            callhead12_operating_point=args.callhead12_op,
        )
        print(json.dumps(rep, indent=2), flush=True)
        return

    if args.run_round:

        if not (args.run_dir / "_smoke_zero_token" / "smoke_report.json").is_file():
            print("[CoEvoDAgger] Running mandatory 0-token preflight smoke check first...", flush=True)
            run_smoke_zero_token(
                args.run_dir,
                task=args.task,
                seed=smoke_seed,
                progress_url=args.progress_url,
                openpi_port=args.openpi_port,
                student_config=cli_student_cfg,
                call_head_mode=args.call_head_mode,
                callhead12_operating_point=args.callhead12_op,
            )
        run_outer_collection_round(
            args.run_dir,
            task=args.task,
            partition=args.partition,
            target_clean=args.target_clean,
            max_trials=args.max_trials,
            pipeline_mode=args.pipeline_mode,
            symptom_trigger_threshold=args.symptom_trigger_threshold,
            max_coach_triggers_per_round=(
                int(args.max_coach_triggers)
                if (args.max_coach_triggers is not None and int(args.max_coach_triggers) > 0)
                else None
            ),
            parallel_workers=args.parallel_workers,
            student_policy_version=args.student_policy_version,
            teacher_model=args.teacher_model,
            prior_playbook_store_dir=args.prior_playbook_dir,
            skill_hub_dir=args.skill_hub_dir,
            enable_failed_seed_retry=not args.disable_failed_seed_retry,
            allow_sim_return_rollback=not args.no_sim_return_rollback,
            auto_probe_return=bool(args.auto_probe_return and not args.no_sim_return_rollback),
            auto_probe_return_max_steps=(
                int(args.auto_probe_return_max_steps)
                if int(args.auto_probe_return_max_steps) > 0
                else None
            ),
            max_effective_tokens=(
                int(args.max_effective_tokens) if int(args.max_effective_tokens) > 0 else None
            ),
            wall_seconds=(int(args.wall_seconds) if int(args.wall_seconds) > 0 else None),
            compact_at=(int(args.compact_at) if int(args.compact_at) > 0 else None),
            recall_handoff_tokens=(
                int(args.recall_handoff_tokens) if int(args.recall_handoff_tokens) > 0 else None
            ),
            recall_handoff_ctx_fraction=(
                float(args.recall_handoff_ctx_fraction)
                if float(args.recall_handoff_ctx_fraction) > 0.0
                else None
            ),
            enable_s0_reachability_guard=args.s0_reachability_guard,
            candidate_seeds=parsed_seeds,
            enable_wave_coach=not args.disable_wave_coach,
            specialist_coach_mode=args.specialist_coach,
            progress_url=args.progress_url,
            openpi_port=args.openpi_port,
            call_head_mode=args.call_head_mode,
            callhead12_operating_point=args.callhead12_op,
        )
        return

    raise SystemExit("Specify --smoke-only, --run-round, or --worker-seed")


if __name__ == "__main__":
    main()
