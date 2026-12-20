"""Agentic Rescue Harness (`AutoRescueService`).

Unifies:
  - Call Head: 5-frame history filmstrip (`F_0..F_4`) + `select_initial_anchor`
  - Teacher Rescue: 20Hz physical contact stage programs + `InnerLoopStore` (`SkillRegistry` + `EpisodicMemory` + Probe Cache)
  - Rewind Head: `TrajectoryCleanlinessScorer` + explicit `decide_rewind` gate
  - Return Head: 6D 4xVLA projection card + Multi-Cycle `Return -> VLA -> re-Call` (`execute_vla_return`)

Wire-format invariant:
  `autodagger.agent.function_output(result)` extracts vision images from
  `result["data"].pop("content", [])`. Every external tool call returning visual evidence
  places multimodal items inside `result["data"]["content"]`, while `agent_log.jsonl` and
  internal `program_worker` RPCs omit `"content"`.
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .core.linter import assert_no_privileged_leak
from .core.rewind_tree import (
    RewindTree,
    anchor_sort_key,
    classify_attempt_symptoms,
    infer_hand_state,
)
from .core.robot_control import (
    PANDA_SCOPE,
    PandaArmControl,
    ProgramStore,
    _base_motion_disabled,
    execute_eef_chunk,
    jsonable,
    rgbd_observe,
    run_stage_program,
)
from .core.sim_io import (
    annotate_pixel_ruler,
    append_jsonl,
    ensure_upstream_autodagger_on_path,
    extract_proprio_summary,
    make_dual_256,
    make_full_snapshot,
    open_pi05_client,
    public_observation,
    record_step,
    render_top_left_views,
    resolve_camera,
    restore_full_snapshot,
    save_trace,
    state_digest,
    trace_arrays,
    write_json_exclusive,
)
from .core.student_adapter import StudentAdapter, StudentAdapterConfig
from .nodes.base import EffectiveTokenObserver
from .nodes.call_head import (
    CallHeadStageInfo,
    OrthogonalDualSentinel,
    find_progressive_history_backstep,
    is_progress_server_enabled,
    query_vlm_dual_progress,
    render_5frame_filmstrip,
    select_5_key_frames,
    select_callhead12_return_cut_index,
)
from .nodes.rescue_node import (
    InnerLoopStore,
    build_autorescue_skill_bundle,
    compose_stage_program,
)
from .nodes.return_head import (
    compute_6d_vla_trajectory_stats,
    render_6d_handback_card,
)
from .nodes.rewind_head import TrajectoryCleanlinessScorer


def png_image_content(rgb_array: np.ndarray, label: str) -> list[dict[str, str]]:
    """Encode an RGB uint8 image into upstream `autodagger` vision `content` format."""
    arr = np.asarray(rgb_array, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return [
        {"type": "input_text", "text": f"[{label}]"},
        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
    ]


def render_reprojection_overlay(rgb: np.ndarray, projections: list[dict[str, Any]]) -> np.ndarray:
    """Overlay `show()` projected 3D points onto a camera RGB image for visual grounding checks."""
    pil_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(pil_img)
    for rec in projections:
        uv = rec.get("uv")
        if uv is None or not rec.get("in_frame"):
            continue
        u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
        lbl = str(rec.get("label", "P"))
        draw.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(15, 15, 15), width=3)
        draw.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(0, 255, 140), width=2)
        draw.text((u + 8, max(2, v - 8)), lbl[:20], fill=(0, 255, 140))
    return np.asarray(pil_img, dtype=np.uint8)


class _BranchWriterStub:
    def __init__(self, path: Path, initial_step: int = 0) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.steps = int(initial_step)

    def abort(self, reason: str) -> None:
        pass


class _BranchStateStub:
    def __init__(self, backend: Any, branch_dir: Path, initial_step: int = 0) -> None:
        self.backend = backend
        self.branch_id = "df_branch"
        self.writer = _BranchWriterStub(branch_dir, initial_step)
        self.finished = False
        self.halted = False
        self.last_observation = None


class AutoRescueSession:
    """Bitwise-tracked simulation session backing `AutoRescueService`."""

    def __init__(
        self,
        backend: Any,
        directory: Path,
        *,
        task_name: str,
        init_full_snap: dict[str, Any],
        observer: EffectiveTokenObserver,
        max_episode_steps: int | None = None,
        subslice_every_steps: int = 20,
    ) -> None:
        self.backend = backend
        self.task_name = task_name
        self.observer = observer
        self.control_observer = self
        self.program_context: dict[str, Any] | None = None

        self._branch = _BranchStateStub(backend, directory / "branch", initial_step=0)
        self.branches = {"df_branch": self._branch}
        env_horizon = int(getattr(getattr(backend, "env", None), "horizon", 1000) or 1000)
        self.max_steps = (
            int(max_episode_steps)
            if max_episode_steps is not None and int(max_episode_steps) > 0
            else env_horizon
        )
        self.max_branches = 1
        self.student = None

        self.stop_on_success = False
        self.terminal_reason: str | None = None
        self.trace: dict[str, list[Any]] = {}
        self.step_actions_log: list[np.ndarray] = []
        self._last_grip_cmd: float = -1.0

        # Intra-attempt capture buffers
        self.subslice_every_steps = int(subslice_every_steps)
        self.micro_capture_active = False
        self.attempt_step_actions: list[np.ndarray] = []
        self.attempt_step_states: list[dict[str, Any]] = []
        self.attempt_step_opening: list[float] = []
        self.attempt_step_stopped: list[bool] = []
        self.attempt_step_rgb_side: list[np.ndarray | None] = []
        self.attempt_step_rgb_wrist: list[np.ndarray | None] = []
        self.attempt_step_dual: list[tuple[int, np.ndarray]] = []
        self.attempt_eef_positions: list[np.ndarray] = []
        self.attempt_eef_quats: list[np.ndarray] = []
        self.on_teacher_step: Any = None

        restore_full_snapshot(backend, self, init_full_snap)

    @property
    def total_steps(self) -> int:
        return int(self._branch.writer.steps)

    def clear_attempt_buffers(self) -> None:
        self.attempt_step_actions.clear()
        self.attempt_step_states.clear()
        self.attempt_step_opening.clear()
        self.attempt_step_stopped.clear()
        self.attempt_step_rgb_side.clear()
        self.attempt_step_rgb_wrist.clear()
        self.attempt_step_dual.clear()
        self.attempt_eef_positions.clear()
        self.attempt_eef_quats.clear()

    def robot_capabilities(self) -> dict[str, Any]:
        ctrl = PandaArmControl(self.backend)
        return {
            **ctrl.description(),
            "control_step": self.total_steps,
            "remaining_control_steps": self.max_steps - self.total_steps,
            "task_success": bool(self.backend.env._check_success()),
        }

    def step_actions(self, branch_id: str, actions: list[Any]) -> dict[str, Any]:
        executed = 0
        for act in actions:
            if self._branch.finished or self._branch.halted or self.total_steps >= self.max_steps:
                break
            res = record_step(self.backend, act, self.trace)
            actual_act = self.trace["actions"][-1]
            self._last_grip_cmd = float(actual_act[6])
            self._branch.writer.steps = int(self.backend.steps)
            self._branch.last_observation = res.observation
            self.step_actions_log.append(actual_act.copy())
            executed += 1

            if self.micro_capture_active:
                rel_idx = len(self.attempt_step_actions) + 1
                self.attempt_step_actions.append(actual_act.copy())
                prop = extract_proprio_summary(self.backend)
                self.attempt_step_opening.append(float(prop["opening_m"]))
                self.attempt_step_stopped.append(bool(prop["fingers_stopped"]))
                self.attempt_eef_positions.append(np.asarray(prop["eef_pos"], dtype=np.float64))
                self.attempt_eef_quats.append(np.asarray(prop["eef_quat"], dtype=np.float64))

                is_micro_boundary = (rel_idx % self.subslice_every_steps) == 0
                if self.on_teacher_step is not None:
                    self.on_teacher_step(self.total_steps - 1, rel_idx, is_micro_boundary)

                if is_micro_boundary:
                    views = render_top_left_views(self.backend)
                    self.attempt_step_states.append(
                        make_full_snapshot(
                            self.backend, self.trace, self.step_actions_log, self._last_grip_cmd
                        )
                    )
                    self.attempt_step_rgb_side.append(views["left"])
                    self.attempt_step_rgb_wrist.append(views["wrist"])
                    self.attempt_step_dual.append(
                        (rel_idx - 1, make_dual_256(views["left"], views["wrist"]))
                    )
                else:
                    self.attempt_step_states.append({})
                    self.attempt_step_rgb_side.append(None)
                    self.attempt_step_rgb_wrist.append(None)

            if self.stop_on_success and bool(self.backend.env._check_success()):
                self._branch.halted = True
                self.terminal_reason = "success"
                break
        return {
            "executed": executed,
            "halted": self._branch.halted,
            "control_step": self.total_steps,
        }

    # `control_observer` interface expected by `autorescue.core.codex_runner.run_autorescue_codex_agent`
    def before_action(self) -> bool:
        return self.terminal_reason != "success" and self.observer.before_action()

    def start(self) -> None:
        self.observer.start()

    def stop(self, reason: str) -> None:
        self.observer.stop(reason)
        self._branch.finished = True

    def observe_usage(self, usage: dict[str, Any]) -> None:
        self.observer.observe_usage(usage)
        if self.observer.reason is not None:
            self._branch.finished = True

    def begin_new_thread(self) -> None:
        self.observer.begin_new_thread()

    @property
    def total_tokens(self) -> int:
        return self.observer.total_tokens

    @property
    def deadline(self) -> float:
        return self.observer.deadline

    @property
    def reason(self) -> str | None:
        return self.observer.reason

    @property
    def model_reroutes(self) -> list[Any]:
        return self.observer.model_reroutes


class AutoRescueService:
    """Clean 4-Node `AutoRescue v3` ToolService compatible with `autodagger.codex_agent`."""

    def __init__(
        self,
        backend: Any,
        directory: str | Path,
        *,
        task: str,
        seed: int,
        stage1_info: CallHeadStageInfo,
        inner_store: InnerLoopStore | None = None,
        openpi_port: int | None = 8765,
        student_config: StudentAdapterConfig | None = None,
        progress_url: str = "none",
        max_episode_steps: int | None = None,
        max_effective_tokens: int = 1_500_000,
        wall_seconds: int = 3200,
        min_vla_return_keep_gain: float = 0.08,
        min_vla_return_keep_steps: int = 32,
        max_return_partial_recalls: int | None = None,
        allow_sim_return_rollback: bool = True,
        auto_probe_return: bool = True,
        auto_probe_return_max_steps: int | None = None,
        auto_probe_retain_partial_progress: bool = True,
        auto_probe_on_substep: bool = False,
        min_cleanliness_for_bank: float = 0.55,
        rescue_loss_weight: float = 3.0,
        handback_transition_steps: int = 16,
        max_root_retries: int = 3,
        max_child_retries: int = 3,
        max_anchor_depth: int | None = None,
        max_total_attempts: int | None = None,
        include_candidates: bool = True,
        include_episodic_lessons: bool | None = None,
        include_specialist_catalog: bool = False,
        enable_auto_root_backstep: bool = True,
        stage_tag: str = "episode",
        progress_fn: Any = None,
    ) -> None:
        self.backend = backend
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive = self
        self.log_path = self.root / "agent_log.jsonl"

        self.task = str(task)
        self.seed = int(seed)
        self.stage_tag = str(stage_tag)
        self.stage1_info = stage1_info
        self.inner_store = inner_store
        self.student_config = (
            student_config
            if student_config is not None
            else StudentAdapterConfig(
                mode="openpi",
                openpi_port=int(openpi_port) if openpi_port is not None else None,
            )
        )
        self.student_adapter = StudentAdapter(
            self.student_config,
            openpi_client_factory=lambda port: (ensure_upstream_autodagger_on_path(), open_pi05_client(port))[1],
        )
        self.openpi_port = self.student_config.openpi_port
        self.progress_url = str(progress_url)
        self._progress_fn = progress_fn
        self.min_vla_return_keep_gain = float(min_vla_return_keep_gain)
        self.min_vla_return_keep_steps = max(16, int(min_vla_return_keep_steps))
        self.max_return_partial_recalls = (
            max(0, int(max_return_partial_recalls))
            if max_return_partial_recalls is not None
            else None
        )
        self.allow_sim_return_rollback = bool(allow_sim_return_rollback)
        self.auto_probe_return_enabled = bool(auto_probe_return and allow_sim_return_rollback)
        self.auto_probe_return_max_steps = (
            max(16, int(auto_probe_return_max_steps))
            if auto_probe_return_max_steps is not None and int(auto_probe_return_max_steps) > 0
            else None
        )
        self.auto_probe_retain_partial_progress = bool(auto_probe_retain_partial_progress)
        self.auto_probe_on_substep = bool(auto_probe_on_substep)
        self.enable_auto_root_backstep = bool(enable_auto_root_backstep)
        self.include_candidates = bool(include_candidates)
        self.max_total_attempts = (
            max(1, int(max_total_attempts))
            if max_total_attempts is not None and int(max_total_attempts) > 0
            else None
        )
        self.task_lang = str(backend.observe().metadata.get("task_language", ""))

        self.observer = EffectiveTokenObserver(
            self.root,
            max_effective_tokens=max_effective_tokens,
            timeout_seconds=wall_seconds,
        )
        self.skill_bundle = build_autorescue_skill_bundle(
            self.task,
            inner_store,
            include_candidates=include_candidates,
            include_episodic_lessons=include_episodic_lessons,
            include_specialist_catalog=include_specialist_catalog,
        )
        self.task_skill = {
            key: self.skill_bundle[key]
            for key in ("name", "resource", "sha256", "content", "loading_mode")
        }

        init_f_idx = int(stage1_info.default_frame_index)
        init_frame = stage1_info.film_frames[init_f_idx]

        self.session = AutoRescueSession(
            backend,
            self.root,
            task_name=self.task,
            init_full_snap=init_frame["full_snap"],
            observer=self.observer,
            max_episode_steps=max_episode_steps,
        )
        self._program_store = ProgramStore(self.root / "programs")
        self.program_scope = {**PANDA_SCOPE, "task": self.task}
        self.tree = RewindTree(
            subslice_every_steps=20,
            rescue_loss_weight=rescue_loss_weight,
            handback_transition_steps=handback_transition_steps,
            max_root_retries=max_root_retries,
            max_child_retries=max_child_retries,
            max_anchor_depth=max_anchor_depth,
        )
        init_prog = self._resolve_frame_progress(init_frame)
        self.tree.init_root(
            init_frame["full_snap"],
            fork_step=int(init_frame["step"]),
            student_prefix_actions=init_frame["full_snap"]["step_actions_log"],
            progress_score=init_prog,
            opening_m=float(init_frame["opening_m"]),
        )
        self.cleanliness_scorer = TrajectoryCleanlinessScorer(
            min_cleanliness_for_bank=min_cleanliness_for_bank
        )

        # Runtime & telemetry counters
        self.read_only = False
        self.calls = 0
        self.external_calls = 0
        self.max_calls = 16384
        self.max_external_calls = 360

        self.status = "active"
        self._base_max_root_retries = max(1, int(max_root_retries))
        self.selected_f_idx = init_f_idx
        self.s0_step = int(init_frame["step"])
        self._sync_root_retry_limit_for_frame()
        self.filmstrip_shown = False
        self.pending_attempt = False

        self.attempt_count = 0
        self.rewind_ops_count = 0
        self.substep_commits_count = 0
        self.return_inspections = 0
        self.return_executions = 0
        self.return_succeeded = False
        self.return_partial_recalls = 0
        self.auto_probe_partial_recalls = 0
        self.callhead12_return_recalls = 0
        self.auto_probe_attempts = 0
        self.auto_probe_successes = 0
        self.probe_cooldown_skips = 0
        self.return_probe_labels: list[dict[str, Any]] = []
        self._last_failed_probe_state: dict[str, Any] | None = None

        # Architecture B: unified CallHead12 runtime carried across multi-cycle VLA <-> TEACHER
        self.callhead12_runtime: Any = getattr(stage1_info, "callhead12_runtime", None)
        self._ch12_anchor_snaps: dict[str, dict[str, Any]] = {}
        self._ch12_attempt_micro_snaps: dict[str, dict[str, Any]] = {}
        self._ch12_attempt_end_snap: dict[str, Any] | None = None
        self._vla_pure_phys_retain_stages: dict[str, tuple[int, int]] = {}
        if self.callhead12_runtime is not None:
            self._sync_ch12_to_frame(init_frame, anchor_id="S_0")
            self.session.on_teacher_step = self._on_teacher_step
        self.skills_reused_in_ep: list[str] = []
        self._version_reused_skills: dict[str, list[str]] = {}
        self.episodic_notes_in_ep: list[str] = []
        self.playbook_health_reports: list[dict[str, Any]] = []
        self.attempt_cleanliness_history: list[dict[str, Any]] = []
        self.memory_ops_log: list[dict[str, Any]] = []
        self.root_backstep_count: int = 0
        self.symptoms_by_attempt: list[dict[str, Any]] = []
        self.specialist_skills_surfaced: list[dict[str, Any]] = []
        self.specialist_invocations_log: list[dict[str, Any]] = []
        self._active_surfaced_strategy_skills: list[str] = []
        self.native_agent_skills_mounted: bool = False
        self.native_skills_read_in_ep: list[str] = []
        self._native_loaded_skills_current_stage: list[str] = []

    def _sync_ch12_to_frame(self, frame: dict[str, Any], *, anchor_id: str = "S_0") -> None:
        if self.callhead12_runtime is None:
            return
        snap = frame.get("ch12_state_snap")
        if snap is not None:
            self.callhead12_runtime.restore_state(snap)
            self._ch12_anchor_snaps[str(anchor_id)] = snap
        else:
            self._ch12_anchor_snaps[str(anchor_id)] = self.callhead12_runtime.snapshot_state()

    def _sync_ch12_to_anchor(self, anchor_id: str) -> None:
        if self.callhead12_runtime is None:
            return
        snap = self._ch12_anchor_snaps.get(str(anchor_id))
        if snap is not None:
            self.callhead12_runtime.restore_state(snap)

    def _on_teacher_step(self, global_t: int, rel_idx: int, is_micro_boundary: bool) -> None:
        if self.callhead12_runtime is None:
            return
        try:
            self.callhead12_runtime.advance_during_teacher(self.backend.env, int(global_t))
            if is_micro_boundary:
                tau_idx = int(rel_idx) // max(1, int(self.session.subslice_every_steps))
                self._ch12_attempt_micro_snaps[f"tau_{tau_idx}"] = self.callhead12_runtime.snapshot_state()
        except Exception:
            pass

    def record_native_skill_read(self, skill_name: str) -> None:
        """Record an explicit Teacher read of `.agents/skills/<name>/SKILL.md` for accurate attribution."""
        clean = str(skill_name or "").strip()
        if not clean:
            return
        if clean not in self.native_skills_read_in_ep:
            self.native_skills_read_in_ep.append(clean)
        if clean not in self._native_loaded_skills_current_stage:
            self._native_loaded_skills_current_stage.append(clean)
        if clean not in self.skills_reused_in_ep:
            self.skills_reused_in_ep.append(clean)

    def _has_earlier_root_anchor(self) -> bool:
        """Return True if an earlier snapshot exists in `history_records` or `film_frames`."""
        hist = getattr(self.stage1_info, "history_records", None) or []
        if hist:
            return any(int(r["step"]) < int(self.s0_step) for r in hist)
        return self.selected_f_idx > 0

    def _sync_root_retry_limit_for_frame(self) -> None:
        """Use fast 2-retry backstep on non-zero roots (when earlier frames exist), relax at final root."""
        has_earlier = self._has_earlier_root_anchor()
        has_multi_frames = len(self.stage1_info.film_frames) > 1 or len(
            getattr(self.stage1_info, "history_records", None) or []
        ) > 1
        if (
            (not has_earlier)
            and self.enable_auto_root_backstep
            and (self.max_total_attempts is not None or has_multi_frames)
        ):
            f0_cap = (
                min(10, max(self._base_max_root_retries, int(self.max_total_attempts) // 2))
                if self.max_total_attempts is not None
                else max(self._base_max_root_retries, 10)
            )
            self.tree.max_root_retries = max(self._base_max_root_retries, f0_cap)
        elif has_earlier and self.enable_auto_root_backstep and int(self.s0_step) > 0:
            self.tree.max_root_retries = min(self._base_max_root_retries, 2)
        else:
            self.tree.max_root_retries = self._base_max_root_retries

    def _query_progress(self, dual_images: list[np.ndarray]) -> list[float]:
        if self._progress_fn is not None:
            return [float(x) for x in self._progress_fn(self.task, dual_images, self.task_lang)]
        return query_vlm_dual_progress(
            self.task,
            dual_images,
            instruction=self.task_lang,
            progress_url=self.progress_url,
        )

    def _resolve_frame_progress(self, frame: dict[str, Any]) -> float:
        """Align root anchor progress to the active progress model scale (preventing `1-risk` vs VLM progress mismatch)."""
        progress_avail = bool(self._progress_fn is not None or is_progress_server_enabled(self.progress_url))
        is_ch12 = any(str(r).startswith("callhead12:") for r in (self.stage1_info.wake_reasons or []))
        if progress_avail and is_ch12:
            if "_calibrated_progress" not in frame:
                views = render_top_left_views(self.backend)
                frame["_calibrated_progress"] = float(
                    self._query_progress([make_dual_256(views["left"], views["wrist"])])[0]
                )
            return float(frame["_calibrated_progress"])
        return float(frame.get("progress", 0.0))

    def current_images(self) -> list[dict[str, str]]:
        views = render_top_left_views(self.backend)
        out: list[dict[str, str]] = []
        for alias, cam_key in (
            ("left", "robot0_agentview_left"),
            ("right", "robot0_agentview_right"),
            ("wrist", "robot0_eye_in_hand"),
        ):
            out.extend(png_image_content(annotate_pixel_ruler(views[alias]), cam_key))
        return out

    def _hold_action_for_current_pose(self) -> np.ndarray:
        ctrl = PandaArmControl(self.backend)
        pos, ori = ctrl.pose()
        return ctrl.command(pos, ori, float(self.session._last_grip_cmd))

    def _run_settled_success_hold(self, hold_steps: int = 8) -> list[np.ndarray]:
        """Step up to `hold_steps` stationary hold actions if and only if `verify()` remains True."""
        rem = self.session.max_steps - self.session.total_steps
        n_hold = min(int(hold_steps), max(0, rem))
        if n_hold <= 0:
            return []
        pre_hold_snap = make_full_snapshot(
            self.backend,
            self.session.trace,
            self.session.step_actions_log,
            self.session._last_grip_cmd,
        )
        was_halted = self.session._branch.halted
        was_stop = self.session.stop_on_success
        self.session._branch.halted = False
        self.session.stop_on_success = False
        hold_acts: list[np.ndarray] = []
        try:
            for _ in range(n_hold):
                h_act = self._hold_action_for_current_pose()
                res = self.session.step_actions("df_branch", [h_act])
                if res["executed"] > 0:
                    hold_acts.append(self.session.trace["actions"][-1].copy())
            if bool(self.backend.env._check_success()):
                return hold_acts
            # Hold perturbed success -> roll back bit-exactly!
            restore_full_snapshot(self.backend, self.session, pre_hold_snap)
            return []
        finally:
            self.session._branch.halted = was_halted
            self.session.stop_on_success = was_stop

    def schemas(self) -> list[dict[str, Any]]:
        def schema(
            name: str,
            desc: str,
            props: dict[str, Any],
            req: list[str],
        ) -> dict[str, Any]:
            return {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": req,
                    "additionalProperties": False,
                },
            }

        text = {"type": "string"}
        specs = [
            schema(
                "branch_observation",
                "[Call Head / Context] Inspect live RGB views, proprioception, RewindTree anchors, intra-episode probe cache, and the initial 5-Frame History Filmstrip (F_0..F_4).",
                {},
                [],
            ),
            schema(
                "select_initial_anchor",
                "[Call Head] Re-anchor root S_0 to an earlier clean frame (`frame_index` 0..4 from the 5-frame filmstrip, or local `rewind_steps` / `target_step` in the 16-step history pool; allowed before S_1 is committed). Prefer local rewind (`F_2/F_1` or `rewind_steps=64/128`) to preserve the student prefix.",
                {
                    "frame_index": {"type": "integer", "minimum": 0, "maximum": 4},
                    "rewind_steps": {"type": "integer", "minimum": 16, "maximum": 2000},
                    "target_step": {"type": "integer", "minimum": 0, "maximum": 4000},
                    "diagnosis": text,
                },
                ["diagnosis"],
            ),
            schema(
                "robot_capabilities",
                "[Context] Inspect PandaOmron 20Hz OSC joint margins, EEF pose, and Boolean task_success.",
                {},
                [],
            ),
            schema(
                "observe_geometry",
                "[Context] Calibrated RGB-D ray unprojection at `[u, v]` top-left pixels (strictly non-privileged).",
                {
                    "camera": text,
                    "pixels": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                },
                ["camera", "pixels"],
            ),
            schema(
                "define_program",
                "[Rescue Node] Define a non-privileged Python stage program; all 20Hz physical contact primitives and round-registered skills auto-load.",
                {"name": text, "source": text},
                ["name", "source"],
            ),
            schema(
                "read_program",
                "[Rescue Node] Read a previously defined stage program version.",
                {"version": text},
                ["version"],
            ),
            schema(
                "run_feedback_program",
                "[Rescue Node] Execute one bounded stage program from the active RewindTree anchor. Pass either `source` (+ optional `name`) directly in ONE call, or `version` from `define_program`. Captures 20-step micro-snapshots (tau_1, tau_2, ...) and returns an Attempt Process Strip + Cleanliness Report.",
                {"version": text, "name": text, "source": text},
                [],
            ),
            schema(
                "decide_rewind",
                "[Rewind Head] Mandatory explicit decision after any incomplete stage attempt: `COMMIT_END` (only for verified forward gain or new grasp; max 4 stages), `COMMIT_SUBSTEP` (slice at `tau_1`/`tau_2` & discard tail), `REWIND_CURRENT` (discard failed attempt & retry; child anchors auto-backtrack to parent after 3 failed retries), or `REWIND_TO` (restore ancestor `S_0`/`S_1`).",
                {
                    "op": {
                        "type": "string",
                        "enum": ["COMMIT_END", "COMMIT_SUBSTEP", "REWIND_CURRENT", "REWIND_TO"],
                    },
                    "target_ref": text,
                    "tag": text,
                    "force": {"type": "boolean"},
                },
                ["op", "target_ref", "tag"],
            ),
            schema(
                "inspect_vla_return_card",
                "[Return Head] Render live 3-view calibrated 6D 4xVLA trajectory projection card (`SlotDepth / TipGap` + `WristRot`) and Return Readiness verdict.",
                {},
                [],
            ),
            schema(
                "execute_vla_return",
                "[Return Head] Hand control to closed-loop 20Hz student VLA (`pi0.5`) guarded by CallHead12 + sentinel. Supports Multi-Cycle Return->VLA->re-Call: runs until task success or next bottleneck recall (omit `max_steps` or pass 0 for full remaining horizon), retaining clean forward [VLA] segments as new anchors or rewinding unprogressive stalls to S_k.",
                {"max_steps": {"type": "integer", "minimum": 0, "maximum": 4096}},
                [],
            ),
            schema(
                "record_episodic_note",
                "[Inner-Loop Note] Record a concise non-privileged physical contact observation for the specialist coach.",
                {"note": text},
                ["note"],
            ),
            schema(
                "report_playbook_status",
                "[Playbook Guard] Grade a mounted 4-Node Playbook skill or contract (`useful`, `misleading`, `wrong`, `not_applicable`). Repeated `wrong` grades trip the retry circuit breaker.",
                {
                    "grade": {
                        "type": "string",
                        "enum": ["useful", "misleading", "wrong", "not_applicable"],
                    },
                    "target": text,
                    "note": text,
                },
                ["grade"],
            ),
        ]
        return specs

    # ---- Node a: Call Head ----
    def _handle_select_initial_anchor(
        self,
        frame_index: int | None,
        diagnosis: str,
        *,
        rewind_steps: int | None = None,
        target_step: int | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        if self.pending_attempt:
            raise RuntimeError("Resolve pending attempt via `decide_rewind` before changing root anchor")
        if len(self.tree.active_ancestor_chain()) > 1:
            raise RuntimeError("Root S_0 can only be re-selected before S_1 is committed (or after REWIND_TO S_0)")
        frames = self.stage1_info.film_frames
        hist = getattr(self.stage1_info, "history_records", None) or []
        chosen: dict[str, Any] | None = None
        selected_idx = self.selected_f_idx
        selection_mode = "film_frame"

        if (rewind_steps is not None or target_step is not None) and hist:
            chosen = find_progressive_history_backstep(
                hist,
                self.s0_step,
                self.root_backstep_count,
                explicit_rewind_steps=rewind_steps,
                explicit_target_step=target_step,
            )
            if chosen is None:
                raise ValueError(f"No earlier history snapshot before step={self.s0_step}")
            selection_mode = "history_rewind"
            selected_idx = min(
                range(len(frames)),
                key=lambda i: abs(int(frames[i]["step"]) - int(chosen["step"])),
            )
        else:
            if frame_index is None:
                if rewind_steps is not None or target_step is not None:
                    # Fallback to film_frames when history_records is not populated (e.g., synthetic tests)
                    t_step = (
                        int(target_step)
                        if target_step is not None
                        else max(0, int(self.s0_step) - int(rewind_steps or 64))
                    )
                    earlier_f = [i for i, f in enumerate(frames) if int(f["step"]) < int(self.s0_step)]
                    if not earlier_f:
                        raise ValueError(f"No earlier film frame before step={self.s0_step}")
                    frame_index = min(earlier_f, key=lambda i: abs(int(frames[i]["step"]) - t_step))
                    selection_mode = "film_rewind_fallback"
                else:
                    raise ValueError("Provide `frame_index` (0..4) or `rewind_steps`/`target_step`")
            if not (0 <= frame_index < len(frames)):
                raise ValueError(f"frame_index must be in 0..{len(frames) - 1}")
            chosen = frames[frame_index]
            selected_idx = int(frame_index)

        restore_full_snapshot(self.backend, self.session, chosen["full_snap"])
        self._sync_ch12_to_frame(chosen, anchor_id="S_0")
        self._last_failed_probe_state = None
        self.selected_f_idx = selected_idx
        self.s0_step = int(chosen["step"])
        self._sync_root_retry_limit_for_frame()
        chosen_prog = self._resolve_frame_progress(chosen)
        self.tree.init_root(
            chosen["full_snap"],
            fork_step=self.s0_step,
            student_prefix_actions=chosen["full_snap"]["step_actions_log"],
            progress_score=chosen_prog,
            opening_m=float(chosen["opening_m"]),
            tag=f"{'H' if selection_mode == 'history_rewind' else f'F_{selected_idx}'}@{self.s0_step}:{diagnosis[:55]}",
        )
        self.memory_ops_log.append(
            {
                "op": "SELECT_INITIAL_ANCHOR",
                "mode": selection_mode,
                "frame_index": selected_idx,
                "s0_step": self.s0_step,
            }
        )
        data = {
            "selected_frame_index": selected_idx,
            "selection_mode": selection_mode,
            "s0_step": self.s0_step,
            "vlm_progress": chosen_prog,
            "remaining_steps": self.session.max_steps - self.session.total_steps,
            "anchor_table": self.tree.format_anchor_table_for_prompt(),
            "post_state": public_observation(self.backend.observe(), self.session.total_steps),
        }
        return data, self.current_images()

    # ---- Node b: Rescue ----
    def _execute_stage_program(self, **kwargs: Any) -> dict[str, Any]:
        """Runtime seam: execution still passes through this service's checkpoint gate."""
        return run_stage_program(self, **kwargs)

    def _handle_run_stage_program(self, version: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
        if self.pending_attempt:
            raise RuntimeError(
                f"Uncommitted attempt from `{self.tree.active_anchor_id}` is still pending! "
                "You MUST call `decide_rewind(op=..., target_ref=..., tag=...)` "
                "(`COMMIT_END`, `COMMIT_SUBSTEP`, `REWIND_CURRENT`, or `REWIND_TO`) before running another program."
            )
        if self.status == "succeeded":
            return {"status": "already_succeeded", "task_success": True}, []
        if self.tree.root_exhausted:
            self.status = "abandoned"
            self.observer.stop("root_anchor_retries_exhausted")
            return {
                "status": "abandoned",
                "stop_reason": "root_anchor_retries_exhausted",
                "task_success": False,
            }, []
        if self.max_total_attempts is not None and self.attempt_count >= self.max_total_attempts:
            self.status = "abandoned"
            self.observer.stop("max_total_attempts_reached")
            return {
                "status": "abandoned",
                "stop_reason": "max_total_attempts_reached",
                "attempt_count": self.attempt_count,
                "max_total_attempts": self.max_total_attempts,
                "task_success": False,
            }, []
        if self.session.total_steps >= self.session.max_steps:
            raise RuntimeError(
                f"Episode step budget ({self.session.max_steps}, aligned to env.horizon) exhausted; "
                "call `decide_rewind(op='REWIND_TO', ...)`"
            )

        base_node = self.tree.active_node
        start_views = render_top_left_views(self.backend)
        start_prop = extract_proprio_summary(self.backend)

        self.session.clear_attempt_buffers()
        self._ch12_attempt_micro_snaps.clear()
        self._ch12_attempt_end_snap = None
        self._sync_ch12_to_anchor(base_node.anchor_id)
        self.session.attempt_eef_positions.append(np.asarray(start_prop["eef_pos"], dtype=np.float64))
        self.session.attempt_eef_quats.append(np.asarray(start_prop["eef_quat"], dtype=np.float64))
        self.session.attempt_step_opening.append(float(start_prop["opening_m"]))

        self.session._branch.halted = False
        self.session.terminal_reason = None
        self.session.stop_on_success = True
        self.session.micro_capture_active = True

        self.attempt_count += 1
        step_budget = min(220, max(5, self.session.max_steps - self.session.total_steps))
        prog_max_calls = 160
        prog_timeout = 480.0
        try:
            run_rec = self._execute_stage_program(
                version=version,
                expected_control_step=self.session.total_steps,
                max_calls=prog_max_calls,
                max_steps=step_budget,
                timeout_seconds=prog_timeout,
            )
        finally:
            self.session.micro_capture_active = False
            self.session.stop_on_success = False
            self.session._branch.halted = False

        exec_steps = len(self.session.attempt_step_actions)
        task_ok = bool(self.backend.env._check_success()) or (self.session.terminal_reason == "success")

        if exec_steps == 0:
            # Zero-step validation/syntax errors did not touch physics; do not burn real attempt budget.
            self.attempt_count = max(0, self.attempt_count - 1)
            data = {
                "program_ok": bool(run_rec.get("program_ok")),
                "error": run_rec.get("error"),
                "stdout": run_rec.get("stdout", ""),
                "result": run_rec.get("result"),
                "executed_steps": 0,
                "task_success": task_ok,
                "pending_rewind_decision": False,
                "active_anchor_id": self.tree.active_anchor_id,
                "remaining_steps": self.session.max_steps - self.session.total_steps,
            }
            return data, []

        # If task succeeded right inside this stage program, run settled hold & auto-commit winning trunk!
        if task_ok:
            hold_acts = self._run_settled_success_hold(hold_steps=8)
            for h_act in hold_acts:
                self.session.attempt_step_actions.append(h_act.copy())
                self.session.attempt_step_states.append({})
                self.session.attempt_step_rgb_side.append(None)
                self.session.attempt_step_rgb_wrist.append(None)
                prop_h = extract_proprio_summary(self.backend)
                self.session.attempt_eef_positions.append(np.asarray(prop_h["eef_pos"], dtype=np.float64))
                self.session.attempt_eef_quats.append(np.asarray(prop_h["eef_quat"], dtype=np.float64))
                self.session.attempt_step_opening.append(float(prop_h["opening_m"]))
                self.session.attempt_step_stopped.append(bool(prop_h["fingers_stopped"]))

        end_views = render_top_left_views(self.backend)
        end_snap = make_full_snapshot(
            self.backend,
            self.session.trace,
            self.session.step_actions_log,
            self.session._last_grip_cmd,
        )
        self.session.attempt_step_states[-1] = end_snap
        self.session.attempt_step_rgb_side[-1] = end_views["left"]
        self.session.attempt_step_rgb_wrist[-1] = end_views["wrist"]
        if self.callhead12_runtime is not None:
            self._ch12_attempt_end_snap = self.callhead12_runtime.snapshot_state()

        # Batch-query VLM progress across micro-snapshots + end frame in one fast GPU-1 call
        dual_queries = [img for _, img in self.session.attempt_step_dual] + [
            make_dual_256(end_views["left"], end_views["wrist"])
        ]
        yh_scores = self._query_progress(dual_queries)
        step_progs = [float(base_node.progress_score)] * len(self.session.attempt_step_actions)
        for (s_idx, _), p_val in zip(self.session.attempt_step_dual, yh_scores[:-1], strict=False):
            if 0 <= s_idx < len(step_progs):
                step_progs[s_idx] = float(p_val)
        end_prog = 1.0 if task_ok else float(yh_scores[-1])
        step_progs[-1] = end_prog

        att_trace = self.tree.record_attempt_trace(
            step_actions=self.session.attempt_step_actions,
            step_states=self.session.attempt_step_states,
            step_progress=step_progs,
            step_opening_m=self.session.attempt_step_opening[1:],
            step_fingers_stopped=self.session.attempt_step_stopped,
            step_rgb_side=self.session.attempt_step_rgb_side,
            step_rgb_wrist=self.session.attempt_step_rgb_wrist,
            start_rgb_side=start_views["left"],
            eef_positions=self.session.attempt_eef_positions,
            eef_quats=self.session.attempt_eef_quats,
        )

        prog_res = run_rec.get("result")
        progress_avail = bool(self._progress_fn is not None or is_progress_server_enabled(self.progress_url))
        clean_rep = self.cleanliness_scorer.score_attempt(
            actions=att_trace.all_actions,
            eef_positions=self.session.attempt_eef_positions,
            eef_quats=self.session.attempt_eef_quats,
            opening_trace_m=self.session.attempt_step_opening,
            start_progress=float(base_node.progress_score),
            end_progress=end_prog,
            micro_snapshots=att_trace.micro_snapshots,
            task_succeeded=task_ok,
            stage_result=prog_res,
            progress_available=progress_avail,
        )
        att_trace.cleanliness = clean_rep.to_dict()
        stage_reused = list(self._version_reused_skills.get(str(version), []))
        if self._native_loaded_skills_current_stage:
            for nat_name in self._native_loaded_skills_current_stage:
                if nat_name not in stage_reused:
                    stage_reused.append(nat_name)
                if nat_name not in self.skills_reused_in_ep:
                    self.skills_reused_in_ep.append(nat_name)
            self._native_loaded_skills_current_stage = []
        if self._active_surfaced_strategy_skills:
            for strat_name in self._active_surfaced_strategy_skills:
                if strat_name not in stage_reused:
                    stage_reused.append(strat_name)
                if strat_name not in self.skills_reused_in_ep:
                    self.skills_reused_in_ep.append(strat_name)
            self._active_surfaced_strategy_skills = []
        att_trace.reused_skills = stage_reused
        ctrl_now = PandaArmControl(self.backend).description()
        near_jnts = [
            j["name"].replace("robot0_", "")
            for j in ctrl_now.get("arm_joints", [])
            if j.get("near_limit")
        ]
        att_trace.symptoms = (
            []
            if task_ok
            else classify_attempt_symptoms(
                opening_trace_m=self.session.attempt_step_opening,
                end_opening_m=att_trace.end_opening_m,
                empty_pinch_steps=clean_rep.empty_pinch_steps,
                idle_stall_steps=clean_rep.idle_stall_steps,
                delta_progress=end_prog - float(base_node.progress_score),
                executed_steps=len(att_trace.all_actions),
                stage_result=prog_res,
                near_limit_joints=near_jnts,
                progress_available=progress_avail,
                net_disp_m=clean_rep.net_disp_m,
                total_rot_deg=clean_rep.total_rot_deg,
            )
        )
        self.attempt_cleanliness_history.append(clean_rep.to_dict())
        self.symptoms_by_attempt.append(
            {
                "attempt": self.attempt_count,
                "anchor_id": base_node.anchor_id,
                "executed_steps": len(att_trace.all_actions),
                "symptoms": list(att_trace.symptoms),
                "reused_skills": list(stage_reused),
                "task_success": bool(task_ok),
                "delta_progress": round(float(end_prog) - float(base_node.progress_score), 4),
            }
        )

        content: list[dict[str, str]] = []
        if isinstance(prog_res, dict) and prog_res.get("autorescue_show_spec"):
            cam_alias = "left"
            cam_full = str(prog_res.get("camera", "robot0_agentview_left"))
            if "right" in cam_full:
                cam_alias = "right"
            elif "hand" in cam_full:
                cam_alias = "wrist"
            ov = render_reprojection_overlay(end_views[cam_alias], prog_res.get("projections", []))
            content.extend(png_image_content(ov, f"show_overlay_{prog_res.get('tag', 'reproj')}"))

        if task_ok:
            if stage_reused:
                self.specialist_invocations_log.append(
                    {
                        "attempt": self.attempt_count,
                        "op": "TASK_SUCCEEDED",
                        "skill_names": list(stage_reused),
                        "stage_advanced": True,
                        "episode_rescued": True,
                    }
                )
            if self.inner_store is not None and stage_reused:
                self.inner_store.record_specialist_skill_outcome(
                    task=self.task,
                    source_episode=f"{self.task}_s{self.seed:03d}",
                    skill_names=stage_reused,
                    stage_advanced=True,
                    episode_rescued=True,
                )
            commit_res = self.tree.apply_memory_op(
                "COMMIT_END",
                checkpoint_tag="rescue_stage_succeeded",
                allow_terminal_commit=True,
            )
            self.memory_ops_log.append(commit_res)
            self.pending_attempt = False
            self.status = "succeeded"
            self.session._branch.finished = True
            self.observer.stop("succeeded")
            content.extend(self.current_images())
            data = {
                "program_ok": bool(run_rec.get("program_ok")),
                "result": prog_res,
                "stdout": run_rec.get("stdout", ""),
                "executed_steps": len(att_trace.all_actions),
                "task_success": True,
                "status": "succeeded",
                "committed_anchor_id": commit_res["active_anchor_id"],
                "cleanliness": clean_rep.to_dict(),
                "post_state": public_observation(self.backend.observe(), self.session.total_steps),
            }
            return data, content

        self.pending_attempt = True
        strip_rgb = self.tree.render_attempt_strip()
        if strip_rgb is not None:
            strips_dir = self.root / "attempt_strips"
            strips_dir.mkdir(parents=True, exist_ok=True)
            strip_path = strips_dir / f"attempt_{self.attempt_count:02d}.png"
            Image.fromarray(np.asarray(strip_rgb, dtype=np.uint8)).save(strip_path, format="PNG", optimize=True)
            old_strips = sorted(strips_dir.glob("attempt_*.png"))
            for stale_p in old_strips[:-4]:
                stale_p.unlink(missing_ok=True)
            content.extend(png_image_content(strip_rgb, "attempt_process_strip_start_tau_end"))
        content.extend(self.current_images())

        post_obs = public_observation(self.backend.observe(), self.session.total_steps)
        substeps_info = {
            ref: {
                "offset_steps": s.offset_steps,
                "global_step": s.global_step,
                "vlm_progress": round(s.progress_score, 4),
                "opening_mm": round(s.opening_m * 1000.0, 1),
                "fingers_stopped": s.fingers_stopped,
            }
            for ref, s in sorted(att_trace.micro_snapshots.items(), key=lambda kv: kv[1].offset_steps)
        }
        data = {
            "program_ok": bool(run_rec.get("program_ok")),
            "error": run_rec.get("error"),
            "result": prog_res,
            "stdout": run_rec.get("stdout", ""),
            "executed_steps": len(att_trace.all_actions),
            "attempt_budget": (
                f"{self.attempt_count}/{self.max_total_attempts}"
                if self.max_total_attempts is not None
                else f"{self.attempt_count}/unbounded"
            ),
            "task_success": False,
            "pending_rewind_decision": True,
            "progress_available": progress_avail,
            "symptoms": list(att_trace.symptoms),
            "available_substeps": substeps_info,
            "cleanliness": clean_rep.to_dict(),
            "anchor_table": self.tree.format_anchor_table_for_prompt(),
            "remaining_steps": self.session.max_steps - self.session.total_steps,
            "post_state": post_obs,
        }
        return data, content

    # ---- Node c: Rewind Head ----
    def _handle_decide_rewind(
        self,
        op: str,
        target_ref: str,
        tag: str,
        force: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        op_u = str(op).strip().upper()
        if op_u == "COMMIT_END" and self.tree.last_attempt is not None:
            clean_info = self.tree.last_attempt.cleanliness
            if clean_info and not clean_info.get("allow_commit_end", True) and not force:
                raise ValueError(
                    f"Rewind Head Cleanliness Guard blocked `COMMIT_END` ({clean_info.get('recommendation_reason')}). "
                    "Use `REWIND_CURRENT` to discard this unverified/regressing attempt (or `COMMIT_SUBSTEP` if a mid-step succeeded)."
                )

        pending_att = self.tree.last_attempt
        pending_skills = list(pending_att.reused_skills) if pending_att is not None else []
        pending_symptoms = list(pending_att.symptoms) if pending_att is not None else []
        # Capture joint-limit state BEFORE rewinding to the safe anchor S_0, otherwise
        # `require_near_limit=True` relief skills would be silently filtered out after rewind!
        pre_rewind_near_limit = False
        try:
            ctrl_pre = PandaArmControl(self.backend).description()
            pre_rewind_near_limit = any(
                bool(j.get("near_limit")) for j in ctrl_pre.get("arm_joints", [])
            )
        except Exception:
            pass

        res = self.tree.apply_memory_op(
            op_u,
            target_ref=target_ref,
            checkpoint_tag=tag,
            restore_fn=lambda snap: restore_full_snapshot(self.backend, self.session, snap),
        )
        self.pending_attempt = False
        if self.callhead12_runtime is not None:
            new_aid = str(self.tree.active_anchor_id)
            if op_u == "COMMIT_END" and self._ch12_attempt_end_snap is not None:
                self._ch12_anchor_snaps[new_aid] = self._ch12_attempt_end_snap
                self.callhead12_runtime.restore_state(self._ch12_attempt_end_snap)
            elif op_u == "COMMIT_SUBSTEP":
                sub_snap = self._ch12_attempt_micro_snaps.get(str(target_ref))
                if sub_snap is not None:
                    self._ch12_anchor_snaps[new_aid] = sub_snap
                    self.callhead12_runtime.restore_state(sub_snap)
                elif self._ch12_attempt_end_snap is not None:
                    self._ch12_anchor_snaps[new_aid] = self._ch12_attempt_end_snap
            elif op_u in ("REWIND_CURRENT", "REWIND_TO"):
                self._sync_ch12_to_anchor(new_aid)
        if op_u == "REWIND_TO":
            # Jumping to a different ancestor resets bottleneck probe cooldown;
            # REWIND_CURRENT back to the same stalled anchor preserves consecutive failure tier.
            self._last_failed_probe_state = None
        if pending_skills:
            self.specialist_invocations_log.append(
                {
                    "attempt": self.attempt_count,
                    "op": op_u,
                    "skill_names": list(pending_skills),
                    "stage_advanced": op_u in ("COMMIT_END", "COMMIT_SUBSTEP"),
                    "episode_rescued": False,
                }
            )
        if self.inner_store is not None and pending_skills:
            self.inner_store.record_specialist_skill_outcome(
                task=self.task,
                source_episode=f"{self.task}_s{self.seed:03d}",
                skill_names=pending_skills,
                stage_advanced=op_u in ("COMMIT_END", "COMMIT_SUBSTEP"),
                episode_rescued=False,
            )
            # Refresh in-memory registered_skills while strictly honoring frozen / include_candidates isolation
            eff_cands = (
                False
                if self.inner_store.is_playbook_frozen(self.task)
                else bool(self.include_candidates)
            )
            active_reg = list(
                self.inner_store.resolve_active_skills(self.task, include_candidates=eff_cands)
            )
            active_reg_names = {x["name"] for x in active_reg}
            self.skill_bundle["registered_skills"] = active_reg + [
                s
                for s in self.inner_store.list_specialist_skills(self.task, include_retired=False)
                if s["name"] not in active_reg_names and str(s.get("source") or "").strip()
            ]
        if op_u in ("REWIND_CURRENT", "REWIND_TO"):
            self.rewind_ops_count += 1
        elif op_u == "COMMIT_SUBSTEP":
            self.substep_commits_count += 1
        self.memory_ops_log.append(res)

        auto_backstep_info: dict[str, Any] | None = None
        if (
            res.get("root_exhausted")
            and self.enable_auto_root_backstep
            and self._has_earlier_root_anchor()
            and (self.max_total_attempts is None or self.attempt_count < self.max_total_attempts)
        ):
            old_f_idx = int(self.selected_f_idx)
            old_s0 = int(self.s0_step)
            hist = getattr(self.stage1_info, "history_records", None) or []
            chosen_prev = (
                find_progressive_history_backstep(hist, old_s0, self.root_backstep_count)
                if hist
                else None
            )
            if chosen_prev is not None:
                prev_f_idx = min(
                    range(len(self.stage1_info.film_frames)),
                    key=lambda i: abs(int(self.stage1_info.film_frames[i]["step"]) - int(chosen_prev["step"])),
                )
                backstep_source = "history_records"
            else:
                # Fallback to film_frames (>=32 steps earlier) when history_records is not populated.
                min_backstep_steps = 32
                earlier_far = [
                    idx
                    for idx in range(old_f_idx - 1, -1, -1)
                    if (old_s0 - int(self.stage1_info.film_frames[idx]["step"])) >= min_backstep_steps
                ]
                prev_f_idx = earlier_far[0] if earlier_far else max(0, old_f_idx - 1)
                chosen_prev = self.stage1_info.film_frames[prev_f_idx]
                backstep_source = "film_frames"
            restore_full_snapshot(self.backend, self.session, chosen_prev["full_snap"])
            self._sync_ch12_to_frame(chosen_prev, anchor_id="S_0")
            self._last_failed_probe_state = None
            self.selected_f_idx = prev_f_idx
            self.s0_step = int(chosen_prev["step"])
            self._sync_root_retry_limit_for_frame()
            self.root_backstep_count += 1
            prev_prog = self._resolve_frame_progress(chosen_prev)
            self.tree.init_root(
                chosen_prev["full_snap"],
                fork_step=self.s0_step,
                student_prefix_actions=chosen_prev["full_snap"]["step_actions_log"],
                progress_score=prev_prog,
                opening_m=float(chosen_prev["opening_m"]),
                tag=f"auto_backstep_{'H' if backstep_source == 'history_records' else f'F_{prev_f_idx}'}@{self.s0_step}",
            )
            auto_backstep_info = {
                "from_frame_index": old_f_idx,
                "from_s0_step": old_s0,
                "to_frame_index": prev_f_idx,
                "to_s0_step": self.s0_step,
                "step_delta": old_s0 - self.s0_step,
                "backstep_source": backstep_source,
                "backstep_count": self.root_backstep_count,
                "note": (
                    f"Root S_0 (step={old_s0}) exhausted retries; automatically rewound locally "
                    f"to earlier settled anchor step={self.s0_step} (-{old_s0 - self.s0_step} steps via {backstep_source})."
                ),
            }
            res["root_exhausted"] = False
            res["active_anchor_id"] = "S_0"
            res["global_step"] = self.s0_step
            res["anchor_retries_used"] = 0
            res["auto_root_backstep"] = auto_backstep_info
            self.memory_ops_log.append({"op": "AUTO_ROOT_BACKSTEP", **auto_backstep_info})

        if res.get("root_exhausted"):
            self.status = "abandoned"
            self.session._branch.finished = True
            self._deferred_stop_reason = "root_anchor_retries_exhausted"
        elif (
            op_u in ("REWIND_CURRENT", "REWIND_TO")
            and self.max_total_attempts is not None
            and self.attempt_count >= self.max_total_attempts
        ):
            self.status = "abandoned"
            self.session._branch.finished = True
            self._deferred_stop_reason = "max_total_attempts_reached"

        observed_symptoms: list[str] = []
        matched_specialists_payload: list[dict[str, Any]] = []
        self._active_surfaced_strategy_skills = []
        if op_u in ("REWIND_CURRENT", "REWIND_TO") and not res.get("root_exhausted"):
            for sym in pending_symptoms:
                if sym not in observed_symptoms:
                    observed_symptoms.append(sym)
            for f_rec in self.tree.active_node.failed_attempts:
                for sym in f_rec.get("symptoms") or []:
                    if sym not in observed_symptoms:
                        observed_symptoms.append(sym)
            if self.inner_store is not None and observed_symptoms:
                runtime_ctx: dict[str, Any] = {}
                try:
                    prop_now = extract_proprio_summary(self.backend)
                    open_now = float(prop_now.get("opening_m", 0.08))
                    runtime_ctx["hand_state"] = infer_hand_state(open_now)
                except Exception:
                    pass
                post_rewind_near_limit = False
                try:
                    ctrl_desc = PandaArmControl(self.backend).description()
                    post_rewind_near_limit = any(
                        bool(j.get("near_limit")) for j in ctrl_desc.get("arm_joints", [])
                    )
                except Exception:
                    pass
                runtime_ctx["near_limit"] = bool(
                    post_rewind_near_limit
                    or pre_rewind_near_limit
                    or ("kinematic_limit" in observed_symptoms)
                )
                for sk in self.inner_store.match_specialist_skills(
                    self.task,
                    observed_symptoms,
                    max_matches=2,
                    runtime_context=runtime_ctx or None,
                ):
                    st = sk.get("stats") or {}
                    src_txt = str(sk.get("source") or "").strip()
                    sk_kind = str(sk.get("skill_kind") or ("code" if src_txt else "strategy"))
                    if self.native_agent_skills_mounted:
                        # Progressive Disclosure (native Codex `.agents/skills/`): emit compact pointer only
                        # (no forced full-text `guidance`/`source` dump, no passive attribution).
                        card = {
                            "name": sk["name"],
                            "skill_kind": sk_kind,
                            "scope": str(sk.get("scope") or ("cross_task" if sk.get("task") == "*" else "task_probation")),
                            "native_skill_path": f".agents/skills/{sk['name']}/SKILL.md",
                            "preconditions": dict(sk.get("preconditions") or {"hand_state": "any", "require_near_limit": False}),
                            "use_when": str(sk.get("use_when") or ""),
                            "avoid_when": str(sk.get("avoid_when") or ""),
                        }
                    else:
                        card = {
                            "name": sk["name"],
                            "skill_kind": sk_kind,
                            "scope": str(sk.get("scope") or ("cross_task" if sk.get("task") == "*" else "task_probation")),
                            "trigger_symptoms": list(sk.get("trigger_symptoms", [])),
                            "preconditions": dict(sk.get("preconditions") or {"hand_state": "any", "require_near_limit": False}),
                            "use_when": str(sk.get("use_when") or ""),
                            "avoid_when": str(sk.get("avoid_when") or ""),
                            "guidance": str(sk.get("guidance") or ""),
                            "description": sk["description"],
                            "scoreboard": {
                                "invocations": int(st.get("invocations", 0) or 0),
                                "stage_advances": int(st.get("stage_advances", 0) or 0),
                                "episode_rescues": int(st.get("episode_rescues", 0) or 0),
                            },
                        }
                        if sk_kind == "code" and src_txt:
                            card["signature"] = src_txt.splitlines()[0].strip()
                            card["source"] = src_txt
                        else:
                            self._active_surfaced_strategy_skills.append(str(sk["name"]))
                    matched_specialists_payload.append(card)
                if matched_specialists_payload:
                    self.specialist_skills_surfaced.append(
                        {
                            "attempt": self.attempt_count,
                            "anchor_id": self.tree.active_anchor_id,
                            "observed_symptoms": list(observed_symptoms),
                            "runtime_context": dict(runtime_ctx),
                            "surfaced_skills": [m["name"] for m in matched_specialists_payload],
                        }
                    )

        data = {
            **res,
            "pending_rewind_decision": False,
            "observed_failure_symptoms": observed_symptoms,
            "matched_specialist_skills": matched_specialists_payload,
            "attempt_budget": (
                f"{self.attempt_count}/{self.max_total_attempts}"
                if self.max_total_attempts is not None
                else f"{self.attempt_count}/unbounded"
            ),
            "remaining_steps": self.session.max_steps - self.session.total_steps,
            "anchor_table": self.tree.format_anchor_table_for_prompt(),
            "post_state": public_observation(self.backend.observe(), self.session.total_steps),
        }
        probe_allowed_ops = ("COMMIT_END", "COMMIT_SUBSTEP") if self.auto_probe_on_substep else ("COMMIT_END",)
        if (
            self.auto_probe_return_enabled
            and op_u in probe_allowed_ops
            and self.status == "active"
            and not res.get("root_exhausted")
        ):
            probe_meta, probe_content = self._maybe_run_auto_probe_return(commit_op=op_u, commit_tag=tag)
            if probe_meta is not None:
                data["auto_probe_return"] = probe_meta
                if probe_meta.get("task_success"):
                    data["task_success"] = True
                    data["status"] = "succeeded"
                    data["return_outcome"] = "SUCCEEDED"
                    data["committed_vla_anchor_id"] = probe_meta.get("committed_anchor_id")
                    data["vla_executed_steps"] = probe_meta.get("vla_executed_steps")
                    data["remaining_steps"] = self.session.max_steps - self.session.total_steps
                    data["anchor_table"] = self.tree.format_anchor_table_for_prompt()
                    data["post_state"] = public_observation(
                        self.backend.observe(), self.session.total_steps
                    )
                    return data, self.current_images()
                if probe_meta.get("return_outcome") == "PARTIAL_PROGRESS_RETAINED_RECALL":
                    data["return_outcome"] = "PARTIAL_PROGRESS_RETAINED_RECALL"
                    data["active_anchor_id"] = self.tree.active_anchor_id
                    data["committed_vla_anchor_id"] = probe_meta.get("committed_vla_anchor_id")
                    data["kept_vla_steps"] = probe_meta.get("kept_vla_steps")
                    data["remaining_steps"] = self.session.max_steps - self.session.total_steps
                    data["anchor_table"] = self.tree.format_anchor_table_for_prompt()
                    data["post_state"] = public_observation(
                        self.backend.observe(), self.session.total_steps
                    )
                    return data, (probe_content or self.current_images())
        if res.get("root_exhausted"):
            return data, []
        if op_u == "REWIND_CURRENT" and not res.get("auto_backtracked_from") and auto_backstep_info is None:
            # Anchor state was already visually observed; skip duplicate 3-camera PNG flood!
            return data, []
        if op_u == "COMMIT_END" and self.status == "active":
            # COMMIT_END without retained VLA advancement leaves the robot at the exact post-attempt
            # state already visually shown at the end of run_attempt; skip duplicate 3-camera PNG flood!
            return data, []
        return data, self.current_images()

    def _current_ch12_stage_rank(self) -> tuple[int, int] | None:
        rt = getattr(self, "callhead12_runtime", None)
        if rt is None:
            return None
        st = getattr(rt, "last_stage_info", None)
        if isinstance(st, dict):
            return (int(st.get("stage_index", -1)), int(st.get("op_stage_sum", 0)))
        if hasattr(rt, "snapshot_state"):
            try:
                snap = rt.snapshot_state()
                if isinstance(snap, dict) and isinstance(snap.get("last_stage_info"), dict):
                    ls = snap["last_stage_info"]
                    return (int(ls.get("stage_index", -1)), int(ls.get("op_stage_sum", 0)))
            except Exception:
                return None
        return None

    def _maybe_run_auto_probe_return(
        self,
        *,
        commit_op: str,
        commit_tag: str,
    ) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
        """Zero-token post-commit VLA handback: succeed, retain verified sub-stage progress (Call k+1), or restore."""
        if not self.auto_probe_return_enabled or not self.allow_sim_return_rollback:
            return None, []
        student_cfg = self._get_student_config()
        if not student_cfg.is_available():
            return None, []
        rem_budget = self.session.max_steps - self.session.total_steps - 8
        probe_budget = (
            min(int(self.auto_probe_return_max_steps), max(0, rem_budget))
            if self.auto_probe_return_max_steps is not None
            else max(0, rem_budget)
        )
        if probe_budget < 16:
            return (
                {
                    "probed": False,
                    "skipped_reason": "insufficient_step_budget",
                    "remaining_steps": self.session.max_steps - self.session.total_steps,
                },
                [],
            )

        # V2.3 Zero-Hardcoding Adaptive Handback Cooldown (3-tier escalation + general breakthrough reset):
        #   - Tier 0 (0 fails): probe immediately on COMMIT_END (zero impact on smooth episodes).
        #   - Sub-stage breakthrough (gripper state flip empty<->holding, >=2cm open change, or optional
        #     Tracker12 stage advance): immediately resets cooldown back to Tier 0!
        #   - Tier 1 (1 fail at current bottleneck): require substantial progress (eef>=9cm, base>=12cm,
        #     or >=48 TEACHER steps since fail) before re-probing.
        #   - Tier 2 (>=2 consecutive fails at same bottleneck): pause automatic probes until a sub-stage
        #     breakthrough or macro spatial relocation (base>=22cm or eef>=18cm); explicit EXECUTE_VLA_RETURN
        #     remains always available.
        cur_prop = extract_proprio_summary(self.backend)
        _obs_p = self.backend.observe()
        _vals_p = getattr(_obs_p, "values", None)
        obs_vals_p = _vals_p if isinstance(_vals_p, dict) else (_obs_p if isinstance(_obs_p, dict) else {})
        cur_eef = np.asarray(cur_prop["eef_pos"], dtype=np.float64)
        cur_base = np.asarray(obs_vals_p.get("robot0_base_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
        cur_open = float(cur_prop["opening_m"])
        cur_hand = infer_hand_state(cur_open)
        cur_stage_rank = self._current_ch12_stage_rank()
        cur_step = int(self.session.total_steps)
        prev_consec_fails = 0
        if self._last_failed_probe_state is not None:
            prev_st = self._last_failed_probe_state
            prev_consec_fails = max(1, int(prev_st.get("consec_fails", 1)))
            eef_d = float(np.linalg.norm(cur_eef - prev_st["eef_pos"]))
            base_d = float(np.linalg.norm(cur_base - prev_st["base_pos"]))
            open_d = abs(cur_open - float(prev_st["opening_m"]))
            step_d = max(0, cur_step - int(prev_st.get("step", cur_step)))
            prev_hand = str(prev_st.get("hand_state") or infer_hand_state(float(prev_st["opening_m"])))
            prev_rank = prev_st.get("stage_rank")
            hand_flipped = bool((cur_hand != prev_hand) or (open_d >= 0.020))
            stage_advanced = bool(
                cur_stage_rank is not None and prev_rank is not None and tuple(cur_stage_rank) > tuple(prev_rank)
            )
            if hand_flipped or stage_advanced:
                self._last_failed_probe_state = None
                prev_consec_fails = 0
            elif prev_consec_fails == 1:
                if eef_d < 0.09 and base_d < 0.12 and step_d < 48:
                    self.probe_cooldown_skips += 1
                    return (
                        {
                            "probed": False,
                            "skipped_reason": "cooldown_tier1_escalated",
                            "consec_fails": prev_consec_fails,
                            "eef_delta_m": round(eef_d, 4),
                            "base_delta_m": round(base_d, 4),
                            "opening_delta_m": round(open_d, 4),
                            "step_delta": step_d,
                        },
                        [],
                    )
            else:
                if base_d < 0.22 and eef_d < 0.18:
                    self.probe_cooldown_skips += 1
                    return (
                        {
                            "probed": False,
                            "skipped_reason": "cooldown_tier2_bottleneck_paused",
                            "consec_fails": prev_consec_fails,
                            "eef_delta_m": round(eef_d, 4),
                            "base_delta_m": round(base_d, 4),
                            "opening_delta_m": round(open_d, 4),
                            "step_delta": step_d,
                        },
                        [],
                    )

        anchor_id = str(self.tree.active_anchor_id)
        anchor_step = int(self.session.total_steps)
        pre_guard_snap = make_full_snapshot(
            self.backend,
            self.session.trace,
            self.session.step_actions_log,
            self.session._last_grip_cmd,
        )
        pre_guard_ch12 = (
            self.callhead12_runtime.snapshot_state()
            if self.callhead12_runtime is not None
            else None
        )
        try:
            probe_data, probe_content = self._handle_execute_vla_return(
                max_steps=probe_budget,
                _is_auto_probe=True,
                _commit_op=commit_op,
                _commit_tag=commit_tag,
            )
            outcome = str(probe_data.get("return_outcome", ""))
            if outcome == "STALLED_REWOUND_TO_ANCHOR":
                self._last_failed_probe_state = {
                    "consec_fails": prev_consec_fails + 1,
                    "eef_pos": cur_eef.copy(),
                    "base_pos": cur_base.copy(),
                    "opening_m": cur_open,
                    "hand_state": cur_hand,
                    "stage_rank": cur_stage_rank,
                    "step": cur_step,
                }
            else:
                self._last_failed_probe_state = None
            return (
                {
                    "probed": True,
                    "anchor_id": anchor_id,
                    "anchor_step": anchor_step,
                    "vla_can_finish": bool(probe_data.get("task_success", False)),
                    "vla_local_progress_ok": bool(
                        probe_data.get("task_success", False)
                        or outcome == "PARTIAL_PROGRESS_RETAINED_RECALL"
                    ),
                    "task_success": bool(probe_data.get("task_success", False)),
                    "return_outcome": outcome,
                    "committed_anchor_id": probe_data.get("committed_anchor_id"),
                    "committed_vla_anchor_id": probe_data.get("committed_vla_anchor_id"),
                    "kept_vla_steps": int(probe_data.get("kept_vla_steps", 0)),
                    "vla_executed_steps": int(
                        probe_data.get(
                            "vla_executed_steps",
                            probe_data.get(
                                "kept_vla_steps",
                                probe_data.get("attempted_vla_steps_discarded", 0),
                            ),
                        )
                    ),
                    "progress_reason": probe_data.get("progress_reason"),
                    "abort_reason": probe_data.get("abort_reason"),
                },
                probe_content,
            )
        except Exception as exc:
            # Guarantee zero state corruption on transient student-server / RPC error
            if state_digest(self.backend) != pre_guard_snap["trace"]["observations"][-1]:
                restore_full_snapshot(self.backend, self.session, pre_guard_snap)
            if self.callhead12_runtime is not None and pre_guard_ch12 is not None:
                self.callhead12_runtime.restore_state(pre_guard_ch12)
            return (
                {
                    "probed": True,
                    "anchor_id": anchor_id,
                    "anchor_step": anchor_step,
                    "vla_can_finish": False,
                    "vla_local_progress_ok": False,
                    "task_success": False,
                    "return_outcome": "PROBE_ERROR_RESTORED",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                [],
            )

    def _get_student_config(self) -> StudentAdapterConfig:
        cfg = getattr(self, "student_config", None)
        if cfg is None:
            port = getattr(self, "openpi_port", 8765)
            cfg = StudentAdapterConfig(mode="openpi", openpi_port=int(port) if port is not None else None)
            self.student_config = cfg
        return cfg

    def _get_student_adapter(self) -> StudentAdapter:
        adapter = getattr(self, "student_adapter", None)
        if adapter is None:
            adapter = StudentAdapter(
                self._get_student_config(),
                openpi_client_factory=lambda port: (ensure_upstream_autodagger_on_path(), open_pi05_client(port))[1],
            )
            self.student_adapter = adapter
        return adapter

    # ---- Node d: Return Head (Pure Objective Facts + Switchable Sim Rollback / Real-Robot Brake) ----
    def _handle_inspect_return_card(self) -> tuple[dict[str, Any], list[dict[str, str]]]:
        self.return_inspections += 1
        pre_snap = make_full_snapshot(
            self.backend,
            self.session.trace,
            self.session.step_actions_log,
            self.session._last_grip_cmd,
        )
        try:
            views_rgbd = [
                ("View 1: Left Camera", rgbd_observe(self.backend, "robot0_agentview_left", [])),
                ("View 2: Right Camera", rgbd_observe(self.backend, "robot0_agentview_right", [])),
                ("View 3: Wrist Camera (6D HUD)", rgbd_observe(self.backend, "robot0_eye_in_hand", [])),
            ]
        finally:
            if state_digest(self.backend) != self.session.trace["observations"][-1]:
                restore_full_snapshot(self.backend, self.session, pre_snap)

        student_cfg = self._get_student_config()
        sample = self._get_student_adapter().sample_k_chunks(
            self.backend,
            k=4,
            seed_base=42_000 + self.seed * 100 + self.return_inspections,
            task=str(getattr(self, "task", "")),
            current_step=int(self.session.total_steps),
        )
        student_k = np.asarray(sample["chunks"], dtype=np.float64)

        ctrl = PandaArmControl(self.backend)
        p_eef, _ = ctrl.pose()
        _, r_base = ctrl.cc.get_controller_base_pose("right")
        last_act = (
            self.session.step_actions_log[-1]
            if self.session.step_actions_log
            else np.zeros(12, dtype=np.float64)
        )
        stats = compute_6d_vla_trajectory_stats(student_k, last_act, p_eef, r_base, horizon=16)
        prop = extract_proprio_summary(self.backend)
        anchor_lbl = (
            f"{self.tree.active_anchor_id}+pending"
            if self.pending_attempt
            else str(self.tree.active_anchor_id)
        )
        card_rgb, meta = render_6d_handback_card(
            views_rgbd,
            stats,
            task_lang=self.task_lang,
            anon_id=anchor_lbl,
            eef_speed_mps=0.0,
            grip_open_mm=float(prop["opening_m"] * 1000.0),
            progress_score=float(self.tree.active_node.progress_score),
        )
        meta["student_mode"] = student_cfg.mode
        meta["pending_rewind_decision"] = bool(self.pending_attempt)
        meta["sim_return_rollback_enabled"] = bool(self.allow_sim_return_rollback)
        cards_dir = self.root / "return_cards"
        cards_dir.mkdir(exist_ok=True)
        Image.fromarray(card_rgb).save(cards_dir / f"return_card_{self.return_inspections:02d}.png")
        return meta, png_image_content(card_rgb, "vla_6d_return_projection_card")

    def _evaluate_vla_return_partial_progress(
        self,
        *,
        chunk_records: list[dict[str, Any]],
        p_start: float,
        abort_reason: str,
        progress_signals_enabled: bool,
        use_ch12_monitor: bool,
        ch12_wake_threshold: float | None = None,
        ch12_triggered_by_rule: bool = False,
        ch12_num_stages: int = 1,
    ) -> dict[str, Any]:
        """Evaluate clean cut point `t_clean` (Boundary Lock #1: `idx >= 0`, i.e., `step >= t_hb`) & monotonic progress."""
        if len(chunk_records) <= 1:
            return {
                "should_retain": False,
                "best_idx": 0,
                "p_gain": 0.0,
                "kept_steps": 0,
                "reason": "no_vla_chunks",
            }

        init_rec = chunk_records[0]
        init_open = float(init_rec.get("opening_m", 0.0))
        started_holding = infer_hand_state(init_open) == "holding"
        start_stage = init_rec.get("ch12_stage") or {}
        start_stage_rank = (
            int(start_stage.get("stage_index", -1)),
            int(start_stage.get("op_stage_sum", 0)),
        )

        # 1. Select clean cut point `t_clean` (strictly clamped to `idx >= 0`, never rewinding before `t_hb`)
        if progress_signals_enabled:
            if use_ch12_monitor:
                # Prefer highest-progress frame at peak reached stage without dropping held object
                cands = list(range(1, len(chunk_records)))
                valid = [
                    i
                    for i in cands
                    if (not started_holding)
                    or (
                        int((chunk_records[i].get("ch12_stage") or {}).get("stage_index", -1)),
                        int((chunk_records[i].get("ch12_stage") or {}).get("op_stage_sum", 0)),
                    )
                    > start_stage_rank
                    or (infer_hand_state(float(chunk_records[i].get("opening_m", 0.0))) == "holding")
                ]
                best_idx = int(max(valid, key=lambda i: float(chunk_records[i]["progress"]))) if valid else 0
            else:
                best_idx = int(np.argmax([float(c["progress"]) for c in chunk_records]))
        elif use_ch12_monitor:
            best_idx = select_callhead12_return_cut_index(
                chunk_records,
                wake_threshold=ch12_wake_threshold,
                was_triggered_by_rule=ch12_triggered_by_rule,
                started_holding=started_holding,
                abort_reason=abort_reason,
            )
        else:
            # Pure monitor-only/zero-CallHead12 offline fallback: trim stall tail by abort reason
            reason_l = str(abort_reason or "").lower()
            if "dead_stall" in reason_l:
                trim_steps = 64
            elif "oscillation" in reason_l:
                trim_steps = 48
            elif any(k in reason_l for k in ("empty_grasp", "k_std_spike", "plateau", "cliff")):
                trim_steps = 32
            else:
                trim_steps = 0
            total_vla_off = int(chunk_records[-1].get("vla_offset", 0))
            target_off = max(0, total_vla_off - trim_steps)
            best_idx = 0
            for idx_i, rec in enumerate(chunk_records):
                if int(rec.get("vla_offset", 0)) <= target_off:
                    best_idx = idx_i

        best_rec = chunk_records[best_idx]
        kept_steps = int(best_rec.get("vla_offset", 0))
        p_gain = float(best_rec.get("progress", 0.0)) - float(p_start) if progress_signals_enabled else 0.0
        clean_open = float(best_rec.get("opening_m", 0.0))
        clean_stage = best_rec.get("ch12_stage") or {}
        clean_stage_rank = (
            int(clean_stage.get("stage_index", -1)),
            int(clean_stage.get("op_stage_sum", 0)),
        )
        ch12_stage_advanced = bool(use_ch12_monitor and clean_stage_rank > start_stage_rank)
        holding_preserved = bool(
            (not started_holding)
            or ch12_stage_advanced
            or (infer_hand_state(clean_open) == "holding")
        )

        # Physical displacement & detour over `[0 .. best_idx]`
        eef_pts = [
            np.asarray(c["eef_pos"], dtype=np.float64)
            for c in chunk_records[: best_idx + 1]
            if c.get("eef_pos") is not None
        ]
        if len(eef_pts) >= 2:
            pts_arr = np.stack(eef_pts, axis=0)
            eef_path = float(np.sum(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1)))
            eef_net = float(np.linalg.norm(pts_arr[-1] - pts_arr[0]))
            detour_ratio = float(eef_path / max(eef_net, 0.025)) if eef_path >= 0.04 else 1.0
        else:
            eef_net = 0.0
            detour_ratio = 1.0

        base_pts = [
            np.asarray(c["base_pos"], dtype=np.float64)
            for c in chunk_records[: best_idx + 1]
            if c.get("base_pos") is not None
        ]
        base_net = float(np.linalg.norm(base_pts[-1] - base_pts[0])) if len(base_pts) >= 2 else 0.0
        newly_grasped = bool(
            (not started_holding)
            and (infer_hand_state(clean_open) == "holding")
            and abs(clean_open - init_open) >= 0.015
        )

        # Fix #3b: adaptive VLM progress gain floor (scales cleanly to 12-15+ stage long-horizon tasks)
        min_keep_gain = float(getattr(self, "min_vla_return_keep_gain", 0.08))
        min_keep_steps = max(16, int(getattr(self, "min_vla_return_keep_steps", 32)))
        max_recalls = getattr(self, "max_return_partial_recalls", None)
        eff_keep_gain = max(
            0.04,
            min(min_keep_gain, 0.50 / float(max(1, ch12_num_stages))),
        )
        progress_advanced = bool(progress_signals_enabled and p_gain >= eff_keep_gain)

        # V2.2 anti-same-stage-drift guard:
        #   - Semantic milestones (`ch12_stage_advanced`, `progress_advanced`, `newly_grasped`) are ALWAYS eligible.
        #   - Pure-physical transit without stage/grasp milestone is NEVER retained after a drop/release rule
        #     (`R-release*`/`R-drop`/`R-fall`), requires clean low-detour transit, and is allowed at most TWICE
        #     per active `Tracker12` stage (allows approach + align while blocking infinite same-stage drift loops,
        #     and stays completely unbounded across stages!).
        abort_l = str(abort_reason or "").lower()
        is_drop_release_abort = any(k in abort_l for k in ("r-release", "r-drop", "r-fall"))
        active_pure_phys_stage_counts: dict[tuple[int, int], int] = {}
        phys_stage_map = getattr(self, "_vla_pure_phys_retain_stages", None)
        tree_obj = getattr(self, "tree", None)
        if use_ch12_monitor and isinstance(phys_stage_map, dict) and tree_obj is not None and hasattr(tree_obj, "active_ancestor_chain"):
            for node in tree_obj.active_ancestor_chain():
                aid = str(getattr(node, "anchor_id", ""))
                if aid in phys_stage_map:
                    st_key = phys_stage_map[aid]
                    active_pure_phys_stage_counts[st_key] = active_pure_phys_stage_counts.get(st_key, 0) + 1
        same_stage_pure_phys_blocked = bool(
            use_ch12_monitor
            and (not ch12_stage_advanced)
            and (not progress_advanced)
            and (not newly_grasped)
            and (active_pure_phys_stage_counts.get(clean_stage_rank, 0) >= 2)
        )
        physical_transit_ok = bool(
            kept_steps >= max(48, min_keep_steps)
            and holding_preserved
            and (not is_drop_release_abort)
            and (not same_stage_pure_phys_blocked)
            and (
                base_net >= 0.16
                or (eef_net >= 0.14 and detour_ratio <= 2.4)
            )
        )
        grasp_milestone_ok = bool(kept_steps >= min_keep_steps and holding_preserved and newly_grasped)

        # Respect optional hard cap if explicitly configured (default `None` = unbounded, zero hardcoding!)
        cap_ok = max_recalls is None or int(getattr(self, "return_partial_recalls", 0)) < int(max_recalls)
        min_steps_ok = kept_steps >= min_keep_steps

        reasons: list[str] = []
        if ch12_stage_advanced:
            reasons.append(f"ch12_stage:{start_stage_rank}->{clean_stage_rank}")
        if progress_advanced:
            reasons.append(f"progress_gain:{p_gain:+.3f}>={eff_keep_gain:.3f}")
        if grasp_milestone_ok:
            reasons.append(
                f"newly_grasped(open={clean_open:.3f}m,eef={eef_net:.2f}m,detour={detour_ratio:.2f})"
            )
        if physical_transit_ok:
            reasons.append(
                f"physical(base={base_net:.2f}m,eef={eef_net:.2f}m,detour={detour_ratio:.2f})"
            )

        is_pure_physical_only = bool(
            physical_transit_ok
            and (not ch12_stage_advanced)
            and (not progress_advanced)
            and (not grasp_milestone_ok)
        )
        should_retain = bool(
            best_idx > 0
            and cap_ok
            and min_steps_ok
            and holding_preserved
            and bool(reasons)
        )
        if reasons:
            final_reason = ",".join(reasons)
        elif not cap_ok:
            final_reason = "recall_cap_reached"
        elif not holding_preserved:
            final_reason = "dropped_held_object"
        elif same_stage_pure_phys_blocked:
            final_reason = f"same_stage_drift_blocked:{clean_stage_rank}"
        elif is_drop_release_abort:
            final_reason = "drop_release_without_stage_advance"
        else:
            final_reason = "insufficient_forward_progress"

        return {
            "should_retain": should_retain,
            "best_idx": best_idx,
            "p_gain": p_gain,
            "kept_steps": kept_steps,
            "ch12_stage_advanced": ch12_stage_advanced,
            "holding_preserved": holding_preserved,
            "is_pure_physical_only": is_pure_physical_only,
            "clean_stage_rank": clean_stage_rank,
            "eef_net_m": round(eef_net, 4),
            "base_net_m": round(base_net, 4),
            "detour_ratio": round(detour_ratio, 3),
            "reason": final_reason,
        }

    def _handle_execute_vla_return(
        self,
        max_steps: int | None = None,
        *,
        _is_auto_probe: bool = False,
        _commit_op: str = "",
        _commit_tag: str = "",
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        if self.pending_attempt:
            raise RuntimeError(
                "Call `decide_rewind` on the pending attempt before calling `execute_vla_return`"
            )

        self.return_executions += 1
        if _is_auto_probe:
            self.auto_probe_attempts += 1
        rem_budget = self.session.max_steps - self.session.total_steps - 8
        budget = (
            min(int(max_steps), max(0, rem_budget))
            if max_steps is not None and int(max_steps) > 0
            else max(0, rem_budget)
        )
        if budget < 16:
            raise RuntimeError("Fewer than 16 steps remain; rewind to an earlier anchor first")

        base_anchor_id = str(self.tree.active_anchor_id)
        base_global_step = int(self.session.total_steps)
        pre_vla_snap = make_full_snapshot(
            self.backend,
            self.session.trace,
            self.session.step_actions_log,
            self.session._last_grip_cmd,
        )
        init_views = render_top_left_views(self.backend)
        init_prop = extract_proprio_summary(self.backend)
        _obs0 = self.backend.observe()
        _vals0 = getattr(_obs0, "values", None)
        init_obs_vals = _vals0 if isinstance(_vals0, dict) else (_obs0 if isinstance(_obs0, dict) else {})
        prev_base_pos = np.asarray(init_obs_vals.get("robot0_base_pos", [0.0, 0.0, 0.0]), dtype=np.float64).copy()
        prev_base_quat = np.asarray(init_obs_vals.get("robot0_base_quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64).copy()

        progress_signals_enabled = (
            getattr(self, "_progress_fn", None) is not None
            or is_progress_server_enabled(getattr(self, "progress_url", ""))
        )
        # Fix #3a: ALWAYS query fresh `p_start` from the SAME progress source (never mix 1-risk & VLM progress!)
        p_start = (
            float(self._query_progress([make_dual_256(init_views["left"], init_views["wrist"])])[0])
            if progress_signals_enabled
            else 0.0
        )

        # Architecture B: unified CallHead12 monitor during VLA handback (with Boundary Lock #2 reset!)
        ch12_rt = getattr(self, "callhead12_runtime", None)
        use_ch12_monitor = ch12_rt is not None and self._get_student_config().mode == "openpi"
        pre_vla_ch12_snap = ch12_rt.snapshot_state() if ch12_rt is not None else None
        ch12_start_stage = (
            ch12_rt.prepare_for_vla_return(base_global_step) if use_ch12_monitor and ch12_rt is not None else None
        )
        ch12_wake_threshold: float | None = None
        ch12_triggered_by_rule = False
        cur_ch12_risk: float = 0.25

        vla_actions: list[np.ndarray] = []
        chunk_records: list[dict[str, Any]] = [
            {
                "step": int(self.session.total_steps),
                "vla_offset": 0,
                "full_snap": pre_vla_snap,
                "rgb_side": init_views["left"],
                "rgb_wrist": init_views["wrist"],
                "progress": p_start,
                "opening_m": float(init_prop["opening_m"]),
                "eef_pos": np.asarray(init_prop["eef_pos"], dtype=np.float64).copy(),
                "base_pos": prev_base_pos.copy(),
                "base_moving": False,
                "k_std": 0.025,
                **(
                    {
                        "callhead_risk": 0.25,
                        "ch12_stage": ch12_start_stage,
                        "ch12_state_snap": ch12_rt.snapshot_state(),
                    }
                    if use_ch12_monitor and ch12_rt is not None
                    else {}
                ),
            }
        ]

        hb_sentinel = OrthogonalDualSentinel(
            k_std_threshold=999.0 if use_ch12_monitor else 0.24,
            k_std_consecutive_chunks=3,
            progress_cliff_drop=0.16,
            plateau_window_steps=96,
            plateau_min_gain=0.030,
            warmup_steps=32,
            cooldown_steps=16,
            use_progress_signals=progress_signals_enabled,
        )

        cur_k_std = 0.025
        abort_reason = "vla_max_steps_reached"
        student_cfg = self._get_student_config()
        replan_stride = max(1, int(student_cfg.replan))

        def _capture_chunk_boundary() -> tuple[dict[str, Any], float, float, np.ndarray]:
            nonlocal prev_base_pos, prev_base_quat
            views = render_top_left_views(self.backend)
            yh_p = (
                float(self._query_progress([make_dual_256(views["left"], views["wrist"])])[0])
                if progress_signals_enabled
                else 0.0
            )
            prop = extract_proprio_summary(self.backend)
            _obs_now = self.backend.observe()
            _vals_now = getattr(_obs_now, "values", None)
            obs_vals_now = _vals_now if isinstance(_vals_now, dict) else (_obs_now if isinstance(_obs_now, dict) else {})
            cur_base_pos = np.asarray(
                obs_vals_now.get("robot0_base_pos", prev_base_pos), dtype=np.float64
            ).copy()
            cur_base_quat = np.asarray(
                obs_vals_now.get("robot0_base_quat", prev_base_quat), dtype=np.float64
            ).copy()
            recent_vla_acts = vla_actions[-16:]
            gated_base_cmd = max(
                (
                    float(np.linalg.norm(a[7:10]))
                    for a in recent_vla_acts
                    if len(a) >= 10 and (len(a) < 12 or float(a[11]) >= 0.0)
                ),
                default=0.0,
            )
            trans_disp = float(np.linalg.norm(cur_base_pos - prev_base_pos))
            q_prev_n = float(np.linalg.norm(prev_base_quat))
            q_now_n = float(np.linalg.norm(cur_base_quat))
            if q_prev_n > 1e-8 and q_now_n > 1e-8:
                dot_q = float(
                    np.clip(
                        abs(np.dot(prev_base_quat / q_prev_n, cur_base_quat / q_now_n)),
                        0.0,
                        1.0,
                    )
                )
                yaw_rad = 2.0 * float(np.arccos(dot_q))
            else:
                yaw_rad = 0.0
            base_disp_m = trans_disp + 0.5 * yaw_rad
            prev_base_pos = cur_base_pos
            prev_base_quat = cur_base_quat
            base_moving = bool(gated_base_cmd > 0.02 or base_disp_m > 0.004)
            snap_now = make_full_snapshot(
                self.backend,
                self.session.trace,
                self.session.step_actions_log,
                self.session._last_grip_cmd,
            )
            rec = {
                "step": int(self.session.total_steps),
                "vla_offset": len(vla_actions),
                "full_snap": snap_now,
                "rgb_side": views["left"],
                "rgb_wrist": views["wrist"],
                "progress": float(yh_p),
                "opening_m": float(prop["opening_m"]),
                "eef_pos": np.asarray(prop["eef_pos"], dtype=np.float64).copy(),
                "base_pos": cur_base_pos.copy(),
                "base_moving": base_moving,
                "k_std": round(cur_k_std, 5),
                "base_cmd_norm": round(float(gated_base_cmd), 5),
                "base_disp_m": round(float(base_disp_m), 5),
                **(
                    {
                        "callhead_risk": round(float(cur_ch12_risk), 4),
                        "ch12_stage": ch12_rt.current_stage_summary(),
                        "ch12_state_snap": ch12_rt.snapshot_state(),
                    }
                    if use_ch12_monitor and ch12_rt is not None
                    else {}
                ),
            }
            chunk_records.append(rec)
            return prop, gated_base_cmd, base_disp_m, cur_base_pos

        with self._get_student_adapter().open_rollout(
            self.backend,
            seed=20269800 + self.seed * 100 + self.return_executions,
            task=str(getattr(self, "task", "")),
            instruction=self.task_lang,
            start_step=int(self.session.total_steps),
            episode_index=self.return_executions,
        ) as student_run:
            for step_i in range(budget):
                cur_global_t = int(self.session.total_steps)
                if use_ch12_monitor:
                    act, step_meta = student_run.next_action(
                        self.backend,
                        compute_k_std=False,
                        return_siglip_grid=True,
                    )
                else:
                    act, step_meta = student_run.next_action(
                        self.backend,
                        compute_k_std=((step_i % replan_stride) == 0),
                    )
                if step_meta.get("k_std") is not None:
                    cur_k_std = float(step_meta["k_std"])

                ch12_called = False
                if use_ch12_monitor and ch12_rt is not None:
                    step_ans = ch12_rt.on_step(cur_global_t, self.backend.env)
                    dec_ans = step_ans
                    if (
                        (not step_ans.get("call"))
                        and step_meta.get("is_decision_point")
                        and step_meta.get("pi05_request") is not None
                        and step_meta.get("remaining_native_actions") is not None
                    ):
                        raw_env_obs = getattr(self.backend, "_last_obs", None) or self.backend.observe().values
                        dec_ans = ch12_rt.on_decision(
                            cur_global_t,
                            step_meta["pi05_request"],
                            step_meta.get("siglip_grid_fp16"),
                            step_meta["remaining_native_actions"],
                            raw_env_obs,
                        )
                    if dec_ans.get("risk") is not None:
                        cur_ch12_risk = float(np.clip(float(dec_ans["risk"]), 0.0, 1.0))
                    if dec_ans.get("call"):
                        r_name = str(dec_ans.get("reason") or "callhead12")
                        ch12_triggered_by_rule = r_name != "head"
                        if dec_ans.get("threshold") is not None:
                            ch12_wake_threshold = float(dec_ans["threshold"])
                        if ch12_triggered_by_rule:
                            cur_ch12_risk = 0.95
                        abort_reason = (
                            f"callhead12_recall:head(risk={cur_ch12_risk:.2f})"
                            if not ch12_triggered_by_rule
                            else f"callhead12_recall:{r_name}"
                        )
                        self.callhead12_return_recalls += 1
                        ch12_called = True

                if ch12_called:
                    if len(vla_actions) > 0 and chunk_records[-1]["vla_offset"] != len(vla_actions):
                        _capture_chunk_boundary()
                    break

                step_res = self.session.step_actions("df_branch", [act])
                if step_res["executed"] == 0:
                    abort_reason = "step_budget_reached"
                    break
                exec_act = self.session.trace["actions"][-1].copy()
                vla_actions.append(exec_act)

                if bool(self.backend.env._check_success()):
                    hold_acts = self._run_settled_success_hold(hold_steps=8)
                    vla_actions.extend(hold_acts)
                    end_prop = extract_proprio_summary(self.backend)
                    end_snap = make_full_snapshot(
                        self.backend,
                        self.session.trace,
                        self.session.step_actions_log,
                        self.session._last_grip_cmd,
                    )
                    commit_res = self.tree.commit_vla_segment(
                        sim_state=end_snap,
                        vla_actions=vla_actions,
                        progress_score=1.0,
                        opening_m=float(end_prop["opening_m"]),
                        tag="vla_auto_probe_completed" if _is_auto_probe else "vla_return_completed",
                    )
                    self.memory_ops_log.append(commit_res)
                    if ch12_rt is not None:
                        self._ch12_anchor_snaps[commit_res["active_anchor_id"]] = ch12_rt.snapshot_state()
                    if _is_auto_probe:
                        self.auto_probe_successes += 1
                        self.return_probe_labels.append(
                            {
                                "probe_index": self.auto_probe_attempts,
                                "anchor_id": base_anchor_id,
                                "global_step": base_global_step,
                                "commit_op": _commit_op,
                                "commit_tag": _commit_tag,
                                "vla_can_finish": True,
                                "vla_local_progress_ok": True,
                                "vla_executed_steps": len(vla_actions),
                                "abort_reason": None,
                                "progress_before": round(p_start, 4),
                                "opening_m": round(float(init_prop["opening_m"]), 4),
                                "eef_pos": [round(float(x), 4) for x in init_prop["eef_pos"]],
                            }
                        )
                    self.return_succeeded = True
                    self.status = "succeeded"
                    self.session._branch.finished = True
                    self.observer.stop("succeeded")
                    return (
                        {
                            "return_outcome": "SUCCEEDED",
                            "auto_probed": bool(_is_auto_probe),
                            "student_mode": student_cfg.mode,
                            "task_success": True,
                            "status": "succeeded",
                            "vla_executed_steps": len(vla_actions),
                            "committed_anchor_id": commit_res["active_anchor_id"],
                            "post_state": public_observation(
                                self.backend.observe(), self.session.total_steps
                            ),
                        },
                        self.current_images(),
                    )

                if len(vla_actions) % 16 == 0:
                    prop, gated_base_cmd, base_disp_m, _ = _capture_chunk_boundary()
                    dec = hb_sentinel.update(
                        step=len(vla_actions),
                        progress_score=float(chunk_records[-1]["progress"]),
                        k_std=cur_k_std,
                        eef_pos=np.asarray(prop["eef_pos"], dtype=np.float64),
                        opening_m=float(prop["opening_m"]),
                        fingers_stopped=bool(prop["fingers_stopped"]),
                        commanded_close=bool(exec_act[6] >= 0.2),
                        base_cmd_norm=gated_base_cmd,
                        base_disp_m=base_disp_m,
                    )
                    if dec.should_wake_teacher:
                        abort_reason = f"sentinel_reclaim:{','.join(dec.reasons)}"
                        break
                    # Silent dead-stall failsafe (protects CallHead12 fastdrop-v2 which disables R-stall!)
                    if len(chunk_records) >= 5:
                        recent_5 = chunk_records[-5:]
                        if all(not r.get("base_moving", False) for r in recent_5[1:]):
                            eef_span = max(
                                float(np.linalg.norm(recent_5[-1]["eef_pos"] - r["eef_pos"]))
                                for r in recent_5[:-1]
                            )
                            open_span = max(
                                abs(float(recent_5[-1]["opening_m"]) - float(r["opening_m"]))
                                for r in recent_5[:-1]
                            )
                            if eef_span < 0.015 and open_span < 0.003:
                                abort_reason = "sentinel_reclaim:vla_dead_stall"
                                break


        if not self.allow_sim_return_rollback:
            # Real-robot physical brake mode (`allow_sim_return_rollback=False`): NEVER restore simulator snapshots!
            self.return_partial_recalls += 1
            brake_views = render_top_left_views(self.backend)
            brake_p = (
                float(self._query_progress([make_dual_256(brake_views["left"], brake_views["wrist"])])[0])
                if progress_signals_enabled
                else 0.0
            )
            brake_prop = extract_proprio_summary(self.backend)
            brake_snap = make_full_snapshot(
                self.backend,
                self.session.trace,
                self.session.step_actions_log,
                self.session._last_grip_cmd,
            )
            commit_res = self.tree.commit_vla_segment(
                sim_state=brake_snap,
                vla_actions=vla_actions,
                progress_score=float(brake_p),
                opening_m=float(brake_prop["opening_m"]),
                tag=f"vla_physical_brake_+{len(vla_actions)}st",
            )
            self.memory_ops_log.append(commit_res)
            if ch12_rt is not None:
                self._ch12_anchor_snaps[commit_res["active_anchor_id"]] = ch12_rt.snapshot_state()
            recall_frames = select_5_key_frames(chunk_records, len(chunk_records) - 1)
            recall_strip = render_5frame_filmstrip(
                [
                    {
                        "step": int(f["step"]),
                        "progress": float(f["progress"]),
                        "opening_mm": float(f["opening_m"] * 1000.0),
                        "k_std": float(f["k_std"]),
                        "rgb_side": f["rgb_side"],
                        "rgb_wrist": f["rgb_wrist"],
                    }
                    for f in recall_frames
                ],
                task_lang=f"VLA->Teacher Physical Brake ({abort_reason})",
                tile_size=160,
            )
            content = [
                *png_image_content(recall_strip, "vla_to_teacher_physical_brake_filmstrip"),
                *self.current_images(),
            ]
            return (
                {
                    "return_outcome": "PHYSICAL_BRAKE_RECALL",
                    "sim_return_rollback_enabled": False,
                    "task_success": False,
                    "abort_reason": abort_reason,
                    "committed_vla_anchor_id": commit_res["active_anchor_id"],
                    "kept_vla_steps": len(vla_actions),
                    "progress_before_vla": round(p_start, 4),
                    "progress_after_vla": round(float(brake_p), 4),
                    "progress_gain": round(float(brake_p) - p_start, 4),
                    "remaining_steps": self.session.max_steps - self.session.total_steps,
                    "anchor_table": self.tree.format_anchor_table_for_prompt(),
                    "post_state": public_observation(self.backend.observe(), self.session.total_steps),
                },
                content,
            )

        # Simulation lossless rollback mode (`allow_sim_return_rollback=True`):
        # Unified Multi-Cycle Return -> VLA -> Re-Call evaluation (for BOTH auto_probe AND explicit handback!)
        eval_res = self._evaluate_vla_return_partial_progress(
            chunk_records=chunk_records,
            p_start=p_start,
            abort_reason=abort_reason,
            progress_signals_enabled=progress_signals_enabled,
            use_ch12_monitor=use_ch12_monitor,
            ch12_wake_threshold=ch12_wake_threshold,
            ch12_triggered_by_rule=ch12_triggered_by_rule,
            ch12_num_stages=(ch12_rt.num_stages if use_ch12_monitor and ch12_rt is not None else 1),
        )
        best_idx = int(eval_res["best_idx"])
        best_rec = chunk_records[best_idx]
        p_gain = float(eval_res["p_gain"])
        allow_retain = (not _is_auto_probe) or bool(getattr(self, "auto_probe_retain_partial_progress", True))
        should_retain = bool(allow_retain and eval_res["should_retain"])

        if _is_auto_probe:
            self.return_probe_labels.append(
                {
                    "probe_index": self.auto_probe_attempts,
                    "anchor_id": base_anchor_id,
                    "global_step": base_global_step,
                    "commit_op": _commit_op,
                    "commit_tag": _commit_tag,
                    "vla_can_finish": False,
                    "vla_local_progress_ok": bool(eval_res["should_retain"]),
                    "retained_as_vla_anchor": bool(should_retain),
                    "kept_vla_steps": int(eval_res["kept_steps"]) if should_retain else 0,
                    "progress_reason": str(eval_res["reason"]),
                    "vla_executed_steps": len(vla_actions),
                    "abort_reason": abort_reason,
                    "progress_before": round(p_start, 4),
                    "max_progress_gain": round(p_gain, 4),
                    "opening_m": round(float(init_prop["opening_m"]), 4),
                    "eef_pos": [round(float(x), 4) for x in init_prop["eef_pos"]],
                }
            )

        if should_retain:
            # Retain clean `[VLA]` segment up to `t_clean` (Pre-Wake Rewind cut point!) and enter Call k+1!
            self.return_partial_recalls += 1
            if _is_auto_probe:
                self.auto_probe_partial_recalls += 1
            restore_full_snapshot(self.backend, self.session, best_rec["full_snap"])
            kept_vla_acts = vla_actions[: int(best_rec["vla_offset"])]
            commit_res = self.tree.commit_vla_segment(
                sim_state=best_rec["full_snap"],
                vla_actions=kept_vla_acts,
                progress_score=float(best_rec["progress"]),
                opening_m=float(best_rec["opening_m"]),
                tag=f"vla_{'probe' if _is_auto_probe else 'partial'}_+{len(kept_vla_acts)}st",
            )
            self.memory_ops_log.append(commit_res)
            if ch12_rt is not None:
                best_ch12_snap = best_rec.get("ch12_state_snap")
                if best_ch12_snap is not None:
                    ch12_rt.restore_state(best_ch12_snap)
                    self._ch12_anchor_snaps[commit_res["active_anchor_id"]] = best_ch12_snap
                else:
                    self._ch12_anchor_snaps[commit_res["active_anchor_id"]] = ch12_rt.snapshot_state()
                if eval_res.get("is_pure_physical_only"):
                    phys_stage_map = getattr(self, "_vla_pure_phys_retain_stages", None)
                    if not isinstance(phys_stage_map, dict):
                        phys_stage_map = {}
                        self._vla_pure_phys_retain_stages = phys_stage_map
                    phys_stage_map[str(commit_res["active_anchor_id"])] = tuple(eval_res["clean_stage_rank"])

            recall_frames = select_5_key_frames(chunk_records, len(chunk_records) - 1)
            recall_strip = render_5frame_filmstrip(
                [
                    {
                        "step": int(f["step"]),
                        "progress": float(f["progress"]),
                        "opening_mm": float(f["opening_m"] * 1000.0),
                        "k_std": float(f["k_std"]),
                        "rgb_side": f["rgb_side"],
                        "rgb_wrist": f["rgb_wrist"],
                    }
                    for f in recall_frames
                ],
                task_lang=f"VLA->Teacher Re-Call ({abort_reason})",
                tile_size=160,
            )
            content = [
                *png_image_content(recall_strip, "vla_to_teacher_recall_filmstrip"),
                *self.current_images(),
            ]
            return (
                {
                    "return_outcome": "PARTIAL_PROGRESS_RETAINED_RECALL",
                    "auto_probed": bool(_is_auto_probe),
                    "sim_return_rollback_enabled": True,
                    "task_success": False,
                    "abort_reason": abort_reason,
                    "progress_reason": str(eval_res["reason"]),
                    "committed_vla_anchor_id": commit_res["active_anchor_id"],
                    "kept_vla_steps": len(kept_vla_acts),
                    "vla_executed_steps": len(vla_actions),
                    "discarded_tail_steps": max(0, len(vla_actions) - len(kept_vla_acts)),
                    "progress_before_vla": round(p_start, 4),
                    "progress_after_vla": round(float(best_rec["progress"]), 4),
                    "progress_gain": round(p_gain, 4),
                    "remaining_steps": self.session.max_steps - self.session.total_steps,
                    "anchor_table": self.tree.format_anchor_table_for_prompt(),
                    "post_state": public_observation(self.backend.observe(), self.session.total_steps),
                },
                content,
            )

        # Otherwise VLA made no meaningful forward progress -> losslessly restore pre-VLA anchor `S_k`!
        stall_views = None if _is_auto_probe else render_top_left_views(self.backend)
        restore_full_snapshot(self.backend, self.session, pre_vla_snap)
        if ch12_rt is not None and pre_vla_ch12_snap is not None:
            ch12_rt.restore_state(pre_vla_ch12_snap)
        content = (
            []
            if _is_auto_probe
            else [
                *png_image_content(stall_views["left"], "vla_stall_frame_before_rewind"),
                *self.current_images(),
            ]
        )
        return (
            {
                "return_outcome": "STALLED_REWOUND_TO_ANCHOR",
                "auto_probed": bool(_is_auto_probe),
                "sim_return_rollback_enabled": True,
                "task_success": False,
                "abort_reason": abort_reason,
                "progress_reason": str(eval_res["reason"]),
                "attempted_vla_steps_discarded": len(vla_actions),
                "restored_anchor_id": base_anchor_id,
                "max_progress_gain_during_vla": round(p_gain, 4),
                "remaining_steps": self.session.max_steps - self.session.total_steps,
                "anchor_table": self.tree.format_anchor_table_for_prompt(),
                "post_state": public_observation(self.backend.observe(), self.session.total_steps),
            },
            content,
        )

    # ---- Unified Tool Dispatcher ----
    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        internal = self.session.program_context is not None
        args = dict(arguments or {})
        branch = args.pop("branch_id", "df_branch")
        if branch != "df_branch":
            raise ValueError("Only 'df_branch' is active in AutoRescueService")

        self.calls += 1
        if not internal:
            self.external_calls += 1
        call_idx = self.calls
        t_start = time.monotonic()
        content: list[dict[str, str]] = []

        try:
            if (
                self.calls > self.max_calls
                or (not internal and self.external_calls > self.max_external_calls)
                or not self.observer.before_action()
            ):
                raise RuntimeError(f"Tool or token/time budget exhausted ({self.observer.reason})")

            if name == "branch_observation":
                obs = self.backend.observe()
                data: dict[str, Any] = {
                    **public_observation(obs, self.session.total_steps),
                    "active_anchor_id": self.tree.active_anchor_id,
                    "pending_rewind_decision": self.pending_attempt,
                    "available_anchors": sorted(
                        (k for k, v in self.tree.nodes.items() if not v.abandoned),
                        key=anchor_sort_key,
                    ),
                    "anchor_table": self.tree.format_anchor_table_for_prompt(),
                    "s0_step": self.s0_step,
                    "remaining_steps": self.session.max_steps - self.session.total_steps,
                    "initial_filmstrip_frames": self.stage1_info.film_summary,
                }
                if self.inner_store is not None and self.inner_store.episode_probe_cache:
                    data["recent_rgbd_probes"] = self.inner_store.episode_probe_cache
                if not internal:
                    if not self.filmstrip_shown:
                        self.filmstrip_shown = True
                        content.extend(
                            png_image_content(
                                self.stage1_info.filmstrip_rgb,
                                f"call_head_5frame_filmstrip_anchored_F_{self.selected_f_idx}_step_{self.s0_step}",
                            )
                        )
                    content.extend(self.current_images())

            elif name == "robot_capabilities":
                data = self.session.robot_capabilities()

            elif name == "observe_geometry":
                cam = resolve_camera(str(args["camera"]), self.backend.observe().rgb)
                pixels = list(args.get("pixels", []))
                pre_snap = make_full_snapshot(
                    self.backend,
                    self.session.trace,
                    self.session.step_actions_log,
                    self.session._last_grip_cmd,
                )
                try:
                    rgbd_res = rgbd_observe(self.backend, cam, pixels)
                finally:
                    if state_digest(self.backend) != self.session.trace["observations"][-1]:
                        restore_full_snapshot(self.backend, self.session, pre_snap)
                rgb_img = rgbd_res.pop("rgb")
                rgbd_res.pop("depth_m", None)
                if self.inner_store is not None and pixels:
                    self.inner_store.record_probe(cam, rgbd_res["points"])
                data = rgbd_res
                if not internal:
                    markers = [
                        (float(p["pixel_uv"][0]), float(p["pixel_uv"][1]), f"P{idx}")
                        for idx, p in enumerate(rgbd_res.get("points") or [])
                        if isinstance(p.get("pixel_uv"), (list, tuple)) and len(p["pixel_uv"]) >= 2
                    ]
                    content = png_image_content(annotate_pixel_ruler(rgb_img, markers=markers), cam)

            elif name == "correct_eef" and internal:
                data = execute_eef_chunk(self.session, **args)
                data["observation"] = public_observation(
                    self.backend.observe(), self.session.total_steps
                )

            elif name == "select_initial_anchor" and not internal:
                data, content = self._handle_select_initial_anchor(
                    int(args["frame_index"]) if args.get("frame_index") is not None else None,
                    str(args.get("diagnosis", "")),
                    rewind_steps=(
                        int(args["rewind_steps"]) if args.get("rewind_steps") is not None else None
                    ),
                    target_step=(
                        int(args["target_step"]) if args.get("target_step") is not None else None
                    ),
                )

            elif name == "define_program" and not internal:
                composed_src, reused_names = compose_stage_program(
                    str(args["source"]),
                    registered_skills=list(self.skill_bundle.get("registered_skills", [])),
                )
                for rname in reused_names:
                    if rname not in self.skills_reused_in_ep:
                        self.skills_reused_in_ep.append(rname)
                rec = self._program_store.define(
                    str(args["name"]),
                    composed_src,
                    self.program_scope,
                )
                self._version_reused_skills[str(rec["version"])] = list(reused_names)
                data = {
                    "version": rec["version"],
                    "name": rec["name"],
                    "reused_inner_loop_skills": reused_names,
                }

            elif name == "read_program" and not internal:
                data = self._program_store.read(str(args["version"]))

            elif name == "run_feedback_program" and not internal:
                inline_src = str(args.get("source") or "").strip()
                if inline_src:
                    composed_src, reused_names = compose_stage_program(
                        inline_src,
                        registered_skills=list(self.skill_bundle.get("registered_skills", [])),
                    )
                    for rname in reused_names:
                        if rname not in self.skills_reused_in_ep:
                            self.skills_reused_in_ep.append(rname)
                    prog_name = str(args.get("name") or f"inline_s{self.attempt_count + 1}").strip() or f"inline_s{self.attempt_count + 1}"
                    rec = self._program_store.define(
                        prog_name,
                        composed_src,
                        self.program_scope,
                    )
                    ver_to_run = str(rec["version"])
                    self._version_reused_skills[ver_to_run] = list(reused_names)
                elif args.get("version"):
                    ver_to_run = str(args["version"])
                else:
                    raise ValueError("Pass either `source` (1-call inline stage) or `version` (from define_program) to run_feedback_program")
                data, content = self._handle_run_stage_program(ver_to_run)

            elif name == "decide_rewind" and not internal:
                data, content = self._handle_decide_rewind(
                    str(args["op"]),
                    str(args["target_ref"]),
                    str(args["tag"]),
                    bool(args.get("force", False)),
                )

            elif name == "inspect_vla_return_card" and not internal:
                data, content = self._handle_inspect_return_card()

            elif name == "execute_vla_return" and not internal:
                raw_ms = args.get("max_steps")
                data, content = self._handle_execute_vla_return(
                    int(raw_ms) if raw_ms is not None and int(raw_ms) > 0 else None
                )

            elif name == "record_episodic_note" and not internal:
                note_txt = str(args["note"]).strip()[:320]
                if not note_txt:
                    raise ValueError("Episodic note must be non-empty")
                self.episodic_notes_in_ep.append(note_txt)
                data = {"recorded": True, "notes_count": len(self.episodic_notes_in_ep)}

            elif name == "report_playbook_status" and not internal:
                grade_txt = str(args["grade"]).strip().lower()
                target_txt = str(args.get("target") or "playbook").strip()[:80] or "playbook"
                note_txt = str(args.get("note") or "").strip()[:280]
                if grade_txt not in ("useful", "misleading", "wrong", "not_applicable"):
                    raise ValueError(f"Invalid grade {grade_txt!r}")
                rep_item = {
                    "grade": grade_txt,
                    "target": target_txt,
                    "note": note_txt,
                }
                self.playbook_health_reports.append(rep_item)
                if self.inner_store is not None:
                    self.inner_store.record_playbook_health_report(
                        task=self.task,
                        source_episode=f"{self.task}_s{self.seed:03d}",
                        grade=grade_txt,
                        target=target_txt,
                        note=note_txt,
                        stage_tag=self.stage_tag,
                        playbook_sha256=str(self.skill_bundle.get("playbook_sha256") or ""),
                    )
                data = {"recorded": True, "grade": grade_txt, "reports_count": len(self.playbook_health_reports)}

            else:
                raise ValueError(f"Tool {name!r} is not available in this context (internal={internal})")

            logged_result: dict[str, Any] = {"ok": True, "data": jsonable(data)}
            if not internal:
                assert_no_privileged_leak(logged_result)
        except Exception as exc:
            logged_result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            content = []

        append_jsonl(
            self.log_path,
            {
                "call": call_idx,
                "tool": name,
                "arguments": jsonable(args),
                "internal_program_call": internal,
                "wall_seconds": round(time.monotonic() - t_start, 4),
                "reported_total_tokens": self.observer.total_tokens,
                "effective_tokens": self.observer.effective_tokens,
                "result": logged_result,
            },
        )

        # CRITICAL VISION WIRE FORMAT: put `content` INSIDE `result["data"]["content"]`!
        if not internal and content and logged_result.get("ok") and isinstance(logged_result.get("data"), dict):
            wire_data = dict(logged_result["data"])
            wire_data["content"] = content
            return {"ok": True, "data": wire_data}
        return logged_result

    def save_artifacts(self) -> dict[str, Any]:
        """Finalize clean winning trunk & trajectory artifacts (never auto-committing failed tails!)."""
        if self.observer.reason is None and getattr(self, "_deferred_stop_reason", None):
            self.observer.stop(self._deferred_stop_reason)
        if self.pending_attempt and self.tree.last_attempt is not None:
            # Discard uncommitted incomplete attempt so trace & RewindTree remain 100% clean & synced
            res = self.tree.apply_memory_op(
                "REWIND_CURRENT",
                checkpoint_tag="cleanup_uncommitted_tail",
                restore_fn=lambda snap: restore_full_snapshot(self.backend, self.session, snap),
                count_retry=False,
            )
            self.memory_ops_log.append({"auto_cleanup": True, **res})
            self.pending_attempt = False

        full_trace = trace_arrays(self.session.trace)
        save_trace(self.root / "trajectory.npz", full_trace)

        win = self.tree.export_winning_trunk()
        winning_trunk_skills = self.tree.winning_trunk_skills() if self.status == "succeeded" else []
        if self.status == "succeeded" and self.inner_store is not None and winning_trunk_skills:
            self.inner_store.record_winning_trunk_rescue(
                task=self.task,
                source_episode=f"{self.task}_s{self.seed:03d}",
                skill_names=winning_trunk_skills,
            )
        skill_telemetry = {
            "task": self.task,
            "seed": self.seed,
            "episode_rescued": self.status == "succeeded",
            "playbook_frozen": bool(self.skill_bundle.get("playbook_frozen", False)),
            "loaded_specialist_skill_names": list(self.skill_bundle.get("loaded_specialist_skill_names", [])),
            "symptoms_by_attempt": list(self.symptoms_by_attempt),
            "specialist_skills_surfaced": list(self.specialist_skills_surfaced),
            "specialist_invocations": list(self.specialist_invocations_log),
            "native_skills_read_in_ep": list(self.native_skills_read_in_ep),
            "skills_reused_in_ep": list(self.skills_reused_in_ep),
            "winning_trunk_skills": list(winning_trunk_skills),
        }
        write_json_exclusive(self.root / "skill_telemetry.json", skill_telemetry)
        if win.actions.shape != full_trace["actions"].shape or not np.array_equal(
            win.actions, full_trace["actions"]
        ):
            raise AssertionError(
                f"Winning trunk action mismatch: win={win.actions.shape} vs trace={full_trace['actions'].shape}"
            )

        boundary_steps = [
            int(n.global_step)
            for n in self.tree.active_ancestor_chain()[:-1]
            if int(n.global_step) > 0
        ]
        trunk_cleanliness = self.cleanliness_scorer.score_trunk_actions(
            win.actions,
            boundary_steps=boundary_steps,
            max_steps=self.session.max_steps,
        )
        is_teacher_arr = (
            np.asarray(win.is_teacher, dtype=np.bool_)
            if win.is_teacher is not None
            else np.zeros((len(win.actions),), dtype=np.bool_)
        )
        np.savez_compressed(
            self.root / "winning_trunk_sft.npz",
            actions=win.actions,
            sft_weights=win.sft_weights,
            is_teacher=is_teacher_arr,
            anchor_chain=np.array(win.anchor_chain),
            segment_kinds=np.array(win.segment_kinds),
            student_prefix_steps=win.student_prefix_steps,
            teacher_trunk_steps=win.teacher_trunk_steps,
            vla_handback_steps=win.vla_handback_steps,
        )

        if self.return_probe_labels:
            write_json_exclusive(
                self.root / "return_probe_labels.json",
                {
                    "task": self.task,
                    "seed": self.seed,
                    "student_mode": self.student_config.mode,
                    "student_policy_version": self.student_config.policy_version_label(),
                    "auto_probe_attempts": self.auto_probe_attempts,
                    "auto_probe_successes": self.auto_probe_successes,
                    "labels": list(self.return_probe_labels),
                },
            )

        summary = {
            "task": self.task,
            "seed": self.seed,
            "stage_tag": self.stage_tag,
            "status": self.status,
            "student_mode": self.student_config.mode,
            "student_policy_version": self.student_config.policy_version_label(),
            "selected_f_idx": self.selected_f_idx,
            "s0_step": self.s0_step,
            "wake_step": self.stage1_info.wake_step,
            "wake_reasons": self.stage1_info.wake_reasons,
            "anchor_chain": win.anchor_chain,
            "segment_kinds": win.segment_kinds,
            "abandoned_anchors": sorted(
                (k for k, v in self.tree.nodes.items() if v.abandoned),
                key=anchor_sort_key,
            ),
            "student_prefix_steps": win.student_prefix_steps,
            "teacher_trunk_steps": win.teacher_trunk_steps,
            "vla_handback_steps": win.vla_handback_steps,
            "total_exported_steps": int(win.actions.shape[0]),
            "trunk_cleanliness": trunk_cleanliness,
            "attempt_count": self.attempt_count,
            "rewind_ops_count": self.rewind_ops_count,
            "substep_commits_count": self.substep_commits_count,
            "return_inspections": self.return_inspections,
            "return_executions": self.return_executions,
            "return_succeeded": self.return_succeeded,
            "return_partial_recalls": self.return_partial_recalls,
            "auto_probe_partial_recalls": self.auto_probe_partial_recalls,
            "callhead12_return_recalls": self.callhead12_return_recalls,
            "multi_cycle_count": sum(1 for k in win.segment_kinds if k == "TEACHER"),
            "auto_probe_return_enabled": self.auto_probe_return_enabled,
            "auto_probe_attempts": self.auto_probe_attempts,
            "auto_probe_successes": self.auto_probe_successes,
            "probe_cooldown_skips": self.probe_cooldown_skips,
            "return_probe_labels": list(self.return_probe_labels),
            "playbook_sha256": self.skill_bundle.get("playbook_sha256", ""),
            "playbook_frozen": bool(self.skill_bundle.get("playbook_frozen", False)),
            "loaded_skill_names": self.skill_bundle.get("loaded_skill_names", []),
            "loaded_candidate_skill_ids": self.skill_bundle.get("loaded_candidate_skill_ids", []),
            "loaded_dispatch_hints_id": self.skill_bundle.get("loaded_dispatch_hints_id"),
            "loaded_dispatch_hints_status": self.skill_bundle.get("loaded_dispatch_hints_status"),
            "skills_reused_in_ep": self.skills_reused_in_ep,
            "winning_trunk_skills": winning_trunk_skills,
            "root_backstep_count": self.root_backstep_count,
            "specialist_skills_surfaced_count": len(self.specialist_skills_surfaced),
            "specialist_invocations_count": len(self.specialist_invocations_log),
            "symptoms_by_attempt": self.symptoms_by_attempt,
            "playbook_health_reports": self.playbook_health_reports,
            "episodic_lessons_loaded": self.skill_bundle["episodic_lessons_loaded"],
            "episodic_notes_in_ep": self.episodic_notes_in_ep,
            "reported_tokens": self.observer.total_tokens,
            "effective_tokens": self.observer.effective_tokens,
            "uncached_input_tokens": self.observer.uncached_input_tokens,
            "cached_input_tokens": self.observer.cached_input_tokens,
            "output_tokens": self.observer.output_tokens,
            "agent_turns": self.observer.turn_count,
            "memory_ops_log": self.memory_ops_log,
            "attempt_cleanliness_history": self.attempt_cleanliness_history,
        }
        write_json_exclusive(self.root / "autorescue_v3_summary.json", summary)
        return summary

    def persist_verified_experience(self, summary: dict[str, Any]) -> dict[str, Any] | None:
        """Record verified episodic experience card ONLY after `t=0 Strict Replay` passes.

        Note: Reusable skills and dispatch hints follow strict `Post-Wave Specialist Coach Propose ->
        Next-Wave Fresh-Seed Verify -> Promote` separation and are never self-promoted mid-episode.
        """
        if self.inner_store is None:
            return None
        notes = "; ".join(self.episodic_notes_in_ep)
        if not notes:
            notes = (
                f"Verified rescue from S_0(step={self.s0_step}) via chain={summary['anchor_chain']} "
                f"(Teacher={summary['teacher_trunk_steps']}st, VLA={summary['vla_handback_steps']}st, "
                f"reused_skills={summary['skills_reused_in_ep']})."
            )
        card = {
            "task": self.task,
            "source_episode": f"{self.task}_s{self.seed:03d}",
            "s0_step": self.s0_step,
            "total_steps": summary["total_exported_steps"],
            "teacher_trunk_steps": summary["teacher_trunk_steps"],
            "vla_handback_steps": summary["vla_handback_steps"],
            "anchor_chain": summary["anchor_chain"],
            "skills_reused": summary["skills_reused_in_ep"],
            "lesson": notes,
        }
        return self.inner_store.record_episodic_experience(card)


def build_autorescue_task_prompt(
    task_language: str,
    stage1_info: CallHeadStageInfo,
    *,
    allow_sim_return_rollback: bool = True,
    auto_probe_return: bool = True,
    max_root_retries: int | None = None,
    max_child_retries: int | None = None,
    max_anchor_depth: int | None = None,
    max_total_attempts: int | None = None,
) -> str:
    """Build CoEvoDAgger 4-node agentic rescue prompt."""
    depth_txt = f"up to {int(max_anchor_depth)} stages" if max_anchor_depth else "unbounded forward stages"
    root_txt = (
        f"{int(max_root_retries)} retries on late frames (auto-backstepping to earlier clean frames down to F_0)"
        if max_root_retries
        else "bounded retries with auto-backstep"
    )
    child_txt = f"{int(max_child_retries)} retries" if max_child_retries else "3 retries"
    att_txt = f" (total attempt cap={int(max_total_attempts)})" if max_total_attempts else ""
    inplace_note = (
        "\n5. [On-Manifold In-Place Constraint]: Mobile-base motion (`step_base`) is DISABLED in this run. "
        "Keep the mobile base stationary and solve using smooth arm manipulation only."
        if _base_motion_disabled()
        else ""
    )
    if allow_sim_return_rollback and auto_probe_return:
        rollback_note = (
            "0-Token Auto-Probe Return is ACTIVE (`auto_probe_return=True`, `allow_sim_return_rollback=True`, multi-cycle enabled): "
            "after every `COMMIT_END`, the harness automatically hands control to the live student VLA guarded by CallHead12 until completion or the next bottleneck; "
            "if the student completes the task, you finish immediately as `SUCCEEDED`; "
            "if the student cleanly advances through an intermediate transport/sub-stage and pauses at a later bottleneck (`PARTIAL_PROGRESS_RETAINED_RECALL`), "
            "the harness trims any stall tail via Pre-Wake Rewind, commits the clean `[VLA]` segment as a new anchor `S_{k+1}`, and hands you the new camera views to rescue ONLY the next bottleneck; "
            "otherwise the simulator losslessly restores your committed anchor with zero penalty."
        )
    elif allow_sim_return_rollback:
        rollback_note = (
            "Simulation lossless rollback is ENABLED (`allow_sim_return_rollback=True`): if the student stalls during `execute_vla_return`, "
            "the harness automatically trims any stall tail and retains clean forward progress as a new `[VLA]` anchor (`PARTIAL_PROGRESS_RETAINED_RECALL`), "
            "or rewinds losslessly to the committed anchor if unprogressive, so handing back early after each bottleneck carries zero risk."
        )
    else:
        rollback_note = (
            "Real-robot no-rollback mode is ACTIVE (`allow_sim_return_rollback=False`): if the student stalls during `execute_vla_return`, "
            "the 20Hz sentinel brakes in place and returns physical control without simulator rollback."
        )
    return (
        f"Task Instruction: {task_language}\n\n"
        "Execute the 4-Node AutoRescue loop to produce ONE verified recovery trajectory:\n"
        f"1. [Call Head]: Call `branch_observation()` first to inspect the 5-Frame History Filmstrip (`F_0..F_4`, "
        f"wake_step={stage1_info.wake_step}, default S_0=F_{stage1_info.default_frame_index} at step={stage1_info.default_s0_step}) "
        "and live 256x256 RGB views (`left`, `right`, `wrist`, overlaid with exact 1:1 32px pixel coordinate rulers). "
        "Re-select `S_0` with `select_initial_anchor(frame_index=..., or rewind_steps=64/128)` only if an earlier frame is visually cleaner; "
        "prefer local rewind (`F_2`/`F_1` or `rewind_steps=64`) to preserve the student prefix rather than jumping all the way to `t=0` unless the scene is already ruined near `t=0`.\n"
        "2. [Rescue]: Read `(u, v)` directly from the pixel rulers and verify via `observe_geometry` / `triangulate` (avoid slow workspace crop/zoom scripts), "
        "then execute concise 20Hz physical contact stage programs directly via 1-call `run_feedback_program(name=..., source=...)`, "
        "reusing pre-loaded Stage / Specialist Skills when applicable.\n"
        f"3. [Rewind Head]: If a stage finishes with `task_success=False`, call `decide_rewind(op=..., target_ref=..., tag=...)`: "
        f"`COMMIT_END` when a stage achieves verified physical progress or load-tested contact ({depth_txt}); "
        "`COMMIT_SUBSTEP` at `tau_1`/`tau_2` to slice away an overshot tail; "
        f"`REWIND_CURRENT` to discard a failed/slipped attempt ({root_txt}; child `S_k` allows {child_txt} before auto-popping to parent{att_txt}); "
        "or `REWIND_TO` to pop a bad checkpoint. NOTE: rewinding restores branch control steps to the anchor step (`env.horizon` is per-branch, NOT cumulative across rewound attempts!).\n"
        "4. [Return Head]: Minimal Teacher Intervention & Multi-Cycle DAgger — the live 20Hz student VLA (`pi0.5`) IS ONLINE. "
        "Your core objective is MINIMAL teacher intervention: rescue ONLY the current bottleneck (e.g., one tricky grasp, clearance, seating, or knob actuation) and `COMMIT_END` immediately so the student VLA can execute easy transport/navigation and later sub-stages itself! "
        "Do NOT manually script whole multi-stage tails that the student can handle. You may also call `inspect_vla_return_card()` and hand back via `execute_vla_return()` (omit `max_steps` to run up to the full remaining horizon until completion or CallHead12 re-call). "
        f"({rollback_note}){inplace_note}"
    )
