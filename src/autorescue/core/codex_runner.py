"""API-key teacher runner with a per-episode token budget."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .sim_io import ensure_upstream_autodagger_on_path

SUPPORTED_AUTH_MODES: frozenset[str] = frozenset({"api_key"})
_NATIVE_SKILL_PATH_RE = re.compile(r"\.agents/skills/([a-zA-Z0-9_-]+)/(?:SKILL\.md|skill\.py)")


def _compose_packed_png(decoded: list[Any], names: list[str] | None = None) -> tuple[bytes, list[dict[str, Any]]]:
    """Compose multiple PNGs losslessly into one compact image (wide strip on top, equal views in a row)."""
    from PIL import Image

    gap = 4
    # Group wide images (e.g. attempt_strip 830x500) on their own rows, and pack <=400px views side-by-side.
    rows: list[list[int]] = []
    cur_row: list[int] = []
    for idx, im in enumerate(decoded):
        if im.width > 400:
            if cur_row:
                rows.append(cur_row)
                cur_row = []
            rows.append([idx])
        else:
            cur_row.append(idx)
            if len(cur_row) == 3:
                rows.append(cur_row)
                cur_row = []
    if cur_row:
        rows.append(cur_row)

    row_widths = [sum(decoded[i].width for i in r) + gap * (len(r) - 1) for r in rows]
    row_heights = [max(decoded[i].height for i in r) for r in rows]
    canvas_w = max(row_widths)
    canvas_h = sum(row_heights) + gap * (len(rows) - 1)
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(32, 32, 32))

    layout: list[dict[str, Any]] = []
    y = 0
    for r, rh in zip(rows, row_heights, strict=True):
        x = 0
        for idx in r:
            im = decoded[idx]
            canvas.paste(im, (x, y))
            entry: dict[str, Any] = {"index": idx, "box": [x, y, x + im.width, y + im.height]}
            if names and idx < len(names):
                entry["raw_file"] = names[idx]
            layout.append(entry)
            x += im.width + gap
        y += rh + gap

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue(), layout


def pack_tool_output_images(
    items: list[dict[str, Any]],
    *,
    remaining_image_budget: int | None = None,
    workspace: Path | None = None,
    call_index: int | None = None,
    strip_inline_images: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Pack multiple PNGs from one tool call into a single lossless composite (both inline and on disk).

    Also rewrites `image_files` inside the JSON text payload to point to the single packed PNG
    (moving individual per-view paths to `raw_view_files`) so Codex agents calling `tools.view_image`
    on `image_files` attach 1 image per tool call instead of 3-4, preventing 50-image gateway caps.

    When `strip_inline_images=True` (and `workspace` is provided so PNGs are persisted on disk),
    inline `data:image/png;base64,...` `inputImage` payloads are omitted from dynamic tool results
    because Codex JS `exec` serializes them as ~40KB base64 text (+25k wasted tokens/call) while
    the model already reads the lossless on-disk PNG via `tools.view_image` (~800 tokens/image).
    """
    img_items = [it for it in items if it.get("type") == "inputImage"]
    if not img_items:
        return items, 0
    strip_inline = bool(strip_inline_images and workspace is not None)
    if not strip_inline and remaining_image_budget is not None and remaining_image_budget <= 0:
        return [it for it in items if it.get("type") != "inputImage"], 0
    if len(img_items) == 1:
        if strip_inline:
            return [dict(it) for it in items if it.get("type") != "inputImage"], 0
        return items, 1

    from PIL import Image

    decoded: list[Image.Image] = []
    for it in img_items:
        url = str(it.get("imageUrl") or "")
        if not url.startswith("data:image/png;base64,"):
            return items, len(img_items)
        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        decoded.append(Image.open(io.BytesIO(raw)).convert("RGB"))

    non_img = [dict(it) for it in items if it.get("type") != "inputImage"]
    raw_names: list[str] | None = None
    parsed_text: dict[str, Any] | None = None
    if non_img and non_img[0].get("type") == "inputText":
        try:
            cand = json.loads(str(non_img[0].get("text") or ""))
            if isinstance(cand, dict) and isinstance(cand.get("image_files"), list):
                parsed_text = cand
                raw_names = [str(p) for p in cand["image_files"]]
        except Exception:
            parsed_text = None

    packed_bytes, layout = _compose_packed_png(decoded, raw_names)

    if workspace is not None and call_index is not None and parsed_text is not None:
        packed_rel = f"evidence/{call_index:04d}-packed.png"
        packed_path = workspace / packed_rel
        packed_path.parent.mkdir(parents=True, exist_ok=True)
        packed_path.write_bytes(packed_bytes)
        parsed_text["raw_view_files"] = raw_names or []
        parsed_text["image_files"] = [packed_rel]
        parsed_text["packed_image_layout"] = layout
        non_img[0]["text"] = json.dumps(parsed_text, ensure_ascii=False)

    if strip_inline:
        return non_img, 0

    packed_url = "data:image/png;base64," + base64.b64encode(packed_bytes).decode("ascii")
    non_img.append({"type": "inputImage", "imageUrl": packed_url})
    return non_img, 1


def managed_launch_config(
    workspace: Path,
    *,
    auth_mode: str,
    compact_at: int | None,
    codex: str = "codex",
) -> dict[str, Any]:
    ensure_upstream_autodagger_on_path()
    from autodagger.codex_agent import launch_config

    config = dict(
        launch_config(
            workspace,
            auth_mode="api_key",
            compact_at=compact_at,
            codex=codex,
        )
    )
    config["features.memories"] = False
    config["features.external_agent_memory_import"] = False
    config["features.respect_system_proxy"] = True
    return config


def managed_server_launch(
    workspace: Path,
    home: Path,
    *,
    auth_mode: str = "api_key",
    compact_at: int | None = None,
    codex: str = "codex",
    credential: str | None = None,
) -> tuple[list[str], dict[str, str], dict[str, Any], str | None]:
    ensure_upstream_autodagger_on_path()
    from autodagger.codex_agent import TOKEN_ENV, toml_literal

    if auth_mode not in SUPPORTED_AUTH_MODES:
        raise ValueError(f"Unsupported auth_mode {auth_mode!r}; expected one of {sorted(SUPPORTED_AUTH_MODES)}")
    config = managed_launch_config(workspace, auth_mode=auth_mode, compact_at=compact_at, codex=codex)
    argv = [str(codex), "app-server", "--stdio", "--strict-config"]
    for key, value in config.items():
        argv.extend(["-c", key + "=" + toml_literal(value)])
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "HOME",
            "USER",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "LD_LIBRARY_PATH",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
        )
        if key in os.environ
    }
    home.mkdir(parents=True, exist_ok=True)
    env["CODEX_HOME"] = str(home.resolve())
    eff_cred = credential or os.environ.get("AUTODAGGER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not eff_cred:
        raise ValueError("Explicit API key authorization is missing (set AUTODAGGER_API_KEY or OPENAI_API_KEY)")
    env[TOKEN_ENV] = eff_cred
    return argv, env, config, eff_cred


def run_autorescue_codex_agent(
    service: Any,
    *,
    model: str,
    auth_mode: str = "api_key",
    codex: str = "codex",
    episode_id: str | None = None,
    max_turns: int = 80,
    reasoning_effort: str = "high",
    task_instructions: str | None = None,
    compact_at: int | None = None,
    recall_handoff_tokens: int | None = None,
    recall_handoff_ctx_fraction: float | None = None,
    max_total_tokens: int | None = None,
    timeout_seconds: int = 1800,
    transport_factory: Any = None,
    credential: str | None = None,
) -> dict[str, Any]:
    """Run a CoEvoDAgger teacher thread with live token-budget monitoring."""
    ensure_upstream_autodagger_on_path()
    from autodagger.agent import INSTRUCTIONS, prepare_agent_context
    from autodagger.archive import write_json
    from autodagger.codex_agent import (
        NATIVE_ITEMS,
        PROVIDER,
        AppServerTransport,
        compact_tool_output,
    )

    if auth_mode not in SUPPORTED_AUTH_MODES:
        raise ValueError(f"Unsupported auth_mode {auth_mode!r}")

    tfactory = transport_factory or AppServerTransport
    if (
        (compact_at is not None and compact_at < 4000)
        or (max_total_tokens is not None and max_total_tokens < 1)
        or timeout_seconds <= 0
    ):
        raise ValueError("Supply positive budgets and compaction threshold >=4000")

    context, guidance, context_path = prepare_agent_context(
        service,
        model=model,
        max_turns=max_turns,
        max_output_tokens=4096,
        episode_id=episode_id,
        task_instructions=task_instructions,
        reasoning_effort=reasoning_effort,
        auth_mode=auth_mode,
        backend="codex-app-server",
    )
    context["auth_mode"] = auth_mode
    context["skill"]["loading_mode"] = "explicit_developer_instructions"
    guidance["loading_mode"] = "explicit_developer_instructions"
    task = context["task"]
    student_cfg = getattr(service, "student_config", None)
    if (student_cfg is not None and student_cfg.is_available()) or (
        getattr(service, "openpi_port", None) is not None
    ):
        task["student_available"] = True
    task["budgets"].update(
        max_model_turns=None,
        max_agent_turns=max_turns,
        max_reported_total_tokens=max_total_tokens,
        timeout_seconds=timeout_seconds,
        max_control_steps_semantics=(
            "Per-branch env.horizon restored on every REWIND_CURRENT/REWIND_TO "
            "(NOT cumulative across rewound attempts; only max_total_attempts and effective_tokens are cumulative)."
        ),
    )

    runtime = context_path.parent / "codex"
    runtime.mkdir(mode=0o700, exist_ok=False)
    workspace = runtime / "workspace"
    workspace.mkdir()
    (workspace / ".autodagger-agent-root").touch()
    home = runtime / "home"
    home.mkdir(mode=0o700)

    argv, env, config, secret = managed_server_launch(
        workspace.resolve(),
        home,
        auth_mode=auth_mode,
        compact_at=compact_at,
        codex=codex,
        credential=credential,
    )
    context["runtime"] = {
        "provider": config["model_provider"],
        "compact_at": compact_at,
    }
    write_json(context_path, context)
    write_json(workspace / "task.json", task)
    write_json(
        workspace / "workspace.json",
        {"analysis_python": str(Path(sys.executable).resolve()), "evidence": "evidence/"},
    )
    (workspace / "SKILL.md").write_text(context["skill"]["content"], encoding="utf-8")

    mounted_native_skills: list[str] = []
    svc_inner = getattr(service, "inner_store", None)
    if svc_inner is not None and hasattr(svc_inner, "export_agent_skills_to_dir"):
        try:
            mounted_native_skills = list(
                svc_inner.export_agent_skills_to_dir(
                    workspace / ".agents" / "skills",
                    task=str(getattr(service, "task", "*")),
                )
            )
            if mounted_native_skills:
                service.native_agent_skills_mounted = True
        except Exception:
            mounted_native_skills = []

    log_path = runtime / "events.jsonl"
    report_path = runtime / "report.json"
    report: dict[str, Any] = {
        "status": "starting",
        "backend": "codex-app-server",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "guidance": guidance,
        "mounted_native_skills": mounted_native_skills,
        "native_skills_read": [],
        "submissions": 0,
        "service_calls": 0,
        "native_calls": 0,
        "compactions": 0,
        "recall_thread_handoffs": 0,
        "usage": {},
        "text": "",
    }
    transport = None
    observer = getattr(service.session, "control_observer", None)
    try:
        transport = tfactory(
            argv,
            workspace.resolve(),
            env,
            secret="__AUTORESCUE_NO_SECRET_REDACTION__" if not secret else secret,
        )
        initialized = transport.request(
            "initialize",
            {
                "clientInfo": {
                    "name": "coevodagger",
                    "title": "CoEvoDAgger",
                    "version": "0.1.0",
                },
                "capabilities": {"experimentalApi": True},
            },
            timeout=90,
        )
        report["server_identity"] = initialized
        transport.send({"method": "initialized", "params": {}})

        tools = [
            {
                "type": "namespace",
                "name": "autodagger",
                "description": "Recorded simulation evidence and bounded robot recovery",
                "tools": [
                    {
                        "type": "function",
                        "name": s["name"],
                        "description": s["description"],
                        "inputSchema": s["parameters"],
                        "deferLoading": False,
                    }
                    for s in context["tools"]
                ],
            }
        ]
        thread_start_params = {
            "model": model,
            "modelProvider": config["model_provider"],
            "cwd": str(workspace.resolve()),
            "approvalPolicy": "never",
            "permissions": PROVIDER,
            "ephemeral": False,
            "config": {"model_reasoning_effort": reasoning_effort},
            "dynamicTools": tools,
            "baseInstructions": INSTRUCTIONS,
            "developerInstructions": context["skill"]["content"]
            + "\nYou may use native code, files and image viewing for analysis in your workspace. "
            "Full numerical tool feedback and PNGs are saved in evidence/. "
            + (
                "Verified specialist Agent Skills are installed natively under `.agents/skills/<name>/SKILL.md` "
                "(with optional `skill.py`). Consult a skill's `SKILL.md` ONLY when its description and `[requires: ...]` "
                "preconditions match the live scene; skip mismatched skills. "
                if mounted_native_skills
                else ""
            )
            + "Tool visuals are saved losslessly on disk at `image_files` (e.g. `evidence/XXXX-packed.png`) rather than inline base64; "
            "whenever visual inspection is needed, open the single lossless composite in `image_files` via `view_image` "
            "(do NOT call view_image separately on `raw_view_files`; use `raw_view_files` only from Python if needed) "
            "to stay fast and well below the upstream 50-image request limit. "
            "All robot motion and source evidence access must use registered autodagger tools. "
            "Respect all task and tool budgets.",
        }

        def _open_thread() -> str:
            resp = transport.request("thread/start", thread_start_params, timeout=90)
            if resp.get("model") != model or resp.get("modelProvider") != config["model_provider"]:
                raise RuntimeError(
                    f"Codex returned unexpected model/provider: {resp.get('model')}/{resp.get('modelProvider')}"
                )
            report["returned_model"] = resp.get("model")
            report["returned_model_provider"] = resp.get("modelProvider")
            return str(resp["thread"]["id"])

        thread = _open_thread()
        report["thread_id"] = thread
        report["thread_ids"] = [thread]
        report["status"] = "running"
        write_json(report_path, report)

        seen: set[str] = set()
        if observer is not None:
            observer.start()
        deadline = time.monotonic() + timeout_seconds
        if observer is not None:
            deadline = min(deadline, observer.deadline)
        images_in_thread = 0
        last_context_tokens = 0
        model_context_window = 0
        pending_handoff_text: str | None = None
        raw_img_cap = os.environ.get("AUTODAGGER_MAX_THREAD_IMAGES", "44").strip()
        try:
            max_thread_images = max(1, int(raw_img_cap))
        except ValueError:
            max_thread_images = 44

        for turn_index in range(max_turns):
            if observer is not None and observer.reason is not None:
                report["status"] = "trial_ended"
                return report
            if pending_handoff_text is not None:
                turn_prompt_text = pending_handoff_text
                pending_handoff_text = None
            elif turn_index == 0:
                turn_prompt_text = json.dumps(task, ensure_ascii=False)
            else:
                turn_prompt_text = (
                    "Continue the same unfinished task from the latest evidence; do not repeat executed actions."
                )
            turn = transport.request(
                "turn/start",
                {
                    "threadId": thread,
                    "cwd": str(workspace.resolve()),
                    "model": model,
                    "effort": reasoning_effort,
                    "approvalPolicy": "never",
                    "permissions": PROVIDER,
                    "input": [
                        {
                            "type": "text",
                            "text": turn_prompt_text,
                        }
                    ],
                },
            )["turn"]["id"]
            report["agent_turns"] = turn_index + 1
            turn_service_calls = 0
            handoff_triggered = False
            pending_interrupt_handoff_payload: dict[str, Any] | None = None
            keep_inline_tool_images = os.environ.get("AUTODAGGER_KEEP_INLINE_TOOL_IMAGES", "0").strip() == "1"

            def _apply_episodic_recall_handoff(payload: dict[str, Any]) -> None:
                nonlocal thread, images_in_thread, last_context_tokens, pending_handoff_text, handoff_triggered
                if observer is not None and hasattr(observer, "begin_new_thread"):
                    observer.begin_new_thread()
                thread = _open_thread()
                report["thread_id"] = thread
                report.setdefault("thread_ids", []).append(thread)
                report["recall_thread_handoffs"] += 1
                report["compactions"] += 1
                images_in_thread = 0
                last_context_tokens = 0
                pending_handoff_text = json.dumps(payload, ensure_ascii=False)
                handoff_triggered = True
                write_json(report_path, report)

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if observer is not None:
                        observer.before_action()
                    raise TimeoutError("Codex agent task time budget exhausted")
                try:
                    event = transport.next_event(timeout=min(30, remaining))
                except TimeoutError:
                    continue
                method, params = event.get("method"), event.get("params", {})
                if params.get("threadId") not in (None, thread):
                    raise RuntimeError("Codex event belongs to another thread")
                if method == "item/tool/call":
                    if params.get("turnId") != turn or params.get("namespace") not in (None, "autodagger"):
                        raise RuntimeError("Codex tool call has a stale turn or unknown namespace")
                    call_id = params["callId"]
                    if call_id in seen:
                        raise RuntimeError("Duplicate tool call; refusing physical re-execution")
                    seen.add(call_id)
                    if pending_interrupt_handoff_payload is not None:
                        # An interrupt for recall handoff was already requested; decline any in-flight tool call.
                        transport.send(
                            {
                                "id": event["id"],
                                "result": {
                                    "success": False,
                                    "contentItems": [
                                        {
                                            "type": "inputText",
                                            "text": json.dumps(
                                                {
                                                    "ok": False,
                                                    "error": "interrupted_for_episodic_recall_handoff",
                                                }
                                            ),
                                        }
                                    ],
                                },
                            }
                        )
                        continue
                    arguments = params["arguments"]
                    try:
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                        result = service.dispatch(params["tool"], arguments)
                    except (ValueError, TypeError) as exc:
                        result = {"ok": False, "error": str(exc)}
                    report["service_calls"] += 1
                    turn_service_calls += 1
                    items = compact_tool_output(result, params["tool"], workspace, len(seen))
                    items, added_imgs = pack_tool_output_images(
                        items,
                        remaining_image_budget=max_thread_images - images_in_thread,
                        workspace=workspace,
                        call_index=len(seen),
                        strip_inline_images=not keep_inline_tool_images,
                    )
                    images_in_thread += added_imgs
                    transport.send(
                        {
                            "id": event["id"],
                            "result": {"success": result["ok"], "contentItems": items},
                        }
                    )
                    public = {
                        "event": method,
                        "tool": params["tool"],
                        "ok": result["ok"],
                        "control_steps": service.session.total_steps,
                    }
                    with log_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(public) + "\n")
                    if observer is not None and observer.reason is not None:
                        report["status"] = "trial_ended"
                        try:
                            transport.request("turn/interrupt", {"threadId": thread, "turnId": turn}, timeout=5)
                        except Exception:
                            pass
                        drain_deadline = time.monotonic() + 5
                        while time.monotonic() < drain_deadline:
                            try:
                                pending = transport.next_event(timeout=max(0.001, drain_deadline - time.monotonic()))
                            except TimeoutError:
                                break
                            payload = pending.get("params", {})
                            if pending.get("method") == "thread/tokenUsage/updated":
                                report["usage"] = payload["tokenUsage"]
                                observer.observe_usage(report["usage"])
                            if pending.get("method") == "turn/completed":
                                break
                        return report
                    if service.calls >= service.max_calls:
                        report["status"] = "budget_exhausted"
                        return report

                    # V2.3 Episodic Context Compaction at genuine Multi-Cycle Recall boundaries:
                    # When VLA cleanly advances a sub-stage & recalls TEACHER (`PARTIAL_PROGRESS_RETAINED_RECALL`)
                    # AND the active thread context has already grown past `eff_recall_threshold`, rotate to
                    # a fresh lightweight thread carrying ONLY the compact anchor_table + recall summary +
                    # latest on-disk evidence image pointer.
                    data_dict = result.get("data") if isinstance(result, dict) else None
                    ap_dict = data_dict.get("auto_probe_return") if isinstance(data_dict, dict) else None
                    recall_outcome = (
                        str(data_dict.get("return_outcome") or "")
                        if isinstance(data_dict, dict)
                        else ""
                    )
                    if not recall_outcome and isinstance(ap_dict, dict):
                        recall_outcome = str(ap_dict.get("return_outcome") or "")
                    eff_recall_threshold: int | None = None
                    if recall_handoff_tokens is not None and int(recall_handoff_tokens) > 0:
                        eff_recall_threshold = int(recall_handoff_tokens)
                    elif (
                        recall_handoff_ctx_fraction is not None
                        and float(recall_handoff_ctx_fraction) > 0.0
                        and model_context_window > 0
                    ):
                        eff_recall_threshold = max(
                            8_000, int(round(float(recall_handoff_ctx_fraction) * float(model_context_window)))
                        )
                    if (
                        recall_outcome == "PARTIAL_PROGRESS_RETAINED_RECALL"
                        and eff_recall_threshold is not None
                        and last_context_tokens >= eff_recall_threshold
                        and getattr(service, "status", "active") == "active"
                        and (turn_index + 1) < max_turns
                    ):
                        latest_img_files: list[str] = []
                        if items and items[0].get("type") == "inputText":
                            try:
                                parsed_it = json.loads(str(items[0].get("text") or ""))
                                if isinstance(parsed_it, dict) and isinstance(parsed_it.get("image_files"), list):
                                    latest_img_files = [str(x) for x in parsed_it["image_files"]]
                            except Exception:
                                latest_img_files = []
                        recall_src = (
                            ap_dict
                            if isinstance(ap_dict, dict)
                            and ap_dict.get("return_outcome") == "PARTIAL_PROGRESS_RETAINED_RECALL"
                            else (data_dict or {})
                        )
                        handoff_payload = {
                            "episodic_recall_handoff": True,
                            "handoff_index": int(report["recall_thread_handoffs"]) + 1,
                            "prior_context_tokens_compacted": int(last_context_tokens),
                            "task": task,
                            "return_outcome": "PARTIAL_PROGRESS_RETAINED_RECALL",
                            "active_anchor_id": data_dict.get("active_anchor_id") if isinstance(data_dict, dict) else None,
                            "committed_vla_anchor_id": recall_src.get("committed_vla_anchor_id"),
                            "kept_vla_steps": recall_src.get("kept_vla_steps"),
                            "abort_reason": recall_src.get("abort_reason"),
                            "progress_reason": recall_src.get("progress_reason"),
                            "remaining_steps": data_dict.get("remaining_steps") if isinstance(data_dict, dict) else None,
                            "anchor_table": data_dict.get("anchor_table") if isinstance(data_dict, dict) else None,
                            "post_state": data_dict.get("post_state") if isinstance(data_dict, dict) else None,
                            "latest_evidence_images": latest_img_files,
                            "note": (
                                "Completed sub-stage visual history was compacted at this multi-cycle VLA->TEACHER recall. "
                                "Inspect `latest_evidence_images` via view_image (contains the recall filmstrip + current 3-view composite) "
                                "and continue from `active_anchor_id` without repeating already-committed stages."
                            ),
                        }
                        interrupt_sent = False
                        interrupted_ok = False
                        try:
                            transport.request("turn/interrupt", {"threadId": thread, "turnId": turn}, timeout=10)
                            interrupt_sent = True
                            drain_dl = time.monotonic() + 30
                            while time.monotonic() < drain_dl:
                                try:
                                    pending = transport.next_event(timeout=max(0.001, drain_dl - time.monotonic()))
                                except TimeoutError:
                                    break
                                pm, pp = pending.get("method"), pending.get("params", {})
                                if pm == "item/tool/call" and "id" in pending:
                                    transport.send(
                                        {
                                            "id": pending["id"],
                                            "result": {
                                                "success": False,
                                                "contentItems": [
                                                    {
                                                        "type": "inputText",
                                                        "text": json.dumps(
                                                            {
                                                                "ok": False,
                                                                "error": "interrupted_for_episodic_recall_handoff",
                                                            }
                                                        ),
                                                    }
                                                ],
                                            },
                                        }
                                    )
                                elif pm == "thread/tokenUsage/updated":
                                    report["usage"] = pp["tokenUsage"]
                                    if observer is not None:
                                        observer.observe_usage(report["usage"])
                                elif pm == "turn/completed":
                                    interrupted_ok = True
                                    break
                        except Exception:
                            interrupted_ok = False
                        if interrupted_ok:
                            _apply_episodic_recall_handoff(handoff_payload)
                            break
                        if interrupt_sent:
                            # Race guard: if `turn/completed (interrupted)` arrives slightly after drain timeout,
                            # complete the handoff cleanly instead of raising RuntimeError on turn/completed.
                            pending_interrupt_handoff_payload = handoff_payload
                elif method == "thread/tokenUsage/updated":
                    report["usage"] = params["tokenUsage"]
                    last_u = report["usage"].get("last", {}) if isinstance(report["usage"], dict) else {}
                    last_in = int(last_u.get("inputTokens", 0) or 0) if isinstance(last_u, dict) else 0
                    if last_in > 0:
                        last_context_tokens = last_in
                    mcw = int(report["usage"].get("modelContextWindow", 0) or 0) if isinstance(report["usage"], dict) else 0
                    if mcw > 0:
                        model_context_window = mcw
                    if observer is not None:
                        observer.observe_usage(report["usage"])
                    obs_total = getattr(observer, "total_tokens", None) if observer is not None else None
                    cum_total = (
                        int(obs_total)
                        if isinstance(obs_total, int)
                        else int(report["usage"].get("total", {}).get("totalTokens", 0) or 0)
                    )
                    if max_total_tokens is not None and cum_total >= max_total_tokens:
                        report["status"] = "budget_exhausted"
                        return report
                elif method == "model/rerouted":
                    report.setdefault("model_reroutes", []).append(params)
                    if observer is not None:
                        observer.model_reroutes.append(params)
                        raise RuntimeError("Model changed during a version-controlled trial")
                elif method == "item/completed":
                    item = params.get("item", {})
                    kind = item.get("type")
                    if kind == "agentMessage":
                        report["text"] = item.get("text", "")
                    elif kind == "contextCompaction":
                        report["compactions"] += 1
                        images_in_thread = 0
                        last_context_tokens = 0
                    elif kind in NATIVE_ITEMS:
                        report["native_calls"] += 1
                        # Accurate attribution: observe genuine native reads of `.agents/skills/<name>/SKILL.md`
                        if mounted_native_skills:
                            item_blob = json.dumps(item, ensure_ascii=False)
                            for m_sk in _NATIVE_SKILL_PATH_RE.findall(item_blob):
                                if m_sk in mounted_native_skills:
                                    if m_sk not in report["native_skills_read"]:
                                        report["native_skills_read"].append(m_sk)
                                    rec_fn = getattr(service, "record_native_skill_read", None)
                                    if callable(rec_fn):
                                        rec_fn(m_sk)
                        if report["native_calls"] >= service.max_calls:
                            report["status"] = "budget_exhausted"
                            return report
                elif method == "turn/completed":
                    if params.get("turn", {}).get("id") != turn:
                        raise RuntimeError("Codex completed a different turn")
                    if pending_interrupt_handoff_payload is not None:
                        _apply_episodic_recall_handoff(pending_interrupt_handoff_payload)
                        pending_interrupt_handoff_payload = None
                        break
                    if params["turn"].get("status") != "completed":
                        raise RuntimeError("Codex turn failed/interrupted; no actions were replayed")
                    break
                elif method == "error" and not params.get("willRetry", False):
                    raise RuntimeError(f"Codex server reported terminal error: {params}")
                write_json(report_path, report)
            if handoff_triggered:
                continue
            if service.status in ("succeeded", "abandoned") or (observer is not None and observer.reason is not None):
                report["status"] = "trial_ended"
                return report
            # Stop cleanly only if the model voluntarily ended with zero tool calls in this turn.
            if turn_service_calls == 0 and report.get("text"):
                report["status"] = "completed"
                return report
        report["status"] = "max_turns_reached"
        return report
    finally:
        if transport is not None:
            transport.close()
        write_json(report_path, report)
