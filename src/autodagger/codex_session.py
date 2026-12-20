"""Reusable, persistent Codex session for application-owned decision tools.

Thread history is convenience memory. Durable application decisions remain the
authority after a lost reply or process restart; tool calls are never retried here.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

from .archive import read_json
from .codex_agent import NATIVE_ITEMS, PROVIDER, AppServerTransport, server_launch
from .workflow import canonical, durable_json, lock_file


class CodexSession:
    def __init__(
        self,
        root,
        *,
        model,
        instructions,
        tools,
        auth_mode="api_key",
        codex="codex",
        reasoning_effort="high",
        timeout_seconds=1800,
        max_calls=80,
        transport_factory=AppServerTransport,
        credential=None,
    ):
        if timeout_seconds <= 0 or type(max_calls) is not int or max_calls < 1:
            raise ValueError("Supply positive session budgets")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.workspace, self.home = self.root / "workspace", self.root / "home"
        self.workspace.mkdir(exist_ok=True)
        self.home.mkdir(exist_ok=True, mode=0o700)
        (self.workspace / ".autodagger-agent-root").touch()
        self.profile = {
            "model": model,
            "instructions": instructions,
            "tools": tools,
            "auth_mode": auth_mode,
            "reasoning_effort": reasoning_effort,
        }
        profile_path = self.root / "profile.json"
        if profile_path.exists() and read_json(profile_path) != self.profile:
            raise ValueError("Session profile changed; use a new session root")
        durable_json(profile_path, self.profile)
        (self.workspace / "SKILL.md").write_text(instructions, encoding="utf-8")
        self.options = dict(
            auth_mode=auth_mode, codex=codex, credential=credential
        )
        self.timeout_seconds, self.max_calls = timeout_seconds, max_calls
        self.transport_factory = transport_factory

    def __call__(self, task, dispatch):
        with lock_file(self.root / "session.lock"):
            return self._turn(task, dispatch)

    def _turn(self, task, dispatch):
        argv, env, config, secret = server_launch(self.workspace, self.home, **self.options)
        report = {
            "status": "starting",
            "backend": "codex-app-server",
            "model": self.profile["model"],
            "service_calls": 0,
            "native_calls": 0,
            "usage": {},
            "text": "",
        }
        report_path = self.root / "turns" / (uuid.uuid4().hex + ".json")
        thread_path = self.root / "thread.json"
        transport = None
        durable_json(self.workspace / "task.json", task)
        durable_json(self.root / "runtime.json", {"provider": config["model_provider"]})
        deadline = time.monotonic() + self.timeout_seconds
        try:
            transport = self.transport_factory(argv, self.workspace, env, secret=secret)
            report["server_identity"] = transport.request(
                "initialize",
                {
                    "clientInfo": {"name": "coevodagger_coach", "version": "0.1.0"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            transport.send({"method": "initialized", "params": {}})
            params = {
                "model": self.profile["model"],
                "modelProvider": PROVIDER,
                "cwd": str(self.workspace),
                "approvalPolicy": "never",
                "permissions": PROVIDER,
                "config": {"model_reasoning_effort": self.profile["reasoning_effort"]},
            }
            if thread_path.exists():
                thread = read_json(thread_path)["thread_id"]
                response = transport.request(
                    "thread/resume",
                    {
                        **params,
                        "threadId": thread,
                        "excludeTurns": True,
                    },
                )
                if response["thread"]["id"] != thread:
                    raise RuntimeError("Codex resumed a different thread")
                report["resumed"] = True
            else:
                response = transport.request(
                    "thread/start",
                    {
                        **params,
                        "ephemeral": False,
                        "baseInstructions": "You are the outer VLA experiment agent. Use the supplied skill and registered tools.",
                        "developerInstructions": self.profile["instructions"],
                        "dynamicTools": [
                            {
                                "type": "namespace",
                                "name": "experiment",
                                "description": "Persistent VLA experiment evidence and scheduling",
                                "tools": [
                                    {
                                        "type": "function",
                                        "name": tool["name"],
                                        "description": tool["description"],
                                        "inputSchema": tool["parameters"],
                                        "deferLoading": False,
                                    }
                                    for tool in self.profile["tools"]
                                ],
                            }
                        ],
                    },
                )
                thread = response["thread"]["id"]
                report["resumed"] = False
            for key, expected in (("model", self.profile["model"]), ("modelProvider", PROVIDER)):
                if key in response and response[key] != expected:
                    raise RuntimeError("Codex returned a different model or provider")
            durable_json(thread_path, {"thread_id": thread})
            report.update(thread_id=thread, status="running")
            durable_json(report_path, report)
            turn = transport.request(
                "turn/start",
                {
                    "threadId": thread,
                    "cwd": str(self.workspace),
                    "model": self.profile["model"],
                    "effort": self.profile["reasoning_effort"],
                    "approvalPolicy": "never",
                    "permissions": PROVIDER,
                    "input": [{"type": "text", "text": json.dumps(task, ensure_ascii=False)}],
                },
            )["turn"]["id"]
            report["turn_id"] = turn
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Outer decision turn exceeded its time budget")
                try:
                    event = transport.next_event(timeout=min(30, remaining))
                except TimeoutError:
                    continue
                method, params = event.get("method"), event.get("params", {})
                if params.get("threadId") not in (None, thread):
                    raise RuntimeError("Codex event belongs to another thread")
                if method == "item/tool/call":
                    if params.get("turnId") != turn or params.get("namespace") not in (
                        None,
                        "experiment",
                    ):
                        raise RuntimeError("Stale turn or unknown tool namespace")
                    if report["service_calls"] + report["native_calls"] >= self.max_calls:
                        raise RuntimeError("Outer decision tool budget exhausted")
                    call_id = params["callId"]
                    call_path = (
                        self.root
                        / "calls"
                        / (hashlib.sha256(call_id.encode()).hexdigest() + ".json")
                    )
                    if call_path.exists():
                        raise RuntimeError("Duplicate tool call; refusing re-execution")
                    durable_json(
                        call_path, {"call_id": call_id, "tool": params["tool"], "status": "started"}
                    )
                    arguments = params["arguments"]
                    try:
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                        result = {"ok": True, "data": dispatch(params["tool"], arguments)}
                    except (ValueError, TypeError, KeyError) as exc:
                        result = {"ok": False, "error": str(exc)}
                    durable_json(
                        call_path,
                        {
                            "call_id": call_id,
                            "tool": params["tool"],
                            "arguments": arguments,
                            "status": "completed",
                            "result": result,
                        },
                    )
                    report["service_calls"] += 1
                    evidence = self.workspace / "evidence" / call_path.name
                    durable_json(evidence, result)
                    transport.send(
                        {
                            "id": event["id"],
                            "result": {
                                "success": result["ok"],
                                "contentItems": [{"type": "inputText", "text": canonical(result)}],
                            },
                        }
                    )
                elif method == "thread/tokenUsage/updated":
                    report["usage"] = params.get("tokenUsage", {})
                elif method == "item/completed":
                    item = params.get("item", {})
                    if item.get("type") == "agentMessage":
                        report["text"] = item.get("text", "")
                    elif item.get("type") in NATIVE_ITEMS:
                        report["native_calls"] += 1
                        if report["service_calls"] + report["native_calls"] > self.max_calls:
                            raise RuntimeError("Outer decision tool budget exhausted")
                elif method == "turn/completed":
                    if (
                        params.get("turn", {}).get("id") != turn
                        or params["turn"].get("status") != "completed"
                    ):
                        raise RuntimeError("Codex turn failed/interrupted; no tools replayed")
                    report["status"] = "completed"
                    return report
                elif method == "error" and not params.get("willRetry", False):
                    raise RuntimeError("Codex reported a terminal error")
                elif "id" in event and method:
                    raise RuntimeError(f"Unexpected Codex capability request: {method}")
                durable_json(report_path, report)
        except BaseException as exc:
            report.update(status="error", error_type=type(exc).__name__)
            raise
        finally:
            if transport is not None:
                transport.close()
            durable_json(report_path, report)
