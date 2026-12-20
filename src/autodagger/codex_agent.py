"""Local Codex app-server transport and tool output formatting."""

from __future__ import annotations

import base64
import copy
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from .agent import function_output
from .archive import write_json

PROVIDER = "autodagger"
TOKEN_ENV = "AUTODAGGER_MODEL_TOKEN"
DEFAULT_API_BASE_URL = "https://api.openai.com/v1"
NATIVE_ITEMS = {"commandExecution", "fileChange", "imageView"}
READ_ONLY_TOOLS = frozenset({"episode_summary", "read_frames"})


class AppServerTransport:
    """One local stdio process; requests are never retried or physically replayed."""

    def __init__(self, argv, workspace, env, *, secret):
        self.pending = deque()
        self.incoming = queue.Queue()
        self.serial = 0
        self.secret = secret
        self.stderr = (workspace.parent / "app-server.stderr.log").open("a")
        self.process = subprocess.Popen(
            argv,
            cwd=workspace,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.readers = [
            threading.Thread(target=self._read_stdout, daemon=True),
            threading.Thread(target=self._read_stderr, daemon=True),
        ]
        for reader in self.readers:
            reader.start()

    def _read_stdout(self):
        try:
            for line in self.process.stdout:
                try:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError("Expected an object")
                    self.incoming.put(message)
                except ValueError:
                    self.incoming.put(RuntimeError("Invalid app-server JSON message"))
        finally:
            self.incoming.put(EOFError("Codex app-server closed stdout"))

    def _read_stderr(self):
        for line in self.process.stderr:
            self.stderr.write(line.replace(self.secret, "[REDACTED]"))
            self.stderr.flush()

    def send(self, message):
        self.process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        self.process.stdin.flush()

    def _receive(self, timeout):
        try:
            event = self.incoming.get(timeout=max(0.001, timeout))
        except queue.Empty as exc:
            raise TimeoutError("Timed out waiting for Codex app-server") from exc
        if isinstance(event, BaseException):
            raise event
        return event

    def request(self, method, params, timeout=30):
        self.serial += 1
        identifier = self.serial
        self.send({"jsonrpc": "2.0", "id": identifier, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            event = self._receive(deadline - time.monotonic())
            if event.get("id") == identifier and "method" not in event:
                if "error" in event:
                    path = Path(self.stderr.name).with_name("rpc-errors.jsonl")
                    with path.open("a") as stream:
                        stream.write(
                            json.dumps({"method": method, "error": event["error"]}).replace(
                                self.secret, "[REDACTED]"
                            )
                            + "\n"
                        )
                    # Do not expose arbitrary server/provider error bodies or credentials.
                    code = event["error"].get("code", "unknown")
                    raise RuntimeError(f"Codex RPC {method} rejected (code={code})")
                return event.get("result", {})
            self.pending.append(event)
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Codex RPC {method}")

    def next_event(self, timeout=30):
        return self.pending.popleft() if self.pending else self._receive(timeout)

    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        for reader in self.readers:
            reader.join(timeout=2)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr, self.stderr):
            stream.close()


def launch_config(workspace, *, auth_mode, compact_at, codex="codex"):
    """Isolated config: no inherited personal account, MCP servers, or project rules."""
    base_url = os.environ.get("AUTODAGGER_API_BASE_URL", "").strip() or DEFAULT_API_BASE_URL
    config = {
        "model_provider": PROVIDER,
        f"model_providers.{PROVIDER}.name": "CoEvoDAgger API authorization",
        f"model_providers.{PROVIDER}.base_url": base_url,
        f"model_providers.{PROVIDER}.env_key": TOKEN_ENV,
        f"model_providers.{PROVIDER}.wire_api": "responses",
        f"model_providers.{PROVIDER}.requires_openai_auth": False,
        f"model_providers.{PROVIDER}.supports_websockets": False,
        "project_root_markers": [".autodagger-agent-root"],
        "project_doc_max_bytes": 0,
        "default_permissions": PROVIDER,
        f"permissions.{PROVIDER}.extends": ":workspace",
        f"permissions.{PROVIDER}.filesystem": {
            ":root": "deny",
            ":minimal": "read",
            ":tmpdir": "deny",
            ":slash_tmp": "deny",
            ":workspace_roots": {".": "write"},
            str(Path(sys.prefix).resolve()): "read",
            str(Path(shutil.which(codex) or codex).resolve().parent): "read",
            str(Path(sys.executable).resolve().parent.parent): "read",
        },
        f"permissions.{PROVIDER}.network.enabled": False,
        "shell_environment_policy.inherit": "none",
        "shell_environment_policy.set": {
            "PATH": str(Path(sys.executable).resolve().parent) + os.pathsep + os.defpath,
            "PYTHONPATH": str(
                Path(sys.prefix)
                / "lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            ),
        },
        "features.multi_agent": False,
        "features.shell_snapshot": False,
        "features.skill_mcp_dependency_install": False,
        "web_search": "disabled",
    }

    if compact_at is not None:
        config["model_auto_compact_token_limit"] = compact_at
    return config


def toml_literal(value):
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(json.dumps(key) + "=" + toml_literal(item) for key, item in value.items())
            + "}"
        )
    return json.dumps(value)


def server_launch(
    workspace,
    home,
    *,
    auth_mode="api_key",
    compact_at=None,
    codex="codex",
    credential=None,
):
    """Shared explicit API-key authorization and process setup for teacher and coach roles."""
    if auth_mode != "api_key":
        raise ValueError(f"Unsupported auth_mode {auth_mode!r}; expected 'api_key'")
    config = launch_config(workspace, auth_mode=auth_mode, compact_at=compact_at, codex=codex)
    argv = [codex, "app-server", "--stdio", "--strict-config"]
    for key, value in config.items():
        argv.extend(["-c", key + "=" + toml_literal(value)])
    env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH")
        if key in os.environ
    }
    env["CODEX_HOME"] = str(home.resolve())
    if credential is None:
        credential = os.environ.get("AUTODAGGER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not credential:
        raise ValueError("Explicit API key is missing (set OPENAI_API_KEY or AUTODAGGER_API_KEY)")
    env[TOKEN_ENV] = credential
    return argv, env, config, credential


def compact_tool_output(result, tool, workspace, index):
    """Keep full evidence on disk and RGB in vision input; trim redundant telemetry."""
    content = function_output(copy.deepcopy(result))
    full = json.loads(content[0]["text"])
    images = []
    visual = []
    image_paths = []
    for item in content[1:]:
        if item["type"] == "input_image":
            url = item["image_url"]
            if not url.startswith("data:image/png;base64,"):
                raise ValueError("Expected a recorded PNG data URI")
            path = workspace / "evidence" / f"{index:04d}-{len(images)}.png"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(base64.b64decode(url.split(",", 1)[1], validate=True))
            image_paths.append(str(path.relative_to(workspace)))
            images.append({"type": "inputImage", "imageUrl": url})
            visual.append(images[-1])
        elif item["type"] == "input_text":
            visual.append({"type": "inputText", "text": item["text"]})
    evidence = workspace / "evidence" / f"{index:04d}.json"
    write_json(evidence, {"tool": tool, "result": full, "images": image_paths})
    focused = copy.deepcopy(full)
    data = focused.get("data")
    if isinstance(data, dict):
        observation = data.get("observation")
        if tool == "correct_eef":
            # Pose, errors, limits and task result already appear at the top level.
            data.pop("observation", None)
        elif tool in {"fork_at", "run_student"} and isinstance(observation, dict):
            values = observation.get("values", {})
            data["observation"] = {
                "values": {
                    key: value
                    for key, value in values.items()
                    if key
                    in {
                        "robot0_eef_pos",
                        "robot0_eef_quat_site",
                        "robot0_joint_pos",
                        "robot0_gripper_qpos",
                        "robot0_base_pos",
                        "robot0_base_quat",
                    }
                },
                "metadata": observation.get("metadata", {}),
            }
    focused["full_feedback_file"] = str(evidence.relative_to(workspace))
    focused["image_files"] = image_paths
    return [{"type": "inputText", "text": json.dumps(focused, ensure_ascii=False)}, *visual]
