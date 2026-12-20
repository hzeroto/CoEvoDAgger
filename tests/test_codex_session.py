"""Persistent outer Codex protocol; fake model transport, no API or physics."""

from collections import deque

import pytest

from autodagger.archive import read_json
from autodagger.codex_agent import TOKEN_ENV
from autodagger.codex_session import CodexSession


class Transport:
    instances = []
    events_factory = None

    def __init__(self, argv, workspace, env, *, secret):
        assert secret == "fixture-secret" and env[TOKEN_ENV] == secret
        self.workspace, self.env = workspace, env
        self.requests, self.messages = [], []
        self.closed = False
        self.events = deque(type(self).events_factory() if type(self).events_factory else [done()])
        type(self).instances.append(self)

    def request(self, method, params, timeout=30):
        self.requests.append((method, params))
        if method == "initialize":
            return {"userAgent": "offline"}
        if method in {"thread/start", "thread/resume"}:
            return {
                "thread": {"id": "persistent-thread"},
                "model": params["model"],
                "modelProvider": params["modelProvider"],
            }
        if method == "turn/start":
            return {"turn": {"id": "active-turn"}}
        raise AssertionError(method)

    def send(self, message):
        self.messages.append(message)

    def next_event(self, timeout=30):
        return self.events.popleft()

    def close(self):
        self.closed = True


def done(status="completed"):
    return {
        "method": "turn/completed",
        "params": {
            "threadId": "persistent-thread",
            "turn": {"id": "active-turn", "status": status},
        },
    }


def call(call_id="one", turn="active-turn", thread="persistent-thread", namespace="experiment"):
    return {
        "id": 90,
        "method": "item/tool/call",
        "params": {
            "threadId": thread,
            "turnId": turn,
            "namespace": namespace,
            "callId": call_id,
            "tool": "inspect",
            "arguments": {"task_id": "one"},
        },
    }


@pytest.fixture
def session(tmp_path):
    Transport.instances, Transport.events_factory = [], None
    return CodexSession(
        tmp_path / "session",
        model="offline",
        instructions="Outer skill fixture",
        tools=[],
        credential="fixture-secret",
        transport_factory=Transport,
    )


def test_fresh_process_resumes_thread_and_keeps_private_home(session, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.setenv("AUTODAGGER_API_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("CODEX_HOME", "unrelated-home")
    assert not session({"cycle": 1}, lambda *_: {})["resumed"]
    second = session({"cycle": 2}, lambda *_: {})
    assert second["resumed"] and second["thread_id"] == "persistent-thread"
    first, resumed = Transport.instances
    assert first.env["CODEX_HOME"] == resumed.env["CODEX_HOME"] != "unrelated-home"
    assert "OPENAI_API_KEY" not in first.env
    assert "thread/start" in dict(first.requests)
    assert "thread/resume" in dict(resumed.requests) and "thread/start" not in dict(
        resumed.requests
    )
    assert dict(first.requests)["thread/start"]["dynamicTools"][0]["name"] == "experiment"
    assert "dynamicTools" not in dict(resumed.requests)["thread/resume"]
    assert all(t.closed for t in Transport.instances)
    runtime = (session.root / "runtime.json").read_text()
    assert "fixture-secret" not in runtime
    assert "example.invalid" not in runtime
    assert str(session.root) not in runtime
    assert set(read_json(session.root / "runtime.json")) == {"provider"}


def test_proxy_metadata_omits_endpoint(monkeypatch):
    from autorescue.core.sim_io import configure_codex_proxy

    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")
    report = configure_codex_proxy("https://example.invalid")
    assert report == {"proxy_configured": True, "respect_system_proxy": True}


def test_tools_return_evidence_and_errors_without_private_reasoning(session):
    Transport.events_factory = lambda: [
        {
            "method": "item/completed",
            "params": {"item": {"type": "reasoning", "text": "private-fixture"}},
        },
        call(),
        done(),
    ]
    report = session({}, lambda name, arguments: {"verified": True})
    assert report["service_calls"] == 1
    reply = Transport.instances[-1].messages[-1]["result"]
    assert reply["success"] and "verified" in reply["contentItems"][0]["text"]
    assert len(list((session.workspace / "evidence").glob("*.json"))) == 1
    assert "private-fixture" not in str(read_json(next((session.root / "turns").glob("*.json"))))


@pytest.mark.parametrize("bad", ["duplicate", "thread", "turn", "namespace"])
def test_stale_or_duplicate_calls_never_dispatch_twice(session, bad):
    second = call() if bad == "duplicate" else call(call_id="two", **{bad: "wrong"})
    Transport.events_factory = lambda: [call(), second, done()]
    calls = []
    with pytest.raises(RuntimeError):
        session({}, lambda *args: calls.append(args))
    assert len(calls) == 1 and Transport.instances[-1].closed


def test_durable_call_id_blocks_reexecution_after_session_restart(session):
    Transport.events_factory = lambda: [call(), done()]
    session({}, lambda *_: {})
    with pytest.raises(RuntimeError, match="Duplicate"):
        session({}, lambda *_: pytest.fail("must not replay call"))


def test_failed_turn_is_not_success_and_is_not_retried(session):
    Transport.events_factory = lambda: [done("failed")]
    with pytest.raises(RuntimeError, match="failed/interrupted"):
        session({}, lambda *_: {})
    assert len(Transport.instances) == 1
    assert read_json(next((session.root / "turns").glob("*.json")))["status"] == "error"


def test_profile_cannot_silently_switch_model_or_tools(session):
    with pytest.raises(ValueError, match="profile changed"):
        CodexSession(session.root, model="different", instructions="Outer skill fixture", tools=[])
