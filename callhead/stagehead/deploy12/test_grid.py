"""CPU smoke checks for the packaged grid ensemble and policy."""

from types import SimpleNamespace

import numpy as np
import torch

from stagehead.deploy12._shared import load_config, make_tracker
from stagehead.deploy12.head import CallHead
from stagehead.deploy12.policy import CallPolicy
from stagehead.deploy12.rules_live import LiveRules


def test_packaged_restock_ensemble(monkeypatch):
    monkeypatch.delenv("CALLHEAD12_MODEL_RUN", raising=False)
    torch.set_num_threads(1)
    config = load_config()
    assert config["operating_point"] == "v18-grid-t95"
    tracker = make_tracker("RestockBowls", config)
    assert tracker.held_rule == "v6"
    assert tracker.trace_version == "stagegt12-trace-v1.5-restock"
    head = CallHead(config["model_run"])
    assert len(head.models) == 15
    assert head.config["cfg"]["vis"] == "grid"
    assert "restock:SWING" in head.config["prims"]
    out = {
        "task": "RestockBowls",
        "primitive": "SWING",
        "stage_key": "0:SWING",
        "n_ops": 3,
        "op_index": 0,
        "B": 960,
    }
    obs = {
        "observation/state": np.zeros(16),
        "siglip_features": {"grid": np.zeros((3, 16, 2048), dtype=np.float16)},
        "queue_native": np.zeros((16, 12)),
    }
    features = head.features(obs, out, {}, 0, 3600, 0, 960)
    assert features["prim"].item() == head.config["prims"].index("restock:SWING")
    score = head.score(obs, out, {}, 0, 3600, 0, 960)
    assert 0.0 <= score["risk"] <= 1.0
    assert 0.0 <= score["risk_std"] <= 0.5


def test_restock_cadence_and_threshold():
    cfg = load_config()
    route = [
        {
            "stage_index": 0,
            "op_index": 0,
            "op_key": "door",
            "stage_key": "0:GRASP",
            "primitive": "GRASP",
        },
    ]
    tables = {**cfg["tables"]["restock"], "route": route}
    rules = LiveRules("restock", {"enabled": []}, tables)
    out = {
        "stage": 0,
        "stage_index": 0,
        "op_index": 0,
        "op_stage": [0],
        "op_completed": [False],
        "events": [],
    }
    measure = {"env_success": False}
    scores = {0: 0.949, 16: 0.95}
    head = SimpleNamespace(score=lambda *args: {"risk": scores.pop(args[3])})
    policy = CallPolicy("RestockBowls", head, rules, cfg)
    for step in range(17):
        policy.on_step(step, out, measure)
        result = policy.on_decision({}, out, measure, step)
        assert result["call"] == (step == 16)
    assert not scores
