from __future__ import annotations


def create_backend(spec: dict):
    kind = spec.get("kind")
    if kind == "robosuite":
        from .robosuite import RoboSuiteBackend

        return RoboSuiteBackend(**spec.get("config", {}))
    raise ValueError(f"Unsupported backend {kind!r}")
