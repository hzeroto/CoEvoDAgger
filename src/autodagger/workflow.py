"""Durable JSON persistence and POSIX file locking helpers."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

from .archive import write_json


def canonical(value) -> str:
    """Serialize `value` to canonical deterministic JSON."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def durable_json(path: Path, value) -> None:
    """Atomically write and fsync a JSON file and its parent directory."""
    write_json(path, value)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def lock_file(path: Path, *, blocking: bool = False):
    """Acquire an exclusive POSIX flock on `path`."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"Execution is already owned: {path}") from None
        try:
            yield stream.fileno()
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
