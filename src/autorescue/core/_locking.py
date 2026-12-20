"""Cross-platform advisory file locking (`fcntl` on POSIX, `msvcrt` fallback on Windows)."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None

_FALLBACK_LOCK = threading.RLock()


@contextmanager
def file_lock(path: str | Path, *, exclusive: bool = True) -> Iterator[None]:
    """Acquire an advisory lock on `path` safely across POSIX and Windows platforms."""
    lock_p = Path(path)
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    if _fcntl is not None:
        with lock_p.open("a+", encoding="utf-8") as handle:
            mode = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
            _fcntl.flock(handle.fileno(), mode)
            try:
                yield
            finally:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)
        return

    with _FALLBACK_LOCK:
        if _msvcrt is not None:  # pragma: no cover - Windows
            with lock_p.open("a+b") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                _msvcrt.locking(handle.fileno(), _msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    handle.seek(0)
                    _msvcrt.locking(handle.fileno(), _msvcrt.LK_UNLCK, 1)
            return
        yield
