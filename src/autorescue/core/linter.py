"""Tier 0 Frozen Core — Non-Privileged AST Firewall, Payload Leak Guard, and Codebase Hashing."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

MAX_PROGRAM_BYTES = 48_000

ALLOWED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "get",
        "keys",
        "values",
        "items",
        "copy",
        "append",
        "extend",
        "pop",
        "index",
        "count",
        "sort",
        *[name for name in dir(math) if not name.startswith("_")],
    }
)

FORBIDDEN_PRIVILEGED_SIM_RE = re.compile(
    r"\b("
    r"body_xpos|body_xquat|body_xmat|geom_xpos|geom_xmat|site_xpos|site_xmat|"
    r"get_knobs_state|get_curr_lid_pos|get_lid_closed_pos|_check_success|"
    r"mj_getState|mj_setState|mujoco|robosuite|robocasa|qpos_addr"
    r")\b"
)

PRIVILEGED_FORBIDDEN_AGENT_KEYS: frozenset[str] = frozenset(
    {
        "progress_remaining",
        "prev_progress_remaining",
        "progress_delta",
        "raw_angle_rad",
        "pos_dist_m",
        "tilt_rad",
        "target_pos_world",
        "object_pos_world",
        "closed_lid_pos_world",
        "other_dof_disp",
        "body_xpos",
        "qpos_addr",
        "knobs_state",
    }
)


class NonPrivilegedASTValidator(ast.NodeVisitor):
    """Static AST firewall allowing only bounded pure computation + public host RPC calls."""

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(
            node,
            (
                ast.AsyncFunctionDef,
                ast.Await,
                ast.ClassDef,
                ast.Delete,
                ast.Global,
                ast.ImportFrom,
                ast.Nonlocal,
                ast.With,
                ast.AsyncWith,
            ),
        ):
            raise ValueError(f"{type(node).__name__} is forbidden in non-privileged rescue programs")
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name != "math" or alias.asname is not None:
                raise ValueError("Only 'import math' without aliasing is permitted")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_") or node.attr not in ALLOWED_ATTRIBUTES:
            raise ValueError(f"Attribute {node.attr!r} is not in the public non-privileged allowlist")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            raise ValueError(f"Private/dunder identifier {node.id!r} is forbidden")


def validate_non_privileged_python(source: str, *, max_bytes: int = MAX_PROGRAM_BYTES) -> ast.Module:
    """Validate that Python source is syntactically valid, bounded, and strictly non-privileged."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Program source must be a non-empty string")
    encoded_len = len(source.encode("utf-8"))
    if encoded_len > max_bytes:
        raise ValueError(f"Program source ({encoded_len} bytes) exceeds limit of {max_bytes} bytes")
    match = FORBIDDEN_PRIVILEGED_SIM_RE.search(source)
    if match is not None:
        raise ValueError(f"Forbidden privileged simulator identifier {match.group(0)!r} in source")
    try:
        tree = ast.parse(source, mode="exec")
        NonPrivilegedASTValidator().visit(tree)
        compile(tree, "<autorescue-program>", "exec")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Invalid rescue program syntax: {exc}") from exc
    return tree


def assert_no_privileged_leak(payload: Any) -> None:
    """Raise AssertionError if any privileged ground-truth key appears in an agent-visible payload."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if str(key) in PRIVILEGED_FORBIDDEN_AGENT_KEYS:
                raise AssertionError(f"Privileged simulator key {key!r} leaked into agent payload")
            assert_no_privileged_leak(value)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            assert_no_privileged_leak(item)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def compute_codebase_sha256(src_root: str | Path | None = None) -> str:
    """Compute deterministic SHA-256 across all `.py` modules in `src/autorescue`."""
    root = Path(src_root) if src_root is not None else Path(__file__).resolve().parents[1]
    records: list[tuple[str, str]] = []
    for py_file in sorted(root.rglob("*.py")):
        rel = py_file.relative_to(root).as_posix()
        records.append((rel, file_sha256(py_file)))
    return json_sha256(records)
