"""Tier 0 Frozen Core — Isolated Sandboxed Subprocess Worker for Stage Programs."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import sys
from typing import Any

MAX_MESSAGE = 1_000_000
MAX_SOURCE_BYTES = 48_000
MAX_PRELUDE_BYTES = 64_000

ALLOWED_ATTRIBUTES = {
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


class WorkerASTValidator(ast.NodeVisitor):
    """Self-contained AST guard inside `-I -S` isolated Python worker process."""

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
            raise ValueError(f"{type(node).__name__} is not allowed in stage programs")
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name != "math" or alias.asname is not None:
                raise ValueError("Only 'import math' without aliasing is allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_") or node.attr not in ALLOWED_ATTRIBUTES:
            raise ValueError(f"Attribute {node.attr!r} is not a public stage-program operation")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            raise ValueError("Private and dunder names are not allowed")


def validate_worker_source(source: str, *, max_bytes: int = MAX_SOURCE_BYTES) -> ast.Module:
    if not isinstance(source, str) or not source.strip() or len(source.encode("utf-8")) > int(max_bytes):
        raise ValueError(f"Require non-empty Python source <= {int(max_bytes)} bytes")
    try:
        tree = ast.parse(source, mode="exec")
        WorkerASTValidator().visit(tree)
        compile(tree, "<autorescue-program>", "exec")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Invalid stage program: {exc}") from exc
    return tree


def restricted_import(
    name: str,
    globals_dict: Any = None,
    locals_dict: Any = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if name != "math" or level or fromlist:
        raise ImportError("Only math may be imported")
    return math


class BudgetExceeded(BaseException):
    pass


class BoundedOutput:
    def __init__(self) -> None:
        self.text = ""

    def write(self, text: str) -> int:
        self.text += text[: max(0, 16_000 - len(self.text))]
        return len(text)

    def flush(self) -> None:
        pass


def send(stream: Any, message: dict[str, Any]) -> None:
    encoded = json.dumps(message, allow_nan=False)
    if len(encoded.encode("utf-8")) > MAX_MESSAGE:
        raise ValueError("Program RPC/result exceeds bounded message size")
    stream.write(encoded + "\n")
    stream.flush()


def execute(request: dict[str, Any], incoming: Any, outgoing: Any) -> None:
    prelude_src = str(request.get("prelude") or "")
    prelude_tree = (
        validate_worker_source(prelude_src, max_bytes=MAX_PRELUDE_BYTES)
        if prelude_src.strip()
        else None
    )
    tree = validate_worker_source(request["source"])
    sequence = 0

    def remote(name: str) -> Any:
        def call(**arguments: Any) -> Any:
            nonlocal sequence
            sequence += 1
            send(outgoing, {"type": "call", "id": sequence, "tool": name, "arguments": arguments})
            line = incoming.readline(MAX_MESSAGE + 2)
            if not line.endswith("\n") or len(line.encode("utf-8")) > MAX_MESSAGE:
                raise RuntimeError("Incomplete or oversized program API reply")
            reply = json.loads(line)
            if reply.get("id") != sequence:
                raise RuntimeError("Program API reply sequence mismatch")
            if not reply["ok"]:
                raise RuntimeError(reply["error"])
            return reply["data"]

        return call

    builtins = {
        "__import__": restricted_import,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    env_ns = {"__builtins__": builtins, **{name: remote(name) for name in request["tools"]}}
    output = BoundedOutput()
    events = 0

    def trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal events
        if frame.f_code.co_filename == "<autorescue-program>" and event in {"line", "call"}:
            events += 1
            if events > request["max_events"]:
                raise BudgetExceeded("Program computation budget exhausted")
        return trace

    result: dict[str, Any] = {"type": "done", "program_ok": False, "result": None}
    try:
        with contextlib.redirect_stdout(output):
            if prelude_tree is not None:
                exec(compile(prelude_tree, "<autorescue-primitives>", "exec"), env_ns, env_ns)
            sys.settrace(trace)
            exec(compile(tree, "<autorescue-program>", "exec"), env_ns, env_ns)
            result.update(program_ok=True, result=env_ns.get("result"))
    except BaseException as exc:
        frames = []
        tb = exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<autorescue-program>":
                frames.append(tb.tb_lineno)
            tb = tb.tb_next
        result.update(error=f"{type(exc).__name__}: {exc}", error_lines=frames)
    finally:
        sys.settrace(None)
    result.update(stdout=output.text, computation_events=events)
    try:
        send(outgoing, result)
    except (ValueError, TypeError, RecursionError) as exc:
        send(
            outgoing,
            {
                "type": "done",
                "program_ok": False,
                "result": None,
                "error": f"Invalid program result: {type(exc).__name__}: {exc}",
            },
        )


def main() -> None:
    if sys.platform != "win32":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    request = json.loads(sys.stdin.readline(MAX_MESSAGE + 2))
    execute(request, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
