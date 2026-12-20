"""Numerical hooks for sampling, loss computation and checkpoint merging.

Supports four extension points in `src/autorescue/sft/`:
  1. `sample_weight` -> `sample_weight_fn(orig_steps, base_weights, meta)`
  2. `action_mask`   -> `action_mask_fn(action_chunks, base_loss_mask, meta)`
  3. `loss_modifier` -> `loss_modifier_fn(base_loss, actions, loss_mask, trainable_params, base_params)`
  4. `merge`         -> `merge_fn(g0_flat, sft_flat, alpha, meta)`

Every hook must pass static AST security validation (pure numerical computation only;
no filesystem, subprocess, network, or reflection escapes) and a 2-step synthetic
dry-run smoke test before any GPU job is launched.
"""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

VALID_HOOK_KINDS: tuple[str, ...] = (
    "sample_weight",
    "action_mask",
    "loss_modifier",
    "merge",
)

HOOK_ENTRYPOINTS: dict[str, str] = {
    "sample_weight": "sample_weight_fn",
    "action_mask": "action_mask_fn",
    "loss_modifier": "loss_modifier_fn",
    "merge": "merge_fn",
}

HOOK_MIN_ARITY: dict[str, int] = {
    "sample_weight": 3,
    "action_mask": 3,
    "loss_modifier": 5,
    "merge": 4,
}

MAX_HOOK_BYTES: int = 65_536
MAX_SAMPLE_WEIGHT: float = 10.0

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "__future__",
        "collections",
        "math",
        "numpy",
        "jax",
        "typing",
    }
)

ALLOWED_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "collections.abc",
        "math",
        "numpy",
        "jax",
        "jax.numpy",
        "typing",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__dict__",
        "__globals__",
        "__import__",
        "__mro__",
        "__subclasses__",
        "fromfile",
        "load",
        "loadtxt",
        "popen",
        "remove",
        "rmdir",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "system",
        "tofile",
        "unlink",
        "write_bytes",
        "write_text",
    }
)


class HookSecurityError(ValueError):
    """Raised when a Level-2 SFT plugin hook violates static AST or sandbox rules."""


def _is_allowed_module(mod_name: str) -> bool:
    clean = str(mod_name or "").strip()
    if not clean:
        return False
    if clean in ALLOWED_IMPORT_MODULES:
        return True
    root = clean.split(".", 1)[0]
    return root in ("numpy", "jax") and not any(
        bad in clean for bad in ("experimental.compilation_cache", "lib", "distributed")
    )


def validate_hook_source(source: str, *, hook_kind: str) -> dict[str, Any]:
    """Statically validate hook Python source via AST without executing it."""
    kind = str(hook_kind).strip().lower()
    if kind not in HOOK_ENTRYPOINTS:
        raise ValueError(f"Unknown hook_kind {hook_kind!r}; expected one of {VALID_HOOK_KINDS}")
    if not isinstance(source, str) or not source.strip():
        raise HookSecurityError("Hook source must be a non-empty Python string")
    raw_bytes = source.encode("utf-8")
    if len(raw_bytes) > MAX_HOOK_BYTES:
        raise HookSecurityError(
            f"Hook source exceeds size limit ({len(raw_bytes)} > {MAX_HOOK_BYTES} bytes)"
        )

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise HookSecurityError(f"Hook syntax error: {exc}") from exc

    imports_seen: list[str] = []
    entrypoint = HOOK_ENTRYPOINTS[kind]
    found_entry: ast.FunctionDef | None = None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_module(alias.name):
                    raise HookSecurityError(
                        f"Disallowed import {alias.name!r} in {kind} hook; "
                        f"allowed roots: {sorted(ALLOWED_IMPORT_ROOTS)}"
                    )
                imports_seen.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise HookSecurityError("Relative imports are disallowed in SFT plugin hooks")
            mod = str(node.module or "")
            if not _is_allowed_module(mod):
                raise HookSecurityError(
                    f"Disallowed from-import {mod!r} in {kind} hook; "
                    f"allowed modules: {sorted(ALLOWED_IMPORT_MODULES)}"
                )
            imports_seen.append(mod)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALL_NAMES:
                    raise HookSecurityError(f"Disallowed call {node.func.id!r} in SFT plugin hook")
                if node.func.id == "type" and len(node.args) >= 3:
                    raise HookSecurityError("Dynamic class construction via 3-arg type() is disallowed")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in FORBIDDEN_ATTR_NAMES:
                    raise HookSecurityError(
                        f"Disallowed method call .{node.func.attr}() in SFT plugin hook"
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES or (
                node.attr.startswith("__") and node.attr.endswith("__")
            ):
                raise HookSecurityError(
                    f"Disallowed attribute access .{node.attr} in SFT plugin hook"
                )
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__loader__", "__spec__"):
                raise HookSecurityError(f"Disallowed identifier {node.id!r} in SFT plugin hook")

    for top in tree.body:
        if isinstance(top, ast.FunctionDef) and top.name == entrypoint:
            found_entry = top
            break

    if found_entry is None:
        raise HookSecurityError(
            f"Hook kind {kind!r} must define a top-level function `def {entrypoint}(...)`"
        )

    pos_count = len(found_entry.args.posonlyargs) + len(found_entry.args.args)
    has_vararg = found_entry.args.vararg is not None
    min_arity = HOOK_MIN_ARITY[kind]
    if not has_vararg and pos_count < min_arity:
        raise HookSecurityError(
            f"`{entrypoint}` requires at least {min_arity} positional arguments, got {pos_count}"
        )

    return {
        "ok": True,
        "hook_kind": kind,
        "entrypoint": entrypoint,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "imports": sorted(set(imports_seen)),
    }


def _build_safe_builtins() -> dict[str, Any]:
    def _safe_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if level != 0 or not _is_allowed_module(name):
            raise HookSecurityError(f"Runtime import blocked for {name!r}")
        return __import__(name, globals_, locals_, fromlist, level)

    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "RuntimeError": RuntimeError,
        "TypeError": TypeError,
        "ValueError": ValueError,
    }


def load_hook_callable(
    hook_path: str | Path,
    *,
    hook_kind: str,
) -> tuple[Callable[..., Any], str]:
    """Validate and load a Level-2 SFT plugin hook callable in a restricted namespace."""
    path = Path(hook_path)
    if not path.is_file():
        raise FileNotFoundError(f"SFT plugin hook file not found: {path}")
    source = path.read_text(encoding="utf-8")
    meta = validate_hook_source(source, hook_kind=hook_kind)
    namespace: dict[str, Any] = {
        "__builtins__": _build_safe_builtins(),
        "__name__": f"sft_hook_{meta['hook_kind']}",
    }
    exec(compile(source, str(path), "exec"), namespace, namespace)  # noqa: S102
    fn = namespace.get(meta["entrypoint"])
    if not callable(fn):
        raise HookSecurityError(f"Hook entrypoint {meta['entrypoint']!r} is not callable")
    return fn, str(meta["sha256"])


def apply_sample_weight_hook(
    fn: Callable[..., Any],
    orig_steps: np.ndarray,
    base_weights: np.ndarray,
    meta: Mapping[str, Any],
) -> np.ndarray:
    """Safely invoke `sample_weight_fn` and bound output to finite `[0.0, 10.0]` float32."""
    base_arr = np.asarray(base_weights, dtype=np.float32)
    out = fn(
        np.asarray(orig_steps, dtype=np.int64).copy(),
        base_arr.copy(),
        dict(meta),
    )
    arr = np.asarray(out, dtype=np.float32)
    if arr.shape != base_arr.shape:
        raise ValueError(
            f"sample_weight_fn returned shape {arr.shape}, expected {base_arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("sample_weight_fn returned non-finite (NaN/Inf) weights")
    return np.clip(arr, 0.0, MAX_SAMPLE_WEIGHT).astype(np.float32)


def apply_action_mask_hook(
    fn: Callable[..., Any],
    action_chunks: np.ndarray,
    base_loss_mask: np.ndarray,
    meta: Mapping[str, Any],
) -> np.ndarray:
    """Safely invoke `action_mask_fn` and bound output to finite `[0.0, 1.0]` float32."""
    base_arr = np.asarray(base_loss_mask, dtype=np.float32)
    out = fn(
        np.asarray(action_chunks, dtype=np.float32).copy(),
        base_arr.copy(),
        dict(meta),
    )
    arr = np.asarray(out, dtype=np.float32)
    if arr.shape != base_arr.shape:
        raise ValueError(
            f"action_mask_fn returned shape {arr.shape}, expected {base_arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("action_mask_fn returned non-finite (NaN/Inf) action masks")
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def apply_loss_modifier_hook(
    fn: Callable[..., Any],
    base_loss: Any,
    actions: Any,
    loss_mask: Any,
    trainable_params: Any,
    base_params: Any,
) -> Any:
    """Safely invoke `loss_modifier_fn` (JAX-traceable inside `@jax.jit`, eager-checked on numpy)."""
    out = fn(base_loss, actions, loss_mask, trainable_params, base_params)
    ndim = getattr(out, "ndim", None)
    if ndim is None:
        if not isinstance(out, (int, float, np.number)):
            raise ValueError(f"loss_modifier_fn must return a scalar loss, got {type(out).__name__}")
        if not np.isfinite(float(out)):
            raise ValueError("loss_modifier_fn returned non-finite scalar loss")
        return out
    if int(ndim) != 0:
        raise ValueError(
            f"loss_modifier_fn must return a 0D scalar loss, got shape={getattr(out, 'shape', None)}"
        )
    if isinstance(out, (np.ndarray, np.generic)) and not np.all(np.isfinite(out)):
        raise ValueError("loss_modifier_fn returned non-finite numpy loss")
    return out


def apply_merge_hook(
    fn: Callable[..., Any],
    g0_flat: Mapping[str, np.ndarray],
    sft_flat: Mapping[str, np.ndarray],
    alpha: float,
    meta: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Safely invoke `merge_fn` and verify exact key/shape preservation and finiteness."""
    g0_copy = {k: np.asarray(v, dtype=np.float32) for k, v in g0_flat.items()}
    sft_copy = {k: np.asarray(v, dtype=np.float32) for k, v in sft_flat.items()}
    out = fn(g0_copy, sft_copy, float(alpha), dict(meta))
    if not isinstance(out, Mapping):
        raise ValueError(f"merge_fn must return a dict/Mapping, got {type(out).__name__}")
    expected_keys = set(sft_copy.keys())
    actual_keys = set(out.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)[:5]
        extra = sorted(actual_keys - expected_keys)[:5]
        raise ValueError(f"merge_fn key mismatch: missing={missing}, extra={extra}")
    merged: dict[str, np.ndarray] = {}
    for k, ref in sft_copy.items():
        arr = np.asarray(out[k], dtype=np.float32)
        if arr.shape != ref.shape:
            raise ValueError(f"merge_fn shape mismatch on {k!r}: got {arr.shape}, expected {ref.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"merge_fn produced non-finite values on key {k!r}")
        merged[k] = arr
    return merged


class _StrictTracerProxy:
    """Lightweight JAX-tracer emulator for CPU-only dry-run checks when `jax` is not installed.

    Supports standard tensor arithmetic and reduction methods (`.mean()`, `.sum()`, `.abs()`,
    `.clip()`, etc.) while explicitly rejecting NumPy host coercion (`__array__`, `__float__`)
    so hooks that mistakenly call `np.mean(tracer)` inside `loss_modifier_fn` fail dry-run
    instead of crashing on GPU with `jax.errors.TracerArrayConversionError`.
    """

    def __init__(self, data: Any) -> None:
        self._data = np.asarray(data, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    @property
    def size(self) -> int:
        return self._data.size

    def __array__(self, dtype: Any = None) -> np.ndarray:
        raise TypeError(
            "loss_modifier_fn attempted NumPy host coercion (__array__) on a traced tensor "
            "(e.g. `np.mean(...)`); use `jax.numpy` (`jnp.*`) or tensor methods (`.mean()`, `.sum()`) "
            "to remain JAX-traceable inside `@jax.jit`."
        )

    def __float__(self) -> float:
        raise TypeError(
            "loss_modifier_fn attempted Python float() conversion on a traced tensor; "
            "keep operations purely symbolic/differentiable inside `@jax.jit`."
        )

    def __bool__(self) -> bool:
        raise TypeError(
            "loss_modifier_fn attempted Python bool() branching on a traced tensor; "
            "use `jnp.where` instead of data-dependent `if` inside `@jax.jit`."
        )

    @staticmethod
    def _unwrap(other: Any) -> Any:
        return other._data if isinstance(other, _StrictTracerProxy) else other

    def _wrap(self, val: Any) -> _StrictTracerProxy:
        return _StrictTracerProxy(np.asarray(val, dtype=np.float32))

    def __add__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._data + self._unwrap(other))

    def __radd__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._unwrap(other) + self._data)

    def __sub__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._data - self._unwrap(other))

    def __rsub__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._unwrap(other) - self._data)

    def __mul__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._data * self._unwrap(other))

    def __rmul__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._unwrap(other) * self._data)

    def __truediv__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._data / self._unwrap(other))

    def __rtruediv__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._unwrap(other) / self._data)

    def __pow__(self, other: Any) -> _StrictTracerProxy:
        return self._wrap(self._data ** self._unwrap(other))

    def __neg__(self) -> _StrictTracerProxy:
        return self._wrap(-self._data)

    def __abs__(self) -> _StrictTracerProxy:
        return self._wrap(np.abs(self._data))

    def mean(self, axis: Any = None, keepdims: bool = False) -> _StrictTracerProxy:
        return self._wrap(self._data.mean(axis=axis, keepdims=keepdims))

    def sum(self, axis: Any = None, keepdims: bool = False) -> _StrictTracerProxy:
        return self._wrap(self._data.sum(axis=axis, keepdims=keepdims))

    def max(self, axis: Any = None, keepdims: bool = False) -> _StrictTracerProxy:
        return self._wrap(self._data.max(axis=axis, keepdims=keepdims))

    def min(self, axis: Any = None, keepdims: bool = False) -> _StrictTracerProxy:
        return self._wrap(self._data.min(axis=axis, keepdims=keepdims))

    def clip(self, a_min: Any = None, a_max: Any = None) -> _StrictTracerProxy:
        return self._wrap(np.clip(self._data, a_min, a_max))

    def astype(self, dtype: Any) -> _StrictTracerProxy:
        return _StrictTracerProxy(self._data.astype(dtype))


def dry_run_sft_hook(
    hook_path: str | Path,
    *,
    hook_kind: str,
) -> dict[str, Any]:
    """Run AST security validation + 2-step synthetic numerical smoke test on a Level-2 hook."""
    kind = str(hook_kind).strip().lower()
    path = Path(hook_path)
    report: dict[str, Any] = {
        "ok": False,
        "hook_kind": kind,
        "hook_path": str(path),
        "sha256": None,
        "checks": [],
        "error": None,
    }
    try:
        fn, sha = load_hook_callable(path, hook_kind=kind)
        report["sha256"] = sha
        report["checks"].append("ast_security_and_sandbox_load_passed")

        rng = np.random.Generator(np.random.PCG64(20261127))

        if kind == "sample_weight":
            for step_i, is_cotrain in enumerate((False, True), start=1):
                orig_steps = np.arange(40, dtype=np.int64)
                base_w = np.ones((40,), dtype=np.float32)
                if not is_cotrain:
                    base_w[:10] = 0.0
                    base_w[15:30] = 2.0
                segs = np.array(
                    ["VLA"] * 40
                    if is_cotrain
                    else (["ROOT"] * 15 + ["TEACHER"] * 15 + ["VLA"] * 10),
                    dtype="<U8",
                )
                meta = {
                    "task": "closeblenderlid",
                    "seed": 2,
                    "episode_uid": f"dry_run_ep_{step_i}",
                    "is_cotrain": is_cotrain,
                    "s0_step": 0 if is_cotrain else 15,
                    "call_steps": () if is_cotrain else (15,),
                    "handback_steps": () if is_cotrain else (30,),
                    "step_segments": segs,
                    "data_mode": "clean_trunk",
                }
                w_out = apply_sample_weight_hook(fn, orig_steps, base_w, meta)
                if not is_cotrain and float(np.sum(w_out)) <= 0.0:
                    raise ValueError("sample_weight_fn zeroed out all rescue episode weights")
                report["checks"].append(
                    f"smoke_step_{step_i}_cotrain_{int(is_cotrain)}_mean_{float(np.mean(w_out)):.4f}"
                )

        elif kind == "action_mask":
            for step_i, is_cotrain in enumerate((False, True), start=1):
                t_c = 8 if not is_cotrain else 4
                chunks = rng.standard_normal((t_c, 50, 32), dtype=np.float32)
                base_m = np.ones((t_c, 50, 32), dtype=np.float32)
                base_m[:, :, 10] = 0.0
                if not is_cotrain:
                    base_m[2:6, :, [7, 8, 9, 11]] = 0.0
                segs = np.array(
                    ["VLA"] * t_c
                    if is_cotrain
                    else ["ROOT", "ROOT", "TEACHER", "TEACHER", "TEACHER", "TEACHER", "VLA", "VLA"],
                    dtype="<U8",
                )
                meta = {
                    "task": "closeblenderlid",
                    "seed": 2,
                    "episode_uid": f"dry_run_ep_{step_i}",
                    "is_cotrain": is_cotrain,
                    "s0_step": 0 if is_cotrain else 2,
                    "kept_indices": np.arange(t_c, dtype=np.int64),
                    "step_segments": segs,
                }
                m_out = apply_action_mask_hook(fn, chunks, base_m, meta)
                if float(np.sum(m_out)) <= 0.0:
                    raise ValueError("action_mask_fn zeroed out the entire action loss mask")
                report["checks"].append(
                    f"smoke_step_{step_i}_cotrain_{int(is_cotrain)}_active_frac_{float(np.mean(m_out)):.4f}"
                )

        elif kind == "loss_modifier":
            base_params = {
                "action_out_proj/kernel": rng.standard_normal((16, 32), dtype=np.float32) * 0.1,
                "gemma_300m/_1/bias": np.zeros((16,), dtype=np.float32),
            }
            jax_mod = None
            jnp_mod = None
            try:
                import jax as _jax
                import jax.numpy as _jnp

                jax_mod = _jax
                jnp_mod = _jnp
            except Exception:
                pass

            if jax_mod is not None and jnp_mod is not None:
                base_j = {k: jnp_mod.asarray(v, dtype=jnp_mod.float32) for k, v in base_params.items()}

                @jax_mod.jit
                def _jit_val_and_grad(tr_p, bl, acts, lm):
                    def _inner(p):
                        return apply_loss_modifier_hook(fn, bl, acts, lm, p, base_j)

                    return jax_mod.value_and_grad(_inner)(tr_p)

                for step_i in (1, 2):
                    delta = 0.005 * float(step_i)
                    tr_j = {
                        k: jnp_mod.asarray(v + delta * np.ones_like(v), dtype=jnp_mod.float32)
                        for k, v in base_params.items()
                    }
                    bl_j = jnp_mod.asarray(0.18 / float(step_i), dtype=jnp_mod.float32)
                    acts_j = jnp_mod.asarray(
                        rng.standard_normal((2, 50, 32), dtype=np.float32), dtype=jnp_mod.float32
                    )
                    lm_np = np.ones((2, 50, 32), dtype=np.float32)
                    lm_np[:, :, 10] = 0.0
                    lm_j = jnp_mod.asarray(lm_np, dtype=jnp_mod.float32)
                    out_l, grads_j = _jit_val_and_grad(tr_j, bl_j, acts_j, lm_j)
                    val = float(np.asarray(out_l))
                    if not np.isfinite(val):
                        raise ValueError(f"loss_modifier_fn produced non-finite value {val}")
                    for gk, gv in grads_j.items():
                        if not np.all(np.isfinite(np.asarray(gv))):
                            raise ValueError(f"loss_modifier_fn produced non-finite gradient on {gk!r}")
                    report["checks"].append(f"smoke_step_{step_i}_jax_jit_grad_loss_{val:.6f}")
            else:
                base_p_proxy = {k: _StrictTracerProxy(v) for k, v in base_params.items()}
                for step_i in (1, 2):
                    delta = 0.005 * float(step_i)
                    tr_proxy = {
                        k: _StrictTracerProxy((v + delta * np.ones_like(v)).astype(np.float32))
                        for k, v in base_params.items()
                    }
                    base_loss_p = _StrictTracerProxy(np.float32(0.18 / float(step_i)))
                    actions_p = _StrictTracerProxy(rng.standard_normal((2, 50, 32), dtype=np.float32))
                    lm_np = np.ones((2, 50, 32), dtype=np.float32)
                    lm_np[:, :, 10] = 0.0
                    lm_p = _StrictTracerProxy(lm_np)
                    out_l = apply_loss_modifier_hook(
                        fn, base_loss_p, actions_p, lm_p, tr_proxy, base_p_proxy
                    )
                    raw_val = out_l._data if isinstance(out_l, _StrictTracerProxy) else np.asarray(out_l)
                    val = float(raw_val)
                    if not np.isfinite(val):
                        raise ValueError(f"loss_modifier_fn produced non-finite value {val}")
                    report["checks"].append(f"smoke_step_{step_i}_strict_tracer_loss_{val:.6f}")

        elif kind == "merge":
            g0_flat = {
                "PaliGemma/img/conv/kernel": np.ones((4, 4), dtype=np.float32),
                "PaliGemma/llm/layers/lora_a": rng.standard_normal((4, 2), dtype=np.float32),
                "PaliGemma/llm/layers/lora_b": np.zeros((2, 4), dtype=np.float32),
                "PaliGemma/llm/layers/mlp/gating_einsum_lora_a": rng.standard_normal((4, 2), dtype=np.float32),
                "PaliGemma/llm/layers/mlp/linear_lora_b": np.zeros((2, 4), dtype=np.float32),
                "action_out_proj/kernel": np.ones((4, 4), dtype=np.float32) * 2.0,
                "action_out_proj/bias": np.zeros((4,), dtype=np.float32),
            }
            sft_flat = {
                "PaliGemma/img/conv/kernel": np.ones((4, 4), dtype=np.float32) * 1.2,
                "PaliGemma/llm/layers/lora_a": g0_flat["PaliGemma/llm/layers/lora_a"] + 0.1,
                "PaliGemma/llm/layers/lora_b": np.ones((2, 4), dtype=np.float32) * 0.3,
                "PaliGemma/llm/layers/mlp/gating_einsum_lora_a": (
                    g0_flat["PaliGemma/llm/layers/mlp/gating_einsum_lora_a"] + 0.08
                ),
                "PaliGemma/llm/layers/mlp/linear_lora_b": np.ones((2, 4), dtype=np.float32) * 0.25,
                "action_out_proj/kernel": np.ones((4, 4), dtype=np.float32) * 2.6,
                "action_out_proj/bias": np.ones((4,), dtype=np.float32) * 0.05,
            }
            for step_i, alpha in enumerate((0.4, 0.8), start=1):
                merged = apply_merge_hook(
                    fn,
                    g0_flat,
                    sft_flat,
                    alpha,
                    {"source_tag": "dry_run", "alpha": alpha},
                )
                norm_delta = float(
                    np.mean([np.linalg.norm(merged[k] - g0_flat[k]) for k in g0_flat])
                )
                report["checks"].append(f"smoke_step_{step_i}_alpha_{alpha:.2f}_delta_{norm_delta:.4f}")

        report["ok"] = True
    except Exception as exc:
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report
