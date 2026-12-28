"""Isolated minimal subprocess worker for executing AST-validated anchor scripts.

Invoked directly as `python -I -S -u anchor_runner_worker.py` in an empty tempdir
with scrubbed environment and POSIX rlimits. Pre-binds read-only `re`, `json`,
and `math` without exposing `__import__`, `open`, `eval`, `exec`, `getattr`,
`type`, or `object`.
"""

from __future__ import annotations

import json
import math
import re
import resource
import sys
from typing import Any

_CPU_LIMIT_S = 5
_MEM_LIMIT_BYTES = 256 * 1024 * 1024
_NOFILE_LIMIT = 32


def _apply_rlimits() -> None:
    limits: list[tuple[int, tuple[int, int]]] = [
        (resource.RLIMIT_CPU, (_CPU_LIMIT_S, _CPU_LIMIT_S)),
        (resource.RLIMIT_AS, (_MEM_LIMIT_BYTES, _MEM_LIMIT_BYTES)),
        (resource.RLIMIT_FSIZE, (0, 0)),
        (resource.RLIMIT_NOFILE, (_NOFILE_LIMIT, _NOFILE_LIMIT)),
    ]
    for lim_const, desired in limits:
        try:
            soft, hard = resource.getrlimit(lim_const)
            new_hard = desired[1] if hard == resource.RLIM_INFINITY else min(desired[1], hard)
            new_soft = min(desired[0], new_hard)
            resource.setrlimit(lim_const, (new_soft, new_hard))
        except (OSError, ValueError):
            pass

    if hasattr(resource, "RLIMIT_NPROC"):
        for nproc_val in (0, 1):
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
                new_hard = nproc_val if hard == resource.RLIM_INFINITY else min(nproc_val, hard)
                resource.setrlimit(resource.RLIMIT_NPROC, (min(nproc_val, new_hard), new_hard))
                break
            except (OSError, ValueError):
                continue


def _block_network_modules() -> None:
    for mod in ("socket", "http", "urllib", "subprocess", "ssl", "ftplib", "smtplib", "asyncio"):
        sys.modules[mod] = None  # type: ignore[assignment]


_SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "any": any,
    "all": all,
    "isinstance": isinstance,
    "min": min,
    "max": max,
    "sorted": sorted,
    "set": set,
    "dict": dict,
    "list": list,
    "tuple": tuple,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "abs": abs,
    "round": round,
    "sum": sum,
    "zip": zip,
}


def main() -> int:
    raw = sys.stdin.read()
    payload = json.loads(raw)
    code = payload["code"]
    trace = payload["trace"]

    _block_network_modules()
    _apply_rlimits()

    namespace: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "re": re,
        "json": json,
        "math": math,
    }
    compiled = compile(code, "<anchor>", "exec")
    exec(compiled, namespace, namespace)  # noqa: S102
    fn = namespace.get("find_candidates")
    if not callable(fn):
        raise RuntimeError("anchor missing callable find_candidates")
    result = fn(trace)
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
