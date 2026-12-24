"""Closed AST allowlist validator and isolated subprocess runner for anchor scripts.

Enforces three security boundaries:
1. Closed AST node, name, builtin, and method allowlist (no Import/ImportFrom,
   no underscore-prefixed names/attrs, no indirect calls, no while/class/lambda).
2. Dedicated empty-cwd, scrubbed-env, process-group subprocess worker with
   minimal __builtins__, pre-bound re/json/math, blocked network, and rlimits.
3. Hard raw byte capture caps (1 MiB stdout / 64 KiB stderr -> immediate killpg
   with zero raw echo), full-buffer SecretRedactor redaction BEFORE truncation
   or error construction, and strict candidate output schema validation.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_eval_workbench.schemas.anchor_ast import (
    ALLOWED_BUILTINS,
    ALLOWED_METHODS,
    PREBOUND_MODULES,
    AnchorAstViolation,
    validate_anchor_code,
)
from agent_eval_workbench.security import SecretRedactor

_WORKER_PATH = Path(__file__).resolve().parent / "anchor_runner_worker.py"

RAW_STDOUT_CAP_BYTES = 1_048_576  # 1 MiB
RAW_STDERR_CAP_BYTES = 65_536  # 64 KiB
MAX_STDOUT_BYTES = 262_144  # 256 KiB
MAX_STDERR_BYTES = 16_384  # 16 KiB
MAX_CANDIDATES_PER_TRACE = 200
MAX_EVIDENCE_STEPS = 20
MAX_MARKER_LEN = 128


class AnchorSandboxError(RuntimeError):
    """Structured sandbox failure with redacted message and severed exception chain."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class AnchorCandidate:
    """Validated candidate position returned by an anchor script."""

    step_index: int
    evidence_steps: tuple[int, ...]
    marker: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "evidence_steps": list(self.evidence_steps),
            "marker": self.marker,
        }


class AnchorAstValidator:
    """Closed AST allowlist validator rejecting imports, dunders, and indirect calls."""

    def validate(self, code: str) -> None:
        violation_code = violation_message = None
        try:
            validate_anchor_code(code)
        except AnchorAstViolation as exc:
            violation_code, violation_message = exc.code, exc.message
        if violation_code is not None:
            raise AnchorSandboxError(violation_code, violation_message or "")


def _read_stream_capped(
    stream: Any,
    raw_cap: int,
    chunks: list[bytes],
    exceeded: list[bool],
    on_exceed: Any = None,
) -> None:
    total = 0
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            total += len(chunk)
            if total > raw_cap:
                exceeded[0] = True
                if callable(on_exceed):
                    try:
                        on_exceed()
                    except Exception:  # noqa: BLE001 - best effort immediate kill
                        pass
                break
            chunks.append(chunk)
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


class AnchorSubprocessRunner:
    """Runs AST-validated anchor code in an isolated, no-network subprocess."""

    def __init__(
        self,
        *,
        timeout_s: float = 5.0,
        redactor: SecretRedactor | None = None,
        raw_stdout_cap: int = RAW_STDOUT_CAP_BYTES,
        raw_stderr_cap: int = RAW_STDERR_CAP_BYTES,
    ) -> None:
        self._validator = AnchorAstValidator()
        self._timeout_s = timeout_s
        self._redactor = redactor or SecretRedactor()
        self._raw_stdout_cap = raw_stdout_cap
        self._raw_stderr_cap = raw_stderr_cap

    def run(self, code: str, trace: Mapping[str, Any]) -> list[AnchorCandidate]:
        """Validate and execute `code` on a deeply redacted copy of `trace`."""

        # Imported lazily: analysis/__init__ imports cli_run_exec which imports
        # sandbox, and adapters/base imports schemas which imports sandbox via
        # decision_point, so module-level imports would be circular.
        from agent_eval_workbench.adapters.subprocess_adapter import scrub_subprocess_env
        from agent_eval_workbench.analysis.io_safety import redact_deep

        self._validator.validate(code)
        safe_trace = redact_deep(dict(trace), self._redactor)
        steps = safe_trace.get("steps")
        num_steps = len(steps) if isinstance(steps, list) else 0
        payload_bytes = json.dumps(
            {"code": code, "trace": safe_trace},
            ensure_ascii=False,
        ).encode("utf-8")

        with tempfile.TemporaryDirectory(prefix="agenteval_anchor_") as tmpdir:
            env = scrub_subprocess_env(allowlist=())
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-u", str(_WORKER_PATH)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                env=env,
                start_new_session=True,
            )
            stdout_chunks: list[bytes] = []
            stderr_chunks: list[bytes] = []
            stdout_exceeded = [False]
            stderr_exceeded = [False]
            limit_lock = threading.Lock()
            limit_killed = [False]

            def on_exceed() -> None:
                with limit_lock:
                    if limit_killed[0]:
                        return
                    limit_killed[0] = True
                _kill_process_group(proc)

            t_out = threading.Thread(
                target=_read_stream_capped,
                args=(proc.stdout, self._raw_stdout_cap, stdout_chunks, stdout_exceeded, on_exceed),
                daemon=True,
            )
            t_err = threading.Thread(
                target=_read_stream_capped,
                args=(proc.stderr, self._raw_stderr_cap, stderr_chunks, stderr_exceeded, on_exceed),
                daemon=True,
            )
            t_out.start()
            t_err.start()

            try:
                assert proc.stdin is not None
                try:
                    proc.stdin.write(payload_bytes)
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                returncode = proc.wait(timeout=self._timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
                raise AnchorSandboxError("timeout", "anchor execution timed out") from None
            except BaseException:
                _kill_process_group(proc)
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
                raise

            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)

            if stdout_exceeded[0] or stderr_exceeded[0]:
                if not limit_killed[0]:
                    _kill_process_group(proc)
                raise AnchorSandboxError(
                    "output_limit_exceeded",
                    "subprocess output exceeded raw byte limit",
                ) from None

            # Full-buffer redact BEFORE truncation or error construction (R3-01).
            redacted_out = self._redactor.redact_text(
                b"".join(stdout_chunks).decode("utf-8", errors="replace")
            )
            redacted_err = self._redactor.redact_text(
                b"".join(stderr_chunks).decode("utf-8", errors="replace")
            )

            if returncode != 0:
                summary = self._redactor.redact_text(
                    f"anchor exited with status {returncode}: {redacted_err[:200]}"
                )
                raise AnchorSandboxError("runtime_error", summary) from None

            if len(redacted_out.encode("utf-8")) > MAX_STDOUT_BYTES:
                raise AnchorSandboxError(
                    "output_limit_exceeded",
                    "redacted stdout exceeded 256 KiB limit",
                ) from None
            if len(redacted_err.encode("utf-8")) > MAX_STDERR_BYTES:
                raise AnchorSandboxError(
                    "output_limit_exceeded",
                    "redacted stderr exceeded 16 KiB limit",
                ) from None

            return self._parse_candidates(redacted_out, num_steps)

    def _parse_candidates(self, stdout_text: str, num_steps: int) -> list[AnchorCandidate]:
        try:
            parsed = json.loads(stdout_text)
        except json.JSONDecodeError:
            raise AnchorSandboxError("invalid_output", "anchor stdout is not valid JSON") from None

        if not isinstance(parsed, list):
            raise AnchorSandboxError("invalid_output", "anchor output must be a JSON list")
        if len(parsed) > MAX_CANDIDATES_PER_TRACE:
            raise AnchorSandboxError(
                "output_limit_exceeded",
                f"anchor returned more than {MAX_CANDIDATES_PER_TRACE} candidates",
            )

        by_step: dict[int, AnchorCandidate] = {}
        allowed_keys = {"step_index", "evidence_steps", "marker"}
        for item in parsed:
            if not isinstance(item, dict) or set(item.keys()) != allowed_keys:
                raise AnchorSandboxError(
                    "invalid_output",
                    "candidate must have exact keys {step_index, evidence_steps, marker}",
                )
            step_idx = item["step_index"]
            if (
                not isinstance(step_idx, int)
                or isinstance(step_idx, bool)
                or not (0 <= step_idx < num_steps)
            ):
                raise AnchorSandboxError("invalid_output", "candidate step_index out of range")

            ev_raw = item["evidence_steps"]
            if not isinstance(ev_raw, list) or len(ev_raw) > MAX_EVIDENCE_STEPS:
                raise AnchorSandboxError("invalid_output", "invalid evidence_steps list")
            seen_ev: set[int] = set()
            ev_clean: list[int] = []
            for ev in ev_raw:
                if (
                    not isinstance(ev, int)
                    or isinstance(ev, bool)
                    or not (0 <= ev < num_steps)
                    or ev in seen_ev
                ):
                    raise AnchorSandboxError("invalid_output", "invalid or duplicate evidence step")
                seen_ev.add(ev)
                ev_clean.append(ev)

            marker = item["marker"]
            if (
                not isinstance(marker, str)
                or not (1 <= len(marker) <= MAX_MARKER_LEN)
                or not marker.isprintable()
            ):
                raise AnchorSandboxError("invalid_output", "invalid candidate marker")
            marker_redacted = self._redactor.redact_text(marker)
            if step_idx not in by_step:
                by_step[step_idx] = AnchorCandidate(
                    step_index=step_idx,
                    evidence_steps=tuple(ev_clean),
                    marker=marker_redacted,
                )

        return [by_step[k] for k in sorted(by_step)]


__all__ = [
    "ALLOWED_BUILTINS",
    "ALLOWED_METHODS",
    "MAX_CANDIDATES_PER_TRACE",
    "MAX_EVIDENCE_STEPS",
    "MAX_MARKER_LEN",
    "MAX_STDERR_BYTES",
    "MAX_STDOUT_BYTES",
    "PREBOUND_MODULES",
    "RAW_STDERR_CAP_BYTES",
    "RAW_STDOUT_CAP_BYTES",
    "AnchorAstValidator",
    "AnchorCandidate",
    "AnchorSandboxError",
    "AnchorSubprocessRunner",
]
