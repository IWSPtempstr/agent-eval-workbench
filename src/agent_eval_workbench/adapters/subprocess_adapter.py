"""Subprocess-backed adapters: NDJSON stdio child process and HTTP agent service."""

from __future__ import annotations

import json
import os
import select
import shlex
import subprocess
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from agent_eval_workbench.adapters.base import (
    AdapterError,
    AdapterHTTPError,
    AdapterProtocolError,
    AdapterTimeoutError,
    AgentAdapter,
    StepRequest,
    StepResponse,
    await_sync,
    coerce_step_request,
    sanitize_embedded_json_fields,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_REASONING_CONTROL_FIELDS = frozenset(
    {
        "reasoning",
        "reasoning_budget",
        "reasoning_effort",
        "reasoning_summary",
        "include_reasoning",
        "thinking",
    }
)


def _strip_reasoning_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_reasoning_fields(item)
            for key, item in value.items()
            if str(key) not in _REASONING_CONTROL_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return type(value)(_strip_reasoning_fields(item) for item in value)
    return value


DEFAULT_SUBPROCESS_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "TMPDIR",
    "SYSTEMROOT",
)
_SENSITIVE_ENV_MARKERS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
)
_SENSITIVE_ENV_SUFFIXES = (
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
)
_SENSITIVE_ENV_EXACT = frozenset(
    {
        "AUTHORIZATION",
        "KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "COHERE_API_KEY",
    }
)


def is_sensitive_env_var(name: str) -> bool:
    """Return True for environment variable names that could carry secrets."""
    upper = str(name).strip().upper()
    if not upper:
        return False
    if upper.startswith("AWS_"):
        return True
    if upper in _SENSITIVE_ENV_EXACT:
        return True
    if upper.endswith(_SENSITIVE_ENV_SUFFIXES):
        return True
    return any(marker in upper for marker in _SENSITIVE_ENV_MARKERS)


def scrub_subprocess_env(
    env: Mapping[str, str] | None = None,
    *,
    allowlist: Iterable[str] | None = None,
    extra: Mapping[str, str] | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, str]:
    """Build a child-process env from an explicit safe allowlist plus non-sensitive extras."""
    source = os.environ if env is None else env
    allowed = {
        str(name).upper()
        for name in (DEFAULT_SUBPROCESS_ENV_ALLOWLIST if allowlist is None else allowlist)
    }
    active_redactor = redactor or SecretRedactor()
    scrubbed: dict[str, str] = {}
    for key, value in source.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key.upper() not in allowed or is_sensitive_env_var(key):
            continue
        if active_redactor.contains_secret(value):
            continue
        scrubbed[key] = value
    if extra is not None:
        for key, value in extra.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            if is_sensitive_env_var(key):
                continue
            if active_redactor.contains_secret(value):
                continue
            scrubbed[key] = value
    return scrubbed


class SubprocessEnvPolicy:
    """Explicit allowlist policy guaranteeing secrets never enter child environments."""

    def __init__(
        self,
        allowlist: Iterable[str] | None = None,
        *,
        extra_env: Mapping[str, str] | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        names = DEFAULT_SUBPROCESS_ENV_ALLOWLIST if allowlist is None else tuple(allowlist)
        self.allowlist: tuple[str, ...] = tuple(
            str(name) for name in names if not is_sensitive_env_var(str(name))
        )
        self.extra_env: dict[str, str] = {
            str(key): str(value)
            for key, value in (extra_env or {}).items()
            if not is_sensitive_env_var(str(key))
        }
        self.redactor = redactor

    def scrub(
        self,
        base_env: Mapping[str, str] | None = None,
        *,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        merged_extra = dict(self.extra_env)
        if extra is not None:
            merged_extra.update(extra)
        return scrub_subprocess_env(
            base_env,
            allowlist=self.allowlist,
            extra=merged_extra,
            redactor=self.redactor,
        )

    def build_env(
        self,
        base_env: Mapping[str, str] | None = None,
        *,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        return self.scrub(base_env, extra=extra)

    def __call__(
        self,
        base_env: Mapping[str, str] | None = None,
        *,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        return self.scrub(base_env, extra=extra)


class SubprocessStdioAdapter(AgentAdapter):
    """NDJSON stdin/stdout subprocess adapter with strict timeout and env scrubbing."""

    adapter_type = "subprocess_stdio"

    def __init__(
        self,
        command: Sequence[str] | str,
        *,
        agent_id: str = "subprocess_stdio",
        model_name: str = "subprocess-stdio",
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
        timeout_s: float = 30.0,
        timeout: float | None = None,
        timeout_seconds: float | None = None,
        env: Mapping[str, str] | None = None,
        env_policy: SubprocessEnvPolicy | None = None,
        cwd: str | Path | None = None,
        max_line_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        if timeout is not None:
            timeout_s = timeout
        if timeout_seconds is not None:
            timeout_s = timeout_seconds
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if isinstance(command, str):
            parsed_command = shlex.split(command)
        else:
            parsed_command = list(command)
        if not parsed_command or not all(isinstance(item, str) and item for item in parsed_command):
            raise ValueError("command must be a non-empty sequence of strings")
        active_redactor = redactor or SecretRedactor()
        super().__init__(
            agent_id=agent_id,
            model_name=model_name,
            adapter_version=adapter_version,
            temperature=temperature,
            system_prompt=system_prompt,
            redactor=active_redactor,
        )
        self.command = tuple(parsed_command)
        self.timeout_s = float(timeout_s)
        self.env_overrides = dict(env or {})
        self.env_policy = env_policy or SubprocessEnvPolicy(redactor=active_redactor)
        self.cwd = str(cwd) if cwd is not None else None
        self.max_line_bytes = max_line_bytes
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_buffer = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_limit = 64 * 1024

    def _start_stderr_drain(self, process: subprocess.Popen[bytes]) -> None:
        stream = process.stderr
        if stream is None:
            return
        fd = stream.fileno()

        def _drain() -> None:
            try:
                while True:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        break
                    with self._stderr_lock:
                        room = self._stderr_limit - len(self._stderr_buffer)
                        if room > 0:
                            self._stderr_buffer.extend(chunk[:room])
            except (OSError, ValueError):
                pass

        threading.Thread(target=_drain, name="agenteval-stderr-drain", daemon=True).start()

    def _terminate_process(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
        except OSError:
            pass
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                    process.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def _ensure_process(self) -> subprocess.Popen[bytes]:
        if self._process is not None and self._process.poll() is None:
            return self._process
        self._terminate_process()
        child_env = self.env_policy.scrub(
            os.environ,
            extra=self.env_overrides,
        )
        try:
            self._process = subprocess.Popen(
                list(self.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.cwd,
                env=child_env,
                bufsize=0,
            )
        except OSError as exc:
            message = self.redactor.redact_text(f"failed to start subprocess: {exc}")
            raise AdapterError(message) from None
        with self._stderr_lock:
            self._stderr_buffer.clear()
        self._start_stderr_drain(self._process)
        return self._process

    def start(self) -> SubprocessStdioAdapter:
        self._ensure_process()
        return self

    def _read_line(self, process: subprocess.Popen[bytes], deadline: float) -> bytes:
        assert process.stdout is not None
        fd = process.stdout.fileno()
        buffer = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AdapterTimeoutError(
                    f"subprocess stdio timed out after {self.timeout_s}s waiting for step_response"
                )
            try:
                ready, _, _ = select.select([fd], [], [], remaining)
            except InterruptedError:
                continue
            if not ready:
                raise AdapterTimeoutError(
                    f"subprocess stdio timed out after {self.timeout_s}s waiting for step_response"
                )
            try:
                chunk = os.read(fd, 1)
            except OSError as exc:
                raise AdapterProtocolError(
                    self.redactor.redact_text(f"subprocess read error: {exc}")
                ) from None
            if not chunk:
                if buffer.strip():
                    return bytes(buffer)
                raise AdapterProtocolError(
                    "subprocess closed stdout before sending a step_response"
                )
            if chunk == b"\n":
                if buffer.strip():
                    return bytes(buffer)
                buffer.clear()
                continue
            buffer.extend(chunk)
            if len(buffer) > self.max_line_bytes:
                raise AdapterProtocolError("subprocess response line exceeds maximum size")

    def _exchange(self, request: StepRequest) -> StepResponse:
        process = self._ensure_process()
        assert process.stdin is not None
        payload = sanitize_embedded_json_fields(
            self.redactor.redact_obj(_strip_reasoning_fields(request.model_dump(mode="json"))),
            self.redactor,
        )
        try:
            encoded = (
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise AdapterProtocolError(
                self.redactor.redact_text(f"failed to serialize step_request: {exc}")
            ) from None
        deadline = time.monotonic() + self.timeout_s
        write_done = threading.Event()
        write_errors: list[BaseException] = []

        def _writer() -> None:
            try:
                process.stdin.write(encoded)
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                write_errors.append(exc)
            finally:
                write_done.set()

        threading.Thread(target=_writer, name="agenteval-stdin-writer", daemon=True).start()
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not write_done.wait(timeout=remaining):
            raise AdapterTimeoutError(
                f"subprocess stdio timed out after {self.timeout_s}s writing step_request"
            )
        if write_errors:
            raise AdapterProtocolError(
                self.redactor.redact_text(f"subprocess stdin write failed: {write_errors[0]}")
            ) from None
        raw_line = self._read_line(process, deadline)
        try:
            text = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AdapterProtocolError(
                self.redactor.redact_text(f"subprocess response is not valid UTF-8: {exc}")
            ) from None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            snippet = self.redactor.redact_text(text)[:200]
            raise AdapterProtocolError(
                f"subprocess returned malformed JSON ({exc.msg}): {snippet}"
            ) from None
        if not isinstance(parsed, Mapping):
            raise AdapterProtocolError("subprocess response must be a JSON object")
        sanitized = self.redactor.redact_obj(dict(parsed))
        if sanitized.get("type") != "step_response":
            raise AdapterProtocolError(
                f"subprocess response has invalid type: {sanitized.get('type')!r}"
            )
        try:
            return StepResponse.model_validate(sanitized)
        except Exception as exc:
            safe = self.redactor.redact_text(str(exc))
            raise AdapterProtocolError(f"invalid subprocess step_response: {safe}") from None

    def step(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        try:
            return self._exchange(request)
        except Exception:
            self._terminate_process()
            raise

    def reset(self) -> None:
        self._terminate_process()

    def close(self) -> None:
        self._terminate_process()

    def __del__(self) -> None:
        try:
            self._terminate_process()
        except Exception:
            pass


class SubprocessHttpAdapter(AgentAdapter):
    """HTTP adapter calling a subprocess agent service's /v1/agent/step endpoint."""

    adapter_type = "subprocess_http"

    def __init__(
        self,
        base_url: str = "",
        *,
        client: httpx.Client | httpx.AsyncClient | None = None,
        http_client: httpx.Client | httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 30.0,
        timeout: float | None = None,
        timeout_seconds: float | None = None,
        headers: Mapping[str, str] | None = None,
        agent_id: str = "subprocess_http",
        model_name: str = "subprocess-http",
        adapter_version: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if timeout is not None:
            timeout_s = timeout
        if timeout_seconds is not None:
            timeout_s = timeout_seconds
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if client is not None and http_client is not None:
            raise ValueError("pass either client or http_client, not both")
        if not base_url and client is None and http_client is None:
            raise ValueError("base_url is required")
        active_redactor = redactor or SecretRedactor()
        super().__init__(
            agent_id=agent_id,
            model_name=model_name,
            adapter_version=adapter_version,
            temperature=temperature,
            system_prompt=system_prompt,
            redactor=active_redactor,
        )
        self.base_url = str(base_url).rstrip("/")
        self.timeout_s = float(timeout_s)
        self.headers = {str(k): str(v) for k, v in (headers or {}).items()}
        provided = client if client is not None else http_client
        self._owns_client = provided is None
        if provided is not None:
            self._client = provided
        elif transport is not None:
            self._client = httpx.Client(
                transport=transport,
                timeout=self.timeout_s,
                follow_redirects=False,
            )
        else:
            self._client = httpx.Client(timeout=self.timeout_s, follow_redirects=False)
        self._async_client = isinstance(self._client, httpx.AsyncClient)

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request_headers(self) -> dict[str, str] | None:
        return dict(self.headers) if self.headers else None

    @staticmethod
    def _safe_body(response: httpx.Response, redactor: SecretRedactor) -> str:
        try:
            body = response.text
        except Exception:
            body = ""
        try:
            parsed = json.loads(body)
        except (TypeError, ValueError):
            return redactor.redact_text(body)[:500]
        redacted = redactor.redact_obj(parsed)
        try:
            return canonical_json(redacted)[:500]
        except (TypeError, ValueError):
            return redactor.redact_text(body)[:500]

    def _parse_step_response(self, response: httpx.Response) -> StepResponse:
        if not 200 <= response.status_code < 300:
            body = self._safe_body(response, self.redactor)
            raise AdapterHTTPError(
                f"POST /v1/agent/step failed with HTTP {response.status_code}: {body}"
            ) from None
        parsed: Any = None
        parse_failure: Exception | None = None
        try:
            parsed = response.json()
        except ValueError as exc:
            safe = self.redactor.redact_text(str(exc))
            parse_failure = AdapterProtocolError(f"invalid JSON step_response: {safe}")
        if parse_failure is not None:
            raise parse_failure from None
        if not isinstance(parsed, Mapping):
            raise AdapterProtocolError("step_response body must be a JSON object") from None
        sanitized = self.redactor.redact_obj(dict(parsed))
        validation_failure: Exception | None = None
        result: StepResponse | None = None
        try:
            result = StepResponse.model_validate(sanitized)
        except Exception as exc:
            safe = self.redactor.redact_text(str(exc))
            validation_failure = AdapterProtocolError(f"invalid step_response payload: {safe}")
        if validation_failure is not None:
            raise validation_failure from None
        assert result is not None
        return result

    @staticmethod
    def _failure_from_request_error(
        exc: Exception, timeout_s: float, redactor: SecretRedactor, label: str
    ) -> Exception:
        safe = redactor.redact_text(str(exc))
        if isinstance(exc, httpx.TimeoutException):
            return AdapterTimeoutError(
                f"subprocess HTTP {label} timed out after {timeout_s}s: {safe}"
            )
        return AdapterHTTPError(
            f"subprocess HTTP {label} request failed: {type(exc).__name__}: {safe}"
        )

    def _post_step(self, payload: dict[str, Any]) -> StepResponse:
        response: httpx.Response | None = None
        failure: Exception | None = None
        try:
            response = self._client.post(
                self._url("/v1/agent/step"),
                json=payload,
                headers=self._request_headers(),
                timeout=self.timeout_s,
            )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            failure = self._failure_from_request_error(exc, self.timeout_s, self.redactor, "step")
        if failure is not None:
            raise failure
        assert response is not None
        return self._parse_step_response(response)

    async def _post_step_async(self, payload: dict[str, Any]) -> StepResponse:
        assert isinstance(self._client, httpx.AsyncClient)
        response: httpx.Response | None = None
        failure: Exception | None = None
        try:
            response = await self._client.post(
                self._url("/v1/agent/step"),
                json=payload,
                headers=self._request_headers(),
                timeout=self.timeout_s,
            )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            failure = self._failure_from_request_error(exc, self.timeout_s, self.redactor, "step")
        if failure is not None:
            raise failure
        assert response is not None
        return self._parse_step_response(response)

    def _step_payload(self, request: StepRequest) -> dict[str, Any]:
        payload = sanitize_embedded_json_fields(
            self.redactor.redact_obj(_strip_reasoning_fields(request.model_dump(mode="json"))),
            self.redactor,
        )
        return payload

    def step(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        payload = self._step_payload(request)
        if self._async_client:
            return await_sync(self._post_step_async(payload))
        return self._post_step(payload)

    async def astep(self, request: StepRequest) -> StepResponse:
        request = coerce_step_request(request)
        payload = self._step_payload(request)
        if self._async_client:
            return await self._post_step_async(payload)
        return self._post_step(payload)

    def _validate_health_response(self, response: httpx.Response) -> bool:
        if not 200 <= response.status_code < 300:
            body = self._safe_body(response, self.redactor)
            raise AdapterHTTPError(
                f"GET /healthz failed with HTTP {response.status_code}: {body}"
            ) from None
        return True

    def healthz(self) -> bool:
        if self._async_client:
            return await_sync(self.ahealthz())
        response: httpx.Response | None = None
        failure: Exception | None = None
        try:
            response = self._client.get(
                self._url("/healthz"),
                headers=self._request_headers(),
                timeout=self.timeout_s,
            )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            failure = self._failure_from_request_error(
                exc, self.timeout_s, self.redactor, "healthz"
            )
        if failure is not None:
            raise failure
        assert response is not None
        return self._validate_health_response(response)

    async def ahealthz(self) -> bool:
        if not isinstance(self._client, httpx.AsyncClient):
            return self.healthz()
        response: httpx.Response | None = None
        failure: Exception | None = None
        try:
            response = await self._client.get(
                self._url("/healthz"),
                headers=self._request_headers(),
                timeout=self.timeout_s,
            )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            failure = self._failure_from_request_error(
                exc, self.timeout_s, self.redactor, "healthz"
            )
        if failure is not None:
            raise failure
        assert response is not None
        return self._validate_health_response(response)

    def check_health(self) -> bool:
        return self.healthz()

    def health_check(self) -> bool:
        return self.healthz()

    def close(self) -> None:
        if not self._owns_client:
            return
        if isinstance(self._client, httpx.AsyncClient):
            if not self._client.is_closed:
                await_sync(self._client.aclose())
        elif not self._client.is_closed:
            self._client.close()

    async def aclose(self) -> None:
        if self._owns_client and isinstance(self._client, httpx.AsyncClient):
            if not self._client.is_closed:
                await self._client.aclose()
            return
        self.close()


__all__ = [
    "DEFAULT_SUBPROCESS_ENV_ALLOWLIST",
    "SubprocessEnvPolicy",
    "SubprocessHttpAdapter",
    "SubprocessStdioAdapter",
    "is_sensitive_env_var",
    "scrub_subprocess_env",
]
