"""Zero-code-change multi-protocol recording proxy (`agenteval proxy`).

Supports OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and
OpenAI `/v1/responses` (streaming SSE and non-streaming JSON), preserving
frozen TrajectoryIR v1.2.0 invariants and strict `None` propagation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import tempfile
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from agent_eval_workbench.adapters.base import sanitize_embedded_json_fields
from agent_eval_workbench.bundle.exporter import export_report_html
from agent_eval_workbench.metrics.pricing import PricingTable
from agent_eval_workbench.schemas.trajectory import (
    AgentMeta,
    EvalBundle,
    RuntimeCostSnapshot,
    StepErrorInfo,
    StepRecord,
    TokenBreakdown,
    TraceCapabilities,
    TrajectoryIR,
    UsageLedgers,
)
from agent_eval_workbench.security import SecretRedactor
from agent_eval_workbench.server.app import DEFAULT_HOST, validate_loopback_host
from agent_eval_workbench.server.proxy_protocols import (
    AnthropicSSECollector,
    ResponsesSSECollector,
    _compute_cost,
    _derive_trace_id,
    _looks_like_tool_error,
    _parse_json_args,
    _strip_bearer,
    _sum_optional_ints,
    detect_protocol,
    normalize_anthropic_messages,
    normalize_responses_input,
    parse_anthropic_response,
    parse_responses_payload,
    resolve_upstream_url,
)
from agent_eval_workbench.server.proxy_sse import SSECollector, extract_usage

_DEFAULT_PRICING = Path(__file__).resolve().parents[3] / "configs" / "pricing.v2.yaml"


@dataclass
class ProxyConfig:
    upstream_url: str
    host: str = DEFAULT_HOST
    port: int = 8787
    out_path: Path = Path("runs/proxy.eval.json")
    html_out: Path | None = None
    inject_key_env: str | None = None
    placeholder_token: str | None = None
    omit_reasoning_effort: bool = True
    pricing_path: Path | None = None
    max_budget_usd: float | None = None
    request_timeout_s: float = 120.0
    auto_flush: bool = True

    def __post_init__(self) -> None:
        self.host = validate_loopback_host(self.host)
        clean = self.upstream_url.strip().rstrip("/")
        if not clean.startswith(("http://", "https://")):
            raise ValueError(
                f"upstream URL must start with http:// or https://, got {self.upstream_url!r}"
            )
        self.upstream_url = clean
        if self.port < 0 or self.port > 65535:
            raise ValueError(f"invalid port: {self.port}")
        if self.max_budget_usd is not None and self.max_budget_usd <= 0:
            raise ValueError("max_budget_usd must be positive")
        if self.inject_key_env and not self.placeholder_token:
            self.placeholder_token = f"agv-proxy-{secrets.token_urlsafe(12)}"


@dataclass
class _TraceBucket:
    trace_id: str
    model: str
    system_prompt_sha256: str | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    tool_index: dict[str, int] = field(default_factory=dict)
    step_timings: dict[str, dict[str, float | None]] = field(default_factory=dict)
    total_cost_usd: float = 0.0
    all_steps_priced: bool = True
    status: str = "completed"


class RecordingProxyState:
    """Async-safe recorder stitching multi-protocol turns into TrajectoryIR v1.2.0."""

    def __init__(
        self,
        config: ProxyConfig,
        *,
        redactor: SecretRedactor | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._lock = asyncio.Lock()
        self._traces: dict[str, _TraceBucket] = {}
        self._reserved_trace_ids: set[str] = set()
        self._response_to_trace: dict[str, str] = {}
        self._item_call_map: dict[tuple[str, str], str] = {}
        self.total_spend_usd = 0.0
        self.has_unknown_cost = False
        self._transport = transport
        self._real_key: str | None = None
        self._seen_secrets: set[str] = set()
        if config.inject_key_env:
            val = os.environ.get(config.inject_key_env, "")
            if not val:
                raise ValueError(
                    f"inject_key_env {config.inject_key_env!r} is not set in host environment"
                )
            self._real_key = val
            self._seen_secrets.add(val)
        self._base_redactor = redactor or SecretRedactor()
        pricing_path = config.pricing_path or (
            _DEFAULT_PRICING if _DEFAULT_PRICING.exists() else None
        )
        self._pricing = (
            PricingTable.from_yaml(pricing_path) if pricing_path and pricing_path.exists() else None
        )

    def _active_redactor(self) -> SecretRedactor:
        extras = [s for s in self._seen_secrets if len(s) >= 8]
        return SecretRedactor(extra_literals=extras) if extras else self._base_redactor

    def _remember_secret(self, token: str | None) -> None:
        if token and len(token) >= 8:
            self._seen_secrets.add(token)

    def _sanitize(self, obj: Any) -> Any:
        redactor = self._active_redactor()
        return redactor.redact_obj(sanitize_embedded_json_fields(obj, redactor))

    def _find_trace_by_tool_outputs(self, messages: list[Mapping[str, Any]]) -> str | None:
        for msg in messages:
            if isinstance(msg, Mapping) and msg.get("role") == "tool" and msg.get("tool_call_id"):
                cid = str(msg["tool_call_id"])
                for tid, bucket in self._traces.items():
                    if cid in bucket.tool_index:
                        return tid
        return None

    def _stitch_tool_outputs(self, bucket: _TraceBucket, messages: list[Mapping[str, Any]]) -> None:
        for msg in messages:
            if not isinstance(msg, Mapping) or msg.get("role") != "tool":
                continue
            call_id = msg.get("tool_call_id")
            if not call_id:
                continue
            step_idx = bucket.tool_index.get(str(call_id))
            if step_idx is None or step_idx >= len(bucket.steps):
                continue
            step = bucket.steps[step_idx]
            if str(call_id) in {o["call_id"] for o in step["tool_outputs"]}:
                continue
            content = msg.get("content")
            if msg.get("is_error") is True:
                status = "tool_error"
            elif _looks_like_tool_error(content):
                status = "tool_error"
            else:
                status = "ok"
            step["tool_outputs"].append(
                {
                    "call_id": str(call_id),
                    "tool_name": str(msg.get("name") or "tool"),
                    "status": status,
                    "output": self._sanitize(content),
                }
            )

    def _record_step(
        self,
        *,
        trace_id: str,
        model: str,
        messages: list[Mapping[str, Any]],
        content: str | None,
        reasoning_summary: str | None,
        tool_calls: list[Mapping[str, Any]],
        usage: dict[str, Any] | None,
        duration_ms: float,
        cache_write_tokens: int | None = None,
        response_id: str | None = None,
        ttft_ms: float | None = None,
        tpot_ms: float | None = None,
        error_message: str | None = None,
    ) -> float | None:
        sys_text = "\n".join(
            str(m.get("content") or "")
            for m in messages
            if isinstance(m, Mapping) and m.get("role") == "system"
        )
        sys_sha = hashlib.sha256(sys_text.encode("utf-8")).hexdigest() if sys_text else None
        bucket = self._traces.get(trace_id)
        if bucket is None:
            bucket = _TraceBucket(trace_id=trace_id, model=model, system_prompt_sha256=sys_sha)
            self._traces[trace_id] = bucket
        self._stitch_tool_outputs(bucket, messages)
        if response_id:
            self._response_to_trace[response_id] = trace_id

        step_index = len(bucket.steps)
        span_id = hashlib.sha256(f"{trace_id}:{step_index}".encode()).hexdigest()[:16]
        norm_calls = []
        for idx, tc in enumerate(tool_calls):
            fn = tc.get("function") or {}
            cid = str(tc.get("id") or f"call_{step_index}_{idx}")
            item_id = tc.get("item_id")
            if isinstance(item_id, str) and item_id:
                self._item_call_map[(item_id, cid)] = cid
            name = str(fn.get("name") or tc.get("name") or "unknown_tool")
            args = self._sanitize(_parse_json_args(fn.get("arguments")))
            norm_calls.append({"call_id": cid, "tool_name": name, "arguments": args})
            bucket.tool_index[cid] = step_index

        if ttft_ms is not None or tpot_ms is not None:
            bucket.step_timings[span_id] = {"ttft_ms": ttft_ms, "tpot_ms": tpot_ms}

        bucket.steps.append(
            {
                "step_index": step_index,
                "span_id": span_id,
                "actor_type": "agent",
                "actor_id": "proxied_agent",
                "role": "assistant",
                "content": self._sanitize(content) if content is not None else None,
                "reasoning_summary": (
                    self._sanitize(reasoning_summary) if reasoning_summary is not None else None
                ),
                "tool_calls": norm_calls,
                "tool_outputs": [],
                "duration_ms": round(duration_ms, 2),
                "tokens": usage,
                "error": (
                    {
                        "category": "infra_error",
                        "code": "upstream_error",
                        "message": self._sanitize(error_message),
                        "retryable": True,
                    }
                    if error_message
                    else None
                ),
            }
        )
        if error_message:
            bucket.status = "infra_error"
        cost = _compute_cost(model, usage, self._pricing, cache_write_tokens=cache_write_tokens)
        if cost is None:
            bucket.all_steps_priced = False
            self.has_unknown_cost = True
        else:
            bucket.total_cost_usd += cost
            self.total_spend_usd += cost
        return cost

    def build_bundle(self) -> EvalBundle:
        redactor = self._active_redactor()
        trajectories: list[TrajectoryIR] = []
        timings: dict[str, dict[str, dict[str, float | None]]] = {}
        for bucket in self._traces.values():
            steps = [
                StepRecord.model_validate(
                    {
                        **s,
                        "tokens": TokenBreakdown.model_validate(s["tokens"])
                        if s.get("tokens")
                        else None,
                        "error": StepErrorInfo.model_validate(s["error"])
                        if s.get("error")
                        else None,
                    }
                )
                for s in bucket.steps
            ]
            assistant_steps = [s for s in steps if s.role == "assistant"]
            has_tokens = bool(assistant_steps) and all(
                s.tokens is not None
                and s.tokens.input_tokens is not None
                and s.tokens.output_tokens is not None
                for s in assistant_steps
            )
            if has_tokens:
                toks = [s.tokens for s in assistant_steps if s.tokens is not None]
                usage_ledgers: UsageLedgers | None = UsageLedgers(
                    agent=TokenBreakdown(
                        input_tokens=sum(
                            t.input_tokens for t in toks if t.input_tokens is not None
                        ),
                        output_tokens=sum(
                            t.output_tokens for t in toks if t.output_tokens is not None
                        ),
                        cached_input_tokens=_sum_optional_ints(
                            [t.cached_input_tokens for t in toks]
                        ),
                        reasoning_tokens=_sum_optional_ints([t.reasoning_tokens for t in toks]),
                        cached_included_in_input=all(t.cached_included_in_input for t in toks),
                        reasoning_included_in_output=all(
                            t.reasoning_included_in_output for t in toks
                        ),
                    ),
                    simulator=TokenBreakdown(
                        input_tokens=None,
                        output_tokens=None,
                        cached_input_tokens=None,
                        reasoning_tokens=None,
                        cached_included_in_input=True,
                        reasoning_included_in_output=True,
                    ),
                )
            else:
                usage_ledgers = None
            has_cost = bool(assistant_steps) and bucket.all_steps_priced
            pricing_ver = self._pricing.pricing_version if self._pricing else "unpriced"
            cost_snap = (
                RuntimeCostSnapshot(
                    pricing_version=pricing_ver,
                    currency="USD",
                    agent_cost_usd=round(bucket.total_cost_usd, 8),
                    simulator_cost_usd=None,
                    infra_retry_cost_usd=None,
                )
                if has_cost
                else None
            )
            if bucket.step_timings:
                timings[bucket.trace_id] = dict(bucket.step_timings)
            traj = TrajectoryIR(
                schema_version="1.2.0",
                trace_id=bucket.trace_id,
                task_id=bucket.trace_id,
                benchmark="custom",
                domain="proxy",
                trial_index=0,
                seed=0,
                capabilities=TraceCapabilities(
                    has_environment_state=False,
                    has_step_checkpoints=False,
                    has_token_usage=has_tokens,
                    has_cost_ledger=cost_snap is not None,
                    supports_replay=False,
                    supports_actor_attribution=True,
                ),
                agent_meta=AgentMeta(
                    adapter_type="passive_messages",
                    agent_id="proxied_agent",
                    model_name=bucket.model,
                    system_prompt_sha256=bucket.system_prompt_sha256,
                ),
                steps=steps,
                status=bucket.status,
                usage_ledgers=usage_ledgers,
                runtime_cost_snapshot=cost_snap,
            )
            trajectories.append(
                TrajectoryIR.model_validate(self._sanitize(traj.model_dump(mode="json")))
            )
        bundle_spend: float | None
        if not trajectories:
            bundle_spend = 0.0
        elif all(t.runtime_cost_snapshot is not None for t in trajectories):
            bundle_spend = round(
                sum(
                    t.runtime_cost_snapshot.agent_cost_usd
                    for t in trajectories
                    if t.runtime_cost_snapshot is not None
                ),
                8,
            )
        else:
            bundle_spend = None
        bundle = EvalBundle(
            trajectories=trajectories,
            execution_metadata=self._sanitize(
                {
                    "source": "agenteval_proxy",
                    "auth_mode": "inject" if self._real_key else "passthrough",
                    "pricing_version": self._pricing.pricing_version if self._pricing else None,
                    "total_spend_usd": bundle_spend,
                    "step_timings": timings,
                    "redacted": True,
                }
            ),
        )
        return EvalBundle.model_validate(redactor.redact_obj(bundle.model_dump(mode="json")))

    def flush(self) -> dict[str, Any]:
        bundle = self.build_bundle()
        out = self.config.out_path
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(bundle.model_dump(mode="json"), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=".proxy_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, out)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        html_path: str | None = None
        if self.config.html_out is not None and bundle.trajectories:
            export_report_html(
                [bundle],
                self.config.html_out,
                title="Agent Eval Proxy — Recorded Session Report",
                redactor=self._active_redactor(),
            )
            html_path = str(self.config.html_out)
        return {
            "out_path": str(out),
            "html_out": html_path,
            "traces": len(bundle.trajectories),
            "steps": sum(len(t.steps) for t in bundle.trajectories),
            "spend_usd": (None if self.has_unknown_cost else round(self.total_spend_usd, 8)),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "inject" if self._real_key else "passthrough",
            "traces": len(self._traces),
            "steps": sum(len(b.steps) for b in self._traces.values()),
            "spend_usd": None if self.has_unknown_cost else round(self.total_spend_usd, 8),
            "budget_limit_usd": self.config.max_budget_usd,
        }


def _resolve_auth_headers(
    request: Request,
    state: RecordingProxyState,
    config: ProxyConfig,
    protocol: str,
) -> tuple[dict[str, str] | None, JSONResponse | None]:
    bearer = _strip_bearer(request.headers.get("authorization"))
    x_api_key = request.headers.get("x-api-key")
    x_key = x_api_key.strip() if isinstance(x_api_key, str) and x_api_key.strip() else None
    headers = {"Content-Type": "application/json"}
    if protocol == "messages":
        headers["anthropic-version"] = request.headers.get("anthropic-version") or "2023-06-01"
    if state._real_key is not None:
        if bearer and x_key and bearer != x_key:
            return None, JSONResponse(
                status_code=401, content={"error": {"message": "conflicting proxy credentials"}}
            )
        token = x_key or bearer
        if not token or not secrets.compare_digest(token, config.placeholder_token or ""):
            return None, JSONResponse(
                status_code=401,
                content={"error": {"message": "invalid proxy placeholder token"}},
            )
        if protocol == "messages":
            headers["x-api-key"] = state._real_key
        else:
            headers["Authorization"] = f"Bearer {state._real_key}"
    else:
        state._remember_secret(bearer)
        state._remember_secret(x_key)
        if protocol == "messages" and x_key:
            headers["x-api-key"] = x_key
        elif bearer:
            headers["Authorization"] = f"Bearer {bearer}"
    return headers, None


def create_proxy_app(
    config: ProxyConfig,
    *,
    redactor: SecretRedactor | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[FastAPI, RecordingProxyState]:
    """Create the FastAPI app for `agenteval proxy` (loopback-only)."""
    state = RecordingProxyState(config, redactor=redactor, transport=transport)
    app = FastAPI(title="agenteval-proxy", docs_url=None, redoc_url=None)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return state.stats()

    @app.post("/_agenteval/flush")
    async def flush_endpoint() -> dict[str, Any]:
        async with state._lock:
            return state.flush()

    async def _record_error(
        trace_id: str,
        model: str,
        messages_list: list[Mapping[str, Any]],
        start_ns: int,
        err_msg: str,
    ) -> None:
        async with state._lock:
            state._record_step(
                trace_id=trace_id,
                model=model,
                messages=messages_list,
                content=None,
                reasoning_summary=None,
                tool_calls=[],
                usage=None,
                duration_ms=(time.perf_counter_ns() - start_ns) / 1_000_000.0,
                error_message=err_msg,
            )
            if config.auto_flush:
                state.flush()

    async def _handle_request(request: Request) -> Response:
        protocol = detect_protocol(request.url.path)
        if protocol is None:
            return JSONResponse(status_code=404, content={"error": {"message": "unknown path"}})
        try:
            target_url = resolve_upstream_url(config.upstream_url, protocol)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        if config.max_budget_usd is not None and (
            state.has_unknown_cost or state.total_spend_usd >= config.max_budget_usd
        ):
            detail = (
                "unknown prior step cost (fail-closed)"
                if state.has_unknown_cost
                else f"${state.total_spend_usd:.6f} >= ${config.max_budget_usd:.6f}"
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": f"agenteval proxy budget exceeded ({detail})",
                        "type": "budget_exceeded",
                    }
                },
            )
        headers, auth_err = _resolve_auth_headers(request, state, config, protocol)
        if auth_err is not None or headers is None:
            return auth_err  # type: ignore[return-value]
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(
                status_code=400, content={"error": {"message": "request body must be valid JSON"}}
            )
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "request body must be a JSON object"}},
            )
        outbound_body = dict(body)
        if config.omit_reasoning_effort:
            outbound_body.pop("reasoning_effort", None)
        model = str(outbound_body.get("model") or "unknown")
        if protocol == "messages":
            messages_list: list[Mapping[str, Any]] = normalize_anthropic_messages(outbound_body)
        elif protocol == "responses":
            messages_list = normalize_responses_input(outbound_body)
        else:
            raw_msgs = outbound_body.get("messages")
            messages_list = (
                [m for m in raw_msgs if isinstance(m, Mapping)]
                if isinstance(raw_msgs, list)
                else []
            )
        prev_resp_id = outbound_body.get("previous_response_id")
        explicit_trace_header = request.headers.get("x-agenteval-trace-id")
        async with state._lock:
            linked_trace = (
                state._response_to_trace.get(str(prev_resp_id))
                if protocol == "responses" and isinstance(prev_resp_id, str) and prev_resp_id
                else None
            )
            if linked_trace is None:
                linked_trace = state._find_trace_by_tool_outputs(messages_list)
            if explicit_trace_header:
                trace_id = _derive_trace_id(explicit_trace_header, model, messages_list)
            elif linked_trace:
                trace_id = linked_trace
            else:
                known_ids = set(state._traces) | state._reserved_trace_ids
                trace_id = _derive_trace_id(
                    None,
                    model,
                    messages_list,
                    existing_ids=known_ids,
                    has_continuation_link=False,
                )
            state._reserved_trace_ids.add(trace_id)
        start_ns = time.perf_counter_ns()

        if outbound_body.get("stream") is not True:
            try:
                async with httpx.AsyncClient(
                    timeout=config.request_timeout_s, transport=state._transport
                ) as client:
                    resp = await client.post(target_url, headers=headers, json=outbound_body)
            except httpx.HTTPError as exc:
                err_msg = state._active_redactor().redact_text(type(exc).__name__)
                await _record_error(trace_id, model, messages_list, start_ns, err_msg)
                return JSONResponse(status_code=502, content={"error": {"message": err_msg}})
            total_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            try:
                data = resp.json()
            except Exception:  # noqa: BLE001
                data = None
            if resp.status_code == 200 and isinstance(data, Mapping):
                if protocol == "messages":
                    p = parse_anthropic_response(data)
                elif protocol == "responses":
                    p = parse_responses_payload(data)
                else:
                    choice_msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                    tcs = choice_msg.get("tool_calls") or []
                    p = {
                        "response_id": str(data["id"]) if data.get("id") else None,
                        "content": choice_msg.get("content")
                        if isinstance(choice_msg.get("content"), str)
                        else None,
                        "reasoning_summary": (
                            choice_msg.get("reasoning_content") or choice_msg.get("reasoning")
                        ),
                        "tool_calls": tcs if isinstance(tcs, list) else [],
                        "usage": extract_usage(data.get("usage")),
                        "cache_write_tokens": None,
                        "completed": True,
                    }
                async with state._lock:
                    state._record_step(
                        trace_id=trace_id,
                        model=model,
                        messages=messages_list,
                        content=p["content"],
                        reasoning_summary=p["reasoning_summary"],
                        tool_calls=p["tool_calls"],
                        usage=p["usage"],
                        cache_write_tokens=p.get("cache_write_tokens"),
                        response_id=p.get("response_id"),
                        duration_ms=total_ms,
                        error_message=None if p.get("completed", True) else "incomplete response",
                    )
                    if config.auto_flush:
                        state.flush()
                return JSONResponse(status_code=200, content=data)
            await _record_error(
                trace_id, model, messages_list, start_ns, f"upstream HTTP {resp.status_code}"
            )
            safe_body = (
                state._sanitize(data)
                if data is not None
                else {"error": {"message": state._active_redactor().redact_text(resp.text[:400])}}
            )
            return JSONResponse(status_code=resp.status_code, content=safe_body)

        # Streaming SSE passthrough
        collector: Any
        if protocol == "messages":
            collector = AnthropicSSECollector(start_ns)
        elif protocol == "responses":
            collector = ResponsesSSECollector(start_ns)
        else:
            collector = SSECollector(start_ns)
        client = httpx.AsyncClient(timeout=config.request_timeout_s, transport=state._transport)
        try:
            req = client.build_request("POST", target_url, headers=headers, json=outbound_body)
            upstream_resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            await client.aclose()
            err_msg = state._active_redactor().redact_text(type(exc).__name__)
            await _record_error(trace_id, model, messages_list, start_ns, err_msg)
            return JSONResponse(status_code=502, content={"error": {"message": err_msg}})
        if upstream_resp.status_code != 200:
            raw_err = await upstream_resp.aread()
            await upstream_resp.aclose()
            await client.aclose()
            await _record_error(
                trace_id,
                model,
                messages_list,
                start_ns,
                f"upstream HTTP {upstream_resp.status_code}",
            )
            decoded = raw_err.decode("utf-8", errors="replace")
            try:
                content_err = state._sanitize(json.loads(decoded))
            except json.JSONDecodeError:
                content_err = {
                    "error": {"message": state._active_redactor().redact_text(decoded[:400])}
                }
            return JSONResponse(status_code=upstream_resp.status_code, content=content_err)

        async def _stream_gen() -> AsyncIterator[bytes]:
            stream_exc: str | None = None
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    collector.feed(chunk)
                    yield chunk
            except Exception as exc:  # noqa: BLE001
                stream_exc = state._active_redactor().redact_text(type(exc).__name__)
                raise
            finally:
                total_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                await upstream_resp.aclose()
                await client.aclose()
                parsed = collector.finalize(total_ms)
                err_msg = stream_exc or parsed["error_message"]
                async with state._lock:
                    state._record_step(
                        trace_id=trace_id,
                        model=model,
                        messages=messages_list,
                        content=parsed["content"],
                        reasoning_summary=parsed["reasoning_summary"],
                        tool_calls=parsed["tool_calls"],
                        usage=parsed["usage"],
                        cache_write_tokens=parsed.get("cache_write_tokens"),
                        response_id=parsed.get("response_id"),
                        duration_ms=total_ms,
                        ttft_ms=parsed["ttft_ms"],
                        tpot_ms=parsed["tpot_ms"],
                        error_message=err_msg,
                    )
                    if config.auto_flush:
                        state.flush()

        return StreamingResponse(
            _stream_gen(),
            status_code=200,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-AgentEval-Trace-Id": trace_id},
        )

    for path in (
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/messages",
        "/messages",
        "/v1/responses",
        "/responses",
    ):
        app.add_api_route(path, _handle_request, methods=["POST"])
    return app, state


__all__ = ["ProxyConfig", "RecordingProxyState", "create_proxy_app"]
