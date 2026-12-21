"""Async harness runtime wiring budgets, circuit breakers, hooks, tools, checkpoints."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import time
from collections.abc import Mapping, Sequence

from agent_eval_workbench.harness import checkpoint as cp
from agent_eval_workbench.harness.artifacts import ArtifactStore
from agent_eval_workbench.harness.context import ContextManager
from agent_eval_workbench.harness.idempotency import IdempotencyLedger
from agent_eval_workbench.harness.memory import MemoryManager
from agent_eval_workbench.harness.spec import ContextPolicySpec, HarnessSpec
from agent_eval_workbench.harness.tools import ToolMiddlewarePipeline, ToolRegistry
from agent_eval_workbench.sandbox.fault_injector import DeterministicFaultInjector
from agent_eval_workbench.sandbox.state_machine import StatefulSandbox
from agent_eval_workbench.schemas import trajectory as tr
from agent_eval_workbench.schemas.primitives import canonical_json, content_id
from agent_eval_workbench.security import SecretRedactor

BudgetExceededError = cp.BudgetExceededError
CheckpointStore = cp.CheckpointStore
CircuitBreaker = cp.CircuitBreaker
CircuitBreakerTrippedError = cp.CircuitBreakerTrippedError
ConcurrentBudgetGuard = cp.ConcurrentBudgetGuard
RuntimeHooks = cp.RuntimeHooks
StepCheckpoint = cp.StepCheckpoint
_num = cp._num


def _attr(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _args(raw):
    raw = json.loads(raw) if isinstance(raw, str) else raw
    if isinstance(raw, Mapping):
        return dict(raw)
    return {} if raw is None else {"__raw_arguments__": raw}


def _calls(raw_calls, step_index):
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        return []
    out = []
    for pos, raw in enumerate(raw_calls):
        fn = _attr(raw, "function")
        if isinstance(fn, Mapping):
            name, args = fn.get("name"), fn.get("arguments")
        else:
            name = _attr(raw, "tool_name") or _attr(raw, "name")
            args = _attr(raw, "arguments", _attr(raw, "args", {}))
        if isinstance(name, str) and name:
            cid = _attr(raw, "call_id") or _attr(raw, "id")
            d = {"call_id": str(cid or f"call_{step_index}_{pos}"), "tool_name": name}
            d["arguments"] = _args(args)
            d.update(idempotency_key=_attr(raw, "idempotency_key"))
            d["confirmation_granted"] = bool(_attr(raw, "confirmation_granted", False))
            out.append(d)
    return out


def _normalize(response, step_index):
    if isinstance(response, str):
        return {"content": response, "calls": [], "cost": None}
    content, cost = _attr(response, "content"), _attr(response, "cost_usd")
    calls = _calls(_attr(response, "tool_calls", ()), step_index)
    cost = float(cost) if type(cost) in (int, float) else None
    return {"content": content if isinstance(content, str) else None, "calls": calls, "cost": cost}


def _default_spec():
    ctx = {"strategy": "raw_append", "max_messages": 50}
    ctx.update(max_chars=100000, offload_threshold_chars=4096)
    return HarnessSpec(name="harness", version="1.0.0", context=ContextPolicySpec(**ctx))


class HarnessRunResult:
    def __init__(self, trajectory, bundle):
        self.trajectory = self.trajectory_ir = trajectory
        self.bundle = bundle

    def __iter__(self):
        yield from (self.trajectory, self.bundle)

    def __getattr__(self, name):
        return getattr(self.bundle, name)


class HarnessRuntime:
    """Coordinates harness components into reproducible TrajectoryIR + EvalBundle runs."""

    snapshots = property(lambda self: self._snapshots)

    def __init__(self, spec=None, **config):
        c = config
        self.spec = spec or c.get("harness_spec") or _default_spec()
        self.redactor = c.get("redactor") or SecretRedactor()
        self.task_id, self.trace_id = c.get("task_id", "task"), c.get("trace_id")
        self.benchmark, self.domain = c.get("benchmark", "custom"), c.get("domain", "custom")
        self.trial_index, self.seed = c.get("trial_index", 0), c.get("seed", 0)
        self.cache_bypassed = bool(c.get("cache_bypassed", False))
        self.checkpoint_namespace = c.get("checkpoint_namespace")
        self.system_prompt = c.get("system_prompt", "You are a helpful agent.")
        self.tool_schema = c.get("tool_schema", ())
        self.artifact_store = c.get("artifact_store") or ArtifactStore(redactor=self.redactor)
        ctx = c.get("context_manager")
        kw = {"system_prompt": self.system_prompt, "tool_schema": self.tool_schema}
        kw.update(artifact_store=self.artifact_store, redactor=self.redactor)
        self.context_manager = ctx or ContextManager(self.spec, **kw)
        self.artifact_store = getattr(self.context_manager, "_artifact_store", self.artifact_store)
        r = self.redactor
        self.memory_manager = c.get("memory_manager") or MemoryManager(self.spec.memory, redactor=r)
        self.idempotency_ledger = c.get("idempotency_ledger") or IdempotencyLedger(redactor=r)
        fi = c.get("fault_injector")
        self.fault_injector = fi or DeterministicFaultInjector(seed=f"seed:{self.seed}")
        pipeline = c.get("tool_pipeline")
        if pipeline is None:
            registry = ToolRegistry()
            for tool in c.get("tools", ()):
                registry.register(tool)
            pw = {"ledger": self.idempotency_ledger, "fault_injector": self.fault_injector}
            pw.update(artifact_store=self.artifact_store, redactor=self.redactor)
            pw["authorized_tools"] = c.get("authorized_tools", ())
            pipeline = ToolMiddlewarePipeline(registry, self.spec.tools, **pw)
        self.tool_pipeline = pipeline
        self.idempotency_ledger = getattr(pipeline, "_ledger", self.idempotency_ledger)
        self.fault_injector = getattr(pipeline, "_injector", None) or self.fault_injector
        initial = c.get("initial_db_state")
        self.sandbox = c.get("sandbox") or StatefulSandbox(initial if initial is not None else {})
        self.simulator = self.user_simulator = c.get("user_simulator") or c.get("simulator")
        limit = self.spec.runtime.max_agent_cost_usd
        self.budget_guard = c.get("budget_guard") or ConcurrentBudgetGuard(limit)
        self.circuit_breaker = c.get("circuit_breaker") or CircuitBreaker(self.spec.runtime)
        self.checkpoint_store = c.get("checkpoint_store") or CheckpointStore(redactor=self.redactor)
        self.hooks = c.get("hooks") or RuntimeHooks()
        self.model_responder = c.get("model_responder") or c.get("responder")
        self.sampling_params = dict(c.get("sampling_params") or {})
        self.clock = c.get("clock") or time.monotonic
        self.agent_id = c.get("agent_id", "agent_main")
        self.model_name = c.get("model_name", "mock-model")
        self.pricing_version = c.get("pricing_version", "v1")
        self.estimated_step_cost_usd = _num(c.get("estimated_step_cost_usd", 0.0), "cost")
        self._next_step_index, self._restored = 0, False
        self._clock_base, self._elapsed_offset = self.clock(), 0.0
        self._snapshots, self._initial_checkpoint_ref, self._recorded_responses = {}, None, {}
        self._bind_redactor(self.redactor)

    def _bind_redactor(self, redactor):
        """Propagate the active redactor to every owned or injected component."""
        if redactor is None or not callable(getattr(redactor, "redact_text", None)):
            raise TypeError("redactor must provide redact_text()")
        self.redactor = redactor
        targets = [
            self.context_manager,
            getattr(self.context_manager, "_artifact_store", None),
            self.memory_manager,
            getattr(self.memory_manager, "working_memory", None),
            self.artifact_store,
            self.tool_pipeline,
            getattr(self.tool_pipeline, "_ledger", None),
            getattr(self.tool_pipeline, "_artifacts", None),
            self.idempotency_ledger,
            self.checkpoint_store,
        ]
        procedural = getattr(self.memory_manager, "procedural_memory", None)
        if procedural is not None:
            targets.extend((procedural, getattr(procedural, "_store", None)))
        for target in targets:
            if target is not None and hasattr(target, "_redactor"):
                try:
                    target._redactor = redactor
                except Exception:  # noqa: BLE001 - best-effort propagation to read-only peers
                    pass
        return self

    def _trace_id(self):
        if self.trace_id is not None:
            return self.trace_id
        key = f"{self.task_id}:{self.trial_index}:{self.seed}".encode()
        return hashlib.sha256(key).hexdigest()[:32]

    def capture_checkpoint(self, step_index, checkpoint_ref=None, pending_tool_calls=()):
        trace_id = self.trace_id or self._trace_id()
        db = self.sandbox.get_state()
        f = {"step_index": step_index, "trace_id": trace_id}
        f["harness_spec_sha256"] = self.spec.spec_sha256
        f.update(db_state=db, db_state_hash="")
        f.update(context_state=self.context_manager.snapshot_state())
        f["memory_state"] = self.memory_manager.snapshot_state().model_dump(mode="json")
        f["artifact_state"] = self.artifact_store.snapshot_state()
        f["idempotency_state"] = self.idempotency_ledger.snapshot_state()
        f["fault_cursor"] = self.fault_injector.snapshot_cursor() if self.fault_injector else {}
        f["simulator_state"] = self.simulator.snapshot_state() if self.simulator else None
        f.update(budget_state=self.budget_guard.snapshot_state())
        f["circuit_breaker_state"] = self.circuit_breaker.snapshot_state()
        f.update(rng_seed=self.seed, sampling_params=dict(self.sampling_params))
        f["pending_tool_calls"] = [dict(call) for call in pending_tool_calls]
        f = self.redactor.redact_obj(f)
        db = f.get("db_state")
        f["db_state_hash"] = hashlib.sha256(canonical_json(db).encode()).hexdigest()
        if checkpoint_ref is None:
            if self.checkpoint_namespace:
                token = content_id(
                    self.redactor.redact_obj(
                        {key: value for key, value in f.items() if key != "checkpoint_sha256"}
                    )
                )[:16]
                ref = f"ckpt://{self.checkpoint_namespace}/{trace_id}/{step_index}/{token}"
            else:
                ref = f"ckpt://{trace_id}/{step_index}"
        else:
            ref = checkpoint_ref
        f["checkpoint_ref"] = ref
        f["checkpoint_sha256"] = content_id(f)
        self.checkpoint_store.put(StepCheckpoint.model_validate(f))
        stored = self.checkpoint_store.get(ref)
        self._snapshots[ref] = stored.model_dump(mode="json")
        self.hooks.emit("on_checkpoint_saved", {"checkpoint_ref": ref, "step_index": step_index})
        return stored

    save_checkpoint = capture_checkpoint

    def restore_from_checkpoint(self, checkpoint):
        if isinstance(checkpoint, Mapping):
            checkpoint = StepCheckpoint.model_validate(dict(checkpoint))
        if not isinstance(checkpoint, StepCheckpoint):
            raise TypeError("checkpoint must be a StepCheckpoint or mapping")
        if checkpoint.harness_spec_sha256 != self.spec.spec_sha256:
            raise ValueError("checkpoint harness spec sha256 does not match runtime spec")
        comps = {"context_state": self.context_manager, "memory_state": self.memory_manager}
        comps.update(artifact_state=self.artifact_store, idempotency_state=self.idempotency_ledger)
        for attr, comp in comps.items():
            comp.restore_state(getattr(checkpoint, attr))
        self.sandbox.set_state(json.loads(canonical_json(checkpoint.db_state)))
        if self.fault_injector:
            self.fault_injector.restore_cursor(checkpoint.fault_cursor)
        if self.simulator and checkpoint.simulator_state is not None:
            self.simulator.restore_state(checkpoint.simulator_state)
        self.budget_guard.restore_state(checkpoint.budget_state)
        self.circuit_breaker.restore_state(checkpoint.circuit_breaker_state)
        self.seed = checkpoint.rng_seed
        self.sampling_params = dict(checkpoint.sampling_params or {})
        self._next_step_index, self._restored = checkpoint.step_index + 1, True
        self._clock_base = self.clock()
        self._elapsed_offset = float(checkpoint.circuit_breaker_state["elapsed_wall_time_s"])
        self._initial_checkpoint_ref, self._snapshots, self._recorded_responses = None, {}, {}

    restore_checkpoint = restore_from_checkpoint

    def _snapshot(self, step_index):
        rec = self.sandbox.snapshot(step_index=step_index)
        d = {"snapshot_id": rec.snapshot_id, "state_hash": rec.state_hash}
        d["summary"] = {"table_count": rec.table_count, "row_count": rec.row_count}
        return tr.EnvStateSnapshotRef(**d)

    def _messages(self):
        prefix = self.context_manager.render().static_prefix
        msgs = [{"role": "system", "content": prefix.system_prompt}]
        for m in self.context_manager.messages:
            e = {"role": m.role, "content": m.content}
            if m.name is not None:
                e["name"] = m.name
            if m.tool_call_id is not None:
                e["tool_call_id"] = m.tool_call_id
            msgs.append(e)
        block = self.memory_manager.render_dynamic_memory_block(task_id=self.task_id)
        if block:
            msgs.append({"role": "user", "content": block})
        return msgs

    def _validate_cache_bypass(self, response):
        if not self.cache_bypassed:
            return
        flags = ("cache_hit", "from_cache", "cached", "served_from_cache", "cache_bypass_ignored")
        if isinstance(response, Mapping):
            lowered = {str(key).lower(): value for key, value in response.items()}
            if any(lowered.get(flag) is True for flag in flags):
                raise ValueError("responder returned a cached response despite cache_bypassed=True")
            if lowered.get("cache_bypassed") is False:
                raise ValueError("responder ignored cache_bypassed=True")
            status = lowered.get("cache_status")
        else:
            if any(getattr(response, flag, False) is True for flag in flags):
                raise ValueError("responder returned a cached response despite cache_bypassed=True")
            if getattr(response, "cache_bypassed", None) is False:
                raise ValueError("responder ignored cache_bypassed=True")
            status = getattr(response, "cache_status", None)
        if isinstance(status, str) and status.lower() in {"hit", "cached", "bypass_ignored"}:
            raise ValueError("responder returned a cached response despite cache_bypassed=True")

    async def _call(self, responder, messages, index):
        params = inspect.signature(responder).parameters
        context = {
            "seed": self.seed,
            "trial_index": self.trial_index,
            "cache_bypassed": self.cache_bypassed,
            "step_index": index,
        }
        kw = {"messages": messages, "step_index": index}
        kw.update(seed=self.seed, trial_index=self.trial_index, cache_bypassed=self.cache_bypassed)
        has_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_kwargs or "context" in params:
            kw["context"] = dict(context)
        if not has_kwargs:
            kw = {k: v for k, v in kw.items() if k in params}
        out = responder(**kw)
        if inspect.isawaitable(out):
            out = await out
        self._validate_cache_bypass(out)
        return out

    def _emit_step(self, steps, index, trace_id, **fields):
        pending = fields.pop("pending", ())
        self.circuit_breaker.record_step()
        ck = self.capture_checkpoint(index, pending_tool_calls=pending)
        span = hashlib.sha256(f"{trace_id}:{index}".encode()).hexdigest()[:16]
        d = {"step_index": index, "span_id": span}
        d.update(fields, checkpoint_ref=ck.checkpoint_ref)
        raw_record = tr.StepRecord(**d)
        record = tr.StepRecord.model_validate(
            self.redactor.redact_obj(raw_record.model_dump(mode="json"))
        )
        steps.append(record)
        self._next_step_index += 1
        self.hooks.emit("on_step_end", {"step_index": index, "step": record})
        return record

    async def run(self, model_responder=None, responder=None, **opts):
        for key in (
            "trace_id",
            "task_id",
            "domain",
            "trial_index",
            "seed",
            "benchmark",
            "cache_bypassed",
        ):
            if opts.get(key) is not None:
                setattr(self, key, opts[key])
        cand = model_responder if model_responder is not None else responder
        cand = self.model_responder if cand is None else cand
        if cand is None:
            raise ValueError("HarnessRuntime.run requires a model_responder")
        if isinstance(cand, Sequence) and not isinstance(cand, (str, bytes, Mapping)):
            script = list(cand)

            async def scripted(*a, **k):
                return script.pop(0)

            cand = scripted
        resolved = self._trace_id()
        self.trace_id = resolved
        initial_message = opts.get("initial_user_message")
        if not self._restored:
            self._next_step_index, self._snapshots, self._recorded_responses = 0, {}, {}
            self._initial_checkpoint_ref, self._elapsed_offset = None, 0.0
            self._clock_base = self.clock()
            if initial_message is not None:
                self.context_manager.add_message("user", initial_message)
            self._initial_checkpoint_ref = f"ckpt://{resolved}/0/initial"
            self.capture_checkpoint(0, checkpoint_ref=self._initial_checkpoint_ref)
        elif initial_message is not None:
            self.context_manager.add_message("user", initial_message)
        steps, status = [], "completed"
        initial_hash = opts.get("initial_state_hash") or self.sandbox.get_data_hash()
        max_new_steps = opts.get("max_new_steps")
        used = {m.tool_call_id for m in self.context_manager.messages if m.tool_call_id}
        while True:
            elapsed = self._elapsed_offset + max(0.0, self.clock() - self._clock_base)
            self.circuit_breaker.update_elapsed(elapsed)
            tripped = (
                self.circuit_breaker.check_step_limit()
                or self.circuit_breaker.check_wall_time()
                or self.circuit_breaker.check_cost(self.budget_guard.spent_usd)
            )
            if tripped is not None:
                status = tripped
                reason = str(self.circuit_breaker._reason)
                self.hooks.emit("on_circuit_break", {"status": status, "reason": reason})
                break
            if max_new_steps is not None and len(steps) >= max_new_steps:
                break
            index = self._next_step_index
            pre_ref = self._snapshot(index)
            self.hooks.emit("on_step_start", {"step_index": index})
            try:
                rid = await self.budget_guard.reserve(self.estimated_step_cost_usd)
            except BudgetExceededError:
                status = self.circuit_breaker.trip("cost_budget_exceeded", "reservation refused")
                msg = {"status": status, "reason": "reservation refused"}
                self.hooks.emit("on_circuit_break", msg)
                break
            try:
                norm = _normalize(await self._call(cand, self._messages(), index), index)
            except BaseException:
                await self.budget_guard.release(rid)
                raise
            cost = norm["cost"]
            try:
                await self.budget_guard.settle(rid, 0.0 if cost is None else _num(cost, "cost"))
            except BudgetExceededError:
                await self.budget_guard.release(rid)
                status = self.circuit_breaker.trip("cost_budget_exceeded", "settle exceeded")
                self.hooks.emit("on_circuit_break", {"status": status, "reason": "settle exceeded"})
                break
            content, calls = norm["content"], norm["calls"]
            self.context_manager.add_message("assistant", content or "")
            calls_rec, outs_rec, pending, stop_status = [], [], [], None
            for pos, call in enumerate(calls):
                t, a, cid = call["tool_name"], call["arguments"], call["call_id"]
                if cid in used:
                    cid = f"{cid}:{index}:{pos}"
                used.add(cid)
                idem = call["idempotency_key"] or f"{index}:{cid}:{t}"
                reg = getattr(self.tool_pipeline, "_registry", None)
                tool = getattr(reg, "_tools", {}).get(t)
                m = None if tool is None else _attr(tool, "risk_level") in ("mutating", "high_risk")
                rec = tr.ToolCallRecord(
                    call_id=cid, tool_name=t, arguments=a, idempotency_key=idem, is_mutating=m
                )
                calls_rec.append(rec)
                iw = {"idempotency_key": idem, "task_id": self.task_id, "step_index": index}
                iw["confirmation_granted"] = call["confirmation_granted"]
                outcome = self.tool_pipeline.invoke(t, a, **iw)
                os_ = "ok" if outcome.status == "ok" else "tool_error"
                if outcome.fault_event:
                    os_ = "injected_fault"
                out = outcome.payload if outcome.payload is not None else outcome.error_message
                od = {"call_id": cid, "tool_name": t, "status": os_, "output": out}
                od["commit_status"] = outcome.commit_status
                ft = outcome.fault_event.fault_type.value if outcome.fault_event else None
                od["injected_fault_type"] = ft
                outs_rec.append(tr.ToolOutputRecord(**od))
                text = out if isinstance(out, str) else canonical_json(out or "")
                self.context_manager.add_tool_output(t, text, tool_call_id=cid)
                tripped = self.circuit_breaker.record_tool_call(t, a)
                if tripped is not None:
                    stop_status, pending = tripped, calls[pos + 1 :]
                    break
            if stop_status is not None:
                status = stop_status
                self.hooks.emit("on_circuit_break", {"status": status, "reason": "tool loop"})
            sd = {"actor_type": "agent", "actor_id": self.agent_id, "role": "assistant"}
            sd["content"] = content
            sd.update(tool_calls=calls_rec, tool_outputs=outs_rec, pre_state_snapshot=pre_ref)
            sd.update(post_state_snapshot=self._snapshot(index), pending=pending)
            self._emit_step(steps, index, resolved, **sd)
            if stop_status is not None:
                break
            if not calls:
                elapsed = self._elapsed_offset + max(0.0, self.clock() - self._clock_base)
                status = self.circuit_breaker.update_elapsed(elapsed) or "completed"
                break
        if not steps:
            message = str(self.circuit_breaker._reason or status)
            ed = {"category": "guardrail_violation", "code": status, "message": message}
            err = tr.StepErrorInfo(**ed, retryable=False)
            sd = {"actor_type": "system", "actor_id": "harness", "role": "system"}
            sd.update(content=message, error=err)
            self._emit_step(steps, self._next_step_index, resolved, **sd)
        bench = self.benchmark
        bench = bench if bench in ("tau2-bench", "who-and-when", "custom") else "custom"
        cd = {"has_environment_state": True, "has_step_checkpoints": True}
        cd.update(has_token_usage=False, has_cost_ledger=True)
        cd.update(supports_replay=True, supports_actor_attribution=True)
        ad = {"adapter_type": "harness", "agent_id": self.agent_id}
        ad.update(model_name=self.model_name, harness_name=self.spec.name)
        ad["harness_spec_sha256"] = self.spec.spec_sha256
        rd = {"pricing_version": self.pricing_version, "currency": "USD"}
        rd.update(agent_cost_usd=self.budget_guard.spent_usd)
        rd["simulator_cost_usd"] = 0.0 if self.simulator else None
        td = {"schema_version": "1.2.0", "trace_id": resolved, "task_id": self.task_id}
        td.update(benchmark=bench, domain=self.domain, trial_index=self.trial_index, seed=self.seed)
        td.update(capabilities=tr.TraceCapabilities(**cd), agent_meta=tr.AgentMeta(**ad))
        td.update(steps=steps, status=status, initial_state_hash=initial_hash)
        td["terminal_state_hash"] = self.sandbox.get_data_hash()
        td["runtime_cost_snapshot"] = tr.RuntimeCostSnapshot(**rd, infra_retry_cost_usd=None)
        trajectory = tr.TrajectoryIR(**td)
        trajectory = tr.TrajectoryIR.model_validate(
            self.redactor.redact_obj(trajectory.model_dump(mode="json"))
        )
        meta = {"initial_checkpoint_ref": self._initial_checkpoint_ref}
        meta.update(harness_spec=self.spec.model_dump(mode="json"))
        meta.update(system_prompt=self.system_prompt, tool_schema=self.tool_schema)
        meta = self.redactor.redact_obj(meta)
        arts = [h.model_dump(mode="json") for h in self.context_manager.offloaded_artifacts]
        arts = self.redactor.redact_obj(arts)
        snaps = self.redactor.redact_obj(copy.deepcopy(self._snapshots))
        bd = {"trajectories": [trajectory], "snapshots": snaps}
        bd.update(artifacts=arts, execution_metadata=meta)
        bundle = tr.EvalBundle(**bd)
        self.last_trajectory, self.last_bundle = trajectory, bundle
        return HarnessRunResult(trajectory, bundle)
