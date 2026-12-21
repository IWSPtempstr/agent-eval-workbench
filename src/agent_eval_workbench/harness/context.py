"""Context policies, prefix stability guard re-exports, and checkpointable context management."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, field_validator

from agent_eval_workbench.harness.artifacts import (
    ArtifactHandle,
    ArtifactStore,
    PrefixStabilityGuard,
    PrefixStabilityViolationError,
    StaticPrefix,
    compute_static_prefix_sha256,
    compute_tool_schema_sha256,
)
from agent_eval_workbench.harness.spec import ContextPolicySpec, ContextStrategy, HarnessSpec
from agent_eval_workbench.schemas.primitives import StrictImmutableModel
from agent_eval_workbench.security import SecretRedactor

ContextRole = Literal["user", "assistant", "tool"]


class ContextMessage(StrictImmutableModel):
    role: ContextRole
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    artifact_id: str | None = None


class ContextRender(StrictImmutableModel):
    strategy: ContextStrategy
    static_prefix: StaticPrefix
    dynamic_messages: tuple[ContextMessage, ...]
    compacted_summary: str | None = None
    anchored_entities: tuple[str, ...] = ()


class CompactionEvent(StrictImmutableModel):
    strategy: ContextStrategy
    trigger: Literal["max_messages", "max_chars"]
    removed_count: int = Field(ge=1)
    kept_count: int = Field(ge=0)
    removed_chars: int = Field(ge=0)
    anchored_entities: tuple[str, ...] = ()

    @field_validator("anchored_entities", mode="before")
    @classmethod
    def _coerce_anchors(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(value)
        return value


def _read_string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"invalid {label} in context state")
    result = list(value)
    if any(not isinstance(item, str) for item in result):
        raise ValueError(f"invalid {label} entry in context state")
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate entries in {label} context state")
    return result


def _parse_state_items(value: Any, label: str, model: Any) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"invalid {label} in context state")
    items: list[Any] = []
    for item in value:
        if isinstance(item, model):
            items.append(item)
        elif isinstance(item, Mapping):
            items.append(model.model_validate(dict(item)))
        else:
            raise ValueError(f"invalid {label} entry in context state")
    return items


class ContextManager:
    """Manages static/dynamic context separation, offloading, and policy-driven compaction."""

    def __init__(
        self,
        spec: HarnessSpec | ContextPolicySpec,
        *,
        system_prompt: str,
        tool_schema: Any = (),
        artifact_store: ArtifactStore | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if isinstance(spec, HarnessSpec):
            policy = spec.context
        elif isinstance(spec, ContextPolicySpec):
            policy = spec
        else:
            raise TypeError("spec must be a HarnessSpec or ContextPolicySpec")
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string")
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore or None")
        self.policy = policy
        self._system_prompt = system_prompt
        self._redactor = redactor or SecretRedactor()
        self._artifact_store = artifact_store or ArtifactStore(redactor=self._redactor)
        self.prefix_guard = PrefixStabilityGuard(
            system_prompt,
            tool_schema,
            enforce_static_prefix=policy.enforce_static_prefix,
        )
        self.static_prefix_sha256 = self.prefix_guard.static_prefix_sha256
        self._patterns = tuple(
            re.compile(pattern, re.IGNORECASE) for pattern in policy.protected_entity_patterns
        )
        self._messages: list[ContextMessage] = []
        self.compacted_summary: str | None = None
        self._compacted_messages = 0
        self._observed_entities: list[str] = []
        self.anchored_entities: tuple[str, ...] = ()
        self.compaction_events: tuple[CompactionEvent, ...] = ()
        self.offloaded_artifacts: tuple[ArtifactHandle, ...] = ()
        self._prefix_cache_hits = 0
        self._prefix_cache_observations = 0

    @property
    def messages(self) -> tuple[ContextMessage, ...]:
        return tuple(self._messages)

    @property
    def static_prefix_hash_stable(self) -> bool:
        return self.prefix_guard.static_prefix_hash_stable

    @property
    def prefix_cache_hit_rate(self) -> float | None:
        if self._prefix_cache_observations == 0:
            return None
        return self._prefix_cache_hits / self._prefix_cache_observations

    def apply_policy(self, new_policy: ContextPolicySpec) -> None:
        """Switch the active policy and immediately re-apply it to existing messages."""
        if not isinstance(new_policy, ContextPolicySpec):
            raise TypeError("new_policy must be a ContextPolicySpec")
        self.policy = new_policy
        self._patterns = tuple(
            re.compile(pattern, re.IGNORECASE) for pattern in new_policy.protected_entity_patterns
        )
        if hasattr(self.prefix_guard, "_enforce_static_prefix"):
            self.prefix_guard._enforce_static_prefix = new_policy.enforce_static_prefix
        if new_policy.strategy == "entity_anchored_compaction":
            for message in self._messages:
                self._observe_entities(message.content)
            self._sync_anchors()
        self._compact()

    def add_message(
        self,
        role: ContextRole,
        content: str,
        *,
        name: str | None = None,
        tool_call_id: str | None = None,
    ) -> ContextMessage:
        return self._append_message(role, content, name=name, tool_call_id=tool_call_id)

    def add_tool_output(
        self,
        tool_name: str,
        content: str,
        *,
        tool_call_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ContextMessage:
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name must be a non-empty string")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("tool metadata must be a mapping or None")
        return self._append_message(
            "tool", content, name=tool_name, tool_call_id=tool_call_id, metadata=metadata
        )

    def read_artifact(self, artifact_id: str, offset: int = 0, limit: int | None = None) -> str:
        return self._artifact_store.read_artifact(artifact_id, offset=offset, limit=limit)

    def verify_static_prefix(self, system_prompt: str, tool_schema: Any = ()) -> bool:
        return self.prefix_guard.verify(system_prompt, tool_schema)

    def record_prefix_cache_observation(self, hit: bool) -> None:
        if type(hit) is not bool:
            raise TypeError("prefix cache observation must be a bool")
        self._prefix_cache_observations += 1
        if hit:
            self._prefix_cache_hits += 1

    def render(self) -> ContextRender:
        return ContextRender(
            strategy=self.policy.strategy,
            static_prefix=StaticPrefix(
                system_prompt=self._system_prompt,
                tool_schema_sha256=self.prefix_guard.tool_schema_sha256,
                static_prefix_sha256=self.static_prefix_sha256,
            ),
            dynamic_messages=tuple(self._messages),
            compacted_summary=self.compacted_summary,
            anchored_entities=self.anchored_entities,
        )

    def snapshot_state(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "version": 1,
                "messages": [message.model_dump(mode="json") for message in self._messages],
                "compacted_summary": self.compacted_summary,
                "compacted_messages": self._compacted_messages,
                "observed_entities": self._observed_entities,
                "anchored_entities": self.anchored_entities,
                "compaction_events": [
                    event.model_dump(mode="json") for event in self.compaction_events
                ],
                "offloaded_artifacts": [
                    handle.model_dump(mode="json") for handle in self.offloaded_artifacts
                ],
                "prefix_cache": {
                    "hits": self._prefix_cache_hits,
                    "observations": self._prefix_cache_observations,
                },
                "prefix_guard": self.prefix_guard.snapshot_state(),
                "artifact_store": self._artifact_store.snapshot_state(),
            }
        )

    def restore_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("context state must be a mapping")
        if state.get("version") != 1:
            raise ValueError("unsupported context state version")
        messages = _parse_state_items(state.get("messages"), "messages", ContextMessage)
        summary = state.get("compacted_summary")
        if summary is not None and not isinstance(summary, str):
            raise ValueError("invalid compacted_summary in context state")
        compacted_messages = state.get("compacted_messages")
        if type(compacted_messages) is not int or compacted_messages < 0:
            raise ValueError("invalid compacted_messages in context state")
        observed = _read_string_list(state.get("observed_entities"), "observed_entities")
        anchored = _read_string_list(state.get("anchored_entities"), "anchored_entities")
        events = _parse_state_items(
            state.get("compaction_events"), "compaction_events", CompactionEvent
        )
        artifacts = _parse_state_items(
            state.get("offloaded_artifacts"), "offloaded_artifacts", ArtifactHandle
        )
        cache_raw = state.get("prefix_cache")
        if not isinstance(cache_raw, Mapping):
            raise ValueError("invalid prefix_cache in context state")
        hits = cache_raw.get("hits")
        observations = cache_raw.get("observations")
        if (
            type(hits) is not int
            or hits < 0
            or type(observations) is not int
            or observations < 0
            or hits > observations
        ):
            raise ValueError("invalid prefix_cache counters in context state")
        guard_state = state.get("prefix_guard")
        store_state = state.get("artifact_store")
        if not isinstance(guard_state, Mapping) or not isinstance(store_state, Mapping):
            raise ValueError("invalid nested snapshot states in context state")
        if guard_state.get("static_prefix_sha256") != self.static_prefix_sha256:
            raise ValueError("prefix guard state does not match manager static prefix")
        old_guard_state = self.prefix_guard.snapshot_state()
        try:
            self.prefix_guard.restore_state(guard_state)
            self._artifact_store.restore_state(store_state)
        except Exception:
            self.prefix_guard.restore_state(old_guard_state)
            raise
        redactor = self._redactor
        self._messages = [
            message.model_copy(
                update={
                    "content": redactor.redact_text(message.content),
                    "name": redactor.redact_text(message.name)
                    if message.name is not None
                    else None,
                    "tool_call_id": (
                        redactor.redact_text(message.tool_call_id)
                        if message.tool_call_id is not None
                        else None
                    ),
                }
            )
            for message in messages
        ]
        self.compacted_summary = redactor.redact_text(summary) if summary is not None else None
        self._compacted_messages = compacted_messages
        self._observed_entities = [redactor.redact_text(entity) for entity in observed]
        self.anchored_entities = tuple(redactor.redact_text(entity) for entity in anchored)
        self.compaction_events = tuple(events)
        self.offloaded_artifacts = tuple(artifacts)
        self._prefix_cache_hits = hits
        self._prefix_cache_observations = observations

    def _append_message(
        self,
        role: ContextRole,
        content: str,
        *,
        name: str | None = None,
        tool_call_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ContextMessage:
        if role not in ("user", "assistant", "tool"):
            raise ValueError("dynamic message role must be user, assistant, or tool")
        if not isinstance(content, str):
            raise TypeError("message content must be a string")
        if name is not None and not isinstance(name, str):
            raise TypeError("message name must be a string or None")
        if tool_call_id is not None and not isinstance(tool_call_id, str):
            raise TypeError("tool_call_id must be a string or None")
        redacted = self._redactor.redact_text(content)
        if self.policy.strategy == "entity_anchored_compaction":
            self._observe_entities(redacted)
        artifact_id: str | None = None
        stored_content = redacted
        if role == "tool" and len(redacted) > self.policy.offload_threshold_chars:
            metadata_payload: dict[str, Any] = {} if metadata is None else dict(metadata)
            if name is not None:
                metadata_payload.setdefault("tool_name", name)
            if tool_call_id is not None:
                metadata_payload.setdefault("tool_call_id", tool_call_id)
            cleaned_metadata = self._redactor.redact_obj(metadata_payload)
            if not isinstance(cleaned_metadata, Mapping):
                raise TypeError("tool metadata must redact to a mapping")
            handle = self._artifact_store.put(redacted, cleaned_metadata)
            artifact_id = handle.artifact_id
            self.offloaded_artifacts = (*self.offloaded_artifacts, handle)
            stored_content = (
                f"[offloaded tool output artifact_id={handle.artifact_id} "
                f"sha256={handle.sha256} char_length={handle.char_length} "
                f"preview={handle.preview}]"
            )
        message = ContextMessage(
            role=role,
            content=stored_content,
            name=name,
            tool_call_id=tool_call_id,
            artifact_id=artifact_id,
        )
        self._messages.append(message)
        self._compact()
        return message

    def _observe_entities(self, text: str) -> None:
        matches: list[tuple[int, str]] = []
        for pattern in self._patterns:
            for match in pattern.finditer(text):
                value = match.group(0).strip()
                if value:
                    matches.append((match.start(), value))
        for _, value in sorted(matches, key=lambda item: (item[0], -len(item[1]), item[1])):
            if value not in self._observed_entities:
                self._observed_entities.append(value)

    def _tail_chars(self) -> int:
        return sum(len(m.content) for m in self._messages) + len(self.compacted_summary or "")

    def _compact(self) -> None:
        strategy = self.policy.strategy
        if strategy == "raw_append":
            return
        trigger: Literal["max_messages", "max_chars"] | None = None
        removed_count = 0
        removed_chars = 0
        while len(self._messages) > 1:
            over_messages = len(self._messages) > self.policy.max_messages
            over_chars = self._tail_chars() > self.policy.max_chars
            if not over_messages and not over_chars:
                break
            if trigger is None:
                trigger = "max_messages" if over_messages else "max_chars"
            removed = self._messages.pop(0)
            removed_count += 1
            removed_chars += len(removed.content)
            if strategy == "entity_anchored_compaction":
                self._compacted_messages += 1
                self._sync_anchors()
                self._rebuild_summary()
        if removed_count == 0 or trigger is None:
            return
        self.compaction_events = (
            *self.compaction_events,
            CompactionEvent(
                strategy=strategy,
                trigger=trigger,
                removed_count=removed_count,
                kept_count=len(self._messages),
                removed_chars=removed_chars,
                anchored_entities=self.anchored_entities,
            ),
        )

    def _sync_anchors(self) -> None:
        anchored = list(self.anchored_entities)
        for entity in self._observed_entities:
            if entity not in anchored:
                anchored.append(entity)
        self.anchored_entities = tuple(anchored)

    def _rebuild_summary(self) -> None:
        summary = f"[compacted {self._compacted_messages} earlier messages]"
        if self.anchored_entities:
            summary += " anchored_entities=" + ", ".join(self.anchored_entities)
        self.compacted_summary = summary


__all__ = [
    "CompactionEvent",
    "ContextManager",
    "ContextMessage",
    "ContextRender",
    "PrefixStabilityGuard",
    "PrefixStabilityViolationError",
    "StaticPrefix",
    "compute_static_prefix_sha256",
    "compute_tool_schema_sha256",
]
