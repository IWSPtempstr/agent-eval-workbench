"""Tiered memory abstractions and contamination-safe :class:`MemoryManager` (T-007)."""

from __future__ import annotations

import copy
import hashlib
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, model_validator

from agent_eval_workbench.harness.spec import MemoryIsolationMode, MemoryPolicySpec
from agent_eval_workbench.schemas.primitives import StrictImmutableModel, canonical_json
from agent_eval_workbench.security import SecretRedactor


class MemoryContaminationError(RuntimeError): ...


class MemorySplitOverlapError(MemoryContaminationError): ...


def _sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _check_json(value: Any, label: str) -> None:
    try:
        canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON-serializable") from exc


def _layer_entries(raw: Any, label: str) -> list[Any]:
    if (
        not isinstance(raw, Mapping)
        or set(raw) != {"entries", "state_sha256"}
        or not isinstance(raw["entries"], (list, tuple))
        or not isinstance(raw["state_sha256"], str)
    ):
        raise ValueError(f"{label} snapshot has invalid fields")
    entries = list(raw["entries"])
    if raw["state_sha256"] != _sha256(entries):
        raise ValueError(f"{label} snapshot checksum mismatch")
    return entries


class WorkingMemory:
    def __init__(self, redactor: SecretRedactor | None = None) -> None:
        self._redactor = redactor if redactor is not None else SecretRedactor()
        self._entries: dict[str, Any] = {}

    def _key(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("working memory key must be a non-empty string")
        return self._redactor.redact_text(key)

    def _sanitize(self, value: Any) -> Any:
        sanitized = self._redactor.redact_obj(copy.deepcopy(value))
        _check_json(sanitized, "working memory value")
        return copy.deepcopy(sanitized)

    def set(self, key: str, value: Any) -> None:
        self._entries[self._key(key)] = self._sanitize(value)

    def get(self, key: str, default: Any = None) -> Any:
        return copy.deepcopy(self._entries.get(self._key(key), default))

    def delete(self, key: str) -> bool:
        normalized = self._key(key)
        existed = normalized in self._entries
        self._entries.pop(normalized, None)
        return existed

    def list_entries(self) -> list[dict[str, Any]]:
        return [{"key": k, "value": copy.deepcopy(self._entries[k])} for k in sorted(self._entries)]

    def clear(self) -> None:
        self._entries.clear()

    def to_tail_injection(self) -> str:
        if not self._entries:
            return ""
        lines = ["[working_memory]"]
        lines += [f"- {k}: {canonical_json(self._entries[k])}" for k in sorted(self._entries)]
        return "\n".join(lines)

    def snapshot_state(self) -> dict[str, Any]:
        entries = self.list_entries()
        return {"entries": entries, "state_sha256": _sha256(entries)}

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        restored: dict[str, Any] = {}
        for entry in _layer_entries(snapshot, "working memory"):
            if not isinstance(entry, Mapping) or set(entry) != {"key", "value"}:
                raise ValueError("working memory entry has invalid fields")
            key = self._key(entry["key"])
            if key in restored:
                raise ValueError(f"duplicate working memory key after redaction: {key!r}")
            restored[key] = self._sanitize(entry["value"])
        self._entries = restored


class SemanticDocument(StrictImmutableModel):
    doc_id: str = Field(min_length=1)
    title: str = ""
    content: str
    tags: tuple[str, ...] | list[str] = ()


class SemanticPolicyStore:
    """L2 versioned, deeply read-only policy/knowledge documents."""

    __slots__ = ("documents", "kb_version", "sha256")

    def __init__(self, documents, *, kb_version="v1") -> None:
        if not isinstance(kb_version, str) or not kb_version.strip():
            raise ValueError("kb_version must be a non-empty string")
        by_id: dict[str, SemanticDocument] = {}
        for raw in documents:
            doc = _coerce_semantic_document(raw)
            if doc.doc_id in by_id:
                raise ValueError(f"duplicate semantic document id: {doc.doc_id!r}")
            by_id[doc.doc_id] = doc
        docs = tuple(by_id[k] for k in sorted(by_id))
        payload = {"kb_version": kb_version, "documents": [d.model_dump(mode="json") for d in docs]}
        for k, v in (("kb_version", kb_version), ("documents", docs), ("sha256", _sha256(payload))):
            object.__setattr__(self, k, v)

    def _readonly(self, *args: Any, **kwargs: Any) -> Any:
        raise PermissionError("semantic policy store is read-only")

    __setattr__ = __delattr__ = add_document = replace_document = _readonly
    remove_document = clear = _readonly

    def query(self, text, top_k=3) -> list[SemanticDocument]:
        if not isinstance(text, str) or type(top_k) is not int or top_k < 1:
            raise ValueError("invalid semantic query or top_k")
        terms = set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.lower()))

        def rank(doc: SemanticDocument) -> int:
            a, b, ts = doc.doc_id.lower(), doc.content.lower(), [t.lower() for t in doc.tags]
            return sum(3 * (t in a) + 2 * any(t in x for x in ts) + (t in b) for t in terms)

        ranked = sorted(
            ((rank(doc), doc) for doc in self.documents if rank(doc) > 0),
            key=lambda item: (-item[0], item[1].doc_id),
        )
        return [doc for _, doc in ranked[:top_k]]


class ProceduralEntry(StrictImmutableModel):
    entry_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    split: Literal["train", "eval"]
    content: Any
    tags: tuple[str, ...] = ()


def _entry_body(entry: ProceduralEntry) -> str:
    return entry.content if isinstance(entry.content, str) else canonical_json(entry.content)


class ProceduralMemory:
    def __init__(self, redactor: SecretRedactor | None = None) -> None:
        self._redactor = redactor if redactor is not None else SecretRedactor()
        self._entries: dict[str, ProceduralEntry] = {}

    def _build_entry(self, *, entry_id, task_id, split, content, tags) -> ProceduralEntry:
        raw = {"entry_id": entry_id, "task_id": task_id, "content": content, "tags": list(tags)}
        sanitized = self._redactor.redact_obj(raw)
        _check_json(sanitized, "procedural entry")
        return ProceduralEntry.model_validate(
            {**sanitized, "split": split, "tags": tuple(sanitized["tags"])}
        )

    def record(self, *, task_id, split, content, entry_id=None, tags=()):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if entry_id is not None and (not isinstance(entry_id, str) or not entry_id.strip()):
            raise ValueError("entry_id must be a non-empty string")
        suffix = len(self._entries) + 1
        base_id = entry_id if entry_id is not None else f"{split}:{task_id}:{suffix}"
        candidate = self._redactor.redact_text(base_id)
        while entry_id is None and candidate in self._entries:
            suffix += 1
            candidate = self._redactor.redact_text(f"{split}:{task_id}:{suffix}")
        if candidate in self._entries:
            raise ValueError(f"duplicate procedural entry id: {candidate!r}")
        entry = self._build_entry(
            entry_id=candidate, task_id=task_id, split=split, content=content, tags=tags
        )
        self._entries[entry.entry_id] = entry
        return entry

    def list_entries(self, *, split=None, task_id=None) -> list[ProceduralEntry]:
        entries = [self._entries[k] for k in sorted(self._entries)]
        if split is not None:
            entries = [e for e in entries if e.split == split]
        if task_id is not None:
            entries = [e for e in entries if e.task_id == task_id]
        return entries

    def snapshot_state(self) -> dict[str, Any]:
        entries = [e.model_dump(mode="json") for e in self.list_entries()]
        return {"entries": entries, "state_sha256": _sha256(entries)}

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        restored: dict[str, ProceduralEntry] = {}
        fields = {"entry_id", "task_id", "split", "content", "tags"}
        for entry in _layer_entries(snapshot, "procedural memory"):
            if not isinstance(entry, Mapping) or set(entry) != fields:
                raise ValueError("procedural entry snapshot has invalid fields")
            rebuilt = self._build_entry(**entry)
            if rebuilt.entry_id in restored:
                raise ValueError(f"duplicate procedural entry id: {rebuilt.entry_id!r}")
            restored[rebuilt.entry_id] = rebuilt
        self._entries = restored


def _coerce_semantic_document(raw) -> SemanticDocument:
    if isinstance(raw, SemanticDocument):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("semantic documents must be SemanticDocument or mappings")
    return SemanticDocument.model_validate(dict(raw))


class MemorySnapshot(StrictImmutableModel):
    schema_version: Literal["1"] = "1"
    isolation_mode: MemoryIsolationMode
    enable_l1_working: bool
    enable_l2_semantic: bool
    enable_l3_procedural: bool
    train_task_ids: tuple[str, ...] | list[str] = ()
    eval_task_ids: tuple[str, ...] | list[str] = ()
    semantic_kb_version: str
    semantic_sha256: str
    working: Any
    procedural: Any
    state_sha256: str

    @model_validator(mode="after")
    def _validate_snapshot(self) -> MemorySnapshot:
        _layer_entries(self.working, "working memory")
        _layer_entries(self.procedural, "procedural memory")
        expected = self.model_dump(exclude={"state_sha256"})
        if self.state_sha256 != _sha256(expected):
            raise ValueError("memory snapshot checksum mismatch")
        return self


def _normalize_task_ids(values, name) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"{name} must be an iterable of task ids, not a string")
    items = list(values)
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{name} must contain non-empty strings")
    return tuple(sorted(set(items)))


class _GuardedProceduralMemory:
    def __init__(self, store: ProceduralMemory, guard: Any) -> None:
        self._store, self._guard = store, guard

    def record(self, *, task_id, split, content, entry_id=None, tags=()):
        self._guard(task_id=task_id, split=split)
        return self._store.record(
            task_id=task_id, split=split, content=content, entry_id=entry_id, tags=tags
        )

    def list_entries(self, *, split=None, task_id=None) -> list[ProceduralEntry]:
        return self._store.list_entries(split=split, task_id=task_id)

    def snapshot_state(self) -> dict[str, Any]:
        return self._store.snapshot_state()

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        self._store.restore_state(snapshot)


class MemoryManager:
    """Policy-driven coordination of L1/L2/L3 memory with contamination guards."""

    def __init__(self, policy=None, **kwargs) -> None:
        self.policy = policy if policy is not None else MemoryPolicySpec()
        self._redactor = kwargs.pop("redactor", None) or SecretRedactor()
        self._train_task_ids = _normalize_task_ids(kwargs.pop("train_task_ids", ()), "train")
        self._eval_task_ids = _normalize_task_ids(kwargs.pop("eval_task_ids", ()), "eval")
        if self.policy.isolation_mode == "continual_ablation":
            if overlap := sorted(set(self._train_task_ids) & set(self._eval_task_ids)):
                raise MemorySplitOverlapError(f"train/eval task ids overlap: {overlap}")
        self.working_memory = kwargs.pop("working_memory", None) or WorkingMemory(self._redactor)
        self.semantic_store = kwargs.pop("semantic_store", None) or SemanticPolicyStore(
            (), kb_version="empty"
        )
        pm = kwargs.pop("procedural_memory", None) or ProceduralMemory(self._redactor)
        self.procedural_memory = _GuardedProceduralMemory(pm, self._guard_procedural_write)
        if kwargs:
            raise TypeError(f"unexpected MemoryManager arguments: {sorted(kwargs)}")
        if self.policy.isolation_mode == "clean_room" and self.procedural_memory.list_entries():
            raise MemoryContaminationError("clean_room manager cannot load procedural memory")

    def _require_l3_enabled(self) -> None:
        if not self.policy.enable_l3_procedural:
            raise RuntimeError("L3 procedural memory is disabled by MemoryPolicySpec")

    def _guard_procedural_write(self, *, task_id, split):
        if self.policy.isolation_mode == "clean_room":
            raise MemoryContaminationError("clean_room isolation forbids procedural memory writes")
        self._require_l3_enabled()
        if split != "train" or task_id not in self._train_task_ids:
            raise MemoryContaminationError(f"task {task_id!r} cannot write to procedural memory")

    def record_procedural(self, *, task_id, split, content, entry_id=None, tags=()):
        self._guard_procedural_write(task_id=task_id, split=split)
        return self.procedural_memory.record(
            task_id=task_id, split=split, content=content, entry_id=entry_id, tags=tags
        )

    def query_procedural(self, task_id, *, text=None, limit=None) -> list[ProceduralEntry]:
        if self.policy.isolation_mode == "clean_room":
            raise MemoryContaminationError("clean_room isolation forbids procedural memory reads")
        self._require_l3_enabled()
        if task_id not in self._train_task_ids and task_id not in self._eval_task_ids:
            raise MemoryContaminationError(f"task {task_id!r} is not authorized to read L3 memory")
        entries = self.procedural_memory.list_entries(split="train")
        if text is not None:
            entries = [
                e
                for e in entries
                if text.lower() in f"{e.entry_id} {' '.join(e.tags)} {_entry_body(e)}".lower()
            ]
        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
                raise ValueError("limit must be a non-negative integer")
            entries = entries[:limit]
        return entries

    def render_dynamic_memory_block(
        self, *, task_id=None, query=None, semantic_top_k=3, procedural_limit=3
    ) -> str:
        lines: list[str] = []
        if self.policy.enable_l1_working:
            working_block = self.working_memory.to_tail_injection()
            if working_block:
                lines.append(working_block)
        if self.policy.enable_l2_semantic and query is not None:
            docs = self.semantic_store.query(query, top_k=semantic_top_k)
            if docs:
                store = self.semantic_store
                lines.append(
                    f"[semantic_policy] kb_version={store.kb_version} sha256={store.sha256}"
                )
                lines += [f"- {doc.doc_id}: {doc.content}" for doc in docs]
        policy = self.policy
        l3_active = policy.isolation_mode == "continual_ablation"
        if l3_active and policy.enable_l3_procedural and task_id is not None:
            entries = self.query_procedural(task_id, text=query, limit=procedural_limit)
            if entries:
                lines.append("[procedural_memory]")
                lines += [f"- {e.entry_id} (task={e.task_id}): {_entry_body(e)}" for e in entries]
        return self._redactor.redact_text("\n".join(lines)) if lines else ""

    def snapshot_state(self) -> MemorySnapshot:
        fields = {
            "isolation_mode": self.policy.isolation_mode,
            "enable_l1_working": self.policy.enable_l1_working,
            "enable_l2_semantic": self.policy.enable_l2_semantic,
            "enable_l3_procedural": self.policy.enable_l3_procedural,
            "train_task_ids": self._train_task_ids,
            "eval_task_ids": self._eval_task_ids,
            "semantic_kb_version": self.semantic_store.kb_version,
            "semantic_sha256": self.semantic_store.sha256,
            "working": self.working_memory.snapshot_state(),
            "procedural": self.procedural_memory.snapshot_state(),
        }
        draft = MemorySnapshot.model_construct(schema_version="1", state_sha256="", **fields)
        fields["state_sha256"] = _sha256(draft.model_dump(exclude={"state_sha256"}))
        return MemorySnapshot(**fields)

    def restore_state(self, snapshot) -> None:
        if isinstance(snapshot, MemorySnapshot):
            state = snapshot
        elif isinstance(snapshot, Mapping):
            state = MemorySnapshot.model_validate(snapshot)
        else:
            raise ValueError("memory snapshot must be a MemorySnapshot or mapping")
        p = self.policy
        keys = ("isolation_mode", "enable_l1_working", "enable_l2_semantic", "enable_l3_procedural")
        if any(getattr(state, k) != getattr(p, k) for k in keys):
            raise ValueError("memory snapshot policy does not match MemoryManager policy")
        if (
            tuple(state.train_task_ids),
            tuple(state.eval_task_ids),
        ) != (self._train_task_ids, self._eval_task_ids):
            raise ValueError("memory snapshot task splits do not match MemoryManager")
        store = self.semantic_store
        if (state.semantic_kb_version, state.semantic_sha256) != (store.kb_version, store.sha256):
            raise ValueError("memory snapshot semantic store does not match current store")
        if p.isolation_mode == "clean_room" and state.procedural["entries"]:
            raise ValueError("clean_room snapshot cannot contain procedural entries")
        if p.isolation_mode == "continual_ablation":
            train_ids = set(self._train_task_ids)
            if any(
                not isinstance(e, Mapping)
                or e.get("split") != "train"
                or e.get("task_id") not in train_ids
                for e in state.procedural["entries"]
            ):
                raise ValueError("procedural snapshot entry violates train provenance")
        self.working_memory.restore_state(state.working)
        self.procedural_memory.restore_state(state.procedural)
