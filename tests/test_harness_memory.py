"""T-007 tiered memory abstractions, read-only policy store, and isolation manager."""

from __future__ import annotations

import copy
import hashlib

import pytest
from pydantic import ValidationError

from agent_eval_workbench.harness import (
    MemoryContaminationError,
    MemoryIsolationMode,
    MemoryManager,
    MemoryPolicySpec,
    MemorySnapshot,
    MemorySplitOverlapError,
    ProceduralEntry,
    ProceduralMemory,
    SemanticDocument,
    SemanticPolicyStore,
    WorkingMemory,
)
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor


def _fake_sk() -> str:
    return "s" + "k-" + "abcdefghijklmnop"


def _fake_bearer() -> str:
    return "Bea" + "rer " + "abcdefghijklmnop"


def _redactor() -> SecretRedactor:
    return SecretRedactor(include_env=False)


def _docs() -> list[SemanticDocument]:
    return [
        SemanticDocument(
            doc_id="refund-policy",
            content="Refunds are available within 30 days of delivery.",
            tags=("refund", "policy"),
        ),
        SemanticDocument(
            doc_id="shipping-policy",
            content="Orders ship within two business days.",
            tags=("shipping",),
        ),
        SemanticDocument(
            doc_id="refund-fraud",
            content="Repeated refund requests require manual review.",
            tags=("refund",),
        ),
    ]


def test_working_memory_read_write_and_redaction() -> None:
    memory = WorkingMemory(redactor=_redactor())
    assert memory.to_tail_injection() == ""
    assert memory.get("missing", "fallback") == "fallback"

    memory.set(
        "notes",
        {
            "token": _fake_sk(),
            "auth": _fake_bearer(),
            "nested": [{"password": _fake_sk(), "items": ("a", "b")}],
        },
    )
    memory.set(f"secret-{_fake_sk()}-key", "literal")
    stored = memory.get("notes")
    assert stored["token"] == REDACTED_TOKEN
    assert stored["auth"].endswith(REDACTED_TOKEN)
    assert stored["nested"][0]["password"] == REDACTED_TOKEN
    assert _fake_sk() not in memory.to_tail_injection()
    assert _fake_bearer() not in memory.to_tail_injection()
    assert REDACTED_TOKEN in memory.to_tail_injection()

    entries = memory.list_entries()
    keys = [entry["key"] for entry in entries]
    assert keys == sorted(keys)
    assert len(entries) == 2
    assert all(_fake_sk() not in key for key in keys)
    assert any(key.startswith("secret-") and REDACTED_TOKEN in key for key in keys)

    assert memory.delete("notes") is True
    assert memory.delete("notes") is False
    assert memory.get("notes") is None
    memory.set("kept", {"note": "value"})
    memory.clear()
    assert memory.list_entries() == []
    assert memory.to_tail_injection() == ""


def test_working_memory_deep_isolation_and_cross_instance_snapshot() -> None:
    memory = WorkingMemory(redactor=_redactor())
    payload = {"items": ["original"], "meta": {"count": 1}}
    memory.set("draft", payload)
    payload["items"].append("mutated-outside")
    assert memory.get("draft")["items"] == ["original"]
    fetched = memory.get("draft")
    fetched["items"].append("mutated-fetch")
    assert memory.get("draft")["items"] == ["original"]

    snapshot = memory.snapshot_state()
    memory.set("draft", {"items": ["changed"]})
    memory.set("extra", 1)
    assert snapshot["entries"][0]["key"] == "draft"
    assert snapshot["entries"][0]["value"]["items"] == ["original"]

    restored = WorkingMemory(redactor=_redactor())
    restored.set("stale", "remove-me")
    restored.restore_state(snapshot)
    assert restored.get("stale") is None
    assert restored.get("draft") == {"items": ["original"], "meta": {"count": 1}}

    other = WorkingMemory(redactor=_redactor())
    other.restore_state(copy.deepcopy(snapshot))
    other.get("draft")["meta"]["count"] = 99
    assert restored.get("draft")["meta"]["count"] == 1

    roundtrip = copy.deepcopy(snapshot)
    third = WorkingMemory(redactor=_redactor())
    third.restore_state(roundtrip)
    assert third.get("draft") == {"items": ["original"], "meta": {"count": 1}}

    snapshot["entries"][0]["value"]["items"].append("mutated-snapshot")
    assert memory.get("draft")["items"] == ["changed"]


def test_working_memory_rejects_invalid_snapshots() -> None:
    memory = WorkingMemory(redactor=_redactor())
    memory.set("k", {"v": 1})
    snapshot = memory.snapshot_state()

    bad_checksum = copy.deepcopy(snapshot)
    bad_checksum["state_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        memory.restore_state(bad_checksum)

    raw_value = {
        "entries": [{"key": "k", "value": {"v": 2}}],
        "state_sha256": snapshot["state_sha256"],
    }
    with pytest.raises(ValueError):
        memory.restore_state(raw_value)

    with pytest.raises(ValueError):
        memory.restore_state({"entries": [], "state_sha256": "deadbeef", "extra": True})
    with pytest.raises(ValueError):
        memory.restore_state(
            {
                "entries": [{"key": "k", "value": 1, "extra": 2}],
                "state_sha256": snapshot["state_sha256"],
            }
        )
    with pytest.raises(ValueError):
        memory.restore_state("not-a-snapshot")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        memory.set("bad-json", {"value": float("nan")})
    assert memory.get("k") == {"v": 1}


def test_semantic_policy_store_is_read_only_versioned_and_searchable() -> None:
    store = SemanticPolicyStore(_docs(), kb_version="2026.12")
    assert store.kb_version == "2026.12"
    assert len(store.sha256) == 64
    assert all(isinstance(doc, SemanticDocument) for doc in store.documents)
    assert isinstance(store.documents, tuple)

    reversed_store = SemanticPolicyStore(list(reversed(_docs())), kb_version="2026.12")
    assert reversed_store.sha256 == store.sha256
    assert SemanticPolicyStore(_docs(), kb_version="2026.11").sha256 != store.sha256
    changed = []
    for doc in _docs():
        changed.append(
            doc.model_copy(update={"content": doc.content + " Updated."})
            if doc.doc_id == "refund-policy"
            else doc
        )
    assert SemanticPolicyStore(changed, kb_version="2026.12").sha256 != store.sha256

    docs = store.query("refund policy", top_k=2)
    assert [doc.doc_id for doc in docs] == ["refund-policy", "refund-fraud"]
    assert store.query("", top_k=3) == []
    assert store.query("nonexistent-term", top_k=3) == []
    assert "refund-policy" in [doc.doc_id for doc in store.query("refund", top_k=5)]
    with pytest.raises(ValueError):
        store.query("refund", top_k=0)

    doc = store.documents[0]
    with pytest.raises(ValidationError):
        doc.content = "tampered"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        doc.tags.append("tampered")  # type: ignore[union-attr]
    with pytest.raises(PermissionError):
        store.kb_version = "tampered"  # type: ignore[misc]
    with pytest.raises(PermissionError):
        del store.sha256  # type: ignore[misc]
    with pytest.raises(PermissionError):
        store.add_document(doc)
    with pytest.raises(PermissionError):
        store.replace_document("refund-policy", doc)
    with pytest.raises(PermissionError):
        store.remove_document("refund-policy")
    with pytest.raises(PermissionError):
        store.clear()
    with pytest.raises(ValueError):
        SemanticPolicyStore(_docs() + [_docs()[0]], kb_version="v1")


def test_clean_room_blocks_all_procedural_writes_and_reads() -> None:
    manager = MemoryManager(
        MemoryPolicySpec(isolation_mode="clean_room", enable_l3_procedural=True),
        redactor=_redactor(),
    )
    assert isinstance(manager.policy.isolation_mode, str)
    assert MemoryIsolationMode is not None
    snapshot_before = manager.snapshot_state()
    with pytest.raises(MemoryContaminationError):
        manager.record_procedural(task_id="train-1", split="train", content="remember this lesson")
    with pytest.raises(MemoryContaminationError):
        manager.query_procedural("train-1")
    assert manager.procedural_memory.list_entries() == []
    assert manager.snapshot_state() == snapshot_before
    assert list(snapshot_before.procedural["entries"]) == []

    preloaded = ProceduralMemory(redactor=_redactor())
    preloaded.record(task_id="train-1", split="train", content="should not load")
    with pytest.raises(MemoryContaminationError):
        MemoryManager(
            MemoryPolicySpec(isolation_mode="clean_room"),
            procedural_memory=preloaded,
            redactor=_redactor(),
        )


def test_clean_room_dynamic_block_and_snapshot_restore() -> None:
    manager = MemoryManager(
        MemoryPolicySpec(isolation_mode="clean_room", enable_l2_semantic=True),
        semantic_store=SemanticPolicyStore(_docs(), kb_version="kb-1"),
        redactor=_redactor(),
    )
    manager.working_memory.set("note", {"token": _fake_sk(), "step": 2})
    block = manager.render_dynamic_memory_block(query="refund policy")
    assert "[working_memory]" in block
    assert "[semantic_policy]" in block
    assert "refund-policy" in block
    assert "[procedural_memory]" not in block
    assert _fake_sk() not in block

    snapshot = manager.snapshot_state()
    assert isinstance(snapshot, MemorySnapshot)
    assert snapshot.isolation_mode == "clean_room"
    assert snapshot.semantic_kb_version == "kb-1"
    restored = MemoryManager(
        MemoryPolicySpec(isolation_mode="clean_room", enable_l2_semantic=True),
        semantic_store=SemanticPolicyStore(_docs(), kb_version="kb-1"),
        redactor=_redactor(),
    )
    restored.restore_state(snapshot.model_dump(mode="json"))
    assert restored.working_memory.get("note") == {
        "token": REDACTED_TOKEN,
        "step": 2,
    }
    assert restored.render_dynamic_memory_block() == manager.render_dynamic_memory_block(query=None)


def test_continual_ablation_rejects_split_overlap() -> None:
    policy = MemoryPolicySpec(isolation_mode="continual_ablation", enable_l3_procedural=True)
    with pytest.raises(MemorySplitOverlapError) as excinfo:
        MemoryManager(
            policy,
            train_task_ids=("task-1", "task-2"),
            eval_task_ids=("task-2", "task-3"),
            redactor=_redactor(),
        )
    assert isinstance(excinfo.value, MemoryContaminationError)


def test_continual_ablation_train_write_eval_read_and_redaction() -> None:
    policy = MemoryPolicySpec(isolation_mode="continual_ablation", enable_l3_procedural=True)
    manager = MemoryManager(
        policy,
        train_task_ids=("train-1", "train-2"),
        eval_task_ids=("eval-1",),
        redactor=_redactor(),
    )
    entry = manager.record_procedural(
        task_id="train-1",
        split="train",
        content={"lesson": f"handle {_fake_sk()} carefully", "retries": 2},
        tags=["refund", _fake_sk()],
    )
    assert isinstance(entry, ProceduralEntry)
    assert _fake_sk() not in str(entry.content)
    assert "handle" in str(entry.content)
    assert _fake_sk() not in " ".join(entry.tags)
    assert manager.procedural_memory.list_entries()[0].task_id == "train-1"

    for bad_task, bad_split in (
        ("eval-1", "train"),
        ("train-1", "eval"),
        ("unknown", "train"),
    ):
        before = len(manager.procedural_memory.list_entries())
        with pytest.raises(MemoryContaminationError):
            manager.record_procedural(task_id=bad_task, split=bad_split, content="must not persist")
        assert len(manager.procedural_memory.list_entries()) == before

    eval_reads = manager.query_procedural("eval-1", text="carefully")
    assert [item.entry_id for item in eval_reads] == [entry.entry_id]
    assert manager.query_procedural("train-2", limit=1)[0].entry_id == entry.entry_id
    with pytest.raises(MemoryContaminationError):
        manager.query_procedural("unknown-task")

    block = manager.render_dynamic_memory_block(task_id="eval-1", query="carefully")
    assert "[procedural_memory]" in block
    assert "train-1" in block
    assert _fake_sk() not in block


def test_continual_ablation_snapshot_cross_instance_and_validation() -> None:
    policy = MemoryPolicySpec(isolation_mode="continual_ablation", enable_l3_procedural=True)
    manager = MemoryManager(
        policy,
        train_task_ids=["train-1", "train-2"],
        eval_task_ids=["eval-1"],
        redactor=_redactor(),
    )
    manager.working_memory.set("scratch", {"token": _fake_sk()})
    entry = manager.record_procedural(
        task_id="train-2", split="train", content=f"secret {_fake_sk()} lesson"
    )
    snapshot = manager.snapshot_state()
    roundtrip = snapshot.model_dump(mode="json")

    restored = MemoryManager(
        MemoryPolicySpec(isolation_mode="continual_ablation", enable_l3_procedural=True),
        train_task_ids=("train-1", "train-2"),
        eval_task_ids=("eval-1",),
        redactor=_redactor(),
    )
    restored.restore_state(roundtrip)
    assert restored.working_memory.get("scratch") == {"token": REDACTED_TOKEN}
    entries = restored.query_procedural("eval-1")
    assert [item.entry_id for item in entries] == [entry.entry_id]
    assert _fake_sk() not in str(entries[0].content)

    manager.working_memory.clear()
    manager.record_procedural(task_id="train-1", split="train", content="extra")
    third = MemoryManager(
        policy,
        train_task_ids=("train-1", "train-2"),
        eval_task_ids=("eval-1",),
        redactor=_redactor(),
    )
    third.restore_state(snapshot)
    assert third.working_memory.get("scratch") == {"token": REDACTED_TOKEN}
    assert len(third.query_procedural("train-1")) == 1

    with pytest.raises(ValueError):
        restored.restore_state(
            MemoryManager(
                MemoryPolicySpec(isolation_mode="clean_room"),
                redactor=_redactor(),
            ).snapshot_state()
        )
    mismatch_split = MemoryManager(
        policy,
        train_task_ids=("train-1",),
        eval_task_ids=("eval-1",),
        redactor=_redactor(),
    )
    with pytest.raises(ValueError):
        mismatch_split.restore_state(snapshot)

    # Tampered payload/checksum and eval-provenance injection must be rejected.
    tampered = snapshot.model_dump(mode="json")
    tampered["working"]["entries"][0]["value"]["token"] = "tampered"
    with pytest.raises(ValidationError):
        restored.restore_state(tampered)

    eval_entry = {
        "entry_id": "eval-leak",
        "task_id": "eval-1",
        "split": "train",
        "content": "leaked",
        "tags": [],
    }
    procedural_payload = [
        {
            "entry_id": entry.entry_id,
            "task_id": entry.task_id,
            "split": entry.split,
            "content": entry.content,
            "tags": list(entry.tags),
        }
    ]
    bad_proc_state = {
        "entries": [procedural_payload[0], eval_entry],
        "state_sha256": hashlib.sha256(
            canonical_json(procedural_payload + [eval_entry]).encode("utf-8")
        ).hexdigest(),
    }
    tampered_provenance = {
        **snapshot.model_dump(mode="json"),
        "procedural": bad_proc_state,
    }
    tampered_provenance["state_sha256"] = hashlib.sha256(
        canonical_json(
            {k: v for k, v in tampered_provenance.items() if k != "state_sha256"}
        ).encode("utf-8")
    ).hexdigest()
    with pytest.raises(ValueError):
        manager.restore_state(tampered_provenance)
    with pytest.raises(ValueError):
        manager.restore_state({"schema_version": "2", "state_sha256": "x"})
