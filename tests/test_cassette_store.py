"""T-004 contract tests: CassetteStore immutable storage and bundle validation."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from _support import (
    _active_trajectory,
    _fake_sk,
    _passive_trajectory,
    _simple_payload,
)
from agent_eval_workbench.sandbox import (
    CassetteImmutableError,
    CassetteIntegrityError,
    CassetteNotFoundError,
    CassetteReadOnlyError,
    CassetteStore,
    compute_cassette_id,
)
from agent_eval_workbench.schemas import EvalBundle, canonical_json
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor


def test_json_cassette_put_get_list_and_immutability(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path, backend="json")
    payload = _simple_payload()
    expected_id = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    cassette_id = store.put(payload)
    assert cassette_id == expected_id
    assert compute_cassette_id(payload) == expected_id

    path = tmp_path / f"{expected_id}.eval.json"
    assert path.is_file()
    assert (path.stat().st_mode & 0o777) == 0o444
    assert store.exists(cassette_id)
    assert cassette_id in store
    assert store.list_ids() == [expected_id]
    assert len(store) == 1
    assert list(store) == [expected_id]
    assert store.get(cassette_id) == payload
    assert store.get(path) == payload
    assert store.get(f"sha256:{expected_id}") == payload

    # Re-writing identical immutable content is a no-op.
    assert store.put(payload) == cassette_id

    with pytest.raises(CassetteReadOnlyError):
        store.delete(cassette_id)
    different_id = store.put({"different": True})
    assert different_id != cassette_id
    assert store.get(different_id) == {"different": True}

    readonly = CassetteStore(tmp_path, backend="json", read_only=True)
    with pytest.raises(CassetteReadOnlyError):
        readonly.put({"new": "payload"})
    assert readonly.get(cassette_id) == payload


def test_cassette_write_bad_explicit_key_rejected(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path / "store", backend="json")
    with pytest.raises(CassetteIntegrityError):
        store.put(_simple_payload(), key="0" * 64)
    assert store.list_ids() == []


@pytest.mark.parametrize("backend", ["json", "sqlite"])
def test_cassette_existing_key_with_different_content_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    target: Path = tmp_path / ("cassette.sqlite3" if backend == "sqlite" else "cassettes")
    store = CassetteStore(target, backend=backend)
    cassette_id = store.put(_simple_payload())
    monkeypatch.setattr(store, "_sanitize", lambda payload: ({"different": True}, cassette_id))
    with pytest.raises(CassetteImmutableError):
        store.put({"different": True})


def test_cassette_redacts_before_persisting_and_scan_clean(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path, backend="json", extra_literals=["literal-secret-" + "xyz123"])
    secret = _fake_sk()
    payload = {
        "messages": [{"role": "assistant", "content": "authorization=" + secret}],
        "env": "literal-secret-xyz123",
    }
    cassette_id = store.put(payload)
    content = (tmp_path / f"{cassette_id}.eval.json").read_text(encoding="utf-8")
    assert secret not in content
    assert "literal-secret-xyz123" not in content
    assert REDACTED_TOKEN in content
    redactor = SecretRedactor(extra_literals=["literal-secret-" + "xyz123"])
    redactor.assert_no_secrets(content, context="cassette-test")
    stored = store.get(cassette_id)
    assert secret not in stored["messages"][0]["content"]
    assert REDACTED_TOKEN in stored["messages"][0]["content"]


def test_json_cassette_tamper_is_detected(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path, backend="json")
    payload = _simple_payload()
    cassette_id = store.put(payload)
    path = tmp_path / f"{cassette_id}.eval.json"
    os.chmod(path, 0o644)
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["task_id"] = "tampered-task"
    path.write_text(canonical_json(tampered), encoding="utf-8")

    assert store.verify(cassette_id) is False
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)
    with pytest.raises(CassetteIntegrityError):
        store.verify_all()


def test_sqlite_cassette_put_get_and_tamper_detection(tmp_path: Path) -> None:
    db_path = tmp_path / "cassettes.sqlite3"
    store = CassetteStore(db_path)  # backend inferred from suffix
    assert store.backend == "sqlite"
    payload = _simple_payload()
    cassette_id = store.put(payload)
    assert store.exists(cassette_id)
    assert store.list_ids() == [cassette_id]
    assert store.get(cassette_id) == payload
    assert store.get_model is not None

    # Immutable rewrite is idempotent; missing ids raise not-found.
    assert store.put(payload) == cassette_id
    with pytest.raises(CassetteNotFoundError):
        store.get("1" * 64)

    tampered = copy.deepcopy(payload)
    tampered["task_id"] = "evil"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE bundles SET payload = ? WHERE bundle_id = ?",
            (canonical_json(tampered), cassette_id),
        )
    assert store.verify(cassette_id) is False
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)


def test_sqlite_cassette_metadata_tamper_detected(tmp_path: Path) -> None:
    store = CassetteStore.sqlite_store(tmp_path / "c.sqlite")
    cassette_id = store.put(_simple_payload())
    with sqlite3.connect(tmp_path / "c.sqlite") as conn:
        conn.execute(
            "UPDATE bundles SET content_hash = ? WHERE bundle_id = ?",
            ("0" * 64, cassette_id),
        )
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)


def test_dual_backend_json_and_sqlite_stay_consistent(tmp_path: Path) -> None:
    store = CassetteStore.dual_store(tmp_path)
    cassette_id = store.put(_simple_payload())
    assert (tmp_path / f"{cassette_id}.eval.json").is_file()
    assert (tmp_path / "cassette.sqlite3").is_file()
    assert store.get(cassette_id) == _simple_payload()
    assert store.list_ids() == [cassette_id]

    # Tampering only the JSON copy is detected on read.
    json_path = tmp_path / f"{cassette_id}.eval.json"
    os.chmod(json_path, 0o644)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["task_id"] = "divergent"
    json_path.write_text(canonical_json(data), encoding="utf-8")
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)


def test_eval_bundle_roundtrip_and_offline_read_via_cassette(tmp_path: Path) -> None:
    bundle = EvalBundle(
        trajectories=[_active_trajectory(), _passive_trajectory()],
        execution_metadata={"fingerprint": "abc"},
        snapshots={"ckpt://retail-002/0": {"step": 0}},
    )
    store = CassetteStore.json_store(tmp_path)
    address = store.put(bundle)
    assert address == bundle.bundle_id
    assert (tmp_path / f"{address}.eval.json").is_file()
    restored = store.get_model(address)
    assert isinstance(restored, EvalBundle)
    assert restored.bundle_id == bundle.bundle_id
    assert len(restored.trajectories) == 2
    assert restored.execution_metadata == {"fingerprint": "abc"}

    # Offline reopen (no write permission) recomputes and verifies content address.
    offline = CassetteStore.json_store(tmp_path, read_only=True)
    assert offline.verify_all() == [address]
    assert offline.get_model(address).bundle_id == address


# ---------------------------------------------------------------------------
# P1 regressions: plain JSON vs EvalBundle boundary, deep-copy, checkpoint refs
# ---------------------------------------------------------------------------


def test_plain_json_payload_is_not_treated_as_eval_bundle(tmp_path: Path) -> None:
    store = CassetteStore.json_store(tmp_path)
    payload = _simple_payload()
    cassette_id = store.put(payload)

    stored_text = (tmp_path / f"{cassette_id}.eval.json").read_text(encoding="utf-8")
    assert "bundle_id" not in json.loads(stored_text)
    assert store.get(cassette_id) == payload
    assert store.verify_integrity(cassette_id) is True
    assert store.verify(cassette_id) is True
    assert store.verify_bundle(cassette_id) is False
    with pytest.raises(CassetteIntegrityError, match="Stored payload is not a valid EvalBundle"):
        store.get_model(cassette_id)


@pytest.mark.parametrize(
    ("payload", "needle"),
    [
        (
            {"trajectories": "not-a-list", "bundle_id": "0" * 64},
            "Invalid EvalBundle payload rejected before persistence",
        ),
        (
            {"trajectories": "not-a-list"},
            "Stored payload is not a valid EvalBundle",
        ),
    ],
)
def test_malformed_eval_bundle_rejected_before_persistence(
    tmp_path: Path, payload: dict[str, object], needle: str
) -> None:
    store = CassetteStore.json_store(tmp_path)
    with pytest.raises(CassetteIntegrityError, match=needle):
        store.put(payload)
    assert store.list_ids() == []
    assert list(tmp_path.iterdir()) == []


def test_cassette_get_returns_deep_copy_of_stored_payload(tmp_path: Path) -> None:
    store = CassetteStore.json_store(tmp_path)
    payload = _simple_payload()
    cassette_id = store.put(payload)

    first = store.get(cassette_id)
    first["steps"][0]["content"] = "mutated-in-memory"
    first["tool_outputs"]["get_order"]["status"] = "tampered"
    assert store.get(cassette_id) == payload
    assert payload["steps"][0]["content"] == "hello"


def test_checkpoint_refs_enforced_by_cassette_before_persistence(tmp_path: Path) -> None:
    bundle = EvalBundle(trajectories=[_active_trajectory()])
    missing_index = CassetteStore.json_store(tmp_path / "missing")
    with pytest.raises(CassetteIntegrityError, match="Missing checkpoint_ref entries"):
        missing_index.put(bundle)
    assert missing_index.list_ids() == []
    assert not (tmp_path / "missing").exists()

    custom_index = CassetteStore.json_store(
        tmp_path / "custom", checkpoint_index={"ckpt://retail-002/0": {"step": 0}}
    )
    address = custom_index.put(bundle)
    assert custom_index.verify_bundle(address) is True
    assert custom_index.get_model(address).bundle_id == bundle.bundle_id

    wrong_index = CassetteStore.json_store(
        tmp_path / "wrong", checkpoint_index={"ckpt://other": {"step": 0}}
    )
    with pytest.raises(
        CassetteIntegrityError,
        match="Missing checkpoint_ref entries in checkpoint store: ckpt://retail-002/0",
    ):
        wrong_index.put(bundle)
    assert wrong_index.list_ids() == []


# ---------------------------------------------------------------------------
# F-01 / F-06 regressions: aliases, normalized addressing, get_model parity
# ---------------------------------------------------------------------------


def _bundle_payload(trajectory_key: str = "trajectories") -> dict[str, object]:
    ref = _active_trajectory().checkpoint_refs[0]
    return {
        trajectory_key: [_active_trajectory().model_dump(mode="json")],
        "snapshots": {ref: {"step": 0}},
        "execution_metadata": {"source": "test"},
    }


def test_f06_dict_and_model_payloads_share_content_address(tmp_path: Path) -> None:
    payload = _bundle_payload()
    model = EvalBundle.model_validate(payload)
    dict_store = CassetteStore.json_store(tmp_path / "dict")
    model_store = CassetteStore.json_store(tmp_path / "model")

    assert dict_store.put(payload) == model.bundle_id
    assert model_store.put(model) == model.bundle_id

    with_explicit_id = {**payload, "bundle_id": model.bundle_id}
    explicit_store = CassetteStore.json_store(tmp_path / "explicit")
    assert explicit_store.put(with_explicit_id) == model.bundle_id

    restored = dict_store.get_model(model.bundle_id)
    assert restored == model
    assert dict_store.verify_bundle(model.bundle_id) is True


@pytest.mark.parametrize("alias", ["traces", "trajectory_irs"])
def test_cassette_recognizes_all_eval_bundle_trajectory_aliases(tmp_path: Path, alias: str) -> None:
    aliased = _bundle_payload(alias)
    canonical = _bundle_payload("trajectories")
    expected_id = EvalBundle.model_validate(aliased).bundle_id

    alias_store = CassetteStore.json_store(tmp_path / "alias")
    canonical_store = CassetteStore.json_store(tmp_path / "canonical")
    assert alias_store.put(aliased) == expected_id
    assert canonical_store.put(canonical) == expected_id
    restored = alias_store.get_model(expected_id)
    assert len(restored.trajectories) == 1

    broken_store = CassetteStore.json_store(tmp_path / f"broken-{alias}")
    with pytest.raises(CassetteIntegrityError, match="Stored payload is not a valid EvalBundle"):
        broken_store.put({alias: "not-a-list"})
    assert broken_store.list_ids() == []


def test_f06_explicit_stale_bundle_id_and_null_snapshots_rejected(tmp_path: Path) -> None:
    payload = _bundle_payload()
    model = EvalBundle.model_validate(payload)
    stale = {**payload, "bundle_id": model.bundle_id, "execution_metadata": {"source": "changed"}}
    stale_store = CassetteStore.json_store(tmp_path / "stale")
    with pytest.raises(
        CassetteIntegrityError, match="Invalid EvalBundle payload rejected before persistence"
    ):
        stale_store.put(stale)
    assert stale_store.list_ids() == []
    assert not (tmp_path / "stale").exists()

    ref = _active_trajectory().checkpoint_refs[0]
    null_snapshots = {**payload, "snapshots": {ref: None}}
    null_store = CassetteStore.json_store(tmp_path / "null")
    with pytest.raises(CassetteIntegrityError, match="Stored payload is not a valid EvalBundle"):
        null_store.put(null_snapshots)
    assert null_store.list_ids() == []


def test_get_model_asserts_restored_bundle_id_matches_storage_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CassetteStore.json_store(tmp_path)
    bundle = EvalBundle(
        trajectories=[_active_trajectory()],
        snapshots={"ckpt://retail-002/0": {"step": 0}},
    )
    address = store.put(bundle)
    drifted = bundle.model_copy(update={"bundle_id": "0" * 64})
    monkeypatch.setattr(store, "_validate_bundle_mapping", lambda data: drifted)

    with pytest.raises(CassetteIntegrityError, match="bundle_id does not match its storage key"):
        store.get_model(address)
