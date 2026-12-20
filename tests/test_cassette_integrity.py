"""T-004 contract tests: cassette replica integrity and read-only SQLite access."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from _support import _active_trajectory, _simple_payload
from agent_eval_workbench.sandbox import (
    CassetteIntegrityError,
    CassetteReadOnlyError,
    CassetteStore,
)
from agent_eval_workbench.sandbox.cassette_common import canonical_text, sha256_text
from agent_eval_workbench.sandbox.cassette_sqlite import _connect_readonly
from agent_eval_workbench.schemas import EvalBundle


def test_sqlite_read_only_store_never_writes_and_uses_ro_connection(tmp_path: Path) -> None:
    db_path = tmp_path / "readonly.sqlite3"
    writer = CassetteStore.sqlite_store(db_path)
    bundle = EvalBundle(
        trajectories=[_active_trajectory()],
        snapshots={"ckpt://retail-002/0": {"step": 0}},
    )
    address = writer.put(bundle)
    before = db_path.read_bytes()

    reader = CassetteStore.sqlite_store(db_path, read_only=True)
    assert reader.exists(address) is True
    assert reader.list_ids() == [address]
    assert reader.get(address)["bundle_id"] == address
    assert reader.get_model(address).bundle_id == address
    assert reader.verify_integrity(address) is True
    assert reader.verify_bundle(address) is True
    assert reader.verify(address) is True
    assert reader.verify_all() == [address]
    assert db_path.read_bytes() == before

    with pytest.raises(CassetteReadOnlyError):
        reader.put(bundle)
    with pytest.raises(CassetteReadOnlyError):
        reader.delete(address)
    assert db_path.read_bytes() == before

    with closing(_connect_readonly(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM bundles").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM bundles")
    assert db_path.read_bytes() == before


def test_dual_backend_missing_json_replica_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "missing-json"
    store = CassetteStore.dual_store(root)
    cassette_id = store.put(_simple_payload())
    (root / f"{cassette_id}.eval.json").unlink()

    assert store.verify_integrity(cassette_id) is False
    with pytest.raises(CassetteIntegrityError, match="missing JSON replica"):
        store.get(cassette_id)
    with pytest.raises(CassetteIntegrityError, match=cassette_id):
        store.verify_all()


def test_dual_backend_missing_sqlite_replica_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "missing-sqlite"
    store = CassetteStore.dual_store(root)
    cassette_id = store.put(_simple_payload())
    (root / "cassette.sqlite3").unlink()

    assert store.verify_integrity(cassette_id) is False
    with pytest.raises(CassetteIntegrityError, match="missing SQLite replica"):
        store.get(cassette_id)
    with pytest.raises(CassetteIntegrityError, match=cassette_id):
        store.verify_all()


def test_dual_backend_sqlite_replica_tamper_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "sqlite-tamper"
    store = CassetteStore.dual_store(root)
    cassette_id = store.put(_simple_payload())
    with sqlite3.connect(root / "cassette.sqlite3") as conn:
        conn.execute(
            "UPDATE bundles SET payload = ? WHERE bundle_id = ?",
            ('{"task_id":"tampered"}', cassette_id),
        )

    assert store.verify_integrity(cassette_id) is False
    with pytest.raises(CassetteIntegrityError):
        store.get(cassette_id)
    with pytest.raises(CassetteIntegrityError):
        store.verify_all()


def test_dual_backend_disagreeing_replicas_raise_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CassetteStore.dual_store(tmp_path)
    cassette_id = store.put(_simple_payload())
    monkeypatch.setattr(store, "_read_json", lambda key, *, required: {"task_id": "json"})
    monkeypatch.setattr(store, "_read_sqlite", lambda key, *, required: {"task_id": "sqlite"})

    with pytest.raises(CassetteIntegrityError, match="JSON and SQLite copies disagree"):
        store.get(cassette_id)


@pytest.mark.parametrize("alias", ["trajectories", "traces", "trajectory_irs"])
def test_get_model_and_verify_bundle_share_validation_for_stored_corruption(
    tmp_path: Path, alias: str
) -> None:
    store = CassetteStore.json_store(tmp_path)
    body = {alias: "not-a-list"}
    key = sha256_text(canonical_text(body))
    corrupted = {**body, "bundle_id": key}
    (tmp_path / f"{key}.eval.json").write_text(canonical_text(corrupted), encoding="utf-8")

    assert store.verify_integrity(key) is True
    assert store.verify_bundle(key) is False
    with pytest.raises(CassetteIntegrityError, match="Stored payload is not a valid EvalBundle"):
        store.get_model(key)
    with pytest.raises(CassetteIntegrityError, match="Stored payload is not a valid EvalBundle"):
        store.get(key)
