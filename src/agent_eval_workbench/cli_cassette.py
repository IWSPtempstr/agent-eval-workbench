"""Offline cassette loading and HTTP request/response matching for the CLI."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_eval_workbench.cli_common import CLIConfigError, parse_json_document
from agent_eval_workbench.sandbox.cassette import CassetteStore
from agent_eval_workbench.sandbox.cassette_common import looks_like_bundle
from agent_eval_workbench.schemas.primitives import canonical_json

_TRAJ_ALIASES = ("trajectories", "traces", "trajectory_irs")
_REQUEST_KEYS = ("request", "payload", "request_payload", "input")
_RESPONSE_KEYS = ("response", "outcome", "body", "result", "reply")
_DIGEST_KEYS = ("payload_digest", "request_sha256", "request_digest", "digest")


@dataclass
class CassetteSource:
    path: Path
    bundles: list[dict[str, Any]] = field(default_factory=list)
    exchanges: list[dict[str, Any]] = field(default_factory=list)
    wildcard_responses: list[Any] = field(default_factory=list)
    raw_documents: list[Any] = field(default_factory=list)


def _looks_bundle_doc(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if looks_like_bundle(value):
        return True
    if "runs" in value and isinstance(value.get("runs"), (list, tuple)):
        return any(
            isinstance(item, Mapping)
            and any(key in item for key in ("trajectory", "trace", "trajectory_ir"))
            for item in value["runs"]
        )
    return False


def _looks_like_response(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return any(
        key in value
        for key in ("choices", "content", "tool_calls", "reasoning_content", "usage", "error")
    )


def _normalize_exchange(item: Mapping[str, Any]) -> dict[str, Any] | None:
    data = {str(key): value for key, value in item.items()}
    request: Any = None
    for key in _REQUEST_KEYS:
        if key in data:
            request = data[key]
            break
    response: Any = None
    for key in _RESPONSE_KEYS:
        if key in data and data[key] is not None:
            response = data[key]
            break
    digest: str | None = None
    for key in _DIGEST_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            digest = value.strip()
            break
    if (
        isinstance(request, str)
        and len(request) >= 16
        and all(ch in "0123456789abcdefABCDEF" for ch in request.replace("sha256:", ""))
    ):
        digest = request.replace("sha256:", "")
        request = None
    if response is None and _looks_like_response(data):
        response = {
            key: value
            for key, value in data.items()
            if key not in _REQUEST_KEYS and key not in _DIGEST_KEYS
        }
    if response is None and request is None and digest is None:
        return None
    return {"request": request, "response": response, "digest": digest}


def _normalize_document(doc: Any, source: CassetteSource) -> None:
    if isinstance(doc, (list, tuple)):
        for item in doc:
            _normalize_document(item, source)
        return
    if not isinstance(doc, Mapping):
        return
    source.raw_documents.append(doc)
    if _looks_bundle_doc(doc):
        source.bundles.append({str(key): value for key, value in doc.items()})
        return
    container_keys = (
        "exchanges",
        "requests",
        "records",
        "cassette",
        "recordings",
        "calls",
        "transcripts",
        "pairs",
    )
    for key in container_keys:
        if key in doc and isinstance(doc[key], (list, tuple)):
            entries = doc[key]
            responses = doc.get("responses")
            paired = key == "requests" and isinstance(responses, (list, tuple))
            if paired:
                for entry, response in zip(entries, responses, strict=False):
                    if isinstance(entry, Mapping):
                        normalized = _normalize_exchange({**entry, "response": response})
                        if normalized is not None:
                            source.exchanges.append(normalized)
            else:
                for entry in entries:
                    if isinstance(entry, Mapping):
                        normalized = _normalize_exchange(entry)
                        if normalized is not None:
                            source.exchanges.append(normalized)
            return
    if "responses" in doc and isinstance(doc.get("responses"), (list, tuple)):
        for response in doc["responses"]:
            source.wildcard_responses.append(response)
        return
    exchange = _normalize_exchange(doc)
    if exchange is not None:
        if exchange["request"] is None and exchange["digest"] is None:
            source.wildcard_responses.append(exchange["response"])
        else:
            source.exchanges.append(exchange)
        return
    # Digest-keyed mapping: {"<sha256>": {...response...}, ...}
    if doc and all(
        isinstance(key, str)
        and len(key) >= 16
        and all(ch in "0123456789abcdefABCDEF" for ch in key.replace("sha256:", ""))
        for key in doc
    ):
        for key, value in doc.items():
            source.exchanges.append(
                {
                    "request": None,
                    "response": value,
                    "digest": key.replace("sha256:", ""),
                }
            )
        return
    if _looks_like_response(doc):
        source.wildcard_responses.append(doc)


def _load_from_store(root: Path, source: CassetteSource) -> None:
    sqlite_exists = (root / "cassette.sqlite3").exists()
    json_exists = any(item.name.endswith(".eval.json") for item in root.glob("*.eval.json"))
    backend = "both" if sqlite_exists and json_exists else "sqlite" if sqlite_exists else "json"
    store = CassetteStore(root, backend=backend, read_only=True)
    for key in store.list_ids():
        try:
            data = store.get(key)
        except Exception as exc:  # noqa: BLE001 - integrity failures become mismatch upstream
            raise CLIConfigError(f"cassette store entry {key} failed verification: {exc}") from exc
        _normalize_document(data, source)


def load_cassette_source(path: str | Path) -> CassetteSource:
    """Load a bundle cassette file/directory or HTTP request/response recording."""

    candidate = Path(path)
    source = CassetteSource(path=candidate)
    if not candidate.exists():
        raise CLIConfigError(f"cassette path not found: {candidate}")
    if candidate.is_dir():
        has_store_files = (candidate / "cassette.sqlite3").exists() or any(
            item.name.endswith(".eval.json") for item in candidate.glob("*.eval.json")
        )
        if has_store_files:
            _load_from_store(candidate, source)
        else:
            files = sorted(
                item
                for item in candidate.iterdir()
                if item.is_file()
                and item.suffix.lower() in {".json", ".jsonl"}
                and not item.name.startswith(".")
            )
            if not files:
                raise CLIConfigError(f"cassette directory contains no cassette files: {candidate}")
            for file_item in files:
                _normalize_document(parse_json_document(file_item), source)
    else:
        document = parse_json_document(candidate)
        if _looks_bundle_doc(document):
            source.bundles.append(document)
        else:
            _normalize_document(document, source)
    return source


def _payload_digests(payload: Any) -> tuple[str, str]:
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return digest, digest[:16]


def _request_matches(expected: Any, payload: Mapping[str, Any]) -> bool:
    if expected is None:
        return True
    if isinstance(expected, (list, tuple)):
        expected = {"messages": list(expected)}
    if not isinstance(expected, Mapping):
        return False
    for key in ("model", "messages"):
        if key in expected:
            if key not in payload:
                return False
            if canonical_json(expected[key]) != canonical_json(payload[key]):
                return False
    for key, value in expected.items():
        if key in ("model", "messages", "stream"):
            continue
        if key not in payload:
            if key in ("metadata", "extra_body"):
                continue
            return False
        if canonical_json(value) != canonical_json(payload[key]):
            return False
    return True


def _matches_exchange(entry: Mapping[str, Any], payload: Mapping[str, Any]) -> bool:
    digest = entry.get("digest")
    if digest is not None:
        full, short = _payload_digests(payload)
        token = str(digest).strip().replace("sha256:", "")
        if token == full or token == short or full.startswith(token):
            return True
        if entry.get("request") is None:
            return False
    request = entry.get("request")
    if request is None:
        return digest is None
    return _request_matches(request, payload)


class CassetteResponder:
    """Deterministic responder matching recorded exchanges against gateway payloads."""

    def __init__(self, source: CassetteSource) -> None:
        self.source = source
        self._used: set[int] = set()
        self._wildcard_cursor = 0

    def __call__(self, payload: Mapping[str, Any]) -> Any:
        for index, entry in enumerate(self.source.exchanges):
            if index in self._used:
                continue
            if _matches_exchange(entry, payload):
                self._used.add(index)
                return entry.get("response")
        for entry in self.source.exchanges:
            if _matches_exchange(entry, payload):
                return entry.get("response")
        if self.source.wildcard_responses:
            idx = min(self._wildcard_cursor, len(self.source.wildcard_responses) - 1)
            self._wildcard_cursor += 1
            return self.source.wildcard_responses[idx]
        return None


def make_cassette_responder(source: CassetteSource) -> CassetteResponder:
    return CassetteResponder(source)


def bundle_cli_metadata(document: Any) -> dict[str, Any]:
    """Read CLI recording metadata stored on a cassette bundle."""

    if not isinstance(document, Mapping):
        return {}
    execution = document.get("execution_metadata")
    if isinstance(execution, Mapping):
        cli_meta = execution.get("cli")
        if isinstance(cli_meta, Mapping):
            return {str(key): value for key, value in cli_meta.items()}
        if any(key in execution for key in ("benchmark", "adapter", "input_sha256")):
            return {str(key): value for key, value in execution.items()}
    cli_meta = document.get("cli")
    return (
        {str(key): value for key, value in cli_meta.items()}
        if isinstance(cli_meta, Mapping)
        else {}
    )


def bundle_trajectory_signature(document: Any) -> list[dict[str, Any]]:
    """Extract trace/task identifiers used to validate cassette replay alignment."""

    if not isinstance(document, Mapping):
        return []
    trajectories = None
    for key in _TRAJ_ALIASES:
        if isinstance(document.get(key), (list, tuple)):
            trajectories = document[key]
            break
    if trajectories is None and isinstance(document.get("runs"), (list, tuple)):
        trajectories = []
        for run in document["runs"]:
            if isinstance(run, Mapping):
                traj = run.get("trajectory") or run.get("trace") or run.get("trajectory_ir")
                if isinstance(traj, Mapping):
                    trajectories.append(traj)
    if not isinstance(trajectories, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for item in trajectories:
        if not isinstance(item, Mapping):
            continue
        out.append(
            {
                "trace_id": item.get("trace_id"),
                "task_id": item.get("task_id"),
                "trial_index": item.get("trial_index", 0),
            }
        )
    return out


def bundle_subset(document: Any) -> dict[str, Any]:
    """Canonical EvalBundle-shaped subset used for cassette equivalence checks."""

    if not isinstance(document, Mapping):
        return {}
    keys = (
        "trajectories",
        "traces",
        "trajectory_irs",
        "snapshots",
        "state_snapshots",
        "cassette",
        "artifacts",
        "execution_metadata",
    )
    subset = {key: document[key] for key in keys if key in document}
    if "runs" in document and "trajectories" not in subset:
        subset["runs"] = document["runs"]
    return subset
