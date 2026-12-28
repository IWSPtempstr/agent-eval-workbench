"""Strict full-request cassette responder for promotion verification."""

from __future__ import annotations

import copy
import hashlib
import re
from collections.abc import Callable, Mapping
from typing import Any

from agent_eval_workbench.gateway import CassetteMismatchError
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.storage.cassette_source import CassetteSource

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA_FIELDS = (
    "request_sha256",
    "full_final_request_sha256",
    "request_digest",
    "digest",
)


def _entry_sha(entry: Mapping[str, Any], payload_digest: str) -> str | None:
    for field in _SHA_FIELDS:
        value = entry.get(field)
        if isinstance(value, str) and value.strip():
            token = value.strip().lower().removeprefix("sha256:")
            if not _SHA_RE.match(token):
                return None
            return token if token == payload_digest else ""
    request = entry.get("request")
    if isinstance(request, Mapping):
        digest = hashlib.sha256(canonical_json(dict(request)).encode("utf-8")).hexdigest()
        return digest if digest == payload_digest else ""
    return None


def _role_matches(entry: Mapping[str, Any], arm: str, kind: str) -> bool:
    entry_arm = entry.get("arm")
    if entry_arm is not None and str(entry_arm) != arm:
        return False
    entry_kind = entry.get("kind", entry.get("call_role", entry.get("model_role")))
    if entry_kind is not None and str(entry_kind) != kind:
        return False
    role = entry.get("role")
    if not isinstance(role, str) or not role.strip():
        # Missing role only matches when arm+kind metadata was explicit.
        return entry_arm is not None and entry_kind is not None
    token = role.strip()
    if token in {f"{arm}.{kind}", f"{arm}_{kind}", f"{arm}:{kind}", f"{arm}-{kind}"}:
        return True
    if token == arm and (entry_kind is None or str(entry_kind) == kind):
        return True
    if token == kind and entry_arm is not None and str(entry_arm) == arm:
        return True
    return False


class StrictCassetteSession:
    """Exact (role, turn_index, occurrence_index, full_request_sha256) slot matcher."""

    def __init__(self, source: CassetteSource) -> None:
        self._entries: list[dict[str, Any]] = []
        self._used_keys: set[tuple[str, int, int, str, str]] = set()
        seen_keys: set[tuple[str, int, int, str, str]] = set()
        for raw in source.exchanges:
            entry = dict(raw)
            sha = None
            for field in _SHA_FIELDS:
                value = entry.get(field)
                if isinstance(value, str) and value.strip():
                    token = value.strip().lower().removeprefix("sha256:")
                    if _SHA_RE.match(token):
                        sha = token
                        break
            if sha is None and isinstance(entry.get("request"), Mapping):
                sha = hashlib.sha256(
                    canonical_json(dict(entry["request"])).encode("utf-8")
                ).hexdigest()
            if not isinstance(sha, str) or not _SHA_RE.match(sha):
                raise CassetteMismatchError(
                    "strict_cassette_invalid: entry requires full 64-char request_sha256"
                )
            role = str(entry.get("role") or "")
            turn_value = entry.get("turn_index", 1)
            occ_value = entry.get("occurrence_index", 0)
            if (
                isinstance(turn_value, bool)
                or not isinstance(turn_value, int)
                or isinstance(occ_value, bool)
                or not isinstance(occ_value, int)
            ):
                raise CassetteMismatchError(
                    "strict_cassette_invalid: turn_index/occurrence_index must be integers"
                )
            entry["_strict_sha"] = sha
            entry["_strict_turn"] = turn_value
            entry["_strict_occ"] = occ_value
            self._entries.append(entry)
            key_base = (
                str(entry.get("arm") or role),
                turn_value,
                occ_value,
                sha,
            )
            if (
                key_base in seen_keys
                and entry.get("kind") is None
                and entry.get("role") is not None
            ):
                raise CassetteMismatchError("strict_cassette_invalid: duplicate strict slot")
            seen_keys.add(key_base)
        if not self._entries:
            raise CassetteMismatchError("strict_cassette_invalid: no strict exchanges recorded")
        self._occurrence: dict[tuple[str, str, int, str], int] = {}

    def respond(
        self,
        arm: str,
        kind: str,
        payload: Mapping[str, Any],
        context: Mapping[str, Any] | None = None,
    ) -> Any:
        digest = hashlib.sha256(canonical_json(dict(payload)).encode("utf-8")).hexdigest()
        ctx = context or {}
        turn_raw = ctx.get("turn_index", 1)
        turn_index = turn_raw if isinstance(turn_raw, int) and not isinstance(turn_raw, bool) else 1
        counter_key = (arm, kind, turn_index, digest)
        occurrence = self._occurrence.get(counter_key, 0)
        if isinstance(ctx.get("occurrence_index"), int) and not isinstance(
            ctx.get("occurrence_index"), bool
        ):
            occurrence = int(ctx["occurrence_index"])
        else:
            self._occurrence[counter_key] = occurrence + 1
        matches = [
            entry
            for entry in self._entries
            if entry["_strict_sha"] == digest
            and entry["_strict_turn"] == turn_index
            and entry["_strict_occ"] == occurrence
            and _role_matches(entry, arm, kind)
        ]
        if not matches:
            raise CassetteMismatchError(
                "strict_cassette_mismatch: no exact slot for "
                f"role={arm}.{kind}, turn_index={turn_index}, "
                f"occurrence_index={occurrence}, request={digest[:16]}"
            )
        if len(matches) > 1:
            raise CassetteMismatchError("strict_cassette_mismatch: ambiguous exact slot match")
        entry = matches[0]
        used_key = (
            arm,
            kind,
            turn_index,
            occurrence,
            digest,
        )
        if used_key in self._used_keys or entry.get("_strict_used"):
            raise CassetteMismatchError("strict_cassette_mismatch: refused consumed slot reuse")
        response = entry.get("response")
        if response is None:
            raise CassetteMismatchError("strict_cassette_mismatch: slot has no response")
        entry["_strict_used"] = True
        self._used_keys.add(used_key)
        return copy.deepcopy(response)

    def responder(
        self,
        arm: str,
        kind: str,
        context_getter: Callable[[], Mapping[str, Any] | None],
    ) -> Callable[[dict[str, Any]], Any]:
        def _callback(payload: Mapping[str, Any]) -> Any:
            return self.respond(arm, kind, payload, context_getter())

        return _callback


def make_strict_cassette_responder(source: CassetteSource) -> StrictCassetteSession:
    return StrictCassetteSession(source)


__all__ = ["StrictCassetteSession", "make_strict_cassette_responder"]
