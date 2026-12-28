"""T-004 security guardrail tests: redaction, scanner, and cassette write gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_eval_workbench.security import (
    REDACTED_TOKEN,
    SecretLeakError,
    SecretRedactor,
    scan_paths_for_secrets,
)
from agent_eval_workbench.storage import CassetteStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_sk() -> str:
    return "s" + "k-" + "Q7w8E9r0T1y2U3i4"


def _fake_bearer() -> str:
    return "tok" + "enA1b2C3d4E5f6G7h8"


def _fake_inline() -> str:
    return "cred" + "entialZ9y8X7w6V5"


def test_literal_registration_respects_minimum_length_and_longest_first() -> None:
    short = "abc1234"
    long = "literal-long-" + "secret-value"
    prefix = "literal-long-" + "secret"
    redactor = SecretRedactor(
        extra_literals=[short, long, prefix],
        include_env=False,
    )
    # Sub-8-character literals are ignored entirely.
    assert redactor.redact_text("value " + short) == "value " + short
    assert redactor.contains_secret("value " + short) is False
    # Longer registered literal is replaced first so no residue remains.
    output = redactor.redact_text("carries " + long + " end")
    assert output == "carries " + REDACTED_TOKEN + " end"
    assert "secret-value" not in output
    assert redactor.contains_secret("value " + long) is True
    assert redactor.contains_secret("value " + short) is False

    exactly_eight = "abcd1234"
    redactor8 = SecretRedactor(extra_literals=[exactly_eight], include_env=False)
    assert redactor8.redact_text(exactly_eight) == REDACTED_TOKEN


def test_env_literal_registration_by_sensitive_suffix_only() -> None:
    fake_env = "{{SECRET_x1y2z3w4q5}}"
    harmless = "not-sensitive-environment-value"
    short_value = "short"
    env = {
        "OPENAI_" + "API_KEY": fake_env,
        "MY_SERVICE_" + "TOKEN": fake_env,
        "APP_" + "PASSWORD": fake_env,
        "SOME_" + "SECRET": fake_env,
        "HARMLESS": harmless,
        "TINY_" + "SECRET": short_value,
    }
    redactor = SecretRedactor(include_env=True, env=env)
    scrubbed = redactor.redact_text("env value " + fake_env + " and " + harmless)
    assert scrubbed == "env value " + REDACTED_TOKEN + " and " + harmless
    assert redactor.contains_secret("env value " + fake_env) is True
    assert redactor.contains_secret("env value " + harmless) is False
    assert redactor.contains_secret("tiny " + short_value) is False

    disabled = SecretRedactor(include_env=False, env=env)
    assert disabled.redact_text(fake_env) == fake_env
    assert disabled.contains_secret(fake_env) is False


def test_redact_text_scrubs_sk_bearer_and_inline_assignments() -> None:
    fake_sk = _fake_sk()
    fake_bearer = _fake_bearer()
    fake_inline = _fake_inline()
    redactor = SecretRedactor(include_env=False)

    sk_output = redactor.redact_text("prefix " + fake_sk + " suffix")
    assert sk_output == "prefix " + REDACTED_TOKEN + " suffix"
    assert fake_sk not in sk_output

    bearer_text = "Authorization: " + "Bea" + "rer " + fake_bearer
    bearer_output = redactor.redact_text(bearer_text)
    assert "Bea" + "rer " in bearer_output
    assert fake_bearer not in bearer_output
    assert REDACTED_TOKEN in bearer_output

    lowercase = redactor.redact_text("bea" + "rer " + fake_bearer)
    assert fake_bearer not in lowercase
    assert "bea" + "rer " in lowercase

    kv_output = redactor.redact_text("openai_" + "api_key=" + fake_inline)
    assert kv_output == "openai_" + "api_key=" + REDACTED_TOKEN
    quoted_output = redactor.redact_text("api_" + "key=" + '"' + fake_inline + '"')
    assert quoted_output == "api_" + 'key="' + REDACTED_TOKEN + '"'
    assert fake_inline not in quoted_output

    for secret_text in (
        "x " + fake_sk,
        "Bea" + "rer " + fake_bearer,
        "api_" + "key=" + fake_inline,
        "secret_" + "key: " + fake_inline,
    ):
        assert redactor.contains_secret(secret_text) is True
        redacted = redactor.redact_text(secret_text)
        assert redactor.contains_secret(redacted) is False, redacted


def test_redact_obj_scrubs_nested_structures_and_sensitive_keys() -> None:
    fake_sk = _fake_sk()
    fake_bearer = _fake_bearer()
    payload = {
        "headers": {
            "Authorization": fake_bearer,
            "X-API-Key": fake_bearer,
            "proxy-authorization": fake_bearer,
            "X-Request-Id": "req-42",
        },
        "openai_" + "api_key": fake_bearer,
        "access_" + "token": fake_bearer,
        "secret_" + "key": fake_bearer,
        "empty_" + "api_key": "",
        "nested": [{"api_" + "key": fake_bearer}, "text with " + fake_sk],
        "tuple": ("keep", "inner " + fake_sk),
        "count": 3,
        "user": "alice",
    }
    redactor = SecretRedactor(include_env=False)
    scrubbed = redactor.redact_obj(payload)

    assert scrubbed["headers"]["Authorization"] == REDACTED_TOKEN
    assert scrubbed["headers"]["X-API-Key"] == REDACTED_TOKEN
    assert scrubbed["headers"]["proxy-authorization"] == REDACTED_TOKEN
    assert scrubbed["headers"]["X-Request-Id"] == "req-42"
    assert scrubbed["openai_" + "api_key"] == REDACTED_TOKEN
    assert scrubbed["access_" + "token"] == REDACTED_TOKEN
    assert scrubbed["secret_" + "key"] == REDACTED_TOKEN
    assert scrubbed["empty_" + "api_key"] == ""
    assert scrubbed["nested"][0]["api_" + "key"] == REDACTED_TOKEN
    assert scrubbed["nested"][1] == "text with " + REDACTED_TOKEN
    assert isinstance(scrubbed["tuple"], tuple)
    assert scrubbed["tuple"] == ("keep", "inner " + REDACTED_TOKEN)
    assert scrubbed["count"] == 3
    assert scrubbed["user"] == "alice"
    # Original payload is untouched.
    assert payload["headers"]["Authorization"] == fake_bearer
    assert fake_sk in payload["nested"][1]
    assert redactor.contains_secret(json.dumps(scrubbed)) is False


def test_contains_secret_and_assert_no_secrets_contract() -> None:
    redactor = SecretRedactor(include_env=False)
    assert redactor.contains_secret("") is False
    assert redactor.contains_secret("ordinary text") is False
    assert redactor.contains_secret("already " + REDACTED_TOKEN) is False
    assert redactor.contains_secret("Bea" + "rer " + REDACTED_TOKEN) is False
    assert redactor.contains_secret("api_" + "key=" + REDACTED_TOKEN) is False

    redactor.assert_no_secrets("clean payload", context="clean")
    with pytest.raises(SecretLeakError) as exc_info:
        redactor.assert_no_secrets("bad " + _fake_sk(), context="log-export")
    assert "log-export" in str(exc_info.value)


def test_scan_paths_for_secrets_reports_exact_locations(tmp_path: Path) -> None:
    clean = tmp_path / "clean.txt"
    clean.write_text("first line\nsecond line\n", encoding="utf-8")
    leaky = tmp_path / "leaky.txt"
    fake_sk = _fake_sk()
    fake_inline = _fake_inline()
    leaky.write_text(
        "header\ntoken is " + fake_sk + "\nopenai_" + "api_key=" + fake_inline + "\ntail\n",
        encoding="utf-8",
    )
    binary = tmp_path / "binary.bin"
    binary.write_bytes(b"\xff\xfe\x00bad")
    missing = tmp_path / "missing.txt"

    findings = scan_paths_for_secrets(
        [clean, leaky, binary, missing, tmp_path],
        redactor=SecretRedactor(include_env=False),
    )
    assert findings == [f"{leaky}:2", f"{leaky}:3"]

    custom_literal = "custom-" + "literal-value-42"
    custom = tmp_path / "custom.txt"
    custom.write_text("line one\nholds " + custom_literal + "\n", encoding="utf-8")
    custom_findings = scan_paths_for_secrets(
        [custom],
        redactor=SecretRedactor(extra_literals=[custom_literal], include_env=False),
    )
    assert custom_findings == [f"{custom}:2"]
    default_findings = scan_paths_for_secrets([custom], redactor=SecretRedactor(include_env=False))
    assert default_findings == []


def test_cassette_store_enforces_redaction_before_persisting(tmp_path: Path) -> None:
    fake_sk = _fake_sk()
    extra_literal = "gate-" + "secret-value-777"
    store = CassetteStore.json_store(
        tmp_path,
        redactor=SecretRedactor(extra_literals=[extra_literal], include_env=False),
    )
    cassette_id = store.put(
        {
            "log": "attempt " + fake_sk,
            "note": "token " + extra_literal,
            "env": "Bea" + "rer " + _fake_bearer(),
        }
    )
    stored_path = tmp_path / f"{cassette_id}.eval.json"
    raw_text = stored_path.read_text(encoding="utf-8")
    assert fake_sk not in raw_text
    assert extra_literal not in raw_text
    assert _fake_bearer() not in raw_text
    assert REDACTED_TOKEN in raw_text
    assert (
        scan_paths_for_secrets(
            [stored_path],
            redactor=SecretRedactor(extra_literals=[extra_literal], include_env=False),
        )
        == []
    )

    loaded = store.get(cassette_id)
    assert loaded["log"] == "attempt " + REDACTED_TOKEN
    assert loaded["note"] == "token " + REDACTED_TOKEN
    assert loaded["env"] == "Bea" + "rer " + REDACTED_TOKEN


def test_workspace_contains_zero_unredacted_secrets() -> None:
    ignored = {
        ".git",
        "__pycache__",
        "node_modules",
        "data",
        "build",
        ".pytest_cache",
        ".ruff_cache",
        ".code-review-graph",
    }
    candidates = [
        path for path in REPO_ROOT.rglob("*") if path.is_file() and not (ignored & set(path.parts))
    ]
    findings = scan_paths_for_secrets(candidates)
    assert findings == [], f"Detected potential secrets in workspace files: {findings}"
