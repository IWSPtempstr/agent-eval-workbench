"""T-031 tests for read-only local Claude Code / Codex session export."""

from __future__ import annotations

import hashlib
import json
import re
import stat
import subprocess
import sys
from pathlib import Path

from agent_eval_workbench.schemas import EvalBundle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "export_local_sessions.py"


def _sk():
    return "sk-" + "BOUNDARY1234567890"


def _jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )


def _run(tmp_path, source, claude=None, codex=None, out=None, ws=None, extra=()):
    cmd = [sys.executable, str(SCRIPT), "--source", source]
    cmd += [
        "--claude-dir",
        str(claude or tmp_path / "claude"),
        "--codex-dir",
        str(codex or tmp_path / "codex"),
    ]
    cmd += [
        "--out-dir",
        str(out or tmp_path / "out"),
        "--workspace-root",
        str(ws or tmp_path / "ws"),
        *extra,
    ]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)


def _sessions(out_dir):
    text = (out_dir / "local_sessions.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _user(content, **extra):
    return {"type": "user", "message": {"role": "user", "content": content}, **extra}


def _assistant(blocks, model="claude-sonnet-test"):
    return {
        "type": "assistant",
        "message": {"role": "assistant", "model": model, "content": blocks},
    }


def _tool_round(output, is_error=False, tool_id="toolu_1"):
    use = {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {"cmd": "x"}}
    result = {
        "type": "tool_result",
        "tool_use_id": tool_id,
        "content": output,
        "is_error": is_error,
    }
    return [_assistant([use]), _user([result])]


def _claude_records(ws):
    return [
        {"type": "system", "sessionId": "claude-s1", "content": "Harness system policy"},
        _user(
            f"Please inspect {ws}/repo/app.py <system-reminder>keep this reminder</system-reminder>"
        ),
        _user("SIDECHAIN_SHOULD_VANISH", isSidechain=True),
        _user("COMPACT_SUMMARY_SHOULD_VANISH", isCompactSummary=True),
        _assistant(
            [
                {"type": "thinking", "thinking": "HIDDEN_THINKING_BLOCK"},
                {"type": "redacted_thinking", "data": "HIDDEN_REDACTED_THINKING"},
                {"type": "text", "text": "I will run a command."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Bash",
                    "input": {"command": "echo ok"},
                },
            ]
        ),
        _user(
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "Exit code 0\nok",
                    "is_error": False,
                }
            ]
        ),
    ]


def _codex_records(ws):
    def ri(ptype, sidechain=False, **payload):
        data = {"type": ptype, **payload}
        if sidechain:
            data["isSidechain"] = True
        return {"type": "response_item", "payload": data}

    return [
        {
            "type": "session_meta",
            "payload": {
                "id": "codex-s1",
                "cwd": str(ws),
                "instructions": "CODEX_SYSTEM_INSTRUCTION",
            },
        },
        {
            "type": "event_msg",
            "payload": {"type": "user_message", "message": "DUPLICATE_EVENT_USER 10.1.2.3"},
        },
        {
            "type": "event_msg",
            "payload": {"type": "agent_reasoning", "message": "CODEX_HIDDEN_REASONING"},
        },
        ri(
            "message",
            role="user",
            content=[{"type": "input_text", "text": "Fix bug for alice@example.com"}],
        ),
        ri(
            "reasoning",
            summary=[{"type": "summary_text", "text": "ENC_REASONING_SUMMARY"}],
            encrypted_content="ENCRYPTED_REASONING_BLOB",
        ),
        ri(
            "function_call",
            name="shell",
            call_id="call_9",
            arguments=json.dumps({"command": ["ls"]}),
        ),
        ri(
            "function_call_output", call_id="call_9", output="Exit code 1\nError: simulated failure"
        ),
        ri("message", sidechain=True, role="user", content="SIDECHAIN_SECRET"),
        ri(
            "message",
            role="assistant",
            content=[{"type": "output_text", "text": "Finished the request."}],
        ),
        {
            "type": "compacted",
            "payload": {
                "message": "CODEX_COMPACT_SUMMARY_SHOULD_VANISH",
                "replacement_history": [{"content": "REPLACEMENT_ONLY"}],
            },
        },
        {
            "type": "event_msg",
            "payload": {"type": "context_compacted", "message": "COMPACT_EVENT_SHOULD_VANISH"},
        },
    ]


def test_both_dialects_filter_sidechain_compaction_and_thinking(tmp_path):
    ws, claude_dir, codex_dir, out_dir = (
        tmp_path / "ws",
        tmp_path / "claude",
        tmp_path / "codex",
        tmp_path / "out",
    )
    _jsonl(claude_dir / "projects/p/s1.jsonl", _claude_records(ws))
    _jsonl(codex_dir / "sessions/2026/s2.jsonl", _codex_records(ws))
    result = _run(tmp_path, "all", claude_dir, codex_dir, out_dir, ws)
    assert result.returncode == 0, result.stderr
    sessions = _sessions(out_dir)
    assert len(sessions) == 2 and {s["source"] for s in sessions} == {"claude", "codex"}
    banned = (
        "SIDECHAIN_SHOULD_VANISH COMPACT_SUMMARY_SHOULD_VANISH HIDDEN_THINKING_BLOCK "
        "HIDDEN_REDACTED_THINKING CODEX_HIDDEN_REASONING ENC_REASONING_SUMMARY "
        "ENCRYPTED_REASONING_BLOB CODEX_COMPACT_SUMMARY_SHOULD_VANISH REPLACEMENT_ONLY "
        "COMPACT_EVENT_SHOULD_VANISH SIDECHAIN_SECRET"
    ).split()
    for session in sessions:
        assert len(session["trace_id"]) >= 16
        assert not any(token in json.dumps(session) for token in banned)
    claude = next(s for s in sessions if s["source"] == "claude")
    codex = next(s for s in sessions if s["source"] == "codex")
    systems = [m for m in claude["messages"] if m.get("actor_type") == "system"]
    assert len(systems) == 2
    assert any("Harness system policy" in m["content"] for m in systems)
    assert any("keep this reminder" in m["content"] for m in systems)
    claude_user = next(m for m in claude["messages"] if m["role"] == "user")
    assert "[WORKSPACE]" in claude_user["content"] and "repo/app.py" in claude_user["content"]
    assistant = next(m for m in claude["messages"] if m["role"] == "assistant")
    assert assistant["model"] == "claude-sonnet-test"
    assert assistant["tool_calls"][0]["call_id"] == "toolu_1"
    assert assistant["tool_calls"][0]["tool_name"] == "Bash"
    tool = next(m for m in claude["messages"] if m["role"] == "tool")
    assert (
        tool["actor_type"] == "tool_env"
        and "Exit code 0" in tool["content"]
        and tool["status"] == "ok"
    )
    codex_system = next(m for m in codex["messages"] if m["role"] == "system")
    assert (
        codex_system["actor_type"] == "system"
        and "CODEX_SYSTEM_INSTRUCTION" in codex_system["content"]
    )
    assert len([m for m in codex["messages"] if m["role"] == "user"]) == 1
    codex_user = next(m for m in codex["messages"] if m["role"] == "user")
    assert "[EMAIL]" in codex_user["content"] and "alice@example.com" not in json.dumps(codex)
    assert "DUPLICATE_EVENT_USER" not in json.dumps(codex)
    codex_call = next(m for m in codex["messages"] if m.get("tool_calls"))
    assert codex_call["tool_calls"][0]["arguments"] == {"command": ["ls"]}
    codex_tool = next(m for m in codex["messages"] if m["role"] == "tool")
    assert (
        codex_tool["status"] == "tool_error" and "Error: simulated failure" in codex_tool["content"]
    )
    assert any(m.get("content") == "Finished the request." for m in codex["messages"])
    codex_only = tmp_path / "codex-only"
    codex_result = _run(tmp_path, "codex", codex=codex_dir, out=codex_only, ws=ws)
    codex_summary = json.loads((codex_only / "export_summary.json").read_text(encoding="utf-8"))
    assert codex_result.returncode == 0 and codex_summary["skipped_sidechain"] == 1


def test_redact_before_truncation_across_boundary_and_source_read_only(tmp_path):
    ws, claude_dir, out_dir = tmp_path / "ws", tmp_path / "claude", tmp_path / "out"
    ws_path, home_path = str(ws / "secret-dir"), str(Path.home())
    secret, boundary_email, tail_email = _sk(), "boundary.user@example.com", "tail.user@example.org"
    head_zone = "A" * 1492 + " " + secret
    suffix_tail = (
        f"{boundary_email[5:]} path={ws_path}/f.py home={home_path}/n.txt "
        f"mail={tail_email} ip=203.0.113.77 END"
    )
    suffix_tail += "Z" * (2500 - len(suffix_tail))
    huge = head_zone + " " + "M" * 4000 + " " + boundary_email[:5] + suffix_tail
    source_file = claude_dir / "projects/p/trunc.jsonl"
    _jsonl(source_file, _tool_round(huge))
    before_bytes, before_stat = source_file.read_bytes(), source_file.stat()
    result = _run(tmp_path, "claude", claude_dir, out=out_dir, ws=ws)
    assert result.returncode == 0, result.stderr
    after_stat = source_file.stat()
    assert source_file.read_bytes() == before_bytes
    assert (
        hashlib.sha256(source_file.read_bytes()).digest() == hashlib.sha256(before_bytes).digest()
    )
    assert (after_stat.st_mtime_ns, after_stat.st_size) == (
        before_stat.st_mtime_ns,
        before_stat.st_size,
    )
    assert stat.S_IMODE(after_stat.st_mode) == stat.S_IMODE(before_stat.st_mode)
    assert sorted(p.name for p in claude_dir.rglob("*")) == ["p", "projects", "trunc.jsonl"]
    tool = next(m for m in _sessions(out_dir)[0]["messages"] if m["role"] == "tool")
    content = tool["content"]
    assert secret not in content and secret[:7] not in content
    assert boundary_email not in content and boundary_email[5:] not in content
    assert tail_email not in content
    assert all(token not in content for token in (ws_path, home_path, "203.0.113.77"))
    assert all(token in content for token in ("[WORKSPACE]", "[HOME]", "[EMAIL]", "[IP]"))
    marker = re.search(r"\n\.\.\.\[TRUNCATED (\d+) CHARS\]\.\.\.\n", content)
    assert marker and int(marker.group(1)) > 0 and len(content) < 4400
    assert content.startswith("A" * 100) and "END" in content and content.endswith("Z")
    summary = json.loads((out_dir / "export_summary.json").read_text(encoding="utf-8"))
    assert summary["exported"] == 1 and summary["truncated_outputs"] == 1
    assert summary["redacted_pii_count"] >= 4 and summary["redacted_secret_count"] >= 1


def test_error_rounds_use_8000_head_tail_budget(tmp_path):
    claude_dir, out_dir = tmp_path / "claude", tmp_path / "out"
    raw_error = "START_MARK\n" + "E" * 9000 + "\nTraceback (most recent call last)\nError: boom"
    nonzero = "Exit code 2\n" + "N" * 8500
    records = _tool_round(raw_error, is_error=True, tool_id="toolu_e") + _tool_round(
        nonzero, tool_id="toolu_n"
    )
    _jsonl(claude_dir / "projects/p/err.jsonl", records)
    result = _run(tmp_path, "claude", claude_dir, out=out_dir, ws=tmp_path / "ws")
    assert result.returncode == 0, result.stderr
    tools = [m for m in _sessions(out_dir)[0]["messages"] if m["role"] == "tool"]
    assert len(tools) == 2
    first, second = tools
    assert first["status"] == "tool_error" and len(first["content"]) > 8000
    assert first["content"].startswith("START_MARK\n") and first["content"].endswith("Error: boom")
    marker = re.search(r"\n\.\.\.\[TRUNCATED (\d+) CHARS\]\.\.\.\n", first["content"])
    assert marker and int(marker.group(1)) == len(raw_error) - 8000
    assert second["status"] == "tool_error" and len(second["content"]) > 8000
    assert second["content"].endswith("N") and "TRUNCATED" in second["content"]


def test_invalid_out_dir_overlapping_source_or_tracked_dir_exits_2(tmp_path):
    claude_dir = tmp_path / "claude"
    _jsonl(claude_dir / "projects/p/s.jsonl", _claude_records(tmp_path / "ws"))
    for bad in (claude_dir / "nested", claude_dir):
        result = _run(tmp_path, "claude", claude_dir, out=bad, ws=tmp_path / "ws")
        assert result.returncode == 2
    tracked = REPO_ROOT / "src" / "export_forbidden_test_dir"
    result = _run(tmp_path, "claude", claude_dir, out=tracked, ws=tmp_path / "ws")
    assert result.returncode == 2 and not tracked.exists() and not (claude_dir / "nested").exists()


def test_dry_run_limit_and_export_imports_as_valid_eval_bundle(tmp_path):
    claude_dir, ws, out_dir = tmp_path / "claude", tmp_path / "ws", tmp_path / "out"
    _jsonl(claude_dir / "projects/p/a.jsonl", _claude_records(ws))
    _jsonl(
        claude_dir / "projects/p/b.jsonl", _tool_round("Exit code 0\nsecond session tool output")
    )
    dry_out = tmp_path / "dry"
    dry = _run(
        tmp_path, "claude", claude_dir, out=dry_out, ws=ws, extra=("--dry-run", "--limit", "1")
    )
    assert dry.returncode == 0 and not dry_out.exists() and json.loads(dry.stdout)["exported"] == 1
    result = _run(tmp_path, "claude", claude_dir, out=out_dir, ws=ws, extra=("--limit", "1"))
    assert result.returncode == 0, result.stderr
    export_path = out_dir / "local_sessions.jsonl"
    assert len(_sessions(out_dir)) == 1
    bundle_path = tmp_path / "bundle.eval.json"
    cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_eval_workbench.cli",
            "ingest",
            "--benchmark",
            "custom",
            "--adapter",
            "passive_messages",
            "--input",
            str(export_path),
            "--out",
            str(bundle_path),
            "--seed",
            "42",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, cli.stderr
    bundle = EvalBundle.model_validate(json.loads(bundle_path.read_text(encoding="utf-8")))
    trajectory = bundle.trajectories[0]
    assert len(bundle.trajectories) == 1 and trajectory.benchmark == "custom"
    assert trajectory.agent_meta.adapter_type == "passive_messages" and len(trajectory.steps) >= 3
