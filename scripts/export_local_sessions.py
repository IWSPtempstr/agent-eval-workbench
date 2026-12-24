#!/usr/bin/env python3
"""Read-only exporter for local Claude Code / Codex sessions to Messages JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from agent_eval_workbench.analysis.io_safety import redact_deep
from agent_eval_workbench.security import REDACTED_TOKEN, SecretRedactor

WORKSPACE_TOKEN, HOME_TOKEN, EMAIL_TOKEN, IP_TOKEN = "[WORKSPACE]", "[HOME]", "[EMAIL]", "[IP]"
_NORMAL, _ERROR = (4_000, 1_500, 2_500), (8_000, 2_500, 5_500)
_ERROR_MARKERS = ("Traceback (most recent call last)", "Error:")
OUTPUT_NAME, SUMMARY_NAME = "local_sessions.jsonl", "export_summary.json"
PROTECTED_DIRS = {"src", "tests", "docs", "examples", "scripts", "configs"}
_THINKING = {"thinking", "redacted_thinking", "reasoning", "encrypted_reasoning"}
_TEXT_TYPES = {"text", "output_text", "input_text"}
_COMPACT = {"compaction", "compacted", "summary", "compact", "compact_summary", "context_compacted"}
_CODEX_CALLS = {"function_call", "custom_tool_call", "local_shell_call"}
_CODEX_OUTPUTS = {"function_call_output", "custom_tool_call_output", "local_shell_call_output"}
_CODEX_RESPONSE = {"message"} | _CODEX_CALLS | _CODEX_OUTPUTS
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IPV4_RE = re.compile(
    r"(?<![0-9A-Za-z_.])(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})"
    r"(?:\.(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})){3}(?![0-9A-Za-z_.])"
)
_EXIT_RE = re.compile(r"Exit code [1-9]")
_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)


def _first(item, keys, default=None):
    for key in keys:
        if item.get(key) not in (None, ""):
            return item[key]
    return default


def _text_parts(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if value.get("type") in _THINKING:
            return ""
        return _first(value, ("text", "content", "message", "output"), json.dumps(value))
    if isinstance(value, Sequence):
        return "\n".join(filter(None, (_text_parts(item) for item in value)))
    return str(value)


def _is_error_text(text):
    return bool(text) and (any(m in text for m in _ERROR_MARKERS) or bool(_EXIT_RE.search(text)))


def truncate_text(text, *, error=False):
    limit, head, tail = _ERROR if error else _NORMAL
    if len(text) <= limit:
        return text, False
    return text[:head] + f"\n...[TRUNCATED {len(text) - limit} CHARS]...\n" + text[-tail:], True


def _args(raw):
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return {"raw": raw} if raw else {}
    if isinstance(parsed, Mapping):
        return dict(parsed)
    return {} if parsed is None else {"raw": parsed}


def _msg(role, actor_type, actor_id, content):
    return {"role": role, "actor_type": actor_type, "actor_id": actor_id, "content": content}


def _system(text):
    return _msg("system", "system", "system", text)


def _agent(text, *, actor_id="agent", model=None, calls=None):
    message = _msg("assistant", "agent", actor_id, text or None)
    if model:
        message["model"] = str(model)
    if calls:
        message["tool_calls"] = calls
    return message


def _tool(call_id, name, output, is_error):
    message = _msg("tool", "tool_env", name, _text_parts(output))
    message.update(
        tool_call_id=call_id, tool_name=name, name=name, status="tool_error" if is_error else "ok"
    )
    message["_error"] = is_error
    return message


def _call(call_id, name, raw):
    return {"call_id": call_id, "tool_name": name, "arguments": _args(raw)}


def _append_user(messages, text):
    for reminder in _REMINDER_RE.findall(text):
        messages.append(_system(reminder))
    remainder = _REMINDER_RE.sub("", text).strip()
    if remainder:
        messages.append(_msg("user", "human_user", "user", remainder))


def _read_jsonl(path):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    entries = []
    for line in lines:
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            entries.append(dict(parsed))
    return entries


def _is_compaction(entry):
    payload = entry.get("payload") if isinstance(entry.get("payload"), Mapping) else {}
    return (
        entry.get("isCompactSummary") is True
        or payload.get("isCompactSummary") is True
        or str(entry.get("type") or "").lower() in _COMPACT
        or str(entry.get("subtype") or "").lower() in _COMPACT
        or str(payload.get("type") or "").lower() in _COMPACT
    )


def _alloc_call_id(
    cid: str,
    seen: dict[str, int],
    latest: dict[str, str],
) -> str:
    count = seen.get(cid, 0) + 1
    seen[cid] = count
    unique = cid if count == 1 else f"{cid}__dup{count}"
    latest[cid] = unique
    return unique


def parse_claude_session(entries):
    messages, pending, seen_ids, latest_ids = [], {}, {}, {}
    stats = {"skipped_sidechain": 0, "skipped_compaction": 0}
    for entry in entries:
        if entry.get("isSidechain") is True:
            stats["skipped_sidechain"] += 1
            continue
        if _is_compaction(entry):
            stats["skipped_compaction"] += 1
            continue
        typ = str(entry.get("type") or entry.get("role") or "").lower()
        message = entry["message"] if isinstance(entry.get("message"), Mapping) else entry
        role = str(message.get("role") or typ).lower()
        content = message.get("content")
        if typ == "system" or role == "system":
            text = _text_parts(entry.get("content") or content or message.get("text"))
            if text.strip():
                messages.append(_system(text))
        elif role == "assistant":
            blocks = content if isinstance(content, (list, tuple)) else ()
            texts, calls = ([content] if isinstance(content, str) else []), []
            for block in blocks:
                btype = str(block.get("type") or "").lower() if isinstance(block, Mapping) else ""
                if btype in _TEXT_TYPES:
                    texts.append(str(block.get("text", "")))
                elif btype in {"tool_use", "server_tool_use", "function_call"}:
                    raw_cid = str(_first(block, ("id", "call_id"), f"call_{len(messages)}"))
                    cid = _alloc_call_id(raw_cid, seen_ids, latest_ids)
                    name = str(block.get("name") or "tool")
                    pending[cid] = name
                    calls.append(_call(cid, name, _first(block, ("input", "arguments"))))
            text = "\n".join(filter(None, texts)).strip()
            if text or calls:
                messages.append(
                    _agent(text, model=message.get("model") or entry.get("model"), calls=calls)
                )
        elif role == "user":
            items = content if isinstance(content, (list, tuple)) else ()
            if isinstance(content, str):
                items = [content]
            texts = []
            for block in items:
                if isinstance(block, str):
                    texts.append(block)
                    continue
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "").lower()
                if btype in _TEXT_TYPES:
                    texts.append(str(block.get("text", "")))
                elif btype in {"tool_result", "function_call_output"}:
                    raw_cid = str(_first(block, ("tool_use_id", "tool_call_id", "call_id"), "call"))
                    cid = latest_ids.get(raw_cid, raw_cid)
                    name = str(block.get("name") or pending.get(cid) or "tool")
                    error = bool(block.get("is_error") or entry.get("is_error"))
                    messages.append(_tool(cid, name, block.get("content"), error))
            if texts:
                _append_user(messages, "\n".join(texts))
    return messages, stats


def parse_codex_session(entries):
    messages, pending, seen_ids, latest_ids = [], {}, {}, {}
    stats = {"skipped_sidechain": 0, "skipped_compaction": 0}
    responses = [
        e
        for e in entries
        if e.get("type") == "response_item" and isinstance(e.get("payload"), Mapping)
    ]
    has_response = any(e["payload"].get("type") in _CODEX_RESPONSE for e in responses)
    for entry in entries:
        payload = entry["payload"] if isinstance(entry.get("payload"), Mapping) else entry
        if entry.get("isSidechain") is True or payload.get("isSidechain") is True:
            stats["skipped_sidechain"] += 1
            continue
        if _is_compaction(entry):
            stats["skipped_compaction"] += 1
            continue
        typ = str(entry.get("type") or "").lower()
        ptype = str(payload.get("type") or "").lower()
        if typ == "session_meta":
            text = _text_parts(_first(payload, ("instructions", "base_instructions"), ""))
            if text.strip():
                messages.append(_system(text))
        elif typ == "response_item" and ptype == "message":
            role = str(payload.get("role") or "assistant").lower()
            text = _text_parts(payload.get("content"))
            if role in {"system", "developer"} and text.strip():
                messages.append(_system(text))
            elif role == "user":
                _append_user(messages, text)
            elif role == "tool":
                raw_cid = str(payload.get("tool_call_id") or "call")
                cid = latest_ids.get(raw_cid, raw_cid)
                name = str(payload.get("name") or pending.get(cid) or "tool")
                messages.append(_tool(cid, name, text, False))
            elif text.strip():
                messages.append(_agent(text, actor_id="codex", model=payload.get("model")))
        elif typ == "response_item" and (ptype in _CODEX_CALLS or ptype in _CODEX_OUTPUTS):
            raw_cid = str(_first(payload, ("call_id", "id"), f"call_{len(messages)}"))
            name = str(payload.get("name") or ("shell" if ptype == "local_shell_call" else "tool"))
            if ptype in _CODEX_OUTPUTS:
                cid = latest_ids.get(raw_cid, raw_cid)
                code = payload.get("exit_code")
                error = bool(payload.get("is_error")) or (isinstance(code, int) and code != 0)
                messages.append(_tool(cid, name, _first(payload, ("output", "content")), error))
            else:
                cid = _alloc_call_id(raw_cid, seen_ids, latest_ids)
                pending[cid] = name
                raw = _first(payload, ("arguments", "input", "action"))
                messages.append(_agent(None, actor_id="codex", calls=[_call(cid, name, raw)]))
        elif typ == "event_msg" and not has_response:
            text = _text_parts(_first(payload, ("message", "text")))
            if ptype in {"user_message", "user"}:
                _append_user(messages, text)
            elif ptype in {"agent_message", "assistant_message"} and text.strip():
                messages.append(_agent(text, actor_id="codex"))
        elif typ == "system" or str(entry.get("role") or "").lower() in {"system", "developer"}:
            text = _text_parts(entry.get("content", payload.get("content")))
            if text.strip():
                messages.append(_system(text))
    return messages, stats


class Sanitizer:
    def __init__(self, *, workspace_root, home=None, redactor=None):
        self.redactor = redactor or SecretRedactor()
        self.pii_count = self.secret_count = 0
        workspace = self._variants(workspace_root)
        items = [(item, WORKSPACE_TOKEN, 0) for item in workspace]
        items += [(item, HOME_TOKEN, 1) for item in self._variants(home or Path.home()) - workspace]
        items.sort(key=lambda item: (-len(item[0]), item[2]))
        self.replacements = [(pattern, token) for pattern, token, _ in items]

    @staticmethod
    def _variants(path):
        found = {str(path), str(path.expanduser()), str(path.resolve())}
        return {item.rstrip("/\\") for item in found if len(item.rstrip("/\\")) > 1}

    def _scrub_text(self, text):
        count, result = 0, text
        for pattern, token in self.replacements:
            count += result.count(pattern)
            result = result.replace(pattern, token)
        result, hits = _EMAIL_RE.subn(EMAIL_TOKEN, result)
        result, ip_hits = _IPV4_RE.subn(IP_TOKEN, result)
        return result, count + hits + ip_hits

    def scrub_pii(self, value):
        if isinstance(value, str):
            cleaned, count = self._scrub_text(value)
            self.pii_count += count
            return cleaned
        if isinstance(value, Mapping):
            return {key: self.scrub_pii(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self.scrub_pii(item) for item in value)
        return value

    def sanitize_messages(self, messages):
        redacted = redact_deep(messages, self.redactor)
        self.secret_count += json.dumps(redacted, ensure_ascii=False).count(REDACTED_TOKEN)
        cleaned, truncated = self.scrub_pii(redacted), 0
        for message in cleaned:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            error = bool(message.pop("_error", False))
            error = error or _is_error_text(content if isinstance(content, str) else "")
            if isinstance(content, str):
                message["content"], cut = truncate_text(content, error=error)
                truncated += int(cut)
                if error and message.get("role") == "tool":
                    message["status"] = "tool_error"
        return self.scrub_pii(redact_deep(cleaned, self.redactor)), truncated


def _parse_file(path, source, sanitizer):
    entries = _read_jsonl(path)
    parser = parse_claude_session if source == "claude" else parse_codex_session
    messages, stats = parser(entries)
    if not messages:
        return None, stats
    cleaned, truncated = sanitizer.sanitize_messages(messages)
    model = next((str(m["model"]) for m in cleaned if m.get("model")), "unknown")
    digest = hashlib.sha256(f"{source}:{path.resolve()}:{path.stat().st_size}".encode()).hexdigest()
    session = dict(
        trace_id=digest[:32],
        task_id=f"local-{source}-{digest[:12]}",
        agent_id="claude_code" if source == "claude" else "codex",
        model_name=model,
        source=source,
        messages=cleaned,
    )
    sanitizer.redactor.assert_no_secrets(json.dumps(session, ensure_ascii=False), context="export")
    stats["truncated_count"] = truncated
    return session, stats


def _collect_files(base):
    if not base.exists():
        return []
    if base.is_file():
        return [base] if base.suffix == ".jsonl" else []
    return sorted(path for path in base.rglob("*.jsonl") if path.is_file())


def _git_files(repo):
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "ls-files"], capture_output=True, text=True
        )
    except OSError:
        return []
    return result.stdout.splitlines() if result.returncode == 0 else []


def validate_out_dir(out_dir, source_dirs):
    resolved = out_dir.expanduser().resolve()
    for source in source_dirs:
        src = source.expanduser().resolve()
        if resolved == src or src in resolved.parents:
            raise ValueError(f"--out-dir must not overlap source log directory: {source}")
    repo = Path(__file__).resolve().parent.parent
    if resolved == repo or repo in resolved.parents:
        rel = resolved.relative_to(repo).as_posix().strip("/")
        if rel.split("/")[0] in PROTECTED_DIRS:
            raise ValueError(f"--out-dir must not target tracked directory: {out_dir}")
        if any(name == rel or name.startswith(f"{rel}/") for name in _git_files(repo)):
            raise ValueError(f"--out-dir must not target git-tracked directory: {out_dir}")
    return resolved


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("claude", "codex", "all"), default="all")
    parser.add_argument("--claude-dir", default=str(Path.home() / ".claude" / "projects"))
    parser.add_argument("--codex-dir", default=str(Path.home() / ".codex" / "sessions"))
    parser.add_argument("--out-dir", default="data/exports/local_sessions")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workspace-root", default=str(Path.cwd()))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cdir, xdir = Path(args.claude_dir).expanduser(), Path(args.codex_dir).expanduser()
    dirs = {"claude": cdir, "codex": xdir}
    pairs = [(name, path) for name, path in dirs.items() if args.source in {name, "all"}]
    try:
        out_dir = validate_out_dir(Path(args.out_dir), [base for _, base in pairs])
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    sanitizer = Sanitizer(workspace_root=Path(args.workspace_root).expanduser())
    sessions = []
    keys = "total_scanned exported skipped_sidechain skipped_compaction".split()
    keys += "truncated_outputs redacted_secret_count redacted_pii_count".split()
    summary = dict.fromkeys(keys, 0)
    for source, base in pairs:
        if not base.exists():
            continue
        for path in _collect_files(base):
            if args.limit is not None and len(sessions) >= args.limit:
                break
            summary["total_scanned"] += 1
            session, stats = _parse_file(path, source, sanitizer)
            for key in ("skipped_sidechain", "skipped_compaction"):
                summary[key] += stats.get(key, 0)
            summary["truncated_outputs"] += stats.get("truncated_count", 0)
            if session is not None:
                sessions.append(session)
    summary["exported"] = len(sessions)
    summary["redacted_secret_count"] = sanitizer.secret_count
    summary["redacted_pii_count"] = sanitizer.pii_count
    if not args.dry_run:
        try:
            body = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sessions)
            _atomic_write(out_dir / OUTPUT_NAME, body)
            summary_text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            _atomic_write(out_dir / SUMMARY_NAME, summary_text)
        except OSError as exc:
            print(f"failed to write export: {exc}", file=sys.stderr)
            return 2
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
