"""Fail-closed static read-only classifier and Pre-Mutation Horizon extraction (v1.4).

Never executes evaluated-model commands on the host OS. Classifies tool calls
fail-closed, extracts a fail-closed Global Pre-Mutation Horizon from the source
EvalBundle, and matches Tier-1 historical observations excluding injected_fault
and unknown None outputs.
"""

from __future__ import annotations

import json
import os.path
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_eval_workbench.analysis.io_safety import redact_deep
from agent_eval_workbench.schemas.primitives import canonical_json
from agent_eval_workbench.security import SecretRedactor

_ALL_TAU2_MUTATING = frozenset(
    {
        "cancel_pending_order",
        "modify_pending_order_address",
        "return_delivered_order_items",
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "toggle_data_roaming",
        "restore_mobile_data",
        "set_network_speed_tier",
        "refuel_data",
    }
)
_EXPLICIT_MUTATING_TOOLS = frozenset(
    {
        "Edit",
        "MultiEdit",
        "Write",
        "NotebookEdit",
        "Delete",
        "ApplyPatch",
        "TodoWrite",
        "EnterPlanMode",
        "ExitPlanMode",
    }
)
_MUTATING_PREFIXES = (
    "create_",
    "update_",
    "delete_",
    "modify_",
    "cancel_",
    "exchange_",
    "return_",
    "transfer_",
    "book_",
    "send_",
    "apply_",
    "patch_",
    "write_",
    "edit_",
    "rm_",
)
_READONLY_TOOLS = frozenset({"Read", "View", "Grep", "Glob", "LS", "ListDir", "Find", "WebSearch"})
_READONLY_PREFIXES = ("get_", "list_", "find_", "search_", "calculate_", "think")
_SHELL_TOOLS = frozenset({"Bash", "Shell", "RunCommand", "Terminal"})
_ALLOWED_SHELL_CMDS = frozenset(
    {
        "cat",
        "head",
        "tail",
        "sed",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ls",
        "find",
        "wc",
        "stat",
        "file",
        "pwd",
        "echo",
        "printf",
        "diff",
        "git",
    }
)
_GIT_READONLY_SUBCMDS = frozenset({"status", "diff", "log", "show", "rev-parse", "branch"})
_GIT_BRANCH_FLAGS = frozenset(
    {
        "--show-current",
        "-a",
        "--all",
        "-r",
        "--remotes",
        "-v",
        "-vv",
        "--verbose",
        "--list",
        "-l",
        "--no-color",
        "--color=never",
    }
)
_GIT_STATUS_FLAGS = frozenset(
    {
        "--short",
        "-s",
        "--porcelain",
        "--branch",
        "-b",
        "-u",
        "-uno",
        "--untracked-files=no",
        "--no-ahead-behind",
    }
)
_GIT_SAFE_QUERY_FLAGS = frozenset(
    {
        "--stat",
        "--name-only",
        "--name-status",
        "--oneline",
        "-n",
        "--max-count",
        "--no-pager",
        "--no-ext-diff",
        "--no-textconv",
        "--cached",
        "--staged",
        "-U",
        "--unified",
        "--abbrev-commit",
        "--verify",
        "--short",
        "--abbrev-ref",
        "--show-toplevel",
        "--format",
        "--pretty",
        "--grep",
        "--no-color",
        "--color=never",
    }
)
_FIND_ZERO_ARG_TOKENS = frozenset(
    {
        "-P",
        "-L",
        "-H",
        "-empty",
        "-readable",
        "-prune",
        "-print",
        "-print0",
        "-not",
        "-and",
        "-a",
        "-or",
        "-o",
        "-true",
        "-false",
    }
)
_FIND_VALUE_TOKENS = frozenset(
    {
        "-maxdepth",
        "-mindepth",
        "-name",
        "-iname",
        "-path",
        "-ipath",
        "-wholename",
        "-regex",
        "-iregex",
        "-type",
        "-size",
        "-perm",
    }
)
_LINE_NUM_RE = re.compile(r"^\s*\d+(?:\t|→)")
_STREAM_MERGE_RE = re.compile(r"(?:^|\s)(?:2>&1|1>&2)(?=\s|$)")
_LEADING_CD_RE = re.compile(r"^\s*cd\s+(?:'[^']+'|\"[^\"]+\"|\S+)\s*&&\s*")
_SED_DANGEROUS_CMD_RE = re.compile(r"(?:^|[;\s}])\d*(?:,\d+)?[wWeErR](?:\s|$|/|\"|')")
_DIGITS_RE = re.compile(r"^\d+$")
_FIND_TYPE_RE = re.compile(r"^[fdl]$")
_TIMEOUT_VAL_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")


def normalize_tool_call(call: Any) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Normalize flat or OpenAI-function tool calls into (name, args_dict, call_id)."""

    if not isinstance(call, Mapping):
        return None, None, None
    call_id = call.get("call_id") or call.get("id")
    norm_id = call_id if isinstance(call_id, str) and call_id.strip() else None
    if "function" in call:
        fn = call.get("function")
        if not isinstance(fn, Mapping):
            return None, None, norm_id
        name = fn.get("name")
        raw_args = fn.get("arguments")
    else:
        name = call.get("tool_name")
        raw_args = call.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return None, None, norm_id
    if raw_args is None:
        return name, {}, norm_id
    if isinstance(raw_args, Mapping):
        return name, dict(raw_args), norm_id
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return name, {}, norm_id
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None, None, norm_id
        if not isinstance(parsed, Mapping):
            return None, None, norm_id
        return name, dict(parsed), norm_id
    return None, None, norm_id


def _has_recursive_mutating_flag(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if key == "is_mutating" and value is True:
                return True
            if _has_recursive_mutating_flag(value):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_has_recursive_mutating_flag(item) for item in obj)
    return False


def _split_shell_segments(command: str) -> list[str] | None:
    if "\n" in command or "\r" in command or "<<" in command:
        return None
    if "$(" in command or "`" in command:
        return None
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    length = len(command)
    while idx < length:
        ch = command[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            idx += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            idx += 1
            continue
        if not in_single and not in_double:
            if ch in (">", "<"):
                if (
                    ch == ">"
                    and idx > 0
                    and command[idx - 1] in ("1", "2")
                    and idx + 2 < length
                    and command[idx + 1 : idx + 3] in ("&1", "&2")
                ):
                    buf.append(ch)
                    idx += 1
                    continue
                return None
            if ch == ";" or ch == "|":
                segments.append("".join(buf).strip())
                buf = []
                if ch == "|" and idx + 1 < length and command[idx + 1] == "|":
                    idx += 2
                else:
                    idx += 1
                continue
            if ch == "&" and idx + 1 < length and command[idx + 1] == "&":
                segments.append("".join(buf).strip())
                buf = []
                idx += 2
                continue
            if ch == "&":
                if not (
                    idx > 0
                    and command[idx - 1] == ">"
                    and idx + 1 < length
                    and command[idx + 1] in ("1", "2")
                ):
                    return None
        buf.append(ch)
        idx += 1
    if in_single or in_double or escaped:
        return None
    segments.append("".join(buf).strip())
    return [seg for seg in segments if seg]


def _check_git_readonly(args: Sequence[str]) -> bool:
    idx = 0
    while idx < len(args) and args[idx] == "--no-pager":
        idx += 1
    if idx >= len(args):
        return False
    sub = args[idx]
    if sub not in _GIT_READONLY_SUBCMDS:
        return False
    rest = list(args[idx + 1 :])
    if sub == "branch":
        return all(tok in _GIT_BRANCH_FLAGS for tok in rest)
    if sub == "status":
        return all(tok in _GIT_STATUS_FLAGS for tok in rest)
    after_dd = False
    pos = 0
    while pos < len(rest):
        tok = rest[pos]
        if after_dd:
            pos += 1
            continue
        if tok == "--":
            after_dd = True
            pos += 1
            continue
        if tok.startswith("-"):
            base = tok.split("=", 1)[0]
            if tok in _GIT_SAFE_QUERY_FLAGS or base in {
                "--max-count",
                "--unified",
                "--format",
                "--pretty",
                "--grep",
                "--color",
            }:
                if base == "--color" and tok != "--color=never":
                    return False
                if tok in {
                    "-n",
                    "-U",
                    "--max-count",
                    "--unified",
                    "--format",
                    "--pretty",
                    "--grep",
                }:
                    if pos + 1 >= len(rest):
                        return False
                    pos += 2
                    continue
                pos += 1
                continue
            return False
        pos += 1
    return True


def _check_sed_readonly(args: Sequence[str]) -> bool:
    pos = 0
    scripts: list[str] = []
    seen_script = False
    while pos < len(args):
        tok = args[pos]
        if tok in {"-i", "--in-place", "-f", "--file"} or tok.startswith(
            ("-i", "--in-place=", "--file=")
        ):
            return False
        if tok in {"-n", "-E", "-r", "--quiet", "--silent", "--regexp-extended"}:
            pos += 1
            continue
        if tok in {"-e", "--expression"}:
            if pos + 1 >= len(args):
                return False
            scripts.append(args[pos + 1])
            seen_script = True
            pos += 2
            continue
        if tok.startswith("-"):
            return False
        if not seen_script:
            scripts.append(tok)
            seen_script = True
        pos += 1
    return bool(scripts) and all(not _SED_DANGEROUS_CMD_RE.search(s) for s in scripts)


def _check_find_readonly(args: Sequence[str]) -> bool:
    pos = 0
    while pos < len(args) and args[pos] in {"-P", "-L", "-H"}:
        pos += 1
    while pos < len(args) and not args[pos].startswith("-") and args[pos] not in {"(", ")", "!"}:
        pos += 1
    while pos < len(args):
        tok = args[pos]
        if tok in {"(", ")", "!"} or tok in _FIND_ZERO_ARG_TOKENS:
            pos += 1
            continue
        if tok in _FIND_VALUE_TOKENS:
            if pos + 1 >= len(args):
                return False
            val = args[pos + 1]
            if tok in {"-maxdepth", "-mindepth"} and not _DIGITS_RE.match(val):
                return False
            if tok == "-type" and not _FIND_TYPE_RE.match(val):
                return False
            pos += 2
            continue
        return False
    return True


def _is_shell_segment_readonly(segment: str) -> bool:
    cleaned = _STREAM_MERGE_RE.sub(" ", segment).strip()
    if not cleaned:
        return False
    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        return False
    if not tokens:
        return False
    idx = 0
    if tokens[idx] == "cd":
        if len(tokens) < 2:
            return False
        return len(tokens) == 2
    if tokens[idx] == "timeout":
        if idx + 2 >= len(tokens) or not _TIMEOUT_VAL_RE.match(tokens[idx + 1]):
            return False
        idx += 2
    cmd = os.path.basename(tokens[idx])
    args = tokens[idx + 1 :]
    if cmd not in _ALLOWED_SHELL_CMDS:
        return False
    if cmd == "git":
        return _check_git_readonly(args)
    if cmd == "sed":
        return _check_sed_readonly(args)
    if cmd == "find":
        return _check_find_readonly(args)
    return True


def classify_tool_call_readonly(call: Any) -> bool:
    """Fail-closed static classifier returning True iff a tool call is strictly read-only."""

    if _has_recursive_mutating_flag(call):
        return False
    name, args, _call_id = normalize_tool_call(call)
    if name is None or args is None:
        return False
    if _has_recursive_mutating_flag(args):
        return False
    if name in _EXPLICIT_MUTATING_TOOLS or name in _ALL_TAU2_MUTATING:
        return False
    lower = name.lower()
    if any(lower.startswith(prefix) for prefix in _MUTATING_PREFIXES):
        return False
    if name in _READONLY_TOOLS:
        return True
    if any(lower.startswith(prefix) for prefix in _READONLY_PREFIXES):
        return True
    if name in _SHELL_TOOLS:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return False
        segments = _split_shell_segments(command)
        if not segments:
            return False
        return all(_is_shell_segment_readonly(seg) for seg in segments)
    return False


@dataclass(frozen=True)
class PreMutationObservation:
    """Single redacted read-only observation within the safe Pre-Mutation Horizon."""

    step_index: int
    tool_name: str
    arguments: dict[str, Any]
    normalized_key: tuple[str, str]
    status: str  # "ok" | "tool_error"
    output: str
    post_cut: bool


def _normalize_bash_command(command: str) -> str:
    return _LEADING_CD_RE.sub("", command.strip())


def _canonical_obs_key(tool_name: str, args: Mapping[str, Any]) -> tuple[str, str]:
    norm_args = dict(args)
    if tool_name in _SHELL_TOOLS and isinstance(norm_args.get("command"), str):
        norm_args["command"] = _normalize_bash_command(norm_args["command"])
    return (tool_name, canonical_json(norm_args))


def extract_pre_mutation_observations(
    trajectory: Any,
    cut_step_index: int,
    redactor: SecretRedactor | None = None,
) -> tuple[int, list[PreMutationObservation]]:
    """Extract redacted observations strictly before the first post-cut non-readonly call."""

    active = redactor or SecretRedactor()
    steps = list(trajectory.steps)
    horizon_end = len(steps)
    for k in range(cut_step_index, len(steps)):
        calls = list(steps[k].tool_calls or ())
        if any(not classify_tool_call_readonly(tc.model_dump(mode="json")) for tc in calls):
            horizon_end = k
            break

    calls_by_id: dict[str, tuple[str, dict[str, Any], bool]] = {}
    observations: list[PreMutationObservation] = []
    for k in range(horizon_end):
        step = steps[k]
        for tc in step.tool_calls or ():
            tc_dict = tc.model_dump(mode="json")
            name, args, cid = normalize_tool_call(tc_dict)
            if cid and name is not None and args is not None:
                red_args = redact_deep(args, active)
                calls_by_id[cid] = (name, dict(red_args), classify_tool_call_readonly(tc_dict))
        for out in step.tool_outputs or ():
            if out.status == "injected_fault" or out.output is None:
                continue
            call_info = calls_by_id.get(out.call_id)
            if call_info is None:
                continue
            tool_name, red_args, is_ro = call_info
            if k >= cut_step_index and not is_ro:
                continue
            red_out = redact_deep(out.output, active)
            if isinstance(red_out, str):
                out_str = red_out
            else:
                out_str = canonical_json(red_out)
            observations.append(
                PreMutationObservation(
                    step_index=step.step_index,
                    tool_name=tool_name,
                    arguments=red_args,
                    normalized_key=_canonical_obs_key(tool_name, red_args),
                    status=out.status,
                    output=out_str,
                    post_cut=(k >= cut_step_index),
                )
            )
    return horizon_end, observations


def _slice_read_output(text: str, offset: Any, limit: Any) -> str | None:
    lines = text.splitlines()
    if not lines or not _LINE_NUM_RE.match(lines[0]):
        return None
    start = (
        int(offset)
        if isinstance(offset, int) and not isinstance(offset, bool) and offset >= 1
        else 1
    )
    if start > len(lines):
        return ""
    if isinstance(limit, int) and not isinstance(limit, bool) and limit >= 0:
        selected = lines[start - 1 : start - 1 + limit]
    else:
        selected = lines[start - 1 :]
    return "\n".join(selected)


def match_tier1_observation(
    call: Mapping[str, Any],
    observations: Sequence[PreMutationObservation],
) -> PreMutationObservation | None:
    """Match a read-only call against safe observations (post-cut asc, pre-cut desc)."""

    name, args, _cid = normalize_tool_call(call)
    if name is None or args is None:
        return None
    key = _canonical_obs_key(name, args)
    post = [o for o in observations if o.post_cut]
    pre = sorted(
        (o for o in observations if not o.post_cut), key=lambda o: o.step_index, reverse=True
    )
    for pool in (post, pre):
        for obs in pool:
            if obs.normalized_key == key:
                return obs
    if name == "Read" and isinstance(args.get("file_path"), str):
        target_path = args["file_path"]
        for pool in (post, pre):
            for obs in pool:
                if obs.tool_name == "Read" and obs.arguments.get("file_path") == target_path:
                    sliced = _slice_read_output(obs.output, args.get("offset"), args.get("limit"))
                    if sliced is not None:
                        return PreMutationObservation(
                            step_index=obs.step_index,
                            tool_name=obs.tool_name,
                            arguments=dict(args),
                            normalized_key=key,
                            status=obs.status,
                            output=sliced,
                            post_cut=obs.post_cut,
                        )
    return None


__all__ = [
    "PreMutationObservation",
    "classify_tool_call_readonly",
    "extract_pre_mutation_observations",
    "match_tier1_observation",
    "normalize_tool_call",
]
