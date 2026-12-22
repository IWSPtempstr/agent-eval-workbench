"""Tests for stdio MCP server (`agenteval mcp`) and `agenteval skills` CLI (T-024)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from agent_eval_workbench.cli import app
from agent_eval_workbench.cli_skills import ALLOWED_SKILLS

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_BASELINE = REPO_ROOT / "examples" / "ci_baseline.eval.json"

EXPECTED_TOOLS = {
    "get_metrics",
    "get_calibration",
    "list_failures",
    "get_trace_slice",
    "get_violations",
    "get_state_diff",
    "verify_citations",
    "run_counterfactual_replay",
}
FORBIDDEN_PRIVILEGE_PARAMS = {
    "allow_live",
    "max_budget_usd",
    "out_path",
    "root_dir",
    "responder",
    "response_map",
}


def _send_rpc(proc: subprocess.Popen[str], msg: dict[str, object]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()


def _read_rpc(proc: subprocess.Popen[str]) -> dict[str, object]:
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line, (
        f"unexpected EOF from mcp server; stderr={proc.stderr.read() if proc.stderr else ''}"
    )
    # Frame-by-frame assertion: EVERY stdout line MUST be valid JSON-RPC.
    parsed = json.loads(line)
    assert isinstance(parsed, dict) and parsed.get("jsonrpc") == "2.0"
    return parsed


def test_real_stdio_mcp_subprocess_round_trip() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "agent_eval_workbench.cli", "mcp", "--root-dir", str(REPO_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # 1. initialize
        _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        init_resp = _read_rpc(proc)
        assert "result" in init_resp
        assert "agenteval-analyst" in str(init_resp["result"].get("instructions", ""))

        _send_rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

        # 2. list_tools (8 tools, zero privilege-escalation params)
        _send_rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools_resp = _read_rpc(proc)
        tools = tools_resp["result"]["tools"]
        names = {t["name"] for t in tools}
        assert names == EXPECTED_TOOLS
        for tool in tools:
            props = set(tool.get("inputSchema", {}).get("properties", {}).keys())
            forbidden = props & FORBIDDEN_PRIVILEGE_PARAMS
            assert not forbidden, f"tool {tool['name']} exposes forbidden params: {forbidden}"

        # 3. list_prompts (2) and get_prompt verbatim parity
        _send_rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "prompts/list", "params": {}})
        prompts_resp = _read_rpc(proc)
        prompt_names = {p["name"] for p in prompts_resp["result"]["prompts"]}
        assert prompt_names == set(ALLOWED_SKILLS)

        for idx, skill_name in enumerate(ALLOWED_SKILLS, start=4):
            _send_rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "prompts/get",
                    "params": {"name": skill_name},
                },
            )
            prompt_resp = _read_rpc(proc)
            msg_text = prompt_resp["result"]["messages"][0]["content"]["text"]
            expected = (REPO_ROOT / "skills" / skill_name / "SKILL.md").read_text(encoding="utf-8")
            assert msg_text == expected

        # 4. call_tool success (get_metrics)
        _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "get_metrics", "arguments": {"bundle_path": str(CI_BASELINE)}},
            },
        )
        ok_resp = _read_rpc(proc)
        payload = json.loads(ok_resp["result"]["content"][0]["text"])
        assert payload["status"] == "ok"
        assert payload["pass_pow_k"] == 1.0

        # 5. call_tool extra privileged arg MUST be rejected without echoing secret
        fake_secret = "sk-" + "mcp-leak-guard-0123456789abcdef"
        _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "run_counterfactual_replay",
                    "arguments": {
                        "bundle_path": str(CI_BASELINE),
                        "trace_id": "t0",
                        "from_step": 0,
                        "intervention": {"inject_hint": fake_secret},
                        "allow_live": True,
                    },
                },
            },
        )
        deny_resp = _read_rpc(proc)
        deny_text = deny_resp["result"]["content"][0]["text"]
        assert fake_secret not in deny_text
        deny_payload = json.loads(deny_text)
        assert deny_payload["status"] == "error"
        assert deny_payload["error_code"] == "unexpected_argument"

        # 6. call_tool validation error must NOT echo raw sensitive input
        _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "get_metrics",
                    "arguments": {"bundle_path": str(CI_BASELINE), "k": fake_secret},
                },
            },
        )
        val_resp = _read_rpc(proc)
        val_text = val_resp["result"]["content"][0]["text"]
        assert fake_secret not in val_text
        assert json.loads(val_text)["status"] == "error"

        # Close stdin for clean EOF shutdown.
        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read() if proc.stderr else ""
        ret = proc.wait(timeout=10)
        assert ret == 0, f"mcp server exited {ret}; stderr={stderr}"
        assert fake_secret not in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_mcp_and_skills_cli_wiring(tmp_path: Path) -> None:
    runner = CliRunner()

    # mcp --allow-live missing --max-budget-usd -> exit 2 (registered, NOT unknown command!).
    r1 = runner.invoke(app, ["mcp", "--allow-live"])
    assert r1.exit_code == 2
    assert "No such command" not in r1.output
    assert "max-budget-usd" in r1.output.lower()

    # mcp --allow-live with budget still refused cleanly until CLI responder exists.
    r2 = runner.invoke(app, ["mcp", "--allow-live", "--max-budget-usd", "1.0"])
    assert r2.exit_code == 2
    assert "No such command" not in r2.output
    assert "responder" in r2.output.lower()

    # skills path
    r3 = runner.invoke(app, ["skills", "path"])
    assert r3.exit_code == 0
    assert "agenteval-run" in r3.output
    assert "agenteval-analyst" in r3.output

    # skills install --target dir --dest
    dest = tmp_path / "inst"
    r4 = runner.invoke(app, ["skills", "install", "--target", "dir", "--dest", str(dest)])
    assert r4.exit_code == 0
    assert (dest / "agenteval-run" / "SKILL.md").is_file()
    assert (dest / "agenteval-analyst" / "SKILL.md").is_file()
