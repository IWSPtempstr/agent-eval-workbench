"""Track B: Run Pi coding agent (--mode json) on 3 deterministic pytest bug-fix tasks."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _phase4_common import (  # noqa: E402
    ROOT,
    compute_cost_usd,
    load_pricing,
    load_protocol_fingerprint,
)

from agent_eval_workbench.attribution import Stage2RootCauseLocator  # noqa: E402
from agent_eval_workbench.security import SecretRedactor  # noqa: E402

PI_BIN = "/root/.local/bin/pi"
PI_PROVIDER = "magpie"
PI_MODEL = "commandcode/deepseek/deepseek-v4.1-flash"
WORK_ROOT = Path("/tmp/phase4_pi_tasks")
OUT_PATH = ROOT / "examples" / "benchmarks" / "track_b_pi_coding.json"

TASKS = [
    {
        "task_id": "pi-bugfix-pagination-001",
        "title": "Off-by-one pagination slice & total_pages rounding",
        "files": {
            "paginate.py": (
                "def paginate(items: list, page: int, page_size: int) -> dict:\n"
                "    if page < 1 or page_size < 1:\n"
                "        raise ValueError('page and page_size must be >= 1')\n"
                "    # BUGS: off-by-one start index and wrong total_pages floor division\n"
                "    start = page * page_size\n"
                "    end = start + page_size\n"
                "    total_pages = len(items) // page_size\n"
                "    return {\n"
                "        'items': items[start:end],\n"
                "        'page': page,\n"
                "        'total_pages': total_pages,\n"
                "    }\n"
            ),
            "test_paginate.py": (
                "import pytest\n"
                "from paginate import paginate\n"
                "def test_first_page():\n"
                "    r = paginate([1, 2, 3, 4, 5], page=1, page_size=2)\n"
                "    assert r == {'items': [1, 2], 'page': 1, 'total_pages': 3}\n"
                "def test_last_partial_page():\n"
                "    r = paginate([1, 2, 3, 4, 5], page=3, page_size=2)\n"
                "    assert r == {'items': [5], 'page': 3, 'total_pages': 3}\n"
                "def test_empty():\n"
                "    r = paginate([], page=1, page_size=5)\n"
                "    assert r == {'items': [], 'page': 1, 'total_pages': 0}\n"
                "def test_invalid():\n"
                "    with pytest.raises(ValueError):\n"
                "        paginate([1], page=0, page_size=2)\n"
            ),
        },
        "prompt": (
            "Fix the bugs in paginate.py so that pytest passes all tests in test_paginate.py. "
            "Do not modify test_paginate.py. Run pytest to verify, then summarize briefly."
        ),
    },
    {
        "task_id": "pi-bugfix-money-split-002",
        "title": "Exact integer-cent bill splitting preserving total sum",
        "files": {
            "splitter.py": (
                "from decimal import Decimal\n"
                "def split_amount(total: str, people: int) -> list[str]:\n"
                "    if people <= 0:\n"
                "        raise ValueError('people must be > 0')\n"
                "    # BUG: float rounding loses pennies on 10.00 / 3\n"
                "    share = round(float(total) / people, 2)\n"
                "    return [f'{share:.2f}' for _ in range(people)]\n"
            ),
            "test_splitter.py": (
                "from decimal import Decimal\n"
                "import pytest\n"
                "from splitter import split_amount\n"
                "def test_ten_by_three():\n"
                "    parts = split_amount('10.00', 3)\n"
                "    assert parts == ['3.34', '3.33', '3.33']\n"
                "    assert sum(Decimal(p) for p in parts) == Decimal('10.00')\n"
                "def test_exact_split():\n"
                "    assert split_amount('12.00', 4) == ['3.00', '3.00', '3.00', '3.00']\n"
                "def test_remainder_two():\n"
                "    parts = split_amount('1.01', 3)\n"
                "    assert parts == ['0.34', '0.34', '0.33']\n"
                "def test_invalid_people():\n"
                "    with pytest.raises(ValueError):\n"
                "        split_amount('10.00', 0)\n"
            ),
        },
        "prompt": (
            "Fix splitter.py so split_amount distributes remainder cents to the earliest shares "
            "and sum(parts) exactly equals total using Decimal/integer cents. Do not edit "
            "test_splitter.py. Verify with pytest."
        ),
    },
    {
        "task_id": "pi-bugfix-lru-003",
        "title": "LRU cache eviction & get() recency refresh bug",
        "files": {
            "lru.py": (
                "from collections import OrderedDict\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int):\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be > 0')\n"
                "        self.capacity = capacity\n"
                "        self._data: OrderedDict[str, object] = OrderedDict()\n"
                "    def get(self, key: str):\n"
                "        # BUG: does not mark key as recently used\n"
                "        return self._data.get(key)\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        if key in self._data:\n"
                "            self._data[key] = value\n"
                "            return\n"
                "        if len(self._data) >= self.capacity:\n"
                "            # BUG: pops most recently used instead of least recently used\n"
                "            self._data.popitem(last=True)\n"
                "        self._data[key] = value\n"
            ),
            "test_lru.py": (
                "from lru import LRUCache\n"
                "def test_evicts_lru_after_get():\n"
                "    c = LRUCache(2)\n"
                "    c.put('a', 1)\n"
                "    c.put('b', 2)\n"
                "    assert c.get('a') == 1\n"
                "    c.put('c', 3)\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('a') == 1\n"
                "    assert c.get('c') == 3\n"
                "def test_put_existing_refreshes_recency():\n"
                "    c = LRUCache(2)\n"
                "    c.put('a', 1)\n"
                "    c.put('b', 2)\n"
                "    c.put('a', 10)\n"
                "    c.put('c', 3)\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('a') == 10\n"
            ),
        },
        "prompt": (
            "Fix the LRU eviction and recency bugs in lru.py so pytest passes test_lru.py. "
            "Do not edit test_lru.py. Verify with pytest."
        ),
    },
]


def _parse_pi_ndjson(raw_stdout: str) -> dict[str, Any]:
    events = []
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    steps: list[dict[str, Any]] = []
    tool_calls_count = 0
    seen_tool_signatures: dict[str, int] = {}
    max_repeat = 0
    final_text = ""

    for ev in events:
        etype = ev.get("type")
        if etype == "message_end":
            msg = ev.get("message") or {}
            role = msg.get("role")
            u = msg.get("usage") or {}
            if u:
                usage["input_tokens"] += int(u.get("input") or u.get("input_tokens") or 0)
                usage["cached_input_tokens"] += int(
                    u.get("cacheRead") or u.get("cached_input_tokens") or 0
                )
                usage["output_tokens"] += int(u.get("output") or u.get("output_tokens") or 0)
                usage["reasoning_tokens"] += int(
                    u.get("reasoning") or u.get("reasoning_tokens") or 0
                )
            content_blocks = msg.get("content") or []
            tcs = []
            text_parts = []
            if isinstance(content_blocks, list):
                for idx, blk in enumerate(content_blocks):
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        text_parts.append(str(blk.get("text") or ""))
                    elif btype in ("toolCall", "tool_use"):
                        name = str(blk.get("name") or "")
                        args = blk.get("arguments") or blk.get("input") or {}
                        sig = f"{name}:{json.dumps(args, sort_keys=True)}"
                        seen_tool_signatures[sig] = seen_tool_signatures.get(sig, 0) + 1
                        max_repeat = max(max_repeat, seen_tool_signatures[sig])
                        tcs.append(
                            {
                                "call_id": str(blk.get("id") or f"pi_{len(steps)}_{idx}"),
                                "tool_name": name,
                                "arguments": args if isinstance(args, dict) else {"raw": str(args)},
                            }
                        )
                        tool_calls_count += 1
            elif isinstance(content_blocks, str):
                text_parts.append(content_blocks)
            if role == "assistant":
                joined = "\n".join(text_parts).strip()
                if joined:
                    final_text = joined
                steps.append(
                    {
                        "step_index": len(steps),
                        "actor_id": "pi-coding-agent",
                        "actor_type": "agent",
                        "role": "assistant",
                        "content": joined[:400] or None,
                        "tool_calls": tcs,
                        "tool_outputs": [],
                    }
                )
    return {
        "event_count": len(events),
        "usage": usage,
        "steps": steps,
        "tool_call_count": tool_calls_count,
        "max_repeated_call": max_repeat,
        "final_text": final_text[:500],
    }


def main() -> None:
    redactor = SecretRedactor()
    _, proto_sha = load_protocol_fingerprint()
    pricing = load_pricing()
    locator = Stage2RootCauseLocator()
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    results = []
    for task in TASKS:
        task_dir = WORK_ROOT / task["task_id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in task["files"].items():
            (task_dir / fname).write_text(content, encoding="utf-8")
        print(f"=== Track B (Pi): {task['task_id']} ===", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                PI_BIN,
                "--provider",
                PI_PROVIDER,
                "--model",
                PI_MODEL,
                "--mode",
                "json",
                "--print",
                task["prompt"],
            ],
            cwd=str(task_dir),
            capture_output=True,
            text=True,
            timeout=180,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        parsed = _parse_pi_ndjson(proc.stdout)
        # Verify strictly with deterministic pytest
        pt = subprocess.run(
            ["/root/anaconda3/envs/agent-learning/bin/python", "-m", "pytest", "-q"],
            cwd=str(task_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        passed = pt.returncode == 0
        u = parsed["usage"]
        # Convert pi's exclusive input + cacheRead cleanly for billing estimate
        inp_total = u["input_tokens"] + u["cached_input_tokens"]
        billable = {
            "input_tokens": inp_total,
            "cached_input_tokens": u["cached_input_tokens"],
            "output_tokens": u["output_tokens"],
            "reasoning_tokens": u["reasoning_tokens"],
        }
        cost = compute_cost_usd(billable, pricing)
        cache_rate = round(u["cached_input_tokens"] / inp_total, 4) if inp_total > 0 else 0.0
        trace_id = hashlib.sha256(f"pi:{task['task_id']}".encode()).hexdigest()[:24]
        attr = locator.locate(
            {
                "trace_id": trace_id,
                "task_id": task["task_id"],
                "status": "completed" if proc.returncode == 0 else "error",
                "steps": parsed["steps"],
            }
        )
        rec = {
            "task_id": task["task_id"],
            "title": task["title"],
            "trace_id": trace_id,
            "pi_exit_code": proc.returncode,
            "pytest_passed": passed,
            "pytest_summary": pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else "",
            "wall_ms": wall_ms,
            "event_count": parsed["event_count"],
            "step_count": len(parsed["steps"]),
            "tool_call_count": parsed["tool_call_count"],
            "max_repeated_call": parsed["max_repeated_call"],
            "usage": billable,
            "cost_usd": cost,
            "prefix_cache_hit_rate": cache_rate,
            "attribution": {
                "first_faulty_step": attr.first_faulty_step,
                "verification_status": attr.verification_status,
                "category": (
                    attr.root_cause_candidates[0].category if attr.root_cause_candidates else None
                ),
            },
            "stderr_tail": redactor.redact_text(proc.stderr[-300:]) if proc.stderr else "",
        }
        results.append(rec)
        print(
            f"  -> pytest_passed={passed} steps={rec['step_count']} calls={rec['tool_call_count']} "
            f"max_repeat={rec['max_repeated_call']} cache={cache_rate:.2%} "
            f"cost=${cost:.5f} ms={wall_ms}",
            flush=True,
        )

    n_ok = sum(1 for r in results if r["pytest_passed"])
    tot_cost = sum(r["cost_usd"] for r in results)
    summary = {
        "protocol_sha256": proto_sha,
        "agent": "pi-coding-agent",
        "binary": PI_BIN,
        "version": "1.11.0",
        "provider": PI_PROVIDER,
        "model": PI_MODEL,
        "total_tasks": len(results),
        "passed_tasks": n_ok,
        "pass_rate": round(n_ok / len(results), 4),
        "total_cost_usd": round(tot_cost, 6),
        "cost_per_solved_usd": round(tot_cost / n_ok, 6) if n_ok > 0 else None,
        "avg_cache_hit_rate": round(
            sum(r["prefix_cache_hit_rate"] for r in results) / len(results), 4
        ),
        "tasks": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(redactor.redact_obj(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Track B complete! {n_ok}/{len(results)} passed, cost=${tot_cost:.5f}, saved={OUT_PATH}")


if __name__ == "__main__":
    main()
