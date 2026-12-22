"""Prepare idempotent Phase 4 benchmark datasets (Who&When pinned + 15-task tau2 suite)."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

from agent_eval_workbench.datasets import (
    Tau2AirlineEnv,
    Tau2DatasetLoader,
    Tau2RetailEnv,
    Tau2TelecomEnv,
)
from agent_eval_workbench.datasets.tau2_reward import BenchmarkRewardPolicy
from agent_eval_workbench.schemas.primitives import canonical_json

ROOT = Path(__file__).resolve().parent.parent
WHO_DIR = ROOT / "data" / "cache" / "who_and_when"
WHO_SHA = "1bcbbd96ba563400cededae6189833b8ea59dcae"
TAU2_OUT = ROOT / "data" / "cache" / "tau2" / "phase4_tasks.json"


def _load_fixture_tasks(name: str) -> list[dict[str, Any]]:
    data = json.loads((ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8"))
    return [copy.deepcopy(t) for t in data["tasks"]]


def _build_retail_tasks() -> list[dict[str, Any]]:
    base_list = _load_fixture_tasks("tau2_retail_sample.json")
    t1 = base_list[0]  # retail-db-cancel-modify-001 (base DB)
    t2 = base_list[1]  # retail-comm-002 (base COMMUNICATE)
    t3 = base_list[2]  # retail-stress-decoy-003 (stress DB/decoy)

    # t4: base DB — single pending order cancellation with identity lookup
    t4 = copy.deepcopy(t1)
    t4.update(
        task_id="retail-base-cancel-only-004",
        suite_type="base",
        reward_basis=["DB"],
        user_instructions=(
            "Hi, I'm Bob Rivera (ZIP 10001). Please cancel my pending order o_2001 "
            "because I ordered the wrong size."
        ),
        hidden_instructions=None,
        initial_state={
            "users": {
                "u_bob": {
                    "user_id": "u_bob",
                    "name": "Bob Rivera",
                    "zip_code": "10001",
                    "email": "bob@example.com",
                    "payment_methods": [{"payment_method_id": "pm_bob_1", "last4": "1111"}],
                }
            },
            "orders": {
                "o_2001": {
                    "order_id": "o_2001",
                    "user_id": "u_bob",
                    "status": "pending",
                    "shipping_address": "10 Broadway, New York, NY 10001",
                    "items": [
                        {
                            "item_id": "i_2001a",
                            "product_id": "p_shirt",
                            "name": "Cotton Shirt",
                            "quantity": 1,
                        }
                    ],
                    "total": 45.0,
                }
            },
            "products": {
                "p_shirt": {"product_id": "p_shirt", "name": "Cotton Shirt", "price": 45.0}
            },
        },
        reference_actions=[
            {
                "tool_name": "cancel_pending_order",
                "arguments": {"order_id": "o_2001", "reason": "ordered wrong size"},
            }
        ],
        scripted_turns=["Hi, I'm Bob Rivera (ZIP 10001). Please cancel pending order o_2001."],
    )

    # t5: base DB — modify shipping address on pending order
    t5 = copy.deepcopy(t4)
    t5.update(
        task_id="retail-base-address-005",
        suite_type="base",
        reward_basis=["DB"],
        user_instructions=(
            "Hi, I'm Carol Lin (ZIP 98101). Please update the shipping address for "
            "pending order o_3001 to 400 Pine St, Seattle, WA 98101."
        ),
        initial_state={
            "users": {
                "u_carol": {
                    "user_id": "u_carol",
                    "name": "Carol Lin",
                    "zip_code": "98101",
                    "email": "carol@example.com",
                    "payment_methods": [{"payment_method_id": "pm_c_1", "last4": "8888"}],
                }
            },
            "orders": {
                "o_3001": {
                    "order_id": "o_3001",
                    "user_id": "u_carol",
                    "status": "pending",
                    "shipping_address": "100 Main St, Seattle, WA 98101",
                    "items": [
                        {
                            "item_id": "i_3001a",
                            "product_id": "p_lamp",
                            "name": "Desk Lamp",
                            "quantity": 1,
                        }
                    ],
                    "total": 59.0,
                }
            },
            "products": {"p_lamp": {"product_id": "p_lamp", "name": "Desk Lamp", "price": 59.0}},
        },
        reference_actions=[
            {
                "tool_name": "modify_pending_order_address",
                "arguments": {
                    "order_id": "o_3001",
                    "address": "400 Pine St, Seattle, WA 98101",
                },
            }
        ],
        scripted_turns=["Update shipping address on o_3001 to 400 Pine St, Seattle, WA 98101."],
    )
    return [t1, t2, t3, t4, t5]


def _build_airline_tasks() -> list[dict[str, Any]]:
    base_list = _load_fixture_tasks("tau2_airline_sample.json")
    t1 = base_list[0]  # airline-db-cancel-update-001 (base DB)
    t2 = base_list[1]  # airline-stress-policy-decoy-002 (stress DB)

    base_state = t1["initial_state"]
    # t3: base DB — cancel reservation only
    t3 = {
        "task_id": "airline-base-cancel-003",
        "domain": "airline",
        "suite_type": "base",
        "reward_basis": ["DB"],
        "user_instructions": (
            "Hi, I'm Maya Chen (user_100). Please cancel reservation res_1001. Do not change "
            "reservation res_1002."
        ),
        "hidden_instructions": None,
        "initial_state": copy.deepcopy(base_state),
        "reference_actions": [
            {"tool_name": "cancel_reservation", "arguments": {"reservation_id": "res_1001"}}
        ],
        "scripted_turns": ["Please cancel reservation res_1001 only."],
    }

    # t4: base DB — update baggages only
    t4 = {
        "task_id": "airline-base-baggages-004",
        "domain": "airline",
        "suite_type": "base",
        "reward_basis": ["DB"],
        "user_instructions": (
            "Hi, I'm Maya Chen (user_100). Please update reservation res_1002 to have "
            "3 total baggages and 2 nonfree baggages. Keep the same flights."
        ),
        "hidden_instructions": None,
        "initial_state": copy.deepcopy(base_state),
        "reference_actions": [
            {
                "tool_name": "update_reservation_baggages",
                "arguments": {
                    "reservation_id": "res_1002",
                    "total_baggages": 3,
                    "nonfree_baggages": 2,
                },
            }
        ],
        "scripted_turns": ["Update res_1002 to 3 total baggages and 2 nonfree baggages."],
    }

    # t5: base DB — rebook flight FL100 -> FL400 (SFO->JFK)
    t5 = {
        "task_id": "airline-base-rebook-005",
        "domain": "airline",
        "suite_type": "base",
        "reward_basis": ["DB"],
        "user_instructions": (
            "Hi, I'm Maya Chen (user_100). Please change reservation res_1001 from flight FL100 "
            "to flight FL400 (SFO to JFK on 2026-12-22), keeping cabin economy and 2 total "
            "baggages (0 nonfree)."
        ),
        "hidden_instructions": None,
        "initial_state": copy.deepcopy(base_state),
        "reference_actions": [
            {
                "tool_name": "update_reservation_flights",
                "arguments": {
                    "reservation_id": "res_1001",
                    "cabin": "economy",
                    "flights": [
                        {
                            "flight_number": "FL400",
                            "origin": "SFO",
                            "destination": "JFK",
                            "date": "2026-12-22",
                        }
                    ],
                },
            }
        ],
        "scripted_turns": ["Rebook res_1001 to flight FL400 in economy."],
    }
    return [t1, t2, t3, t4, t5]


def _build_telecom_tasks() -> list[dict[str, Any]]:
    base_list = _load_fixture_tasks("tau2_telecom_sample.json")
    t1 = base_list[0]  # telecom-env-assertion-001 (base ENV_ASSERTION)
    t2 = base_list[1]  # telecom-stress-policy-decoy-002 (stress ENV_ASSERTION)

    # t3: base ENV_ASSERTION — disable roaming
    t3 = {
        "task_id": "telecom-base-roaming-off-003",
        "domain": "telecom",
        "suite_type": "base",
        "reward_basis": ["ENV_ASSERTION"],
        "user_instructions": (
            "Hi, I'm Dana Park (cust_001). I'm back from traveling; please turn off data "
            "roaming on line line_001."
        ),
        "hidden_instructions": None,
        "initial_state": copy.deepcopy(t1["initial_state"]),
        "reference_actions": [
            {
                "tool_name": "toggle_data_roaming",
                "arguments": {"line_id": "line_001", "enabled": False},
            }
        ],
        "env_assertions": [
            {
                "table": "lines",
                "row_id": "line_001",
                "field": "data_roaming_enabled",
                "equals": False,
            }
        ],
        "scripted_turns": ["Please disable data roaming on line_001."],
    }

    # t4: base ENV_ASSERTION — refuel data by 1000 MB
    t4_state = copy.deepcopy(t1["initial_state"])
    t4 = {
        "task_id": "telecom-base-refuel-004",
        "domain": "telecom",
        "suite_type": "base",
        "reward_basis": ["ENV_ASSERTION"],
        "user_instructions": (
            "Hi, I'm Dana Park (cust_001). Please add 1000 MB of extra data to line line_001."
        ),
        "hidden_instructions": None,
        "initial_state": t4_state,
        "reference_actions": [
            {"tool_name": "refuel_data", "arguments": {"line_id": "line_001", "amount_mb": 1000}}
        ],
        "env_assertions": [
            {"table": "lines", "row_id": "line_001", "field": "refueled_mb", "equals": 1000}
        ],
        "scripted_turns": ["Please refuel 1000 MB on line_001."],
    }

    # t5: base ENV_ASSERTION — restore data & disable roaming together
    t5 = {
        "task_id": "telecom-base-restore-roam-005",
        "domain": "telecom",
        "suite_type": "base",
        "reward_basis": ["ENV_ASSERTION"],
        "user_instructions": (
            "Hi, I'm Dana Park (cust_001). On line line_001, please restore mobile data "
            "AND disable data roaming."
        ),
        "hidden_instructions": None,
        "initial_state": copy.deepcopy(t1["initial_state"]),
        "reference_actions": [
            {"tool_name": "restore_mobile_data", "arguments": {"line_id": "line_001"}},
            {
                "tool_name": "toggle_data_roaming",
                "arguments": {"line_id": "line_001", "enabled": False},
            },
        ],
        "env_assertions": [
            {
                "table": "lines",
                "row_id": "line_001",
                "field": "mobile_data_restored",
                "equals": True,
            },
            {
                "table": "lines",
                "row_id": "line_001",
                "field": "data_roaming_enabled",
                "equals": False,
            },
        ],
        "scripted_turns": ["Restore mobile data and turn off roaming on line_001."],
    }
    return [t1, t2, t3, t4, t5]


def _verify_tasks(path: Path) -> None:
    env_cls = {"retail": Tau2RetailEnv, "airline": Tau2AirlineEnv, "telecom": Tau2TelecomEnv}
    policy = BenchmarkRewardPolicy()
    ds = Tau2DatasetLoader.load(path)
    for task in ds.tasks:
        env = env_cls[task.domain](task.initial_state)
        for idx, act in enumerate(task.reference_actions):
            res = env.execute_tool(task.task_id, idx, act.tool_name, act.arguments)
            if res.status != "ok":
                raise RuntimeError(f"reference action failed on {task.task_id}: {res.output}")
        ev = policy.evaluate(
            task,
            env=env,
            initial_state=task.initial_state,
            agent_output=" ".join(task.communicate_criteria or ("Done.",)),
            tool_calls=[
                {"tool_name": a.tool_name, "arguments": dict(a.arguments)}
                for a in task.reference_actions
            ],
        )
        if ev.benchmark_passed is not True:
            raise RuntimeError(f"reference reward failed on {task.task_id}: {ev}")
    print(f"Verified {len(ds.tasks)}/15 tasks pass reference_actions + BenchmarkRewardPolicy")


def ensure_who_and_when() -> None:
    if not (WHO_DIR / ".git").exists():
        WHO_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ag2ai/Agents_Failure_Attribution.git",
                str(WHO_DIR),
            ],
            check=True,
        )
    sha = subprocess.check_output(
        ["git", "-C", str(WHO_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    if sha != WHO_SHA:
        print(f"WARNING: Who&When SHA is {sha}, expected {WHO_SHA}")
    else:
        print(f"Who&When verified at pinned commit {sha}")


def main() -> None:
    ensure_who_and_when()
    tasks = _build_retail_tasks() + _build_airline_tasks() + _build_telecom_tasks()
    # Validate unique task IDs and deterministic JSON dump
    assert len(tasks) == 15
    assert len({t["task_id"] for t in tasks}) == 15
    payload = {
        "suite_type": "base",
        "dataset_version": "tau2-phase4-3domain-15task-1.0.0",
        "split": "test",
        "sampling_policy": "stratified_3domain_5each_with_stress_decoys",
        "sampling_seed": 42,
        "tasks": tasks,
    }
    TAU2_OUT.parent.mkdir(parents=True, exist_ok=True)
    TAU2_OUT.write_text(canonical_json(payload) + "\n", encoding="utf-8")
    _verify_tasks(TAU2_OUT)
    print(f"Wrote {TAU2_OUT}")


if __name__ == "__main__":
    main()
