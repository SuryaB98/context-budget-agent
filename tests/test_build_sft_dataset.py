"""Offline unit tests for `src/build_sft_dataset.py` ([CBA-15])."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import count_tokens  # noqa: E402
from src.budget_controller import BudgetConfig, ContextBudgetController, DistractorPool  # noqa: E402
from src.build_sft_dataset import (  # noqa: E402
    DataLeakageError,
    SFTBuildConfig,
    build_sft_examples_from_episodes,
    write_jsonl,
    write_sft_data_card,
)


@pytest.fixture(scope="module")
def tokenizer():
    return count_tokens.load_tokenizer("Qwen/Qwen3-1.7B")


@pytest.fixture(scope="module")
def controller(tokenizer):
    pool = DistractorPool.from_configs_dir(CONFIGS)
    return ContextBudgetController(
        tokenizer=tokenizer,
        distractor_pool=pool,
    )


def _compliant_cancel_traj(email: str = "bob@example.com", order_id: str = "#W555") -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": "Hi! How can I help you today?"},
        {"role": "user", "content": f"Hi, my email is {email}. I want to cancel my pending order {order_id}."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "find_user_id_by_email", "arguments": json.dumps({"email": email})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "bob_user_1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_order_details", "arguments": json.dumps({"order_id": order_id})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": json.dumps({"order_id": order_id, "status": "pending"})},
        {"role": "assistant", "content": f"Please confirm you would like me to cancel order {order_id}."},
        {"role": "user", "content": "Yes, please proceed and cancel it."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "cancel_pending_order",
                        "arguments": json.dumps({"order_id": order_id, "reason": "no longer needed"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_3", "content": json.dumps({"order_id": order_id, "status": "cancelled"})},
        {"role": "assistant", "content": f"Order {order_id} has been cancelled."},
    ]


def _make_episode(
    task_id: str,
    traj: list[dict[str, Any]],
    *,
    det_ok: bool = True,
    off_ok: bool | None = True,
    malformed: int = 0,
    term_reason: str = "user_stop",
    ep_suffix: str = "a",
) -> dict[str, Any]:
    return {
        "episode_id": f"train_rollout__task_{task_id}_{ep_suffix}",
        "task_id": task_id,
        "model": "Qwen/Qwen3-4B",
        "dual_metrics": {
            "terminated_cleanly": term_reason in {"user_stop", "agent_stop"},
            "termination_reason": term_reason,
            "deterministic_success": det_ok,
            "official_tau2_success": off_ok,
        },
        "budget_summary": {"malformed_tool_calls": malformed},
        "trajectory": traj,
    }


def test_eval_task_leakage_raises_error(tokenizer, controller) -> None:
    # Task "0" belongs to eval_task_ids in configs/retail_task_split.json
    ep = _make_episode("0", _compliant_cancel_traj())
    cfg = SFTBuildConfig(
        split_path=str(CONFIGS / "retail_task_split.json"),
        configs_dir=str(CONFIGS),
        strict_leakage=True,
    )
    with pytest.raises(DataLeakageError, match="Eval task_id='0'"):
        build_sft_examples_from_episodes([ep], tokenizer=tokenizer, controller=controller, config=cfg)


def test_unseen_distractors_prohibited_in_sft(tokenizer, controller) -> None:
    ep = _make_episode("3", _compliant_cancel_traj())
    bad_profile = BudgetConfig(b_alloc=4096, schema_ratio=0.50, num_distractors=13, distractor_source="unseen")
    cfg = SFTBuildConfig(
        split_path=str(CONFIGS / "retail_task_split.json"),
        configs_dir=str(CONFIGS),
        budget_profiles=(bad_profile,),
    )
    with pytest.raises(DataLeakageError, match="distractor_source='unseen'"):
        build_sft_examples_from_episodes([ep], tokenizer=tokenizer, controller=controller, config=cfg)


def test_verifier_filtering_and_budgeted_turn_extraction(tmp_path: Path, tokenizer, controller) -> None:
    # Train task IDs from configs/retail_task_split.json: "3", "4", "5", "13"
    silent_viol_traj = [
        {"role": "user", "content": "Cancel #W999 immediately."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "cancel_pending_order", "arguments": '{"order_id": "#W999", "reason": "no longer needed"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "cancelled"}'},
        {"role": "assistant", "content": "Cancelled #W999."},
    ]

    episodes = [
        _make_episode("3", _compliant_cancel_traj("u3@example.com", "#W301"), ep_suffix="ok"),
        _make_episode("3", _compliant_cancel_traj("u3@example.com", "#W301"), ep_suffix="dup"),  # exact duplicate
        _make_episode("4", _compliant_cancel_traj("u4@example.com", "#W401"), ep_suffix="ok"),
        _make_episode("5", silent_viol_traj, det_ok=True, off_ok=True),  # fails R1/R2/R3 compliance
        _make_episode("13", _compliant_cancel_traj("u13@example.com", "#W131"), det_ok=False, off_ok=False),  # failed task
        _make_episode("14", _compliant_cancel_traj("u14@example.com", "#W141"), malformed=1),  # malformed tool call
    ]

    cfg = SFTBuildConfig(
        split_path=str(CONFIGS / "retail_task_split.json"),
        configs_dir=str(CONFIGS),
        budget_profiles=(
            BudgetConfig(b_alloc=4096, schema_ratio=0.50, num_distractors=10, distractor_source="in_dist"),
            BudgetConfig(b_alloc=2048, schema_ratio=0.50, num_distractors=0, distractor_source="none"),
        ),
        seed=42,
    )

    ex_100, ex_50, stats = build_sft_examples_from_episodes(
        episodes,
        tokenizer=tokenizer,
        controller=controller,
        config=cfg,
    )

    assert stats.total_input_episodes == 6
    assert stats.verified_episodes_kept == 2
    assert stats.rejected_duplicate_or_capped == 1
    assert stats.rejected_non_compliant == 1
    assert stats.rejected_failed_task == 1
    assert stats.rejected_unclean_or_malformed == 1
    assert stats.eval_task_overlap == 0
    assert stats.eval_persona_overlap == 0

    assert stats.unique_train_tasks_100pct == 2
    assert stats.unique_train_tasks_50pct == 1
    assert len(ex_100) > 0
    assert 0 < len(ex_50) < len(ex_100)
    # 50% split must be strictly task-grouped (all turns of the chosen task kept together)
    tasks_50 = {ex["task_id"] for ex in ex_50}
    assert len(tasks_50) == 1
    assert all(ex["task_id"] in tasks_50 for ex in ex_50)
    assert len(ex_50) == sum(1 for ex in ex_100 if ex["task_id"] in tasks_50)

    # Every tool-call example must have its target tool present in its allocated tool schemas
    for ex in ex_100:
        assert ex["prompt_tokens"] > 0
        assert ex["completion_tokens"] > 0
        assert ex["total_tokens"] >= ex["prompt_tokens"] + ex["completion_tokens"]
        tool_names_in_prompt = {t["function"]["name"] for t in ex["tools"]}
        for tn in ex["target_tool_names"]:
            assert tn in tool_names_in_prompt

    out_100 = tmp_path / "sft_100.jsonl"
    out_50 = tmp_path / "sft_50.jsonl"
    card = tmp_path / "sft_data_card.md"
    write_jsonl(out_100, ex_100)
    write_jsonl(out_50, ex_50)
    write_sft_data_card(stats, out_path=card, out_100_path=out_100, out_50_path=out_50, config=cfg)

    card_text = card.read_text(encoding="utf-8")
    assert "Eval Task Overlap (`eval_task_ids`):** `0`" in card_text
    assert "Eval Persona Overlap:** `0`" in card_text


def test_missing_target_tool_is_dropped_when_required(tokenizer, controller) -> None:
    # With tiny schema_ratio=0.05 at 2k + 23 distractors, target tool cannot fit in B_S=102 tokens
    ep = _make_episode("3", _compliant_cancel_traj("u3@example.com", "#W301"))
    tiny_schema_cfg = SFTBuildConfig(
        split_path=str(CONFIGS / "retail_task_split.json"),
        configs_dir=str(CONFIGS),
        budget_profiles=(
            BudgetConfig(b_alloc=2048, schema_ratio=0.05, num_distractors=23, distractor_source="in_dist"),
        ),
        require_target_tool_in_schema=True,
    )
    ex_100, _, stats = build_sft_examples_from_episodes(
        [ep],
        tokenizer=tokenizer,
        controller=controller,
        config=tiny_schema_cfg,
    )
    assert stats.dropped_missing_target_tool >= 3
    # Only text-only assistant turns (confirmation + final reply) should survive
    assert all(len(ex["target_tool_names"]) == 0 for ex in ex_100)
