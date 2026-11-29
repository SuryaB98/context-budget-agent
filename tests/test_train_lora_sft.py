"""Offline unit tests for `src/train_lora_sft.py` ([CBA-16])."""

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
from src.build_sft_dataset import DataLeakageError  # noqa: E402
from src.train_lora_sft import (  # noqa: E402
    DEFAULT_LORA_TARGET_MODULES,
    LoRATrainConfig,
    build_2x2_ablation_grid,
    collate_masked_lists,
    main as train_main,
    prepare_tokenized_splits,
    tokenize_and_mask_example,
    validate_sft_rows_zero_leakage,
)


@pytest.fixture(scope="module")
def tokenizer():
    return count_tokens.load_tokenizer("Qwen/Qwen3-1.7B")


def _sample_tool_example(task_id: str = "3") -> dict[str, Any]:
    tools = json.loads((CONFIGS / "retail_tools_openai.json").read_text(encoding="utf-8"))[:2]
    return {
        "example_id": f"ep_{task_id}__t1",
        "task_id": task_id,
        "prompt_messages": [
            {"role": "system", "content": "You are a helpful retail agent."},
            {"role": "user", "content": "Please look up my account using email alice@example.com."},
        ],
        "completion_message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "find_user_id_by_email",
                        "arguments": '{"email": "alice@example.com"}',
                    },
                }
            ],
        },
        "tools": tools,
    }


def _sample_text_example(task_id: str = "4") -> dict[str, Any]:
    return {
        "example_id": f"ep_{task_id}__t2",
        "task_id": task_id,
        "prompt_messages": [
            {"role": "system", "content": "You are a helpful retail agent."},
            {"role": "user", "content": "Cancel order #W123."},
        ],
        "completion_message": {
            "role": "assistant",
            "content": "Before I cancel order #W123, please confirm that you would like me to proceed.",
        },
        "tools": [],
    }


def test_2x2_ablation_grid_config_and_vllm_cmd() -> None:
    grid = build_2x2_ablation_grid(model_name="Qwen/Qwen3-1.7B")
    assert len(grid) == 4
    pairs = {(c.data_pct, c.lora_r, c.effective_lora_alpha) for c in grid}
    assert pairs == {(50, 8, 16), (50, 32, 64), (100, 8, 16), (100, 32, 64)}
    for cfg in grid:
        assert cfg.target_modules == DEFAULT_LORA_TARGET_MODULES
        cmd = cfg.vllm_serve_command()
        assert "setup/run_vllm_runpod.sh Qwen/Qwen3-1.7B 8000 12288 on" in cmd
        assert cfg.run_name in cmd


def test_exact_assistant_turn_loss_masking_with_qwen3_tokenizer(tokenizer) -> None:
    for ex in (_sample_tool_example("3"), _sample_text_example("4")):
        tok = tokenize_and_mask_example(tokenizer, ex, max_seq_length=6144)
        p_len = tok["prompt_tokens"]
        c_len = tok["completion_tokens"]
        assert p_len > 0
        assert c_len > 0
        assert len(tok["input_ids"]) == p_len + c_len
        assert len(tok["labels"]) == p_len + c_len
        assert tok["truncated"] is False

        # All prompt tokens MUST be masked with -100
        assert all(lbl == -100 for lbl in tok["labels"][:p_len])
        # All assistant completion tokens MUST be unmasked and match input_ids
        assert tok["labels"][p_len:] == tok["input_ids"][p_len:]

        decoded_target = tokenizer.decode(tok["labels"][p_len:], skip_special_tokens=False)
        if ex["completion_message"].get("tool_calls"):
            assert "find_user_id_by_email" in decoded_target
            assert "<tool_call>" in decoded_target
        else:
            assert "please confirm" in decoded_target.lower()


def test_left_prompt_truncation_preserves_assistant_completion(tokenizer) -> None:
    ex = _sample_tool_example("3")
    full = tokenize_and_mask_example(tokenizer, ex, max_seq_length=6144)
    tight_limit = full["completion_tokens"] + 12

    clipped = tokenize_and_mask_example(tokenizer, ex, max_seq_length=tight_limit)
    assert clipped["truncated"] is True
    assert len(clipped["input_ids"]) == tight_limit
    assert clipped["completion_tokens"] == full["completion_tokens"]
    assert clipped["prompt_tokens"] == 12
    assert clipped["labels"][:12] == [-100] * 12
    assert clipped["labels"][12:] == full["labels"][full["prompt_tokens"] :]


def test_collator_pads_labels_with_ignore_index(tokenizer) -> None:
    f1 = tokenize_and_mask_example(tokenizer, _sample_tool_example("3"))
    f2 = tokenize_and_mask_example(tokenizer, _sample_text_example("4"))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batch = collate_masked_lists([f1, f2], pad_token_id=int(pad_id))

    max_len = max(len(f1["input_ids"]), len(f2["input_ids"]))
    assert len(batch["input_ids"][0]) == max_len
    assert len(batch["input_ids"][1]) == max_len
    shorter_idx = 1 if len(f2["input_ids"]) < len(f1["input_ids"]) else 0
    shorter_orig_len = min(len(f1["input_ids"]), len(f2["input_ids"]))
    assert all(x == int(pad_id) for x in batch["input_ids"][shorter_idx][shorter_orig_len:])
    assert all(x == 0 for x in batch["attention_mask"][shorter_idx][shorter_orig_len:])
    assert all(x == -100 for x in batch["labels"][shorter_idx][shorter_orig_len:])


def test_train_lora_dry_run_and_leakage_rejection(tmp_path: Path, tokenizer) -> None:
    # 1. Leakage check rejects eval task "0"
    with pytest.raises(DataLeakageError, match="held-out eval tasks"):
        validate_sft_rows_zero_leakage(
            [_sample_tool_example("0")],
            split_json=CONFIGS / "retail_task_split.json",
        )

    # 2. Valid train tasks ("3", "4", "5", "13", "14") pass task-grouped train/val split & dry-run CLI
    train_rows = [
        _sample_tool_example("3"),
        _sample_text_example("4"),
        _sample_tool_example("5"),
        _sample_text_example("13"),
        _sample_tool_example("14"),
    ]
    jsonl_path = tmp_path / "sft_train_100.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    log_path = tmp_path / "ablation_logs.json"

    cfg = LoRATrainConfig(
        run_name="test_r8_100pct",
        dataset_path=str(jsonl_path),
        split_json=str(CONFIGS / "retail_task_split.json"),
        lora_r=8,
    )
    prep = prepare_tokenized_splits(train_rows, tokenizer, cfg)
    assert prep["leakage_check"]["eval_task_overlap"] == 0
    assert prep["num_train_examples"] >= 4
    assert prep["num_val_examples"] >= 1
    assert 0.0 < prep["supervised_token_ratio"] < 1.0

    rc = train_main(
        [
            "--preset",
            "single",
            "--model",
            "Qwen/Qwen3-1.7B",
            "--dataset",
            str(jsonl_path),
            "--rank",
            "8",
            "--split-json",
            str(CONFIGS / "retail_task_split.json"),
            "--log-out",
            str(log_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    logs = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(logs) == 1
    assert logs[0]["mode"] == "dry_run"
    assert logs[0]["config"]["effective_lora_alpha"] == 16
    assert logs[0]["leakage_check"]["eval_task_overlap"] == 0
