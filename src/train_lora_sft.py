#!/usr/bin/env python3
"""
[CBA-16] LoRA SFT Trainer & 2x2 Ablation Grid Runner (`src/train_lora_sft.py`).

Trains Qwen3 LoRA adapters with exact assistant-turn loss masking (`labels[:prompt_len] = -100`):
  - 2x2 ablation grid on `Qwen/Qwen3-1.7B`:
      DataSize in {50%, 100%} x LoRA Rank r in {8, 32} (`lora_alpha = 2 * r`)
  - Best-rank adapter on `Qwen/Qwen3-4B` (`100%`)
  - Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
  - Precision: `bf16` + gradient checkpointing (fits comfortably in 24 GB VRAM)
  - Hard leakage check: refuses to train if any `task_id` in the JSONL overlaps `eval_task_ids`.

All `torch` / `peft` imports are lazy so tokenization, assistant-turn loss masking,
collation, leakage assertions, and `--dry-run` execute 100% offline on CPU.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.build_sft_dataset import DataLeakageError, load_split_guards  # noqa: E402


DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LoRATrainConfig:
    run_name: str
    model_name: str = "Qwen/Qwen3-1.7B"
    dataset_path: str = "data/sft_train_100pct.jsonl"
    data_pct: int = 100
    output_dir: str = "/workspace/adapters/qwen3_1.7b_r32_100pct"
    split_json: str = "configs/retail_task_split.json"
    lora_r: int = 32
    lora_alpha: int | None = None  # Defaults to 2 * lora_r
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    max_seq_length: int = 6144
    num_train_epochs: float = 3.0
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    val_task_fraction: float = 0.10
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42

    @property
    def effective_lora_alpha(self) -> int:
        return self.lora_alpha if self.lora_alpha is not None else 2 * self.lora_r

    def vllm_serve_command(self, port: int = 8000, max_model_len: int = 12288) -> str:
        return (
            f"bash setup/run_vllm_runpod.sh {self.model_name} {port} {max_model_len} on "
            f'"{self.run_name}={self.output_dir}"'
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_lora_alpha"] = self.effective_lora_alpha
        d["target_modules"] = list(self.target_modules)
        return d


def build_2x2_ablation_grid(
    *,
    model_name: str = "Qwen/Qwen3-1.7B",
    data_50_path: str = "data/sft_train_50pct.jsonl",
    data_100_path: str = "data/sft_train_100pct.jsonl",
    adapters_root: str = "/workspace/adapters",
    split_json: str = "configs/retail_task_split.json",
    seed: int = 42,
) -> list[LoRATrainConfig]:
    """Build the 4-run 2x2 LoRA ablation grid: DataSize in {50%, 100%} x Rank r in {8, 32}."""
    model_slug = model_name.split("/")[-1].lower().replace("-", "_")
    configs: list[LoRATrainConfig] = []
    for data_pct, dpath in ((50, data_50_path), (100, data_100_path)):
        for r in (8, 32):
            run_name = f"{model_slug}_r{r}_{data_pct}pct"
            configs.append(
                LoRATrainConfig(
                    run_name=run_name,
                    model_name=model_name,
                    dataset_path=dpath,
                    data_pct=data_pct,
                    output_dir=str(Path(adapters_root) / run_name),
                    split_json=split_json,
                    lora_r=r,
                    lora_alpha=2 * r,
                    seed=seed,
                )
            )
    return configs


def load_sft_jsonl(path: Path | str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_sft_rows_zero_leakage(
    rows: list[dict[str, Any]],
    split_json: Path | str = "configs/retail_task_split.json",
) -> dict[str, Any]:
    """Hard runtime check asserting zero train/eval task or persona overlap prior to LoRA training."""
    guards = load_split_guards(split_json)
    train_ids: set[str] = guards["train_ids"]
    eval_ids: set[str] = guards["eval_ids"]
    eval_personas: set[str] = guards["eval_personas"]
    task_meta: dict[str, Any] = guards["task_meta"]

    seen_tasks = {str(r["task_id"]).strip() for r in rows if "task_id" in r and r["task_id"] is not None}
    overlap = seen_tasks & eval_ids
    if overlap:
        raise DataLeakageError(f"Refusing to train LoRA on held-out eval tasks: {sorted(overlap)}")

    non_train = seen_tasks - train_ids
    if non_train:
        raise DataLeakageError(f"Refusing to train LoRA on non-train tasks: {sorted(non_train)}")

    seen_personas = {
        str(task_meta[tid]["persona_id"])
        for tid in seen_tasks
        if tid in task_meta and task_meta[tid].get("persona_id")
    }
    p_overlap = seen_personas & eval_personas
    if p_overlap:
        raise DataLeakageError(f"Refusing to train LoRA on held-out eval personas: {sorted(p_overlap)}")

    return {
        "num_examples": len(rows),
        "num_unique_train_tasks": len(seen_tasks),
        "eval_task_overlap": 0,
        "eval_persona_overlap": 0,
    }


def render_example_texts(tokenizer: Any, example: dict[str, Any]) -> tuple[str, str]:
    """Return `(prompt_text, completion_text)` using pre-rendered fields or chat template fallback."""
    if example.get("prompt_text") and example.get("completion_text"):
        return str(example["prompt_text"]), str(example["completion_text"])

    prompt_msgs = example["prompt_messages"]
    comp_msg = example["completion_message"]
    tools = example.get("tools") or None
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        prompt_msgs + [comp_msg],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    if not isinstance(prompt_text, str) or not isinstance(full_text, str):
        raise TypeError("apply_chat_template(tokenize=False) must return str.")
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template full_text does not start with prompt_text.")
    return prompt_text, full_text[len(prompt_text) :]


def tokenize_and_mask_example(
    tokenizer: Any,
    example: dict[str, Any],
    *,
    max_seq_length: int = 6144,
) -> dict[str, Any]:
    """
    Tokenize one SFT example with exact assistant-turn loss masking:
      - Prompt tokens receive label `-100` (masked from cross-entropy loss).
      - Assistant completion tokens (including `<tool_call>...</tool_call>` and `<|im_end|>`)
        receive their exact token IDs as labels.
      - If sequence exceeds `max_seq_length`, trims from the left of the prompt rather than
        truncating the assistant completion.
    """
    prompt_text, completion_text = render_example_texts(tokenizer, example)

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt_text + completion_text, add_special_tokens=False)

    if len(full_ids) >= len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        comp_ids = full_ids[len(prompt_ids) :]
    else:
        comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)

    truncated = False
    if len(comp_ids) >= max_seq_length:
        # Degenerate completion longer than entire window: keep head of completion only
        prompt_ids = []
        comp_ids = comp_ids[:max_seq_length]
        truncated = True
    elif len(prompt_ids) + len(comp_ids) > max_seq_length:
        keep_prompt = max_seq_length - len(comp_ids)
        prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []
        truncated = True

    input_ids = prompt_ids + comp_ids
    attention_mask = [1] * len(input_ids)
    labels = ([-100] * len(prompt_ids)) + list(comp_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(comp_ids),
        "truncated": truncated,
    }


def collate_masked_lists(
    features: list[dict[str, Any]],
    *,
    pad_token_id: int,
) -> dict[str, list[list[int]]]:
    """Pure-Python batch collator padding `input_ids` with `pad_token_id`, `attention_mask` with 0, `labels` with -100."""
    max_len = max(len(f["input_ids"]) for f in features)
    batch_input_ids: list[list[int]] = []
    batch_attn: list[list[int]] = []
    batch_labels: list[list[int]] = []
    for f in features:
        pad_n = max_len - len(f["input_ids"])
        batch_input_ids.append(list(f["input_ids"]) + [pad_token_id] * pad_n)
        batch_attn.append(list(f["attention_mask"]) + [0] * pad_n)
        batch_labels.append(list(f["labels"]) + [-100] * pad_n)
    return {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attn,
        "labels": batch_labels,
    }


def split_train_val_by_task(
    rows: list[dict[str, Any]],
    *,
    val_task_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-split SFT rows by `task_id` into train and internal validation sets."""
    if not rows or val_task_fraction <= 0.0:
        return list(rows), []
    tasks = sorted({str(r["task_id"]) for r in rows if "task_id" in r})
    if len(tasks) < 4:
        return list(rows), []
    rng = random.Random(seed)
    shuffled = list(tasks)
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_task_fraction))
    val_tasks = set(shuffled[:n_val])
    train_rows = [r for r in rows if str(r.get("task_id", "")) not in val_tasks]
    val_rows = [r for r in rows if str(r.get("task_id", "")) in val_tasks]
    return train_rows, val_rows


def prepare_tokenized_splits(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    cfg: LoRATrainConfig,
) -> dict[str, Any]:
    """Validate zero leakage, group-split train/val, and tokenize with assistant-turn loss masking."""
    leakage_info = validate_sft_rows_zero_leakage(rows, cfg.split_json)
    train_rows, val_rows = split_train_val_by_task(
        rows,
        val_task_fraction=cfg.val_task_fraction,
        seed=cfg.seed,
    )
    train_tok = [tokenize_and_mask_example(tokenizer, r, max_seq_length=cfg.max_seq_length) for r in train_rows]
    val_tok = [tokenize_and_mask_example(tokenizer, r, max_seq_length=cfg.max_seq_length) for r in val_rows]

    all_tok = train_tok + val_tok
    total_tokens = sum(len(x["input_ids"]) for x in all_tok)
    supervised_tokens = sum(x["completion_tokens"] for x in all_tok)
    truncated_cnt = sum(1 for x in all_tok if x["truncated"])
    seq_lens = [len(x["input_ids"]) for x in all_tok]

    return {
        "leakage_check": leakage_info,
        "train_features": train_tok,
        "val_features": val_tok,
        "num_train_examples": len(train_tok),
        "num_val_examples": len(val_tok),
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "supervised_token_ratio": round(supervised_tokens / total_tokens, 4) if total_tokens else 0.0,
        "truncated_examples": truncated_cnt,
        "max_observed_seq_len": max(seq_lens) if seq_lens else 0,
        "median_observed_seq_len": int(statistics.median(seq_lens)) if seq_lens else 0,
    }


def run_single_lora_experiment(
    cfg: LoRATrainConfig,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one LoRA SFT training run (or offline CPU `--dry-run` validation)."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import count_tokens  # noqa: E402

    rows = load_sft_jsonl(cfg.dataset_path)
    if not rows:
        raise ValueError(f"SFT dataset is empty: {cfg.dataset_path}")

    tokenizer = count_tokens.load_tokenizer(cfg.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prep = prepare_tokenized_splits(rows, tokenizer, cfg)

    base_summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "mode": "dry_run" if dry_run else "gpu_train",
        "config": cfg.to_dict(),
        "leakage_check": prep["leakage_check"],
        "dataset_summary": {
            "num_train_examples": prep["num_train_examples"],
            "num_val_examples": prep["num_val_examples"],
            "total_tokens": prep["total_tokens"],
            "supervised_tokens": prep["supervised_tokens"],
            "supervised_token_ratio": prep["supervised_token_ratio"],
            "truncated_examples": prep["truncated_examples"],
            "max_observed_seq_len": prep["max_observed_seq_len"],
            "median_observed_seq_len": prep["median_observed_seq_len"],
        },
        "vllm_serve_command": cfg.vllm_serve_command(),
    }

    if dry_run:
        return base_summary

    # Lazy GPU/PyTorch/PEFT imports (only needed on RunPod GPU Window 3)
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = self._items[idx]
            return {
                "input_ids": item["input_ids"],
                "attention_mask": item["attention_mask"],
                "labels": item["labels"],
            }

    pad_id = int(tokenizer.pad_token_id)

    def _torch_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        padded = collate_masked_lists(features, pad_token_id=pad_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in padded.items()}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    dtype = torch.bfloat16 if (cfg.bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.effective_lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params, total_params = model.get_nb_trainable_parameters()

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    has_val = len(prep["val_features"]) > 0

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        bf16=cfg.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.gradient_checkpointing,
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=_ListDataset(prep["train_features"]),
        eval_dataset=_ListDataset(prep["val_features"]) if has_val else None,
        data_collator=_torch_collator,
    )
    train_out = trainer.train()
    eval_metrics = trainer.evaluate() if has_val else {}

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    wall_clock_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    base_summary["training_results"] = {
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / total_params, 4) if total_params else 0.0,
        "train_loss": round(float(train_out.training_loss), 5),
        "eval_loss": round(float(eval_metrics["eval_loss"]), 5) if "eval_loss" in eval_metrics else None,
        "wall_clock_sec": wall_clock_sec,
        "peak_vram_gb": peak_vram_gb,
        "log_history": trainer.state.log_history,
        "adapter_saved_to": str(out_dir),
    }
    return base_summary


def append_ablation_log(log_path: Path | str, entry: dict[str, Any]) -> None:
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if p.exists():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except json.JSONDecodeError:
            existing = []
    # Upsert by (run_name, mode)
    existing = [
        e for e in existing
        if not (e.get("run_name") == entry.get("run_name") and e.get("mode") == entry.get("mode"))
    ]
    existing.append(entry)
    p.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="[CBA-16] Qwen3 LoRA SFT Trainer & 2x2 Ablation Grid.")
    p.add_argument("--preset", choices=["single", "grid_1.7b"], default="single")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--dataset", default="data/sft_train_100pct.jsonl", help="Used when --preset=single.")
    p.add_argument("--data-50", default="data/sft_train_50pct.jsonl", help="Used when --preset=grid_1.7b.")
    p.add_argument("--data-100", default="data/sft_train_100pct.jsonl", help="Used when --preset=grid_1.7b.")
    p.add_argument("--data-pct", type=int, default=100)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--run-name", default=None)
    p.add_argument("--adapters-root", default="/workspace/adapters")
    p.add_argument("--split-json", default="configs/retail_task_split.json")
    p.add_argument("--log-out", default="notes/sft_training_ablation_logs.json")
    p.add_argument("--max-seq-length", type=int, default=6144)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Validate leakage, tokenization, and masking offline on CPU.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.preset == "grid_1.7b":
        configs = build_2x2_ablation_grid(
            model_name=args.model,
            data_50_path=args.data_50,
            data_100_path=args.data_100,
            adapters_root=args.adapters_root,
            split_json=args.split_json,
            seed=args.seed,
        )
    else:
        slug = args.model.split("/")[-1].lower().replace("-", "_")
        run_name = args.run_name or f"{slug}_r{args.rank}_{args.data_pct}pct"
        configs = [
            LoRATrainConfig(
                run_name=run_name,
                model_name=args.model,
                dataset_path=args.dataset,
                data_pct=args.data_pct,
                output_dir=str(Path(args.adapters_root) / run_name),
                split_json=args.split_json,
                lora_r=args.rank,
                lora_alpha=2 * args.rank,
                max_seq_length=args.max_seq_length,
                num_train_epochs=args.epochs,
                learning_rate=args.lr,
                gradient_accumulation_steps=args.grad_accum,
                seed=args.seed,
            )
        ]

    for cfg in configs:
        result = run_single_lora_experiment(cfg, dry_run=args.dry_run)
        append_ablation_log(args.log_out, result)
        ds = result["dataset_summary"]
        print(
            f"[{result['mode']}] {cfg.run_name}: train={ds['num_train_examples']} val={ds['num_val_examples']} "
            f"sup_ratio={ds['supervised_token_ratio']:.3f} max_len={ds['max_observed_seq_len']}"
        )
        print(f"  vLLM serve: {result['vllm_serve_command']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
