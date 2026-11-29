#!/usr/bin/env python3
"""
[CBA-15] Verifier-Filtered Train-Only SFT Trajectory Dataset Builder.

Builds assistant-turn supervised fine-tuning (SFT) datasets strictly from the
58-task training split (`configs/retail_task_split.json -> train_task_ids`):

  1. Strict Zero-Leakage Guards:
     - Asserts zero overlap with `eval_task_ids` (50 tasks) and `excluded_tasks` (6 tasks).
     - Asserts zero persona overlap with held-out evaluation personas.
     - Prohibits `distractor_source == "unseen"` (reserving `banking_knowledge` tools
       strictly for Milestone 7 unseen-tool generalisation).

  2. Dual Verifier Filtering (`TaskSuccess == 1` AND `PolicyCompliant == 1`):
     - Re-verifies every candidate trajectory with `RetailComplianceEngine` (`R1`–`R8`).
     - Retains only cleanly terminated episodes with deterministic success (and official
       tau2 success when present), zero malformed tool calls, and full policy compliance.

  3. Budget-Constrained Multi-Turn Packaging (`2k` & `4k` + In-Distribution Distractors):
     - Re-applies `ContextBudgetController.allocate()` to every prefix `history[:t]` so
       the LoRA adapter learns to act accurately under tight `2k`/`4k` budgets and
       in-distribution distractor pressure.
     - Enforces target-tool visibility: skips turns where tight BM25 schema selection
       dropped the ground-truth tool (never trains the model to hallucinate hidden tools).

  4. Task-Grouped 100% & 50% Splits + Dataset Card:
     - Exports `data/sft_train_100pct.jsonl`, `data/sft_train_50pct.jsonl` (subsampled
       at the `task_id` level so turns from the same task never straddle the split),
       and `notes/sft_data_card.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.budget_controller import (  # noqa: E402
    BudgetConfig,
    ContextBudgetController,
    DistractorPool,
)
from src.compliance_checkers import (  # noqa: E402
    RetailComplianceEngine,
    strip_think_blocks,
)
from src.eval_runner import (  # noqa: E402
    CLEAN_TERMINATION_REASONS,
    strip_boilerplate_greeting,
)


class DataLeakageError(RuntimeError):
    """Raised when held-out eval tasks, eval personas, or unseen distractors enter SFT."""


@dataclass(frozen=True)
class SFTBuildConfig:
    split_path: str = "configs/retail_task_split.json"
    configs_dir: str = "configs"
    tokenizer_name: str = "Qwen/Qwen3-1.7B"
    budget_profiles: tuple[BudgetConfig, ...] = (
        BudgetConfig(
            b_alloc=2048,
            schema_ratio=0.50,
            output_reserve=512,
            num_distractors=10,
            distractor_source="in_dist",
            schema_mode="select",
            history_mode="sliding_window",
            policy_mode="pinned",
            seed=42,
        ),
        BudgetConfig(
            b_alloc=4096,
            schema_ratio=0.50,
            output_reserve=512,
            num_distractors=10,
            distractor_source="in_dist",
            schema_mode="select",
            history_mode="sliding_window",
            policy_mode="pinned",
            seed=42,
        ),
    )
    require_official_when_present: bool = True
    strict_compliance: bool = False  # False -> Tier A unenforced_compliant; True -> Tier A+B
    require_target_tool_in_schema: bool = True
    strip_think: bool = False
    max_episodes_per_task: int = 3
    strict_leakage: bool = True
    subsample_fraction: float = 0.50
    seed: int = 42


@dataclass
class SFTDatasetStats:
    total_input_episodes: int = 0
    rejected_non_train_task: int = 0
    rejected_failed_task: int = 0
    rejected_non_compliant: int = 0
    rejected_unclean_or_malformed: int = 0
    rejected_duplicate_or_capped: int = 0
    verified_episodes_kept: int = 0
    total_candidate_turns: int = 0
    dropped_missing_target_tool: int = 0
    dropped_empty_target_turn: int = 0
    dropped_template_mismatch: int = 0
    examples_100pct: int = 0
    examples_50pct: int = 0
    unique_train_tasks_100pct: int = 0
    unique_train_tasks_50pct: int = 0
    total_train_tasks_available: int = 58
    eval_task_overlap: int = 0
    eval_persona_overlap: int = 0
    tool_call_turns_100pct: int = 0
    text_only_turns_100pct: int = 0
    token_length_stats: dict[str, Any] = field(default_factory=dict)
    profile_example_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_split_guards(split_path: Path | str) -> dict[str, Any]:
    data = json.loads(Path(split_path).read_text(encoding="utf-8"))
    train_ids = {str(t) for t in data["train_task_ids"]}
    eval_ids = {str(t) for t in data["eval_task_ids"]}
    excluded_ids = {str(t["task_id"]) for t in data.get("excluded_tasks", [])}
    task_meta = data.get("task_metadata", {})

    train_personas = {
        str(task_meta[tid]["persona_id"])
        for tid in train_ids
        if tid in task_meta and task_meta[tid].get("persona_id")
    }
    eval_personas = {
        str(task_meta[tid]["persona_id"])
        for tid in eval_ids
        if tid in task_meta and task_meta[tid].get("persona_id")
    }
    allow_transfer_map = {
        str(tid): bool(info.get("uses_transfer", False))
        for tid, info in task_meta.items()
    }
    if not train_ids.isdisjoint(eval_ids):
        raise DataLeakageError("Corrupted split file: train_task_ids overlaps eval_task_ids!")
    if not train_personas.isdisjoint(eval_personas):
        raise DataLeakageError("Corrupted split file: train personas overlap eval personas!")

    return {
        "train_ids": train_ids,
        "eval_ids": eval_ids,
        "excluded_ids": excluded_ids,
        "train_personas": train_personas,
        "eval_personas": eval_personas,
        "task_meta": task_meta,
        "allow_transfer_map": allow_transfer_map,
    }


def _normalize_openai_assistant_message(
    msg: dict[str, Any],
    *,
    strip_think: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Normalize an assistant turn into clean OpenAI format and return called tool names."""
    raw_content = "" if msg.get("content") is None else str(msg.get("content"))
    content = strip_think_blocks(raw_content) if strip_think else raw_content

    raw_calls = msg.get("tool_calls") or []
    norm_calls: list[dict[str, Any]] = []
    tool_names: list[str] = []
    for idx, tc in enumerate(raw_calls):
        if "function" in tc and isinstance(tc["function"], dict):
            name = str(tc["function"].get("name", "")).strip()
            raw_args = tc["function"].get("arguments", "{}")
        else:
            name = str(tc.get("name", "")).strip()
            raw_args = tc.get("arguments", "{}")

        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                args_str = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
            except json.JSONDecodeError:
                args_str = raw_args
        else:
            args_str = "{}"

        if name:
            tool_names.append(name)
            norm_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args_str,
                    },
                }
            )

    out: dict[str, Any] = {"role": "assistant", "content": content}
    if norm_calls:
        out["tool_calls"] = norm_calls
    return out, tool_names


def _normalize_history_message(msg: dict[str, Any]) -> dict[str, Any]:
    role = str(msg.get("role", ""))
    if role == "assistant":
        norm, _ = _normalize_openai_assistant_message(msg, strip_think=False)
        return norm
    if role == "tool":
        out: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": str(msg.get("tool_call_id") or msg.get("id") or ""),
            "content": "" if msg.get("content") is None else str(msg.get("content")),
        }
        if msg.get("name"):
            out["name"] = str(msg["name"])
        return out
    return {
        "role": role,
        "content": "" if msg.get("content") is None else str(msg.get("content")),
    }


def _trajectory_fingerprint(task_id: str, messages: list[dict[str, Any]]) -> str:
    payload = json.dumps({"task_id": task_id, "messages": messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _profile_tag(cfg: BudgetConfig) -> str:
    r_tag = "unconstrained" if cfg.schema_ratio is None else f"r{int(round(cfg.schema_ratio * 100))}"
    return f"b{cfg.b_alloc}_{r_tag}_d{cfg.num_distractors}_{cfg.schema_mode}"


def validate_budget_profiles(profiles: tuple[BudgetConfig, ...]) -> None:
    for cfg in profiles:
        if cfg.distractor_source == "unseen":
            raise DataLeakageError(
                "Refusing to build SFT dataset with distractor_source='unseen'. "
                "`configs/distractor_tools_unseen.json` is strictly held out for Milestone 7!"
            )


def _check_episode_success(rec: dict[str, Any], require_official_when_present: bool) -> tuple[bool, bool]:
    """Return `(task_passed, clean_and_well_formed)`."""
    dm = rec.get("dual_metrics")
    bs = rec.get("budget_summary")
    malformed = int(bs.get("malformed_tool_calls", 0)) if isinstance(bs, dict) else int(rec.get("malformed_tool_calls", 0))

    if isinstance(dm, dict):
        term_reason = str(dm.get("termination_reason", ""))
        clean_term = bool(dm.get("terminated_cleanly", term_reason in CLEAN_TERMINATION_REASONS))
        det_ok = bool(dm.get("deterministic_success", False))
        off_ok = dm.get("official_tau2_success")
        if require_official_when_present and off_ok is not None:
            passed = det_ok and bool(off_ok)
        else:
            passed = det_ok
        return passed, clean_term and (malformed == 0)

    passed = bool(rec.get("task_success", False))
    return passed, malformed == 0


def build_sft_examples_from_episodes(
    episodes: list[dict[str, Any]],
    *,
    tokenizer: Any,
    controller: ContextBudgetController,
    config: SFTBuildConfig,
    system_prompt: str | None = None,
    base_tools: list[dict[str, Any]] | None = None,
    raw_policy: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], SFTDatasetStats]:
    """
    Filter episodes on train split only, allocate budgeted contexts per assistant turn,
    and return `(examples_100pct, examples_50pct, stats)`.
    """
    validate_budget_profiles(config.budget_profiles)
    cfg_dir = Path(config.configs_dir)
    eff_system_prompt = (
        system_prompt
        if system_prompt is not None
        else (cfg_dir / "retail_system_prompt.txt").read_text(encoding="utf-8")
    )
    eff_base_tools = (
        base_tools
        if base_tools is not None
        else json.loads((cfg_dir / "retail_tools_openai.json").read_text(encoding="utf-8"))
    )
    eff_raw_policy = (
        raw_policy
        if raw_policy is not None
        else (cfg_dir / "retail_policy.md").read_text(encoding="utf-8")
    )

    guards = load_split_guards(config.split_path)
    train_ids: set[str] = guards["train_ids"]
    eval_ids: set[str] = guards["eval_ids"]
    eval_personas: set[str] = guards["eval_personas"]
    task_meta: dict[str, Any] = guards["task_meta"]
    allow_transfer_map: dict[str, bool] = guards["allow_transfer_map"]

    engine = RetailComplianceEngine()
    stats = SFTDatasetStats(
        total_input_episodes=len(episodes),
        total_train_tasks_available=len(train_ids),
    )

    verified_episodes: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()
    kept_per_task: dict[str, int] = {}

    for idx, rec in enumerate(episodes):
        raw_tid = rec.get("task_id")
        if raw_tid is None:
            stats.rejected_non_train_task += 1
            continue
        tid = str(raw_tid).strip()

        if tid in eval_ids:
            if config.strict_leakage:
                raise DataLeakageError(
                    f"CRITICAL LEAKAGE GUARD: Eval task_id='{tid}' found in SFT candidate episodes! "
                    "SFT data must be generated strictly from `train_task_ids`."
                )
            stats.rejected_non_train_task += 1
            continue

        if tid not in train_ids:
            stats.rejected_non_train_task += 1
            continue

        task_passed, clean_ok = _check_episode_success(rec, config.require_official_when_present)
        if not task_passed:
            stats.rejected_failed_task += 1
            continue
        if not clean_ok:
            stats.rejected_unclean_or_malformed += 1
            continue

        raw_traj = rec.get("trajectory") or rec.get("messages") or []
        if not raw_traj:
            stats.rejected_unclean_or_malformed += 1
            continue

        allow_transfer = allow_transfer_map.get(tid, False)
        comp = engine.evaluate_episode(
            trajectory=raw_traj,
            episode_id=str(rec.get("episode_id", f"ep_{idx}")),
            task_id=tid,
            task_success=True,
            allow_transfer=allow_transfer,
        )
        compliant = comp.strict_compliant if config.strict_compliance else comp.unenforced_compliant
        if not compliant:
            stats.rejected_non_compliant += 1
            continue

        norm_traj = [_normalize_history_message(m) for m in raw_traj]
        fp = _trajectory_fingerprint(tid, norm_traj)
        if fp in seen_fingerprints or kept_per_task.get(tid, 0) >= config.max_episodes_per_task:
            stats.rejected_duplicate_or_capped += 1
            continue

        seen_fingerprints.add(fp)
        kept_per_task[tid] = kept_per_task.get(tid, 0) + 1
        verified_episodes.append(
            {
                "episode_id": str(rec.get("episode_id", f"ep_{idx}")),
                "task_id": tid,
                "source_model": str(rec.get("model", "")),
                "trajectory": norm_traj,
            }
        )

    stats.verified_episodes_kept = len(verified_episodes)

    examples_100: list[dict[str, Any]] = []
    profile_counts: dict[str, int] = {_profile_tag(p): 0 for p in config.budget_profiles}
    total_token_lengths: list[int] = []

    for ep in verified_episodes:
        tid = ep["task_id"]
        eid = ep["episode_id"]
        history = strip_boilerplate_greeting(ep["trajectory"])

        for turn_idx, msg in enumerate(history):
            if msg.get("role") != "assistant":
                continue
            prefix_history = history[:turn_idx]
            if not prefix_history:
                continue

            target_msg, target_tool_names = _normalize_openai_assistant_message(
                msg,
                strip_think=config.strip_think,
            )
            if not target_msg.get("content", "").strip() and not target_tool_names:
                stats.dropped_empty_target_turn += 1
                continue

            for p_idx, profile in enumerate(config.budget_profiles):
                stats.total_candidate_turns += 1
                # Vary distractor sampling seed deterministically per (episode, turn, profile)
                turn_seed = config.seed + (int(tid) if tid.isdigit() else 0) * 100 + turn_idx * 10 + p_idx
                turn_cfg = BudgetConfig(
                    b_alloc=profile.b_alloc,
                    schema_ratio=profile.schema_ratio,
                    output_reserve=profile.output_reserve,
                    num_distractors=profile.num_distractors,
                    distractor_source=profile.distractor_source,
                    schema_mode=profile.schema_mode,
                    history_mode=profile.history_mode,
                    policy_mode=profile.policy_mode,
                    policy_top_k=profile.policy_top_k,
                    canonical_sort_tools=profile.canonical_sort_tools,
                    seed=turn_seed,
                )

                alloc = controller.allocate(
                    system_prompt=eff_system_prompt,
                    base_tools=eff_base_tools,
                    history=prefix_history,
                    config=turn_cfg,
                    raw_policy=eff_raw_policy,
                )
                selected_set = set(alloc.telemetry.selected_tool_names)
                if config.require_target_tool_in_schema and target_tool_names:
                    if not all(tn in selected_set for tn in target_tool_names):
                        stats.dropped_missing_target_tool += 1
                        continue

                prompt_messages = [{"role": "system", "content": alloc.system_prompt}] + alloc.trimmed_history
                tools_arg = alloc.selected_tools if alloc.selected_tools else None
                prompt_text = tokenizer.apply_chat_template(
                    prompt_messages,
                    tools=tools_arg,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                full_text = tokenizer.apply_chat_template(
                    prompt_messages + [target_msg],
                    tools=tools_arg,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                if not isinstance(prompt_text, str) or not isinstance(full_text, str) or not full_text.startswith(prompt_text):
                    stats.dropped_template_mismatch += 1
                    continue

                completion_text = full_text[len(prompt_text) :]
                prompt_toks = len(tokenizer.encode(prompt_text, add_special_tokens=False))
                full_toks = len(tokenizer.encode(full_text, add_special_tokens=False))
                comp_toks = max(0, full_toks - prompt_toks)
                if comp_toks == 0:
                    stats.dropped_empty_target_turn += 1
                    continue

                ptag = _profile_tag(profile)
                profile_counts[ptag] = profile_counts.get(ptag, 0) + 1
                total_token_lengths.append(full_toks)
                if target_tool_names:
                    stats.tool_call_turns_100pct += 1
                else:
                    stats.text_only_turns_100pct += 1

                examples_100.append(
                    {
                        "example_id": f"{eid}__t{turn_idx}__{ptag}",
                        "episode_id": eid,
                        "task_id": tid,
                        "turn_idx": turn_idx,
                        "budget_profile": ptag,
                        "b_alloc": profile.b_alloc,
                        "num_distractors": profile.num_distractors,
                        "target_tool_names": target_tool_names,
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": full_toks,
                        "prompt_messages": prompt_messages,
                        "completion_message": target_msg,
                        "tools": alloc.selected_tools,
                        "prompt_text": prompt_text,
                        "completion_text": completion_text,
                    }
                )

    # Hard post-build leakage assertions
    sft_task_ids = {ex["task_id"] for ex in examples_100}
    eval_overlap = sft_task_ids & eval_ids
    sft_personas = {
        str(task_meta[tid]["persona_id"])
        for tid in sft_task_ids
        if tid in task_meta and task_meta[tid].get("persona_id")
    }
    persona_overlap = sft_personas & eval_personas

    stats.eval_task_overlap = len(eval_overlap)
    stats.eval_persona_overlap = len(persona_overlap)
    assert len(eval_overlap) == 0, f"Leakage assertion failed: eval task overlap {eval_overlap}"
    assert sft_task_ids.issubset(train_ids), f"Leakage assertion failed: non-train tasks {sft_task_ids - train_ids}"
    assert len(persona_overlap) == 0, f"Leakage assertion failed: eval persona overlap {persona_overlap}"

    # Deterministic task-grouped 50% split
    rng = random.Random(config.seed)
    sorted_tasks = sorted(sft_task_ids, key=lambda x: (int(x) if x.isdigit() else 999999, x))
    shuffled_tasks = list(sorted_tasks)
    rng.shuffle(shuffled_tasks)
    n_sub = max(1, round(len(shuffled_tasks) * config.subsample_fraction)) if shuffled_tasks else 0
    sub_task_set = set(shuffled_tasks[:n_sub])
    examples_50 = [ex for ex in examples_100 if ex["task_id"] in sub_task_set]

    stats.examples_100pct = len(examples_100)
    stats.examples_50pct = len(examples_50)
    stats.unique_train_tasks_100pct = len(sft_task_ids)
    stats.unique_train_tasks_50pct = len(sub_task_set)
    stats.profile_example_counts = profile_counts

    if total_token_lengths:
        s_lens = sorted(total_token_lengths)
        p90_idx = min(len(s_lens) - 1, int(0.90 * len(s_lens)))
        stats.token_length_stats = {
            "min": s_lens[0],
            "p50": int(statistics.median(s_lens)),
            "mean": round(statistics.mean(s_lens), 1),
            "p90": s_lens[p90_idx],
            "max": s_lens[-1],
        }
    else:
        stats.token_length_stats = {"min": 0, "p50": 0, "mean": 0.0, "p90": 0, "max": 0}

    return examples_100, examples_50, stats


def write_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_sft_data_card(
    stats: SFTDatasetStats,
    *,
    out_path: Path | str,
    out_100_path: Path | str,
    out_50_path: Path | str,
    config: SFTBuildConfig,
) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = stats.token_length_stats
    lines = [
        "# `[CBA-15]` Verifier-Filtered Train-Only SFT Dataset Card",
        "",
        "## 1. Zero-Leakage Verification",
        "",
        f"- **Eval Task Overlap (`eval_task_ids`):** `{stats.eval_task_overlap}` (MUST BE `0`)",
        f"- **Eval Persona Overlap:** `{stats.eval_persona_overlap}` (MUST BE `0`)",
        f"- **Distractor Source:** `in_dist` only (`configs/distractor_tools_unseen.json` strictly excluded)",
        f"- **Tokenizer:** `{config.tokenizer_name}` · **Seed:** `{config.seed}`",
        "",
        "## 2. Verifier Filtering Yield (`TaskSuccess == 1` ∧ `PolicyCompliant == 1`)",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Total Input Candidate Episodes | {stats.total_input_episodes} |",
        f"| Rejected — Non-Train Task | {stats.rejected_non_train_task} |",
        f"| Rejected — Task Failed (`Reward < 1`) | {stats.rejected_failed_task} |",
        f"| Rejected — Policy Non-Compliant (`R1`–`R6`) | {stats.rejected_non_compliant} |",
        f"| Rejected — Unclean Termination / Malformed Tool Call | {stats.rejected_unclean_or_malformed} |",
        f"| Rejected — Duplicate / Per-Task Cap (`max={config.max_episodes_per_task}`) | {stats.rejected_duplicate_or_capped} |",
        f"| **Verified Episodes Kept** | **{stats.verified_episodes_kept}** |",
        "",
        "## 3. Turn Extraction & Split Summary",
        "",
        "| Split | Output Path | Unique Train Tasks | Total Assistant-Turn Examples |",
        "| :--- | :--- | ---: | ---: |",
        f"| **100% Train** | `{out_100_path}` | `{stats.unique_train_tasks_100pct} / {stats.total_train_tasks_available}` | **{stats.examples_100pct}** |",
        f"| **50% Task-Grouped** | `{out_50_path}` | `{stats.unique_train_tasks_50pct} / {stats.total_train_tasks_available}` | **{stats.examples_50pct}** |",
        "",
        f"- **Turn Composition (100%):** `{stats.tool_call_turns_100pct}` tool-call turns, `{stats.text_only_turns_100pct}` text-only turns",
        f"- **Turns Dropped (Target Tool Omitted by Tight BM25):** `{stats.dropped_missing_target_tool}`",
        f"- **Total Sequence Length (Qwen3 BPE tokens):** `min={tok.get('min', 0)}`, `p50={tok.get('p50', 0)}`, `mean={tok.get('mean', 0)}`, `p90={tok.get('p90', 0)}`, `max={tok.get('max', 0)}`",
        "",
        "## 4. Examples per Budget Profile",
        "",
        "| Budget Profile | Examples (100% Split) |",
        "| :--- | ---: |",
    ]
    for ptag, cnt in sorted(stats.profile_example_counts.items()):
        lines.append(f"| `{ptag}` | {cnt} |")

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_profile_specs(specs: list[str] | None) -> tuple[BudgetConfig, ...]:
    """
    Parse CLI profile strings formatted as `<b_alloc>:<ratio>:<num_distractors>[:<schema_mode>]`,
    e.g. `2048:0.5:10`, `4096:0.5:10`, `2048:0.5:0:compact_select`.
    """
    if not specs:
        return SFTBuildConfig().budget_profiles
    profiles: list[BudgetConfig] = []
    for raw in specs:
        parts = [x.strip() for x in raw.split(":")]
        if len(parts) < 3:
            raise ValueError(f"Invalid profile spec '{raw}'. Expected '<b_alloc>:<ratio>:<num_distractors>[:<schema_mode>]'.")
        b_alloc = int(parts[0])
        ratio = None if parts[1].lower() in {"none", "unconstrained"} else float(parts[1])
        n_dist = int(parts[2])
        schema_mode = parts[3] if len(parts) >= 4 else "select"
        profiles.append(
            BudgetConfig(
                b_alloc=b_alloc,
                schema_ratio=ratio,
                output_reserve=512,
                num_distractors=n_dist,
                distractor_source="in_dist" if n_dist > 0 else "none",
                schema_mode=schema_mode,  # type: ignore[arg-type]
                history_mode="sliding_window",
                policy_mode="pinned",
            )
        )
    return tuple(profiles)


def _load_jsonl_files(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="[CBA-15] Verifier-filtered train-only SFT dataset builder.")
    p.add_argument("--episodes", nargs="+", required=True, help="Input train-split episodes.jsonl files.")
    p.add_argument("--split-json", default="configs/retail_task_split.json")
    p.add_argument("--configs-dir", default="configs")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
    p.add_argument(
        "--profiles",
        nargs="+",
        default=None,
        help="Budget profiles '<b_alloc>:<ratio>:<num_distractors>[:<schema_mode>]' (default: 2048:0.5:10 4096:0.5:10).",
    )
    p.add_argument("--out-100", default="data/sft_train_100pct.jsonl")
    p.add_argument("--out-50", default="data/sft_train_50pct.jsonl")
    p.add_argument("--data-card", default="notes/sft_data_card.md")
    p.add_argument("--max-episodes-per-task", type=int, default=3)
    p.add_argument("--strict-compliance", action="store_true", help="Require both Tier A & Tier B compliance.")
    p.add_argument("--allow-missing-target-tool", action="store_true", help="Keep turns even if BM25 omitted target tool.")
    p.add_argument("--strip-think", action="store_true", help="Strip <think>...</think> blocks from assistant completions.")
    p.add_argument("--drop-non-train", action="store_true", help="Silently drop eval tasks instead of raising DataLeakageError.")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import count_tokens  # noqa: E402

    tokenizer = count_tokens.load_tokenizer(args.tokenizer)
    cfg_dir = Path(args.configs_dir)
    sys_prompt = (cfg_dir / "retail_system_prompt.txt").read_text(encoding="utf-8")
    raw_policy = (cfg_dir / "retail_policy.md").read_text(encoding="utf-8")
    retail_tools = json.loads((cfg_dir / "retail_tools_openai.json").read_text(encoding="utf-8"))
    pool = DistractorPool.from_configs_dir(cfg_dir)

    controller = ContextBudgetController(
        tokenizer=tokenizer,
        distractor_pool=pool,
    )

    cfg = SFTBuildConfig(
        split_path=args.split_json,
        configs_dir=args.configs_dir,
        tokenizer_name=args.tokenizer,
        budget_profiles=parse_profile_specs(args.profiles),
        strict_compliance=args.strict_compliance,
        require_target_tool_in_schema=not args.allow_missing_target_tool,
        strip_think=args.strip_think,
        max_episodes_per_task=args.max_episodes_per_task,
        strict_leakage=not args.drop_non_train,
        seed=args.seed,
    )

    episodes = _load_jsonl_files(args.episodes)
    ex_100, ex_50, stats = build_sft_examples_from_episodes(
        episodes,
        tokenizer=tokenizer,
        controller=controller,
        config=cfg,
        system_prompt=sys_prompt,
        base_tools=retail_tools,
        raw_policy=raw_policy,
    )

    write_jsonl(args.out_100, ex_100)
    write_jsonl(args.out_50, ex_50)
    write_sft_data_card(
        stats,
        out_path=args.data_card,
        out_100_path=args.out_100,
        out_50_path=args.out_50,
        config=cfg,
    )
    print(
        f"SFT dataset built cleanly (eval_overlap={stats.eval_task_overlap}): "
        f"100%={stats.examples_100pct} ({stats.unique_train_tasks_100pct} tasks) -> {args.out_100}; "
        f"50%={stats.examples_50pct} ({stats.unique_train_tasks_50pct} tasks) -> {args.out_50}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
