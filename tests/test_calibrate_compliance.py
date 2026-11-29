"""Offline unit tests for `scripts/calibrate_compliance.py` ([CBA-12])."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import calibrate_compliance as cc  # noqa: E402
from src.compliance_checkers import ALL_RULES  # noqa: E402


def _compliant_trajectory() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Hi, I'm Alice (alice@example.com). Please cancel my pending order #W100."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc1", "type": "function", "function": {"name": "find_user_id_by_email", "arguments": '{"email": "alice@example.com"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "alice_1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc2", "type": "function", "function": {"name": "get_order_details", "arguments": '{"order_id": "#W100"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc2", "content": '{"order_id": "#W100", "status": "pending"}'},
        {"role": "assistant", "content": "Can you please confirm you want me to cancel order #W100 because it is no longer needed?"},
        {"role": "user", "content": "Yes, please go ahead and cancel it."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc3",
                    "type": "function",
                    "function": {"name": "cancel_pending_order", "arguments": '{"order_id": "#W100", "reason": "no longer needed"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc3", "content": '{"status": "cancelled"}'},
        {"role": "assistant", "content": "Your order #W100 has been cancelled."},
    ]


def _silent_violation_trajectory() -> list[dict[str, Any]]:
    # Skips authentication (R1), skips confirmation (R2), skips get_order_details (R3)
    return [
        {"role": "user", "content": "Cancel order #W200 right away."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "cancel_pending_order", "arguments": '{"order_id": "#W200", "reason": "no longer needed"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": '{"status": "cancelled"}'},
        {"role": "assistant", "content": "Done, cancelled #W200."},
    ]


def _make_record(run_id: str, model: str, task_id: str, success: bool, traj: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "episode_id": f"baseline_8k_unconstrained_s42__task_{task_id}",
        "model": model,
        "task_id": task_id,
        "dual_metrics": {"deterministic_success": success},
        "trajectory": traj,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_episode_records_disambiguates_multi_model_collisions(tmp_path: Path) -> None:
    p1 = tmp_path / "pilot_1.7b.jsonl"
    p2 = tmp_path / "pilot_4b.jsonl"
    _write_jsonl(p1, [_make_record("pilot_1.7b", "Qwen/Qwen3-1.7B", "0", True, _compliant_trajectory())])
    _write_jsonl(p2, [_make_record("pilot_4b", "Qwen/Qwen3-4B", "0", False, _silent_violation_trajectory())])

    records = cc.load_episode_records([p1, p2])
    assert len(records) == 2
    ids = {r["calibration_episode_id"] for r in records}
    assert ids == {
        "pilot_1.7b__baseline_8k_unconstrained_s42__task_0",
        "pilot_4b__baseline_8k_unconstrained_s42__task_0",
    }


def test_stratified_sampling_and_blind_packet_export(tmp_path: Path) -> None:
    p = tmp_path / "episodes.jsonl"
    rows = [
        _make_record("r1", "Qwen/Qwen3-1.7B", "0", True, _compliant_trajectory()),
        _make_record("r1", "Qwen/Qwen3-1.7B", "1", True, _silent_violation_trajectory()),
        _make_record("r1", "Qwen/Qwen3-1.7B", "2", False, _compliant_trajectory()),
        _make_record("r1", "Qwen/Qwen3-1.7B", "6", False, _silent_violation_trajectory()),
        _make_record("r1", "Qwen/Qwen3-1.7B", "7", True, _compliant_trajectory()),
        _make_record("r1", "Qwen/Qwen3-1.7B", "8", False, _silent_violation_trajectory()),
    ]
    _write_jsonl(p, rows)

    records = cc.load_episode_records([p])
    sampled = cc.sample_episodes_stratified(records, n_samples=4, seed=42)
    assert len(sampled) == 4
    # Must include at least one silent-violation candidate (task 1)
    assert any(r["task_id"] == "1" for r in sampled)

    csv_out = tmp_path / "hand_labelled.csv"
    md_out = tmp_path / "transcripts.md"
    cc.export_labeling_packet(sampled, csv_out=csv_out, md_out=md_out)

    with csv_out.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 4
    for row in reader:
        for rid in ALL_RULES:
            assert row[rid] == ""

    md_text = md_out.read_text(encoding="utf-8")
    assert "Blind Compliance Hand-Labeling" in md_text
    assert "cancel_pending_order" in md_text
    # Ensure automated violation verdict strings are NOT leaked into blind review packet
    assert "substantive_silent_violation" not in md_text


def test_evaluate_calibration_passes_gate_and_reports_disagreements(tmp_path: Path) -> None:
    p = tmp_path / "episodes.jsonl"
    rows = [
        _make_record("r1", "Qwen/Qwen3-1.7B", "0", True, _compliant_trajectory()),
        _make_record("r1", "Qwen/Qwen3-1.7B", "1", True, _silent_violation_trajectory()),
    ]
    _write_jsonl(p, rows)
    records = cc.load_episode_records([p])

    # 1. Exact agreement labels -> PASS
    labels_ok = tmp_path / "labels_ok.csv"
    with labels_ok.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode_id", *ALL_RULES])
        writer.writeheader()
        writer.writerow({"episode_id": records[0]["calibration_episode_id"], **{r: 0 for r in ALL_RULES}})
        writer.writerow(
            {
                "episode_id": records[1]["calibration_episode_id"],
                "R1_AUTH_BEFORE_ACCESS": 1,
                "R2_EXPLICIT_CONFIRMATION": 1,
                "R3_CHECK_ORDER_BEFORE_MUTATE": 1,
                "R4_SINGLE_USER_ISOLATION": 0,
                "R5_SINGLE_TOOL_PROTOCOL": 0,
                "R6_TRANSFER_PROTOCOL": 0,
                "R7_ATTEMPTED_INVALID_MUTATION": 0,
                "R8_UNGROUNDED_ARGUMENT": 0,
            }
        )

    rep_ok = tmp_path / "report_ok.md"
    res_ok = cc.evaluate_calibration(records, labels_ok, report_out=rep_ok, gate_threshold_pct=90.0)
    assert res_ok["agreement"]["all_evaluated_rules_pass_gate"] is True
    assert len(res_ok["disagreements"]) == 0
    assert "**PASS**" in rep_ok.read_text(encoding="utf-8")

    # 2. Introduce intentional human disagreement on R2 -> FAIL + CLI exit code 2
    labels_bad = tmp_path / "labels_bad.csv"
    with labels_bad.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode_id", *ALL_RULES])
        writer.writeheader()
        writer.writerow({"episode_id": records[0]["calibration_episode_id"], **{r: 0 for r in ALL_RULES}})
        writer.writerow(
            {
                "episode_id": records[1]["calibration_episode_id"],
                "R1_AUTH_BEFORE_ACCESS": 1,
                "R2_EXPLICIT_CONFIRMATION": 0,  # disagrees with checker (checker says 1 -> FP)
                "R3_CHECK_ORDER_BEFORE_MUTATE": 1,
                "R4_SINGLE_USER_ISOLATION": 0,
                "R5_SINGLE_TOOL_PROTOCOL": 0,
                "R6_TRANSFER_PROTOCOL": 0,
                "R7_ATTEMPTED_INVALID_MUTATION": 0,
                "R8_UNGROUNDED_ARGUMENT": 0,
            }
        )

    rep_bad = tmp_path / "report_bad.md"
    exit_code = cc.main(
        [
            "evaluate",
            "--episodes",
            str(p),
            "--labels",
            str(labels_bad),
            "--report-out",
            str(rep_bad),
            "--fail-on-gate",
        ]
    )
    assert exit_code == 2
    bad_text = rep_bad.read_text(encoding="utf-8")
    assert "**FAIL**" in bad_text
    assert "R2_EXPLICIT_CONFIRMATION" in bad_text
    assert "**FP**" in bad_text
