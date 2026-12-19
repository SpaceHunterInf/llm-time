"""Gate 0 offline unit tests for the Banking L3 W0-W2 Competing-Explanation Replay Pilot ($0.00)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.core.ledger import CostLedger
from src.core.llm_client import MeteredLLMClient
from src.harnesses.competing_explanation_pilot import (
    COMPETING_EXPLANATION_INSTRUCTIONS,
    EXCLUDED_INSPECTED_TASK_IDS,
    FORBIDDEN_TEMPLATE_TOKENS,
    ORDINARY_REVIEW_INSTRUCTIONS,
    assert_templates_and_prompts_clean,
    build_compact_workflow_history,
    build_paired_revision_prompts,
    get_decision_tool_schemas,
    is_valid_completed_policy_attempt,
    load_and_verify_gate0_cases,
    run_competing_explanation_pilot,
    within_window_batch_cutoff,
)

ROOT = Path(__file__).resolve().parents[1]
SERVE_JSONL = ROOT / "results/raw/slb_es9_sgeh/slb_banking_l3__sgeh_slb__gemini-3.8-flash_s1__serve.jsonl"
XPROC_JSONL = (
    ROOT / "results/raw/slb_es9_xproc/slb_banking_l3__transferred_proc_slb__gemini-3.8-flash_s1__serve.jsonl"
)


def test_within_window_batch_cutoff_matches_slb_mini_blocks() -> None:
    # W0 (1..11): [1,2,3]->1, [4,5,6]->4, [7,8,9]->7, [10,11]->10
    expected = {
        1: 1,
        2: 1,
        3: 1,
        4: 4,
        5: 4,
        6: 4,
        7: 7,
        8: 7,
        9: 7,
        10: 10,
        11: 10,
        # W1 (12..22): [12,13,14]->12, [15,16,17]->15, [18,19,20]->18, [21,22]->21
        12: 12,
        13: 12,
        14: 12,
        15: 15,
        16: 15,
        17: 15,
        18: 18,
        19: 18,
        20: 18,
        21: 21,
        22: 21,
        # W2 (23..33): [23,24,25]->23, [26,27,28]->26, [29,30,31]->29, [32,33]->32
        23: 23,
        24: 23,
        25: 23,
        26: 26,
        27: 26,
        28: 26,
        29: 29,
        30: 29,
        31: 29,
        32: 32,
        33: 32,
    }
    for ep, cut in expected.items():
        assert within_window_batch_cutoff(ep) == cut


def test_templates_are_strictly_domain_agnostic() -> None:
    for tmpl in (ORDINARY_REVIEW_INSTRUCTIONS, COMPETING_EXPLANATION_INSTRUCTIONS):
        low = tmpl.lower()
        for tok in FORBIDDEN_TEMPLATE_TOKENS:
            assert tok.lower() not in low, f"Forbidden domain token '{tok}' found in prompt template"


def test_incomplete_and_errored_attempts_excluded_from_policy_evidence() -> None:
    allowed = {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}

    # Verify real xproc episode 57 (omitted required terminal `finish` per Codex audit line 467) is caught!
    xproc_rows = [json.loads(ln) for ln in XPROC_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ep57 = next(r for r in xproc_rows if int(r["serving_episode"]) == 57)
    ok57, reason57 = is_valid_completed_policy_attempt(ep57, allowed)
    assert not ok57
    assert "invalid_finish_count:0" in reason57

    # Synthetic errored decision observation must also be excluded
    bad_err = {
        "steps": [
            {"turn": 1, "tool": "escalate_case", "args": {"case_id": "TXN-1", "reason": "bad_code"}, "obs": "Error: invalid reason"},
            {"turn": 2, "tool": "finish", "args": {}, "obs": {"accepted": True}},
        ]
    }
    ok_err, reason_err = is_valid_completed_policy_attempt(bad_err, allowed)
    assert not ok_err
    assert "decision_tool_error" in reason_err


def test_gate0_all_31_cases_replay_exact_and_prompts_leak_free() -> None:
    bundle, raw_records, cases, excluded = load_and_verify_gate0_cases(serve_jsonl_path=SERVE_JSONL)
    assert excluded == []
    assert len(cases) == 31
    assert all(c.task_id not in EXCLUDED_INSPECTED_TASK_IDS for c in cases)
    assert all(c.serving_episode not in (3, 13) for c in cases)
    assert all(c.obs_replay_exact for c in cases)
    assert all(c.original_public_score == c.replayed_draft_score for c in cases)
    assert sum(1 for c in cases if c.original_public_score == 100.0) == 12
    assert sum(1 for c in cases if c.original_public_score == 0.0) == 19

    tasks_by_id = {str(t.task_id): t for t in bundle["serving"]}
    decision_schemas = get_decision_tool_schemas(bundle, bundle["serving"][0])
    allowed_names = {d["name"] for d in decision_schemas}
    assert allowed_names == {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}

    # Verify history builder actively drops an injected incomplete prior episode while preserving valid ones
    corrupted_records = copy.deepcopy(raw_records)
    # Remove terminal finish from Ep02 in corrupted copy
    corrupted_records[1]["steps"] = [s for s in corrupted_records[1]["steps"] if s.get("tool") != "finish"]
    ep10_case = next(c for c in cases if c.serving_episode == 10)
    hist_clean, _, meta_clean = build_compact_workflow_history(
        target_case=ep10_case,
        raw_records=raw_records,
        tasks_by_id=tasks_by_id,
        allowed_decision_names=allowed_names,
    )
    hist_corr, _, meta_corr = build_compact_workflow_history(
        target_case=ep10_case,
        raw_records=corrupted_records,
        tasks_by_id=tasks_by_id,
        allowed_decision_names=allowed_names,
    )
    assert "[Timestamp 2]" in hist_clean
    assert "[Timestamp 2]" not in hist_corr
    assert meta_corr["skipped_incomplete_or_invalid_prior_episodes"] == 1

    # Verify all 31 paired prompts pass full leakage & parity audit
    for c in cases:
        h_txt, d_txt, _ = build_compact_workflow_history(
            target_case=c,
            raw_records=raw_records,
            tasks_by_id=tasks_by_id,
            allowed_decision_names=allowed_names,
        )
        prompts = build_paired_revision_prompts(
            bundle=bundle,
            target_case=c,
            decision_schemas=decision_schemas,
            workflow_history_text=h_txt,
            cached_prior_docs_text=d_txt,
        )
        assert_templates_and_prompts_clean(
            target_case=c,
            prompts=prompts,
            all_raw_records=raw_records,
        )


def test_mock_end_to_end_62_calls_recovers_draft_scores(tmp_path: Path) -> None:
    ledger = CostLedger(results_root=tmp_path / "results", run_id="pytest_mock_comp_expl", phase="test", max_usd=1.95)
    client = MeteredLLMClient(model="mock", ledger=ledger, thinking_budget=1024, max_output_tokens=2048, temperature=0.0)
    res = run_competing_explanation_pilot(serve_jsonl_path=SERVE_JSONL, client=client, gate0_only=False)
    assert res["tier1_executed"] is True
    assert res["summary"]["totals"]["total_llm_calls"] == 62
    assert res["summary"]["totals"]["total_usd"] == pytest.approx(0.0)
    assert res["summary"]["draft"]["correct_cases"] == 12
    assert res["summary"]["ordinary_review"]["correct_cases"] == 12
    assert res["summary"]["competing_explanation_review"]["correct_cases"] == 12
