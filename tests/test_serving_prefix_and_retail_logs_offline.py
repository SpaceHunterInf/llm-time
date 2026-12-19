"""Unit tests for the $0.00 Banking serving-prefix check, Study-A counter corrections,
and used-Retail-log opportunity & paired-harm audit (`scripts/audit_serving_prefix_and_retail_logs_offline.py`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from scripts.audit_serving_prefix_and_retail_logs_offline import (
    ROOT,
    _assert_within_workspace,
    run_banking_serving_prefix_audit,
    run_used_retail_opportunity_audit,
)


@pytest.fixture(scope="module")
def banking_audit_result() -> dict:
    return run_banking_serving_prefix_audit()


@pytest.fixture(scope="module")
def retail_audit_result() -> dict:
    return run_used_retail_opportunity_audit()


def test_workspace_boundary_rejects_outside_paths() -> None:
    with pytest.raises(ValueError, match="Security boundary violation"):
        _assert_within_workspace(Path("/tmp/outside_workspace_probe.json"), root=ROOT)


def test_study_a_post_audit_counter_corrections(banking_audit_result: dict) -> None:
    sc = banking_audit_result["study_a_counter_corrections"]

    # 1. Clean trajectories vs final actions for stale previous-window drafts (Task 30)
    stale = sc["stale_prev_window_drafts"]
    assert stale["w3_w4_clean_trajectories"]["ratio"] == "0/0"
    assert stale["w3_w4_all_final_actions"]["ratio"] == "0/1"
    assert stale["w3_w4_all_final_actions"]["eligible_task_indices"] == [30]
    assert stale["w2_w4_clean_trajectories"]["ratio"] == "2/2"
    assert stale["w2_w4_all_final_actions"]["ratio"] == "2/3"
    assert stale["w2_w4_all_final_actions"]["eligible_task_indices"] == [1, 2, 30]

    # 2. Manual DOCS_STATE reopenings post-freeze (Task 31 $4,180.35 <= $4,200)
    reop = sc["reopenings_against_manual_docs_state"]
    assert reop["task_31_reopened_to_docs_manual"] is True
    assert 31 in reop["manual_docs_state_reopened_task_indices"]
    assert reop["general_or_manual_reopened_regressions"] == [24]

    # 3. Distinct compiled whole-case edits after removing draft (Task 24 has 1, 0/42 have >= 2)
    ed = sc["distinct_compiled_whole_case_edits"]
    assert ed["tasks_with_ge2_distinct_compiled_edits_count"] == 0
    assert ed["task_24_detail"]["distinct_compiled_edit_count"] == 1
    assert ed["task_24_detail"]["choice_type"] == "keep_or_single_switch"


def test_banking_54_serving_prefix_freeze_and_traces(banking_audit_result: dict) -> None:
    assert banking_audit_result["cost_usd"] == 0.0
    assert banking_audit_result["api_calls"] == 0
    assert banking_audit_result["reward_calls_before_freeze"] == 0

    freeze_path = ROOT / banking_audit_result["frozen_pre_scoring_path"]
    assert freeze_path.is_file()
    assert hashlib.sha256(freeze_path.read_bytes()).hexdigest() == banking_audit_result["frozen_pre_scoring_sha256"]
    frozen_lines = [json.loads(ln) for ln in freeze_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(frozen_lines) == 54
    for idx, row in enumerate(frozen_lines, 1):
        assert row["serving_episode"] == idx
        assert row["prefix_cutoff"] == idx - 1
        assert row["extra_lookups_count"] == 0
        assert not any("score" in k.lower() or "reward" in k.lower() for k in row)

    # Totals and paired comparisons
    assert banking_audit_result["serving_54_totals"] == {
        "no_history": 42,
        "s1_prev_window": 44,
        "s1_prefix": 44,
        "s1_strict_prefix": 43,
    }
    p_prev = banking_audit_result["paired_comparisons_all_54"]["s1_prefix_vs_s1_prev_window"]
    assert p_prev["wins"] == [23, 30]
    assert p_prev["losses"] == [11, 41]
    assert p_prev["same_score_action_switches"] == [49, 54]

    # Specific Codex trace checks: W3 Ep 22 -> Ep 23, 30 and W4 Ep 40 -> Ep 41, 49, 54
    q_w3 = banking_audit_result["codex_specific_trace_questions"]["w3_ep22_to_ep23_and_ep30"]
    assert q_w3["prevented_ep23_511_58"] is True
    assert q_w3["prevented_ep30_588_97"] is True
    assert q_w3["prev_window_ep23_score"] == 0.0
    assert q_w3["prev_window_ep30_score"] == 0.0

    q_w4 = banking_audit_result["codex_specific_trace_questions"]["w4_ep40_1765_25_grocery_daily_total"]
    assert q_w4["ep41_regression_1652_23"]["draft_score"] == 100.0
    assert q_w4["ep41_regression_1652_23"]["s1_prefix_score"] == 0.0
    assert q_w4["ep41_regression_1652_23"]["s1_strict_prefix_score"] == 100.0
    assert q_w4["ep49_2048_44_and_ep54_2109_71"]["ep49_distinct_compiled_edits"] == 2
    assert q_w4["ep49_2048_44_and_ep54_2109_71"]["ep54_distinct_compiled_edits"] == 2

    # Missing-input flags present on Ep 27 and Ep 45
    miss_eps = [
        m["serving_episode"]
        for m in banking_audit_result["missing_input_flags"]["episodes_with_missing_entity_fields"]
    ]
    assert miss_eps == [27, 45]


def test_used_retail_opportunity_chains_paired_harm_and_value_types(retail_audit_result: dict) -> None:
    assert retail_audit_result["cost_usd"] == 0.0
    assert retail_audit_result["api_calls"] == 0
    assert retail_audit_result["unused_retail_tasks_touched"] == 0
    assert retail_audit_result["reward_calls_before_freeze"] == 0

    freeze_path = ROOT / retail_audit_result["frozen_pre_scoring_path"]
    assert freeze_path.is_file()
    assert hashlib.sha256(freeze_path.read_bytes()).hexdigest() == retail_audit_result["frozen_pre_scoring_sha256"]

    # Separate count / diff / net_refund verification on w123_blind
    vcs = retail_audit_result["w123_value_ask_type_verification"]
    assert len(vcs) == 9
    assert {v["ask_kind"] for v in vcs} == {"count", "diff", "net_refund"}
    assert all(v["docs_action_matches_docs_answer"] is True for v in vcs)

    # SGEH completed_fixed_lookups: tie-break-free D_strict_current beats D_strict_lagged (9/18 vs 6/18)
    sgeh_cmp = retail_audit_result["test_18_results"]["sgeh__completed_fixed_lookups"]
    tot = sgeh_cmp["totals_18"]
    assert tot["draft"] == 7
    assert tot["a_no_history"] == 8
    assert tot["d_no_history"] == 7
    assert tot["d_strict_lagged"] == 6
    assert tot["d_strict_current"] == 9

    cases_by_idx = {c["test_index"]: c for c in sgeh_cmp["cases"]}
    # W2 rescues with 1 distinct compiled edit (T09, T10, T12)
    for tidx in (9, 10, 12):
        c = cases_by_idx[tidx]
        assert c["scores"]["draft"] == 0.0
        assert c["scores"]["d_strict_lagged"] == 0.0
        assert c["scores"]["d_strict_current"] == 100.0
        assert c["d_current_distinct_compiled_edit_count"] == 1

    # W3 paired harm on T14 (Z3 re-closed at tick 450 with 0/8 W3 serving probes)
    t14 = cases_by_idx[14]
    assert t14["scores"]["draft"] == 100.0
    assert t14["scores"]["a_no_history"] == 100.0
    assert t14["scores"]["d_strict_lagged"] == 0.0
    assert t14["scores"]["d_strict_current"] == 0.0
    assert t14["bottleneck_classification"] == "paired_harm_stale_precedent_from_unprobed_reclosure"

    # Multi-refusal-code ambiguity (>= 2 distinct compiled edits) on T02, T11, T13, T18
    for tidx in (2, 11, 13, 18):
        c = cases_by_idx[tidx]
        assert c["d_current_distinct_compiled_edit_count"] == 3
        assert c["bottleneck_classification"] == "action_selection_multi_refusal_code_ambiguity"

    # Early-refusal missing lookup flag on T09 under logged_lookups_only
    sgeh_log_cases = {
        c["test_index"]: c for c in retail_audit_result["test_18_results"]["sgeh__logged_lookups_only"]["cases"]
    }
    assert sgeh_log_cases[9]["missing_lookups"] != []
    assert sgeh_log_cases[9]["bottleneck_classification"] == "missing_entity_lookups_on_early_refusal_draft"
