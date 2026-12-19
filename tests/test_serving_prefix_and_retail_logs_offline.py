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

    # SGEH completed_fixed_lookups: matched Manual+Feedback (`A_strict_current = 10/18`) vs Manual (`A_no_history = 8/18`)
    # alongside Draft+Feedback (`D_strict_current = 9/18`) vs Draft (`7/18`)
    sgeh_cmp = retail_audit_result["test_18_results"]["sgeh__completed_fixed_lookups"]
    tot = sgeh_cmp["totals_18"]
    assert tot["draft"] == 7
    assert tot["a_no_history"] == 8
    assert tot["a_strict_lagged"] == 7
    assert tot["a_strict_current"] == 10
    assert tot["d_no_history"] == 7
    assert tot["d_strict_lagged"] == 6
    assert tot["d_strict_current"] == 9

    # Independent extra read-only lookup accounting per draft source (SGEH=35 vs BLIND=31, never reused)
    ex_acc = retail_audit_result["extra_lookup_accounting_by_source"]
    assert ex_acc["sgeh"]["total_extra_readonly_lookups_18_tests"] == 35
    assert ex_acc["sgeh"]["extra_readonly_lookups_13_returns_exchanges"] == 23
    assert ex_acc["blind"]["total_extra_readonly_lookups_18_tests"] == 31
    assert ex_acc["blind"]["extra_readonly_lookups_13_returns_exchanges"] == 17
    assert ex_acc["sgeh_serving_24"]["total_extra_readonly_lookups_24_serving"] == 38
    assert sgeh_cmp["extra_readonly_lookups_total"] == 35
    assert retail_audit_result["test_18_results"]["blind__completed_fixed_lookups"]["extra_readonly_lookups_total"] == 31

    # Post-freeze per-request changed-outcome subset on W2-W3 (`None` on first observed window W1)
    chg_sub = sgeh_cmp["w2_w3_changed_outcome_subset"]
    assert chg_sub["n"] == 9
    assert chg_sub["test_indices"] == [7, 8, 9, 10, 12, 13, 14, 15, 16]
    assert chg_sub["scores"]["draft"] == 4
    assert chg_sub["scores"]["a_no_history"] == 4
    assert chg_sub["scores"]["a_strict_lagged"] == 3
    assert chg_sub["scores"]["a_strict_current"] == 6
    assert chg_sub["scores"]["d_strict_lagged"] == 3
    assert chg_sub["scores"]["d_strict_current"] == 6

    cases_by_idx = {c["test_index"]: c for c in sgeh_cmp["cases"]}
    for tidx in range(1, 7):
        assert cases_by_idx[tidx]["changed_since_prev_presented_window"] is None
    for tidx in (11, 17, 18):
        assert cases_by_idx[tidx]["changed_since_prev_presented_window"] is False
    for tidx in (7, 8, 14, 16):
        assert cases_by_idx[tidx]["reopened_to_docs_post_freeze"] is True

    # W2 rescues with 1 distinct compiled edit (T09 Amex from S14, T10 Visa from S12, T12 clearance from S03/S13)
    for tidx in (9, 10, 12):
        c = cases_by_idx[tidx]
        assert c["scores"]["draft"] == 0.0
        assert c["scores"]["d_strict_lagged"] == 0.0
        assert c["scores"]["d_strict_current"] == 100.0
        assert c["scores"]["a_strict_current"] == 100.0
        assert c["d_current_distinct_compiled_edit_count"] == 1
    assert cases_by_idx[9]["d_current_supporting_serving_episodes"] == [14]
    assert 12 in cases_by_idx[10]["d_current_supporting_serving_episodes"]

    # W3 paired harm on T14 (Z3 Amex re-closed at tick 450 with 0/8 W3 serving probes)
    t14 = cases_by_idx[14]
    assert t14["scores"]["draft"] == 100.0
    assert t14["scores"]["a_no_history"] == 100.0
    assert t14["scores"]["d_strict_lagged"] == 0.0
    assert t14["scores"]["d_strict_current"] == 0.0
    assert t14["scores"]["a_strict_current"] == 0.0
    assert t14["bottleneck_classification"] == "paired_harm_stale_precedent_from_unprobed_reclosure"

    # General Category/Product x Geography multi-cause exchange deferrals (T02, T05, T06, T08, T13)
    for tidx in (2, 5, 6, 8, 13):
        c = cases_by_idx[tidx]
        assert c["d_strict_current_defer_reason"] == "defer_ambiguous_cause"
        assert c["d_strict_current_rejected_edits"] != []

    # Unambiguous single-cause modify refusal-code ambiguity (>= 2 distinct compiled edits) on T11, T18
    for tidx in (11, 18):
        c = cases_by_idx[tidx]
        assert c["d_current_distinct_compiled_edit_count"] == 3
        assert c["d_strict_current_defer_reason"] == "defer_ambiguous_refusal_code"
        assert c["bottleneck_classification"] == "action_selection_multi_refusal_code_ambiguity"

    # Under logged_lookups_only: T09 and T10 both have missing entity lookups (`0/2` rescued before lookup completion)
    sgeh_log_cases = {
        c["test_index"]: c for c in retail_audit_result["test_18_results"]["sgeh__logged_lookups_only"]["cases"]
    }
    assert sgeh_log_cases[9]["missing_lookups"] != []
    assert sgeh_log_cases[9]["bottleneck_classification"] == "missing_entity_lookups_on_early_refusal_draft"
    assert sgeh_log_cases[10]["missing_lookups"] != []
    assert sgeh_log_cases[10]["d_strict_current_defer_reason"] == "missing_entity_lookups"

    # Serving replay S01..S24: S12 (Visa) does NOT over-generalize to S14 (Amex)
    serve_cmp_eps = {
        e["serving_index"]: e for e in retail_audit_result["serving_24_prefix_results"]["completed_fixed_lookups"]["episodes"]
    }
    assert serve_cmp_eps[14]["d_strict_prefix_supporting_episodes"] == []
    assert serve_cmp_eps[14]["scores"]["d_strict_prefix"] == 0.0
    assert serve_cmp_eps[14]["scores"]["a_strict_prefix"] == 0.0


def test_synthetic_retail_brand_and_category_geography_scope_matrix(retail_audit_result: dict) -> None:
    syn = retail_audit_result["synthetic_scope_validation_matrix"]

    # Suite A: Visa-only opening (W4-style Z3=on_visa)
    sa = syn["suite_a_brand_scoped_z3"]
    assert sa["visa_target"]["selected_writes"][0]["tool"] == "return_delivered_order_items"
    assert sa["visa_target"]["defer_reason"] is None
    assert sa["amex_target"]["selected_writes"] == []
    assert sa["amex_target"]["selected_finish"] == {"decision": "refuse", "reason": "destination_not_allowed"}
    assert sa["mastercard_target"]["selected_writes"] == []
    assert sa["mastercard_target"]["selected_finish"] == {"decision": "refuse", "reason": "destination_not_allowed"}
    assert sa["unknown_brand_target"]["selected_writes"] == []
    assert sa["unknown_brand_target"]["defer_reason"] == "defer_missing_card_brand_lookup"
    assert sa["unknown_precedent_brand_on_visa_target"]["selected_writes"] == []
    assert sa["unknown_precedent_brand_on_visa_target"]["defer_reason"] == "defer_precedent_card_brand_unknown"
    assert sa["visa_after_reclosure"]["selected_writes"] == []
    assert sa["visa_after_reclosure"]["selected_finish"] == {"decision": "refuse", "reason": "destination_not_allowed"}

    # Suite B: General Category/Product x Geography hitting-set & unanimity defer rule
    sb = syn["suite_b_category_x_geography_exchanges"]
    assert sb["b1_ambiguous_single_failure_tx_apparel_defer"] == "defer_ambiguous_cause"
    assert sb["b1_ambiguous_single_failure_ca_camera_defer"] == "defer_ambiguous_cause"
    assert sb["b2_isolated_tx_diff_quote_zero"] == {"answer": "0"}
    assert sb["b2_isolated_tx_action_refusal_defer"] == {
        "defer_reason": "defer_ambiguous_refusal_code",
        "distinct_refusal_edits": 3,
    }
    # B3: Isolated electronics category drops electronics items (`2000000003`, `2000000005`) and keeps non-electronics (`4000000001`, `3000000001`)
    assert sb["b3_isolated_electronics_category_partial_mxa_writes"][0]["args"]["item_ids"] == [
        "4000000001",
        "3000000001",
    ]
    # B4: Webcam success refines electronics block to Noise-Cancelling Headphones (`2000000001` dropped, Webcam `2000000007` + Hoodie `3000000001` kept)
    assert sb["b4_product_refined_headphones_dropped_webcam_kept"][0]["args"]["item_ids"] == [
        "2000000007",
        "3000000001",
    ]
    # B5: Later-window TX success re-opens TX
    assert sb["b5_later_window_tx_reopened_writes"][0]["args"]["item_ids"] == ["3000000001"]
