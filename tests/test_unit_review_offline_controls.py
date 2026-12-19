"""Offline ($0.00) unit tests verifying Codex's 16 December 2026 audit checks:
  1. Pre-scoring output freeze (`reward_calls_before_freeze == 0`) & 89 untouched reserve Banking tasks.
  2. Existing Scripted Reviewer (`S1`) & Two-Rule Diagnostic (`S2`) vs Model `Arm U` (`31/42` tie, exact Task 1 / Task 2 trade).
  3. Flagged-unit option multiplicity (`18/20` single-option, `2/20` multi-option) & pre- vs post-abstention candidate coverage (`+4` vs `+6`).
  4. Changed-policy subset (`12` tasks: `1-5, 15, 29-34`) & previous-window draft overturn counts (`[29, 30]` for `Arm U`, `[1, 29, 30]` for `S1`).
  5. Corrected `W2-W4` serving-window labels + `last_serve_win` calculation parity.
  6. Gate-0 separate-fixture (`DEV2`) isolation so holdout tasks are never touched before Phase 4.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.audit_unit_review_offline_controls import (
    FORBIDDEN_SCORE_KEYS,
    load_stored_drafts_strictly_pre_score,
    run_offline_unit_review_controls_audit,
)
from scripts.run_banking_unit_localized_review import run_gate0_unit_localized_checks
from src.harnesses.banking_clause_control import reconstruct_frozen_window_harnesses
from src.harnesses.selective_distinct_review import (
    build_causal_precedent_history,
    load_frozen_serving_rows,
)
from src.harnesses.unit_localized_review import (
    DEFAULT_UNIT_LOCALIZED_RUN_ID,
    select_42_fresh_unit_localized_tasks,
)

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes test runners.

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def offline_audit_result(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    out_dir = ROOT / "results" / "runs" / DEFAULT_UNIT_LOCALIZED_RUN_ID
    # Use an in-workspace scratch path under results/runs? No, keep production run_dir immutable during pytest by
    # verifying against a workspace-confined scratch subdir or read-checking the generated audit report!
    scratch_in_ws = ROOT / "results" / "runs" / "_pytest_tmp_offline_unit_ctrl"
    try:
        rep = run_offline_unit_review_controls_audit(
            run_dir=out_dir,
            output_dir=scratch_in_ws,
        )
        frozen_bytes = (scratch_in_ws / "offline_controls_frozen_pre_scoring.jsonl").read_bytes()
        assert (
            hashlib.sha256(frozen_bytes).hexdigest()
            == rep["pre_scoring_freeze_verification"]["offline_controls_frozen_pre_scoring_sha256"]
        )
        return rep, out_dir
    finally:
        if scratch_in_ws.exists():
            for child in scratch_in_ws.iterdir():
                child.unlink()
            scratch_in_ws.rmdir()


def test_pre_score_loader_strips_all_score_fields_and_preserves_89_reserve_tasks(
    offline_audit_result: tuple[dict[str, Any], Path],
) -> None:
    rep, run_dir = offline_audit_result
    loaded = load_stored_drafts_strictly_pre_score(run_dir)
    assert len(loaded["pre_score_drafts_by_idx"]) == 42
    for d in loaded["pre_score_drafts_by_idx"].values():
        assert FORBIDDEN_SCORE_KEYS.isdisjoint(d.keys())

    assert rep["api_calls"] == 0
    assert rep["api_usd"] == 0.0
    assert rep["pre_scoring_freeze_verification"]["reward_calls_before_freeze"] == 0
    assert rep["pre_scoring_freeze_verification"]["score_fields_read_before_freeze"] == 0
    assert rep["untouched_banking_reserve_counts"] == {"W2": 22, "W3": 29, "W4": 38}
    assert rep["untouched_banking_reserve_total"] == 89


def test_scripted_reviewer_and_two_rule_diagnostic_tie_arm_u_and_trade_task1_for_task2(
    offline_audit_result: tuple[dict[str, Any], Path],
) -> None:
    rep, _run_dir = offline_audit_result
    o = rep["overall_42_scores"]
    assert o == {
        "draft_arm_0": 20,
        "whole_case_arm_w": 23,
        "model_per_unit_arm_u": 31,
        "existing_scripted_reviewer_s1": 31,
        "two_rule_diagnostic_s2": 31,
    }
    bw = rep["by_window_scores"]
    assert bw["W2"]["scripted_reviewer_s1"] == 8
    assert bw["W3"]["scripted_reviewer_s1"] == 11
    assert bw["W4"]["scripted_reviewer_s1"] == 12
    assert rep["subset_scores"]["multipart_15"]["existing_scripted_reviewer_s1"] == 12
    assert rep["subset_scores"]["general_17"]["existing_scripted_reviewer_s1"] == 17

    dis = rep["exact_disagreements_with_arm_u"]
    assert dis["s2_whole_case_final_disagreements_count"] == 0
    assert dis["s2_unit_level_disagreements_count"] == 0
    assert dis["s1_whole_case_final_disagreements_count"] == 2
    s1_dis_by_task = {d["task_index"]: d for d in dis["s1_whole_case_final_disagreements"]}
    assert set(s1_dis_by_task) == {1, 2}
    assert s1_dis_by_task[1]["s1_scripted_score"] == 100.0 and s1_dis_by_task[1]["arm_u_score"] == 0.0
    assert s1_dis_by_task[2]["s1_scripted_score"] == 0.0 and s1_dis_by_task[2]["arm_u_score"] == 100.0


def test_unit_option_multiplicity_pre_abstention_coverage_and_changed_policies(
    offline_audit_result: tuple[dict[str, Any], Path],
) -> None:
    rep, _run_dir = offline_audit_result
    mult = rep["flagged_unit_option_multiplicity"]
    assert mult["reviewed_tasks_count"] == 17
    assert mult["total_flagged_units"] == 20
    assert mult["single_option_units_count"] == 18
    assert mult["multiple_option_units_count"] == 2
    assert [u["task_index"] for u in mult["multiple_option_units"]] == [1, 2]

    cov = rep["candidate_coverage_pre_vs_post_abstention"]
    assert cov["whole_case_arm_w_all_42"] == 30
    assert cov["arm_u_pre_abstention_all_alt_all_42"] == 34
    assert cov["arm_u_post_abstention_saved_acc_all_42"] == 36
    assert cov["pre_abstention_gain_vs_arm_w"] == 4
    assert cov["post_abstention_gain_vs_arm_w"] == 6
    assert cov["tasks_differing_pre_vs_post_abstention_in_arm_u"] == [7, 8]

    chg = rep["subset_scores"]["changed_policy_since_prev_window_12"]
    assert chg["task_indices"] == [1, 2, 3, 4, 5, 15, 29, 30, 31, 32, 33, 34]
    assert chg["draft"] == 3
    assert chg["whole_case_arm_w"] == 4
    assert chg["model_per_unit_arm_u"] == 6
    assert chg["existing_scripted_reviewer_s1"] == 6
    assert chg["arm_u_fixes_on_changed_policies"] == [2, 29, 30]
    assert chg["arm_u_fixes_where_draft_was_right_in_prev_window"] == [29, 30]
    assert chg["s1_fixes_on_changed_policies"] == [1, 29, 30]
    assert chg["s1_fixes_where_draft_was_right_in_prev_window"] == [1, 29, 30]

    ver = rep["codex_diagnostic_verifications"]
    assert ver["task_23_over_limit_skipped_daily_cap"]["exceeded_ep30_daily_cap_without_new_info"] is True
    assert ver["shared_payee_in_new_payee_precedents"]["same_payee"] is True


def test_corrected_w2_w4_window_labels_and_gate0_fixture_isolation(tmp_path: Path) -> None:
    serve_rows = load_frozen_serving_rows()
    h_corr = build_causal_precedent_history(serve_rows, max_episode=54)
    assert h_corr["window_label_mode"] == "actual_serving_window"
    assert sorted({int(e["win"]) for e in h_corr["episodes"]}) == [2, 3, 4]

    h_leg = build_causal_precedent_history(serve_rows, max_episode=54, window_label_mode="legacy_w1_w3")
    assert sorted({int(e["win"]) for e in h_leg["episodes"]}) == [1, 2, 3]

    harnesses_by_window, _meta = reconstruct_frozen_window_harnesses()
    bundle, tasks, entries, mdoc = select_42_fresh_unit_localized_tasks(
        harnesses_by_window=harnesses_by_window,
        ignore_run_id=DEFAULT_UNIT_LOCALIZED_RUN_ID,
    )
    checks = run_gate0_unit_localized_checks(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks,
        entries=entries,
        manifest_doc=mdoc,
        scratch_root=tmp_path / "g0_iso",
    )
    assert checks["gate0_isolated_dev_fixture_disjoint_from_selected_holdout"] is True
    assert checks["offline_spend_usd"] == 0.0
