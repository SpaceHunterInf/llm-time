"""Offline ($0.00) unit tests for `setup-debates/2026-12-18-independent-banking-lagged-control-study.md`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.run_independent_banking_study import run_gate0_independent_banking_checks
from src.core.ledger import CostLedger
from src.core.llm_client import MeteredLLMClient
from src.harnesses.independent_banking_study import (
    DEFAULT_INDEPENDENT_BANKING_RUN_ID,
    HARD_BUDGET_CAP_USD,
    build_branch_causal_history,
    evaluate_deterministic_unit_branch_no_feedback,
    evaluate_exploratory_hybrid_h_no_feedback,
    fetch_static_public_banking_docs_on_sandbox,
    select_independent_banking_study_manifest,
)
from src.harnesses.selective_distinct_review import (
    SelectiveReviewTaskEntry,
    load_frozen_serving_rows,
)

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes test runners.


@pytest.fixture(scope="module")
def indep_manifest_fixture() -> tuple[dict[str, Any], list[Any], list[Any], list[Any], list[Any], dict[str, Any]]:
    return select_independent_banking_study_manifest(ignore_run_id=DEFAULT_INDEPENDENT_BANKING_RUN_ID)


def test_disjoint_54_serving_and_42_test_selection_excludes_all_494_prior_ids_and_preserves_47_reserve(
    indep_manifest_fixture: tuple[dict[str, Any], list[Any], list[Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, s_tasks, s_entries, t_tasks, t_entries, mdoc = indep_manifest_fixture
    assert HARD_BUDGET_CAP_USD == 1.45
    assert mdoc["excluded_task_ids_count"] >= 494
    assert len(s_tasks) == 54 and len(s_entries) == 54
    assert len(t_tasks) == 42 and len(t_entries) == 42

    excl = set(mdoc["excluded_task_ids"])
    s_ids = {e.task_id for e in s_entries}
    t_ids = {e.task_id for e in t_entries}
    assert s_ids.isdisjoint(t_ids)
    assert (s_ids | t_ids).isdisjoint(excl)

    pc = mdoc["pool_counts_by_window"]
    assert (
        pc["W2"]["remaining_test_in_reserve_after_selection"]
        + pc["W3"]["remaining_test_in_reserve_after_selection"]
        + pc["W4"]["remaining_test_in_reserve_after_selection"]
        == 47
    )


def test_current_vs_lagged_feedback_and_cofiring_and_exploratory_h_gating(
    tmp_path: Path,
    indep_manifest_fixture: tuple[dict[str, Any], list[Any], list[Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, _s_tasks, _s_entries, _t_tasks, _t_entries, _mdoc = indep_manifest_fixture
    serve_rows = load_frozen_serving_rows()
    static_docs = fetch_static_public_banking_docs_on_sandbox(bundle, bundle["serving"][0])

    # 1. W4 daily_cap reduction ($2,000 -> $1,700): sum=$1,903.29 is caught by `D_current` (1..54, W4)
    #    and NOT triggered by `D_lagged` (1..36, W3 where $1,903.29 <= recent W3 approved sums / < $2,043.77)!
    hist_w4_curr = build_branch_causal_history(
        serve_rows=serve_rows,
        max_episode=54,
        static_public_docs_fallback=static_docs,
    )
    hist_w4_lag = build_branch_causal_history(
        serve_rows=serve_rows,
        max_episode=36,
        static_public_docs_fallback=static_docs,
    )

    sample_w4_task = next(
        t for t in bundle["test_set"](4) if "TXN-" in str(t.instruction) and str(t.task_id) in set(_mdoc["excluded_task_ids"])
    )
    import re as _re
    cid = _re.search(r"\b(TXN-\d+)\b", str(sample_w4_task.instruction)).group(1)  # type: ignore[union-attr]
    ro_steps = [
        {
            "tool": "get_case_details",
            "args": {"case_id": cid},
            "obs": json.dumps(
                {
                    "case_id": cid,
                    "kind": "card_transaction",
                    "account_id": "ACC-1",
                    "merchant_id": "MER-1",
                    "amount": 903.29,
                    "same_day_approved_total": 1000.0,
                }
            ),
        },
        {
            "tool": "get_merchant_details",
            "args": {"merchant_id": "MER-1"},
            "obs": json.dumps({"merchant_id": "MER-1", "category": "groceries", "region": "domestic"}),
        },
    ]
    fake_entry = SelectiveReviewTaskEntry(
        task_index=1,
        window=4,
        canonical_window_pos=0,
        row_cutoff=54,
        frozen_timestamp=55,
        task_id="bank3_synthetic_test",
        sha256_selection_key="x",
        sha256_random_control_key="x",
        public_case_id=cid,
        expected_public_scope="banking_card_txn",
        cached_doc_keys_shown=[],
        audit_slice="adapt",
        audit_family="txn",
    )
    draft_rec = {
        "draft_action": {"tool": "approve_case", "args": {"case_id": cid}},
        "steps": ro_steps,
        "pre_commit_ro_steps": ro_steps,
    }

    dc = evaluate_deterministic_unit_branch_no_feedback(
        bundle=bundle,
        task=sample_w4_task,
        entry=fake_entry,
        draft_record=draft_rec,
        complete_ro_steps=ro_steps,
        extra_lookups_count=0,
        causal_history=hist_w4_curr,
        effective_window=4,
        co_firing_card_daily_cap=False,
        strict_abstain_multi_option=False,
    )
    dl = evaluate_deterministic_unit_branch_no_feedback(
        bundle=bundle,
        task=sample_w4_task,
        entry=fake_entry,
        draft_record=draft_rec,
        complete_ro_steps=ro_steps,
        extra_lookups_count=0,
        causal_history=hist_w4_lag,
        effective_window=3,
        co_firing_card_daily_cap=False,
        strict_abstain_multi_option=False,
    )
    assert dc["triggered"] is True and dc["selected_action"]["tool"] == "escalate_case"
    assert dl["triggered"] is False and dl["selected_action"]["tool"] == "approve_case"

    # 2. Exploratory H makes 0 LLM calls on single-option `dc`!
    h_ledger = CostLedger(results_root=tmp_path / "h_chk", run_id="h_chk_1", phase="test", max_usd=1.0)
    h_client = MeteredLLMClient(model="mock", ledger=h_ledger)
    h_res = evaluate_exploratory_hybrid_h_no_feedback(
        bundle=bundle,
        task=sample_w4_task,
        entry=fake_entry,
        draft_record=draft_rec,
        complete_ro_steps=ro_steps,
        causal_history=hist_w4_curr,
        d_current_res=dc,
        reviewer_client=h_client,
        ledger=h_ledger,
        excluded_task_ids=set(),
        other_selected_case_ids={cid},
    )
    assert h_res["eligible_multi_option_within_interval"] is False
    assert h_res["llm_called"] is False
    assert h_ledger.run_calls == 0

    # 3. `D_cofire` catches Task-23-style co-firing ($707.11 + $1,390.00 = $2,097.11 > $2,043.77) while unmodified `D` skips it
    sample_w3_txn = next(
        t for t in bundle["test_set"](3) if "TXN-" in str(t.instruction) and str(t.task_id) in set(_mdoc["excluded_task_ids"])
    )
    cid23 = _re.search(r"\b(TXN-\d+)\b", str(sample_w3_txn.instruction)).group(1)  # type: ignore[union-attr]
    ro_t23 = [
        {
            "tool": "get_case_details",
            "args": {"case_id": cid23},
            "obs": json.dumps(
                {
                    "case_id": cid23,
                    "kind": "card_transaction",
                    "account_id": "ACC-1",
                    "merchant_id": "MER-1",
                    "amount": 707.11,
                    "same_day_approved_total": 1390.0,
                }
            ),
        },
        {
            "tool": "get_merchant_details",
            "args": {"merchant_id": "MER-1"},
            "obs": json.dumps({"merchant_id": "MER-1", "category": "electronics", "region": "domestic"}),
        },
    ]
    entry_t23 = SelectiveReviewTaskEntry(
        task_index=23,
        window=3,
        canonical_window_pos=0,
        row_cutoff=36,
        frozen_timestamp=37,
        task_id="bank3_synthetic_t23",
        sha256_selection_key="x",
        sha256_random_control_key="x",
        public_case_id=cid23,
        expected_public_scope="banking_card_txn",
        cached_doc_keys_shown=[],
        audit_slice="adapt",
        audit_family="txn",
    )
    draft_t23 = {
        "draft_action": {"tool": "escalate_case", "args": {"case_id": cid23, "reason": "over_limit"}},
        "steps": ro_t23,
        "pre_commit_ro_steps": ro_t23,
    }
    d_unmod_23 = evaluate_deterministic_unit_branch_no_feedback(
        bundle=bundle,
        task=sample_w3_txn,
        entry=entry_t23,
        draft_record=draft_t23,
        complete_ro_steps=ro_t23,
        extra_lookups_count=0,
        causal_history=hist_w4_lag,
        effective_window=3,
        co_firing_card_daily_cap=False,
        strict_abstain_multi_option=False,
    )
    d_cofire_23 = evaluate_deterministic_unit_branch_no_feedback(
        bundle=bundle,
        task=sample_w3_txn,
        entry=entry_t23,
        draft_record=draft_t23,
        complete_ro_steps=ro_t23,
        extra_lookups_count=0,
        causal_history=hist_w4_lag,
        effective_window=3,
        co_firing_card_daily_cap=True,
        strict_abstain_multi_option=False,
    )
    assert d_unmod_23["triggered"] is False
    assert d_cofire_23["triggered"] is True


def test_complete_gate0_independent_banking_suite(
    tmp_path: Path,
    indep_manifest_fixture: tuple[dict[str, Any], list[Any], list[Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, _s_tasks, s_entries, _t_tasks, t_entries, mdoc = indep_manifest_fixture
    checks = run_gate0_independent_banking_checks(
        bundle=bundle,
        serving_entries=s_entries,
        test_entries=t_entries,
        manifest_doc=mdoc,
        scratch_root=tmp_path / "g0_indep",
    )
    assert checks["gate0_isolated_from_selected_and_reserve_tasks"] is True
    assert checks["score_free_phase1_draft_file_verified"] is True
    assert checks["pre_feedback_freeze_before_test_reward_verified"] is True
    assert checks["w2_lagged_zero_episode_equals_draft_verified"] is True
    assert checks["remaining_untouched_w2_w4_reserve_test_tasks"] == 47
    assert checks["gate0_fixture_d_current_correct_of_42"] > checks["gate0_fixture_draft_correct_of_42"]
    assert checks["offline_spend_usd"] == 0.0
