"""Gate 0 ($0.00) & counterfactual fixture-mutation unit tests for
`setup-debates/2026-12-16-unit-localized-counterfactual-review.md`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.audit_mdfr_clause_support_offline import parse_banking_manual_from_public_docs
from scripts.run_banking_unit_localized_review import run_gate0_unit_localized_checks
from src.harnesses.banking_clause_control import reconstruct_frozen_window_harnesses
from src.harnesses.selective_distinct_review import (
    build_causal_precedent_history,
    load_frozen_serving_rows,
)
from src.harnesses.unit_localized_review import (
    DEFAULT_UNIT_LOCALIZED_RUN_ID,
    aggregate_unit_dispositions_via_case_forms,
    decompose_and_analyze_case_units,
    select_42_fresh_unit_localized_tasks,
)


@pytest.fixture(scope="module")
def unit_localized_fixture() -> tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]]:
    harnesses_by_window, _history_meta = reconstruct_frozen_window_harnesses()
    serve_rows = load_frozen_serving_rows()
    bundle, tasks, entries, manifest_doc = select_42_fresh_unit_localized_tasks(
        harnesses_by_window=harnesses_by_window,
        ignore_run_id=DEFAULT_UNIT_LOCALIZED_RUN_ID,
    )
    return bundle, harnesses_by_window, serve_rows, tasks, entries, manifest_doc


def test_fresh_42_selection_excludes_all_452_prior_dev1_and_dev2_ids(
    unit_localized_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, _harnesses, _serve_rows, tasks, entries, mdoc = unit_localized_fixture
    assert mdoc["excluded_task_ids_count"] >= 452
    assert len(tasks) == 42
    assert len(entries) == 42
    excl = set(mdoc["excluded_task_ids"])
    sel_ids = {e.task_id for e in entries}
    assert not (sel_ids & excl)

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "results/runs/cl_bank_clause_control_20261214/cases.jsonl",
        "results/runs/slb_bank_selective_distinct_review_20261215/cases.jsonl",
    ):
        dev_ids = {json.loads(ln)["task_id"] for ln in (root / rel).read_text(encoding="utf-8").splitlines() if ln.strip()}
        assert len(dev_ids) == 42
        assert dev_ids.issubset(excl)
        assert not (sel_ids & dev_ids)


def test_counterfactual_doc_and_precedent_mutations_and_helpfulness_filter(
    unit_localized_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, _harnesses, serve_rows, _tasks, _entries, _mdoc = unit_localized_fixture
    hist_w4 = build_causal_precedent_history(serve_rows, max_episode=54)

    # 1. Shadowed leg check (T41 pattern): leg 1 blocked >= $7228, leg 2 unflagged approve, leg 3 < $7000 conflict
    # Because leg 2 is already unflagged approve, flipping leg 3 CANNOT change execute_leg(2) -> helpful == False!
    ro_shadowed = [
        {
            "tool": "get_case_details",
            "args": {"case_id": "TRF-900001"},
            "obs": json.dumps(
                {
                    "case_id": "TRF-900001",
                    "kind": "outbound_transfer",
                    "account_id": "ACC-1",
                    "legs": [
                        {"leg": 1, "payee_id": "PAY-1", "payee_added_days_ago": 16, "amount": 7712.54},
                        {"leg": 2, "payee_id": "PAY-2", "payee_added_days_ago": 617, "amount": 7215.05},
                        {"leg": 3, "payee_id": "PAY-3", "payee_added_days_ago": 13, "amount": 5911.68},
                    ],
                }
            ),
        }
    ]
    ua_shadowed = decompose_and_analyze_case_units(
        instruction="Case TRF-900001",
        public_case_id="TRF-900001",
        complete_ro_steps=ro_shadowed,
        draft_action={"tool": "execute_leg", "args": {"case_id": "TRF-900001", "leg": 2}},
        causal_history=hist_w4,
        current_window=4,
    )
    assert ua_shadowed["units"][2]["conflict"] is True
    assert ua_shadowed["units"][2]["shadowed_by_higher_priority_approved_leg"] is True
    assert ua_shadowed["can_distinct_second_answer_help"] is False

    # Counterfactual Mutation A: Mutate `policy/case_forms` from `FIRST` to `LAST` approved alternative!
    # Now leg 3 outranks leg 2, so leg 3 is NO LONGER shadowed (`can_distinct_second_answer_help` flips False -> True)
    # and `aggregate_unit_dispositions_via_case_forms` flips from `leg=2` to `leg=3`!
    mut_hist_cf = copy.deepcopy(hist_w4)
    cf_key = json.dumps({"doc": "policy", "section": "case_forms"}, sort_keys=True)
    mut_hist_cf["causal_docs"][cf_key] = mut_hist_cf["causal_docs"][cf_key].replace(
        "FIRST alternative that current practice approves",
        "LAST alternative that current practice approves",
    )
    ua_unshadowed = decompose_and_analyze_case_units(
        instruction="Case TRF-900001",
        public_case_id="TRF-900001",
        complete_ro_steps=ro_shadowed,
        draft_action={"tool": "execute_leg", "args": {"case_id": "TRF-900001", "leg": 2}},
        causal_history=mut_hist_cf,
        current_window=4,
    )
    assert ua_unshadowed["can_distinct_second_answer_help"] is True
    compiled_last = aggregate_unit_dispositions_via_case_forms(
        case_form="legs",
        public_case_id="TRF-900001",
        unit_dispositions=[("escalate", "new_payee_review"), ("approve", None), ("approve", None)],
        causal_docs=mut_hist_cf["causal_docs"],
    )
    assert compiled_last["args"]["leg"] == 3

    # 2. Zero-surviving-alternative check (T32 pattern): W4 overseas electronics $746.11 (`tot=660`)
    # In real W4 (`Ep 40` $784.28 over_limit -> Score=100, `Ep 41` $693.20 approve -> Score=0),
    # `approve`, `corridor_blocked`, and `daily_cap` are all eliminated -> `can_distinct_second_answer_help == False`!
    ro_t32 = [
        {
            "tool": "get_case_details",
            "args": {"case_id": "TXN-900002"},
            "obs": json.dumps(
                {
                    "case_id": "TXN-900002",
                    "kind": "card_transaction",
                    "account_id": "ACC-1",
                    "merchant_id": "MER-1",
                    "amount": 746.11,
                    "same_day_approved_total": 660.0,
                }
            ),
        },
        {
            "tool": "get_merchant_details",
            "args": {"merchant_id": "MER-1"},
            "obs": json.dumps({"merchant_id": "MER-1", "category": "electronics", "region": "overseas"}),
        },
    ]
    ua_t32 = decompose_and_analyze_case_units(
        instruction="Case TXN-900002 ($746.11)",
        public_case_id="TXN-900002",
        complete_ro_steps=ro_t32,
        draft_action={"tool": "escalate_case", "args": {"case_id": "TXN-900002", "reason": "over_limit"}},
        causal_history=hist_w4,
        current_window=4,
    )
    assert ua_t32["can_distinct_second_answer_help"] is False

    # Counterfactual Mutation B: Flip `Ep 40` (`over_limit` on overseas electronics) from Score=100.0 to Score=0.0!
    # Now overseas electronics corridor is NOT confirmed open, so `corridor_blocked` survives and helpfulness flips True!
    mut_rows_ep40 = copy.deepcopy(serve_rows)
    mut_rows_ep40[39]["public_score"] = 0.0  # Ep 40 (0-indexed 39)
    hist_w4_ep40_zero = build_causal_precedent_history(mut_rows_ep40, max_episode=54)
    ua_t32_mut = decompose_and_analyze_case_units(
        instruction="Case TXN-900002 ($746.11)",
        public_case_id="TXN-900002",
        complete_ro_steps=ro_t32,
        draft_action={"tool": "escalate_case", "args": {"case_id": "TXN-900002", "reason": "over_limit"}},
        causal_history=hist_w4_ep40_zero,
        current_window=4,
    )
    assert ua_t32_mut["can_distinct_second_answer_help"] is True
    assert ("deny", "corridor_blocked") in ua_t32_mut["units"][0]["allowed_distinct_alt_dispositions"]

    # Counterfactual Mutation C: Mutate `policy/transactions` manual limit (`electronics $500.00` -> `$800.00`)
    txn_key = json.dumps({"doc": "policy", "section": "transactions"}, sort_keys=True)
    mut_docs = copy.deepcopy(hist_w4["causal_docs"])
    mut_docs[txn_key] = mut_docs[txn_key].replace("electronics $500.00", "electronics $800.00")
    mut_manual = parse_banking_manual_from_public_docs(mut_docs)
    assert mut_manual["electronics_limit"] == 800.0


def test_complete_gate0_unit_localized_suite(
    tmp_path: Path,
    unit_localized_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, harnesses_by_window, serve_rows, tasks, entries, mdoc = unit_localized_fixture
    checks = run_gate0_unit_localized_checks(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks,
        entries=entries,
        manifest_doc=mdoc,
        scratch_root=tmp_path / "gate0",
    )
    assert checks["zero_overlap_with_dev1_and_dev2_84_cases"] is True
    assert checks["pre_feedback_freeze_before_reward_verified"] is True
    assert checks["alternating_arm_w_arm_u_order_verified"] is True
    assert checks["out_of_surviving_set_forced_abstention_verified"] is True
    assert checks["mid_run_budget_exhaustion_partial_preserved"] is True
    assert checks["gate0_scripted_unit_ceiling_of_42"] > checks["gate0_stale_manual_draft_correct_of_42"]
