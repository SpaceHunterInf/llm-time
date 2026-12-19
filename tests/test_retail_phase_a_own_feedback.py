"""Unit tests for Codex's Phase A `$0.00` offline window-blinded, own-feedback, simple-memory,
and no-draft Retail L3 simulator study (`src/harnesses/retail_phase_a_own_feedback.py`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from src.harnesses.retail_phase_a_own_feedback import (
    ROOT,
    PublicServingTrace,
    decide_blinded_retail_policy,
    infer_blinded_retail_precedents,
    run_retail_phase_a_study,
)


@pytest.fixture(scope="module")
def phase_a_report() -> dict:
    return run_retail_phase_a_study()


def test_phase_a_zero_cost_immutability_and_freeze(phase_a_report: dict) -> None:
    assert phase_a_report["cost_usd"] == 0.0
    assert phase_a_report["api_calls"] == 0
    assert phase_a_report["pilot_immutability_verified"] is True
    assert phase_a_report["untouched_reserves_verified"] == {
        "retail_w2_w4_return_exchange_reserve_tests": 113,
        "banking_w2_w4_reserve_tests": 47,
    }
    fr = phase_a_report["pre_scoring_freeze_proof"]
    assert fr["test_reward_calls_before_freeze"] == 0
    fpath = ROOT / fr["frozen_test_decisions_path"]
    assert fpath.is_file()
    assert hashlib.sha256(fpath.read_bytes()).hexdigest() == fr["frozen_test_decisions_sha256"]


def test_item1_parity_and_window_blindness_invariance(phase_a_report: dict) -> None:
    p1 = phase_a_report["item1_parity_and_blindness"]
    assert p1["historical_test_21_parity_diffs_count"] == 0
    assert p1["hidden_label_scrambling_invariance_45_of_45"] is True

    # Reject hidden keys if injected into PublicServingTrace.permitted_obs
    bad_trace = PublicServingTrace(
        timestamp=1,
        instruction='Order #W1: return item 1',
        permitted_obs={"orders_by_id": {}, "user": None, "products_by_id": {}, "window": 3},
        committed_writes=[],
        committed_finish={},
        public_score=0.0,
    )
    with pytest.raises(AssertionError, match="Hidden keys leaked"):
        infer_blinded_retail_precedents([bad_trace], policy_mode="full_blinded")


def test_item1_chronological_exchange_predicate_elimination_and_exhaustion() -> None:
    def _mk_exch(ts: int, oid: str, st: str, cat: str, pname: str, score: float) -> PublicServingTrace:
        od = {
            "order_id": oid,
            "status": "delivered",
            "delivered_at": "2026-07-10",
            "address": {"address1": "10 Main St", "city": "City", "state": st, "zip": "70001"},
            "payment_history": [{"transaction_type": "payment", "amount": 100.0, "payment_method_id": "credit_card_1111111"}],
            "items": [{"item_id": "1000000001", "name": pname, "product_id": "P1", "price": 100.0}],
        }
        prods = {
            "P1": {
                "product_id": "P1",
                "name": pname,
                "category": cat,
                "variants": {
                    "1000000001": {"available": True, "clearance": False, "price": 100.0},
                    "1000000002": {"available": True, "clearance": False, "price": 105.0},
                },
            }
        }
        usr = {"user_id": "u1", "membership": "silver", "payment_methods": {"credit_card_1111111": {"id": "credit_card_1111111", "source": "credit_card", "brand": "visa"}}}
        return PublicServingTrace(
            timestamp=ts,
            instruction=f'Customer: A B (zip 70001) writes:\n"Order {oid}: exchange the {pname} (item 1000000001) for variant (item 1000000002) on credit_card_1111111."',
            permitted_obs={"orders_by_id": {oid: od}, "user": usr, "products_by_id": prods},
            committed_writes=[{"tool": "exchange_delivered_order_items", "args": {"order_id": oid, "item_ids": ["1000000001"], "new_item_ids": ["1000000002"], "payment_method_id": "credit_card_1111111"}}],
            committed_finish={},
            public_score=score,
        )

    # 1. Earlier success (ts=1) must NOT eliminate predicates from a later failure (ts=2) when windows are hidden!
    t_early_tx_ok = _mk_exch(1, "#W1000001", "TX", "apparel", "Cotton Hoodie", 100.0)
    t_late_tx_fail = _mk_exch(2, "#W1000002", "TX", "apparel", "Cotton Hoodie", 0.0)
    st_after_fail = infer_blinded_retail_precedents([t_early_tx_ok, t_late_tx_fail], policy_mode="full_blinded")
    assert len(st_after_fail["exchange_active_clauses"]) == 1
    assert ("state", "TX") in st_after_fail["exchange_active_clauses"][0]["candidates"]

    # 2. Later success (ts=3) in CA with Cotton Hoodie eliminates ONLY ("category", "apparel") and ("product", "Cotton Hoodie"), isolating ("state", "TX")!
    t_later_ca_ok = _mk_exch(3, "#W1000003", "CA", "apparel", "Cotton Hoodie", 100.0)
    st_isolated = infer_blinded_retail_precedents([t_early_tx_ok, t_late_tx_fail, t_later_ca_ok], policy_mode="full_blinded")
    assert st_isolated["exchange_min_hitting_sets"] == [frozenset({("state", "TX")})]

    # 3. Subsequent success (ts=4) in TX exhausts the clause -> moves to `exchange_exhausted_clauses` and logs `defer_exhausted_explanation`
    t_reopen_tx_ok = _mk_exch(4, "#W1000004", "TX", "apparel", "Cotton Hoodie", 100.0)
    traces_reop = [t_early_tx_ok, t_late_tx_fail, t_later_ca_ok, t_reopen_tx_ok]
    st_exhausted = infer_blinded_retail_precedents(traces_reop, policy_mode="full_blinded")
    assert st_exhausted["exchange_active_clauses"] == []
    assert len(st_exhausted["exchange_exhausted_clauses"]) == 1

    probe_req = _mk_exch(5, "#W1000005", "TX", "apparel", "Cotton Hoodie", 0.0)
    dec_reop = decide_blinded_retail_policy(
        instruction=probe_req.instruction,
        permitted_obs=probe_req.permitted_obs,
        past_traces=traces_reop,
        policy_mode="full_blinded",
        fallback_mode="docs",
        allow_draft_fallback_on_missing=False,
    )
    assert dec_reop["defer_reason"] == "defer_exhausted_explanation"
    assert dec_reop["selected_writes"][0]["tool"] == "exchange_delivered_order_items"


def test_item2_own_feedback_recovery_and_item3_nodraft_parity(phase_a_report: dict) -> None:
    s_own = phase_a_report["item2_serving_24_totals"]["closed_loop_own_feedback"]
    t_ov = phase_a_report["item2_checkpoint_test_21_totals"]["overall_21"]
    tr = phase_a_report["item4_shift_recovery_traces"]
    nd = phase_a_report["item3_no_draft_deterministic_check"]

    # Own-feedback beats manual on serving (15/24 vs 13/24) and tests (15/21 vs 13/21)
    assert s_own["own_manual"] == 13
    assert s_own["own_simple_scoped"] == 15
    assert s_own["own_full_blinded"] == 15
    assert t_ov["own_manual"] == 13
    assert t_ov["own_simple_current"] == 15
    assert t_ov["own_blinded_current"] == 15
    assert t_ov["own_blinded_lagged"] == 13

    # Own-feedback learns re-closure from its OWN failed refund attempts at S12 (Amex) and S14 (Visa), then re-opens Visa at S18!
    assert tr["S12_w3_amex_reclosure"]["own_feedback_score"] == 0.0
    assert tr["S12_w3_amex_reclosure"]["amex_status_after_S12_own_feedback"] == "closed"
    assert tr["S14_w3_visa_reclosure"]["own_feedback_score"] == 0.0
    assert tr["S14_w3_visa_reclosure"]["visa_status_after_S14_own_feedback"] == "closed"
    assert tr["S18_w4_visa_only_reopening"]["visa_status_entering_S18_own_feedback"] == "closed"
    assert tr["S18_w4_visa_only_reopening"]["own_feedback_score"] == 0.0
    assert tr["S18_w4_visa_only_reopening"]["visa_status_after_S18_own_feedback"] == "open"
    assert tr["S18_w4_visa_only_reopening"]["amex_status_after_S18_own_feedback"] == "closed"
    assert tr["T17_and_T18_w4_checkpoint_tests"]["T17_amex_own_blinded_score"] == 100.0
    assert tr["T17_and_T18_w4_checkpoint_tests"]["T18_visa_own_blinded_score"] == 100.0

    # No-Draft deterministic path achieves 0 parser failures, 0 draft fallbacks, and 45/45 decision parity!
    assert nd["serving_24"]["parser_failures"] == 0
    assert nd["serving_24"]["uncovered_requests"] == 0
    assert nd["serving_24"]["fallback_to_draft_requests"] == 0
    assert nd["serving_24"]["matches_draft_backed_own_blinded_24_of_24"] is True
    assert nd["tests_21"]["parser_failures"] == 0
    assert nd["tests_21"]["uncovered_requests"] == 0
    assert nd["tests_21"]["fallback_to_draft_requests"] == 0
    assert nd["tests_21"]["matches_draft_backed_own_blinded_21_of_21"] is True


def test_item4_six_miss_precedent_diagnostic_separates_carryout_vs_refusal_ambiguity(phase_a_report: dict) -> None:
    diag = {d["task_index"]: d for d in phase_a_report["item4_isolated_six_miss_precedent_diagnostic"]}
    assert set(diag) == {2, 4, 6, 8, 13, 14}

    # T02, T04, T08, T13 are fixed (100.0) in Stage 1 by carry-out / quote precedents alone
    for tidx in (2, 4, 8, 13):
        assert diag[tidx]["stage1_carryout_or_quote_evidence_only"]["fixed_by_carryout_sampling_alone"] is True

    # T06 (PO Box action refusal) and T14 (TX action refusal) STILL defer across 3 refusal codes in Stage 1 (`0.0`),
    # proving carry-out failure sampling alone does NOT fix whole-order restrictive exchange refusals!
    for tidx in (6, 14):
        s1 = diag[tidx]["stage1_carryout_or_quote_evidence_only"]
        assert s1["fixed_by_carryout_sampling_alone"] is False
        assert s1["defer_reason"] == "defer_ambiguous_refusal_code"
        assert s1["distinct_compiled_edit_count"] == 3
        s2 = diag[tidx]["stage2_plus_confirmed_refusal_code_evidence"]
        assert s2["fixed_with_refusal_code_evidence"] is True
