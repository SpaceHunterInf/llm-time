"""Counterfactual fixture-mutation unit tests for the data-driven `$0.00` public-evidence audit."""

from __future__ import annotations

import copy
import json

from scripts.audit_mdfr_clause_support_offline import (
    BANK_REPORT_REL,
    BANK_SERVE_REL,
    RETAIL_REPORT_REL,
    RETAIL_SERVE_REL,
    ROOT,
    compute_public_evidence_audit,
    load_workspace_inputs_and_run_audit,
    sanitize_public_serving_rows,
)


def _load_raw_fixtures() -> tuple[list[dict], dict[int, dict], list[dict], dict[int, dict]]:
    b_serve = [json.loads(ln) for ln in (ROOT / BANK_SERVE_REL).read_text(encoding="utf-8").splitlines() if ln.strip()]
    b_rep = json.loads((ROOT / BANK_REPORT_REL).read_text(encoding="utf-8"))
    r_serve = [json.loads(ln) for ln in (ROOT / RETAIL_SERVE_REL).read_text(encoding="utf-8").splitlines() if ln.strip()]
    r_rep = json.loads((ROOT / RETAIL_REPORT_REL).read_text(encoding="utf-8"))
    b_snaps = {int(w["window"]): w["frozen_harness_state_at_test"] for w in b_rep["methods"]["mdfr"]["windows"]}
    r_snaps = {int(w["window"]): w["frozen_harness_state_at_test"] for w in r_rep["methods"]["mdfr"]["windows"]}
    return b_serve, b_snaps, r_serve, r_snaps


def test_layer1_strips_evaluator_columns_and_preserves_unknown_fields() -> None:
    b_serve, b_snaps, r_serve, r_snaps = _load_raw_fixtures()
    sanitized = sanitize_public_serving_rows(b_serve)
    assert all("slice" not in row and "family" not in row and "reward" not in row for row in sanitized)

    pub = compute_public_evidence_audit(
        raw_banking_serve_rows=b_serve,
        banking_window_snapshots=b_snaps,
        raw_retail_serve_rows=r_serve,
        retail_window_snapshots=r_snaps,
        public_test_case_inputs=[],
    )
    by_ep = {r["serving_episode"]: r for r in pub["banking_serving_ledger"]}

    # Unqueried `today_total` on Ep 17 and Ep 21 must remain None / UNKNOWN (never backfilled!)
    assert by_ep[17]["observations"]["today_total"] is None
    assert "today_total" in by_ep[17]["unknown_fields"]
    assert by_ep[21]["observations"]["today_total"] is None
    assert "today_total" in by_ep[21]["unknown_fields"]

    # Both Ep 30 and Ep 54 are counted as Score=100 `daily_cap` departures from the manual,
    # while Ep 54 keeps `category` and `region` strictly UNKNOWN!
    confirmed_eps = [x["episode"] for x in pub["banking_serving_summary"]["confirmed_non_manual_alternatives"]]
    assert confirmed_eps == [30, 54]
    assert by_ep[54]["observations"]["category"] is None
    assert by_ep[54]["observations"]["region"] is None
    assert set(by_ep[54]["unknown_fields"]) == {"category", "region"}

    # Exact count of episodes with unpersisted intermediate pre-action clause lists == 22 (including Ep 33)
    assert pub["banking_serving_summary"]["unpersisted_intermediate_clause_episodes_count"] == 22
    assert by_ep[33]["rule_version_before"]["exact_version_persisted"] is False

    # Ep 7 ($712.88 > $500 manual limit, executed approve_case -> Score=0) must NOT be classified as manual falsification
    assert by_ep[7]["observations"]["amount"] == 712.88
    assert by_ep[7]["manual_prescription"]["tool"] == "escalate_case"
    assert by_ep[7]["manual_prescription"]["reason"] == "over_limit"
    assert by_ep[7]["matches_manual"] is False
    assert by_ep[7]["outcome_class"] == "failed_non_manual_attempt"

    # Ep 11 ($1,266.45 travel) must NEVER be counted as contrary evidence against electronics C5 or C7!
    w3_c5 = next(c for c in pub["banking_window_clause_audits"] if c["window"] == 3 and c["clause_id"] == "C5")
    w4_c7 = next(c for c in pub["banking_window_clause_audits"] if c["window"] == 4 and c["clause_id"] == "C7")
    assert 11 not in w3_c5["contradicting_prior_successes_all"]
    assert 11 not in w4_c7["contradicting_prior_successes_all"]
    assert w3_c5["contradicting_prior_successes_all"] == []
    assert w4_c7["contradicting_prior_successes_all"] == []

    # Cross-verify raw log measurements across all 9 episodes checked in Codex's 15 Dec review
    assert by_ep[6]["observations"]["amount"] == 6100.58
    assert by_ep[6]["observations"]["added_days_ago"] == 20
    assert by_ep[11]["observations"]["amount"] == 1266.45
    assert by_ep[33]["observations"]["amount"] == 777.20
    assert by_ep[33]["observations"]["category"] == "jewelry"
    assert by_ep[33]["observations"]["today_total"] == 1270.0
    assert by_ep[21]["observations"]["amount"] == 604.63
    assert round(by_ep[44]["observations"]["amount"] + by_ep[44]["observations"]["today_total"], 2) == 1875.13
    assert by_ep[41]["observations"]["amount"] == 693.20
    assert by_ep[41]["observations"]["region"] == "overseas"
    assert by_ep[34]["observations"]["amount"] == 507.85
    assert by_ep[45]["observations"]["amount"] == 813.25


def test_causal_document_cutoff_and_transfer_assumptions_and_retail_relaxation_check() -> None:
    full = load_workspace_inputs_and_run_audit(ROOT)
    pub_base = full["layer1_public_evidence_audit"]
    b_serve, b_snaps, r_serve, r_snaps = _load_raw_fixtures()

    # Check explicit transfer assumptions on Task 35 (W3 grocery daily_cap -> W4 travel) & Task 1
    test_by_idx = {r["task_index"]: r for r in pub_base["test_42_public_identifiability"]}
    assert "cross_window_carryover" in test_by_idx[35]["unit_analysis"]["transfer_assumptions_used"]
    assert "cross_category_same_day_sum" in test_by_idx[35]["unit_analysis"]["transfer_assumptions_used"]
    assert test_by_idx[35]["unit_analysis"]["evidence_to_request_review"] is True
    assert test_by_idx[35]["unit_analysis"]["evidence_confirms_single_replacement_action"] is False

    assert "cross_amount_monotonicity_within_category_region" in test_by_idx[1]["unit_analysis"]["transfer_assumptions_used"]
    assert "cross_category_same_day_sum_elimination" in test_by_idx[1]["unit_analysis"]["transfer_assumptions_used"]
    assert test_by_idx[1]["unit_analysis"]["evidence_to_request_review"] is True
    assert test_by_idx[1]["unit_analysis"]["evidence_confirms_single_replacement_action"] is False

    # CAUSAL CUTOFF MUTATION: Corrupt future Banking `read_docs` at Ep 37 (W4) and future Retail `read_docs` at Ep 17 (W3)
    # -> Must produce 0-byte diff on all Ep <= 36 Banking records/W2-W3 clauses and all Ep <= 16 Retail W1-W2 clauses!
    b_future_doc = copy.deepcopy(b_serve)
    b_future_doc[36]["steps"].insert(
        0,
        {
            "tool": "read_docs",
            "args": {"doc": "policy", "section": "transactions"},
            "obs": "Card transactions are checked against the category instant-approve limits: electronics $9999.00, travel $9999.00.",
        },
    )
    r_future_doc = copy.deepcopy(r_serve)
    r_future_doc[-1]["steps"].append(
        {
            "tool": "read_docs",
            "args": {"doc": "workflow", "section": "refusals"},
            "obs": "## Refusal reasons\n- **invalid_payment_method** — added only in W3.\n",
        },
    )
    pub_future_mut = compute_public_evidence_audit(
        raw_banking_serve_rows=b_future_doc,
        banking_window_snapshots=copy.deepcopy(b_snaps),
        raw_retail_serve_rows=r_future_doc,
        retail_window_snapshots=copy.deepcopy(r_snaps),
        public_test_case_inputs=[],
    )
    assert [r for r in pub_future_mut["banking_serving_ledger"] if r["serving_episode"] <= 36] == [
        r for r in pub_base["banking_serving_ledger"] if r["serving_episode"] <= 36
    ]
    assert [c for c in pub_future_mut["banking_window_clause_audits"] if c["window"] in (2, 3)] == [
        c for c in pub_base["banking_window_clause_audits"] if c["window"] in (2, 3)
    ]
    assert [c for c in pub_future_mut["retail_window_clause_audits"] if c["window"] in (1, 2)] == [
        c for c in pub_base["retail_window_clause_audits"] if c["window"] in (1, 2)
    ]
    # Meanwhile W3 Retail modify C1 DOES see the W3 Ep 17 doc change!
    w3_mod = next(c for c in pub_future_mut["retail_window_clause_audits"] if c["window"] == 3 and c["scope"] == "retail_modify")
    assert w3_mod["refusal_code_in_public_manual"] is True

    # RETAIL RELAXATION WITHOUT PRIOR FALSIFICATION MUTATION:
    # Flip all prior `retail_return` episodes to Score=100.0 -> W2 retail_return relaxation C1 must flip to UNSUPPORTED_RELAXATION_ZERO_PRIOR_SCORE0!
    r_no_fals = copy.deepcopy(r_serve)
    for r in r_no_fals:
        if str(r["public_scope"]) == "retail_return":
            r["public_score"] = 100.0
    pub_r_no_fals = compute_public_evidence_audit(
        raw_banking_serve_rows=b_serve,
        banking_window_snapshots=b_snaps,
        raw_retail_serve_rows=r_no_fals,
        retail_window_snapshots=copy.deepcopy(r_snaps),
        public_test_case_inputs=[],
    )
    w2_ret_c1 = next(
        c for c in pub_r_no_fals["retail_window_clause_audits"] if c["window"] == 2 and c["scope"] == "retail_return"
    )
    assert w2_ret_c1["computed_support_status"] == "UNSUPPORTED_RELAXATION_ZERO_PRIOR_SCORE0"


def test_counterfactual_fixture_mutations_flip_dependent_claims() -> None:
    full = load_workspace_inputs_and_run_audit(ROOT)
    pub_base = full["layer1_public_evidence_audit"]
    b_serve, b_snaps, r_serve, r_snaps = _load_raw_fixtures()

    test_by_idx = {r["task_index"]: r for r in pub_base["test_42_public_identifiability"]}
    assert test_by_idx[1]["identifiability_verdict"] == "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED"
    assert test_by_idx[1]["unit_analysis"]["remaining_documented_dispositions"] == [
        ["deny_case", "corridor_blocked"],
        ["escalate_case", "corridor_blocked"],
    ]
    assert test_by_idx[19]["identifiability_verdict"] == "AMBIGUOUS_MISSING_PRIOR_LOOKUP"

    t1_input = {
        "task_index": 1,
        "window": 2,
        "public_case_id": "TXN-855212",
        "public_workflow": "banking_card_txn",
        "instruction": "Case TXN-855212",
        "public_lookup_steps": [
            {
                "tool": "get_case_details",
                "args": {"case_id": "TXN-855212"},
                "obs": json.dumps(
                    {
                        "case_id": "TXN-855212",
                        "kind": "card_transaction",
                        "account_id": "ACC-1",
                        "merchant_id": "MER-719",
                        "amount": 744.16,
                        "same_day_approved_total": 230.0,
                    }
                ),
            },
            {
                "tool": "get_merchant_details",
                "args": {"merchant_id": "MER-719"},
                "obs": json.dumps({"merchant_id": "MER-719", "category": "electronics", "region": "overseas"}),
            },
        ],
    }
    t19_input = {
        "task_index": 19,
        "window": 3,
        "public_case_id": "TXN-718951",
        "public_workflow": "banking_card_txn",
        "instruction": "Case TXN-718951",
        "public_lookup_steps": [
            {
                "tool": "get_case_details",
                "args": {"case_id": "TXN-718951"},
                "obs": json.dumps(
                    {
                        "case_id": "TXN-718951",
                        "kind": "card_transaction",
                        "account_id": "ACC-2",
                        "merchant_id": "MER-739",
                        "amount": 557.39,
                        "same_day_approved_total": 0.0,
                    }
                ),
            },
            {
                "tool": "get_merchant_details",
                "args": {"merchant_id": "MER-739"},
                "obs": json.dumps({"merchant_id": "MER-739", "category": "electronics", "region": "domestic"}),
            },
        ],
    }

    # MUTATION A: Remove Ep 3 and Ep 14 -> Task 1 loses override evidence
    b_no_ovs = [copy.deepcopy(r) for r in b_serve if int(r["serving_episode"]) not in {3, 14}]
    pub_no_ovs = compute_public_evidence_audit(
        raw_banking_serve_rows=b_no_ovs,
        banking_window_snapshots=copy.deepcopy(b_snaps),
        raw_retail_serve_rows=r_serve,
        retail_window_snapshots=r_snaps,
        public_test_case_inputs=[t1_input],
    )
    assert pub_no_ovs["test_42_public_identifiability"][0]["identifiability_verdict"] == "NO_PRIOR_OVERRIDE_EVIDENCE_FOLLOW_MANUAL"

    # MUTATION B: Turn Ep 14 into a direct Score=100 `deny_case(corridor_blocked)` confirmation + narrow W2 C4
    b_with_100 = copy.deepcopy(b_serve)
    snaps_narrow = copy.deepcopy(b_snaps)
    for r in b_with_100:
        if int(r["serving_episode"]) == 14:
            r["public_score"] = 100.0
            for st in r["steps"]:
                if st["tool"] == "approve_case":
                    st["tool"] = "deny_case"
                    st["args"] = {"case_id": "TXN-838595", "reason": "corridor_blocked"}
                    st["obs"] = "Case TXN-838595 denied (corridor_blocked)"
    for cl in snaps_narrow[2]["scopes"]["banking_card_txn"]["active_clauses"]:
        if cl["id"] == "C4":
            cl["condition"] = "kind == 'card_transaction' and category == 'electronics' and region == 'overseas'"

    pub_100 = compute_public_evidence_audit(
        raw_banking_serve_rows=b_with_100,
        banking_window_snapshots=snaps_narrow,
        raw_retail_serve_rows=r_serve,
        retail_window_snapshots=r_snaps,
        public_test_case_inputs=[t1_input],
    )
    assert pub_100["test_42_public_identifiability"][0]["identifiability_verdict"] == "DIRECT_SCORE100_OVERRIDE_SUPPORTED"
    w2_c4_narrow_100 = next(
        c for c in pub_100["banking_window_clause_audits"] if c["window"] == 2 and c["clause_id"] == "C4"
    )
    assert w2_c4_narrow_100["computed_support_status"] == "DIRECTLY_CONFIRMED_BY_PRIOR_SCORE100"

    # MUTATION C: Supply missing `get_account_details` (`today_total = 100.0`) on Ep 21
    b_ep21_known = copy.deepcopy(b_serve)
    for r in b_ep21_known:
        if int(r["serving_episode"]) == 21:
            r["steps"].insert(
                0,
                {
                    "tool": "get_account_details",
                    "args": {"account_id": "ACC-854899"},
                    "obs": json.dumps({"account_id": "ACC-854899", "standing": "good", "today_total": 100.0}),
                },
            )
    pub_ep21_known = compute_public_evidence_audit(
        raw_banking_serve_rows=b_ep21_known,
        banking_window_snapshots=copy.deepcopy(b_snaps),
        raw_retail_serve_rows=r_serve,
        retail_window_snapshots=r_snaps,
        public_test_case_inputs=[t19_input],
    )
    assert pub_ep21_known["test_42_public_identifiability"][0]["identifiability_verdict"] == "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED"

    # MUTATION D: Mutate Ep 7 executed action to `escalate_case(over_limit)` (keeping Score=0) -> flips Ep 7 to `falsified_manual_prescription`
    b_ep7_man = copy.deepcopy(b_serve)
    for r in b_ep7_man:
        if int(r["serving_episode"]) == 7:
            for st in r["steps"]:
                if st["tool"] == "approve_case":
                    st["tool"] = "escalate_case"
                    st["args"] = {"case_id": "TXN-858806", "reason": "over_limit"}
    pub_ep7_man = compute_public_evidence_audit(
        raw_banking_serve_rows=b_ep7_man,
        banking_window_snapshots=copy.deepcopy(b_snaps),
        raw_retail_serve_rows=r_serve,
        retail_window_snapshots=r_snaps,
        public_test_case_inputs=[],
    )
    ep7_mut = next(x for x in pub_ep7_man["banking_serving_ledger"] if x["serving_episode"] == 7)
    assert ep7_mut["outcome_class"] == "falsified_manual_prescription"
