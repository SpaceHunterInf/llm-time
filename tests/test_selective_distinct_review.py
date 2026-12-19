"""Gate 0 ($0.00) offline unit tests for `setup-debates/2026-12-15-selective-distinct-review.md`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.run_banking_selective_review import (
    make_selective_review_oracle_reviewer,
    make_selective_review_stale_drafter_factory,
    run_gate0_selective_review_checks,
)
from src.core.ledger import CostLedger
from src.core.llm_client import MeteredLLMClient
from src.harnesses.banking_clause_control import (
    assert_fresh_single_shot_run,
    reconstruct_frozen_window_harnesses,
)
from src.harnesses.selective_distinct_review import (
    DEFAULT_SELECTIVE_REVIEW_RUN_ID,
    build_causal_precedent_history,
    canonicalize_commit_action,
    complete_missing_public_entity_lookups,
    evaluate_public_precedent_trigger_T_prec,
    load_frozen_serving_rows,
    run_banking_selective_review_experiment,
    select_42_fresh_selective_review_tasks,
)


@pytest.fixture(scope="module")
def selective_review_fixture() -> tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]]:
    harnesses_by_window, _history_meta = reconstruct_frozen_window_harnesses()
    serve_rows = load_frozen_serving_rows()
    bundle, tasks, entries, manifest_doc = select_42_fresh_selective_review_tasks(
        harnesses_by_window=harnesses_by_window,
        ignore_run_id=DEFAULT_SELECTIVE_REVIEW_RUN_ID,
    )
    return bundle, harnesses_by_window, serve_rows, tasks, entries, manifest_doc


def test_fresh_42_task_selection_excludes_all_410_prior_and_dev_ids(
    selective_review_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, _harnesses, _serve_rows, tasks, entries, mdoc = selective_review_fixture
    assert mdoc["excluded_task_ids_count"] >= 410
    assert len(tasks) == 42
    assert len(entries) == 42
    excl = set(mdoc["excluded_task_ids"])
    assert all(e.task_id not in excl for e in entries)

    dev_cases_path = Path(__file__).resolve().parents[1] / "results/runs/cl_bank_clause_control_20261214/cases.jsonl"
    dev_ids = {
        json.loads(ln)["task_id"]
        for ln in dev_cases_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    assert len(dev_ids) == 42
    assert dev_ids.issubset(excl)
    assert not ({e.task_id for e in entries} & dev_ids)

    for w in (2, 3, 4):
        w_entries = [e for e in entries if e.window == w]
        assert len(w_entries) == 14
        positions = [e.canonical_window_pos for e in w_entries]
        assert positions == sorted(positions)


def test_trigger_T_prec_rejects_commit_steps_and_enforces_causal_cutoff(
    selective_review_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, _harnesses, serve_rows, _tasks, _entries, _mdoc = selective_review_fixture
    hist_w2 = build_causal_precedent_history(serve_rows, max_episode=18)

    # Passing a commit step into T_prec must raise immediately (strict pre-decision input boundary)
    with pytest.raises(ValueError, match="Non-pre-commit step"):
        evaluate_public_precedent_trigger_T_prec(
            instruction="Please review case TXN-123456 ($600.00).",
            pre_commit_ro_steps=[{"tool": "approve_case", "args": {"case_id": "TXN-123456"}, "obs": "ok"}],
            causal_history=hist_w2,
            current_window=2,
        )

    # Domestic electronics $557.39: NOT triggered in W2 (before Ep 21), TRIGGERED in W3 (after Ep 21)!
    ro_steps = [
        {
            "tool": "get_case_details",
            "args": {"case_id": "TXN-999999"},
            "obs": json.dumps(
                {
                    "case_id": "TXN-999999",
                    "kind": "card_transaction",
                    "account_id": "ACC-1",
                    "merchant_id": "MER-1",
                    "amount": 557.39,
                    "same_day_approved_total": 0.0,
                }
            ),
        },
        {
            "tool": "get_merchant_details",
            "args": {"merchant_id": "MER-1"},
            "obs": json.dumps({"merchant_id": "MER-1", "category": "electronics", "region": "domestic"}),
        },
    ]
    out_w2 = evaluate_public_precedent_trigger_T_prec(
        instruction="Case TXN-999999 ($557.39)",
        pre_commit_ro_steps=ro_steps,
        causal_history=hist_w2,
        current_window=2,
    )
    assert out_w2["triggered"] is False

    hist_w3 = build_causal_precedent_history(serve_rows, max_episode=36)
    out_w3 = evaluate_public_precedent_trigger_T_prec(
        instruction="Case TXN-999999 ($557.39)",
        pre_commit_ro_steps=ro_steps,
        causal_history=hist_w3,
        current_window=3,
    )
    assert out_w3["triggered"] is True
    assert 21 in out_w3["supporting_episodes"]


def test_canonicalization_and_extra_lookup_accounting(
    selective_review_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, _harnesses, _serve_rows, tasks, entries, _mdoc = selective_review_fixture

    # Out-of-order batch lines with redundant None reasons normalize identically
    b1 = {
        "tool": "decide_batch",
        "args": {
            "case_id": "TRF-100",
            "decisions": [
                {"line": 2, "action": "approve", "reason": None},
                {"line": 1, "action": "escalate", "reason": "new_payee_review"},
            ],
        },
    }
    b2 = {
        "tool": "decide_batch",
        "args": {
            "case_id": "TRF-100",
            "decisions": [
                {"line": 1, "action": "escalate", "reason": "new_payee_review"},
                {"line": 2, "action": "approve"},
            ],
        },
    }
    assert canonicalize_commit_action(b1) == canonicalize_commit_action(b2)

    # Extra-lookup completion counts missing entity lookups when drafter skipped them, and 0 when already present
    t0, e0 = tasks[0], entries[0]
    all_ro, extra_when_empty = complete_missing_public_entity_lookups(
        bundle=bundle,
        task=t0,
        public_case_id=e0.public_case_id,
        draft_steps=[],
    )
    assert len(extra_when_empty) >= 2
    _all_ro_2, extra_when_complete = complete_missing_public_entity_lookups(
        bundle=bundle,
        task=t0,
        public_case_id=e0.public_case_id,
        draft_steps=all_ro,
    )
    assert len(extra_when_complete) == 0


def test_complete_gate0_suite_and_decomposition_invariants(
    tmp_path: Path,
    selective_review_fixture: tuple[dict[str, Any], dict[int, Any], list[dict[str, Any]], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, harnesses_by_window, serve_rows, tasks, entries, mdoc = selective_review_fixture
    checks = run_gate0_selective_review_checks(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks,
        entries=entries,
        manifest_doc=mdoc,
        scratch_root=tmp_path / "gate0",
    )
    assert checks["pre_feedback_freeze_before_reward_verified"] is True
    assert checks["causal_cutoff_invariance_verified"] is True
    assert checks["non_distinct_forced_abstention_verified"] is True
    assert checks["mid_run_budget_exhaustion_partial_preserved"] is True
    assert checks["zero_overlap_with_clause_control_42_dev_cases"] is True
    assert checks["gate0_oracle_reviewed_arm_p_correct_of_42"] > checks["gate0_stale_manual_draft_correct_of_42"]

    # Also test shared-failure vs selector-mistake accounting on a synthetic always-wrong reviewer
    bad_ledger = CostLedger(results_root=tmp_path / "bad_rev", run_id="bad_rev_check", phase="test", max_usd=1.0)
    bad_client = MeteredLLMClient(model="mock", ledger=bad_ledger)

    def _always_wrong_accept_reviewer(
        _sp: str,
        _up: str,
        entry: SelectiveReviewTaskEntry,
        draft_res: dict[str, Any],
    ) -> dict[str, Any]:
        cid = entry.public_case_id
        d_tool = (draft_res.get("draft_action") or {}).get("tool")
        # Pick an unlikely reason code that is valid tool call on single cases
        if entry.expected_public_scope == "banking_card_txn" and d_tool != "deny_case":
            alt = {"tool": "deny_case", "args": {"case_id": cid, "reason": "corridor_blocked"}}
        else:
            alt = {"tool": "approve_case", "args": {"case_id": cid}}
        return {
            "distinct_alternative": alt,
            "supporting_precedent_episodes": [],
            "distinguishing_evidence": "Synthetic wrong acceptance test.",
            "decision": "accept_alternative",
            "rationale": "Test accounting.",
        }

    tasks_by_idx = {e.task_index: t for t, e in zip(tasks, entries)}
    _ = make_selective_review_oracle_reviewer(tasks_by_idx)
    res_bad = run_banking_selective_review_experiment(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks[:10],
        entries=entries[:10],
        excluded_task_ids=set(mdoc["excluded_task_ids"]),
        drafter_client=bad_client,
        reviewer_client=bad_client,
        ledger=bad_ledger,
        custom_drafter_factory=make_selective_review_stale_drafter_factory(),
        custom_reviewer_responder=_always_wrong_accept_reviewer,
    )
    dp = res_bad["summary"]["arm_p_review_decomposition"]
    assert (
        dp["rescues_accepted_count"]
        + dp["missed_rescues_abstained_count"]
        + dp["mistakes_accepted_count"]
        + dp["saved_by_abstention_count"]
        + dp["shared_failure_draft0_alt0_count"]
        + dp["both_correct_draft100_alt100_count"]
        == dp["reviewed_k"]
    )
    assert res_bad["summary"]["zero_feedback_leakage_proof"]["reward_calls_before_freeze"] == 0

    with pytest.raises(RuntimeError, match="Refusing to relaunch"):
        assert_fresh_single_shot_run(tmp_path / "bad_rev", "bad_rev_check")
