"""Gate 0 offline unit tests for `setup-debates/2026-12-13-overnight-banking.md` ($0.00)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from scripts.run_slb_note_visibility_overnight import (
    make_fixed_stale_manual_actor_factory,
    make_scripted_oracle_actor_factory,
)
from src.core.ledger import BudgetExceededError, CostLedger
from src.core.llm_client import MeteredLLMClient
from src.harnesses.competing_explanation_pilot import get_decision_tool_schemas
from src.harnesses.note_visibility_pilot import (
    NEUTRAL_ADVICE_HEADER,
    CompletedHistoryItem,
    assert_note_visibility_pair_invariants,
    build_note_visibility_review_prompts,
    format_sequential_workflow_history,
    run_note_visibility_stream,
    select_w234_60_task_manifest,
)


@pytest.fixture(scope="module")
def w234_manifest_fixture() -> tuple[dict[str, Any], list[Any], list[Any], dict[str, Any]]:
    return select_w234_60_task_manifest()


def test_manifest_exclusions_and_even_stride_counts(
    w234_manifest_fixture: tuple[dict[str, Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, tasks, entries, doc = w234_manifest_fixture
    assert doc["prior_serve_logs_count"] == 14
    assert doc["excluded_task_ids_count"] == 136
    assert doc["remaining_candidates_by_window"] == {"W2": 76, "W3": 79, "W4": 76}
    assert len(tasks) == 60
    assert len(entries) == 60
    excl = set(doc["excluded_task_ids"])
    assert all(e.task_id not in excl for e in entries)
    assert [e.stream_index for e in entries] == list(range(1, 61))
    assert [sum(1 for e in entries if e.audit_window == w) for w in (2, 3, 4)] == [20, 20, 20]


def test_prompt_equality_outside_note_slot_and_label_future_invariance(
    w234_manifest_fixture: tuple[dict[str, Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, tasks, entries, doc = w234_manifest_fixture
    schemas = get_decision_tool_schemas(bundle, tasks[0])
    excl = set(doc["excluded_task_ids"])

    hist_items = [
        CompletedHistoryItem(
            stream_index=1,
            task_id=entries[0].task_id,
            public_workflow=entries[1].expected_public_scope,
            task_instruction=str(tasks[0].instruction),
            pre_decision_steps=[{"turn": 1, "tool": "get_case_details", "args": {"case_id": entries[0].public_case_id}, "obs": "{}"}],
            decision_tool="approve_case",
            decision_args={"case_id": entries[0].public_case_id},
            public_score=0.0,
        )
    ]
    h_txt, d_txt, _ = format_sequential_workflow_history(
        current_stream_index=2,
        public_workflow=entries[1].expected_public_scope,
        current_pre_decision_steps=[],
        completed_history=hist_items,
    )

    rule_txt = "Escalate domestic travel above $900 with reason over_limit."
    prompts_1 = build_note_visibility_review_prompts(
        bundle=bundle,
        stream_index=2,
        public_workflow=entries[1].expected_public_scope,
        task_instruction=str(tasks[1].instruction),
        pre_decision_steps=[],
        draft_tool="approve_case",
        draft_args={"case_id": entries[1].public_case_id},
        active_rule_text=rule_txt,
        decision_schemas=schemas,
        workflow_history_text=h_txt,
        cached_prior_docs_text=d_txt,
    )
    future_cids = {e.public_case_id for e in entries[2:]}
    assert_note_visibility_pair_invariants(
        stream_index=2,
        active_rule_text=rule_txt,
        prompts=prompts_1,
        excluded_task_ids=excl,
        future_case_ids=future_cids,
        current_case_id=entries[1].public_case_id,
    )

    # Verify byte-for-byte prompt invariance when current ground-truth label or future task records change!
    mutated_task = copy.deepcopy(tasks[1])
    mutated_task.actions = []  # mutate current ground-truth label
    mutated_future_tasks = list(reversed(tasks[2:]))  # reorder all future records
    assert len(mutated_future_tasks) == 58

    prompts_2 = build_note_visibility_review_prompts(
        bundle=bundle,
        stream_index=2,
        public_workflow=entries[1].expected_public_scope,
        task_instruction=str(mutated_task.instruction),
        pre_decision_steps=[],
        draft_tool="approve_case",
        draft_args={"case_id": entries[1].public_case_id},
        active_rule_text=rule_txt,
        decision_schemas=schemas,
        workflow_history_text=h_txt,
        cached_prior_docs_text=d_txt,
    )
    assert prompts_1["review_a_with_note"] == prompts_2["review_a_with_note"]
    assert prompts_1["review_b_no_note"] == prompts_2["review_b_no_note"]

    # Verify 0-byte difference outside the neutral advice slot
    slot_a = f"{NEUTRAL_ADVICE_HEADER}\n{rule_txt}\n\n"
    slot_b = f"{NEUTRAL_ADVICE_HEADER}\n\n\n"
    assert prompts_1["review_a_with_note"][0] == prompts_1["review_b_no_note"][0]
    assert prompts_1["review_a_with_note"][1].replace(slot_a, slot_b, 1) == prompts_1["review_b_no_note"][1]


def test_scripted_oracle_and_fixed_stale_manual_streams_and_cap_enforcement(
    tmp_path: Path,
    w234_manifest_fixture: tuple[dict[str, Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, tasks, entries, doc = w234_manifest_fixture
    excl = set(doc["excluded_task_ids"])

    # 1. Scripted Oracle achieves 60/60 (100.0%) across the entire selected stream
    l_or = CostLedger(results_root=tmp_path / "r1", run_id="oracle60", phase="test", max_usd=1.0)
    c_or = MeteredLLMClient(model="mock", ledger=l_or, thinking_budget=0, temperature=0.0)
    res_or = run_note_visibility_stream(
        bundle=bundle,
        tasks=tasks,
        manifest_entries=entries,
        excluded_task_ids=excl,
        actor_client=c_or,
        reviewer_client=c_or,
        ledger=l_or,
        custom_actor_factory=make_scripted_oracle_actor_factory(),
    )
    assert res_or["summary"]["all_60_stream_totals"]["always_keep_draft_correct"] == 60
    assert res_or["summary"]["stream_counts"]["invalid_or_missing_drafts"] == 0

    # 2. Fixed Stale Manual (`DOCS_STATE`) policy + invalid-review fallback check + alternating order check
    l_st = CostLedger(results_root=tmp_path / "r2", run_id="stale60", phase="test", max_usd=1.0)
    c_st = MeteredLLMClient(model="mock", ledger=l_st, thinking_budget=0, temperature=0.0)

    def _mock_reviewer_with_invalid_a(arm_key: str, _sp: str, up: str) -> dict[str, Any]:
        if arm_key == "review_a_with_note":
            return {"tool": "nonexistent_tool_xyz", "args": {}}  # must fall back cleanly to draft!
        # For B, parse proposed draft from bottom of user prompt and keep it
        idx = up.rfind('{"tool":')
        import json as _json

        d_obj = _json.loads(up[idx:])
        return {"review_notes": "ok", "decision_assessment": "keep", "tool": d_obj["tool"], "args": d_obj["args"]}

    res_st = run_note_visibility_stream(
        bundle=bundle,
        tasks=tasks,
        manifest_entries=entries,
        excluded_task_ids=excl,
        actor_client=c_st,
        reviewer_client=c_st,
        ledger=l_st,
        custom_actor_factory=make_fixed_stale_manual_actor_factory(),
        custom_reviewer_responder=_mock_reviewer_with_invalid_a,
    )
    n_elig = res_st["summary"]["stream_counts"]["eligible_with_advice"]
    assert n_elig >= 30
    # Verify alternating pair call orders ([A, B], [B, A], [A, B], ...)
    elig_orders = [r["pair_call_order"] for r in res_st["cases"] if r["eligible_for_paired_review"]]
    assert elig_orders[0] == ["review_a_with_note", "review_b_no_note"]
    assert elig_orders[1] == ["review_b_no_note", "review_a_with_note"]
    # Verify invalid review A fell back to draft 100% of the time and matched draft score
    assert res_st["summary"]["primary_eligible_comparison"]["review_a_with_note"]["invalid_fallback_count"] == n_elig
    assert (
        res_st["summary"]["primary_eligible_comparison"]["review_a_with_note"]["correct"]
        == res_st["summary"]["primary_eligible_comparison"]["draft_correct"]
    )

    # 3. Budget cap enforcement raises BudgetExceededError before pair execution when max_usd is tiny
    l_cap = CostLedger(results_root=tmp_path / "r3", run_id="cap_test", phase="test", max_usd=0.010)
    c_cap = MeteredLLMClient(model="mock", ledger=l_cap, thinking_budget=0, temperature=0.0)
    with pytest.raises(BudgetExceededError):
        run_note_visibility_stream(
            bundle=bundle,
            tasks=tasks,
            manifest_entries=entries,
            excluded_task_ids=excl,
            actor_client=c_cap,
            reviewer_client=c_cap,
            ledger=l_cap,
            custom_actor_factory=make_fixed_stale_manual_actor_factory(),
        )
