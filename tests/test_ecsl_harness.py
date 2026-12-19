"""Tier-0 ($0.00) unit tests for `ECSLHarness`, `ECSLVerifyHarness`, and `run_slb_closed_loop_eval.py`."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pytest

from scripts.run_slb_closed_loop_eval import (
    collect_prior_banking_l3_served_ids,
    evaluate_closed_loop_method,
    select_closed_loop_manifest,
)
from src.core.ledger import BudgetExceededError, CostLedger
from src.core.llm_client import MeteredLLMClient
from src.envs.base import PublicTaskSpec
from src.harnesses.base import PublicEpisodeRecord
from src.harnesses.ecsl_harness import (
    ECSLHarness,
    ECSLVerifyHarness,
    MDFRHarness,
    MDFRVerifyHarness,
    assert_ecsl_templates_domain_agnostic,
    build_case_entry_from_record,
    compact_observation_for_ledger,
    extract_action_signature,
    is_clean_slb_policy_episode,
)


def test_ecsl_templates_are_strictly_domain_agnostic() -> None:
    assert_ecsl_templates_domain_agnostic()


def test_mdfr_atomic_clause_compilation_and_stationary_zero_tax(tmp_path: Path) -> None:
    ledger = CostLedger(results_root=tmp_path / "mdfr", run_id="mdfr_unit", phase="test", max_usd=1.0)
    client = MeteredLLMClient(model="mock", ledger=ledger)
    h = MDFRVerifyHarness()

    # Pass tool_schemas via PublicTaskSpec
    schemas = [{"name": "approve_case", "description": "Final.", "args": {"case_id": "str"}}]
    ctx0 = h.build_phase_context(
        PublicTaskSpec("slb_banking", 1, 1, "", "Review case LIM-100010.", schemas),
        has_entity_lookup=True,
        has_committed=False,
    )
    assert ctx0 == ""
    assert h.observed_tool_schemas == schemas

    # Stationary Score=100 episode -> 0 reflection calls!
    m1 = h.on_episode_complete(
        PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=1,
            timestamp=1,
            task_prompt="Review case LIM-100010.",
            steps=[
                {"tool": "read_docs", "args": {"doc": "policy", "section": "limits"}, "obs": "Cap is $4200."},
                {"tool": "approve_case", "args": {"case_id": "LIM-100010"}, "obs": "ok"},
                {"tool": "finish", "args": {}, "obs": {"accepted": True}},
            ],
            public_score=100.0,
        ),
        client,
    )
    assert m1["reflection_calls"] == 0

    # Clean Score=0 surprise -> 1 atomic clause compilation call!
    m2 = h.on_episode_complete(
        PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=2,
            timestamp=2,
            task_prompt="Review case LIM-100011.",
            steps=[
                {"tool": "approve_case", "args": {"case_id": "LIM-100011"}, "obs": "ok"},
                {"tool": "finish", "args": {}, "obs": {"accepted": True}},
            ],
            public_score=0.0,
        ),
        client,
    )
    assert m2["reflection_calls"] == 1
    assert m2["active_clauses_count"] == 1

    ctx_active = h.build_phase_context(
        PublicTaskSpec("slb_banking", 3, 3, "", "Review case LIM-100012.", schemas),
        has_entity_lookup=True,
        has_committed=False,
    )
    assert "[C1 | TIGHTENING]" in ctx_active
    assert "Cap is $4200." in ctx_active
    assert h.build_phase_context(
        PublicTaskSpec("slb_banking", 3, 3, "", "Review case LIM-100012.", schemas),
        has_entity_lookup=True,
        has_committed=True,
    ) == ""


def test_clean_policy_episode_filter_across_banking_and_retail_forms() -> None:
    # 1. Valid Banking decision + finish({})
    ok_bank, _ = is_clean_slb_policy_episode(
        [
            {"tool": "get_case_details", "args": {"case_id": "TXN-100"}, "obs": '{"kind":"card_transaction"}'},
            {"tool": "approve_case", "args": {"case_id": "TXN-100"}, "obs": "approved"},
            {"tool": "finish", "args": {}, "obs": {"accepted": True}},
        ]
    )
    assert ok_bank

    # 2. Valid Retail refusal via finish({"decision": "refuse", "reason": "final_sale"})
    ok_ref, _ = is_clean_slb_policy_episode(
        [
            {"tool": "get_order_details", "args": {"order_id": "#W1"}, "obs": '{"status":"delivered"}'},
            {"tool": "finish", "args": {"decision": "refuse", "reason": "final_sale"}, "obs": {"accepted": True}},
        ]
    )
    assert ok_ref

    # 3. Valid Retail numeric answer via finish({"answer": "48.00"})
    ok_ans, _ = is_clean_slb_policy_episode(
        [
            {"tool": "get_order_details", "args": {"order_id": "#W1"}, "obs": '{"status":"delivered"}'},
            {"tool": "finish", "args": {"answer": "48.00"}, "obs": {"accepted": True}},
        ]
    )
    assert ok_ans

    # 4. Invalid bare finish({}) with zero commit actions (turn exhaustion / premature no-op)
    bad_noop, r_noop = is_clean_slb_policy_episode(
        [
            {"tool": "get_order_details", "args": {"order_id": "#W1"}, "obs": '{"status":"delivered"}'},
            {"tool": "finish", "args": {}, "obs": {"accepted": True}},
        ]
    )
    assert not bad_noop and r_noop == "empty_noop_finish"

    # 5. Invalid contradictory write tool + refusal finish
    bad_contra, r_contra = is_clean_slb_policy_episode(
        [
            {"tool": "cancel_pending_order", "args": {"order_id": "#W2", "reason": "no longer needed"}, "obs": "ok"},
            {"tool": "finish", "args": {"decision": "refuse", "reason": "invalid_status"}, "obs": {"accepted": True}},
        ]
    )
    assert not bad_contra and r_contra == "contradictory_commit_and_refusal"

    # 6. Invalid tool error or missing terminal finish
    bad_err, _ = is_clean_slb_policy_episode(
        [
            {"tool": "approve_case", "args": {"case_id": "TXN-1"}, "obs": "Error: case not found"},
            {"tool": "finish", "args": {}, "obs": {"accepted": True}},
        ]
    )
    assert not bad_err


def test_structured_catalog_compaction_and_untruncated_committed_action() -> None:
    # Simulate a large 15-variant Retail `get_product_details` JSON observation
    variants = {
        f"10000000{i:02d}": {"item_id": f"10000000{i:02d}", "price": 50 + i, "available": True, "options": {"size": str(i)}}
        for i in range(15)
    }
    product_obs = json.dumps(
        {
            "product_id": "PROD-99",
            "name": "Wireless Earbuds",
            "category": "electronics",
            "variants": variants,
        }
    )
    ref_ids = {"1000000003", "1000000012", "#W9991111"}
    compacted = compact_observation_for_ledger(product_obs, ref_ids, max_chars=600)
    parsed = json.loads(compacted)
    assert parsed["category"] == "electronics"
    assert set(parsed["variants"].keys()) == {"1000000003", "1000000012"}

    rec = PublicEpisodeRecord(
        env_name="slb_retail",
        episode_idx=1,
        timestamp=1,
        task_prompt='Customer writes: "Swap item 1000000003 to item 1000000012 on order #W9991111."',
        steps=[
            {"tool": "get_product_details", "args": {"product_id": "PROD-99"}, "obs": product_obs},
            {
                "tool": "exchange_delivered_order_items",
                "args": {
                    "order_id": "#W9991111",
                    "item_ids": ["1000000003"],
                    "new_item_ids": ["1000000012"],
                    "payment_method_id": "credit_card_123",
                },
                "obs": "exchanged",
            },
            {"tool": "finish", "args": {}, "obs": {"accepted": True}},
        ],
        public_score=100.0,
    )
    entry = build_case_entry_from_record(rec, "retail_exchange")
    assert "exchange_delivered_order_items" in entry.committed_action_summary
    assert "1000000012" in entry.committed_action_summary
    assert entry.action_signature == "tool:exchange_delivered_order_items|reason:"


def test_objective_action_contradiction_gate_and_protocol_error_exclusion(tmp_path: Path) -> None:
    ledger = CostLedger(results_root=tmp_path / "r", run_id="ecsl_unit", phase="test", max_usd=1.0)
    client = MeteredLLMClient(model="mock", ledger=ledger)
    h = ECSLVerifyHarness(contradiction_window=6)

    # Cold start -> does NOT fire
    fire0, _ = h.should_trigger_verification("banking_limit", "tool:approve_case|reason:")
    assert not fire0

    # Protocol error (missing finish) -> excluded from policy ledger, cached doc still retained
    m_err = h.on_episode_complete(
        PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=1,
            timestamp=1,
            task_prompt="Review limit case LIM-100001.",
            steps=[{"tool": "read_docs", "args": {"doc": "policy", "section": "limits"}, "obs": "Cap is $4200."}],
            public_score=0.0,
        ),
        client,
    )
    assert not m_err["stored_in_ledger"]
    assert len(h.scopes["banking_limit"].specific_docs) == 1
    assert not h.should_trigger_verification("banking_limit", "tool:approve_case|reason:")[0]

    # Clean Score=100 episode -> stationary workflow still does NOT fire!
    h.on_episode_complete(
        PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=2,
            timestamp=2,
            task_prompt="Review limit case LIM-100002.",
            steps=[
                {"tool": "approve_case", "args": {"case_id": "LIM-100002"}, "obs": "ok"},
                {"tool": "finish", "args": {}, "obs": {"accepted": True}},
            ],
            public_score=100.0,
        ),
        client,
    )
    assert not h.should_trigger_verification("banking_limit", "tool:approve_case|reason:")[0]

    # Clean Score=0 episode on `approve_case` -> immediately fires on NEXT case (most recent failed)!
    h.on_episode_complete(
        PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=3,
            timestamp=3,
            task_prompt="Review limit case LIM-100003.",
            steps=[
                {"tool": "approve_case", "args": {"case_id": "LIM-100003"}, "obs": "ok"},
                {"tool": "finish", "args": {}, "obs": {"accepted": True}},
            ],
            public_score=0.0,
        ),
        client,
    )
    assert h.should_trigger_verification("banking_limit", "tool:deny_case|reason:cap_exceeded")[0]

    # Subsequent Score=100 episode on `deny_case(cap_exceeded)` -> `deny_case` does NOT fire,
    # while `approve_case` STILL fires because `approve_case` failed within the last 6 cases!
    h.on_episode_complete(
        PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=4,
            timestamp=4,
            task_prompt="Review limit case LIM-100004.",
            steps=[
                {"tool": "deny_case", "args": {"case_id": "LIM-100004", "reason": "cap_exceeded"}, "obs": "ok"},
                {"tool": "finish", "args": {}, "obs": {"accepted": True}},
            ],
            public_score=100.0,
        ),
        client,
    )
    assert not h.should_trigger_verification("banking_limit", "tool:deny_case|reason:cap_exceeded")[0]
    assert h.should_trigger_verification("banking_limit", "tool:approve_case|reason:")[0]

    # Verify read-time context contains ONLY `banking_limit` and orders timestamps ascending
    ctx = h.build_context(PublicTaskSpec("slb_banking", 5, 5, "", "Review limit case LIM-100005.", []))
    assert "`banking_limit`" in ctx
    assert "Cap is $4200." in ctx
    assert ctx.index("[Timestamp 2]") < ctx.index("[Timestamp 3]") < ctx.index("[Timestamp 4]")


def test_closed_loop_runner_oracle_and_frozen_testset_and_fallback(tmp_path: Path) -> None:
    excl = collect_prior_banking_l3_served_ids()
    assert len(excl) >= 196  # 136 from results/raw + 60 from overnight run

    bundle, serve_by_win, test_by_win, mdoc = select_closed_loop_manifest(
        scenario="banking_l3",
        windows=[2, 3],
        serve_per_window=4,
        test_per_window=4,
        excluded_serving_ids=excl,
    )
    assert mdoc["total_serving_tasks"] == 8
    assert mdoc["total_test_tasks"] == 8

    # 1. Scripted Oracle achieves 100.0% across all held-out test_set tasks ($0.00)
    def _banking_oracle_for(task: Any) -> Any:
        m = re.search(r"\b((?:TXN|LIM|TRF)-\d+)\b", str(task.instruction))
        cid = m.group(1) if m else "TXN-000000"
        gt_act = task.actions[0]

        def _resp(_sp: str, _up: str, turn: int, _env: object) -> dict[str, Any]:
            if turn == 0:
                return {"tool": "get_case_details", "args": {"case_id": cid}, "rationale": "Lookup."}
            if turn == 1:
                return {"tool": gt_act.name, "args": dict(gt_act.kwargs), "rationale": "Oracle commit."}
            return {"tool": "finish", "args": {}, "rationale": "Close."}

        return _resp

    l_or = CostLedger(results_root=tmp_path / "or", run_id="cl_oracle", phase="test", max_usd=1.0)
    c_or = MeteredLLMClient(model="mock", ledger=l_or)
    res_or = evaluate_closed_loop_method(
        bundle=bundle,
        scenario="banking_l3",
        method_name="ecsl_verify",
        windows=[2, 3],
        serve_by_win=serve_by_win,
        test_by_win=test_by_win,
        actor_client=c_or,
        verifier_client=c_or,
        ledger=l_or,
        max_turns=8,
        custom_actor_factory=_banking_oracle_for,
    )
    assert res_or["heldout_test_totals"]["overall_pct"] == 100.0
    assert res_or["serving_stream_totals"]["overall_pct"] == 100.0
    # Because oracle succeeds 100% of the time, the Objective Contradiction Gate fires 0 times!
    assert res_or["verify_triggers_serve"] == 0
    assert res_or["verify_triggers_test"] == 0

    # 2. Retail L3 closed-loop smoke test + invalid verifier fallback + frozen test_set check
    r_bundle, r_serve, r_test, _ = select_closed_loop_manifest(
        scenario="retail_l3",
        windows=[1, 2],
        serve_per_window=3,
        test_per_window=3,
    )
    l_ret = CostLedger(results_root=tmp_path / "ret", run_id="cl_retail", phase="test", max_usd=1.0)
    c_ret = MeteredLLMClient(model="mock", ledger=l_ret)

    def _retail_mock_actor(_sp: str, _up: str, turn: int, _env: object) -> dict[str, object]:
        if turn == 0:
            return {"tool": "read_docs", "args": {"doc": "policy"}, "rationale": "Read policy."}
        return {"tool": "finish", "args": {"decision": "refuse", "reason": "final_sale"}, "rationale": "Refuse."}

    res_ret = evaluate_closed_loop_method(
        bundle=r_bundle,
        scenario="retail_l3",
        method_name="ecsl_verify",
        windows=[1, 2],
        serve_by_win=r_serve,
        test_by_win=r_test,
        actor_client=c_ret,
        verifier_client=c_ret,
        ledger=l_ret,
        max_turns=6,
        custom_actor_factory=lambda _t: _retail_mock_actor,
        custom_verifier_responder=lambda _vs, _vu: {"tool": "nonexistent_retail_tool", "args": {}},
    )
    assert len(res_ret["serve_logs"]) == 6
    assert len(res_ret["test_logs"]) == 6
    # Every triggered verification with an invalid tool fell back cleanly without breaking finish!
    triggered_rows = [r for r in (res_ret["serve_logs"] + res_ret["test_logs"]) if r["verify_triggered"]]
    assert len(triggered_rows) >= 1
    assert all(r["verify_fallback"] and not r["verify_changed_action"] for r in triggered_rows)
    assert extract_action_signature([], {"decision": "refuse", "reason": "final_sale"}) == "finish:refuse|reason:final_sale"

    # 3. Budget cap enforcement raises BudgetExceededError
    l_tiny = CostLedger(results_root=tmp_path / "tiny", run_id="cl_tiny", phase="test", max_usd=0.005)
    c_tiny = MeteredLLMClient(model="mock", ledger=l_tiny)
    with pytest.raises(BudgetExceededError):
        evaluate_closed_loop_method(
            bundle=r_bundle,
            scenario="retail_l3",
            method_name="ecsl_verify",
            windows=[1],
            serve_by_win={1: r_serve[1]},
            test_by_win={1: r_test[1]},
            actor_client=c_tiny,
            verifier_client=c_tiny,
            ledger=l_tiny,
            max_turns=4,
            custom_actor_factory=lambda _t: _retail_mock_actor,
        )
