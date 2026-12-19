"""Offline ($0.00) Gate-0 unit tests for the prospective `Retail L3` `24 + 21` transfer pilot
(`src/harnesses/retail_transfer_pilot.py`, `scripts/run_retail_transfer_pilot.py`).
"""

from __future__ import annotations

from pathlib import Path

from scripts.run_retail_transfer_pilot import run_gate0_retail_transfer_checks
from src.core.ledger import CostLedger
from src.core.llm_client import MeteredLLMClient
from src.harnesses.retail_transfer_pilot import (
    ALLOWED_RETURN_EXCHANGE_SCOPES,
    EXPECTED_UNDERLYING_WINDOWS,
    EXPECTED_WINDOW_TICKS,
    ROOT,
    TARGET_PRESENTED_WINDOWS,
    run_exploratory_h_chooser_on_ambiguous_case,
    select_retail_transfer_pilot_manifest,
    verify_retail_l3_window_and_tick_mapping,
)


def test_window_tick_mapping_and_disjoint_manifest_selection() -> None:
    bundle, serve_tasks, serve_entries, test_tasks, test_entries, manifest = select_retail_transfer_pilot_manifest(
        root=ROOT,
        ignore_run_id="slb_retail_transfer_pilot_20261219",
    )
    win_map = verify_retail_l3_window_and_tick_mapping(bundle)
    for wp in TARGET_PRESENTED_WINDOWS:
        assert win_map[f"W{wp}"]["underlying_window"] == EXPECTED_UNDERLYING_WINDOWS[wp]
        assert win_map[f"W{wp}"]["window_start_tick"] == EXPECTED_WINDOW_TICKS[wp]

    assert len(serve_tasks) == 24
    assert len(serve_entries) == 24
    assert len(test_tasks) == 21
    assert len(test_entries) == 21
    assert manifest["excluded_task_ids_count"] >= 126

    excl = set(manifest["excluded_task_ids"])
    s_ids = {e.task_id for e in serve_entries}
    t_ids = {e.task_id for e in test_entries}
    assert s_ids.isdisjoint(t_ids)
    assert s_ids.isdisjoint(excl)
    assert t_ids.isdisjoint(excl)

    for wp in (2, 3, 4):
        w_s = [e for e in serve_entries if e.presented_window == wp]
        w_t = [e for e in test_entries if e.presented_window == wp]
        assert len(w_s) == 8
        assert len(w_t) == 7
        # Canonical order restored within each window
        assert [e.canonical_serving_pos for e in w_s] == sorted(e.canonical_serving_pos for e in w_s)
        assert [e.canonical_window_pos for e in w_t] == sorted(e.canonical_window_pos for e in w_t)
        assert all(e.expected_public_scope in ALLOWED_RETURN_EXCHANGE_SCOPES for e in w_s)
        assert all(e.expected_public_scope in ALLOWED_RETURN_EXCHANGE_SCOPES for e in w_t)


def test_gate0_end_to_end_isolation_freeze_and_lagged_controls(tmp_path: Path) -> None:
    bundle, _st, serve_entries, _tt, test_entries, manifest = select_retail_transfer_pilot_manifest(
        root=ROOT,
        ignore_run_id="slb_retail_transfer_pilot_20261219",
    )
    checks = run_gate0_retail_transfer_checks(
        bundle=bundle,
        serving_entries=serve_entries,
        test_entries=test_entries,
        manifest_doc=manifest,
        scratch_root=tmp_path,
    )
    assert checks["offline_spend_usd"] == 0.0
    assert checks["anti_relaunch_run_dir_blocked"] is True
    assert checks["anti_relaunch_ledger_blocked"] is True
    assert checks["gate0_isolated_from_all_unused_retail_tasks"] is True
    assert checks["score_free_phase1_draft_file_verified"] is True
    assert checks["pre_feedback_freeze_before_test_reward_verified"] is True
    assert checks["first_window_lagged_zero_episode_parity_verified"] is True
    assert checks["mid_run_budget_exhaustion_partial_preserved"] is True
    assert checks["remaining_untouched_w2_w4_return_exchange_reserve_test_tasks"] >= 110
    assert checks["untouched_banking_w2_w4_reserve_test_tasks"] == 47
    assert checks["gate0_fixture_a_strict_current_correct_of_18"] > checks["gate0_fixture_a_no_history_correct_of_18"]


def test_exploratory_h_trigger_and_fallback_bounds(tmp_path: Path) -> None:
    ledger = CostLedger(results_root=tmp_path, run_id="h_unit_test", phase="test", max_usd=1.0)
    client = MeteredLLMClient(model="mock", ledger=ledger)

    # 1. Not triggered when distinct_compiled_edit_count < 2
    base_single = {
        "distinct_compiled_edits_canonical": ['{"finish": {}, "writes": []}'],
        "selected_writes": [],
        "selected_finish": {"decision": "refuse", "reason": "destination_not_allowed"},
        "selected_canonical": '{"finish": {"decision": "refuse", "reason": "destination_not_allowed"}, "writes": []}',
    }
    res_skip = run_exploratory_h_chooser_on_ambiguous_case(
        instruction="Return order #W1",
        eval_obs={"orders_by_id": {}, "user": None, "products_by_id": {}},
        base_arm=base_single,
        supporting_rows=[],
        static_docs={},
        reviewer_client=client,
        ledger=ledger,
    )
    assert res_skip["h_triggered"] is False
    assert res_skip["h_calls"] == 0
    assert ledger.run_calls == 0

    # 2. Triggered when distinct_compiled_edit_count >= 2 (`mock` selects candidate 1)
    base_multi = {
        "distinct_compiled_edits_canonical": [
            '{"finish": {"decision": "refuse", "reason": "destination_not_allowed"}, "writes": []}',
            '{"finish": {"decision": "refuse", "reason": "invalid_status"}, "writes": []}',
            '{"finish": {"decision": "refuse", "reason": "service_not_offered"}, "writes": []}',
        ],
        "selected_writes": [{"tool": "exchange_delivered_order_items", "args": {"order_id": "#W1"}}],
        "selected_finish": {},
        "selected_canonical": '{"finish": {}, "writes": [{"args": {"order_id": "#W1"}, "tool": "exchange_delivered_order_items"}]}',
    }
    res_trig = run_exploratory_h_chooser_on_ambiguous_case(
        instruction="Exchange order #W1",
        eval_obs={"orders_by_id": {}, "user": None, "products_by_id": {}},
        base_arm=base_multi,
        supporting_rows=[],
        static_docs={},
        reviewer_client=client,
        ledger=ledger,
    )
    assert res_trig["h_triggered"] is True
    assert res_trig["h_calls"] == 1
    assert res_trig["chosen_candidate_index"] == 1
    assert res_trig["chosen_action_type"] == "edit"
    assert res_trig["selected_finish"] == {"decision": "refuse", "reason": "destination_not_allowed"}
