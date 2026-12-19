"""Gate 0 ($0.00) offline unit tests for `setup-debates/2026-12-14-banking-clause-control.md`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.run_banking_clause_control import (
    make_clause_control_oracle_factory,
    make_clause_control_stale_manual_factory,
    run_gate0_clause_control_checks,
)
from src.core.ledger import CostLedger
from src.core.llm_client import MeteredLLMClient
from src.harnesses.banking_clause_control import (
    DEFAULT_CLAUSE_CONTROL_RUN_ID,
    assert_fresh_single_shot_run,
    reconstruct_frozen_window_harnesses,
    run_banking_clause_control_experiment,
    select_42_fresh_banking_clause_control_tasks,
)


@pytest.fixture(scope="module")
def frozen_clause_control_fixture() -> tuple[dict[str, Any], dict[int, Any], dict[str, Any], list[Any], list[Any], dict[str, Any]]:
    harnesses_by_window, history_meta = reconstruct_frozen_window_harnesses()
    bundle, tasks, entries, manifest_doc = select_42_fresh_banking_clause_control_tasks(
        harnesses_by_window=harnesses_by_window,
        ignore_run_id=DEFAULT_CLAUSE_CONTROL_RUN_ID,
    )
    return bundle, harnesses_by_window, history_meta, tasks, entries, manifest_doc


def test_frozen_history_reconstruction_and_corruption_abort(
    frozen_clause_control_fixture: tuple[dict[str, Any], dict[int, Any], dict[str, Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, harnesses_by_window, history_meta, _tasks, _entries, _mdoc = frozen_clause_control_fixture
    assert history_meta["historical_mdfr_compiler_calls"] == 17
    assert abs(float(history_meta["historical_mdfr_compiler_usd"]) - 0.094648) < 1e-5

    # Verify W2, W3, W4 clause counts on Arm B and zero clauses on Arm A
    for w, exp_card_clauses in ((2, 3), (3, 3), (4, 5)):
        h_a = harnesses_by_window[w]["arm_a_cache_only"]
        h_b = harnesses_by_window[w]["arm_b_with_clauses"]
        assert all(len(sc.active_clauses) == 0 for sc in h_a.scopes.values())
        assert len(h_b.scopes["banking_card_txn"].active_clauses) == exp_card_clauses
        assert len(h_b.scopes["banking_transfer"].active_clauses) == 1
        assert len(h_b.scopes["banking_limit"].active_clauses) == 0
        # Cached docs are byte-for-byte identical between Arm A and Arm B
        for sc_k in h_b.scopes:
            assert h_a.scopes[sc_k].specific_docs == h_b.scopes[sc_k].specific_docs


def test_sha256_42_fresh_task_selection_and_canonical_order(
    frozen_clause_control_fixture: tuple[dict[str, Any], dict[int, Any], dict[str, Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    _bundle, _harnesses, _hmeta, tasks, entries, mdoc = frozen_clause_control_fixture
    assert mdoc["excluded_task_ids_count"] >= 368
    assert len(tasks) == 42
    assert len(entries) == 42
    excl = set(mdoc["excluded_task_ids"])
    assert all(e.task_id not in excl for e in entries)

    for w in (2, 3, 4):
        w_entries = [e for e in entries if e.window == w]
        assert len(w_entries) == 14
        # Canonical order within window strictly ascending
        positions = [e.canonical_window_pos for e in w_entries]
        assert positions == sorted(positions)


def test_complete_gate0_suite_and_alternating_pair_order(
    tmp_path: Path,
    frozen_clause_control_fixture: tuple[dict[str, Any], dict[int, Any], dict[str, Any], list[Any], list[Any], dict[str, Any]],
) -> None:
    bundle, harnesses_by_window, history_meta, tasks, entries, mdoc = frozen_clause_control_fixture
    checks = run_gate0_clause_control_checks(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        history_meta=history_meta,
        tasks=tasks,
        entries=entries,
        manifest_doc=mdoc,
        scratch_root=tmp_path / "gate0",
    )
    assert checks["scripted_oracle_42_of_42"] is True
    assert checks["mid_pair_budget_exhaustion_partial_preserved"] is True
    assert checks["anti_relaunch_run_dir_blocked"] is True
    assert checks["anti_relaunch_ledger_blocked"] is True
    assert 0 < checks["fixed_stale_manual_correct_of_42"] < 42

    # Also verify alternating [A, B] / [B, A] order on clause-bearing tasks and shared tie on zero-clause tasks
    ledger = CostLedger(results_root=tmp_path / "alt", run_id="alt_check", phase="test", max_usd=1.0)
    client = MeteredLLMClient(model="mock", ledger=ledger)
    res = run_banking_clause_control_experiment(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        tasks=tasks,
        entries=entries,
        excluded_task_ids=set(mdoc["excluded_task_ids"]),
        actor_client=client,
        ledger=ledger,
        historical_compiler_meta=history_meta,
        custom_actor_factory=make_clause_control_stale_manual_factory(),
    )
    paired_orders = [r["call_order"] for r in res["cases"] if not r["shared_identical_policy"]]
    shared_orders = [r["call_order"] for r in res["cases"] if r["shared_identical_policy"]]
    assert len(paired_orders) == 29
    assert len(shared_orders) == 13
    assert paired_orders[0] == ["arm_a_cache_only", "arm_b_with_clauses"]
    assert paired_orders[1] == ["arm_b_with_clauses", "arm_a_cache_only"]
    assert all(o == ["shared_ab_no_clause"] for o in shared_orders)

    # Verify anti-relaunch refuses if we try `alt_check` again
    with pytest.raises(RuntimeError, match="Refusing to relaunch"):
        assert_fresh_single_shot_run(tmp_path / "alt", "alt_check")
