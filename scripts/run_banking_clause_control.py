#!/usr/bin/env python3
"""Single-Process Runner for `setup-debates/2026-12-14-banking-clause-control.md` (`cl_bank_clause_control_20261214`).

Strict dispatch boundary:
  - One process, one run ID (`cl_bank_clause_control_20261214`), one shared `CostLedger` (`--max-usd 1.95` total).
  - Refuses to relaunch if run directory, raw directory, or any ledger row already exists for `run_id`.
  - Executes complete Gate 0 ($0.00) verification in an isolated temp workspace before creating `run_dir` or
    making any paid API calls.
  - Emits `manifest.json`, `checks.json`, `cases.jsonl`, `ledger_reconciliation.json`, `report.json`, and `summary.md`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.run_slb_note_visibility_overnight import (  # noqa: E402
    inspect_run_ledger_rows,
    make_fixed_stale_manual_actor_factory,
)
from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import (  # noqa: E402
    DEFAULT_CLAUSE_CONTROL_RUN_ID,
    ClauseControlTaskEntry,
    assert_fresh_single_shot_run,
    make_banking_env,
    reconstruct_frozen_window_harnesses,
    run_banking_clause_control_experiment,
    select_42_fresh_banking_clause_control_tasks,
    verify_prompt_pair_invariants,
)
from src.harnesses.ecsl_harness import MDFRHarness  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes pilot runners.

ALLOWED_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})


def make_clause_control_oracle_factory() -> Callable[[Any, ClauseControlTaskEntry, str], Callable[[str, str, int, Env], dict[str, Any]]]:
    """Scripted ground-truth oracle (`42/42 = 100.0%`) for offline Gate 0 verification ($0.00)."""

    def _factory(task: Any, entry: ClauseControlTaskEntry, _arm: str) -> Callable[[str, str, int, Env], dict[str, Any]]:
        gt_act = task.actions[0]

        def _responder(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
            if turn == 0:
                return {"tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "rationale": "Lookup."}
            if turn == 1:
                return {"tool": gt_act.name, "args": dict(gt_act.kwargs), "rationale": "Oracle decision."}
            return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Oracle finish."}

        return _responder

    return _factory


def make_clause_control_stale_manual_factory() -> Callable[[Any, ClauseControlTaskEntry, str], Callable[[str, str, int, Env], dict[str, Any]]]:
    """Scripted fixed frozen manual (`DOCS_STATE`) policy for offline Gate 0 verification ($0.00)."""
    base_factory = make_fixed_stale_manual_actor_factory()
    decision_names = {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}

    def _factory(task: Any, entry: ClauseControlTaskEntry, _arm: str) -> Callable[[str, str, int, Env], dict[str, Any]]:
        inner = base_factory(task, entry)
        committed = {"done": False}

        def _responder(sp: str, up: str, turn: int, env: Env) -> dict[str, Any]:
            if committed["done"]:
                return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Manual finish."}
            out = dict(inner(sp, up, turn, env))
            out.pop("p_correct", None)
            if str(out.get("tool", "")) in decision_names:
                committed["done"] = True
            return out

        return _responder

    return _factory


def run_gate0_clause_control_checks(
    *,
    bundle: dict[str, Any],
    harnesses_by_window: dict[int, dict[str, MDFRHarness]],
    history_meta: dict[str, Any],
    tasks: list[Any],
    entries: list[ClauseControlTaskEntry],
    manifest_doc: dict[str, Any],
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute complete offline ($0.00) Gate 0 checks before creating `run_dir` or making paid calls."""
    from scripts.run_slb_mini import _convert_slb_tools

    excl_set = set(manifest_doc["excluded_task_ids"])
    all_cids = {e.public_case_id for e in entries}

    # 1. Anti-relaunch check simulation on scratch workspace
    anti_root = scratch_root / "anti_relaunch"
    (anti_root / "runs" / "dup_run").mkdir(parents=True, exist_ok=True)
    relaunch_blocked_dir = False
    try:
        assert_fresh_single_shot_run(anti_root, "dup_run")
    except RuntimeError:
        relaunch_blocked_dir = True
    if not relaunch_blocked_dir:
        raise RuntimeError("Gate 0 failed: anti-relaunch check did not block existing run_dir")

    anti_root_2 = scratch_root / "anti_relaunch_ledger"
    l_dup = CostLedger(results_root=anti_root_2, run_id="dup_ledger_run", phase="test", max_usd=1.0)
    c_dup = MeteredLLMClient(model="mock", ledger=l_dup)
    c_dup.generate_json(system_prompt="s", user_prompt="u", environment="test", method="m")
    # Remove run_dir so ONLY ledger entry triggers refusal
    import shutil

    shutil.rmtree(anti_root_2 / "runs" / "dup_ledger_run")
    relaunch_blocked_ledger = False
    try:
        assert_fresh_single_shot_run(anti_root_2, "dup_ledger_run")
    except RuntimeError:
        relaunch_blocked_ledger = True
    if not relaunch_blocked_ledger:
        raise RuntimeError("Gate 0 failed: anti-relaunch check did not block existing ledger entry")

    # 2. Prompt equality outside clause block on common multi-step prefix across all 42 tasks
    probe_env = make_banking_env(bundle)
    probe_env.reset(tasks[0])
    tool_list = _convert_slb_tools(probe_env.tools_info, str(bundle["meta"]["domain"]))
    for t, e in zip(tasks, entries):
        h_a = harnesses_by_window[e.window]["arm_a_cache_only"]
        h_b = harnesses_by_window[e.window]["arm_b_with_clauses"]
        common_prefix = [
            {"turn": 1, "tool": "get_case_details", "args": {"case_id": e.public_case_id}, "obs": '{"kind":"test"}'},
            {"turn": 2, "tool": "read_docs", "args": {"doc": "policy", "section": "decisions"}, "obs": "Policy text."},
        ]
        verify_prompt_pair_invariants(
            bundle=bundle,
            harness_a=h_a,
            harness_b=h_b,
            task=t,
            entry=e,
            tool_list=tool_list,
            common_steps=common_prefix,
            executed_commit_steps=[],
            turn=2,
            excluded_task_ids=excl_set,
            other_selected_case_ids=all_cids,
        )

    # 3. Scripted Oracle (`42/42 = 100.0%` across both Arm A and Arm B)
    or_ledger = CostLedger(results_root=scratch_root / "or", run_id="g0_oracle", phase="test", max_usd=1.0)
    or_client = MeteredLLMClient(model="mock", ledger=or_ledger)
    or_res = run_banking_clause_control_experiment(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        tasks=tasks,
        entries=entries,
        excluded_task_ids=excl_set,
        actor_client=or_client,
        ledger=or_ledger,
        historical_compiler_meta=history_meta,
        custom_actor_factory=make_clause_control_oracle_factory(),
    )
    or_a = or_res["summary"]["primary_all_42"]["a_cache_only_correct"]
    or_b = or_res["summary"]["primary_all_42"]["b_with_clauses_correct"]
    if or_a != 42 or or_b != 42:
        raise RuntimeError(f"Gate 0 oracle failed: expected 42/42 on both arms, got A={or_a}, B={or_b}")

    # 4. Fixed Stale Manual (`DOCS_STATE`) baseline across all 42 selected tasks
    st_ledger = CostLedger(results_root=scratch_root / "st", run_id="g0_stale", phase="test", max_usd=1.0)
    st_client = MeteredLLMClient(model="mock", ledger=st_ledger)
    st_res = run_banking_clause_control_experiment(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        tasks=tasks,
        entries=entries,
        excluded_task_ids=excl_set,
        actor_client=st_client,
        ledger=st_ledger,
        historical_compiler_meta=history_meta,
        custom_actor_factory=make_clause_control_stale_manual_factory(),
    )
    stale_correct = st_res["summary"]["primary_all_42"]["a_cache_only_correct"]
    if not (0 < stale_correct < 42):
        raise RuntimeError(f"Gate 0 fixed stale manual produced degenerate score: {stale_correct}/42")

    # 5. Mid-pair budget exhaustion simulation: Arm 1 succeeds, Arm 2 hits BudgetExceededError mid-pair!
    first_clause_idx = next(i for i, e in enumerate(entries) if e.clauses_available)
    mid_ledger = CostLedger(results_root=scratch_root / "mid", run_id="g0_midpair", phase="test", max_usd=0.020)
    mid_client = MeteredLLMClient(model="mock", ledger=mid_ledger)
    call_counter = {"n": 0}

    def _midpair_exhaust_factory(
        _task: Any, entry: ClauseControlTaskEntry, _arm: str
    ) -> Callable[[str, str, int, Env], dict[str, Any]]:
        def _resp(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
            call_counter["n"] += 1
            # On the 2nd arm of the pair (`call_counter["n"] == 5`), exhaust the shared ledger mid-trajectory!
            if call_counter["n"] == 5:
                mid_ledger.run_usd = 0.019
                mid_ledger.check_budget(reserve_usd=0.005)
            if turn == 0:
                return {"tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "rationale": "Lookup."}
            if turn == 1:
                return {"tool": "approve_case", "args": {"case_id": entry.public_case_id}, "rationale": "Approve."}
            return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Finish."}

        return _resp

    mid_ckpt = scratch_root / "mid" / "runs" / "g0_midpair"
    mid_res = run_banking_clause_control_experiment(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        tasks=[tasks[first_clause_idx]],
        entries=[entries[first_clause_idx]],
        excluded_task_ids=excl_set,
        actor_client=mid_client,
        ledger=mid_ledger,
        historical_compiler_meta=history_meta,
        checkpoint_dir=mid_ckpt,
        custom_actor_factory=_midpair_exhaust_factory,
    )
    if (
        mid_res["summary"]["verdict"] != "incomplete"
        or mid_res["summary"]["decision_action"] != "inconclusive"
        or mid_res["summary"]["completion_counts"]["incomplete_partial_tasks"] != 1
    ):
        raise RuntimeError(f"Gate 0 mid-pair budget exhaustion check failed: {mid_res['summary']}")
    saved_mid_rows = [json.loads(ln) for ln in (mid_ckpt / "cases.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(saved_mid_rows) != 1 or not saved_mid_rows[0]["incomplete"]:
        raise RuntimeError("Gate 0 mid-pair partial record was not preserved in cases.jsonl!")

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "anti_relaunch_run_dir_blocked": relaunch_blocked_dir,
        "anti_relaunch_ledger_blocked": relaunch_blocked_ledger,
        "frozen_history_54_rows_and_excerpts_verified": True,
        "excluded_prior_banking_ids_count": len(excl_set),
        "selected_fresh_tasks_count": len(entries),
        "zero_excluded_overlap": all(e.task_id not in excl_set for e in entries),
        "common_prefix_prompt_equality_42_of_42": True,
        "scripted_oracle_42_of_42": or_a == 42 and or_b == 42,
        "fixed_stale_manual_correct_of_42": stale_correct,
        "mid_pair_budget_exhaustion_partial_preserved": True,
        "offline_spend_usd": 0.0,
    }


def reconcile_clause_control_ledger(results_root: Path, run_id: str, accounting: dict[str, Any]) -> dict[str, Any]:
    info = inspect_run_ledger_rows(results_root, run_id)
    row_nums = info["row_numbers"]
    ledger_sum = float(info["ledger_sum_usd"])
    comp_sum = float(accounting["this_run_component_sum_usd"])
    return {
        "run_id": run_id,
        "ledger_row_count": len(info["rows"]),
        "first_ledger_row": row_nums[0] if row_nums else None,
        "last_ledger_row": row_nums[-1] if row_nums else None,
        "ledger_sum_usd": ledger_sum,
        "ok_ledger_usd": info["ok_usd"],
        "retry_ledger_usd": info["retry_usd"],
        "retry_calls": info["retry_calls"],
        "error_calls": info["error_calls"],
        "arm_component_sum_usd": comp_sum,
        "abs_diff_usd": round(abs(ledger_sum - comp_sum), 6),
        "reconciled_within_0_0005": abs(ledger_sum - comp_sum) <= 0.0005,
        "by_status": info["by_status"],
        "by_method": info["by_method"],
        "separate_historical_mdfr_compiler_calls": accounting["historical_prior_mdfr_compiler_calls"],
        "separate_historical_mdfr_compiler_usd": accounting["historical_prior_mdfr_compiler_usd"],
    }


def render_clause_control_summary_md(
    *,
    run_id: str,
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    gate0_checks: dict[str, Any],
    reconciliation: dict[str, Any],
) -> str:
    verdict = str(summary["verdict"]).lower()
    action = str(summary["decision_action"])
    cc = summary["completion_counts"]
    sr = summary["stopping_rule_checks"]
    p = summary["primary_all_42"]
    acc = summary["accounting"]

    lines = [
        f"# Banking L3 Clause-Control Report: Cached Manual vs. Cached Manual + Learned MDFR Clauses (`{run_id}`)",
        "",
        f"**Decision: `{verdict}` (`{action}`)**",
        "",
        "- **Evaluation label:** Modified development evaluation (`setup-debates/2026-12-14-banking-clause-control.md`).",
        f"- **Completion & integrity:** `{cc['completed_tasks']}/{cc['planned_tasks']}` fresh `W2–W4` tasks completed "
        f"(`{cc['paired_dual_trajectory_tasks']}` dual-trajectory clause-bearing tasks + `{cc['shared_zero_clause_ties']}` "
        f"0-byte-identical zero-clause shared ties; `{cc['incomplete_partial_tasks']}` incomplete, "
        f"`{cc['retry_attempts']}` retries, `{cc['unmatched_infrastructure_errors']}` unmatched errors; "
        f"excluded all `{gate0_checks['excluded_prior_banking_ids_count']}` previously used `banking_l3` IDs).",
        f"- **Primary all-42 paired outcome:** **Arm A (`Cache + Workflow Only`) = `{p['a_cache_only_correct']}/{p['n']}` (`{p['a_cache_only_pct']:.2f}%`)** · "
        f"**Arm B (`Cache + Workflow + MDFR Clauses`) = `{p['b_with_clauses_correct']}/{p['n']}` (`{p['b_with_clauses_pct']:.2f}%`)** · "
        f"**`B − A = {p['b_minus_a']:+d}`** (`B-only wins = {p['b_only_wins_count']}` `{p['b_only_wins_tasks']}`, "
        f"`A-only wins = {p['a_only_wins_count']}` `{p['a_only_wins_tasks']}`, `Ties = {p['ties_count']}`).",
        f"- **Pre-registered pass checks:** `B − A >= +3`: `{sr['meets_min_3_net_gain']}` (`{sr['b_minus_a_net_correct']:+d}`) · "
        f"`>= 2 windows positive`: `{sr['meets_min_2_windows']}` (`{sr['windows_with_positive_gain']}/3`) · "
        f"`<= 1 General regression`: `{sr['meets_max_1_general_regression']}` (`{sr['general_regressions_count']}` regressions `{sr['general_regressions_tasks']}`, `{sr['general_rescues_count']}` rescues `{sr['general_rescues_tasks']}`).",
        f"- **This run's actual spend:** **`${reconciliation['ledger_sum_usd']:.6f}`** across `{reconciliation['ledger_row_count']}` calls "
        f"(rows `{reconciliation['first_ledger_row']}–{reconciliation['last_ledger_row']}`, hard cap `$1.95`, model `{summary['pinned_model_version']}`). "
        f"**Separate historical `MDFR` compiler cost (`{acc['historical_prior_mdfr_compiler_run_id']}`):** "
        f"`{acc['historical_prior_mdfr_compiler_calls']}` calls = **`${acc['historical_prior_mdfr_compiler_usd']:.6f}`**.",
        "",
        "## 1. Primary All-42 & Subgroup Comparisons (Card vs. Non-Card, Clause Availability, Window, Workflow, Policy Slice)",
        "",
        "| Slice | `n` | Arm A (`Cache Only`) | Arm B (`Cache + Clauses`) | `B − A` | B-Only Wins | A-Only Wins | Ties | Invalid (`A / B`) |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ]

    def _add_row(label: str, st: dict[str, Any]) -> None:
        lines.append(
            f"| {label} | `{st['n']}` | `{st['a_cache_only_correct']}/{st['n']}` (`{st['a_cache_only_pct']:.1f}%`) | "
            f"`{st['b_with_clauses_correct']}/{st['n']}` (`{st['b_with_clauses_pct']:.1f}%`) | **`{st['b_minus_a']:+d}`** | "
            f"`{st['b_only_wins_count']}` (`{st['b_only_wins_tasks']}`) | `{st['a_only_wins_count']}` (`{st['a_only_wins_tasks']}`) | "
            f"`{st['ties_count']}` | `{st['a_invalid_attempts']} / {st['b_invalid_attempts']}` |"
        )

    _add_row("**All 42 Fresh Test Tasks**", p)
    _add_row("**Card Transactions (`banking_card_txn`)**", summary["by_card_vs_noncard"]["card_transactions"])
    _add_row("**Non-Card Workflows (`transfer + limit + batch`)**", summary["by_card_vs_noncard"]["non_card_workflows"])
    _add_row("Clauses Available (`card + transfer`)", summary["by_clause_availability"]["clauses_available"])
    _add_row("No Clauses (`limit + batch`, shared trajectory)", summary["by_clause_availability"]["no_clauses_shared_tie"])
    for w_k, w_st in summary["by_window"].items():
        _add_row(f"Window `{w_k}`", w_st)
    for wf_k, wf_st in summary["by_workflow"].items():
        _add_row(f"Workflow `{wf_k}`", wf_st)
    for sl_k, sl_st in summary["by_policy_slice"].items():
        _add_row(f"Policy Slice `{sl_k}`", sl_st)

    lines.extend(["", "## 2. Task-Level Disagreements Between Arm A (`Cache Only`) and Arm B (`Cache + Clauses`)", ""])
    disagreements = [
        r
        for r in cases
        if not r["incomplete"]
        and r["arm_a_cache_only"] is not None
        and r["arm_b_with_clauses"] is not None
        and (
            r["arm_a_cache_only"]["public_score"] != r["arm_b_with_clauses"]["public_score"]
            or json.dumps(r["arm_a_cache_only"]["committed_actions"], sort_keys=True)
            != json.dumps(r["arm_b_with_clauses"]["committed_actions"], sort_keys=True)
        )
    ]
    disagreements.sort(
        key=lambda r: (
            abs(float(r["arm_b_with_clauses"]["public_score"]) - float(r["arm_a_cache_only"]["public_score"])),
            -int(r["task_index"]),
        ),
        reverse=True,
    )
    if not disagreements:
        lines.append("No score or committed-action disagreements occurred between Arm A and Arm B.")
    else:
        for ex in disagreements:
            aa = ex["arm_a_cache_only"]
            ab = ex["arm_b_with_clauses"]
            lines.extend(
                [
                    f"### Task `{ex['task_index']}` (`{ex['task_id']}`, `{ex['public_case_id']}`, `W{ex['window']}`, `{ex['public_workflow']}`, slice=`{ex['audit_slice']}`, family=`{ex['audit_family']}`)",
                    f"- **Active clause IDs (`order={ex['call_order']}`):** `{ex['clause_ids']}`",
                    f"- **Arm A (`Cache Only`, Score `{aa['public_score']:.0f}`):** `{json.dumps(aa['committed_actions'], sort_keys=True)}` (`{aa['acting_calls']}` calls, `${aa['usd']:.6f}`)",
                    f"- **Arm B (`Cache + Clauses`, Score `{ab['public_score']:.0f}`):** `{json.dumps(ab['committed_actions'], sort_keys=True)}` (`{ab['acting_calls']}` calls, `${ab['usd']:.6f}`)",
                    "",
                ]
            )

    lines.extend(
        [
            "## 3. Gate 0 & Ledger Reconciliation",
            f"- **Gate 0 ($0.00):** Scripted oracle `42/42` (`100%`), fixed stale manual (`DOCS_STATE`) `{gate0_checks['fixed_stale_manual_correct_of_42']}/42`, "
            f"exact `18/36/54` doc-cache & excerpt text/order parity verified, anti-relaunch & mid-pair partial preservation verified.",
            f"- **Ledger reconciliation:** `reconciled={reconciliation['reconciled_within_0_0005']}` "
            f"(`|ledger - components| = ${reconciliation['abs_diff_usd']:.6f}`).",
            "- *Scope note:* Measures the decision-time effect of displaying this frozen set of exceptions on new requests beyond the workflow manual cache; does not by itself establish improved online rule induction.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_CLAUSE_CONTROL_RUN_ID)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--gate0-only", action="store_true")
    args = parser.parse_args()

    if args.model not in ALLOWED_MODELS:
        raise ValueError(f"Model '{args.model}' not in {sorted(ALLOWED_MODELS)}")
    if args.max_usd <= 0.0 or args.max_usd > 1.95:
        raise ValueError(f"--max-usd must be in (0, 1.95], got {args.max_usd}")

    results_root = (ROOT / "results").resolve()
    if not args.gate0_only:
        assert_fresh_single_shot_run(results_root, args.run_id)

    # 1. Reconstruct & cross-verify frozen W2/W3/W4 histories + select 42 untouched SHA-256 test tasks ($0.00)
    bundle = get_bundle("banking_l3", fresh=True)
    harnesses_by_window, history_meta = reconstruct_frozen_window_harnesses(bundle=bundle, root=ROOT)
    bundle, tasks, entries, manifest_doc = select_42_fresh_banking_clause_control_tasks(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        root=ROOT,
        ignore_run_id=args.run_id if args.gate0_only else None,
    )

    # 2. Run complete Gate 0 offline verification in an isolated temp workspace BEFORE touching `results/` ($0.00)
    with tempfile.TemporaryDirectory(prefix="gate0_clause_ctrl_") as tmp_dir:
        gate0_checks = run_gate0_clause_control_checks(
            bundle=bundle,
            harnesses_by_window=harnesses_by_window,
            history_meta=history_meta,
            tasks=tasks,
            entries=entries,
            manifest_doc=manifest_doc,
            scratch_root=Path(tmp_dir),
        )

    if args.gate0_only:
        print(json.dumps({"gate0": gate0_checks, "pool_counts": manifest_doc["pool_counts_by_window"]}, indent=2, sort_keys=True))
        return 0

    # 3. Enforce single-shot anti-relaunch guard BEFORE creating run_dir or ledger
    run_dir, _ = assert_fresh_single_shot_run(results_root, args.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    # Freeze manifest and Gate 0 checks on disk before any paid model call
    atomic_write_json(run_dir / "manifest.json", manifest_doc)
    atomic_write_json(run_dir / "checks.json", gate0_checks)

    # 4. Single shared CostLedger (`--max-usd 1.95`) for the entire two-arm study
    ledger = CostLedger(
        results_root=results_root,
        run_id=args.run_id,
        phase="dev",
        max_usd=args.max_usd,
    )
    actor_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=0,
        max_output_tokens=2048,
        temperature=0.0,
    )

    exp_out = run_banking_clause_control_experiment(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        tasks=tasks,
        entries=entries,
        excluded_task_ids=set(manifest_doc["excluded_task_ids"]),
        actor_client=actor_client,
        ledger=ledger,
        historical_compiler_meta=history_meta,
        checkpoint_dir=run_dir,
    )
    summary = exp_out["summary"]
    reconciliation = reconcile_clause_control_ledger(results_root, ledger.run_id, summary["accounting"])
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
    atomic_write_json(
        run_dir / "report.json",
        {"gate0": gate0_checks, "summary": summary, "reconciliation": reconciliation},
    )

    summary_md = render_clause_control_summary_md(
        run_id=ledger.run_id,
        summary=summary,
        cases=exp_out["cases"],
        gate0_checks=gate0_checks,
        reconciliation=reconciliation,
    )
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)
    return 0 if summary["verdict"] != "incomplete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
