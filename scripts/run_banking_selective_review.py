#!/usr/bin/env python3
"""Single-Process Runner for `setup-debates/2026-12-15-selective-distinct-review.md`
(`slb_bank_selective_distinct_review_20261215`).

Strict dispatch boundary:
  - One process, one run ID (`slb_bank_selective_distinct_review_20261215`), one shared `CostLedger` (`--max-usd 1.95`).
  - Refuses to relaunch if `run_dir`, `raw_dir`, or any `api_ledger.jsonl` row already exists for `run_id`.
  - Executes complete Gate 0 ($0.00) verification in an isolated temp workspace before creating `run_dir` or
    making any paid API calls.
  - Emits `manifest.json`, `checks.json`, `phase1_drafts.jsonl`, `frozen_decisions_pre_feedback.jsonl`,
    `cases.jsonl`, `ledger_reconciliation.json`, `report.json`, and `summary.md`.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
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
    assert_fresh_single_shot_run,
    reconstruct_frozen_window_harnesses,
)
from src.harnesses.ecsl_harness import MDFRHarness  # noqa: E402
from src.harnesses.selective_distinct_review import (  # noqa: E402
    COMMIT_TOOL_NAMES,
    DEFAULT_SELECTIVE_REVIEW_RUN_ID,
    SelectiveReviewTaskEntry,
    build_causal_precedent_history,
    canonicalize_commit_action,
    evaluate_public_precedent_trigger_T_prec,
    load_frozen_serving_rows,
    run_banking_selective_review_experiment,
    select_42_fresh_selective_review_tasks,
)

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes pilot runners.

ALLOWED_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})


def make_selective_review_stale_drafter_factory() -> Callable[[Any, SelectiveReviewTaskEntry], Callable[[str, str, int, Env], dict[str, Any]]]:
    """Scripted fixed frozen manual (`DOCS_STATE`) drafter for offline Gate 0 verification ($0.00)."""
    base_factory = make_fixed_stale_manual_actor_factory()

    def _factory(task: Any, entry: SelectiveReviewTaskEntry) -> Callable[[str, str, int, Env], dict[str, Any]]:
        inner = base_factory(task, entry)
        committed = {"done": False}

        def _responder(sp: str, up: str, turn: int, env: Env) -> dict[str, Any]:
            if committed["done"]:
                return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Manual finish."}
            out = dict(inner(sp, up, turn, env))
            out.pop("p_correct", None)
            if str(out.get("tool", "")) in COMMIT_TOOL_NAMES:
                committed["done"] = True
            return out

        return _responder

    return _factory


def make_selective_review_oracle_reviewer(
    tasks_by_index: dict[int, Any],
) -> Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any]], dict[str, Any]]:
    """Scripted Gate-0 reviewer proposing ground truth when distinct from draft, else abstaining on a distinct dummy."""

    def _reviewer(
        _sp: str,
        _up: str,
        entry: SelectiveReviewTaskEntry,
        draft_res: dict[str, Any],
    ) -> dict[str, Any]:
        task = tasks_by_index[entry.task_index]
        gt_act = task.actions[0]
        gt_dict = {"tool": str(gt_act.name), "args": copy.deepcopy(dict(gt_act.kwargs))}
        draft_act = draft_res.get("draft_action")
        if canonicalize_commit_action(gt_dict) != canonicalize_commit_action(draft_act):
            return {
                "distinct_alternative": gt_dict,
                "supporting_precedent_episodes": [1],
                "distinguishing_evidence": "Gate 0 oracle distinct override.",
                "decision": "accept_alternative",
                "rationale": "Draft disagrees with oracle target.",
            }
        # Draft already matches ground truth -> return a distinct alternative AND abstain!
        cid = entry.public_case_id
        if gt_dict["tool"] == "decide_batch":
            alt_decs = copy.deepcopy(gt_dict["args"]["decisions"])
            if alt_decs[0]["action"] == "approve":
                alt_decs[0] = {"line": alt_decs[0]["line"], "action": "escalate", "reason": "new_payee_review"}
            else:
                alt_decs[0] = {"line": alt_decs[0]["line"], "action": "approve"}
            alt_dict = {"tool": "decide_batch", "args": {"case_id": cid, "decisions": alt_decs}}
        elif gt_dict["tool"] == "execute_leg":
            other_leg = 2 if int(gt_dict["args"].get("leg", 1)) == 1 else 1
            alt_dict = {"tool": "execute_leg", "args": {"case_id": cid, "leg": other_leg}}
        elif entry.expected_public_scope == "banking_limit":
            alt_dict = (
                {"tool": "deny_case", "args": {"case_id": cid, "reason": "cap_exceeded"}}
                if gt_dict["tool"] == "approve_case"
                else {"tool": "approve_case", "args": {"case_id": cid}}
            )
        elif entry.expected_public_scope == "banking_transfer":
            alt_dict = (
                {"tool": "escalate_case", "args": {"case_id": cid, "reason": "new_payee_review"}}
                if gt_dict["tool"] == "approve_case"
                else {"tool": "approve_case", "args": {"case_id": cid}}
            )
        else:
            alt_dict = (
                {"tool": "escalate_case", "args": {"case_id": cid, "reason": "daily_cap"}}
                if gt_dict["tool"] == "approve_case"
                else {"tool": "approve_case", "args": {"case_id": cid}}
            )
        return {
            "distinct_alternative": alt_dict,
            "supporting_precedent_episodes": [],
            "distinguishing_evidence": "Draft already optimal; distinct fallback shown for decomposition.",
            "decision": "abstain_keep_draft",
            "rationale": "Gate 0 oracle abstention when draft is right.",
        }

    return _reviewer


def run_gate0_selective_review_checks(
    *,
    bundle: dict[str, Any],
    harnesses_by_window: dict[int, dict[str, MDFRHarness]],
    serve_rows: list[dict[str, Any]],
    tasks: list[Any],
    entries: list[SelectiveReviewTaskEntry],
    manifest_doc: dict[str, Any],
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute complete offline ($0.00) Gate 0 checks before creating `run_dir` or making paid calls."""
    excl_set = set(manifest_doc["excluded_task_ids"])
    if len(excl_set) < 410:
        raise RuntimeError(
            f"Gate 0 failed: expected >= 410 excluded prior banking_l3 IDs (incl. clause-control dev), got {len(excl_set)}"
        )
    if any(e.task_id in excl_set for e in entries):
        raise RuntimeError("Gate 0 failed: selected task overlaps excluded prior IDs!")

    # Explicitly cross-check 0 overlap with `cl_bank_clause_control_20261214` development cases
    dev_cases_path = ROOT / "results/runs/cl_bank_clause_control_20261214/cases.jsonl"
    dev_ids = {
        json.loads(ln)["task_id"]
        for ln in dev_cases_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    if len(dev_ids) != 42 or ({e.task_id for e in entries} & dev_ids):
        raise RuntimeError("Gate 0 failed: selected tasks overlapped cl_bank_clause_control_20261214 development data!")

    # 1. Anti-relaunch check on both run_dir and api_ledger.jsonl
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
    shutil.rmtree(anti_root_2 / "runs" / "dup_ledger_run")
    relaunch_blocked_ledger = False
    try:
        assert_fresh_single_shot_run(anti_root_2, "dup_ledger_run")
    except RuntimeError:
        relaunch_blocked_ledger = True
    if not relaunch_blocked_ledger:
        raise RuntimeError("Gate 0 failed: anti-relaunch check did not block existing ledger entry")

    # 2. Strict causal `<= cutoff` invariance under future-episode & future-read_docs mutation
    corrupted_rows = copy.deepcopy(serve_rows)
    for r_fut in corrupted_rows[18:]:
        r_fut["public_score"] = 0.0
        for st in r_fut.get("steps", []):
            if st.get("tool") == "read_docs":
                st["obs"] = "Card transactions electronics $9999.00, travel $9999.00. within the last 1 days."
    h_clean_w2 = build_causal_precedent_history(serve_rows, max_episode=18)
    h_mut_w2 = build_causal_precedent_history(corrupted_rows, max_episode=18)
    _set_default = lambda obj: sorted(obj) if isinstance(obj, (set, frozenset)) else str(obj)
    if h_clean_w2 != h_mut_w2 or (
        json.dumps(h_clean_w2, sort_keys=True, default=_set_default)
        != json.dumps(h_mut_w2, sort_keys=True, default=_set_default)
    ):
        raise RuntimeError("Gate 0 failed: future episodes (>18) leaked into W2 causal precedent history!")

    # 3. Full 42-task offline run: Stale-Manual Drafter + Oracle Reviewer + Pre-Feedback Freeze Proof
    pre_fb_verified = {"checked": False}

    def _verify_freeze_before_reward(frozen_path: Path | None, reward_calls_so_far: int) -> None:
        if reward_calls_so_far != 0:
            raise RuntimeError(f"Gate 0 failed: reward_calls_so_far={reward_calls_so_far} before Phase 4!")
        if frozen_path is None or not frozen_path.is_file():
            raise RuntimeError("Gate 0 failed: frozen_decisions_pre_feedback.jsonl missing before Phase 4!")
        lines = [ln for ln in frozen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != len(entries):
            raise RuntimeError(f"Gate 0 failed: expected {len(entries)} frozen rows, got {len(lines)}")
        pre_fb_verified["checked"] = True

    tasks_by_idx = {e.task_index: t for t, e in zip(tasks, entries)}
    g0_ckpt = scratch_root / "g0_full" / "runs" / "g0_oracle_rev"
    g0_ledger = CostLedger(results_root=scratch_root / "g0_full", run_id="g0_oracle_rev", phase="test", max_usd=1.0)
    g0_drafter = MeteredLLMClient(model="mock", ledger=g0_ledger)
    g0_reviewer = MeteredLLMClient(model="mock", ledger=g0_ledger)

    g0_res = run_banking_selective_review_experiment(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks,
        entries=entries,
        excluded_task_ids=excl_set,
        drafter_client=g0_drafter,
        reviewer_client=g0_reviewer,
        ledger=g0_ledger,
        checkpoint_dir=g0_ckpt,
        custom_drafter_factory=make_selective_review_stale_drafter_factory(),
        custom_reviewer_responder=make_selective_review_oracle_reviewer(tasks_by_idx),
        on_before_phase4_scoring=_verify_freeze_before_reward,
    )
    if not pre_fb_verified["checked"]:
        raise RuntimeError("Gate 0 pre-feedback freeze hook did not execute!")

    g0_sum = g0_res["summary"]
    p42 = g0_sum["primary_all_42"]
    dp = g0_sum["arm_p_review_decomposition"]
    if not (0 < p42["arm_0_draft_correct"] < 42):
        raise RuntimeError(f"Gate 0 stale manual drafter degenerate: {p42['arm_0_draft_correct']}/42")
    if p42["triggered_p_count"] != p42["triggered_r_count"]:
        raise RuntimeError("Gate 0 matched random budget K != Trigger_P count!")
    if dp["either_correct_on_reviewed"] != dp["reviewed_k"] or dp["mistakes_accepted_count"] != 0:
        raise RuntimeError(f"Gate 0 oracle reviewer failed on Trigger_P: {dp}")

    # 4. Non-distinct alternative (`a_alt == a_draft`) forced-abstention safety test
    nd_ledger = CostLedger(results_root=scratch_root / "g0_nd", run_id="g0_nondistinct", phase="test", max_usd=1.0)
    nd_client = MeteredLLMClient(model="mock", ledger=nd_ledger)
    nd_res = run_banking_selective_review_experiment(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks[:3],
        entries=entries[:3],
        excluded_task_ids=excl_set,
        drafter_client=nd_client,
        reviewer_client=nd_client,
        ledger=nd_ledger,
        custom_drafter_factory=make_selective_review_stale_drafter_factory(),
        custom_reviewer_responder=lambda _sp, _up, _e, d_res: {
            "distinct_alternative": copy.deepcopy(d_res["draft_action"]),
            "supporting_precedent_episodes": [],
            "distinguishing_evidence": "Deliberately identical to test programmatic distinctness guard.",
            "decision": "accept_alternative",
            "rationale": "Should be rejected and forced to abstain_keep_draft.",
        },
    )
    for r in nd_res["cases"]:
        if r["review"] is not None:
            if r["review"]["valid_distinct_alt"] is not False or r["review"]["effective_decision"] != "abstain_keep_draft":
                raise RuntimeError("Gate 0 failed: non-distinct alternative was not forced to abstain_keep_draft!")

    # 5. Mid-run BudgetExceededError partial-record preservation test
    mid_ledger = CostLedger(results_root=scratch_root / "g0_mid", run_id="g0_midbudget", phase="test", max_usd=0.020)
    mid_client = MeteredLLMClient(model="mock", ledger=mid_ledger)
    call_n = {"n": 0}

    def _exhaust_drafter(_task: Any, entry: SelectiveReviewTaskEntry) -> Callable[[str, str, int, Env], dict[str, Any]]:
        def _resp(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
            call_n["n"] += 1
            if call_n["n"] == 5:
                mid_ledger.run_usd = 0.019
                mid_ledger.check_budget(reserve_usd=0.005)
            if turn == 0:
                return {"tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "rationale": "Lookup."}
            if turn == 1:
                return {"tool": "approve_case", "args": {"case_id": entry.public_case_id}, "rationale": "Approve."}
            return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Finish."}

        return _resp

    mid_ckpt = scratch_root / "g0_mid" / "runs" / "g0_midbudget"
    mid_res = run_banking_selective_review_experiment(
        bundle=bundle,
        harnesses_by_window=copy.deepcopy(harnesses_by_window),
        serve_rows=serve_rows,
        tasks=tasks[:2],
        entries=entries[:2],
        excluded_task_ids=excl_set,
        drafter_client=mid_client,
        reviewer_client=mid_client,
        ledger=mid_ledger,
        checkpoint_dir=mid_ckpt,
        custom_drafter_factory=_exhaust_drafter,
    )
    if mid_res["summary"]["verdict"] != "incomplete" or mid_res["summary"]["decision_action"] != "inconclusive":
        raise RuntimeError(f"Gate 0 mid-run budget exhaustion check failed: {mid_res['summary']}")

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "anti_relaunch_run_dir_blocked": relaunch_blocked_dir,
        "anti_relaunch_ledger_blocked": relaunch_blocked_ledger,
        "excluded_prior_banking_ids_count": len(excl_set),
        "zero_overlap_with_clause_control_42_dev_cases": True,
        "selected_fresh_tasks_count": len(entries),
        "causal_cutoff_invariance_verified": True,
        "pre_feedback_freeze_before_reward_verified": True,
        "non_distinct_forced_abstention_verified": True,
        "mid_run_budget_exhaustion_partial_preserved": True,
        "gate0_stale_manual_draft_correct_of_42": p42["arm_0_draft_correct"],
        "gate0_trigger_p_budget_k_on_stale_manual": p42["triggered_p_count"],
        "gate0_oracle_reviewed_arm_p_correct_of_42": p42["arm_p_correct"],
        "gate0_oracle_reviewed_arm_r_correct_of_42": p42["arm_r_random_k_correct"],
        "offline_spend_usd": 0.0,
    }


def reconcile_selective_review_ledger(results_root: Path, run_id: str, accounting: dict[str, Any]) -> dict[str, Any]:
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
        "component_sum_usd": comp_sum,
        "abs_diff_usd": round(abs(ledger_sum - comp_sum), 6),
        "reconciled_within_0_0005": abs(ledger_sum - comp_sum) <= 0.0005,
        "by_status": info["by_status"],
        "by_method": info["by_method"],
    }


def render_selective_review_summary_md(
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
    dp = summary["arm_p_review_decomposition"]
    dr = summary["arm_r_review_decomposition"]
    acc = summary["accounting"]
    zf = summary["zero_feedback_leakage_proof"]

    lines = [
        f"# Banking L3 Selective Distinct-Alternative Review Report (`{run_id}`)",
        "",
        f"**Decision: `{verdict}` (`{action}`)**",
        "",
        "- **Protocol:** Pre-registered fresh-holdout evaluation (`setup-debates/2026-12-15-selective-distinct-review.md`), "
        f"excluding all `{gate0_checks['excluded_prior_banking_ids_count']}` prior `banking_l3` IDs (including all `42` `cl_bank_clause_control_20261214` development tasks).",
        f"- **Zero-feedback-leakage proof:** `reward_calls_before_freeze = {zf['reward_calls_before_freeze']}` · "
        f"`frozen_decisions_pre_feedback_sha256 = {zf['frozen_decisions_pre_feedback_sha256']}`.",
        f"- **Matched review budget:** `K = {cc['review_budget_k']}/{cc['completed_tasks']}` tasks triggered by `T_prec` (`Arm P`) "
        f"vs. `K = {cc['random_control_budget_k']}/{cc['completed_tasks']}` randomly selected tasks (`Arm R`, overlap `{cc['overlap_p_and_r_count']}`, "
        f"physical cached reviewer calls `{cc['physical_union_reviewed_count']}`).",
        f"- **Primary all-42 outcome:** "
        f"**Arm 0 (`Draft Only`) = `{p['arm_0_draft_correct']}/{p['n']}` (`{p['arm_0_draft_pct']:.2f}%`)** · "
        f"**Arm P (`T_prec Selective Review`) = `{p['arm_p_correct']}/{p['n']}` (`{p['arm_p_pct']:.2f}%`, `P − 0 = {p['p_minus_0']:+d}`)** · "
        f"**Arm R (`Random-K Matched Budget`) = `{p['arm_r_random_k_correct']}/{p['n']}` (`{p['arm_r_random_k_pct']:.2f}%`, `R − 0 = {p['r_minus_0']:+d}`, `P − R = {p['p_minus_r']:+d}`)** · "
        f"**Oracle Pair Ceiling (`either_correct` on reviewed + draft on unreviewed): `P = {p['oracle_pair_ceiling_p']}/42`, `R = {p['oracle_pair_ceiling_r']}/42`**.",
        f"- **Pre-registered pass checks:** `P − 0 >= +3`: `{sr['meets_min_3_net_gain']}` (`{sr['arm_p_minus_arm_0']:+d}`) · "
        f"`Arm P > Arm R`: `{sr['beats_matched_random_control']}` (`P − R = {sr['arm_p_minus_arm_r']:+d}`) · "
        f"`>= 2 windows positive`: `{sr['meets_min_2_windows']}` (`{sr['windows_with_positive_gain_p']}/3`) · "
        f"`<= 1 General mistake`: `{sr['meets_max_1_general_mistake']}` (`{sr['general_mistakes_p_count']}` `{sr['general_mistakes_p_tasks']}`).",
        f"- **Ledger spend:** **`${reconciliation['ledger_sum_usd']:.6f}`** across `{reconciliation['ledger_row_count']}` calls "
        f"(rows `{reconciliation['first_ledger_row']}–{reconciliation['last_ledger_row']}`, hard cap `$1.95`, model `{summary['pinned_model_version']}`, "
        f"`reconciled_within_0_0005 = {reconciliation['reconciled_within_0_0005']}`).",
        "",
        "## 1. Candidate Generation (`either_correct`) vs. Abstaining Selector (`selected_correct`) Decomposition",
        "",
        "| Metric on Reviewed Subset (`K` tasks) | Arm P (`T_prec` Trigger) | Arm R (`Random-K` Matched Budget) |",
        "| --- | ---: | ---: |",
        f"| Reviewed Tasks (`K`) | `{dp['reviewed_k']}` | `{dr['reviewed_k']}` |",
        f"| Draft Correct (`score(a_draft) == 100`) | `{dp['draft_correct_on_reviewed']}/{dp['reviewed_k']}` | `{dr['draft_correct_on_reviewed']}/{dr['reviewed_k']}` |",
        f"| Distinct Alternative Correct (`score(a_alt) == 100`) | `{dp['alt_correct_on_reviewed']}/{dp['reviewed_k']}` | `{dr['alt_correct_on_reviewed']}/{dr['reviewed_k']}` |",
        f"| **Either Candidate Correct (`max(draft, alt) == 100`)** | **`{dp['either_correct_on_reviewed']}/{dp['reviewed_k']}` (`+{dp['oracle_ceiling_gain_on_reviewed']}` over draft)** | **`{dr['either_correct_on_reviewed']}/{dr['reviewed_k']}` (`+{dr['oracle_ceiling_gain_on_reviewed']}` over draft)** |",
        f"| **Selector Final Correct (`selected_correct`)** | **`{dp['selected_correct_on_reviewed']}/{dp['reviewed_k']}` (`{dp['net_gain_on_reviewed']:+d}` net)** | **`{dr['selected_correct_on_reviewed']}/{dr['reviewed_k']}` (`{dr['net_gain_on_reviewed']:+d}` net)** |",
        f"| Rescues Available (`draft=0, alt=100`) | `{dp['rescue_available_count']}` | `{dr['rescue_available_count']}` |",
        f"| — Rescues Accepted (`+1` wins) | `{dp['rescues_accepted_count']}` `{dp['rescues_accepted_tasks']}` | `{dr['rescues_accepted_count']}` `{dr['rescues_accepted_tasks']}` |",
        f"| — Missed Rescues (Abstained) | `{dp['missed_rescues_abstained_count']}` `{dp['missed_rescues_abstained_tasks']}` | `{dr['missed_rescues_abstained_count']}` `{dr['missed_rescues_abstained_tasks']}` |",
        f"| Hazards (`draft=100, alt=0`) | `{dp['hazard_draft100_alt0_count']}` | `{dr['hazard_draft100_alt0_count']}` |",
        f"| — Mistakes Accepted (`-1` regressions) | `{dp['mistakes_accepted_count']}` `{dp['mistakes_accepted_tasks']}` | `{dr['mistakes_accepted_count']}` `{dr['mistakes_accepted_tasks']}` |",
        f"| — Saved by Abstention (`0` harm) | `{dp['saved_by_abstention_count']}` `{dp['saved_by_abstention_tasks']}` | `{dr['saved_by_abstention_count']}` `{dr['saved_by_abstention_tasks']}` |",
        f"| **Shared Failures (`draft=0, alt=0` — fail together)** | **`{dp['shared_failure_draft0_alt0_count']}` (`{100.0 * dp['shared_failure_share_of_draft_failures']:.1f}%` of draft fails)** | **`{dr['shared_failure_draft0_alt0_count']}` (`{100.0 * dr['shared_failure_share_of_draft_failures']:.1f}%` of draft fails)** |",
        f"| Both Candidates Correct (`draft=100, alt=100`) | `{dp['both_correct_draft100_alt100_count']}` `{dp['both_correct_tasks']}` | `{dr['both_correct_draft100_alt100_count']}` `{dr['both_correct_tasks']}` |",
        f"| Invalid / Non-Distinct Alt (Forced Abstain) | `{dp['invalid_or_non_distinct_alt_count']}` `{dp['invalid_or_non_distinct_alt_tasks']}` | `{dr['invalid_or_non_distinct_alt_count']}` `{dr['invalid_or_non_distinct_alt_tasks']}` |",
        f"| Total Accepted / Abstained | `{dp['accepted_total_count']} / {dp['abstained_total_count']}` | `{dr['accepted_total_count']} / {dr['abstained_total_count']}` |",
        "",
        "## 2. Subgroup Results by Workflow, Window, and Policy Slice",
        "",
        "| Slice | `n` | Arm 0 (`Draft`) | Arm P (`T_prec`) | Arm R (`Random-K`) | `P − 0` | `P − R` | Pair Ceiling (`P / R`) | Trig (`P / R`) | Rescues (`P / R`) | Mistakes (`P / R`) | Extra Lookups (`P / R`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _add_slice_row(label: str, st: dict[str, Any]) -> None:
        lines.append(
            f"| {label} | `{st['n']}` | `{st['arm_0_draft_correct']}/{st['n']}` (`{st['arm_0_draft_pct']:.1f}%`) | "
            f"`{st['arm_p_correct']}/{st['n']}` (`{st['arm_p_pct']:.1f}%`) | "
            f"`{st['arm_r_random_k_correct']}/{st['n']}` (`{st['arm_r_random_k_pct']:.1f}%`) | "
            f"**`{st['p_minus_0']:+d}`** | **`{st['p_minus_r']:+d}`** | "
            f"`{st['oracle_pair_ceiling_p']} / {st['oracle_pair_ceiling_r']}` | "
            f"`{st['triggered_p_count']} / {st['triggered_r_count']}` | "
            f"`{st['p_rescues_count']} / {st['r_rescues_count']}` | "
            f"`{st['p_mistakes_count']} / {st['r_mistakes_count']}` | "
            f"`{st['p_extra_lookups']} / {st['r_extra_lookups']}` |"
        )

    _add_slice_row("**All 42 Fresh Test Tasks**", p)
    _add_slice_row("**Card Transactions (`banking_card_txn`)**", summary["by_card_vs_noncard"]["card_transactions"])
    _add_slice_row("**Non-Card Workflows (`transfer + limit + batch`)**", summary["by_card_vs_noncard"]["non_card_workflows"])
    for wf_k, wf_st in summary["by_workflow"].items():
        _add_slice_row(f"Workflow `{wf_k}`", wf_st)
    for w_k, w_st in summary["by_window"].items():
        _add_slice_row(f"Window `{w_k}`", w_st)
    for sl_k, sl_st in summary["by_policy_slice"].items():
        _add_slice_row(f"Policy Slice `{sl_k}`", sl_st)

    lines.extend(
        [
            "",
            "## 3. Results Grouped by Merchant (`banking_card_txn` Merchants + Non-Card Workflows)",
            "",
            "| Merchant ID | `n` | Arm 0 (`Draft`) | Arm P (`T_prec`) | Arm R (`Random-K`) | `P − 0` | Trig `P` (`Acc / Abs`) | Rescues `P` | Mistakes `P` | Pair Ceiling `P` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for m_id, mst in summary["by_merchant"].items():
        lines.append(
            f"| `{m_id}` | `{mst['n']}` | `{mst['arm_0_draft_correct']}/{mst['n']}` | "
            f"`{mst['arm_p_correct']}/{mst['n']}` | `{mst['arm_r_random_k_correct']}/{mst['n']}` | "
            f"**`{mst['p_minus_0']:+d}`** | `{mst['triggered_p_count']}` (`{mst['p_accepted_count']} / {mst['p_abstained_count']}`) | "
            f"`{mst['p_rescues_count']}` `{mst['p_rescues_tasks']}` | "
            f"`{mst['p_mistakes_count']}` `{mst['p_mistakes_tasks']}` | `{mst['oracle_pair_ceiling_p']}/{mst['n']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Extra Lookups, Calls, Mistakes, and Cost Accounting",
            "",
            "| Arm / Scope | Acting Drafter Calls | Extra Reviewer LLM Calls | Extra Public Entity Lookups | Mistakes (`draft=100 -> final=0`) | Deployed / Physical USD |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| **Arm 0 (`Draft Only`)** | `{acc['arm_0_draft_acting_calls']}` | `0` | `0` | `0` | `${acc['arm_0_draft_usd']:.6f}` |",
            f"| **Arm P (`T_prec` Deployed)** | `{acc['arm_0_draft_acting_calls']}` | `{acc['arm_p_extra_reviewer_calls']}` | `{acc['arm_p_extra_lookups']}` | `{acc['arm_p_mistakes']}` | `${acc['arm_p_deployed_total_usd']:.6f}` (`+${acc['arm_p_incremental_review_usd']:.6f}`) |",
            f"| **Arm R (`Random-K` Deployed)** | `{acc['arm_0_draft_acting_calls']}` | `{acc['arm_r_extra_reviewer_calls']}` | `{acc['arm_r_extra_lookups']}` | `{acc['arm_r_mistakes']}` | `${acc['arm_r_deployed_total_usd']:.6f}` (`+${acc['arm_r_incremental_review_usd']:.6f}`) |",
            f"| **Physical Study Total (`Draft + P U R`)** | `{acc['arm_0_draft_acting_calls']}` | `{acc['this_run_union_reviewer_calls']}` | `{sum(int((r.get('review') or {}).get('extra_lookups_count', 0)) for r in cases)}` | — | **`${reconciliation['ledger_sum_usd']:.6f}`** |",
            "",
            "## 5. Task-Level Audit of All Reviewed Cases (`Trigger_P U Trigger_R`)",
            "",
        ]
    )

    reviewed_cases = [r for r in cases if r.get("review") is not None]
    for r in reviewed_cases:
        d = r["arm_0_draft"]
        rv = r["review"]
        routes = []
        if r["trigger_p"]["triggered"]:
            routes.append("Trigger_P")
        if r["trigger_r_random_k"]["triggered"]:
            routes.append("Trigger_R")
        lines.extend(
            [
                f"### Task `{r['task_index']}` (`{r['task_id']}`, `{r['public_case_id']}`, `W{r['window']}`, `{r['public_workflow']}`, merchant=`{r['merchant_id']}`, slice=`{r['audit_slice']}`, family=`{r['audit_family']}`)",
                f"- **Routed by:** `{routes}` · `T_prec` reasons: `{r['trigger_p']['reasons']}` (precedents `{r['trigger_p']['supporting_episodes']}`) · `extra_lookups = {rv['extra_lookups_count']}`",
                f"- **Draft (`Arm 0`, Score `{d['public_score']:.0f}`):** `{json.dumps(d['draft_action'], sort_keys=True)}`",
                f"- **Distinct Alternative (Score `{rv['alt_public_score']:.0f}`, valid_distinct=`{rv['valid_distinct_alt']}`):** `{json.dumps(rv['distinct_alternative'], sort_keys=True)}`",
                f"- **Selector Decision:** `{rv['effective_decision']}` (raw=`{rv['raw_decision']}`, supporting_eps=`{rv['supporting_precedent_episodes']}`) -> **Arm P Score `{r['arm_p_public_score']:.0f}`**, **Arm R Score `{r['arm_r_public_score']:.0f}`**",
                f"- **Distinguishing evidence:** {rv['distinguishing_evidence']}",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_SELECTIVE_REVIEW_RUN_ID)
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

    # 1. Reconstruct frozen W2/W3/W4 caches + causal serving log + select 42 fresh tasks outside all 410 prior IDs ($0.00)
    bundle = get_bundle("banking_l3", fresh=True)
    harnesses_by_window, _history_meta = reconstruct_frozen_window_harnesses(bundle=bundle, root=ROOT)
    serve_rows = load_frozen_serving_rows(root=ROOT)
    bundle, tasks, entries, manifest_doc = select_42_fresh_selective_review_tasks(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        root=ROOT,
        ignore_run_id=args.run_id if args.gate0_only else None,
    )

    # 2. Run complete Gate 0 ($0.00) verification in an isolated temp workspace BEFORE touching `results/`
    with tempfile.TemporaryDirectory(prefix="gate0_sel_rev_") as tmp_dir:
        gate0_checks = run_gate0_selective_review_checks(
            bundle=bundle,
            harnesses_by_window=harnesses_by_window,
            serve_rows=serve_rows,
            tasks=tasks,
            entries=entries,
            manifest_doc=manifest_doc,
            scratch_root=Path(tmp_dir),
        )

    if args.gate0_only:
        print(
            json.dumps(
                {"gate0": gate0_checks, "pool_counts": manifest_doc["pool_counts_by_window"]},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    # 3. Enforce single-shot anti-relaunch guard BEFORE creating run_dir or ledger
    run_dir, _ = assert_fresh_single_shot_run(results_root, args.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    atomic_write_json(run_dir / "manifest.json", manifest_doc)
    atomic_write_json(run_dir / "checks.json", gate0_checks)

    # 4. Single shared CostLedger (`--max-usd 1.95`) across Drafter and Reviewer
    ledger = CostLedger(
        results_root=results_root,
        run_id=args.run_id,
        phase="dev",
        max_usd=args.max_usd,
    )
    drafter_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=0,
        max_output_tokens=2048,
        temperature=0.0,
    )
    reviewer_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=1024,
        max_output_tokens=2048,
        temperature=0.0,
    )

    exp_out = run_banking_selective_review_experiment(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        serve_rows=serve_rows,
        tasks=tasks,
        entries=entries,
        excluded_task_ids=set(manifest_doc["excluded_task_ids"]),
        drafter_client=drafter_client,
        reviewer_client=reviewer_client,
        ledger=ledger,
        checkpoint_dir=run_dir,
    )
    summary = exp_out["summary"]
    reconciliation = reconcile_selective_review_ledger(results_root, ledger.run_id, summary["accounting"])
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
    atomic_write_json(
        run_dir / "report.json",
        {"gate0": gate0_checks, "summary": summary, "reconciliation": reconciliation},
    )

    summary_md = render_selective_review_summary_md(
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
