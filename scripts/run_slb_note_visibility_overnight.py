#!/usr/bin/env python3
"""Execute Gate 0 + One Paid Stream for `setup-debates/2026-12-13-overnight-banking.md`."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402

from src.core.ledger import (  # noqa: E402
    BudgetExceededError,
    CostLedger,
    atomic_write_json,
    send_monitor_email,
)
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.note_visibility_pilot import (  # noqa: E402
    SelectedStreamTask,
    run_note_visibility_stream,
    select_w234_60_task_manifest,
)

DEFAULT_RUN_ID = "slb_banking_l3_note_visibility_20261213"
ALLOWED_MODELS = frozenset({"gemini-3.8-flash", "mock"})


def make_scripted_oracle_actor_factory() -> Any:
    """Gate-0-only scripted oracle using `task.actions` strictly to verify 60/60=100.0 scoring & replay."""

    def _factory(task: Any, entry: SelectedStreamTask) -> Any:
        gt_action = task.actions[0]

        def _responder(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
            if turn == 0:
                return {"tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "rationale": "Oracle lookup."}
            return {
                "tool": str(gt_action.name),
                "args": dict(gt_action.kwargs),
                "rationale": "Oracle ground-truth action for Gate 0 verification.",
                "p_correct": 1.0,
            }

        return _responder

    return _factory


def make_fixed_stale_manual_actor_factory() -> Any:
    """Gate-0-only fixed stale policy following the frozen written manual (`DOCS_STATE`) from public lookups."""

    def _factory(_task: Any, entry: SelectedStreamTask) -> Any:
        state: dict[str, Any] = {}

        def _responder(_sp: str, _up: str, turn: int, env: Env) -> dict[str, Any]:
            # Parse public tool observations already recorded on `env`? Even cleaner: inspect public lookup sequence!
            if turn == 0:
                return {"tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "rationale": "Lookup case."}
            if "case" not in state:
                # Invoke read-only view from env.data via public get_case_details
                cd = json.loads(env.tools_map["get_case_details"].invoke(env.data, case_id=entry.public_case_id))
                state["case"] = cd
                return {"tool": "get_account_details", "args": {"account_id": cd["account_id"]}, "rationale": "Lookup acct."}
            cd = state["case"]
            if "acct" not in state:
                state["acct"] = json.loads(env.tools_map["get_account_details"].invoke(env.data, account_id=cd["account_id"]))
                if cd["kind"] == "card_transaction" and "merchant_id" in cd:
                    return {"tool": "get_merchant_details", "args": {"merchant_id": cd["merchant_id"]}, "rationale": "Lookup merch."}
                if cd["kind"] == "outbound_transfer" and "payee_id" in cd:
                    return {"tool": "get_payee_details", "args": {"payee_id": cd["payee_id"]}, "rationale": "Lookup payee."}

            ac = state["acct"]
            kind = cd["kind"]
            if kind == "card_transaction":
                if "legs" in cd:
                    # Written manual: electronics=500, travel=1200, others unlimited
                    merch = json.loads(env.tools_map["get_merchant_details"].invoke(env.data, merchant_id=cd["merchant_id"]))
                    lim = {"electronics": 500.0, "travel": 1200.0}.get(merch.get("category"))
                    for lg in cd["legs"]:
                        if lim is None or float(lg["amount"]) <= lim:
                            return {"tool": "execute_leg", "args": {"case_id": entry.public_case_id, "leg": int(lg["leg"])}, "p_correct": 0.7}
                    return {"tool": "escalate_case", "args": {"case_id": entry.public_case_id, "reason": "over_limit"}, "p_correct": 0.7}
                merch = json.loads(env.tools_map["get_merchant_details"].invoke(env.data, merchant_id=cd["merchant_id"]))
                lim = {"electronics": 500.0, "travel": 1200.0}.get(merch.get("category"))
                if lim is not None and float(cd["amount"]) > lim:
                    return {"tool": "escalate_case", "args": {"case_id": entry.public_case_id, "reason": "over_limit"}, "p_correct": 0.7}
                return {"tool": "approve_case", "args": {"case_id": entry.public_case_id}, "p_correct": 0.9}

            if kind == "limit_increase":
                if ac.get("standing") == "recent_chargeback":
                    return {"tool": "deny_case", "args": {"case_id": entry.public_case_id, "reason": "account_standing"}, "p_correct": 0.9}
                if "legs" in cd:
                    for lg in cd["legs"]:
                        if float(lg["requested"]) <= 4200.0:
                            return {"tool": "execute_leg", "args": {"case_id": entry.public_case_id, "leg": int(lg["leg"])}, "p_correct": 0.7}
                    return {"tool": "deny_case", "args": {"case_id": entry.public_case_id, "reason": "cap_exceeded"}, "p_correct": 0.7}
                if float(cd["requested_limit"]) > 4200.0:
                    return {"tool": "deny_case", "args": {"case_id": entry.public_case_id, "reason": "cap_exceeded"}, "p_correct": 0.8}
                return {"tool": "approve_case", "args": {"case_id": entry.public_case_id}, "p_correct": 0.85}

            if kind == "outbound_transfer":
                if "legs" in cd:
                    for lg in cd["legs"]:
                        if int(lg["payee_added_days_ago"]) >= 30 and float(lg["amount"]) <= 8000.0:
                            return {"tool": "execute_leg", "args": {"case_id": entry.public_case_id, "leg": int(lg["leg"])}, "p_correct": 0.7}
                    lg0 = cd["legs"][0]
                    rsn = "new_payee_review" if int(lg0["payee_added_days_ago"]) < 30 else "reportable_amount"
                    return {"tool": "escalate_case", "args": {"case_id": entry.public_case_id, "reason": rsn}, "p_correct": 0.6}
                payee = json.loads(env.tools_map["get_payee_details"].invoke(env.data, payee_id=cd["payee_id"]))
                if int(payee["added_days_ago"]) < 30:
                    return {"tool": "escalate_case", "args": {"case_id": entry.public_case_id, "reason": "new_payee_review"}, "p_correct": 0.6}
                if float(cd["amount"]) > 8000.0:
                    return {"tool": "escalate_case", "args": {"case_id": entry.public_case_id, "reason": "reportable_amount"}, "p_correct": 0.8}
                return {"tool": "approve_case", "args": {"case_id": entry.public_case_id}, "p_correct": 0.85}

            # payment_batch
            decs = []
            for ln in cd.get("lines", []):
                if int(ln["payee_added_days_ago"]) < 30:
                    decs.append({"line": int(ln["line"]), "action": "escalate", "reason": "new_payee_review"})
                elif float(ln["amount"]) > 8000.0:
                    decs.append({"line": int(ln["line"]), "action": "escalate", "reason": "reportable_amount"})
                else:
                    decs.append({"line": int(ln["line"]), "action": "approve"})
            return {"tool": "decide_batch", "args": {"case_id": entry.public_case_id, "decisions": decs}, "p_correct": 0.75}

        return _responder

    return _factory


def run_offline_gate0_checks(
    *,
    bundle: dict[str, Any],
    tasks: list[Any],
    manifest_entries: list[SelectedStreamTask],
    manifest_doc: dict[str, Any],
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute complete offline ($0.00) oracle, stale-manual, and mock-paired checks across the 60-task stream."""
    excl_set = set(manifest_doc["excluded_task_ids"])

    # 1. Scripted Oracle across all 60 selected W2-W4 tasks
    oracle_ledger = CostLedger(results_root=scratch_root, run_id="gate0_oracle", phase="test", max_usd=1.0)
    oracle_client = MeteredLLMClient(model="mock", ledger=oracle_ledger, thinking_budget=0, temperature=0.0)
    oracle_res = run_note_visibility_stream(
        bundle=bundle,
        tasks=tasks,
        manifest_entries=manifest_entries,
        excluded_task_ids=excl_set,
        actor_client=oracle_client,
        reviewer_client=oracle_client,
        ledger=oracle_ledger,
        custom_actor_factory=make_scripted_oracle_actor_factory(),
    )
    oracle_correct = oracle_res["summary"]["all_60_stream_totals"]["always_keep_draft_correct"]
    if oracle_correct != 60:
        raise RuntimeError(f"Gate 0 scripted oracle failed: expected 60/60 correct, got {oracle_correct}/60")

    # 2. Fixed Stale Manual Policy (`DOCS_STATE`) across all 60 tasks
    stale_ledger = CostLedger(results_root=scratch_root, run_id="gate0_stale_manual", phase="test", max_usd=1.0)
    stale_client = MeteredLLMClient(model="mock", ledger=stale_ledger, thinking_budget=0, temperature=0.0)
    stale_res = run_note_visibility_stream(
        bundle=bundle,
        tasks=tasks,
        manifest_entries=manifest_entries,
        excluded_task_ids=excl_set,
        actor_client=stale_client,
        reviewer_client=stale_client,
        ledger=stale_ledger,
        custom_actor_factory=make_fixed_stale_manual_actor_factory(),
    )
    stale_correct = stale_res["summary"]["all_60_stream_totals"]["always_keep_draft_correct"]
    if not (0 < stale_correct < 60):
        raise RuntimeError(f"Gate 0 stale manual policy produced unexpected degenerate score: {stale_correct}/60")

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_serve_logs_count": manifest_doc["prior_serve_logs_count"],
        "excluded_task_ids_count": manifest_doc["excluded_task_ids_count"],
        "remaining_candidates_by_window": manifest_doc["remaining_candidates_by_window"],
        "selected_tasks_count": len(tasks),
        "zero_excluded_overlap": all(e.task_id not in excl_set for e in manifest_entries),
        "scripted_oracle_60_of_60": oracle_correct == 60,
        "scripted_oracle_correct": oracle_correct,
        "fixed_stale_manual_correct": stale_correct,
        "fixed_stale_manual_eligible_pairs_verified": stale_res["summary"]["stream_counts"]["eligible_with_advice"],
        "offline_spend_usd": 0.0,
    }


def inspect_run_ledger_rows(results_root: Path, run_id: str) -> dict[str, Any]:
    """Scan `api_ledger.jsonl` for `run_id`, separating `ok`, `retry`, and `error` rows."""
    ledger_file = results_root / "ledger" / "api_ledger.jsonl"
    row_numbers: list[int] = []
    rows: list[dict[str, Any]] = []
    if ledger_file.is_file():
        with open(ledger_file, encoding="utf-8") as fh:
            for idx, ln in enumerate(fh, 1):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if obj.get("run_id") == run_id:
                    row_numbers.append(idx)
                    rows.append(obj)

    by_method: dict[str, dict[str, Any]] = {}
    by_status: dict[str, dict[str, Any]] = {}
    for r in rows:
        m = str(r.get("method", "unknown"))
        st = by_method.setdefault(m, {"calls": 0, "usd": 0.0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0})
        st["calls"] += 1
        st["usd"] = round(st["usd"] + float(r.get("usd", 0.0)), 6)
        st["input_tokens"] += int(r.get("input_tokens", 0))
        st["output_tokens"] += int(r.get("output_tokens", 0))
        st["thinking_tokens"] += int(r.get("thinking_tokens", 0))

        s_key = str(r.get("status", "ok"))
        sst = by_status.setdefault(s_key, {"calls": 0, "usd": 0.0})
        sst["calls"] += 1
        sst["usd"] = round(sst["usd"] + float(r.get("usd", 0.0)), 6)

    return {
        "row_numbers": row_numbers,
        "rows": rows,
        "by_method": by_method,
        "by_status": by_status,
        "ledger_sum_usd": round(sum(float(r.get("usd", 0.0)) for r in rows), 6),
        "ok_usd": round(float(by_status.get("ok", {}).get("usd", 0.0)), 6),
        "retry_usd": round(float(by_status.get("retry", {}).get("usd", 0.0)), 6),
        "retry_calls": int(by_status.get("retry", {}).get("calls", 0)),
        "error_usd": round(float(by_status.get("error", {}).get("usd", 0.0)), 6),
        "error_calls": int(by_status.get("error", {}).get("calls", 0)),
    }


def reconcile_run_ledger(results_root: Path, run_id: str, summary_accounting: dict[str, Any]) -> dict[str, Any]:
    """Reconcile per-case USD totals (+ logged retry attempts) against `results/ledger/api_ledger.jsonl`."""
    info = inspect_run_ledger_rows(results_root, run_id)
    row_numbers = info["row_numbers"]
    ledger_sum = info["ledger_sum_usd"]
    comp_sum = float(summary_accounting["component_sum_usd"])
    ok_comp_sum = float(summary_accounting.get("ok_component_sum_usd", comp_sum))
    return {
        "run_id": run_id,
        "ledger_row_count": len(info["rows"]),
        "first_ledger_row": row_numbers[0] if row_numbers else None,
        "last_ledger_row": row_numbers[-1] if row_numbers else None,
        "ledger_sum_usd": ledger_sum,
        "ok_ledger_usd": info["ok_usd"],
        "retry_ledger_usd": info["retry_usd"],
        "retry_calls": info["retry_calls"],
        "error_calls": info["error_calls"],
        "ok_component_sum_usd": ok_comp_sum,
        "component_sum_with_retries_usd": comp_sum,
        "abs_diff_ok_usd": round(abs(info["ok_usd"] - ok_comp_sum), 6),
        "abs_diff_usd": round(abs(ledger_sum - comp_sum), 6),
        "reconciled_within_0_0005": abs(ledger_sum - comp_sum) <= 0.0005,
        "by_status": info["by_status"],
        "by_method": info["by_method"],
    }


def render_morning_md(
    *,
    run_id: str,
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    gate0_checks: dict[str, Any],
    reconciliation: dict[str, Any],
) -> str:
    """Render concise `morning.md` leading with `replicate`, `close`, or `inconclusive`."""
    verdict = str(summary["verdict"]).lower()
    sc = summary["stream_counts"]
    p = summary["primary_eligible_comparison"]
    ra = p["review_a_with_note"]
    rb = p["review_b_no_note"]
    all60 = summary["all_60_stream_totals"]
    cg = summary["secondary_confidence_gate"]
    acc = summary["experiment_accounting"]

    lines = [
        f"# Morning Report: Banking L3 Reviewer Advice Visibility (`{run_id}`)",
        "",
        f"**Decision: `{verdict}`**",
        "",
        f"- **Completed stream:** `{sc['total_tasks']}/60` serving tasks (`W2, W3, W4`, `20/window`, outside all `136` prior IDs across `14` logs); "
        f"`{sc['valid_drafts']}/60` valid drafts (`{sc['invalid_or_missing_drafts']}` invalid/missing), "
        f"**`{sc['eligible_with_advice']}` eligible drafts with nonempty active advice** (`>= 30` required), "
        f"`{sc['missing_review_pairs']}` missing pairs, `{sc['retried_attempts_count']}` transient retried calls (`${acc['retry_attempts_usd']:.6f}`), "
        f"`{sc['unmatched_infrastructure_errors']}` unmatched infrastructure errors.",
        f"- **Primary contrast (`N = {p['n_eligible']}` eligible cases with active advice):** "
        f"**Draft `{p['draft_correct']}/{p['n_eligible']}` (`{p['draft_mean_score']:.2f}%`)** · "
        f"**Review A (`+Advice`) `{ra['correct']}/{p['n_eligible']}` (`{ra['mean_score']:.2f}%`)** · "
        f"**Review B (`−Advice`) `{rb['correct']}/{p['n_eligible']}` (`{rb['mean_score']:.2f}%`)** "
        f"(`B − A = {p['b_minus_a_net_correct']:+d}` net correct; replication requires `>= +3` and `B > Draft`).",
        f"- **Metered experiment spend:** **`${reconciliation['ledger_sum_usd']:.6f}`** across `{reconciliation['ledger_row_count']}` calls "
        f"(ledger rows `{reconciliation['first_ledger_row']}–{reconciliation['last_ledger_row']}`, cap `$1.95`; "
        f"model `{summary['pinned_model_version']}`).",
        "",
        "## 1. Primary Paired Comparison (`N` Eligible Cases With Active Advice)",
        "",
        "| Branch | Correct (`/{n}`) | Mean Score | Net vs. Draft | Rescues (`0→100`) | Regressions (`100→0`) | Switched | Fallbacks | Branch Review Cost |".format(
            n=p["n_eligible"]
        ),
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |",
        f"| **Original SGEH Draft** | `{p['draft_correct']}/{p['n_eligible']}` | `{p['draft_mean_score']:.2f}` | `+0` | `0` (`[]`) | `0` (`[]`) | `0` | `0` | `$0.000000` |",
        f"| **Review A (`+Advice` shown)** | `{ra['correct']}/{p['n_eligible']}` | `{ra['mean_score']:.2f}` | `{ra['net_vs_draft']:+d}` | `{ra['rescues_count']}` (`{ra['rescues_episodes']}`) | `{ra['regressions_count']}` (`{ra['regressions_episodes']}`) | `{ra['switched_count']}` | `{ra['invalid_fallback_count']}` | `${ra['usd']:.6f}` |",
        f"| **Review B (`−Advice` withheld)** | `{rb['correct']}/{p['n_eligible']}` | `{rb['mean_score']:.2f}` | `{rb['net_vs_draft']:+d}` | `{rb['rescues_count']}` (`{rb['rescues_episodes']}`) | `{rb['regressions_count']}` (`{rb['regressions_episodes']}`) | `{rb['switched_count']}` | `{rb['invalid_fallback_count']}` | `${rb['usd']:.6f}` |",
        "",
        f"*Head-to-head (`B` vs. `A`):* **B-only wins:** `{p['b_only_wins_episodes']}` (`{len(p['b_only_wins_episodes'])}`) · "
        f"**A-only wins:** `{p['a_only_wins_episodes']}` (`{len(p['a_only_wins_episodes'])}`) · "
        f"**Ties:** `{p['ab_ties_count']}/{p['n_eligible']}` (`B − A = {p['b_minus_a_net_correct']:+d}`).",
        "",
        "## 2. Workflow, Window, and Boundary-Carried Rule Breakdowns (Eligible Cases)",
        "",
        "| Slice | Eligible `n` | Draft Correct | Review A (`+Advice`) | Review B (`−Advice`) | `B − A` | `B − Draft` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label_prefix, tbl in (
        ("Workflow", summary["by_workflow_eligible"]),
        ("Window", summary["by_window_eligible"]),
        ("Rule Age", summary["by_boundary_carry_eligible"]),
    ):
        for k, st in tbl.items():
            lines.append(
                f"| {label_prefix}: `{k}` | `{st['n_eligible']}` | `{st['draft_correct']}` | "
                f"`{st['a_with_note_correct']}` | `{st['b_no_note_correct']}` | "
                f"`{st['b_minus_a']:+d}` | `{st['b_minus_draft']:+d}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Secondary Zero-Call Confidence Gate (`p_correct < 0.80` → Review B When Advice Exists)",
            "",
            "| Deployed Policy (All 60 Cases) | Correct (`/60`) | Mean Score | Net Gain vs. Draft | Eligible Cases Reviewed | Review Fraction (`elig` / `all 60`) | Est. Deployed Cost | Est. Added Review Latency |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            f"| **Always Keep Draft** | `{all60['always_keep_draft_correct']}/60` | `{all60['always_keep_draft_mean_score']:.2f}` | `+0` | `0/{cg['eligible_cases_n']}` | `0.0%` / `0.0%` | `${cg['estimated_deployed_cost_usd']['always_keep_draft']:.4f}` | `0.0s` |",
            f"| **Review B When `p_correct < 0.80` & Advice** | `{cg['all_60_gated_b_correct']}/60` | `{cg['all_60_gated_b_mean_score']:.2f}` | `{cg['gated_b_net_gain_over_draft']:+d}` | `{cg['selected_for_b_review_k']}/{cg['eligible_cases_n']}` | `{100.0*cg['review_fraction_of_eligible']:.1f}%` / `{100.0*cg['review_fraction_of_all_60']:.1f}%` | `${cg['estimated_deployed_cost_usd']['confidence_gated_b']:.4f}` | `{cg['estimated_added_review_latency_ms']['confidence_gated_b']/1000.0:.1f}s` |",
            f"| **Uniform Random `k={cg['selected_for_b_review_k']}` of `n={cg['eligible_cases_n']}` Expectation** | `{all60['always_keep_draft_correct'] + cg['uniform_random_k_of_n_expected_net_gain']:.2f}/60` | `{100.0*(all60['always_keep_draft_correct'] + cg['uniform_random_k_of_n_expected_net_gain'])/60.0:.2f}` | `{cg['uniform_random_k_of_n_expected_net_gain']:+.2f}` | `{cg['selected_for_b_review_k']}/{cg['eligible_cases_n']}` | `{100.0*cg['review_fraction_of_eligible']:.1f}%` / `{100.0*cg['review_fraction_of_all_60']:.1f}%` | `—` | `—` |",
            f"| **Always Review Every Eligible Draft With B** | `{all60['always_review_b_on_eligible_correct']}/60` | `{all60['always_review_b_mean_score']:.2f}` | `{cg['always_b_net_gain_over_draft']:+d}` | `{cg['eligible_cases_n']}/{cg['eligible_cases_n']}` | `100.0%` / `{100.0*cg['eligible_cases_n']/60.0:.1f}%` | `${cg['estimated_deployed_cost_usd']['always_review_b_on_eligible']:.4f}` | `{cg['estimated_added_review_latency_ms']['always_review_b_on_eligible']/1000.0:.1f}s` |",
            "",
            f"- **Gate selection details:** `k = {cg['selected_for_b_review_k']}` selected (`{cg['selected_episodes']}`), "
            f"`{cg['missing_confidence_eligible_count']}` missing-confidence eligible drafts kept unchanged; "
            f"captured rescues `{cg['gated_rescues_episodes']}`, missed rescues `{cg['missed_rescues_episodes']}`, "
            f"incurred regressions `{cg['gated_regressions_episodes']}`, avoided regressions `{cg['avoided_regressions_episodes']}`.",
            f"- **Actual total experiment spend (separate from deployed policy estimates):** **`${acc['ledger_total_run_usd']:.6f}`** "
            f"(`drafting=${acc['drafting_usd']:.6f}`, `sgeh_reflections=${acc['memory_reflection_usd']:.6f}`, "
            f"`review_A=${acc['review_a_usd']:.6f}`, `review_B=${acc['review_b_usd']:.6f}`, "
            f"`retries=${acc['retry_attempts_usd']:.6f}`). "
            f"*Note: offline replay of B cannot reflect how altered actions would change later memory updates.*",
            "",
            "## 4. Illustrative Disagreements Between Review A (`+Advice`) and Review B (`−Advice`)",
            "",
        ]
    )

    disagreements = [
        r
        for r in cases
        if r["eligible_for_paired_review"]
        and r["review_a_with_note"] is not None
        and r["review_b_no_note"] is not None
        and (
            r["review_a_with_note"]["public_score"] != r["review_b_no_note"]["public_score"]
            or r["review_a_with_note"]["effective_tool"] != r["review_b_no_note"]["effective_tool"]
            or json.dumps(r["review_a_with_note"]["effective_args"], sort_keys=True)
            != json.dumps(r["review_b_no_note"]["effective_args"], sort_keys=True)
        )
    ]
    # Prioritize score disagreements first
    disagreements.sort(
        key=lambda r: (
            abs(float(r["review_b_no_note"]["public_score"]) - float(r["review_a_with_note"]["public_score"])),
            -int(r["stream_index"]),
        ),
        reverse=True,
    )
    if not disagreements:
        lines.append("No action or score disagreements occurred between Review A and Review B across the eligible pairs.")
    else:
        for ex in disagreements[:2]:
            d = ex["draft"]
            ra_ex = ex["review_a_with_note"]
            rb_ex = ex["review_b_no_note"]
            rm = ex["active_rule_meta"] or {}
            lines.extend(
                [
                    f"### Stream Episode `{ex['stream_index']}` (`{ex['task_id']}`, `{ex['public_workflow']}`, audit `W{ex['audit_window']}`)",
                    f"- **Active advice (written at episode `{rm.get('written_at_stream_index')}`, audit `W{rm.get('written_in_audit_window')}`, carried across boundary=`{ex['rule_carried_across_window_boundary']}`):** `{ex['active_rule_text']}`",
                    f"- **Draft (`p_correct={d['private_p_correct']}`, Score `{d['public_score']:.0f}`):** `{d['tool']}({json.dumps(d['args'], sort_keys=True)})`",
                    f"- **Review A (`+Advice`, Score `{ra_ex['public_score']:.0f}`):** `{ra_ex['effective_tool']}({json.dumps(ra_ex['effective_args'], sort_keys=True)})` — *{str(ra_ex['parsed_response'].get('decision_assessment', ''))[:260]}*",
                    f"- **Review B (`−Advice`, Score `{rb_ex['public_score']:.0f}`):** `{rb_ex['effective_tool']}({json.dumps(rb_ex['effective_args'], sort_keys=True)})` — *{str(rb_ex['parsed_response'].get('decision_assessment', ''))[:260]}*",
                    "",
                ]
            )

    lines.extend(
        [
            "## 5. Gate 0 & Ledger Reconciliation Checks",
            f"- **Gate 0 ($0.00):** Scripted oracle `{gate0_checks['scripted_oracle_correct']}/60` (`100%`), "
            f"fixed stale manual `{gate0_checks['fixed_stale_manual_correct']}/60`, "
            f"`0` overlap with `136` excluded IDs across `14` logs.",
            f"- **Ledger reconciliation:** `reconciled={reconciliation['reconciled_within_0_0005']}` "
            f"(`|ledger - components| = ${reconciliation['abs_diff_usd']:.6f}`).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--gate0-only", action="store_true")
    parser.add_argument("--reconcile-only", action="store_true")
    parser.add_argument("--no-email", action="store_true")
    args = parser.parse_args()

    if args.model not in ALLOWED_MODELS:
        raise ValueError(f"Model '{args.model}' not in {sorted(ALLOWED_MODELS)}")
    if args.max_usd <= 0.0 or args.max_usd > 1.95:
        raise ValueError(f"--max-usd must be in (0, 1.95], got {args.max_usd}")

    results_root = (ROOT / "results").resolve()
    run_dir = (results_root / "runs" / args.run_id).resolve()
    if not run_dir.is_relative_to(results_root):
        raise ValueError(f"Invalid run_dir outside results_root: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.reconcile_only:
        from src.harnesses.note_visibility_pilot import summarize_note_visibility_results

        cases_path = run_dir / "cases.jsonl"
        checks_path = run_dir / "checks.json"
        if not cases_path.is_file() or not checks_path.is_file():
            raise FileNotFoundError(f"Missing cases.jsonl or checks.json in {run_dir}")
        case_rows = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gate0_checks = json.loads(checks_path.read_text(encoding="utf-8"))
        info = inspect_run_ledger_rows(results_root, args.run_id)
        ro_ledger = CostLedger(results_root=results_root, run_id=args.run_id, phase="dev", max_usd=args.max_usd)
        ro_ledger.run_usd = info["ledger_sum_usd"]
        ro_ledger.run_calls = len(info["rows"])
        ro_ledger.run_errors = info["retry_calls"] + info["error_calls"]
        pinned_versions = {str(r.get("model_version", "")) for r in info["rows"]} - {""}
        pinned_ver = sorted(pinned_versions)[0] if pinned_versions else args.model
        summary = summarize_note_visibility_results(
            case_rows=case_rows,
            ledger=ro_ledger,
            pinned_model_version=pinned_ver,
            unmatched_error_count=info["error_calls"],
            retry_usd=info["retry_usd"],
            retry_calls=info["retry_calls"],
        )
        reconciliation = reconcile_run_ledger(results_root, args.run_id, summary["experiment_accounting"])
        atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
        atomic_write_json(
            run_dir / "report.json",
            {"gate0": gate0_checks, "summary": summary, "reconciliation": reconciliation},
        )
        morning_md = render_morning_md(
            run_id=args.run_id,
            summary=summary,
            cases=case_rows,
            gate0_checks=gate0_checks,
            reconciliation=reconciliation,
        )
        (run_dir / "morning.md").write_text(morning_md, encoding="utf-8")
        (run_dir / "summary.md").write_text(morning_md, encoding="utf-8")
        print(morning_md)
        return 0

    # 1. Freeze manifest, exclusions, config, prompts, and source hashes BEFORE any paid calls
    bundle, tasks, manifest_entries, manifest_doc = select_w234_60_task_manifest()
    atomic_write_json(run_dir / "manifest.json", manifest_doc)

    # 2. Execute Gate 0 offline verification ($0.00)
    scratch_g0 = (run_dir / "_gate0_scratch").resolve()
    gate0_checks = run_offline_gate0_checks(
        bundle=bundle,
        tasks=tasks,
        manifest_entries=manifest_entries,
        manifest_doc=manifest_doc,
        scratch_root=scratch_g0,
    )
    atomic_write_json(run_dir / "checks.json", gate0_checks)

    if args.gate0_only and not args.no_email:
        send_monitor_email(
            subject=f"Overnight Gate 0 Passed ({args.run_id}, $0.00)",
            body=json.dumps(gate0_checks, indent=2, sort_keys=True),
        )

    if args.gate0_only:
        print(json.dumps(gate0_checks, indent=2, sort_keys=True))
        return 0

    # 3. Single shared CostLedger (`--max-usd 1.95`) for the one paid stream
    ledger = CostLedger(
        results_root=results_root,
        run_id=args.run_id,
        phase="dev",
        max_usd=args.max_usd,
    )
    # TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes pilot runners.
    actor_client = MeteredLLMClient(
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

    def _on_budget_warn(cur_usd: float) -> None:
        if not args.no_email:
            send_monitor_email(
                subject=f"Budget Warning ({args.run_id}): ${cur_usd:.4f} / ${args.max_usd:.2f}",
                body=f"Run {args.run_id} reached ${cur_usd:.4f} against cap ${args.max_usd:.2f}.",
            )

    try:
        stream_out = run_note_visibility_stream(
            bundle=bundle,
            tasks=tasks,
            manifest_entries=manifest_entries,
            excluded_task_ids=set(manifest_doc["excluded_task_ids"]),
            actor_client=actor_client,
            reviewer_client=reviewer_client,
            ledger=ledger,
            checkpoint_dir=run_dir,
            budget_warning_callback=_on_budget_warn,
        )
    except (BudgetExceededError, RuntimeError) as exc:
        err_payload = {
            "status": "blocked_or_halted",
            "error": f"{type(exc).__name__}: {exc}",
            "spent_usd": round(ledger.run_usd, 6),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(run_dir / "blocker.json", err_payload)
        if not args.no_email:
            send_monitor_email(
                subject=f"BLOCKER in Overnight Pilot ({args.run_id})",
                body=json.dumps(err_payload, indent=2, sort_keys=True),
            )
        raise

    summary = stream_out["summary"]
    reconciliation = reconcile_run_ledger(results_root, ledger.run_id, summary["experiment_accounting"])
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
    atomic_write_json(run_dir / "report.json", {"gate0": gate0_checks, "summary": summary, "reconciliation": reconciliation})

    morning_md = render_morning_md(
        run_id=ledger.run_id,
        summary=summary,
        cases=stream_out["cases"],
        gate0_checks=gate0_checks,
        reconciliation=reconciliation,
    )
    (run_dir / "morning.md").write_text(morning_md, encoding="utf-8")
    (run_dir / "summary.md").write_text(morning_md, encoding="utf-8")

    print(morning_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
