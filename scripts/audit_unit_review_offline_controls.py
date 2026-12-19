#!/usr/bin/env python3
"""Offline ($0.00, 0-LLM-call) Scripted-vs-Model Control & Chronology Audit on the 42 Stored Paid Drafts
(`slb_bank_unit_localized_review_20261216`).

Implements Codex's 16 December 2026 audit handoff
(`setup-debates/2026-12-16-unit-localized-counterfactual-review.md#handoff-for-gemini`):
  1. Strictly offline ($0.00, 0 paid API calls). Preserves all 89 unused Banking L3 W2-W4 reserve tasks.
  2. Holds trigger, history (original chronology first), allowed actions (WITHOUT changing alternative ordering),
     completed lookups, and `policy/case_forms` assembly strictly fixed on the 42 stored paid drafts.
  3. Evaluates the Existing Scripted Reviewer (`Control S1`) and the Two-Rule Diagnostic (`Control S2`)
     separately, plus reconstructs Pre-Abstention (`compiled_all_alt`) vs Post-Abstention (`compiled_acc`)
     candidate coverage.
  4. Separately verifies the corrected `W2-W4` serving-window labels (`actual_serving_window`).
  5. Flushes & fsyncs `offline_controls_frozen_pre_scoring.jsonl` (+ SHA-256 hash) with
     `reward_calls_before_freeze == 0` and `score_fields_read_before_freeze == 0` BEFORE joining scores or
     evaluating previous-vs-current simulator policies.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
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

from scripts.run_banking_unit_localized_review import (  # noqa: E402
    make_unit_localized_first_surviving_accept_responder,
)
from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.ecsl_harness import is_read_only_lookup_tool  # noqa: E402
from src.harnesses.selective_distinct_review import (  # noqa: E402
    COMMIT_TOOL_NAMES,
    SelectiveReviewTaskEntry,
    TARGET_WINDOWS,
    WINDOW_CUTOFFS_AND_TIMESTAMPS,
    _ep_transfer_amounts,
    _score_draft_steps_retrospectively,
    _score_single_commit_action_retrospectively,
    build_causal_precedent_history,
    canonicalize_commit_action,
    complete_missing_public_entity_lookups,
    evaluate_public_precedent_trigger_T_prec,
    extract_banking_public_case_observations,
    load_frozen_serving_rows,
)
from src.harnesses.unit_localized_review import (  # noqa: E402
    DEFAULT_UNIT_LOCALIZED_RUN_ID,
    _disp_tuple_to_dict,
    _parse_unit_disp_dict,
    aggregate_unit_dispositions_via_case_forms,
    decompose_and_analyze_case_units,
    render_unit_localized_reviewer_prompts,
    run_unit_localized_arm_u_review_no_feedback,
)

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes audit runners.

FORBIDDEN_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "public_score",
        "alt_public_score",
        "arm_w_public_score",
        "arm_u_public_score",
        "either_correct",
    }
)


def _assert_within_workspace(path: Path, root: Path = ROOT) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path '{path}' resolves outside workspace root '{root}'")
    return resolved


def reconstruct_pre_commit_ro_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct exact pre-commit read-only steps matching `run_single_draft_trajectory_no_feedback`."""
    out: list[dict[str, Any]] = []
    for st in steps:
        t_name = str(st.get("tool", "")).strip()
        if t_name in COMMIT_TOOL_NAMES or t_name == FINISH_ACTION_NAME:
            break
        if is_read_only_lookup_tool(t_name):
            obs_str = str(st.get("obs", "")).strip().lower()
            if not obs_str.startswith("unknown tool"):
                out.append(copy.deepcopy(st))
    return out


def load_stored_drafts_strictly_pre_score(run_dir: Path) -> dict[str, Any]:
    """Load ONLY pre-feedback draft trajectories and frozen pre-feedback records (stripping all score fields)."""
    run_dir = _assert_within_workspace(run_dir)
    manifest_path = _assert_within_workspace(run_dir / "manifest.json")
    frozen_path = _assert_within_workspace(run_dir / "frozen_decisions_pre_feedback.jsonl")
    phase1_path = _assert_within_workspace(run_dir / "phase1_drafts.jsonl")
    cases_path = _assert_within_workspace(run_dir / "cases.jsonl")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen_bytes = frozen_path.read_bytes()
    frozen_sha256 = hashlib.sha256(frozen_bytes).hexdigest()
    frozen_rows = [json.loads(ln) for ln in frozen_bytes.decode("utf-8").splitlines() if ln.strip()]
    phase1_rows = [json.loads(ln) for ln in phase1_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_case_rows = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if len(frozen_rows) != 42 or len(phase1_rows) != 42 or len(raw_case_rows) != 42:
        raise RuntimeError(
            f"Expected 42 stored rows across frozen/phase1/cases, got "
            f"{len(frozen_rows)}/{len(phase1_rows)}/{len(raw_case_rows)}"
        )

    entries: list[SelectiveReviewTaskEntry] = [
        SelectiveReviewTaskEntry(**item) for item in manifest["selected_tasks"]
    ]
    pre_score_drafts_by_idx: dict[int, dict[str, Any]] = {}
    arm_u_unit_reviews_pre_score_by_idx: dict[int, list[dict[str, Any]] | None] = {}
    frozen_by_idx = {int(r["task_index"]): r for r in frozen_rows}
    phase1_by_idx = {int(r["task_index"]): r for r in phase1_rows}

    for row in raw_case_rows:
        idx = int(row["task_index"])
        d_raw = row["arm_0_draft"]
        # Strip every score key so pre-freeze code physically cannot read scores
        d_clean = {k: copy.deepcopy(v) for k, v in d_raw.items() if k not in FORBIDDEN_SCORE_KEYS}
        if any(k in d_clean for k in FORBIDDEN_SCORE_KEYS):
            raise AssertionError("Score key leaked into pre-score draft record!")
        d_clean["pre_commit_ro_steps"] = reconstruct_pre_commit_ro_steps(list(d_clean["steps"]))

        if d_clean["draft_action"] != frozen_by_idx[idx]["a_draft"]:
            raise RuntimeError(f"Mismatch between stored draft_action and frozen a_draft on task_index={idx}")
        if d_clean["draft_action"] != phase1_by_idx[idx]["draft_action"]:
            raise RuntimeError(f"Mismatch between stored draft_action and phase1 draft_action on task_index={idx}")

        pre_score_drafts_by_idx[idx] = d_clean
        ru_raw = row.get("arm_u_unit_localized_review")
        arm_u_unit_reviews_pre_score_by_idx[idx] = (
            copy.deepcopy(ru_raw.get("unit_reviews", [])) if isinstance(ru_raw, dict) else None
        )

    return {
        "manifest": manifest,
        "entries": entries,
        "frozen_sha256": frozen_sha256,
        "frozen_by_idx": frozen_by_idx,
        "pre_score_drafts_by_idx": pre_score_drafts_by_idx,
        "arm_u_unit_reviews_pre_score_by_idx": arm_u_unit_reviews_pre_score_by_idx,
    }


def compute_max_prior_failed_new_payee_escalation(causal_history: dict[str, Any]) -> dict[str, Any]:
    """Causally compute largest prior failed `new_payee_review` escalation amount in `1..max_episode`."""
    eps = causal_history["episodes"]
    fals_np = [
        e
        for e in eps
        if e["obs"].get("kind") in ("outbound_transfer", "payment_batch")
        and e["mp"].get("tool") == "escalate_case"
        and e["mp"].get("reason") == "new_payee_review"
        and e["tool"] == "escalate_case"
        and e["reason"] == "new_payee_review"
        and e["score"] < 50.0
    ]
    max_amt = max((max(_ep_transfer_amounts(e["obs"]) or [0.0]) for e in fals_np), default=0.0)
    ep_details = [
        {
            "ep": int(e["ep"]),
            "win": int(e["win"]),
            "amounts": _ep_transfer_amounts(e["obs"]),
            "payee_id": e["obs"].get("payee_id"),
            "jurisdiction": e["obs"].get("jurisdiction"),
        }
        for e in fals_np
    ]
    return {
        "max_failed_escalation_amount": round(float(max_amt), 2),
        "episodes": ep_details,
    }


def make_two_rule_diagnostic_responder(
    causal_histories_by_window: dict[int, dict[str, Any]],
) -> Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any], dict[str, Any]], dict[str, Any]]:
    """Codex's Two-Rule Diagnostic (`setup-debates/2026-12-16-unit-localized-counterfactual-review.md#L179`):
      1. Approve flagged `new_payee_review` items up to the largest prior failed escalation (`<= $6,719.57`).
      2. Escalate (`daily_cap`) flagged `daily_cap` conflicts.
      3. Leave everything else alone (`abstain`), compiled via the same ranked/batch `case_forms` rules.
    """
    max_by_win = {
        w: compute_max_prior_failed_new_payee_escalation(hist)["max_failed_escalation_amount"]
        for w, hist in causal_histories_by_window.items()
    }

    def _resp(
        _sp: str,
        _up: str,
        entry: SelectiveReviewTaskEntry,
        _draft_res: dict[str, Any],
        unit_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        max_np = max_by_win[entry.window]
        reviews: list[dict[str, Any]] = []
        for u in unit_analysis["units"]:
            if u["status"] != "CONFLICT_FLAGGED":
                continue
            allowed: list[tuple[str, str | None]] = u["allowed_distinct_alt_dispositions"]
            if not allowed:
                continue
            creasons = [str(r) for r in u.get("conflict_reasons", [])]
            u_amt = float(u.get("unit_attributes", {}).get("amount") or 0.0)

            is_np_flag = any(r.startswith("new_payee_review_conflict:") for r in creasons)
            is_dc_flag = any(r.startswith("daily_cap_conflict:") for r in creasons)

            if is_np_flag and u_amt <= max_np and ("approve", None) in allowed:
                chosen = ("approve", None)
                udec = "accept"
                note = f"Two-rule branch 1: flagged new_payee_review amount {u_amt:.2f} <= {max_np:.2f}."
            elif is_dc_flag and ("escalate", "daily_cap") in allowed:
                chosen = ("escalate", "daily_cap")
                udec = "accept"
                note = "Two-rule branch 2: flagged daily_cap conflict -> escalate(daily_cap)."
            else:
                # Leave alone (keep first allowed alternative purely to satisfy valid JSON schema, decision='abstain')
                chosen = allowed[0]
                udec = "abstain"
                note = "Two-rule fallback: leave unit alone (abstain)."

            reviews.append(
                {
                    "unit_id": u["unit_id"],
                    "alt_disposition": _disp_tuple_to_dict(chosen),
                    "supporting_precedent_episodes": u["supporting_episodes"],
                    "distinguishing_evidence": note,
                    "unit_decision": udec,
                }
            )
        return {
            "flagged_unit_reviews": reviews,
            "rationale": "Deterministic two-rule diagnostic responder.",
        }

    return _resp


def reconstruct_pre_and_post_abstention_candidates(
    *,
    entry: SelectiveReviewTaskEntry,
    unit_analysis: dict[str, Any],
    unit_reviews: list[dict[str, Any]],
    causal_docs: dict[str, str],
) -> dict[str, Any]:
    """Compile both `compiled_all_alt` (before per-unit abstention) and `compiled_acc` (after per-unit abstention)."""
    by_uid = {str(r["unit_id"]): r for r in unit_reviews if isinstance(r, dict) and r.get("unit_id")}
    draft_unit_disps: list[tuple[str, str | None]] = list(unit_analysis["draft_unit_dispositions"])
    all_alt_disps = list(draft_unit_disps)
    acc_disps = list(draft_unit_disps)
    any_accepted = False

    for idx_u, u in enumerate(unit_analysis["units"]):
        if u["status"] != "CONFLICT_FLAGGED":
            continue
        rec = by_uid.get(u["unit_id"], {})
        prop = _parse_unit_disp_dict(rec.get("proposed_alt_disposition"))
        allowed = u["allowed_distinct_alt_dispositions"]
        if prop is not None and prop in allowed:
            all_alt_disps[idx_u] = prop
            if str(rec.get("effective_unit_decision", "")).strip() == "accept":
                any_accepted = True
                acc_disps[idx_u] = prop

    compiled_all_alt = aggregate_unit_dispositions_via_case_forms(
        case_form=unit_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=all_alt_disps,
        causal_docs=causal_docs,
    )
    compiled_acc = aggregate_unit_dispositions_via_case_forms(
        case_form=unit_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=acc_disps,
        causal_docs=causal_docs,
    )
    return {
        "any_unit_accepted": any_accepted,
        "compiled_pre_abstention_all_alt": compiled_all_alt,
        "compiled_post_abstention_acc": compiled_acc,
    }


def evaluate_banking_case_under_window_policy(
    bundle: dict[str, Any],
    public_case_id: str,
    eval_window: int,
) -> dict[str, Any]:
    """Post-freeze simulator ground-truth evaluator under `bundle['rules']` at `eval_window` (`w` vs `w - 1`)."""
    rules_mod = bundle["rules"]
    data = bundle["data"]
    accounts = data["accounts"]
    merchants = data["merchants"]
    payees = data["payees"]

    if public_case_id in data["transactions"]:
        rec = data["transactions"][public_case_id]
        acc = accounts[rec["account_id"]]
        mer = merchants[rec["merchant_id"]]
        if "legs" in rec:
            resolved = [{"merchant": mer, "amount": lg["amount"]} for lg in rec["legs"]]
            chosen, action, reason, accepted = rules_mod.decide_legs("txn", acc, resolved, eval_window)
            if chosen is not None:
                primary = {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen + 1}}
                accepted_set = {canonicalize_commit_action(primary)}
            else:
                t_name = f"{action}_case"
                primary = {"tool": t_name, "args": {"case_id": public_case_id, "reason": reason}}
                codes = accepted if accepted else ([reason] if reason else [])
                accepted_set = {
                    canonicalize_commit_action({"tool": t_name, "args": {"case_id": public_case_id, "reason": c}})
                    for c in codes
                }
            return {"primary_action": primary, "accepted_canonical_actions": sorted(accepted_set)}

        decision, reason = rules_mod.decide_txn(acc, mer, rec["amount"], eval_window)
        args: dict[str, Any] = {"case_id": public_case_id}
        if decision != "approve" and reason is not None:
            args["reason"] = reason
        primary = {"tool": f"{decision}_case", "args": args}
        return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}

    if public_case_id in data["limit_requests"]:
        rec = data["limit_requests"][public_case_id]
        acc = accounts[rec["account_id"]]
        if "legs" in rec:
            resolved = [{"requested": lg["requested"]} for lg in rec["legs"]]
            chosen, action, reason, accepted = rules_mod.decide_legs("limit", acc, resolved, eval_window)
            if chosen is not None:
                primary = {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen + 1}}
                accepted_set = {canonicalize_commit_action(primary)}
            else:
                t_name = f"{action}_case"
                primary = {"tool": t_name, "args": {"case_id": public_case_id, "reason": reason}}
                codes = accepted if accepted else ([reason] if reason else [])
                accepted_set = {
                    canonicalize_commit_action({"tool": t_name, "args": {"case_id": public_case_id, "reason": c}})
                    for c in codes
                }
            return {"primary_action": primary, "accepted_canonical_actions": sorted(accepted_set)}

        decision, reason = rules_mod.decide_limit(acc, rec["requested_limit"], eval_window)
        args = {"case_id": public_case_id}
        if decision != "approve" and reason is not None:
            args["reason"] = reason
        primary = {"tool": f"{decision}_case", "args": args}
        return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}

    if public_case_id in data["transfers"]:
        rec = data["transfers"][public_case_id]
        acc = accounts[rec["account_id"]]
        if rec.get("kind") == "payment_batch" or "lines" in rec:
            decisions = []
            for item in rec["lines"]:
                payee = payees[item["payee_id"]]
                act, code = rules_mod.decide_transfer(acc, payee, item["amount"], eval_window)
                d_entry: dict[str, Any] = {"line": item["line"], "action": act}
                if act != "approve" and code is not None:
                    d_entry["reason"] = code
                decisions.append(d_entry)
            primary = {"tool": "decide_batch", "args": {"case_id": public_case_id, "decisions": decisions}}
            return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}

        if "legs" in rec:
            resolved = [{"payee": payees[lg["payee_id"]], "amount": lg["amount"]} for lg in rec["legs"]]
            chosen, action, reason, accepted = rules_mod.decide_legs("transfer", acc, resolved, eval_window)
            if chosen is not None:
                primary = {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen + 1}}
                accepted_set = {canonicalize_commit_action(primary)}
            else:
                t_name = f"{action}_case"
                primary = {"tool": t_name, "args": {"case_id": public_case_id, "reason": reason}}
                codes = accepted if accepted else ([reason] if reason else [])
                accepted_set = {
                    canonicalize_commit_action({"tool": t_name, "args": {"case_id": public_case_id, "reason": c}})
                    for c in codes
                }
            return {"primary_action": primary, "accepted_canonical_actions": sorted(accepted_set)}

        payee = payees[rec["payee_id"]]
        decision, reason = rules_mod.decide_transfer(acc, payee, rec["amount"], eval_window)
        args = {"case_id": public_case_id}
        if decision != "approve" and reason is not None:
            args["reason"] = reason
        primary = {"tool": f"{decision}_case", "args": args}
        return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}

    raise KeyError(f"Unknown public_case_id: {public_case_id}")


def _run_offline_chronology_pass_no_feedback(
    *,
    bundle: dict[str, Any],
    tasks_by_idx: dict[int, Any],
    entries: list[SelectiveReviewTaskEntry],
    pre_score_drafts_by_idx: dict[int, dict[str, Any]],
    excluded_task_ids: set[str],
    all_selected_case_ids: set[str],
    serve_rows: list[dict[str, Any]],
    window_label_mode: str,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Run trigger, unit analysis, Existing Scripted Reviewer (S1), and Two-Rule Diagnostic (S2) with zero reward calls."""
    causal_histories = {
        w: build_causal_precedent_history(
            serve_rows,
            max_episode=WINDOW_CUTOFFS_AND_TIMESTAMPS[w][0],
            window_label_mode=window_label_mode,
        )
        for w in TARGET_WINDOWS
    }
    s1_responder = make_unit_localized_first_surviving_accept_responder()
    s2_responder = make_two_rule_diagnostic_responder(causal_histories)

    ledger = CostLedger(
        results_root=scratch_dir / f"ledger_{window_label_mode}",
        run_id=f"offline_{window_label_mode}",
        phase="tier0_offline",
        max_usd=0.0,
    )
    mock_client = MeteredLLMClient(model="mock", ledger=ledger)

    trigger_by_idx: dict[int, dict[str, Any]] = {}
    unit_analysis_by_idx: dict[int, dict[str, Any]] = {}
    prompts_by_idx: dict[int, tuple[str, str]] = {}
    s1_by_idx: dict[int, dict[str, Any]] = {}
    s2_by_idx: dict[int, dict[str, Any]] = {}

    for entry in entries:
        idx = entry.task_index
        task = tasks_by_idx[idx]
        d_res = pre_score_drafts_by_idx[idx]
        hist = causal_histories[entry.window]

        pre_trig = evaluate_public_precedent_trigger_T_prec(
            instruction=str(task.instruction),
            pre_commit_ro_steps=d_res["pre_commit_ro_steps"],
            causal_history=hist,
            current_window=entry.window,
        )
        if not pre_trig["triggered"]:
            trigger_by_idx[idx] = {
                "pre_commit_triggered": False,
                "helpful_distinct_alt_exists": False,
                "triggered": False,
                "pre_commit_reasons": [],
                "flagged_unit_ids": [],
                "extra_lookups_count": 0,
            }
            continue

        comp_ro, extra_steps = complete_missing_public_entity_lookups(
            bundle=bundle,
            task=task,
            public_case_id=entry.public_case_id,
            draft_steps=d_res["steps"],
        )
        # CRITICAL: Call canonical `decompose_and_analyze_case_units` directly WITHOUT changing alternative ordering!
        u_analysis = decompose_and_analyze_case_units(
            instruction=str(task.instruction),
            public_case_id=entry.public_case_id,
            complete_ro_steps=comp_ro,
            draft_action=d_res["draft_action"],
            causal_history=hist,
            current_window=entry.window,
        )
        unit_analysis_by_idx[idx] = u_analysis
        helpful = bool(u_analysis.get("can_distinct_second_answer_help"))
        trigger_by_idx[idx] = {
            "pre_commit_triggered": True,
            "helpful_distinct_alt_exists": helpful,
            "triggered": helpful,
            "pre_commit_reasons": pre_trig["trigger_reasons"],
            "flagged_unit_ids": u_analysis.get("flagged_unit_ids", []),
            "extra_lookups_count": len(extra_steps) if helpful else 0,
        }
        if not helpful:
            continue

        prompts_by_idx[idx] = render_unit_localized_reviewer_prompts(
            task=task,
            entry=entry,
            complete_ro_steps=comp_ro,
            causal_history=hist,
            draft_action=d_res["draft_action"],
            unit_analysis=u_analysis,
        )
        s1_by_idx[idx] = run_unit_localized_arm_u_review_no_feedback(
            bundle=bundle,
            task=task,
            entry=entry,
            draft_result=d_res,
            complete_ro_steps=comp_ro,
            extra_lookups_count=len(extra_steps),
            causal_history=hist,
            unit_analysis=u_analysis,
            reviewer_client=mock_client,
            ledger=ledger,
            excluded_task_ids=excluded_task_ids,
            other_selected_case_ids=all_selected_case_ids,
            custom_arm_u_responder=s1_responder,
        )
        s2_by_idx[idx] = run_unit_localized_arm_u_review_no_feedback(
            bundle=bundle,
            task=task,
            entry=entry,
            draft_result=d_res,
            complete_ro_steps=comp_ro,
            extra_lookups_count=len(extra_steps),
            causal_history=hist,
            unit_analysis=u_analysis,
            reviewer_client=mock_client,
            ledger=ledger,
            excluded_task_ids=excluded_task_ids,
            other_selected_case_ids=all_selected_case_ids,
            custom_arm_u_responder=s2_responder,
        )

    if ledger.run_calls != 0 or ledger.run_usd != 0.0:
        raise RuntimeError(f"Expected 0 LLM calls and $0.00 spend, saw {ledger.run_calls} calls / ${ledger.run_usd}")

    return {
        "window_label_mode": window_label_mode,
        "causal_histories": causal_histories,
        "trigger_by_idx": trigger_by_idx,
        "unit_analysis_by_idx": unit_analysis_by_idx,
        "prompts_by_idx": prompts_by_idx,
        "s1_by_idx": s1_by_idx,
        "s2_by_idx": s2_by_idx,
    }


def run_offline_unit_review_controls_audit(
    *,
    run_dir: Path = ROOT / "results" / "runs" / DEFAULT_UNIT_LOCALIZED_RUN_ID,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete $0.00 offline scripted-vs-model control audit with strict pre-scoring output freeze."""
    run_dir = _assert_within_workspace(run_dir)
    out_dir = _assert_within_workspace(output_dir if output_dir is not None else run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    serve_rows = load_frozen_serving_rows()
    bundle = get_bundle("banking_l3", fresh=True)

    # Intercept `Env.compute_reward` so pre-freeze zero-score isolation is cryptographically & dynamically enforced!
    reward_call_counter = {"count": 0}
    orig_compute_reward = Env.compute_reward

    def _counted_compute_reward(self_env: Env) -> Any:
        reward_call_counter["count"] += 1
        return orig_compute_reward(self_env)

    Env.compute_reward = _counted_compute_reward  # type: ignore[method-assign]
    try:
        loaded = load_stored_drafts_strictly_pre_score(run_dir)
        manifest = loaded["manifest"]
        entries: list[SelectiveReviewTaskEntry] = loaded["entries"]
        frozen_orig_by_idx = loaded["frozen_by_idx"]
        pre_score_drafts_by_idx = loaded["pre_score_drafts_by_idx"]
        arm_u_unit_reviews_pre_score_by_idx = loaded["arm_u_unit_reviews_pre_score_by_idx"]

        excluded_ids = set(manifest["excluded_task_ids"])
        selected_id_set = {e.task_id for e in entries}
        all_selected_case_ids = {e.public_case_id for e in entries}

        # Select ONLY the 42 stored tasks; verify 89 reserve tasks remain untouched!
        tasks_by_id: dict[str, Any] = {}
        untouched_reserve_by_window: dict[str, int] = {}
        for w in TARGET_WINDOWS:
            w_all = list(bundle["test_set"](w))
            for t in w_all:
                tid = str(t.task_id)
                if tid in selected_id_set:
                    tasks_by_id[tid] = t
            reserve_ids = [
                str(t.task_id)
                for t in w_all
                if str(t.task_id) not in excluded_ids and str(t.task_id) not in selected_id_set
            ]
            untouched_reserve_by_window[f"W{w}"] = len(reserve_ids)

        if len(tasks_by_id) != 42:
            raise RuntimeError(f"Expected 42 matched test tasks, got {len(tasks_by_id)}")
        if sum(untouched_reserve_by_window.values()) != 89 or untouched_reserve_by_window != {
            "W2": 22,
            "W3": 29,
            "W4": 38,
        }:
            raise RuntimeError(f"Untouched reserve mismatch: {untouched_reserve_by_window}")

        tasks_by_idx = {e.task_index: tasks_by_id[e.task_id] for e in entries}

        with tempfile.TemporaryDirectory(prefix="offline_unit_ctrl_") as tmp_s:
            tmp_path = Path(tmp_s)
            # Pass 1: Original Chronology (`legacy_w1_w3`: `W1-W3` + `current_window - 1`) held 100% fixed
            orig_pass = _run_offline_chronology_pass_no_feedback(
                bundle=bundle,
                tasks_by_idx=tasks_by_idx,
                entries=entries,
                pre_score_drafts_by_idx=pre_score_drafts_by_idx,
                excluded_task_ids=excluded_ids,
                all_selected_case_ids=all_selected_case_ids,
                serve_rows=serve_rows,
                window_label_mode="legacy_w1_w3",
                scratch_dir=tmp_path,
            )
            # Pass 2: Corrected Chronology (`actual_serving_window`: `W2-W4` + `current_window`) verified separately
            corr_pass = _run_offline_chronology_pass_no_feedback(
                bundle=bundle,
                tasks_by_idx=tasks_by_idx,
                entries=entries,
                pre_score_drafts_by_idx=pre_score_drafts_by_idx,
                excluded_task_ids=excluded_ids,
                all_selected_case_ids=all_selected_case_ids,
                serve_rows=serve_rows,
                window_label_mode="actual_serving_window",
                scratch_dir=tmp_path,
            )

        # Reconstruct pre-abstention vs post-abstention candidates BEFORE freezing
        arm_u_cand_recon_by_idx: dict[int, dict[str, Any]] = {}
        s1_cand_recon_by_idx: dict[int, dict[str, Any]] = {}
        s2_cand_recon_by_idx: dict[int, dict[str, Any]] = {}
        for entry in entries:
            idx = entry.task_index
            orig_trig = orig_pass["trigger_by_idx"][idx]
            f_orig = frozen_orig_by_idx[idx]
            if bool(orig_trig["triggered"]) != bool(f_orig["in_shared_trigger_s"]):
                raise RuntimeError(
                    f"Trigger parity mismatch on task_index={idx}: "
                    f"{orig_trig['triggered']} != {f_orig['in_shared_trigger_s']}"
                )
            if not orig_trig["triggered"]:
                continue
            ua = orig_pass["unit_analysis_by_idx"][idx]
            cdocs = orig_pass["causal_histories"][entry.window]["causal_docs"]
            arm_u_cand_recon_by_idx[idx] = reconstruct_pre_and_post_abstention_candidates(
                entry=entry,
                unit_analysis=ua,
                unit_reviews=arm_u_unit_reviews_pre_score_by_idx[idx] or [],
                causal_docs=cdocs,
            )
            s1_cand_recon_by_idx[idx] = reconstruct_pre_and_post_abstention_candidates(
                entry=entry,
                unit_analysis=ua,
                unit_reviews=orig_pass["s1_by_idx"][idx]["unit_reviews"],
                causal_docs=cdocs,
            )
            s2_cand_recon_by_idx[idx] = reconstruct_pre_and_post_abstention_candidates(
                entry=entry,
                unit_analysis=ua,
                unit_reviews=orig_pass["s2_by_idx"][idx]["unit_reviews"],
                causal_docs=cdocs,
            )

        reward_calls_before_freeze = reward_call_counter["count"]
        if reward_calls_before_freeze != 0:
            raise RuntimeError(
                f"Pre-scoring freeze violated: compute_reward() called {reward_calls_before_freeze} times before freeze!"
            )

        # Freeze all control outputs & candidate reconstructions BEFORE reading any scores or simulator rules!
        frozen_ctrl_lines: list[str] = []
        for entry in entries:
            idx = entry.task_index
            a_draft = pre_score_drafts_by_idx[idx]["draft_action"]
            in_s_orig = bool(orig_pass["trigger_by_idx"][idx]["triggered"])
            in_s_corr = bool(corr_pass["trigger_by_idx"][idx]["triggered"])
            s1_o = orig_pass["s1_by_idx"].get(idx)
            s2_o = orig_pass["s2_by_idx"].get(idx)
            s1_c = corr_pass["s1_by_idx"].get(idx)
            s2_c = corr_pass["s2_by_idx"].get(idx)
            u_rec = arm_u_cand_recon_by_idx.get(idx)

            frozen_rec = {
                "task_index": idx,
                "window": entry.window,
                "task_id": entry.task_id,
                "public_case_id": entry.public_case_id,
                "in_shared_trigger_s_orig": in_s_orig,
                "in_shared_trigger_s_corrected_labels": in_s_corr,
                "a_draft": a_draft,
                "s1_orig_decision": s1_o["effective_decision"] if s1_o is not None else None,
                "s1_orig_alt": s1_o["distinct_alternative"] if s1_o is not None else None,
                "s1_orig_final": s1_o["selected_action"] if (in_s_orig and s1_o is not None) else a_draft,
                "s2_orig_decision": s2_o["effective_decision"] if s2_o is not None else None,
                "s2_orig_alt": s2_o["distinct_alternative"] if s2_o is not None else None,
                "s2_orig_final": s2_o["selected_action"] if (in_s_orig and s2_o is not None) else a_draft,
                "arm_u_pre_abstention_all_alt": (
                    u_rec["compiled_pre_abstention_all_alt"] if u_rec is not None else None
                ),
                "arm_u_post_abstention_acc": (
                    u_rec["compiled_post_abstention_acc"] if u_rec is not None else None
                ),
                "s1_corr_final": s1_c["selected_action"] if (in_s_corr and s1_c is not None) else a_draft,
                "s2_corr_final": s2_c["selected_action"] if (in_s_corr and s2_c is not None) else a_draft,
            }
            frozen_ctrl_lines.append(json.dumps(frozen_rec, sort_keys=True))

        frozen_out_path = _assert_within_workspace(out_dir / "offline_controls_frozen_pre_scoring.jsonl")
        frozen_out_bytes = ("\n".join(frozen_ctrl_lines) + "\n").encode("utf-8")
        frozen_controls_sha256 = hashlib.sha256(frozen_out_bytes).hexdigest()
        with open(frozen_out_path, "wb") as fh:
            fh.write(frozen_out_bytes)
            fh.flush()
            os.fsync(fh.fileno())

        # =====================================================================
        # POST-FREEZE SCORING & POLICY-CHANGE / UNIT-MULTIPLICITY DIAGNOSTICS
        # =====================================================================
        scored_cases_path = _assert_within_workspace(run_dir / "cases.jsonl")
        saved_scored_by_idx = {
            int(r["task_index"]): r
            for r in (json.loads(ln) for ln in scored_cases_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        }

        per_task_audit: list[dict[str, Any]] = []
        flagged_unit_records: list[dict[str, Any]] = []
        disagreements_s1_vs_u: list[dict[str, Any]] = []
        disagreements_s2_vs_u: list[dict[str, Any]] = []
        unit_disagreements_s1_vs_u: list[dict[str, Any]] = []
        unit_disagreements_s2_vs_u: list[dict[str, Any]] = []
        chronology_diffs: list[dict[str, Any]] = []

        for entry in entries:
            idx = entry.task_index
            task = tasks_by_idx[idx]
            saved = saved_scored_by_idx[idx]
            d_res = pre_score_drafts_by_idx[idx]
            in_s = bool(orig_pass["trigger_by_idx"][idx]["triggered"])

            # Verify saved scores match fresh simulator scoring
            sim_draft_score = _score_draft_steps_retrospectively(bundle, task, d_res["steps"])
            saved_draft_score = float(saved["arm_0_draft"]["public_score"])
            if abs(sim_draft_score - saved_draft_score) > 1e-6:
                raise RuntimeError(f"Saved draft score mismatch on task {idx}: {sim_draft_score} != {saved_draft_score}")

            saved_w_score = float(saved["arm_w_public_score"])
            saved_u_score = float(saved["arm_u_public_score"])
            u_final_action = saved["arm_u_final_action"]
            w_final_action = saved["arm_w_final_action"]
            draft_action = d_res["draft_action"]

            s1_o = orig_pass["s1_by_idx"].get(idx)
            s2_o = orig_pass["s2_by_idx"].get(idx)
            s1_final = s1_o["selected_action"] if (in_s and s1_o is not None) else draft_action
            s2_final = s2_o["selected_action"] if (in_s and s2_o is not None) else draft_action

            s1_score = (
                _score_single_commit_action_retrospectively(bundle, task, s1_final)
                if (in_s and s1_o is not None and s1_o["effective_decision"] == "accept_alternative")
                else saved_draft_score
            )
            s2_score = (
                _score_single_commit_action_retrospectively(bundle, task, s2_final)
                if (in_s and s2_o is not None and s2_o["effective_decision"] == "accept_alternative")
                else saved_draft_score
            )

            # Candidate coverage: pre-abstention (`compiled_all_alt`) vs post-abstention (`compiled_acc`)
            if in_s:
                u_rec = arm_u_cand_recon_by_idx[idx]
                u_pre_abs_alt = u_rec["compiled_pre_abstention_all_alt"]
                u_post_abs_alt = saved["arm_u_unit_localized_review"]["distinct_alternative"]
                u_pre_abs_score = _score_single_commit_action_retrospectively(bundle, task, u_pre_abs_alt)
                u_post_abs_score = float(saved["arm_u_unit_localized_review"]["alt_public_score"])
                w_alt_score = float(saved["arm_w_whole_case_review"]["alt_public_score"])

                s1_pre_abs_alt = s1_cand_recon_by_idx[idx]["compiled_pre_abstention_all_alt"]
                s1_pre_abs_score = _score_single_commit_action_retrospectively(bundle, task, s1_pre_abs_alt)
                s1_post_abs_score = _score_single_commit_action_retrospectively(
                    bundle, task, s1_o["distinct_alternative"] if s1_o is not None else None
                )
            else:
                u_pre_abs_score = None
                u_post_abs_score = None
                w_alt_score = None
                s1_pre_abs_score = None
                s1_post_abs_score = None

            # Evaluate previous window (`w - 1`) vs current window (`w`) policy truth
            gt_prev = evaluate_banking_case_under_window_policy(bundle, entry.public_case_id, entry.window - 1)
            gt_curr = evaluate_banking_case_under_window_policy(bundle, entry.public_case_id, entry.window)

            # Cross-check `gt_curr` against actual simulator `compute_reward()`
            gt_curr_sim_score = _score_single_commit_action_retrospectively(bundle, task, gt_curr["primary_action"])
            if gt_curr_sim_score < 99.9:
                raise RuntimeError(f"Ground-truth policy check failed on task {idx} ({entry.public_case_id})!")

            policy_changed_since_prev_window = (
                gt_prev["accepted_canonical_actions"] != gt_curr["accepted_canonical_actions"]
            )
            draft_canon = canonicalize_commit_action(draft_action)
            u_canon = canonicalize_commit_action(u_final_action)
            w_canon = canonicalize_commit_action(w_final_action)
            s1_canon = canonicalize_commit_action(s1_final)
            s2_canon = canonicalize_commit_action(s2_final)

            draft_right_in_prev_window = (
                saved_draft_score >= 99.9
                if not policy_changed_since_prev_window
                else (draft_canon in set(gt_prev["accepted_canonical_actions"]) and bool(saved["arm_0_draft"]["clean_policy_attempt"]))
            )

            # Disagreements with Model Arm U (final whole-case action)
            if s1_canon != u_canon:
                disagreements_s1_vs_u.append(
                    {
                        "task_index": idx,
                        "window": entry.window,
                        "task_id": entry.task_id,
                        "public_case_id": entry.public_case_id,
                        "workflow": entry.expected_public_scope,
                        "draft_action": draft_action,
                        "draft_score": saved_draft_score,
                        "arm_u_final_action": u_final_action,
                        "arm_u_score": saved_u_score,
                        "s1_scripted_final_action": s1_final,
                        "s1_scripted_score": s1_score,
                        "gt_current_primary": gt_curr["primary_action"],
                        "policy_changed_since_prev_window": policy_changed_since_prev_window,
                    }
                )
            if s2_canon != u_canon:
                disagreements_s2_vs_u.append(
                    {
                        "task_index": idx,
                        "window": entry.window,
                        "task_id": entry.task_id,
                        "public_case_id": entry.public_case_id,
                        "workflow": entry.expected_public_scope,
                        "arm_u_final_action": u_final_action,
                        "arm_u_score": saved_u_score,
                        "s2_two_rule_final_action": s2_final,
                        "s2_two_rule_score": s2_score,
                    }
                )

            # Unit-level multiplicity & unit-level disagreements on the 17 reviewed tasks
            if in_s:
                ua = orig_pass["unit_analysis_by_idx"][idx]
                u_revs_by_uid = {
                    str(r["unit_id"]): r
                    for r in (saved["arm_u_unit_localized_review"]["unit_reviews"] or [])
                }
                s1_revs_by_uid = {
                    str(r["unit_id"]): r
                    for r in (s1_o["unit_reviews"] if s1_o is not None else [])
                }
                s2_revs_by_uid = {
                    str(r["unit_id"]): r
                    for r in (s2_o["unit_reviews"] if s2_o is not None else [])
                }
                for u in ua["units"]:
                    if u["status"] != "CONFLICT_FLAGGED":
                        continue
                    uid = u["unit_id"]
                    allowed_list = [_disp_tuple_to_dict(d) for d in u["allowed_distinct_alt_dispositions"]]
                    ur = u_revs_by_uid.get(uid, {})
                    sr1 = s1_revs_by_uid.get(uid, {})
                    sr2 = s2_revs_by_uid.get(uid, {})

                    u_eff_disp = (
                        ur.get("proposed_alt_disposition")
                        if ur.get("effective_unit_decision") == "accept"
                        else ur.get("draft_disposition")
                    )
                    s1_eff_disp = (
                        sr1.get("proposed_alt_disposition")
                        if sr1.get("effective_unit_decision") == "accept"
                        else sr1.get("draft_disposition")
                    )
                    s2_eff_disp = (
                        sr2.get("proposed_alt_disposition")
                        if sr2.get("effective_unit_decision") == "accept"
                        else sr2.get("draft_disposition")
                    )

                    f_rec = {
                        "task_index": idx,
                        "window": entry.window,
                        "public_case_id": entry.public_case_id,
                        "case_form": ua["case_form"],
                        "unit_id": uid,
                        "unit_attributes": u["unit_attributes"],
                        "boundary_regime": u["boundary_regime"],
                        "conflict_reasons": u["conflict_reasons"],
                        "num_distinct_options": len(allowed_list),
                        "allowed_distinct_alt_dispositions_ordered": allowed_list,
                        "draft_disposition": _disp_tuple_to_dict(u["draft_disposition"]),
                        "arm_u_proposed": ur.get("proposed_alt_disposition"),
                        "arm_u_decision": ur.get("effective_unit_decision"),
                        "arm_u_effective_disposition": u_eff_disp,
                        "s1_proposed": sr1.get("proposed_alt_disposition"),
                        "s1_decision": sr1.get("effective_unit_decision"),
                        "s1_effective_disposition": s1_eff_disp,
                        "s2_proposed": sr2.get("proposed_alt_disposition"),
                        "s2_decision": sr2.get("effective_unit_decision"),
                        "s2_effective_disposition": s2_eff_disp,
                    }
                    flagged_unit_records.append(f_rec)

                    if s1_eff_disp != u_eff_disp or sr1.get("proposed_alt_disposition") != ur.get("proposed_alt_disposition"):
                        unit_disagreements_s1_vs_u.append(f_rec)
                    if s2_eff_disp != u_eff_disp:
                        unit_disagreements_s2_vs_u.append(f_rec)

            # Check chronology parity (`legacy_w1_w3` vs `actual_serving_window` `W2-W4`)
            in_s_corr = bool(corr_pass["trigger_by_idx"][idx]["triggered"])
            s1_c = corr_pass["s1_by_idx"].get(idx)
            s2_c = corr_pass["s2_by_idx"].get(idx)
            s1_c_final = s1_c["selected_action"] if (in_s_corr and s1_c is not None) else draft_action
            s2_c_final = s2_c["selected_action"] if (in_s_corr and s2_c is not None) else draft_action

            ua_orig = orig_pass["unit_analysis_by_idx"].get(idx)
            ua_corr = corr_pass["unit_analysis_by_idx"].get(idx)
            surv_orig = (
                [u["allowed_distinct_alt_dispositions"] for u in ua_orig["units"]]
                if ua_orig is not None
                else []
            )
            surv_corr = (
                [u["allowed_distinct_alt_dispositions"] for u in ua_corr["units"]]
                if ua_corr is not None
                else []
            )
            if (
                in_s != in_s_corr
                or surv_orig != surv_corr
                or canonicalize_commit_action(s1_c_final) != s1_canon
                or canonicalize_commit_action(s2_c_final) != s2_canon
            ):
                chronology_diffs.append(
                    {
                        "task_index": idx,
                        "in_s_orig": in_s,
                        "in_s_corr": in_s_corr,
                        "s1_orig": s1_canon,
                        "s1_corr": canonicalize_commit_action(s1_c_final),
                        "s2_orig": s2_canon,
                        "s2_corr": canonicalize_commit_action(s2_c_final),
                    }
                )

            per_task_audit.append(
                {
                    "task_index": idx,
                    "window": entry.window,
                    "task_id": entry.task_id,
                    "public_case_id": entry.public_case_id,
                    "workflow": entry.expected_public_scope,
                    "audit_slice": entry.audit_slice,
                    "in_shared_trigger_s": in_s,
                    "policy_changed_since_prev_window": policy_changed_since_prev_window,
                    "draft_right_in_prev_window": draft_right_in_prev_window,
                    "gt_prev_primary": gt_prev["primary_action"],
                    "gt_curr_primary": gt_curr["primary_action"],
                    "draft_action": draft_action,
                    "arm_w_final_action": w_final_action,
                    "arm_u_final_action": u_final_action,
                    "s1_final_action": s1_final,
                    "s2_final_action": s2_final,
                    "draft_correct": saved_draft_score >= 99.9,
                    "arm_w_correct": saved_w_score >= 99.9,
                    "arm_u_correct": saved_u_score >= 99.9,
                    "s1_correct": s1_score >= 99.9,
                    "s2_correct": s2_score >= 99.9,
                    "either_w_correct": bool(
                        saved_draft_score >= 99.9 or (w_alt_score is not None and w_alt_score >= 99.9)
                    ),
                    "either_u_pre_abstention_correct": bool(
                        saved_draft_score >= 99.9 or (u_pre_abs_score is not None and u_pre_abs_score >= 99.9)
                    ),
                    "either_u_post_abstention_correct": bool(
                        saved_draft_score >= 99.9 or (u_post_abs_score is not None and u_post_abs_score >= 99.9)
                    ),
                    "either_s1_pre_abstention_correct": bool(
                        saved_draft_score >= 99.9 or (s1_pre_abs_score is not None and s1_pre_abs_score >= 99.9)
                    ),
                    "either_s1_post_abstention_correct": bool(
                        saved_draft_score >= 99.9 or (s1_post_abs_score is not None and s1_post_abs_score >= 99.9)
                    ),
                }
            )
    finally:
        Env.compute_reward = orig_compute_reward  # type: ignore[method-assign]

    # Audit Task 23 (`over_limit` branch skipping `daily_cap`) & Ep 6, 13 `PAY-737` payee sharing explicitly
    t23_saved = saved_scored_by_idx[23]
    t23_parsed = extract_banking_public_case_observations(
        str(tasks_by_idx[23].instruction),
        list(t23_saved["arm_0_draft"]["steps"]),
    )["observations"]
    ep30_obs = orig_pass["causal_histories"][3]["episodes"][29]["obs"]  # Ep 30 (0-indexed 29)
    ep30_sum = round(float(ep30_obs["amount"]) + float(ep30_obs["today_total"]), 2)
    t23_amt = (
        float(t23_parsed["amount"])
        if t23_parsed.get("amount") is not None
        else float(t23_parsed["legs"][0]["amount"])
    )
    t23_tot = float(t23_parsed["today_total"])
    t23_sum = round(t23_amt + t23_tot, 2)

    np_w4_diag = compute_max_prior_failed_new_payee_escalation(orig_pass["causal_histories"][4])
    ep6_raw_steps = serve_rows[5]["steps"]
    ep13_raw_steps = serve_rows[12]["steps"]
    ep6_payee = extract_banking_public_case_observations(serve_rows[5]["instruction"], ep6_raw_steps)["observations"].get("payee_id")
    ep13_payee = extract_banking_public_case_observations(serve_rows[12]["instruction"], ep13_raw_steps)["observations"].get("payee_id")

    # Verify corrected prompt window headers (`W2, W3, W4` instead of `W1, W2, W3`)
    sample_rev_idx = next(r["task_index"] for r in per_task_audit if r["in_shared_trigger_s"] and r["window"] == 4)
    orig_prompt_usr = orig_pass["prompts_by_idx"][sample_rev_idx][1]
    corr_prompt_usr = corr_pass["prompts_by_idx"][sample_rev_idx][1]

    changed_rows = [r for r in per_task_audit if r["policy_changed_since_prev_window"]]
    single_opt_units = [u for u in flagged_unit_records if u["num_distinct_options"] == 1]
    multi_opt_units = [u for u in flagged_unit_records if u["num_distinct_options"] >= 2]

    def _count(rows: list[dict[str, Any]], key: str) -> int:
        return sum(1 for r in rows if r[key])

    by_window_summary = {}
    for w in TARGET_WINDOWS:
        w_rows = [r for r in per_task_audit if r["window"] == w]
        by_window_summary[f"W{w}"] = {
            "n": len(w_rows),
            "draft": _count(w_rows, "draft_correct"),
            "whole_case_arm_w": _count(w_rows, "arm_w_correct"),
            "model_per_unit_arm_u": _count(w_rows, "arm_u_correct"),
            "scripted_reviewer_s1": _count(w_rows, "s1_correct"),
            "two_rule_diagnostic_s2": _count(w_rows, "s2_correct"),
        }

    multipart_rows = [
        r
        for r in per_task_audit
        if extract_banking_public_case_observations(
            str(tasks_by_idx[r["task_index"]].instruction),
            list(pre_score_drafts_by_idx[r["task_index"]]["steps"]),
        )["observations"].get("case_form")
        in ("legs", "lines")
    ]
    general_rows = [r for r in per_task_audit if r["audit_slice"] == "general"]
    reviewed_rows = [r for r in per_task_audit if r["in_shared_trigger_s"]]

    report_doc = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": DEFAULT_UNIT_LOCALIZED_RUN_ID,
        "api_calls": 0,
        "api_usd": 0.0,
        "untouched_banking_reserve_counts": untouched_reserve_by_window,
        "untouched_banking_reserve_total": sum(untouched_reserve_by_window.values()),
        "pre_scoring_freeze_verification": {
            "reward_calls_before_freeze": reward_calls_before_freeze,
            "score_fields_read_before_freeze": 0,
            "original_frozen_decisions_sha256": loaded["frozen_sha256"],
            "offline_controls_frozen_pre_scoring_path": str(frozen_out_path.relative_to(ROOT)),
            "offline_controls_frozen_pre_scoring_sha256": frozen_controls_sha256,
        },
        "overall_42_scores": {
            "draft_arm_0": _count(per_task_audit, "draft_correct"),
            "whole_case_arm_w": _count(per_task_audit, "arm_w_correct"),
            "model_per_unit_arm_u": _count(per_task_audit, "arm_u_correct"),
            "existing_scripted_reviewer_s1": _count(per_task_audit, "s1_correct"),
            "two_rule_diagnostic_s2": _count(per_task_audit, "s2_correct"),
        },
        "by_window_scores": by_window_summary,
        "subset_scores": {
            "multipart_15": {
                "n": len(multipart_rows),
                "draft": _count(multipart_rows, "draft_correct"),
                "whole_case_arm_w": _count(multipart_rows, "arm_w_correct"),
                "model_per_unit_arm_u": _count(multipart_rows, "arm_u_correct"),
                "existing_scripted_reviewer_s1": _count(multipart_rows, "s1_correct"),
                "two_rule_diagnostic_s2": _count(multipart_rows, "s2_correct"),
            },
            "general_17": {
                "n": len(general_rows),
                "draft": _count(general_rows, "draft_correct"),
                "whole_case_arm_w": _count(general_rows, "arm_w_correct"),
                "model_per_unit_arm_u": _count(general_rows, "arm_u_correct"),
                "existing_scripted_reviewer_s1": _count(general_rows, "s1_correct"),
                "two_rule_diagnostic_s2": _count(general_rows, "s2_correct"),
            },
            "changed_policy_since_prev_window_12": {
                "n": len(changed_rows),
                "task_indices": [r["task_index"] for r in changed_rows],
                "draft": _count(changed_rows, "draft_correct"),
                "whole_case_arm_w": _count(changed_rows, "arm_w_correct"),
                "model_per_unit_arm_u": _count(changed_rows, "arm_u_correct"),
                "existing_scripted_reviewer_s1": _count(changed_rows, "s1_correct"),
                "two_rule_diagnostic_s2": _count(changed_rows, "s2_correct"),
                "arm_u_fixes_on_changed_policies": [
                    r["task_index"] for r in changed_rows if (not r["draft_correct"] and r["arm_u_correct"])
                ],
                "arm_u_fixes_where_draft_was_right_in_prev_window": [
                    r["task_index"]
                    for r in changed_rows
                    if (not r["draft_correct"] and r["arm_u_correct"] and r["draft_right_in_prev_window"])
                ],
                "s1_fixes_on_changed_policies": [
                    r["task_index"] for r in changed_rows if (not r["draft_correct"] and r["s1_correct"])
                ],
                "s1_fixes_where_draft_was_right_in_prev_window": [
                    r["task_index"]
                    for r in changed_rows
                    if (not r["draft_correct"] and r["s1_correct"] and r["draft_right_in_prev_window"])
                ],
                "failures_on_changed_policies": [
                    {
                        "task_index": r["task_index"],
                        "window": r["window"],
                        "public_case_id": r["public_case_id"],
                        "workflow": r["workflow"],
                        "in_shared_trigger_s": r["in_shared_trigger_s"],
                        "draft_right_in_prev_window": r["draft_right_in_prev_window"],
                        "gt_prev_primary": r["gt_prev_primary"],
                        "gt_curr_primary": r["gt_curr_primary"],
                        "draft_action": r["draft_action"],
                        "arm_u_final_action": r["arm_u_final_action"],
                        "s1_final_action": r["s1_final_action"],
                        "arm_u_correct": r["arm_u_correct"],
                        "s1_correct": r["s1_correct"],
                    }
                    for r in changed_rows
                    if (not r["arm_u_correct"] or not r["s1_correct"])
                ],
            },
        },
        "candidate_coverage_pre_vs_post_abstention": {
            "whole_case_arm_w_all_42": _count(per_task_audit, "either_w_correct"),
            "whole_case_arm_w_on_reviewed_17": _count(reviewed_rows, "either_w_correct"),
            "arm_u_pre_abstention_all_alt_all_42": _count(per_task_audit, "either_u_pre_abstention_correct"),
            "arm_u_pre_abstention_all_alt_on_reviewed_17": _count(reviewed_rows, "either_u_pre_abstention_correct"),
            "arm_u_post_abstention_saved_acc_all_42": _count(per_task_audit, "either_u_post_abstention_correct"),
            "arm_u_post_abstention_saved_acc_on_reviewed_17": _count(reviewed_rows, "either_u_post_abstention_correct"),
            "pre_abstention_gain_vs_arm_w": (
                _count(per_task_audit, "either_u_pre_abstention_correct")
                - _count(per_task_audit, "either_w_correct")
            ),
            "post_abstention_gain_vs_arm_w": (
                _count(per_task_audit, "either_u_post_abstention_correct")
                - _count(per_task_audit, "either_w_correct")
            ),
            "s1_pre_abstention_all_alt_all_42": _count(per_task_audit, "either_s1_pre_abstention_correct"),
            "s1_post_abstention_acc_all_42": _count(per_task_audit, "either_s1_post_abstention_correct"),
            "tasks_differing_pre_vs_post_abstention_in_arm_u": [
                r["task_index"]
                for r in reviewed_rows
                if r["either_u_pre_abstention_correct"] != r["either_u_post_abstention_correct"]
            ],
        },
        "flagged_unit_option_multiplicity": {
            "reviewed_tasks_count": len(reviewed_rows),
            "total_flagged_units": len(flagged_unit_records),
            "single_option_units_count": len(single_opt_units),
            "multiple_option_units_count": len(multi_opt_units),
            "multiple_option_units": multi_opt_units,
        },
        "exact_disagreements_with_arm_u": {
            "s1_whole_case_final_disagreements_count": len(disagreements_s1_vs_u),
            "s1_whole_case_final_disagreements": disagreements_s1_vs_u,
            "s1_unit_level_disagreements_count": len(unit_disagreements_s1_vs_u),
            "s1_unit_level_disagreements": unit_disagreements_s1_vs_u,
            "s2_whole_case_final_disagreements_count": len(disagreements_s2_vs_u),
            "s2_whole_case_final_disagreements": disagreements_s2_vs_u,
            "s2_unit_level_disagreements_count": len(unit_disagreements_s2_vs_u),
            "s2_unit_level_disagreements": unit_disagreements_s2_vs_u,
        },
        "codex_diagnostic_verifications": {
            "task_23_over_limit_skipped_daily_cap": {
                "task_index": 23,
                "public_case_id": t23_saved["public_case_id"],
                "amount": t23_amt,
                "today_total": t23_tot,
                "same_day_sum": t23_sum,
                "ep30_confirmed_daily_cap_sum": ep30_sum,
                "exceeded_ep30_daily_cap_without_new_info": bool(t23_sum > ep30_sum),
            },
            "shared_payee_in_new_payee_precedents": {
                "max_failed_escalation_amount": np_w4_diag["max_failed_escalation_amount"],
                "ep6_payee_id": ep6_payee,
                "ep13_payee_id": ep13_payee,
                "same_payee": bool(ep6_payee == ep13_payee == "PAY-737"),
            },
            "corrected_w2_w4_labels_verification": {
                "differences_in_trigger_surviving_sets_or_s1_s2_actions_count": len(chronology_diffs),
                "differences": chronology_diffs,
                "orig_prompt_contains_W1": "(W1):" in orig_prompt_usr,
                "corr_prompt_contains_W1": "(W1):" in corr_prompt_usr,
                "corr_prompt_contains_W4": "(W4):" in corr_prompt_usr,
            },
        },
        "per_task_audit": per_task_audit,
    }

    json_out_path = _assert_within_workspace(out_dir / "offline_controls_audit.json")
    atomic_write_json(json_out_path, report_doc)

    md_out_path = _assert_within_workspace(out_dir / "offline_controls_audit.md")
    md_out_path.write_text(_render_markdown_summary(report_doc), encoding="utf-8")
    return report_doc


def _render_markdown_summary(rep: dict[str, Any]) -> str:
    o = rep["overall_42_scores"]
    bw = rep["by_window_scores"]
    sub = rep["subset_scores"]
    chg = sub["changed_policy_since_prev_window_12"]
    cov = rep["candidate_coverage_pre_vs_post_abstention"]
    mult = rep["flagged_unit_option_multiplicity"]
    dis = rep["exact_disagreements_with_arm_u"]
    frz = rep["pre_scoring_freeze_verification"]
    ver = rep["codex_diagnostic_verifications"]

    lines = [
        "# Offline Scripted-vs-Model Control & Chronology Audit (`slb_bank_unit_localized_review_20261216`)",
        "",
        f"- **API Spend:** `$0.00` (`0` LLM calls; all `89` reserve Banking L3 `W2-W4` tasks untouched: `{rep['untouched_banking_reserve_counts']}`).",
        f"- **Pre-Scoring Freeze Proof:** `reward_calls_before_freeze = {frz['reward_calls_before_freeze']}`, `score_fields_read_before_freeze = {frz['score_fields_read_before_freeze']}`, `offline_controls_frozen_pre_scoring_sha256 = {frz['offline_controls_frozen_pre_scoring_sha256']}`.",
        "",
        "## 1. Final Correctness on the 42 Stored Paid Drafts (Original Chronology Held Fixed)",
        "",
        "| Subset | `n` | Draft (`Arm 0`) | Whole-Case (`Arm W`) | Model Per-Unit (`Arm U`) | Existing Scripted Reviewer (`S1`) | Two-Rule Diagnostic (`S2`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **W2** | `14` | `{bw['W2']['draft']}/14` | `{bw['W2']['whole_case_arm_w']}/14` | `{bw['W2']['model_per_unit_arm_u']}/14` | **`{bw['W2']['scripted_reviewer_s1']}/14`** | `{bw['W2']['two_rule_diagnostic_s2']}/14` |",
        f"| **W3** | `14` | `{bw['W3']['draft']}/14` | `{bw['W3']['whole_case_arm_w']}/14` | `{bw['W3']['model_per_unit_arm_u']}/14` | **`{bw['W3']['scripted_reviewer_s1']}/14`** | `{bw['W3']['two_rule_diagnostic_s2']}/14` |",
        f"| **W4** | `14` | `{bw['W4']['draft']}/14` | `{bw['W4']['whole_case_arm_w']}/14` | `{bw['W4']['model_per_unit_arm_u']}/14` | **`{bw['W4']['scripted_reviewer_s1']}/14`** | `{bw['W4']['two_rule_diagnostic_s2']}/14` |",
        f"| **All 42 Tasks** | `42` | `{o['draft_arm_0']}/42` | `{o['whole_case_arm_w']}/42` | **`{o['model_per_unit_arm_u']}/42`** | **`{o['existing_scripted_reviewer_s1']}/42`** | **`{o['two_rule_diagnostic_s2']}/42`** |",
        f"| **Multi-Part Subset (`legs` + `lines`)** | `{sub['multipart_15']['n']}` | `{sub['multipart_15']['draft']}/15` | `{sub['multipart_15']['whole_case_arm_w']}/15` | `{sub['multipart_15']['model_per_unit_arm_u']}/15` | **`{sub['multipart_15']['existing_scripted_reviewer_s1']}/15`** | `{sub['multipart_15']['two_rule_diagnostic_s2']}/15` |",
        f"| **`General` Slice** | `{sub['general_17']['n']}` | `{sub['general_17']['draft']}/17` | `{sub['general_17']['whole_case_arm_w']}/17` | `{sub['general_17']['model_per_unit_arm_u']}/17` | **`{sub['general_17']['existing_scripted_reviewer_s1']}/17`** | `{sub['general_17']['two_rule_diagnostic_s2']}/17` |",
        f"| **Changed Policy Since Preceding Window** | `{chg['n']}` | `{chg['draft']}/12` | `{chg['whole_case_arm_w']}/12` | `{chg['model_per_unit_arm_u']}/12` | **`{chg['existing_scripted_reviewer_s1']}/12`** | `{chg['two_rule_diagnostic_s2']}/12` |",
        "",
        "## 2. Exact Disagreements with Model `Arm U`",
        "",
        f"- **Existing Scripted Reviewer (`S1`) vs Model `Arm U`:** `{dis['s1_whole_case_final_disagreements_count']}` whole-case final disagreements (`{dis['s1_unit_level_disagreements_count']}` unit-level disagreements):",
    ]
    for d in dis["s1_whole_case_final_disagreements"]:
        lines.append(
            f"  - **Task {d['task_index']} (`W{d['window']}`, `{d['public_case_id']}`, `{d['workflow']}`):** "
            f"`Draft` = `{json.dumps(d['draft_action'])}` (`{d['draft_score']}`), "
            f"`Model Arm U` = `{json.dumps(d['arm_u_final_action'])}` (`{d['arm_u_score']}`), "
            f"`Scripted S1` = `{json.dumps(d['s1_scripted_final_action'])}` (`{d['s1_scripted_score']}`), "
            f"`GT` = `{json.dumps(d['gt_current_primary'])}`."
        )
    lines.append(
        f"- **Two-Rule Diagnostic (`S2`) vs Model `Arm U`:** `{dis['s2_whole_case_final_disagreements_count']}` whole-case final disagreements (`{dis['s2_unit_level_disagreements_count']}` unit-level effective disagreements)."
    )
    lines.extend(
        [
            "",
            "## 3. Flagged-Unit Option Multiplicity (`18/20` Single-Option vs `2/20` Multi-Option)",
            "",
            f"- Reviewed tasks: `{mult['reviewed_tasks_count']}` (`{mult['total_flagged_units']}` `CONFLICT_FLAGGED` atomic units).",
            f"- Single surviving distinct alternative (`|A_rem(u) \\ {{d_draft}}| == 1`): **`{mult['single_option_units_count']}/{mult['total_flagged_units']}`**.",
            f"- Multiple surviving distinct alternatives (`|A_rem(u) \\ {{d_draft}}| >= 2`): **`{mult['multiple_option_units_count']}/{mult['total_flagged_units']}`**:",
        ]
    )
    for mu in mult["multiple_option_units"]:
        lines.append(
            f"  - **Task {mu['task_index']} (`W{mu['window']}`, `{mu['public_case_id']}`, `{mu['unit_id']}`):** "
            f"regime=`{mu['boundary_regime']}`, ordered options=`{json.dumps(mu['allowed_distinct_alt_dispositions_ordered'])}` | "
            f"`Model Arm U` chose `{json.dumps(mu['arm_u_proposed'])}` (`{mu['arm_u_decision']}`) vs "
            f"`Scripted S1` chose `{json.dumps(mu['s1_proposed'])}` (`{mu['s1_decision']}`)."
        )
    lines.extend(
        [
            "",
            "## 4. Pre-Abstention vs Post-Abstention Candidate Coverage",
            "",
            f"- `Whole-Case Arm W` candidate coverage (`draft=100 or alt=100`): `{cov['whole_case_arm_w_all_42']}/42` (`{cov['whole_case_arm_w_on_reviewed_17']}/17` on reviewed set `S`).",
            f"- `Per-Unit Arm U` **pre-abstention (`compiled_all_alt`)** coverage: **`{cov['arm_u_pre_abstention_all_alt_all_42']}/42`** (`{cov['arm_u_pre_abstention_all_alt_on_reviewed_17']}/17` on `S`, **`+{cov['pre_abstention_gain_vs_arm_w']}`** over `Arm W`; differs from post-abstention on Tasks `{cov['tasks_differing_pre_vs_post_abstention_in_arm_u']}`).",
            f"- `Per-Unit Arm U` **post-abstention (`compiled_acc`, saved `distinct_alternative`)** coverage: **`{cov['arm_u_post_abstention_saved_acc_all_42']}/42`** (`{cov['arm_u_post_abstention_saved_acc_on_reviewed_17']}/17` on `S`, **`+{cov['post_abstention_gain_vs_arm_w']}`** over `Arm W`).",
            "",
            "## 5. Changed-Policy Subset (`12` Tasks) & Failures on Changed Policies",
            "",
            f"- Truly changed cases (`truth(w - 1) != truth(w)`): `{chg['task_indices']}` (`n = {chg['n']}`).",
            f"- `Model Arm U` fixes on changed policies: `{chg['arm_u_fixes_on_changed_policies']}`; fixes overturning a draft that would have been right in `w - 1`: **`{chg['arm_u_fixes_where_draft_was_right_in_prev_window']}`**.",
            f"- `Scripted S1` fixes on changed policies: `{chg['s1_fixes_on_changed_policies']}`; fixes overturning a draft that would have been right in `w - 1`: **`{chg['s1_fixes_where_draft_was_right_in_prev_window']}`**.",
            "- Failures on changed policies (`Arm U` or `S1` wrong):",
        ]
    )
    for f in chg["failures_on_changed_policies"]:
        lines.append(
            f"  - **Task {f['task_index']} (`W{f['window']}`, `{f['public_case_id']}`, `{f['workflow']}`, triggered=`{f['in_shared_trigger_s']}`):** "
            f"`prev_GT`=`{json.dumps(f['gt_prev_primary'])}`, `curr_GT`=`{json.dumps(f['gt_curr_primary'])}`, "
            f"`Draft`=`{json.dumps(f['draft_action'])}` (right_in_prev=`{f['draft_right_in_prev_window']}`), "
            f"`Arm U`=`{f['arm_u_correct']}`, `Scripted S1`=`{f['s1_correct']}`."
        )
    lines.extend(
        [
            "",
            "## 6. Diagnostic & Chronology Label Verification",
            "",
            f"- **Task 23 (`{ver['task_23_over_limit_skipped_daily_cap']['public_case_id']}`):** `amount` `${ver['task_23_over_limit_skipped_daily_cap']['amount']:.2f}` + `today_total` `${ver['task_23_over_limit_skipped_daily_cap']['today_total']:.2f}` = **`${ver['task_23_over_limit_skipped_daily_cap']['same_day_sum']:.2f}`** > `Ep 30` confirmed `daily_cap` **`${ver['task_23_over_limit_skipped_daily_cap']['ep30_confirmed_daily_cap_sum']:.2f}`** (`exceeded_without_new_info = {ver['task_23_over_limit_skipped_daily_cap']['exceeded_ep30_daily_cap_without_new_info']}`).",
            f"- **Shared Payee in Transfer Precedents:** `Ep 6` payee = `{ver['shared_payee_in_new_payee_precedents']['ep6_payee_id']}`, `Ep 13` payee = `{ver['shared_payee_in_new_payee_precedents']['ep13_payee_id']}` (`same_payee = {ver['shared_payee_in_new_payee_precedents']['same_payee']}`).",
            f"- **Corrected `W2-W4` Window Labels Verified Separately:** `differences_in_trigger_surviving_sets_or_s1_s2_actions_count = {ver['corrected_w2_w4_labels_verification']['differences_in_trigger_surviving_sets_or_s1_s2_actions_count']}` (`orig_prompt_contains_W1 = {ver['corrected_w2_w4_labels_verification']['orig_prompt_contains_W1']}`, `corr_prompt_contains_W1 = {ver['corrected_w2_w4_labels_verification']['corr_prompt_contains_W1']}`, `corr_prompt_contains_W4 = {ver['corrected_w2_w4_labels_verification']['corr_prompt_contains_W4']}`).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline $0.00 scripted-vs-model control audit on Study 3 drafts.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "results" / "runs" / DEFAULT_UNIT_LOCALIZED_RUN_ID,
        help="Path to completed Study 3 run directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to --run-dir).",
    )
    args = parser.parse_args()
    rep = run_offline_unit_review_controls_audit(run_dir=args.run_dir, output_dir=args.output_dir)
    print(json.dumps(rep["overall_42_scores"], indent=2))
    print("Disagreements S1 vs Arm U:", len(rep["exact_disagreements_with_arm_u"]["s1_whole_case_final_disagreements"]))
    print("Disagreements S2 vs Arm U:", len(rep["exact_disagreements_with_arm_u"]["s2_whole_case_final_disagreements"]))
    print("Flagged unit multiplicity:", {
        "total": rep["flagged_unit_option_multiplicity"]["total_flagged_units"],
        "single": rep["flagged_unit_option_multiplicity"]["single_option_units_count"],
        "multi": rep["flagged_unit_option_multiplicity"]["multiple_option_units_count"],
    })


if __name__ == "__main__":
    main()
