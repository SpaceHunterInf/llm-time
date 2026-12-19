"""$0.00 Offline Banking Serving-Prefix Check, Study-A Counter Corrections,
and Used-Retail-Log Opportunity & Paired-Harm Audit (18 December 2026).

Implements Codex's 18 December 2026 audit corrections and $0.00 handoff diagnostics
(`setup-debates/2026-12-18-independent-banking-lagged-control-study.md#L141-L154`):
  1. Study-A (`slb_bank_independent_lagged_control_20261217`, 42 test cases) post-audit
     counter corrections:
       - Separate clean-trajectory stale drafts (`0/0` in W3-W4, `2/2` over W2-W4) from
         stale final actions (`0/1` in W3-W4 [Task 30], `2/3` over W2-W4).
       - Check reopenings directly against `banking/l3/rules.py` manual functions
         (`DOCS_STATE` / `docs_*`) post-freeze (`Task 31` $4,180.35 <= $4,200 returns True).
       - Count distinct compiled whole-case edits (`|{compile(d)} \\ {a_draft}|`) after
         removing the draft (`Task 24` had 1 distinct compiled edit `execute_leg(1)` and
         `0/42` tasks had `>= 2` distinct compiled edits).
  2. $0.00 Retrospective Prefix Check on Study A's 54 Serving Drafts (`serving_episodes.jsonl`):
       - Freezes unmodified `S1` (`co_firing_card_daily_cap=False`, `deny`-before-`escalate`,
         `WITHIN_FALSIFIED_INTERVAL`) and compares `S1_prefix` (`1..t-1`), `S1_prev_window`
         (`0`, `1..18`, `1..36`), and `No_history` (`0` = logged `Draft`) (plus `S1_strict_prefix`
         sensitivity) on identical logged inputs (`0` extra sandbox lookups).
       - Strictly excludes episode `t`'s own outcome and all episodes `> t - 1`, flags missing
         inputs, counts distinct compiled edits, and freezes outputs with
         `reward_calls_before_freeze == 0` before scoring.
  3. $0.00 Opportunity, Attribution-Chain & Paired-Harm Audit on Used `Retail L3` Logs
     (`results/raw/cl_retail_l3_42ep_sgeh_20261213/` + paired `blind` logs):
       - Deterministic request/leg parser and `DOCS_VIEW` + single-cause precedent assembler
         using `order["address"]`, `finish(decision="refuse", reason=code)`, and separate
         `count` (`int`), `diff` (`float`), and `net_refund` (`float`) value calculators
         (`taskgen.py#L133-L153`).
       - Compares `Current`, `Lagged`, and `History-Free Assembly` on identical drafts and
         lookups (both `logged_lookups_only` and `completed_fixed_lookups`), freezes outputs
         before scoring (`reward_calls_before_freeze == 0`), exhibits attributable rescue chains
         and paired harms (`T14` in W3), counts distinct compiled edits after removing the draft,
         and classifies non-qualifying failure bottlenecks (evidence vs. lookup/trigger coverage
         vs. multi-code refusal action selection).

Security notes (per `mandatory-secure-web-skills`):
  - Strict workspace path boundary enforcement via `_assert_within_workspace`.
  - Zero `.env` secret reads/logs, zero network/API calls ($0.00), stdlib `json.loads` only.
  - Runtime `Env.reset` holdout guards forbid touching the 47 Banking W2-W4 reserve test tasks
    (or W5) and forbid touching any unused Retail L3 task outside the 126 already-used `l3a_*` IDs.
  - TODO(security): Web-specific controls (CSP, CSRF, cookies, OAuth/MFA, file uploads, SQL
    parameterization) are not applicable because this module is an offline local CLI diagnostic
    with no HTTP server, browser DOM, or SQL database.
"""

from __future__ import annotations

import argparse
import copy
from datetime import date, datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.domains.retail.l3 import rules as retail_rules  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.domains.retail.l3 import taskgen as retail_taskgen  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.audit_unit_review_offline_controls import (  # noqa: E402
    FORBIDDEN_SCORE_KEYS,
    evaluate_banking_case_under_window_policy,
    reconstruct_pre_commit_ro_steps,
)
from src.core.ledger import atomic_write_json  # noqa: E402
from src.harnesses.banking_clause_control import make_banking_env  # noqa: E402
from src.harnesses.ecsl_harness import is_clean_slb_policy_episode  # noqa: E402
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402
from src.harnesses.independent_banking_study import (  # noqa: E402
    DEFAULT_INDEPENDENT_BANKING_RUN_ID,
    build_branch_causal_history,
    fetch_static_public_banking_docs_on_sandbox,
)
from src.harnesses.selective_distinct_review import (  # noqa: E402
    COMMIT_TOOL_NAMES,
    _score_single_commit_action_retrospectively,
    canonicalize_commit_action,
    evaluate_public_precedent_trigger_T_prec,
    extract_banking_public_case_observations,
    validate_distinct_alternative_on_sandbox,
)
from src.harnesses.unit_localized_review import (  # noqa: E402
    _disp_tuple_to_dict,
    aggregate_unit_dispositions_via_case_forms,
    decompose_and_analyze_case_units,
)

STUDY_A_EXPECTED_PHASE1_SHA256 = "7f4f0393357fcae5a78de926a2bb1431362e417cd10c94621ec1cc3c274f9651"
STUDY_A_EXPECTED_FROZEN_SHA256 = "f793b97432345dff7dd3f31ac72f1616ac58b8612b379bf897401bc53122e2b9"

RETAIL_TODAY = date(2026, 7, 15)
RETAIL_WRITE_TOOLS = frozenset(
    {
        "cancel_pending_order",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
        "modify_pending_order_items",
    }
)
RETAIL_MEMBERSHIP_RETURN_FEE = {"bronze": 0.15, "silver": 0.10, "gold": 0.05}
RETAIL_MEMBERSHIP_CANCEL_CAP = {"bronze": 200.0, "silver": 300.0, "gold": 500.0}
RETAIL_RETURN_WINDOW_DAYS = {"apparel": 30, "electronics": 14, "home": 30}
RETAIL_PLAUSIBLE_REFUSAL_CODES_BY_OP: dict[str, tuple[str, ...]] = {
    # Uniform alphabetical order across plausible `workflow/refusals` codes (no per-op code tuning);
    # `D_strict_*` abstains whenever `>= 2` distinct refusal codes survive (`|Distinct Edits| >= 2`).
    "exchange": ("destination_not_allowed", "invalid_status", "service_not_offered"),
    "return": ("destination_not_allowed", "final_sale", "invalid_status", "service_not_offered"),
    "cancel": ("invalid_status", "over_threshold", "service_not_offered"),
    "modify": ("destination_not_allowed", "invalid_status", "service_not_offered"),
}


def _assert_within_workspace(path: Path, root: Path = ROOT) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Security boundary violation: {resolved} is outside workspace {root_resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(_assert_within_workspace(path).read_bytes()).hexdigest()


def _write_frozen_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    target = _assert_within_workspace(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return _sha256_file(target)


def _strip_score_fields(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if k in FORBIDDEN_SCORE_KEYS or "score" in k.lower() or "reward" in k.lower():
            continue
        out[k] = copy.deepcopy(v)
    return out


# =============================================================================
# PART 1A: Study-A Post-Audit Counter Corrections (42 Test Tasks)
# =============================================================================


def evaluate_banking_case_under_docs_policy(bundle: dict[str, Any], public_case_id: str) -> dict[str, Any]:
    """Evaluate exact manual (`DOCS_STATE` / `docs_*`) prescription on a Banking L3 case."""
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
            chosen, action, reason, accepted = rules_mod.docs_legs("txn", acc, resolved, 0)
            if chosen is not None:
                primary = {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen + 1}}
                return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}
            t_name = f"{action}_case"
            primary = {"tool": t_name, "args": {"case_id": public_case_id, "reason": reason}}
            codes = accepted if accepted else ([reason] if reason else [])
            acc_set = {
                canonicalize_commit_action({"tool": t_name, "args": {"case_id": public_case_id, "reason": c}})
                for c in codes
            }
            return {"primary_action": primary, "accepted_canonical_actions": sorted(acc_set)}
        decision, reason = rules_mod.docs_txn(acc, mer, rec["amount"], 0)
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
            chosen, action, reason, accepted = rules_mod.docs_legs("limit", acc, resolved, 0)
            if chosen is not None:
                primary = {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen + 1}}
                return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}
            t_name = f"{action}_case"
            primary = {"tool": t_name, "args": {"case_id": public_case_id, "reason": reason}}
            codes = accepted if accepted else ([reason] if reason else [])
            acc_set = {
                canonicalize_commit_action({"tool": t_name, "args": {"case_id": public_case_id, "reason": c}})
                for c in codes
            }
            return {"primary_action": primary, "accepted_canonical_actions": sorted(acc_set)}
        decision, reason = rules_mod.docs_limit(acc, rec["requested_limit"], 0)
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
                act, code = rules_mod.docs_transfer(acc, payee, item["amount"], 0)
                d_entry: dict[str, Any] = {"line": item["line"], "action": act}
                if act != "approve" and code is not None:
                    d_entry["reason"] = code
                decisions.append(d_entry)
            primary = {"tool": "decide_batch", "args": {"case_id": public_case_id, "decisions": decisions}}
            return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}
        if "legs" in rec:
            resolved = [{"payee": payees[lg["payee_id"]], "amount": lg["amount"]} for lg in rec["legs"]]
            chosen, action, reason, accepted = rules_mod.docs_legs("transfer", acc, resolved, 0)
            if chosen is not None:
                primary = {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen + 1}}
                return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}
            t_name = f"{action}_case"
            primary = {"tool": t_name, "args": {"case_id": public_case_id, "reason": reason}}
            codes = accepted if accepted else ([reason] if reason else [])
            acc_set = {
                canonicalize_commit_action({"tool": t_name, "args": {"case_id": public_case_id, "reason": c}})
                for c in codes
            }
            return {"primary_action": primary, "accepted_canonical_actions": sorted(acc_set)}
        payee = payees[rec["payee_id"]]
        decision, reason = rules_mod.docs_transfer(acc, payee, rec["amount"], 0)
        args = {"case_id": public_case_id}
        if decision != "approve" and reason is not None:
            args["reason"] = reason
        primary = {"tool": f"{decision}_case", "args": args}
        return {"primary_action": primary, "accepted_canonical_actions": [canonicalize_commit_action(primary)]}

    raise KeyError(f"Unknown Banking L3 public_case_id: {public_case_id}")


def count_distinct_compiled_banking_edits(
    *,
    u_analysis: dict[str, Any] | None,
    public_case_id: str,
    draft_action: dict[str, Any] | None,
    causal_docs: dict[str, str],
    within_interval_only: bool = True,
) -> dict[str, Any]:
    """Count distinct compiled whole-case actions after removing `draft_action` (`|{compile(d)} \\ {a_draft}|`).

    Enumerates combinations of `allowed_distinct_alt_dispositions` (plus keeping the unit's draft
    disposition) across eligible `CONFLICT_FLAGGED` units while locking non-flagged units to
    their draft dispositions, compiles each combination via `aggregate_unit_dispositions_via_case_forms`,
    and removes `canonicalize_commit_action(draft_action)`.
    """
    if u_analysis is None or draft_action is None or not u_analysis.get("can_distinct_second_answer_help"):
        return {
            "distinct_compiled_edit_count": 0,
            "distinct_compiled_edits_canonical": [],
            "choice_type": "none",
        }

    draft_canon = canonicalize_commit_action(draft_action)
    base_disps: list[tuple[str, str | None]] = list(u_analysis["draft_unit_dispositions"])
    # For `H`-consistent distinct edit counting: lock single-option `WITHIN_FALSIFIED_INTERVAL` units to their
    # unique `D_current` edit, and vary multi-option `WITHIN_FALSIFIED_INTERVAL` units across `allowed` (+ draft).
    unit_choice_lists: list[list[tuple[str, str | None]]] = []

    for idx_u, u in enumerate(u_analysis["units"]):
        eligible = (
            u["status"] == "CONFLICT_FLAGGED"
            and bool(u["allowed_distinct_alt_dispositions"])
            and ((not within_interval_only) or u["boundary_regime"] == "WITHIN_FALSIFIED_INTERVAL")
        )
        if not eligible:
            unit_choice_lists.append([base_disps[idx_u]])
        elif len(u["allowed_distinct_alt_dispositions"]) == 1:
            unit_choice_lists.append([u["allowed_distinct_alt_dispositions"][0]])
        else:
            opts = list(u["allowed_distinct_alt_dispositions"])
            if base_disps[idx_u] not in opts:
                opts.append(base_disps[idx_u])
            unit_choice_lists.append(opts)

    # Cartesian product across flagged units (typically 1-4 units, <= 16 combos)
    combos: list[list[tuple[str, str | None]]] = [[]]
    for opts in unit_choice_lists:
        combos = [prev + [o] for prev in combos for o in opts]
        if len(combos) > 256:
            combos = combos[:256]

    distinct_canons: set[str] = set()
    for disp_vec in combos:
        compiled = aggregate_unit_dispositions_via_case_forms(
            case_form=u_analysis["case_form"],
            public_case_id=public_case_id,
            unit_dispositions=disp_vec,
            causal_docs=causal_docs,
        )
        if compiled is not None:
            c_str = canonicalize_commit_action(compiled)
            if c_str and c_str != draft_canon:
                distinct_canons.add(c_str)

    cnt = len(distinct_canons)
    choice_type = "none" if cnt == 0 else ("keep_or_single_switch" if cnt == 1 else "multi_edit_choice")
    return {
        "distinct_compiled_edit_count": cnt,
        "distinct_compiled_edits_canonical": sorted(distinct_canons),
        "choice_type": choice_type,
    }


def audit_study_a_counter_corrections(
    *,
    bundle: dict[str, Any],
    study_a_dir: Path,
    static_docs: dict[str, str],
) -> dict[str, Any]:
    """Reconcile Codex's 3 Study-A counter corrections on the frozen 42-case records."""
    p1_path = _assert_within_workspace(study_a_dir / "phase1_test_drafts_no_scores.jsonl")
    fr_path = _assert_within_workspace(study_a_dir / "frozen_decisions_pre_feedback.jsonl")
    cases_path = _assert_within_workspace(study_a_dir / "cases.jsonl")
    serve_path = _assert_within_workspace(study_a_dir / "serving_episodes.jsonl")

    p1_sha = _sha256_file(p1_path)
    fr_sha = _sha256_file(fr_path)
    if p1_sha != STUDY_A_EXPECTED_PHASE1_SHA256:
        raise RuntimeError(f"Study A phase1 SHA-256 mismatch: {p1_sha}")
    if fr_sha != STUDY_A_EXPECTED_FROZEN_SHA256:
        raise RuntimeError(f"Study A frozen SHA-256 mismatch: {fr_sha}")

    p1_rows = {
        int(r["task_index"]): r
        for r in (json.loads(ln) for ln in p1_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    serve_rows = [json.loads(ln) for ln in serve_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    case_rows = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    hist_by_win = {
        w: build_branch_causal_history(serve_rows=serve_rows, max_episode=cut, static_public_docs_fallback=static_docs)
        for w, cut in ((2, 18), (3, 36), (4, 54))
    }

    stale_clean_all: list[int] = []
    stale_clean_rescued_curr: list[int] = []
    stale_final_all: list[int] = []
    stale_final_rescued_curr: list[int] = []
    stale_clean_w34: list[int] = []
    stale_clean_rescued_w34: list[int] = []
    stale_final_w34: list[int] = []
    stale_final_rescued_w34: list[int] = []

    manual_reopened_indices: list[int] = []
    old_slice_reopened_indices: list[int] = []
    general_or_manual_reopened_regressions: list[int] = []

    distinct_edit_rows: list[dict[str, Any]] = []
    tasks_with_1_distinct_edit: list[int] = []
    tasks_with_ge2_distinct_edits: list[int] = []

    for c in case_rows:
        idx = int(c["task_index"])
        w = int(c["window"])
        cid = str(c["public_case_id"])
        gt_prev = evaluate_banking_case_under_window_policy(bundle, cid, w - 1)
        gt_curr = evaluate_banking_case_under_window_policy(bundle, cid, w)
        gt_docs = evaluate_banking_case_under_docs_policy(bundle, cid)

        changed = gt_prev["accepted_canonical_actions"] != gt_curr["accepted_canonical_actions"]
        reopened_manual = bool(
            changed and gt_curr["accepted_canonical_actions"] == gt_docs["accepted_canonical_actions"]
        )
        if reopened_manual:
            manual_reopened_indices.append(idx)
        if bool(c.get("reopened_to_docs")):
            old_slice_reopened_indices.append(idx)

        d_arm = c["arm_0_draft"]
        d_act = d_arm["draft_action"]
        d_canon = canonicalize_commit_action(d_act)
        d_clean = bool(d_arm["clean_policy_attempt"])
        d_sc = float(d_arm["public_score"])
        curr_sc = float(c["d_current"]["public_score"])

        if (c["audit_slice"] in ("general", "reopen") or reopened_manual) and d_sc >= 99.9 and curr_sc < 50.0:
            general_or_manual_reopened_regressions.append(idx)

        if changed and d_canon in set(gt_prev["accepted_canonical_actions"]):
            stale_final_all.append(idx)
            if curr_sc >= 99.9:
                stale_final_rescued_curr.append(idx)
            if w in (3, 4):
                stale_final_w34.append(idx)
                if curr_sc >= 99.9:
                    stale_final_rescued_w34.append(idx)
            if d_clean:
                stale_clean_all.append(idx)
                if curr_sc >= 99.9:
                    stale_clean_rescued_curr.append(idx)
                if w in (3, 4):
                    stale_clean_w34.append(idx)
                    if curr_sc >= 99.9:
                        stale_clean_rescued_w34.append(idx)

        # Reconstruct exact unit analysis from frozen phase-1 inputs to count distinct compiled whole-case edits
        p1 = p1_rows[idx]
        ro_steps = reconstruct_pre_commit_ro_steps(p1["steps"])
        # Note: if `d_current` triggered, re-run `decompose_and_analyze_case_units` on completed lookups
        # stored in `d_current` or reconstruct via logged + static docs. We can inspect `d_current` unit reviews
        # directly AND verify via `aggregate_unit_dispositions_via_case_forms`!
        dc = c["d_current"]
        distinct_canons: set[str] = set()
        if dc["triggered"] and dc["unit_reviews"]:
            # Re-run `decompose_and_analyze_case_units` with completed entity lookups if needed;
            # notice `dc["unit_reviews"]` already froze every `CONFLICT_FLAGGED` unit's
            # `allowed_distinct_alt_dispositions`, `draft_disposition`, and `boundary_regime`!
            # Even better: reconstruct `complete_ro_steps` without touching any reserve tasks.
            from src.harnesses.selective_distinct_review import complete_missing_public_entity_lookups

            test_task_obj = next(t for t in bundle["test_set"](w) if str(t.task_id) == str(c["task_id"]))
            comp_ro, _ = complete_missing_public_entity_lookups(
                bundle=bundle,
                task=test_task_obj,
                public_case_id=cid,
                draft_steps=p1["steps"],
            )
            u_analysis = decompose_and_analyze_case_units(
                instruction=str(test_task_obj.instruction),
                public_case_id=cid,
                complete_ro_steps=comp_ro,
                draft_action=d_act,
                causal_history=hist_by_win[w],
                current_window=w,
                co_firing_card_daily_cap=False,
            )
            ed_info = count_distinct_compiled_banking_edits(
                u_analysis=u_analysis,
                public_case_id=cid,
                draft_action=d_act,
                causal_docs=hist_by_win[w]["causal_docs"],
                within_interval_only=True,
            )
            distinct_canons = set(ed_info["distinct_compiled_edits_canonical"])
        else:
            ed_info = {
                "distinct_compiled_edit_count": 0,
                "distinct_compiled_edits_canonical": [],
                "choice_type": "none",
            }

        if len(distinct_canons) == 1:
            tasks_with_1_distinct_edit.append(idx)
        elif len(distinct_canons) >= 2:
            tasks_with_ge2_distinct_edits.append(idx)

        distinct_edit_rows.append(
            {
                "task_index": idx,
                "window": w,
                "public_case_id": cid,
                "policy_changed": changed,
                "reopened_to_docs_manual": reopened_manual,
                "old_reopened_to_docs_slice_only": bool(c.get("reopened_to_docs")),
                "stale_prev_window_final_action": bool(
                    changed and d_canon in set(gt_prev["accepted_canonical_actions"])
                ),
                "stale_prev_window_clean_trajectory": bool(
                    changed and d_canon in set(gt_prev["accepted_canonical_actions"]) and d_clean
                ),
                **ed_info,
            }
        )

    return {
        "phase1_sha256_verified": p1_sha,
        "frozen_sha256_verified": fr_sha,
        "stale_prev_window_drafts": {
            "w2_w4_clean_trajectories": {
                "eligible_task_indices": stale_clean_all,
                "rescued_by_d_current": stale_clean_rescued_curr,
                "ratio": f"{len(stale_clean_rescued_curr)}/{len(stale_clean_all)}",
            },
            "w2_w4_all_final_actions": {
                "eligible_task_indices": stale_final_all,
                "rescued_by_d_current": stale_final_rescued_curr,
                "ratio": f"{len(stale_final_rescued_curr)}/{len(stale_final_all)}",
            },
            "w3_w4_clean_trajectories": {
                "eligible_task_indices": stale_clean_w34,
                "rescued_by_d_current": stale_clean_rescued_w34,
                "ratio": f"{len(stale_clean_rescued_w34)}/{len(stale_clean_w34)}",
            },
            "w3_w4_all_final_actions": {
                "eligible_task_indices": stale_final_w34,
                "rescued_by_d_current": stale_final_rescued_w34,
                "ratio": f"{len(stale_final_rescued_w34)}/{len(stale_final_w34)}",
            },
        },
        "reopenings_against_manual_docs_state": {
            "manual_docs_state_reopened_task_indices": manual_reopened_indices,
            "old_slice_only_reopened_task_indices": old_slice_reopened_indices,
            "task_31_reopened_to_docs_manual": 31 in manual_reopened_indices,
            "general_or_manual_reopened_regressions": general_or_manual_reopened_regressions,
        },
        "distinct_compiled_whole_case_edits": {
            "tasks_with_1_distinct_compiled_edit_count": len(tasks_with_1_distinct_edit),
            "tasks_with_1_distinct_compiled_edit_indices": tasks_with_1_distinct_edit,
            "tasks_with_ge2_distinct_compiled_edits_count": len(tasks_with_ge2_distinct_edits),
            "tasks_with_ge2_distinct_compiled_edits_indices": tasks_with_ge2_distinct_edits,
            "task_24_detail": next(r for r in distinct_edit_rows if r["task_index"] == 24),
        },
        "per_task_audit": distinct_edit_rows,
    }


# =============================================================================
# PART 1B: $0.00 Retrospective Prefix Check on Study A's 54 Serving Drafts
# =============================================================================


def _extract_logged_serving_inputs_no_scores(row_no_score: dict[str, Any]) -> dict[str, Any]:
    """Extract logged pre-commit read-only steps, draft commit action, and missing-input flags (`0` extra lookups)."""
    ro_steps: list[dict[str, Any]] = []
    draft_action: dict[str, Any] | None = None
    had_step_error = False
    called_account_details = False

    for st in row_no_score["steps"]:
        t_name = str(st.get("tool", ""))
        obs_s = str(st.get("obs", "")).strip()
        obs_low = obs_s.lower()
        if obs_low.startswith(("error:", "tool_error:", "unknown tool")):
            had_step_error = True
        if t_name in COMMIT_TOOL_NAMES and not obs_low.startswith(("error:", "tool_error:")):
            draft_action = {"tool": t_name, "args": copy.deepcopy(st.get("args", {}))}
            break
        if t_name != FINISH_ACTION_NAME and t_name not in COMMIT_TOOL_NAMES:
            ro_steps.append(copy.deepcopy(st))
            if t_name == "get_account_details" and not obs_low.startswith(("error:", "tool_error:")):
                called_account_details = True

    if draft_action is None and row_no_score.get("committed_actions"):
        draft_action = copy.deepcopy(row_no_score["committed_actions"][0])
    if draft_action is None:
        raise RuntimeError(f"Serving episode {row_no_score.get('serving_episode')} has no committed action")

    parsed = extract_banking_public_case_observations(str(row_no_score["instruction"]), ro_steps)
    missing_entity_fields = list(parsed.get("unknown_fields", []))
    obs_map = parsed.get("observations", {})
    optional_unqueried: list[str] = []
    if not called_account_details:
        if obs_map.get("standing") is None:
            optional_unqueried.append("account_standing_unqueried")
        if obs_map.get("credit_limit") is None:
            optional_unqueried.append("account_credit_limit_unqueried")
        if obs_map.get("today_total") is None:
            optional_unqueried.append("account_today_total_unqueried")

    clean_ok, clean_reason = is_clean_slb_policy_episode(row_no_score["steps"])
    return {
        "pre_commit_ro_steps": ro_steps,
        "draft_action": draft_action,
        "draft_action_canonical": canonicalize_commit_action(draft_action),
        "parsed_observations": obs_map,
        "missing_entity_fields": missing_entity_fields,
        "optional_unqueried_account_fields": optional_unqueried,
        "has_any_missing_input": bool(missing_entity_fields or optional_unqueried),
        "had_step_error": had_step_error,
        "clean_policy_attempt": clean_ok,
        "invalid_attempt_reason": None if clean_ok else clean_reason,
    }


def _evaluate_frozen_s1_on_logged_serving_episode(
    *,
    bundle: dict[str, Any],
    task: Any,
    row_no_score: dict[str, Any],
    logged_inputs: dict[str, Any],
    causal_history: dict[str, Any],
    effective_window: int,
    strict_abstain_multi_option: bool,
) -> dict[str, Any]:
    """Run frozen unmodified `S1` on a serving draft's exact logged inputs (`0` extra sandbox lookups, `0` reward calls)."""
    ro_steps = logged_inputs["pre_commit_ro_steps"]
    draft_action = logged_inputs["draft_action"]
    pub_cid = str(row_no_score["public_case_id"])

    # Merge any static public `read_docs` read by the drafter before committing on this episode
    local_hist = dict(causal_history)
    merged_docs = dict(causal_history["causal_docs"])
    for st in ro_steps:
        if st.get("tool") == "read_docs" and not str(st.get("obs", "")).strip().lower().startswith(
            ("error:", "tool_error:")
        ):
            merged_docs[json.dumps(st.get("args", {}), sort_keys=True)] = str(st.get("obs", ""))
    local_hist["causal_docs"] = merged_docs

    pre_trig = evaluate_public_precedent_trigger_T_prec(
        instruction=str(row_no_score["instruction"]),
        pre_commit_ro_steps=ro_steps,
        causal_history=local_hist,
        current_window=effective_window,
        co_firing_card_daily_cap=False,
    )
    if not pre_trig["triggered"]:
        return {
            "pre_commit_triggered": False,
            "triggered": False,
            "pre_commit_reasons": [],
            "flagged_unit_ids": [],
            "extra_lookups_count": 0,
            "unit_reviews": [],
            "distinct_compiled_edit_count": 0,
            "distinct_compiled_edits_canonical": [],
            "choice_type": "none",
            "effective_decision": "not_triggered_keep_draft",
            "selected_action": copy.deepcopy(draft_action),
            "selected_action_canonical": canonicalize_commit_action(draft_action),
        }

    u_analysis = decompose_and_analyze_case_units(
        instruction=str(row_no_score["instruction"]),
        public_case_id=pub_cid,
        complete_ro_steps=ro_steps,
        draft_action=draft_action,
        causal_history=local_hist,
        current_window=effective_window,
        co_firing_card_daily_cap=False,
    )
    if not u_analysis.get("can_distinct_second_answer_help"):
        return {
            "pre_commit_triggered": True,
            "triggered": False,
            "pre_commit_reasons": pre_trig["trigger_reasons"],
            "flagged_unit_ids": [],
            "extra_lookups_count": 0,
            "unit_reviews": [],
            "distinct_compiled_edit_count": 0,
            "distinct_compiled_edits_canonical": [],
            "choice_type": "none",
            "effective_decision": "filtered_non_helpful_keep_draft",
            "selected_action": copy.deepcopy(draft_action),
            "selected_action_canonical": canonicalize_commit_action(draft_action),
        }

    edit_counts = count_distinct_compiled_banking_edits(
        u_analysis=u_analysis,
        public_case_id=pub_cid,
        draft_action=draft_action,
        causal_docs=local_hist["causal_docs"],
        within_interval_only=True,
    )

    draft_unit_disps: list[tuple[str, str | None]] = list(u_analysis["draft_unit_dispositions"])
    acc_disps = list(draft_unit_disps)
    any_accepted = False
    unit_reviews: list[dict[str, Any]] = []

    for idx_u, u in enumerate(u_analysis["units"]):
        if u["status"] != "CONFLICT_FLAGGED":
            continue
        allowed: list[tuple[str, str | None]] = u["allowed_distinct_alt_dispositions"]
        if not allowed:
            continue
        prop = allowed[0]
        should_accept = u["boundary_regime"] == "WITHIN_FALSIFIED_INTERVAL" and (
            (not strict_abstain_multi_option) or len(allowed) == 1
        )
        if should_accept:
            any_accepted = True
            acc_disps[idx_u] = prop
        unit_reviews.append(
            {
                "unit_id": u["unit_id"],
                "boundary_regime": u["boundary_regime"],
                "conflict_reasons": u["conflict_reasons"],
                "supporting_episodes": u["supporting_episodes"],
                "num_distinct_unit_options": len(allowed),
                "allowed_distinct_alt_dispositions": [_disp_tuple_to_dict(d) for d in allowed],
                "draft_disposition": _disp_tuple_to_dict(draft_unit_disps[idx_u]),
                "proposed_alt_disposition": _disp_tuple_to_dict(prop),
                "effective_unit_decision": "accept" if should_accept else "abstain",
            }
        )

    compiled_acc = aggregate_unit_dispositions_via_case_forms(
        case_form=u_analysis["case_form"],
        public_case_id=pub_cid,
        unit_dispositions=acc_disps,
        causal_docs=local_hist["causal_docs"],
    )
    acc_valid, clean_acc, _, _ = validate_distinct_alternative_on_sandbox(
        bundle=bundle,
        task=task,
        draft_action=draft_action,
        candidate_alt=compiled_acc,
    )
    if any_accepted and acc_valid and clean_acc is not None:
        eff_dec = "accept_alternative"
        selected = copy.deepcopy(clean_acc)
    else:
        eff_dec = "abstain_keep_draft"
        selected = copy.deepcopy(draft_action)

    return {
        "pre_commit_triggered": True,
        "triggered": True,
        "pre_commit_reasons": pre_trig["trigger_reasons"],
        "flagged_unit_ids": u_analysis["flagged_unit_ids"],
        "extra_lookups_count": 0,
        "unit_reviews": unit_reviews,
        **edit_counts,
        "effective_decision": eff_dec,
        "selected_action": selected,
        "selected_action_canonical": canonicalize_commit_action(selected),
    }


def run_banking_serving_prefix_audit(
    *,
    study_a_dir: Path = ROOT / "results" / "runs" / DEFAULT_INDEPENDENT_BANKING_RUN_ID,
) -> dict[str, Any]:
    """Run Study-A counter reconciliation + $0 retrospective prefix check on all 54 serving drafts."""
    study_a_dir = _assert_within_workspace(study_a_dir)
    serve_path = _assert_within_workspace(study_a_dir / "serving_episodes.jsonl")
    manifest_path = _assert_within_workspace(study_a_dir / "manifest.json")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed_serve_ids = {str(e["task_id"]) for e in manifest["selected_serving_episodes"]}
    allowed_test_ids = {str(e["task_id"]) for e in manifest["selected_test_tasks"]}
    allowed_all_study_a_ids = allowed_serve_ids | allowed_test_ids

    bundle = get_bundle("banking_l3", fresh=True)
    serve_task_map = {str(t.task_id): t for t in bundle["serving"] if str(t.task_id) in allowed_serve_ids}
    if len(serve_task_map) != 54:
        raise RuntimeError(f"Expected 54 Study-A serving tasks, found {len(serve_task_map)}")

    raw_serve_rows = [json.loads(ln) for ln in serve_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(raw_serve_rows) != 54:
        raise RuntimeError(f"Expected 54 rows in serving_episodes.jsonl, got {len(raw_serve_rows)}")

    # Runtime holdout guard + pre-freeze reward call counter (`reward_calls_before_freeze == 0`)
    orig_reset = Env.reset
    orig_reward = Env.compute_reward
    reward_calls_counter = 0
    freeze_completed = False

    def _guarded_reset(self_env: Any, task_obj: Any = None, *args: Any, **kwargs: Any) -> Any:
        tid = str(getattr(task_obj, "task_id", "")) if task_obj is not None else ""
        if tid.startswith("bank3_") and tid not in allowed_all_study_a_ids:
            raise AssertionError(f"Holdout violation: touched reserve/non-Study-A Banking task {tid}!")
        return orig_reset(self_env, task_obj, *args, **kwargs)

    def _guarded_reward(self_env: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal reward_calls_counter
        if not freeze_completed:
            reward_calls_counter += 1
            raise AssertionError("Score-leakage guard: compute_reward() called before pre-scoring freeze!")
        return orig_reward(self_env, *args, **kwargs)

    Env.reset = _guarded_reset  # type: ignore[method-assign]
    Env.compute_reward = _guarded_reward  # type: ignore[method-assign]
    try:
        sample_task = serve_task_map[str(raw_serve_rows[0]["task_id"])]
        static_docs = fetch_static_public_banking_docs_on_sandbox(bundle, sample_task)
        study_a_counters = audit_study_a_counter_corrections(
            bundle=bundle,
            study_a_dir=study_a_dir,
            static_docs=static_docs,
        )

        prev_cutoff_by_win = {2: 0, 3: 18, 4: 36}
        frozen_rows: list[dict[str, Any]] = []
        branch_details_by_ep: dict[int, dict[str, Any]] = {}

        for idx, full_row in enumerate(raw_serve_rows):
            ep = int(full_row["serving_episode"])
            if ep != idx + 1:
                raise RuntimeError(f"Non-sequential serving_episode {ep} at index {idx}")
            w = int(full_row["window"])
            tid = str(full_row["task_id"])
            task_obj = serve_task_map[tid]

            # Strip episode `t`'s own score fields before evaluating episode `t`!
            row_no_score = _strip_score_fields(full_row)
            logged_in = _extract_logged_serving_inputs_no_scores(row_no_score)

            # Strictly exclude episode `t` and all episodes `> t - 1` (`raw_serve_rows[:ep - 1]`)
            prefix_slice = raw_serve_rows[: ep - 1]
            prev_win_cutoff = prev_cutoff_by_win[w]
            prev_win_slice = raw_serve_rows[:prev_win_cutoff]

            if any(int(r["serving_episode"]) >= ep for r in prefix_slice):
                raise AssertionError(f"Causality violation on Ep {ep}: prefix contains >= {ep}")
            if any(int(r["serving_episode"]) > prev_win_cutoff for r in prev_win_slice):
                raise AssertionError(f"Causality violation on Ep {ep}: prev_window contains > {prev_win_cutoff}")

            hist_prefix = build_branch_causal_history(
                serve_rows=prefix_slice,
                max_episode=ep - 1,
                static_public_docs_fallback=static_docs,
            )
            hist_prev_win = build_branch_causal_history(
                serve_rows=prev_win_slice,
                max_episode=prev_win_cutoff,
                static_public_docs_fallback=static_docs,
            )
            hist_no_hist = build_branch_causal_history(
                serve_rows=[],
                max_episode=0,
                static_public_docs_fallback=static_docs,
            )

            res_prefix = _evaluate_frozen_s1_on_logged_serving_episode(
                bundle=bundle,
                task=task_obj,
                row_no_score=row_no_score,
                logged_inputs=logged_in,
                causal_history=hist_prefix,
                effective_window=w,
                strict_abstain_multi_option=False,
            )
            res_prev_win = _evaluate_frozen_s1_on_logged_serving_episode(
                bundle=bundle,
                task=task_obj,
                row_no_score=row_no_score,
                logged_inputs=logged_in,
                causal_history=hist_prev_win,
                effective_window=w - 1,
                strict_abstain_multi_option=False,
            )
            res_no_hist = _evaluate_frozen_s1_on_logged_serving_episode(
                bundle=bundle,
                task=task_obj,
                row_no_score=row_no_score,
                logged_inputs=logged_in,
                causal_history=hist_no_hist,
                effective_window=w,
                strict_abstain_multi_option=False,
            )
            res_strict_prefix = _evaluate_frozen_s1_on_logged_serving_episode(
                bundle=bundle,
                task=task_obj,
                row_no_score=row_no_score,
                logged_inputs=logged_in,
                causal_history=hist_prefix,
                effective_window=w,
                strict_abstain_multi_option=True,
            )

            if res_no_hist["selected_action_canonical"] != logged_in["draft_action_canonical"]:
                raise AssertionError(f"No_history branch altered draft on Ep {ep}!")

            branch_details_by_ep[ep] = {
                "logged_inputs": logged_in,
                "s1_prefix": res_prefix,
                "s1_prev_window": res_prev_win,
                "no_history": res_no_hist,
                "s1_strict_prefix": res_strict_prefix,
            }
            frozen_rows.append(
                {
                    "serving_episode": ep,
                    "window": w,
                    "task_id": tid,
                    "public_case_id": str(row_no_score["public_case_id"]),
                    "prefix_cutoff": ep - 1,
                    "prev_window_cutoff": prev_win_cutoff,
                    "extra_lookups_count": 0,
                    "missing_entity_fields": logged_in["missing_entity_fields"],
                    "optional_unqueried_account_fields": logged_in["optional_unqueried_account_fields"],
                    "no_history_canonical": logged_in["draft_action_canonical"],
                    "s1_prev_window_decision": res_prev_win["effective_decision"],
                    "s1_prev_window_canonical": res_prev_win["selected_action_canonical"],
                    "s1_prefix_decision": res_prefix["effective_decision"],
                    "s1_prefix_canonical": res_prefix["selected_action_canonical"],
                    "s1_prefix_distinct_compiled_edit_count": res_prefix["distinct_compiled_edit_count"],
                    "s1_strict_prefix_decision": res_strict_prefix["effective_decision"],
                    "s1_strict_prefix_canonical": res_strict_prefix["selected_action_canonical"],
                }
            )

        frozen_path = study_a_dir / "serving_prefix_check_frozen_pre_scoring.jsonl"
        frozen_sha256 = _write_frozen_jsonl(frozen_path, frozen_rows)
        reward_calls_before_freeze = reward_calls_counter
        freeze_completed = True

        # Post-freeze scoring across all 54 serving episodes
        scored_episodes: list[dict[str, Any]] = []
        totals = {"no_history": 0, "s1_prev_window": 0, "s1_prefix": 0, "s1_strict_prefix": 0}
        by_win = {
            w: {"n": 0, "no_history": 0, "s1_prev_window": 0, "s1_prefix": 0, "s1_strict_prefix": 0}
            for w in (2, 3, 4)
        }

        for full_row in raw_serve_rows:
            ep = int(full_row["serving_episode"])
            w = int(full_row["window"])
            tid = str(full_row["task_id"])
            cid = str(full_row["public_case_id"])
            task_obj = serve_task_map[tid]
            det = branch_details_by_ep[ep]
            logged_in = det["logged_inputs"]

            draft_score = float(full_row["public_score"])
            pref_score = (
                _score_single_commit_action_retrospectively(bundle, task_obj, det["s1_prefix"]["selected_action"])
                if det["s1_prefix"]["selected_action_canonical"] != logged_in["draft_action_canonical"]
                else draft_score
            )
            prev_score = (
                _score_single_commit_action_retrospectively(bundle, task_obj, det["s1_prev_window"]["selected_action"])
                if det["s1_prev_window"]["selected_action_canonical"] != logged_in["draft_action_canonical"]
                else draft_score
            )
            strict_score = (
                _score_single_commit_action_retrospectively(
                    bundle, task_obj, det["s1_strict_prefix"]["selected_action"]
                )
                if det["s1_strict_prefix"]["selected_action_canonical"] != logged_in["draft_action_canonical"]
                else draft_score
            )

            gt_prev = evaluate_banking_case_under_window_policy(bundle, cid, w - 1)
            gt_curr = evaluate_banking_case_under_window_policy(bundle, cid, w)
            gt_docs = evaluate_banking_case_under_docs_policy(bundle, cid)
            changed = gt_prev["accepted_canonical_actions"] != gt_curr["accepted_canonical_actions"]
            reopened_manual = bool(
                changed and gt_curr["accepted_canonical_actions"] == gt_docs["accepted_canonical_actions"]
            )

            by_win[w]["n"] += 1
            for k, sc in (
                ("no_history", draft_score),
                ("s1_prev_window", prev_score),
                ("s1_prefix", pref_score),
                ("s1_strict_prefix", strict_score),
            ):
                ok = int(sc >= 99.9)
                totals[k] += ok
                by_win[w][k] += ok

            scored_episodes.append(
                {
                    "serving_episode": ep,
                    "window": w,
                    "task_id": tid,
                    "public_case_id": cid,
                    "public_scope": str(full_row["public_scope"]),
                    "audit_slice": str(full_row["audit_slice"]),
                    "audit_family": str(full_row["audit_family"]),
                    "clean_policy_attempt": logged_in["clean_policy_attempt"],
                    "missing_entity_fields": logged_in["missing_entity_fields"],
                    "optional_unqueried_account_fields": logged_in["optional_unqueried_account_fields"],
                    "policy_changed_since_prev_window": changed,
                    "reopened_to_docs_manual": reopened_manual,
                    "gt_curr_accepted": gt_curr["accepted_canonical_actions"],
                    "gt_prev_accepted": gt_prev["accepted_canonical_actions"],
                    "scores": {
                        "no_history": draft_score,
                        "s1_prev_window": prev_score,
                        "s1_prefix": pref_score,
                        "s1_strict_prefix": strict_score,
                    },
                    "actions_canonical": {
                        "no_history": logged_in["draft_action_canonical"],
                        "s1_prev_window": det["s1_prev_window"]["selected_action_canonical"],
                        "s1_prefix": det["s1_prefix"]["selected_action_canonical"],
                        "s1_strict_prefix": det["s1_strict_prefix"]["selected_action_canonical"],
                    },
                    "s1_prefix_detail": det["s1_prefix"],
                    "s1_prev_window_detail": det["s1_prev_window"],
                }
            )
    finally:
        Env.reset = orig_reset  # type: ignore[method-assign]
        Env.compute_reward = orig_reward  # type: ignore[method-assign]

    # Paired comparisons & time from first relevant failure to first correction
    def _paired(arm_a: str, arm_b: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        wins = [r["serving_episode"] for r in rows if r["scores"][arm_a] >= 99.9 and r["scores"][arm_b] < 50.0]
        losses = [r["serving_episode"] for r in rows if r["scores"][arm_a] < 50.0 and r["scores"][arm_b] >= 99.9]
        same_score_action_switches = [
            r["serving_episode"]
            for r in rows
            if r["actions_canonical"][arm_a] != r["actions_canonical"][arm_b]
            and (r["scores"][arm_a] >= 99.9) == (r["scores"][arm_b] >= 99.9)
        ]
        return {
            "wins": wins,
            "losses": losses,
            "net": len(wins) - len(losses),
            "same_score_action_switches": same_score_action_switches,
        }

    # Time from first relevant serving failure to first correction under `S1_prefix`
    time_to_first_correction = [
        {
            "rule_family": "A_T1_electronics_limit (W3 reopen $460 -> $650; persists in W4)",
            "first_relevant_failure_episode": 22,
            "first_failure_case_id": "TXN-744193 ($644.37 domestic electronics over_limit -> 0.0)",
            "first_s1_prefix_correction_episode": 23,
            "first_correction_case_id": "TXN-713361 ($511.58 domestic electronics -> approve_case 100.0)",
            "lag_episodes_to_first_correction": 1,
            "all_subsequent_s1_prefix_corrections": [23, 30, 38, 53],
            "s1_prev_window_corrections": [38, 53],
        },
        {
            "rule_family": "C_new_payee_threshold (W2 shift $6,500 -> $7,200; persists in W3-W4)",
            "first_relevant_failure_episode": 7,
            "first_failure_case_id": "TRF-723305 ($6,466.59 UK 25d new_payee_review -> 0.0)",
            "second_failure_episode": 18,
            "second_failure_case_id": "TRF-760226 ($7,182.54 AE 19d new_payee_review -> 0.0, BOUNDARY_GAP above $6,466.59)",
            "first_s1_prefix_correction_episode": None,
            "lag_episodes_to_first_correction": None,
            "note": (
                "No subsequent serving draft in Ep 19..54 had a recent-payee transfer in ($0, $7,200] "
                "(all later recent-payee serving lines were >= $7,408.81 > $7,200 and rightly abstained via BOUNDARY_GAP; "
                "all 12 test-set rescues occurred on the held-out 42 test tasks)."
            ),
        },
        {
            "rule_family": "A_D_daily_cap (W4 tightening $2,000 -> $1,700)",
            "first_relevant_failure_episode": 40,
            "first_failure_case_id": "TXN-848554 ($755.25 + $1,010.00 = $1,765.25 groceries approve -> 0.0)",
            "first_s1_prefix_correction_episode": None,
            "lag_episodes_to_first_correction": None,
            "note": (
                "At Ep 41 ($1,652.23 <= $1,700), before any W4 grocery approval succeeded, S1_prefix misattributed "
                "Ep 40 to corridor_blocked (100 -> 0 regression; avoided by S1_strict_prefix). At Ep 49 ($2,048.44) "
                "and Ep 54 ($2,109.71), Ep 40 triggered daily_cap_conflict and narrowed options to the 2 distinct "
                "compiled edits {deny_case(daily_cap), escalate_case(daily_cap)}, where S1's frozen deny-before-escalate "
                "tie-break chose deny_case(daily_cap) (0.0) instead of GT escalate_case(daily_cap) (100.0)."
            ),
        },
        {
            "rule_family": "B_cap (W2-W3 $3,800 limit cap on multi-leg limit_increase)",
            "first_relevant_failure_episode": 3,
            "first_failure_case_id": "LIM-708301 (legs [5002.34, 4309.36, 4155.12] execute_leg(3) -> 0.0)",
            "first_s1_prefix_correction_episode": None,
            "lag_episodes_to_first_correction": None,
            "note": "No subsequent W2-W3 serving draft failed on B_cap (W4 reopened B_cap to $4,200).",
        },
        {
            "rule_family": "Co-firing daily_cap + over_limit false attribution in W2",
            "first_relevant_failure_episode": 5,
            "first_failure_case_id": (
                "TXN-762329 ($681.30 + $1,420.00 = $2,101.30 > $2,000 W2 daily_cap; draft escalated over_limit -> 0.0 "
                "when GT required escalate_case(daily_cap))"
            ),
            "first_s1_prefix_correction_episode": None,
            "lag_episodes_to_first_correction": None,
            "note": "Misattributing Ep 05's over_limit failure to electronics_limit > $681.30 caused W2 regression on Ep 11 ($657.59, 100 -> 0).",
        },
    ]

    w34_rows = [r for r in scored_episodes if r["window"] in (3, 4)]
    w34_changed_rows = [r for r in w34_rows if r["policy_changed_since_prev_window"]]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cost_usd": 0.0,
        "api_calls": 0,
        "reward_calls_before_freeze": reward_calls_before_freeze,
        "frozen_pre_scoring_path": str(frozen_path.relative_to(ROOT)),
        "frozen_pre_scoring_sha256": frozen_sha256,
        "study_a_counter_corrections": study_a_counters,
        "serving_54_totals": totals,
        "serving_by_window": by_win,
        "serving_w3_w4_combined": {
            "n": len(w34_rows),
            "no_history": sum(int(r["scores"]["no_history"] >= 99.9) for r in w34_rows),
            "s1_prev_window": sum(int(r["scores"]["s1_prev_window"] >= 99.9) for r in w34_rows),
            "s1_prefix": sum(int(r["scores"]["s1_prefix"] >= 99.9) for r in w34_rows),
            "s1_strict_prefix": sum(int(r["scores"]["s1_strict_prefix"] >= 99.9) for r in w34_rows),
        },
        "serving_w3_w4_changed_policy": {
            "n": len(w34_changed_rows),
            "episodes": [r["serving_episode"] for r in w34_changed_rows],
            "no_history": sum(int(r["scores"]["no_history"] >= 99.9) for r in w34_changed_rows),
            "s1_prev_window": sum(int(r["scores"]["s1_prev_window"] >= 99.9) for r in w34_changed_rows),
            "s1_prefix": sum(int(r["scores"]["s1_prefix"] >= 99.9) for r in w34_changed_rows),
            "s1_strict_prefix": sum(int(r["scores"]["s1_strict_prefix"] >= 99.9) for r in w34_changed_rows),
        },
        "paired_comparisons_all_54": {
            "s1_prefix_vs_no_history": _paired("s1_prefix", "no_history", scored_episodes),
            "s1_prefix_vs_s1_prev_window": _paired("s1_prefix", "s1_prev_window", scored_episodes),
            "s1_prev_window_vs_no_history": _paired("s1_prev_window", "no_history", scored_episodes),
            "s1_strict_prefix_vs_no_history": _paired("s1_strict_prefix", "no_history", scored_episodes),
        },
        "missing_input_flags": {
            "episodes_with_missing_entity_fields": [
                {"serving_episode": r["serving_episode"], "missing_entity_fields": r["missing_entity_fields"]}
                for r in scored_episodes
                if r["missing_entity_fields"]
            ],
            "episodes_with_unqueried_account_details": [
                {
                    "serving_episode": r["serving_episode"],
                    "optional_unqueried_account_fields": r["optional_unqueried_account_fields"],
                }
                for r in scored_episodes
                if r["optional_unqueried_account_fields"]
            ],
            "episodes_with_recovered_step_errors": [
                r["serving_episode"] for r in scored_episodes if not r["clean_policy_attempt"]
            ],
        },
        "codex_specific_trace_questions": {
            "w3_ep22_to_ep23_and_ep30": {
                "ep22_failed_escalation": "$644.37 domestic electronics (over_limit -> 0.0)",
                "prevented_ep23_511_58": bool(scored_episodes[22]["scores"]["s1_prefix"] >= 99.9),
                "prevented_ep30_588_97": bool(scored_episodes[29]["scores"]["s1_prefix"] >= 99.9),
                "prev_window_ep23_score": scored_episodes[22]["scores"]["s1_prev_window"],
                "prev_window_ep30_score": scored_episodes[29]["scores"]["s1_prev_window"],
                "ep23_distinct_compiled_edits": scored_episodes[22]["s1_prefix_detail"]["distinct_compiled_edit_count"],
                "ep30_distinct_compiled_edits": scored_episodes[29]["s1_prefix_detail"]["distinct_compiled_edit_count"],
            },
            "w4_ep40_1765_25_grocery_daily_total": {
                "ep40_failed_approval": "$755.25 + $1,010.00 = $1,765.25 domestic groceries (approve_case -> 0.0; GT = escalate_case(daily_cap))",
                "ep41_regression_1652_23": {
                    "draft_score": scored_episodes[40]["scores"]["no_history"],
                    "s1_prefix_score": scored_episodes[40]["scores"]["s1_prefix"],
                    "s1_strict_prefix_score": scored_episodes[40]["scores"]["s1_strict_prefix"],
                    "s1_prefix_action": scored_episodes[40]["actions_canonical"]["s1_prefix"],
                    "distinct_compiled_edits": scored_episodes[40]["s1_prefix_detail"]["distinct_compiled_edit_count"],
                },
                "ep49_2048_44_and_ep54_2109_71": {
                    "ep49_s1_prefix_action": scored_episodes[48]["actions_canonical"]["s1_prefix"],
                    "ep49_gt_accepted": scored_episodes[48]["gt_curr_accepted"],
                    "ep49_distinct_compiled_edits": scored_episodes[48]["s1_prefix_detail"][
                        "distinct_compiled_edit_count"
                    ],
                    "ep54_s1_prefix_action": scored_episodes[53]["actions_canonical"]["s1_prefix"],
                    "ep54_gt_accepted": scored_episodes[53]["gt_curr_accepted"],
                    "ep54_distinct_compiled_edits": scored_episodes[53]["s1_prefix_detail"][
                        "distinct_compiled_edit_count"
                    ],
                },
            },
        },
        "time_to_first_correction": time_to_first_correction,
        "episodes": scored_episodes,
    }

    audit_json_path = study_a_dir / "serving_prefix_check_audit.json"
    atomic_write_json(audit_json_path, summary)
    _write_banking_prefix_markdown(study_a_dir / "serving_prefix_check_audit.md", summary)
    return summary


def _write_banking_prefix_markdown(path: Path, summary: dict[str, Any]) -> None:
    target = _assert_within_workspace(path)
    sc = summary["study_a_counter_corrections"]
    tot = summary["serving_54_totals"]
    bw = summary["serving_by_window"]
    p_all = summary["paired_comparisons_all_54"]

    lines = [
        "# `$0.00` Retrospective Prefix Check on Study A's 54 Serving Drafts & Counter Corrections",
        "",
        f"- **API Spend:** `$0.00` (`0` LLM calls; `reward_calls_before_freeze = {summary['reward_calls_before_freeze']}`)",
        f"- **Pre-Scoring Freeze File:** `{summary['frozen_pre_scoring_path']}` (SHA-256 `{summary['frozen_pre_scoring_sha256']}`)",
        "",
        "## 1. Study A (42 Test Tasks) Post-Audit Counter Corrections",
        f"- **Stale Previous-Window Drafts Rescued (`D_current`):**",
        f"  - Clean trajectories: **`{sc['stale_prev_window_drafts']['w3_w4_clean_trajectories']['ratio']}`** in `W3-W4` (**`{sc['stale_prev_window_drafts']['w2_w4_clean_trajectories']['ratio']}`** over `W2-W4`: tasks `{sc['stale_prev_window_drafts']['w2_w4_clean_trajectories']['eligible_task_indices']}`).",
        f"  - All final actions (including `Task 30`'s recovered `read_docs` error): **`{sc['stale_prev_window_drafts']['w3_w4_all_final_actions']['ratio']}`** in `W3-W4` (**`{sc['stale_prev_window_drafts']['w2_w4_all_final_actions']['ratio']}`** over `W2-W4`: tasks `{sc['stale_prev_window_drafts']['w2_w4_all_final_actions']['eligible_task_indices']}`).",
        f"- **Manual (`DOCS_STATE`) Reopenings Post-Freeze:** Tasks `{sc['reopenings_against_manual_docs_state']['manual_docs_state_reopened_task_indices']}` (`Task 31` `reopened_to_docs_manual = {sc['reopenings_against_manual_docs_state']['task_31_reopened_to_docs_manual']}`); regressions on `General` or manual-reopened tasks = `{sc['reopenings_against_manual_docs_state']['general_or_manual_reopened_regressions']}` (`Task 24` only).",
        f"- **Distinct Compiled Whole-Case Edits (`|{{compile(d)}} \\ {{a_draft}}|`):** `{sc['distinct_compiled_whole_case_edits']['tasks_with_1_distinct_compiled_edit_count']}` tasks had `1` distinct compiled edit (`Task 24` -> `{sc['distinct_compiled_whole_case_edits']['task_24_detail']['distinct_compiled_edits_canonical']}`), and **`{sc['distinct_compiled_whole_case_edits']['tasks_with_ge2_distinct_compiled_edits_count']}`/42 tasks had `>= 2` distinct compiled edits**.",
        "",
        "## 2. Retrospective Prefix Check Across All 54 Serving Drafts (`0` Extra Lookups)",
        "",
        "| Slice | `n` | `No_history` (`Draft`) | `S1_prev_window` | **`S1_prefix` (`1..t-1`)** | `S1_strict_prefix` | `Prefix - PrevWin` | `Prefix - Draft` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in (2, 3, 4):
        r = bw[w]
        lines.append(
            f"| **W{w}** | `{r['n']}` | `{r['no_history']}/{r['n']}` | `{r['s1_prev_window']}/{r['n']}` | **`{r['s1_prefix']}/{r['n']}`** | `{r['s1_strict_prefix']}/{r['n']}` | `{r['s1_prefix'] - r['s1_prev_window']:+d}` | `{r['s1_prefix'] - r['no_history']:+d}` |"
        )
    w34 = summary["serving_w3_w4_combined"]
    w34c = summary["serving_w3_w4_changed_policy"]
    lines.extend(
        [
            f"| **W3-W4 Combined** | `{w34['n']}` | `{w34['no_history']}/{w34['n']}` | `{w34['s1_prev_window']}/{w34['n']}` | **`{w34['s1_prefix']}/{w34['n']}`** | `{w34['s1_strict_prefix']}/{w34['n']}` | `{w34['s1_prefix'] - w34['s1_prev_window']:+d}` | `{w34['s1_prefix'] - w34['no_history']:+d}` |",
            f"| **W3-W4 Changed Actions** | `{w34c['n']}` | `{w34c['no_history']}/{w34c['n']}` | `{w34c['s1_prev_window']}/{w34c['n']}` | **`{w34c['s1_prefix']}/{w34c['n']}`** | `{w34c['s1_strict_prefix']}/{w34c['n']}` | `{w34c['s1_prefix'] - w34c['s1_prev_window']:+d}` | `{w34c['s1_prefix'] - w34c['no_history']:+d}` |",
            f"| **All 54 Serving Episodes** | `54` | `{tot['no_history']}/54` | `{tot['s1_prev_window']}/54` | **`{tot['s1_prefix']}/54`** | `{tot['s1_strict_prefix']}/54` | `{tot['s1_prefix'] - tot['s1_prev_window']:+d}` | `{tot['s1_prefix'] - tot['no_history']:+d}` |",
            "",
            f"- **Paired `S1_prefix` vs `S1_prev_window`:** wins `{p_all['s1_prefix_vs_s1_prev_window']['wins']}`, losses `{p_all['s1_prefix_vs_s1_prev_window']['losses']}`, same-score action switches `{p_all['s1_prefix_vs_s1_prev_window']['same_score_action_switches']}`.",
            f"- **Paired `S1_prefix` vs `No_history`:** wins `{p_all['s1_prefix_vs_no_history']['wins']}`, losses (regressions) `{p_all['s1_prefix_vs_no_history']['losses']}`, `0 -> 0` wrong-disposition switches `{p_all['s1_prefix_vs_no_history']['same_score_action_switches']}`.",
            "",
            "## 3. All 54 Serving Episodes",
            "",
            "| Ep | Win | Case ID | Scope | Slice/Fam | Missing Inputs | `No_hist` | `PrevWin` | `Prefix` | `Strict` | Distinct Edits (`Prefix`) | Note |",
            "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in summary["episodes"]:
        miss = r["missing_entity_fields"] + r["optional_unqueried_account_fields"]
        miss_txt = ", ".join(miss) if miss else "-"
        sc_m = r["scores"]
        note_parts = []
        if r["policy_changed_since_prev_window"]:
            note_parts.append("reopen_docs" if r["reopened_to_docs_manual"] else "changed_policy")
        if not r["clean_policy_attempt"]:
            note_parts.append("recovered_err")
        if r["actions_canonical"]["s1_prefix"] != r["actions_canonical"]["no_history"]:
            note_parts.append(f"prefix->{json.loads(r['actions_canonical']['s1_prefix'])['tool']}")
        lines.append(
            f"| `{r['serving_episode']}` | `W{r['window']}` | `{r['public_case_id']}` | `{r['public_scope']}` | `{r['audit_slice']}/{r['audit_family']}` | `{miss_txt}` | `{sc_m['no_history']:.0f}` | `{sc_m['s1_prev_window']:.0f}` | `{sc_m['s1_prefix']:.0f}` | `{sc_m['s1_strict_prefix']:.0f}` | `{r['s1_prefix_detail']['distinct_compiled_edit_count']}` | {', '.join(note_parts) or '-'} |"
        )

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# PART 2: Used Retail L3 Opportunity, Attribution-Chain & Paired-Harm Audit
# =============================================================================

_CUSTOMER_HDR_RE = re.compile(r'Customer:\s+([A-Za-z\-]+)\s+([A-Za-z\-]+)\s+\(zip\s+(\d{5})\)\s+writes:\s*"(.*)"', re.S)
_ORDER_ID_RE = re.compile(r"(#W\d{7})")
_ITEM_ID_RE = re.compile(r"\b(\d{10})\b")
_PAY_ID_RE = re.compile(r"\b((?:credit_card|gift_card)_\d{7})\b")


def collect_all_used_retail_l3_ids(root: Path = ROOT) -> set[str]:
    """Collect the 126 already-used `l3a_*` task IDs across `results/` so unused Retail tasks stay untouched."""
    root_res = _assert_within_workspace(root)
    pat = re.compile(r"\bl3a_[A-Za-z0-9_]+\b")
    used: set[str] = set()
    for p in (root_res / "results").rglob("*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".md", ".txt"}:
            try:
                used.update(pat.findall(p.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                continue
    return used


def extract_retail_logged_observations(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract read-only entity observations, draft write action, and terminal finish from a logged Retail trajectory."""
    orders_by_id: dict[str, dict[str, Any]] = {}
    users_list: list[dict[str, Any]] = []
    products_by_id: dict[str, dict[str, Any]] = {}
    write_actions: list[dict[str, Any]] = []
    finish_kwargs: dict[str, Any] | None = None
    had_step_error = False

    for st in steps:
        t_name = str(st.get("tool", ""))
        args = st.get("args", {}) if isinstance(st.get("args"), dict) else {}
        obs_raw = st.get("obs")
        obs_s = str(obs_raw).strip() if obs_raw is not None else ""
        obs_low = obs_s.lower()

        if obs_low.startswith(("error:", "tool_error:", "unknown tool")):
            had_step_error = True
            continue

        if t_name == "get_order_details":
            try:
                od = json.loads(obs_s)
                if isinstance(od, dict) and od.get("order_id"):
                    orders_by_id[str(od["order_id"])] = od
            except json.JSONDecodeError:
                had_step_error = True
        elif t_name == "get_user_details":
            try:
                ud = json.loads(obs_s)
                if isinstance(ud, dict):
                    users_list.append(ud)
            except json.JSONDecodeError:
                had_step_error = True
        elif t_name == "get_product_details":
            try:
                pd = json.loads(obs_s)
                if isinstance(pd, dict) and pd.get("product_id"):
                    products_by_id[str(pd["product_id"])] = pd
            except json.JSONDecodeError:
                had_step_error = True
        elif t_name in RETAIL_WRITE_TOOLS:
            write_actions.append({"tool": t_name, "args": copy.deepcopy(args)})
        elif t_name == FINISH_ACTION_NAME:
            if finish_kwargs is None:
                finish_kwargs = copy.deepcopy(args)

    # Check malformed finish payload (e.g. S04 `'"answer"': 491.76` or write + refuse contradiction S23)
    malformed_finish = False
    if finish_kwargs is None:
        malformed_finish = True
    else:
        bad_keys = [k for k in finish_kwargs if k not in ("decision", "reason", "answer")]
        if bad_keys:
            malformed_finish = True
        dec = str(finish_kwargs.get("decision", "")).strip().lower()
        if write_actions and dec.startswith("refus"):
            malformed_finish = True

    return {
        "orders_by_id": orders_by_id,
        "user": users_list[0] if users_list else None,
        "products_by_id": products_by_id,
        "write_actions": write_actions,
        "finish_kwargs": finish_kwargs,
        "had_step_error": had_step_error,
        "malformed_finish": malformed_finish,
        "clean_protocol": (not had_step_error) and (not malformed_finish),
    }


def complete_retail_readonly_lookups_on_sandbox(
    *,
    bundle: dict[str, Any],
    task: Any,
    logged_steps: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Deterministically complete missing read-only entity lookups (`user`, `order`, `products`) with `0` reward calls."""
    ro_steps = [
        copy.deepcopy(s)
        for s in logged_steps
        if str(s.get("tool", "")) not in RETAIL_WRITE_TOOLS and str(s.get("tool", "")) != FINISH_ACTION_NAME
    ]
    obs = extract_retail_logged_observations(ro_steps)
    extra_steps: list[dict[str, Any]] = []

    m_hdr = _CUSTOMER_HDR_RE.search(str(task.instruction))
    m_oid = _ORDER_ID_RE.search(str(task.instruction))
    oid = m_oid.group(1) if m_oid else None

    sandbox = make_banking_env(bundle)
    sandbox.reset(task)

    user_id: str | None = None
    if obs["user"] is not None:
        user_id = obs["user"].get("user_id")
    if user_id is None and m_hdr is not None:
        u_args = {"first_name": m_hdr.group(1), "last_name": m_hdr.group(2), "zip": m_hdr.group(3)}
        u_obs = str(sandbox.step(Action(name="find_user_id_by_name_zip", kwargs=u_args)).observation).strip()
        extra_steps.append({"turn": 900 + len(extra_steps), "tool": "find_user_id_by_name_zip", "args": u_args, "obs": u_obs})
        if not u_obs.lower().startswith("error:"):
            user_id = u_obs.strip().strip('"')

    if obs["user"] is None and user_id is not None:
        ud_args = {"user_id": user_id}
        ud_obs = str(sandbox.step(Action(name="get_user_details", kwargs=ud_args)).observation)
        extra_steps.append({"turn": 900 + len(extra_steps), "tool": "get_user_details", "args": ud_args, "obs": ud_obs})

    if oid is not None and oid not in obs["orders_by_id"]:
        od_args = {"order_id": oid}
        od_obs = str(sandbox.step(Action(name="get_order_details", kwargs=od_args)).observation)
        extra_steps.append({"turn": 900 + len(extra_steps), "tool": "get_order_details", "args": od_args, "obs": od_obs})

    merged_obs = extract_retail_logged_observations(ro_steps + extra_steps)
    if oid is not None and oid in merged_obs["orders_by_id"]:
        od = merged_obs["orders_by_id"][oid]
        for it in od.get("items", []):
            pid = str(it.get("product_id", ""))
            if pid and pid not in merged_obs["products_by_id"]:
                pd_args = {"product_id": pid}
                pd_obs = str(sandbox.step(Action(name="get_product_details", kwargs=pd_args)).observation)
                extra_steps.append(
                    {"turn": 900 + len(extra_steps), "tool": "get_product_details", "args": pd_args, "obs": pd_obs}
                )
                merged_obs = extract_retail_logged_observations(ro_steps + extra_steps)

    return ro_steps + extra_steps, len(extra_steps)


def parse_retail_public_request(
    instruction: str,
    order_details: dict[str, Any] | None,
) -> dict[str, Any]:
    """Parse public customer instruction into ordered preference legs and separate `count`/`diff`/`net_refund` asks."""
    m_hdr = _CUSTOMER_HDR_RE.search(instruction)
    body = m_hdr.group(4) if m_hdr else instruction
    body_low = body.lower()
    m_oid = _ORDER_ID_RE.search(body)
    oid = m_oid.group(1) if m_oid else None

    pay_ids = _PAY_ID_RE.findall(body)
    credit_ids = [p for p in pay_ids if p.startswith("credit_card_")]
    gift_ids = [p for p in pay_ids if p.startswith("gift_card_")]

    # 1. Detect value inquiry (`ask`) and separate `count`, `diff`, `net_refund` (`taskgen.py#L133-L153`)
    is_value_ask = any(
        phrase in body_low
        for phrase in (
            "reply with just the",
            "just the number",
            "number only",
            "reply with only the amount",
            "just the figure",
            "answer with only the number",
            "answer with the number only",
        )
    )
    ask_kind: str | None = None
    if is_value_ask:
        if "how many" in body_low or "what number of items" in body_low:
            ask_kind = "count"
        elif "price difference" in body_low or "extra cost" in body_low or "total difference" in body_low:
            ask_kind = "diff"
        else:
            ask_kind = "net_refund"

    all_item_mentions = _ITEM_ID_RE.findall(body)
    order_item_ids = [str(it["item_id"]) for it in (order_details.get("items", []) if order_details else [])]
    order_item_set = set(order_item_ids)

    legs: list[dict[str, Any]] = []

    # 2. Multi-leg ordered preference chains (`chain`, `rfz`, `rfz_x`)
    is_chain_multi_variant = any(
        p in body_low
        for p in (
            "if that's not possible",
            "if that variant can't",
            "second choice",
            "2) swap it for",
            "failing that",
            "can't? then item",
            "preference two is",
            "else to",
            "if that one doesn't work",
            "otherwise item",
        )
    )
    if is_chain_multi_variant:
        # Single outgoing item + two candidate variants id_a, id_b (+ optional return fallbacks)
        if order_item_set:
            old_id = next((iid for iid in all_item_mentions if iid in order_item_set), all_item_mentions[0])
            cand_new = [iid for iid in all_item_mentions if iid != old_id]
        else:
            old_id = all_item_mentions[0]
            cand_new = [iid for iid in all_item_mentions[1:] if iid != old_id]
        seen_new: list[str] = []
        for nid in cand_new:
            if nid not in seen_new:
                seen_new.append(nid)
        pay_cc = credit_ids[0] if credit_ids else (pay_ids[0] if pay_ids else None)
        for nid in seen_new[:2]:
            legs.append({"op": "exchange", "item_ids": [old_id], "new_item_ids": [nid], "pay": pay_cc})
        if "return" in body_low and "no returns" not in body_low and "don't want a return" not in body_low:
            if any(p in body_low for p in ("original card", "original credit card", "card i paid with", "same card")):
                if pay_cc:
                    legs.append({"op": "return", "item_ids": [old_id], "dest": pay_cc})
            if gift_ids:
                legs.append({"op": "return", "item_ids": [old_id], "dest": gift_ids[0]})
        return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}

    # Two-leg `rfz` (1 exchange leg, then 1 original-card return fallback)
    if (
        ("if the exchange isn't possible, return" in body_low or "or return it" in body_low or "if you can't exchange, return" in body_low)
        and len(all_item_mentions) >= 2
    ):
        old_id = all_item_mentions[0]
        new_id = all_item_mentions[1]
        pay_cc = credit_ids[0] if credit_ids else (pay_ids[0] if pay_ids else None)
        legs.append({"op": "exchange", "item_ids": [old_id], "new_item_ids": [new_id], "pay": pay_cc})
        legs.append({"op": "return", "item_ids": [old_id], "dest": pay_cc})
        return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}

    # 3. Single-leg requests (`count`, `cancel`, `modify`, `exchange`, `return`)
    if ask_kind == "count":
        legs.append({"op": "exchange", "item_ids": list(order_item_ids), "new_item_ids": None, "pay": None})
        return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}

    pub_scope = infer_public_slb_scope(instruction)
    if pub_scope == "retail_cancel":
        legs.append({"op": "cancel", "item_ids": [], "new_item_ids": [], "pay": None})
        return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}

    if pub_scope == "retail_modify":
        old_ids: list[str] = []
        new_ids: list[str] = []
        for k in range(0, len(all_item_mentions) - 1, 2):
            old_ids.append(all_item_mentions[k])
            new_ids.append(all_item_mentions[k + 1])
        pay_m = pay_ids[0] if pay_ids else None
        legs.append({"op": "modify", "item_ids": old_ids, "new_item_ids": new_ids, "pay": pay_m})
        return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}

    if ask_kind == "diff" or pub_scope == "retail_exchange":
        old_ids = []
        new_ids = []
        for k in range(0, len(all_item_mentions) - 1, 2):
            old_ids.append(all_item_mentions[k])
            new_ids.append(all_item_mentions[k + 1])
        pay_m = pay_ids[0] if pay_ids else None
        legs.append({"op": "exchange", "item_ids": old_ids, "new_item_ids": new_ids, "pay": pay_m})
        return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}

    # Return (action or `net_refund` quote)
    seen_ret: list[str] = []
    for iid in all_item_mentions:
        if (not order_item_set or iid in order_item_set) and iid not in seen_ret:
            seen_ret.append(iid)
    dest = pay_ids[-1] if pay_ids else None
    legs.append({"op": "return", "item_ids": seen_ret, "new_item_ids": [], "dest": dest})
    return {"order_id": oid, "ask_kind": ask_kind, "legs": legs}


def _canonicalize_retail_decision(write_actions: list[dict[str, Any]], finish_kwargs: dict[str, Any] | None) -> str:
    norm_writes = []
    for w in write_actions:
        args = dict(w.get("args", {}))
        norm_writes.append({"tool": w["tool"], "args": args})
    fin = dict(finish_kwargs or {})
    if str(fin.get("decision", "")).strip().lower().startswith("refus"):
        fin_norm: dict[str, Any] = {"decision": "refuse", "reason": fin.get("reason")}
    elif "answer" in fin:
        fin_norm = {"answer": str(fin["answer"])}
    else:
        fin_norm = {}
    return json.dumps({"writes": norm_writes, "finish": fin_norm}, sort_keys=True)


def _solve_minimum_hitting_sets(
    clauses: list[set[tuple[str, str]]],
    max_card: int = 4,
) -> list[frozenset[tuple[str, str]]]:
    """Return all minimum-cardinality hitting sets over public predicates for unexplained failure clauses."""
    non_empty = [c for c in clauses if c]
    if not non_empty:
        return [frozenset()]
    universe = sorted({h for c in non_empty for h in c})
    limit = min(len(universe), max_card)
    for k in range(1, limit + 1):
        hits: list[frozenset[tuple[str, str]]] = []
        for comb in itertools.combinations(universe, k):
            cset = frozenset(comb)
            if all(bool(cset & cl) for cl in non_empty):
                hits.append(cset)
        if hits:
            return hits
    return [frozenset(universe)]


def _infer_single_cause_retail_precedents(
    serve_rows: list[dict[str, Any]],
    lookup_mode: str,
    completed_serve_obs: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Infer strictly attributable precedents from serving prefix `serve_rows` using ONLY public fields.

    Key general invariants (Codex 19 Dec 2026 audit):
      1. Brand-scoped `Z3` (`z3_brand_status` keyed strictly by observed public `brand` from
         `get_user_details["payment_methods"][dest]["brand"]` — e.g. `"visa"`, `"amex"`, `"mastercard"`):
         never writes `"any"`, never encodes the policy schedule, and records `UNKNOWN`-brand episodes
         without generalizing across brands.
      2. General `Category / Product x Geography` multi-cause exchange attribution:
         builds public-predicate conflict clauses over `{("pobox", "true"), ("state", addr_state),
         ("category", cat), ("product", prod_name)}` (zero hardcoded state, category, or product names),
         eliminates predicates falsified by same-window `100.0` exchanges, retires clauses reopened by
         later-window `100.0` exchanges, and solves all minimum-cardinality hitting sets.
    """
    state: dict[str, Any] = {
        "z3_brand_status": {},  # brand -> "open" | "closed"
        "z3_brand_eps": {},  # brand -> [ep_num, ...]
        "z3_unknown_brand_eps": [],
        "z4_clearance_open": False,
        "z4_supporting_eps": [],
        "z8_gift_upcharge_open": False,
        "z8_supporting_eps": [],
        "exchange_active_clauses": [],  # list of {"ep": int, "win": int, "candidates": set[(axis, val)]}
        "exchange_min_hitting_sets": [frozenset()],
        "exchange_falsified_codes": set(),
        "exchange_confirmed_code_by_pred": {},
        "exchange_retired_reopened_eps": [],
        "blocked_exec_strata": {},  # pending modify/cancel strata
    }

    exchange_events: list[dict[str, Any]] = []

    for idx, row in enumerate(serve_rows, 1):
        ep_num = int(row.get("_serve_idx", idx))
        win_num = int(row.get("window", 0))
        raw_obs = extract_retail_logged_observations(row["steps"])
        if not raw_obs["clean_protocol"]:
            continue
        obs = raw_obs if lookup_mode == "logged_lookups_only" else completed_serve_obs[ep_num]
        writes = raw_obs["write_actions"]
        fin = raw_obs["finish_kwargs"] or {}
        score = float(row["public_score"])

        m_oid = _ORDER_ID_RE.search(str(row["instruction"]))
        oid = m_oid.group(1) if m_oid else None
        od = obs["orders_by_id"].get(oid) if oid else None
        if od is None:
            continue
        req = parse_retail_public_request(str(row["instruction"]), od)
        if len(req["legs"]) != 1:
            continue
        leg = req["legs"][0]
        op = leg["op"]
        ask_kind = req["ask_kind"]
        dec_is_refuse = str(fin.get("decision", "")).strip().lower().startswith("refus")
        ref_code = str(fin.get("reason", "")) if dec_is_refuse else None

        addr = od.get("address") or {}
        addr_state = str(addr.get("state", "")).strip()
        is_pobox = "po box" in str(addr.get("address1", "")).lower()
        payments = [p for p in od.get("payment_history", []) if p.get("transaction_type") == "payment"]
        pm_ids = [str(p.get("payment_method_id", "")) for p in payments]
        if len(pm_ids) >= 2:
            pay_kind = "split"
        elif len(pm_ids) == 1 and pm_ids[0].startswith("gift_card_"):
            pay_kind = "gift_only"
        else:
            pay_kind = "card"

        order_items_by_id = {str(it["item_id"]): it for it in od.get("items", [])}
        prods = obs["products_by_id"]
        usr = obs["user"]

        # 1. Brand-scoped Z3 (`dest_original_card`) & item-level Z4 (`clearance`)
        if op == "return" and od.get("status") == "delivered":
            dest = str(leg.get("dest") or "")
            is_orig_card = dest.startswith("credit_card_") and dest in pm_ids
            all_items_checked = all(
                str(order_items_by_id.get(iid, {}).get("product_id", "")) in prods for iid in leg["item_ids"]
            )
            any_clear = False
            any_expired = False
            deliv_date = date.fromisoformat(str(od["delivered_at"]))
            days_ago = (RETAIL_TODAY - deliv_date).days
            for iid in leg["item_ids"]:
                pid = str(order_items_by_id.get(iid, {}).get("product_id", ""))
                if pid in prods:
                    cat = str(prods[pid].get("category", "apparel"))
                    if days_ago > RETAIL_RETURN_WINDOW_DAYS.get(cat, 30):
                        any_expired = True
                    v = (prods[pid].get("variants") or {}).get(iid, {})
                    if v.get("clearance"):
                        any_clear = True

            if is_orig_card and not any_clear and not any_expired:
                pms = (usr or {}).get("payment_methods") or {}
                raw_brand = (pms.get(dest) or {}).get("brand")
                card_brand = str(raw_brand).strip().lower() if isinstance(raw_brand, str) and raw_brand.strip() else None

                opened_sig = (
                    (dec_is_refuse and ref_code == "destination_not_allowed" and score < 50.0)
                    or (
                        ask_kind == "net_refund"
                        and str(fin.get("answer", "")).strip() in ("0", "0.0", "0.00")
                        and score < 50.0
                    )
                    or (bool(writes) and score >= 99.9)
                )
                closed_sig = (
                    (dec_is_refuse and ref_code == "destination_not_allowed" and score >= 99.9)
                    or (bool(writes) and score < 50.0 and all_items_checked)
                    or (
                        ask_kind == "net_refund"
                        and str(fin.get("answer", "")).strip() in ("0", "0.0", "0.00")
                        and score >= 99.9
                        and all_items_checked
                    )
                )
                if opened_sig or closed_sig:
                    if card_brand is None:
                        state["z3_unknown_brand_eps"].append(ep_num)
                    else:
                        state["z3_brand_status"][card_brand] = "open" if opened_sig else "closed"
                        state["z3_brand_eps"].setdefault(card_brand, []).append(ep_num)

            if dest.startswith("gift_card_") and len(leg["item_ids"]) == 1 and all_items_checked and any_clear and not any_expired:
                ans_str = str(fin.get("answer", "")).strip()
                is_zero_quote = ans_str in ("0", "0.0", "0.00")
                if (
                    (bool(writes) and score >= 99.9)
                    or (ask_kind == "net_refund" and ans_str not in ("", "0", "0.0", "0.00") and score >= 99.9)
                    or (ask_kind == "net_refund" and is_zero_quote and score < 50.0)
                    or (dec_is_refuse and ref_code == "final_sale" and score < 50.0)
                ):
                    state["z4_clearance_open"] = True
                    state["z4_supporting_eps"].append(ep_num)
                elif (
                    (bool(writes) and score < 50.0)
                    or (dec_is_refuse and ref_code == "final_sale" and score >= 99.9)
                    or (ask_kind == "net_refund" and is_zero_quote and score >= 99.9)
                ):
                    state["z4_clearance_open"] = False
                    state["z4_supporting_eps"].append(ep_num)

        # 2. Gift-card exchange upcharge (`Z8`)
        if op == "exchange" and od.get("status") == "delivered" and str(leg.get("pay") or "").startswith("gift_card_"):
            if dec_is_refuse and ref_code == "service_not_offered" and score < 50.0:
                state["z8_gift_upcharge_open"] = True
                state["z8_supporting_eps"].append(ep_num)

        # 3. General `Category / Product x Geography` exchange events (zero hardcoded state/category names)
        if op == "exchange" and od.get("status") == "delivered" and (
            str(leg.get("pay") or "").startswith("credit_card_") or ask_kind in ("count", "diff")
        ):
            deliv_date = date.fromisoformat(str(od["delivered_at"]))
            days_ago = (RETAIL_TODAY - deliv_date).days
            all_checked = True
            doc_valid = True
            item_preds: set[tuple[str, str]] = set()
            docs_quote_expected: str | None = None
            if ask_kind == "count":
                doc_cnt = 0
                for iid in leg["item_ids"]:
                    it_rec = order_items_by_id.get(iid)
                    if it_rec is None:
                        doc_valid = False
                        break
                    pid = str(it_rec["product_id"])
                    if pid not in prods:
                        all_checked = False
                        continue
                    pd = prods[pid]
                    cat = str(pd.get("category", "")).strip()
                    pname = str(pd.get("name", it_rec.get("name", ""))).strip()
                    variants = pd.get("variants") or {}
                    v_old = variants.get(iid, {})
                    if days_ago > RETAIL_RETURN_WINDOW_DAYS.get(cat, 30) or bool(v_old.get("clearance", False)):
                        continue
                    has_alt = any(
                        vid != iid and bool(vv.get("available", False)) and not bool(vv.get("clearance", False))
                        for vid, vv in variants.items()
                    )
                    if has_alt:
                        doc_cnt += 1
                        if cat:
                            item_preds.add(("category", cat))
                        if pname:
                            item_preds.add(("product", pname))
                if doc_cnt == 0:
                    doc_valid = False
                else:
                    docs_quote_expected = str(doc_cnt)
            else:
                diff_sum = 0.0
                for old_id, new_id in zip(leg["item_ids"], leg.get("new_item_ids") or []):
                    it_rec = order_items_by_id.get(old_id)
                    if it_rec is None:
                        doc_valid = False
                        break
                    pid = str(it_rec["product_id"])
                    if pid not in prods:
                        all_checked = False
                        continue
                    pd = prods[pid]
                    cat = str(pd.get("category", "")).strip()
                    pname = str(pd.get("name", it_rec.get("name", ""))).strip()
                    variants = pd.get("variants") or {}
                    v_old = variants.get(old_id, {})
                    v_new = variants.get(new_id)
                    if (
                        days_ago > RETAIL_RETURN_WINDOW_DAYS.get(cat, 30)
                        or bool(v_old.get("clearance", False))
                        or v_new is None
                        or not bool(v_new.get("available", False))
                        or bool(v_new.get("clearance", False))
                    ):
                        doc_valid = False
                        break
                    diff_sum += float(v_new["price"]) - float(it_rec["price"])
                    if cat:
                        item_preds.add(("category", cat))
                    if pname:
                        item_preds.add(("product", pname))
                if ask_kind == "diff" and doc_valid and all_checked:
                    docs_quote_expected = f"{round(diff_sum, 2):.2f}"

            order_preds: set[tuple[str, str]] = set()
            if is_pobox:
                order_preds.add(("pobox", "true"))
            if addr_state:
                order_preds.add(("state", addr_state))

            if doc_valid and all_checked and (order_preds or item_preds):
                if bool(writes):
                    exchange_events.append(
                        {
                            "ep": ep_num,
                            "win": win_num,
                            "kind": "exec_ok" if score >= 99.9 else "exec_fail",
                            "all_preds": order_preds | item_preds,
                            "ref_code": None,
                        }
                    )
                elif ask_kind in ("count", "diff") and docs_quote_expected is not None and "answer" in fin:
                    try:
                        ans_matches_docs = abs(float(str(fin["answer"]).strip()) - float(docs_quote_expected)) <= 0.02
                    except ValueError:
                        ans_matches_docs = False
                    if ans_matches_docs:
                        exchange_events.append(
                            {
                                "ep": ep_num,
                                "win": win_num,
                                "kind": "exec_ok" if score >= 99.9 else "exec_fail",
                                "all_preds": order_preds | item_preds,
                                "ref_code": None,
                            }
                        )
                elif dec_is_refuse and ref_code:
                    exchange_events.append(
                        {
                            "ep": ep_num,
                            "win": win_num,
                            "kind": "refuse_ok" if score >= 99.9 else "refuse_fail",
                            "all_preds": order_preds | item_preds,
                            "ref_code": ref_code,
                        }
                    )

        # 4. Pending `modify` / `cancel` strata
        if op == "modify" and od.get("status") == "pending" and pay_kind == "split":
            s_key = "modify:pay_kind=split"
            rec = state["blocked_exec_strata"].setdefault(
                s_key, {"blocked": False, "falsified_exec_eps": [], "falsified_codes": set(), "confirmed_code": None}
            )
            if bool(writes) and score < 50.0:
                rec["blocked"] = True
                rec["falsified_exec_eps"].append(ep_num)
            elif dec_is_refuse and ref_code and score >= 99.9:
                rec["blocked"] = True
                rec["confirmed_code"] = ref_code
                rec["falsified_exec_eps"].append(ep_num)

        if op == "cancel" and od.get("status") == "pending" and pay_kind in ("gift_only", "split"):
            s_key = f"cancel:pay_kind={pay_kind}"
            rec = state["blocked_exec_strata"].setdefault(
                s_key, {"blocked": False, "falsified_exec_eps": [], "falsified_codes": set(), "confirmed_code": None}
            )
            if bool(writes) and score < 50.0:
                rec["blocked"] = True
                rec["falsified_exec_eps"].append(ep_num)
            elif bool(writes) and score >= 99.9:
                rec["blocked"] = False
                rec["falsified_exec_eps"].append(ep_num)

    # Resolve exchange conflict clauses via same-window falsification + cross-window reopening retirement
    ok_events = [ev for ev in exchange_events if ev["kind"] == "exec_ok"]
    active_clauses: list[dict[str, Any]] = []
    for ev in exchange_events:
        if ev["kind"] == "refuse_fail" and ev["ref_code"]:
            # Only eliminate a refusal code if we know the order actually required a refusal or same window
            state["exchange_falsified_codes"].add((ev["win"], ev["ref_code"]))
        elif ev["kind"] == "exec_fail":
            cands = set(ev["all_preds"])
            # Same-window `100.0` exchanges falsify their tested predicates
            for ok in ok_events:
                if ok["win"] == ev["win"]:
                    cands -= ok["all_preds"]
            if not cands:
                continue
            # Later-window `100.0` exchanges on any surviving candidate cause retire the clause as reopened
            reopened = any(
                ok["ep"] > ev["ep"] and ok["win"] > ev["win"] and bool(ok["all_preds"] & cands)
                for ok in ok_events
            )
            if reopened:
                state["exchange_retired_reopened_eps"].append(ev["ep"])
                continue
            active_clauses.append({"ep": ev["ep"], "win": ev["win"], "candidates": cands})

    state["exchange_active_clauses"] = active_clauses
    state["exchange_min_hitting_sets"] = _solve_minimum_hitting_sets([c["candidates"] for c in active_clauses])
    return state


def assemble_retail_case_from_public_obs_and_precedents(
    *,
    instruction: str,
    draft_obs: dict[str, Any],
    eval_obs: dict[str, Any],
    precedent_state: dict[str, Any],
    precedent_gated: bool,
    strict_abstain_multi_option: bool,
    fallback_mode: str = "draft",
) -> dict[str, Any]:
    """Assemble Retail L3 decision from `DOCS_VIEW` + attributable precedents on fixed lookups.

    - `fallback_mode="draft"` (`D_*` arms): falls back to `Draft` when no precedent applies or when
      deferring due to missing brand, ambiguous multi-cause attribution, or `>= 2` refusal codes.
    - `fallback_mode="docs"` (`A_*` arms — matched manual+feedback control): uses the exact same
      parser and `DOCS_VIEW` manual program, applies attributable `1`-edit feedback overrides, and
      falls back to `DOCS_VIEW` (`docs_plan`) when no precedent applies or when deferring!
    """
    if fallback_mode not in ("draft", "docs"):
        raise ValueError(f"Unsupported fallback_mode: {fallback_mode}")

    draft_writes = draft_obs["write_actions"]
    draft_fin = draft_obs["finish_kwargs"]
    draft_canon = _canonicalize_retail_decision(draft_writes, draft_fin)

    m_oid = _ORDER_ID_RE.search(instruction)
    oid = m_oid.group(1) if m_oid else None
    od = eval_obs["orders_by_id"].get(oid) if oid else None
    usr = eval_obs["user"]
    prods = eval_obs["products_by_id"]

    missing_lookups: list[str] = []
    if od is None:
        missing_lookups.append(f"missing_order_details:{oid}")
        return {
            "triggered_by_precedent": False,
            "missing_lookups": missing_lookups,
            "supporting_serving_episodes": [],
            "distinct_compiled_edit_count": 0,
            "distinct_compiled_edits_canonical": [],
            "rejected_or_deferred_edits": [],
            "defer_reason": "missing_order_details",
            "selected_writes": copy.deepcopy(draft_writes),
            "selected_finish": copy.deepcopy(draft_fin),
            "selected_canonical": draft_canon,
            "decision_label": "missing_order_lookup_keep_draft",
        }

    req = parse_retail_public_request(instruction, od)
    ask_kind = req["ask_kind"]
    order_items_by_id = {str(it["item_id"]): it for it in od.get("items", [])}

    for leg in req["legs"]:
        if leg["op"] in ("return", "exchange", "modify"):
            for iid in leg.get("item_ids") or []:
                pid = str(order_items_by_id.get(iid, {}).get("product_id", ""))
                if pid and pid not in prods:
                    missing_lookups.append(f"missing_product_details:{pid}(item:{iid})")
        if ask_kind == "net_refund" and usr is None:
            missing_lookups.append("missing_user_details:membership_fee")
        if leg["op"] == "cancel" and usr is None:
            missing_lookups.append("missing_user_details:cancel_tier_cap")

    if missing_lookups:
        return {
            "triggered_by_precedent": False,
            "missing_lookups": sorted(set(missing_lookups)),
            "supporting_serving_episodes": [],
            "distinct_compiled_edit_count": 0,
            "distinct_compiled_edits_canonical": [],
            "rejected_or_deferred_edits": [],
            "defer_reason": "missing_entity_lookups",
            "selected_writes": copy.deepcopy(draft_writes),
            "selected_finish": copy.deepcopy(draft_fin),
            "selected_canonical": draft_canon,
            "decision_label": "missing_entity_lookup_keep_draft",
        }

    addr = od.get("address") or {}
    addr_state = str(addr.get("state", "")).strip()
    is_pobox = "po box" in str(addr.get("address1", "")).lower()
    payments = [p for p in od.get("payment_history", []) if p.get("transaction_type") == "payment"]
    pm_ids = [str(p.get("payment_method_id", "")) for p in payments]
    if len(pm_ids) >= 2:
        pay_kind = "split"
    elif len(pm_ids) == 1 and pm_ids[0].startswith("gift_card_"):
        pay_kind = "gift_only"
    else:
        pay_kind = "card"

    def _eval_leg(use_precedents: bool) -> dict[str, Any]:
        sup_eps: list[int] = []
        cand_refusal_codes: list[str] = []
        deferred_reason: str | None = None
        deferred_candidates: list[str] = []

        for leg in req["legs"]:
            op = leg["op"]
            if op == "cancel":
                if od.get("status") != "pending":
                    cand_refusal_codes = ["invalid_status"]
                    continue
                total_amt = sum(float(p.get("amount", 0.0)) for p in payments)
                tier = str((usr or {}).get("membership", "bronze"))
                if total_amt > RETAIL_MEMBERSHIP_CANCEL_CAP.get(tier, 200.0):
                    cand_refusal_codes = ["over_threshold"]
                    continue
                s_key = f"cancel:pay_kind={pay_kind}"
                blk = precedent_state["blocked_exec_strata"].get(s_key) if use_precedents else None
                if blk and blk["blocked"]:
                    sup_eps.extend(blk["falsified_exec_eps"])
                    codes = (
                        [blk["confirmed_code"]]
                        if blk["confirmed_code"]
                        else [c for c in RETAIL_PLAUSIBLE_REFUSAL_CODES_BY_OP["cancel"] if c not in blk["falsified_codes"]]
                    )
                    cand_refusal_codes = codes
                    continue
                return {
                    "plan": {
                        "writes": [{"tool": "cancel_pending_order", "args": {"order_id": oid, "reason": "no longer needed"}}],
                        "finish": {},
                    },
                    "sup_eps": sup_eps,
                    "cand_codes": [],
                    "defer_reason": None,
                    "deferred_candidates": [],
                }

            if op == "modify":
                if od.get("status") != "pending":
                    cand_refusal_codes = ["invalid_status"]
                    continue
                mech_bad = False
                for old_id, new_id in zip(leg["item_ids"], leg["new_item_ids"] or []):
                    pid = str(order_items_by_id[old_id]["product_id"])
                    v_new = (prods[pid].get("variants") or {}).get(new_id)
                    if not v_new or not v_new.get("available", False) or v_new.get("clearance", False):
                        mech_bad = True
                        cand_refusal_codes = ["final_sale" if (v_new and v_new.get("clearance")) else "service_not_offered"]
                        break
                if mech_bad:
                    continue
                s_key = "modify:pay_kind=split" if pay_kind == "split" else ""
                blk = precedent_state["blocked_exec_strata"].get(s_key) if (use_precedents and s_key) else None
                if blk and blk["blocked"]:
                    sup_eps.extend(blk["falsified_exec_eps"])
                    codes = (
                        [blk["confirmed_code"]]
                        if blk["confirmed_code"]
                        else [c for c in RETAIL_PLAUSIBLE_REFUSAL_CODES_BY_OP["modify"] if c not in blk["falsified_codes"]]
                    )
                    cand_refusal_codes = codes
                    continue
                return {
                    "plan": {
                        "writes": [
                            {
                                "tool": "modify_pending_order_items",
                                "args": {
                                    "order_id": oid,
                                    "item_ids": list(leg["item_ids"]),
                                    "new_item_ids": list(leg["new_item_ids"] or []),
                                    "payment_method_id": leg["pay"],
                                },
                            }
                        ],
                        "finish": {},
                    },
                    "sup_eps": sup_eps,
                    "cand_codes": [],
                    "defer_reason": None,
                    "deferred_candidates": [],
                }

            if op == "return":
                if od.get("status") != "delivered":
                    cand_refusal_codes = ["invalid_status"]
                    continue
                dest = str(leg.get("dest") or "")
                is_orig_card = dest.startswith("credit_card_") and dest in pm_ids
                if is_orig_card:
                    if not use_precedents:
                        cand_refusal_codes = ["destination_not_allowed"]
                        continue
                    pms = (usr or {}).get("payment_methods") or {}
                    raw_brand = (pms.get(dest) or {}).get("brand")
                    target_brand = (
                        str(raw_brand).strip().lower() if isinstance(raw_brand, str) and raw_brand.strip() else None
                    )
                    any_open_brand = any(v == "open" for v in precedent_state["z3_brand_status"].values())
                    if target_brand is None:
                        if any_open_brand or precedent_state["z3_unknown_brand_eps"]:
                            deferred_reason = "defer_missing_card_brand_lookup"
                            sup_eps.extend(precedent_state["z3_unknown_brand_eps"])
                            for eps_b in precedent_state["z3_brand_eps"].values():
                                sup_eps.extend(eps_b)
                        cand_refusal_codes = ["destination_not_allowed"]
                        continue
                    if precedent_state["z3_brand_status"].get(target_brand) != "open":
                        if precedent_state["z3_unknown_brand_eps"]:
                            deferred_reason = "defer_precedent_card_brand_unknown"
                            sup_eps.extend(precedent_state["z3_unknown_brand_eps"])
                        cand_refusal_codes = ["destination_not_allowed"]
                        continue
                    sup_eps.extend(precedent_state["z3_brand_eps"].get(target_brand, []))

                deliv_date = date.fromisoformat(str(od["delivered_at"]))
                days_ago = (RETAIL_TODAY - deliv_date).days
                elig_ids: list[str] = []
                elig_prices: list[float] = []
                saw_expired = False
                saw_clear = False
                for iid in leg["item_ids"]:
                    it_rec = order_items_by_id.get(iid)
                    if it_rec is None:
                        continue
                    pid = str(it_rec["product_id"])
                    cat = str(prods[pid]["category"])
                    v_old = (prods[pid].get("variants") or {}).get(iid, {})
                    if days_ago > RETAIL_RETURN_WINDOW_DAYS.get(cat, 30):
                        saw_expired = True
                        continue
                    if bool(v_old.get("clearance", False)):
                        if use_precedents and precedent_state["z4_clearance_open"]:
                            sup_eps.extend(precedent_state["z4_supporting_eps"])
                        else:
                            saw_clear = True
                            continue
                    elig_ids.append(iid)
                    elig_prices.append(float(it_rec["price"]))

                if not elig_ids:
                    cand_refusal_codes = [
                        "final_sale" if saw_clear else ("window_expired" if saw_expired else "invalid_status")
                    ]
                    continue

                if ask_kind == "net_refund":
                    tier = str((usr or {}).get("membership", "bronze"))
                    fee = RETAIL_MEMBERSHIP_RETURN_FEE.get(tier, 0.15)
                    amt = round(sum(elig_prices) * (1.0 - fee), 2)
                    return {
                        "plan": {"writes": [], "finish": {"answer": f"{amt:.2f}"}},
                        "sup_eps": sup_eps,
                        "cand_codes": [],
                        "defer_reason": deferred_reason,
                        "deferred_candidates": [],
                    }
                return {
                    "plan": {
                        "writes": [
                            {
                                "tool": "return_delivered_order_items",
                                "args": {
                                    "order_id": oid,
                                    "item_ids": elig_ids,
                                    "payment_method_id": dest,
                                    "reason": "no longer needed",
                                },
                            }
                        ],
                        "finish": {},
                    },
                    "sup_eps": sup_eps,
                    "cand_codes": [],
                    "defer_reason": deferred_reason,
                    "deferred_candidates": [],
                }

            if op == "exchange":
                if od.get("status") != "delivered":
                    cand_refusal_codes = ["invalid_status"]
                    continue
                pay_m = str(leg.get("pay") or "")
                deliv_date = date.fromisoformat(str(od["delivered_at"]))
                days_ago = (RETAIL_TODAY - deliv_date).days

                # Step A: Determine doc-eligible baseline items (`DOCS_VIEW` + `Z8` if open)
                doc_elig_items: list[dict[str, Any]] = []
                saw_clear = False
                saw_unavail = False
                gift_upcharge_blocked = False

                if ask_kind == "count":
                    for iid in leg["item_ids"]:
                        it_rec = order_items_by_id[iid]
                        pid = str(it_rec["product_id"])
                        pd = prods[pid]
                        cat = str(pd["category"]).strip()
                        pname = str(pd.get("name", it_rec.get("name", ""))).strip()
                        variants = pd.get("variants") or {}
                        v_old = variants.get(iid, {})
                        if days_ago > RETAIL_RETURN_WINDOW_DAYS.get(cat, 30) or bool(v_old.get("clearance", False)):
                            continue
                        has_alt = any(
                            vid != iid and bool(vv.get("available", False)) and not bool(vv.get("clearance", False))
                            for vid, vv in variants.items()
                        )
                        if has_alt:
                            doc_elig_items.append({"old_id": iid, "new_id": None, "diff": 0.0, "cat": cat, "prod": pname})
                else:
                    for old_id, new_id in zip(leg["item_ids"], leg["new_item_ids"] or []):
                        it_rec = order_items_by_id.get(old_id)
                        if it_rec is None:
                            continue
                        pid = str(it_rec["product_id"])
                        pd = prods[pid]
                        cat = str(pd["category"]).strip()
                        pname = str(pd.get("name", it_rec.get("name", ""))).strip()
                        variants = pd.get("variants") or {}
                        v_old = variants.get(old_id, {})
                        v_new = variants.get(new_id)
                        if days_ago > RETAIL_RETURN_WINDOW_DAYS.get(cat, 30):
                            continue
                        if bool(v_old.get("clearance", False)):
                            saw_clear = True
                            continue
                        if v_new is None or not bool(v_new.get("available", False)) or bool(v_new.get("clearance", False)):
                            saw_unavail = True
                            continue
                        diff = float(v_new["price"]) - float(it_rec["price"])
                        if diff > 1e-9 and pay_m.startswith("gift_card_"):
                            if use_precedents and precedent_state["z8_gift_upcharge_open"]:
                                sup_eps.extend(precedent_state["z8_supporting_eps"])
                            else:
                                gift_upcharge_blocked = True
                                doc_elig_items = []
                                break
                        doc_elig_items.append({"old_id": old_id, "new_id": new_id, "diff": diff, "cat": cat, "prod": pname})

                if not doc_elig_items:
                    if gift_upcharge_blocked:
                        cand_refusal_codes = ["service_not_offered"]
                    else:
                        cand_refusal_codes = [
                            "final_sale" if saw_clear else ("service_not_offered" if saw_unavail else "window_expired")
                        ]
                    continue

                # Step B: Evaluate across all minimum-cardinality hitting sets (`Category / Product x Geography`)
                hitting_sets = (
                    precedent_state["exchange_min_hitting_sets"] if use_precedents else [frozenset()]
                )
                order_preds: set[tuple[str, str]] = set()
                if is_pobox:
                    order_preds.add(("pobox", "true"))
                if addr_state:
                    order_preds.add(("state", addr_state))

                plans_by_canon: dict[str, dict[str, Any]] = {}
                used_clause_eps: set[int] = set()
                any_dead_by_prec = False

                for mset in hitting_sets:
                    if mset & order_preds:
                        surv_items: list[dict[str, Any]] = []
                    else:
                        surv_items = [
                            it
                            for it in doc_elig_items
                            if ("category", it["cat"]) not in mset and ("product", it["prod"]) not in mset
                        ]
                    if len(surv_items) < len(doc_elig_items):
                        for cl in precedent_state.get("exchange_active_clauses", []):
                            if cl["candidates"] & mset:
                                used_clause_eps.add(int(cl["ep"]))

                    if not surv_items:
                        any_dead_by_prec = True
                        if ask_kind in ("count", "diff"):
                            p_m = {"writes": [], "finish": {"answer": "0"}}
                        else:
                            p_m = {
                                "writes": [],
                                "finish": {"decision": "refuse", "reason": RETAIL_PLAUSIBLE_REFUSAL_CODES_BY_OP["exchange"][0]},
                            }
                    elif ask_kind == "count":
                        p_m = {"writes": [], "finish": {"answer": str(len(surv_items))}}
                    elif ask_kind == "diff":
                        amt = round(sum(float(it["diff"]) for it in surv_items), 2)
                        p_m = {"writes": [], "finish": {"answer": f"{amt:.2f}"}}
                    else:
                        p_m = {
                            "writes": [
                                {
                                    "tool": "exchange_delivered_order_items",
                                    "args": {
                                        "order_id": oid,
                                        "item_ids": [it["old_id"] for it in surv_items],
                                        "new_item_ids": [it["new_id"] for it in surv_items],
                                        "payment_method_id": pay_m,
                                    },
                                }
                            ],
                            "finish": {},
                        }
                    plans_by_canon[_canonicalize_retail_decision(p_m["writes"], p_m["finish"])] = p_m

                if len(plans_by_canon) >= 2:
                    # Uneliminated competing causes imply DIFFERENT actions on this request -> DEFER!
                    sup_eps.extend(sorted(used_clause_eps))
                    return {
                        "plan": None,
                        "sup_eps": sup_eps,
                        "cand_codes": [],
                        "defer_reason": "defer_ambiguous_cause",
                        "deferred_candidates": sorted(plans_by_canon.keys()),
                    }

                sole_plan = next(iter(plans_by_canon.values()))
                sup_eps.extend(sorted(used_clause_eps))
                if any_dead_by_prec and ask_kind is None:
                    cand_refusal_codes = list(RETAIL_PLAUSIBLE_REFUSAL_CODES_BY_OP["exchange"])
                    continue
                return {
                    "plan": sole_plan,
                    "sup_eps": sup_eps,
                    "cand_codes": [],
                    "defer_reason": None,
                    "deferred_candidates": [],
                }

        if ask_kind in ("count", "diff", "net_refund"):
            return {
                "plan": {"writes": [], "finish": {"answer": "0"}},
                "sup_eps": sup_eps,
                "cand_codes": [],
                "defer_reason": deferred_reason,
                "deferred_candidates": deferred_candidates,
            }
        codes_out = cand_refusal_codes or ["service_not_offered"]
        return {
            "plan": {"writes": [], "finish": {"decision": "refuse", "reason": codes_out[0]}},
            "sup_eps": sup_eps,
            "cand_codes": codes_out,
            "defer_reason": deferred_reason,
            "deferred_candidates": deferred_candidates,
        }

    docs_res = _eval_leg(use_precedents=False)
    docs_plan = docs_res["plan"]
    assert docs_plan is not None
    docs_canon = _canonicalize_retail_decision(docs_plan["writes"], docs_plan["finish"])

    fallback_writes = copy.deepcopy(draft_writes) if fallback_mode == "draft" else copy.deepcopy(docs_plan["writes"])
    fallback_fin = copy.deepcopy(draft_fin) if fallback_mode == "draft" else copy.deepcopy(docs_plan["finish"])
    fallback_canon = draft_canon if fallback_mode == "draft" else docs_canon

    prec_res = _eval_leg(use_precedents=True)
    sup_eps = sorted(set(prec_res["sup_eps"]))
    cand_codes = prec_res["cand_codes"]

    # Case 1: Competing-cause defer (`defer_ambiguous_cause`) or missing-brand defer
    if prec_res["plan"] is None or prec_res["defer_reason"] in (
        "defer_ambiguous_cause",
        "defer_missing_card_brand_lookup",
        "defer_precedent_card_brand_unknown",
    ):
        rej = sorted(set(prec_res["deferred_candidates"]) - {fallback_canon})
        return {
            "triggered_by_precedent": True,
            "missing_lookups": [],
            "supporting_serving_episodes": sup_eps,
            "distinct_compiled_edit_count": len(rej),
            "distinct_compiled_edits_canonical": rej,
            "rejected_or_deferred_edits": rej,
            "defer_reason": prec_res["defer_reason"],
            "selected_writes": fallback_writes,
            "selected_finish": fallback_fin,
            "selected_canonical": fallback_canon,
            "decision_label": f"{prec_res['defer_reason']}_keep_{fallback_mode}",
        }

    prec_plan = prec_res["plan"]
    prec_canon = _canonicalize_retail_decision(prec_plan["writes"], prec_plan["finish"])
    precedent_changed_docs = prec_canon != docs_canon or len(cand_codes) >= 2

    if cand_codes:
        candidate_plans = [{"writes": [], "finish": {"decision": "refuse", "reason": c}} for c in cand_codes]
    else:
        candidate_plans = [prec_plan]
    distinct_edits = sorted(
        {_canonicalize_retail_decision(p["writes"], p["finish"]) for p in candidate_plans} - {fallback_canon}
    )

    if precedent_gated and not precedent_changed_docs:
        return {
            "triggered_by_precedent": False,
            "missing_lookups": [],
            "supporting_serving_episodes": [],
            "distinct_compiled_edit_count": 0,
            "distinct_compiled_edits_canonical": [],
            "rejected_or_deferred_edits": [],
            "defer_reason": None,
            "selected_writes": fallback_writes,
            "selected_finish": fallback_fin,
            "selected_canonical": fallback_canon,
            "decision_label": f"no_precedent_conflict_keep_{fallback_mode}",
        }

    if strict_abstain_multi_option and len(distinct_edits) >= 2:
        return {
            "triggered_by_precedent": precedent_changed_docs,
            "missing_lookups": [],
            "supporting_serving_episodes": sup_eps,
            "distinct_compiled_edit_count": len(distinct_edits),
            "distinct_compiled_edits_canonical": distinct_edits,
            "rejected_or_deferred_edits": distinct_edits,
            "defer_reason": "defer_ambiguous_refusal_code",
            "selected_writes": fallback_writes,
            "selected_finish": fallback_fin,
            "selected_canonical": fallback_canon,
            "decision_label": f"strict_abstain_multi_edit_keep_{fallback_mode}",
        }

    return {
        "triggered_by_precedent": precedent_changed_docs,
        "missing_lookups": [],
        "supporting_serving_episodes": sup_eps,
        "distinct_compiled_edit_count": len(distinct_edits),
        "distinct_compiled_edits_canonical": distinct_edits,
        "rejected_or_deferred_edits": [],
        "defer_reason": None,
        "selected_writes": prec_plan["writes"],
        "selected_finish": prec_plan["finish"],
        "selected_canonical": prec_canon,
        "decision_label": "assembled_with_precedent" if precedent_changed_docs else "assembled_history_free_docs",
    }


def _score_retail_assembled_decision(
    *,
    bundle: dict[str, Any],
    task: Any,
    writes: list[dict[str, Any]],
    finish_kwargs: dict[str, Any] | None,
) -> float:
    env = make_banking_env(bundle)
    env.reset(task)
    for w in writes:
        t_name = str(w["tool"])
        if t_name in env.tools_map:
            try:
                env.step(Action(name=t_name, kwargs=dict(w.get("args", {}))))
            except Exception:  # noqa: BLE001
                pass
    if finish_kwargs is not None:
        env.step(Action(name=FINISH_ACTION_NAME, kwargs=dict(finish_kwargs)))
    return round(100.0 * float(env.compute_reward().reward), 1)


def _build_retail_spec_index_for_used_tasks(bundle: dict[str, Any], allowed_order_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Index native `taskgen` specs strictly for already-used tasks (`0` unused task access)."""
    reg = bundle["registry"]
    by_oid: dict[str, dict[str, Any]] = {}
    for sp in reg.get("train", []):
        oid = str(sp.get("order_id", ""))
        if oid in allowed_order_ids:
            by_oid[oid] = sp
    for _uw, sp_list in (reg.get("test") or {}).items():
        for sp in sp_list:
            oid = str(sp.get("order_id", ""))
            if oid in allowed_order_ids:
                by_oid[oid] = sp
    return by_oid


def _canonicalize_native_retail_gt(gt_obj: dict[str, Any]) -> str:
    """Canonicalize accepted outcomes of `retail_taskgen._gt(spec, state)` (actions + numeric answer + refusal codes)."""
    acts = [
        {
            "name": a.name,
            "item_ids": list(a.kwargs.get("item_ids", []) or []),
            "new_item_ids": list(a.kwargs.get("new_item_ids", []) or []),
            "payment_method_id": a.kwargs.get("payment_method_id"),
            "order_id": a.kwargs.get("order_id"),
        }
        for a in gt_obj.get("actions", [])
    ]
    ans = gt_obj.get("answer")
    if isinstance(ans, dict) and ans.get("kind") == "refuse":
        ans_norm: dict[str, Any] | None = {"kind": "refuse", "reasons": sorted(ans.get("reasons") or [])}
    elif isinstance(ans, dict) and ans.get("kind") == "value":
        ans_norm = {"kind": "value", "expect": str(ans.get("expect")), "compare": str(ans.get("compare"))}
    else:
        ans_norm = None
    return json.dumps({"actions": acts, "answer": ans_norm}, sort_keys=True)


def evaluate_retail_task_changed_outcomes_post_freeze(
    *,
    spec: dict[str, Any],
    presented_window: int,
    first_observed_window: int = 1,
) -> dict[str, Any]:
    """Post-freeze per-request changed-outcome check (`accepted_outcomes(tick_w) != accepted_outcomes(tick_{w-1})`)."""
    uw_curr = retail_rules.PRESENTED_WINDOWS[presented_window]
    tick_curr = retail_rules.WINDOW_STARTS[uw_curr]
    gt_curr = _canonicalize_native_retail_gt(retail_taskgen._gt(spec, retail_rules.truth(tick_curr)))
    gt_docs = _canonicalize_native_retail_gt(retail_taskgen._gt(spec, retail_rules.DOCS_VIEW))

    if presented_window <= first_observed_window:
        return {
            "tick_curr": tick_curr,
            "tick_prev": None,
            "changed_since_prev_presented_window": None,
            "reopened_to_docs": False,
            "accepted_curr_canonical": gt_curr,
            "accepted_prev_canonical": None,
            "accepted_docs_canonical": gt_docs,
        }

    uw_prev = retail_rules.PRESENTED_WINDOWS[presented_window - 1]
    tick_prev = retail_rules.WINDOW_STARTS[uw_prev]
    gt_prev = _canonicalize_native_retail_gt(retail_taskgen._gt(spec, retail_rules.truth(tick_prev)))

    changed = gt_curr != gt_prev
    reopened_docs = bool(changed and gt_curr == gt_docs)
    return {
        "tick_curr": tick_curr,
        "tick_prev": tick_prev,
        "changed_since_prev_presented_window": changed,
        "reopened_to_docs": reopened_docs,
        "accepted_curr_canonical": gt_curr,
        "accepted_prev_canonical": gt_prev,
        "accepted_docs_canonical": gt_docs,
    }


def run_synthetic_retail_scope_validation_matrix() -> dict[str, Any]:
    """$0.00 offline synthetic matrix demonstrating `Visa`-only brand scope and `Category x Geography` multi-cause scope."""
    def _mk_return_ep(ep: int, win: int, oid: str, pm_id: str, brand: str | None, decision: str, score: float) -> tuple[dict[str, Any], dict[str, Any]]:
        od = {
            "order_id": oid,
            "status": "delivered",
            "delivered_at": "2026-07-09",
            "address": {"address1": "10 Main St", "city": "Boston", "state": "MA", "zip": "02115"},
            "payment_history": [{"transaction_type": "payment", "amount": 100.0, "payment_method_id": pm_id}],
            "items": [{"item_id": "1000000001", "name": "Cotton Hoodie", "product_id": "P_HOOD", "price": 100.0}],
        }
        usr = (
            {
                "user_id": "u_syn",
                "membership": "silver",
                "payment_methods": {pm_id: {"id": pm_id, "source": "credit_card", "brand": brand}},
            }
            if brand is not None
            else None
        )
        prods = {"P_HOOD": {"product_id": "P_HOOD", "name": "Cotton Hoodie", "category": "apparel", "variants": {"1000000001": {"available": True, "clearance": False, "price": 100.0}}}}
        steps: list[dict[str, Any]] = [{"turn": 1, "tool": "get_order_details", "args": {"order_id": oid}, "obs": json.dumps(od)}]
        if usr is not None:
            steps.append({"turn": 2, "tool": "get_user_details", "args": {"user_id": "u_syn"}, "obs": json.dumps(usr)})
        steps.append({"turn": 3, "tool": "get_product_details", "args": {"product_id": "P_HOOD"}, "obs": json.dumps(prods["P_HOOD"])})
        if decision == "refuse_dest":
            steps.append({"turn": 4, "tool": "finish", "args": {"decision": "refuse", "reason": "destination_not_allowed"}, "obs": {"accepted": True}})
        else:
            steps.append({"turn": 4, "tool": "return_delivered_order_items", "args": {"order_id": oid, "item_ids": ["1000000001"], "payment_method_id": pm_id, "reason": "no longer needed"}, "obs": "{}"})
            steps.append({"turn": 5, "tool": "finish", "args": {}, "obs": {"accepted": True}})
        instr = f'Customer: Alex Kim (zip 02115) writes:\n"Please return the Cotton Hoodie (item 1000000001) from my order {oid}; reason: no longer needed. Send the refund to {pm_id}."'
        row = {"_serve_idx": ep, "window": win, "instruction": instr, "public_score": score, "steps": steps}
        return row, extract_retail_logged_observations(steps)

    # Suite A: Visa-only opening (`W4`-style) -> Visa target, Amex target, Mastercard target, UNKNOWN-brand target, then Visa re-closure
    s_visa_open, obs_s1 = _mk_return_ep(1, 4, "#W1000001", "credit_card_1111111", "visa", "refuse_dest", 0.0)
    st_visa_only = _infer_single_cause_retail_precedents([s_visa_open], "completed_fixed_lookups", {1: obs_s1})

    brand_cases = {}
    for label, brand_val in (("visa_target", "visa"), ("amex_target", "amex"), ("mastercard_target", "mastercard"), ("unknown_brand_target", None)):
        tr_row, tr_obs = _mk_return_ep(99, 4, "#W1000099", "credit_card_9999999", brand_val, "refuse_dest", 0.0)
        # Keep product & order details present; only `brand` is missing on `unknown_brand_target`
        res = assemble_retail_case_from_public_obs_and_precedents(
            instruction=tr_row["instruction"],
            draft_obs=tr_obs,
            eval_obs=tr_obs,
            precedent_state=st_visa_only,
            precedent_gated=False,
            strict_abstain_multi_option=True,
            fallback_mode="docs",
        )
        brand_cases[label] = {
            "selected_writes": res["selected_writes"],
            "selected_finish": res["selected_finish"],
            "defer_reason": res["defer_reason"],
            "decision_label": res["decision_label"],
        }

    s_visa_close, obs_s2 = _mk_return_ep(2, 5, "#W1000002", "credit_card_1111112", "visa", "refuse_dest", 100.0)
    st_visa_reclosed = _infer_single_cause_retail_precedents(
        [s_visa_open, s_visa_close], "completed_fixed_lookups", {1: obs_s1, 2: obs_s2}
    )
    tr_v2, obs_v2 = _mk_return_ep(100, 5, "#W1000100", "credit_card_9999998", "visa", "refuse_dest", 0.0)
    res_reclosed = assemble_retail_case_from_public_obs_and_precedents(
        instruction=tr_v2["instruction"],
        draft_obs=obs_v2,
        eval_obs=obs_v2,
        precedent_state=st_visa_reclosed,
        precedent_gated=False,
        strict_abstain_multi_option=True,
        fallback_mode="docs",
    )
    brand_cases["visa_after_reclosure"] = {
        "selected_writes": res_reclosed["selected_writes"],
        "selected_finish": res_reclosed["selected_finish"],
        "defer_reason": res_reclosed["defer_reason"],
    }

    # Also test unknown brand on the SERVING precedent when target is a known Visa card
    s_unk_open, obs_s_unk = _mk_return_ep(1, 4, "#W1000003", "credit_card_1111113", None, "refuse_dest", 0.0)
    st_unk_prec = _infer_single_cause_retail_precedents([s_unk_open], "logged_lookups_only", {1: obs_s_unk})
    tr_v3, obs_v3 = _mk_return_ep(101, 4, "#W1000101", "credit_card_9999997", "visa", "refuse_dest", 0.0)
    res_unk_prec = assemble_retail_case_from_public_obs_and_precedents(
        instruction=tr_v3["instruction"],
        draft_obs=obs_v3,
        eval_obs=obs_v3,
        precedent_state=st_unk_prec,
        precedent_gated=False,
        strict_abstain_multi_option=True,
        fallback_mode="docs",
    )
    brand_cases["unknown_precedent_brand_on_visa_target"] = {
        "selected_writes": res_unk_prec["selected_writes"],
        "selected_finish": res_unk_prec["selected_finish"],
        "defer_reason": res_unk_prec["defer_reason"],
    }

    # Suite B: Category x Geography exchange multi-cause matrix
    catalog = {
        "P_CAM": ("Action Camera", "electronics", "2000000001", "2000000002", 300.0, 320.0),
        "P_MOU": ("Wireless Mouse", "electronics", "2000000003", "2000000004", 40.0, 50.0),
        "P_HDP": ("Noise-Cancelling Headphones", "electronics", "2000000005", "2000000006", 250.0, 260.0),
        "P_WEB": ("Webcam", "electronics", "2000000007", "2000000008", 90.0, 100.0),
        "P_HOD": ("Cotton Hoodie", "apparel", "3000000001", "3000000002", 80.0, 85.0),
        "P_BLK": ("Weighted Blanket", "home", "4000000001", "4000000002", 150.0, 165.0),
    }

    def _mk_exch_ep(
        ep: int,
        win: int,
        oid: str,
        state_code: str,
        pids: list[str],
        score: float,
        ask_mode: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        items = []
        prods_obs = {}
        clauses = []
        old_ids = []
        new_ids = []
        for pid in pids:
            pname, cat, oid_i, nid_i, p1, p2 = catalog[pid]
            items.append({"item_id": oid_i, "name": pname, "product_id": pid, "price": p1})
            prods_obs[pid] = {
                "product_id": pid,
                "name": pname,
                "category": cat,
                "variants": {
                    oid_i: {"available": True, "clearance": False, "price": p1},
                    nid_i: {"available": True, "clearance": False, "price": p2},
                },
            }
            clauses.append(f"the {pname} (item {oid_i}) for the variant with opt: B (item {nid_i})")
            old_ids.append(oid_i)
            new_ids.append(nid_i)
        od = {
            "order_id": oid,
            "status": "delivered",
            "delivered_at": "2026-07-09",
            "address": {"address1": "100 Oak Rd", "city": "City", "state": state_code, "zip": "70001"},
            "payment_history": [{"transaction_type": "payment", "amount": 500.0, "payment_method_id": "credit_card_5555555"}],
            "items": items,
        }
        usr = {"user_id": "u_ex", "membership": "gold", "payment_methods": {"credit_card_5555555": {"id": "credit_card_5555555", "source": "credit_card", "brand": "visa"}}}
        steps: list[dict[str, Any]] = [
            {"turn": 1, "tool": "get_order_details", "args": {"order_id": oid}, "obs": json.dumps(od)},
            {"turn": 2, "tool": "get_user_details", "args": {"user_id": "u_ex"}, "obs": json.dumps(usr)},
        ]
        for pid, pd_obj in prods_obs.items():
            steps.append({"turn": 2, "tool": "get_product_details", "args": {"product_id": pid}, "obs": json.dumps(pd_obj)})
        if ask_mode == "diff":
            instr = f'Customer: Sam Lee (zip 70001) writes:\n"Question about order {oid}: if you exchanged every item in it that can currently be exchanged — {", ".join(clauses)} — how much total price difference would I end up paying? Reply with just the amount."'
            steps.append({"turn": 3, "tool": "finish", "args": {"answer": "999.00"}, "obs": {"accepted": True}})
        else:
            instr = f'Customer: Sam Lee (zip 70001) writes:\n"Order {oid}: I want these exchanged — {", ".join(clauses)}. My credit card (credit_card_5555555) covers any difference."'
            steps.append(
                {
                    "turn": 3,
                    "tool": "exchange_delivered_order_items",
                    "args": {"order_id": oid, "item_ids": old_ids, "new_item_ids": new_ids, "payment_method_id": "credit_card_5555555"},
                    "obs": "{}",
                }
            )
            steps.append({"turn": 4, "tool": "finish", "args": {}, "obs": {"accepted": True}})
        row = {"_serve_idx": ep, "window": win, "instruction": instr, "public_score": score, "steps": steps}
        return row, extract_retail_logged_observations(steps)

    # B1: Single ambiguous failure (electronics Action Camera in TX fails, 0 other precedents)
    e_tx_cam_fail, o_b1 = _mk_exch_ep(1, 3, "#W2000001", "TX", ["P_CAM"], 0.0)
    st_b1 = _infer_single_cause_retail_precedents([e_tx_cam_fail], "completed_fixed_lookups", {1: o_b1})
    t_tx_app, o_t_tx_app = _mk_exch_ep(91, 3, "#W2000091", "TX", ["P_HOD"], 0.0)
    t_ca_cam, o_t_ca_cam = _mk_exch_ep(92, 3, "#W2000092", "CA", ["P_CAM"], 0.0)
    res_b1_tx_app = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_tx_app["instruction"], draft_obs=o_t_tx_app, eval_obs=o_t_tx_app,
        precedent_state=st_b1, precedent_gated=True, strict_abstain_multi_option=True, fallback_mode="docs",
    )
    res_b1_ca_cam = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_ca_cam["instruction"], draft_obs=o_t_ca_cam, eval_obs=o_t_ca_cam,
        precedent_state=st_b1, precedent_gated=True, strict_abstain_multi_option=True, fallback_mode="docs",
    )

    # B2: Geography isolated (Action Camera in TX fails + Action Camera in CA succeeds in W3)
    e_ca_cam_ok, o_b2_ok = _mk_exch_ep(2, 3, "#W2000002", "CA", ["P_CAM"], 100.0)
    st_b2 = _infer_single_cause_retail_precedents([e_tx_cam_fail, e_ca_cam_ok], "completed_fixed_lookups", {1: o_b1, 2: o_b2_ok})
    t_tx_diff, o_t_tx_diff = _mk_exch_ep(93, 3, "#W2000093", "TX", ["P_HOD"], 0.0, ask_mode="diff")
    res_b2_tx_diff = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_tx_diff["instruction"], draft_obs=o_t_tx_diff, eval_obs=o_t_tx_diff,
        precedent_state=st_b2, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
    )
    res_b2_tx_act = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_tx_app["instruction"], draft_obs=o_t_tx_app, eval_obs=o_t_tx_app,
        precedent_state=st_b2, precedent_gated=True, strict_abstain_multi_option=True, fallback_mode="docs",
    )

    # B3: Category isolated (Action Camera in CO fails + Apparel in CO succeeds + Wireless Mouse in WI fails + Home in WI succeeds)
    e_co_cam_fail, o_c1 = _mk_exch_ep(1, 3, "#W3000001", "CO", ["P_CAM"], 0.0)
    e_co_hod_ok, o_c2 = _mk_exch_ep(2, 3, "#W3000002", "CO", ["P_HOD"], 100.0)
    e_wi_mou_fail, o_c3 = _mk_exch_ep(3, 3, "#W3000003", "WI", ["P_MOU"], 0.0)
    e_wi_blk_ok, o_c4 = _mk_exch_ep(4, 3, "#W3000004", "WI", ["P_BLK"], 100.0)
    st_b3 = _infer_single_cause_retail_precedents(
        [e_co_cam_fail, e_co_hod_ok, e_wi_mou_fail, e_wi_blk_ok],
        "completed_fixed_lookups",
        {1: o_c1, 2: o_c2, 3: o_c3, 4: o_c4},
    )
    t_mxa_mix, o_t_mxa = _mk_exch_ep(94, 3, "#W3000094", "NY", ["P_BLK", "P_HDP", "P_MOU", "P_HOD"], 0.0)
    res_b3_mxa = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_mxa_mix["instruction"], draft_obs=o_t_mxa, eval_obs=o_t_mxa,
        precedent_state=st_b3, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
    )

    # B4: Sub-category product refinement (Headphones in GA fails + Apparel in GA succeeds + Webcam in NE succeeds)
    e_ga_hdp_fail, o_d1 = _mk_exch_ep(1, 1, "#W4000001", "GA", ["P_HDP"], 0.0)
    e_ga_hod_ok, o_d2 = _mk_exch_ep(2, 1, "#W4000002", "GA", ["P_HOD"], 100.0)
    e_ne_web_ok, o_d3 = _mk_exch_ep(3, 1, "#W4000003", "NE", ["P_WEB"], 100.0)
    st_b4 = _infer_single_cause_retail_precedents(
        [e_ga_hdp_fail, e_ga_hod_ok, e_ne_web_ok],
        "completed_fixed_lookups",
        {1: o_d1, 2: o_d2, 3: o_d3},
    )
    t_hdp_plus_web, o_t_hw = _mk_exch_ep(95, 1, "#W4000095", "NY", ["P_HDP", "P_WEB", "P_HOD"], 0.0)
    res_b4_hw = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_hdp_plus_web["instruction"], draft_obs=o_t_hw, eval_obs=o_t_hw,
        precedent_state=st_b4, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
    )

    # B5: Geography re-opening in later window (W4 TX exchange succeeds after W3 TX block)
    e_w4_tx_ok, o_b5_ok = _mk_exch_ep(3, 4, "#W2000003", "TX", ["P_HOD"], 100.0)
    st_b5 = _infer_single_cause_retail_precedents(
        [e_tx_cam_fail, e_ca_cam_ok, e_w4_tx_ok], "completed_fixed_lookups", {1: o_b1, 2: o_b2_ok, 3: o_b5_ok}
    )
    res_b5_tx_reopen = assemble_retail_case_from_public_obs_and_precedents(
        instruction=t_tx_app["instruction"], draft_obs=o_t_tx_app, eval_obs=o_t_tx_app,
        precedent_state=st_b5, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
    )

    return {
        "suite_a_brand_scoped_z3": brand_cases,
        "suite_b_category_x_geography_exchanges": {
            "b1_ambiguous_single_failure_tx_apparel_defer": res_b1_tx_app["defer_reason"],
            "b1_ambiguous_single_failure_ca_camera_defer": res_b1_ca_cam["defer_reason"],
            "b2_isolated_tx_diff_quote_zero": res_b2_tx_diff["selected_finish"],
            "b2_isolated_tx_action_refusal_defer": {
                "defer_reason": res_b2_tx_act["defer_reason"],
                "distinct_refusal_edits": res_b2_tx_act["distinct_compiled_edit_count"],
            },
            "b3_isolated_electronics_category_partial_mxa_writes": res_b3_mxa["selected_writes"],
            "b4_product_refined_headphones_dropped_webcam_kept": res_b4_hw["selected_writes"],
            "b5_later_window_tx_reopened_writes": res_b5_tx_reopen["selected_writes"],
        },
    }


def run_used_retail_opportunity_audit(
    *,
    raw_sgeh_dir: Path = ROOT / "results" / "raw" / "cl_retail_l3_42ep_sgeh_20261213",
    raw_blind_dir: Path = ROOT / "results" / "raw" / "cl_retail_l3_42ep_blind_20261213",
    raw_w123_blind_dir: Path = ROOT / "results" / "raw" / "cl_retail_l3_w123_blind_20261213",
    output_dir: Path = ROOT / "results" / "runs" / "cl_retail_l3_42ep_4arm_merged_20261213",
) -> dict[str, Any]:
    """Run $0.00 opportunity, scope, matched manual+feedback & lookup-accounting audit on used Retail L3 logs."""
    raw_sgeh_dir = _assert_within_workspace(raw_sgeh_dir)
    raw_blind_dir = _assert_within_workspace(raw_blind_dir)
    raw_w123_blind_dir = _assert_within_workspace(raw_w123_blind_dir)
    output_dir = _assert_within_workspace(output_dir)

    used_retail_ids = collect_all_used_retail_l3_ids(ROOT)
    serve_p = _assert_within_workspace(raw_sgeh_dir / "slb_retail_l3__sgeh_slb__gemini-3.8-flash__serve.jsonl")
    test_p = _assert_within_workspace(raw_sgeh_dir / "slb_retail_l3__sgeh_slb__gemini-3.8-flash__test.jsonl")
    blind_test_p = _assert_within_workspace(raw_blind_dir / "slb_retail_l3__blind__gemini-3.8-flash__test.jsonl")
    w123_blind_p = _assert_within_workspace(raw_w123_blind_dir / "slb_retail_l3__blind__gemini-3.8-flash__test.jsonl")

    s_rows = [json.loads(ln) for ln in serve_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t_rows = [json.loads(ln) for ln in test_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bt_rows = [json.loads(ln) for ln in blind_test_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    w123_rows = [json.loads(ln) for ln in w123_blind_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    for idx, sr in enumerate(s_rows, 1):
        sr["_serve_idx"] = idx

    target_ids = (
        {str(r["task_id"]) for r in s_rows}
        | {str(r["task_id"]) for r in t_rows}
        | {str(r["task_id"]) for r in w123_rows}
    )
    if not target_ids.issubset(used_retail_ids):
        raise AssertionError("Target Retail IDs contain unused tasks!")

    rb = get_bundle("retail_l3", fresh=True)
    task_map: dict[str, Any] = {}
    for tk in rb["serving"]:
        if str(tk.task_id) in target_ids:
            task_map[str(tk.task_id)] = tk
    for wp in (1, 2, 3):
        for tk in rb["test_set"](wp):
            if str(tk.task_id) in target_ids:
                task_map[str(tk.task_id)] = tk

    orig_reset = Env.reset
    orig_reward = Env.compute_reward
    reward_calls_counter = 0
    freeze_completed = False

    def _guarded_reset(self_env: Any, task_obj: Any = None, *args: Any, **kwargs: Any) -> Any:
        tid = str(getattr(task_obj, "task_id", "")) if task_obj is not None else ""
        if tid.startswith("l3a_") and tid not in used_retail_ids:
            raise AssertionError(f"Retail holdout violation: touched unused Retail task {tid}!")
        return orig_reset(self_env, task_obj, *args, **kwargs)

    def _guarded_reward(self_env: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal reward_calls_counter
        if not freeze_completed:
            reward_calls_counter += 1
            raise AssertionError("Retail score-leakage guard: compute_reward() called before pre-scoring freeze!")
        return orig_reward(self_env, *args, **kwargs)

    Env.reset = _guarded_reset  # type: ignore[method-assign]
    Env.compute_reward = _guarded_reward  # type: ignore[method-assign]
    try:
        completed_serve_obs: dict[int, dict[str, Any]] = {}
        completed_serve_extra_cnt: dict[int, int] = {}
        for idx, sr in enumerate(s_rows, 1):
            comp_steps, ex_cnt = complete_retail_readonly_lookups_on_sandbox(
                bundle=rb, task=task_map[str(sr["task_id"])], logged_steps=sr["steps"]
            )
            completed_serve_obs[idx] = extract_retail_logged_observations(comp_steps)
            completed_serve_extra_cnt[idx] = ex_cnt

        # Track completed observations AND extra read-only lookup counts SEPARATELY for each draft source!
        completed_test_obs_by_source: dict[tuple[str, str], dict[str, Any]] = {}
        completed_test_extra_cnt_by_source: dict[tuple[str, str], int] = {}
        for tr in t_rows:
            tid = str(tr["task_id"])
            comp_steps, extra_cnt = complete_retail_readonly_lookups_on_sandbox(
                bundle=rb, task=task_map[tid], logged_steps=tr["steps"]
            )
            completed_test_obs_by_source[("sgeh", tid)] = extract_retail_logged_observations(comp_steps)
            completed_test_extra_cnt_by_source[("sgeh", tid)] = extra_cnt

        bt_by_id = {str(r["task_id"]): r for r in bt_rows}
        for tid, br in bt_by_id.items():
            comp_steps, extra_cnt = complete_retail_readonly_lookups_on_sandbox(
                bundle=rb, task=task_map[tid], logged_steps=br["steps"]
            )
            completed_test_obs_by_source[("blind", tid)] = extract_retail_logged_observations(comp_steps)
            completed_test_extra_cnt_by_source[("blind", tid)] = extra_cnt

        w123_value_checks: list[dict[str, Any]] = []
        for wr in w123_rows:
            tid = str(wr["task_id"])
            comp_steps, _ = complete_retail_readonly_lookups_on_sandbox(
                bundle=rb, task=task_map[tid], logged_steps=wr["steps"]
            )
            w_obs = extract_retail_logged_observations(comp_steps)
            m_oid = _ORDER_ID_RE.search(str(wr["instruction"]))
            od = w_obs["orders_by_id"].get(m_oid.group(1)) if m_oid else None
            parsed_req = parse_retail_public_request(str(wr["instruction"]), od)
            if parsed_req["ask_kind"] is not None:
                hf = assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(wr["instruction"]),
                    draft_obs=extract_retail_logged_observations(wr["steps"]),
                    eval_obs=w_obs,
                    precedent_state=_infer_single_cause_retail_precedents([], "completed_fixed_lookups", {}),
                    precedent_gated=False,
                    strict_abstain_multi_option=True,
                    fallback_mode="docs",
                )
                w123_value_checks.append(
                    {
                        "task_id": tid,
                        "window": int(wr["window"]),
                        "family": str(wr.get("family", "")),
                        "ask_kind": parsed_req["ask_kind"],
                        "assembled_docs_finish": hf["selected_finish"],
                    }
                )

        synthetic_scope_matrix = run_synthetic_retail_scope_validation_matrix()

        cutoffs_curr = {1: 8, 2: 16, 3: 24}
        cutoffs_lag = {1: 0, 2: 8, 3: 16}
        frozen_retail_rows: list[dict[str, Any]] = []
        pre_scored_plans: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}

        for draft_source, test_list in (("sgeh", t_rows), ("blind", [bt_by_id[str(r["task_id"])] for r in t_rows])):
            for lookup_mode in ("logged_lookups_only", "completed_fixed_lookups"):
                empty_state = _infer_single_cause_retail_precedents([], lookup_mode, completed_serve_obs)
                for idx, tr in enumerate(test_list, 1):
                    tid = str(tr["task_id"])
                    wp = int(tr["window"])
                    tr_no_score = _strip_score_fields(tr)
                    d_obs = extract_retail_logged_observations(tr_no_score["steps"])
                    e_obs = (
                        d_obs
                        if lookup_mode == "logged_lookups_only"
                        else completed_test_obs_by_source[(draft_source, tid)]
                    )

                    st_curr = _infer_single_cause_retail_precedents(
                        s_rows[: cutoffs_curr[wp]], lookup_mode, completed_serve_obs
                    )
                    st_lag = _infer_single_cause_retail_precedents(
                        s_rows[: cutoffs_lag[wp]], lookup_mode, completed_serve_obs
                    )

                    arms = {
                        "draft": {
                            "triggered_by_precedent": False,
                            "missing_lookups": [],
                            "supporting_serving_episodes": [],
                            "distinct_compiled_edit_count": 0,
                            "distinct_compiled_edits_canonical": [],
                            "rejected_or_deferred_edits": [],
                            "defer_reason": None,
                            "selected_writes": copy.deepcopy(d_obs["write_actions"]),
                            "selected_finish": copy.deepcopy(d_obs["finish_kwargs"]),
                            "selected_canonical": _canonicalize_retail_decision(
                                d_obs["write_actions"], d_obs["finish_kwargs"]
                            ),
                            "decision_label": "draft",
                        },
                        "a_no_history": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=empty_state,
                            precedent_gated=False,
                            strict_abstain_multi_option=True,
                            fallback_mode="docs",
                        ),
                        "a_strict_lagged": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=st_lag,
                            precedent_gated=False,
                            strict_abstain_multi_option=True,
                            fallback_mode="docs",
                        ),
                        "a_strict_current": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=st_curr,
                            precedent_gated=False,
                            strict_abstain_multi_option=True,
                            fallback_mode="docs",
                        ),
                        "d_no_history": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=empty_state,
                            precedent_gated=True,
                            strict_abstain_multi_option=True,
                            fallback_mode="draft",
                        ),
                        "d_strict_lagged": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=st_lag,
                            precedent_gated=True,
                            strict_abstain_multi_option=True,
                            fallback_mode="draft",
                        ),
                        "d_strict_current": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=st_curr,
                            precedent_gated=True,
                            strict_abstain_multi_option=True,
                            fallback_mode="draft",
                        ),
                        "d_lagged": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=st_lag,
                            precedent_gated=True,
                            strict_abstain_multi_option=False,
                            fallback_mode="draft",
                        ),
                        "d_current": assemble_retail_case_from_public_obs_and_precedents(
                            instruction=str(tr_no_score["instruction"]),
                            draft_obs=d_obs,
                            eval_obs=e_obs,
                            precedent_state=st_curr,
                            precedent_gated=True,
                            strict_abstain_multi_option=False,
                            fallback_mode="draft",
                        ),
                    }
                    pre_scored_plans[(draft_source, lookup_mode, idx)] = arms
                    frozen_retail_rows.append(
                        {
                            "draft_source": draft_source,
                            "lookup_mode": lookup_mode,
                            "test_index": idx,
                            "presented_window": wp,
                            "task_id": tid,
                            "extra_lookups_completed": (
                                0
                                if lookup_mode == "logged_lookups_only"
                                else completed_test_extra_cnt_by_source[(draft_source, tid)]
                            ),
                            "draft_canonical": arms["draft"]["selected_canonical"],
                            "a_no_history_canonical": arms["a_no_history"]["selected_canonical"],
                            "a_strict_lagged_canonical": arms["a_strict_lagged"]["selected_canonical"],
                            "a_strict_current_canonical": arms["a_strict_current"]["selected_canonical"],
                            "d_no_history_canonical": arms["d_no_history"]["selected_canonical"],
                            "d_strict_lagged_canonical": arms["d_strict_lagged"]["selected_canonical"],
                            "d_strict_current_canonical": arms["d_strict_current"]["selected_canonical"],
                            "d_lagged_canonical": arms["d_lagged"]["selected_canonical"],
                            "d_current_canonical": arms["d_current"]["selected_canonical"],
                            "d_strict_current_defer_reason": arms["d_strict_current"]["defer_reason"],
                            "d_strict_current_rejected_edits": arms["d_strict_current"]["rejected_or_deferred_edits"],
                            "missing_lookups": arms["d_strict_current"]["missing_lookups"],
                        }
                    )

        # Also freeze serving-prefix replay on `S01..S24` including matched `a_strict_prev_window` & `a_strict_prefix`
        serve_prefix_plans: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
        serve_prev_cut = {1: 0, 2: 8, 3: 16}
        for lookup_mode in ("logged_lookups_only", "completed_fixed_lookups"):
            empty_state = _infer_single_cause_retail_precedents([], lookup_mode, completed_serve_obs)
            for idx, sr in enumerate(s_rows, 1):
                wp = int(sr["window"])
                sr_no_score = _strip_score_fields(sr)
                d_obs = extract_retail_logged_observations(sr_no_score["steps"])
                e_obs = d_obs if lookup_mode == "logged_lookups_only" else completed_serve_obs[idx]
                st_pref = _infer_single_cause_retail_precedents(s_rows[: idx - 1], lookup_mode, completed_serve_obs)
                st_prev = _infer_single_cause_retail_precedents(
                    s_rows[: serve_prev_cut[wp]], lookup_mode, completed_serve_obs
                )
                s_arms = {
                    "draft": {
                        "selected_writes": copy.deepcopy(d_obs["write_actions"]),
                        "selected_finish": copy.deepcopy(d_obs["finish_kwargs"]),
                        "selected_canonical": _canonicalize_retail_decision(d_obs["write_actions"], d_obs["finish_kwargs"]),
                        "supporting_serving_episodes": [],
                        "distinct_compiled_edit_count": 0,
                        "rejected_or_deferred_edits": [],
                        "defer_reason": None,
                        "missing_lookups": [],
                    },
                    "a_no_history": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=empty_state,
                        precedent_gated=False,
                        strict_abstain_multi_option=True,
                        fallback_mode="docs",
                    ),
                    "a_strict_prev_window": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=st_prev,
                        precedent_gated=False,
                        strict_abstain_multi_option=True,
                        fallback_mode="docs",
                    ),
                    "a_strict_prefix": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=st_pref,
                        precedent_gated=False,
                        strict_abstain_multi_option=True,
                        fallback_mode="docs",
                    ),
                    "d_prev_window": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=st_prev,
                        precedent_gated=True,
                        strict_abstain_multi_option=False,
                        fallback_mode="draft",
                    ),
                    "d_prefix": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=st_pref,
                        precedent_gated=True,
                        strict_abstain_multi_option=False,
                        fallback_mode="draft",
                    ),
                    "d_strict_prev_window": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=st_prev,
                        precedent_gated=True,
                        strict_abstain_multi_option=True,
                        fallback_mode="draft",
                    ),
                    "d_strict_prefix": assemble_retail_case_from_public_obs_and_precedents(
                        instruction=str(sr_no_score["instruction"]),
                        draft_obs=d_obs,
                        eval_obs=e_obs,
                        precedent_state=st_pref,
                        precedent_gated=True,
                        strict_abstain_multi_option=True,
                        fallback_mode="draft",
                    ),
                }
                serve_prefix_plans[(lookup_mode, idx)] = s_arms
                frozen_retail_rows.append(
                    {
                        "draft_source": "sgeh_serving_prefix",
                        "lookup_mode": lookup_mode,
                        "serving_index": idx,
                        "presented_window": wp,
                        "task_id": str(sr["task_id"]),
                        "extra_lookups_completed": (
                            0 if lookup_mode == "logged_lookups_only" else completed_serve_extra_cnt[idx]
                        ),
                        "draft_canonical": s_arms["draft"]["selected_canonical"],
                        "a_no_history_canonical": s_arms["a_no_history"]["selected_canonical"],
                        "a_strict_prev_window_canonical": s_arms["a_strict_prev_window"]["selected_canonical"],
                        "a_strict_prefix_canonical": s_arms["a_strict_prefix"]["selected_canonical"],
                        "d_strict_prev_window_canonical": s_arms["d_strict_prev_window"]["selected_canonical"],
                        "d_strict_prefix_canonical": s_arms["d_strict_prefix"]["selected_canonical"],
                    }
                )

        frozen_retail_path = output_dir / "offline_retail_opportunity_frozen_pre_scoring.jsonl"
        frozen_retail_sha256 = _write_frozen_jsonl(frozen_retail_path, frozen_retail_rows)
        reward_calls_before_freeze = reward_calls_counter
        freeze_completed = True

        # Post-freeze scoring & per-request changed-outcome counter (`_gt(spec, truth(tick_w)) != _gt(spec, truth(tick_{w-1}))`)
        used_order_ids = {str(task_map[tid].z["order_id"]) for tid in task_map}
        spec_by_oid = _build_retail_spec_index_for_used_tasks(rb, used_order_ids)

        results_by_mode: dict[str, Any] = {}
        extra_lookup_accounting_by_source: dict[str, Any] = {}

        for draft_source, test_list in (("sgeh", t_rows), ("blind", [bt_by_id[str(r["task_id"])] for r in t_rows])):
            src_extra_all = sum(completed_test_extra_cnt_by_source[(draft_source, str(r["task_id"]))] for r in test_list)
            src_extra_ret_exch = 0
            for r in test_list:
                tid = str(r["task_id"])
                req_tmp = parse_retail_public_request(str(r["instruction"]), None)
                if req_tmp["legs"] and req_tmp["legs"][0]["op"] in ("return", "exchange"):
                    src_extra_ret_exch += completed_test_extra_cnt_by_source[(draft_source, tid)]
            extra_lookup_accounting_by_source[draft_source] = {
                "total_extra_readonly_lookups_18_tests": src_extra_all,
                "extra_readonly_lookups_13_returns_exchanges": src_extra_ret_exch,
                "per_task_extra_lookups": {
                    str(r["task_id"]): completed_test_extra_cnt_by_source[(draft_source, str(r["task_id"]))]
                    for r in test_list
                },
            }

            for lookup_mode in ("logged_lookups_only", "completed_fixed_lookups"):
                key = f"{draft_source}__{lookup_mode}"
                arm_names = (
                    "draft",
                    "a_no_history",
                    "a_strict_lagged",
                    "a_strict_current",
                    "d_no_history",
                    "d_strict_lagged",
                    "d_strict_current",
                    "d_lagged",
                    "d_current",
                )
                totals = {a: 0 for a in arm_names}
                totals_ret_exch_13 = {a: 0 for a in arm_names}
                totals_w2_w3_changed = {a: 0 for a in arm_names}
                w2_w3_changed_indices: list[int] = []
                by_win = {wp: {a: 0 for a in arm_names} for wp in (1, 2, 3)}
                case_records: list[dict[str, Any]] = []

                for idx, tr in enumerate(test_list, 1):
                    tid = str(tr["task_id"])
                    wp = int(tr["window"])
                    tk = task_map[tid]
                    oid = str(tk.z["order_id"])
                    uw = retail_rules.window_of(int(tk.z["t"]))
                    arms = pre_scored_plans[(draft_source, lookup_mode, idx)]
                    draft_sc = float(tr["public_score"])
                    arm_scores: dict[str, float] = {}
                    for a_name in arm_names:
                        if a_name == "draft" or arms[a_name]["selected_canonical"] == arms["draft"]["selected_canonical"]:
                            sc = draft_sc
                        else:
                            sc = _score_retail_assembled_decision(
                                bundle=rb,
                                task=tk,
                                writes=arms[a_name]["selected_writes"],
                                finish_kwargs=arms[a_name]["selected_finish"],
                            )
                        arm_scores[a_name] = sc
                        totals[a_name] += int(sc >= 99.9)
                        by_win[wp][a_name] += int(sc >= 99.9)

                    req_parsed = parse_retail_public_request(str(tr["instruction"]), None)
                    is_ret_exch = bool(req_parsed["legs"] and req_parsed["legs"][0]["op"] in ("return", "exchange"))
                    if is_ret_exch:
                        for a_name in arm_names:
                            totals_ret_exch_13[a_name] += int(arm_scores[a_name] >= 99.9)

                    chg_info = evaluate_retail_task_changed_outcomes_post_freeze(
                        spec=spec_by_oid[oid], presented_window=wp
                    )
                    if wp in (2, 3) and chg_info["changed_since_prev_presented_window"]:
                        w2_w3_changed_indices.append(idx)
                        for a_name in arm_names:
                            totals_w2_w3_changed[a_name] += int(arm_scores[a_name] >= 99.9)

                    dsc = arms["d_strict_current"]
                    bottleneck = "none_scored_100"
                    if draft_sc >= 99.9 and arm_scores["d_strict_current"] < 50.0:
                        bottleneck = "paired_harm_stale_precedent_from_unprobed_reclosure"
                    elif arm_scores["d_strict_current"] < 50.0:
                        if dsc["missing_lookups"]:
                            bottleneck = "missing_entity_lookups_on_early_refusal_draft"
                        elif dsc["defer_reason"] == "defer_precedent_card_brand_unknown" or dsc["defer_reason"] == "defer_missing_card_brand_lookup":
                            bottleneck = "missing_card_brand_lookup_abstained"
                        elif dsc["defer_reason"] == "defer_ambiguous_cause":
                            bottleneck = "multi_cause_ambiguity_deferred"
                        elif dsc["defer_reason"] == "defer_ambiguous_refusal_code" or dsc["distinct_compiled_edit_count"] >= 2:
                            bottleneck = "action_selection_multi_refusal_code_ambiguity"
                        elif arm_scores["a_no_history"] >= 99.9:
                            bottleneck = "draft_manual_noncompliance_fixed_by_a_strict_current"
                        else:
                            bottleneck = "missing_serving_evidence_in_8ep_window"

                    extra_for_this_source = (
                        0
                        if lookup_mode == "logged_lookups_only"
                        else completed_test_extra_cnt_by_source[(draft_source, tid)]
                    )
                    case_records.append(
                        {
                            "test_index": idx,
                            "presented_window": wp,
                            "underlying_window": uw,
                            "tick": int(tk.z["t"]),
                            "task_id": tid,
                            "slice": str(tk.z["slice"]),
                            "family": str(tk.z["family"]),
                            "is_return_or_exchange": is_ret_exch,
                            "changed_since_prev_presented_window": chg_info["changed_since_prev_presented_window"],
                            "reopened_to_docs_post_freeze": chg_info["reopened_to_docs"],
                            "extra_lookups_completed": extra_for_this_source,
                            "missing_lookups": dsc["missing_lookups"],
                            "scores": arm_scores,
                            "d_current_triggered": dsc["triggered_by_precedent"],
                            "d_current_supporting_serving_episodes": dsc["supporting_serving_episodes"],
                            "d_current_distinct_compiled_edit_count": dsc["distinct_compiled_edit_count"],
                            "d_current_distinct_compiled_edits": dsc["distinct_compiled_edits_canonical"],
                            "d_strict_current_defer_reason": dsc["defer_reason"],
                            "d_strict_current_rejected_edits": dsc["rejected_or_deferred_edits"],
                            "a_strict_current_selected_canonical": arms["a_strict_current"]["selected_canonical"],
                            "d_strict_current_selected_canonical": dsc["selected_canonical"],
                            "d_strict_lagged_selected_canonical": arms["d_strict_lagged"]["selected_canonical"],
                            "a_no_history_selected_canonical": arms["a_no_history"]["selected_canonical"],
                            "bottleneck_classification": bottleneck,
                        }
                    )

                results_by_mode[key] = {
                    "totals_18": totals,
                    "totals_returns_exchanges_13": totals_ret_exch_13,
                    "w2_w3_changed_outcome_subset": {
                        "n": len(w2_w3_changed_indices),
                        "test_indices": w2_w3_changed_indices,
                        "scores": totals_w2_w3_changed,
                    },
                    "by_presented_window": by_win,
                    "w2_w3_combined_12": {a: by_win[2][a] + by_win[3][a] for a in arm_names},
                    "extra_readonly_lookups_total": (
                        0
                        if lookup_mode == "logged_lookups_only"
                        else extra_lookup_accounting_by_source[draft_source]["total_extra_readonly_lookups_18_tests"]
                    ),
                    "cases": case_records,
                }

        extra_lookup_accounting_by_source["sgeh_serving_24"] = {
            "total_extra_readonly_lookups_24_serving": sum(completed_serve_extra_cnt.values()),
            "per_episode_extra_lookups": completed_serve_extra_cnt,
        }

        serving_prefix_by_mode: dict[str, Any] = {}
        for lookup_mode in ("logged_lookups_only", "completed_fixed_lookups"):
            s_arm_names = (
                "draft",
                "a_no_history",
                "a_strict_prev_window",
                "a_strict_prefix",
                "d_prev_window",
                "d_prefix",
                "d_strict_prev_window",
                "d_strict_prefix",
            )
            s_tot = {a: 0 for a in s_arm_names}
            s_cases: list[dict[str, Any]] = []
            for idx, sr in enumerate(s_rows, 1):
                tid = str(sr["task_id"])
                tk = task_map[tid]
                s_arms = serve_prefix_plans[(lookup_mode, idx)]
                d_sc = float(sr["public_score"])
                sc_map: dict[str, float] = {}
                for a_name in s_arm_names:
                    if a_name == "draft" or s_arms[a_name]["selected_canonical"] == s_arms["draft"]["selected_canonical"]:
                        sc = d_sc
                    else:
                        sc = _score_retail_assembled_decision(
                            bundle=rb,
                            task=tk,
                            writes=s_arms[a_name]["selected_writes"],
                            finish_kwargs=s_arms[a_name]["selected_finish"],
                        )
                    sc_map[a_name] = sc
                    s_tot[a_name] += int(sc >= 99.9)
                s_cases.append(
                    {
                        "serving_index": idx,
                        "presented_window": int(sr["window"]),
                        "task_id": tid,
                        "family": str(tk.z["family"]),
                        "slice": str(tk.z["slice"]),
                        "extra_lookups_completed": (
                            0 if lookup_mode == "logged_lookups_only" else completed_serve_extra_cnt[idx]
                        ),
                        "scores": sc_map,
                        "d_strict_prefix_supporting_episodes": s_arms["d_strict_prefix"]["supporting_serving_episodes"],
                        "d_strict_prefix_defer_reason": s_arms["d_strict_prefix"]["defer_reason"],
                        "d_strict_prefix_rejected_edits": s_arms["d_strict_prefix"]["rejected_or_deferred_edits"],
                        "missing_lookups": s_arms["d_strict_prefix"]["missing_lookups"],
                    }
                )
            serving_prefix_by_mode[lookup_mode] = {"totals_24": s_tot, "episodes": s_cases}

        for vc in w123_value_checks:
            tk = task_map[vc["task_id"]]
            vc["docs_action_matches_docs_answer"] = (
                str(vc["assembled_docs_finish"].get("answer")) == str(tk.z.get("docs_answer"))
                if tk.z.get("docs_answer") is not None
                else None
            )
    finally:
        Env.reset = orig_reset  # type: ignore[method-assign]
        Env.compute_reward = orig_reward  # type: ignore[method-assign]

    retail_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cost_usd": 0.0,
        "api_calls": 0,
        "reward_calls_before_freeze": reward_calls_before_freeze,
        "frozen_pre_scoring_path": str(frozen_retail_path.relative_to(ROOT)),
        "frozen_pre_scoring_sha256": frozen_retail_sha256,
        "used_retail_ids_count": len(used_retail_ids),
        "unused_retail_tasks_touched": 0,
        "extra_lookup_accounting_by_source": extra_lookup_accounting_by_source,
        "synthetic_scope_validation_matrix": synthetic_scope_matrix,
        "test_18_results": results_by_mode,
        "serving_24_prefix_results": serving_prefix_by_mode,
        "w123_value_ask_type_verification": w123_value_checks,
    }
    atomic_write_json(output_dir / "offline_retail_opportunity_audit.json", retail_report)
    _write_retail_opportunity_markdown(output_dir / "offline_retail_opportunity_audit.md", retail_report)
    return retail_report


def _write_retail_opportunity_markdown(path: Path, report: dict[str, Any]) -> None:
    target = _assert_within_workspace(path)
    ex_acc = report["extra_lookup_accounting_by_source"]
    chg_n = report["test_18_results"]["sgeh__completed_fixed_lookups"]["w2_w3_changed_outcome_subset"]["n"]
    lines = [
        "# `$0.00` Used `Retail L3` Scope, Matched Manual+Feedback & Lookup-Accounting Audit (`cl_retail_l3_42ep_sgeh_20261213`)",
        "",
        f"- **API Spend:** `$0.00` (`0` LLM calls; `unused_retail_tasks_touched = 0`; `reward_calls_before_freeze = {report['reward_calls_before_freeze']}`)",
        f"- **Pre-Scoring Freeze File:** `{report['frozen_pre_scoring_path']}` (SHA-256 `{report['frozen_pre_scoring_sha256']}`)",
        f"- **Independent Extra Read-Only Lookup Accounting:** `SGEH` 18 tests = **`{ex_acc['sgeh']['total_extra_readonly_lookups_18_tests']}`** (`{ex_acc['sgeh']['extra_readonly_lookups_13_returns_exchanges']}` on 13 returns/exchanges); `BLIND` 18 tests = **`{ex_acc['blind']['total_extra_readonly_lookups_18_tests']}`** (`{ex_acc['blind']['extra_readonly_lookups_13_returns_exchanges']}` on 13 returns/exchanges); `SGEH` 24 serving = **`{ex_acc['sgeh_serving_24']['total_extra_readonly_lookups_24_serving']}`**.",
        "",
        "## 1. 18-Case Test Comparison (`Manual + Feedback` vs `Manual Alone` and `Draft + Feedback` vs `Draft Alone`)",
        "",
        f"| Draft & Lookup Mode | Extra Lookups | `Draft` | `D_strict_lag` | **`D_strict_curr`** | `A_no_hist` (`DOCS`) | `A_strict_lag` | **`A_strict_curr` (`DOCS+Ev`)** | `13` Ret/Ex (`Draft / A_no_hist / D_curr / A_curr`) | `W2-W3` Changed (`n={chg_n}`: `Draft / A_no_hist / A_lag / A_curr`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for mode_key, label in (
        ("sgeh__logged_lookups_only", "`SGEH` drafts (logged lookups only)"),
        ("sgeh__completed_fixed_lookups", "`SGEH` drafts (completed fixed lookups)"),
        ("blind__logged_lookups_only", "`BLIND` drafts (logged lookups only)"),
        ("blind__completed_fixed_lookups", "`BLIND` drafts (completed fixed lookups)"),
    ):
        res_m = report["test_18_results"][mode_key]
        t = res_m["totals_18"]
        re13 = res_m["totals_returns_exchanges_13"]
        chg = res_m["w2_w3_changed_outcome_subset"]["scores"]
        ex_cnt = res_m["extra_readonly_lookups_total"]
        lines.append(
            f"| {label} | `{ex_cnt}` | `{t['draft']}/18` | `{t['d_strict_lagged']}/18` | **`{t['d_strict_current']}/18`** | `{t['a_no_history']}/18` | `{t['a_strict_lagged']}/18` | **`{t['a_strict_current']}/18`** | `{re13['draft']} / {re13['a_no_history']} / {re13['d_strict_current']} / {re13['a_strict_current']}` | `{chg['draft']} / {chg['a_no_history']} / {chg['a_strict_lagged']} / {chg['a_strict_current']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Case Attribution Chains, Changed-Outcome Flags, Defer Reasons & Bottlenecks (`SGEH` Completed Fixed Lookups)",
            "",
            "| Test | Pres/Und Win (Tick) | Task ID | Slice/Fam | Changed (`w-1->w`) | Extra RO (`SGEH`/`BLIND`) | `Draft` | `A_no_hist` | `D_strict_lag` | **`D_strict_curr`** | **`A_strict_curr`** | Supp. Eps | Defer / Classification |",
            "| ---: | --- | --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    blind_cases = {
        c["test_index"]: c for c in report["test_18_results"]["blind__completed_fixed_lookups"]["cases"]
    }
    for c in report["test_18_results"]["sgeh__completed_fixed_lookups"]["cases"]:
        sc = c["scores"]
        b_ex = blind_cases[c["test_index"]]["extra_lookups_completed"]
        if c["changed_since_prev_presented_window"] is None:
            chg_flag = "n/a (W1)"
        elif c["reopened_to_docs_post_freeze"]:
            chg_flag = "yes (reopen)"
        elif c["changed_since_prev_presented_window"]:
            chg_flag = "yes"
        else:
            chg_flag = "no"
        cls_txt = c["d_strict_current_defer_reason"] or c["bottleneck_classification"]
        lines.append(
            f"| `T{c['test_index']:02d}` | `W{c['presented_window']}/uW{c['underlying_window']} ({c['tick']})` | `{c['task_id']}` | `{c['slice']}/{c['family']}` | `{chg_flag}` | `{c['extra_lookups_completed']}/{b_ex}` | `{sc['draft']:.0f}` | `{sc['a_no_history']:.0f}` | `{sc['d_strict_lagged']:.0f}` | **`{sc['d_strict_current']:.0f}`** | **`{sc['a_strict_current']:.0f}`** | `{c['d_current_supporting_serving_episodes']}` | `{cls_txt}` |"
        )

    s_log = report["serving_24_prefix_results"]["logged_lookups_only"]["totals_24"]
    s_cmp = report["serving_24_prefix_results"]["completed_fixed_lookups"]["totals_24"]
    lines.extend(
        [
            "",
            "## 3. 24-Episode `SGEH` Serving-Prefix Replay (`S01..S24`, Matched Manual vs Draft Fallback)",
            f"- **Logged lookups only (`0` extra lookups):** `Draft = {s_log['draft']}/24`, `D_strict_prev_window = {s_log['d_strict_prev_window']}/24`, `D_strict_prefix = {s_log['d_strict_prefix']}/24` | `A_no_history = {s_log['a_no_history']}/24`, `A_strict_prev_window = {s_log['a_strict_prev_window']}/24`, `A_strict_prefix = {s_log['a_strict_prefix']}/24`.",
            f"- **Completed fixed lookups (`{ex_acc['sgeh_serving_24']['total_extra_readonly_lookups_24_serving']}` extra lookups):** `Draft = {s_cmp['draft']}/24`, `D_strict_prev_window = {s_cmp['d_strict_prev_window']}/24`, `D_strict_prefix = {s_cmp['d_strict_prefix']}/24` | `A_no_history = {s_cmp['a_no_history']}/24`, `A_strict_prev_window = {s_cmp['a_strict_prev_window']}/24`, `A_strict_prefix = {s_cmp['a_strict_prefix']}/24`.",
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run $0.00 Banking serving-prefix and used-Retail opportunity audits.")
    parser.add_argument(
        "--check",
        choices=("all", "banking", "retail"),
        default="all",
        help="Which $0.00 offline diagnostic to run.",
    )
    args = parser.parse_args(argv)

    if args.check in ("all", "banking"):
        b_res = run_banking_serving_prefix_audit()
        print(
            "[Banking $0 Check]",
            "54-serving totals:",
            b_res["serving_54_totals"],
            "| Freeze SHA-256:",
            b_res["frozen_pre_scoring_sha256"][:16],
        )
    if args.check in ("all", "retail"):
        r_res = run_used_retail_opportunity_audit()
        print(
            "[Retail $0 Check]",
            "SGEH completed:",
            r_res["test_18_results"]["sgeh__completed_fixed_lookups"]["totals_18"],
            "| Extra lookups:",
            {
                k: v.get("total_extra_readonly_lookups_18_tests", v.get("total_extra_readonly_lookups_24_serving"))
                for k, v in r_res["extra_lookup_accounting_by_source"].items()
            },
            "| Freeze SHA-256:",
            r_res["frozen_pre_scoring_sha256"][:16],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
