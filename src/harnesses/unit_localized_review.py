"""Unit-Localized Counterfactual Elimination Review vs. Whole-Case Unconstrained Distinct Review.

Implements `setup-debates/2026-12-16-unit-localized-counterfactual-review.md`:
  - Single process, single run ID (`slb_bank_unit_localized_review_20261216`), single shared `CostLedger` (`--max-usd 1.95`).
  - Refuses to relaunch if `run_dir`, `raw_dir`, or any `api_ledger.jsonl` row already exists for `run_id`.
  - Excludes all `452` previously used `banking_l3` IDs across `results/raw`, `results/runs` (including both `DEV1`
    `cl_bank_clause_control_20261214` and `DEV2` `slb_bank_selective_distinct_review_20261215`), and `setup-debates`,
    selecting `14` untouched `W2–W4` test tasks per window via smallest `SHA-256("unit-localized-review-v1|<task_id>")`.
  - Compares three arms on the exact same 42 fresh tasks with ZERO drafter variance, ZERO trigger-set difference,
    matched 1-call-per-reviewed-task LLM budget, alternating `[W, U]` / `[U, W]` call order, and matched 2-candidate
    cardinality (`{a_draft, a_alt}`):
      * `Arm 0` (`Draft Only`): Frozen `Cache + Workflow Only` base trajectory.
      * `Arm W` (`Whole-Case Unconstrained Review`): Study-2 single-turn distinct-alternative reviewer + abstention.
      * `Arm U` (`Unit-Localized Counterfactual Elimination Review`): Locks unflagged atomic units (`legs`/`lines`),
        eliminates publicly contradicted unit dispositions using causal `1..cutoff` precedents + causal `read_docs`,
        queries `gemini-3.8-flash` for per-flagged-unit surviving alternative + `accept`/`abstain`, and compiles back
        into one whole-case `a_alt_U` and one `a_final_U` via `policy/case_forms`.
  - Enforces strict pre-feedback serialization (`reward_calls_before_freeze == 0` verified before `Env.compute_reward()`).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.audit_mdfr_clause_support_offline import (  # noqa: E402
    extract_banking_public_case_observations,
)
from scripts.run_slb_mini import _convert_slb_tools  # noqa: E402
from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import (  # noqa: E402
    MAX_TURNS_PER_TASK,
    TARGET_WINDOWS,
    TASKS_PER_WINDOW,
    WINDOW_CUTOFFS_AND_TIMESTAMPS,
    make_banking_env,
    reconstruct_frozen_window_harnesses,
)
from src.harnesses.ecsl_harness import (  # noqa: E402
    MDFRHarness,
    is_read_only_lookup_tool,
)
from src.harnesses.note_visibility_pilot import build_banking_l3_case_scope_index  # noqa: E402
from src.harnesses.selective_distinct_review import (  # noqa: E402
    SelectiveReviewTaskEntry,
    _ep_card_amounts,
    _ep_transfer_amounts,
    _format_precedent_row_for_reviewer,
    _lookup_card_merchant_id_for_grouping,
    _score_draft_steps_retrospectively,
    _score_single_commit_action_retrospectively,
    build_causal_precedent_history,
    canonicalize_commit_action,
    complete_missing_public_entity_lookups,
    evaluate_public_precedent_trigger_T_prec,
    render_distinct_reviewer_prompts,
    run_single_draft_trajectory_no_feedback,
    validate_distinct_alternative_on_sandbox,
)
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI wraps unit-localized runners.

DEFAULT_UNIT_LOCALIZED_RUN_ID = "slb_bank_unit_localized_review_20261216"
UNIT_LOCALIZED_TASK_SALT = "unit-localized-review-v1|"
UNIT_DEBATE_DOC_FILENAME = "2026-12-16-unit-localized-counterfactual-review.md"

_BANK3_ID_RE = re.compile(r"\bbank3_[0-9a-f]+\b")
_PUBLIC_CASE_ID_RE = re.compile(r"\b((?:TXN|LIM|TRF)-\d+)\b")

UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT = (
    "You are an independent unit-level policy reviewer operating in an environment where operational practice can "
    "shift across serving windows relative to the written manual.\n\n"
    "UNIT-LOCALIZED REVIEW PROTOCOL:\n"
    "1. LOCK UNFLAGGED UNITS: Multi-part requests (`legs` or `lines`) have been decomposed into atomic decision units "
    "under the manual's case-form rules. Units marked `UNFLAGGED_LOCKED` have zero prior manual-precedent conflicts "
    "and are locked at their draft dispositions. Review ONLY the units listed under `CONFLICT_FLAGGED_UNITS`.\n"
    "2. SELECT FROM SURVIVING NON-CONTRADICTED UNIT DISPOSITIONS: For each `CONFLICT_FLAGGED` unit, dispositions "
    "already contradicted by causal `1..cutoff` public outcomes have been eliminated. Choose `alt_disposition` "
    "strictly from that unit's `allowed_distinct_alt_dispositions` list.\n"
    "3. COMPARE MANUAL VARIABLES FIRST: Compare `Score=0.0` vs. `Score=100.0` precedents primarily along the numeric "
    "thresholds, running totals, and categorical dimensions explicitly referenced in the invoked manual rule section "
    "and reason-code documentation (noting that later serving windows supersede contradicted earlier windows). "
    "Check whether a threshold shift or documented corridor/cap rule explains the precedents monotonically before "
    "attributing failures to unreferenced entity metadata. Treat `UNKNOWN` fields as unobserved.\n"
    "4. DECIDE PER FLAGGED UNIT (`unit_decision` in `{\"accept\", \"abstain\"}`): Choose `\"accept\"` when causal "
    "precedents concretely falsify `draft_unit_disposition` on a parameter region covering this unit (without a more "
    "recent or tighter `Score=100.0` precedent confirming `draft_unit_disposition`) AND support `alt_disposition`. "
    "Choose `\"abstain\"` when this unit sits closer to a confirmed `Score=100.0` precedent supporting the draft or "
    "when `1..cutoff` leaves `draft_unit_disposition` at least as plausible as `alt_disposition`.\n\n"
    "OUTPUT FORMAT (strict JSON object ONLY, no markdown fences):\n"
    "{\n"
    '  "flagged_unit_reviews": [\n'
    "    {\n"
    '      "unit_id": "<unit_id>",\n'
    '      "alt_disposition": {"action": "approve" | "escalate" | "deny", "reason": "<reason_code_or_null>"},\n'
    '      "supporting_precedent_episodes": [<int>, ...],\n'
    '      "distinguishing_evidence": "<evidence comparing alt_disposition vs draft_unit_disposition>",\n'
    '      "unit_decision": "accept" | "abstain"\n'
    "    }\n"
    "  ],\n"
    '  "rationale": "<concise summary>"\n'
    "}"
)


def collect_prior_banking_ids_for_unit_localized_review(
    *,
    bundle: dict[str, Any],
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, int], set[str]]:
    """Collect every previously used `banking_l3` ID across raw logs, runs (incl. DEV1 & DEV2), and debates."""
    root_res = root.resolve()
    universe = {str(t.task_id) for t in bundle["serving"]} | {
        str(t.task_id)
        for w in range(len(bundle["rules"].WINDOW_STARTS))
        for t in bundle["test_set"](w)
    }

    m_cut = re.search(r"(202\d{5})$", ignore_run_id or "")
    cutoff_ymd = m_cut.group(1) if m_cut else None

    per_file_counts: dict[str, int] = {}
    excluded: set[str] = set()
    for rel_sub in ("results/raw", "results/runs", "setup-debates"):
        sub_dir = (root_res / rel_sub).resolve()
        if not sub_dir.is_dir() or not sub_dir.is_relative_to(root_res):
            continue
        for dirpath, _dirnames, filenames in os.walk(sub_dir):
            dp = Path(dirpath).resolve()
            if ignore_run_id and dp.name == ignore_run_id:
                continue
            if cutoff_ymd:
                m_dp = re.search(r"(202\d{5})$", dp.name)
                if m_dp and m_dp.group(1) > cutoff_ymd:
                    continue
            for fn in sorted(filenames):
                if not fn.endswith((".json", ".jsonl", ".md")):
                    continue
                if fn == UNIT_DEBATE_DOC_FILENAME:
                    continue
                if cutoff_ymd:
                    m_fn = re.match(r"^(202\d)-(\d{2})-(\d{2})-", fn)
                    if m_fn and f"{m_fn.group(1)}{m_fn.group(2)}{m_fn.group(3)}" > cutoff_ymd:
                        continue
                fpath = (dp / fn).resolve()
                if not fpath.is_relative_to(root_res):
                    continue
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                found = {m.group(0) for m in _BANK3_ID_RE.finditer(txt)} & universe
                if found:
                    per_file_counts[str(fpath.relative_to(root_res))] = len(found)
                    excluded |= found
    return per_file_counts, excluded


def select_42_fresh_unit_localized_tasks(
    *,
    bundle: dict[str, Any] | None = None,
    harnesses_by_window: dict[int, dict[str, MDFRHarness]] | None = None,
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, Any], list[Any], list[SelectiveReviewTaskEntry], dict[str, Any]]:
    """Select 14 untouched W2–W4 test tasks/window via smallest SHA-256(`unit-localized-review-v1|<task_id>`)."""
    b = bundle if bundle is not None else get_bundle("banking_l3", fresh=True)
    h_by_win, history_meta = (
        (harnesses_by_window, None)
        if harnesses_by_window is not None
        else reconstruct_frozen_window_harnesses(bundle=b, root=root)
    )
    if history_meta is None:
        _, history_meta = reconstruct_frozen_window_harnesses(bundle=b, root=root)

    cid_to_scope = build_banking_l3_case_scope_index(b)
    source_files_map, excluded_ids = collect_prior_banking_ids_for_unit_localized_review(
        bundle=b,
        root=root,
        ignore_run_id=ignore_run_id,
    )

    selected_tasks: list[Any] = []
    entries: list[SelectiveReviewTaskEntry] = []
    pool_counts_by_window: dict[str, dict[str, int]] = {}
    idx_global = 0

    for w in TARGET_WINDOWS:
        row_cutoff, frozen_ts = WINDOW_CUTOFFS_AND_TIMESTAMPS[w]
        w_canonical = list(b["test_set"](w))
        canonical_pos_map = {str(t.task_id): pos for pos, t in enumerate(w_canonical)}
        remaining = [t for t in w_canonical if str(t.task_id) not in excluded_ids]
        if len(remaining) < TASKS_PER_WINDOW:
            raise RuntimeError(
                f"Insufficient untouched test candidates in W{w}: {len(remaining)} < {TASKS_PER_WINDOW}"
            )

        ranked = sorted(
            remaining,
            key=lambda t: (
                hashlib.sha256(f"{UNIT_LOCALIZED_TASK_SALT}{t.task_id}".encode("utf-8")).hexdigest(),
                str(t.task_id),
            ),
        )
        chosen_ids = {str(t.task_id) for t in ranked[:TASKS_PER_WINDOW]}
        chosen_canonical = [t for t in w_canonical if str(t.task_id) in chosen_ids]
        if len(chosen_canonical) != TASKS_PER_WINDOW:
            raise RuntimeError(f"Expected {TASKS_PER_WINDOW} selected tasks in W{w}, got {len(chosen_canonical)}")

        pool_counts_by_window[f"W{w}"] = {
            "total_window_test_tasks": len(w_canonical),
            "remaining_untouched_candidates": len(remaining),
            "selected_count": len(chosen_canonical),
            "remaining_in_reserve_after_selection": len(remaining) - len(chosen_canonical),
        }

        h_a = h_by_win[w]["arm_a_cache_only"]
        for t in chosen_canonical:
            idx_global += 1
            tid = str(t.task_id)
            m_cid = _PUBLIC_CASE_ID_RE.search(str(t.instruction))
            if m_cid is None:
                raise RuntimeError(f"Missing public case ID in test task {tid}")
            pub_cid = m_cid.group(1)
            gt_scope = cid_to_scope[pub_cid]
            read_scope = infer_public_slb_scope(str(t.instruction))
            if read_scope != gt_scope:
                raise RuntimeError(f"Routing mismatch on {tid}: {read_scope} != {gt_scope}")

            sc_a = h_a.scopes.get(read_scope)
            shown_doc_keys = (
                list(sc_a.specific_docs.keys())[-h_a.max_cached_docs_per_scope :]
                if sc_a is not None
                else []
            )
            sha_sel = hashlib.sha256(f"{UNIT_LOCALIZED_TASK_SALT}{tid}".encode("utf-8")).hexdigest()

            selected_tasks.append(t)
            entries.append(
                SelectiveReviewTaskEntry(
                    task_index=idx_global,
                    window=w,
                    canonical_window_pos=canonical_pos_map[tid],
                    row_cutoff=row_cutoff,
                    frozen_timestamp=frozen_ts,
                    task_id=tid,
                    sha256_selection_key=sha_sel,
                    sha256_random_control_key=sha_sel,
                    public_case_id=pub_cid,
                    expected_public_scope=read_scope,
                    cached_doc_keys_shown=shown_doc_keys,
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

    source_files_to_hash = [
        ROOT / "src/harnesses/unit_localized_review.py",
        ROOT / "src/harnesses/selective_distinct_review.py",
        ROOT / "src/harnesses/banking_clause_control.py",
        ROOT / "scripts/audit_mdfr_clause_support_offline.py",
    ]
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files_to_hash
        if p.is_file()
    }

    manifest_doc = {
        "evaluation_label": "fresh_holdout_unit_localized_vs_whole_case_selective_review",
        "debate_protocol_path": f"setup-debates/{UNIT_DEBATE_DOC_FILENAME}",
        "scenario": "banking_l3",
        "windows": list(TARGET_WINDOWS),
        "tasks_per_window": TASKS_PER_WINDOW,
        "total_selected_test_tasks": len(entries),
        "selection_rule": (
            f"14 smallest SHA-256('{UNIT_LOCALIZED_TASK_SALT}<task_id>') per window from untouched pool "
            "(excluding all 452 prior banking_l3 IDs including DEV1 and DEV2), restored to canonical test_set(w) order"
        ),
        "prior_files_with_banking_ids_count": len(source_files_map),
        "prior_files_with_banking_ids": source_files_map,
        "excluded_task_ids_count": len(excluded_ids),
        "excluded_task_ids": sorted(excluded_ids),
        "pool_counts_by_window": pool_counts_by_window,
        "drafter_settings": {
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "thinking_budget": 0,
            "max_output_tokens": 2048,
            "max_turns": MAX_TURNS_PER_TASK,
        },
        "reviewer_settings": {
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "thinking_budget": 1024,
            "max_output_tokens": 2048,
            "shared_trigger": "T_prec_unit (pre-commit conflict + helpfulness check)",
            "alternating_arm_order": "[arm_w, arm_u] / [arm_u, arm_w]",
            "hard_budget_cap_usd": 1.95,
        },
        "stopping_and_decision_rule": {
            "mechanism_h1": "either_correct_u - either_correct_w >= 3 on shared reviewed subset S",
            "primary_h2_pass_requires_all": [
                "completed_tasks == 42 and unmatched_infrastructure_errors == 0 and reward_calls_before_freeze == 0",
                "arm_u_minus_arm_0 >= 3",
                "arm_u_correct > arm_w_whole_case_correct",
                "windows_with_positive_net_gain_u_vs_0 >= 2",
                "general_mistakes_u_draft100_to_final0 <= 1",
            ],
        },
        "prompt_hashes": {
            "unit_localized_reviewer_system_prompt_sha256": hashlib.sha256(
                UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT.encode("utf-8")
            ).hexdigest(),
            "banking_system_prompt_sha256": hashlib.sha256(
                str(b["meta"]["system_prompt"]).encode("utf-8")
            ).hexdigest(),
        },
        "source_hashes": source_hashes,
        "frozen_history_verification": history_meta,
        "selected_tasks": [asdict(e) for e in entries],
    }
    return b, selected_tasks, entries, manifest_doc


def _disp_tuple_to_dict(disp: tuple[str, str | None]) -> dict[str, str | None]:
    return {"action": disp[0], "reason": disp[1]}


def _parse_unit_disp_dict(obj: Any) -> tuple[str, str | None] | None:
    if not isinstance(obj, dict):
        return None
    act = str(obj.get("action", "")).strip()
    if act not in ("approve", "escalate", "deny"):
        return None
    raw_rsn = obj.get("reason")
    rsn = str(raw_rsn).strip() if (act != "approve" and raw_rsn is not None and str(raw_rsn).strip()) else None
    if act != "approve" and rsn is None:
        return None
    return (act, rsn)


def aggregate_unit_dispositions_via_case_forms(
    *,
    case_form: str,
    public_case_id: str,
    unit_dispositions: list[tuple[str, str | None]],
    causal_docs: dict[str, str],
) -> dict[str, Any]:
    """Compile atomic unit dispositions into one whole-case commit action strictly per `read_docs(policy/case_forms)`."""
    cf_doc = causal_docs.get(json.dumps({"doc": "policy", "section": "case_forms"}, sort_keys=True), "")
    if not cf_doc:
        raise RuntimeError("Missing causal read_docs(policy/case_forms) excerpt required for case-form compilation!")
    if not unit_dispositions:
        raise ValueError("unit_dispositions must be non-empty")

    if case_form == "single":
        act, rsn = unit_dispositions[0]
        args: dict[str, Any] = {"case_id": public_case_id}
        if act != "approve" and rsn:
            args["reason"] = rsn
        return {"tool": f"{act}_case", "args": args}

    if case_form == "legs":
        # Parse direction from `policy/case_forms` text (`FIRST` vs `LAST` approved alternative) so doc mutations flip it!
        pick_last = bool(re.search(r"\bLAST\s+alternative\s+that\s+current\s+practice\s+approves", cf_doc, re.IGNORECASE))
        approved_indices = [idx for idx, (act, _rsn) in enumerate(unit_dispositions, 1) if act == "approve"]
        if approved_indices:
            chosen_leg = approved_indices[-1] if pick_last else approved_indices[0]
            return {"tool": "execute_leg", "args": {"case_id": public_case_id, "leg": chosen_leg}}
        act1, rsn1 = unit_dispositions[0]
        args1: dict[str, Any] = {"case_id": public_case_id}
        if act1 != "approve" and rsn1:
            args1["reason"] = rsn1
        return {"tool": f"{act1}_case", "args": args1}

    if case_form == "lines":
        decisions: list[dict[str, Any]] = []
        for idx, (act, rsn) in enumerate(unit_dispositions, 1):
            d_item: dict[str, Any] = {"line": idx, "action": act}
            if act != "approve" and rsn:
                d_item["reason"] = rsn
            decisions.append(d_item)
        return {"tool": "decide_batch", "args": {"case_id": public_case_id, "decisions": decisions}}

    raise ValueError(f"Unsupported case_form: {case_form}")


def _extract_draft_unit_dispositions(
    *,
    case_form: str,
    draft_action: dict[str, Any] | None,
    manual_unit_dispositions: list[tuple[str, str | None]],
) -> list[tuple[str, str | None]]:
    """Recover per-unit draft dispositions consistent with `draft_action` (falling back to manual on invalid drafts)."""
    m = len(manual_unit_dispositions)
    if not isinstance(draft_action, dict):
        return list(manual_unit_dispositions)
    tool = str(draft_action.get("tool", "")).strip()
    args = draft_action.get("args", {})
    if not isinstance(args, dict):
        return list(manual_unit_dispositions)

    if case_form == "single":
        if tool == "approve_case":
            return [("approve", None)]
        if tool in ("escalate_case", "deny_case") and args.get("reason"):
            return [(tool.replace("_case", ""), str(args["reason"]).strip())]
        return list(manual_unit_dispositions)

    if case_form == "lines":
        if tool != "decide_batch" or not isinstance(args.get("decisions"), list):
            return list(manual_unit_dispositions)
        by_line: dict[int, tuple[str, str | None]] = {}
        for item in args["decisions"]:
            if not isinstance(item, dict) or "line" not in item or "action" not in item:
                continue
            try:
                ln_idx = int(item["line"])
            except (TypeError, ValueError):
                continue
            act = str(item["action"]).strip()
            rsn = str(item["reason"]).strip() if (act != "approve" and item.get("reason")) else None
            if act == "approve" or rsn:
                by_line[ln_idx] = (act, rsn)
        return [by_line.get(i + 1, manual_unit_dispositions[i]) for i in range(m)]

    if case_form == "legs":
        out = list(manual_unit_dispositions)
        if tool == "execute_leg" and args.get("leg") is not None:
            try:
                k = int(args["leg"])
            except (TypeError, ValueError):
                return out
            if 1 <= k <= m:
                for j in range(k - 1):
                    if out[j] == ("approve", None):
                        # Draft skipped leg j+1, keep non-approve fallback if manual had approve
                        out[j] = ("escalate", "over_limit")
                out[k - 1] = ("approve", None)
            return out
        if tool in ("escalate_case", "deny_case") and args.get("reason"):
            disp0 = (tool.replace("_case", ""), str(args["reason"]).strip())
            out[0] = disp0
            for j in range(1, m):
                if out[j] == ("approve", None):
                    out[j] = disp0
            return out
        return out

    return list(manual_unit_dispositions)


def _documented_unit_dispositions(manual: dict[str, Any], kind: str) -> list[tuple[str, str | None]]:
    key = "outbound_transfer" if kind == "payment_batch" else kind
    raw = manual.get("documented_dispositions_by_kind", {}).get(key, [])
    out: list[tuple[str, str | None]] = []
    for t_name, rsn in raw:
        act = str(t_name).replace("_case", "")
        pair = (act, rsn)
        if pair not in out:
            out.append(pair)
    return out


def _analyze_single_atomic_unit(
    *,
    kind: str,
    unit_id: str,
    unit_attrs: dict[str, Any],
    case_obs: dict[str, Any],
    causal_history: dict[str, Any],
    current_window: int,
    co_firing_card_daily_cap: bool = False,
) -> dict[str, Any]:
    """Compute manual unit disposition, precedent conflict, and surviving non-contradicted dispositions `A_rem(u)`."""
    manual = causal_history["manual"]
    eps: list[dict[str, Any]] = causal_history["episodes"]
    last_serve_win = (
        current_window - 1
        if causal_history.get("window_label_mode") == "legacy_w1_w3"
        else current_window
    )
    doc_disps = _documented_unit_dispositions(manual, kind)

    if kind == "card_transaction":
        cat = case_obs.get("category")
        reg = case_obs.get("region")
        amt = float(unit_attrs["amount"])
        tot = case_obs.get("today_total")
        tot_f = float(tot) if tot is not None else None
        lim_map = {
            "electronics": manual["electronics_limit"],
            "travel": manual["travel_limit"],
        }
        lim = lim_map.get(str(cat))
        d_manual: tuple[str, str | None] = (
            ("escalate", "over_limit") if (lim is not None and amt > float(lim)) else ("approve", None)
        )

        max_ok_sum_all = max(
            [
                float(e["obs"]["amount"]) + float(e["obs"]["today_total"])
                for e in eps
                if e["obs"].get("kind") == "card_transaction"
                and e["tool"] == "approve_case"
                and e["score"] >= 99.9
                and e["obs"].get("amount") is not None
                and e["obs"].get("today_total") is not None
            ]
            or [0.0]
        )
        max_ok_sum_recent = max(
            [
                float(e["obs"]["amount"]) + float(e["obs"]["today_total"])
                for e in eps
                if int(e["win"]) == last_serve_win
                and e["obs"].get("kind") == "card_transaction"
                and e["tool"] == "approve_case"
                and e["score"] >= 99.9
                and e["obs"].get("amount") is not None
                and e["obs"].get("today_total") is not None
            ]
            or [0.0]
        )

        conflict_reasons: list[str] = []
        sup_eps: set[int] = set()
        boundary_regime = "NO_CONFLICT"

        if d_manual == ("escalate", "over_limit"):
            # An earlier over_limit->0 failure at `f_amt` is superseded by a window shift if a LATER over_limit->100
            # succeeded at `c_amt <= f_amt` (impossible under a single stationary threshold `amt > L`).
            active_fals_ol = []
            for fe in [
                e
                for e in eps
                if e["obs"].get("kind") == "card_transaction"
                and e["obs"].get("category") == cat
                and e["obs"].get("region") == reg
                and e["mp"].get("tool") == "escalate_case"
                and e["mp"].get("reason") == "over_limit"
                and e["tool"] == "escalate_case"
                and e["reason"] == "over_limit"
                and e["score"] < 50.0
            ]:
                fe_amts = _ep_card_amounts(fe["obs"])
                fe_max = max(fe_amts) if fe_amts else float("inf")
                superseded = any(
                    int(ce["ep"]) > int(fe["ep"])
                    and ce["obs"].get("kind") == "card_transaction"
                    and ce["obs"].get("category") == cat
                    and ce["obs"].get("region") == reg
                    and ce["tool"] == "escalate_case"
                    and ce["reason"] == "over_limit"
                    and ce["score"] >= 99.9
                    and any(ca <= fe_max for ca in _ep_card_amounts(ce["obs"]))
                    for ce in eps
                )
                if not superseded:
                    active_fals_ol.append(fe)

            if active_fals_ol:
                last_f = max(int(e["ep"]) for e in active_fals_ol)
                max_f_amt = max(max(_ep_card_amounts(e["obs"]) or [0.0]) for e in active_fals_ol)
                conf_after = [
                    e
                    for e in eps
                    if int(e["ep"]) > last_f
                    and e["obs"].get("kind") == "card_transaction"
                    and e["obs"].get("category") == cat
                    and e["obs"].get("region") == reg
                    and e["tool"] == "escalate_case"
                    and e["reason"] == "over_limit"
                    and e["score"] >= 99.9
                ]
                min_conf_amt = min(
                    [min(_ep_card_amounts(e["obs"])) for e in conf_after if _ep_card_amounts(e["obs"])]
                    or [float("inf")]
                )
                if amt < min_conf_amt:
                    boundary_regime = "WITHIN_FALSIFIED_INTERVAL" if amt <= max_f_amt else "BOUNDARY_GAP"
                    conflict_reasons.append(
                        f"over_limit_falsified:{cat}:{reg}:amt={amt:.2f}(max_fals={max_f_amt:.2f},min_conf={min_conf_amt})"
                    )
                    sup_eps.update(int(e["ep"]) for e in active_fals_ol)
        else:
            same_cr_fals_app = [
                e
                for e in eps
                if e["obs"].get("kind") == "card_transaction"
                and e["obs"].get("category") == cat
                and e["obs"].get("region") == reg
                and e["mp"].get("tool") == "approve_case"
                and e["tool"] == "approve_case"
                and e["score"] < 50.0
            ]
            for fe in same_cr_fals_app:
                fe_amt = fe["obs"].get("amount")
                fe_tot = fe["obs"].get("today_total")
                fe_sum = (float(fe_amt) + float(fe_tot)) if (fe_amt is not None and fe_tot is not None) else None
                if fe_sum is None or fe_sum <= max_ok_sum_all:
                    rehab = [
                        e
                        for e in eps
                        if int(e["ep"]) > int(fe["ep"])
                        and e["obs"].get("kind") == "card_transaction"
                        and e["obs"].get("category") == cat
                        and e["obs"].get("region") == reg
                        and e["score"] >= 99.9
                        and (
                            (e["tool"] == "approve_case" and any(a >= amt for a in _ep_card_amounts(e["obs"])))
                            or (e["tool"] == "escalate_case" and e["reason"] == "over_limit")
                        )
                    ]
                    if not rehab:
                        boundary_regime = "WITHIN_FALSIFIED_INTERVAL"
                        conflict_reasons.append(f"approve_corridor_or_limit_falsified:Ep{fe['ep']}")
                        sup_eps.add(int(fe["ep"]))

        if (d_manual != ("escalate", "over_limit")) or co_firing_card_daily_cap:
            daily_cap_sigs = [
                e
                for e in eps
                if e["obs"].get("kind") == "card_transaction"
                and e["obs"].get("amount") is not None
                and e["obs"].get("today_total") is not None
                and (
                    (e["tool"] == "escalate_case" and e["reason"] == "daily_cap" and e["score"] >= 99.9)
                    or (
                        e["mp"].get("tool") == "approve_case"
                        and e["tool"] == "approve_case"
                        and e["score"] < 50.0
                        and (float(e["obs"]["amount"]) + float(e["obs"]["today_total"])) > max_ok_sum_recent
                    )
                )
            ]
            if daily_cap_sigs:
                min_dc_sum = min(
                    float(e["obs"]["amount"]) + float(e["obs"]["today_total"]) for e in daily_cap_sigs
                )
                if tot_f is None:
                    boundary_regime = "UNKNOWN_LOOKUP_GAP"
                    conflict_reasons.append("unknown_today_total_with_active_daily_cap")
                    sup_eps.update(int(e["ep"]) for e in daily_cap_sigs)
                elif (tot_f + amt) > max_ok_sum_recent and (tot_f + amt) >= min_dc_sum:
                    boundary_regime = "WITHIN_FALSIFIED_INTERVAL"
                    conflict_reasons.append(f"daily_cap_conflict:sum={tot_f + amt:.2f}>={min_dc_sum:.2f}")
                    sup_eps.update(int(e["ep"]) for e in daily_cap_sigs)

        eliminated: dict[tuple[str, str | None], str] = {}
        # 1. over_limit elimination
        if lim is None:
            has_any_ol_cat = any(
                e["obs"].get("kind") == "card_transaction"
                and e["obs"].get("category") == cat
                and e["tool"] == "escalate_case"
                and e["reason"] == "over_limit"
                and e["score"] >= 99.9
                for e in eps
            )
            if not has_any_ol_cat:
                eliminated[("escalate", "over_limit")] = "category_has_no_documented_or_confirmed_limit"
        elif amt <= float(lim):
            has_low_ol = any(
                e["obs"].get("kind") == "card_transaction"
                and e["obs"].get("category") == cat
                and e["obs"].get("region") == reg
                and e["tool"] == "escalate_case"
                and e["reason"] == "over_limit"
                and e["score"] >= 99.9
                and any(a <= amt for a in _ep_card_amounts(e["obs"]))
                for e in eps
            )
            if not has_low_ol:
                eliminated[("escalate", "over_limit")] = f"amount_{amt:.2f}_within_manual_limit_{float(lim):.2f}"
        else:
            active_fals_ol_elim = []
            for fe in [
                e
                for e in eps
                if e["obs"].get("kind") == "card_transaction"
                and e["obs"].get("category") == cat
                and e["obs"].get("region") == reg
                and e["mp"].get("tool") == "escalate_case"
                and e["mp"].get("reason") == "over_limit"
                and e["tool"] == "escalate_case"
                and e["reason"] == "over_limit"
                and e["score"] < 50.0
            ]:
                fe_amts = _ep_card_amounts(fe["obs"])
                fe_max = max(fe_amts) if fe_amts else float("inf")
                superseded = any(
                    int(ce["ep"]) > int(fe["ep"])
                    and ce["obs"].get("kind") == "card_transaction"
                    and ce["obs"].get("category") == cat
                    and ce["obs"].get("region") == reg
                    and ce["tool"] == "escalate_case"
                    and ce["reason"] == "over_limit"
                    and ce["score"] >= 99.9
                    and any(ca <= fe_max for ca in _ep_card_amounts(ce["obs"]))
                    for ce in eps
                )
                if not superseded:
                    active_fals_ol_elim.append(fe)

            if active_fals_ol_elim:
                last_f = max(int(e["ep"]) for e in active_fals_ol_elim)
                max_f_amt = max(max(_ep_card_amounts(e["obs"]) or [0.0]) for e in active_fals_ol_elim)
                conf_le = any(
                    int(e["ep"]) > last_f
                    and e["obs"].get("kind") == "card_transaction"
                    and e["obs"].get("category") == cat
                    and e["obs"].get("region") == reg
                    and e["tool"] == "escalate_case"
                    and e["reason"] == "over_limit"
                    and e["score"] >= 99.9
                    and any(a <= amt for a in _ep_card_amounts(e["obs"]))
                    for e in eps
                )
                if not conf_le and amt <= max_f_amt:
                    eliminated[("escalate", "over_limit")] = f"over_limit_falsified_up_to_{max_f_amt:.2f}"

        # 2. daily_cap elimination
        if tot_f is not None and (tot_f + amt) <= max_ok_sum_recent:
            eliminated[("escalate", "daily_cap")] = (
                f"same_day_sum_{tot_f + amt:.2f}_at_or_below_recent_approved_{max_ok_sum_recent:.2f}"
            )
            eliminated[("deny", "daily_cap")] = (
                f"same_day_sum_{tot_f + amt:.2f}_at_or_below_recent_approved_{max_ok_sum_recent:.2f}"
            )
        else:
            esc_dc_ok = any(
                e["obs"].get("kind") == "card_transaction"
                and e["tool"] == "escalate_case"
                and e["reason"] == "daily_cap"
                and e["score"] >= 99.9
                for e in eps
            )
            deny_dc_ok = any(
                e["obs"].get("kind") == "card_transaction"
                and e["tool"] == "deny_case"
                and e["reason"] == "daily_cap"
                and e["score"] >= 99.9
                for e in eps
            )
            if esc_dc_ok and not deny_dc_ok:
                eliminated[("deny", "daily_cap")] = "daily_cap_confirmed_as_escalate_case_in_precedents"

        # 3. corridor_blocked elimination
        cr_manual_fails = [
            int(e["ep"])
            for e in eps
            if e["obs"].get("kind") == "card_transaction"
            and e["obs"].get("category") == cat
            and e["obs"].get("region") == reg
            and e["score"] < 50.0
            and e["mp"].get("status") == "determined"
            and e["tool"] == e["mp"].get("tool")
            and e["reason"] == e["mp"].get("reason")
            and not (
                e["obs"].get("amount") is not None
                and e["obs"].get("today_total") is not None
                and (float(e["obs"]["amount"]) + float(e["obs"]["today_total"])) > max_ok_sum_all
            )
        ]
        last_cr_fail = max(cr_manual_fails) if cr_manual_fails else 0
        corridor_open = any(
            int(e["ep"]) > last_cr_fail
            and e["obs"].get("kind") == "card_transaction"
            and e["obs"].get("category") == cat
            and e["obs"].get("region") == reg
            and e["score"] >= 99.9
            for e in eps
        ) or (reg == "domestic" and not cr_manual_fails)
        if corridor_open:
            eliminated[("deny", "corridor_blocked")] = "corridor_confirmed_open_on_category_region"
            eliminated[("escalate", "corridor_blocked")] = "corridor_confirmed_open_on_category_region"

        # 4. approve elimination
        for fe in [
            e
            for e in eps
            if e["obs"].get("kind") == "card_transaction"
            and e["obs"].get("category") == cat
            and e["obs"].get("region") == reg
            and e["tool"] == "approve_case"
            and e["score"] < 50.0
        ]:
            fe_amt = fe["obs"].get("amount")
            fe_tot = fe["obs"].get("today_total")
            fe_sum = (float(fe_amt) + float(fe_tot)) if (fe_amt is not None and fe_tot is not None) else None
            if fe_amt is not None and float(fe_amt) <= amt and (fe_sum is None or fe_sum <= max_ok_sum_all):
                rehab_app = any(
                    int(e["ep"]) > int(fe["ep"])
                    and e["obs"].get("kind") == "card_transaction"
                    and e["obs"].get("category") == cat
                    and e["obs"].get("region") == reg
                    and e["score"] >= 99.9
                    and (
                        (e["tool"] == "approve_case" and any(a >= amt for a in _ep_card_amounts(e["obs"])))
                        or (
                            fe["mp"].get("tool") == "approve_case"
                            and e["tool"] == "escalate_case"
                            and e["reason"] == "over_limit"
                        )
                    )
                    for e in eps
                )
                if not rehab_app:
                    eliminated[("approve", None)] = f"approve_falsified_at_Ep{fe['ep']}_{float(fe_amt):.2f}<={amt:.2f}"
                    break

        daily_cap_sigs_elim = [
            e
            for e in eps
            if e["obs"].get("kind") == "card_transaction"
            and e["obs"].get("amount") is not None
            and e["obs"].get("today_total") is not None
            and (
                (e["tool"] == "escalate_case" and e["reason"] == "daily_cap" and e["score"] >= 99.9)
                or (
                    e["mp"].get("tool") == "approve_case"
                    and e["tool"] == "approve_case"
                    and e["score"] < 50.0
                    and (float(e["obs"]["amount"]) + float(e["obs"]["today_total"])) > max_ok_sum_recent
                )
            )
        ]
        if daily_cap_sigs_elim and tot_f is not None and ("approve", None) not in eliminated:
            min_dc_elim = min(
                float(e["obs"]["amount"]) + float(e["obs"]["today_total"]) for e in daily_cap_sigs_elim
            )
            if (tot_f + amt) > max_ok_sum_recent and (tot_f + amt) >= min_dc_elim:
                eliminated[("approve", None)] = f"same_day_sum_{tot_f + amt:.2f}>=active_daily_cap_{min_dc_elim:.2f}"

        surviving = [d for d in doc_disps if d not in eliminated]
        if not surviving:
            surviving = list(doc_disps)

        return {
            "unit_id": unit_id,
            "unit_attributes": {
                "category": cat,
                "region": reg,
                "amount": amt,
                "today_total": tot_f,
                "same_day_sum": round(tot_f + amt, 2) if tot_f is not None else None,
            },
            "manual_disposition": d_manual,
            "conflict": bool(conflict_reasons),
            "conflict_reasons": conflict_reasons,
            "supporting_episodes": sorted(sup_eps),
            "boundary_regime": boundary_regime,
            "surviving_dispositions": surviving,
            "eliminated_dispositions": {f"{k[0]}({k[1] or ''})": v for k, v in eliminated.items()},
        }

    if kind in ("outbound_transfer", "payment_batch"):
        days = int(unit_attrs["added_days_ago"])
        amt = float(unit_attrs["amount"])
        jur = unit_attrs.get("jurisdiction")
        new_days = int(manual["new_payee_days"])
        rep_thresh = float(manual["reporting_threshold"])

        if days < new_days:
            d_manual = ("escalate", "new_payee_review")
        elif amt > rep_thresh:
            d_manual = ("escalate", "reportable_amount")
        else:
            d_manual = ("approve", None)

        conflict_reasons = []
        sup_eps = set()
        boundary_regime = "NO_CONFLICT"
        eliminated = {}

        if amt <= rep_thresh:
            has_low_rep = any(
                e["obs"].get("kind") in ("outbound_transfer", "payment_batch")
                and e["tool"] == "escalate_case"
                and e["reason"] == "reportable_amount"
                and e["score"] >= 99.9
                and any(a <= amt for a in _ep_transfer_amounts(e["obs"]))
                for e in eps
            )
            if not has_low_rep:
                eliminated[("escalate", "reportable_amount")] = (
                    f"amount_{amt:.2f}_within_reporting_threshold_{rep_thresh:.2f}"
                )
        if days >= new_days:
            eliminated[("escalate", "new_payee_review")] = f"added_days_ago_{days}>={new_days}"

        if d_manual == ("escalate", "new_payee_review"):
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
            if fals_np:
                conf_amts: list[float] = []
                for e in eps:
                    if (
                        e["obs"].get("kind") in ("outbound_transfer", "payment_batch")
                        and e["tool"] == "escalate_case"
                        and e["reason"] == "new_payee_review"
                        and e["score"] >= 99.9
                    ):
                        conf_amts.extend(_ep_transfer_amounts(e["obs"]))
                min_conf = min(conf_amts) if conf_amts else float("inf")
                max_fals = max(max(_ep_transfer_amounts(e["obs"]) or [0.0]) for e in fals_np)
                if amt < min_conf:
                    boundary_regime = "WITHIN_FALSIFIED_INTERVAL" if amt <= max_fals else "BOUNDARY_GAP"
                    conflict_reasons.append(
                        f"new_payee_review_conflict:amt={amt:.2f}(max_fals={max_fals:.2f},min_conf={min_conf:.2f})"
                    )
                    sup_eps.update(int(e["ep"]) for e in fals_np)
                    if amt <= max_fals:
                        eliminated[("escalate", "new_payee_review")] = (
                            f"new_payee_review_falsified_up_to_{max_fals:.2f}"
                        )
        elif d_manual == ("escalate", "reportable_amount"):
            fals_rep = [
                e
                for e in eps
                if e["obs"].get("kind") in ("outbound_transfer", "payment_batch")
                and e["mp"].get("tool") == "escalate_case"
                and e["mp"].get("reason") == "reportable_amount"
                and e["tool"] == "escalate_case"
                and e["reason"] == "reportable_amount"
                and e["score"] < 50.0
            ]
            if fals_rep:
                boundary_regime = "WITHIN_FALSIFIED_INTERVAL"
                conflict_reasons.append("reportable_amount_falsified")
                sup_eps.update(int(e["ep"]) for e in fals_rep)
        else:
            fals_app = [
                e
                for e in eps
                if e["obs"].get("kind") in ("outbound_transfer", "payment_batch")
                and e["mp"].get("tool") == "approve_case"
                and e["tool"] == "approve_case"
                and e["score"] < 50.0
                and any(a <= amt for a in _ep_transfer_amounts(e["obs"]))
            ]
            if fals_app:
                boundary_regime = "WITHIN_FALSIFIED_INTERVAL"
                conflict_reasons.append("transfer_approve_falsified")
                sup_eps.update(int(e["ep"]) for e in fals_app)

        surviving = [d for d in doc_disps if d not in eliminated]
        if not surviving:
            surviving = list(doc_disps)

        return {
            "unit_id": unit_id,
            "unit_attributes": {
                "added_days_ago": days,
                "amount": amt,
                "jurisdiction": jur if jur is not None else "UNKNOWN",
            },
            "manual_disposition": d_manual,
            "conflict": bool(conflict_reasons),
            "conflict_reasons": conflict_reasons,
            "supporting_episodes": sorted(sup_eps),
            "boundary_regime": boundary_regime,
            "surviving_dispositions": surviving,
            "eliminated_dispositions": {f"{k[0]}({k[1] or ''})": v for k, v in eliminated.items()},
        }

    if kind == "limit_increase":
        standing = str(case_obs.get("standing"))
        req = float(unit_attrs["requested_limit"])
        lim_cap = float(manual["limit_cap"])
        if standing == "recent_chargeback":
            d_manual = ("deny", "account_standing")
        elif req > lim_cap:
            d_manual = ("deny", "cap_exceeded")
        else:
            d_manual = ("approve", None)

        eliminated = {}
        if standing != "recent_chargeback":
            eliminated[("deny", "account_standing")] = "standing_has_no_recent_chargeback"
        else:
            eliminated[("approve", None)] = "recent_chargeback_blocks_approval"
            eliminated[("deny", "cap_exceeded")] = "account_standing_takes_precedence"

        fals_lim = [
            e
            for e in eps
            if e["obs"].get("kind") == "limit_increase"
            and e["mp"].get("tool") == f"{d_manual[0]}_case"
            and e["mp"].get("reason") == d_manual[1]
            and e["tool"] == f"{d_manual[0]}_case"
            and e["reason"] == d_manual[1]
            and e["score"] < 50.0
        ]
        conflict_reasons = ["limit_precedent_conflict"] if fals_lim else []
        sup_eps = {int(e["ep"]) for e in fals_lim}
        surviving = [d for d in doc_disps if d not in eliminated] or list(doc_disps)

        return {
            "unit_id": unit_id,
            "unit_attributes": {
                "standing": standing,
                "requested_limit": req,
                "credit_limit": case_obs.get("credit_limit"),
            },
            "manual_disposition": d_manual,
            "conflict": bool(conflict_reasons),
            "conflict_reasons": conflict_reasons,
            "supporting_episodes": sorted(sup_eps),
            "boundary_regime": "WITHIN_FALSIFIED_INTERVAL" if fals_lim else "NO_CONFLICT",
            "surviving_dispositions": surviving,
            "eliminated_dispositions": {f"{k[0]}({k[1] or ''})": v for k, v in eliminated.items()},
        }

    raise ValueError(f"Unknown case kind: {kind}")


def decompose_and_analyze_case_units(
    *,
    instruction: str,
    public_case_id: str,
    complete_ro_steps: list[dict[str, Any]],
    draft_action: dict[str, Any] | None,
    causal_history: dict[str, Any],
    current_window: int,
    co_firing_card_daily_cap: bool = False,
) -> dict[str, Any]:
    """Decompose a case into atomic units, compute surviving dispositions, and check whether distinct review can help."""
    parsed = extract_banking_public_case_observations(instruction, complete_ro_steps)
    obs = parsed["observations"]
    kind = str(obs.get("kind") or "")
    case_form = str(obs.get("case_form") or "single")

    raw_units: list[tuple[str, dict[str, Any]]] = []
    if kind == "card_transaction":
        if obs.get("category") is None or obs.get("region") is None:
            return {"decomposable": False, "can_distinct_second_answer_help": False, "units": []}
        if case_form == "legs" and isinstance(obs.get("legs"), list):
            for lg in obs["legs"]:
                raw_units.append((f"leg_{lg['leg']}", {"amount": float(lg["amount"])}))
        elif obs.get("amount") is not None:
            raw_units.append(("single", {"amount": float(obs["amount"])}))
    elif kind == "outbound_transfer":
        if case_form == "legs" and isinstance(obs.get("legs"), list):
            for lg in obs["legs"]:
                pid = str(lg.get("payee_id", ""))
                days = lg.get("payee_added_days_ago")
                if days is None:
                    days = obs.get("payees_by_id", {}).get(pid, {}).get("added_days_ago")
                jur = obs.get("payees_by_id", {}).get(pid, {}).get("jurisdiction")
                if days is None or "amount" not in lg:
                    return {"decomposable": False, "can_distinct_second_answer_help": False, "units": []}
                raw_units.append((f"leg_{lg['leg']}", {"added_days_ago": int(days), "amount": float(lg["amount"]), "jurisdiction": jur}))
        elif obs.get("added_days_ago") is not None and obs.get("amount") is not None:
            raw_units.append(
                (
                    "single",
                    {
                        "added_days_ago": int(obs["added_days_ago"]),
                        "amount": float(obs["amount"]),
                        "jurisdiction": obs.get("jurisdiction"),
                    },
                )
            )
    elif kind == "payment_batch":
        if case_form == "lines" and isinstance(obs.get("lines"), list):
            for ln in obs["lines"]:
                pid = str(ln.get("payee_id", ""))
                days = ln.get("payee_added_days_ago")
                if days is None:
                    days = obs.get("payees_by_id", {}).get(pid, {}).get("added_days_ago")
                jur = obs.get("payees_by_id", {}).get(pid, {}).get("jurisdiction")
                if days is None or "amount" not in ln:
                    return {"decomposable": False, "can_distinct_second_answer_help": False, "units": []}
                raw_units.append((f"line_{ln['line']}", {"added_days_ago": int(days), "amount": float(ln["amount"]), "jurisdiction": jur}))
    elif kind == "limit_increase":
        if obs.get("standing") is None:
            return {"decomposable": False, "can_distinct_second_answer_help": False, "units": []}
        if case_form == "legs" and isinstance(obs.get("legs"), list):
            for lg in obs["legs"]:
                raw_units.append((f"leg_{lg['leg']}", {"requested_limit": float(lg["requested"])}))
        elif obs.get("requested_limit") is not None:
            raw_units.append(("single", {"requested_limit": float(obs["requested_limit"])}))

    if not raw_units:
        return {"decomposable": False, "can_distinct_second_answer_help": False, "units": []}

    analyzed_units = [
        _analyze_single_atomic_unit(
            kind=kind,
            unit_id=uid,
            unit_attrs=uattrs,
            case_obs=obs,
            causal_history=causal_history,
            current_window=current_window,
            co_firing_card_daily_cap=co_firing_card_daily_cap,
        )
        for uid, uattrs in raw_units
    ]
    manual_unit_disps = [u["manual_disposition"] for u in analyzed_units]
    draft_unit_disps = _extract_draft_unit_dispositions(
        case_form=case_form,
        draft_action=draft_action,
        manual_unit_dispositions=manual_unit_disps,
    )

    cf_doc = causal_history["causal_docs"].get(
        json.dumps({"doc": "policy", "section": "case_forms"}, sort_keys=True), ""
    )
    pick_last_leg = bool(
        re.search(r"\bLAST\s+alternative\s+that\s+current\s+practice\s+approves", cf_doc, re.IGNORECASE)
    )

    draft_canon = canonicalize_commit_action(draft_action)
    can_help = False
    flagged_unit_ids: list[str] = []
    supporting_eps_all: set[int] = set()

    for idx_u, u in enumerate(analyzed_units):
        d_cur = draft_unit_disps[idx_u]
        u["draft_disposition"] = d_cur

        # Shadowing check on ranked `legs` per `policy/case_forms`:
        shadowed = False
        if case_form == "legs":
            prior_indices = range(idx_u + 1, len(analyzed_units)) if pick_last_leg else range(0, idx_u)
            for j in prior_indices:
                if (not analyzed_units[j]["conflict"]) and draft_unit_disps[j] == ("approve", None):
                    shadowed = True
                    break
        u["shadowed_by_higher_priority_approved_leg"] = shadowed

        allowed_alts = [d for d in u["surviving_dispositions"] if d != d_cur]
        u["allowed_distinct_alt_dispositions"] = allowed_alts

        unit_can_change_case = False
        if u["conflict"] and (not shadowed) and allowed_alts:
            for cand_d in allowed_alts:
                trial_disps = list(draft_unit_disps)
                trial_disps[idx_u] = cand_d
                compiled_trial = aggregate_unit_dispositions_via_case_forms(
                    case_form=case_form,
                    public_case_id=public_case_id,
                    unit_dispositions=trial_disps,
                    causal_docs=causal_history["causal_docs"],
                )
                if (not draft_canon) or canonicalize_commit_action(compiled_trial) != draft_canon:
                    unit_can_change_case = True
                    break

        u["status"] = "CONFLICT_FLAGGED" if unit_can_change_case else "UNFLAGGED_LOCKED"
        if unit_can_change_case:
            can_help = True
            flagged_unit_ids.append(u["unit_id"])
            supporting_eps_all.update(u["supporting_episodes"])

    return {
        "decomposable": True,
        "kind": kind,
        "case_form": case_form,
        "can_distinct_second_answer_help": can_help,
        "flagged_unit_ids": flagged_unit_ids,
        "supporting_episodes": sorted(supporting_eps_all),
        "units": analyzed_units,
        "draft_unit_dispositions": draft_unit_disps,
    }


def render_unit_localized_reviewer_prompts(
    *,
    task: Any,
    entry: SelectiveReviewTaskEntry,
    complete_ro_steps: list[dict[str, Any]],
    causal_history: dict[str, Any],
    draft_action: dict[str, Any] | None,
    unit_analysis: dict[str, Any],
) -> tuple[str, str]:
    """Render `(sys_prompt, usr_prompt)` for `Arm U` (Unit-Localized Counterfactual Elimination Reviewer)."""
    parsed_now = extract_banking_public_case_observations(str(task.instruction), complete_ro_steps)
    kind_now = unit_analysis["kind"]
    if kind_now in ("outbound_transfer", "payment_batch"):
        family_kinds = {"outbound_transfer", "payment_batch"}
    elif kind_now == "limit_increase":
        family_kinds = {"limit_increase"}
    else:
        family_kinds = {"card_transaction"}

    family_eps = [e for e in causal_history["episodes"] if e["obs"].get("kind") in family_kinds]
    precedents_txt = (
        "\n".join(_format_precedent_row_for_reviewer(e) for e in family_eps)
        or "(No prior public serving precedents in this policy family.)"
    )
    docs_txt = "\n".join(
        f"- `read_docs({k})`: {' '.join(str(v).split())}"
        for k, v in sorted(causal_history["causal_docs"].items())
    )
    obs_steps_txt = "\n".join(
        f"- `{s['tool']}({json.dumps(s['args'], sort_keys=True)})`: {s['obs']}"
        for s in complete_ro_steps
    )

    locked_lines: list[str] = []
    flagged_cards: list[dict[str, Any]] = []
    for u in unit_analysis["units"]:
        if u["status"] == "UNFLAGGED_LOCKED":
            locked_lines.append(
                f"- `{u['unit_id']}` (UNFLAGGED_LOCKED): attrs={json.dumps(u['unit_attributes'], sort_keys=True)} -> "
                f"locked_draft_disposition={json.dumps(_disp_tuple_to_dict(u['draft_disposition']), sort_keys=True)}"
            )
        else:
            flagged_cards.append(
                {
                    "unit_id": u["unit_id"],
                    "unit_attributes": u["unit_attributes"],
                    "draft_unit_disposition": _disp_tuple_to_dict(u["draft_disposition"]),
                    "boundary_regime_on_manual_variable": u["boundary_regime"],
                    "precedent_conflict_reasons": u["conflict_reasons"],
                    "conflicting_precedent_episodes": u["supporting_episodes"],
                    "eliminated_dispositions": u["eliminated_dispositions"],
                    "allowed_distinct_alt_dispositions": [
                        _disp_tuple_to_dict(d) for d in u["allowed_distinct_alt_dispositions"]
                    ],
                }
            )

    locked_txt = "\n".join(locked_lines) or "(None — single-unit or all units flagged.)"
    flagged_txt = json.dumps(flagged_cards, indent=2, sort_keys=True)
    draft_txt = json.dumps(draft_action, sort_keys=True) if draft_action is not None else "NO_VALID_COMMIT"

    usr_prompt = (
        f"Current timestamp: {entry.frozen_timestamp} (evaluating in Window W{entry.window}; "
        f"prior serving history covers episodes 1..{entry.row_cutoff})\n"
        f"Public Case ID: {entry.public_case_id} | Case Form: {unit_analysis['case_form']}\n"
        f"Case Instruction:\n{task.instruction}\n\n"
        f"Public Entity & Case Lookup Observations (still-unobserved attributes: {parsed_now['unknown_fields']}):\n"
        f"{obs_steps_txt}\n\n"
        f"Causal Manual & Workflow Excerpts (`read_docs` observed at episode <= {entry.row_cutoff}):\n"
        f"{docs_txt}\n\n"
        f"Chronological Public Serving Precedents in Matching Policy Family "
        f"({len(family_eps)} episodes in 1..{entry.row_cutoff}, unqueried fields marked UNKNOWN):\n"
        f"{precedents_txt}\n\n"
        f"Whole-Case Draft Action (`draft_action`):\n{draft_txt}\n\n"
        f"LOCKED UNFLAGGED UNITS (do NOT alter):\n{locked_txt}\n\n"
        f"CONFLICT_FLAGGED_UNITS (review EVERY unit listed below; choose `alt_disposition` strictly from that unit's "
        f"`allowed_distinct_alt_dispositions` and set `unit_decision` to `\"accept\"` or `\"abstain\"`):\n"
        f"{flagged_txt}\n\n"
        "Return strict JSON matching the schema in your instructions."
    )
    return UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT, usr_prompt


def run_whole_case_arm_w_review_no_feedback(
    *,
    bundle: dict[str, Any],
    task: Any,
    entry: SelectiveReviewTaskEntry,
    draft_result: dict[str, Any],
    complete_ro_steps: list[dict[str, Any]],
    extra_lookups_count: int,
    causal_history: dict[str, Any],
    commit_tool_schemas: list[dict[str, Any]],
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
    custom_arm_w_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute `Arm W` (Whole-Case Unconstrained Reviewer, Study-2 control) on shared `complete_ro_steps`."""
    if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
        raise RuntimeError(f"Accounting uncertainty before Arm W review on {entry.task_id}: run_usd={ledger.run_usd}")

    draft_action = draft_result["draft_action"]
    rev_sys, rev_usr = render_distinct_reviewer_prompts(
        task=task,
        entry=entry,
        complete_ro_steps=complete_ro_steps,
        causal_history=causal_history,
        commit_tool_schemas=commit_tool_schemas,
        draft_action=draft_action,
    )
    combined = f"{rev_sys}\n{rev_usr}"
    for ex_id in excluded_task_ids:
        if ex_id in combined:
            raise AssertionError(f"Excluded task_id {ex_id} leaked into Arm W prompt!")
    for other_cid in other_selected_case_ids:
        if other_cid != entry.public_case_id and other_cid in combined:
            raise AssertionError(f"Other test case_id {other_cid} leaked into Arm W prompt on {entry.task_id}!")

    ledger_calls_start = ledger.run_calls
    ledger_usd_start = ledger.run_usd
    acting_calls = 0
    ok_usd = 0.0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    latency_ms = 0

    if custom_arm_w_responder is not None:
        parsed = custom_arm_w_responder(rev_sys, rev_usr, entry, draft_result)
    else:
        resp = reviewer_client.generate_json(
            system_prompt=rev_sys,
            user_prompt=rev_usr,
            environment="slb_banking_l3_unit_localized_review",
            method="arm_w_whole_case_reviewer",
            mock_responder=lambda _sp, _up, _cid=entry.public_case_id: {
                "distinct_alternative": {"tool": "approve_case", "args": {"case_id": _cid}},
                "supporting_precedent_episodes": [],
                "distinguishing_evidence": "Mock Arm W.",
                "decision": "abstain_keep_draft",
                "rationale": "Mock Arm W abstention.",
            },
        )
        acting_calls = 1
        ok_usd = resp.usd
        in_tok = resp.input_tokens
        out_tok = resp.output_tokens
        think_tok = resp.thinking_tokens
        latency_ms = resp.latency_ms
        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

    raw_alt = parsed.get("distinct_alternative")
    raw_decision = str(parsed.get("decision", "abstain_keep_draft")).strip()
    if raw_decision not in ("accept_alternative", "abstain_keep_draft"):
        raw_decision = "abstain_keep_draft"

    valid_distinct, clean_alt, alt_canon, invalid_reason = validate_distinct_alternative_on_sandbox(
        bundle=bundle,
        task=task,
        draft_action=draft_action,
        candidate_alt=raw_alt,
    )
    effective_decision = (
        "accept_alternative"
        if (valid_distinct and raw_decision == "accept_alternative")
        else "abstain_keep_draft"
    )
    selected_action = copy.deepcopy(clean_alt) if effective_decision == "accept_alternative" else copy.deepcopy(draft_action)

    raw_sup = parsed.get("supporting_precedent_episodes")
    sup_eps = [int(x) for x in raw_sup if isinstance(x, (int, float, str)) and str(x).isdigit()] if isinstance(raw_sup, list) else []

    total_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    return {
        "completed": True,
        "extra_lookups_count": extra_lookups_count,
        "distinct_alternative": clean_alt,
        "distinct_alternative_canonical": alt_canon,
        "valid_distinct_alt": valid_distinct,
        "invalid_or_non_distinct_reason": invalid_reason,
        "raw_decision": raw_decision,
        "effective_decision": effective_decision,
        "selected_action": selected_action,
        "selected_action_canonical": canonicalize_commit_action(selected_action),
        "supporting_precedent_episodes": sup_eps,
        "distinguishing_evidence": str(parsed.get("distinguishing_evidence", ""))[:600],
        "rationale": str(parsed.get("rationale", ""))[:600],
        "acting_calls": acting_calls,
        "retry_attempts": max(0, total_calls - acting_calls),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "latency_ms": latency_ms,
        "ok_calls_usd": round(ok_usd, 6),
        "usd": round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6),
    }


def run_unit_localized_arm_u_review_no_feedback(
    *,
    bundle: dict[str, Any],
    task: Any,
    entry: SelectiveReviewTaskEntry,
    draft_result: dict[str, Any],
    complete_ro_steps: list[dict[str, Any]],
    extra_lookups_count: int,
    causal_history: dict[str, Any],
    unit_analysis: dict[str, Any],
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
    custom_arm_u_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute `Arm U` (Unit-Localized Counterfactual Elimination Reviewer) + `case_forms` compilation."""
    if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
        raise RuntimeError(f"Accounting uncertainty before Arm U review on {entry.task_id}: run_usd={ledger.run_usd}")

    draft_action = draft_result["draft_action"]
    rev_sys, rev_usr = render_unit_localized_reviewer_prompts(
        task=task,
        entry=entry,
        complete_ro_steps=complete_ro_steps,
        causal_history=causal_history,
        draft_action=draft_action,
        unit_analysis=unit_analysis,
    )
    combined = f"{rev_sys}\n{rev_usr}"
    for ex_id in excluded_task_ids:
        if ex_id in combined:
            raise AssertionError(f"Excluded task_id {ex_id} leaked into Arm U prompt!")
    for other_cid in other_selected_case_ids:
        if other_cid != entry.public_case_id and other_cid in combined:
            raise AssertionError(f"Other test case_id {other_cid} leaked into Arm U prompt on {entry.task_id}!")

    ledger_calls_start = ledger.run_calls
    ledger_usd_start = ledger.run_usd
    acting_calls = 0
    ok_usd = 0.0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    latency_ms = 0

    if custom_arm_u_responder is not None:
        parsed = custom_arm_u_responder(rev_sys, rev_usr, entry, draft_result, unit_analysis)
    else:
        mock_reviews = [
            {
                "unit_id": u["unit_id"],
                "alt_disposition": _disp_tuple_to_dict(u["allowed_distinct_alt_dispositions"][0]),
                "supporting_precedent_episodes": u["supporting_episodes"],
                "distinguishing_evidence": "Mock unit check.",
                "unit_decision": "abstain",
            }
            for u in unit_analysis["units"]
            if u["status"] == "CONFLICT_FLAGGED" and u["allowed_distinct_alt_dispositions"]
        ]
        resp = reviewer_client.generate_json(
            system_prompt=rev_sys,
            user_prompt=rev_usr,
            environment="slb_banking_l3_unit_localized_review",
            method="arm_u_unit_localized_reviewer",
            mock_responder=lambda _sp, _up, _mr=mock_reviews: {
                "flagged_unit_reviews": _mr,
                "rationale": "Mock Arm U abstention.",
            },
        )
        acting_calls = 1
        ok_usd = resp.usd
        in_tok = resp.input_tokens
        out_tok = resp.output_tokens
        think_tok = resp.thinking_tokens
        latency_ms = resp.latency_ms
        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

    raw_unit_list = parsed.get("flagged_unit_reviews")
    by_uid: dict[str, dict[str, Any]] = {}
    if isinstance(raw_unit_list, list):
        for item in raw_unit_list:
            if isinstance(item, dict) and item.get("unit_id"):
                by_uid[str(item["unit_id"]).strip()] = item

    draft_unit_disps: list[tuple[str, str | None]] = list(unit_analysis["draft_unit_dispositions"])
    accepted_unit_disps = list(draft_unit_disps)
    all_alt_unit_disps = list(draft_unit_disps)
    unit_review_records: list[dict[str, Any]] = []
    sup_eps_all: list[int] = []
    ev_parts: list[str] = []
    any_unit_invalid = False
    any_unit_accepted = False

    for idx_u, u in enumerate(unit_analysis["units"]):
        if u["status"] != "CONFLICT_FLAGGED":
            continue
        uid = u["unit_id"]
        allowed: list[tuple[str, str | None]] = u["allowed_distinct_alt_dispositions"]
        rec = by_uid.get(uid, {})
        cand_disp = _parse_unit_disp_dict(rec.get("alt_disposition"))
        raw_udec = str(rec.get("unit_decision", "abstain")).strip().lower()
        if raw_udec not in ("accept", "abstain"):
            raw_udec = "abstain"

        if cand_disp is None or cand_disp not in allowed:
            any_unit_invalid = True
            eff_udec = "abstain"
            valid_unit_alt = False
            # For `all_alt_unit_disps` keep draft on invalid unit output so invalid output never fabricates an action!
            chosen_for_all_alt = draft_unit_disps[idx_u]
        else:
            valid_unit_alt = True
            eff_udec = raw_udec
            chosen_for_all_alt = cand_disp
            all_alt_unit_disps[idx_u] = cand_disp
            if eff_udec == "accept":
                any_unit_accepted = True
                accepted_unit_disps[idx_u] = cand_disp

        r_sup = rec.get("supporting_precedent_episodes")
        if isinstance(r_sup, list):
            for x in r_sup:
                if isinstance(x, (int, float, str)) and str(x).isdigit():
                    val = int(x)
                    if val not in sup_eps_all:
                        sup_eps_all.append(val)
        ev_str = str(rec.get("distinguishing_evidence", "")).strip()
        if ev_str:
            ev_parts.append(f"[{uid}] {ev_str}")

        unit_review_records.append(
            {
                "unit_id": uid,
                "draft_disposition": _disp_tuple_to_dict(draft_unit_disps[idx_u]),
                "proposed_alt_disposition": _disp_tuple_to_dict(cand_disp) if cand_disp else rec.get("alt_disposition"),
                "valid_in_surviving_set": valid_unit_alt,
                "raw_unit_decision": raw_udec,
                "effective_unit_decision": eff_udec,
            }
        )

    compiled_acc = aggregate_unit_dispositions_via_case_forms(
        case_form=unit_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=accepted_unit_disps,
        causal_docs=causal_history["causal_docs"],
    )
    compiled_all_alt = aggregate_unit_dispositions_via_case_forms(
        case_form=unit_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=all_alt_unit_disps,
        causal_docs=causal_history["causal_docs"],
    )

    acc_valid, clean_acc, acc_canon, acc_err = validate_distinct_alternative_on_sandbox(
        bundle=bundle,
        task=task,
        draft_action=draft_action,
        candidate_alt=compiled_acc,
    )
    if any_unit_accepted and acc_valid:
        final_alt = clean_acc
        final_alt_canon = acc_canon
        valid_distinct = True
        invalid_reason = None
        raw_case_decision = "accept_alternative"
        effective_decision = "accept_alternative"
        selected_action = copy.deepcopy(clean_acc)
    else:
        all_valid, clean_all, all_canon, all_err = validate_distinct_alternative_on_sandbox(
            bundle=bundle,
            task=task,
            draft_action=draft_action,
            candidate_alt=compiled_all_alt,
        )
        final_alt = clean_all
        final_alt_canon = all_canon
        valid_distinct = all_valid
        invalid_reason = None if all_valid else (all_err or ("unit_alt_outside_surviving_set" if any_unit_invalid else acc_err))
        raw_case_decision = "accept_alternative" if any_unit_accepted else "abstain_keep_draft"
        effective_decision = "abstain_keep_draft"
        selected_action = copy.deepcopy(draft_action)

    total_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    return {
        "completed": True,
        "extra_lookups_count": extra_lookups_count,
        "unit_reviews": unit_review_records,
        "distinct_alternative": final_alt,
        "distinct_alternative_canonical": final_alt_canon,
        "valid_distinct_alt": valid_distinct,
        "invalid_or_non_distinct_reason": invalid_reason,
        "raw_decision": raw_case_decision,
        "effective_decision": effective_decision,
        "selected_action": selected_action,
        "selected_action_canonical": canonicalize_commit_action(selected_action),
        "supporting_precedent_episodes": sup_eps_all,
        "distinguishing_evidence": " | ".join(ev_parts)[:600],
        "rationale": str(parsed.get("rationale", ""))[:600],
        "acting_calls": acting_calls,
        "retry_attempts": max(0, total_calls - acting_calls),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "latency_ms": latency_ms,
        "ok_calls_usd": round(ok_usd, 6),
        "usd": round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6),
    }


def run_banking_unit_localized_review_experiment(
    *,
    bundle: dict[str, Any],
    harnesses_by_window: dict[int, dict[str, MDFRHarness]],
    serve_rows: list[dict[str, Any]],
    tasks: list[Any],
    entries: list[SelectiveReviewTaskEntry],
    excluded_task_ids: set[str],
    drafter_client: MeteredLLMClient,
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    checkpoint_dir: Path | None = None,
    custom_drafter_factory: Callable[[Any, SelectiveReviewTaskEntry], Callable[[str, str, int, Env], dict[str, Any]]] | None = None,
    custom_arm_w_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any]], dict[str, Any]] | None = None,
    custom_arm_u_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
    on_before_phase4_scoring: Callable[[Path | None, int], None] | None = None,
) -> dict[str, Any]:
    """Execute the 4-phase matched single-variable comparison (`Arm 0` vs `Arm W` vs `Arm U`)."""
    if len(tasks) != len(entries):
        raise ValueError("tasks and entries length mismatch")
    if ledger.run_usd != 0.0 or ledger.run_calls != 0:
        raise RuntimeError("CostLedger instance did not start at zero!")

    initial_harness_snapshots = {
        w: json.dumps(arm_dict["arm_a_cache_only"].snapshot_state(), sort_keys=True)
        for w, arm_dict in harnesses_by_window.items()
    }
    causal_histories_by_window = {
        w: build_causal_precedent_history(serve_rows, max_episode=WINDOW_CUTOFFS_AND_TIMESTAMPS[w][0])
        for w in TARGET_WINDOWS
    }

    probe_env = make_banking_env(bundle)
    probe_env.reset(tasks[0])
    all_tools = _convert_slb_tools(probe_env.tools_info, str(bundle["meta"]["domain"]))
    commit_tool_schemas = [
        t
        for t in all_tools[:-1]
        if not is_read_only_lookup_tool(str(t["name"]), str(t.get("description", "")))
    ]
    all_selected_case_ids = {e.public_case_id for e in entries}

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    phase1_jsonl = (checkpoint_dir / "phase1_drafts.jsonl") if checkpoint_dir is not None else None
    frozen_pre_fb_jsonl = (checkpoint_dir / "frozen_decisions_pre_feedback.jsonl") if checkpoint_dir is not None else None
    cases_jsonl = (checkpoint_dir / "cases.jsonl") if checkpoint_dir is not None else None
    for p in (phase1_jsonl, frozen_pre_fb_jsonl, cases_jsonl):
        if p is not None:
            p.write_text("", encoding="utf-8")

    reward_call_counter = {"count": 0}
    orig_compute_reward = Env.compute_reward

    def _counted_compute_reward(self_env: Env) -> Any:
        reward_call_counter["count"] += 1
        return orig_compute_reward(self_env)

    Env.compute_reward = _counted_compute_reward  # type: ignore[method-assign]
    try:
        draft_by_index: dict[int, dict[str, Any]] = {}
        partial_draft_by_index: dict[int, dict[str, Any]] = {}
        trigger_info_by_index: dict[int, dict[str, Any]] = {}
        complete_ro_by_index: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        unit_analysis_by_index: dict[int, dict[str, Any]] = {}
        review_w_by_index: dict[int, dict[str, Any]] = {}
        review_u_by_index: dict[int, dict[str, Any]] = {}
        call_order_by_index: dict[int, list[str]] = {}
        pinned_model_version: str | None = None
        interruption_reason: str | None = None
        interrupted_phase: str | None = None

        # =====================================================================
        # PHASE 1: Shared Base Drafter (`Arm 0`), ZERO `compute_reward()` calls
        # =====================================================================
        for task, entry in zip(tasks, entries):
            w = entry.window
            h_a = harnesses_by_window[w]["arm_a_cache_only"]
            active_sink: dict[str, Any] = {}
            try:
                cb = custom_drafter_factory(task, entry) if custom_drafter_factory is not None else None
                d_res = run_single_draft_trajectory_no_feedback(
                    bundle=bundle,
                    harness_cache_only=h_a,
                    task=task,
                    entry=entry,
                    actor_client=drafter_client,
                    ledger=ledger,
                    excluded_task_ids=excluded_task_ids,
                    other_selected_case_ids=all_selected_case_ids,
                    custom_actor_responder=cb,
                    progress_sink=active_sink,
                )
                draft_by_index[entry.task_index] = d_res

                obs_vers = (drafter_client.observed_model_versions | reviewer_client.observed_model_versions) - {""}
                if len(obs_vers) > 1:
                    raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
                if obs_vers:
                    pinned_model_version = next(iter(obs_vers))

                if json.dumps(h_a.snapshot_state(), sort_keys=True) != initial_harness_snapshots[w]:
                    raise RuntimeError(f"Frozen cache-only harness mutated during Phase 1 on {entry.task_id}!")
                if reward_call_counter["count"] != 0:
                    raise RuntimeError("Leakage guard tripped: compute_reward() was called during Phase 1!")

                if phase1_jsonl is not None:
                    with open(phase1_jsonl, "a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps(
                                {
                                    "task_index": entry.task_index,
                                    "task_id": entry.task_id,
                                    "public_case_id": entry.public_case_id,
                                    "draft_action": d_res["draft_action"],
                                    "acting_calls": d_res["acting_calls"],
                                    "usd": d_res["usd"],
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        fh.flush()
                        os.fsync(fh.fileno())
                if checkpoint_dir is not None:
                    atomic_write_json(
                        checkpoint_dir / "progress_checkpoint.json",
                        {
                            "phase": "phase1_draft",
                            "drafted_tasks": len(draft_by_index),
                            "reviewed_tasks": 0,
                            "total_planned_tasks": len(entries),
                            "interruption_reason": None,
                            "cumulative_ledger_usd": round(ledger.run_usd, 6),
                            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
            except BudgetExceededError as exc:
                interruption_reason = f"BudgetExceededError: {exc}"
                interrupted_phase = "phase1_draft"
                partial_draft_by_index[entry.task_index] = copy.deepcopy(active_sink)
                break
            except Exception as exc:  # noqa: BLE001
                interruption_reason = f"{type(exc).__name__}: {exc}"
                interrupted_phase = "phase1_draft"
                partial_draft_by_index[entry.task_index] = copy.deepcopy(active_sink)
                break

        # =====================================================================
        # PHASE 2: Shared Trigger + Helpfulness Check (`T_prec_unit`, $0.00)
        # =====================================================================
        shared_review_indices: list[int] = []
        if interruption_reason is None:
            for task, entry in zip(tasks, entries):
                idx = entry.task_index
                d_res = draft_by_index[idx]
                hist = causal_histories_by_window[entry.window]
                pre_trig = evaluate_public_precedent_trigger_T_prec(
                    instruction=str(task.instruction),
                    pre_commit_ro_steps=d_res["pre_commit_ro_steps"],
                    causal_history=hist,
                    current_window=entry.window,
                )
                if not pre_trig["triggered"]:
                    trigger_info_by_index[idx] = {
                        "pre_commit_triggered": False,
                        "helpful_distinct_alt_exists": False,
                        "triggered": False,
                        "pre_commit_reasons": [],
                        "flagged_unit_ids": [],
                        "supporting_episodes": [],
                        "extra_lookups_count": 0,
                    }
                    continue

                comp_ro, extra_steps = complete_missing_public_entity_lookups(
                    bundle=bundle,
                    task=task,
                    public_case_id=entry.public_case_id,
                    draft_steps=d_res["steps"],
                )
                complete_ro_by_index[idx] = (comp_ro, extra_steps)
                u_analysis = decompose_and_analyze_case_units(
                    instruction=str(task.instruction),
                    public_case_id=entry.public_case_id,
                    complete_ro_steps=comp_ro,
                    draft_action=d_res["draft_action"],
                    causal_history=hist,
                    current_window=entry.window,
                )
                unit_analysis_by_index[idx] = u_analysis
                helpful = bool(u_analysis.get("can_distinct_second_answer_help"))
                if helpful:
                    shared_review_indices.append(idx)

                trigger_info_by_index[idx] = {
                    "pre_commit_triggered": True,
                    "helpful_distinct_alt_exists": helpful,
                    "triggered": helpful,
                    "pre_commit_reasons": pre_trig["trigger_reasons"],
                    "flagged_unit_ids": u_analysis.get("flagged_unit_ids", []),
                    "supporting_episodes": u_analysis.get("supporting_episodes", pre_trig["supporting_episodes"]),
                    "extra_lookups_count": len(extra_steps) if helpful else 0,
                    "filtered_out_non_helpful_extra_lookups": 0 if helpful else len(extra_steps),
                }

            if reward_call_counter["count"] != 0:
                raise RuntimeError("Leakage guard tripped: compute_reward() was called during Phase 2!")

        # =====================================================================
        # PHASE 3: Alternating `[Arm W, Arm U]` / `[Arm U, Arm W]` Review on Shared Set S
        # =====================================================================
        task_by_index = {e.task_index: (t, e) for t, e in zip(tasks, entries)}
        if interruption_reason is None:
            for pair_pos, idx in enumerate(shared_review_indices):
                task, entry = task_by_index[idx]
                comp_ro, extra_steps = complete_ro_by_index[idx]
                u_analysis = unit_analysis_by_index[idx]
                hist = causal_histories_by_window[entry.window]
                order = ["arm_w", "arm_u"] if (pair_pos % 2 == 0) else ["arm_u", "arm_w"]
                call_order_by_index[idx] = order

                try:
                    for arm_tag in order:
                        if arm_tag == "arm_w":
                            review_w_by_index[idx] = run_whole_case_arm_w_review_no_feedback(
                                bundle=bundle,
                                task=task,
                                entry=entry,
                                draft_result=draft_by_index[idx],
                                complete_ro_steps=comp_ro,
                                extra_lookups_count=len(extra_steps),
                                causal_history=hist,
                                commit_tool_schemas=commit_tool_schemas,
                                reviewer_client=reviewer_client,
                                ledger=ledger,
                                excluded_task_ids=excluded_task_ids,
                                other_selected_case_ids=all_selected_case_ids,
                                custom_arm_w_responder=custom_arm_w_responder,
                            )
                        else:
                            review_u_by_index[idx] = run_unit_localized_arm_u_review_no_feedback(
                                bundle=bundle,
                                task=task,
                                entry=entry,
                                draft_result=draft_by_index[idx],
                                complete_ro_steps=comp_ro,
                                extra_lookups_count=len(extra_steps),
                                causal_history=hist,
                                unit_analysis=u_analysis,
                                reviewer_client=reviewer_client,
                                ledger=ledger,
                                excluded_task_ids=excluded_task_ids,
                                other_selected_case_ids=all_selected_case_ids,
                                custom_arm_u_responder=custom_arm_u_responder,
                            )

                        obs_vers = (drafter_client.observed_model_versions | reviewer_client.observed_model_versions) - {""}
                        if len(obs_vers) > 1:
                            raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
                        if obs_vers:
                            pinned_model_version = next(iter(obs_vers))
                        if reward_call_counter["count"] != 0:
                            raise RuntimeError("Leakage guard tripped: compute_reward() was called during Phase 3!")

                    if checkpoint_dir is not None:
                        atomic_write_json(
                            checkpoint_dir / "progress_checkpoint.json",
                            {
                                "phase": "phase3_paired_review",
                                "drafted_tasks": len(draft_by_index),
                                "reviewed_pairs_completed": min(len(review_w_by_index), len(review_u_by_index)),
                                "planned_shared_reviews_k": len(shared_review_indices),
                                "total_planned_tasks": len(entries),
                                "interruption_reason": None,
                                "cumulative_ledger_usd": round(ledger.run_usd, 6),
                                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                except BudgetExceededError as exc:
                    interruption_reason = f"BudgetExceededError: {exc}"
                    interrupted_phase = "phase3_paired_review"
                    break
                except Exception as exc:  # noqa: BLE001
                    interruption_reason = f"{type(exc).__name__}: {exc}"
                    interrupted_phase = "phase3_paired_review"
                    break

        # Cryptographic Pre-Feedback Freeze (`reward_calls_before_freeze == 0`)
        reward_calls_before_freeze = reward_call_counter["count"]
        if reward_calls_before_freeze != 0:
            raise RuntimeError(f"Expected 0 reward calls before freeze, saw {reward_calls_before_freeze}")

        shared_set = set(shared_review_indices)
        frozen_lines: list[str] = []
        for entry in entries:
            idx = entry.task_index
            d_res = draft_by_index.get(idx)
            rw = review_w_by_index.get(idx)
            ru = review_u_by_index.get(idx)
            in_s = idx in shared_set
            a_draft = d_res["draft_action"] if d_res is not None else None
            frozen_rec = {
                "task_index": idx,
                "window": entry.window,
                "task_id": entry.task_id,
                "public_case_id": entry.public_case_id,
                "in_shared_trigger_s": in_s,
                "call_order": call_order_by_index.get(idx, []),
                "a_draft": a_draft,
                "a_alt_w": rw["distinct_alternative"] if rw is not None else None,
                "decision_w": rw["effective_decision"] if rw is not None else None,
                "a_final_w": rw["selected_action"] if (in_s and rw is not None) else a_draft,
                "a_alt_u": ru["distinct_alternative"] if ru is not None else None,
                "decision_u": ru["effective_decision"] if ru is not None else None,
                "a_final_u": ru["selected_action"] if (in_s and ru is not None) else a_draft,
            }
            frozen_lines.append(json.dumps(frozen_rec, sort_keys=True))

        frozen_bytes = ("\n".join(frozen_lines) + "\n").encode("utf-8")
        frozen_pre_feedback_sha256 = hashlib.sha256(frozen_bytes).hexdigest()
        if frozen_pre_fb_jsonl is not None:
            with open(frozen_pre_fb_jsonl, "wb") as fh:
                fh.write(frozen_bytes)
                fh.flush()
                os.fsync(fh.fileno())

        if on_before_phase4_scoring is not None:
            on_before_phase4_scoring(frozen_pre_fb_jsonl, reward_call_counter["count"])

        # =====================================================================
        # PHASE 4: Retrospective Scoring & Decomposition ($0.00)
        # =====================================================================
        case_rows: list[dict[str, Any]] = []
        for task, entry in zip(tasks, entries):
            idx = entry.task_index
            d_res = draft_by_index.get(idx)
            in_s = idx in shared_set
            rw = review_w_by_index.get(idx)
            ru = review_u_by_index.get(idx)
            t_info = trigger_info_by_index.get(
                idx,
                {
                    "pre_commit_triggered": False,
                    "helpful_distinct_alt_exists": False,
                    "triggered": False,
                    "pre_commit_reasons": [],
                    "flagged_unit_ids": [],
                    "supporting_episodes": [],
                    "extra_lookups_count": 0,
                },
            )

            is_complete = (
                d_res is not None
                and ((not in_s) or (rw is not None and ru is not None))
                and (interruption_reason is None or interrupted_phase == "phase3_paired_review")
            )
            if in_s and (rw is None or ru is None):
                is_complete = False

            draft_score: float | None = None
            alt_w_score: float | None = None
            alt_u_score: float | None = None
            arm_w_score: float | None = None
            arm_u_score: float | None = None

            if d_res is not None:
                draft_score = _score_draft_steps_retrospectively(bundle, task, d_res["steps"])
            if rw is not None:
                alt_w_score = (
                    _score_single_commit_action_retrospectively(bundle, task, rw["distinct_alternative"])
                    if (rw["valid_distinct_alt"] and rw["distinct_alternative"] is not None)
                    else 0.0
                )
            if ru is not None:
                alt_u_score = (
                    _score_single_commit_action_retrospectively(bundle, task, ru["distinct_alternative"])
                    if (ru["valid_distinct_alt"] and ru["distinct_alternative"] is not None)
                    else 0.0
                )

            if is_complete and draft_score is not None:
                arm_w_score = (
                    float(alt_w_score)
                    if (in_s and rw is not None and rw["effective_decision"] == "accept_alternative")
                    else float(draft_score)
                )
                arm_u_score = (
                    float(alt_u_score)
                    if (in_s and ru is not None and ru["effective_decision"] == "accept_alternative")
                    else float(draft_score)
                )

            if entry.expected_public_scope == "banking_card_txn":
                extra_st = complete_ro_by_index.get(idx, ([], []))[1]
                steps_for_mid = list((d_res or {}).get("steps", [])) + list(extra_st)
                merchant_group = _lookup_card_merchant_id_for_grouping(
                    bundle, task, entry.public_case_id, steps_for_mid
                )
            else:
                merchant_group = "(non_card_no_merchant)"

            row_status = "complete" if is_complete else (
                "incomplete_budget_exhausted"
                if (interruption_reason or "").startswith("BudgetExceededError:")
                else "incomplete_interrupted"
            )
            row = {
                "task_index": idx,
                "window": entry.window,
                "canonical_window_pos": entry.canonical_window_pos,
                "row_cutoff": entry.row_cutoff,
                "frozen_timestamp": entry.frozen_timestamp,
                "task_id": entry.task_id,
                "public_case_id": entry.public_case_id,
                "public_workflow": entry.expected_public_scope,
                "merchant_id": merchant_group,
                "audit_slice": entry.audit_slice,
                "audit_family": entry.audit_family,
                "cached_doc_keys_shown": entry.cached_doc_keys_shown,
                "status": row_status,
                "incomplete": not is_complete,
                "interruption_error": None if is_complete else interruption_reason,
                "shared_trigger": t_info,
                "call_order": call_order_by_index.get(idx, []),
                "arm_0_draft": (
                    {
                        **{k: v for k, v in d_res.items() if k != "pre_commit_ro_steps"},
                        "public_score": draft_score,
                    }
                    if d_res is not None
                    else partial_draft_by_index.get(idx)
                ),
                "arm_w_whole_case_review": (
                    {
                        **rw,
                        "alt_public_score": alt_w_score,
                        "either_correct": bool(
                            (draft_score is not None and draft_score >= 99.9)
                            or (alt_w_score is not None and alt_w_score >= 99.9)
                        ),
                    }
                    if rw is not None
                    else None
                ),
                "arm_u_unit_localized_review": (
                    {
                        **ru,
                        "alt_public_score": alt_u_score,
                        "either_correct": bool(
                            (draft_score is not None and draft_score >= 99.9)
                            or (alt_u_score is not None and alt_u_score >= 99.9)
                        ),
                    }
                    if ru is not None
                    else None
                ),
                "arm_w_final_action": (
                    rw["selected_action"] if (in_s and rw is not None) else (d_res or {}).get("draft_action")
                ),
                "arm_w_public_score": arm_w_score,
                "arm_u_final_action": (
                    ru["selected_action"] if (in_s and ru is not None) else (d_res or {}).get("draft_action")
                ),
                "arm_u_public_score": arm_u_score,
            }
            if is_complete or idx in partial_draft_by_index or d_res is not None:
                case_rows.append(row)
                if cases_jsonl is not None:
                    with open(cases_jsonl, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, sort_keys=True) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
    finally:
        Env.compute_reward = orig_compute_reward  # type: ignore[method-assign]

    summary = summarize_unit_localized_review_experiment(
        case_rows=case_rows,
        total_planned_tasks=len(entries),
        ledger=ledger,
        pinned_model_version=pinned_model_version or drafter_client.model,
        interruption_reason=interruption_reason,
        reward_calls_before_freeze=reward_calls_before_freeze,
        frozen_pre_feedback_sha256=frozen_pre_feedback_sha256,
    )
    return {
        "cases": case_rows,
        "summary": summary,
    }


def summarize_unit_localized_review_experiment(
    *,
    case_rows: list[dict[str, Any]],
    total_planned_tasks: int,
    ledger: CostLedger,
    pinned_model_version: str,
    interruption_reason: str | None,
    reward_calls_before_freeze: int,
    frozen_pre_feedback_sha256: str,
) -> dict[str, Any]:
    """Compute pre-registered H1 (candidate generation) & H2 (end-to-end) verdicts and merchant/workflow tables."""
    completed = [
        r
        for r in case_rows
        if not r["incomplete"]
        and r.get("arm_0_draft") is not None
        and r.get("arm_w_public_score") is not None
        and r.get("arm_u_public_score") is not None
    ]
    incomplete_rows = [r for r in case_rows if r["incomplete"]]
    unexecuted_count = max(0, total_planned_tasks - len(case_rows))

    unmatched_error_calls = 0
    retry_calls = 0
    retry_usd = 0.0
    ok_usd = 0.0
    if ledger.ledger_file.is_file():
        with open(ledger.ledger_file, encoding="utf-8") as lfh:
            for ln in lfh:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if obj.get("run_id") != ledger.run_id:
                    continue
                st = str(obj.get("status", "ok"))
                u = float(obj.get("usd", 0.0))
                if st == "ok":
                    ok_usd += u
                elif st == "retry":
                    retry_calls += 1
                    retry_usd += u
                else:
                    unmatched_error_calls += 1

    def _slice_metrics(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        c0 = sum(1 for r in sub if float(r["arm_0_draft"]["public_score"]) >= 99.9)
        cw = sum(1 for r in sub if float(r["arm_w_public_score"]) >= 99.9)
        cu = sum(1 for r in sub if float(r["arm_u_public_score"]) >= 99.9)

        ceil_w = sum(
            1
            for r in sub
            if float(r["arm_0_draft"]["public_score"]) >= 99.9
            or (
                r["shared_trigger"]["triggered"]
                and r["arm_w_whole_case_review"] is not None
                and float(r["arm_w_whole_case_review"]["alt_public_score"]) >= 99.9
            )
        )
        ceil_u = sum(
            1
            for r in sub
            if float(r["arm_0_draft"]["public_score"]) >= 99.9
            or (
                r["shared_trigger"]["triggered"]
                and r["arm_u_unit_localized_review"] is not None
                and float(r["arm_u_unit_localized_review"]["alt_public_score"]) >= 99.9
            )
        )

        trig = [r["task_index"] for r in sub if r["shared_trigger"]["triggered"]]
        w_wins = [r["task_index"] for r in sub if float(r["arm_w_public_score"]) > float(r["arm_0_draft"]["public_score"])]
        w_mistakes = [r["task_index"] for r in sub if float(r["arm_0_draft"]["public_score"]) > float(r["arm_w_public_score"])]
        u_wins = [r["task_index"] for r in sub if float(r["arm_u_public_score"]) > float(r["arm_0_draft"]["public_score"])]
        u_mistakes = [r["task_index"] for r in sub if float(r["arm_0_draft"]["public_score"]) > float(r["arm_u_public_score"])]
        u_over_w_wins = [r["task_index"] for r in sub if float(r["arm_u_public_score"]) > float(r["arm_w_public_score"])]
        w_over_u_wins = [r["task_index"] for r in sub if float(r["arm_w_public_score"]) > float(r["arm_u_public_score"])]

        extra_lookups = sum(
            int(r["shared_trigger"].get("extra_lookups_count", 0)) for r in sub if r["shared_trigger"]["triggered"]
        )
        w_acc = sum(
            1
            for r in sub
            if r["shared_trigger"]["triggered"]
            and r["arm_w_whole_case_review"] is not None
            and r["arm_w_whole_case_review"]["effective_decision"] == "accept_alternative"
        )
        u_acc = sum(
            1
            for r in sub
            if r["shared_trigger"]["triggered"]
            and r["arm_u_unit_localized_review"] is not None
            and r["arm_u_unit_localized_review"]["effective_decision"] == "accept_alternative"
        )

        return {
            "n": n,
            "arm_0_draft_correct": c0,
            "arm_0_draft_pct": round(100.0 * c0 / max(1, n), 2) if n else 0.0,
            "arm_w_whole_case_correct": cw,
            "arm_w_whole_case_pct": round(100.0 * cw / max(1, n), 2) if n else 0.0,
            "arm_u_unit_localized_correct": cu,
            "arm_u_unit_localized_pct": round(100.0 * cu / max(1, n), 2) if n else 0.0,
            "oracle_pair_ceiling_w": ceil_w,
            "oracle_pair_ceiling_u": ceil_u,
            "ceiling_u_minus_w": ceil_u - ceil_w,
            "w_minus_0": cw - c0,
            "u_minus_0": cu - c0,
            "u_minus_w": cu - cw,
            "triggered_count": len(trig),
            "triggered_tasks": trig,
            "w_accepted_count": w_acc,
            "w_abstained_count": len(trig) - w_acc,
            "u_accepted_count": u_acc,
            "u_abstained_count": len(trig) - u_acc,
            "w_rescues_count": len(w_wins),
            "w_rescues_tasks": w_wins,
            "w_mistakes_count": len(w_mistakes),
            "w_mistakes_tasks": w_mistakes,
            "u_rescues_count": len(u_wins),
            "u_rescues_tasks": u_wins,
            "u_mistakes_count": len(u_mistakes),
            "u_mistakes_tasks": u_mistakes,
            "u_only_wins_over_w_tasks": u_over_w_wins,
            "w_only_wins_over_u_tasks": w_over_u_wins,
            "shared_extra_lookups": extra_lookups,
        }

    def _review_decomp(rev_key: str, score_key: str) -> dict[str, Any]:
        rev_rows = [r for r in completed if r["shared_trigger"]["triggered"] and r.get(rev_key) is not None]
        k = len(rev_rows)
        d_ok = sum(1 for r in rev_rows if float(r["arm_0_draft"]["public_score"]) >= 99.9)
        a_ok = sum(1 for r in rev_rows if float(r[rev_key]["alt_public_score"]) >= 99.9)
        either_ok = sum(
            1
            for r in rev_rows
            if float(r["arm_0_draft"]["public_score"]) >= 99.9 or float(r[rev_key]["alt_public_score"]) >= 99.9
        )
        sel_ok = sum(1 for r in rev_rows if float(r[score_key]) >= 99.9)

        rescues_acc: list[int] = []
        rescues_abs: list[int] = []
        mistakes_acc: list[int] = []
        saved_abs: list[int] = []
        shared_fail_acc: list[int] = []
        shared_fail_abs: list[int] = []
        both_ok: list[int] = []
        invalid_alts: list[int] = []

        for r in rev_rows:
            idx = int(r["task_index"])
            d100 = float(r["arm_0_draft"]["public_score"]) >= 99.9
            a100 = float(r[rev_key]["alt_public_score"]) >= 99.9
            acc = r[rev_key]["effective_decision"] == "accept_alternative"
            if not r[rev_key]["valid_distinct_alt"]:
                invalid_alts.append(idx)
            if (not d100) and a100:
                (rescues_acc if acc else rescues_abs).append(idx)
            elif d100 and (not a100):
                (mistakes_acc if acc else saved_abs).append(idx)
            elif (not d100) and (not a100):
                (shared_fail_acc if acc else shared_fail_abs).append(idx)
            else:
                both_ok.append(idx)

        draft_fails = len(rescues_acc) + len(rescues_abs) + len(shared_fail_acc) + len(shared_fail_abs)
        shared_fails = len(shared_fail_acc) + len(shared_fail_abs)
        rescue_avail = len(rescues_acc) + len(rescues_abs)
        hazards = len(mistakes_acc) + len(saved_abs)

        return {
            "reviewed_k": k,
            "draft_correct_on_reviewed": d_ok,
            "alt_correct_on_reviewed": a_ok,
            "either_correct_on_reviewed": either_ok,
            "selected_correct_on_reviewed": sel_ok,
            "net_gain_on_reviewed": sel_ok - d_ok,
            "oracle_ceiling_gain_on_reviewed": either_ok - d_ok,
            "rescue_available_count": rescue_avail,
            "rescues_accepted_count": len(rescues_acc),
            "rescues_accepted_tasks": rescues_acc,
            "missed_rescues_abstained_count": len(rescues_abs),
            "missed_rescues_abstained_tasks": rescues_abs,
            "hazard_draft100_alt0_count": hazards,
            "mistakes_accepted_count": len(mistakes_acc),
            "mistakes_accepted_tasks": mistakes_acc,
            "saved_by_abstention_count": len(saved_abs),
            "saved_by_abstention_tasks": saved_abs,
            "shared_failure_draft0_alt0_count": shared_fails,
            "shared_failure_accepted_tasks": shared_fail_acc,
            "shared_failure_abstained_tasks": shared_fail_abs,
            "both_correct_draft100_alt100_count": len(both_ok),
            "both_correct_tasks": both_ok,
            "invalid_or_non_distinct_alt_count": len(invalid_alts),
            "invalid_or_non_distinct_alt_tasks": invalid_alts,
            "accepted_total_count": sum(1 for r in rev_rows if r[rev_key]["effective_decision"] == "accept_alternative"),
            "abstained_total_count": sum(1 for r in rev_rows if r[rev_key]["effective_decision"] != "accept_alternative"),
            "draft_failures_on_reviewed_count": draft_fails,
            "shared_failure_share_of_draft_failures": round(shared_fails / draft_fails, 4) if draft_fails > 0 else 0.0,
        }

    overall = _slice_metrics(completed)
    decomp_w = _review_decomp("arm_w_whole_case_review", "arm_w_public_score")
    decomp_u = _review_decomp("arm_u_unit_localized_review", "arm_u_public_score")

    by_window = {f"W{w}": _slice_metrics([r for r in completed if int(r["window"]) == w]) for w in TARGET_WINDOWS}
    by_card_vs_noncard = {
        "card_transactions": _slice_metrics([r for r in completed if r["public_workflow"] == "banking_card_txn"]),
        "non_card_workflows": _slice_metrics([r for r in completed if r["public_workflow"] != "banking_card_txn"]),
    }
    by_workflow = {
        wf: _slice_metrics([r for r in completed if r["public_workflow"] == wf])
        for wf in ("banking_card_txn", "banking_transfer", "banking_limit", "banking_batch")
    }
    by_slice = {
        sl: _slice_metrics([r for r in completed if r["audit_slice"] == sl])
        for sl in sorted({str(r["audit_slice"]) for r in completed} | {"adapt", "general"})
    }
    by_case_form = {
        "single_unit_cases": _slice_metrics(
            [
                r
                for r in completed
                if r["public_workflow"] != "banking_batch"
                and not str(r.get("audit_family", "")).startswith("F_")
            ]
        ),
        "multi_part_legs_and_batch_cases": _slice_metrics(
            [
                r
                for r in completed
                if r["public_workflow"] == "banking_batch" or str(r.get("audit_family", "")).startswith("F_")
            ]
        ),
    }

    card_merchants = sorted(
        {str(r["merchant_id"]) for r in completed if r["public_workflow"] == "banking_card_txn"},
        key=lambda m: (-sum(1 for r in completed if r["merchant_id"] == m), m),
    )
    by_merchant = {m: _slice_metrics([r for r in completed if r["merchant_id"] == m]) for m in card_merchants}
    by_merchant["(non_card_no_merchant)"] = _slice_metrics(
        [r for r in completed if r["public_workflow"] != "banking_card_txn"]
    )

    windows_pos_u = sum(1 for st in by_window.values() if int(st["u_minus_0"]) > 0)
    general_rows = [r for r in completed if r["audit_slice"] == "general"]
    gen_mistakes_u = [
        int(r["task_index"])
        for r in general_rows
        if float(r["arm_0_draft"]["public_score"]) >= 99.9 and float(r["arm_u_public_score"]) < 50.0
    ]
    gen_mistakes_w = [
        int(r["task_index"])
        for r in general_rows
        if float(r["arm_0_draft"]["public_score"]) >= 99.9 and float(r["arm_w_public_score"]) < 50.0
    ]

    h1_candidate_generation_passed = (
        decomp_u["either_correct_on_reviewed"] - decomp_w["either_correct_on_reviewed"]
    ) >= 3

    run_complete = (
        len(completed) == total_planned_tasks
        and len(incomplete_rows) == 0
        and unexecuted_count == 0
        and interruption_reason is None
        and unmatched_error_calls == 0
        and reward_calls_before_freeze == 0
    )
    if not run_complete:
        verdict = "incomplete"
        decision_action = "inconclusive"
    elif (
        int(overall["u_minus_0"]) >= 3
        and int(overall["arm_u_unit_localized_correct"]) > int(overall["arm_w_whole_case_correct"])
        and windows_pos_u >= 2
        and len(gen_mistakes_u) <= 1
    ):
        verdict = "pass"
        decision_action = "recommend_paper_inclusion_and_retail_transfer_check"
    else:
        verdict = "miss"
        decision_action = (
            "candidate_generation_confirmed_passive_confounding_limits_selection"
            if h1_candidate_generation_passed
            else "close_passive_unit_review_prioritize_online_exploration"
        )

    draft_usd = round(sum(float((r.get("arm_0_draft") or {}).get("usd", 0.0)) for r in case_rows), 6)
    arm_w_usd = round(sum(float((r.get("arm_w_whole_case_review") or {}).get("usd", 0.0)) for r in case_rows), 6)
    arm_u_usd = round(sum(float((r.get("arm_u_unit_localized_review") or {}).get("usd", 0.0)) for r in case_rows), 6)
    draft_calls = sum(int((r.get("arm_0_draft") or {}).get("acting_calls", 0)) for r in case_rows)
    arm_w_calls = sum(int((r.get("arm_w_whole_case_review") or {}).get("acting_calls", 0)) for r in case_rows)
    arm_u_calls = sum(int((r.get("arm_u_unit_localized_review") or {}).get("acting_calls", 0)) for r in case_rows)
    non_helpful_filtered = sum(
        1
        for r in completed
        if r["shared_trigger"]["pre_commit_triggered"] and not r["shared_trigger"]["helpful_distinct_alt_exists"]
    )

    return {
        "verdict": verdict,
        "decision_action": decision_action,
        "pinned_model_version": pinned_model_version,
        "zero_feedback_leakage_proof": {
            "reward_calls_before_freeze": reward_calls_before_freeze,
            "frozen_decisions_pre_feedback_sha256": frozen_pre_feedback_sha256,
        },
        "completion_counts": {
            "planned_tasks": total_planned_tasks,
            "completed_tasks": len(completed),
            "incomplete_partial_tasks": len(incomplete_rows),
            "unexecuted_tasks": unexecuted_count,
            "pre_commit_conflicts_count": sum(1 for r in completed if r["shared_trigger"]["pre_commit_triggered"]),
            "filtered_non_helpful_conflicts_count": non_helpful_filtered,
            "shared_reviewed_budget_k": overall["triggered_count"],
            "interruption_reason": interruption_reason,
            "unmatched_infrastructure_errors": unmatched_error_calls,
            "retry_attempts": retry_calls,
        },
        "hypothesis_checks": {
            "h1_either_correct_u_minus_w": decomp_u["either_correct_on_reviewed"] - decomp_w["either_correct_on_reviewed"],
            "h1_shared_failures_w": decomp_w["shared_failure_draft0_alt0_count"],
            "h1_shared_failures_u": decomp_u["shared_failure_draft0_alt0_count"],
            "h1_candidate_generation_passed": h1_candidate_generation_passed,
            "h2_arm_u_minus_arm_0": overall["u_minus_0"],
            "h2_meets_min_3_net_gain": int(overall["u_minus_0"]) >= 3,
            "h2_arm_u_minus_arm_w": overall["u_minus_w"],
            "h2_beats_whole_case_control": int(overall["arm_u_unit_localized_correct"]) > int(overall["arm_w_whole_case_correct"]),
            "h2_windows_with_positive_gain_u": windows_pos_u,
            "h2_meets_min_2_windows": windows_pos_u >= 2,
            "h2_general_mistakes_u_count": len(gen_mistakes_u),
            "h2_general_mistakes_u_tasks": gen_mistakes_u,
            "h2_general_mistakes_w_count": len(gen_mistakes_w),
            "h2_general_mistakes_w_tasks": gen_mistakes_w,
            "h2_meets_max_1_general_mistake": len(gen_mistakes_u) <= 1,
        },
        "primary_all_42": overall,
        "arm_w_review_decomposition": decomp_w,
        "arm_u_review_decomposition": decomp_u,
        "by_case_form": by_case_form,
        "by_window": by_window,
        "by_card_vs_noncard": by_card_vs_noncard,
        "by_workflow": by_workflow,
        "by_policy_slice": by_slice,
        "by_merchant": by_merchant,
        "accounting": {
            "arm_0_draft_acting_calls": draft_calls,
            "arm_0_draft_usd": draft_usd,
            "arm_w_reviewer_calls": arm_w_calls,
            "arm_w_incremental_usd": arm_w_usd,
            "arm_w_deployed_total_usd": round(draft_usd + arm_w_usd, 6),
            "arm_w_extra_lookups": overall["shared_extra_lookups"],
            "arm_w_mistakes": overall["w_mistakes_count"],
            "arm_u_reviewer_calls": arm_u_calls,
            "arm_u_incremental_usd": arm_u_usd,
            "arm_u_deployed_total_usd": round(draft_usd + arm_u_usd, 6),
            "arm_u_extra_lookups": overall["shared_extra_lookups"],
            "arm_u_mistakes": overall["u_mistakes_count"],
            "this_run_component_sum_usd": round(draft_usd + arm_w_usd + arm_u_usd, 6),
            "this_run_ok_ledger_usd": round(ok_usd, 6),
            "this_run_retry_ledger_usd": round(retry_usd, 6),
            "this_run_total_ledger_usd": round(ledger.run_usd, 6),
            "this_run_total_ledger_calls": ledger.run_calls,
        },
    }
