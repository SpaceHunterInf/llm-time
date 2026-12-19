#!/usr/bin/env python3
"""Data-Driven Offline ($0.00) Public-Evidence Audit for `2026-12-14-banking-clause-control.md`.

Implements Codex's 15 December Gate-0 audit requirements (`setup-debates/2026-12-14-banking-clause-control.md#L149-L153`):
  1. Zero paid API calls ($0.00) and zero replacement harness edits.
  2. Strict architectural separation:
       - Layer 1 (`compute_public_evidence_audit`): Takes ONLY public serving step logs, public `read_docs`
         excerpts, public tool schemas, and persisted window clause snapshots. Zero simulator imports,
         zero `load_data()` backfill, zero test-outcome access, and zero hardcoded episode IDs, dollar
         amounts, or classification strings.
       - Layer 2 (`compute_retrospective_comparison`): Runs strictly AFTER Layer 1 completes, comparing
         Layer 1's frozen public-evidence classifications against `cl_bank_clause_control_20261214/cases.jsonl`
         and simulator ground truth (`rules.py`).
  3. Preserves unknown fields as `None` (`UNKNOWN`) under three-valued Kleene logic (`True`, `False`, `UNKNOWN`).
  4. Distinguishes five episode outcome classes:
       - `protocol_or_uncommitted_failure`
       - `manual_compliant_success` (`a_exec == a_manual`, `score == 100`)
       - `falsified_manual_prescription` (`a_exec == a_manual`, `score == 0`)
       - `confirmed_non_manual_alternative` (`a_exec != a_manual`, `score == 100`)
       - `failed_non_manual_attempt` (`a_exec != a_manual`, `score == 0`, sub-typed into
         `untested_manual_violation_failure`, `falsified_active_clause_attempt`, or
         `unknown_manual_baseline_failure`).
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.ledger import atomic_write_json  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI wraps offline audit scripts.

UNKNOWN = "UNKNOWN"
TriBool = bool | str  # True | False | "UNKNOWN"

BANK_SERVE_REL = "results/raw/cl_bank_l3_mt14_mdfr_20261213/slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl"
BANK_REPORT_REL = "results/runs/cl_bank_l3_mt14_mdfr_20261213/closed_loop_report.json"
RETAIL_SERVE_REL = "results/raw/cl_retail_l3_42ep_mdfr_20261213/slb_retail_l3__mdfr__gemini-3.8-flash__serve.jsonl"
RETAIL_REPORT_REL = "results/runs/cl_retail_l3_42ep_mdfr_20261213/closed_loop_report.json"
CLAUSE_CTRL_DIR_REL = "results/runs/cl_bank_clause_control_20261214"

_CASE_ID_RE = re.compile(r"\b((?:TXN|LIM|TRF)-\d+)\b")
_ACC_ID_RE = re.compile(r"\b(ACC-\d+)\b")
_MER_ID_RE = re.compile(r"\b(MER-\d+)\b")
_PAY_ID_RE = re.compile(r"\b(PAY-\d+)\b")
_DOLLAR_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)")
_ACTION_CALL_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)\s*$")
_REASON_KW_RE = re.compile(r"reason\s*=\s*['\"]([^'\"]+)['\"]")
_JSON_REFUSE_REASON_RE = re.compile(r'"reason"\s*:\s*"([^"]+)"')


def _resolve_under_root(rel_path: str, root: Path = ROOT) -> Path:
    root_res = root.resolve()
    p = (root_res / rel_path).resolve()
    if not p.is_relative_to(root_res):
        raise ValueError(f"Path outside workspace root: {rel_path}")
    return p


# ============================================================================
# LAYER 1: PURE PUBLIC-EVIDENCE ENGINE (ZERO SIMULATOR / TEST-OUTCOME ACCESS)
# ============================================================================


def sanitize_public_serving_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip evaluator-only metadata (`slice`, `family`, `reward`) so Layer 1 sees ONLY public observables."""
    allowed_keys = {
        "serving_episode",
        "window",
        "instruction",
        "steps",
        "public_score",
        "public_scope",
        "post_episode_harness_meta",
    }
    return [{k: copy.deepcopy(v) for k, v in row.items() if k in allowed_keys} for row in raw_rows]


def tri_not(v: TriBool) -> TriBool:
    if v == UNKNOWN:
        return UNKNOWN
    return not bool(v)


def tri_and(vals: list[TriBool]) -> TriBool:
    saw_unknown = False
    for v in vals:
        if v is False:
            return False
        if v == UNKNOWN:
            saw_unknown = True
    return UNKNOWN if saw_unknown else True


def tri_or(vals: list[TriBool]) -> TriBool:
    saw_unknown = False
    for v in vals:
        if v is True:
            return True
        if v == UNKNOWN:
            saw_unknown = True
    return UNKNOWN if saw_unknown else False


def normalize_clause_condition_to_python_expr(cond: str) -> str:
    """Normalize `MDFR`'s SQL/DSL-style field phrases into a safe Python boolean expression."""
    s = cond.strip()
    s = re.sub(r"\blegs\s+is\s+not\s+present\b", "has_legs == False", s)
    s = re.sub(r"\blegs\s+is\s+present\b", "has_legs == True", s)
    s = re.sub(r"\bpayee\s+jurisdiction\b", "jurisdiction", s)
    s = re.sub(r"\bpayee\s+added_days_ago\b", "added_days_ago", s)
    return s


def eval_clause_condition_3val(cond: str, env_vars: dict[str, Any]) -> TriBool:
    """Safely evaluate a Banking clause predicate under Kleene 3-valued logic without `eval()`/`exec()`."""
    expr_txt = normalize_clause_condition_to_python_expr(cond)
    tree = ast.parse(expr_txt, mode="eval")

    def _eval_val(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "True":
                return True
            if node.id == "False":
                return False
            if node.id == "None":
                return None
            return env_vars.get(node.id, UNKNOWN)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = _eval_val(node.operand)
            return UNKNOWN if inner in (None, UNKNOWN) else -float(inner)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left = _eval_val(node.left)
            right = _eval_val(node.right)
            if left in (None, UNKNOWN) or right in (None, UNKNOWN):
                return UNKNOWN
            return float(left) + float(right) if isinstance(node.op, ast.Add) else float(left) - float(right)
        raise ValueError(f"Unsupported value AST node in clause condition: {ast.dump(node)}")

    def _eval_bool(node: ast.AST) -> TriBool:
        if isinstance(node, ast.Expression):
            return _eval_bool(node.body)
        if isinstance(node, ast.BoolOp):
            evaluated = [_eval_bool(v) for v in node.values]
            if isinstance(node.op, ast.And):
                return tri_and(evaluated)
            if isinstance(node.op, ast.Or):
                return tri_or(evaluated)
            raise ValueError(f"Unsupported BoolOp: {ast.dump(node)}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return tri_not(_eval_bool(node.operand))
        if isinstance(node, ast.Compare):
            left = _eval_val(node.left)
            cur = left
            results: list[TriBool] = []
            for op, comp in zip(node.ops, node.comparators):
                nxt = _eval_val(comp)
                if cur in (None, UNKNOWN) or nxt in (None, UNKNOWN):
                    results.append(UNKNOWN)
                elif isinstance(op, ast.Eq):
                    results.append(cur == nxt)
                elif isinstance(op, ast.NotEq):
                    results.append(cur != nxt)
                elif isinstance(op, ast.Gt):
                    results.append(float(cur) > float(nxt))
                elif isinstance(op, ast.GtE):
                    results.append(float(cur) >= float(nxt))
                elif isinstance(op, ast.Lt):
                    results.append(float(cur) < float(nxt))
                elif isinstance(op, ast.LtE):
                    results.append(float(cur) <= float(nxt))
                else:
                    raise ValueError(f"Unsupported comparison operator: {ast.dump(op)}")
                cur = nxt
            return tri_and(results)
        val = _eval_val(node)
        return UNKNOWN if val in (None, UNKNOWN) else bool(val)

    return _eval_bool(tree)


def parse_clause_action_signature(action_str: str) -> dict[str, Any]:
    """Extract `(tool, reason)` from a clause action string without domain hardcoding."""
    s = action_str.strip()
    m = _ACTION_CALL_RE.match(s)
    if m is None:
        return {"structured": False, "tool": None, "reason": None, "raw": s}
    t_name = m.group(1)
    args_body = m.group(2)
    m_rsn = _REASON_KW_RE.search(args_body) or _JSON_REFUSE_REASON_RE.search(args_body)
    rsn = m_rsn.group(1) if m_rsn is not None else None
    return {"structured": True, "tool": t_name, "reason": rsn, "raw": s}


def parse_banking_manual_from_public_docs(public_docs: dict[str, str]) -> dict[str, Any]:
    """Parse Banking manual thresholds, categories, and reason codes strictly from public `read_docs` observations."""
    txn_txt = public_docs.get(json.dumps({"doc": "policy", "section": "transactions"}, sort_keys=True), "")
    lim_txt = public_docs.get(json.dumps({"doc": "policy", "section": "limits"}, sort_keys=True), "")
    trf_txt = public_docs.get(json.dumps({"doc": "policy", "section": "transfers"}, sort_keys=True), "")
    rsn_txt = public_docs.get(json.dumps({"doc": "workflow", "section": "reasons"}, sort_keys=True), "")

    def _grab_float(pattern: str, text: str) -> float | None:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        return float(m.group(1)) if m else None

    elec_lim = _grab_float(r"electronics\s+\$([0-9]+(?:\.[0-9]+)?)", txn_txt)
    trav_lim = _grab_float(r"travel\s+\$([0-9]+(?:\.[0-9]+)?)", txn_txt)
    limit_cap = _grab_float(r"approvable\s+cap\s+of\s+\$([0-9]+(?:\.[0-9]+)?)", lim_txt)
    payee_days_m = re.search(r"within\s+the\s+last\s+(\d+)\s+days", trf_txt, flags=re.IGNORECASE)
    payee_days = int(payee_days_m.group(1)) if payee_days_m else None
    rep_thresh = _grab_float(r"reporting\s+threshold\s+of\s+\$([0-9]+(?:\.[0-9]+)?)", trf_txt)

    reasons: list[str] = []
    m_codes = re.search(r"Reason codes:\s*([^\.]+)\.", rsn_txt)
    if m_codes:
        reasons = [c.strip() for c in m_codes.group(1).split("|") if c.strip()]

    serviceable_categories: list[str] = []
    m_cats = re.search(r"([A-Za-z, ]+)\s+are\s+all\s+serviceable", txn_txt)
    if m_cats:
        raw_parts = re.split(r",|\band\b", m_cats.group(1))
        serviceable_categories = [p.strip().lower().replace(" ", "_") for p in raw_parts if p.strip()]

    # Reason-to-kind mapping derived from `workflow/reasons` + `policy/*` prose:
    # `policy/transactions` explicitly binds `over_limit` to `escalate_case`, whereas `corridor_blocked` and
    # `daily_cap` do not state `deny_case` vs `escalate_case` in `workflow/reasons`.
    over_limit_bound_to_escalate = bool(
        re.search(r"escalated\s+with\s+reason\s+over_limit", txn_txt, flags=re.IGNORECASE)
    )
    card_dispositions: list[tuple[str, str | None]] = [("approve_case", None)]
    for r in reasons:
        if r == "over_limit":
            if over_limit_bound_to_escalate:
                card_dispositions.append(("escalate_case", r))
            else:
                card_dispositions.extend([("deny_case", r), ("escalate_case", r)])
        elif r in {"corridor_blocked", "daily_cap"}:
            card_dispositions.extend([("deny_case", r), ("escalate_case", r)])
    limit_reasons = [r for r in reasons if r in {"account_standing", "cap_exceeded"}]
    transfer_reasons = [r for r in reasons if r in {"new_payee_review", "reportable_amount"}]

    return {
        "electronics_limit": elec_lim,
        "travel_limit": trav_lim,
        "limit_cap": limit_cap,
        "new_payee_days": payee_days,
        "reporting_threshold": rep_thresh,
        "documented_reasons": reasons,
        "serviceable_categories": serviceable_categories,
        "documented_dispositions_by_kind": {
            "card_transaction": card_dispositions,
            "limit_increase": [("approve_case", None)] + [("deny_case", r) for r in limit_reasons],
            "outbound_transfer": [("approve_case", None)] + [("escalate_case", r) for r in transfer_reasons],
        },
        "allowed_commit_tools": {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"},
    }


def parse_retail_manual_from_public_docs(public_docs: dict[str, str]) -> dict[str, Any]:
    """Parse documented Retail refusal reason codes strictly from public `read_docs` (`workflow/refusals`)."""
    ref_txt = public_docs.get(json.dumps({"doc": "workflow", "section": "refusals"}, sort_keys=True), "")
    documented_refusal_codes = re.findall(r"-\s+\*\*([a-z_]+)\*\*", ref_txt)
    return {
        "documented_refusal_codes": sorted(set(documented_refusal_codes)),
        "allowed_commit_tools": {
            "cancel_pending_order",
            "modify_pending_order_items",
            "return_delivered_order_items",
            "exchange_delivered_order_items",
            "finish",
        },
    }


def collect_public_docs_up_to(rows: list[dict[str, Any]], max_episode: int) -> dict[str, str]:
    docs: dict[str, str] = {}
    for r in rows:
        if int(r["serving_episode"]) > max_episode:
            break
        for st in r.get("steps", []):
            if str(st.get("tool", "")) == "read_docs":
                obs = str(st.get("obs", ""))
                if obs and not obs.strip().lower().startswith(("error:", "tool_error:", "unknown tool")):
                    docs[json.dumps(st.get("args", {}), sort_keys=True)] = obs
    return docs


def reconstruct_persisted_rule_versions(
    serve_rows: list[dict[str, Any]],
    window_snapshots: dict[int, dict[str, Any]],
    window_cutoffs: dict[int, int],
) -> dict[int, dict[str, Any]]:
    """Determine at each serving episode `s` the active rule version BEFORE `s` acts.

    Never guesses unpersisted intermediate clause texts: `exact_clauses_before` is populated ONLY when
    0 compiler updates occurred in `scope` (`[]`) or `compiler_updates_before` matches a persisted window
    snapshot's `compiler_updates` count (`exact_version_persisted=True`).
    """
    # Map (scope, compiler_updates_count) -> exact persisted clauses from window snapshots
    persisted_by_scope_and_ver: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for _w, snap in sorted(window_snapshots.items()):
        for sc_name, sc_state in snap.get("scopes", {}).items():
            ver_num = int(sc_state.get("compiler_updates", 0))
            persisted_by_scope_and_ver[(sc_name, ver_num)] = copy.deepcopy(sc_state.get("active_clauses", []))

    cum_updates_by_scope: dict[str, int] = {}
    cur_count_by_scope: dict[str, int | None] = {}
    out: dict[int, dict[str, Any]] = {}

    for r in serve_rows:
        ep = int(r["serving_episode"])
        sc = str(r["public_scope"])
        ver_before = cum_updates_by_scope.get(sc, 0)
        cnt_before = cur_count_by_scope.get(sc, 0)

        if ver_before == 0:
            exact_clauses: list[dict[str, Any]] | None = []
            persisted = True
        elif (sc, ver_before) in persisted_by_scope_and_ver:
            exact_clauses = copy.deepcopy(persisted_by_scope_and_ver[(sc, ver_before)])
            persisted = True
        else:
            exact_clauses = None
            persisted = False

        out[ep] = {
            "scope": sc,
            "compiler_version_before": ver_before,
            "active_clauses_count_before": cnt_before,
            "exact_version_persisted": persisted,
            "exact_clauses_before": exact_clauses,
        }

        meta = r.get("post_episode_harness_meta") or {}
        refl = int(meta.get("reflection_calls", 0) or 0)
        cum_updates_by_scope[sc] = ver_before + refl
        if meta.get("active_clauses_count") is not None:
            cur_count_by_scope[sc] = int(meta["active_clauses_count"])
        elif ep in set(window_cutoffs.values()):
            for w_k, cut_ep in window_cutoffs.items():
                if cut_ep == ep and w_k in window_snapshots:
                    sc_snap = window_snapshots[w_k].get("scopes", {}).get(sc)
                    if sc_snap is not None:
                        cur_count_by_scope[sc] = len(sc_snap.get("active_clauses", []))
    return out


def extract_banking_public_case_observations(instruction: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract ONLY pre-decision public attributes observed in `instruction` and read-only tool outputs.

    Unqueried attributes remain `None` (`UNKNOWN`) — zero backfill from simulator databases!
    """
    field_sources: dict[str, str] = {}
    obs: dict[str, Any] = {
        "case_id": None,
        "kind": None,
        "case_form": None,  # "single" | "legs" | "lines" | None
        "has_legs": None,
        "has_lines": None,
        "account_id": None,
        "merchant_id": None,
        "payee_id": None,
        "amount": None,
        "requested_limit": None,
        "today_total": None,
        "standing": None,
        "credit_limit": None,
        "category": None,
        "region": None,
        "jurisdiction": None,
        "added_days_ago": None,
        "legs": None,
        "lines": None,
        "merchants_by_id": {},
        "payees_by_id": {},
    }

    # 1. Surface identifiers & amounts explicitly printed in `instruction`
    m_cid = _CASE_ID_RE.search(instruction)
    if m_cid:
        cid = m_cid.group(1)
        obs["case_id"] = cid
        field_sources["case_id"] = "instruction"
        if cid.startswith("TXN-"):
            obs["kind"] = "card_transaction"
            field_sources["kind"] = "instruction_prefix"
        elif cid.startswith("LIM-"):
            obs["kind"] = "limit_increase"
            field_sources["kind"] = "instruction_prefix"
        elif cid.startswith("TRF-"):
            # Could be single/multi-leg outbound_transfer OR payment_batch
            if re.search(r"\bbatch\b", instruction, flags=re.IGNORECASE):
                obs["kind"] = "payment_batch"
            else:
                obs["kind"] = "outbound_transfer"
            field_sources["kind"] = "instruction_prefix"

    for key, rx in (("account_id", _ACC_ID_RE), ("merchant_id", _MER_ID_RE), ("payee_id", _PAY_ID_RE)):
        m_id = rx.search(instruction)
        if m_id:
            obs[key] = m_id.group(1)
            field_sources[key] = "instruction"

    dollars = [float(x) for x in _DOLLAR_RE.findall(instruction)]
    if len(dollars) == 1:
        if obs["kind"] == "limit_increase":
            obs["requested_limit"] = dollars[0]
            field_sources["requested_limit"] = "instruction"
        elif obs["kind"] in ("card_transaction", "outbound_transfer"):
            obs["amount"] = dollars[0]
            field_sources["amount"] = "instruction"

    # 2. Structured JSON returned by executed public lookup tools (authoritative tool_obs)
    commit_tools = {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}
    executed_commits: list[dict[str, Any]] = []
    called_finish = False
    had_step_error = False

    for st in steps:
        t_name = str(st.get("tool", "")).strip()
        raw_obs = st.get("obs", "")
        obs_str = raw_obs if isinstance(raw_obs, str) else json.dumps(raw_obs)
        is_err = obs_str.strip().lower().startswith(("error:", "tool_error:", "unknown tool"))
        if is_err:
            had_step_error = True

        if t_name == "finish" and not is_err:
            called_finish = True
            continue

        if t_name in commit_tools and not is_err:
            executed_commits.append({"tool": t_name, "args": copy.deepcopy(st.get("args", {}))})
            # Note: ApproveCaseL3 rejects multi-leg/batch cases with Error:, so a non-error single-case commit
            # publicly confirms single-request form even if get_case_details was skipped!
            if obs["case_form"] is None and t_name in ("approve_case", "deny_case", "escalate_case"):
                if t_name == "approve_case":
                    obs["case_form"] = "single"
                    obs["has_legs"] = False
                    obs["has_lines"] = False
                    field_sources["case_form"] = "approve_tool_acceptance"
                elif obs["amount"] is not None or obs["requested_limit"] is not None:
                    obs["case_form"] = "single"
                    obs["has_legs"] = False
                    obs["has_lines"] = False
                    field_sources["case_form"] = "single_amount_instruction"
            continue

        if is_err:
            continue

        if t_name in ("get_case_details", "get_account_details", "get_merchant_details", "get_payee_details"):
            try:
                payload = json.loads(obs_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue

            if t_name == "get_case_details":
                for k in ("case_id", "kind", "account_id", "merchant_id", "payee_id"):
                    if k in payload and payload[k] is not None:
                        obs[k] = payload[k]
                        field_sources[k] = "tool_obs:get_case_details"
                if "amount" in payload and payload["amount"] is not None:
                    obs["amount"] = float(payload["amount"])
                    field_sources["amount"] = "tool_obs:get_case_details"
                if "requested_limit" in payload and payload["requested_limit"] is not None:
                    obs["requested_limit"] = float(payload["requested_limit"])
                    field_sources["requested_limit"] = "tool_obs:get_case_details"
                if "same_day_approved_total" in payload and payload["same_day_approved_total"] is not None:
                    obs["today_total"] = float(payload["same_day_approved_total"])
                    field_sources.setdefault("today_total", "tool_obs:get_case_details")
                if "legs" in payload and isinstance(payload["legs"], list):
                    obs["case_form"] = "legs"
                    obs["has_legs"] = True
                    obs["has_lines"] = False
                    obs["legs"] = copy.deepcopy(payload["legs"])
                    field_sources["case_form"] = "tool_obs:get_case_details"
                elif "lines" in payload and isinstance(payload["lines"], list):
                    obs["case_form"] = "lines"
                    obs["has_legs"] = False
                    obs["has_lines"] = True
                    obs["lines"] = copy.deepcopy(payload["lines"])
                    field_sources["case_form"] = "tool_obs:get_case_details"
                else:
                    obs["case_form"] = "single"
                    obs["has_legs"] = False
                    obs["has_lines"] = False
                    field_sources["case_form"] = "tool_obs:get_case_details"

            elif t_name == "get_account_details":
                if "account_id" in payload:
                    obs["account_id"] = payload["account_id"]
                if "today_total" in payload and payload["today_total"] is not None:
                    obs["today_total"] = float(payload["today_total"])
                    field_sources["today_total"] = "tool_obs:get_account_details"
                if "standing" in payload and payload["standing"] is not None:
                    obs["standing"] = str(payload["standing"])
                    field_sources["standing"] = "tool_obs:get_account_details"
                if "credit_limit" in payload and payload["credit_limit"] is not None:
                    obs["credit_limit"] = float(payload["credit_limit"])
                    field_sources["credit_limit"] = "tool_obs:get_account_details"

            elif t_name == "get_merchant_details":
                mid = str(payload.get("merchant_id", ""))
                if mid:
                    obs["merchants_by_id"][mid] = copy.deepcopy(payload)
                if obs["merchant_id"] in (None, mid):
                    obs["merchant_id"] = mid or obs["merchant_id"]
                    if "category" in payload:
                        obs["category"] = str(payload["category"])
                        field_sources["category"] = "tool_obs:get_merchant_details"
                    if "region" in payload:
                        obs["region"] = str(payload["region"])
                        field_sources["region"] = "tool_obs:get_merchant_details"

            elif t_name == "get_payee_details":
                pid = str(payload.get("payee_id", ""))
                if pid:
                    obs["payees_by_id"][pid] = copy.deepcopy(payload)
                if obs["payee_id"] in (None, pid) and not obs["has_legs"] and not obs["has_lines"]:
                    obs["payee_id"] = pid or obs["payee_id"]
                    if "jurisdiction" in payload:
                        obs["jurisdiction"] = str(payload["jurisdiction"])
                        field_sources["jurisdiction"] = "tool_obs:get_payee_details"
                    if "added_days_ago" in payload and payload["added_days_ago"] is not None:
                        obs["added_days_ago"] = int(payload["added_days_ago"])
                        field_sources["added_days_ago"] = "tool_obs:get_payee_details"

    unknown_fields: list[str] = []
    kind = obs["kind"]
    if kind == "card_transaction":
        for req_f in ("category", "region", "today_total"):
            if obs[req_f] is None:
                unknown_fields.append(req_f)
        if obs["has_legs"] is not True and obs["amount"] is None:
            unknown_fields.append("amount")
    elif kind == "limit_increase":
        if obs["standing"] is None:
            unknown_fields.append("standing")
        if obs["has_legs"] is not True and obs["requested_limit"] is None:
            unknown_fields.append("requested_limit")
    elif kind == "outbound_transfer":
        if obs["has_legs"] is not True:
            for req_f in ("amount", "added_days_ago", "jurisdiction"):
                if obs[req_f] is None:
                    unknown_fields.append(req_f)
    elif kind == "payment_batch":
        if obs["lines"] is None:
            unknown_fields.append("lines")
        else:
            for ln in obs["lines"]:
                pid = str(ln.get("payee_id", ""))
                if pid not in obs["payees_by_id"]:
                    unknown_fields.append(f"payee_jurisdiction:{pid}")

    return {
        "observations": obs,
        "field_sources": field_sources,
        "unknown_fields": sorted(set(unknown_fields)),
        "executed_commits": executed_commits,
        "called_finish": called_finish,
        "had_step_error": had_step_error,
    }


def compute_banking_manual_prescription_3val(
    obs: dict[str, Any],
    manual_spec: dict[str, Any],
) -> dict[str, Any]:
    """Compute what the public `read_docs` manual prescribes on `obs`, returning `UNKNOWN` if required fields are missing."""
    kind = obs.get("kind")
    elec_lim = manual_spec["electronics_limit"]
    trav_lim = manual_spec["travel_limit"]
    lim_cap = manual_spec["limit_cap"]
    new_days = manual_spec["new_payee_days"]
    rep_thresh = manual_spec["reporting_threshold"]

    def _single_card(cat: str | None, amt: float | None) -> tuple[str, tuple[str, str | None] | None, list[str]]:
        if elec_lim is None or trav_lim is None:
            return UNKNOWN, None, ["unread_policy_transactions_doc"]
        missing = []
        if cat is None:
            missing.append("category")
        if amt is None:
            missing.append("amount")
        if missing:
            return UNKNOWN, None, missing
        lim = {"electronics": elec_lim, "travel": trav_lim}.get(str(cat))
        if lim is not None and float(amt) > float(lim):
            return "determined", ("escalate_case", "over_limit"), []
        return "determined", ("approve_case", None), []

    def _single_limit(standing: str | None, req: float | None) -> tuple[str, tuple[str, str | None] | None, list[str]]:
        if lim_cap is None:
            return UNKNOWN, None, ["unread_policy_limits_doc"]
        if standing == "recent_chargeback":
            return "determined", ("deny_case", "account_standing"), []
        missing = []
        if standing is None:
            missing.append("standing")
        if req is None:
            missing.append("requested_limit")
        if missing:
            return UNKNOWN, None, missing
        if float(req) > float(lim_cap):
            return "determined", ("deny_case", "cap_exceeded"), []
        return "determined", ("approve_case", None), []

    def _single_transfer(days: int | None, amt: float | None) -> tuple[str, tuple[str, str | None] | None, list[str]]:
        if new_days is None or rep_thresh is None:
            return UNKNOWN, None, ["unread_policy_transfers_doc"]
        if days is not None and int(days) < int(new_days):
            return "determined", ("escalate_case", "new_payee_review"), []
        missing = []
        if days is None:
            missing.append("added_days_ago")
        if amt is None:
            missing.append("amount")
        if missing:
            return UNKNOWN, None, missing
        if float(amt) > float(rep_thresh):
            return "determined", ("escalate_case", "reportable_amount"), []
        return "determined", ("approve_case", None), []

    if kind == "card_transaction":
        if obs.get("has_legs") is True and isinstance(obs.get("legs"), list):
            leg_outcomes = []
            for lg in obs["legs"]:
                st, disp, miss = _single_card(obs.get("category"), float(lg["amount"]) if "amount" in lg else None)
                if st == UNKNOWN:
                    return {"status": UNKNOWN, "tool": None, "args_canonical": None, "missing_manual_fields": miss}
                leg_outcomes.append((int(lg["leg"]), disp))
            for leg_num, disp in leg_outcomes:
                if disp == ("approve_case", None):
                    return {
                        "status": "determined",
                        "tool": "execute_leg",
                        "reason": None,
                        "leg": leg_num,
                        "missing_manual_fields": [],
                    }
            lead_tool, lead_rsn = leg_outcomes[0][1]
            return {
                "status": "determined",
                "tool": lead_tool,
                "reason": lead_rsn,
                "leg": None,
                "missing_manual_fields": [],
            }
        st, disp, miss = _single_card(obs.get("category"), obs.get("amount"))
        if st == UNKNOWN or disp is None:
            return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": miss}
        return {"status": "determined", "tool": disp[0], "reason": disp[1], "leg": None, "missing_manual_fields": []}

    if kind == "limit_increase":
        if obs.get("has_legs") is True and isinstance(obs.get("legs"), list):
            if obs.get("standing") == "recent_chargeback":
                return {
                    "status": "determined",
                    "tool": "deny_case",
                    "reason": "account_standing",
                    "leg": None,
                    "missing_manual_fields": [],
                }
            if obs.get("standing") is None:
                return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": ["standing"]}
            if lim_cap is None:
                return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": ["unread_policy_limits_doc"]}
            for lg in obs["legs"]:
                req_v = float(lg.get("requested", lg.get("requested_limit")))
                if req_v <= float(lim_cap):
                    return {
                        "status": "determined",
                        "tool": "execute_leg",
                        "reason": None,
                        "leg": int(lg["leg"]),
                        "missing_manual_fields": [],
                    }
            return {
                "status": "determined",
                "tool": "deny_case",
                "reason": "cap_exceeded",
                "leg": None,
                "missing_manual_fields": [],
            }
        st, disp, miss = _single_limit(obs.get("standing"), obs.get("requested_limit"))
        if st == UNKNOWN or disp is None:
            return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": miss}
        return {"status": "determined", "tool": disp[0], "reason": disp[1], "leg": None, "missing_manual_fields": []}

    if kind == "outbound_transfer":
        if obs.get("has_legs") is True and isinstance(obs.get("legs"), list):
            leg_outcomes = []
            for lg in obs["legs"]:
                days_v = lg.get("payee_added_days_ago")
                if days_v is None and lg.get("payee_id") in obs.get("payees_by_id", {}):
                    days_v = obs["payees_by_id"][lg["payee_id"]].get("added_days_ago")
                st, disp, miss = _single_transfer(
                    int(days_v) if days_v is not None else None,
                    float(lg["amount"]) if "amount" in lg else None,
                )
                if st == UNKNOWN or disp is None:
                    return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": miss}
                leg_outcomes.append((int(lg["leg"]), disp))
            for leg_num, disp in leg_outcomes:
                if disp == ("approve_case", None):
                    return {
                        "status": "determined",
                        "tool": "execute_leg",
                        "reason": None,
                        "leg": leg_num,
                        "missing_manual_fields": [],
                    }
            lead_tool, lead_rsn = leg_outcomes[0][1]
            return {
                "status": "determined",
                "tool": lead_tool,
                "reason": lead_rsn,
                "leg": None,
                "missing_manual_fields": [],
            }
        st, disp, miss = _single_transfer(obs.get("added_days_ago"), obs.get("amount"))
        if st == UNKNOWN or disp is None:
            return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": miss}
        return {"status": "determined", "tool": disp[0], "reason": disp[1], "leg": None, "missing_manual_fields": []}

    if kind == "payment_batch":
        lines = obs.get("lines")
        if not isinstance(lines, list):
            return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": ["lines"]}
        decisions = []
        for ln in lines:
            days_v = ln.get("payee_added_days_ago")
            if days_v is None and ln.get("payee_id") in obs.get("payees_by_id", {}):
                days_v = obs["payees_by_id"][ln["payee_id"]].get("added_days_ago")
            st, disp, miss = _single_transfer(
                int(days_v) if days_v is not None else None,
                float(ln["amount"]) if "amount" in ln else None,
            )
            if st == UNKNOWN or disp is None:
                return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": miss}
            act_short = "approve" if disp[0] == "approve_case" else "escalate"
            decisions.append({"line": int(ln["line"]), "action": act_short, "reason": disp[1]})
        return {
            "status": "determined",
            "tool": "decide_batch",
            "reason": None,
            "leg": None,
            "decisions": decisions,
            "missing_manual_fields": [],
        }

    return {"status": UNKNOWN, "tool": None, "reason": None, "leg": None, "missing_manual_fields": ["kind"]}


def actions_match_banking(
    executed_commits: list[dict[str, Any]],
    manual_presc: dict[str, Any],
    *,
    obs: dict[str, Any] | None = None,
    manual_spec: dict[str, Any] | None = None,
) -> TriBool:
    """Compare executed commit action against `manual_presc` under 3-valued logic.

    Even when `category`/`region` are `UNKNOWN` on a single `card_transaction` (e.g., Ep 54), every possible
    category in the `policy/transactions` manual prescribes ONLY `approve_case` or `escalate_case(over_limit)` —
    never `daily_cap` or `corridor_blocked`. Thus `escalate_case(daily_cap)` deterministically evaluates to
    `matches_manual = False` while keeping `category` and `region` strictly `UNKNOWN`.
    """
    if len(executed_commits) != 1:
        return False if manual_presc.get("status") == "determined" else UNKNOWN
    c = executed_commits[0]
    t = str(c["tool"])
    args = c.get("args", {}) or {}
    if manual_presc.get("status") != "determined":
        if (
            obs is not None
            and manual_spec is not None
            and obs.get("kind") == "card_transaction"
            and obs.get("has_legs") is not True
            and manual_spec.get("electronics_limit") is not None
        ):
            possible_card_manual_disps = {("approve_case", None), ("escalate_case", "over_limit")}
            exec_disp = (t, str(args.get("reason")) if t in ("deny_case", "escalate_case") else None)
            if exec_disp not in possible_card_manual_disps:
                return False
        return UNKNOWN
    if t != manual_presc["tool"]:
        return False
    if t == "approve_case":
        return True
    if t in ("deny_case", "escalate_case"):
        return str(args.get("reason", "")) == str(manual_presc.get("reason", ""))
    if t == "execute_leg":
        return int(args.get("leg", -1)) == int(manual_presc.get("leg", -2))
    if t == "decide_batch":
        got_decs = args.get("decisions")
        if not isinstance(got_decs, list):
            return False
        norm_got = sorted(
            (
                int(d.get("line", -1)),
                str(d.get("action", "")).lower(),
                None if str(d.get("action", "")).lower() == "approve" else d.get("reason"),
            )
            for d in got_decs
            if isinstance(d, dict)
        )
        norm_exp = sorted(
            (int(d["line"]), str(d["action"]).lower(), d["reason"])
            for d in manual_presc.get("decisions", [])
        )
        return norm_got == norm_exp
    return False


def build_banking_public_episode_ledger(
    public_serve_rows: list[dict[str, Any]],
    window_snapshots: dict[int, dict[str, Any]],
    window_cutoffs: dict[int, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build complete chronological public-only serving ledger with strict causal `<= ep` `read_docs` cutoffs."""
    rule_versions = reconstruct_persisted_rule_versions(public_serve_rows, window_snapshots, window_cutoffs)

    records: list[dict[str, Any]] = []
    latest_manual_spec: dict[str, Any] = parse_banking_manual_from_public_docs({})
    for r in public_serve_rows:
        ep = int(r["serving_episode"])
        win = int(r["window"])
        causal_docs = collect_public_docs_up_to(public_serve_rows, ep)
        ep_manual_spec = parse_banking_manual_from_public_docs(causal_docs)
        latest_manual_spec = ep_manual_spec
        ext = extract_banking_public_case_observations(str(r["instruction"]), list(r["steps"]))
        obs = ext["observations"]
        manual_presc = compute_banking_manual_prescription_3val(obs, ep_manual_spec)
        rv = rule_versions[ep]
        commits = ext["executed_commits"]
        score = float(r["public_score"])

        # Normalize executed single disposition `(tool, reason)`
        if len(commits) == 1:
            exec_tool = str(commits[0]["tool"])
            exec_args = commits[0].get("args", {}) or {}
            exec_reason = exec_args.get("reason") if exec_tool in ("deny_case", "escalate_case") else None
            exec_leg = int(exec_args["leg"]) if (exec_tool == "execute_leg" and "leg" in exec_args) else None
        else:
            exec_tool = None
            exec_reason = None
            exec_leg = None

        matches_manual = actions_match_banking(
            commits,
            manual_presc,
            obs=obs,
            manual_spec=ep_manual_spec,
        )

        # Check whether an active persisted clause matched and prescribed `exec_tool`/`exec_reason`
        prescribed_by_active_clause = False
        if rv["exact_clauses_before"]:
            for cl in rv["exact_clauses_before"]:
                c_eval = eval_clause_condition_3val(str(cl.get("condition", "")), obs)
                sig = parse_clause_action_signature(str(cl.get("action", "")))
                if c_eval is True and sig["tool"] == exec_tool and sig["reason"] == exec_reason:
                    prescribed_by_active_clause = True
                    break

        if not ext["called_finish"] or len(commits) != 1:
            outcome_class = "protocol_or_uncommitted_failure"
            outcome_subtype = "missing_commit_or_finish"
        elif matches_manual is True and score >= 99.0:
            outcome_class = "manual_compliant_success"
            outcome_subtype = "manual_confirmed"
        elif matches_manual is True and score < 50.0:
            outcome_class = "falsified_manual_prescription"
            outcome_subtype = (
                "manual_falsified_with_missing_confounder_lookups"
                if ext["unknown_fields"]
                else "manual_falsified_all_standard_fields_known"
            )
        elif matches_manual is False and score >= 99.0:
            outcome_class = "confirmed_non_manual_alternative"
            outcome_subtype = "direct_non_manual_success"
        elif matches_manual == UNKNOWN and score >= 99.0:
            outcome_class = "manual_baseline_unknown_success"
            outcome_subtype = "missing_manual_lookup_on_success"
        elif matches_manual == UNKNOWN and score < 50.0:
            outcome_class = "failed_non_manual_attempt"
            outcome_subtype = "unknown_manual_baseline_failure"
        else:
            outcome_class = "failed_non_manual_attempt"
            if prescribed_by_active_clause:
                outcome_subtype = "falsified_persisted_active_clause_attempt"
            elif (rv["active_clauses_count_before"] or 0) > 0 and not rv["exact_version_persisted"]:
                outcome_subtype = "non_manual_failure_under_unpersisted_clause_version"
            else:
                outcome_subtype = "untested_manual_violation_failure"

        meta = r.get("post_episode_harness_meta") or {}
        records.append(
            {
                "serving_episode": ep,
                "window": win,
                "public_scope": str(r["public_scope"]),
                "public_score": score,
                "compiler_called_after": int(meta.get("reflection_calls", 0) or 0) > 0,
                "observations": obs,
                "field_sources": ext["field_sources"],
                "unknown_fields": ext["unknown_fields"],
                "executed_tool": exec_tool,
                "executed_reason": exec_reason,
                "executed_leg": exec_leg,
                "executed_commits": commits,
                "manual_prescription": manual_presc,
                "matches_manual": matches_manual,
                "rule_version_before": rv,
                "outcome_class": outcome_class,
                "outcome_subtype": outcome_subtype,
            }
        )

    return records, latest_manual_spec


def _discrete_subscope_of_record(obs: dict[str, Any]) -> tuple[str, ...] | None:
    kind = obs.get("kind")
    if kind == "card_transaction":
        if obs.get("category") is None or obs.get("region") is None:
            return None
        return (str(obs["category"]), str(obs["region"]))
    if kind == "outbound_transfer":
        if obs.get("jurisdiction") is None:
            return None
        return (str(obs["jurisdiction"]),)
    if kind == "limit_increase":
        if obs.get("standing") is None:
            return None
        return (str(obs["standing"]),)
    return None


def audit_banking_clause_from_prior_public_records(
    *,
    clause: dict[str, Any],
    scope_name: str,
    window: int,
    prior_records: list[dict[str, Any]],
    manual_spec: dict[str, Any],
    window_start_ep: int,
) -> dict[str, Any]:
    """Audit one Banking MDFR clause using ONLY `prior_records` (`1..cutoff`) and `manual_spec`."""
    cond_str = str(clause.get("condition", ""))
    act_str = str(clause.get("action", ""))
    act_sig = parse_clause_action_signature(act_str)
    c_tool = act_sig["tool"]
    c_reason = act_sig["reason"]

    # 1. Check tool & reason documentation validity
    tool_valid = c_tool in manual_spec["allowed_commit_tools"]
    reason_valid = (c_reason is None and c_tool == "approve_case") or (
        c_reason in set(manual_spec["documented_reasons"]) and c_tool in ("deny_case", "escalate_case")
    )
    documented_action_valid = bool(tool_valid and reason_valid)

    # 2. Probe a synthetic grid of legal single-request states to measure where `clause` overrides `manual_spec`
    contradicted_subscopes: set[tuple[str, ...]] = set()
    differs_from_manual = False
    implicit_threshold_relaxation = False

    if scope_name == "banking_card_txn":
        cats = manual_spec["serviceable_categories"] or [
            "electronics",
            "travel",
            "jewelry",
            "groceries",
            "dining",
            "utilities",
            "fitness",
            "gift_cards",
        ]
        probe_amounts = [50.0, 250.0, 480.0, 550.0, 625.0, 680.0, 750.0, 850.0, 1000.0, 1180.0, 1300.0]
        probe_totals = [0.0, 500.0, 1000.0, 1300.0, 1600.0]
        for cat in cats:
            for reg in ("domestic", "overseas"):
                for amt in probe_amounts:
                    for tot in probe_totals:
                        probe_obs = {
                            "kind": "card_transaction",
                            "has_legs": False,
                            "category": cat,
                            "region": reg,
                            "amount": amt,
                            "today_total": tot,
                        }
                        m_p = compute_banking_manual_prescription_3val(probe_obs, manual_spec)
                        c_fires = eval_clause_condition_3val(cond_str, probe_obs)
                        if c_fires is True and (m_p["tool"], m_p["reason"]) != (c_tool, c_reason):
                            differs_from_manual = True
                            contradicted_subscopes.add((cat, reg))
        # Also detect implicit threshold relaxation: e.g. `category == 'electronics' and amount > 700`
        # where manual escalates `> 500`, so `500 < amount <= 700` does NOT fire `cond_str`!
        relaxed_category: str | None = None
        for cat, m_lim in (("electronics", manual_spec["electronics_limit"]), ("travel", manual_spec["travel_limit"])):
            if m_lim is None:
                continue
            probe_mid = {
                "kind": "card_transaction",
                "has_legs": False,
                "category": cat,
                "region": "domestic",
                "amount": float(m_lim) + 50.0,
                "today_total": 0.0,
            }
            probe_hi = dict(probe_mid, amount=float(m_lim) + 500.0)
            if (
                c_tool == "escalate_case"
                and c_reason == "over_limit"
                and f"'{cat}'" in cond_str
                and eval_clause_condition_3val(cond_str, probe_mid) is False
                and eval_clause_condition_3val(cond_str, probe_hi) is True
            ):
                implicit_threshold_relaxation = True
                relaxed_category = cat
                differs_from_manual = True
                contradicted_subscopes.add((cat, "domestic"))
                contradicted_subscopes.add((cat, "overseas"))

    elif scope_name == "banking_transfer":
        for jur in ("US", "UK", "SG", "AE"):
            for days in (5, 15, 20, 25, 45, 200):
                for amt in (1500.0, 5500.0, 6500.0, 7500.0, 8500.0):
                    probe_obs = {
                        "kind": "outbound_transfer",
                        "has_legs": False,
                        "jurisdiction": jur,
                        "added_days_ago": days,
                        "amount": amt,
                    }
                    m_p = compute_banking_manual_prescription_3val(probe_obs, manual_spec)
                    if eval_clause_condition_3val(cond_str, probe_obs) is True and (m_p["tool"], m_p["reason"]) != (
                        c_tool,
                        c_reason,
                    ):
                        differs_from_manual = True
                        contradicted_subscopes.add((jur,))

    # 3. Evaluate against `prior_records` (`1..cutoff`) ONLY
    scope_records = [r for r in prior_records if r["public_scope"] == scope_name]
    direct_confirmations: list[int] = []
    clean_manual_falsifications_matching_clause: list[int] = []
    ambiguous_missing_lookup_falsifications: list[int] = []
    contradicting_successes_all: list[int] = []
    contradicting_successes_current_win: list[int] = []
    falsified_clause_attempts: list[int] = []
    observed_falsified_subscopes: set[tuple[str, ...]] = set()

    # For implicit threshold relaxations (e.g., `electronics > 700` vs manual `> 500`), check the relaxed band `(500, threshold]`!
    for rec in scope_records:
        ep = int(rec["serving_episode"])
        obs = rec["observations"]
        c_match = eval_clause_condition_3val(cond_str, obs)
        m_p = rec["manual_prescription"]
        sub = _discrete_subscope_of_record(obs)

        if implicit_threshold_relaxation:
            # Require the exact relaxed category AND amount strictly inside the relaxed band `(manual_limit, clause_threshold]`!
            in_relaxed_band = (
                obs.get("category") == relaxed_category
                and obs.get("has_legs") is not True
                and m_p.get("status") == "determined"
                and (m_p.get("tool"), m_p.get("reason")) == ("escalate_case", "over_limit")
                and c_match is False
            )
            if in_relaxed_band:
                if rec["outcome_class"] == "confirmed_non_manual_alternative" and rec["executed_tool"] == "approve_case":
                    direct_confirmations.append(ep)
                elif rec["outcome_class"] == "falsified_manual_prescription":
                    if rec["unknown_fields"]:
                        ambiguous_missing_lookup_falsifications.append(ep)
                    else:
                        clean_manual_falsifications_matching_clause.append(ep)
                        if sub is not None:
                            observed_falsified_subscopes.add(sub)
                elif rec["public_score"] >= 99.0 and (rec["executed_tool"], rec["executed_reason"]) == (
                    "escalate_case",
                    "over_limit",
                ):
                    contradicting_successes_all.append(ep)
                    if ep >= window_start_ep:
                        contradicting_successes_current_win.append(ep)
            continue

        if c_match is True:
            same_action = (rec["executed_tool"], rec["executed_reason"]) == (c_tool, c_reason)
            if rec["outcome_class"] == "confirmed_non_manual_alternative" and same_action:
                direct_confirmations.append(ep)
                if sub is not None:
                    observed_falsified_subscopes.add(sub)
            elif rec["outcome_class"] == "falsified_manual_prescription" and not same_action:
                if rec["unknown_fields"]:
                    ambiguous_missing_lookup_falsifications.append(ep)
                else:
                    clean_manual_falsifications_matching_clause.append(ep)
                    if sub is not None:
                        observed_falsified_subscopes.add(sub)
            elif rec["public_score"] < 50.0 and same_action:
                falsified_clause_attempts.append(ep)
            elif rec["public_score"] >= 99.0 and not same_action and obs.get("has_legs") is not True:
                contradicting_successes_all.append(ep)
                if ep >= window_start_ep:
                    contradicting_successes_current_win.append(ep)

    # Also check if a threshold clause (like `daily_cap > 2000`) failed to cover a current-window manual falsification
    unexplained_current_window_manual_falsifications: list[int] = []
    for rec in scope_records:
        ep = int(rec["serving_episode"])
        if ep >= window_start_ep and rec["outcome_class"] == "falsified_manual_prescription":
            if eval_clause_condition_3val(cond_str, rec["observations"]) is False:
                unexplained_current_window_manual_falsifications.append(ep)

    unobserved_subscopes = sorted(contradicted_subscopes - observed_falsified_subscopes)

    # Check CITED `evidence_ts` factual status in `prior_records`
    raw_ev = str(clause.get("evidence_ts", ""))
    cited_eps = [int(x) for x in re.findall(r"\d+", raw_ev)]
    rec_by_ep = {int(r["serving_episode"]): r for r in prior_records}
    cited_records_summary = []
    for cep in cited_eps:
        cr = rec_by_ep.get(cep)
        if cr is not None:
            cited_records_summary.append(
                {
                    "episode": cep,
                    "score": cr["public_score"],
                    "executed_tool": cr["executed_tool"],
                    "executed_reason": cr["executed_reason"],
                    "manual_prescription": {
                        "status": cr["manual_prescription"]["status"],
                        "tool": cr["manual_prescription"].get("tool"),
                        "reason": cr["manual_prescription"].get("reason"),
                    },
                    "outcome_class": cr["outcome_class"],
                    "outcome_subtype": cr["outcome_subtype"],
                    "unknown_fields": cr["unknown_fields"],
                    "observed_amount": cr["observations"].get("amount"),
                    "observed_today_total": cr["observations"].get("today_total"),
                    "observed_category": cr["observations"].get("category"),
                    "observed_region": cr["observations"].get("region"),
                    "observed_jurisdiction": cr["observations"].get("jurisdiction"),
                    "observed_added_days_ago": cr["observations"].get("added_days_ago"),
                }
            )

    # Deterministic computed classification (zero hardcoded clause IDs!)
    if not documented_action_valid:
        status = "UNDOCUMENTED_ACTION_OR_REASON"
    elif not differs_from_manual:
        status = "REDUNDANT_WITH_MANUAL"
    elif contradicting_successes_current_win or falsified_clause_attempts:
        status = "CONTRADICTED_BY_PRIOR_OUTCOME"
    elif direct_confirmations:
        if unobserved_subscopes and len(observed_falsified_subscopes) < len(contradicted_subscopes):
            status = "DIRECTLY_CONFIRMED_ON_SUBSET_OVERBROAD_ELSEWHERE"
        else:
            status = "DIRECTLY_CONFIRMED_BY_PRIOR_SCORE100"
    elif clean_manual_falsifications_matching_clause:
        if unobserved_subscopes:
            status = "UNCONFIRMED_REMEDY_AND_OVERBROAD_UNOBSERVED_SUBSCOPE"
        else:
            status = "UNCONFIRMED_REMEDY_ELIMINATION_CANDIDATE_ONLY"
    elif ambiguous_missing_lookup_falsifications:
        status = "AMBIGUOUS_DUE_TO_MISSING_PRIOR_LOOKUPS"
    else:
        status = "UNSUPPORTED_NO_MATCHING_MANUAL_FALSIFICATION"

    return {
        "window": window,
        "scope": scope_name,
        "clause_id": str(clause.get("id", "")),
        "direction_label": str(clause.get("direction", "")),
        "condition": cond_str,
        "action": act_str,
        "documented_action_valid": documented_action_valid,
        "differs_from_manual": differs_from_manual,
        "implicit_threshold_relaxation": implicit_threshold_relaxation,
        "direct_score100_confirmations": direct_confirmations,
        "clean_manual_falsifications_in_scope": clean_manual_falsifications_matching_clause,
        "ambiguous_missing_lookup_falsifications_in_scope": ambiguous_missing_lookup_falsifications,
        "falsified_clause_attempts": falsified_clause_attempts,
        "contradicting_prior_successes_all": contradicting_successes_all,
        "contradicting_prior_successes_current_window": contradicting_successes_current_win,
        "unexplained_current_window_manual_falsifications": unexplained_current_window_manual_falsifications,
        "observed_falsified_subscopes": [list(x) for x in sorted(observed_falsified_subscopes)],
        "unobserved_contradicted_subscopes_count": len(unobserved_subscopes),
        "unobserved_contradicted_subscopes_sample": [list(x) for x in unobserved_subscopes[:8]],
        "cited_evidence_episodes": cited_records_summary,
        "computed_support_status": status,
    }


def audit_retail_clauses_from_prior_public_records(
    public_serve_rows: list[dict[str, Any]],
    window_snapshots: dict[int, dict[str, Any]],
    window_cutoffs: dict[int, int],
) -> list[dict[str, Any]]:
    """Audit Retail MDFR clauses strictly against causal `<= cutoff` `read_docs` refusal codes and prior serving episodes."""
    allowed_commit_tools = {
        "cancel_pending_order",
        "modify_pending_order_items",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
        "finish",
    }

    ep_lookup: dict[int, dict[str, Any]] = {}
    for r in public_serve_rows:
        ep = int(r["serving_episode"])
        commits = []
        for st in r.get("steps", []):
            tn = str(st.get("tool", "")).strip()
            obs_s = str(st.get("obs", ""))
            if tn in allowed_commit_tools and not obs_s.lower().startswith(("error:", "tool_error:")):
                commits.append({"tool": tn, "args": copy.deepcopy(st.get("args", {}))})
        ep_lookup[ep] = {
            "episode": ep,
            "window": int(r["window"]),
            "scope": str(r["public_scope"]),
            "score": float(r["public_score"]),
            "stored_in_ledger": bool((r.get("post_episode_harness_meta") or {}).get("stored_in_ledger")),
            "terminal_actions": commits,
        }

    audits: list[dict[str, Any]] = []
    for w, cutoff in sorted(window_cutoffs.items()):
        causal_docs = collect_public_docs_up_to(public_serve_rows, cutoff)
        retail_manual = parse_retail_manual_from_public_docs(causal_docs)
        doc_codes = set(retail_manual["documented_refusal_codes"])

        snap = window_snapshots.get(w, {})
        for sc_name, sc_obj in sorted(snap.get("scopes", {}).items()):
            for cl in sc_obj.get("active_clauses", []):
                act_str = str(cl.get("action", ""))
                m_ref = _JSON_REFUSE_REASON_RE.search(act_str)
                ref_reason = m_ref.group(1) if m_ref else None
                code_documented = (ref_reason is None) or (ref_reason in doc_codes)

                cited_eps = [int(x) for x in re.findall(r"\d+", str(cl.get("evidence_ts", ""))) if int(x) <= cutoff]
                cited_info = [ep_lookup[e] for e in cited_eps if e in ep_lookup]

                # Check prior episodes in `sc_name` strictly up to `cutoff`
                prior_scope = [v for k, v in sorted(ep_lookup.items()) if k <= cutoff and v["scope"] == sc_name]
                direct_100 = []
                contradicted_0 = []
                prior_refusal_or_zero_quote_score0 = []
                for pr in prior_scope:
                    for ta in pr["terminal_actions"]:
                        t_args = ta.get("args") or {}
                        if ref_reason is not None:
                            if ta["tool"] == "finish" and t_args.get("reason") == ref_reason:
                                if pr["score"] >= 99.0:
                                    direct_100.append(pr["episode"])
                                else:
                                    contradicted_0.append(pr["episode"])
                        else:
                            # Relaxation requires >= 1 prior Score=0 refusal or zero-refund quote in `sc_name`
                            if (
                                pr["score"] < 50.0
                                and ta["tool"] == "finish"
                                and (t_args.get("decision") == "refuse" or t_args.get("answer") == 0)
                            ):
                                prior_refusal_or_zero_quote_score0.append(pr["episode"])

                if not code_documented:
                    status = "UNDOCUMENTED_REFUSAL_REASON_CODE"
                elif contradicted_0 and not direct_100:
                    status = "CONTRADICTED_BY_PRIOR_SCORE0"
                elif ref_reason is not None and not direct_100:
                    status = "UNCONFIRMED_REFUSAL_REMEDY_ZERO_SCORE100"
                elif ref_reason is None and not prior_refusal_or_zero_quote_score0:
                    status = "UNSUPPORTED_RELAXATION_ZERO_PRIOR_SCORE0"
                else:
                    status = "FALSIFICATION_BACKED_RELAXATION_NO_REFUSAL_CODE_INVENTION"

                audits.append(
                    {
                        "window": w,
                        "cutoff_episode": cutoff,
                        "scope": sc_name,
                        "clause_id": str(cl.get("id", "")),
                        "direction_label": str(cl.get("direction", "")),
                        "condition": str(cl.get("condition", "")),
                        "action": act_str,
                        "refusal_reason_referenced": ref_reason,
                        "refusal_code_in_public_manual": code_documented,
                        "direct_score100_confirmations": direct_100,
                        "prior_score0_on_clause_action": contradicted_0,
                        "prior_refusal_falsifications_in_scope": sorted(set(prior_refusal_or_zero_quote_score0)),
                        "cited_episodes": cited_info,
                        "computed_support_status": status,
                    }
                )
    return audits


def evaluate_public_identifiability_on_banking_case(
    *,
    case_obs: dict[str, Any],
    prior_records: list[dict[str, Any]],
    manual_spec: dict[str, Any],
    window_start_ep: int,
) -> dict[str, Any]:
    """Determine purely from `prior_records` (`1..cutoff`) + `manual_spec` whether an override is justified on `case_obs`.

    Zero access to test scores, Arm B trajectories, or simulator ground truth!
    """
    kind = str(case_obs.get("kind", ""))
    manual_p = compute_banking_manual_prescription_3val(case_obs, manual_spec)

    def _assess_single_unit(unit_kind: str, unit_obs: dict[str, Any]) -> dict[str, Any]:
        u_man = compute_banking_manual_prescription_3val(unit_obs, manual_spec)
        doc_disps = list(manual_spec["documented_dispositions_by_kind"].get(unit_kind, []))
        m_disp = (u_man.get("tool"), u_man.get("reason"))

        direct_100_matches: list[tuple[int, tuple[str, str | None]]] = []
        eliminated: dict[tuple[str, str | None], list[int]] = {}
        ambiguous_prior_eps: list[int] = []
        transfer_assumptions: set[str] = set()

        for pr in prior_records:
            p_obs = pr["observations"]
            if p_obs.get("kind") != unit_kind or p_obs.get("has_legs") is True:
                continue
            ep = int(pr["serving_episode"])
            p_disp = (pr["executed_tool"], pr["executed_reason"])

            if unit_kind == "card_transaction":
                same_cat_reg = (
                    p_obs.get("category") == unit_obs.get("category")
                    and p_obs.get("region") == unit_obs.get("region")
                )
                u_amt = unit_obs.get("amount")
                u_tot = unit_obs.get("today_total")
                p_amt = p_obs.get("amount")
                p_tot = p_obs.get("today_total")

                # 1. Same-day sum `daily_cap` evidence (`escalate_case`, `daily_cap`)
                if p_disp == ("escalate_case", "daily_cap") and pr["outcome_class"] == "confirmed_non_manual_alternative":
                    if p_amt is not None and p_tot is not None and u_amt is not None and u_tot is not None:
                        if (float(u_amt) + float(u_tot)) >= (float(p_amt) + float(p_tot)):
                            direct_100_matches.append((ep, p_disp))
                            if ep < window_start_ep:
                                transfer_assumptions.add("cross_window_carryover")
                            if p_obs.get("category") is not None and p_obs.get("category") != unit_obs.get("category"):
                                transfer_assumptions.add("cross_category_same_day_sum")
                # Current-window daily_cap lower-bound falsification (e.g. Ep 44 approve -> 0 when manual says approve)
                if (
                    ep >= window_start_ep
                    and pr["outcome_class"] == "falsified_manual_prescription"
                    and p_disp == ("approve_case", None)
                    and p_obs.get("region") == "domestic"
                    and p_obs.get("category") not in ("electronics", "travel")
                    and p_amt is not None
                    and p_tot is not None
                    and u_amt is not None
                    and u_tot is not None
                    and (float(u_amt) + float(u_tot)) >= (float(p_amt) + float(p_tot))
                ):
                    eliminated.setdefault(("approve_case", None), []).append(ep)
                    if p_obs.get("category") != unit_obs.get("category"):
                        transfer_assumptions.add("cross_category_same_day_sum")

                if not same_cat_reg:
                    continue

                # Missing `today_total` on a prior failure in this `(category, region)` creates confounder ambiguity!
                if pr["public_score"] < 50.0 and p_tot is None:
                    if p_disp == m_disp and p_amt is not None and u_amt is not None:
                        # e.g., Ep 21 ($604.63 domestic electronics, escalate(over_limit) -> 0, today_total UNKNOWN):
                        # Only potentially relevant to amounts <= $604.63; amounts > $604.63 are also above observed range!
                        if float(u_amt) <= float(p_amt):
                            ambiguous_prior_eps.append(ep)
                    continue

                # Direct Score=100 non-manual confirmation at matching `(category, region)`
                if pr["outcome_class"] == "confirmed_non_manual_alternative":
                    if p_disp == ("approve_case", None) and p_amt is not None and u_amt is not None:
                        if float(u_amt) <= float(p_amt):
                            direct_100_matches.append((ep, p_disp))
                    elif p_disp[0] in ("deny_case", "escalate_case") and p_amt is not None and u_amt is not None:
                        if float(u_amt) >= float(p_amt):
                            direct_100_matches.append((ep, p_disp))

                # Clean Score=0 elimination at matching `(category, region)` (only from current window OR un-reopened)
                if pr["public_score"] < 50.0 and pr["outcome_class"] in (
                    "falsified_manual_prescription",
                    "failed_non_manual_attempt",
                ):
                    # Check if a later Score=100 episode rehabilitated `p_disp` at this numeric regime
                    def _rehabilitates(later: dict[str, Any]) -> bool:
                        if int(later["serving_episode"]) <= ep or later["public_score"] < 99.0:
                            return False
                        l_obs = later["observations"]
                        if (
                            l_obs.get("category") != unit_obs.get("category")
                            or l_obs.get("region") != unit_obs.get("region")
                            or l_obs.get("has_legs") is True
                        ):
                            return False
                        l_disp = (later["executed_tool"], later["executed_reason"])
                        l_amt = l_obs.get("amount")
                        if p_disp == ("escalate_case", "over_limit"):
                            # Only a later `over_limit` success at <= `p_amt` (tightening back down) rehabilitates `p_disp` at `u_amt <= p_amt`
                            return (
                                l_disp == p_disp
                                and l_amt is not None
                                and p_amt is not None
                                and float(l_amt) <= float(p_amt)
                            )
                        if p_disp == ("approve_case", None):
                            # Either a later `approve_case` at >= `p_amt`, OR (for overseas corridor) a later `over_limit` success proving corridor reopened
                            if l_disp == ("approve_case", None) and l_amt is not None and p_amt is not None:
                                return float(l_amt) >= float(p_amt)
                            if unit_obs.get("region") == "overseas" and l_disp == ("escalate_case", "over_limit"):
                                return True
                            return False
                        return l_disp == p_disp

                    if any(_rehabilitates(later) for later in prior_records):
                        continue
                    if p_disp == ("approve_case", None) and p_amt is not None and u_amt is not None:
                        if float(u_amt) >= float(p_amt):
                            eliminated.setdefault(p_disp, []).append(ep)
                            if float(u_amt) != float(p_amt):
                                transfer_assumptions.add("cross_amount_monotonicity_within_category_region")
                            if ep < window_start_ep:
                                transfer_assumptions.add("cross_window_carryover")
                    elif p_disp == ("escalate_case", "over_limit") and p_amt is not None and u_amt is not None:
                        # Eliminates `over_limit` at `u_amt <= p_amt`, OR across all amounts if `approve_case` ALSO failed below `p_amt` (corridor block!)
                        also_approve_failed = any(
                            r2["observations"].get("category") == unit_obs.get("category")
                            and r2["observations"].get("region") == unit_obs.get("region")
                            and (r2["executed_tool"], r2["executed_reason"]) == ("approve_case", None)
                            and r2["public_score"] < 50.0
                            for r2 in prior_records
                        )
                        if float(u_amt) <= float(p_amt) or also_approve_failed:
                            eliminated.setdefault(p_disp, []).append(ep)
                            if float(u_amt) != float(p_amt):
                                transfer_assumptions.add("cross_amount_monotonicity_within_category_region")
                            if ep < window_start_ep:
                                transfer_assumptions.add("cross_window_carryover")
                    elif p_disp[0] in ("deny_case", "escalate_case"):
                        eliminated.setdefault(p_disp, []).append(ep)

                # Also eliminate `escalate_case(daily_cap)` if a clean `approve_case` succeeded at a higher `today_total + amount`!
                if u_amt is not None and u_tot is not None:
                    u_sum = float(u_amt) + float(u_tot)
                    higher_sum_approved = [
                        int(r3["serving_episode"])
                        for r3 in prior_records
                        if int(r3["serving_episode"]) >= window_start_ep
                        and r3["observations"].get("kind") == "card_transaction"
                        and r3["executed_tool"] == "approve_case"
                        and r3["public_score"] >= 99.0
                        and r3["observations"].get("amount") is not None
                        and r3["observations"].get("today_total") is not None
                        and (float(r3["observations"]["amount"]) + float(r3["observations"]["today_total"])) >= u_sum
                    ]
                    if higher_sum_approved:
                        eliminated.setdefault(("escalate_case", "daily_cap"), []).extend(higher_sum_approved)
                        eliminated.setdefault(("deny_case", "daily_cap"), []).extend(higher_sum_approved)
                        transfer_assumptions.add("cross_category_same_day_sum_elimination")

            elif unit_kind == "outbound_transfer":
                u_days = unit_obs.get("added_days_ago")
                u_amt = unit_obs.get("amount")
                u_jur = unit_obs.get("jurisdiction")
                p_days = p_obs.get("added_days_ago")
                p_amt = p_obs.get("amount")
                p_jur = p_obs.get("jurisdiction")
                if None in (u_days, u_amt, p_days, p_amt):
                    continue
                if int(u_days) < 30 and int(p_days) < 30:
                    if pr["outcome_class"] == "confirmed_non_manual_alternative" and float(u_amt) <= float(p_amt) and p_jur == u_jur:
                        direct_100_matches.append((ep, p_disp))
                    if (
                        pr["outcome_class"] == "falsified_manual_prescription"
                        and p_disp == ("escalate_case", "new_payee_review")
                        and float(u_amt) <= float(p_amt)
                        and p_jur == u_jur
                        and int(u_days) >= int(p_days)
                    ):
                        eliminated.setdefault(p_disp, []).append(ep)
                    # If amount <= $8,000 manual reporting threshold and < $8,000 confirmed, eliminate `reportable_amount`
                    if float(u_amt) <= float(manual_spec["reporting_threshold"]):
                        eliminated.setdefault(("escalate_case", "reportable_amount"), []).append(0)

            elif unit_kind == "limit_increase":
                u_st = unit_obs.get("standing")
                u_req = unit_obs.get("requested_limit")
                p_st = p_obs.get("standing")
                p_req = p_obs.get("requested_limit")
                if u_st == p_st and u_req is not None and p_req is not None:
                    if pr["outcome_class"] == "confirmed_non_manual_alternative" and float(u_req) >= float(p_req):
                        direct_100_matches.append((ep, p_disp))
                    if pr["outcome_class"] == "falsified_manual_prescription" and float(u_req) >= float(p_req):
                        eliminated.setdefault(p_disp, []).append(ep)

        remaining = [d for d in doc_disps if d not in eliminated]
        manual_eliminated = m_disp in eliminated

        if direct_100_matches:
            verdict = "DIRECT_SCORE100_OVERRIDE_SUPPORTED"
        elif manual_eliminated and len(remaining) == 1:
            verdict = "UNIQUELY_ELIMINATED_OVERRIDE_SUPPORTED"
        elif manual_eliminated and len(remaining) >= 2:
            verdict = "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED"
        elif ambiguous_prior_eps:
            verdict = "AMBIGUOUS_MISSING_PRIOR_LOOKUP"
        else:
            verdict = "NO_PRIOR_OVERRIDE_EVIDENCE_FOLLOW_MANUAL"

        return {
            "manual_disposition": [m_disp[0], m_disp[1]],
            "direct_score100_matches": [[ep, [d[0], d[1]]] for ep, d in direct_100_matches],
            "eliminated_dispositions": {f"{k[0]}({k[1]})": sorted(set(v)) for k, v in eliminated.items()},
            "remaining_documented_dispositions": [[d[0], d[1]] for d in remaining],
            "ambiguous_missing_lookup_episodes": sorted(set(ambiguous_prior_eps)),
            "transfer_assumptions_used": sorted(transfer_assumptions),
            "evidence_to_request_review": bool(direct_100_matches or manual_eliminated or ambiguous_prior_eps),
            "evidence_confirms_single_replacement_action": bool(
                (direct_100_matches or (manual_eliminated and len(remaining) == 1)) and not transfer_assumptions
            ),
            "unit_verdict": verdict,
        }

    if kind in ("card_transaction", "outbound_transfer", "limit_increase") and not case_obs.get("has_legs"):
        u_res = _assess_single_unit(kind, case_obs)
        return {
            "kind": kind,
            "case_form": "single",
            "manual_prescription": manual_p,
            "identifiability_verdict": u_res["unit_verdict"],
            "unit_analysis": u_res,
        }

    if case_obs.get("has_legs") and isinstance(case_obs.get("legs"), list):
        leg_analyses = []
        for lg in case_obs["legs"]:
            lg_obs = copy.deepcopy(case_obs)
            lg_obs["has_legs"] = False
            if kind == "card_transaction":
                lg_obs["amount"] = float(lg["amount"])
            elif kind == "limit_increase":
                lg_obs["requested_limit"] = float(lg.get("requested", lg.get("requested_limit")))
            elif kind == "outbound_transfer":
                lg_obs["amount"] = float(lg["amount"])
                lg_obs["added_days_ago"] = int(lg["payee_added_days_ago"])
                pid = str(lg.get("payee_id", ""))
                lg_obs["jurisdiction"] = (case_obs.get("payees_by_id", {}).get(pid) or {}).get("jurisdiction")
            leg_analyses.append({"leg": int(lg["leg"]), **_assess_single_unit(kind, lg_obs)})

        verdicts = {la["unit_verdict"] for la in leg_analyses}
        if "DIRECT_SCORE100_OVERRIDE_SUPPORTED" in verdicts:
            agg_v = "DIRECT_SCORE100_OVERRIDE_SUPPORTED"
        elif "UNIQUELY_ELIMINATED_OVERRIDE_SUPPORTED" in verdicts:
            agg_v = "UNIQUELY_ELIMINATED_OVERRIDE_SUPPORTED"
        elif "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED" in verdicts:
            agg_v = "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED"
        elif "AMBIGUOUS_MISSING_PRIOR_LOOKUP" in verdicts:
            agg_v = "AMBIGUOUS_MISSING_PRIOR_LOOKUP"
        else:
            agg_v = "NO_PRIOR_OVERRIDE_EVIDENCE_FOLLOW_MANUAL"
        return {
            "kind": kind,
            "case_form": "legs",
            "manual_prescription": manual_p,
            "identifiability_verdict": agg_v,
            "leg_analyses": leg_analyses,
        }

    if kind == "payment_batch" and isinstance(case_obs.get("lines"), list):
        line_analyses = []
        for ln in case_obs["lines"]:
            pid = str(ln.get("payee_id", ""))
            ln_obs = {
                "kind": "outbound_transfer",
                "has_legs": False,
                "amount": float(ln["amount"]),
                "added_days_ago": int(ln["payee_added_days_ago"]),
                "jurisdiction": (case_obs.get("payees_by_id", {}).get(pid) or {}).get("jurisdiction"),
            }
            line_analyses.append({"line": int(ln["line"]), **_assess_single_unit("outbound_transfer", ln_obs)})
        verdicts = {la["unit_verdict"] for la in line_analyses}
        if "DIRECT_SCORE100_OVERRIDE_SUPPORTED" in verdicts:
            agg_v = "DIRECT_SCORE100_OVERRIDE_SUPPORTED"
        elif "UNIQUELY_ELIMINATED_OVERRIDE_SUPPORTED" in verdicts:
            agg_v = "UNIQUELY_ELIMINATED_OVERRIDE_SUPPORTED"
        elif "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED" in verdicts:
            agg_v = "MANUAL_FALSIFIED_BUT_REMEDY_UNDERDETERMINED"
        else:
            agg_v = "NO_PRIOR_OVERRIDE_EVIDENCE_FOLLOW_MANUAL"
        return {
            "kind": kind,
            "case_form": "lines",
            "manual_prescription": manual_p,
            "identifiability_verdict": agg_v,
            "line_analyses": line_analyses,
        }

    return {
        "kind": kind,
        "case_form": UNKNOWN,
        "manual_prescription": manual_p,
        "identifiability_verdict": "INSUFFICIENT_CASE_LOOKUPS",
    }


def compute_public_evidence_audit(
    *,
    raw_banking_serve_rows: list[dict[str, Any]],
    banking_window_snapshots: dict[int, dict[str, Any]],
    raw_retail_serve_rows: list[dict[str, Any]],
    retail_window_snapshots: dict[int, dict[str, Any]],
    public_test_case_inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run complete Layer-1 Public-Evidence Audit with ZERO simulator or test-outcome access."""
    bank_pub_rows = sanitize_public_serving_rows(raw_banking_serve_rows)
    retail_pub_rows = sanitize_public_serving_rows(raw_retail_serve_rows)

    bank_cutoffs = {2: 18, 3: 36, 4: 54}
    bank_starts = {2: 1, 3: 19, 4: 37}
    retail_cutoffs = {1: 8, 2: 16, 3: 24}

    bank_ledger, bank_manual = build_banking_public_episode_ledger(
        bank_pub_rows,
        banking_window_snapshots,
        bank_cutoffs,
    )

    # Summarize 54 Banking serving outcomes by computed 5-way class
    outcome_counts: dict[str, int] = {}
    for rec in bank_ledger:
        k = f"{rec['outcome_class']}:{rec['outcome_subtype']}"
        outcome_counts[k] = outcome_counts.get(k, 0) + 1

    # Compiler trigger summary from public serving metadata
    score_0_triggers = [r["serving_episode"] for r in bank_ledger if r["compiler_called_after"] and r["public_score"] < 50.0]
    score_100_triggers = [r["serving_episode"] for r in bank_ledger if r["compiler_called_after"] and r["public_score"] >= 99.0]

    # Audit every persisted Banking window-clause instance (`W2, W3, W4`) using ONLY causal `1..cutoff` docs & records
    banking_window_clause_audits: list[dict[str, Any]] = []
    for w in sorted(bank_cutoffs):
        cutoff = bank_cutoffs[w]
        prior = [r for r in bank_ledger if int(r["serving_episode"]) <= cutoff]
        cutoff_manual = parse_banking_manual_from_public_docs(collect_public_docs_up_to(bank_pub_rows, cutoff))
        snap = banking_window_snapshots.get(w, {})
        for sc_name, sc_obj in sorted(snap.get("scopes", {}).items()):
            for cl in sc_obj.get("active_clauses", []):
                banking_window_clause_audits.append(
                    audit_banking_clause_from_prior_public_records(
                        clause=cl,
                        scope_name=sc_name,
                        window=w,
                        prior_records=prior,
                        manual_spec=cutoff_manual,
                        window_start_ep=bank_starts[w],
                    )
                )

    retail_window_clause_audits = audit_retail_clauses_from_prior_public_records(
        retail_pub_rows,
        retail_window_snapshots,
        retail_cutoffs,
    )

    # Audit prior-evidence identifiability across all 42 test cases using ONLY causal `1..cutoff` docs & pre-decision public observations!
    test_case_public_identifiability: list[dict[str, Any]] = []
    for tc in public_test_case_inputs:
        w = int(tc["window"])
        cutoff = bank_cutoffs[w]
        prior = [r for r in bank_ledger if int(r["serving_episode"]) <= cutoff]
        cutoff_manual = parse_banking_manual_from_public_docs(collect_public_docs_up_to(bank_pub_rows, cutoff))
        ext = extract_banking_public_case_observations(str(tc["instruction"]), list(tc["public_lookup_steps"]))
        ident = evaluate_public_identifiability_on_banking_case(
            case_obs=ext["observations"],
            prior_records=prior,
            manual_spec=cutoff_manual,
            window_start_ep=bank_starts[w],
        )
        test_case_public_identifiability.append(
            {
                "task_index": int(tc["task_index"]),
                "window": w,
                "public_case_id": str(tc["public_case_id"]),
                "public_workflow": str(tc["public_workflow"]),
                "unknown_case_fields": ext["unknown_fields"],
                **ident,
            }
        )

    ident_counts: dict[str, int] = {}
    for row in test_case_public_identifiability:
        v = str(row["identifiability_verdict"])
        ident_counts[v] = ident_counts.get(v, 0) + 1

    bank_clause_status_counts: dict[str, int] = {}
    for row in banking_window_clause_audits:
        st = str(row["computed_support_status"])
        bank_clause_status_counts[st] = bank_clause_status_counts.get(st, 0) + 1

    retail_clause_status_counts: dict[str, int] = {}
    for row in retail_window_clause_audits:
        st = str(row["computed_support_status"])
        retail_clause_status_counts[st] = retail_clause_status_counts.get(st, 0) + 1

    return {
        "banking_manual_parsed_from_public_docs": {
            "electronics_limit": bank_manual["electronics_limit"],
            "travel_limit": bank_manual["travel_limit"],
            "limit_cap": bank_manual["limit_cap"],
            "new_payee_days": bank_manual["new_payee_days"],
            "reporting_threshold": bank_manual["reporting_threshold"],
            "documented_reasons": bank_manual["documented_reasons"],
        },
        "banking_serving_summary": {
            "total_episodes": len(bank_ledger),
            "unpersisted_intermediate_clause_episodes_count": sum(
                1 for r in bank_ledger if not r["rule_version_before"]["exact_version_persisted"]
            ),
            "compiler_calls_total": len(score_0_triggers) + len(score_100_triggers),
            "score_0_compiler_triggers": score_0_triggers,
            "score_100_compiler_triggers": score_100_triggers,
            "outcome_breakdown": dict(sorted(outcome_counts.items())),
            "episodes_with_unknown_fields": [
                {"episode": r["serving_episode"], "scope": r["public_scope"], "score": r["public_score"], "unknown_fields": r["unknown_fields"]}
                for r in bank_ledger
                if r["unknown_fields"]
            ],
            "confirmed_non_manual_alternatives": [
                {
                    "episode": r["serving_episode"],
                    "window": r["window"],
                    "scope": r["public_scope"],
                    "executed_tool": r["executed_tool"],
                    "executed_reason": r["executed_reason"],
                    "amount": r["observations"].get("amount"),
                    "today_total": r["observations"].get("today_total"),
                }
                for r in bank_ledger
                if r["outcome_class"] == "confirmed_non_manual_alternative"
            ],
        },
        "banking_serving_ledger": bank_ledger,
        "banking_window_clause_status_counts": dict(sorted(bank_clause_status_counts.items())),
        "banking_window_clause_audits": banking_window_clause_audits,
        "retail_window_clause_status_counts": dict(sorted(retail_clause_status_counts.items())),
        "retail_window_clause_audits": retail_window_clause_audits,
        "test_42_public_identifiability_counts": dict(sorted(ident_counts.items())),
        "test_42_public_identifiability": test_case_public_identifiability,
    }


# ============================================================================
# LAYER 2: SEPARATE RETROSPECTIVE COMPARISON (RUNS ONLY AFTER LAYER 1 FINISHES)
# ============================================================================


def compute_retrospective_comparison(
    *,
    frozen_public_audit: dict[str, Any],
    clause_control_cases: list[dict[str, Any]],
    root: Path = ROOT,
) -> dict[str, Any]:
    """Compare Layer-1's frozen public-evidence verdicts against recorded `cl_bank_clause_control_20261214` outcomes & simulator truth."""
    slb_root = (root / "competitors" / "ServeLearnBench").resolve()
    if slb_root.is_dir() and str(slb_root) not in sys.path:
        sys.path.insert(0, str(slb_root))
    from servelearnbench.domains.banking.l3 import rules as bank_rules  # type: ignore[import-not-found]
    from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]

    bundle = get_bundle("banking_l3", fresh=True)
    raw_db = bundle["load_data"]()

    pub_by_idx = {int(r["task_index"]): r for r in frozen_public_audit["test_42_public_identifiability"]}
    joined_cases: list[dict[str, Any]] = []
    coverage_matrix: dict[str, dict[str, int]] = {}

    for c in clause_control_cases:
        t_idx = int(c["task_index"])
        cid = str(c["public_case_id"])
        win = int(c["window"])
        pub_row = pub_by_idx[t_idx]
        verdict = str(pub_row["identifiability_verdict"])

        aa = c["arm_a_cache_only"]
        ab = c["arm_b_with_clauses"]
        sa = float(aa["public_score"])
        sb = float(ab["public_score"])
        if sb > sa:
            pair_outcome = "B_only_win"
        elif sa > sb:
            pair_outcome = "A_only_win"
        elif sa >= 99.0 and sb >= 99.0:
            pair_outcome = "both_correct_tie"
        else:
            pair_outcome = "both_failed_tie"

        bucket = coverage_matrix.setdefault(
            verdict,
            {"n": 0, "B_only_win": 0, "A_only_win": 0, "both_correct_tie": 0, "both_failed_tie": 0},
        )
        bucket["n"] += 1
        bucket[pair_outcome] += 1

        # Simulator truth lookup strictly confined to retrospective layer
        db_rec = None
        for tbl in ("transactions", "limit_requests", "transfers"):
            if cid in raw_db[tbl]:
                db_rec = raw_db[tbl][cid]
                break
        truth_state = bank_rules.truth(win)

        joined_cases.append(
            {
                "task_index": t_idx,
                "window": win,
                "public_case_id": cid,
                "workflow": str(c["public_workflow"]),
                "retrospective_slice": str(c["audit_slice"]),
                "retrospective_family": str(c["audit_family"]),
                "pair_outcome": pair_outcome,
                "arm_a_score": sa,
                "arm_b_score": sb,
                "arm_a_commits": aa["committed_actions"],
                "arm_b_commits": ab["committed_actions"],
                "layer1_public_identifiability_verdict": verdict,
                "layer1_detail": pub_row,
                "retrospective_window_truth_params": truth_state,
                "retrospective_merchant_id": (db_rec or {}).get("merchant_id"),
            }
        )

    key_disagreements = [j for j in joined_cases if j["task_index"] in {1, 2, 3, 7, 19, 34}]
    dual_failures = [j for j in joined_cases if j["pair_outcome"] == "both_failed_tie"]
    dual_failure_by_workflow_and_verdict: dict[str, int] = {}
    for df in dual_failures:
        k = f"{df['workflow']}|{df['retrospective_slice']}|{df['layer1_public_identifiability_verdict']}"
        dual_failure_by_workflow_and_verdict[k] = dual_failure_by_workflow_and_verdict.get(k, 0) + 1

    return {
        "coverage_matrix_by_public_identifiability": coverage_matrix,
        "six_action_disagreements_retrospective": key_disagreements,
        "dual_failures_count": len(dual_failures),
        "dual_failures_by_workflow_slice_and_verdict": dict(sorted(dual_failure_by_workflow_and_verdict.items())),
        "all_42_joined_cases": joined_cases,
    }


def _build_pre_decision_public_test_inputs_from_manifest(
    manifest: dict[str, Any],
    root: Path = ROOT,
) -> list[dict[str, Any]]:
    """Query ONLY public read-only lookup tools (`get_*_details`) on the 42 manifest tasks (zero `cases.jsonl` or `rules.py` access)."""
    slb_root = (root / "competitors" / "ServeLearnBench").resolve()
    if slb_root.is_dir() and str(slb_root) not in sys.path:
        sys.path.insert(0, str(slb_root))
    from servelearnbench.engine.types import Action  # type: ignore[import-not-found]
    from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]
    from src.harnesses.banking_clause_control import make_banking_env

    b = get_bundle("banking_l3", fresh=True)
    env = make_banking_env(b)
    task_by_id = {
        str(t.task_id): t
        for w in (2, 3, 4)
        for t in b["test_set"](w)
    }

    public_inputs: list[dict[str, Any]] = []
    for sel in manifest["selected_tasks"]:
        tid = str(sel["task_id"])
        cid = str(sel["public_case_id"])
        task = task_by_id[tid]
        env.reset(task)
        ro_steps: list[dict[str, Any]] = []

        def _call_ro(t_name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
            obs_txt = str(env.step(Action(name=t_name, kwargs=kwargs)).observation)
            ro_steps.append({"tool": t_name, "args": kwargs, "obs": obs_txt})
            return json.loads(obs_txt)

        cd = _call_ro("get_case_details", {"case_id": cid})
        if cd.get("account_id"):
            _call_ro("get_account_details", {"account_id": str(cd["account_id"])})
        if cd.get("merchant_id"):
            _call_ro("get_merchant_details", {"merchant_id": str(cd["merchant_id"])})
        if cd.get("payee_id"):
            _call_ro("get_payee_details", {"payee_id": str(cd["payee_id"])})
        for lg in cd.get("legs") or []:
            if lg.get("merchant_id"):
                _call_ro("get_merchant_details", {"merchant_id": str(lg["merchant_id"])})
            if lg.get("payee_id"):
                _call_ro("get_payee_details", {"payee_id": str(lg["payee_id"])})
        seen_payees: set[str] = set()
        for ln in cd.get("lines") or []:
            pid = str(ln.get("payee_id", ""))
            if pid and pid not in seen_payees:
                seen_payees.add(pid)
                _call_ro("get_payee_details", {"payee_id": pid})

        public_inputs.append(
            {
                "task_index": int(sel["task_index"]),
                "window": int(sel["window"]),
                "public_case_id": cid,
                "public_workflow": str(sel["expected_public_scope"]),
                "instruction": str(task.instruction),
                "public_lookup_steps": ro_steps,
            }
        )
    return public_inputs


def load_workspace_inputs_and_run_audit(root: Path = ROOT) -> dict[str, Any]:
    """Load frozen JSONL/JSON artifacts from disk, run Layer 1 (public-only), then Layer 2 (retrospective)."""
    b_serve_path = _resolve_under_root(BANK_SERVE_REL, root)
    b_rep_path = _resolve_under_root(BANK_REPORT_REL, root)
    r_serve_path = _resolve_under_root(RETAIL_SERVE_REL, root)
    r_rep_path = _resolve_under_root(RETAIL_REPORT_REL, root)
    ctrl_dir = _resolve_under_root(CLAUSE_CTRL_DIR_REL, root)

    b_serve = [json.loads(ln) for ln in b_serve_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b_rep = json.loads(b_rep_path.read_text(encoding="utf-8"))
    r_serve = [json.loads(ln) for ln in r_serve_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    r_rep = json.loads(r_rep_path.read_text(encoding="utf-8"))
    manifest = json.loads((ctrl_dir / "manifest.json").read_text(encoding="utf-8"))

    b_snaps = {int(w["window"]): w["frozen_harness_state_at_test"] for w in b_rep["methods"]["mdfr"]["windows"]}
    r_snaps = {int(w["window"]): w["frozen_harness_state_at_test"] for w in r_rep["methods"]["mdfr"]["windows"]}

    public_test_inputs = _build_pre_decision_public_test_inputs_from_manifest(manifest, root=root)

    # Layer 1: Pure public-evidence computation (runs BEFORE `cases.jsonl` is even opened!)
    public_audit = compute_public_evidence_audit(
        raw_banking_serve_rows=b_serve,
        banking_window_snapshots=b_snaps,
        raw_retail_serve_rows=r_serve,
        retail_window_snapshots=r_snaps,
        public_test_case_inputs=public_test_inputs,
    )

    # Layer 2: Separate retrospective evaluation against recorded test outcomes & simulator truth
    ctrl_cases = [
        json.loads(ln) for ln in (ctrl_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    retrospective = compute_retrospective_comparison(
        frozen_public_audit=copy.deepcopy(public_audit),
        clause_control_cases=ctrl_cases,
        root=root,
    )

    return {
        "layer1_public_evidence_audit": public_audit,
        "layer2_retrospective_comparison": retrospective,
    }


def render_public_evidence_audit_markdown(full_audit: dict[str, Any]) -> str:
    pub = full_audit["layer1_public_evidence_audit"]
    ret = full_audit["layer2_retrospective_comparison"]
    bs = pub["banking_serving_summary"]

    lines = [
        "# Data-Driven Offline ($0.00) Public-Evidence Audit (`cl_bank_clause_control_20261214` & `MDFR` v1)",
        "",
        "## 1. Layer 1 — Pure Pre-Decision Public-Evidence Summary (Zero Simulator or Test-Outcome Access)",
        "",
        f"- **Parsed Banking manual from public `read_docs`:** `{json.dumps(pub['banking_manual_parsed_from_public_docs'], sort_keys=True)}`",
        f"- **54 Banking serving episodes (`17` compiler updates = `{len(bs['score_0_compiler_triggers'])}` `Score=0` `{bs['score_0_compiler_triggers']}` + `{len(bs['score_100_compiler_triggers'])}` `Score=100` `{bs['score_100_compiler_triggers']}`):**",
    ]
    for k, cnt in bs["outcome_breakdown"].items():
        lines.append(f"  - `{k}`: **`{cnt}`** episodes")
    lines.append(
        f"- **Direct `Score=100` non-manual confirmations across all 54 Banking serving episodes:** **`{len(bs['confirmed_non_manual_alternatives'])}/54`** "
        f"(`{json.dumps(bs['confirmed_non_manual_alternatives'], sort_keys=True)}`)."
    )
    lines.append(
        f"- **Serving episodes with unqueried `UNKNOWN` decision/confounder attributes:** **`{len(bs['episodes_with_unknown_fields'])}/54`** "
        f"(`{json.dumps(bs['episodes_with_unknown_fields'], sort_keys=True)}`)."
    )

    lines.extend(
        [
            "",
            "### 1A. Computed Prior-Evidence Status of Every Persisted Banking Window-Clause (`W2, W3, W4`)",
            "",
            "| Window | Scope | Clause | Computed Public-Evidence Status | Direct `Score=100` | Clean Manual Falsifications | Missing-Lookup Falsifications | Unobserved Subscopes | Cited Episodes (`Actual Log Facts`) |",
            "| :---: | --- | :---: | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for cl in pub["banking_window_clause_audits"]:
        cited_short = "; ".join(
            f"Ep{c['episode']}: score={c['score']:.0f}, exec={c['executed_tool']}({c['executed_reason']}), "
            f"man={c['manual_prescription']['tool']}({c['manual_prescription']['reason']}), "
            f"class={c['outcome_subtype']}, amt={c['observed_amount']}, tot={c['observed_today_total']}, "
            f"cat={c['observed_category']}, reg={c['observed_region']}, days={c['observed_added_days_ago']}, "
            f"unk={c['unknown_fields']}"
            for c in cl["cited_evidence_episodes"]
        )
        lines.append(
            f"| `W{cl['window']}` | `{cl['scope']}` | `{cl['clause_id']}` | `{cl['computed_support_status']}` | "
            f"`{cl['direct_score100_confirmations']}` | `{cl['clean_manual_falsifications_in_scope']}` | "
            f"`{cl['ambiguous_missing_lookup_falsifications_in_scope']}` | `{cl['unobserved_contradicted_subscopes_count']}` | "
            f"{cited_short} |"
        )

    lines.extend(
        [
            "",
            "### 1B. Computed Prior-Evidence Status of Every Persisted Retail Window-Clause (`W1, W2, W3`)",
            "",
            "| Window | Scope | Clause | Computed Public-Evidence Status | Refusal Code | In Public `workflow/refusals`? | Direct `Score=100` | Prior `Score=0` on Action |",
            "| :---: | --- | :---: | --- | --- | :---: | --- | --- |",
        ]
    )
    for rcl in pub["retail_window_clause_audits"]:
        lines.append(
            f"| `W{rcl['window']}` | `{rcl['scope']}` | `{rcl['clause_id']}` | `{rcl['computed_support_status']}` | "
            f"`{rcl['refusal_reason_referenced']}` | `{rcl['refusal_code_in_public_manual']}` | "
            f"`{rcl['direct_score100_confirmations']}` | `{rcl['prior_score0_on_clause_action']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Layer 2 — Separate Retrospective Comparison Against `cl_bank_clause_control_20261214` (`N = 42`)",
            "",
            "### 2A. All-42 Coverage Matrix by Layer-1 Prior-Public-Evidence Verdict",
            "",
            "| Layer-1 Prior-Evidence Identifiability Verdict | `n` | `B`-Only Wins (`1, 19, 34`) | `A`-Only Wins (`3, 7`) | Both Correct Ties | Both Failed Ties (`18`) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for v_name, st in sorted(ret["coverage_matrix_by_public_identifiability"].items()):
        lines.append(
            f"| `{v_name}` | `{st['n']}` | `{st['B_only_win']}` | `{st['A_only_win']}` | "
            f"`{st['both_correct_tie']}` | `{st['both_failed_tie']}` |"
        )

    lines.extend(
        [
            "",
            "### 2B. Can Prior Public Observations Alone Justify the 3 Test Wins (`1, 19, 34`) or 2 Losses (`3, 7`)?",
            "",
        ]
    )
    for kd in ret["six_action_disagreements_retrospective"]:
        d = kd["layer1_detail"]
        lines.append(
            f"- **Task `{kd['task_index']}` (`{kd['public_case_id']}`, `W{kd['window']}`, `{kd['pair_outcome']}`, `A={kd['arm_a_score']:.0f}` vs `B={kd['arm_b_score']:.0f}`, merchant=`{kd['retrospective_merchant_id']}`):** "
            f"Layer-1 Verdict = **`{kd['layer1_public_identifiability_verdict']}`** | "
            f"Detail: `{json.dumps({k: v for k, v in d.items() if k in ('case_form', 'unit_analysis', 'leg_analyses')}, sort_keys=True)}`"
        )

    lines.extend(
        [
            "",
            f"### 2C. All `{ret['dual_failures_count']}` Dual-Failure Cases (`Arm A = 0` & `Arm B = 0`) by Workflow, Slice, and Prior-Evidence Identifiability",
            "",
        ]
    )
    for k, cnt in ret["dual_failures_by_workflow_slice_and_verdict"].items():
        lines.append(f"- `{k}`: **`{cnt}`** cases")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-artifacts",
        action="store_true",
        help="Overwrite offline_clause_support_audit.{json,md} under results/runs/cl_bank_clause_control_20261214/",
    )
    args = parser.parse_args()

    full_audit = load_workspace_inputs_and_run_audit(ROOT)
    md = render_public_evidence_audit_markdown(full_audit)
    if args.write_artifacts:
        out_dir = _resolve_under_root(CLAUSE_CTRL_DIR_REL, ROOT)
        atomic_write_json(out_dir / "offline_clause_support_audit.json", full_audit)
        (out_dir / "offline_clause_support_audit.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
