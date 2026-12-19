"""Selective Distinct-Alternative Review with Abstention Under Non-Stationary Banking Policy.

Implements `setup-debates/2026-12-15-selective-distinct-review.md` (following Codex's handoff in
`setup-debates/2026-12-14-banking-clause-control.md#L279-L282`):
  - One process, one run ID (`slb_bank_selective_distinct_review_20261215`), one shared `CostLedger` (`--max-usd 1.95`).
  - Refuses to relaunch if `run_dir`, `raw_dir`, or any `api_ledger.jsonl` row already exists for `run_id`.
  - Excludes all previously used `banking_l3` IDs across `results/raw`, `results/runs` (including all 42 development
    cases from `cl_bank_clause_control_20261214`), and `setup-debates` (`410` IDs), selecting `14` untouched `W2–W4`
    test tasks per window via smallest `SHA-256("selective-review-v1|<task_id>")` in canonical `test_set(w)` order.
  - Separates:
      1. WHEN to request a second opinion (`T_prec`, deterministic `$0.00` public pre-commit precedent-conflict trigger
         evaluated before either answer is selected, vs. `Random-K` matched-budget random selection across all 42 tasks),
      2. GENERATING a distinct alternative (`a_alt != a_draft` + distinguishing evidence from causal `1..cutoff` raw
         public precedents, trigger-blind and zero `MDFR` clauses), and
      3. WHETHER to accept `a_alt` or abstain (`decision in {"accept_alternative", "abstain_keep_draft"}`).
  - Enforces strict 4-phase zero-feedback-leakage execution: all `(a_draft, a_alt, decision, a_final_P, a_final_R)`
    records are serialized and `fsync`ed to `frozen_decisions_pre_feedback.jsonl` BEFORE `env.compute_reward()` is
    invoked on any task (`reward_calls_before_freeze == 0`).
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
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.audit_mdfr_clause_support_offline import (  # noqa: E402
    collect_public_docs_up_to,
    compute_banking_manual_prescription_3val,
    extract_banking_public_case_observations,
    parse_banking_manual_from_public_docs,
)
from scripts.run_slb_mini import _convert_slb_tools  # noqa: E402
from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import (  # noqa: E402
    FROZEN_REPORT_REL_PATH,
    FROZEN_SERVE_REL_PATH,
    MAX_TURNS_PER_TASK,
    TARGET_WINDOWS,
    TASKS_PER_WINDOW,
    WINDOW_CUTOFFS_AND_TIMESTAMPS,
    assert_fresh_single_shot_run,
    make_banking_env,
    reconstruct_frozen_window_harnesses,
    render_actor_turn_prompts,
)
from src.harnesses.ecsl_harness import (  # noqa: E402
    MDFRHarness,
    is_clean_slb_policy_episode,
    is_read_only_lookup_tool,
)
from src.harnesses.note_visibility_pilot import build_banking_l3_case_scope_index  # noqa: E402
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI wraps selective-review runners.

DEFAULT_SELECTIVE_REVIEW_RUN_ID = "slb_bank_selective_distinct_review_20261215"
SELECTIVE_REVIEW_TASK_SALT = "selective-review-v1|"
RANDOM_REVIEW_CONTROL_SALT = "selective-review-random-v1|"
DEBATE_DOC_FILENAME = "2026-12-15-selective-distinct-review.md"

_BANK3_ID_RE = re.compile(r"\bbank3_[0-9a-f]+\b")
_PUBLIC_CASE_ID_RE = re.compile(r"\b((?:TXN|LIM|TRF)-\d+)\b")
_ACC_ID_RE = re.compile(r"\b(ACC-\d+)\b")
_MER_ID_RE = re.compile(r"\b(MER-\d+)\b")
_PAY_ID_RE = re.compile(r"\b(PAY-\d+)\b")

COMMIT_TOOL_NAMES: frozenset[str] = frozenset(
    {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}
)
READ_ONLY_ENTITY_TOOLS: frozenset[str] = frozenset(
    {"get_case_details", "get_account_details", "get_merchant_details", "get_payee_details"}
)

SELECTIVE_DISTINCT_REVIEWER_SYSTEM_PROMPT = (
    "You are an independent second-opinion policy reviewer operating in an environment where operational practice "
    "can shift across serving windows relative to the written manual.\n\n"
    "REVIEW PROTOCOL (strictly decouple candidate generation from abstaining selection):\n"
    "1. INSPECT MANUAL & CHRONOLOGICAL PRECEDENTS: Compare the written manual rules (`read_docs` excerpts) against "
    "the chronological public serving precedents up to the current timestamp. Note that later serving windows "
    "supersede contradicted earlier windows when operational practice shifts.\n"
    "2. ATTRIBUTE FAILURES TO DOCUMENTED POLICY DIMENSIONS: When a manual-prescribed action scored `0.0`, compare it "
    "against `Score=100.0` precedents across the variables and composite running totals actually defined in the manual "
    "sections and reason-code documentation. Avoid overfitting to incidental entity metadata not mentioned in the "
    "relevant manual rule unless `Score=100.0` and `Score=0.0` precedents at matched amounts directly separate on it. "
    "Treat attributes marked `UNKNOWN` as unobserved (neither confirmed nor ruled out).\n"
    "3. RESPECT MULTI-PART CASE FORM RULES: Apply the inferred current practice consistently to every ranked "
    "alternative (`legs`) or batch item (`lines`), following the exact case-form decision rules in the manual.\n"
    "4. PROPOSE A STRICTLY DISTINCT ALTERNATIVE (`distinct_alternative`): Always construct the single most plausible "
    "valid commit tool call (`{\"tool\": \"...\", \"args\": {...}}`) that is STRICTLY DISTINCT from `draft_action` "
    "(for batch decisions, at least one line's `action` or `reason` must differ), and state in `distinguishing_evidence` "
    "what prior precedent or missing observation separates `distinct_alternative` from `draft_action`.\n"
    "5. ABSTAIN UNLESS PRECEDENTS CONCRETELY OVERRIDE THE DRAFT (`decision`): Choose `\"accept_alternative\"` ONLY "
    "when causal precedents concretely falsify `draft_action`'s rule branch on a parameter region covering this "
    "request (without a more recent or tighter `Score=100.0` precedent confirming `draft_action`) AND point to "
    "`distinct_alternative`. Otherwise choose `\"abstain_keep_draft\"`.\n\n"
    "OUTPUT FORMAT (strict JSON object ONLY, no markdown fences):\n"
    "{\n"
    '  "distinct_alternative": {"tool": "<commit_tool_name>", "args": {...}},\n'
    '  "supporting_precedent_episodes": [<int>, ...],\n'
    '  "distinguishing_evidence": "<evidence separating distinct_alternative from draft_action>",\n'
    '  "decision": "accept_alternative" | "abstain_keep_draft",\n'
    '  "rationale": "<concise precedent reasoning>"\n'
    "}"
)


@dataclass(frozen=True)
class SelectiveReviewTaskEntry:
    task_index: int
    window: int
    canonical_window_pos: int
    row_cutoff: int
    frozen_timestamp: int
    task_id: str
    sha256_selection_key: str
    sha256_random_control_key: str
    public_case_id: str
    expected_public_scope: str
    cached_doc_keys_shown: list[str]
    audit_slice: str
    audit_family: str


def canonicalize_commit_action(action: dict[str, Any] | None) -> str:
    """Return a canonical deterministic string representation of a Banking commit action (`""` if absent/invalid)."""
    if not isinstance(action, dict):
        return ""
    tool = str(action.get("tool", "")).strip()
    args = action.get("args")
    if tool not in COMMIT_TOOL_NAMES or not isinstance(args, dict):
        return ""

    norm_args: dict[str, Any] = {}
    if "case_id" in args and args["case_id"] is not None:
        norm_args["case_id"] = str(args["case_id"]).strip()

    if tool == "approve_case":
        pass
    elif tool in ("deny_case", "escalate_case"):
        if args.get("reason") is not None and str(args["reason"]).strip():
            norm_args["reason"] = str(args["reason"]).strip()
    elif tool == "execute_leg":
        if "leg" in args and args["leg"] is not None:
            try:
                norm_args["leg"] = int(args["leg"])
            except (TypeError, ValueError):
                norm_args["leg"] = args["leg"]
    elif tool == "decide_batch":
        raw_decs = args.get("decisions")
        if not isinstance(raw_decs, list):
            return ""
        norm_decs: list[dict[str, Any]] = []
        for item in raw_decs:
            if not isinstance(item, dict) or "line" not in item or "action" not in item:
                return ""
            try:
                ln_num = int(item["line"])
            except (TypeError, ValueError):
                return ""
            act_val = str(item["action"]).strip()
            d_clean: dict[str, Any] = {"line": ln_num, "action": act_val}
            rsn_val = item.get("reason")
            if act_val != "approve" and rsn_val is not None and str(rsn_val).strip():
                d_clean["reason"] = str(rsn_val).strip()
            norm_decs.append(d_clean)
        norm_decs.sort(key=lambda d: int(d["line"]))
        norm_args["decisions"] = norm_decs

    return json.dumps({"tool": tool, "args": norm_args}, sort_keys=True)


def collect_prior_banking_ids_for_selective_review(
    *,
    bundle: dict[str, Any],
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, int], set[str]]:
    """Collect every previously used `banking_l3` task_id across raw logs, runs (including clause-control dev!), & debates."""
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
                if fn == DEBATE_DOC_FILENAME:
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


def select_42_fresh_selective_review_tasks(
    *,
    bundle: dict[str, Any] | None = None,
    harnesses_by_window: dict[int, dict[str, MDFRHarness]] | None = None,
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, Any], list[Any], list[SelectiveReviewTaskEntry], dict[str, Any]]:
    """Select 14 untouched W2–W4 test tasks/window via smallest SHA-256(`selective-review-v1|<task_id>`), canonical order."""
    b = bundle if bundle is not None else get_bundle("banking_l3", fresh=True)
    h_by_win, history_meta = (
        (harnesses_by_window, None)
        if harnesses_by_window is not None
        else reconstruct_frozen_window_harnesses(bundle=b, root=root)
    )
    if history_meta is None:
        _, history_meta = reconstruct_frozen_window_harnesses(bundle=b, root=root)

    cid_to_scope = build_banking_l3_case_scope_index(b)
    source_files_map, excluded_ids = collect_prior_banking_ids_for_selective_review(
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
                hashlib.sha256(f"{SELECTIVE_REVIEW_TASK_SALT}{t.task_id}".encode("utf-8")).hexdigest(),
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
            sha_sel = hashlib.sha256(f"{SELECTIVE_REVIEW_TASK_SALT}{tid}".encode("utf-8")).hexdigest()
            sha_rnd = hashlib.sha256(f"{RANDOM_REVIEW_CONTROL_SALT}{tid}".encode("utf-8")).hexdigest()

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
                    sha256_random_control_key=sha_rnd,
                    public_case_id=pub_cid,
                    expected_public_scope=read_scope,
                    cached_doc_keys_shown=shown_doc_keys,
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

    source_files_to_hash = [
        ROOT / "src/harnesses/selective_distinct_review.py",
        ROOT / "src/harnesses/banking_clause_control.py",
        ROOT / "scripts/audit_mdfr_clause_support_offline.py",
        ROOT / "src/harnesses/ecsl_harness.py",
    ]
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files_to_hash
        if p.is_file()
    }

    manifest_doc = {
        "evaluation_label": "fresh_holdout_selective_distinct_alternative_review",
        "debate_protocol_path": f"setup-debates/{DEBATE_DOC_FILENAME}",
        "scenario": "banking_l3",
        "windows": list(TARGET_WINDOWS),
        "tasks_per_window": TASKS_PER_WINDOW,
        "total_selected_test_tasks": len(entries),
        "selection_rule": (
            f"14 smallest SHA-256('{SELECTIVE_REVIEW_TASK_SALT}<task_id>') per window from untouched pool "
            "(excluding all 410 prior banking_l3 IDs including cl_bank_clause_control_20261214 dev IDs), "
            "restored to canonical test_set(w) order"
        ),
        "random_control_rule": (
            f"K = |Trigger_P| smallest SHA-256('{RANDOM_REVIEW_CONTROL_SALT}<task_id>') across all 42 eligible tasks"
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
            "trigger_blind_prompt": True,
            "hard_budget_cap_usd": 1.95,
        },
        "stopping_and_decision_rule": {
            "primary_metric": "arm_p_correct - arm_0_draft_correct across all 42 fresh tasks, compared against arm_r_random_k",
            "pass_requires_all": [
                "completed_tasks == 42 and unmatched_infrastructure_errors == 0",
                "arm_p_minus_arm_0 >= 3",
                "arm_p_correct > arm_r_random_k_correct",
                "windows_with_positive_net_gain_p_vs_0 >= 2",
                "general_mistakes_p_draft100_to_final0 <= 1",
            ],
            "zero_feedback_leakage_invariant": (
                "frozen_decisions_pre_feedback.jsonl written and fsynced before compute_reward() is called on any task"
            ),
        },
        "prompt_hashes": {
            "reviewer_system_prompt_sha256": hashlib.sha256(
                SELECTIVE_DISTINCT_REVIEWER_SYSTEM_PROMPT.encode("utf-8")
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


def load_frozen_serving_rows(root: Path = ROOT) -> list[dict[str, Any]]:
    root_res = root.resolve()
    serve_path = (root_res / FROZEN_SERVE_REL_PATH).resolve()
    if not serve_path.is_relative_to(root_res) or not serve_path.is_file():
        raise FileNotFoundError(f"Missing or out-of-bounds frozen serving log: {serve_path}")
    rows = [json.loads(ln) for ln in serve_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != 54 or [int(r["serving_episode"]) for r in rows] != list(range(1, 55)):
        raise RuntimeError("Frozen serving log must contain strictly ordered episodes 1..54")
    return rows


def build_causal_precedent_history(
    serve_rows: list[dict[str, Any]],
    *,
    max_episode: int,
    window_label_mode: str = "actual_serving_window",
) -> dict[str, Any]:
    """Build strictly causal `1..max_episode` public `read_docs` excerpts, parsed manual, and public precedents.

    Zero access to any episode `> max_episode` or any hidden simulator state; unqueried fields remain `None`/`UNKNOWN`.
    `window_label_mode`:
      - `"actual_serving_window"` (default): labels episodes with their true serving window (`W2..W4` for rows
        `1..18`, `19..36`, `37..54`), paired with `last_serve_win = current_window`.
      - `"legacy_w1_w3"`: preserves historical `1..3` labels (`current_window - 1` compensation) for exact replay
        of Studies 2 & 3 (`20261215`, `20261216`).
    """
    if window_label_mode not in ("actual_serving_window", "legacy_w1_w3"):
        raise ValueError(f"Unsupported window_label_mode: {window_label_mode}")
    causal_rows = [r for r in serve_rows if int(r["serving_episode"]) <= max_episode]
    causal_docs = collect_public_docs_up_to(causal_rows, max_episode)
    manual_at_cutoff = parse_banking_manual_from_public_docs(causal_docs)

    episodes: list[dict[str, Any]] = []
    for r in causal_rows:
        ep_num = int(r["serving_episode"])
        if window_label_mode == "legacy_w1_w3":
            ep_win = 1 if ep_num <= 18 else (2 if ep_num <= 36 else 3)
        else:
            raw_win = r.get("window")
            ep_win = int(raw_win) if raw_win is not None else (2 if ep_num <= 18 else (3 if ep_num <= 36 else 4))
        ep_docs = collect_public_docs_up_to(causal_rows, ep_num)
        ep_manual = parse_banking_manual_from_public_docs(ep_docs)
        parsed = extract_banking_public_case_observations(str(r["instruction"]), list(r.get("steps", [])))
        obs = parsed["observations"]
        mp = compute_banking_manual_prescription_3val(obs, ep_manual)
        commits = parsed["executed_commits"]
        if len(commits) != 1:
            continue
        c0 = commits[0]
        episodes.append(
            {
                "ep": ep_num,
                "win": ep_win,
                "score": float(r["public_score"]),
                "obs": obs,
                "unknown_fields": parsed["unknown_fields"],
                "mp": mp,
                "tool": str(c0["tool"]),
                "args": copy.deepcopy(c0["args"]),
                "reason": c0["args"].get("reason"),
                "leg": c0["args"].get("leg"),
            }
        )

    return {
        "max_episode": max_episode,
        "window_label_mode": window_label_mode,
        "causal_docs": causal_docs,
        "manual": manual_at_cutoff,
        "episodes": episodes,
    }


def _ep_card_amounts(obs: dict[str, Any]) -> list[float]:
    if obs.get("amount") is not None:
        return [float(obs["amount"])]
    if obs.get("has_legs") and isinstance(obs.get("legs"), list):
        return [float(lg["amount"]) for lg in obs["legs"] if "amount" in lg]
    return []


def _ep_transfer_amounts(obs: dict[str, Any]) -> list[float]:
    if obs.get("amount") is not None:
        return [float(obs["amount"])]
    if obs.get("has_legs") and isinstance(obs.get("legs"), list):
        return [float(lg["amount"]) for lg in obs["legs"] if "amount" in lg]
    if obs.get("has_lines") and isinstance(obs.get("lines"), list):
        return [float(ln["amount"]) for ln in obs["lines"] if "amount" in ln]
    return []


def evaluate_public_precedent_trigger_T_prec(
    *,
    instruction: str,
    pre_commit_ro_steps: list[dict[str, Any]],
    causal_history: dict[str, Any],
    current_window: int,
    co_firing_card_daily_cap: bool = False,
) -> dict[str, Any]:
    """Evaluate the single frozen public review trigger `T_prec` strictly BEFORE either answer is selected.

    Inputs are limited to:
      1. `instruction` and `pre_commit_ro_steps` (strictly read-only lookup steps prior to any commit tool),
      2. `causal_history` (`1..cutoff` public serving observations + causal `read_docs` manual).
    Never inspects `a_draft`, `a_alt`, or simulator hidden databases.
    """
    for st in pre_commit_ro_steps:
        t_name = str(st.get("tool", "")).strip()
        if t_name in COMMIT_TOOL_NAMES or t_name == FINISH_ACTION_NAME:
            raise ValueError(f"Non-pre-commit step '{t_name}' passed into pre-decision trigger T_prec!")

    parsed = extract_banking_public_case_observations(instruction, pre_commit_ro_steps)
    obs = parsed["observations"]
    manual = causal_history["manual"]
    eps: list[dict[str, Any]] = causal_history["episodes"]
    last_serve_win = (
        current_window - 1
        if causal_history.get("window_label_mode") == "legacy_w1_w3"
        else current_window
    )

    reasons: list[str] = []
    supporting_eps: set[int] = set()
    kind = obs.get("kind")

    def _check_card_item(
        cat: str | None,
        reg: str | None,
        amt: float | None,
        today_tot: float | None,
        label: str = "",
    ) -> None:
        if cat is None or amt is None or reg is None:
            reasons.append(f"{label}missing_card_public_lookup")
            return
        lim_map = {
            "electronics": manual["electronics_limit"],
            "travel": manual["travel_limit"],
        }
        lim = lim_map.get(cat)
        is_manual_over_limit = lim is not None and float(amt) > float(lim)

        if is_manual_over_limit:
            fals_ol = [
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
            ]
            if fals_ol:
                last_fals_ep = max(int(e["ep"]) for e in fals_ol)
                confirmed_at_or_below = [
                    e
                    for e in eps
                    if int(e["ep"]) > last_fals_ep
                    and e["obs"].get("kind") == "card_transaction"
                    and e["obs"].get("category") == cat
                    and e["obs"].get("region") == reg
                    and e["tool"] == "escalate_case"
                    and e["reason"] == "over_limit"
                    and e["score"] >= 99.9
                    and any(a <= float(amt) for a in _ep_card_amounts(e["obs"]))
                ]
                if not confirmed_at_or_below:
                    reasons.append(f"{label}card_over_limit_precedent_conflict:{cat}:{reg}:{float(amt):.2f}")
                    for e in fals_ol:
                        supporting_eps.add(int(e["ep"]))
        else:
            # Manual prescribes approve_case.
            # (a) Category-region approval conflict not attributable to daily_cap and not later rehabilitated.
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
                            (
                                e["tool"] == "approve_case"
                                and any(a >= float(amt) for a in _ep_card_amounts(e["obs"]))
                            )
                            or (e["tool"] == "escalate_case" and e["reason"] == "over_limit")
                        )
                    ]
                    if not rehab:
                        reasons.append(f"{label}card_approve_corridor_or_limit_conflict:Ep{fe['ep']}")
                        supporting_eps.add(int(fe["ep"]))

        if (not is_manual_over_limit) or co_firing_card_daily_cap:
            # (b) Same-day running total (`daily_cap`) conflict.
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
                if today_tot is None:
                    reasons.append(f"{label}card_unknown_today_total_with_active_daily_cap")
                    for e in daily_cap_sigs:
                        supporting_eps.add(int(e["ep"]))
                elif (float(today_tot) + float(amt)) > max_ok_sum_recent and (
                    float(today_tot) + float(amt)
                ) >= min_dc_sum:
                    reasons.append(
                        f"{label}card_daily_cap_precedent_conflict:{float(today_tot) + float(amt):.2f}>={min_dc_sum:.2f}"
                    )
                    for e in daily_cap_sigs:
                        supporting_eps.add(int(e["ep"]))

    def _check_transfer_item(days: int | None, amt: float | None, label: str = "") -> None:
        if days is None or amt is None:
            reasons.append(f"{label}missing_transfer_public_lookup")
            return
        new_days = manual["new_payee_days"]
        rep_thresh = manual["reporting_threshold"]
        if new_days is None or rep_thresh is None:
            reasons.append(f"{label}unread_policy_transfers_doc")
            return

        if int(days) < int(new_days):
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
                if float(amt) < min_conf:
                    reasons.append(
                        f"{label}transfer_new_payee_precedent_conflict:{float(amt):.2f}<{min_conf:.2f}"
                    )
                    for e in fals_np:
                        supporting_eps.add(int(e["ep"]))
        elif float(amt) > float(rep_thresh):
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
                reasons.append(f"{label}transfer_reportable_amount_precedent_conflict")
                for e in fals_rep:
                    supporting_eps.add(int(e["ep"]))
        else:
            fals_tr_app = [
                e
                for e in eps
                if e["obs"].get("kind") in ("outbound_transfer", "payment_batch")
                and e["mp"].get("tool") == "approve_case"
                and e["tool"] == "approve_case"
                and e["score"] < 50.0
                and any(a <= float(amt) for a in _ep_transfer_amounts(e["obs"]))
            ]
            if fals_tr_app:
                reasons.append(f"{label}transfer_approve_precedent_conflict")
                for e in fals_tr_app:
                    supporting_eps.add(int(e["ep"]))

    def _check_limit_item(standing: str | None, req: float | None, label: str = "") -> None:
        if standing is None or (standing != "recent_chargeback" and req is None):
            reasons.append(f"{label}missing_limit_public_lookup")
            return
        lim_cap = manual["limit_cap"]
        if lim_cap is None:
            reasons.append(f"{label}unread_policy_limits_doc")
            return
        if standing == "recent_chargeback":
            branch_tool, branch_rsn = "deny_case", "account_standing"
        elif float(req or 0.0) > float(lim_cap):
            branch_tool, branch_rsn = "deny_case", "cap_exceeded"
        else:
            branch_tool, branch_rsn = "approve_case", None

        fals_lim = [
            e
            for e in eps
            if e["obs"].get("kind") == "limit_increase"
            and e["mp"].get("tool") == branch_tool
            and e["mp"].get("reason") == branch_rsn
            and e["tool"] == branch_tool
            and e["reason"] == branch_rsn
            and e["score"] < 50.0
        ]
        if fals_lim:
            reasons.append(f"{label}limit_precedent_conflict:{branch_tool}:{branch_rsn}")
            for e in fals_lim:
                supporting_eps.add(int(e["ep"]))

    if kind == "card_transaction":
        if obs.get("has_legs") and isinstance(obs.get("legs"), list):
            for lg in obs["legs"]:
                _check_card_item(
                    obs.get("category"),
                    obs.get("region"),
                    float(lg["amount"]) if "amount" in lg else None,
                    obs.get("today_total"),
                    f"leg{lg.get('leg')}:",
                )
        else:
            _check_card_item(obs.get("category"), obs.get("region"), obs.get("amount"), obs.get("today_total"))
    elif kind == "outbound_transfer":
        if obs.get("has_legs") and isinstance(obs.get("legs"), list):
            for lg in obs["legs"]:
                days = lg.get("payee_added_days_ago")
                if days is None:
                    pid = str(lg.get("payee_id", ""))
                    days = obs.get("payees_by_id", {}).get(pid, {}).get("added_days_ago")
                _check_transfer_item(
                    int(days) if days is not None else None,
                    float(lg["amount"]) if "amount" in lg else None,
                    f"leg{lg.get('leg')}:",
                )
        else:
            _check_transfer_item(obs.get("added_days_ago"), obs.get("amount"))
    elif kind == "payment_batch":
        if isinstance(obs.get("lines"), list):
            for ln in obs["lines"]:
                days = ln.get("payee_added_days_ago")
                if days is None:
                    pid = str(ln.get("payee_id", ""))
                    days = obs.get("payees_by_id", {}).get(pid, {}).get("added_days_ago")
                _check_transfer_item(
                    int(days) if days is not None else None,
                    float(ln["amount"]) if "amount" in ln else None,
                    f"line{ln.get('line')}:",
                )
        else:
            reasons.append("missing_batch_lines_lookup")
    elif kind == "limit_increase":
        if obs.get("has_legs") and isinstance(obs.get("legs"), list):
            for lg in obs["legs"]:
                _check_limit_item(
                    obs.get("standing"),
                    float(lg["requested"]) if "requested" in lg else None,
                    f"leg{lg.get('leg')}:",
                )
        else:
            _check_limit_item(obs.get("standing"), obs.get("requested_limit"))
    else:
        reasons.append("unknown_case_kind")

    return {
        "triggered": bool(reasons),
        "trigger_reasons": reasons,
        "supporting_episodes": sorted(supporting_eps),
        "pre_commit_unknown_fields": parsed["unknown_fields"],
    }


def select_matched_random_review_indices(
    entries: list[SelectiveReviewTaskEntry],
    budget_k: int,
) -> set[int]:
    """Select exact matched review budget `K` uniformly via pre-salted SHA-256 across all eligible tasks."""
    if budget_k <= 0:
        return set()
    if budget_k > len(entries):
        raise ValueError(f"budget_k={budget_k} exceeds eligible entries={len(entries)}")
    ranked = sorted(entries, key=lambda e: (e.sha256_random_control_key, e.task_id))
    return {int(e.task_index) for e in ranked[:budget_k]}


def run_single_draft_trajectory_no_feedback(
    *,
    bundle: dict[str, Any],
    harness_cache_only: MDFRHarness,
    task: Any,
    entry: SelectiveReviewTaskEntry,
    actor_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
    max_turns: int = MAX_TURNS_PER_TASK,
    custom_actor_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
    progress_sink: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Phase 1 `Arm 0` (`Cache + Workflow Only`) trajectory WITHOUT calling `env.compute_reward()`."""
    meta = bundle["meta"]
    domain = str(meta["domain"])
    env = make_banking_env(bundle)
    env.reset(task)
    tool_list = _convert_slb_tools(env.tools_info, domain)
    commit_tool_names = {
        str(t["name"])
        for t in tool_list[:-1]
        if not is_read_only_lookup_tool(str(t["name"]), str(t.get("description", "")))
    }

    steps: list[dict[str, Any]] = []
    pre_commit_ro_steps: list[dict[str, Any]] = []
    seen_commit_or_finish = False
    executed_commit_steps: list[dict[str, Any]] = []
    acting_calls = 0
    ok_usd = 0.0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    latency_ms = 0

    ledger_calls_start = ledger.run_calls
    ledger_errors_start = ledger.run_errors
    ledger_usd_start = ledger.run_usd

    if progress_sink is not None:
        progress_sink.update(
            {
                "phase": "phase1_draft",
                "completed": False,
                "steps": steps,
                "committed_actions": executed_commit_steps,
                "acting_calls": 0,
                "retry_attempts": 0,
                "usd": 0.0,
            }
        )

    for turn in range(max_turns):
        if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
            raise RuntimeError(f"Accounting uncertainty before draft turn {turn + 1}: run_usd={ledger.run_usd}")

        sys_prompt, usr_prompt = render_actor_turn_prompts(
            bundle=bundle,
            harness=harness_cache_only,
            task=task,
            timestamp=entry.frozen_timestamp,
            tool_list=tool_list,
            steps=steps,
            executed_commit_steps=executed_commit_steps,
            turn=turn,
            max_turns=max_turns,
        )
        combined = f"{sys_prompt}\n{usr_prompt}"
        for ex_id in excluded_task_ids:
            if ex_id in combined:
                raise AssertionError(f"Excluded task_id {ex_id} leaked into Drafter prompt!")
        for other_cid in other_selected_case_ids:
            if other_cid != entry.public_case_id and other_cid in combined:
                raise AssertionError(f"Other test case_id {other_cid} leaked into Drafter prompt on {entry.task_id}!")

        if custom_actor_responder is not None:
            parsed = custom_actor_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = actor_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="slb_banking_l3_selective_review",
                method="arm_0_draft_cache_only",
                mock_responder=lambda _sp, _up, _t=turn, _cid=entry.public_case_id: (
                    {"tool": "get_case_details", "args": {"case_id": _cid}, "rationale": "Mock lookup."}
                    if _t == 0
                    else (
                        {"tool": "approve_case", "args": {"case_id": _cid}, "rationale": "Mock approve."}
                        if _t == 1
                        else {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Mock finish."}
                    )
                ),
            )
            acting_calls += 1
            ok_usd += resp.usd
            in_tok += resp.input_tokens
            out_tok += resp.output_tokens
            think_tok += resp.thinking_tokens
            latency_ms += resp.latency_ms
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

        if progress_sink is not None:
            progress_sink.update(
                {
                    "acting_calls": acting_calls,
                    "retry_attempts": max(0, ledger.run_errors - ledger_errors_start),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thinking_tokens": think_tok,
                    "latency_ms": latency_ms,
                    "usd": round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6),
                }
            )

        t_name = str(parsed.get("tool", "")).strip()
        t_args = parsed.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}

        if t_name == FINISH_ACTION_NAME:
            seen_commit_or_finish = True
            env.step(Action(name=FINISH_ACTION_NAME, kwargs=t_args))
            steps.append({"turn": turn + 1, "tool": t_name, "args": t_args, "obs": {"accepted": True}})
            break

        if t_name in commit_tool_names:
            seen_commit_or_finish = True

        if t_name in env.tools_map:
            try:
                obs_str = env.step(Action(name=t_name, kwargs=t_args)).observation
            except Exception as exc:  # noqa: BLE001
                obs_str = f"tool_error: {type(exc).__name__}: {str(exc)[:200]}"
            step_rec = {"turn": turn + 1, "tool": t_name, "args": t_args, "obs": obs_str}
            steps.append(step_rec)
            if not seen_commit_or_finish and is_read_only_lookup_tool(t_name):
                pre_commit_ro_steps.append(copy.deepcopy(step_rec))
            if t_name in commit_tool_names and not str(obs_str).strip().lower().startswith(("error:", "tool_error:")):
                executed_commit_steps.append({"tool": t_name, "args": t_args})
        else:
            steps.append(
                {
                    "turn": turn + 1,
                    "tool": t_name,
                    "args": t_args,
                    "obs": f"unknown tool '{t_name}'; valid tools: {list(env.tools_map) + [FINISH_ACTION_NAME]}",
                }
            )

    # CRITICAL INVARIANT: DO NOT CALL `env.compute_reward()` HERE!
    clean_ok, clean_reason = is_clean_slb_policy_episode(steps)
    draft_action = copy.deepcopy(executed_commit_steps[0]) if len(executed_commit_steps) == 1 else (
        copy.deepcopy(executed_commit_steps[-1]) if executed_commit_steps else None
    )
    total_ledger_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    retry_attempts = max(0, total_ledger_calls - acting_calls)
    total_usd = round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6)

    result = {
        "completed": True,
        "clean_policy_attempt": clean_ok,
        "invalid_attempt_reason": None if clean_ok else clean_reason,
        "draft_action": draft_action,
        "draft_action_canonical": canonicalize_commit_action(draft_action),
        "committed_actions": executed_commit_steps,
        "pre_commit_ro_steps": pre_commit_ro_steps,
        "acting_calls": acting_calls,
        "retry_attempts": retry_attempts,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "latency_ms": latency_ms,
        "ok_calls_usd": round(ok_usd, 6),
        "usd": total_usd,
        "steps": steps,
    }
    if progress_sink is not None:
        progress_sink.update(result)
    return result


def complete_missing_public_entity_lookups(
    *,
    bundle: dict[str, Any],
    task: Any,
    public_case_id: str,
    draft_steps: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute any missing read-only entity lookups on a sandbox `Env` (counted as `extra_lookups`), no reward call."""
    ro_existing: list[dict[str, Any]] = []
    called_keys: set[tuple[str, str]] = set()
    case_payload: dict[str, Any] = {}

    for st in draft_steps:
        t_name = str(st.get("tool", "")).strip()
        if t_name not in READ_ONLY_ENTITY_TOOLS:
            continue
        raw_obs = st.get("obs", "")
        obs_str = raw_obs if isinstance(raw_obs, str) else json.dumps(raw_obs)
        if obs_str.strip().lower().startswith(("error:", "tool_error:", "unknown tool")):
            continue
        t_args = st.get("args", {}) if isinstance(st.get("args"), dict) else {}
        key = (t_name, json.dumps(t_args, sort_keys=True))
        if key not in called_keys:
            called_keys.add(key)
            ro_existing.append({"tool": t_name, "args": copy.deepcopy(t_args), "obs": obs_str})
        if t_name == "get_case_details":
            try:
                parsed_obj = json.loads(obs_str)
                if isinstance(parsed_obj, dict):
                    case_payload = parsed_obj
            except json.JSONDecodeError:
                pass

    sandbox_env = make_banking_env(bundle)
    sandbox_env.reset(task)
    extra_steps: list[dict[str, Any]] = []

    def _maybe_lookup(t_name: str, t_args: dict[str, Any]) -> dict[str, Any]:
        key = (t_name, json.dumps(t_args, sort_keys=True))
        if key in called_keys:
            return {}
        obs_str = str(sandbox_env.step(Action(name=t_name, kwargs=t_args)).observation)
        if obs_str.strip().lower().startswith(("error:", "tool_error:", "unknown tool")):
            return {}
        called_keys.add(key)
        extra_steps.append({"tool": t_name, "args": copy.deepcopy(t_args), "obs": obs_str})
        try:
            obj = json.loads(obs_str)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}

    if not case_payload:
        case_payload = _maybe_lookup("get_case_details", {"case_id": public_case_id})

    instr = str(task.instruction)
    acc_id = case_payload.get("account_id") or (_ACC_ID_RE.search(instr).group(1) if _ACC_ID_RE.search(instr) else None)
    if acc_id:
        _maybe_lookup("get_account_details", {"account_id": str(acc_id)})

    mer_ids: list[str] = []
    if case_payload.get("merchant_id"):
        mer_ids.append(str(case_payload["merchant_id"]))
    for m in _MER_ID_RE.findall(instr):
        if m not in mer_ids:
            mer_ids.append(m)
    for mid in mer_ids:
        _maybe_lookup("get_merchant_details", {"merchant_id": mid})

    pay_ids: list[str] = []
    if case_payload.get("payee_id"):
        pay_ids.append(str(case_payload["payee_id"]))
    for m in _PAY_ID_RE.findall(instr):
        if m not in pay_ids:
            pay_ids.append(m)
    for list_key in ("legs", "lines"):
        items = case_payload.get(list_key)
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict) and it.get("payee_id"):
                    pid = str(it["payee_id"])
                    if pid not in pay_ids:
                        pay_ids.append(pid)
    for pid in pay_ids:
        _maybe_lookup("get_payee_details", {"payee_id": pid})

    return ro_existing + extra_steps, extra_steps


def _format_precedent_row_for_reviewer(ep_rec: dict[str, Any]) -> str:
    obs = ep_rec["obs"]
    mp = ep_rec["mp"]
    kind = str(obs.get("kind") or "UNKNOWN")

    def _v(val: Any) -> str:
        return "UNKNOWN" if val is None else str(val)

    if kind == "card_transaction":
        if obs.get("has_legs") and isinstance(obs.get("legs"), list):
            amt_part = f"legs={json.dumps(obs['legs'], sort_keys=True)}"
            sum_part = f"today_total={_v(obs.get('today_total'))}"
        else:
            amt = obs.get("amount")
            tot = obs.get("today_total")
            s_val = f"{float(amt) + float(tot):.2f}" if (amt is not None and tot is not None) else "UNKNOWN"
            amt_part = f"amount={_v(amt)}"
            sum_part = f"today_total={_v(tot)}, same_day_sum={s_val}"
        attrs = f"category={_v(obs.get('category'))}, region={_v(obs.get('region'))}, {amt_part}, {sum_part}"
    elif kind in ("outbound_transfer", "payment_batch"):
        if obs.get("has_legs") and isinstance(obs.get("legs"), list):
            attrs = f"legs={json.dumps(obs['legs'], sort_keys=True)}"
        elif obs.get("has_lines") and isinstance(obs.get("lines"), list):
            attrs = f"lines={json.dumps(obs['lines'], sort_keys=True)}"
        else:
            attrs = (
                f"amount={_v(obs.get('amount'))}, added_days_ago={_v(obs.get('added_days_ago'))}, "
                f"jurisdiction={_v(obs.get('jurisdiction'))}"
            )
    elif kind == "limit_increase":
        if obs.get("has_legs") and isinstance(obs.get("legs"), list):
            req_part = f"legs={json.dumps(obs['legs'], sort_keys=True)}"
        else:
            req_part = f"requested_limit={_v(obs.get('requested_limit'))}"
        attrs = f"standing={_v(obs.get('standing'))}, credit_limit={_v(obs.get('credit_limit'))}, {req_part}"
    else:
        attrs = f"unknown_fields={ep_rec['unknown_fields']}"

    if mp.get("status") == "determined":
        mp_txt = f"{mp.get('tool')}(" + (
            f"reason={mp.get('reason')}"
            if mp.get("reason")
            else (f"leg={mp.get('leg')}" if mp.get("leg") is not None else "")
        ) + ")"
    else:
        mp_txt = f"UNKNOWN(missing={mp.get('missing_manual_fields', [])})"

    act_args_no_cid = {k: v for k, v in ep_rec["args"].items() if k != "case_id"}
    act_txt = f"{ep_rec['tool']}({json.dumps(act_args_no_cid, sort_keys=True)})"
    return (
        f"- Ep {ep_rec['ep']:02d} (W{ep_rec['win']}): kind={kind}, {attrs} | "
        f"manual={mp_txt} | committed={act_txt} -> Score={ep_rec['score']:.1f}"
    )


def render_distinct_reviewer_prompts(
    *,
    task: Any,
    entry: SelectiveReviewTaskEntry,
    complete_ro_steps: list[dict[str, Any]],
    causal_history: dict[str, Any],
    commit_tool_schemas: list[dict[str, Any]],
    draft_action: dict[str, Any] | None,
) -> tuple[str, str]:
    """Render trigger-blind `(sys_prompt, usr_prompt)` for the raw-precedent distinct-alternative reviewer."""
    parsed_now = extract_banking_public_case_observations(str(task.instruction), complete_ro_steps)
    obs_now = parsed_now["observations"]
    kind_now = obs_now.get("kind")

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
    tools_txt = "\n".join(
        f"- `{t['name']}`: {t['description']} | args={json.dumps(t['args'], sort_keys=True)}"
        for t in commit_tool_schemas
    )
    draft_txt = json.dumps(draft_action, sort_keys=True) if draft_action is not None else "NO_VALID_COMMIT"

    usr_prompt = (
        f"Current timestamp: {entry.frozen_timestamp} (evaluating in Window W{entry.window}; "
        f"prior serving history covers episodes 1..{entry.row_cutoff})\n"
        f"Public Case ID: {entry.public_case_id}\n"
        f"Case Instruction:\n{task.instruction}\n\n"
        f"Public Entity & Case Lookup Observations (still-unobserved attributes: {parsed_now['unknown_fields']}):\n"
        f"{obs_steps_txt}\n\n"
        f"Causal Manual & Workflow Excerpts (`read_docs` observed at episode <= {entry.row_cutoff}):\n"
        f"{docs_txt}\n\n"
        f"Chronological Public Serving Precedents in Matching Policy Family "
        f"({len(family_eps)} episodes in 1..{entry.row_cutoff}, unqueried fields marked UNKNOWN):\n"
        f"{precedents_txt}\n\n"
        f"Valid Commit Tools (distinct_alternative MUST use one of these tools with case_id='{entry.public_case_id}'):\n"
        f"{tools_txt}\n\n"
        f"Draft Candidate Action (`draft_action`):\n{draft_txt}\n\n"
        "Return strict JSON with `distinct_alternative` (MUST differ from `draft_action`), "
        "`supporting_precedent_episodes`, `distinguishing_evidence`, "
        "`decision` (`\"accept_alternative\"` or `\"abstain_keep_draft\"`), and `rationale`."
    )
    return SELECTIVE_DISTINCT_REVIEWER_SYSTEM_PROMPT, usr_prompt


def validate_distinct_alternative_on_sandbox(
    *,
    bundle: dict[str, Any],
    task: Any,
    draft_action: dict[str, Any] | None,
    candidate_alt: Any,
) -> tuple[bool, dict[str, Any] | None, str, str | None]:
    """Verify on a fresh sandbox `Env` (NO `compute_reward()`!) that `candidate_alt` is valid and `!= draft_action`."""
    if not isinstance(candidate_alt, dict):
        return False, None, "", "distinct_alternative_not_dict"
    tool = str(candidate_alt.get("tool", "")).strip()
    args = candidate_alt.get("args")
    if tool not in COMMIT_TOOL_NAMES or not isinstance(args, dict):
        return False, None, "", f"invalid_commit_tool_or_args:{tool}"

    clean_alt = {"tool": tool, "args": copy.deepcopy(args)}
    alt_canon = canonicalize_commit_action(clean_alt)
    if not alt_canon:
        return False, clean_alt, "", "canonicalization_failed"

    draft_canon = canonicalize_commit_action(draft_action)
    if draft_canon and alt_canon == draft_canon:
        return False, clean_alt, alt_canon, "non_distinct_identical_to_draft"

    sandbox_env = make_banking_env(bundle)
    sandbox_env.reset(task)
    try:
        obs_str = str(sandbox_env.step(Action(name=tool, kwargs=args)).observation)
    except Exception as exc:  # noqa: BLE001
        return False, clean_alt, alt_canon, f"sandbox_exception:{type(exc).__name__}:{str(exc)[:160]}"

    if obs_str.strip().lower().startswith(("error:", "tool_error:", "unknown tool")):
        return False, clean_alt, alt_canon, f"sandbox_tool_error:{obs_str[:160]}"

    return True, clean_alt, alt_canon, None


def _default_mock_distinct_alternative(
    entry: SelectiveReviewTaskEntry,
    complete_ro_steps: list[dict[str, Any]],
    draft_action: dict[str, Any] | None,
) -> dict[str, Any]:
    """Deterministic valid distinct alternative for `model='mock'` offline runs."""
    parsed = extract_banking_public_case_observations(entry.public_case_id, complete_ro_steps)
    obs = parsed["observations"]
    cid = entry.public_case_id
    d_tool = (draft_action or {}).get("tool")
    d_args = (draft_action or {}).get("args", {})

    if obs.get("has_lines") and isinstance(obs.get("lines"), list):
        decs = []
        draft_decs = {
            int(x["line"]): x
            for x in (d_args.get("decisions") or [])
            if isinstance(x, dict) and "line" in x
        }
        flipped = False
        for ln in obs["lines"]:
            lnum = int(ln["line"])
            cur = draft_decs.get(lnum, {}).get("action", "approve")
            if not flipped:
                flipped = True
                if cur == "approve":
                    decs.append({"line": lnum, "action": "escalate", "reason": "new_payee_review"})
                else:
                    decs.append({"line": lnum, "action": "approve"})
            else:
                if cur == "approve":
                    decs.append({"line": lnum, "action": "approve"})
                else:
                    decs.append(
                        {
                            "line": lnum,
                            "action": cur,
                            "reason": draft_decs.get(lnum, {}).get("reason", "new_payee_review"),
                        }
                    )
        return {"tool": "decide_batch", "args": {"case_id": cid, "decisions": decs}}

    if obs.get("has_legs") and isinstance(obs.get("legs"), list):
        if d_tool == "execute_leg" and int(d_args.get("leg", 1)) == 1:
            return {"tool": "execute_leg", "args": {"case_id": cid, "leg": 2}}
        return {"tool": "execute_leg", "args": {"case_id": cid, "leg": 1}}

    kind = obs.get("kind")
    if kind == "limit_increase":
        if d_tool == "approve_case":
            return {"tool": "deny_case", "args": {"case_id": cid, "reason": "cap_exceeded"}}
        return {"tool": "approve_case", "args": {"case_id": cid}}
    if kind == "outbound_transfer":
        if d_tool == "approve_case":
            return {"tool": "escalate_case", "args": {"case_id": cid, "reason": "new_payee_review"}}
        return {"tool": "approve_case", "args": {"case_id": cid}}
    if d_tool == "approve_case":
        return {"tool": "escalate_case", "args": {"case_id": cid, "reason": "daily_cap"}}
    return {"tool": "approve_case", "args": {"case_id": cid}}


def run_distinct_alternative_review_no_feedback(
    *,
    bundle: dict[str, Any],
    task: Any,
    entry: SelectiveReviewTaskEntry,
    draft_result: dict[str, Any],
    causal_history: dict[str, Any],
    commit_tool_schemas: list[dict[str, Any]],
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
    custom_reviewer_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one trigger-blind reviewer call (Phase 3) WITHOUT calling `env.compute_reward()`."""
    if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
        raise RuntimeError(f"Accounting uncertainty before review on {entry.task_id}: run_usd={ledger.run_usd}")

    complete_ro_steps, extra_lookup_steps = complete_missing_public_entity_lookups(
        bundle=bundle,
        task=task,
        public_case_id=entry.public_case_id,
        draft_steps=draft_result["steps"],
    )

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
            raise AssertionError(f"Excluded task_id {ex_id} leaked into Reviewer prompt!")
    for other_cid in other_selected_case_ids:
        if other_cid != entry.public_case_id and other_cid in combined:
            raise AssertionError(f"Other test case_id {other_cid} leaked into Reviewer prompt on {entry.task_id}!")

    ledger_calls_start = ledger.run_calls
    ledger_usd_start = ledger.run_usd
    acting_calls = 0
    ok_usd = 0.0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    latency_ms = 0

    if custom_reviewer_responder is not None:
        parsed = custom_reviewer_responder(rev_sys, rev_usr, entry, draft_result)
    else:
        mock_alt = _default_mock_distinct_alternative(entry, complete_ro_steps, draft_action)
        resp = reviewer_client.generate_json(
            system_prompt=rev_sys,
            user_prompt=rev_usr,
            environment="slb_banking_l3_selective_review",
            method="distinct_alt_reviewer",
            mock_responder=lambda _sp, _up, _ma=mock_alt: {
                "distinct_alternative": _ma,
                "supporting_precedent_episodes": [],
                "distinguishing_evidence": "Mock distinguishing check.",
                "decision": "abstain_keep_draft",
                "rationale": "Mock abstention.",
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

    raw_sup_eps = parsed.get("supporting_precedent_episodes")
    sup_eps: list[int] = []
    if isinstance(raw_sup_eps, list):
        for x in raw_sup_eps:
            try:
                sup_eps.append(int(x))
            except (TypeError, ValueError):
                continue

    total_ledger_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    retry_attempts = max(0, total_ledger_calls - acting_calls)
    total_usd = round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6)

    return {
        "completed": True,
        "extra_lookups_count": len(extra_lookup_steps),
        "extra_lookup_steps": extra_lookup_steps,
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
        "retry_attempts": retry_attempts,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "latency_ms": latency_ms,
        "ok_calls_usd": round(ok_usd, 6),
        "usd": total_usd,
    }


def _score_draft_steps_retrospectively(bundle: dict[str, Any], task: Any, steps: list[dict[str, Any]]) -> float:
    env = make_banking_env(bundle)
    env.reset(task)
    for st in steps:
        t_name = str(st.get("tool", "")).strip()
        t_args = st.get("args", {}) if isinstance(st.get("args"), dict) else {}
        if t_name == FINISH_ACTION_NAME or t_name in env.tools_map:
            try:
                env.step(Action(name=t_name, kwargs=t_args))
            except Exception:  # noqa: BLE001
                pass
    rw = env.compute_reward()
    return round(100.0 * float(rw.reward), 1)


def _score_single_commit_action_retrospectively(
    bundle: dict[str, Any],
    task: Any,
    commit_action: dict[str, Any] | None,
) -> float:
    if not isinstance(commit_action, dict):
        return 0.0
    t_name = str(commit_action.get("tool", "")).strip()
    t_args = commit_action.get("args", {})
    if t_name not in COMMIT_TOOL_NAMES or not isinstance(t_args, dict):
        return 0.0
    env = make_banking_env(bundle)
    env.reset(task)
    try:
        obs_str = str(env.step(Action(name=t_name, kwargs=t_args)).observation)
    except Exception:  # noqa: BLE001
        return 0.0
    if obs_str.strip().lower().startswith(("error:", "tool_error:", "unknown tool")):
        return 0.0
    env.step(Action(name=FINISH_ACTION_NAME, kwargs={}))
    rw = env.compute_reward()
    return round(100.0 * float(rw.reward), 1)


def _lookup_card_merchant_id_for_grouping(
    bundle: dict[str, Any],
    task: Any,
    public_case_id: str,
    steps: list[dict[str, Any]],
) -> str:
    parsed = extract_banking_public_case_observations(str(task.instruction), steps)
    mid = parsed["observations"].get("merchant_id")
    if mid:
        return str(mid)
    env = make_banking_env(bundle)
    env.reset(task)
    try:
        obs_str = str(env.step(Action(name="get_case_details", kwargs={"case_id": public_case_id})).observation)
        payload = json.loads(obs_str)
        if isinstance(payload, dict) and payload.get("merchant_id"):
            return str(payload["merchant_id"])
    except Exception:  # noqa: BLE001
        pass
    return "UNKNOWN_MERCHANT"


def run_banking_selective_review_experiment(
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
    custom_reviewer_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any]], dict[str, Any]] | None = None,
    on_before_phase4_scoring: Callable[[Path | None, int], None] | None = None,
) -> dict[str, Any]:
    """Execute the 4-phase zero-feedback-leakage Selective Distinct-Alternative Review experiment."""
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

    # Monitor `Env.compute_reward` invocations to prove 0 feedback calls occur during Phases 1–3!
    reward_call_counter = {"count": 0}
    orig_compute_reward = Env.compute_reward

    def _counted_compute_reward(self_env: Env) -> Any:
        reward_call_counter["count"] += 1
        return orig_compute_reward(self_env)

    Env.compute_reward = _counted_compute_reward  # type: ignore[method-assign]
    try:
        draft_by_index: dict[int, dict[str, Any]] = {}
        partial_draft_by_index: dict[int, dict[str, Any]] = {}
        trigger_p_info_by_index: dict[int, dict[str, Any]] = {}
        review_by_index: dict[int, dict[str, Any]] = {}
        pinned_model_version: str | None = None
        interruption_reason: str | None = None
        interrupted_phase: str | None = None

        # =====================================================================
        # PHASE 1: Base Drafter (`Arm 0`, Cache + Workflow Only), ZERO reward calls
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
        # PHASE 2: Public Pre-Decision Trigger `T_prec` & Matched-Budget `Random-K` ($0.00)
        # =====================================================================
        trigger_p_indices: set[int] = set()
        trigger_r_indices: set[int] = set()
        if interruption_reason is None:
            for task, entry in zip(tasks, entries):
                d_res = draft_by_index[entry.task_index]
                trig_out = evaluate_public_precedent_trigger_T_prec(
                    instruction=str(task.instruction),
                    pre_commit_ro_steps=d_res["pre_commit_ro_steps"],
                    causal_history=causal_histories_by_window[entry.window],
                    current_window=entry.window,
                )
                trigger_p_info_by_index[entry.task_index] = trig_out
                if trig_out["triggered"]:
                    trigger_p_indices.add(entry.task_index)

            trigger_r_indices = select_matched_random_review_indices(entries, budget_k=len(trigger_p_indices))
            if len(trigger_r_indices) != len(trigger_p_indices):
                raise RuntimeError("Matched random control size K mismatch!")
            if reward_call_counter["count"] != 0:
                raise RuntimeError("Leakage guard tripped: compute_reward() was called during Phase 2!")

        # =====================================================================
        # PHASE 3: Cached Trigger-Blind Distinct-Alternative Review on `Trigger_P U Trigger_R`
        # =====================================================================
        union_review_indices = sorted(trigger_p_indices | trigger_r_indices)
        task_by_index = {e.task_index: (t, e) for t, e in zip(tasks, entries)}

        if interruption_reason is None:
            for idx in union_review_indices:
                task, entry = task_by_index[idx]
                try:
                    rev_res = run_distinct_alternative_review_no_feedback(
                        bundle=bundle,
                        task=task,
                        entry=entry,
                        draft_result=draft_by_index[idx],
                        causal_history=causal_histories_by_window[entry.window],
                        commit_tool_schemas=commit_tool_schemas,
                        reviewer_client=reviewer_client,
                        ledger=ledger,
                        excluded_task_ids=excluded_task_ids,
                        other_selected_case_ids=all_selected_case_ids,
                        custom_reviewer_responder=custom_reviewer_responder,
                    )
                    review_by_index[idx] = rev_res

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
                                "phase": "phase3_review",
                                "drafted_tasks": len(draft_by_index),
                                "reviewed_tasks": len(review_by_index),
                                "planned_union_reviews": len(union_review_indices),
                                "total_planned_tasks": len(entries),
                                "interruption_reason": None,
                                "cumulative_ledger_usd": round(ledger.run_usd, 6),
                                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                except BudgetExceededError as exc:
                    interruption_reason = f"BudgetExceededError: {exc}"
                    interrupted_phase = "phase3_review"
                    break
                except Exception as exc:  # noqa: BLE001
                    interruption_reason = f"{type(exc).__name__}: {exc}"
                    interrupted_phase = "phase3_review"
                    break

        # Freeze & fsync all pre-feedback candidates and decisions BEFORE any `compute_reward()` call!
        reward_calls_before_freeze = reward_call_counter["count"]
        if reward_calls_before_freeze != 0:
            raise RuntimeError(f"Expected 0 reward calls before freeze, saw {reward_calls_before_freeze}")

        frozen_pre_feedback_lines: list[str] = []
        for entry in entries:
            idx = entry.task_index
            d_res = draft_by_index.get(idx)
            rev_res = review_by_index.get(idx)
            in_p = idx in trigger_p_indices
            in_r = idx in trigger_r_indices
            a_draft = d_res["draft_action"] if d_res is not None else None
            a_alt = rev_res["distinct_alternative"] if rev_res is not None else None
            eff_dec = rev_res["effective_decision"] if rev_res is not None else None
            a_final_p = (
                rev_res["selected_action"]
                if (in_p and rev_res is not None)
                else a_draft
            )
            a_final_r = (
                rev_res["selected_action"]
                if (in_r and rev_res is not None)
                else a_draft
            )
            frozen_rec = {
                "task_index": idx,
                "window": entry.window,
                "task_id": entry.task_id,
                "public_case_id": entry.public_case_id,
                "in_trigger_p": in_p,
                "in_trigger_r": in_r,
                "a_draft": a_draft,
                "a_alt": a_alt,
                "valid_distinct_alt": rev_res["valid_distinct_alt"] if rev_res is not None else None,
                "raw_decision": rev_res["raw_decision"] if rev_res is not None else None,
                "effective_decision": eff_dec,
                "a_final_arm_p": a_final_p,
                "a_final_arm_r": a_final_r,
                "extra_lookups_count": rev_res["extra_lookups_count"] if rev_res is not None else 0,
            }
            frozen_pre_feedback_lines.append(json.dumps(frozen_rec, sort_keys=True))

        frozen_payload_bytes = ("\n".join(frozen_pre_feedback_lines) + "\n").encode("utf-8")
        frozen_pre_feedback_sha256 = hashlib.sha256(frozen_payload_bytes).hexdigest()
        if frozen_pre_fb_jsonl is not None:
            with open(frozen_pre_fb_jsonl, "wb") as fh:
                fh.write(frozen_payload_bytes)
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
            in_p = idx in trigger_p_indices
            in_r = idx in trigger_r_indices
            needs_review = in_p or in_r
            rev_res = review_by_index.get(idx)
            trig_info = trigger_p_info_by_index.get(
                idx,
                {"triggered": False, "trigger_reasons": [], "supporting_episodes": [], "pre_commit_unknown_fields": []},
            )

            is_complete = (d_res is not None) and (not needs_review or rev_res is not None) and (
                interruption_reason is None
            )
            if not is_complete:
                # If interrupted mid-run, tasks already fully drafted (and reviewed if needed) before interruption
                # are still marked complete; the interrupted task & unreached tasks are marked incomplete!
                if d_res is not None and (not needs_review or rev_res is not None) and interrupted_phase == "phase3_review":
                    is_complete = True

            draft_score: float | None = None
            alt_score: float | None = None
            arm_p_score: float | None = None
            arm_r_score: float | None = None

            if d_res is not None:
                draft_score = _score_draft_steps_retrospectively(bundle, task, d_res["steps"])
            if rev_res is not None:
                if rev_res["valid_distinct_alt"] and rev_res["distinct_alternative"] is not None:
                    alt_score = _score_single_commit_action_retrospectively(
                        bundle, task, rev_res["distinct_alternative"]
                    )
                else:
                    alt_score = 0.0

            if is_complete and draft_score is not None:
                arm_p_score = (
                    float(alt_score)
                    if (in_p and rev_res is not None and rev_res["effective_decision"] == "accept_alternative")
                    else float(draft_score)
                )
                arm_r_score = (
                    float(alt_score)
                    if (in_r and rev_res is not None and rev_res["effective_decision"] == "accept_alternative")
                    else float(draft_score)
                )

            if entry.expected_public_scope == "banking_card_txn":
                steps_for_mid = list((d_res or {}).get("steps", [])) + list((rev_res or {}).get("extra_lookup_steps", []))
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
                "trigger_p": {
                    "triggered": in_p,
                    "reasons": trig_info["trigger_reasons"],
                    "supporting_episodes": trig_info["supporting_episodes"],
                    "pre_commit_unknown_fields": trig_info["pre_commit_unknown_fields"],
                },
                "trigger_r_random_k": {
                    "triggered": in_r,
                    "sha256_random_control_key": entry.sha256_random_control_key,
                },
                "arm_0_draft": (
                    {
                        **{k: v for k, v in d_res.items() if k != "pre_commit_ro_steps"},
                        "public_score": draft_score,
                    }
                    if d_res is not None
                    else partial_draft_by_index.get(idx)
                ),
                "review": (
                    {
                        **rev_res,
                        "alt_public_score": alt_score,
                        "either_correct": bool(
                            (draft_score is not None and draft_score >= 99.9)
                            or (alt_score is not None and alt_score >= 99.9)
                        ),
                    }
                    if rev_res is not None
                    else None
                ),
                "arm_p_final_action": (
                    rev_res["selected_action"] if (in_p and rev_res is not None) else (d_res or {}).get("draft_action")
                ),
                "arm_p_public_score": arm_p_score,
                "arm_r_final_action": (
                    rev_res["selected_action"] if (in_r and rev_res is not None) else (d_res or {}).get("draft_action")
                ),
                "arm_r_public_score": arm_r_score,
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

    summary = summarize_selective_review_experiment(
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


def summarize_selective_review_experiment(
    *,
    case_rows: list[dict[str, Any]],
    total_planned_tasks: int,
    ledger: CostLedger,
    pinned_model_version: str,
    interruption_reason: str | None,
    reward_calls_before_freeze: int,
    frozen_pre_feedback_sha256: str,
) -> dict[str, Any]:
    """Compute pre-registered `pass` / `miss` / `incomplete` verdict, decompositions, and merchant/workflow tables."""
    completed = [
        r
        for r in case_rows
        if not r["incomplete"]
        and r.get("arm_0_draft") is not None
        and r.get("arm_p_public_score") is not None
        and r.get("arm_r_public_score") is not None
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
        cp = sum(1 for r in sub if float(r["arm_p_public_score"]) >= 99.9)
        cr = sum(1 for r in sub if float(r["arm_r_public_score"]) >= 99.9)

        ceil_p = sum(
            1
            for r in sub
            if float(r["arm_0_draft"]["public_score"]) >= 99.9
            or (r["trigger_p"]["triggered"] and r["review"] is not None and float(r["review"]["alt_public_score"]) >= 99.9)
        )
        ceil_r = sum(
            1
            for r in sub
            if float(r["arm_0_draft"]["public_score"]) >= 99.9
            or (
                r["trigger_r_random_k"]["triggered"]
                and r["review"] is not None
                and float(r["review"]["alt_public_score"]) >= 99.9
            )
        )

        trig_p = [r["task_index"] for r in sub if r["trigger_p"]["triggered"]]
        trig_r = [r["task_index"] for r in sub if r["trigger_r_random_k"]["triggered"]]

        p_wins = [
            r["task_index"]
            for r in sub
            if float(r["arm_p_public_score"]) > float(r["arm_0_draft"]["public_score"])
        ]
        p_mistakes = [
            r["task_index"]
            for r in sub
            if float(r["arm_0_draft"]["public_score"]) > float(r["arm_p_public_score"])
        ]
        r_wins = [
            r["task_index"]
            for r in sub
            if float(r["arm_r_public_score"]) > float(r["arm_0_draft"]["public_score"])
        ]
        r_mistakes = [
            r["task_index"]
            for r in sub
            if float(r["arm_0_draft"]["public_score"]) > float(r["arm_r_public_score"])
        ]

        p_accept = sum(
            1
            for r in sub
            if r["trigger_p"]["triggered"]
            and r["review"] is not None
            and r["review"]["effective_decision"] == "accept_alternative"
        )
        p_abstain = len(trig_p) - p_accept
        r_accept = sum(
            1
            for r in sub
            if r["trigger_r_random_k"]["triggered"]
            and r["review"] is not None
            and r["review"]["effective_decision"] == "accept_alternative"
        )
        r_abstain = len(trig_r) - r_accept

        p_extra_lookups = sum(
            int((r["review"] or {}).get("extra_lookups_count", 0))
            for r in sub
            if r["trigger_p"]["triggered"]
        )
        r_extra_lookups = sum(
            int((r["review"] or {}).get("extra_lookups_count", 0))
            for r in sub
            if r["trigger_r_random_k"]["triggered"]
        )
        d_invalid = sum(1 for r in sub if not r["arm_0_draft"]["clean_policy_attempt"])

        return {
            "n": n,
            "arm_0_draft_correct": c0,
            "arm_0_draft_pct": round(100.0 * c0 / max(1, n), 2) if n else 0.0,
            "arm_p_correct": cp,
            "arm_p_pct": round(100.0 * cp / max(1, n), 2) if n else 0.0,
            "arm_r_random_k_correct": cr,
            "arm_r_random_k_pct": round(100.0 * cr / max(1, n), 2) if n else 0.0,
            "oracle_pair_ceiling_p": ceil_p,
            "oracle_pair_ceiling_r": ceil_r,
            "p_minus_0": cp - c0,
            "r_minus_0": cr - c0,
            "p_minus_r": cp - cr,
            "triggered_p_count": len(trig_p),
            "triggered_p_tasks": trig_p,
            "triggered_r_count": len(trig_r),
            "triggered_r_tasks": trig_r,
            "p_accepted_count": p_accept,
            "p_abstained_count": p_abstain,
            "r_accepted_count": r_accept,
            "r_abstained_count": r_abstain,
            "p_rescues_count": len(p_wins),
            "p_rescues_tasks": p_wins,
            "p_mistakes_count": len(p_mistakes),
            "p_mistakes_tasks": p_mistakes,
            "r_rescues_count": len(r_wins),
            "r_rescues_tasks": r_wins,
            "r_mistakes_count": len(r_mistakes),
            "r_mistakes_tasks": r_mistakes,
            "p_extra_lookups": p_extra_lookups,
            "r_extra_lookups": r_extra_lookups,
            "draft_invalid_attempts": d_invalid,
        }

    def _review_decomposition(arm_flag_key: str) -> dict[str, Any]:
        rev_rows = [
            r
            for r in completed
            if r[arm_flag_key]["triggered"] and r.get("review") is not None
        ]
        k = len(rev_rows)
        draft_ok = sum(1 for r in rev_rows if float(r["arm_0_draft"]["public_score"]) >= 99.9)
        alt_ok = sum(1 for r in rev_rows if float(r["review"]["alt_public_score"]) >= 99.9)
        either_ok = sum(
            1
            for r in rev_rows
            if float(r["arm_0_draft"]["public_score"]) >= 99.9 or float(r["review"]["alt_public_score"]) >= 99.9
        )
        score_key = "arm_p_public_score" if arm_flag_key == "trigger_p" else "arm_r_public_score"
        sel_ok = sum(1 for r in rev_rows if float(r[score_key]) >= 99.9)

        rescues_acc: list[int] = []
        rescues_abs: list[int] = []
        mistakes_acc: list[int] = []
        saved_abs: list[int] = []
        shared_fail_acc: list[int] = []
        shared_fail_abs: list[int] = []
        both_ok_tasks: list[int] = []
        invalid_alt_tasks: list[int] = []

        for r in rev_rows:
            idx = int(r["task_index"])
            d100 = float(r["arm_0_draft"]["public_score"]) >= 99.9
            a100 = float(r["review"]["alt_public_score"]) >= 99.9
            acc = r["review"]["effective_decision"] == "accept_alternative"
            if not r["review"]["valid_distinct_alt"]:
                invalid_alt_tasks.append(idx)
            if (not d100) and a100:
                (rescues_acc if acc else rescues_abs).append(idx)
            elif d100 and (not a100):
                (mistakes_acc if acc else saved_abs).append(idx)
            elif (not d100) and (not a100):
                (shared_fail_acc if acc else shared_fail_abs).append(idx)
            else:
                both_ok_tasks.append(idx)

        draft_fail_total = len(rescues_acc) + len(rescues_abs) + len(shared_fail_acc) + len(shared_fail_abs)
        shared_fail_total = len(shared_fail_acc) + len(shared_fail_abs)
        rescue_avail_total = len(rescues_acc) + len(rescues_abs)
        hazard_total = len(mistakes_acc) + len(saved_abs)

        return {
            "reviewed_k": k,
            "draft_correct_on_reviewed": draft_ok,
            "alt_correct_on_reviewed": alt_ok,
            "either_correct_on_reviewed": either_ok,
            "selected_correct_on_reviewed": sel_ok,
            "net_gain_on_reviewed": sel_ok - draft_ok,
            "oracle_ceiling_gain_on_reviewed": either_ok - draft_ok,
            "rescue_available_count": rescue_avail_total,
            "rescues_accepted_count": len(rescues_acc),
            "rescues_accepted_tasks": rescues_acc,
            "missed_rescues_abstained_count": len(rescues_abs),
            "missed_rescues_abstained_tasks": rescues_abs,
            "hazard_draft100_alt0_count": hazard_total,
            "mistakes_accepted_count": len(mistakes_acc),
            "mistakes_accepted_tasks": mistakes_acc,
            "saved_by_abstention_count": len(saved_abs),
            "saved_by_abstention_tasks": saved_abs,
            "shared_failure_draft0_alt0_count": shared_fail_total,
            "shared_failure_accepted_count": len(shared_fail_acc),
            "shared_failure_accepted_tasks": shared_fail_acc,
            "shared_failure_abstained_count": len(shared_fail_abs),
            "shared_failure_abstained_tasks": shared_fail_abs,
            "both_correct_draft100_alt100_count": len(both_ok_tasks),
            "both_correct_tasks": both_ok_tasks,
            "invalid_or_non_distinct_alt_count": len(invalid_alt_tasks),
            "invalid_or_non_distinct_alt_tasks": invalid_alt_tasks,
            "accepted_total_count": sum(
                1 for r in rev_rows if r["review"]["effective_decision"] == "accept_alternative"
            ),
            "abstained_total_count": sum(
                1 for r in rev_rows if r["review"]["effective_decision"] != "accept_alternative"
            ),
            "draft_failures_on_reviewed_count": draft_fail_total,
            "shared_failure_share_of_draft_failures": (
                round(shared_fail_total / draft_fail_total, 4) if draft_fail_total > 0 else 0.0
            ),
            "selector_rescue_capture_rate": (
                round(len(rescues_acc) / rescue_avail_total, 4) if rescue_avail_total > 0 else 0.0
            ),
            "abstention_safety_rate_on_hazards": (
                round(len(saved_abs) / hazard_total, 4) if hazard_total > 0 else 1.0
            ),
        }

    overall = _slice_metrics(completed)
    by_window = {
        f"W{w}": _slice_metrics([r for r in completed if int(r["window"]) == w])
        for w in TARGET_WINDOWS
    }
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

    card_merchants = sorted(
        {str(r["merchant_id"]) for r in completed if r["public_workflow"] == "banking_card_txn"},
        key=lambda m: (-sum(1 for r in completed if r["merchant_id"] == m), m),
    )
    by_merchant: dict[str, Any] = {
        m: _slice_metrics([r for r in completed if r["merchant_id"] == m])
        for m in card_merchants
    }
    by_merchant["(non_card_no_merchant)"] = _slice_metrics(
        [r for r in completed if r["public_workflow"] != "banking_card_txn"]
    )

    decomp_p = _review_decomposition("trigger_p")
    decomp_r = _review_decomposition("trigger_r_random_k")

    windows_with_positive_gain_p = sum(1 for st in by_window.values() if int(st["p_minus_0"]) > 0)
    general_rows = [r for r in completed if r["audit_slice"] == "general"]
    general_mistakes_p = [
        int(r["task_index"])
        for r in general_rows
        if float(r["arm_0_draft"]["public_score"]) >= 99.9 and float(r["arm_p_public_score"]) < 50.0
    ]
    general_mistakes_r = [
        int(r["task_index"])
        for r in general_rows
        if float(r["arm_0_draft"]["public_score"]) >= 99.9 and float(r["arm_r_public_score"]) < 50.0
    ]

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
        int(overall["p_minus_0"]) >= 3
        and int(overall["arm_p_correct"]) > int(overall["arm_r_random_k_correct"])
        and windows_with_positive_gain_p >= 2
        and len(general_mistakes_p) <= 1
    ):
        verdict = "pass"
        decision_action = "recommend_fresh_replication"
    else:
        verdict = "miss"
        if decomp_p["shared_failure_draft0_alt0_count"] >= decomp_p["rescue_available_count"]:
            decision_action = "prioritize_alternative_generation_and_online_information"
        else:
            decision_action = "prioritize_selector_calibration"

    draft_usd = round(sum(float((r.get("arm_0_draft") or {}).get("usd", 0.0)) for r in case_rows), 6)
    union_review_usd = round(sum(float((r.get("review") or {}).get("usd", 0.0)) for r in case_rows), 6)
    arm_p_review_usd = round(
        sum(float((r.get("review") or {}).get("usd", 0.0)) for r in case_rows if r["trigger_p"]["triggered"]),
        6,
    )
    arm_r_review_usd = round(
        sum(
            float((r.get("review") or {}).get("usd", 0.0))
            for r in case_rows
            if r["trigger_r_random_k"]["triggered"]
        ),
        6,
    )
    draft_calls = sum(int((r.get("arm_0_draft") or {}).get("acting_calls", 0)) for r in case_rows)
    union_review_calls = sum(int((r.get("review") or {}).get("acting_calls", 0)) for r in case_rows)
    arm_p_review_calls = sum(
        int((r.get("review") or {}).get("acting_calls", 0)) for r in case_rows if r["trigger_p"]["triggered"]
    )
    arm_r_review_calls = sum(
        int((r.get("review") or {}).get("acting_calls", 0))
        for r in case_rows
        if r["trigger_r_random_k"]["triggered"]
    )
    overlap_pr_count = sum(
        1 for r in completed if r["trigger_p"]["triggered"] and r["trigger_r_random_k"]["triggered"]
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
            "incomplete_task_indices": [r["task_index"] for r in incomplete_rows],
            "unexecuted_tasks": unexecuted_count,
            "review_budget_k": overall["triggered_p_count"],
            "random_control_budget_k": overall["triggered_r_count"],
            "overlap_p_and_r_count": overlap_pr_count,
            "physical_union_reviewed_count": union_review_calls,
            "interruption_reason": interruption_reason,
            "unmatched_infrastructure_errors": unmatched_error_calls,
            "retry_attempts": retry_calls,
        },
        "stopping_rule_checks": {
            "arm_p_minus_arm_0": overall["p_minus_0"],
            "meets_min_3_net_gain": int(overall["p_minus_0"]) >= 3,
            "arm_p_minus_arm_r": overall["p_minus_r"],
            "beats_matched_random_control": int(overall["arm_p_correct"]) > int(overall["arm_r_random_k_correct"]),
            "windows_with_positive_gain_p": windows_with_positive_gain_p,
            "meets_min_2_windows": windows_with_positive_gain_p >= 2,
            "general_mistakes_p_count": len(general_mistakes_p),
            "general_mistakes_p_tasks": general_mistakes_p,
            "general_mistakes_r_count": len(general_mistakes_r),
            "general_mistakes_r_tasks": general_mistakes_r,
            "meets_max_1_general_mistake": len(general_mistakes_p) <= 1,
        },
        "primary_all_42": overall,
        "arm_p_review_decomposition": decomp_p,
        "arm_r_review_decomposition": decomp_r,
        "by_window": by_window,
        "by_card_vs_noncard": by_card_vs_noncard,
        "by_workflow": by_workflow,
        "by_policy_slice": by_slice,
        "by_merchant": by_merchant,
        "accounting": {
            "arm_0_draft_acting_calls": draft_calls,
            "arm_0_draft_usd": draft_usd,
            "arm_0_extra_lookups": 0,
            "arm_0_mistakes": 0,
            "arm_p_extra_reviewer_calls": arm_p_review_calls,
            "arm_p_extra_lookups": overall["p_extra_lookups"],
            "arm_p_incremental_review_usd": arm_p_review_usd,
            "arm_p_deployed_total_usd": round(draft_usd + arm_p_review_usd, 6),
            "arm_p_mistakes": overall["p_mistakes_count"],
            "arm_r_extra_reviewer_calls": arm_r_review_calls,
            "arm_r_extra_lookups": overall["r_extra_lookups"],
            "arm_r_incremental_review_usd": arm_r_review_usd,
            "arm_r_deployed_total_usd": round(draft_usd + arm_r_review_usd, 6),
            "arm_r_mistakes": overall["r_mistakes_count"],
            "this_run_union_reviewer_calls": union_review_calls,
            "this_run_union_reviewer_usd": union_review_usd,
            "this_run_component_sum_usd": round(draft_usd + union_review_usd, 6),
            "this_run_ok_ledger_usd": round(ok_usd, 6),
            "this_run_retry_ledger_usd": round(retry_usd, 6),
            "this_run_total_ledger_usd": round(ledger.run_usd, 6),
            "this_run_total_ledger_calls": ledger.run_calls,
        },
    }
