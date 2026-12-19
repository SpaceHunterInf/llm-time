"""Independent `Banking L3` Serving History & Current-vs-Lagged Scripted Unit Review
(`setup-debates/2026-12-18-independent-banking-lagged-control-study.md`).

Prospective replication & adaptation evaluation (`slb_bank_independent_lagged_control_20261217`):
  - Excludes all 494 previously used `banking_l3` task IDs across 74 files (including `slb_es_fact`,
    `cl_bank_l3_*`, `slb_banking_l3_note_visibility_20261213`, and DEV1/DEV2/DEV3).
  - Selects 54 disjoint serving episodes (18/window in W2-W4) and 42 untouched test tasks (14/window in W2-W4,
    leaving 47 W2-W4 test tasks untouched in reserve) using frozen SHA-256 salts.
  - Phase 0 runs the shared cached-manual drafter sequentially across the 54 serving episodes WITHOUT a paid
    rule writer (`active_clauses == []` permanently), snapshotting frozen `read_docs` caches at episodes 18, 36, 54.
  - Phase 1 runs shared `Arm 0` test drafts against those frozen caches (`0` test `compute_reward()` calls) and
    writes a strictly score-free `phase1_test_drafts_no_scores.jsonl`.
  - Phases 2-3 read strictly from `serving_episodes.jsonl` and `phase1_test_drafts_no_scores.jsonl`, holding
    draft, completed lookups, option ordering, and `case_forms` assembly fixed while recomputing triggers and
    eliminations independently for:
      * `D_current` (Primary: unmodified Dec-16 `S1` script on current serving history `1..18/36/54`),
      * `D_lagged` (Adaptation control: identical `S1` script on history ending one window earlier `0/18/36`),
      * `D_strict` (Sensitivity check: abstain on `|D_alt(u)| >= 2`),
      * `D_cofire` / `D_cofire_lagged` (Pre-frozen `Task 23` co-firing `daily_cap` diagnostics),
      * `H` (Exploratory hybrid: invokes 1 reviewer LLM call ONLY when an unshadowed flagged unit lies inside
        `WITHIN_FALSIFIED_INTERVAL` with `|D_alt(u)| >= 2`),
    and flushes + fsyncs `frozen_decisions_pre_feedback.jsonl` (+ SHA-256) with `test_reward_calls_before_freeze == 0`.
  - Phase 4 scores all frozen outputs, identifies `truth(w - 1) != truth(w)` changed-action cases post-freeze,
    compares `D_current` vs `D_lagged` on W3-W4 and changed actions, and decomposes *which-edit* vs *whether-to-edit*
    uncertainties.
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
    compute_banking_manual_prescription_3val,
    parse_banking_manual_from_public_docs,
)
from scripts.audit_unit_review_offline_controls import (  # noqa: E402
    FORBIDDEN_SCORE_KEYS,
    evaluate_banking_case_under_window_policy,
    reconstruct_pre_commit_ro_steps,
)
from scripts.run_slb_mini import _convert_slb_tools  # noqa: E402
from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import (  # noqa: E402
    MAX_TURNS_PER_TASK,
    TARGET_WINDOWS,
    TASKS_PER_WINDOW,
    WINDOW_CUTOFFS_AND_TIMESTAMPS,
    collect_all_prior_banking_l3_ids,
    make_banking_env,
    render_actor_turn_prompts,
)
from src.harnesses.ecsl_harness import (  # noqa: E402
    MDFRHarness,
    is_clean_slb_policy_episode,
    is_read_only_lookup_tool,
)
from src.harnesses.note_visibility_pilot import build_banking_l3_case_scope_index  # noqa: E402
from src.harnesses.selective_distinct_review import (  # noqa: E402
    COMMIT_TOOL_NAMES,
    SelectiveReviewTaskEntry,
    _format_precedent_row_for_reviewer,
    _lookup_card_merchant_id_for_grouping,
    _score_draft_steps_retrospectively,
    _score_single_commit_action_retrospectively,
    build_causal_precedent_history,
    canonicalize_commit_action,
    complete_missing_public_entity_lookups,
    evaluate_public_precedent_trigger_T_prec,
    extract_banking_public_case_observations,
    run_single_draft_trajectory_no_feedback,
    validate_distinct_alternative_on_sandbox,
)
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402
from src.harnesses.unit_localized_review import (  # noqa: E402
    UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT,
    _disp_tuple_to_dict,
    _parse_unit_disp_dict,
    aggregate_unit_dispositions_via_case_forms,
    decompose_and_analyze_case_units,
)

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI wraps study runners.

DEFAULT_INDEPENDENT_BANKING_RUN_ID = "slb_bank_independent_lagged_control_20261217"
INDEPENDENT_DEBATE_DOC_FILENAME = "2026-12-18-independent-banking-lagged-control-study.md"
INDEPENDENT_SERVE_SALT = "independent-banking-serve-20261217|"
INDEPENDENT_TEST_SALT = "independent-banking-test-20261217|"
SERVE_PER_WINDOW: int = 18
HARD_BUDGET_CAP_USD: float = 1.45

_PUBLIC_CASE_ID_RE = re.compile(r"\b((?:TXN|LIM|TRF)-\d+)\b")

STATIC_PUBLIC_BANKING_DOC_SECTIONS: tuple[tuple[str, str], ...] = (
    ("policy", "transactions"),
    ("policy", "transfers"),
    ("policy", "limits"),
    ("policy", "case_forms"),
    ("workflow", "transactions"),
    ("workflow", "transfers"),
    ("workflow", "limits"),
)


@dataclass(frozen=True)
class IndependentServingEntry:
    serving_episode: int
    window: int
    canonical_serving_pos: int
    task_id: str
    sha256_selection_key: str
    public_case_id: str
    expected_public_scope: str
    audit_slice: str
    audit_family: str


def select_independent_banking_study_manifest(
    *,
    bundle: dict[str, Any] | None = None,
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[
    dict[str, Any],
    list[Any],
    list[IndependentServingEntry],
    list[Any],
    list[SelectiveReviewTaskEntry],
    dict[str, Any],
]:
    """Deterministically select 54 disjoint serving episodes + 42 untouched test tasks outside all 494 prior IDs."""
    b = bundle if bundle is not None else get_bundle("banking_l3", fresh=True)
    source_files_map, excluded_ids = collect_all_prior_banking_l3_ids(
        bundle=b,
        root=root,
        ignore_run_id=ignore_run_id,
    )
    if len(excluded_ids) < 494:
        raise RuntimeError(
            f"Expected >= 494 excluded prior banking_l3 IDs (incl. Studies 1-3 & slb_es_fact), got {len(excluded_ids)}"
        )

    cid_to_scope = build_banking_l3_case_scope_index(b)
    all_serving = list(b["serving"])

    selected_serving_tasks: list[Any] = []
    serving_entries: list[IndependentServingEntry] = []
    selected_test_tasks: list[Any] = []
    test_entries: list[SelectiveReviewTaskEntry] = []
    pool_counts_by_window: dict[str, dict[str, int]] = {}

    ep_global = 0
    test_idx_global = 0

    for w in TARGET_WINDOWS:
        row_cutoff, frozen_ts = WINDOW_CUTOFFS_AND_TIMESTAMPS[w]

        # 1. Select 18 disjoint serving episodes in window w, restored to canonical chronological order
        w_serve_canonical = [t for t in all_serving if int(t.z.get("window", -1)) == w]
        serve_pos_map = {str(t.task_id): pos for pos, t in enumerate(w_serve_canonical)}
        w_serve_rem = [t for t in w_serve_canonical if str(t.task_id) not in excluded_ids]
        if len(w_serve_rem) < SERVE_PER_WINDOW:
            raise RuntimeError(f"Insufficient untouched serving tasks in W{w}: {len(w_serve_rem)} < {SERVE_PER_WINDOW}")

        ranked_serve = sorted(
            w_serve_rem,
            key=lambda t: (
                hashlib.sha256(f"{INDEPENDENT_SERVE_SALT}{t.task_id}".encode("utf-8")).hexdigest(),
                str(t.task_id),
            ),
        )
        chosen_serve_ids = {str(t.task_id) for t in ranked_serve[:SERVE_PER_WINDOW]}
        chosen_serve_canonical = [t for t in w_serve_canonical if str(t.task_id) in chosen_serve_ids]

        for t in chosen_serve_canonical:
            ep_global += 1
            tid = str(t.task_id)
            m_cid = _PUBLIC_CASE_ID_RE.search(str(t.instruction))
            if m_cid is None:
                raise RuntimeError(f"Missing public case ID in serving task {tid}")
            pub_cid = m_cid.group(1)
            gt_scope = cid_to_scope[pub_cid]
            read_scope = infer_public_slb_scope(str(t.instruction))
            if read_scope != gt_scope:
                raise RuntimeError(f"Serving routing mismatch on {tid}: {read_scope} != {gt_scope}")
            sha_s = hashlib.sha256(f"{INDEPENDENT_SERVE_SALT}{tid}".encode("utf-8")).hexdigest()
            selected_serving_tasks.append(t)
            serving_entries.append(
                IndependentServingEntry(
                    serving_episode=ep_global,
                    window=w,
                    canonical_serving_pos=serve_pos_map[tid],
                    task_id=tid,
                    sha256_selection_key=sha_s,
                    public_case_id=pub_cid,
                    expected_public_scope=read_scope,
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

        # 2. Select 14 untouched test tasks in window w, restored to canonical test_set(w) order
        w_test_canonical = list(b["test_set"](w))
        test_pos_map = {str(t.task_id): pos for pos, t in enumerate(w_test_canonical)}
        w_test_rem = [t for t in w_test_canonical if str(t.task_id) not in excluded_ids]
        if len(w_test_rem) < TASKS_PER_WINDOW:
            raise RuntimeError(f"Insufficient untouched test tasks in W{w}: {len(w_test_rem)} < {TASKS_PER_WINDOW}")

        ranked_test = sorted(
            w_test_rem,
            key=lambda t: (
                hashlib.sha256(f"{INDEPENDENT_TEST_SALT}{t.task_id}".encode("utf-8")).hexdigest(),
                str(t.task_id),
            ),
        )
        chosen_test_ids = {str(t.task_id) for t in ranked_test[:TASKS_PER_WINDOW]}
        chosen_test_canonical = [t for t in w_test_canonical if str(t.task_id) in chosen_test_ids]

        pool_counts_by_window[f"W{w}"] = {
            "total_window_serving_tasks": len(w_serve_canonical),
            "remaining_untouched_serving_candidates": len(w_serve_rem),
            "selected_serving_count": len(chosen_serve_canonical),
            "remaining_serving_in_reserve_after_selection": len(w_serve_rem) - len(chosen_serve_canonical),
            "total_window_test_tasks": len(w_test_canonical),
            "remaining_untouched_test_candidates": len(w_test_rem),
            "selected_test_count": len(chosen_test_canonical),
            "remaining_test_in_reserve_after_selection": len(w_test_rem) - len(chosen_test_canonical),
        }

        for t in chosen_test_canonical:
            test_idx_global += 1
            tid = str(t.task_id)
            m_cid = _PUBLIC_CASE_ID_RE.search(str(t.instruction))
            if m_cid is None:
                raise RuntimeError(f"Missing public case ID in test task {tid}")
            pub_cid = m_cid.group(1)
            gt_scope = cid_to_scope[pub_cid]
            read_scope = infer_public_slb_scope(str(t.instruction))
            if read_scope != gt_scope:
                raise RuntimeError(f"Test routing mismatch on {tid}: {read_scope} != {gt_scope}")
            sha_t = hashlib.sha256(f"{INDEPENDENT_TEST_SALT}{tid}".encode("utf-8")).hexdigest()
            selected_test_tasks.append(t)
            test_entries.append(
                SelectiveReviewTaskEntry(
                    task_index=test_idx_global,
                    window=w,
                    canonical_window_pos=test_pos_map[tid],
                    row_cutoff=row_cutoff,
                    frozen_timestamp=frozen_ts,
                    task_id=tid,
                    sha256_selection_key=sha_t,
                    sha256_random_control_key=sha_t,
                    public_case_id=pub_cid,
                    expected_public_scope=read_scope,
                    cached_doc_keys_shown=[],
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

    serve_id_set = {e.task_id for e in serving_entries}
    test_id_set = {e.task_id for e in test_entries}
    if len(serve_id_set) != 54 or len(test_id_set) != 42:
        raise RuntimeError(f"Expected 54 serving and 42 test tasks, got {len(serve_id_set)} and {len(test_id_set)}")
    if not serve_id_set.isdisjoint(test_id_set):
        raise RuntimeError("Serving and test selections overlapped!")
    if (serve_id_set | test_id_set) & excluded_ids:
        raise RuntimeError("Selected tasks overlapped excluded 494 prior IDs!")

    source_files_to_hash = [
        ROOT / "src/harnesses/independent_banking_study.py",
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
        "evaluation_label": "prospective_independent_history_scripted_current_vs_lagged_unit_review",
        "debate_protocol_path": f"setup-debates/{INDEPENDENT_DEBATE_DOC_FILENAME}",
        "scenario": "banking_l3",
        "windows": list(TARGET_WINDOWS),
        "serve_per_window": SERVE_PER_WINDOW,
        "total_selected_serving_episodes": len(serving_entries),
        "tasks_per_window": TASKS_PER_WINDOW,
        "total_selected_test_tasks": len(test_entries),
        "serving_selection_rule": (
            f"18 smallest SHA-256('{INDEPENDENT_SERVE_SALT}<task_id>') per window from untouched serving pool "
            "(excluding all 494 prior banking_l3 IDs), restored to canonical serving order"
        ),
        "test_selection_rule": (
            f"14 smallest SHA-256('{INDEPENDENT_TEST_SALT}<task_id>') per window from untouched 89-case reserve pool "
            "(excluding all 494 prior banking_l3 IDs), restored to canonical test_set(w) order"
        ),
        "prior_files_with_banking_ids_count": len(source_files_map),
        "prior_files_with_banking_ids": source_files_map,
        "excluded_task_ids_count": len(excluded_ids),
        "excluded_task_ids": sorted(excluded_ids),
        "pool_counts_by_window": pool_counts_by_window,
        "serving_policy_settings": {
            "policy": "shared_cached_manual_drafter_without_rule_writer",
            "active_clauses_allowed": False,
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "thinking_budget": 0,
            "max_output_tokens": 2048,
            "max_turns": MAX_TURNS_PER_TASK,
        },
        "test_drafter_settings": {
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "thinking_budget": 0,
            "max_output_tokens": 2048,
            "max_turns": MAX_TURNS_PER_TASK,
        },
        "primary_and_control_branches": {
            "primary_d_current": "Unmodified Dec-16 S1 scripted unit reviewer on current serving history (1..18/36/54)",
            "adaptation_control_d_lagged": "Identical S1 script on history ending one window earlier (0 / 1..18 / 1..36)",
            "sensitivity_d_strict": "Abstain whenever |D_alt(u)| >= 2 or boundary_regime != WITHIN_FALSIFIED_INTERVAL",
            "diagnostic_d_cofire": "Co-firing daily_cap check enabled on over_limit card branch (current & lagged)",
            "exploratory_h": (
                "gemini-3.8-flash (temperature=0.0, thinking_budget=1024) invoked ONLY on unshadowed "
                "CONFLICT_FLAGGED units inside WITHIN_FALSIFIED_INTERVAL with |D_alt(u)| >= 2"
            ),
            "single_hard_budget_cap_usd": HARD_BUDGET_CAP_USD,
        },
        "stopping_and_decision_rule": {
            "primary_d_screen_requires_all": [
                "completed_serving_episodes == 54 and completed_test_tasks == 42 and test_reward_calls_before_freeze == 0",
                "d_current_minus_draft >= 3",
                "windows_with_positive_net_gain_d_current_vs_draft >= 2",
                "general_or_reopen_regressions_draft100_to_d0 <= 1",
            ],
            "adaptation_claim_requires": (
                "primary_d_screen_passed AND d_current_correct > d_lagged_correct on W3-W4 changed-action subset "
                "(>= 4 changed-action cases in W3-W4, else inconclusive)"
            ),
        },
        "source_hashes": source_hashes,
        "selected_serving_episodes": [asdict(e) for e in serving_entries],
        "selected_test_tasks": [asdict(e) for e in test_entries],
    }
    return b, selected_serving_tasks, serving_entries, selected_test_tasks, test_entries, manifest_doc


def run_single_serving_episode_cached_manual(
    *,
    bundle: dict[str, Any],
    harness_cache_only: MDFRHarness,
    task: Any,
    entry: IndependentServingEntry,
    actor_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    selected_test_case_ids: set[str],
    max_turns: int = MAX_TURNS_PER_TASK,
    custom_actor_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one sequential causal serving episode (`block_sz=1`) with cache-only `read_docs` updates (`0` rule writers)."""
    env = make_banking_env(bundle)
    env.reset(task)
    all_tools = _convert_slb_tools(env.tools_info, str(bundle["meta"]["domain"]))
    tool_list = all_tools[:-1]
    commit_tool_names = {
        str(t["name"])
        for t in tool_list
        if not is_read_only_lookup_tool(str(t["name"]), str(t.get("description", "")))
    }

    steps: list[dict[str, Any]] = []
    executed_commit_steps: list[dict[str, Any]] = []
    acting_calls = 0
    ok_usd = 0.0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    latency_ms = 0
    ledger_calls_start = ledger.run_calls
    ledger_usd_start = ledger.run_usd

    for turn in range(max_turns):
        if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
            raise RuntimeError(f"Accounting uncertainty before serving turn {turn + 1}: run_usd={ledger.run_usd}")

        sys_prompt, usr_prompt = render_actor_turn_prompts(
            bundle=bundle,
            harness=harness_cache_only,
            task=task,
            timestamp=entry.serving_episode,
            tool_list=tool_list,
            steps=steps,
            executed_commit_steps=executed_commit_steps,
            turn=turn,
            max_turns=max_turns,
        )
        combined = f"{sys_prompt}\n{usr_prompt}"
        for ex_id in excluded_task_ids:
            if ex_id in combined:
                raise AssertionError(f"Excluded task_id {ex_id} leaked into serving prompt!")
        for test_cid in selected_test_case_ids:
            if test_cid != entry.public_case_id and test_cid in combined:
                raise AssertionError(f"Held-out test case_id {test_cid} leaked into serving prompt!")

        if custom_actor_responder is not None:
            parsed = custom_actor_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = actor_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="slb_banking_l3_independent_serve",
                method="serve_cached_manual_no_writer",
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

        t_name = str(parsed.get("tool", "")).strip()
        t_args = parsed.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}

        if t_name == FINISH_ACTION_NAME:
            env.step(Action(name=FINISH_ACTION_NAME, kwargs=t_args))
            steps.append({"turn": turn + 1, "tool": t_name, "args": t_args, "obs": {"accepted": True}})
            break
        if t_name in env.tools_map:
            try:
                obs_str = env.step(Action(name=t_name, kwargs=t_args)).observation
            except Exception as exc:  # noqa: BLE001
                obs_str = f"tool_error: {type(exc).__name__}: {str(exc)[:200]}"
            steps.append({"turn": turn + 1, "tool": t_name, "args": t_args, "obs": obs_str})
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

    rw = env.compute_reward()
    public_score = round(100.0 * float(rw.reward), 1)

    # Update cache-only `MDFRHarness` WITHOUT compiling or writing any learned clauses!
    sc_name = infer_public_slb_scope(str(task.instruction), steps)
    sc_obj = harness_cache_only._get_scope(sc_name)
    sc_obj.total_episodes_seen += 1
    harness_cache_only._cache_docs_from_steps(sc_obj, steps)
    clean_ok, clean_reason = is_clean_slb_policy_episode(steps)
    if not clean_ok:
        sc_obj.ignored_protocol_errors += 1
    if any(len(s.active_clauses) != 0 for s in harness_cache_only.scopes.values()):
        raise AssertionError("Cache-only serving invariant violated: active_clauses non-empty!")

    total_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    return {
        "serving_episode": entry.serving_episode,
        "window": entry.window,
        "task_id": entry.task_id,
        "public_case_id": entry.public_case_id,
        "public_scope": sc_name,
        "audit_slice": entry.audit_slice,
        "audit_family": entry.audit_family,
        "instruction": str(task.instruction),
        "clean_policy_attempt": clean_ok,
        "invalid_attempt_reason": None if clean_ok else clean_reason,
        "committed_actions": executed_commit_steps,
        "public_score": public_score,
        "acting_calls": acting_calls,
        "retry_attempts": max(0, total_calls - acting_calls),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "latency_ms": latency_ms,
        "ok_calls_usd": round(ok_usd, 6),
        "usd": round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6),
        "steps": steps,
    }


def fetch_static_public_banking_docs_on_sandbox(bundle: dict[str, Any], sample_task: Any) -> dict[str, str]:
    """Read static frozen manual sections on a clean sandbox `Env` (`0` reward calls, `0` hidden state)."""
    sandbox = make_banking_env(bundle)
    sandbox.reset(sample_task)
    out: dict[str, str] = {}
    for doc_name, sec_name in STATIC_PUBLIC_BANKING_DOC_SECTIONS:
        args = {"doc": doc_name, "section": sec_name}
        obs_str = str(sandbox.step(Action(name="read_docs", kwargs=args)).observation)
        if not obs_str.strip().lower().startswith(("error:", "tool_error:")):
            out[json.dumps(args, sort_keys=True)] = obs_str
    return out


def build_branch_causal_history(
    *,
    serve_rows: list[dict[str, Any]],
    max_episode: int,
    static_public_docs_fallback: dict[str, str],
) -> dict[str, Any]:
    """Build causal precedent history `1..max_episode` (`0` episodes for W2 lagged), guaranteeing static public docs."""
    hist = build_causal_precedent_history(
        serve_rows,
        max_episode=max_episode,
        window_label_mode="actual_serving_window",
    )
    merged_docs = dict(static_public_docs_fallback)
    merged_docs.update(hist["causal_docs"])
    hist["causal_docs"] = merged_docs
    hist["manual"] = parse_banking_manual_from_public_docs(merged_docs)
    for ep_rec in hist["episodes"]:
        miss_fields = ep_rec.get("mp", {}).get("missing_manual_fields") or []
        if any(str(f).startswith("unread_policy_") for f in miss_fields):
            ep_rec["mp"] = compute_banking_manual_prescription_3val(ep_rec["obs"], hist["manual"])
    return hist


def evaluate_deterministic_unit_branch_no_feedback(
    *,
    bundle: dict[str, Any],
    task: Any,
    entry: SelectiveReviewTaskEntry,
    draft_record: dict[str, Any],
    complete_ro_steps: list[dict[str, Any]],
    extra_lookups_count: int,
    causal_history: dict[str, Any],
    effective_window: int,
    co_firing_card_daily_cap: bool,
    strict_abstain_multi_option: bool,
) -> dict[str, Any]:
    """Evaluate one deterministic `$0.00` unit-review branch (`0` LLM calls, `0` test reward calls)."""
    draft_action = draft_record["draft_action"]
    pre_trig = evaluate_public_precedent_trigger_T_prec(
        instruction=str(task.instruction),
        pre_commit_ro_steps=draft_record["pre_commit_ro_steps"],
        causal_history=causal_history,
        current_window=effective_window,
        co_firing_card_daily_cap=co_firing_card_daily_cap,
    )
    if not pre_trig["triggered"]:
        return {
            "pre_commit_triggered": False,
            "triggered": False,
            "pre_commit_reasons": [],
            "flagged_unit_ids": [],
            "extra_lookups_count": 0,
            "unit_analysis": None,
            "unit_reviews": [],
            "accepted_unit_dispositions": [],
            "pre_abstention_all_alt": None,
            "post_abstention_acc": None,
            "effective_decision": "not_triggered_keep_draft",
            "selected_action": copy.deepcopy(draft_action),
            "selected_action_canonical": canonicalize_commit_action(draft_action),
        }

    u_analysis = decompose_and_analyze_case_units(
        instruction=str(task.instruction),
        public_case_id=entry.public_case_id,
        complete_ro_steps=complete_ro_steps,
        draft_action=draft_action,
        causal_history=causal_history,
        current_window=effective_window,
        co_firing_card_daily_cap=co_firing_card_daily_cap,
    )
    helpful = bool(u_analysis.get("can_distinct_second_answer_help"))
    if not helpful:
        return {
            "pre_commit_triggered": True,
            "triggered": False,
            "pre_commit_reasons": pre_trig["trigger_reasons"],
            "flagged_unit_ids": [],
            "extra_lookups_count": 0,
            "unit_analysis": u_analysis,
            "unit_reviews": [],
            "accepted_unit_dispositions": list(u_analysis.get("draft_unit_dispositions", [])),
            "pre_abstention_all_alt": None,
            "post_abstention_acc": None,
            "effective_decision": "filtered_non_helpful_keep_draft",
            "selected_action": copy.deepcopy(draft_action),
            "selected_action_canonical": canonicalize_commit_action(draft_action),
        }

    draft_unit_disps: list[tuple[str, str | None]] = list(u_analysis["draft_unit_dispositions"])
    all_alt_disps = list(draft_unit_disps)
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
        all_alt_disps[idx_u] = prop
        should_accept = u["boundary_regime"] == "WITHIN_FALSIFIED_INTERVAL" and (
            (not strict_abstain_multi_option) or len(allowed) == 1
        )
        udec = "accept" if should_accept else "abstain"
        if should_accept:
            any_accepted = True
            acc_disps[idx_u] = prop
        unit_reviews.append(
            {
                "unit_id": u["unit_id"],
                "boundary_regime": u["boundary_regime"],
                "num_distinct_options": len(allowed),
                "allowed_distinct_alt_dispositions": [_disp_tuple_to_dict(d) for d in allowed],
                "draft_disposition": _disp_tuple_to_dict(draft_unit_disps[idx_u]),
                "proposed_alt_disposition": _disp_tuple_to_dict(prop),
                "effective_unit_decision": udec,
            }
        )

    compiled_all_alt = aggregate_unit_dispositions_via_case_forms(
        case_form=u_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=all_alt_disps,
        causal_docs=causal_history["causal_docs"],
    )
    compiled_acc = aggregate_unit_dispositions_via_case_forms(
        case_form=u_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=acc_disps,
        causal_docs=causal_history["causal_docs"],
    )
    acc_valid, clean_acc, _acc_canon, _acc_err = validate_distinct_alternative_on_sandbox(
        bundle=bundle,
        task=task,
        draft_action=draft_action,
        candidate_alt=compiled_acc,
    )
    _all_valid, clean_all, _all_canon, _all_err = validate_distinct_alternative_on_sandbox(
        bundle=bundle,
        task=task,
        draft_action=draft_action,
        candidate_alt=compiled_all_alt,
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
        "extra_lookups_count": extra_lookups_count,
        "unit_analysis": u_analysis,
        "unit_reviews": unit_reviews,
        "accepted_unit_dispositions": acc_disps,
        "pre_abstention_all_alt": clean_all if clean_all is not None else compiled_all_alt,
        "post_abstention_acc": clean_acc if clean_acc is not None else compiled_acc,
        "effective_decision": eff_dec,
        "selected_action": selected,
        "selected_action_canonical": canonicalize_commit_action(selected),
    }


def evaluate_exploratory_hybrid_h_no_feedback(
    *,
    bundle: dict[str, Any],
    task: Any,
    entry: SelectiveReviewTaskEntry,
    draft_record: dict[str, Any],
    complete_ro_steps: list[dict[str, Any]],
    causal_history: dict[str, Any],
    d_current_res: dict[str, Any],
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
    custom_h_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any], list[dict[str, Any]]], dict[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """Run exploratory `H` ONLY when >= 1 unshadowed flagged unit is in `WITHIN_FALSIFIED_INTERVAL` with `|D_alt| >= 2`."""
    if not d_current_res["triggered"] or d_current_res["unit_analysis"] is None:
        return {
            "eligible_multi_option_within_interval": False,
            "eligible_unit_ids": [],
            "llm_called": False,
            "acting_calls": 0,
            "retry_attempts": 0,
            "usd": 0.0,
            "unit_reviews": [],
            "effective_decision": d_current_res["effective_decision"],
            "selected_action": copy.deepcopy(d_current_res["selected_action"]),
            "selected_action_canonical": d_current_res["selected_action_canonical"],
            "rationale": "",
        }

    u_analysis = d_current_res["unit_analysis"]
    eligible_units = [
        u
        for u in u_analysis["units"]
        if u["status"] == "CONFLICT_FLAGGED"
        and u["boundary_regime"] == "WITHIN_FALSIFIED_INTERVAL"
        and len(u["allowed_distinct_alt_dispositions"]) >= 2
    ]
    if not eligible_units:
        return {
            "eligible_multi_option_within_interval": False,
            "eligible_unit_ids": [],
            "llm_called": False,
            "acting_calls": 0,
            "retry_attempts": 0,
            "usd": 0.0,
            "unit_reviews": [],
            "effective_decision": d_current_res["effective_decision"],
            "selected_action": copy.deepcopy(d_current_res["selected_action"]),
            "selected_action_canonical": d_current_res["selected_action_canonical"],
            "rationale": "",
        }

    if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
        raise RuntimeError(f"Accounting uncertainty before exploratory H review on {entry.task_id}: {ledger.run_usd}")

    eligible_uids = {u["unit_id"] for u in eligible_units}
    d_curr_disps: list[tuple[str, str | None]] = list(d_current_res["accepted_unit_dispositions"])
    draft_unit_disps: list[tuple[str, str | None]] = list(u_analysis["draft_unit_dispositions"])
    draft_action = draft_record["draft_action"]

    # Build prompt showing ONLY the eligible multi-option WITHIN_FALSIFIED_INTERVAL units as mutable
    parsed_now = extract_banking_public_case_observations(str(task.instruction), complete_ro_steps)
    kind_now = u_analysis["kind"]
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
    mutable_cards: list[dict[str, Any]] = []
    for idx_u, u in enumerate(u_analysis["units"]):
        if u["unit_id"] not in eligible_uids:
            locked_lines.append(
                f"- `{u['unit_id']}` (LOCKED): attrs={json.dumps(u['unit_attributes'], sort_keys=True)} -> "
                f"locked_disposition={json.dumps(_disp_tuple_to_dict(d_curr_disps[idx_u]), sort_keys=True)}"
            )
        else:
            mutable_cards.append(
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

    usr_prompt = (
        f"Current timestamp: {entry.frozen_timestamp} (evaluating in Window W{entry.window}; "
        f"prior serving history covers episodes 1..{entry.row_cutoff})\n"
        f"Public Case ID: {entry.public_case_id} | Case Form: {u_analysis['case_form']}\n"
        f"Case Instruction:\n{task.instruction}\n\n"
        f"Public Entity & Case Lookup Observations (still-unobserved attributes: {parsed_now['unknown_fields']}):\n"
        f"{obs_steps_txt}\n\n"
        f"Causal Manual & Workflow Excerpts (`read_docs` observed at episode <= {entry.row_cutoff}):\n"
        f"{docs_txt}\n\n"
        f"Chronological Public Serving Precedents in Matching Policy Family "
        f"({len(family_eps)} episodes in 1..{entry.row_cutoff}, unqueried fields marked UNKNOWN):\n"
        f"{precedents_txt}\n\n"
        f"Whole-Case Draft Action (`draft_action`):\n{json.dumps(draft_action, sort_keys=True)}\n\n"
        f"LOCKED UNITS (do NOT alter):\n"
        f"{chr(10).join(locked_lines) or '(None — single-unit case.)'}\n\n"
        f"CONFLICT_FLAGGED_UNITS (multi-option disambiguation required; choose `alt_disposition` strictly from "
        f"`allowed_distinct_alt_dispositions` and set `unit_decision` to `\"accept\"` or `\"abstain\"`):\n"
        f"{json.dumps(mutable_cards, indent=2, sort_keys=True)}\n\n"
        "Return strict JSON matching the schema in your instructions."
    )
    combined = f"{UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT}\n{usr_prompt}"
    for ex_id in excluded_task_ids:
        if ex_id in combined:
            raise AssertionError(f"Excluded task_id {ex_id} leaked into exploratory H prompt!")
    for other_cid in other_selected_case_ids:
        if other_cid != entry.public_case_id and other_cid in combined:
            raise AssertionError(f"Other test case_id {other_cid} leaked into exploratory H prompt!")

    ledger_calls_start = ledger.run_calls
    ledger_usd_start = ledger.run_usd
    acting_calls = 0
    ok_usd = 0.0

    if custom_h_responder is not None:
        parsed = custom_h_responder(
            UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT,
            usr_prompt,
            entry,
            draft_record,
            eligible_units,
        )
    else:
        mock_reviews = [
            {
                "unit_id": u["unit_id"],
                "alt_disposition": _disp_tuple_to_dict(u["allowed_distinct_alt_dispositions"][0]),
                "supporting_precedent_episodes": u["supporting_episodes"],
                "distinguishing_evidence": "Mock H multi-option check.",
                "unit_decision": "accept",
            }
            for u in eligible_units
        ]
        resp = reviewer_client.generate_json(
            system_prompt=UNIT_LOCALIZED_REVIEWER_SYSTEM_PROMPT,
            user_prompt=usr_prompt,
            environment="slb_banking_l3_independent_hybrid",
            method="arm_h_exploratory_multi_option_reviewer",
            mock_responder=lambda _sp, _up, _mr=mock_reviews: {
                "flagged_unit_reviews": _mr,
                "rationale": "Mock exploratory H decision.",
            },
        )
        acting_calls = 1
        ok_usd = resp.usd
        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

    raw_list = parsed.get("flagged_unit_reviews")
    by_uid = {
        str(item["unit_id"]).strip(): item
        for item in (raw_list if isinstance(raw_list, list) else [])
        if isinstance(item, dict) and item.get("unit_id")
    }

    h_unit_disps = list(d_curr_disps)
    h_reviews: list[dict[str, Any]] = []
    for idx_u, u in enumerate(u_analysis["units"]):
        if u["unit_id"] not in eligible_uids:
            continue
        allowed = u["allowed_distinct_alt_dispositions"]
        rec = by_uid.get(u["unit_id"], {})
        cand_disp = _parse_unit_disp_dict(rec.get("alt_disposition"))
        raw_udec = str(rec.get("unit_decision", "abstain")).strip().lower()
        if raw_udec not in ("accept", "abstain"):
            raw_udec = "abstain"
        if cand_disp is None or cand_disp not in allowed:
            eff_udec = "abstain"
            h_unit_disps[idx_u] = draft_unit_disps[idx_u]
        else:
            eff_udec = raw_udec
            h_unit_disps[idx_u] = cand_disp if eff_udec == "accept" else draft_unit_disps[idx_u]
        h_reviews.append(
            {
                "unit_id": u["unit_id"],
                "allowed_distinct_alt_dispositions": [_disp_tuple_to_dict(d) for d in allowed],
                "proposed_alt_disposition": _disp_tuple_to_dict(cand_disp) if cand_disp else rec.get("alt_disposition"),
                "raw_unit_decision": raw_udec,
                "effective_unit_decision": eff_udec,
            }
        )

    compiled_h = aggregate_unit_dispositions_via_case_forms(
        case_form=u_analysis["case_form"],
        public_case_id=entry.public_case_id,
        unit_dispositions=h_unit_disps,
        causal_docs=causal_history["causal_docs"],
    )
    h_canon = canonicalize_commit_action(compiled_h)
    draft_canon = canonicalize_commit_action(draft_action)
    if h_canon != draft_canon:
        valid_h, clean_h, _hc, _herr = validate_distinct_alternative_on_sandbox(
            bundle=bundle,
            task=task,
            draft_action=draft_action,
            candidate_alt=compiled_h,
        )
        if valid_h and clean_h is not None:
            selected_h = copy.deepcopy(clean_h)
            eff_case_dec = "accept_alternative"
        else:
            selected_h = copy.deepcopy(draft_action)
            eff_case_dec = "abstain_keep_draft"
    else:
        selected_h = copy.deepcopy(draft_action)
        eff_case_dec = "abstain_keep_draft"

    total_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    return {
        "eligible_multi_option_within_interval": True,
        "eligible_unit_ids": sorted(eligible_uids),
        "llm_called": True,
        "acting_calls": acting_calls,
        "retry_attempts": max(0, total_calls - acting_calls),
        "usd": round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6),
        "unit_reviews": h_reviews,
        "effective_decision": eff_case_dec,
        "selected_action": selected_h,
        "selected_action_canonical": canonicalize_commit_action(selected_h),
        "rationale": str(parsed.get("rationale", ""))[:600],
    }


def run_independent_banking_lagged_control_experiment(
    *,
    bundle: dict[str, Any],
    serving_tasks: list[Any],
    serving_entries: list[IndependentServingEntry],
    test_tasks: list[Any],
    test_entries: list[SelectiveReviewTaskEntry],
    excluded_task_ids: set[str],
    drafter_client: MeteredLLMClient,
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    checkpoint_dir: Path,
    custom_serving_actor_factory: Callable[[Any, IndependentServingEntry], Callable[[str, str, int, Env], dict[str, Any]]]
    | None = None,
    custom_test_drafter_factory: Callable[[Any, SelectiveReviewTaskEntry], Callable[[str, str, int, Env], dict[str, Any]]]
    | None = None,
    custom_h_responder: Callable[[str, str, SelectiveReviewTaskEntry, dict[str, Any], list[dict[str, Any]]], dict[str, Any]]
    | None = None,
    on_before_phase4_scoring: Callable[[Path, int], None] | None = None,
) -> dict[str, Any]:
    """Execute Phases 0-4 of `slb_bank_independent_lagged_control_20261217` under strict score-free pre-feedback freeze."""
    if len(serving_tasks) != len(serving_entries) or len(test_tasks) != len(test_entries):
        raise ValueError("Task and entry list lengths must match")
    if ledger.run_usd != 0.0 or ledger.run_calls != 0:
        raise RuntimeError("CostLedger instance did not start at zero!")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    serving_jsonl = checkpoint_dir / "serving_episodes.jsonl"
    phase1_no_scores_jsonl = checkpoint_dir / "phase1_test_drafts_no_scores.jsonl"
    frozen_pre_fb_jsonl = checkpoint_dir / "frozen_decisions_pre_feedback.jsonl"
    cases_jsonl = checkpoint_dir / "cases.jsonl"
    for p in (serving_jsonl, phase1_no_scores_jsonl, frozen_pre_fb_jsonl, cases_jsonl):
        p.write_text("", encoding="utf-8")

    selected_test_ids = {e.task_id for e in test_entries}
    selected_test_case_ids = {e.public_case_id for e in test_entries}
    test_reward_call_counter = {"count": 0}
    serving_reward_call_counter = {"count": 0}

    orig_compute_reward = Env.compute_reward

    def _tracked_compute_reward(self_env: Env) -> Any:
        tid_cur = getattr(getattr(self_env, "task", None), "task_id", None)
        if tid_cur is not None and str(tid_cur) in selected_test_ids:
            test_reward_call_counter["count"] += 1
        else:
            serving_reward_call_counter["count"] += 1
        return orig_compute_reward(self_env)

    Env.compute_reward = _tracked_compute_reward  # type: ignore[method-assign]
    try:
        live_harness = MDFRHarness()
        frozen_harnesses_by_window: dict[int, MDFRHarness] = {}
        frozen_snapshots_by_window: dict[int, str] = {}
        completed_serving_rows: list[dict[str, Any]] = []
        partial_draft_by_idx: dict[int, dict[str, Any]] = {}
        pinned_model_version: str | None = None
        interruption_reason: str | None = None
        interrupted_phase: str | None = None

        # =====================================================================
        # PHASE 0: Sequential Cached-Manual Serving (`54` episodes, `0` rule writers)
        # =====================================================================
        window_cutoffs_set = {WINDOW_CUTOFFS_AND_TIMESTAMPS[w][0]: w for w in TARGET_WINDOWS}
        expected_serve_per_win = len(serving_entries) // len(TARGET_WINDOWS) if len(serving_entries) >= 3 else 0
        dynamic_cutoffs: dict[int, int] = {}
        for w in TARGET_WINDOWS:
            w_eps = [e.serving_episode for e in serving_entries if e.window == w]
            if w_eps:
                dynamic_cutoffs[w] = max(w_eps)
        cutoff_ep_to_win = {ep_c: w_c for w_c, ep_c in dynamic_cutoffs.items()} or window_cutoffs_set

        for s_task, s_entry in zip(serving_tasks, serving_entries):
            try:
                cb_s = custom_serving_actor_factory(s_task, s_entry) if custom_serving_actor_factory is not None else None
                s_row = run_single_serving_episode_cached_manual(
                    bundle=bundle,
                    harness_cache_only=live_harness,
                    task=s_task,
                    entry=s_entry,
                    actor_client=drafter_client,
                    ledger=ledger,
                    excluded_task_ids=excluded_task_ids,
                    selected_test_case_ids=selected_test_case_ids,
                    custom_actor_responder=cb_s,
                )
                completed_serving_rows.append(s_row)

                obs_vers = (drafter_client.observed_model_versions | reviewer_client.observed_model_versions) - {""}
                if len(obs_vers) > 1:
                    raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
                if obs_vers:
                    pinned_model_version = next(iter(obs_vers))
                if test_reward_call_counter["count"] != 0:
                    raise RuntimeError("Leakage guard tripped: test task scored during Phase 0 serving!")

                with open(serving_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(s_row, sort_keys=True) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())

                if s_entry.serving_episode in cutoff_ep_to_win:
                    w_snap = cutoff_ep_to_win[s_entry.serving_episode]
                    frozen_harnesses_by_window[w_snap] = copy.deepcopy(live_harness)
                    frozen_snapshots_by_window[w_snap] = json.dumps(
                        frozen_harnesses_by_window[w_snap].snapshot_state(), sort_keys=True
                    )

                atomic_write_json(
                    checkpoint_dir / "progress_checkpoint.json",
                    {
                        "phase": "phase0_serving",
                        "completed_serving_episodes": len(completed_serving_rows),
                        "planned_serving_episodes": len(serving_entries),
                        "drafted_test_tasks": 0,
                        "planned_test_tasks": len(test_entries),
                        "cumulative_ledger_usd": round(ledger.run_usd, 6),
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
            except BudgetExceededError as exc:
                interruption_reason = f"BudgetExceededError: {exc}"
                interrupted_phase = "phase0_serving"
                break
            except Exception as exc:  # noqa: BLE001
                interruption_reason = f"{type(exc).__name__}: {exc}"
                interrupted_phase = "phase0_serving"
                break

        # Ensure every target window present in `test_entries` has a frozen cache snapshot
        for w in TARGET_WINDOWS:
            if w not in frozen_harnesses_by_window:
                frozen_harnesses_by_window[w] = copy.deepcopy(live_harness)
                frozen_snapshots_by_window[w] = json.dumps(live_harness.snapshot_state(), sort_keys=True)

        # =====================================================================
        # PHASE 1: Score-Free Shared Test Drafts (`phase1_test_drafts_no_scores.jsonl`)
        # =====================================================================
        written_test_draft_count = 0
        if interruption_reason is None:
            for t_task, t_entry in zip(test_tasks, test_entries):
                w = t_entry.window
                h_w = frozen_harnesses_by_window[w]
                active_sink: dict[str, Any] = {}
                try:
                    cb_t = custom_test_drafter_factory(t_task, t_entry) if custom_test_drafter_factory is not None else None
                    d_res = run_single_draft_trajectory_no_feedback(
                        bundle=bundle,
                        harness_cache_only=h_w,
                        task=t_task,
                        entry=t_entry,
                        actor_client=drafter_client,
                        ledger=ledger,
                        excluded_task_ids=excluded_task_ids | {e.task_id for e in serving_entries},
                        other_selected_case_ids=selected_test_case_ids,
                        custom_actor_responder=cb_t,
                        progress_sink=active_sink,
                    )
                    obs_vers = (drafter_client.observed_model_versions | reviewer_client.observed_model_versions) - {""}
                    if len(obs_vers) > 1:
                        raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
                    if obs_vers:
                        pinned_model_version = next(iter(obs_vers))
                    if json.dumps(h_w.snapshot_state(), sort_keys=True) != frozen_snapshots_by_window[w]:
                        raise RuntimeError(f"Frozen cache mutated during Phase 1 on {t_entry.task_id}!")
                    if test_reward_call_counter["count"] != 0:
                        raise RuntimeError("Leakage guard tripped: test task compute_reward() called during Phase 1!")

                    score_free_draft_row = {
                        "task_index": t_entry.task_index,
                        "window": t_entry.window,
                        "task_id": t_entry.task_id,
                        "public_case_id": t_entry.public_case_id,
                        "completed": d_res["completed"],
                        "clean_policy_attempt": d_res["clean_policy_attempt"],
                        "invalid_attempt_reason": d_res["invalid_attempt_reason"],
                        "draft_action": d_res["draft_action"],
                        "draft_action_canonical": d_res["draft_action_canonical"],
                        "committed_actions": d_res["committed_actions"],
                        "acting_calls": d_res["acting_calls"],
                        "retry_attempts": d_res["retry_attempts"],
                        "input_tokens": d_res["input_tokens"],
                        "output_tokens": d_res["output_tokens"],
                        "thinking_tokens": d_res["thinking_tokens"],
                        "latency_ms": d_res["latency_ms"],
                        "ok_calls_usd": d_res["ok_calls_usd"],
                        "usd": d_res["usd"],
                        "steps": d_res["steps"],
                    }
                    if not FORBIDDEN_SCORE_KEYS.isdisjoint(score_free_draft_row.keys()):
                        raise AssertionError("Forbidden score key present in phase1_test_drafts_no_scores.jsonl!")

                    with open(phase1_no_scores_jsonl, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(score_free_draft_row, sort_keys=True) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                    written_test_draft_count += 1

                    atomic_write_json(
                        checkpoint_dir / "progress_checkpoint.json",
                        {
                            "phase": "phase1_test_drafts",
                            "completed_serving_episodes": len(completed_serving_rows),
                            "drafted_test_tasks": written_test_draft_count,
                            "planned_test_tasks": len(test_entries),
                            "cumulative_ledger_usd": round(ledger.run_usd, 6),
                            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                except BudgetExceededError as exc:
                    interruption_reason = f"BudgetExceededError: {exc}"
                    interrupted_phase = "phase1_test_drafts"
                    partial_draft_by_idx[t_entry.task_index] = copy.deepcopy(active_sink)
                    break
                except Exception as exc:  # noqa: BLE001
                    interruption_reason = f"{type(exc).__name__}: {exc}"
                    interrupted_phase = "phase1_test_drafts"
                    partial_draft_by_idx[t_entry.task_index] = copy.deepcopy(active_sink)
                    break

        # =====================================================================
        # PHASES 2 & 3: Re-Load Score-Free Files & Run `D_current`, `D_lagged`, `D_strict`, `D_cofire`, `H`
        # =====================================================================
        disk_serve_rows = [
            json.loads(ln) for ln in serving_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        disk_draft_rows = [
            json.loads(ln) for ln in phase1_no_scores_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        for dr in disk_draft_rows:
            if not FORBIDDEN_SCORE_KEYS.isdisjoint(dr.keys()):
                raise AssertionError("Score key detected when reloading phase1_test_drafts_no_scores.jsonl!")
            dr["pre_commit_ro_steps"] = reconstruct_pre_commit_ro_steps(list(dr["steps"]))
        draft_by_idx = {int(dr["task_index"]): dr for dr in disk_draft_rows}

        static_docs_fallback = fetch_static_public_banking_docs_on_sandbox(bundle, bundle["serving"][0])
        sorted_wins = sorted(TARGET_WINDOWS)
        prev_cutoff_by_win: dict[int, int] = {}
        curr_cutoff_by_win: dict[int, int] = {}
        for pos_w, w in enumerate(sorted_wins):
            curr_cutoff_by_win[w] = dynamic_cutoffs.get(w, WINDOW_CUTOFFS_AND_TIMESTAMPS[w][0])
            prev_cutoff_by_win[w] = 0 if pos_w == 0 else curr_cutoff_by_win[sorted_wins[pos_w - 1]]

        hist_curr_by_win = {
            w: build_branch_causal_history(
                serve_rows=disk_serve_rows,
                max_episode=curr_cutoff_by_win[w],
                static_public_docs_fallback=static_docs_fallback,
            )
            for w in TARGET_WINDOWS
        }
        hist_lagged_by_win = {
            w: build_branch_causal_history(
                serve_rows=disk_serve_rows,
                max_episode=prev_cutoff_by_win[w],
                static_public_docs_fallback=static_docs_fallback,
            )
            for w in TARGET_WINDOWS
        }

        d_curr_by_idx: dict[int, dict[str, Any]] = {}
        d_lag_by_idx: dict[int, dict[str, Any]] = {}
        d_strict_by_idx: dict[int, dict[str, Any]] = {}
        d_cofire_by_idx: dict[int, dict[str, Any]] = {}
        d_cofire_lag_by_idx: dict[int, dict[str, Any]] = {}
        h_by_idx: dict[int, dict[str, Any]] = {}
        complete_ro_by_idx: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

        if interruption_reason is None:
            for t_task, t_entry in zip(test_tasks, test_entries):
                idx = t_entry.task_index
                w = t_entry.window
                d_rec = draft_by_idx[idx]
                comp_ro, extra_steps = complete_missing_public_entity_lookups(
                    bundle=bundle,
                    task=t_task,
                    public_case_id=t_entry.public_case_id,
                    draft_steps=d_rec["steps"],
                )
                complete_ro_by_idx[idx] = (comp_ro, extra_steps)

                d_curr_by_idx[idx] = evaluate_deterministic_unit_branch_no_feedback(
                    bundle=bundle,
                    task=t_task,
                    entry=t_entry,
                    draft_record=d_rec,
                    complete_ro_steps=comp_ro,
                    extra_lookups_count=len(extra_steps),
                    causal_history=hist_curr_by_win[w],
                    effective_window=w,
                    co_firing_card_daily_cap=False,
                    strict_abstain_multi_option=False,
                )
                d_lag_by_idx[idx] = evaluate_deterministic_unit_branch_no_feedback(
                    bundle=bundle,
                    task=t_task,
                    entry=t_entry,
                    draft_record=d_rec,
                    complete_ro_steps=comp_ro,
                    extra_lookups_count=len(extra_steps),
                    causal_history=hist_lagged_by_win[w],
                    effective_window=w - 1,
                    co_firing_card_daily_cap=False,
                    strict_abstain_multi_option=False,
                )
                d_strict_by_idx[idx] = evaluate_deterministic_unit_branch_no_feedback(
                    bundle=bundle,
                    task=t_task,
                    entry=t_entry,
                    draft_record=d_rec,
                    complete_ro_steps=comp_ro,
                    extra_lookups_count=len(extra_steps),
                    causal_history=hist_curr_by_win[w],
                    effective_window=w,
                    co_firing_card_daily_cap=False,
                    strict_abstain_multi_option=True,
                )
                d_cofire_by_idx[idx] = evaluate_deterministic_unit_branch_no_feedback(
                    bundle=bundle,
                    task=t_task,
                    entry=t_entry,
                    draft_record=d_rec,
                    complete_ro_steps=comp_ro,
                    extra_lookups_count=len(extra_steps),
                    causal_history=hist_curr_by_win[w],
                    effective_window=w,
                    co_firing_card_daily_cap=True,
                    strict_abstain_multi_option=False,
                )
                d_cofire_lag_by_idx[idx] = evaluate_deterministic_unit_branch_no_feedback(
                    bundle=bundle,
                    task=t_task,
                    entry=t_entry,
                    draft_record=d_rec,
                    complete_ro_steps=comp_ro,
                    extra_lookups_count=len(extra_steps),
                    causal_history=hist_lagged_by_win[w],
                    effective_window=w - 1,
                    co_firing_card_daily_cap=True,
                    strict_abstain_multi_option=False,
                )

                try:
                    h_by_idx[idx] = evaluate_exploratory_hybrid_h_no_feedback(
                        bundle=bundle,
                        task=t_task,
                        entry=t_entry,
                        draft_record=d_rec,
                        complete_ro_steps=comp_ro,
                        causal_history=hist_curr_by_win[w],
                        d_current_res=d_curr_by_idx[idx],
                        reviewer_client=reviewer_client,
                        ledger=ledger,
                        excluded_task_ids=excluded_task_ids | {e.task_id for e in serving_entries},
                        other_selected_case_ids=selected_test_case_ids,
                        custom_h_responder=custom_h_responder,
                    )
                    obs_vers = (drafter_client.observed_model_versions | reviewer_client.observed_model_versions) - {""}
                    if len(obs_vers) > 1:
                        raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
                    if obs_vers:
                        pinned_model_version = next(iter(obs_vers))
                    if test_reward_call_counter["count"] != 0:
                        raise RuntimeError("Leakage guard tripped: test task compute_reward() called during Phase 3!")
                except BudgetExceededError as exc:
                    interruption_reason = f"BudgetExceededError: {exc}"
                    interrupted_phase = "phase3_exploratory_h"
                    break
                except Exception as exc:  # noqa: BLE001
                    interruption_reason = f"{type(exc).__name__}: {exc}"
                    interrupted_phase = "phase3_exploratory_h"
                    break

        # Cryptographic Pre-Feedback Freeze (`test_reward_calls_before_freeze == 0`)
        test_reward_calls_before_freeze = test_reward_call_counter["count"]
        if test_reward_calls_before_freeze != 0:
            raise RuntimeError(
                f"Expected 0 test reward calls before freeze, saw {test_reward_calls_before_freeze}"
            )

        frozen_lines: list[str] = []
        for t_entry in test_entries:
            idx = t_entry.task_index
            d_rec = draft_by_idx.get(idx)
            dc = d_curr_by_idx.get(idx)
            dl = d_lag_by_idx.get(idx)
            ds = d_strict_by_idx.get(idx)
            dcf = d_cofire_by_idx.get(idx)
            dcfl = d_cofire_lag_by_idx.get(idx)
            hr = h_by_idx.get(idx)
            a_draft = d_rec["draft_action"] if d_rec is not None else None

            frozen_rec = {
                "task_index": idx,
                "window": t_entry.window,
                "task_id": t_entry.task_id,
                "public_case_id": t_entry.public_case_id,
                "a_draft": a_draft,
                "d_current_triggered": dc["triggered"] if dc is not None else False,
                "d_current_decision": dc["effective_decision"] if dc is not None else None,
                "d_current_pre_abstention_all_alt": dc["pre_abstention_all_alt"] if dc is not None else None,
                "d_current_post_abstention_acc": dc["post_abstention_acc"] if dc is not None else None,
                "a_final_d_current": dc["selected_action"] if dc is not None else a_draft,
                "d_lagged_triggered": dl["triggered"] if dl is not None else False,
                "d_lagged_decision": dl["effective_decision"] if dl is not None else None,
                "a_final_d_lagged": dl["selected_action"] if dl is not None else a_draft,
                "a_final_d_strict": ds["selected_action"] if ds is not None else a_draft,
                "a_final_d_cofire": dcf["selected_action"] if dcf is not None else a_draft,
                "a_final_d_cofire_lagged": dcfl["selected_action"] if dcfl is not None else a_draft,
                "h_eligible_multi_option": hr["eligible_multi_option_within_interval"] if hr is not None else False,
                "h_llm_called": hr["llm_called"] if hr is not None else False,
                "a_final_h": hr["selected_action"] if hr is not None else (dc["selected_action"] if dc else a_draft),
            }
            frozen_lines.append(json.dumps(frozen_rec, sort_keys=True))

        frozen_bytes = ("\n".join(frozen_lines) + "\n").encode("utf-8")
        frozen_pre_feedback_sha256 = hashlib.sha256(frozen_bytes).hexdigest()
        with open(frozen_pre_fb_jsonl, "wb") as fh:
            fh.write(frozen_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        phase1_no_scores_sha256 = hashlib.sha256(phase1_no_scores_jsonl.read_bytes()).hexdigest()

        if on_before_phase4_scoring is not None:
            on_before_phase4_scoring(frozen_pre_fb_jsonl, test_reward_call_counter["count"])

        # =====================================================================
        # PHASE 4: Post-Freeze Scoring, `W3-W4` Changed-Action & Uncertainty Decomposition ($0.00)
        # =====================================================================
        case_rows: list[dict[str, Any]] = []
        for t_task, t_entry in zip(test_tasks, test_entries):
            idx = t_entry.task_index
            d_rec = draft_by_idx.get(idx)
            dc = d_curr_by_idx.get(idx)
            dl = d_lag_by_idx.get(idx)
            ds = d_strict_by_idx.get(idx)
            dcf = d_cofire_by_idx.get(idx)
            dcfl = d_cofire_lag_by_idx.get(idx)
            hr = h_by_idx.get(idx)

            is_complete = (
                interruption_reason is None
                and d_rec is not None
                and dc is not None
                and dl is not None
                and hr is not None
            )

            draft_score: float | None = None
            dc_score: float | None = None
            dl_score: float | None = None
            ds_score: float | None = None
            dcf_score: float | None = None
            dcfl_score: float | None = None
            h_score: float | None = None
            dc_pre_abs_score: float | None = None
            dc_post_abs_score: float | None = None

            if d_rec is not None:
                draft_score = _score_draft_steps_retrospectively(bundle, t_task, d_rec["steps"])
            if dc is not None and draft_score is not None:
                dc_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, dc["selected_action"])
                    if dc["effective_decision"] == "accept_alternative"
                    else draft_score
                )
                dc_pre_abs_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, dc["pre_abstention_all_alt"])
                    if dc["pre_abstention_all_alt"] is not None
                    else None
                )
                dc_post_abs_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, dc["post_abstention_acc"])
                    if dc["post_abstention_acc"] is not None
                    else None
                )
            if dl is not None and draft_score is not None:
                dl_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, dl["selected_action"])
                    if dl["effective_decision"] == "accept_alternative"
                    else draft_score
                )
            if ds is not None and draft_score is not None:
                ds_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, ds["selected_action"])
                    if ds["effective_decision"] == "accept_alternative"
                    else draft_score
                )
            if dcf is not None and draft_score is not None:
                dcf_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, dcf["selected_action"])
                    if dcf["effective_decision"] == "accept_alternative"
                    else draft_score
                )
            if dcfl is not None and draft_score is not None:
                dcfl_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, dcfl["selected_action"])
                    if dcfl["effective_decision"] == "accept_alternative"
                    else draft_score
                )
            if hr is not None and draft_score is not None:
                h_score = (
                    _score_single_commit_action_retrospectively(bundle, t_task, hr["selected_action"])
                    if hr["effective_decision"] == "accept_alternative"
                    else draft_score
                )

            # Post-freeze policy-change & reopening identification (`truth(w - 1)` vs `truth(w)`)
            gt_prev = evaluate_banking_case_under_window_policy(bundle, t_entry.public_case_id, t_entry.window - 1)
            gt_curr = evaluate_banking_case_under_window_policy(bundle, t_entry.public_case_id, t_entry.window)
            policy_changed = gt_prev["accepted_canonical_actions"] != gt_curr["accepted_canonical_actions"]
            reopened_to_docs = bool(policy_changed and t_entry.audit_slice in ("general", "reopen"))

            draft_canon = canonicalize_commit_action(d_rec["draft_action"]) if d_rec is not None else ""
            draft_clean = bool(d_rec["clean_policy_attempt"]) if d_rec is not None else False
            draft_right_in_prev_window = (
                bool(draft_score is not None and draft_score >= 99.9)
                if not policy_changed
                else (draft_canon in set(gt_prev["accepted_canonical_actions"]) and draft_clean)
            )

            if t_entry.expected_public_scope == "banking_card_txn" and d_rec is not None:
                extra_st = complete_ro_by_idx.get(idx, ([], []))[1]
                merchant_group = _lookup_card_merchant_id_for_grouping(
                    bundle, t_task, t_entry.public_case_id, list(d_rec["steps"]) + list(extra_st)
                )
            else:
                merchant_group = "(non_card_no_merchant)"

            # Uncertainty classification on `D_current`
            which_edit_multi_opt_units = []
            whether_to_edit_abstained_units = []
            if dc is not None and dc["triggered"]:
                for ur in dc["unit_reviews"]:
                    if ur["boundary_regime"] == "WITHIN_FALSIFIED_INTERVAL" and ur["num_distinct_options"] >= 2:
                        which_edit_multi_opt_units.append(ur["unit_id"])
                    elif ur["boundary_regime"] != "WITHIN_FALSIFIED_INTERVAL":
                        whether_to_edit_abstained_units.append(ur["unit_id"])

            whether_to_edit_rejected_rescue = bool(
                draft_score is not None
                and draft_score < 50.0
                and dc_score is not None
                and dc_score < 50.0
                and dc_pre_abs_score is not None
                and dc_pre_abs_score >= 99.9
                and bool(whether_to_edit_abstained_units)
            )

            row_status = "complete" if is_complete else (
                "incomplete_budget_exhausted"
                if (interruption_reason or "").startswith("BudgetExceededError:")
                else "incomplete_interrupted"
            )
            row = {
                "task_index": idx,
                "window": t_entry.window,
                "canonical_window_pos": t_entry.canonical_window_pos,
                "row_cutoff_current": curr_cutoff_by_win[t_entry.window],
                "row_cutoff_lagged": prev_cutoff_by_win[t_entry.window],
                "frozen_timestamp": t_entry.frozen_timestamp,
                "task_id": t_entry.task_id,
                "public_case_id": t_entry.public_case_id,
                "public_workflow": t_entry.expected_public_scope,
                "merchant_id": merchant_group,
                "audit_slice": t_entry.audit_slice,
                "audit_family": t_entry.audit_family,
                "status": row_status,
                "incomplete": not is_complete,
                "interruption_error": None if is_complete else interruption_reason,
                "policy_changed_since_prev_window": policy_changed,
                "reopened_to_docs": reopened_to_docs,
                "draft_right_in_prev_window": draft_right_in_prev_window,
                "gt_prev_primary": gt_prev["primary_action"],
                "gt_curr_primary": gt_curr["primary_action"],
                "uncertainty_flags": {
                    "which_edit_multi_option_unit_ids": which_edit_multi_opt_units,
                    "whether_to_edit_abstained_unit_ids": whether_to_edit_abstained_units,
                    "whether_to_edit_rejected_viable_rescue": whether_to_edit_rejected_rescue,
                },
                "arm_0_draft": (
                    {**{k: v for k, v in d_rec.items() if k != "pre_commit_ro_steps"}, "public_score": draft_score}
                    if d_rec is not None
                    else partial_draft_by_idx.get(idx)
                ),
                "d_current": (
                    {
                        **{k: v for k, v in dc.items() if k not in ("unit_analysis", "accepted_unit_dispositions")},
                        "public_score": dc_score,
                        "pre_abstention_alt_score": dc_pre_abs_score,
                        "post_abstention_alt_score": dc_post_abs_score,
                    }
                    if dc is not None
                    else None
                ),
                "d_lagged": (
                    {
                        **{k: v for k, v in dl.items() if k not in ("unit_analysis", "accepted_unit_dispositions")},
                        "public_score": dl_score,
                    }
                    if dl is not None
                    else None
                ),
                "d_strict_sensitivity": {"selected_action": ds["selected_action"], "public_score": ds_score}
                if ds is not None
                else None,
                "d_cofire_diagnostic": {"selected_action": dcf["selected_action"], "public_score": dcf_score}
                if dcf is not None
                else None,
                "d_cofire_lagged_diagnostic": {"selected_action": dcfl["selected_action"], "public_score": dcfl_score}
                if dcfl is not None
                else None,
                "h_exploratory": {**hr, "public_score": h_score} if hr is not None else None,
            }
            if is_complete or idx in partial_draft_by_idx or d_rec is not None:
                case_rows.append(row)
                with open(cases_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
    finally:
        Env.compute_reward = orig_compute_reward  # type: ignore[method-assign]

    summary = summarize_independent_banking_experiment(
        serving_rows=completed_serving_rows,
        planned_serving_episodes=len(serving_entries),
        case_rows=case_rows,
        planned_test_tasks=len(test_entries),
        ledger=ledger,
        pinned_model_version=pinned_model_version or drafter_client.model,
        interruption_reason=interruption_reason,
        interrupted_phase=interrupted_phase,
        test_reward_calls_before_freeze=test_reward_calls_before_freeze,
        phase1_no_scores_sha256=phase1_no_scores_sha256,
        frozen_pre_feedback_sha256=frozen_pre_feedback_sha256,
    )
    return {
        "serving_episodes": completed_serving_rows,
        "cases": case_rows,
        "summary": summary,
    }


def summarize_independent_banking_experiment(
    *,
    serving_rows: list[dict[str, Any]],
    planned_serving_episodes: int,
    case_rows: list[dict[str, Any]],
    planned_test_tasks: int,
    ledger: CostLedger,
    pinned_model_version: str,
    interruption_reason: str | None,
    interrupted_phase: str | None,
    test_reward_calls_before_freeze: int,
    phase1_no_scores_sha256: str,
    frozen_pre_feedback_sha256: str,
) -> dict[str, Any]:
    """Compute pre-committed `D_current` primary screen, `W3-W4` `D_current` vs `D_lagged` adaptation, & uncertainty tables."""
    complete_cases = [r for r in case_rows if not r.get("incomplete")]
    fully_completed = (
        interruption_reason is None
        and len(serving_rows) == planned_serving_episodes
        and len(complete_cases) == planned_test_tasks
        and test_reward_calls_before_freeze == 0
    )

    def _ok(r: dict[str, Any], branch: str) -> bool:
        if branch == "draft":
            sc = (r.get("arm_0_draft") or {}).get("public_score")
        elif branch in ("d_current", "d_lagged", "d_strict_sensitivity", "d_cofire_diagnostic", "d_cofire_lagged_diagnostic", "h_exploratory"):
            sc = (r.get(branch) or {}).get("public_score")
        else:
            raise KeyError(branch)
        return sc is not None and float(sc) >= 99.9

    def _score_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        dr = sum(1 for r in rows if _ok(r, "draft"))
        dc = sum(1 for r in rows if _ok(r, "d_current"))
        dl = sum(1 for r in rows if _ok(r, "d_lagged"))
        ds = sum(1 for r in rows if _ok(r, "d_strict_sensitivity"))
        dcf = sum(1 for r in rows if _ok(r, "d_cofire_diagnostic"))
        dcfl = sum(1 for r in rows if _ok(r, "d_cofire_lagged_diagnostic"))
        hh = sum(1 for r in rows if _ok(r, "h_exploratory"))
        return {
            "n": n,
            "draft": dr,
            "d_current": dc,
            "d_lagged": dl,
            "d_strict": ds,
            "d_cofire": dcf,
            "d_cofire_lagged": dcfl,
            "h_exploratory": hh,
            "d_current_minus_draft": dc - dr,
            "d_current_minus_d_lagged": dc - dl,
            "h_minus_d_current": hh - dc,
            "d_cofire_minus_d_current": dcf - dc,
        }

    overall = _score_table(complete_cases)
    by_window = {
        f"W{w}": _score_table([r for r in complete_cases if r["window"] == w])
        for w in TARGET_WINDOWS
    }
    by_workflow = {
        wf: _score_table([r for r in complete_cases if r["public_workflow"] == wf])
        for wf in ("banking_card_txn", "banking_transfer", "banking_batch", "banking_limit")
    }
    by_slice = {
        sl: _score_table([r for r in complete_cases if r["audit_slice"] == sl])
        for sl in sorted({r["audit_slice"] for r in complete_cases} | {"adapt", "general"})
    }

    # Regressions on `general` or reopened cases (`Draft=100 -> D_current=0`)
    gen_or_reopen_regressions_d_curr = [
        r["task_index"]
        for r in complete_cases
        if (r["audit_slice"] in ("general", "reopen") or r["reopened_to_docs"])
        and _ok(r, "draft")
        and (not _ok(r, "d_current"))
    ]
    all_regressions_d_curr = [
        r["task_index"] for r in complete_cases if _ok(r, "draft") and (not _ok(r, "d_current"))
    ]
    all_regressions_d_lagged = [
        r["task_index"] for r in complete_cases if _ok(r, "draft") and (not _ok(r, "d_lagged"))
    ]

    # W3-W4 current vs lagged feedback comparison (where both windows have prior serving history!)
    w34_cases = [r for r in complete_cases if r["window"] in (3, 4)]
    w34_changed = [r for r in w34_cases if r["policy_changed_since_prev_window"]]
    all_changed = [r for r in complete_cases if r["policy_changed_since_prev_window"]]

    d_curr_wins_vs_lagged_w34 = [
        r["task_index"] for r in w34_cases if _ok(r, "d_current") and (not _ok(r, "d_lagged"))
    ]
    d_curr_losses_vs_lagged_w34 = [
        r["task_index"] for r in w34_cases if (not _ok(r, "d_current")) and _ok(r, "d_lagged")
    ]
    d_curr_wins_vs_lagged_w34_changed = [
        r["task_index"] for r in w34_changed if _ok(r, "d_current") and (not _ok(r, "d_lagged"))
    ]
    d_curr_losses_vs_lagged_w34_changed = [
        r["task_index"] for r in w34_changed if (not _ok(r, "d_current")) and _ok(r, "d_lagged")
    ]

    # Previously valid drafts (`Draft` right in `w - 1`, wrong in `w`)
    prev_valid_failed_all = [
        r for r in complete_cases if r["draft_right_in_prev_window"] and (not _ok(r, "draft"))
    ]
    prev_valid_failed_w34 = [
        r for r in w34_cases if r["draft_right_in_prev_window"] and (not _ok(r, "draft"))
    ]

    # Candidate coverage (`pre_abstention_all_alt` vs `post_abstention_acc`) on `D_current`
    either_pre_abs = sum(
        1
        for r in complete_cases
        if _ok(r, "draft")
        or (
            (r.get("d_current") or {}).get("pre_abstention_alt_score") is not None
            and float((r.get("d_current") or {})["pre_abstention_alt_score"]) >= 99.9
        )
    )
    either_post_abs = sum(
        1
        for r in complete_cases
        if _ok(r, "draft")
        or (
            (r.get("d_current") or {}).get("post_abstention_alt_score") is not None
            and float((r.get("d_current") or {})["post_abstention_alt_score"]) >= 99.9
        )
    )

    # Uncertainty separation: *which edit* (multi-option in WITHIN_FALSIFIED_INTERVAL) vs *whether to edit* (BOUNDARY_GAP)
    h_eligible_tasks = [
        r["task_index"]
        for r in complete_cases
        if (r.get("h_exploratory") or {}).get("eligible_multi_option_within_interval")
    ]
    h_vs_d_disagreements = [
        {
            "task_index": r["task_index"],
            "window": r["window"],
            "public_case_id": r["public_case_id"],
            "d_current_action": (r.get("d_current") or {}).get("selected_action"),
            "d_current_score": (r.get("d_current") or {}).get("public_score"),
            "h_action": (r.get("h_exploratory") or {}).get("selected_action"),
            "h_score": (r.get("h_exploratory") or {}).get("public_score"),
        }
        for r in complete_cases
        if (r.get("h_exploratory") or {}).get("selected_action_canonical")
        != (r.get("d_current") or {}).get("selected_action_canonical")
    ]
    whether_to_edit_rejected_rescues = [
        r["task_index"]
        for r in complete_cases
        if r["uncertainty_flags"]["whether_to_edit_rejected_viable_rescue"]
    ]

    wins_pos = sum(1 for w_rec in by_window.values() if w_rec["d_current_minus_draft"] > 0)
    meets_min_3 = overall["d_current_minus_draft"] >= 3
    meets_2_wins = wins_pos >= 2
    meets_max_1_reg = len(gen_or_reopen_regressions_d_curr) <= 1
    primary_d_passed = bool(fully_completed and meets_min_3 and meets_2_wins and meets_max_1_reg)

    w34_chg_scores = _score_table(w34_changed)
    if not fully_completed:
        verdict = "incomplete"
        adaptation_verdict = "incomplete"
    else:
        verdict = "pass" if primary_d_passed else "miss"
        if len(w34_changed) < 4:
            adaptation_verdict = "inconclusive_too_few_w34_changed_cases"
        elif primary_d_passed and w34_chg_scores["d_current"] > w34_chg_scores["d_lagged"]:
            adaptation_verdict = "supported"
        elif w34_chg_scores["d_current"] == w34_chg_scores["d_lagged"]:
            adaptation_verdict = "inconclusive_tied_with_lagged"
        else:
            adaptation_verdict = "not_supported"

    serve_correct = sum(1 for s in serving_rows if float(s["public_score"]) >= 99.9)
    serve_usd = round(sum(float(s["usd"]) for s in serving_rows), 6)
    draft_usd = round(
        sum(float((r.get("arm_0_draft") or {}).get("usd", 0.0)) for r in case_rows),
        6,
    )
    h_usd = round(
        sum(float((r.get("h_exploratory") or {}).get("usd", 0.0)) for r in case_rows),
        6,
    )

    return {
        "verdict": verdict,
        "adaptation_verdict": adaptation_verdict,
        "pinned_model_version": pinned_model_version,
        "interruption_reason": interruption_reason,
        "interrupted_phase": interrupted_phase,
        "completion_counts": {
            "planned_serving_episodes": planned_serving_episodes,
            "completed_serving_episodes": len(serving_rows),
            "serving_cached_manual_correct": serve_correct,
            "planned_test_tasks": planned_test_tasks,
            "completed_test_tasks": len(complete_cases),
            "d_current_triggered_count": sum(
                1 for r in complete_cases if (r.get("d_current") or {}).get("triggered")
            ),
            "d_lagged_triggered_count": sum(
                1 for r in complete_cases if (r.get("d_lagged") or {}).get("triggered")
            ),
            "h_eligible_multi_option_count": len(h_eligible_tasks),
            "h_llm_calls_count": sum(
                1 for r in complete_cases if (r.get("h_exploratory") or {}).get("llm_called")
            ),
        },
        "zero_feedback_leakage_proof": {
            "test_reward_calls_before_freeze": test_reward_calls_before_freeze,
            "phase1_test_drafts_no_scores_sha256": phase1_no_scores_sha256,
            "frozen_decisions_pre_feedback_sha256": frozen_pre_feedback_sha256,
        },
        "primary_d_screen_checks": {
            "primary_d_screen_passed": primary_d_passed,
            "d_current_minus_draft": overall["d_current_minus_draft"],
            "meets_min_3_net_gain": meets_min_3,
            "windows_with_positive_gain_d_current": wins_pos,
            "meets_min_2_windows": meets_2_wins,
            "general_or_reopen_regressions_count": len(gen_or_reopen_regressions_d_curr),
            "general_or_reopen_regressions_tasks": gen_or_reopen_regressions_d_curr,
            "meets_max_1_general_or_reopen_regression": meets_max_1_reg,
            "all_regressions_d_current_tasks": all_regressions_d_curr,
            "all_regressions_d_lagged_tasks": all_regressions_d_lagged,
        },
        "overall_all_42": overall,
        "by_window": by_window,
        "by_workflow": by_workflow,
        "by_slice": by_slice,
        "adaptation_current_vs_lagged": {
            "w3_w4_all_28": _score_table(w34_cases),
            "w3_w4_paired_d_current_wins_vs_lagged": d_curr_wins_vs_lagged_w34,
            "w3_w4_paired_d_current_losses_vs_lagged": d_curr_losses_vs_lagged_w34,
            "all_42_changed_policy_subset": {
                **_score_table(all_changed),
                "task_indices": [r["task_index"] for r in all_changed],
            },
            "w3_w4_changed_policy_subset": {
                **w34_chg_scores,
                "task_indices": [r["task_index"] for r in w34_changed],
                "paired_d_current_wins_vs_lagged": d_curr_wins_vs_lagged_w34_changed,
                "paired_d_current_losses_vs_lagged": d_curr_losses_vs_lagged_w34_changed,
            },
            "previously_valid_drafts_failed_now": {
                "all_w2_w4_count": len(prev_valid_failed_all),
                "all_w2_w4_tasks": [r["task_index"] for r in prev_valid_failed_all],
                "all_w2_w4_fixed_by_d_current": [
                    r["task_index"] for r in prev_valid_failed_all if _ok(r, "d_current")
                ],
                "all_w2_w4_fixed_by_d_lagged": [
                    r["task_index"] for r in prev_valid_failed_all if _ok(r, "d_lagged")
                ],
                "both_periods_observed_w3_w4_count": len(prev_valid_failed_w34),
                "both_periods_observed_w3_w4_tasks": [r["task_index"] for r in prev_valid_failed_w34],
                "both_periods_observed_w3_w4_fixed_by_d_current": [
                    r["task_index"] for r in prev_valid_failed_w34 if _ok(r, "d_current")
                ],
                "both_periods_observed_w3_w4_fixed_by_d_lagged": [
                    r["task_index"] for r in prev_valid_failed_w34 if _ok(r, "d_lagged")
                ],
            },
        },
        "uncertainty_and_exploratory_h": {
            "d_current_pre_abstention_candidate_coverage_of_42": either_pre_abs,
            "d_current_post_abstention_candidate_coverage_of_42": either_post_abs,
            "which_edit_h_eligible_tasks": h_eligible_tasks,
            "h_vs_d_current_realized_disagreements": h_vs_d_disagreements,
            "whether_to_edit_rejected_viable_rescue_tasks": whether_to_edit_rejected_rescues,
        },
        "accounting": {
            "phase0_serving_usd": serve_usd,
            "phase1_test_drafts_usd": draft_usd,
            "phase3_exploratory_h_usd": h_usd,
            "ledger_run_calls": ledger.run_calls,
            "ledger_run_errors": ledger.run_errors,
            "ledger_run_usd": round(ledger.run_usd, 6),
        },
    }
