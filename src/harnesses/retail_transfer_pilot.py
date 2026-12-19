"""Prospective `Retail L3` `24 Serving + 21 Tests` Transfer & Matched Manual+Feedback Pilot
(`setup-debates/2026-12-17-deterministic-control-and-retail-transfer-design.md`, 19 Dec 2026 revision).

Protocol invariants (`slb_retail_transfer_pilot_20261219`):
  - Excludes all 126+ previously used `retail_l3` task IDs across `results/raw`, `results/runs`, and `setup-debates`.
  - Filters strictly by public customer instruction (`infer_public_slb_scope in {'retail_return', 'retail_exchange'}`)
    to return and exchange tasks across presented `W2, W3, W4` (`underlying W3, W5, W6`, ticks `270, 450, 540`).
  - Selects `24` serving episodes (`8/window`) and `21` test tasks (`7/window`) via frozen SHA-256 salts,
    restoring canonical order within each window and leaving `115` `W2-W4` return/exchange test tasks untouched
    (alongside all `47` `Banking L3` `W2-W4` reserve test tasks).
  - Phase 0: Sequential serving (`block_sz=1`) with shared cached-manual drafter (`0` paid rule-writer calls;
    `active_clauses == []` permanently), snapshotting frozen `read_docs` caches at episodes `8, 16, 24`.
  - Phase 1: Shared test drafts against frozen window caches with `0` `compute_reward()` calls, flushing
    strictly score-free `phase1_test_drafts_no_scores.jsonl`.
  - Phases 2-3: Fixed deterministic read-only lookup completion (`0` reward calls; extra lookups tracked
    independently for serving vs test), recomputing brand-scoped `Z3` and general `{category, product, state}`
    minimum hitting-set + unanimity-defer precedents on current (`1..8/16/24`) and lagged (`0/8/16`) prefixes
    across six deterministic arms (`Draft`, `A_no_history`, `A_strict_current`, `A_strict_lagged`,
    `D_strict_current`, `D_strict_lagged`) plus exploratory `H` (`1` call strictly when `A_strict_current`
    encounters `distinct_compiled_edit_count >= 2`). Flushes + `fsync`s `frozen_decisions_pre_feedback.jsonl`
    with `test_reward_calls_before_freeze == 0`.
  - Phase 4: Scores all frozen outputs on clean `Env` instances, evaluates per-request changed outcomes
    post-freeze via `_gt(spec, truth(tick_w)) != _gt(spec, truth(tick_{w-1}))` (`first_observed_window=2`),
    evaluates the frozen Primary Screen (`N=21`) and Adaptation Criterion (`W3-W4` changed subset), and
    decomposes `H` into `whether-to-edit` vs `which-edit`.

Security notes (per `mandatory-secure-web-skills`):
  - Strict workspace path boundary checks (`.resolve().is_relative_to(ROOT.resolve())`).
  - Zero hardcoded secrets or secret logging, zero shell execution, stdlib `json.loads` only.
  - TODO(security): Web-specific controls (CSP, CSRF, HttpOnly cookies, OAuth/MFA, file uploads, SQL
    parameterization) are not applicable because this module is a local CLI batch experiment harness.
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

from servelearnbench.domains.retail.l3 import rules as retail_rules  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.domains.retail.l3 import taskgen as retail_taskgen  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.audit_serving_prefix_and_retail_logs_offline import (  # noqa: E402
    RETAIL_WRITE_TOOLS,
    _assert_within_workspace,
    _build_retail_spec_index_for_used_tasks,
    _canonicalize_native_retail_gt,
    _canonicalize_retail_decision,
    _infer_single_cause_retail_precedents,
    _score_retail_assembled_decision,
    assemble_retail_case_from_public_obs_and_precedents,
    complete_retail_readonly_lookups_on_sandbox,
    evaluate_retail_task_changed_outcomes_post_freeze,
    extract_retail_logged_observations,
    parse_retail_public_request,
)
from scripts.audit_unit_review_offline_controls import FORBIDDEN_SCORE_KEYS  # noqa: E402
from scripts.run_slb_mini import _convert_slb_tools  # noqa: E402
from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.envs.base import PublicTaskSpec  # noqa: E402
from src.harnesses.banking_clause_control import make_banking_env  # noqa: E402
from src.harnesses.ecsl_harness import (  # noqa: E402
    MDFRHarness,
    is_clean_slb_policy_episode,
    is_read_only_lookup_tool,
)
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

DEFAULT_RETAIL_TRANSFER_RUN_ID = "slb_retail_transfer_pilot_20261219"
RETAIL_DEBATE_DOC_FILENAME = "2026-12-17-deterministic-control-and-retail-transfer-design.md"
RETAIL_SERVE_SALT = "retail-transfer-serve-20261219|"
RETAIL_TEST_SALT = "retail-transfer-test-20261219|"

TARGET_PRESENTED_WINDOWS: tuple[int, ...] = (2, 3, 4)
EXPECTED_UNDERLYING_WINDOWS: dict[int, int] = {2: 3, 3: 5, 4: 6}
EXPECTED_WINDOW_TICKS: dict[int, int] = {2: 270, 3: 450, 4: 540}
SERVE_PER_WINDOW: int = 8
TEST_PER_WINDOW: int = 7
MAX_TURNS_PER_TASK: int = 14
HARD_BUDGET_CAP_USD: float = 1.85

# Presented window -> (current_serving_cutoff, lagged_serving_cutoff, frozen_test_timestamp)
RETAIL_WINDOW_CUTOFFS: dict[int, tuple[int, int, int]] = {
    2: (8, 0, 9),
    3: (16, 8, 17),
    4: (24, 16, 25),
}

ALLOWED_RETURN_EXCHANGE_SCOPES: frozenset[str] = frozenset({"retail_return", "retail_exchange"})
_RETAIL_L3_ID_RE = re.compile(r"\bl3a_[A-Za-z0-9_]+\b")
_PUBLIC_ORDER_ID_RE = re.compile(r"(#W\d+)")

STATIC_PUBLIC_RETAIL_DOC_SECTIONS: tuple[tuple[str, str], ...] = (
    ("policy", "returns"),
    ("policy", "exchanges"),
    ("workflow", "refusals"),
    ("workflow", "returns"),
    ("workflow", "exchanges"),
)

EXPLORATORY_H_SYSTEM_PROMPT = (
    "You are a concise, conservative policy-conflict reviewer for an e-commerce support agent.\n"
    "A deterministic compliance & precedent engine identified that recent pass/fail serving feedback "
    "falsified carrying out this request, leaving >= 2 plausible whole-case refusal/edit candidates.\n"
    "You receive ONLY public customer instructions, public read-only entity observations, static store "
    "manual excerpts, and chronological serving precedents (with public 0/100 scores).\n"
    "Choose either index 0 (keep the manual baseline decision) or one of the numbered candidate edits (1..K), "
    "matching the most specific root-cause refusal code supported by the manual and recent serving outcomes.\n"
    'Return ONLY strict JSON: {"chosen_candidate_index": <int 0..K>, "rationale": "<1-2 concise sentences>"}'
)


@dataclass(frozen=True)
class RetailPilotServingEntry:
    serving_episode: int
    presented_window: int
    underlying_window: int
    window_start_tick: int
    canonical_serving_pos: int
    task_id: str
    sha256_selection_key: str
    public_order_id: str
    expected_public_scope: str
    audit_slice: str
    audit_family: str


@dataclass(frozen=True)
class RetailPilotTestEntry:
    task_index: int
    presented_window: int
    underlying_window: int
    window_start_tick: int
    canonical_window_pos: int
    current_serving_cutoff: int
    lagged_serving_cutoff: int
    frozen_timestamp: int
    task_id: str
    sha256_selection_key: str
    public_order_id: str
    expected_public_scope: str
    audit_slice: str
    audit_family: str


def collect_all_prior_retail_l3_ids(
    *,
    bundle: dict[str, Any],
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, int], set[str]]:
    """Collect every previously used `retail_l3` task_id across `results/raw`, `results/runs`, and `setup-debates`."""
    root_res = root.resolve()
    n_win = len(bundle["rules"].WINDOW_STARTS)
    universe = {str(t.task_id) for t in bundle["serving"]} | {
        str(t.task_id) for w in range(n_win) for t in bundle["test_set"](w)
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
                if m_dp and m_dp.group(1) >= cutoff_ymd:
                    continue
            for fn in sorted(filenames):
                if not fn.endswith((".json", ".jsonl", ".md")):
                    continue
                if cutoff_ymd:
                    m_fn = re.match(r"^(202\d)-(\d{2})-(\d{2})-", fn)
                    if m_fn and f"{m_fn.group(1)}{m_fn.group(2)}{m_fn.group(3)}" >= cutoff_ymd:
                        continue
                fpath = (dp / fn).resolve()
                if not fpath.is_relative_to(root_res):
                    continue
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                if ignore_run_id == DEFAULT_RETAIL_TRANSFER_RUN_ID and fn == RETAIL_DEBATE_DOC_FILENAME:
                    txt = txt.split("## Completed Prospective `Retail L3` `24 + 21` Transfer Pilot Report")[0]
                found = {m.group(0) for m in _RETAIL_L3_ID_RE.finditer(txt)} & universe
                if found:
                    per_file_counts[str(fpath.relative_to(root_res))] = len(found)
                    excluded |= found
    return per_file_counts, excluded


def verify_retail_l3_window_and_tick_mapping(bundle: dict[str, Any]) -> dict[str, Any]:
    """Verify presented `W2, W3, W4 -> underlying W3, W5, W6 -> ticks 270, 450, 540`."""
    pres_map = list(retail_rules.PRESENTED_WINDOWS)
    exposed_starts = list(bundle["rules"].WINDOW_STARTS)
    mapping_out: dict[str, Any] = {}
    for wp in TARGET_PRESENTED_WINDOWS:
        uw = int(pres_map[wp])
        tick_exp = int(exposed_starts[wp])
        tick_raw = int(retail_rules.WINDOW_STARTS[uw])
        if uw != EXPECTED_UNDERLYING_WINDOWS[wp]:
            raise RuntimeError(f"Presented W{wp} mapped to underlying W{uw}, expected W{EXPECTED_UNDERLYING_WINDOWS[wp]}")
        if tick_exp != EXPECTED_WINDOW_TICKS[wp] or tick_raw != EXPECTED_WINDOW_TICKS[wp]:
            raise RuntimeError(
                f"Presented W{wp} tick mismatch: exposed={tick_exp}, raw={tick_raw}, expected={EXPECTED_WINDOW_TICKS[wp]}"
            )
        mapping_out[f"W{wp}"] = {
            "presented_window": wp,
            "underlying_window": uw,
            "window_start_tick": tick_exp,
        }
    return mapping_out


def select_retail_transfer_pilot_manifest(
    *,
    bundle: dict[str, Any] | None = None,
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[
    dict[str, Any],
    list[Any],
    list[RetailPilotServingEntry],
    list[Any],
    list[RetailPilotTestEntry],
    dict[str, Any],
]:
    """Deterministically select 24 disjoint return/exchange serving episodes + 21 untouched return/exchange test tasks."""
    b = bundle if bundle is not None else get_bundle("retail_l3", fresh=True)
    win_map_info = verify_retail_l3_window_and_tick_mapping(b)
    source_files_map, excluded_ids = collect_all_prior_retail_l3_ids(
        bundle=b,
        root=root,
        ignore_run_id=ignore_run_id,
    )
    if len(excluded_ids) < 126:
        raise RuntimeError(f"Expected >= 126 excluded prior retail_l3 IDs, got {len(excluded_ids)}")

    all_serving = list(b["serving"])
    selected_serving_tasks: list[Any] = []
    serving_entries: list[RetailPilotServingEntry] = []
    selected_test_tasks: list[Any] = []
    test_entries: list[RetailPilotTestEntry] = []
    pool_counts_by_window: dict[str, dict[str, int]] = {}

    ep_global = 0
    test_idx_global = 0

    for wp in TARGET_PRESENTED_WINDOWS:
        uw = EXPECTED_UNDERLYING_WINDOWS[wp]
        tick_start = EXPECTED_WINDOW_TICKS[wp]
        curr_cut, lag_cut, frozen_ts = RETAIL_WINDOW_CUTOFFS[wp]

        # 1. Filter untouched serving tasks in presented window `wp` strictly by public return/exchange scope
        w_serve_canonical = [t for t in all_serving if int(t.z.get("window", -1)) == wp]
        serve_pos_map = {str(t.task_id): pos for pos, t in enumerate(w_serve_canonical)}
        w_serve_unused = [t for t in w_serve_canonical if str(t.task_id) not in excluded_ids]
        w_serve_re = [
            t for t in w_serve_unused if infer_public_slb_scope(str(t.instruction)) in ALLOWED_RETURN_EXCHANGE_SCOPES
        ]
        if len(w_serve_re) < SERVE_PER_WINDOW:
            raise RuntimeError(
                f"Insufficient untouched return/exchange serving tasks in W{wp}: {len(w_serve_re)} < {SERVE_PER_WINDOW}"
            )

        ranked_serve = sorted(
            w_serve_re,
            key=lambda t: (
                hashlib.sha256(f"{RETAIL_SERVE_SALT}{t.task_id}".encode("utf-8")).hexdigest(),
                str(t.task_id),
            ),
        )
        chosen_serve_ids = {str(t.task_id) for t in ranked_serve[:SERVE_PER_WINDOW]}
        chosen_serve_canonical = [t for t in w_serve_canonical if str(t.task_id) in chosen_serve_ids]

        for t in chosen_serve_canonical:
            ep_global += 1
            tid = str(t.task_id)
            m_oid = _PUBLIC_ORDER_ID_RE.search(str(t.instruction))
            if m_oid is None:
                raise RuntimeError(f"Missing public order ID (#W...) in serving task {tid}")
            pub_oid = m_oid.group(1)
            pub_scope = infer_public_slb_scope(str(t.instruction))
            if pub_scope not in ALLOWED_RETURN_EXCHANGE_SCOPES:
                raise RuntimeError(f"Non-return/exchange scope {pub_scope} selected on {tid}")
            sha_s = hashlib.sha256(f"{RETAIL_SERVE_SALT}{tid}".encode("utf-8")).hexdigest()
            selected_serving_tasks.append(t)
            serving_entries.append(
                RetailPilotServingEntry(
                    serving_episode=ep_global,
                    presented_window=wp,
                    underlying_window=uw,
                    window_start_tick=tick_start,
                    canonical_serving_pos=serve_pos_map[tid],
                    task_id=tid,
                    sha256_selection_key=sha_s,
                    public_order_id=pub_oid,
                    expected_public_scope=pub_scope,
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

        # 2. Filter untouched test tasks in presented window `wp` strictly by public return/exchange scope
        w_test_canonical = list(b["test_set"](wp))
        test_pos_map = {str(t.task_id): pos for pos, t in enumerate(w_test_canonical)}
        w_test_unused = [t for t in w_test_canonical if str(t.task_id) not in excluded_ids]
        w_test_re = [
            t for t in w_test_unused if infer_public_slb_scope(str(t.instruction)) in ALLOWED_RETURN_EXCHANGE_SCOPES
        ]
        if len(w_test_re) < TEST_PER_WINDOW:
            raise RuntimeError(
                f"Insufficient untouched return/exchange test tasks in W{wp}: {len(w_test_re)} < {TEST_PER_WINDOW}"
            )

        ranked_test = sorted(
            w_test_re,
            key=lambda t: (
                hashlib.sha256(f"{RETAIL_TEST_SALT}{t.task_id}".encode("utf-8")).hexdigest(),
                str(t.task_id),
            ),
        )
        chosen_test_ids = {str(t.task_id) for t in ranked_test[:TEST_PER_WINDOW]}
        chosen_test_canonical = [t for t in w_test_canonical if str(t.task_id) in chosen_test_ids]

        pool_counts_by_window[f"W{wp}"] = {
            "presented_window": wp,
            "underlying_window": uw,
            "window_start_tick": tick_start,
            "total_window_serving_tasks": len(w_serve_canonical),
            "unused_serving_tasks_all_ops": len(w_serve_unused),
            "unused_serving_return_exchange_candidates": len(w_serve_re),
            "selected_serving_count": len(chosen_serve_canonical),
            "remaining_serving_return_exchange_reserve": len(w_serve_re) - len(chosen_serve_canonical),
            "total_window_test_tasks": len(w_test_canonical),
            "unused_test_tasks_all_ops": len(w_test_unused),
            "unused_test_return_exchange_candidates": len(w_test_re),
            "selected_test_count": len(chosen_test_canonical),
            "remaining_test_return_exchange_reserve": len(w_test_re) - len(chosen_test_canonical),
        }

        for t in chosen_test_canonical:
            test_idx_global += 1
            tid = str(t.task_id)
            m_oid = _PUBLIC_ORDER_ID_RE.search(str(t.instruction))
            if m_oid is None:
                raise RuntimeError(f"Missing public order ID (#W...) in test task {tid}")
            pub_oid = m_oid.group(1)
            pub_scope = infer_public_slb_scope(str(t.instruction))
            if pub_scope not in ALLOWED_RETURN_EXCHANGE_SCOPES:
                raise RuntimeError(f"Non-return/exchange scope {pub_scope} selected on {tid}")
            sha_t = hashlib.sha256(f"{RETAIL_TEST_SALT}{tid}".encode("utf-8")).hexdigest()
            selected_test_tasks.append(t)
            test_entries.append(
                RetailPilotTestEntry(
                    task_index=test_idx_global,
                    presented_window=wp,
                    underlying_window=uw,
                    window_start_tick=tick_start,
                    canonical_window_pos=test_pos_map[tid],
                    current_serving_cutoff=curr_cut,
                    lagged_serving_cutoff=lag_cut,
                    frozen_timestamp=frozen_ts,
                    task_id=tid,
                    sha256_selection_key=sha_t,
                    public_order_id=pub_oid,
                    expected_public_scope=pub_scope,
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

    serve_id_set = {e.task_id for e in serving_entries}
    test_id_set = {e.task_id for e in test_entries}
    if len(serve_id_set) != 24 or len(test_id_set) != 21:
        raise RuntimeError(f"Expected 24 serving and 21 test tasks, got {len(serve_id_set)} and {len(test_id_set)}")
    if not serve_id_set.isdisjoint(test_id_set):
        raise RuntimeError("Serving and test selections overlapped!")
    if (serve_id_set | test_id_set) & excluded_ids:
        raise RuntimeError("Selected tasks overlapped excluded prior retail_l3 IDs!")

    source_files_to_hash = [
        ROOT / "src/harnesses/retail_transfer_pilot.py",
        ROOT / "scripts/audit_serving_prefix_and_retail_logs_offline.py",
        ROOT / "src/harnesses/sgeh_slb.py",
    ]
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files_to_hash
        if p.is_file()
    }

    manifest_doc = {
        "evaluation_label": "prospective_retail_l3_returns_exchanges_matched_manual_feedback_pilot",
        "debate_protocol_path": f"setup-debates/{RETAIL_DEBATE_DOC_FILENAME}",
        "scenario": "retail_l3",
        "presented_windows": list(TARGET_PRESENTED_WINDOWS),
        "window_and_tick_mapping": win_map_info,
        "public_scope_filter": sorted(ALLOWED_RETURN_EXCHANGE_SCOPES),
        "serve_per_window": SERVE_PER_WINDOW,
        "total_selected_serving_episodes": len(serving_entries),
        "test_per_window": TEST_PER_WINDOW,
        "total_selected_test_tasks": len(test_entries),
        "serving_selection_rule": (
            f"8 smallest SHA-256('{RETAIL_SERVE_SALT}<task_id>') per window from untouched return/exchange serving pool, "
            "restored to canonical serving order"
        ),
        "test_selection_rule": (
            f"7 smallest SHA-256('{RETAIL_TEST_SALT}<task_id>') per window from untouched return/exchange test pool, "
            "restored to canonical test_set(w) order"
        ),
        "prior_files_with_retail_ids_count": len(source_files_map),
        "prior_files_with_retail_ids": source_files_map,
        "excluded_task_ids_count": len(excluded_ids),
        "excluded_task_ids": sorted(excluded_ids),
        "pool_counts_by_window": pool_counts_by_window,
        "hard_budget_cap_usd": HARD_BUDGET_CAP_USD,
        "actor_and_chooser_settings": {
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "thinking_budget": 0,
            "max_output_tokens": 2048,
            "max_turns": MAX_TURNS_PER_TASK,
            "serving_active_clauses_allowed": False,
        },
        "frozen_arms": {
            "draft": "Shared cached-manual LLM draft (0 rule-writer calls)",
            "a_no_history": "Manual Alone (DOCS_VIEW parser + assembly on fixed completed read-only lookups, 0 precedents)",
            "a_strict_current": "Primary: Manual + Current Feedback (1..8/16/24) with brand-scoped Z3 and Category/Product x Geography unanimity defer",
            "a_strict_lagged": "Adaptation Control: Manual + Lagged Feedback (0/8/16)",
            "d_strict_current": "Draft + Current Feedback (precedent-gated 1-edit override falling back to Draft)",
            "d_strict_lagged": "Draft + Lagged Feedback (0/8/16)",
            "a_hybrid_current": "Exploratory H: 1 Flash 3.8 chooser call strictly when A_strict_current has >= 2 distinct compiled edits",
        },
        "frozen_decision_rules": {
            "primary_screen_n21": [
                "completed_serving_episodes == 24 and completed_test_tasks == 21 and test_reward_calls_before_freeze == 0",
                "a_strict_current - a_no_history >= 2 and a_strict_current - draft >= 3",
                "windows_with(a_strict_current > max(draft, a_no_history)) >= 2",
                "routine_or_reopen_regressions(max(draft, a_no_history)=100 -> a_strict_current=0) <= 1",
            ],
            "adaptation_criterion_w3_w4": (
                "Post-freeze per-request changed-outcome subset in W3-W4 (ticks 270->450, 450->540): "
                "require >= 4 changed cases and a_strict_current > a_strict_lagged (tie or < 4 is inconclusive; loss counts against adaptation)"
            ),
        },
        "source_hashes": source_hashes,
        "selected_serving_episodes": [asdict(e) for e in serving_entries],
        "selected_test_tasks": [asdict(e) for e in test_entries],
    }
    return b, selected_serving_tasks, serving_entries, selected_test_tasks, test_entries, manifest_doc


def render_retail_actor_turn_prompts(
    *,
    bundle: dict[str, Any],
    harness: MDFRHarness,
    task: Any,
    timestamp: int,
    tool_list: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    executed_commit_steps: list[dict[str, Any]],
    turn: int,
    max_turns: int = MAX_TURNS_PER_TASK,
) -> tuple[str, str]:
    """Render `(sys_prompt, usr_prompt)` for Retail L3 including the `finish` payload schema."""
    meta = bundle["meta"]
    tools_txt = "\n".join(
        f"- `{t['name']}`: {t['description']} | args={json.dumps(t['args'], sort_keys=True)}"
        for t in tool_list
    )
    has_lookup = any(
        is_read_only_lookup_tool(str(s.get("tool", ""))) and str(s.get("tool", "")) != "read_docs"
        for s in steps
    )
    turn_ctx = harness.build_phase_context(
        PublicTaskSpec(
            env_name=f"slb_{meta['domain']}",
            episode_idx=timestamp,
            timestamp=timestamp,
            domain_prompt="",
            task_prompt=str(task.instruction),
            tool_schemas=tool_list[:-1],
        ),
        has_entity_lookup=has_lookup,
        has_committed=bool(executed_commit_steps),
    )
    sys_prompt = (
        f"{meta['system_prompt']}\n"
        + (f"\n{turn_ctx.strip()}\n" if turn_ctx.strip() else "")
        + "\nAVAILABLE TOOLS (call exactly ONE tool per turn as strict JSON):\n"
        + tools_txt
        + '\n\nOUTPUT FORMAT (strict JSON object ONLY): {"tool": "<tool_name>", "args": {...}, "rationale": "<brief reason>"}'
    )
    hist_txt = (
        "\n".join(
            f"Turn {i + 1}: `{s['tool']}`({json.dumps(s['args'], sort_keys=True)}) -> {str(s['obs'])[:750]}"
            for i, s in enumerate(steps)
        )
        or "(No tool calls yet.)"
    )
    rem = max_turns - turn
    must_fin = f" FINAL TURN: Call `{FINISH_ACTION_NAME}` now!" if rem == 1 else ""
    usr_prompt = (
        f"Current timestamp: {timestamp}\n"
        f"Customer / Case Task:\n{task.instruction}\n\n"
        f"Tool Execution History:\n{hist_txt}\n\n"
        f"Turns remaining: {rem}.{must_fin}"
    )
    return sys_prompt, usr_prompt


def run_single_retail_serving_episode(
    *,
    bundle: dict[str, Any],
    harness_cache_only: MDFRHarness,
    task: Any,
    entry: RetailPilotServingEntry,
    actor_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    selected_test_order_ids: set[str],
    max_turns: int = MAX_TURNS_PER_TASK,
    custom_actor_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one sequential causal Retail serving episode (`block_sz=1`) with cache-only `read_docs` (`0` rule writers)."""
    env = make_banking_env(bundle)
    env.reset(task)
    tool_list = _convert_slb_tools(env.tools_info, str(bundle["meta"]["domain"]))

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

        sys_prompt, usr_prompt = render_retail_actor_turn_prompts(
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
        for test_oid in selected_test_order_ids:
            if test_oid != entry.public_order_id and test_oid in combined:
                raise AssertionError(f"Held-out test order_id {test_oid} leaked into serving prompt!")

        if custom_actor_responder is not None:
            parsed = custom_actor_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = actor_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="slb_retail_l3_transfer_serve",
                method="serve_cached_manual_no_writer",
                mock_responder=lambda _sp, _up, _t=turn, _oid=entry.public_order_id: (
                    {"tool": "get_order_details", "args": {"order_id": _oid}, "rationale": "Mock order lookup."}
                    if _t == 0
                    else {
                        "tool": FINISH_ACTION_NAME,
                        "args": {"decision": "refuse", "reason": "service_not_offered"},
                        "rationale": "Mock finish.",
                    }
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
            if t_name in RETAIL_WRITE_TOOLS and not str(obs_str).strip().lower().startswith(("error:", "tool_error:")):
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
        "_serve_idx": entry.serving_episode,
        "window": entry.presented_window,
        "presented_window": entry.presented_window,
        "underlying_window": entry.underlying_window,
        "window_start_tick": entry.window_start_tick,
        "task_id": entry.task_id,
        "public_order_id": entry.public_order_id,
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


def run_single_retail_test_draft_no_feedback(
    *,
    bundle: dict[str, Any],
    frozen_harness: MDFRHarness,
    task: Any,
    entry: RetailPilotTestEntry,
    drafter_client: MeteredLLMClient,
    ledger: CostLedger,
    excluded_task_ids: set[str],
    other_test_order_ids: set[str],
    max_turns: int = MAX_TURNS_PER_TASK,
    custom_drafter_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one shared Phase-1 test draft with `0` `compute_reward()` calls and `0` harness state mutation."""
    if any(len(s.active_clauses) != 0 for s in frozen_harness.scopes.values()):
        raise AssertionError("Frozen test harness must have active_clauses == []!")
    snap_before = json.dumps(
        {
            k: {
                "seen": v.total_episodes_seen,
                "docs": list(v.specific_docs.items()),
                "clauses": v.active_clauses,
            }
            for k, v in sorted(frozen_harness.scopes.items())
        },
        sort_keys=True,
    )

    env = make_banking_env(bundle)
    env.reset(task)
    tool_list = _convert_slb_tools(env.tools_info, str(bundle["meta"]["domain"]))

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
            raise RuntimeError(f"Accounting uncertainty before test draft turn {turn + 1}: run_usd={ledger.run_usd}")

        sys_prompt, usr_prompt = render_retail_actor_turn_prompts(
            bundle=bundle,
            harness=frozen_harness,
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
                raise AssertionError(f"Excluded task_id {ex_id} leaked into test draft prompt!")
        for o_oid in other_test_order_ids:
            if o_oid != entry.public_order_id and o_oid in combined:
                raise AssertionError(f"Other held-out test order_id {o_oid} leaked into test draft prompt!")

        if custom_drafter_responder is not None:
            parsed = custom_drafter_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = drafter_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="slb_retail_l3_transfer_test_draft",
                method="test_draft_cached_manual",
                mock_responder=lambda _sp, _up, _t=turn, _oid=entry.public_order_id: (
                    {"tool": "get_order_details", "args": {"order_id": _oid}, "rationale": "Mock order lookup."}
                    if _t == 0
                    else {
                        "tool": FINISH_ACTION_NAME,
                        "args": {"decision": "refuse", "reason": "destination_not_allowed"},
                        "rationale": "Mock finish.",
                    }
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
            if t_name in RETAIL_WRITE_TOOLS and not str(obs_str).strip().lower().startswith(("error:", "tool_error:")):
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

    snap_after = json.dumps(
        {
            k: {
                "seen": v.total_episodes_seen,
                "docs": list(v.specific_docs.items()),
                "clauses": v.active_clauses,
            }
            for k, v in sorted(frozen_harness.scopes.items())
        },
        sort_keys=True,
    )
    if snap_after != snap_before:
        raise AssertionError("Frozen test harness mutated during Phase-1 test draft!")

    total_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    row_no_scores = {
        "task_index": entry.task_index,
        "window": entry.presented_window,
        "presented_window": entry.presented_window,
        "underlying_window": entry.underlying_window,
        "window_start_tick": entry.window_start_tick,
        "current_serving_cutoff": entry.current_serving_cutoff,
        "lagged_serving_cutoff": entry.lagged_serving_cutoff,
        "frozen_timestamp": entry.frozen_timestamp,
        "task_id": entry.task_id,
        "public_order_id": entry.public_order_id,
        "public_scope": entry.expected_public_scope,
        "instruction": str(task.instruction),
        "committed_actions": executed_commit_steps,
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
    if not FORBIDDEN_SCORE_KEYS.isdisjoint(row_no_scores.keys()):
        raise AssertionError(f"Forbidden score key in Phase-1 test draft row: {row_no_scores.keys()}")
    return row_no_scores


def fetch_static_public_retail_docs_on_sandbox(bundle: dict[str, Any], sample_task: Any) -> dict[str, str]:
    """Read static frozen Retail manual sections on a clean sandbox `Env` (`0` reward calls)."""
    sandbox = make_banking_env(bundle)
    sandbox.reset(sample_task)
    out: dict[str, str] = {}
    for doc_name, sec_name in STATIC_PUBLIC_RETAIL_DOC_SECTIONS:
        args = {"doc": doc_name, "section": sec_name}
        obs_str = str(sandbox.step(Action(name="read_docs", kwargs=args)).observation)
        if not obs_str.strip().lower().startswith(("error:", "tool_error:")):
            out[f"{doc_name}/{sec_name}"] = obs_str
    return out


def run_exploratory_h_chooser_on_ambiguous_case(
    *,
    instruction: str,
    eval_obs: dict[str, Any],
    base_arm: dict[str, Any],
    supporting_rows: list[dict[str, Any]],
    static_docs: dict[str, str],
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    custom_chooser_responder: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Invoke `1` `gemini-3.8-flash` chooser call strictly when `distinct_compiled_edit_count >= 2`."""
    cand_canons = list(base_arm["distinct_compiled_edits_canonical"])
    if len(cand_canons) < 2:
        return {
            "h_triggered": False,
            "h_calls": 0,
            "h_usd": 0.0,
            "h_latency_ms": 0,
            "chosen_candidate_index": 0,
            "chosen_action_type": "not_triggered_keep_a_strict_current",
            "rationale": "",
            "candidate_menu_canonical": [base_arm["selected_canonical"]],
            "selected_writes": copy.deepcopy(base_arm["selected_writes"]),
            "selected_finish": copy.deepcopy(base_arm["selected_finish"]),
            "selected_canonical": base_arm["selected_canonical"],
        }

    menu_canons = [base_arm["selected_canonical"]] + cand_canons
    menu_parsed = [json.loads(c) for c in menu_canons]

    prec_lines = []
    for sr in supporting_rows:
        s_obs = extract_retail_logged_observations(sr["steps"])
        s_dec = _canonicalize_retail_decision(s_obs["write_actions"], s_obs["finish_kwargs"])
        prec_lines.append(
            f"- Serving Ep {sr['serving_episode']} (W{sr['presented_window']}): "
            f"order={sr.get('public_order_id', '')} | request={str(sr['instruction'])[:220]!r} | "
            f"decision={s_dec} | public_score={sr['public_score']}"
        )

    docs_excerpt = "\n\n".join(
        f"[{k}]\n{static_docs[k][:1400]}"
        for k in ("policy/returns", "policy/exchanges", "workflow/refusals")
        if k in static_docs
    )
    obs_summary = json.dumps(
        {
            "orders_by_id": eval_obs["orders_by_id"],
            "user": eval_obs["user"],
            "products_by_id": eval_obs["products_by_id"],
        },
        sort_keys=True,
    )[:3500]
    menu_txt = "\n".join(
        f"  [{i}] {'KEEP_MANUAL_FALLBACK' if i == 0 else 'CANDIDATE_EDIT'}: {c}"
        for i, c in enumerate(menu_canons)
    )
    usr_prompt = (
        f"STATIC MANUAL EXCERPTS:\n{docs_excerpt}\n\n"
        f"SUPPORTING SERVING PRECEDENTS:\n"
        + ("\n".join(prec_lines) if prec_lines else "(none)")
        + f"\n\nCURRENT CUSTOMER REQUEST:\n{instruction}\n\n"
        f"PUBLIC READ-ONLY ENTITY OBSERVATIONS:\n{obs_summary}\n\n"
        f"CANDIDATE DECISIONS (choose integer index 0..{len(menu_canons) - 1}):\n{menu_txt}\n"
    )

    ledger_usd_start = ledger.run_usd
    if custom_chooser_responder is not None:
        parsed = custom_chooser_responder(EXPLORATORY_H_SYSTEM_PROMPT, usr_prompt)
        calls = 0
        usd = 0.0
        lat = 0
    else:
        resp = reviewer_client.generate_json(
            system_prompt=EXPLORATORY_H_SYSTEM_PROMPT,
            user_prompt=usr_prompt,
            environment="slb_retail_l3_transfer_exploratory_h",
            method="exploratory_h_multi_edit_chooser",
            mock_responder=lambda _sp, _up: {
                "chosen_candidate_index": 1,
                "rationale": "Mock select first candidate edit.",
            },
        )
        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
        calls = 1
        usd = max(resp.usd, ledger.run_usd - ledger_usd_start)
        lat = resp.latency_ms

    raw_idx = parsed.get("chosen_candidate_index", 0)
    try:
        chosen_idx = int(raw_idx)
    except (TypeError, ValueError):
        chosen_idx = 0
    if not (0 <= chosen_idx < len(menu_canons)):
        chosen_idx = 0

    chosen_obj = menu_parsed[chosen_idx]
    return {
        "h_triggered": True,
        "h_calls": calls,
        "h_usd": round(usd, 6),
        "h_latency_ms": lat,
        "chosen_candidate_index": chosen_idx,
        "chosen_action_type": "keep" if chosen_idx == 0 else "edit",
        "rationale": str(parsed.get("rationale", ""))[:400],
        "candidate_menu_canonical": menu_canons,
        "selected_writes": copy.deepcopy(chosen_obj["writes"]),
        "selected_finish": copy.deepcopy(chosen_obj["finish"]),
        "selected_canonical": menu_canons[chosen_idx],
    }


def score_retail_draft_trajectory_on_clean_env(*, bundle: dict[str, Any], task: Any, steps: list[dict[str, Any]]) -> float:
    """Replay logged Phase-1 draft actions on a clean `Env` and compute exact `0..100` reward post-freeze."""
    env = make_banking_env(bundle)
    env.reset(task)
    for s in steps:
        t_name = str(s.get("tool", ""))
        t_args = s.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}
        if t_name == FINISH_ACTION_NAME:
            env.step(Action(name=FINISH_ACTION_NAME, kwargs=t_args))
            break
        if t_name in env.tools_map:
            try:
                env.step(Action(name=t_name, kwargs=t_args))
            except Exception:  # noqa: BLE001
                pass
    return round(100.0 * float(env.compute_reward().reward), 1)


def _write_jsonl_fsync(path: Path, rows: list[dict[str, Any]]) -> str:
    target = _assert_within_workspace(path, root=ROOT) if path.resolve().is_relative_to(ROOT.resolve()) else path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    with open(target, "wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    return hashlib.sha256(payload).hexdigest()


def run_retail_transfer_pilot_experiment(
    *,
    bundle: dict[str, Any],
    serving_tasks: list[Any],
    serving_entries: list[RetailPilotServingEntry],
    test_tasks: list[Any],
    test_entries: list[RetailPilotTestEntry],
    excluded_task_ids: set[str],
    drafter_client: MeteredLLMClient,
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    checkpoint_dir: Path,
    custom_serving_actor_factory: Callable[[Any, RetailPilotServingEntry], Callable[[str, str, int, Env], dict[str, Any]]] | None = None,
    custom_test_drafter_factory: Callable[[Any, RetailPilotTestEntry], Callable[[str, str, int, Env], dict[str, Any]]] | None = None,
    custom_h_chooser_responder: Callable[[str, str], dict[str, Any]] | None = None,
    on_before_phase4_scoring: Callable[[Path, int], None] | None = None,
) -> dict[str, Any]:
    """Execute Phases 0 -> 1 -> 2/3 (pre-feedback freeze) -> 4 (post-freeze scoring & adaptation analysis)."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    n_serve_target = len(serving_entries)
    n_test_target = len(test_entries)

    # Runtime counter proving `test_reward_calls_before_freeze == 0`
    test_id_set = {e.task_id for e in test_entries}
    active_env_task_id: dict[int, str | None] = {}
    test_reward_calls_counter = {"n": 0}
    freeze_state = {"frozen": False}

    orig_reset = Env.reset
    orig_reward = Env.compute_reward

    def _tracked_reset(self_env: Env, task_obj: Any = None) -> Any:
        tid = str(getattr(task_obj, "task_id", "")) if task_obj is not None else None
        active_env_task_id[id(self_env)] = tid
        return orig_reset(self_env, task_obj)

    def _tracked_reward(self_env: Env) -> Any:
        tid = active_env_task_id.get(id(self_env))
        if tid in test_id_set:
            if not freeze_state["frozen"]:
                raise AssertionError(f"CRITICAL: compute_reward() called on test task {tid} BEFORE pre-scoring freeze!")
            test_reward_calls_counter["n"] += 1
        return orig_reward(self_env)

    Env.reset = _tracked_reset  # type: ignore[method-assign]
    Env.compute_reward = _tracked_reward  # type: ignore[method-assign]

    serve_rows: list[dict[str, Any]] = []
    phase1_rows: list[dict[str, Any]] = []
    frozen_harnesses_by_win: dict[int, MDFRHarness] = {}
    budget_exhausted = False
    budget_error_msg: str | None = None

    selected_test_oids = {e.public_order_id for e in test_entries}
    harness_cache_only = MDFRHarness()

    try:
        # ---------------- PHASE 0: SEQUENTIAL CACHED-MANUAL SERVING (0 RULE WRITERS) ----------------
        cutoffs_by_win = {wp: RETAIL_WINDOW_CUTOFFS[wp][0] for wp in TARGET_PRESENTED_WINDOWS}
        # In smaller Gate-0 mid-run slices, snapshot at end of each window's present episodes
        win_last_ep: dict[int, int] = {}
        for e in serving_entries:
            win_last_ep[e.presented_window] = e.serving_episode

        for s_task, s_entry in zip(serving_tasks, serving_entries):
            try:
                s_resp = custom_serving_actor_factory(s_task, s_entry) if custom_serving_actor_factory else None
                s_row = run_single_retail_serving_episode(
                    bundle=bundle,
                    harness_cache_only=harness_cache_only,
                    task=s_task,
                    entry=s_entry,
                    actor_client=drafter_client,
                    ledger=ledger,
                    excluded_task_ids=excluded_task_ids,
                    selected_test_order_ids=selected_test_oids,
                    custom_actor_responder=s_resp,
                )
                serve_rows.append(s_row)
            except BudgetExceededError as exc:
                budget_exhausted = True
                budget_error_msg = str(exc)
                break

            if s_entry.serving_episode == win_last_ep.get(s_entry.presented_window):
                snap_h = copy.deepcopy(harness_cache_only)
                for sc_v in snap_h.scopes.values():
                    if sc_v.active_clauses:
                        raise AssertionError("Serving snapshot contained non-empty active_clauses!")
                frozen_harnesses_by_win[s_entry.presented_window] = snap_h

        _write_jsonl_fsync(checkpoint_dir / "serving_episodes.jsonl", serve_rows)

        # ---------------- PHASE 1: SCORE-FREE SHARED TEST DRAFTS (0 REWARD CALLS) ----------------
        if not budget_exhausted:
            for t_task, t_entry in zip(test_tasks, test_entries):
                fh = frozen_harnesses_by_win.get(t_entry.presented_window)
                if fh is None:
                    fh = MDFRHarness()
                try:
                    t_resp = custom_test_drafter_factory(t_task, t_entry) if custom_test_drafter_factory else None
                    p1_row = run_single_retail_test_draft_no_feedback(
                        bundle=bundle,
                        frozen_harness=fh,
                        task=t_task,
                        entry=t_entry,
                        drafter_client=drafter_client,
                        ledger=ledger,
                        excluded_task_ids=excluded_task_ids,
                        other_test_order_ids=selected_test_oids,
                        custom_drafter_responder=t_resp,
                    )
                    phase1_rows.append(p1_row)
                except BudgetExceededError as exc:
                    budget_exhausted = True
                    budget_error_msg = str(exc)
                    break

        phase1_path = checkpoint_dir / "phase1_test_drafts_no_scores.jsonl"
        phase1_sha256 = _write_jsonl_fsync(phase1_path, phase1_rows)

        if budget_exhausted or len(serve_rows) != n_serve_target or len(phase1_rows) != n_test_target:
            incomplete_summary = {
                "verdict": "incomplete",
                "adaptation_verdict": "incomplete",
                "budget_exhausted": budget_exhausted,
                "budget_error": budget_error_msg,
                "completion_counts": {
                    "completed_serving_episodes": len(serve_rows),
                    "target_serving_episodes": n_serve_target,
                    "completed_test_tasks": len(phase1_rows),
                    "target_test_tasks": n_test_target,
                },
                "zero_feedback_leakage_proof": {
                    "test_reward_calls_before_freeze": test_reward_calls_counter["n"],
                    "phase1_test_drafts_no_scores_sha256": phase1_sha256,
                    "frozen_decisions_pre_feedback_sha256": None,
                },
            }
            return {
                "serve_rows": serve_rows,
                "phase1_rows": phase1_rows,
                "cases": [],
                "summary": incomplete_summary,
            }

        # ---------------- PHASES 2 & 3: FIXED LOOKUP COMPLETION, 6 ARMS + EXPLORATORY H, PRE-SCORING FREEZE ----------------
        serve_task_by_ep = {e.serving_episode: t for t, e in zip(serving_tasks, serving_entries)}
        test_task_by_idx = {e.task_index: t for t, e in zip(test_tasks, test_entries)}

        completed_serve_obs: dict[int, dict[str, Any]] = {}
        serve_extra_lookups_by_ep: dict[int, int] = {}
        for sr in serve_rows:
            ep_i = int(sr["serving_episode"])
            c_steps, ex_n = complete_retail_readonly_lookups_on_sandbox(
                bundle=bundle,
                task=serve_task_by_ep[ep_i],
                logged_steps=sr["steps"],
            )
            completed_serve_obs[ep_i] = extract_retail_logged_observations(c_steps)
            serve_extra_lookups_by_ep[ep_i] = ex_n

        completed_test_obs: dict[int, dict[str, Any]] = {}
        test_extra_lookups_by_idx: dict[int, int] = {}
        for pr in phase1_rows:
            t_i = int(pr["task_index"])
            c_steps, ex_n = complete_retail_readonly_lookups_on_sandbox(
                bundle=bundle,
                task=test_task_by_idx[t_i],
                logged_steps=pr["steps"],
            )
            completed_test_obs[t_i] = extract_retail_logged_observations(c_steps)
            test_extra_lookups_by_idx[t_i] = ex_n

        static_docs = fetch_static_public_retail_docs_on_sandbox(bundle, serving_tasks[0])
        empty_state = _infer_single_cause_retail_precedents([], "completed_fixed_lookups", completed_serve_obs)
        empty_state_logged = _infer_single_cause_retail_precedents([], "logged_lookups_only", completed_serve_obs)

        pre_scored_test_arms: dict[int, dict[str, dict[str, Any]]] = {}
        frozen_rows: list[dict[str, Any]] = []
        serve_row_by_ep = {int(sr["serving_episode"]): sr for sr in serve_rows}

        for pr, t_entry in zip(phase1_rows, test_entries):
            t_idx = t_entry.task_index
            d_obs = extract_retail_logged_observations(pr["steps"])
            e_obs = completed_test_obs[t_idx]

            st_curr = _infer_single_cause_retail_precedents(
                serve_rows[: t_entry.current_serving_cutoff], "completed_fixed_lookups", completed_serve_obs
            )
            st_lag = _infer_single_cause_retail_precedents(
                serve_rows[: t_entry.lagged_serving_cutoff], "completed_fixed_lookups", completed_serve_obs
            )
            st_curr_logged = _infer_single_cause_retail_precedents(
                serve_rows[: t_entry.current_serving_cutoff], "logged_lookups_only", completed_serve_obs
            )

            arms: dict[str, dict[str, Any]] = {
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
                    "selected_canonical": _canonicalize_retail_decision(d_obs["write_actions"], d_obs["finish_kwargs"]),
                    "decision_label": "draft",
                },
                "a_no_history": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=e_obs,
                    precedent_state=empty_state,
                    precedent_gated=False,
                    strict_abstain_multi_option=True,
                    fallback_mode="docs",
                ),
                "a_strict_lagged": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=e_obs,
                    precedent_state=st_lag,
                    precedent_gated=False,
                    strict_abstain_multi_option=True,
                    fallback_mode="docs",
                ),
                "a_strict_current": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=e_obs,
                    precedent_state=st_curr,
                    precedent_gated=False,
                    strict_abstain_multi_option=True,
                    fallback_mode="docs",
                ),
                "d_no_history": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=e_obs,
                    precedent_state=empty_state,
                    precedent_gated=True,
                    strict_abstain_multi_option=True,
                    fallback_mode="draft",
                ),
                "d_strict_lagged": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=e_obs,
                    precedent_state=st_lag,
                    precedent_gated=True,
                    strict_abstain_multi_option=True,
                    fallback_mode="draft",
                ),
                "d_strict_current": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=e_obs,
                    precedent_state=st_curr,
                    precedent_gated=True,
                    strict_abstain_multi_option=True,
                    fallback_mode="draft",
                ),
                "a_logged_only_no_history": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=d_obs,
                    precedent_state=empty_state_logged,
                    precedent_gated=False,
                    strict_abstain_multi_option=True,
                    fallback_mode="docs",
                ),
                "a_logged_only_current": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=d_obs,
                    precedent_state=st_curr_logged,
                    precedent_gated=False,
                    strict_abstain_multi_option=True,
                    fallback_mode="docs",
                ),
                "d_logged_only_current": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(pr["instruction"]),
                    draft_obs=d_obs,
                    eval_obs=d_obs,
                    precedent_state=st_curr_logged,
                    precedent_gated=True,
                    strict_abstain_multi_option=True,
                    fallback_mode="draft",
                ),
            }

            sup_rows = [
                serve_row_by_ep[ep_num]
                for ep_num in arms["a_strict_current"]["supporting_serving_episodes"]
                if ep_num in serve_row_by_ep
            ]
            try:
                h_res = run_exploratory_h_chooser_on_ambiguous_case(
                    instruction=str(pr["instruction"]),
                    eval_obs=e_obs,
                    base_arm=arms["a_strict_current"],
                    supporting_rows=sup_rows,
                    static_docs=static_docs,
                    reviewer_client=reviewer_client,
                    ledger=ledger,
                    custom_chooser_responder=custom_h_chooser_responder,
                )
            except BudgetExceededError as exc:
                budget_exhausted = True
                budget_error_msg = str(exc)
                break

            arms["a_hybrid_current"] = h_res
            pre_scored_test_arms[t_idx] = arms
            frozen_rows.append(
                {
                    "task_index": t_idx,
                    "presented_window": t_entry.presented_window,
                    "underlying_window": t_entry.underlying_window,
                    "window_start_tick": t_entry.window_start_tick,
                    "task_id": t_entry.task_id,
                    "public_order_id": t_entry.public_order_id,
                    "current_serving_cutoff": t_entry.current_serving_cutoff,
                    "lagged_serving_cutoff": t_entry.lagged_serving_cutoff,
                    "extra_readonly_lookups_completed": test_extra_lookups_by_idx[t_idx],
                    "draft_canonical": arms["draft"]["selected_canonical"],
                    "a_no_history_canonical": arms["a_no_history"]["selected_canonical"],
                    "a_strict_lagged_canonical": arms["a_strict_lagged"]["selected_canonical"],
                    "a_strict_current_canonical": arms["a_strict_current"]["selected_canonical"],
                    "d_no_history_canonical": arms["d_no_history"]["selected_canonical"],
                    "d_strict_lagged_canonical": arms["d_strict_lagged"]["selected_canonical"],
                    "d_strict_current_canonical": arms["d_strict_current"]["selected_canonical"],
                    "a_hybrid_current_canonical": h_res["selected_canonical"],
                    "a_strict_current_supporting_episodes": arms["a_strict_current"]["supporting_serving_episodes"],
                    "a_strict_current_distinct_compiled_edit_count": arms["a_strict_current"]["distinct_compiled_edit_count"],
                    "a_strict_current_defer_reason": arms["a_strict_current"]["defer_reason"],
                    "a_strict_current_rejected_edits": arms["a_strict_current"]["rejected_or_deferred_edits"],
                    "h_triggered": h_res["h_triggered"],
                    "h_chosen_candidate_index": h_res["chosen_candidate_index"],
                }
            )

        if budget_exhausted or len(frozen_rows) != n_test_target:
            return {
                "serve_rows": serve_rows,
                "phase1_rows": phase1_rows,
                "cases": [],
                "summary": {
                    "verdict": "incomplete",
                    "adaptation_verdict": "incomplete",
                    "budget_exhausted": True,
                    "budget_error": budget_error_msg,
                    "completion_counts": {
                        "completed_serving_episodes": len(serve_rows),
                        "target_serving_episodes": n_serve_target,
                        "completed_test_tasks": len(frozen_rows),
                        "target_test_tasks": n_test_target,
                    },
                    "zero_feedback_leakage_proof": {
                        "test_reward_calls_before_freeze": test_reward_calls_counter["n"],
                        "phase1_test_drafts_no_scores_sha256": phase1_sha256,
                        "frozen_decisions_pre_feedback_sha256": None,
                    },
                },
            }

        frozen_path = checkpoint_dir / "frozen_decisions_pre_feedback.jsonl"
        frozen_sha256 = _write_jsonl_fsync(frozen_path, frozen_rows)
        reward_calls_before_freeze = test_reward_calls_counter["n"]
        if on_before_phase4_scoring is not None:
            on_before_phase4_scoring(frozen_path, reward_calls_before_freeze)
        if reward_calls_before_freeze != 0:
            raise AssertionError(f"test_reward_calls_before_freeze={reward_calls_before_freeze} != 0!")
        freeze_state["frozen"] = True

        # ---------------- PHASE 4: POST-FREEZE SCORING & PER-REQUEST CHANGED-OUTCOME EVALUATION ----------------
        used_oids = {e.public_order_id for e in test_entries} | {e.public_order_id for e in serving_entries}
        spec_by_oid = _build_retail_spec_index_for_used_tasks(bundle, used_oids)
        first_obs_win = min(e.presented_window for e in test_entries)

        arm_names = (
            "draft",
            "a_no_history",
            "a_strict_lagged",
            "a_strict_current",
            "d_no_history",
            "d_strict_lagged",
            "d_strict_current",
            "a_hybrid_current",
            "a_logged_only_no_history",
            "a_logged_only_current",
            "d_logged_only_current",
        )

        cases_out: list[dict[str, Any]] = []
        for pr, t_entry in zip(phase1_rows, test_entries):
            t_idx = t_entry.task_index
            t_task = test_task_by_idx[t_idx]
            arms = pre_scored_test_arms[t_idx]

            draft_score = score_retail_draft_trajectory_on_clean_env(
                bundle=bundle, task=t_task, steps=pr["steps"]
            )
            score_cache_by_canon: dict[str, float] = {}
            arm_scores: dict[str, float] = {"draft": draft_score}

            for a_name in arm_names[1:]:
                c_str = arms[a_name]["selected_canonical"]
                if c_str not in score_cache_by_canon:
                    score_cache_by_canon[c_str] = _score_retail_assembled_decision(
                        bundle=bundle,
                        task=t_task,
                        writes=arms[a_name]["selected_writes"],
                        finish_kwargs=arms[a_name]["selected_finish"],
                    )
                arm_scores[a_name] = score_cache_by_canon[c_str]

            # Also score every candidate in H's menu when H triggered (for whether-to-edit vs which-edit decomposition)
            h_arm = arms["a_hybrid_current"]
            h_menu_scores: list[float] = []
            if h_arm["h_triggered"]:
                for m_canon in h_arm["candidate_menu_canonical"]:
                    if m_canon not in score_cache_by_canon:
                        m_obj = json.loads(m_canon)
                        score_cache_by_canon[m_canon] = _score_retail_assembled_decision(
                            bundle=bundle,
                            task=t_task,
                            writes=m_obj["writes"],
                            finish_kwargs=m_obj["finish"],
                        )
                    h_menu_scores.append(score_cache_by_canon[m_canon])

            spec = spec_by_oid[t_entry.public_order_id]
            chg_info = evaluate_retail_task_changed_outcomes_post_freeze(
                spec=spec,
                presented_window=t_entry.presented_window,
                first_observed_window=first_obs_win,
            )
            docs_currently_valid = chg_info["accepted_curr_canonical"] == chg_info["accepted_docs_canonical"]
            req_parsed = parse_retail_public_request(str(pr["instruction"]), completed_test_obs[t_idx]["orders_by_id"].get(t_entry.public_order_id))

            cases_out.append(
                {
                    "task_index": t_idx,
                    "presented_window": t_entry.presented_window,
                    "underlying_window": t_entry.underlying_window,
                    "window_start_tick": t_entry.window_start_tick,
                    "task_id": t_entry.task_id,
                    "public_order_id": t_entry.public_order_id,
                    "public_scope": t_entry.expected_public_scope,
                    "ask_kind": req_parsed["ask_kind"],
                    "audit_slice": t_entry.audit_slice,
                    "audit_family": t_entry.audit_family,
                    "current_serving_cutoff": t_entry.current_serving_cutoff,
                    "lagged_serving_cutoff": t_entry.lagged_serving_cutoff,
                    "extra_readonly_lookups_completed": test_extra_lookups_by_idx[t_idx],
                    "logged_only_missing_lookups": arms["a_logged_only_current"]["missing_lookups"],
                    "changed_since_prev_presented_window": chg_info["changed_since_prev_presented_window"],
                    "reopened_to_docs_post_freeze": chg_info["reopened_to_docs"],
                    "docs_currently_valid_post_freeze": docs_currently_valid,
                    "scores": arm_scores,
                    "a_strict_current_detail": {
                        "triggered": arms["a_strict_current"]["triggered_by_precedent"],
                        "supporting_serving_episodes": arms["a_strict_current"]["supporting_serving_episodes"],
                        "distinct_compiled_edit_count": arms["a_strict_current"]["distinct_compiled_edit_count"],
                        "distinct_compiled_edits_canonical": arms["a_strict_current"]["distinct_compiled_edits_canonical"],
                        "rejected_or_deferred_edits": arms["a_strict_current"]["rejected_or_deferred_edits"],
                        "defer_reason": arms["a_strict_current"]["defer_reason"],
                        "selected_canonical": arms["a_strict_current"]["selected_canonical"],
                    },
                    "a_strict_lagged_selected_canonical": arms["a_strict_lagged"]["selected_canonical"],
                    "a_no_history_selected_canonical": arms["a_no_history"]["selected_canonical"],
                    "d_strict_current_detail": {
                        "supporting_serving_episodes": arms["d_strict_current"]["supporting_serving_episodes"],
                        "distinct_compiled_edit_count": arms["d_strict_current"]["distinct_compiled_edit_count"],
                        "defer_reason": arms["d_strict_current"]["defer_reason"],
                        "selected_canonical": arms["d_strict_current"]["selected_canonical"],
                    },
                    "d_strict_lagged_selected_canonical": arms["d_strict_lagged"]["selected_canonical"],
                    "draft_selected_canonical": arms["draft"]["selected_canonical"],
                    "exploratory_h_detail": {
                        "h_triggered": h_arm["h_triggered"],
                        "h_calls": h_arm["h_calls"],
                        "h_usd": h_arm["h_usd"],
                        "h_latency_ms": h_arm["h_latency_ms"],
                        "chosen_candidate_index": h_arm["chosen_candidate_index"],
                        "chosen_action_type": h_arm["chosen_action_type"],
                        "candidate_menu_canonical": h_arm["candidate_menu_canonical"],
                        "candidate_menu_scores": h_menu_scores,
                        "rationale": h_arm["rationale"],
                    },
                }
            )

        _write_jsonl_fsync(checkpoint_dir / "cases.jsonl", cases_out)

        # Also run $0.00 serving-prefix replay on the 24 serving episodes post-freeze for diagnostic completeness
        serve_prefix_records: list[dict[str, Any]] = []
        serve_prev_cut = {wp: RETAIL_WINDOW_CUTOFFS[wp][1] for wp in TARGET_PRESENTED_WINDOWS}
        for sr, s_entry in zip(serve_rows, serving_entries):
            ep_i = s_entry.serving_episode
            s_task = serve_task_by_ep[ep_i]
            d_obs = extract_retail_logged_observations(sr["steps"])
            e_obs = completed_serve_obs[ep_i]
            st_pref = _infer_single_cause_retail_precedents(
                serve_rows[: ep_i - 1], "completed_fixed_lookups", completed_serve_obs
            )
            st_prev = _infer_single_cause_retail_precedents(
                serve_rows[: serve_prev_cut.get(s_entry.presented_window, 0)],
                "completed_fixed_lookups",
                completed_serve_obs,
            )
            s_arms = {
                "a_no_history": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(sr["instruction"]), draft_obs=d_obs, eval_obs=e_obs,
                    precedent_state=empty_state, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
                ),
                "a_strict_prev_window": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(sr["instruction"]), draft_obs=d_obs, eval_obs=e_obs,
                    precedent_state=st_prev, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
                ),
                "a_strict_prefix": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(sr["instruction"]), draft_obs=d_obs, eval_obs=e_obs,
                    precedent_state=st_pref, precedent_gated=False, strict_abstain_multi_option=True, fallback_mode="docs",
                ),
                "d_strict_prev_window": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(sr["instruction"]), draft_obs=d_obs, eval_obs=e_obs,
                    precedent_state=st_prev, precedent_gated=True, strict_abstain_multi_option=True, fallback_mode="draft",
                ),
                "d_strict_prefix": assemble_retail_case_from_public_obs_and_precedents(
                    instruction=str(sr["instruction"]), draft_obs=d_obs, eval_obs=e_obs,
                    precedent_state=st_pref, precedent_gated=True, strict_abstain_multi_option=True, fallback_mode="draft",
                ),
            }
            s_sc = {"draft": float(sr["public_score"])}
            for k_a, v_a in s_arms.items():
                s_sc[k_a] = _score_retail_assembled_decision(
                    bundle=bundle, task=s_task, writes=v_a["selected_writes"], finish_kwargs=v_a["selected_finish"]
                )
            serve_prefix_records.append(
                {
                    "serving_episode": ep_i,
                    "presented_window": s_entry.presented_window,
                    "task_id": s_entry.task_id,
                    "family": s_entry.audit_family,
                    "slice": s_entry.audit_slice,
                    "extra_readonly_lookups_completed": serve_extra_lookups_by_ep[ep_i],
                    "scores": s_sc,
                    "a_strict_prefix_supporting_episodes": s_arms["a_strict_prefix"]["supporting_serving_episodes"],
                    "a_strict_prefix_defer_reason": s_arms["a_strict_prefix"]["defer_reason"],
                }
            )

        summary = summarize_retail_transfer_pilot(
            serve_rows=serve_rows,
            phase1_rows=phase1_rows,
            cases=cases_out,
            serve_prefix_records=serve_prefix_records,
            serve_extra_lookups_by_ep=serve_extra_lookups_by_ep,
            test_extra_lookups_by_idx=test_extra_lookups_by_idx,
            phase1_sha256=phase1_sha256,
            frozen_sha256=frozen_sha256,
            reward_calls_before_freeze=reward_calls_before_freeze,
            ledger=ledger,
        )
        return {
            "serve_rows": serve_rows,
            "phase1_rows": phase1_rows,
            "cases": cases_out,
            "serve_prefix_records": serve_prefix_records,
            "summary": summary,
        }
    finally:
        Env.reset = orig_reset  # type: ignore[method-assign]
        Env.compute_reward = orig_reward  # type: ignore[method-assign]


def summarize_retail_transfer_pilot(
    *,
    serve_rows: list[dict[str, Any]],
    phase1_rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    serve_prefix_records: list[dict[str, Any]],
    serve_extra_lookups_by_ep: dict[int, int],
    test_extra_lookups_by_idx: dict[int, int],
    phase1_sha256: str,
    frozen_sha256: str,
    reward_calls_before_freeze: int,
    ledger: CostLedger,
) -> dict[str, Any]:
    """Compute frozen Primary Development Screen (`N=21`), `W3-W4` Adaptation Criterion, and `H` decomposition."""
    arm_names = (
        "draft",
        "a_no_history",
        "a_strict_lagged",
        "a_strict_current",
        "d_no_history",
        "d_strict_lagged",
        "d_strict_current",
        "a_hybrid_current",
        "a_logged_only_no_history",
        "a_logged_only_current",
        "d_logged_only_current",
    )
    overall = {a: sum(int(c["scores"][a] >= 99.9) for c in cases) for a in arm_names}

    present_wins = sorted({int(c["presented_window"]) for c in cases})
    by_window: dict[str, dict[str, int]] = {}
    for wp in present_wins:
        w_cases = [c for c in cases if int(c["presented_window"]) == wp]
        by_window[f"W{wp}"] = {a: sum(int(c["scores"][a] >= 99.9) for c in w_cases) for a in arm_names}
        by_window[f"W{wp}"]["n"] = len(w_cases)

    by_scope: dict[str, dict[str, int]] = {}
    for sc_k in sorted({str(c["public_scope"]) for c in cases}):
        sc_cases = [c for c in cases if str(c["public_scope"]) == sc_k]
        by_scope[sc_k] = {a: sum(int(c["scores"][a] >= 99.9) for c in sc_cases) for a in arm_names}
        by_scope[sc_k]["n"] = len(sc_cases)

    by_slice: dict[str, dict[str, int]] = {}
    for sl_k in sorted({str(c["audit_slice"]) for c in cases}):
        sl_cases = [c for c in cases if str(c["audit_slice"]) == sl_k]
        by_slice[sl_k] = {a: sum(int(c["scores"][a] >= 99.9) for c in sl_cases) for a in arm_names}
        by_slice[sl_k]["n"] = len(sl_cases)

    # 1. Primary Development Screen (`N = 21`)
    a_minus_manual = overall["a_strict_current"] - overall["a_no_history"]
    a_minus_draft = overall["a_strict_current"] - overall["draft"]
    d_minus_draft = overall["d_strict_current"] - overall["draft"]

    pos_windows_a: list[str] = []
    pos_windows_d: list[str] = []
    for w_lbl, w_tot in by_window.items():
        if w_tot["a_strict_current"] > max(w_tot["draft"], w_tot["a_no_history"]):
            pos_windows_a.append(w_lbl)
        if w_tot["d_strict_current"] > w_tot["draft"]:
            pos_windows_d.append(w_lbl)

    routine_or_reopen_regressions_a = [
        c["task_index"]
        for c in cases
        if (c["audit_slice"] == "general" or c["reopened_to_docs_post_freeze"] or c["docs_currently_valid_post_freeze"])
        and max(c["scores"]["draft"], c["scores"]["a_no_history"]) >= 99.9
        and c["scores"]["a_strict_current"] < 50.0
    ]
    routine_or_reopen_regressions_d = [
        c["task_index"]
        for c in cases
        if (c["audit_slice"] == "general" or c["reopened_to_docs_post_freeze"] or c["docs_currently_valid_post_freeze"])
        and c["scores"]["draft"] >= 99.9
        and c["scores"]["d_strict_current"] < 50.0
    ]

    complete_ok = len(serve_rows) == 24 and len(cases) == 21 and reward_calls_before_freeze == 0
    meets_gain_over_manual = a_minus_manual >= 2
    meets_gain_over_draft = a_minus_draft >= 3
    meets_two_windows = len(pos_windows_a) >= 2
    meets_max_1_reg = len(routine_or_reopen_regressions_a) <= 1

    primary_pass = (
        complete_ok
        and meets_gain_over_manual
        and meets_gain_over_draft
        and meets_two_windows
        and meets_max_1_reg
    )
    verdict = "pass" if primary_pass else "close"

    # 2. Multi-Window Adaptation Criterion (`W3-W4` per-request changed-outcome subset)
    first_win = min(present_wins)
    later_cases = [c for c in cases if int(c["presented_window"]) > first_win]
    changed_later = [c for c in later_cases if c["changed_since_prev_presented_window"] is True]
    reopened_later = [c for c in later_cases if c["reopened_to_docs_post_freeze"] is True]

    later_totals = {a: sum(int(c["scores"][a] >= 99.9) for c in later_cases) for a in arm_names}
    changed_totals = {a: sum(int(c["scores"][a] >= 99.9) for c in changed_later) for a in arm_names}

    a_wins_vs_lag_changed = [
        c["task_index"]
        for c in changed_later
        if c["scores"]["a_strict_current"] >= 99.9 and c["scores"]["a_strict_lagged"] < 50.0
    ]
    a_losses_vs_lag_changed = [
        c["task_index"]
        for c in changed_later
        if c["scores"]["a_strict_current"] < 50.0 and c["scores"]["a_strict_lagged"] >= 99.9
    ]
    d_wins_vs_lag_changed = [
        c["task_index"]
        for c in changed_later
        if c["scores"]["d_strict_current"] >= 99.9 and c["scores"]["d_strict_lagged"] < 50.0
    ]
    d_losses_vs_lag_changed = [
        c["task_index"]
        for c in changed_later
        if c["scores"]["d_strict_current"] < 50.0 and c["scores"]["d_strict_lagged"] >= 99.9
    ]

    if len(changed_later) < 4 or len(a_wins_vs_lag_changed) == len(a_losses_vs_lag_changed):
        changed_subset_signal = "inconclusive"
    elif len(a_wins_vs_lag_changed) > len(a_losses_vs_lag_changed):
        changed_subset_signal = "positive"
    else:
        changed_subset_signal = "negative"

    if changed_subset_signal == "negative":
        adaptation_verdict = "fail"
    elif changed_subset_signal == "inconclusive":
        adaptation_verdict = "inconclusive"
    else:
        adaptation_verdict = "pass" if primary_pass else "positive_changed_subset_primary_missed"

    # 3. Exploratory H (`a_hybrid_current`) decomposition: whether-to-edit vs which-edit
    h_cases = [c for c in cases if c["exploratory_h_detail"]["h_triggered"]]
    h_rescues_over_a = [
        c["task_index"]
        for c in h_cases
        if c["scores"]["a_hybrid_current"] >= 99.9 and c["scores"]["a_strict_current"] < 50.0
    ]
    h_harms_over_a = [
        c["task_index"]
        for c in h_cases
        if c["scores"]["a_hybrid_current"] < 50.0 and c["scores"]["a_strict_current"] >= 99.9
    ]
    whether_correct = 0
    which_eligible = 0
    which_correct = 0
    for c in h_cases:
        hd = c["exploratory_h_detail"]
        m_scores = hd["candidate_menu_scores"]
        keep_ok = bool(m_scores and m_scores[0] >= 99.9)
        any_edit_ok = any(sc >= 99.9 for sc in m_scores[1:])
        chose_edit = hd["chosen_candidate_index"] > 0
        if keep_ok and not chose_edit:
            whether_correct += 1
        elif (not keep_ok) and any_edit_ok and chose_edit:
            whether_correct += 1
        elif (not keep_ok) and (not any_edit_ok) and (not chose_edit):
            whether_correct += 1
        if chose_edit and any_edit_ok:
            which_eligible += 1
            if m_scores[hd["chosen_candidate_index"]] >= 99.9:
                which_correct += 1

    h_total_calls = sum(int(c["exploratory_h_detail"]["h_calls"]) for c in cases)
    h_total_usd = round(sum(float(c["exploratory_h_detail"]["h_usd"]) for c in cases), 6)
    h_total_lat_ms = sum(int(c["exploratory_h_detail"]["h_latency_ms"]) for c in cases)
    net_h_gain = len(h_rescues_over_a) - len(h_harms_over_a)

    # 4. Serving-prefix 24-episode summary
    s_arm_names = ("draft", "a_no_history", "a_strict_prev_window", "a_strict_prefix", "d_strict_prev_window", "d_strict_prefix")
    serve_prefix_totals = {
        a: sum(int(r["scores"][a] >= 99.9) for r in serve_prefix_records) for a in s_arm_names
    }

    serve_usd = round(sum(float(r["usd"]) for r in serve_rows), 6)
    draft_usd = round(sum(float(r["usd"]) for r in phase1_rows), 6)

    return {
        "verdict": verdict,
        "adaptation_verdict": adaptation_verdict,
        "changed_subset_signal": changed_subset_signal,
        "completion_counts": {
            "completed_serving_episodes": len(serve_rows),
            "serving_cached_manual_correct": sum(int(float(r["public_score"]) >= 99.9) for r in serve_rows),
            "completed_test_tasks": len(cases),
        },
        "zero_feedback_leakage_proof": {
            "test_reward_calls_before_freeze": reward_calls_before_freeze,
            "phase1_test_drafts_no_scores_sha256": phase1_sha256,
            "frozen_decisions_pre_feedback_sha256": frozen_sha256,
        },
        "extra_readonly_lookup_accounting": {
            "serving_24_total_extra_readonly_lookups": sum(serve_extra_lookups_by_ep.values()),
            "serving_24_episodes_needing_extra_lookups": sum(1 for v in serve_extra_lookups_by_ep.values() if v > 0),
            "test_21_total_extra_readonly_lookups": sum(test_extra_lookups_by_idx.values()),
            "test_21_tasks_needing_extra_lookups": sum(1 for v in test_extra_lookups_by_idx.values() if v > 0),
        },
        "overall_all_21": overall,
        "by_window": by_window,
        "by_scope": by_scope,
        "by_slice": by_slice,
        "primary_a_strict_current_screen": {
            "a_strict_current_minus_a_no_history": a_minus_manual,
            "meets_min_2_over_manual": meets_gain_over_manual,
            "a_strict_current_minus_draft": a_minus_draft,
            "meets_min_3_over_draft": meets_gain_over_draft,
            "d_strict_current_minus_draft": d_minus_draft,
            "positive_windows_a_strict_current": pos_windows_a,
            "meets_min_2_windows": meets_two_windows,
            "positive_windows_d_strict_current": pos_windows_d,
            "routine_or_reopen_regressions_a_tasks": routine_or_reopen_regressions_a,
            "routine_or_reopen_regressions_a_count": len(routine_or_reopen_regressions_a),
            "meets_max_1_routine_or_reopen_regression": meets_max_1_reg,
            "routine_or_reopen_regressions_d_tasks": routine_or_reopen_regressions_d,
        },
        "adaptation_w3_w4": {
            "later_windows_n": len(later_cases),
            "later_windows_totals": later_totals,
            "changed_outcome_subset_n": len(changed_later),
            "changed_outcome_task_indices": [c["task_index"] for c in changed_later],
            "reopened_to_docs_task_indices": [c["task_index"] for c in reopened_later],
            "changed_outcome_totals": changed_totals,
            "a_strict_current_wins_vs_lagged_on_changed": a_wins_vs_lag_changed,
            "a_strict_current_losses_vs_lagged_on_changed": a_losses_vs_lag_changed,
            "d_strict_current_wins_vs_lagged_on_changed": d_wins_vs_lag_changed,
            "d_strict_current_losses_vs_lagged_on_changed": d_losses_vs_lag_changed,
        },
        "exploratory_h_decomposition": {
            "triggered_count": len(h_cases),
            "triggered_task_indices": [c["task_index"] for c in h_cases],
            "rescues_over_a_strict_current": h_rescues_over_a,
            "harms_over_a_strict_current": h_harms_over_a,
            "net_gain_over_a_strict_current": net_h_gain,
            "whether_to_edit_correct": f"{whether_correct}/{len(h_cases)}",
            "which_edit_correct_when_edit_chosen_and_solvable": f"{which_correct}/{which_eligible}",
            "h_calls": h_total_calls,
            "h_latency_ms": h_total_lat_ms,
            "h_usd": h_total_usd,
            "usd_per_additional_correct_case": round(h_total_usd / net_h_gain, 6) if net_h_gain > 0 else None,
        },
        "serving_24_prefix_diagnostic": {
            "totals_24": serve_prefix_totals,
        },
        "accounting": {
            "serving_24_usd": serve_usd,
            "test_21_drafts_usd": draft_usd,
            "exploratory_h_usd": h_total_usd,
            "ledger_run_calls": ledger.run_calls,
            "ledger_run_usd": round(ledger.run_usd, 6),
            "hard_budget_cap_usd": HARD_BUDGET_CAP_USD,
        },
    }
