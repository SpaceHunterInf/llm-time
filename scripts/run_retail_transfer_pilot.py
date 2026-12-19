#!/usr/bin/env python3
"""Single-Process Runner for `setup-debates/2026-12-17-deterministic-control-and-retail-transfer-design.md`
(19 Dec 2026 revision · `slb_retail_transfer_pilot_20261219`).

Strict dispatch boundary:
  - One process, one run ID (`slb_retail_transfer_pilot_20261219`), one shared `CostLedger`
    with one single hard cap (`--max-usd 1.85`).
  - Refuses to relaunch if `run_dir`, `raw_dir`, or any `api_ledger.jsonl` row already exists for `run_id`.
  - Executes complete Gate 0 ($0.00) verification in an isolated temp workspace on disjoint already-used
    historical fixtures (`cl_retail_l3_42ep_sgeh_20261213`, guarded at runtime so zero selected pilot tasks
    or remaining reserve tasks are ever touched during Gate 0) before creating `run_dir` or making paid calls.
  - Emits `manifest.json`, `checks.json`, `serving_episodes.jsonl`, `phase1_test_drafts_no_scores.jsonl`,
    `frozen_decisions_pre_feedback.jsonl`, `cases.jsonl`, `ledger_reconciliation.json`, `report.json`, and `summary.md`.

Security notes (per `mandatory-secure-web-skills`):
  - Strict model allow-list (`ALLOWED_MODELS`), sanitized `run_id`, and `.resolve().is_relative_to(ROOT.resolve())`.
  - Zero hardcoded secrets or secret logging, zero shell execution, stdlib `json.loads` only.
  - TODO(security): Web-specific controls (CSP, CSRF, HttpOnly cookies, OAuth/MFA, file uploads, SQL
    parameterization) are not applicable because this CLI script exposes no HTTP endpoint, DOM, or SQL DB.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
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

from servelearnbench.domains.retail.l3 import rules as retail_rules  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.audit_serving_prefix_and_retail_logs_offline import (  # noqa: E402
    _assert_within_workspace,
    _infer_single_cause_retail_precedents,
    assemble_retail_case_from_public_obs_and_precedents,
    complete_retail_readonly_lookups_on_sandbox,
    extract_retail_logged_observations,
)
from scripts.audit_unit_review_offline_controls import FORBIDDEN_SCORE_KEYS  # noqa: E402
from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import (  # noqa: E402
    assert_fresh_single_shot_run,
    collect_all_prior_banking_l3_ids,
)
from src.harnesses.retail_transfer_pilot import (  # noqa: E402
    ALLOWED_RETURN_EXCHANGE_SCOPES,
    DEFAULT_RETAIL_TRANSFER_RUN_ID,
    HARD_BUDGET_CAP_USD,
    RetailPilotServingEntry,
    RetailPilotTestEntry,
    run_retail_transfer_pilot_experiment,
    select_retail_transfer_pilot_manifest,
)
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

ALLOWED_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})


def make_stale_docs_retail_responder_factory(
    bundle: dict[str, Any],
) -> Callable[[Any, Any], Callable[[str, str, int, Env], dict[str, Any]]]:
    """Deterministic Gate-0 `DOCS_VIEW` stale-manual responder (`$0.00`, queries public lookups then executes manual action)."""
    empty_state = _infer_single_cause_retail_precedents([], "completed_fixed_lookups", {})

    def _factory(task: Any, _entry: Any) -> Callable[[str, str, int, Env], dict[str, Any]]:
        ro_steps, _ = complete_retail_readonly_lookups_on_sandbox(bundle=bundle, task=task, logged_steps=[])
        obs = extract_retail_logged_observations(ro_steps)
        plan = assemble_retail_case_from_public_obs_and_precedents(
            instruction=str(task.instruction),
            draft_obs=obs,
            eval_obs=obs,
            precedent_state=empty_state,
            precedent_gated=False,
            strict_abstain_multi_option=True,
            fallback_mode="docs",
        )
        planned_turns: list[dict[str, Any]] = [
            {"tool": s["tool"], "args": s["args"], "rationale": "Gate-0 lookup."} for s in ro_steps
        ]
        for w in plan["selected_writes"]:
            planned_turns.append({"tool": w["tool"], "args": w["args"], "rationale": "Gate-0 manual write."})
        planned_turns.append(
            {
                "tool": FINISH_ACTION_NAME,
                "args": plan["selected_finish"] or {},
                "rationale": "Gate-0 manual finish.",
            }
        )

        def _respond(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
            if turn < len(planned_turns):
                return planned_turns[turn]
            return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Gate-0 fallback finish."}

        return _respond

    return _factory


def reconcile_retail_pilot_ledger(*, results_root: Path, run_id: str, ledger: CostLedger) -> dict[str, Any]:
    """Verify exact ledger row count, method breakdown, and USD sum for `run_id`."""
    res_res = results_root.resolve()
    ledger_file = (res_res / "ledger" / "api_ledger.jsonl").resolve()
    if not ledger_file.is_relative_to(res_res):
        raise ValueError("Ledger file outside results_root")

    rows = []
    if ledger_file.is_file():
        with open(ledger_file, encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip() and run_id in ln:
                    r = json.loads(ln)
                    if r.get("run_id") == run_id:
                        rows.append(r)

    by_method: dict[str, dict[str, Any]] = {}
    sum_usd = 0.0
    for r in rows:
        m = str(r.get("method", "unknown"))
        st = str(r.get("status", "ok"))
        u = float(r.get("usd", 0.0))
        sum_usd += u
        slot = by_method.setdefault(m, {"calls": 0, "ok_calls": 0, "error_calls": 0, "usd": 0.0})
        slot["calls"] += 1
        if st == "ok":
            slot["ok_calls"] += 1
        else:
            slot["error_calls"] += 1
        slot["usd"] = round(slot["usd"] + u, 6)

    delta_usd = abs(sum_usd - ledger.run_usd)
    if len(rows) != ledger.run_calls or delta_usd > 1e-5:
        raise RuntimeError(
            f"Ledger reconciliation mismatch for {run_id}: file_calls={len(rows)} vs mem={ledger.run_calls}, "
            f"file_usd={sum_usd:.6f} vs mem={ledger.run_usd:.6f}"
        )
    return {
        "run_id": run_id,
        "reconciled_calls": len(rows),
        "reconciled_usd": round(sum_usd, 6),
        "in_memory_run_calls": ledger.run_calls,
        "in_memory_run_usd": round(ledger.run_usd, 6),
        "delta_usd": round(delta_usd, 8),
        "by_method": by_method,
    }


def run_gate0_retail_transfer_checks(
    *,
    bundle: dict[str, Any],
    serving_entries: list[RetailPilotServingEntry],
    test_entries: list[RetailPilotTestEntry],
    manifest_doc: dict[str, Any],
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute complete offline ($0.00) Gate-0 checks on disjoint historical fixtures before paid execution."""
    excl_set = set(manifest_doc["excluded_task_ids"])
    if len(excl_set) < 126:
        raise RuntimeError(f"Gate 0 failed: expected >= 126 excluded retail_l3 IDs, got {len(excl_set)}")

    sel_serve_ids = {e.task_id for e in serving_entries}
    sel_test_ids = {e.task_id for e in test_entries}
    if len(sel_serve_ids) != 24 or len(sel_test_ids) != 21:
        raise RuntimeError("Gate 0 failed: expected 24 serving and 21 test tasks")
    if (sel_serve_ids | sel_test_ids) & excl_set or (sel_serve_ids & sel_test_ids):
        raise RuntimeError("Gate 0 failed: overlap detected among serving, test, or excluded IDs!")

    # Verify >= 110 untouched W2-W4 return/exchange test tasks remain in reserve
    retail_re_reserve_ids: set[str] = set()
    all_unused_retail_ids: set[str] = set()
    for t_s in bundle["serving"]:
        tid_s = str(t_s.task_id)
        if tid_s not in excl_set:
            all_unused_retail_ids.add(tid_s)
    for wp in range(len(bundle["rules"].WINDOW_STARTS)):
        for t_c in bundle["test_set"](wp):
            tid_c = str(t_c.task_id)
            if tid_c not in excl_set:
                all_unused_retail_ids.add(tid_c)
                if wp in (2, 3, 4) and tid_c not in sel_test_ids:
                    if infer_public_slb_scope(str(t_c.instruction)) in ALLOWED_RETURN_EXCHANGE_SCOPES:
                        retail_re_reserve_ids.add(tid_c)
    if len(retail_re_reserve_ids) < 110:
        raise RuntimeError(
            f"Gate 0 failed: expected >= 110 untouched W2-W4 return/exchange reserve test tasks, got {len(retail_re_reserve_ids)}"
        )

    # Also verify Banking L3's 47 W2-W4 reserve test tasks remain untouched
    bank_bundle = get_bundle("banking_l3", fresh=True)
    _, bank_excl = collect_all_prior_banking_l3_ids(bundle=bank_bundle, root=ROOT)
    bank_reserve = {
        str(t_b.task_id)
        for wb in (2, 3, 4)
        for t_b in bank_bundle["test_set"](wb)
        if str(t_b.task_id) not in bank_excl
    }
    if len(bank_reserve) != 47:
        raise RuntimeError(f"Gate 0 failed: expected 47 untouched Banking W2-W4 reserve test tasks, got {len(bank_reserve)}")

    # 1. Anti-relaunch checks
    anti_root = scratch_root / "anti_dir"
    (anti_root / "runs" / "dup_retail").mkdir(parents=True, exist_ok=True)
    blocked_dir = False
    try:
        assert_fresh_single_shot_run(anti_root, "dup_retail")
    except RuntimeError:
        blocked_dir = True
    if not blocked_dir:
        raise RuntimeError("Gate 0 failed: anti-relaunch did not block existing run_dir")

    anti_root_2 = scratch_root / "anti_ledger"
    l_dup = CostLedger(results_root=anti_root_2, run_id="dup_l_retail", phase="test", max_usd=1.0)
    c_dup = MeteredLLMClient(model="mock", ledger=l_dup)
    c_dup.generate_json(system_prompt="s", user_prompt="u", environment="test", method="m")
    shutil.rmtree(anti_root_2 / "runs" / "dup_l_retail")
    blocked_ledger = False
    try:
        assert_fresh_single_shot_run(anti_root_2, "dup_l_retail")
    except RuntimeError:
        blocked_ledger = True
    if not blocked_ledger:
        raise RuntimeError("Gate 0 failed: anti-relaunch did not block existing ledger row")

    # 2. Build disjoint historical fixtures from already-used `cl_retail_l3_42ep_sgeh_20261213` tasks
    sgeh_serve_p = ROOT / "results/raw/cl_retail_l3_42ep_sgeh_20261213/slb_retail_l3__sgeh_slb__gemini-3.8-flash__serve.jsonl"
    sgeh_test_p = ROOT / "results/raw/cl_retail_l3_42ep_sgeh_20261213/slb_retail_l3__sgeh_slb__gemini-3.8-flash__test.jsonl"
    hist_s_rows = [json.loads(ln) for ln in sgeh_serve_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hist_t_rows = [json.loads(ln) for ln in sgeh_test_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    all_s_map = {str(t.task_id): t for t in bundle["serving"]}
    all_t_map = {
        str(t.task_id): t
        for wp in range(len(bundle["rules"].WINDOW_STARTS))
        for t in bundle["test_set"](wp)
    }

    g0_serve_tasks: list[Any] = []
    g0_serve_entries: list[RetailPilotServingEntry] = []
    for idx_s, r in enumerate(hist_s_rows, 1):
        tid = str(r["task_id"])
        tk = all_s_map[tid]
        wp = int(r["window"])
        uw = int(retail_rules.PRESENTED_WINDOWS[wp])
        tick_s = int(retail_rules.WINDOW_STARTS[uw])
        g0_serve_tasks.append(tk)
        g0_serve_entries.append(
            RetailPilotServingEntry(
                serving_episode=idx_s,
                presented_window=wp,
                underlying_window=uw,
                window_start_tick=tick_s,
                canonical_serving_pos=idx_s - 1,
                task_id=tid,
                sha256_selection_key="gate0_fixture",
                public_order_id=str(tk.z["order_id"]),
                expected_public_scope=infer_public_slb_scope(str(tk.instruction)),
                audit_slice=str(tk.z["slice"]),
                audit_family=str(tk.z["family"]),
            )
        )

    cut_curr_hist = {1: 8, 2: 16, 3: 24}
    cut_lag_hist = {1: 0, 2: 8, 3: 16}
    g0_test_tasks: list[Any] = []
    g0_test_entries: list[RetailPilotTestEntry] = []
    for idx_t, r in enumerate(hist_t_rows, 1):
        tid = str(r["task_id"])
        tk = all_t_map[tid]
        wp = int(r["window"])
        uw = int(retail_rules.PRESENTED_WINDOWS[wp])
        tick_s = int(retail_rules.WINDOW_STARTS[uw])
        g0_test_tasks.append(tk)
        g0_test_entries.append(
            RetailPilotTestEntry(
                task_index=idx_t,
                presented_window=wp,
                underlying_window=uw,
                window_start_tick=tick_s,
                canonical_window_pos=idx_t - 1,
                current_serving_cutoff=cut_curr_hist[wp],
                lagged_serving_cutoff=cut_lag_hist[wp],
                frozen_timestamp=cut_curr_hist[wp] + 1,
                task_id=tid,
                sha256_selection_key="gate0_fixture",
                public_order_id=str(tk.z["order_id"]),
                expected_public_scope=infer_public_slb_scope(str(tk.instruction)),
                audit_slice=str(tk.z["slice"]),
                audit_family=str(tk.z["family"]),
            )
        )

    # Guard against touching ANY unused retail task (including selected 24+21 and all reserves) during Gate 0!
    if ({e.task_id for e in g0_serve_entries} | {e.task_id for e in g0_test_entries}) & all_unused_retail_ids:
        raise RuntimeError("Gate 0 fixture overlapped unused retail_l3 tasks!")

    g0_excl = excl_set - ({e.task_id for e in g0_serve_entries} | {e.task_id for e in g0_test_entries})
    orig_env_reset = Env.reset

    def _guarded_reset(self_env: Env, task_obj: Any = None) -> Any:
        tid_chk = getattr(task_obj, "task_id", None)
        if tid_chk is not None and str(tid_chk) in all_unused_retail_ids:
            raise AssertionError(f"Gate 0 isolation violated: unused task {tid_chk} accessed during Gate 0!")
        return orig_env_reset(self_env, task_obj)

    freeze_ok = {"checked": False}

    def _check_freeze(frozen_path: Path, test_reward_calls_so_far: int) -> None:
        if test_reward_calls_so_far != 0:
            raise RuntimeError(f"Gate 0 failed: test_reward_calls_so_far={test_reward_calls_so_far} != 0 before Phase 4!")
        if not frozen_path.is_file():
            raise RuntimeError("Gate 0 failed: frozen_decisions_pre_feedback.jsonl missing!")
        rows_f = [json.loads(ln) for ln in frozen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows_f) != len(g0_test_entries):
            raise RuntimeError(f"Gate 0 failed: expected {len(g0_test_entries)} frozen rows, got {len(rows_f)}")
        if any(not FORBIDDEN_SCORE_KEYS.isdisjoint(r.keys()) for r in rows_f):
            raise RuntimeError("Gate 0 failed: frozen_decisions_pre_feedback.jsonl contained score keys!")
        no_score_p1 = frozen_path.parent / "phase1_test_drafts_no_scores.jsonl"
        p1_rows = [json.loads(ln) for ln in no_score_p1.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(p1_rows) != len(g0_test_entries) or any(not FORBIDDEN_SCORE_KEYS.isdisjoint(r.keys()) for r in p1_rows):
            raise RuntimeError("Gate 0 failed: phase1_test_drafts_no_scores.jsonl missing or contained score keys!")
        freeze_ok["checked"] = True

    Env.reset = _guarded_reset  # type: ignore[method-assign]
    try:
        stale_factory = make_stale_docs_retail_responder_factory(bundle)
        g0_ckpt = scratch_root / "g0_full" / "runs" / "g0_retail_check"
        g0_ledger = CostLedger(results_root=scratch_root / "g0_full", run_id="g0_retail_check", phase="test", max_usd=1.0)
        g0_client = MeteredLLMClient(model="mock", ledger=g0_ledger)

        g0_res = run_retail_transfer_pilot_experiment(
            bundle=bundle,
            serving_tasks=g0_serve_tasks,
            serving_entries=g0_serve_entries,
            test_tasks=g0_test_tasks,
            test_entries=g0_test_entries,
            excluded_task_ids=g0_excl,
            drafter_client=g0_client,
            reviewer_client=g0_client,
            ledger=g0_ledger,
            checkpoint_dir=g0_ckpt,
            custom_serving_actor_factory=stale_factory,
            custom_test_drafter_factory=stale_factory,
            custom_h_chooser_responder=lambda _sp, _up: {"chosen_candidate_index": 0, "rationale": "Gate-0 keep."},
            on_before_phase4_scoring=_check_freeze,
        )
        if not freeze_ok["checked"]:
            raise RuntimeError("Gate 0 freeze callback did not run!")

        ov = g0_res["summary"]["overall_all_21"]
        # Under stale DOCS_VIEW drafts on the 18 historical tests, W2 rescues T09, T10, T12 (+3) and W3 loses T14 (-1) -> 10 vs 8!
        if ov["a_strict_current"] <= ov["a_no_history"]:
            raise RuntimeError(f"Gate 0 stale-manual sanity check failed: {ov}")
        bw1 = g0_res["summary"]["by_window"]["W1"]
        if bw1["a_strict_lagged"] != bw1["a_no_history"] or bw1["d_strict_lagged"] != bw1["draft"]:
            raise RuntimeError(f"Gate 0 first-window 0-episode lagged parity failed: {bw1}")

        # 3. Mid-run BudgetExceededError partial preservation check
        mid_ledger = CostLedger(results_root=scratch_root / "g0_mid", run_id="g0_mid_retail", phase="test", max_usd=0.020)
        mid_client = MeteredLLMClient(model="mock", ledger=mid_ledger)
        cnt = {"n": 0}

        def _exhaust_serve(_t: Any, s_e: RetailPilotServingEntry) -> Callable[[str, str, int, Env], dict[str, Any]]:
            def _resp(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
                cnt["n"] += 1
                if cnt["n"] == 3:
                    mid_ledger.run_usd = 0.019
                    mid_ledger.check_budget(reserve_usd=0.005)
                if turn == 0:
                    return {"tool": "get_order_details", "args": {"order_id": s_e.public_order_id}, "rationale": "L."}
                return {"tool": FINISH_ACTION_NAME, "args": {"decision": "refuse", "reason": "service_not_offered"}, "rationale": "F."}

            return _resp

        mid_res = run_retail_transfer_pilot_experiment(
            bundle=bundle,
            serving_tasks=g0_serve_tasks[:3],
            serving_entries=g0_serve_entries[:3],
            test_tasks=g0_test_tasks[:3],
            test_entries=g0_test_entries[:3],
            excluded_task_ids=g0_excl,
            drafter_client=mid_client,
            reviewer_client=mid_client,
            ledger=mid_ledger,
            checkpoint_dir=scratch_root / "g0_mid" / "runs" / "g0_mid_retail",
            custom_serving_actor_factory=_exhaust_serve,
        )
        if mid_res["summary"]["verdict"] != "incomplete":
            raise RuntimeError("Gate 0 mid-run budget check did not mark verdict='incomplete'")
    finally:
        Env.reset = orig_env_reset  # type: ignore[method-assign]

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "anti_relaunch_run_dir_blocked": blocked_dir,
        "anti_relaunch_ledger_blocked": blocked_ledger,
        "excluded_prior_retail_ids_count": len(excl_set),
        "selected_fresh_serving_episodes_count": len(sel_serve_ids),
        "selected_fresh_test_tasks_count": len(sel_test_ids),
        "remaining_untouched_w2_w4_return_exchange_reserve_test_tasks": len(retail_re_reserve_ids),
        "untouched_banking_w2_w4_reserve_test_tasks": len(bank_reserve),
        "gate0_isolated_from_all_unused_retail_tasks": True,
        "score_free_phase1_draft_file_verified": True,
        "pre_feedback_freeze_before_test_reward_verified": True,
        "first_window_lagged_zero_episode_parity_verified": True,
        "mid_run_budget_exhaustion_partial_preserved": True,
        "gate0_fixture_a_no_history_correct_of_18": ov["a_no_history"],
        "gate0_fixture_a_strict_current_correct_of_18": ov["a_strict_current"],
        "gate0_fixture_a_strict_lagged_correct_of_18": ov["a_strict_lagged"],
        "offline_spend_usd": 0.0,
    }


def render_retail_transfer_summary_md(
    *,
    run_id: str,
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    gate0_checks: dict[str, Any],
    reconciliation: dict[str, Any],
) -> str:
    verdict = str(summary["verdict"]).lower()
    adapt_verdict = str(summary["adaptation_verdict"])
    cc = summary["completion_counts"]
    zf = summary["zero_feedback_leakage_proof"]
    ex = summary["extra_readonly_lookup_accounting"]
    ov = summary["overall_all_21"]
    bw = summary["by_window"]
    bsc = summary["by_scope"]
    bsl = summary["by_slice"]
    ps = summary["primary_a_strict_current_screen"]
    ad = summary["adaptation_w3_w4"]
    hd = summary["exploratory_h_decomposition"]
    sp = summary["serving_24_prefix_diagnostic"]["totals_24"]
    acc = summary["accounting"]

    lines = [
        f"# Prospective `Retail L3` `24 + 21` Transfer & Matched `Manual + Feedback` Pilot Report (`{run_id}`)",
        "",
        f"**Primary Development Screen (`A_strict_current` on `N = 21`): `{verdict}` · Multi-Window Adaptation (`W3–W4` Per-Request Changed Outcomes): `{adapt_verdict}`**",
        "",
        f"- **Protocol:** Pre-registered prospective pilot (`setup-debates/2026-12-17-deterministic-control-and-retail-transfer-design.md`, 19 Dec revision), excluding all `{gate0_checks['excluded_prior_retail_ids_count']}` prior `retail_l3` IDs across raw logs, run reports, and debates; restricted strictly by public customer instruction to **returns and exchanges** across presented `W2, W3, W4 -> underlying W3, W5, W6` (`ticks 270, 450, 540`).",
        f"- **Untouched reserves preserved:** `{gate0_checks['remaining_untouched_w2_w4_return_exchange_reserve_test_tasks']}` untouched `Retail L3` `W2–W4` return/exchange test tasks and all `{gate0_checks['untouched_banking_w2_w4_reserve_test_tasks']}` `Banking L3` `W2–W4` reserve test tasks.",
        f"- **Serving stream (`24` episodes, `8/window`, `0` rule-writer calls):** Shared cached-manual drafter scored **`{cc['serving_cached_manual_correct']}/{cc['completed_serving_episodes']}`** (`$0.00` retrospective prefix replay on `S01..S24`: `Draft = {sp['draft']}/24`, `A_no_history = {sp['a_no_history']}/24`, `A_strict_prev_window = {sp['a_strict_prev_window']}/24`, `A_strict_prefix = {sp['a_strict_prefix']}/24`, `D_strict_prev_window = {sp['d_strict_prev_window']}/24`, `D_strict_prefix = {sp['d_strict_prefix']}/24`).",
        f"- **Score-free pre-feedback freeze proof:** `test_reward_calls_before_freeze = {zf['test_reward_calls_before_freeze']}` · `phase1_test_drafts_no_scores_sha256 = {zf['phase1_test_drafts_no_scores_sha256']}` · `frozen_decisions_pre_feedback_sha256 = {zf['frozen_decisions_pre_feedback_sha256']}`.",
        f"- **Independent extra read-only lookup accounting:** Serving `24` episodes added **`{ex['serving_24_total_extra_readonly_lookups']}`** sandbox read-only lookups (`{ex['serving_24_episodes_needing_extra_lookups']}/24` episodes); Test `21` drafts added **`{ex['test_21_total_extra_readonly_lookups']}`** sandbox read-only lookups (`{ex['test_21_tasks_needing_extra_lookups']}/21` tasks).",
        f"- **Cost & ledger reconciliation:** **`${reconciliation['reconciled_usd']:.6f}`** across **`{reconciliation['reconciled_calls']}`** calls (`<= ${acc['hard_budget_cap_usd']:.2f}` hard cap; serving `${acc['serving_24_usd']:.6f}`, test drafts `${acc['test_21_drafts_usd']:.6f}`, exploratory `H` `${acc['exploratory_h_usd']:.6f}`; ledger delta `${reconciliation['delta_usd']:.8f}`).",
        "",
        "## 1. Overall & Per-Window Test Accuracy (`N = 21` Held-Out Return/Exchange Tasks)",
        "",
        "| Subset | `n` | `Draft` | `D_strict_lag` | `D_strict_curr` (`Draft+Ev`) | `A_no_hist` (`Manual`) | `A_strict_lag` (`Manual+Lag`) | **`A_strict_curr` (`Manual+Ev`)** | `H` (`A_hybrid_curr`) | `A_logged_only_curr` (`0` extra RO) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **All `W2–W4` Tests** | **`21`** | `{ov['draft']}/21` | `{ov['d_strict_lagged']}/21` | `{ov['d_strict_current']}/21` | `{ov['a_no_history']}/21` | `{ov['a_strict_lagged']}/21` | **`{ov['a_strict_current']}/21`** | `{ov['a_hybrid_current']}/21` | `{ov['a_logged_only_current']}/21` |",
    ]
    for w_lbl in ("W2", "W3", "W4"):
        if w_lbl in bw:
            w = bw[w_lbl]
            n_w = w["n"]
            lines.append(
                f"| `{w_lbl}` | `{n_w}` | `{w['draft']}/{n_w}` | `{w['d_strict_lagged']}/{n_w}` | `{w['d_strict_current']}/{n_w}` | `{w['a_no_history']}/{n_w}` | `{w['a_strict_lagged']}/{n_w}` | **`{w['a_strict_current']}/{n_w}`** | `{w['a_hybrid_current']}/{n_w}` | `{w['a_logged_only_current']}/{n_w}` |"
            )
    chg_n = ad["changed_outcome_subset_n"]
    ct = ad["changed_outcome_totals"]
    lt = ad["later_windows_totals"]
    ln_n = ad["later_windows_n"]
    lines.extend(
        [
            f"| **`W3–W4` Later Windows** | `{ln_n}` | `{lt['draft']}/{ln_n}` | `{lt['d_strict_lagged']}/{ln_n}` | `{lt['d_strict_current']}/{ln_n}` | `{lt['a_no_history']}/{ln_n}` | `{lt['a_strict_lagged']}/{ln_n}` | **`{lt['a_strict_current']}/{ln_n}`** | `{lt['a_hybrid_current']}/{ln_n}` | `{lt['a_logged_only_current']}/{ln_n}` |",
            f"| **`W3–W4` Per-Request Changed** | **`{chg_n}`** | `{ct['draft']}/{chg_n}` | `{ct['d_strict_lagged']}/{chg_n}` | `{ct['d_strict_current']}/{chg_n}` | `{ct['a_no_history']}/{chg_n}` | `{ct['a_strict_lagged']}/{chg_n}` | **`{ct['a_strict_current']}/{chg_n}`** | `{ct['a_hybrid_current']}/{chg_n}` | `{ct['a_logged_only_current']}/{chg_n}` |",
        ]
    )
    for sc_k, sc_v in sorted(bsc.items()):
        n_s = sc_v["n"]
        lines.append(
            f"| Scope `{sc_k}` | `{n_s}` | `{sc_v['draft']}/{n_s}` | `{sc_v['d_strict_lagged']}/{n_s}` | `{sc_v['d_strict_current']}/{n_s}` | `{sc_v['a_no_history']}/{n_s}` | `{sc_v['a_strict_lagged']}/{n_s}` | **`{sc_v['a_strict_current']}/{n_s}`** | `{sc_v['a_hybrid_current']}/{n_s}` | `{sc_v['a_logged_only_current']}/{n_s}` |"
        )
    for sl_k, sl_v in sorted(bsl.items()):
        n_s = sl_v["n"]
        lines.append(
            f"| Slice `{sl_k}` | `{n_s}` | `{sl_v['draft']}/{n_s}` | `{sl_v['d_strict_lagged']}/{n_s}` | `{sl_v['d_strict_current']}/{n_s}` | `{sl_v['a_no_history']}/{n_s}` | `{sl_v['a_strict_lagged']}/{n_s}` | **`{sl_v['a_strict_current']}/{n_s}`** | `{sl_v['a_hybrid_current']}/{n_s}` | `{sl_v['a_logged_only_current']}/{n_s}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Pre-Registered Decision Checks & Exploratory `H` Decomposition",
            f"1. **Primary Screen (`A_strict_current`, `N = 21`):** "
            f"`A_strict_current − A_no_history = {ps['a_strict_current_minus_a_no_history']:+d}` (`>= +2`: `{ps['meets_min_2_over_manual']}`) · "
            f"`A_strict_current − Draft = {ps['a_strict_current_minus_draft']:+d}` (`>= +3`: `{ps['meets_min_3_over_draft']}`; `D_strict_current − Draft = {ps['d_strict_current_minus_draft']:+d}`) · "
            f"`positive windows = {len(ps['positive_windows_a_strict_current'])}/3` `{ps['positive_windows_a_strict_current']}` (`>= 2`: `{ps['meets_min_2_windows']}`) · "
            f"`routine/reopen regressions = {ps['routine_or_reopen_regressions_a_count']}` `{ps['routine_or_reopen_regressions_a_tasks']}` (`<= 1`: `{ps['meets_max_1_routine_or_reopen_regression']}`) -> **`{verdict}`**.",
            f"2. **Multi-Window Adaptation (`W3–W4` Per-Request Changed Outcomes):** "
            f"`changed_outcome_subset_n = {ad['changed_outcome_subset_n']}` `{ad['changed_outcome_task_indices']}` (reopened to `DOCS_VIEW`: `{ad['reopened_to_docs_task_indices']}`) · "
            f"`A_strict_current` wins vs `A_strict_lagged` = `{ad['a_strict_current_wins_vs_lagged_on_changed']}` vs losses = `{ad['a_strict_current_losses_vs_lagged_on_changed']}` "
            f"(`D_strict_current` wins vs lagged = `{ad['d_strict_current_wins_vs_lagged_on_changed']}` vs losses = `{ad['d_strict_current_losses_vs_lagged_on_changed']}`) -> **`{adapt_verdict}`** (`changed_subset_signal = {summary['changed_subset_signal']}`).",
            f"3. **Exploratory `H` (`>= 2` Distinct Compiled Edits):** "
            f"Triggered on `{hd['triggered_count']}/21` tasks `{hd['triggered_task_indices']}` (`{hd['h_calls']}` calls, `${hd['h_usd']:.6f}`, `{hd['h_latency_ms']} ms`) · "
            f"rescues over `A_strict_current`: `{hd['rescues_over_a_strict_current']}` · harms: `{hd['harms_over_a_strict_current']}` · "
            f"`whether-to-edit = {hd['whether_to_edit_correct']}` · `which-edit = {hd['which_edit_correct_when_edit_chosen_and_solvable']}` · "
            f"`USD/additional correct = {hd['usd_per_additional_correct_case']}`.",
            "",
            "## 3. Per-Case Test Attribution, Changed-Outcome Flags & Scores (`T01..T21`)",
            "",
            "|Idx|Win/uW (Tick)|Task ID|Slice/Fam|Changed (`w-1->w`)|Extra RO|`Draft`|`A_no_hist`|`A_lag`|**`A_curr`**|`D_curr`|`H`|Supp. Eps|Defer / Edits|",
            "|---:|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )

    for c in cases:
        sc = c["scores"]
        if c["changed_since_prev_presented_window"] is None:
            chg_txt = "n/a (W2)"
        elif c["reopened_to_docs_post_freeze"]:
            chg_txt = "yes (reopen)"
        elif c["changed_since_prev_presented_window"]:
            chg_txt = "yes"
        else:
            chg_txt = "no"
        ad_det = c["a_strict_current_detail"]
        def_txt = ad_det["defer_reason"] or (f"1-edit" if ad_det["distinct_compiled_edit_count"] == 1 else "docs")
        if c["exploratory_h_detail"]["h_triggered"]:
            def_txt = f"{def_txt} (H->idx={c['exploratory_h_detail']['chosen_candidate_index']})"
        lines.append(
            f"|`T{c['task_index']:02d}`|`W{c['presented_window']}/uW{c['underlying_window']} ({c['window_start_tick']})`|`{c['task_id']}`|`{c['audit_slice']}/{c['audit_family']}`|`{chg_txt}`|`{c['extra_readonly_lookups_completed']}`|`{sc['draft']:.0f}`|`{sc['a_no_history']:.0f}`|`{sc['a_strict_lagged']:.0f}`|**`{sc['a_strict_current']:.0f}`**|`{sc['d_strict_current']:.0f}`|`{sc['a_hybrid_current']:.0f}`|`{ad_det['supporting_serving_episodes']}`|`{def_txt}`|"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run prospective Retail L3 24+21 transfer pilot.")
    parser.add_argument("--run-id", default=DEFAULT_RETAIL_TRANSFER_RUN_ID)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=HARD_BUDGET_CAP_USD)
    parser.add_argument("--gate0-only", action="store_true", help="Run offline $0.00 Gate-0 checks only and exit.")
    args = parser.parse_args(argv)

    if args.model not in ALLOWED_MODELS:
        raise ValueError(f"Model '{args.model}' not in ALLOWED_MODELS={sorted(ALLOWED_MODELS)}")
    if not (0.0 < args.max_usd <= HARD_BUDGET_CAP_USD):
        raise ValueError(f"--max-usd must be in (0, {HARD_BUDGET_CAP_USD}], got {args.max_usd}")

    results_root = (ROOT / "results").resolve()
    run_id = CostLedger._sanitize_id(str(args.run_id))
    if run_id != args.run_id:
        raise ValueError(f"Unsanitized --run-id '{args.run_id}'")

    if not args.gate0_only:
        assert_fresh_single_shot_run(results_root, run_id)

    bundle, serve_tasks, serve_entries, test_tasks, test_entries, manifest_doc = select_retail_transfer_pilot_manifest(
        root=ROOT,
        ignore_run_id=run_id,
    )

    with tempfile.TemporaryDirectory(prefix="gate0_retail_pilot_") as tmp_s:
        gate0_checks = run_gate0_retail_transfer_checks(
            bundle=bundle,
            serving_entries=serve_entries,
            test_entries=test_entries,
            manifest_doc=manifest_doc,
            scratch_root=Path(tmp_s),
        )
    print(
        "[Gate 0 $0.00 Passed]",
        f"excluded={gate0_checks['excluded_prior_retail_ids_count']}",
        f"selected=24+21",
        f"retail_w2_w4_re_reserve={gate0_checks['remaining_untouched_w2_w4_return_exchange_reserve_test_tasks']}",
        f"banking_reserve={gate0_checks['untouched_banking_w2_w4_reserve_test_tasks']}",
        f"fixture_A_curr={gate0_checks['gate0_fixture_a_strict_current_correct_of_18']}/18 vs A_no_hist={gate0_checks['gate0_fixture_a_no_history_correct_of_18']}/18",
    )
    if args.gate0_only:
        return 0

    run_dir, _raw_dir = assert_fresh_single_shot_run(results_root, run_id)
    run_dir = _assert_within_workspace(run_dir, root=ROOT)
    run_dir.mkdir(parents=True, exist_ok=True)

    atomic_write_json(run_dir / "manifest.json", manifest_doc)
    atomic_write_json(run_dir / "checks.json", gate0_checks)

    ledger = CostLedger(
        results_root=results_root,
        run_id=run_id,
        phase="tier1_dev_retail_transfer_pilot",
        max_usd=args.max_usd,
    )
    drafter_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        temperature=0.0,
        max_output_tokens=2048,
        thinking_budget=0,
    )
    reviewer_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        temperature=0.0,
        max_output_tokens=1024,
        thinking_budget=0,
    )

    exp_res = run_retail_transfer_pilot_experiment(
        bundle=bundle,
        serving_tasks=serve_tasks,
        serving_entries=serve_entries,
        test_tasks=test_tasks,
        test_entries=test_entries,
        excluded_task_ids=set(manifest_doc["excluded_task_ids"]),
        drafter_client=drafter_client,
        reviewer_client=reviewer_client,
        ledger=ledger,
        checkpoint_dir=run_dir,
    )

    reconciliation = reconcile_retail_pilot_ledger(results_root=results_root, run_id=run_id, ledger=ledger)
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)

    report_doc = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "max_usd": args.max_usd,
        "gate0_checks": gate0_checks,
        "ledger_reconciliation": reconciliation,
        "summary": exp_res["summary"],
        "serve_prefix_records": exp_res.get("serve_prefix_records", []),
    }
    atomic_write_json(run_dir / "report.json", report_doc)

    if exp_res["cases"]:
        md_txt = render_retail_transfer_summary_md(
            run_id=run_id,
            summary=exp_res["summary"],
            cases=exp_res["cases"],
            gate0_checks=gate0_checks,
            reconciliation=reconciliation,
        )
        (run_dir / "summary.md").write_text(md_txt, encoding="utf-8")

    print(
        f"[{run_id} Completed]",
        "verdict=",
        exp_res["summary"]["verdict"],
        "adaptation_verdict=",
        exp_res["summary"]["adaptation_verdict"],
        "overall=",
        exp_res["summary"].get("overall_all_21"),
        f"usd=${reconciliation['reconciled_usd']:.6f} ({reconciliation['reconciled_calls']} calls)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
