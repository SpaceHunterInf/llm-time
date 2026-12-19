#!/usr/bin/env python3
"""Single-Process Runner for `setup-debates/2026-12-18-independent-banking-lagged-control-study.md`
(`slb_bank_independent_lagged_control_20261217`).

Strict dispatch boundary:
  - One process, one run ID (`slb_bank_independent_lagged_control_20261217`), one shared `CostLedger`
    with one single hard cap (`--max-usd 1.45`).
  - Refuses to relaunch if `run_dir`, `raw_dir`, or any `api_ledger.jsonl` row already exists for `run_id`.
  - Executes complete Gate 0 ($0.00) verification in an isolated temp workspace on disjoint historical
    fixtures (`13 Dec` serving + `DEV2` test, guarded at runtime so zero selected Study A serving/test tasks
    or remaining reserve tasks are ever touched during Gate 0) before creating `run_dir` or making paid calls.
  - Emits `manifest.json`, `checks.json`, `serving_episodes.jsonl`, `phase1_test_drafts_no_scores.jsonl`,
    `frozen_decisions_pre_feedback.jsonl`, `cases.jsonl`, `ledger_reconciliation.json`, `report.json`, and `summary.md`.
"""

from __future__ import annotations

import argparse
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

from scripts.audit_unit_review_offline_controls import FORBIDDEN_SCORE_KEYS  # type: ignore[import-not-found]  # noqa: E402
from scripts.run_banking_selective_review import (  # noqa: E402
    make_selective_review_stale_drafter_factory,
    reconcile_selective_review_ledger,
)
from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import assert_fresh_single_shot_run  # noqa: E402
from src.harnesses.independent_banking_study import (  # noqa: E402
    DEFAULT_INDEPENDENT_BANKING_RUN_ID,
    HARD_BUDGET_CAP_USD,
    IndependentServingEntry,
    run_independent_banking_lagged_control_experiment,
    select_independent_banking_study_manifest,
    summarize_independent_banking_experiment,
)
from src.harnesses.selective_distinct_review import (  # noqa: E402
    SelectiveReviewTaskEntry,
    load_frozen_serving_rows,
)
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes study runners.

ALLOWED_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})


def _make_stale_serving_actor_factory() -> Callable[[Any, IndependentServingEntry], Callable[[str, str, int, Env], dict[str, Any]]]:
    """Deterministic Gate-0 stale-manual serving responder (queries public lookups + docs, commits manual prescription)."""
    base_factory = make_selective_review_stale_drafter_factory()

    def _wrap(task: Any, s_entry: IndependentServingEntry) -> Callable[[str, str, int, Env], dict[str, Any]]:
        fake_test_entry = SelectiveReviewTaskEntry(
            task_index=s_entry.serving_episode,
            window=s_entry.window,
            canonical_window_pos=s_entry.canonical_serving_pos,
            row_cutoff=s_entry.serving_episode,
            frozen_timestamp=s_entry.serving_episode,
            task_id=s_entry.task_id,
            sha256_selection_key=s_entry.sha256_selection_key,
            sha256_random_control_key=s_entry.sha256_selection_key,
            public_case_id=s_entry.public_case_id,
            expected_public_scope=s_entry.expected_public_scope,
            cached_doc_keys_shown=[],
            audit_slice=s_entry.audit_slice,
            audit_family=s_entry.audit_family,
        )
        return base_factory(task, fake_test_entry)

    return _wrap


def run_gate0_independent_banking_checks(
    *,
    bundle: dict[str, Any],
    serving_entries: list[IndependentServingEntry],
    test_entries: list[SelectiveReviewTaskEntry],
    manifest_doc: dict[str, Any],
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute complete offline ($0.00) Gate-0 checks on disjoint historical fixtures before paid execution."""
    excl_set = set(manifest_doc["excluded_task_ids"])
    if len(excl_set) < 494:
        raise RuntimeError(f"Gate 0 failed: expected >= 494 excluded banking_l3 IDs, got {len(excl_set)}")

    sel_serve_ids = {e.task_id for e in serving_entries}
    sel_test_ids = {e.task_id for e in test_entries}
    if len(sel_serve_ids) != 54 or len(sel_test_ids) != 42:
        raise RuntimeError("Gate 0 failed: expected 54 serving and 42 test tasks")
    if (sel_serve_ids | sel_test_ids) & excl_set or (sel_serve_ids & sel_test_ids):
        raise RuntimeError("Gate 0 failed: overlap detected among serving, test, or 494 excluded IDs!")

    # Verify 47 untouched reserve W2-W4 test tasks remain
    reserve_ids: set[str] = set()
    for w in (2, 3, 4):
        for t_cand in bundle["test_set"](w):
            tid_c = str(t_cand.task_id)
            if tid_c not in excl_set and tid_c not in sel_test_ids:
                reserve_ids.add(tid_c)
    if len(reserve_ids) != 47:
        raise RuntimeError(f"Gate 0 failed: expected 47 untouched reserve W2-W4 test tasks, got {len(reserve_ids)}")

    # 1. Anti-relaunch checks
    anti_root = scratch_root / "anti_dir"
    (anti_root / "runs" / "dup_run").mkdir(parents=True, exist_ok=True)
    blocked_dir = False
    try:
        assert_fresh_single_shot_run(anti_root, "dup_run")
    except RuntimeError:
        blocked_dir = True
    if not blocked_dir:
        raise RuntimeError("Gate 0 failed: anti-relaunch did not block existing run_dir")

    anti_root_2 = scratch_root / "anti_ledger"
    l_dup = CostLedger(results_root=anti_root_2, run_id="dup_l_run", phase="test", max_usd=1.0)
    c_dup = MeteredLLMClient(model="mock", ledger=l_dup)
    c_dup.generate_json(system_prompt="s", user_prompt="u", environment="test", method="m")
    shutil.rmtree(anti_root_2 / "runs" / "dup_l_run")
    blocked_ledger = False
    try:
        assert_fresh_single_shot_run(anti_root_2, "dup_l_run")
    except RuntimeError:
        blocked_ledger = True
    if not blocked_ledger:
        raise RuntimeError("Gate 0 failed: anti-relaunch did not block existing ledger row")

    # 2. Build disjoint historical fixtures (13 Dec 54 serving tasks + DEV2 42 test tasks)
    hist_serve_rows = load_frozen_serving_rows()
    hist_serve_ids = [str(r["task_id"]) for r in hist_serve_rows]
    all_serve_map = {str(t.task_id): t for t in bundle["serving"]}
    g0_serve_tasks = [all_serve_map[tid] for tid in hist_serve_ids]
    g0_serve_entries = [
        IndependentServingEntry(
            serving_episode=idx_s,
            window=int(r["window"]),
            canonical_serving_pos=idx_s - 1,
            task_id=str(r["task_id"]),
            sha256_selection_key="gate0_fixture",
            public_case_id=str(r.get("public_case_id") or r["instruction"].split()[2].strip(".,:")),
            expected_public_scope=infer_public_slb_scope(str(r["instruction"])),
            audit_slice=str(g0_serve_tasks[idx_s - 1].z.get("slice", "")),
            audit_family=str(g0_serve_tasks[idx_s - 1].z.get("family", "")),
        )
        for idx_s, r in enumerate(hist_serve_rows, 1)
    ]
    # Re-extract clean public_case_id via regex from instruction
    import re as _re
    _cid_re = _re.compile(r"\b((?:TXN|LIM|TRF)-\d+)\b")
    g0_serve_entries = [
        IndependentServingEntry(
            serving_episode=e.serving_episode,
            window=e.window,
            canonical_serving_pos=e.canonical_serving_pos,
            task_id=e.task_id,
            sha256_selection_key=e.sha256_selection_key,
            public_case_id=_cid_re.search(str(t.instruction)).group(1),  # type: ignore[union-attr]
            expected_public_scope=e.expected_public_scope,
            audit_slice=e.audit_slice,
            audit_family=e.audit_family,
        )
        for t, e in zip(g0_serve_tasks, g0_serve_entries)
    ]

    dev2_manifest = json.loads(
        (ROOT / "results/runs/slb_bank_selective_distinct_review_20261215/manifest.json").read_text(encoding="utf-8")
    )
    g0_test_entries = [SelectiveReviewTaskEntry(**item) for item in dev2_manifest["selected_tasks"]]
    g0_test_id_set = {e.task_id for e in g0_test_entries}
    g0_test_map = {
        str(t.task_id): t
        for w_d in (2, 3, 4)
        for t in bundle["test_set"](w_d)
        if str(t.task_id) in g0_test_id_set
    }
    g0_test_tasks = [g0_test_map[e.task_id] for e in g0_test_entries]

    protected_untouched_ids = sel_serve_ids | sel_test_ids | reserve_ids
    if ({e.task_id for e in g0_serve_entries} | g0_test_id_set) & protected_untouched_ids:
        raise RuntimeError("Gate 0 fixture overlapped protected untouched serving/test/reserve tasks!")

    g0_excl = excl_set - ({e.task_id for e in g0_serve_entries} | g0_test_id_set)

    # Runtime guard forbidding any `Env.reset` contact with protected untouched serving/test/reserve tasks!
    orig_env_reset = Env.reset

    def _guarded_reset(self_env: Env, task: Any = None) -> Any:
        tid_chk = getattr(task, "task_id", None)
        if tid_chk is not None and str(tid_chk) in protected_untouched_ids:
            raise AssertionError(f"Gate 0 isolation violated: untouched task {tid_chk} accessed during Gate 0!")
        return orig_env_reset(self_env, task)

    freeze_ok = {"checked": False}

    def _check_freeze(frozen_path: Path, test_reward_calls_so_far: int) -> None:
        if test_reward_calls_so_far != 0:
            raise RuntimeError(f"Gate 0 failed: test_reward_calls_so_far={test_reward_calls_so_far} before Phase 4!")
        if not frozen_path.is_file():
            raise RuntimeError("Gate 0 failed: frozen_decisions_pre_feedback.jsonl missing before Phase 4!")
        rows_f = [ln for ln in frozen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows_f) != 42:
            raise RuntimeError(f"Gate 0 failed: expected 42 frozen rows, got {len(rows_f)}")
        no_score_p1 = frozen_path.parent / "phase1_test_drafts_no_scores.jsonl"
        p1_rows = [json.loads(ln) for ln in no_score_p1.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(p1_rows) != 42 or any(not FORBIDDEN_SCORE_KEYS.isdisjoint(r.keys()) for r in p1_rows):
            raise RuntimeError("Gate 0 failed: phase1_test_drafts_no_scores.jsonl missing or contained score keys!")
        freeze_ok["checked"] = True

    Env.reset = _guarded_reset  # type: ignore[method-assign]
    try:
        # 3. Full 54-serve + 42-test offline Gate-0 run on disjoint fixtures
        g0_ckpt = scratch_root / "g0_full" / "runs" / "g0_indep_check"
        g0_ledger = CostLedger(results_root=scratch_root / "g0_full", run_id="g0_indep_check", phase="test", max_usd=1.0)
        g0_client = MeteredLLMClient(model="mock", ledger=g0_ledger)

        g0_res = run_independent_banking_lagged_control_experiment(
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
            custom_serving_actor_factory=_make_stale_serving_actor_factory(),
            custom_test_drafter_factory=make_selective_review_stale_drafter_factory(),
            on_before_phase4_scoring=_check_freeze,
        )
        if not freeze_ok["checked"]:
            raise RuntimeError("Gate 0 freeze callback did not run!")

        ov = g0_res["summary"]["overall_all_42"]
        if not (0 < ov["draft"] < 42) or ov["d_current"] <= ov["draft"]:
            raise RuntimeError(f"Gate 0 stale-manual sanity check failed: {ov}")
        # Verify W2 lagged had 0 episodes (`d_lagged == draft` on W2)
        bw = g0_res["summary"]["by_window"]
        if bw["W2"]["d_lagged"] != bw["W2"]["draft"]:
            raise RuntimeError(f"Gate 0 W2 lagged (max_episode=0) must equal W2 draft: {bw['W2']}")

        # 4. Mid-run BudgetExceededError partial preservation check
        mid_ledger = CostLedger(results_root=scratch_root / "g0_mid", run_id="g0_mid_indep", phase="test", max_usd=0.020)
        mid_client = MeteredLLMClient(model="mock", ledger=mid_ledger)
        cnt = {"n": 0}

        def _exhaust_serve(_t: Any, s_e: IndependentServingEntry) -> Callable[[str, str, int, Env], dict[str, Any]]:
            def _resp(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
                cnt["n"] += 1
                if cnt["n"] == 5:
                    mid_ledger.run_usd = 0.019
                    mid_ledger.check_budget(reserve_usd=0.005)
                if turn == 0:
                    return {"tool": "get_case_details", "args": {"case_id": s_e.public_case_id}, "rationale": "L."}
                if turn == 1:
                    return {"tool": "approve_case", "args": {"case_id": s_e.public_case_id}, "rationale": "A."}
                return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "F."}

            return _resp

        mid_res = run_independent_banking_lagged_control_experiment(
            bundle=bundle,
            serving_tasks=g0_serve_tasks[:3],
            serving_entries=g0_serve_entries[:3],
            test_tasks=g0_test_tasks[:3],
            test_entries=g0_test_entries[:3],
            excluded_task_ids=g0_excl,
            drafter_client=mid_client,
            reviewer_client=mid_client,
            ledger=mid_ledger,
            checkpoint_dir=scratch_root / "g0_mid" / "runs" / "g0_mid_indep",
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
        "excluded_prior_banking_ids_count": len(excl_set),
        "selected_fresh_serving_episodes_count": len(sel_serve_ids),
        "selected_fresh_test_tasks_count": len(sel_test_ids),
        "remaining_untouched_w2_w4_reserve_test_tasks": len(reserve_ids),
        "gate0_isolated_from_selected_and_reserve_tasks": True,
        "score_free_phase1_draft_file_verified": True,
        "pre_feedback_freeze_before_test_reward_verified": True,
        "w2_lagged_zero_episode_equals_draft_verified": True,
        "mid_run_budget_exhaustion_partial_preserved": True,
        "gate0_fixture_draft_correct_of_42": ov["draft"],
        "gate0_fixture_d_current_correct_of_42": ov["d_current"],
        "gate0_fixture_d_lagged_correct_of_42": ov["d_lagged"],
        "offline_spend_usd": 0.0,
    }


def render_independent_banking_summary_md(
    *,
    run_id: str,
    summary: dict[str, Any],
    gate0_checks: dict[str, Any],
    reconciliation: dict[str, Any],
) -> str:
    verdict = str(summary["verdict"]).lower()
    adapt_verdict = str(summary["adaptation_verdict"])
    cc = summary["completion_counts"]
    zf = summary["zero_feedback_leakage_proof"]
    ps = summary["primary_d_screen_checks"]
    ov = summary["overall_all_42"]
    bw = summary["by_window"]
    bwf = summary["by_workflow"]
    bsl = summary["by_slice"]
    ad = summary["adaptation_current_vs_lagged"]
    un = summary["uncertainty_and_exploratory_h"]
    acc = summary["accounting"]

    w34 = ad["w3_w4_all_28"]
    w34_chg = ad["w3_w4_changed_policy_subset"]
    all_chg = ad["all_42_changed_policy_subset"]
    pv = ad["previously_valid_drafts_failed_now"]

    lines = [
        f"# Independent Banking L3 History & Current-vs-Lagged Scripted Unit Review Report (`{run_id}`)",
        "",
        f"**Primary Development Screen (`D_current`): `{verdict}` · Adaptation Test (`D_current > D_lagged` on `W3–W4` Changed Actions): `{adapt_verdict}`**",
        "",
        f"- **Protocol:** Pre-registered prospective study (`setup-debates/2026-12-18-independent-banking-lagged-control-study.md`), excluding all `{gate0_checks['excluded_prior_banking_ids_count']}` prior `banking_l3` IDs (`54` disjoint serving episodes + `42` untouched test tasks; `{gate0_checks['remaining_untouched_w2_w4_reserve_test_tasks']}` `W2–W4` reserve test tasks untouched).",
        f"- **Serving policy:** Shared cached-manual drafter (`0` paid rule-writer calls), scoring `{cc['serving_cached_manual_correct']}/{cc['completed_serving_episodes']}` during sequential serving.",
        f"- **Score-free pre-feedback freeze proof:** `test_reward_calls_before_freeze = {zf['test_reward_calls_before_freeze']}` · `phase1_test_drafts_no_scores_sha256 = {zf['phase1_test_drafts_no_scores_sha256']}` · `frozen_decisions_pre_feedback_sha256 = {zf['frozen_decisions_pre_feedback_sha256']}`.",
        f"- **Primary screen checks (`D_current`, `$0.00` extra LLM calls):** "
        f"`D_current − Draft = {ps['d_current_minus_draft']:+d}` (`>= +3`: `{ps['meets_min_3_net_gain']}`) · "
        f"`positive windows = {ps['windows_with_positive_gain_d_current']}/3` (`>= 2`: `{ps['meets_min_2_windows']}`) · "
        f"`General/reopen regressions = {ps['general_or_reopen_regressions_count']}` `{ps['general_or_reopen_regressions_tasks']}` (`<= 1`: `{ps['meets_max_1_general_or_reopen_regression']}`).",
        f"- **Ledger spend:** **`${reconciliation['ledger_sum_usd']:.6f}`** across `{reconciliation['ledger_row_count']}` calls (rows `{reconciliation['first_ledger_row']}–{reconciliation['last_ledger_row']}`, single hard cap **`${HARD_BUDGET_CAP_USD:.2f}`**, model `{summary['pinned_model_version']}`, serving `${acc['phase0_serving_usd']:.4f}` + test drafts `${acc['phase1_test_drafts_usd']:.4f}` + exploratory `H` `${acc['phase3_exploratory_h_usd']:.4f}`, `reconciled_within_0_0005 = {reconciliation['reconciled_within_0_0005']}`).",
        "",
        "## 1. Accuracy Across Identical Shared Drafts (Frozen Pre-Scoring)",
        "",
        "| Subset | `n` | Draft (`Arm 0`) | **`D_current` (Primary `S1`)** | `D_lagged` (`w − 1` History) | `D_strict` (Abstain `>=2` Opts) | `D_cofire` (`Task 23` Diag) | `H` (Exploratory Hybrid) | `D_curr − Draft` | `D_curr − D_lag` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, rec in [
        ("**W2**", bw["W2"]),
        ("**W3**", bw["W3"]),
        ("**W4**", bw["W4"]),
        ("**All 42 Tasks (`W2–W4`)**", ov),
        ("**`W3–W4` Combined (Both Periods Observed)**", w34),
        (f"**All Changed-Policy Cases (`{all_chg['task_indices']}`)**", all_chg),
        (f"**`W3–W4` Changed-Policy Subset (`{w34_chg['task_indices']}`)**", w34_chg),
    ]:
        lines.append(
            f"| {label} | `{rec['n']}` | `{rec['draft']}/{rec['n']}` | **`{rec['d_current']}/{rec['n']}`** | "
            f"`{rec['d_lagged']}/{rec['n']}` | `{rec['d_strict']}/{rec['n']}` | `{rec['d_cofire']}/{rec['n']}` | "
            f"`{rec['h_exploratory']}/{rec['n']}` | **`{rec['d_current_minus_draft']:+d}`** | **`{rec['d_current_minus_d_lagged']:+d}`** |"
        )

    lines.extend(
        [
            "",
            "## 2. Breakdown by Rule Family & Policy Slice",
            "",
            "| Group | `n` | Draft | `D_current` | `D_lagged` | `D_cofire` | `H` (Exploratory) | `D_curr − Draft` | `D_curr − D_lag` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for wf_k, rec in bwf.items():
        lines.append(
            f"| `{wf_k}` | `{rec['n']}` | `{rec['draft']}/{rec['n']}` | `{rec['d_current']}/{rec['n']}` | "
            f"`{rec['d_lagged']}/{rec['n']}` | `{rec['d_cofire']}/{rec['n']}` | `{rec['h_exploratory']}/{rec['n']}` | "
            f"`{rec['d_current_minus_draft']:+d}` | `{rec['d_current_minus_d_lagged']:+d}` |"
        )
    for sl_k, rec in bsl.items():
        lines.append(
            f"| Slice `{sl_k}` | `{rec['n']}` | `{rec['draft']}/{rec['n']}` | `{rec['d_current']}/{rec['n']}` | "
            f"`{rec['d_lagged']}/{rec['n']}` | `{rec['d_cofire']}/{rec['n']}` | `{rec['h_exploratory']}/{rec['n']}` | "
            f"`{rec['d_current_minus_draft']:+d}` | `{rec['d_current_minus_d_lagged']:+d}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Adaptation (`D_current` vs. `D_lagged`) & Previously Valid Drafts",
            "",
            f"- **`W3–W4` Paired `D_current` vs. `D_lagged`:** wins = `{ad['w3_w4_paired_d_current_wins_vs_lagged']}`, losses = `{ad['w3_w4_paired_d_current_losses_vs_lagged']}`.",
            f"- **`W3–W4` Changed-Policy Paired `D_current` vs. `D_lagged`:** wins = `{w34_chg['paired_d_current_wins_vs_lagged']}`, losses = `{w34_chg['paired_d_current_losses_vs_lagged']}`.",
            f"- **Previously valid drafts (`Draft` right in `w - 1`, wrong in `w`) across `W2–W4`:** `{pv['all_w2_w4_count']}` tasks `{pv['all_w2_w4_tasks']}` — fixed by `D_current`: **`{len(pv['all_w2_w4_fixed_by_d_current'])}/{pv['all_w2_w4_count']}`** `{pv['all_w2_w4_fixed_by_d_current']}`; fixed by `D_lagged`: `{len(pv['all_w2_w4_fixed_by_d_lagged'])}/{pv['all_w2_w4_count']}` `{pv['all_w2_w4_fixed_by_d_lagged']}`.",
            f"- **Previously valid drafts with BOTH periods observed (`W3–W4`):** `{pv['both_periods_observed_w3_w4_count']}` tasks `{pv['both_periods_observed_w3_w4_tasks']}` — fixed by `D_current`: **`{len(pv['both_periods_observed_w3_w4_fixed_by_d_current'])}/{pv['both_periods_observed_w3_w4_count']}`** `{pv['both_periods_observed_w3_w4_fixed_by_d_current']}`; fixed by `D_lagged`: `{len(pv['both_periods_observed_w3_w4_fixed_by_d_lagged'])}/{pv['both_periods_observed_w3_w4_count']}` `{pv['both_periods_observed_w3_w4_fixed_by_d_lagged']}`.",
            f"- **All regressions vs. `Draft` (`Draft=100 -> Final=0`):** `D_current` = `{ps['all_regressions_d_current_tasks']}` · `D_lagged` = `{ps['all_regressions_d_lagged_tasks']}`.",
            "",
            "## 4. Uncertainty Separation (`Which Edit` vs. `Whether to Edit`) & Exploratory `H`",
            "",
            f"- **`D_current` candidate coverage (`draft=100 or alt=100`):** pre-abstention (`compiled_all_alt`) = **`{un['d_current_pre_abstention_candidate_coverage_of_42']}/42`** · post-abstention (`compiled_acc`) = **`{un['d_current_post_abstention_candidate_coverage_of_42']}/42`**.",
            f"- **`Which-edit` uncertainty (eligible for exploratory `H`: `WITHIN_FALSIFIED_INTERVAL` with `|D_alt(u)| >= 2`):** `{cc['h_eligible_multi_option_count']}` tasks `{un['which_edit_h_eligible_tasks']}` (`{cc['h_llm_calls_count']}` LLM calls; realized `H` vs. `D_current` disagreements = `{len(un['h_vs_d_current_realized_disagreements'])}`: `{json.dumps(un['h_vs_d_current_realized_disagreements'])}`).",
            f"- **`Whether-to-edit` uncertainty (`BOUNDARY_GAP` / `UNKNOWN_LOOKUP_GAP` cases where a `Score=100` surviving alternative was rejected by abstention):** `{len(un['whether_to_edit_rejected_viable_rescue_tasks'])}` tasks `{un['whether_to_edit_rejected_viable_rescue_tasks']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study A (`slb_bank_independent_lagged_control_20261217`).")
    parser.add_argument("--run-id", type=str, default=DEFAULT_INDEPENDENT_BANKING_RUN_ID)
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=HARD_BUDGET_CAP_USD)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--gate0-only", action="store_true", help="Run offline $0.00 Gate-0 checks only and exit.")
    parser.add_argument(
        "--finalize-from-disk",
        action="store_true",
        help="Recompute report.json, ledger_reconciliation.json, and summary.md from completed on-disk JSONLs ($0.00).",
    )
    args = parser.parse_args()

    if args.model not in ALLOWED_MODELS:
        raise ValueError(f"Model '{args.model}' not in allow-list {sorted(ALLOWED_MODELS)}")
    if not (0.0 < args.max_usd <= HARD_BUDGET_CAP_USD):
        raise ValueError(f"--max-usd must be in (0.0, {HARD_BUDGET_CAP_USD}], got {args.max_usd}")

    results_root = args.results_root.resolve()
    if not results_root.is_relative_to(ROOT.resolve()):
        raise ValueError(f"--results-root '{results_root}' must reside inside workspace '{ROOT}'")

    if args.finalize_from_disk:
        import hashlib as _hashlib
        from scripts.run_banking_selective_review import inspect_run_ledger_rows

        run_dir = (results_root / "runs" / args.run_id).resolve()
        if not run_dir.is_dir() or not run_dir.is_relative_to(results_root):
            raise RuntimeError(f"Missing run_dir for --finalize-from-disk: {run_dir}")
        gate0_checks = json.loads((run_dir / "checks.json").read_text(encoding="utf-8"))
        serving_rows = [
            json.loads(ln) for ln in (run_dir / "serving_episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        case_rows = [
            json.loads(ln) for ln in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        p1_sha = _hashlib.sha256((run_dir / "phase1_test_drafts_no_scores.jsonl").read_bytes()).hexdigest()
        frz_sha = _hashlib.sha256((run_dir / "frozen_decisions_pre_feedback.jsonl").read_bytes()).hexdigest()
        l_info = inspect_run_ledger_rows(results_root, args.run_id)
        pinned_vers = sorted({str(r.get("model_version") or "") for r in l_info["rows"]} - {""})
        pinned_ver = pinned_vers[0] if len(pinned_vers) == 1 else args.model

        class _DiskLedgerView:
            run_calls = len(l_info["rows"])
            run_errors = int(l_info["error_calls"]) + int(l_info["retry_calls"])
            run_usd = float(l_info["ledger_sum_usd"])

        summary_obj = summarize_independent_banking_experiment(
            serving_rows=serving_rows,
            planned_serving_episodes=54,
            case_rows=case_rows,
            planned_test_tasks=42,
            ledger=_DiskLedgerView(),  # type: ignore[arg-type]
            pinned_model_version=pinned_ver,
            interruption_reason=None,
            interrupted_phase=None,
            test_reward_calls_before_freeze=0,
            phase1_no_scores_sha256=p1_sha,
            frozen_pre_feedback_sha256=frz_sha,
        )
        acc = summary_obj["accounting"]
        comp_sum = round(
            float(acc["phase0_serving_usd"])
            + float(acc["phase1_test_drafts_usd"])
            + float(acc["phase3_exploratory_h_usd"]),
            6,
        )
        reconciliation = reconcile_selective_review_ledger(
            results_root=results_root,
            run_id=args.run_id,
            accounting={"this_run_component_sum_usd": comp_sum},
        )
        atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
        atomic_write_json(
            run_dir / "report.json",
            {
                "run_id": args.run_id,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "gate0_checks": gate0_checks,
                "ledger_reconciliation": reconciliation,
                "summary": summary_obj,
            },
        )
        summary_md = render_independent_banking_summary_md(
            run_id=args.run_id,
            summary=summary_obj,
            gate0_checks=gate0_checks,
            reconciliation=reconciliation,
        )
        (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")
        print(summary_md)
        return

    if not args.gate0_only:
        assert_fresh_single_shot_run(results_root, args.run_id)

    bundle, serve_tasks, serve_entries, test_tasks, test_entries, manifest_doc = (
        select_independent_banking_study_manifest(
            ignore_run_id=args.run_id if args.gate0_only else None,
        )
    )

    with tempfile.TemporaryDirectory(prefix="gate0_indep_bank_") as tmp_dir:
        gate0_checks = run_gate0_independent_banking_checks(
            bundle=bundle,
            serving_entries=serve_entries,
            test_entries=test_entries,
            manifest_doc=manifest_doc,
            scratch_root=Path(tmp_dir),
        )

    if args.gate0_only:
        print(json.dumps(gate0_checks, indent=2, sort_keys=True))
        return

    run_dir, _raw_dir = assert_fresh_single_shot_run(results_root, args.run_id)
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
        temperature=0.0,
        thinking_budget=0,
        max_output_tokens=2048,
    )
    reviewer_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        temperature=0.0,
        thinking_budget=1024,
        max_output_tokens=2048,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "manifest.json", manifest_doc)
    atomic_write_json(run_dir / "checks.json", gate0_checks)

    exp_out = run_independent_banking_lagged_control_experiment(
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

    acc = exp_out["summary"]["accounting"]
    comp_sum = round(
        float(acc["phase0_serving_usd"])
        + float(acc["phase1_test_drafts_usd"])
        + float(acc["phase3_exploratory_h_usd"]),
        6,
    )
    reconciliation = reconcile_selective_review_ledger(
        results_root=results_root,
        run_id=args.run_id,
        accounting={"this_run_component_sum_usd": comp_sum},
    )
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
    atomic_write_json(
        run_dir / "report.json",
        {
            "run_id": args.run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "gate0_checks": gate0_checks,
            "ledger_reconciliation": reconciliation,
            "summary": exp_out["summary"],
        },
    )
    summary_md = render_independent_banking_summary_md(
        run_id=args.run_id,
        summary=exp_out["summary"],
        gate0_checks=gate0_checks,
        reconciliation=reconciliation,
    )
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)


if __name__ == "__main__":
    main()
