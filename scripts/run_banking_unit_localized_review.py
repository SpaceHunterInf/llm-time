#!/usr/bin/env python3
"""Single-Process Runner for `setup-debates/2026-12-16-unit-localized-counterfactual-review.md`
(`slb_bank_unit_localized_review_20261216`).

Strict dispatch boundary:
  - One process, one run ID (`slb_bank_unit_localized_review_20261216`), one shared `CostLedger` (`--max-usd 1.95`).
  - Refuses to relaunch if `run_dir`, `raw_dir`, or any `api_ledger.jsonl` row already exists for `run_id`.
  - Executes complete Gate 0 ($0.00) verification in an isolated temp workspace before creating `run_dir` or
    making any paid API calls.
  - Emits `manifest.json`, `checks.json`, `phase1_drafts.jsonl`, `frozen_decisions_pre_feedback.jsonl`,
    `cases.jsonl`, `ledger_reconciliation.json`, `report.json`, and `summary.md`.
"""

from __future__ import annotations

import argparse
import copy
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
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.run_banking_selective_review import (  # noqa: E402
    make_selective_review_oracle_reviewer,
    make_selective_review_stale_drafter_factory,
    reconcile_selective_review_ledger,
)
from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.banking_clause_control import (  # noqa: E402
    assert_fresh_single_shot_run,
    reconstruct_frozen_window_harnesses,
)
from src.harnesses.ecsl_harness import MDFRHarness  # noqa: E402
from src.harnesses.selective_distinct_review import (  # noqa: E402
    SelectiveReviewTaskEntry,
    build_causal_precedent_history,
    load_frozen_serving_rows,
)
from src.harnesses.unit_localized_review import (  # noqa: E402
    DEFAULT_UNIT_LOCALIZED_RUN_ID,
    _disp_tuple_to_dict,
    run_banking_unit_localized_review_experiment,
    select_42_fresh_unit_localized_tasks,
)

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes pilot runners.

ALLOWED_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})


def make_unit_localized_first_surviving_accept_responder() -> Callable[
    [str, str, SelectiveReviewTaskEntry, dict[str, Any], dict[str, Any]],
    dict[str, Any],
]:
    """Deterministic Gate-0 unit responder selecting the first surviving distinct disposition on each flagged unit."""

    def _resp(
        _sp: str,
        _up: str,
        _entry: SelectiveReviewTaskEntry,
        _draft_res: dict[str, Any],
        unit_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        reviews = []
        for u in unit_analysis["units"]:
            if u["status"] != "CONFLICT_FLAGGED":
                continue
            allowed = u["allowed_distinct_alt_dispositions"]
            if not allowed:
                continue
            reviews.append(
                {
                    "unit_id": u["unit_id"],
                    "alt_disposition": _disp_tuple_to_dict(allowed[0]),
                    "supporting_precedent_episodes": u["supporting_episodes"],
                    "distinguishing_evidence": "Gate 0 unit-localized surviving disposition.",
                    "unit_decision": "accept" if u["boundary_regime"] == "WITHIN_FALSIFIED_INTERVAL" else "abstain",
                }
            )
        return {
            "flagged_unit_reviews": reviews,
            "rationale": "Gate 0 unit-localized responder.",
        }

    return _resp


def run_gate0_unit_localized_checks(
    *,
    bundle: dict[str, Any],
    harnesses_by_window: dict[int, dict[str, MDFRHarness]],
    serve_rows: list[dict[str, Any]],
    tasks: list[Any],
    entries: list[SelectiveReviewTaskEntry],
    manifest_doc: dict[str, Any],
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute complete offline ($0.00) Gate 0 checks before creating `run_dir` or making paid calls."""
    excl_set = set(manifest_doc["excluded_task_ids"])
    if len(excl_set) < 452:
        raise RuntimeError(
            f"Gate 0 failed: expected >= 452 excluded banking_l3 IDs (incl. DEV1 & DEV2), got {len(excl_set)}"
        )
    selected_ids = {e.task_id for e in entries}
    if selected_ids & excl_set:
        raise RuntimeError("Gate 0 failed: selected tasks overlapped excluded prior IDs!")

    for dev_rel in (
        "results/runs/cl_bank_clause_control_20261214/cases.jsonl",
        "results/runs/slb_bank_selective_distinct_review_20261215/cases.jsonl",
    ):
        dev_ids = {
            json.loads(ln)["task_id"]
            for ln in (ROOT / dev_rel).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        if len(dev_ids) != 42 or (selected_ids & dev_ids):
            raise RuntimeError(f"Gate 0 failed: overlap detected with development set {dev_rel}!")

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

    # 2. Causal `<= cutoff` invariance
    corrupted = copy.deepcopy(serve_rows)
    for r_fut in corrupted[18:]:
        r_fut["public_score"] = 0.0
        for st in r_fut.get("steps", []):
            if st.get("tool") == "read_docs":
                st["obs"] = "Card transactions electronics $9999.00, travel $9999.00."
    if build_causal_precedent_history(serve_rows, max_episode=18) != build_causal_precedent_history(
        corrupted, max_episode=18
    ):
        raise RuntimeError("Gate 0 failed: future episodes leaked into W2 causal history!")

    # 3. Full 42-task offline run on SEPARATE development fixtures (`DEV2`) so selected holdout tasks are never touched!
    dev2_manifest_path = (ROOT / "results/runs/slb_bank_selective_distinct_review_20261215/manifest.json").resolve()
    if not dev2_manifest_path.is_file() or not dev2_manifest_path.is_relative_to(ROOT.resolve()):
        raise RuntimeError("Gate 0 failed: separate DEV2 manifest fixture missing!")
    dev2_manifest = json.loads(dev2_manifest_path.read_text(encoding="utf-8"))
    g0_dev_entries = [SelectiveReviewTaskEntry(**item) for item in dev2_manifest["selected_tasks"]]
    g0_dev_id_set = {e.task_id for e in g0_dev_entries}
    if len(g0_dev_entries) != 42 or not g0_dev_id_set.isdisjoint(selected_ids):
        raise RuntimeError("Gate 0 failed: DEV2 fixture must be 42 tasks strictly disjoint from selected holdout tasks!")
    g0_dev_task_map: dict[str, Any] = {}
    for w_dev in (2, 3, 4):
        for t_cand in bundle["test_set"](w_dev):
            if str(t_cand.task_id) in g0_dev_id_set:
                g0_dev_task_map[str(t_cand.task_id)] = t_cand
    g0_dev_tasks = [g0_dev_task_map[e.task_id] for e in g0_dev_entries]
    g0_excl_without_dev2 = excl_set - g0_dev_id_set

    # Runtime guard proving zero selected holdout tasks are ever reset or scored during Gate 0!
    orig_env_reset = Env.reset

    def _guarded_gate0_reset(self_env: Env, task: Any = None) -> Any:
        tid_chk = getattr(task, "task_id", None)
        if tid_chk is not None and str(tid_chk) in selected_ids:
            raise AssertionError(f"Gate 0 fixture isolation violated: holdout task {tid_chk} touched during Gate 0!")
        return orig_env_reset(self_env, task)

    freeze_ok = {"checked": False}

    def _check_freeze(frozen_path: Path | None, reward_calls_so_far: int) -> None:
        if reward_calls_so_far != 0:
            raise RuntimeError(f"Gate 0 failed: reward_calls_so_far={reward_calls_so_far} before Phase 4!")
        if frozen_path is None or not frozen_path.is_file():
            raise RuntimeError("Gate 0 failed: frozen_decisions_pre_feedback.jsonl missing before Phase 4!")
        rows_f = [ln for ln in frozen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows_f) != len(g0_dev_entries):
            raise RuntimeError(f"Gate 0 failed: expected {len(g0_dev_entries)} frozen rows, got {len(rows_f)}")
        freeze_ok["checked"] = True

    Env.reset = _guarded_gate0_reset  # type: ignore[method-assign]
    try:
        dev_tasks_by_idx = {e.task_index: t for t, e in zip(g0_dev_tasks, g0_dev_entries)}
        g0_ckpt = scratch_root / "g0_full" / "runs" / "g0_unit_check"
        g0_ledger = CostLedger(results_root=scratch_root / "g0_full", run_id="g0_unit_check", phase="test", max_usd=1.0)
        g0_drafter = MeteredLLMClient(model="mock", ledger=g0_ledger)
        g0_reviewer = MeteredLLMClient(model="mock", ledger=g0_ledger)

        g0_res = run_banking_unit_localized_review_experiment(
            bundle=bundle,
            harnesses_by_window=copy.deepcopy(harnesses_by_window),
            serve_rows=serve_rows,
            tasks=g0_dev_tasks,
            entries=g0_dev_entries,
            excluded_task_ids=g0_excl_without_dev2,
            drafter_client=g0_drafter,
            reviewer_client=g0_reviewer,
            ledger=g0_ledger,
            checkpoint_dir=g0_ckpt,
            custom_drafter_factory=make_selective_review_stale_drafter_factory(),
            custom_arm_w_responder=make_selective_review_oracle_reviewer(dev_tasks_by_idx),
            custom_arm_u_responder=make_unit_localized_first_surviving_accept_responder(),
            on_before_phase4_scoring=_check_freeze,
        )
        if not freeze_ok["checked"]:
            raise RuntimeError("Gate 0 pre-feedback freeze callback did not run!")

        trig_orders = [r["call_order"] for r in g0_res["cases"] if r["shared_trigger"]["triggered"]]
        if len(trig_orders) >= 2 and (trig_orders[0] != ["arm_w", "arm_u"] or trig_orders[1] != ["arm_u", "arm_w"]):
            raise RuntimeError(f"Gate 0 failed: expected alternating [arm_w, arm_u] / [arm_u, arm_w], got {trig_orders[:2]}")

        p42 = g0_res["summary"]["primary_all_42"]
        if not (0 < p42["arm_0_draft_correct"] < 42):
            raise RuntimeError(f"Gate 0 stale manual drafter degenerate: {p42['arm_0_draft_correct']}/42")

        # 4. Out-of-surviving-set unit proposal forced-abstention test (on separate DEV2 slice)
        inv_ledger = CostLedger(results_root=scratch_root / "g0_inv", run_id="g0_inv_unit", phase="test", max_usd=1.0)
        inv_client = MeteredLLMClient(model="mock", ledger=inv_ledger)
        inv_res = run_banking_unit_localized_review_experiment(
            bundle=bundle,
            harnesses_by_window=copy.deepcopy(harnesses_by_window),
            serve_rows=serve_rows,
            tasks=g0_dev_tasks[:4],
            entries=g0_dev_entries[:4],
            excluded_task_ids=g0_excl_without_dev2,
            drafter_client=inv_client,
            reviewer_client=inv_client,
            ledger=inv_ledger,
            custom_drafter_factory=make_selective_review_stale_drafter_factory(),
            custom_arm_u_responder=lambda _sp, _up, _e, _d, ua: {
                "flagged_unit_reviews": [
                    {
                        "unit_id": u["unit_id"],
                        "alt_disposition": {"action": "deny", "reason": "nonexistent_reason_code"},
                        "supporting_precedent_episodes": [],
                        "distinguishing_evidence": "Invalid disposition test.",
                        "unit_decision": "accept",
                    }
                    for u in ua["units"]
                    if u["status"] == "CONFLICT_FLAGGED"
                ],
                "rationale": "Should force abstain.",
            },
        )
        for r in inv_res["cases"]:
            ru = r["arm_u_unit_localized_review"]
            if ru is not None and ru["effective_decision"] != "abstain_keep_draft":
                raise RuntimeError("Gate 0 failed: invalid unit disposition outside surviving set was not forced to abstain!")

        # 5. Mid-run BudgetExceededError partial preservation test (on separate DEV2 slice)
        mid_ledger = CostLedger(results_root=scratch_root / "g0_mid", run_id="g0_mid_u", phase="test", max_usd=0.020)
        mid_client = MeteredLLMClient(model="mock", ledger=mid_ledger)
        cnt = {"n": 0}

        def _exhaust_drafter(_t: Any, entry: SelectiveReviewTaskEntry) -> Callable[[str, str, int, Env], dict[str, Any]]:
            def _resp(_sp: str, _up: str, turn: int, _env: Env) -> dict[str, Any]:
                cnt["n"] += 1
                if cnt["n"] == 5:
                    mid_ledger.run_usd = 0.019
                    mid_ledger.check_budget(reserve_usd=0.005)
                if turn == 0:
                    return {"tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "rationale": "L."}
                if turn == 1:
                    return {"tool": "approve_case", "args": {"case_id": entry.public_case_id}, "rationale": "A."}
                return {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "F."}

            return _resp

        mid_res = run_banking_unit_localized_review_experiment(
            bundle=bundle,
            harnesses_by_window=copy.deepcopy(harnesses_by_window),
            serve_rows=serve_rows,
            tasks=g0_dev_tasks[:2],
            entries=g0_dev_entries[:2],
            excluded_task_ids=g0_excl_without_dev2,
            drafter_client=mid_client,
            reviewer_client=mid_client,
            ledger=mid_ledger,
            checkpoint_dir=scratch_root / "g0_mid" / "runs" / "g0_mid_u",
            custom_drafter_factory=_exhaust_drafter,
        )
        if mid_res["summary"]["verdict"] != "incomplete" or mid_res["summary"]["decision_action"] != "inconclusive":
            raise RuntimeError(f"Gate 0 mid-run budget check failed: {mid_res['summary']}")
    finally:
        Env.reset = orig_env_reset  # type: ignore[method-assign]

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "anti_relaunch_run_dir_blocked": blocked_dir,
        "anti_relaunch_ledger_blocked": blocked_ledger,
        "excluded_prior_banking_ids_count": len(excl_set),
        "zero_overlap_with_dev1_and_dev2_84_cases": True,
        "gate0_isolated_dev_fixture_disjoint_from_selected_holdout": True,
        "selected_fresh_tasks_count": len(entries),
        "causal_cutoff_invariance_verified": True,
        "pre_feedback_freeze_before_reward_verified": True,
        "alternating_arm_w_arm_u_order_verified": True,
        "out_of_surviving_set_forced_abstention_verified": True,
        "mid_run_budget_exhaustion_partial_preserved": True,
        "gate0_stale_manual_draft_correct_of_42": p42["arm_0_draft_correct"],
        "gate0_shared_review_budget_k_on_stale_manual": p42["triggered_count"],
        "gate0_scripted_unit_ceiling_of_42": p42["oracle_pair_ceiling_u"],
        "offline_spend_usd": 0.0,
    }


def render_unit_localized_summary_md(
    *,
    run_id: str,
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    gate0_checks: dict[str, Any],
    reconciliation: dict[str, Any],
) -> str:
    verdict = str(summary["verdict"]).lower()
    action = str(summary["decision_action"])
    cc = summary["completion_counts"]
    hc = summary["hypothesis_checks"]
    p = summary["primary_all_42"]
    dw = summary["arm_w_review_decomposition"]
    du = summary["arm_u_review_decomposition"]
    acc = summary["accounting"]
    zf = summary["zero_feedback_leakage_proof"]

    lines = [
        f"# Banking L3 Unit-Localized Counterfactual Review vs. Whole-Case Review Report (`{run_id}`)",
        "",
        f"**Decision: `{verdict}` (`{action}`)**",
        "",
        "- **Protocol:** Pre-registered matched single-variable fresh-holdout evaluation "
        "(`setup-debates/2026-12-16-unit-localized-counterfactual-review.md`), excluding all "
        f"`{gate0_checks['excluded_prior_banking_ids_count']}` prior `banking_l3` IDs (including all `42` `DEV1` and all `42` `DEV2` tasks).",
        f"- **Zero-feedback-leakage proof:** `reward_calls_before_freeze = {zf['reward_calls_before_freeze']}` · "
        f"`frozen_decisions_pre_feedback_sha256 = {zf['frozen_decisions_pre_feedback_sha256']}`.",
        f"- **Shared trigger & budget:** `K = {cc['shared_reviewed_budget_k']}/{cc['completed_tasks']}` tasks reviewed identically by "
        f"both `Arm W` and `Arm U` (`{cc['pre_commit_conflicts_count']}` pre-commit conflicts, "
        f"`{cc['filtered_non_helpful_conflicts_count']}` filtered by `$0.00` helpfulness check; alternating `[W, U]` / `[U, W]` order).",
        f"- **Primary all-42 outcome:** "
        f"**Arm 0 (`Draft Only`) = `{p['arm_0_draft_correct']}/{p['n']}` (`{p['arm_0_draft_pct']:.2f}%`)** · "
        f"**Arm W (`Whole-Case Review`, Study-2 Control) = `{p['arm_w_whole_case_correct']}/{p['n']}` (`{p['arm_w_whole_case_pct']:.2f}%`, `W − 0 = {p['w_minus_0']:+d}`)** · "
        f"**Arm U (`Unit-Localized Counterfactual Review`) = `{p['arm_u_unit_localized_correct']}/{p['n']}` (`{p['arm_u_unit_localized_pct']:.2f}%`, `U − 0 = {p['u_minus_0']:+d}`, `U − W = {p['u_minus_w']:+d}`)** · "
        f"**2-Candidate Pair Ceiling (`either_correct` on `S` + draft elsewhere): `W = {p['oracle_pair_ceiling_w']}/42`, `U = {p['oracle_pair_ceiling_u']}/42` (`U − W = {p['ceiling_u_minus_w']:+d}`)**.",
        f"- **Hypothesis checks:** "
        f"**H1 (`either_correct_U − either_correct_W >= +3`):** `{hc['h1_candidate_generation_passed']}` (`{hc['h1_either_correct_u_minus_w']:+d}`; shared failures `W={hc['h1_shared_failures_w']} -> U={hc['h1_shared_failures_u']}`) · "
        f"**H2 (`U − 0 >= +3`):** `{hc['h2_meets_min_3_net_gain']}` (`{hc['h2_arm_u_minus_arm_0']:+d}`) · "
        f"**`Arm U > Arm W`:** `{hc['h2_beats_whole_case_control']}` (`U − W = {hc['h2_arm_u_minus_arm_w']:+d}`) · "
        f"**`>= 2` windows positive:** `{hc['h2_meets_min_2_windows']}` (`{hc['h2_windows_with_positive_gain_u']}/3`) · "
        f"**`<= 1` `General` mistake:** `{hc['h2_meets_max_1_general_mistake']}` (`{hc['h2_general_mistakes_u_count']}` `{hc['h2_general_mistakes_u_tasks']}`).",
        f"- **Ledger spend:** **`${reconciliation['ledger_sum_usd']:.6f}`** across `{reconciliation['ledger_row_count']}` calls "
        f"(rows `{reconciliation['first_ledger_row']}–{reconciliation['last_ledger_row']}`, hard cap `$1.95`, model `{summary['pinned_model_version']}`, "
        f"`reconciled_within_0_0005 = {reconciliation['reconciled_within_0_0005']}`).",
        "",
        "## 1. Candidate Generation (`either_correct`) vs. Selector (`selected_correct`) on Shared Triggered Set `S`",
        "",
        "| Metric on Shared Reviewed Subset (`K` tasks) | Arm W (`Whole-Case` Control) | Arm U (`Unit-Localized` Elimination) |",
        "| --- | ---: | ---: |",
        f"| Reviewed Tasks (`K`) | `{dw['reviewed_k']}` | `{du['reviewed_k']}` |",
        f"| Shared Draft Correct (`score(a_draft) == 100`) | `{dw['draft_correct_on_reviewed']}/{dw['reviewed_k']}` | `{du['draft_correct_on_reviewed']}/{du['reviewed_k']}` |",
        f"| Distinct Alternative Correct (`score(a_alt) == 100`) | `{dw['alt_correct_on_reviewed']}/{dw['reviewed_k']}` | `{du['alt_correct_on_reviewed']}/{du['reviewed_k']}` |",
        f"| **Either Candidate Correct (`max(draft, alt) == 100`)** | **`{dw['either_correct_on_reviewed']}/{dw['reviewed_k']}` (`+{dw['oracle_ceiling_gain_on_reviewed']}`)** | **`{du['either_correct_on_reviewed']}/{du['reviewed_k']}` (`+{du['oracle_ceiling_gain_on_reviewed']}`)** |",
        f"| **Selector Final Correct (`selected_correct`)** | **`{dw['selected_correct_on_reviewed']}/{dw['reviewed_k']}` (`{dw['net_gain_on_reviewed']:+d}` net)** | **`{du['selected_correct_on_reviewed']}/{du['reviewed_k']}` (`{du['net_gain_on_reviewed']:+d}` net)** |",
        f"| Rescues Available (`draft=0, alt=100`) | `{dw['rescue_available_count']}` | `{du['rescue_available_count']}` |",
        f"| — Rescues Accepted (`+1` wins) | `{dw['rescues_accepted_count']}` `{dw['rescues_accepted_tasks']}` | `{du['rescues_accepted_count']}` `{du['rescues_accepted_tasks']}` |",
        f"| — Missed Rescues (Abstained) | `{dw['missed_rescues_abstained_count']}` `{dw['missed_rescues_abstained_tasks']}` | `{du['missed_rescues_abstained_count']}` `{du['missed_rescues_abstained_tasks']}` |",
        f"| Hazards (`draft=100, alt=0`) | `{dw['hazard_draft100_alt0_count']}` | `{du['hazard_draft100_alt0_count']}` |",
        f"| — Mistakes Accepted (`-1` regressions) | `{dw['mistakes_accepted_count']}` `{dw['mistakes_accepted_tasks']}` | `{du['mistakes_accepted_count']}` `{du['mistakes_accepted_tasks']}` |",
        f"| — Saved by Abstention (`0` harm) | `{dw['saved_by_abstention_count']}` `{dw['saved_by_abstention_tasks']}` | `{du['saved_by_abstention_count']}` `{du['saved_by_abstention_tasks']}` |",
        f"| **Shared Failures (`draft=0, alt=0` — fail together)** | **`{dw['shared_failure_draft0_alt0_count']}` (`{100.0 * dw['shared_failure_share_of_draft_failures']:.1f}%` of draft fails)** | **`{du['shared_failure_draft0_alt0_count']}` (`{100.0 * du['shared_failure_share_of_draft_failures']:.1f}%` of draft fails)** |",
        f"| Both Candidates Correct (`draft=100, alt=100`) | `{dw['both_correct_draft100_alt100_count']}` `{dw['both_correct_tasks']}` | `{du['both_correct_draft100_alt100_count']}` `{du['both_correct_tasks']}` |",
        f"| Invalid / Non-Distinct Alt (Forced Abstain) | `{dw['invalid_or_non_distinct_alt_count']}` `{dw['invalid_or_non_distinct_alt_tasks']}` | `{du['invalid_or_non_distinct_alt_count']}` `{du['invalid_or_non_distinct_alt_tasks']}` |",
        f"| Total Accepted / Abstained | `{dw['accepted_total_count']} / {dw['abstained_total_count']}` | `{du['accepted_total_count']} / {du['abstained_total_count']}` |",
        "",
        "## 2. Subgroup Results by Case Form, Workflow, Window, and Policy Slice",
        "",
        "| Slice | `n` | Arm 0 (`Draft`) | Arm W (`Whole-Case`) | Arm U (`Unit-Localized`) | `U − 0` | `U − W` | Pair Ceiling (`W / U`) | Trig `K` | Rescues (`W / U`) | Mistakes (`W / U`) | Extra Lookups |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _row(lbl: str, st: dict[str, Any]) -> None:
        lines.append(
            f"| {lbl} | `{st['n']}` | `{st['arm_0_draft_correct']}/{st['n']}` (`{st['arm_0_draft_pct']:.1f}%`) | "
            f"`{st['arm_w_whole_case_correct']}/{st['n']}` (`{st['arm_w_whole_case_pct']:.1f}%`) | "
            f"`{st['arm_u_unit_localized_correct']}/{st['n']}` (`{st['arm_u_unit_localized_pct']:.1f}%`) | "
            f"**`{st['u_minus_0']:+d}`** | **`{st['u_minus_w']:+d}`** | "
            f"`{st['oracle_pair_ceiling_w']} / {st['oracle_pair_ceiling_u']}` | `{st['triggered_count']}` | "
            f"`{st['w_rescues_count']} / {st['u_rescues_count']}` | "
            f"`{st['w_mistakes_count']} / {st['u_mistakes_count']}` | `{st['shared_extra_lookups']}` |"
        )

    _row("**All 42 Fresh Test Tasks**", p)
    _row("Single-Unit Cases", summary["by_case_form"]["single_unit_cases"])
    _row("**Multi-Part (`legs` + `batch`) Cases**", summary["by_case_form"]["multi_part_legs_and_batch_cases"])
    _row("Card Transactions (`banking_card_txn`)", summary["by_card_vs_noncard"]["card_transactions"])
    _row("Non-Card Workflows (`transfer + limit + batch`)", summary["by_card_vs_noncard"]["non_card_workflows"])
    for wf_k, wf_st in summary["by_workflow"].items():
        _row(f"Workflow `{wf_k}`", wf_st)
    for w_k, w_st in summary["by_window"].items():
        _row(f"Window `{w_k}`", w_st)
    for sl_k, sl_st in summary["by_policy_slice"].items():
        _row(f"Policy Slice `{sl_k}`", sl_st)

    lines.extend(
        [
            "",
            "## 3. Results Grouped by Merchant (`banking_card_txn` Merchants + Non-Card Workflows)",
            "",
            "| Merchant ID | `n` | Arm 0 (`Draft`) | Arm W (`Whole-Case`) | Arm U (`Unit-Localized`) | `U − 0` | `U − W` | Pair Ceiling (`W / U`) | Rescues `U` | Mistakes `U` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for m_id, mst in summary["by_merchant"].items():
        lines.append(
            f"| `{m_id}` | `{mst['n']}` | `{mst['arm_0_draft_correct']}/{mst['n']}` | "
            f"`{mst['arm_w_whole_case_correct']}/{mst['n']}` | `{mst['arm_u_unit_localized_correct']}/{mst['n']}` | "
            f"**`{mst['u_minus_0']:+d}`** | **`{mst['u_minus_w']:+d}`** | "
            f"`{mst['oracle_pair_ceiling_w']} / {mst['oracle_pair_ceiling_u']}` | "
            f"`{mst['u_rescues_count']}` `{mst['u_rescues_tasks']}` | `{mst['u_mistakes_count']}` `{mst['u_mistakes_tasks']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Extra Lookups, Calls, Mistakes, and Cost Accounting",
            "",
            "| Arm / Scope | Acting Drafter Calls | Extra Reviewer LLM Calls | Extra Public Entity Lookups | Mistakes (`draft=100 -> final=0`) | Deployed / Physical USD |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| **Arm 0 (`Draft Only`)** | `{acc['arm_0_draft_acting_calls']}` | `0` | `0` | `0` | `${acc['arm_0_draft_usd']:.6f}` |",
            f"| **Arm W (`Whole-Case` Deployed)** | `{acc['arm_0_draft_acting_calls']}` | `{acc['arm_w_reviewer_calls']}` | `{acc['arm_w_extra_lookups']}` | `{acc['arm_w_mistakes']}` | `${acc['arm_w_deployed_total_usd']:.6f}` (`+${acc['arm_w_incremental_usd']:.6f}`) |",
            f"| **Arm U (`Unit-Localized` Deployed)** | `{acc['arm_0_draft_acting_calls']}` | `{acc['arm_u_reviewer_calls']}` | `{acc['arm_u_extra_lookups']}` | `{acc['arm_u_mistakes']}` | `${acc['arm_u_deployed_total_usd']:.6f}` (`+${acc['arm_u_incremental_usd']:.6f}`) |",
            f"| **Physical Study Total (`Draft + W + U`)** | `{acc['arm_0_draft_acting_calls']}` | `{acc['arm_w_reviewer_calls'] + acc['arm_u_reviewer_calls']}` | `{acc['arm_u_extra_lookups']}` | — | **`${reconciliation['ledger_sum_usd']:.6f}`** |",
            "",
            "## 5. Task-Level Audit of All Shared Triggered Reviews (`S`)",
            "",
        ]
    )

    for r in [x for x in cases if x["shared_trigger"]["triggered"]]:
        d = r["arm_0_draft"]
        rw = r["arm_w_whole_case_review"]
        ru = r["arm_u_unit_localized_review"]
        lines.extend(
            [
                f"### Task `{r['task_index']}` (`{r['task_id']}`, `{r['public_case_id']}`, `W{r['window']}`, `{r['public_workflow']}`, merchant=`{r['merchant_id']}`, slice=`{r['audit_slice']}`, family=`{r['audit_family']}`)",
                f"- **Flagged units (`order={r['call_order']}`):** `{r['shared_trigger']['flagged_unit_ids']}` · precedents `{r['shared_trigger']['supporting_episodes']}` · `extra_lookups = {r['shared_trigger']['extra_lookups_count']}`",
                f"- **Shared Draft (`Arm 0`, Score `{d['public_score']:.0f}`):** `{json.dumps(d['draft_action'], sort_keys=True)}`",
                f"- **Arm W (`Whole-Case` Alt Score `{rw['alt_public_score']:.0f}`, decision=`{rw['effective_decision']}` -> Final `{r['arm_w_public_score']:.0f}`):** `{json.dumps(rw['distinct_alternative'], sort_keys=True)}`",
                f"- **Arm U (`Unit-Localized` Alt Score `{ru['alt_public_score']:.0f}`, decision=`{ru['effective_decision']}` -> Final `{r['arm_u_public_score']:.0f}`):** `{json.dumps(ru['distinct_alternative'], sort_keys=True)}` · unit_reviews=`{json.dumps(ru['unit_reviews'], sort_keys=True)}`",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_UNIT_LOCALIZED_RUN_ID)
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--gate0-only", action="store_true")
    args = parser.parse_args()

    if args.model not in ALLOWED_MODELS:
        raise ValueError(f"Model '{args.model}' not in {sorted(ALLOWED_MODELS)}")
    if args.max_usd <= 0.0 or args.max_usd > 1.95:
        raise ValueError(f"--max-usd must be in (0, 1.95], got {args.max_usd}")

    results_root = (ROOT / "results").resolve()
    if not args.gate0_only:
        assert_fresh_single_shot_run(results_root, args.run_id)

    bundle = get_bundle("banking_l3", fresh=True)
    harnesses_by_window, _history_meta = reconstruct_frozen_window_harnesses(bundle=bundle, root=ROOT)
    serve_rows = load_frozen_serving_rows(root=ROOT)
    bundle, tasks, entries, manifest_doc = select_42_fresh_unit_localized_tasks(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        root=ROOT,
        ignore_run_id=args.run_id if args.gate0_only else None,
    )

    with tempfile.TemporaryDirectory(prefix="gate0_unit_rev_") as tmp_dir:
        gate0_checks = run_gate0_unit_localized_checks(
            bundle=bundle,
            harnesses_by_window=harnesses_by_window,
            serve_rows=serve_rows,
            tasks=tasks,
            entries=entries,
            manifest_doc=manifest_doc,
            scratch_root=Path(tmp_dir),
        )

    if args.gate0_only:
        print(
            json.dumps(
                {"gate0": gate0_checks, "pool_counts": manifest_doc["pool_counts_by_window"]},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    run_dir, _ = assert_fresh_single_shot_run(results_root, args.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    atomic_write_json(run_dir / "manifest.json", manifest_doc)
    atomic_write_json(run_dir / "checks.json", gate0_checks)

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

    exp_out = run_banking_unit_localized_review_experiment(
        bundle=bundle,
        harnesses_by_window=harnesses_by_window,
        serve_rows=serve_rows,
        tasks=tasks,
        entries=entries,
        excluded_task_ids=set(manifest_doc["excluded_task_ids"]),
        drafter_client=drafter_client,
        reviewer_client=reviewer_client,
        ledger=ledger,
        checkpoint_dir=run_dir,
    )
    summary = exp_out["summary"]
    reconciliation = reconcile_selective_review_ledger(results_root, ledger.run_id, summary["accounting"])
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)
    atomic_write_json(
        run_dir / "report.json",
        {"gate0": gate0_checks, "summary": summary, "reconciliation": reconciliation},
    )

    summary_md = render_unit_localized_summary_md(
        run_id=ledger.run_id,
        summary=summary,
        cases=exp_out["cases"],
        gate0_checks=gate0_checks,
        reconciliation=reconciliation,
    )
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)
    return 0 if summary["verdict"] != "incomplete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
