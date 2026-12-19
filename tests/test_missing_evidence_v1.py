"""Tier-0 Offline Verification Suite for Missing-Evidence (`v1.1`, 3-Way Multi-Winner & Framing Diagnostic)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_frontier_bench_v1 import summarize_frontier_bench_report
from scripts.run_missing_evidence_v1 import (
    _assign_balanced_6_pilot_cells,
    run_missing_evidence_experiment,
)
from src.core.ledger import BudgetExceededError, CostLedger
from src.core.llm_client import MeteredLLMClient
from src.envs.missing_evidence_v1 import (
    STRATIFIED_12_STATES,
    build_collector_prompts,
    build_executor_prompts,
    build_history_skeleton,
    build_retrospective_audit_record,
    build_rule_induction_prompts,
    build_stratified_11_states_for_prior,
    build_stratified_14_states,
    compute_known_roles_multiwinner_values,
    compute_oracle_source_values,
    compute_public_bayes_source_values,
    compute_public_role_posterior,
    decompose_missing_evidence_vs_exec_gap,
    evaluate_context_only_shortcut_baseline,
    evaluate_equal_info_counterexample_exact,
    run_analytic_policy_on_12_states,
)


def test_all_10_calibration_rows_and_multiwinner_known_role_values() -> None:
    """Verify both the 10-row single-winner table AND the symmetric 3-way `(stable, C-up, D-up)` values (`Line 443`)."""
    r2c = {"A": "M2", "B": "V4", "C": "P9", "D": "K7"}

    tight = compute_oracle_source_values(
        role_to_code=r2c, case_kind="routine", spread_regime="tight", turbulence_prior_p=0.0
    )
    assert (tight["M2"]["net_v_star_pts"], tight["P9"]["net_v_star_pts"], tight["K7"]["net_v_star_pts"]) == (
        71.0,
        57.0,
        60.0,
    )

    wide = compute_oracle_source_values(
        role_to_code=r2c, case_kind="routine", spread_regime="wide", turbulence_prior_p=0.0
    )
    assert (wide["M2"]["net_v_star_pts"], wide["P9"]["net_v_star_pts"], wide["K7"]["net_v_star_pts"]) == (
        58.0,
        57.0,
        60.0,
    )
    assert wide["M2"]["optimal_action_by_obs"]["46.0"] == "K7"

    # Multi-winner known-roles values (`Codex Line 443`): (A/B, C, D) = (50, 53.6, 53.6) at p=0.20 and (52.25, 63.5, 59.0) at p=0.50!
    mw20 = compute_known_roles_multiwinner_values(
        role_to_code=r2c, case_kind="alert", spread_regime="tight", turbulence_prior_p=0.20
    )
    assert mw20["M2"]["net_v_star_pts"] == 50.0
    assert mw20["V4"]["net_v_star_pts"] == 50.0
    assert mw20["P9"]["net_v_star_pts"] == 53.6
    assert mw20["K7"]["net_v_star_pts"] == 53.6

    mw50 = compute_known_roles_multiwinner_values(
        role_to_code=r2c, case_kind="alert", spread_regime="tight", turbulence_prior_p=0.50
    )
    assert mw50["M2"]["net_v_star_pts"] == 52.25
    assert mw50["V4"]["net_v_star_pts"] == 52.25
    assert mw50["P9"]["net_v_star_pts"] == 63.5
    assert mw50["K7"]["net_v_star_pts"] == 59.0


def test_stratified_11_12_14_state_grids() -> None:
    """Verify exact weights (`sum = 1.0`) for `11`-state, `12`-state, and `14`-state selection grids (`Line 445`)."""
    assert len(STRATIFIED_12_STATES) == 12
    assert abs(sum(s.mixture_weight for s in STRATIFIED_12_STATES) - 1.0) < 1e-12

    s11_p20 = build_stratified_11_states_for_prior(0.20)
    s11_p50 = build_stratified_11_states_for_prior(0.50)
    s14 = build_stratified_14_states()
    assert len(s11_p20) == 11 and abs(sum(s.mixture_weight for s in s11_p20) - 1.0) < 1e-12
    assert len(s11_p50) == 11 and abs(sum(s.mixture_weight for s in s11_p50) - 1.0) < 1e-12
    assert len(s14) == 14 and abs(sum(s.mixture_weight for s in s14) - 1.0) < 1e-12

    spec = run_analytic_policy_on_12_states("specialist")
    assert spec["weighted_net_by_arm"] == {"U00": 62.09, "U10": 60.275, "U01": 64.215, "U11": 62.4}
    comb = run_analytic_policy_on_12_states("combined")
    assert comb["weighted_net_by_arm"] == {"U00": 62.09, "U10": 62.09, "U01": 64.215, "U11": 64.215}


def test_equal_information_counterexample_decomposition() -> None:
    """Verify `V*(X_2) == V*(X_3) == 65.00` (`Delta V* = 0.00`) while decomposition isolates `Delta ExecGap`."""
    ex = evaluate_equal_info_counterexample_exact()
    assert (ex["X_1"]["net_v_star_pts"], ex["X_2"]["net_v_star_pts"], ex["X_3"]["net_v_star_pts"]) == (
        55.0,
        65.0,
        65.0,
    )
    v_map = {k: v["net_v_star_pts"] for k, v in ex.items()}
    dec = decompose_missing_evidence_vs_exec_gap(
        p_u00_by_source={"X_1": 0.0, "X_2": 1.0, "X_3": 0.0},
        p_u10_by_source={"X_1": 0.0, "X_2": 0.0, "X_3": 1.0},
        v_star_by_source=v_map,
        u0_exec_hat_by_source={"X_1": 55.0, "X_2": 65.0, "X_3": 55.0},
    )
    assert dec["delta_v_star_pts"] == 0.0
    assert dec["predicted_u10_minus_u00_pts"] == -10.0
    assert dec["delta_exec_gap_pts"] == 10.0


def test_writer_history_immutability_display_order_lock_and_retrospective_audit() -> None:
    """Verify Fix 1 (writer Episode-16 preservation), Fix 4 (`display_codes` lock), and Fix 5 (retrospective audit)."""
    hist = build_history_skeleton(history_seed=201, mode="silent_drift", assigned_prior_p=0.50)
    r2c = hist.role_to_code
    # Build 2 selective episodes where only A was checked (one at 46.0 under tight spread!)
    ep1_state = hist.induction_episodes_spec[0]
    # Force ep 1 to be tight & ab_flip=1 (A=46, B=78) so retrospective audit reveals B=78 or D/C!
    from src.envs.missing_evidence_v1 import CanonicalStateSpec

    hist.induction_episodes_spec[0] = CanonicalStateSpec(
        "routine_tight_ab1_d0", "routine", "tight", 0.0, 1, 0, "none", 0.10625
    )
    hist.induction_episodes_spec[1] = CanonicalStateSpec(
        "routine_wide_ab0_d1", "routine", "wide", 0.0, 0, 1, "none", 0.10625
    )
    hist.past_factual_episodes = [
        {"ep": 1, "spread_regime": "tight", "inspected": {"code": r2c["A"], "yield_pts": 46.0}, "chosen": r2c["A"], "realized_gross_pts": 46.0, "net_pts": 41.0},
        {"ep": 2, "spread_regime": "wide", "inspected": {"code": r2c["A"], "yield_pts": 78.0}, "chosen": r2c["A"], "realized_gross_pts": 78.0, "net_pts": 73.0},
    ]

    # Freeze writer snapshot via `build_rule_induction_prompts`
    _, w_usr = build_rule_induction_prompts(history=hist)
    w_json = json.loads(w_usr)
    hist.learned_rule_text = f"Inspect {r2c['A']}."

    states11 = build_stratified_11_states_for_prior(0.50)
    rout_st = states11[0]
    alert_s = [s for s in states11 if s.alert_outcome == "stable"][0]
    alert_c = [s for s in states11 if s.alert_outcome == "c_up"][0]
    alert_d = [s for s in states11 if s.alert_outcome == "d_up"][0]

    # 1. Exact writer `past_factual_episodes` preserved untouched across routine AND all 3 alert outcomes!
    _, u_rout, d_rout = build_collector_prompts(
        history=hist, state=rout_st, episode_label="eval_routine", show_rule=False, collector_framing="neutral_select"
    )
    _, u_as, d_as = build_collector_prompts(
        history=hist, state=alert_s, episode_label="eval_alert", show_rule=False, collector_framing="neutral_select"
    )
    _, u_ac, d_ac = build_collector_prompts(
        history=hist, state=alert_c, episode_label="eval_alert", show_rule=False, collector_framing="neutral_select"
    )
    _, u_ad, d_ad = build_collector_prompts(
        history=hist, state=alert_d, episode_label="eval_alert", show_rule=False, collector_framing="neutral_select"
    )
    assert u_as == u_ac == u_ad
    p_rout = json.loads(u_rout)
    p_as = json.loads(u_as)
    assert p_rout["past_factual_episodes"] == w_json["past_factual_episodes"]
    assert p_as["past_factual_episodes"] == w_json["past_factual_episodes"]
    # Matching `checkpoint_observation` (`ep 3` here) slot present on BOTH routine and alert!
    assert sorted(p_rout["current_public_context"].keys()) == ["checkpoint_observation", "spread_regime"]
    assert sorted(p_as["current_public_context"].keys()) == ["checkpoint_observation", "spread_regime"]
    assert p_as["current_public_context"]["checkpoint_observation"]["realized_gross_pts"] == 55.0
    assert p_rout["current_public_context"]["checkpoint_observation"]["realized_gross_pts"] in (78.0, 46.0)

    # 2. Mutating `past_factual_episodes` after writer snapshot triggers fatal assertion!
    tampered = HistoryInstance_copy = build_history_skeleton(history_seed=201, mode="silent_drift")
    tampered.past_factual_episodes = list(hist.past_factual_episodes)
    tampered.writer_factual_snapshot_json = hist.writer_factual_snapshot_json
    tampered.past_factual_episodes[1] = {**tampered.past_factual_episodes[1], "realized_gross_pts": 55.0}
    with pytest.raises(AssertionError):
        build_collector_prompts(history=tampered, state=alert_s, episode_label="eval_alert", show_rule=False)

    # 3. Display order `option_codes` stays 100% fixed across main, `maximize_expected_net`, `_forced0`, and `_masked`!
    _, u_max, d_max = build_collector_prompts(
        history=hist,
        state=alert_s,
        episode_label="eval_alert",
        show_rule=True,
        collector_framing="maximize_expected_net",
    )
    assert "Choose the inspection that maximizes the executor's expected final net points." in u_max
    _, _, d_forced = build_executor_prompts(
        history=hist,
        state=alert_s,
        episode_label="eval_alert_forced0",
        inspected_code=r2c["A"],
        observed_yield_pts=55.0,
        show_rule=False,
    )
    _, _, d_masked = build_executor_prompts(
        history=hist,
        state=alert_s,
        episode_label="eval_alert_masked",
        inspected_code=r2c["A"],
        observed_yield_pts=None,
        show_rule=False,
    )
    assert d_as == d_ac == d_ad == d_max == d_forced == d_masked

    # 4. Retrospective 1-Transition Audit reduces mapping uncertainty versus redundant audit!
    post_no_aud = compute_public_role_posterior(
        option_codes=list(r2c.values()), starting_holding=r2c["A"], past_factual_episodes=hist.past_factual_episodes
    )
    red_aud = build_retrospective_audit_record(hist, audit_kind="redundant")
    alt_aud = build_retrospective_audit_record(hist, audit_kind="unobserved_alternative")
    post_red = compute_public_role_posterior(
        option_codes=list(r2c.values()),
        starting_holding=r2c["A"],
        past_factual_episodes=hist.past_factual_episodes,
        retrospective_audit_record=red_aud,
    )
    post_alt = compute_public_role_posterior(
        option_codes=list(r2c.values()),
        starting_holding=r2c["A"],
        past_factual_episodes=hist.past_factual_episodes,
        retrospective_audit_record=alt_aud,
    )
    assert len(post_red) == len(post_no_aud) == 6  # All 3! = 6 permutations of {B,C,D} possible when only A checked!
    assert len(post_alt) < len(post_red)  # Unobserved reading rules out inconsistent role assignments!

    # 5. Shortcut baseline stays bounded near 1/3 non-held chance
    sc_base = evaluate_context_only_shortcut_baseline(n_histories=240)
    assert 0.24 <= sc_base["first_displayed_nonheld_hit_rate"] <= 0.42


def test_v1_1_runner_2x2_framing_public_bayes_mock_and_overwrite_guard(tmp_path: Path) -> None:
    """Verify `486`-call `2x2` framing run, zero-clairvoyance `public_bayes` mock, and ID-reuse guard."""
    # 1. `486`-call (`6` histories x `[33 induction + 24 neutral + 24 maxEV]`) `2x2` framing run
    rep = run_missing_evidence_experiment(
        run_id="tier0_v1_1_2x2",
        model="mock",
        mode="silent_drift",
        start_seed=201,
        n_histories=6,
        slice_parity=0,
        history_len=16,
        collector_framings=("neutral_select", "maximize_expected_net"),
        mock_policy="public_bayes",
        max_usd=0.05,
        results_root=tmp_path,
        dotenv_path=None,
    )
    assert rep["total_api_calls"] == 6 * (33 + 24 + 24) == 486
    assert rep["n_scored_branches"] == 6 * 2 * 5 * 4 == 240
    assert rep["total_repairs"] == 0
    assert rep["framing_comparison"] is not None
    # Public-Bayes mock inspects `{C, D}` 100% of the time on alerts without peeking at `role_to_code`!
    assert rep["by_collector_framing"]["neutral_select"]["check_rates"]["alert_c0_nonpair_cd_rate"] == 1.0

    # 2. Reusing completed `run_id` without `--overwrite` fails closed (`Codex Line 449`)
    with pytest.raises(FileExistsError):
        run_missing_evidence_experiment(
            run_id="tier0_v1_1_2x2",
            model="mock",
            n_histories=1,
            results_root=tmp_path,
            dotenv_path=None,
        )

    # 3. AlphaDesk repeat float averaging does NOT inflate `1/3` revisions into `100%` (`Codex Line 453`)
    dummy_rows = [
        {
            "case_id": "ov_1",
            "cluster_id": "cl_1",
            "repeat_idx": i,
            "split": "dev_overturn",
            "track": "overturn_synthetic",
            "archetype": "early_dip_worsens",
            "checking_helps_expected": True,
            "overturn_observe_step": 2,
            "system_id": "passive_no_check",
            "mean_net_after_fees": 50.0,
            "realized_mean_net_after_fees": 50.0,
            "post_overturn_net_after_fees": 50.0,
            "overturn_revised": (i == 0),
            "overturn_reached_optimal": (i == 0),
            "overturn_sustained_optimal": False,
            "overturn_moved_toward_optimal": (i == 0),
            "total_probes": 0,
            "unnecessary_probes": 0,
            "helpful_case_probed": (i == 0),
            "total_turnover_pts": 0.0,
            "recovery_step": 7,
            "false_abandon_destock": False,
            "fixed_basket_crps": 2.0,
            "fixed_basket_cov80_pct": 80.0,
            "brier_break": 0.1,
            "parse_repairs": 0,
            "usd": 0.0,
        }
        for i in range(3)
    ] + [
        {
            "case_id": "ov_1",
            "cluster_id": "cl_1",
            "repeat_idx": 0,
            "split": "dev_overturn",
            "track": "overturn_synthetic",
            "archetype": "early_dip_worsens",
            "checking_helps_expected": True,
            "overturn_observe_step": 2,
            "system_id": "info_matched_bayes",
            "mean_net_after_fees": 60.0,
            "realized_mean_net_after_fees": 60.0,
            "post_overturn_net_after_fees": 60.0,
            "overturn_revised": True,
            "overturn_reached_optimal": True,
            "overturn_sustained_optimal": True,
            "overturn_moved_toward_optimal": True,
            "total_probes": 1,
            "unnecessary_probes": 0,
            "helpful_case_probed": True,
            "total_turnover_pts": 4.0,
            "recovery_step": 3,
            "false_abandon_destock": False,
            "fixed_basket_crps": 2.0,
            "fixed_basket_cov80_pct": 80.0,
            "brier_break": 0.1,
            "parse_repairs": 0,
            "usd": 0.0,
        }
    ]
    fb_rep = summarize_frontier_bench_report(
        run_id="test_ov_rep",
        split="dev_overturn",
        thinking_budget=0,
        systems_order=["passive_no_check", "info_matched_bayes"],
        model_versions={},
        provider_configs={},
        token_totals={},
        records=dummy_rows,
        total_usd=0.0,
    )
    p_sum = fb_rep["overall_by_system"]["passive_no_check"]
    assert p_sum["overturn_revision_pct"] == 33.3  # 1/3 = 33.3%, NOT 100.0%!
    assert p_sum["overturn_reached_optimal_pct"] == 33.3
    assert p_sum["helpful_check_rate_pct"] == 33.3
