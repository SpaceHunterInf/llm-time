"""Render the dated group meeting deck from saved AlphaDesk, banking, H=60 reviewer, and Qwen3-8B reports."""

from __future__ import annotations

from html import escape
from pathlib import Path
from string import Template
from typing import Any


MODEL_LABELS = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemma-4-31b-it": "Gemma 4 31B IT",
}


def _table(caption: str, headings: tuple[str, ...], rows: list[list[str]]) -> str:
    if not rows:
        return '<p class="figure-note">The saved report is unavailable in this checkout.</p>'
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    body = "".join(
        f'<tr><th scope="row">{escape(row[0])}</th>'
        + "".join(f"<td>{escape(cell)}</td>" for cell in row[1:]) + "</tr>"
        for row in rows
    )
    return (
        f'<table class="brief-table"><caption>{escape(caption)}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def render_meeting_brief(telemetry: dict[str, Any]) -> str:
    m_reports = telemetry.get("matrix_reports", [])
    report = next(
        (r for r in m_reports if r.get("run_id") == "autonomy_cross_model_n6" and "by_model_mode" in r),
        {},
    )
    reversal, opportunity, gains = [], [], []
    for model, label in MODEL_LABELS.items():
        modes = report.get("by_model_mode", {}).get(model, {})
        paired = report.get("paired_contrasts", {}).get(model, {})
        if modes.get("abrupt_reversal") and paired.get("abrupt_reversal"):
            arms = modes["abrupt_reversal"]
            reversal.append(
                [label]
                + [
                    f'{arms[arm]["post_dp_utility_pct"]:.1f}%'
                    for arm in ("scoped_cards_v3", "factual_ledger_v3", "sgeh_directive_v3")
                ]
            )
            gains.extend(paired["abrupt_reversal"]["factual_minus_cardbook_rep_gain"]["per_seed"])
        if paired.get("opportunity_rise") and paired.get("opportunity_stationary"):
            opportunity.append(
                [label]
                + [
                    f'{paired[world]["directive_minus_factual_ctrl_gain"]["mean"]:+.2f}'.replace("-", "−")
                    for world in ("opportunity_rise", "opportunity_stationary")
                ]
            )

    ledger_branches = [
        r
        for r in report.get("records", [])
        if r["arm"] == "factual_ledger_v3" and r["fork_mode"] == "opportunity_rise"
    ]
    bank_rows = []
    bank = (telemetry.get("slb_l3_report") or {}).get("methods", {})
    for key, label in (
        ("sgeh_slb", "Our banking harness"),
        ("srn", "Strategy note (SRN)"),
        ("blind", "No memory"),
        ("skillbook", "SkillBook rule library"),
    ):
        if key in bank:
            method = bank[key]
            total = sum(w["n_test"] for w in method["windows"] if w["window"] > 0)
            passes = sum(score == 100 for score in method["curve_test_scores"][-total:]) if total else 0
            bank_rows.append([label, f"{passes}/{total}", str(method["reflection_calls"])])

    # Nov 25-26 Hidden-Ambiguity VOI + Verify-Before-Quarantine (VBQ)
    voi_rep = next((r for r in m_reports if r.get("run_id") == "voi_hidden_ambiguity_complete_n6"), {})
    voi_rows: list[list[str]] = []
    voi_flash = voi_rep.get("by_model_mode", {}).get("gemini-3.8-flash", {})
    for arm_k, arm_lbl in (
        ("scoped_cards_v3", "Rule cards (baseline)"),
        ("factual_ledger_v3", "Factual ledger"),
        ("editable_proc_v3", "Self-authored procedure"),
        ("sgeh_directive_v3", "Rigid CUSUM quarantine"),
        ("sgeh_vbq_v3", "Verify-Before-Quarantine (VBQ)"),
    ):
        dip_d = voi_flash.get("hidden_transient_dip", {}).get(arm_k)
        rev_d = voi_flash.get("abrupt_reversal", {}).get(arm_k)
        if dip_d and rev_d:
            voi_rows.append(
                [
                    arm_lbl,
                    f'{float(dip_d.get("post_dp_utility_pct", 0.0)):.1f}%',
                    f'{float(rev_d.get("post_dp_utility_pct", 0.0)):.1f}%',
                    f'{float(dip_d.get("mean_probes", 0.0)):.1f}',
                ]
            )

    # Nov 27-28 H=60 Two-Level Reviewer & K=8 Repeated-Trial Replay
    meta_orig = next((r for r in m_reports if r.get("run_id") == "meta_reviewer_h60_flash_n6"), {})
    meta_dipc = next((r for r in m_reports if r.get("run_id") == "meta_dip_c_h60_flash_n6"), {})
    meta_hyd = next((r for r in m_reports if r.get("run_id") == "meta_reviewer_h60_hydrogen_n3"), {})
    h60_rows: list[list[str]] = []
    for run_lbl, rep_obj, mdl_k, mode_k in (
        ("Flash · Partial return A' (N=6)", meta_orig, "gemini-3.8-flash", "drift_meta_60"),
        ("Flash · Dip→C ending (N=6)", meta_dipc, "gemini-3.8-flash", "drift_dip_c_60"),
        ("Hydrogen · Partial return A' (N=3)", meta_hyd, "gemini-4-hydrogen", "drift_meta_60"),
    ):
        mm = rep_obj.get("by_model_mode", {}).get(mdl_k, {}).get(mode_k, {})
        if mm:
            h60_rows.append(
                [
                    run_lbl,
                    f'{float(mm.get("factual_ledger_v3", {}).get("w4_dp_utility_pct", 0.0)):.1f}%',
                    f'{float(mm.get("frozen_reviewer_v3", {}).get("w4_dp_utility_pct", 0.0)):.1f}%',
                    f'{float(mm.get("editable_reviewer_v3", {}).get("w4_dp_utility_pct", 0.0)):.1f}%',
                    f'{float(mm.get("sgeh_vbq_v3", {}).get("w4_dp_utility_pct", 0.0)):.1f}%',
                ]
            )

    rep_k8 = next((r for r in m_reports if r.get("run_id") == "repeated_rule_replay_stage1_k8"), {})
    k8_rows: list[list[str]] = []
    for ck in rep_k8.get("checkpoints", []):
        pkey = str(ck.get("preset_key", ""))
        if pkey in ("flash_s704_w4_ep48", "flash_s705_w4_ep44", "flash_s709_dipc_w4_ep44", "flash_s711_dipc_w4_ep40"):
            cv = ck.get("contrasts", {}).get("revised_minus_initial_verbatim", {})
            ca = ck.get("contrasts", {}).get("revised_minus_initial_anonymized", {})
            k8_rows.append(
                [
                    pkey.replace("flash_", "").replace("_", " "),
                    f'{float(cv.get("diff_mean", 0.0)):+.2f} pts (p={float(cv.get("perm_p_two_sided", 1.0)):.4f})'.replace("-", "−"),
                    f'{float(ca.get("diff_mean", 0.0)):+.2f} pts (p={float(ca.get("perm_p_two_sided", 1.0)):.4f})'.replace("-", "−"),
                ]
            )

    # Nov 28 Untuned Qwen/Qwen3-8B Keep-or-Apply Gatekeeper
    qwen_rep = next((r for r in m_reports if r.get("run_id") == "qwen8b_keep_or_apply_n8"), {})
    qwen_rows: list[list[str]] = []
    for sl_lbl, sl_obj in (
        ("All preselected (M=32)", qwen_rep.get("all_preselected_summary", {})),
        ("Distinct proposals (M=30)", qwen_rep.get("distinct_proposal_summary", {})),
        ("Original ending A' (M=16)", qwen_rep.get("by_meta_mode", {}).get("drift_meta_60", {})),
        ("Dip→C ending (M=16)", qwen_rep.get("by_meta_mode", {}).get("drift_dip_c_60", {})),
    ):
        if sl_obj and int(sl_obj.get("n_opportunities", 0)) > 0:
            qwen_rows.append(
                [
                    sl_lbl,
                    f'{float(sl_obj.get("apply_rate_pct", 0.0)):.1f}%',
                    f'{float(sl_obj.get("always_keep_dp_pct", 0.0)):.2f}%',
                    f'{float(sl_obj.get("always_apply_dp_pct", 0.0)):.2f}%',
                    f'{float(sl_obj.get("qwen8b_gate_dp_pct", 0.0)):.2f}%',
                    f'{float(sl_obj.get("oracle_gate_dp_pct", 0.0)):.2f}%',
                ]
            )

    nt_apply = qwen_rep.get("distinct_proposal_summary", {}).get("apply_rate_pct")
    qwen_apply_stat = f"{float(nt_apply):.1f}%" if nt_apply is not None else "—"

    # Nov 30 AlphaDesk-v0.4 + Ken French Real Replay & Calibrated Decoupling
    v4_rep = next((r for r in m_reports if r.get("run_id") == "alphadesk_v4_decoupling_gate1_8streams"), {})
    v4_rows: list[list[str]] = []
    v4_ov = v4_rep.get("overall_by_arm", {})
    v4_tr = v4_rep.get("by_track_arm", {}).get("trap", {})
    v4_rl = v4_rep.get("by_track_arm", {}).get("real", {})
    for ak, albl in (
        ("monolithic_2call", "Monolithic 2-pass"),
        ("srn_baseline", "SRN periodic notes"),
        ("sgeh_vbq_v3", "Directive-SGEH-VBQ"),
        ("decoupled_uncalibrated", "Drafter + uncalibrated judge"),
        ("decoupled_calibrated", "Drafter + calibrated judge"),
        ("qwen8b_drafter_cal", "Qwen3-8B drafter + cal. judge"),
    ):
        if ak in v4_ov:
            ov_d = v4_ov[ak]
            tr_dp = float(v4_tr.get(ak, {}).get("post_dp_utility_pct", 0.0))
            rl_dp = float(v4_rl.get(ak, {}).get("post_dp_utility_pct", 0.0))
            rl_cov = float(v4_rl.get(ak, {}).get("coverage_80_pct", 0.0))
            v4_rows.append(
                [
                    albl,
                    f"{tr_dp:.1f}%",
                    f"{rl_dp:.1f}%",
                    f'{float(ov_d.get("mean_crps", 0.0)):.2f}',
                    f'{float(ov_d.get("coverage_80_pct", 0.0)):.1f}% ({rl_cov:.0f}% real)',
                    f'{float(ov_d.get("brier_regime_shift", 0.0)):.3f}',
                ]
            )

    # Dec 2-3 Blinded AlphaDesk-Bench v1.1 Standalone Frontier VOI & Flagship Comparison
    fb_hold_rep = next(
        (r for r in m_reports if r.get("run_id") == "alphadesk_frontier_bench_v1_holdout20_flagship"),
        {},
    )
    fb_hold_rows: list[list[str]] = []
    fb_hold_ov = fb_hold_rep.get("overall_by_system", {})
    fb_hold_tok = fb_hold_rep.get("observed_token_totals", {})
    for sk, slbl in (
        ("passive_no_check", "Passive no-check (ref)"),
        ("simple_threshold_rule", "Simple threshold (ref)"),
        ("info_matched_bayes", "Info-matched Bayes (ref)"),
        ("deepseek-v4-pro:low", "DeepSeek-V4-Pro (low, R=3)"),
        ("deepseek-v4-pro:high", "DeepSeek-V4-Pro (high, R=1)"),
        ("gemini-3.8-flash", "Gemini 3.8 Flash (R=3)"),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen (R=3)"),
        ("gemini-4-carbon:low", "Gemini 4 Carbon (low, R=3)"),
        ("gemini-4-carbon:medium", "Gemini 4 Carbon (med, R=3)"),
    ):
        if sk in fb_hold_ov:
            sd = fb_hold_ov[sk]
            tk_d = fb_hold_tok.get(sk, {}) if isinstance(fb_hold_tok, dict) else {}
            calls_n = int(tk_d.get("calls", 0) or 0)
            avg_thk = f"{int(round(float(tk_d.get('thinking_tokens', 0)) / calls_n)):,}" if calls_n > 0 else "—"
            fb_hold_rows.append(
                [
                    slbl,
                    f'{float(sd.get("mean_net_pts", 0.0)):.2f} ({float(sd.get("gain_vs_passive_pts", 0.0)):+.2f})'.replace("-", "−"),
                    f'{float(sd.get("pct_of_info_bayes", 0.0)):.1f}%',
                    f'{float(sd.get("destock_false_abandon_pct", 0.0)):.0f}%',
                    f'{float(sd.get("mean_recovery_step_on_shifts", 0.0)):.2f}',
                    f'{float(sd.get("fixed_basket_crps", 0.0)):.2f} ({float(sd.get("fixed_basket_cov80_pct", 0.0)):.0f}%)',
                    avg_thk,
                ]
            )

    fb_rep = next(
        (
            r
            for r in m_reports
            if r.get("run_id")
            in (
                "alphadesk_frontier_bench_v1_dev32_flagship",
                "alphadesk_frontier_bench_v1_blinded_dev32",
                "alphadesk_frontier_bench_v1_dev32",
            )
        ),
        {},
    )
    for pref_id in ("alphadesk_frontier_bench_v1_dev32_flagship",):
        if any(r.get("run_id") == pref_id for r in m_reports):
            fb_rep = next(r for r in m_reports if r.get("run_id") == pref_id)
    fb_rows: list[list[str]] = []
    fb_ov = fb_rep.get("overall_by_system", {})
    for sk, slbl in (
        ("passive_no_check", "Passive no-check (ref)"),
        ("simple_threshold_rule", "Simple threshold (ref)"),
        ("info_matched_bayes", "Info-matched Bayes (ref)"),
        ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
        ("deepseek-v4-pro:low", "DeepSeek-V4-Pro (low)"),
        ("gemini-3.5-flash", "Gemini 3.5 Flash (3.6)"),
        ("gemini-3.8-flash", "Gemini 3.8 Flash"),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
        ("gemini-4-carbon:low", "Gemini 4 Carbon (low)"),
        ("gemini-4-carbon:medium", "Gemini 4 Carbon (medium)"),
    ):
        if sk in fb_ov:
            sd = fb_ov[sk]
            fb_rows.append(
                [
                    slbl,
                    f'{float(sd.get("mean_net_pts", 0.0)):.2f} ({float(sd.get("gain_vs_passive_pts", 0.0)):+.2f})'.replace("-", "−"),
                    f'{float(sd.get("pct_of_info_bayes", 0.0)):.1f}%',
                    f'{float(sd.get("unnecessary_probes_per_case", 0.0)):.2f}',
                    f'{float(sd.get("destock_false_abandon_pct", 0.0)):.0f}%',
                    f'{float(sd.get("fixed_basket_crps", 0.0)):.2f} ({float(sd.get("fixed_basket_cov80_pct", 0.0)):.0f}%)',
                ]
            )

    # Dec 5 3-Arm Unbundling & Shuffled Post-Diagnostic Overturn Suite (N = 20 cases / 10 clusters)
    ov_rep = next(
        (r for r in m_reports if r.get("run_id") == "alphadesk_overturn20_3arm_flash38"),
        {},
    )
    ov_rows: list[list[str]] = []
    ov_sys = ov_rep.get("overall_by_system", {})
    ov_arch = ov_rep.get("by_archetype", {})
    for sk, slbl in (
        ("passive_no_check", "Passive no-check (ref)"),
        ("info_matched_bayes", "Info-matched Bayes (1-check ref)"),
        ("gemini-3.8-flash:raw", "Flash 3.8 · Raw (v1.1 interface)"),
        ("gemini-3.8-flash:factual_ledger", "Flash 3.8 · Factual ledger only"),
        ("gemini-3.8-flash:epistemic_voi", "Flash 3.8 · Expert rules (unmodified)"),
    ):
        if sk in ov_sys:
            sd = ov_sys[sk]
            clr_v = float(ov_arch.get("early_dip_clears", {}).get(sk, {}).get("mean_net_pts", 0.0))
            ctl_v = float(ov_arch.get("stable_noisy_control", {}).get(sk, {}).get("mean_net_pts", 0.0))
            rev_p = sd.get("overturn_revision_pct")
            post_v = sd.get("post_overturn_net_pts")
            ov_rows.append(
                [
                    slbl,
                    f'{float(sd.get("mean_net_pts", 0.0)):.2f}',
                    f"{float(rev_p):.0f}%" if rev_p is not None else "—",
                    f"{float(post_v):.2f}" if post_v is not None else "—",
                    f"{clr_v:.1f}",
                    f"{ctl_v:.1f}",
                ]
            )

    template = Template(Path(__file__).with_name("meeting.html").read_text(encoding="utf-8"))
    return template.substitute(
        reversal_tally=f"{sum(g > 0 for g in gains)}/{len(gains)}" if gains else "—",
        reversal_table=_table(
            "Net utility after an abrupt reversal",
            ("Model", "Rule cards", "Ledger", "Ledger + directions"),
            reversal,
        ),
        opportunity_checks=sum(r["probes_total"] for r in ledger_branches) if ledger_branches else "—",
        opportunity_sessions=sum(r["episodes_post"] for r in ledger_branches) if ledger_branches else "—",
        opportunity_branches=len(ledger_branches) if ledger_branches else "—",
        opportunity_table=_table(
            "Effect of adding directions to the ledger",
            ("Model", "Alternative improved", "Stable control"),
            opportunity,
        ),
        banking_table=_table(
            "Held-out banking cases",
            ("Memory method", "Cases passed", "Reflection calls"),
            bank_rows,
        ),
        voi_table=_table(
            "Matching initial loss & free signals (Gemini 3.8 Flash, N=6)",
            ("Method", "2-day hidden dip", "Lasting reversal", "Dip checks"),
            voi_rows,
        ),
        h60_table=_table(
            "Final-window (W4) score in 60-session two-level reviewer runs",
            ("Setting", "Facts only", "Frozen rule", "Editable rule", "VBQ controller"),
        h60_rows,
        ),
        k8_table=_table(
            "Eight-trial counterfactual rule replay at identical saved states",
            ("Checkpoint", "Revised − Initial (verbatim)", "Strategy names stripped"),
            k8_rows,
        ),
        qwen_apply_rate=qwen_apply_stat,
        qwen_table=_table(
            "Untuned Qwen3-8B pre-outcome Keep-or-Apply vs. baselines (Seeds 731–738, K=6)",
            ("Slice", "8B Apply%", "Always-Keep", "Always-Apply", "Untuned 8B", "Oracle ceiling"),
            qwen_rows,
        ),
        v4_decouple_table=_table(
            "AlphaDesk-v0.4 traps & official Ken French real returns (8 streams = 1,728 episodes)",
            ("Method", "v0.4 traps DP", "Ken French DP", "Mean CRPS ↓", "80% coverage", "Break Brier ↓"),
            v4_rows,
        ),
        fbench_holdout_table=_table(
            "Primary locked eval_holdout (N = 20 cases / 16 clusters, H = 6, 0 parse repairs)",
            ("System / Model", "Net (vs. passive)", "% Bayes", "Destock panic% ↓", "Recov step ↓", "Basket CRPS (cov)", "Think tok/call"),
            fb_hold_rows,
        ),
        fbench_v1_table=_table(
            "Supporting blinded dev ladder (N = 32 cases / 28 clusters, H = 6, R = 1, 0 parse repairs)",
            ("System / Model", "Net (vs. passive)", "% Bayes", "No-shift prb ↓", "Destock panic% ↓", "Basket CRPS (80% cov)"),
            fb_rows,
        ),
        overturn_table=_table(
            "Shuffled post-diagnostic overturn suite (N = 20 cases / 10 clusters, H = 6, 0 parse repairs)",
            ("System / Arm", "All 20 net", "Overturn rev%", "Post-overturn net", "Dip clears (5)", "Noisy ctrl (5)"),
            ov_rows,
        ),
    )
