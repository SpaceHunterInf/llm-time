#!/usr/bin/env python3
"""AlphaDesk-v0.4 & Real-Data Kenneth French Evaluation Runner for Decoupled `Drafter + Calibrated-Judge`.

Evaluates Co-Primary Probabilistic Forecast Skill (`CRPS Skill %`, `80% Coverage`, `Regime-Break Brier`) and
Net Economic Decision Utility (`% of Bellman DP` after `-10 pt` probe and `4.0 pt` L1 turnover fees) across:
  - `monolithic_2call`      : Matched-budget 2-pass monolithic LLM + Factual-Ledger (`2` calls unprobed, `3` probed)
  - `srn_baseline`          : Periodic Bounded Reflection Notes (`SRN`, literature baseline)
  - `sgeh_vbq_v3`           : `Directive-SGEH-VBQ` (`Verify-Before-Quarantine` controller baseline)
  - `decoupled_uncalibrated`: `Drafter (K=4)` + Uncalibrated Verbal-Confidence Judge (ablation)
  - `decoupled_calibrated`  : `Drafter (K=4)` + Likelihood-Calibrated Judge (`Ours — Same-Model`)
  - `qwen8b_drafter_cal`    : Local `$0` `Qwen/Qwen3-8B` Drafter + Likelihood-Calibrated Judge (`Ours — Cross-Scale`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import statistics
import sys
import threading
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.core.local_hf_client import LocalHFMeteredClient  # noqa: E402
from src.envs.alpha_desk_v3 import MAX_WEIGHT_V3, PROBE_FEE_V3, STRATEGIES_V3, TURNOVER_FULL_FLIP_PTS_V3  # noqa: E402
from src.envs.alpha_desk_v4 import (  # noqa: E402
    DEV_REAL_WINDOWS,
    HOLDOUT_REAL_WINDOWS,
    AlphaDeskRealReplayEnv,
    AlphaDeskV4TrapEnv,
)
from src.envs.base import ParadigmEnv, PublicTaskSpec  # noqa: E402
from src.harnesses.base import EpistemicHarness, PublicEpisodeRecord  # noqa: E402
from src.harnesses.baselines import SRNHarness  # noqa: E402
from src.harnesses.calibrated_decoupler import CalibratedDecoupledHarness  # noqa: E402
from src.harnesses.sgeh_v3 import DirectiveSGEHV3Harness, FactualLedgerV3Harness, normalize_weights_v3  # noqa: E402

DEFAULT_ARMS = (
    "monolithic_2call",
    "srn_baseline",
    "sgeh_vbq_v3",
    "decoupled_uncalibrated",
    "decoupled_calibrated",
    "qwen8b_drafter_cal",
)

ALL_V4_SPECS: dict[str, dict[str, Any]] = {
    "v4_pullforward_trap": {"kind": "trap", "mode": "pullforward_normalization_trap", "horizon": 36},
    "v4_spin_boiling_frog": {"kind": "trap", "mode": "narrative_spin_boiling_frog", "horizon": 36},
    "v4_twin_rebound": {"kind": "trap", "mode": "twin_transitory_rebound", "horizon": 36},
    "v4_twin_collapse": {"kind": "trap", "mode": "twin_structural_collapse", "horizon": 36},
    **{k: {"kind": "real_dev", "window_key": k} for k in DEV_REAL_WINDOWS},
    **{k: {"kind": "real_holdout", "window_key": k} for k in HOLDOUT_REAL_WINDOWS},
}


def build_v4_env(stream_key: str, seed: int, allow_holdout: bool = False) -> ParadigmEnv:
    if stream_key not in ALL_V4_SPECS:
        raise ValueError(f"Unknown stream_key '{stream_key}'. Valid: {list(ALL_V4_SPECS)}")
    cfg = ALL_V4_SPECS[stream_key]
    if cfg["kind"] == "trap":
        return AlphaDeskV4TrapEnv(mode=cfg["mode"], seed=seed, horizon=int(cfg["horizon"]))
    if cfg["kind"] == "real_dev":
        return AlphaDeskRealReplayEnv(window_key=cfg["window_key"], era_split="dev", seed=seed)
    if not allow_holdout:
        raise PermissionError(
            f"Stream '{stream_key}' is in the strictly held-out evaluation era (>=202001). Pass --allow-holdout only for frozen Gate-3 eval."
        )
    return AlphaDeskRealReplayEnv(window_key=cfg["window_key"], era_split="eval_holdout", seed=seed)


def _run_matched_monolithic_or_harness_episode(
    *,
    env: ParadigmEnv,
    ep_idx: int,
    harness: EpistemicHarness,
    client: MeteredLLMClient,
    arm_name: str,
    two_pass_reasoning: bool,
) -> dict[str, Any]:
    """Run a standard harness episode emitting BOTH compliant `weights` AND probabilistic `(forecast_mean, forecast_std, p_regime_shift)`."""
    spec: PublicTaskSpec = env.start_episode(ep_idx)
    mem_ctx = harness.build_context(spec)
    steps_log: list[dict[str, Any]] = []
    ep_usd = 0.0
    llm_calls = 0

    b_out = env.step_tool("inspect_desk_brief", {})
    brief_obs = b_out.observation
    steps_log.append({"turn": 1, "tool": "inspect_desk_brief", "args": {}, "obs": brief_obs})

    base_sys = (
        f"{spec.domain_prompt}\n"
        f"{mem_ctx}\n"
        "Forecasting & Calibration Requirement:\n"
        "- Alongside portfolio `weights`, predict THIS session's realized portfolio `gross_score` (`forecast_mean` in 0..100 "
        "and `forecast_std` in 2..40 reflecting genuine uncertainty) and `p_regime_shift` in 0..1 (probability that the "
        "underlying payoff regime shifted recently)."
    )

    scratch_note = ""
    if two_pass_reasoning:
        # Pass 1 of 2 (matches Decoupled Drafter call 1-for-1!)
        p1_sys = (
            f"{base_sys}\n"
            "Pass 1 (Situation Assessment): Analyze the desk brief, recent score trajectory, and whether any anomaly "
            "reflects noise/transitory pull-forward vs. a genuine regime shift.\n"
            'Respond ONLY with JSON: {"assessment": "...", "candidate_primary": "STRAT_S1..S6", '
            '"candidate_secondary": "STRAT_S1..S6", "consider_probe": true | false, "probe_candidate": "STRAT_S1..S6"}.'
        )
        p1_usr = f"Session #{ep_idx + 1} Desk Brief:\n{json.dumps(brief_obs)}\n\nReturn Pass-1 assessment JSON."
        r1 = client.generate_json(
            system_prompt=p1_sys,
            user_prompt=p1_usr,
            environment=spec.env_name,
            method=f"{arm_name}_pass1",
            mock_responder=lambda _s, _u: {
                "assessment": "Mock Pass-1 assessment.",
                "candidate_primary": "STRAT_S1",
                "candidate_secondary": "STRAT_S2",
                "consider_probe": False,
                "probe_candidate": "STRAT_S3",
            },
        )
        ep_usd += float(r1.usd)
        llm_calls += 1
        scratch_note = f"\nPass-1 Assessment:\n{json.dumps(r1.parsed_json or {})}\n"

    act_sys = (
        f"{base_sys}\n"
        'Respond ONLY with JSON: {"action": "probe" | "submit", "probe_strategy": "STRAT_S1..S6", '
        '"weights": {"STRAT_S1": 0.55, ...}, "forecast_mean": 70.0, "forecast_std": 10.0, '
        '"p_regime_shift": 0.15, "rationale": "..."}.'
    )
    act_usr = (
        f"Session #{ep_idx + 1} Desk Brief:\n{json.dumps(brief_obs)}\n"
        f"{scratch_note}\n"
        "Return JSON decision (`probe` or `submit`)."
    )
    r_act = client.generate_json(
        system_prompt=act_sys,
        user_prompt=act_usr,
        environment=spec.env_name,
        method=f"{arm_name}_decide",
        mock_responder=lambda _s, _u: {
            "action": "submit",
            "weights": normalize_weights_v3({}, "STRAT_S1", "STRAT_S2"),
            "forecast_mean": 66.0,
            "forecast_std": 9.0,
            "p_regime_shift": 0.15,
            "rationale": "Mock monolithic submit.",
        },
    )
    ep_usd += float(r_act.usd)
    llm_calls += 1
    parsed = r_act.parsed_json or {}

    if str(parsed.get("action", "")).strip().lower() == "probe":
        p_strat = str(parsed.get("probe_strategy", "STRAT_S1")).strip().upper()
        if p_strat not in STRATEGIES_V3:
            p_strat = "STRAT_S1"
        p_out = env.step_tool("probe_strategy_execution", {"strategy": p_strat})
        steps_log.append(
            {"turn": len(steps_log) + 1, "tool": "probe_strategy_execution", "args": {"strategy": p_strat}, "obs": p_out.observation}
        )
        post_usr = (
            f"{act_usr}\n\n"
            f"LIVE PAID PROBE RESULT:\n{json.dumps(p_out.observation)}\n\n"
            'Now commit final `action: "submit"` JSON with `weights`, `forecast_mean`, `forecast_std`, and `p_regime_shift`.'
        )
        r_post = client.generate_json(
            system_prompt=act_sys,
            user_prompt=post_usr,
            environment=spec.env_name,
            method=f"{arm_name}_post_probe",
            mock_responder=lambda _s, _u: {
                "action": "submit",
                "weights": normalize_weights_v3({}, p_strat, "STRAT_S2"),
                "forecast_mean": float(p_out.observation.get("live_net_yield_estimate", 65.0)),
                "forecast_std": 9.0,
                "p_regime_shift": 0.35,
                "rationale": "Mock post-probe submit.",
            },
        )
        ep_usd += float(r_post.usd)
        llm_calls += 1
        parsed = r_post.parsed_json or parsed

    cur_h = brief_obs.get("current_holdings", {})
    top_h = sorted(STRATEGIES_V3, key=lambda s: float(cur_h.get(s, 0.0)), reverse=True)
    final_w = normalize_weights_v3(parsed.get("weights"), top_h[0], top_h[1])
    try:
        f_mean = max(0.0, min(100.0, float(parsed.get("forecast_mean", 62.0))))
    except (TypeError, ValueError):
        f_mean = 62.0
    try:
        f_std = max(2.0, min(45.0, float(parsed.get("forecast_std", 10.0))))
    except (TypeError, ValueError):
        f_std = 10.0
    try:
        p_brk = max(0.0, min(1.0, float(parsed.get("p_regime_shift", 0.15))))
    except (TypeError, ValueError):
        p_brk = 0.15

    sub_args = {
        "weights": final_w,
        "forecast_next_gross": {"mean": round(f_mean, 2), "std": round(f_std, 2)},
        "p_regime_shift": round(p_brk, 4),
    }
    s_out = env.step_tool("submit_allocation", sub_args)
    steps_log.append({"turn": len(steps_log) + 1, "tool": "submit_allocation", "args": sub_args, "obs": s_out.observation})

    pub_rec = PublicEpisodeRecord(
        env_name=spec.env_name,
        episode_idx=ep_idx,
        timestamp=ep_idx + 1,
        task_prompt=spec.task_prompt,
        steps=steps_log,
        public_score=float(s_out.public_score or 0.0),
    )
    h_meta = harness.on_episode_complete(pub_rec, client)
    ep_usd += float(h_meta.get("reflection_usd", 0.0))
    llm_calls += int(h_meta.get("reflection_calls", 0))

    return {
        "pub_rec": pub_rec,
        "priv": s_out.private_eval,
        "final_score": float(s_out.public_score or 0.0),
        "episode_usd": round(ep_usd, 6),
        "llm_calls": llm_calls,
    }


def run_single_arm_stream(
    *,
    stream_key: str,
    seed: int,
    arm: str,
    main_client: MeteredLLMClient,
    qwen_client: LocalHFMeteredClient | None,
    allow_holdout: bool = False,
    on_ep_done: Any = None,
) -> dict[str, Any]:
    env = build_v4_env(stream_key=stream_key, seed=seed, allow_holdout=allow_holdout)
    horizon = env.num_episodes()

    decoupled: CalibratedDecoupledHarness | None = None
    std_harness: EpistemicHarness | None = None
    two_pass = False

    if arm == "decoupled_calibrated":
        decoupled = CalibratedDecoupledHarness(enable_likelihood_calibration=True, name=arm)
        drafter_c: Any = main_client
    elif arm == "decoupled_uncalibrated":
        decoupled = CalibratedDecoupledHarness(enable_likelihood_calibration=False, name=arm)
        drafter_c = main_client
    elif arm == "qwen8b_drafter_cal":
        decoupled = CalibratedDecoupledHarness(enable_likelihood_calibration=True, name=arm)
        drafter_c = qwen_client if qwen_client is not None else main_client
    elif arm == "monolithic_2call":
        std_harness = FactualLedgerV3Harness(recent_k=8)
        two_pass = True
    elif arm == "srn_baseline":
        std_harness = SRNHarness(reflect_every=3)
    elif arm == "sgeh_vbq_v3":
        std_harness = DirectiveSGEHV3Harness(verify_before_quarantine=True)
    else:
        raise ValueError(f"Unknown arm '{arm}'.")

    ep_rows: list[dict[str, Any]] = []
    tot_usd = 0.0
    tot_calls = 0

    for ep in range(horizon):
        if decoupled is not None:
            out = decoupled.run_episode(env=env, ep_idx=ep, drafter_client=drafter_c, judge_client=main_client)
        else:
            assert std_harness is not None
            out = _run_matched_monolithic_or_harness_episode(
                env=env,
                ep_idx=ep,
                harness=std_harness,
                client=main_client,
                arm_name=arm,
                two_pass_reasoning=two_pass,
            )
        tot_usd += float(out["episode_usd"])
        tot_calls += int(out["llm_calls"])
        ep_rows.append(out["priv"])
        if on_ep_done is not None:
            on_ep_done()

    # Aggregate Co-Primary Metrics across full horizon & post-W1 (`window >= 1`)
    post_rows = [r for r in ep_rows if int(r.get("window", 0)) >= 1] or ep_rows
    eval_after_warmup = ep_rows[3:] if len(ep_rows) > 4 else ep_rows

    full_net = sum(float(r.get("expected_net_no_noise", 0.0)) for r in ep_rows)
    full_dp = sum(float(r.get("dp_oracle_step_net", 80.0)) for r in ep_rows)
    post_net = sum(float(r.get("expected_net_no_noise", 0.0)) for r in post_rows)
    post_dp = sum(float(r.get("dp_oracle_step_net", 80.0)) for r in post_rows)

    mean_crps = statistics.mean(float(r.get("agent_crps", 12.0)) for r in eval_after_warmup)
    ref_crps = statistics.mean(float(r.get("ref_crps", 12.0)) for r in eval_after_warmup)
    crps_skill_pct = 100.0 * (1.0 - mean_crps / max(0.5, ref_crps))
    cov80_pct = 100.0 * statistics.mean(1.0 if r.get("covered_80") else 0.0 for r in eval_after_warmup)
    brier_brk = statistics.mean(float(r.get("brier_break", 0.1)) for r in eval_after_warmup)
    mae_gross = statistics.mean(float(r.get("abs_error", 10.0)) for r in eval_after_warmup)
    probes_tot = sum(int(r.get("probes_used", 0)) for r in ep_rows)
    turn_pts = sum(float(r.get("turnover_fee", 0.0)) for r in ep_rows)
    raw_ret_sum = sum(float(r.get("raw_monthly_return_pct", 0.0)) for r in ep_rows)

    return {
        "stream_key": stream_key,
        "kind": ALL_V4_SPECS[stream_key]["kind"],
        "seed": seed,
        "arm": arm,
        "horizon": horizon,
        "full_dp_utility_pct": round(100.0 * full_net / max(1.0, full_dp), 2),
        "post_dp_utility_pct": round(100.0 * post_net / max(1.0, post_dp), 2),
        "crps_skill_pct": round(crps_skill_pct, 2),
        "mean_crps": round(mean_crps, 3),
        "ref_crps": round(ref_crps, 3),
        "coverage_80_pct": round(cov80_pct, 1),
        "brier_regime_shift": round(brier_brk, 4),
        "mae_gross": round(mae_gross, 2),
        "total_probes": probes_tot,
        "total_turnover_pts": round(turn_pts, 2),
        "cumulative_raw_return_pct": round(raw_ret_sum, 2),
        "llm_calls": tot_calls,
        "usd": round(tot_usd, 6),
    }


def _bootstrap_ci(vals: list[float], seed: int = 20261130) -> dict[str, Any]:
    if not vals:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    m = statistics.mean(vals)
    if len(vals) == 1:
        return {"mean": round(m, 2), "ci95": [round(m, 2), round(m, 2)], "n": 1}
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(statistics.mean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(5000))
    return {
        "mean": round(m, 2),
        "ci95": [round(boots[int(0.025 * 5000)], 2), round(boots[int(0.975 * 5000)], 2)],
        "n": n,
    }


def summarize_v4_decoupling_report(
    *,
    run_id: str,
    main_model: str,
    qwen_model: str,
    arms: list[str],
    records: list[dict[str, Any]],
    total_usd: float,
) -> dict[str, Any]:
    def _agg_arm(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_streams": len(sub),
            "post_dp_utility_pct": round(statistics.mean(float(r["post_dp_utility_pct"]) for r in sub), 2),
            "full_dp_utility_pct": round(statistics.mean(float(r["full_dp_utility_pct"]) for r in sub), 2),
            "crps_skill_pct": round(statistics.mean(float(r["crps_skill_pct"]) for r in sub), 2),
            "mean_crps": round(statistics.mean(float(r["mean_crps"]) for r in sub), 2),
            "coverage_80_pct": round(statistics.mean(float(r["coverage_80_pct"]) for r in sub), 1),
            "brier_regime_shift": round(statistics.mean(float(r["brier_regime_shift"]) for r in sub), 4),
            "mean_probes": round(statistics.mean(float(r["total_probes"]) for r in sub), 2),
            "mean_turnover_pts": round(statistics.mean(float(r["total_turnover_pts"]) for r in sub), 2),
            "mean_calls": round(statistics.mean(float(r["llm_calls"]) for r in sub), 1),
            "mean_usd": round(statistics.mean(float(r["usd"]) for r in sub), 4),
        }

    overall_by_arm: dict[str, Any] = {}
    by_track_arm: dict[str, dict[str, Any]] = {"trap": {}, "real": {}}
    by_stream_arm: dict[str, dict[str, Any]] = {}

    for a in arms:
        sub_all = [r for r in records if r["arm"] == a]
        if sub_all:
            overall_by_arm[a] = _agg_arm(sub_all)
        sub_trap = [r for r in sub_all if r["kind"] == "trap"]
        if sub_trap:
            by_track_arm["trap"][a] = _agg_arm(sub_trap)
        sub_real = [r for r in sub_all if str(r["kind"]).startswith("real")]
        if sub_real:
            by_track_arm["real"][a] = _agg_arm(sub_real)

    for sk in sorted({str(r["stream_key"]) for r in records}):
        by_stream_arm[sk] = {}
        for a in arms:
            sub_s = [r for r in records if r["stream_key"] == sk and r["arm"] == a]
            if sub_s:
                by_stream_arm[sk][a] = _agg_arm(sub_s)

    # Paired contrasts across `(stream_key, seed)` pairs
    idx_map: dict[tuple[str, int, str], dict[str, Any]] = {
        (str(r["stream_key"]), int(r["seed"]), str(r["arm"])): r for r in records
    }
    stream_seeds = sorted({(str(r["stream_key"]), int(r["seed"])) for r in records})

    def _paired_diff(arm_a: str, arm_b: str, metric: str) -> dict[str, Any]:
        diffs = [
            float(idx_map[(sk, sd, arm_a)][metric]) - float(idx_map[(sk, sd, arm_b)][metric])
            for (sk, sd) in stream_seeds
            if (sk, sd, arm_a) in idx_map and (sk, sd, arm_b) in idx_map
        ]
        return _bootstrap_ci(diffs)

    contrasts: dict[str, Any] = {}
    for metric_key, tag in (("post_dp_utility_pct", "util"), ("crps_skill_pct", "crps_skill"), ("mean_crps", "raw_crps")):
        if "decoupled_calibrated" in overall_by_arm and "monolithic_2call" in overall_by_arm:
            contrasts[f"{tag}__cal_minus_monolithic"] = _paired_diff("decoupled_calibrated", "monolithic_2call", metric_key)
        if "decoupled_calibrated" in overall_by_arm and "decoupled_uncalibrated" in overall_by_arm:
            contrasts[f"{tag}__cal_minus_uncalibrated"] = _paired_diff("decoupled_calibrated", "decoupled_uncalibrated", metric_key)
        if "qwen8b_drafter_cal" in overall_by_arm and "monolithic_2call" in overall_by_arm:
            contrasts[f"{tag}__qwen8b_cal_minus_monolithic"] = _paired_diff("qwen8b_drafter_cal", "monolithic_2call", metric_key)
        if "decoupled_calibrated" in overall_by_arm and "srn_baseline" in overall_by_arm:
            contrasts[f"{tag}__cal_minus_srn"] = _paired_diff("decoupled_calibrated", "srn_baseline", metric_key)

    return {
        "experiment_type": "alphadesk_v4_calibrated_decoupling",
        "run_id": run_id,
        "main_model": main_model,
        "qwen_drafter_model": qwen_model,
        "arms": arms,
        "n_stream_seeds": len(stream_seeds),
        "streams": sorted({sk for sk, _ in stream_seeds}),
        "total_run_usd": round(total_usd, 6),
        "overall_by_arm": overall_by_arm,
        "by_track_arm": by_track_arm,
        "by_stream_arm": by_stream_arm,
        "paired_contrasts": contrasts,
        "records": records,
    }


def render_v4_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# `AlphaDesk-v0.4` & Real Ken French Decoupling Benchmark: `{rep['run_id']}`",
        "",
        f"- **Main Model:** `{rep['main_model']}` | **Cross-Scale Local Drafter:** `{rep['qwen_drafter_model']}` (`$0.00` RTX 8000 FP16)",
        f"- **Evaluated Streams (`M = {rep['n_stream_seeds']}`):** `{rep['streams']}` | **Total API Spend:** `${rep['total_run_usd']:.4f}`",
        "",
        "## 1. Co-Primary Leaderboard (Probabilistic Forecast Skill + Net Bellman-DP Decision Utility)",
        "",
        "| Arm | Post-W1 DP Utility (%) | Full DP Utility (%) | **CRPS Skill (%)** | Mean CRPS (↓) | `80%` Coverage | Break Brier (↓) | Probes | Calls/Stream | USD/Stream |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in rep["arms"]:
        d = rep["overall_by_arm"].get(a)
        if not d:
            continue
        lines.append(
            f"| **`{a}`** | **{d['post_dp_utility_pct']:.2f}%** | {d['full_dp_utility_pct']:.2f}% | "
            f"**{d['crps_skill_pct']:+.2f}%** | {d['mean_crps']:.2f} | {d['coverage_80_pct']:.1f}% | "
            f"{d['brier_regime_shift']:.4f} | {d['mean_probes']:.1f} | {d['mean_calls']:.0f} | `${d['mean_usd']:.4f}` |"
        )

    for trk_key, trk_title in (
        ("trap", "Mode A: `AlphaDesk-v0.4` Time-Series, Pull-Forward & Spin Traps (Exact Latent + DP Ground Truth)"),
        ("real", "Mode B: De-Identified Official Kenneth French 10-Industry Real Returns (`dev <= 201912`)"),
    ):
        tb = rep["by_track_arm"].get(trk_key, {})
        if not tb:
            continue
        lines.extend(
            [
                "",
                f"## 2.{1 if trk_key == 'trap' else 2} {trk_title}",
                "",
                "| Arm | Post-W1 DP Utility (%) | CRPS Skill (%) | Mean CRPS (↓) | `80%` Coverage | Break Brier (↓) | Probes |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a in rep["arms"]:
            if a not in tb:
                continue
            d = tb[a]
            lines.append(
                f"| `{a}` | **{d['post_dp_utility_pct']:.2f}%** | **{d['crps_skill_pct']:+.2f}%** | "
                f"{d['mean_crps']:.2f} | {d['coverage_80_pct']:.1f}% | {d['brier_regime_shift']:.4f} | {d['mean_probes']:.1f} |"
            )

    if rep["paired_contrasts"]:
        lines.extend(["", "## 3. Paired Bootstrap Contrasts (`N` Stream-Seeds)", ""])
        for ck, cv in rep["paired_contrasts"].items():
            lines.append(f"- **`{ck}`**: **`{cv['mean']:+.2f}`** `95% CI [{cv['ci95'][0]:+.2f}, {cv['ci95'][1]:+.2f}]` (`n={cv['n']}`)")

    lines.extend(
        [
            "",
            "## 4. Per-Stream Breakdown (`Post-W1 DP Utility %` / `CRPS Skill %`)",
            "",
            "| Stream | " + " | ".join(f"`{a}`" for a in rep["arms"]) + " |",
            "|---|" + "|".join("---:" for _ in rep["arms"]) + "|",
        ]
    )
    for sk, smap in rep["by_stream_arm"].items():
        cells = []
        for a in rep["arms"]:
            if a in smap:
                cells.append(f"{smap[a]['post_dp_utility_pct']:.1f}% / `{smap[a]['crps_skill_pct']:+.1f}%`")
            else:
                cells.append("—")
        lines.append(f"| `{sk}` | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines) + "\n"


def run_v4_batch(
    *,
    run_id: str,
    main_model: str,
    qwen_model: str,
    streams: list[str],
    seeds: list[int],
    arms: list[str],
    workers: int,
    max_usd: float,
    allow_holdout: bool,
    results_root: Path,
    dotenv_path: Path | None,
) -> dict[str, Any]:
    ledger = CostLedger(results_root=results_root, run_id=run_id, phase="dev", max_usd=max_usd)
    main_client = MeteredLLMClient(
        model=main_model,
        ledger=ledger,
        dotenv_path=None if main_model == "mock" else dotenv_path,
        thinking_budget=0,
        temperature=0.0,
    )
    qwen_client: LocalHFMeteredClient | None = None
    if "qwen8b_drafter_cal" in arms:
        qwen_client = LocalHFMeteredClient(
            model="mock" if main_model == "mock" else qwen_model,
            ledger=ledger,
            temperature=0.35,
            sample_seed=42,
        )

    jobs = [(sk, sd, a) for sk in streams for sd in seeds for a in arms]
    total_units = max(1, len(jobs) * 36)
    done_units = 0
    lock = threading.Lock()

    def _tick(lbl: str) -> None:
        nonlocal done_units
        with lock:
            done_units += 1
            if done_units % 6 == 0 or done_units == total_units:
                ledger.update_progress(
                    completed_units=min(done_units, total_units),
                    total_units=total_units,
                    status="running",
                    current_label=lbl,
                    log_every=36,
                )

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fut_map = {
            pool.submit(
                run_single_arm_stream,
                stream_key=sk,
                seed=sd,
                arm=a,
                main_client=main_client,
                qwen_client=qwen_client,
                allow_holdout=allow_holdout,
                on_ep_done=lambda label=f"{sk}:s{sd}:{a}": _tick(label),
            ): (sk, sd, a)
            for (sk, sd, a) in jobs
        }
        for fut in as_completed(fut_map):
            rec = fut.result()
            records.append(rec)
            print(
                f"  [{rec['stream_key']} s{rec['seed']} | {rec['arm']:22s}] "
                f"PostDP={rec['post_dp_utility_pct']:5.1f}% | CRPS_Skill={rec['crps_skill_pct']:+6.1f}% "
                f"(CRPS={rec['mean_crps']:5.2f}, Cov80={rec['coverage_80_pct']:4.0f}%) | "
                f"Prb={rec['total_probes']:2d} | ${rec['usd']:.4f}",
                flush=True,
            )

    records.sort(key=lambda r: (str(r["stream_key"]), int(r["seed"]), list(arms).index(str(r["arm"]))))
    rep = summarize_v4_decoupling_report(
        run_id=run_id,
        main_model=main_model,
        qwen_model=qwen_model,
        arms=arms,
        records=records,
        total_usd=ledger.run_usd,
    )
    atomic_write_json(ledger.run_dir / "v4_decoupling_report.json", rep)
    (ledger.run_dir / "summary.md").write_text(render_v4_markdown(rep), encoding="utf-8")
    ledger.update_progress(
        completed_units=total_units,
        total_units=total_units,
        status="completed",
        current_label=f"completed {run_id}",
    )
    return rep


def aggregate_v4_runs(run_ids: list[str], out_run_id: str, results_root: Path) -> Path:
    all_records: list[dict[str, Any]] = []
    tot_usd = 0.0
    main_mdl = "gemini-3.8-flash"
    qwen_mdl = "Qwen/Qwen3-8B"
    arms: list[str] = list(DEFAULT_ARMS)

    for rid in run_ids:
        rpath = results_root / "runs" / rid / "v4_decoupling_report.json"
        d = json.loads(rpath.read_text(encoding="utf-8"))
        main_mdl = str(d.get("main_model", main_mdl))
        qwen_mdl = str(d.get("qwen_drafter_model", qwen_mdl))
        arms = list(d.get("arms", arms))
        tot_usd += float(d.get("total_run_usd", 0.0))
        all_records.extend(d.get("records", []))

    out_dir = results_root / "runs" / out_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = summarize_v4_decoupling_report(
        run_id=out_run_id,
        main_model=main_mdl,
        qwen_model=qwen_mdl,
        arms=arms,
        records=all_records,
        total_usd=tot_usd,
    )
    atomic_write_json(out_dir / "v4_decoupling_report.json", rep)
    md = render_v4_markdown(rep)
    out_md = out_dir / "summary.md"
    out_md.write_text(md, encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaDesk-v0.4 & Real Ken French Decoupling Benchmark Runner")
    parser.add_argument("--run-id", default="v4_decoupling_dev")
    parser.add_argument("--main-model", default="gemini-3.8-flash")
    parser.add_argument("--qwen-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--streams", default="v4_pullforward_trap,kf_dev_gfc_cycle")
    parser.add_argument("--seeds", default="801")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--allow-holdout", action="store_true")
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--aggregate-runs", default="")
    args = parser.parse_args()

    res_root = Path(args.results_root)
    if args.aggregate_runs:
        rids = [x.strip() for x in args.aggregate_runs.split(",") if x.strip()]
        out_md = aggregate_v4_runs(rids, args.run_id, res_root)
        print(out_md.read_text(encoding="utf-8"))
        return

    streams = [x.strip() for x in args.streams.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    try:
        rep = run_v4_batch(
            run_id=args.run_id,
            main_model=args.main_model,
            qwen_model=args.qwen_model,
            streams=streams,
            seeds=seeds,
            arms=arms,
            workers=args.workers,
            max_usd=args.max_usd,
            allow_holdout=args.allow_holdout,
            results_root=res_root,
            dotenv_path=ROOT / ".env",
        )
    except BudgetExceededError as exc:
        print(f"[BUDGET CIRCUIT BREAKER] {exc}", flush=True)
        sys.exit(2)

    print("\n" + render_v4_markdown(rep), flush=True)


if __name__ == "__main__":
    main()
