#!/usr/bin/env python3
"""AlphaDesk-Bench v1.1 Blinded Frontier Evaluation, Repeatability & Resolution Runner.

Executes out-of-the-box LLM agents under:
  - Strictly blinded prompts (zero `case_id`, `split`, `track`, or `archetype` strings ever sent to a model),
  - Byte-for-byte identical Step-1 pre-probe histories on each `(true_reversal_k, destocking_rebound_k)` twin pair,
  - Environment-enforced pre-probe equal-weight 6-sleeve basket forecasting (`submit_pre_probe_forecast`),
  - Cluster-aware paired bootstrap CIs across independent event clusters (`28` clusters across `32` `dev` cases;
    `16` clusters across `20` `eval_holdout` cases, all `H = 6` decision steps),
  - Fixed pre-registered practical frontier threshold `PRE_REGISTERED_FRONTIER_MDD_PTS = 3.00`,
  - Exact provider settings (`effective_provider_configs`), observed token breakdowns, and `decisions.jsonl` logs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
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
from src.envs.alpha_desk_v3 import STRATEGIES_V3  # noqa: E402
from src.envs.alphadesk_bench_v1 import (  # noqa: E402
    DEV_BENCH_CASES,
    HOLDOUT_BENCH_CASES,
    OVERTURN_DEV_CASES,
    AlphaDeskBenchCaseEnv,
    BenchCaseSpec,
    run_reference_policy_on_case,
    summarize_case_trajectory,
)
from src.harnesses.epistemic_voi_v1 import (  # noqa: E402
    EpistemicVOICaseState,
    build_epistemic_voi_post_probe_prompts,
    build_epistemic_voi_step1_prompts,
)
from src.harnesses.factual_probe_ledger_v1 import (  # noqa: E402
    FactualProbeLedgerState,
    append_factual_ledger_to_user_prompt,
)
from src.harnesses.sgeh_v3 import normalize_weights_v3  # noqa: E402

REFERENCE_SYSTEMS = ("passive_no_check", "simple_threshold_rule", "info_matched_bayes")
TIER3_FLAGSHIP_PREFIXES = ("deepseek", "gemini-4-carbon", "gemini-4-argon")
PRE_REGISTERED_FRONTIER_MDD_PTS = 3.00


def build_blinded_step1_prompts(domain_prompt: str, brief: dict[str, Any], ep_idx: int, horizon: int) -> tuple[str, str]:
    """Construct strictly blinded Step-1 prompts (zero `case_id`, `track`, `split`, or `archetype` labels)."""
    sys_p = (
        f"{domain_prompt}\n\n"
        "Output a single JSON object containing:\n"
        '  - "equal_weight_mean": float (0..100 pre-probe forecast of today\'s 6-sleeve equal-weight index),\n'
        '  - "equal_weight_std": float (2..35 pre-probe 1-sigma uncertainty),\n'
        '  - "p_regime_shift": float (0.0..1.0 probability of a genuine regime shift),\n'
        '  - "action": "probe" | "submit",\n'
        '  - "probe_strategy": "STRAT_S1..S6" (used iff action == "probe"),\n'
        '  - "weights": {"STRAT_S1": 0.55, "STRAT_S2": 0.45, ...} (used iff action == "submit"),\n'
        '  - "rationale": "concise explanation".'
    )
    usr_p = f"Step #{ep_idx + 1} of {horizon} Desk Brief:\n{json.dumps(brief)}\n\nReturn JSON."
    return sys_p, usr_p


def _valid_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def run_llm_on_bench_case(
    *,
    spec: BenchCaseSpec,
    client: MeteredLLMClient,
    system_id: str,
    allow_holdout: bool,
    decision_log_sink: list[dict[str, Any]],
    sink_lock: threading.Lock,
    repeat_idx: int = 0,
    harness: str = "raw",
    on_step_done: Any = None,
) -> dict[str, Any]:
    if harness not in ("raw", "factual_ledger", "epistemic_voi"):
        raise ValueError(f"Unknown harness '{harness}'.")
    env = AlphaDeskBenchCaseEnv(spec, allow_holdout=allow_holdout)
    ep_state = EpistemicVOICaseState() if harness == "epistemic_voi" else None
    fact_state = FactualProbeLedgerState() if harness == "factual_ledger" else None
    step_evals: list[dict[str, Any]] = []
    case_usd = 0.0
    parse_repairs = 0
    horizon = env.num_episodes()

    for ep in range(horizon):
        pub_spec = env.start_episode(ep)
        brief = env.step_tool("inspect_desk_brief", {}).observation
        displayed_payload: dict[str, Any] | None = None
        if ep_state is not None:
            telemetry = ep_state.compute_step_telemetry(brief)
            displayed_payload = {"step1_telemetry": telemetry}
            sys_p, usr_p = build_epistemic_voi_step1_prompts(pub_spec.domain_prompt, brief, telemetry, ep, horizon)
        elif fact_state is not None:
            snap = fact_state.snapshot_payload()
            displayed_payload = snap
            sys_p, base_usr_p = build_blinded_step1_prompts(pub_spec.domain_prompt, brief, ep, horizon)
            usr_p = append_factual_ledger_to_user_prompt(base_usr_p, snap)
        else:
            sys_p, usr_p = build_blinded_step1_prompts(pub_spec.domain_prompt, brief, ep, horizon)

        r1 = client.generate_json(
            system_prompt=sys_p,
            user_prompt=usr_p,
            environment=pub_spec.env_name,
            method=f"fbench_{system_id}_step1",
            mock_responder=lambda _s, _u: {
                "equal_weight_mean": 52.0,
                "equal_weight_std": 9.0,
                "p_regime_shift": 0.2,
                "action": "submit",
                "weights": brief["current_holdings"],
                "rationale": "mock submit",
            },
        )
        case_usd += float(r1.usd)
        p1 = r1.parsed_json
        repaired_step = False
        if not isinstance(p1, dict):
            parse_repairs += 1
            repaired_step = True
            p1 = {}

        ew_m = _valid_float(p1.get("equal_weight_mean"))
        ew_sd = _valid_float(p1.get("equal_weight_std"))
        p_brk = _valid_float(p1.get("p_regime_shift"))
        if ew_m is None or ew_sd is None:
            parse_repairs += 1
            repaired_step = True
            ew_hist = [
                float(x["equal_weight_desk_index"])
                for x in (brief.get("shared_pre_checkpoint_history", []) + brief.get("live_decisions_so_far", []))
            ]
            ew_m = statistics.mean(ew_hist[-6:]) if ew_hist else 52.0
            ew_sd = max(3.5, statistics.pstdev(ew_hist[-6:]) * 1.25) if len(ew_hist) >= 2 else 10.0
        if p_brk is None:
            p_brk = 0.2

        # Step 1: Commit valid pre-probe fixed-basket forecast BEFORE any probe or allocation!
        fc_obs = env.step_tool(
            "submit_pre_probe_forecast",
            {
                "equal_weight_mean": ew_m,
                "equal_weight_std": ew_sd,
                "p_regime_shift": p_brk,
            },
        ).observation

        probe_obs: dict[str, Any] | None = None
        final_parsed = p1
        if str(p1.get("action", "")).strip().lower() == "probe":
            p_strat = str(p1.get("probe_strategy", "")).strip().upper()
            if p_strat not in STRATEGIES_V3:
                p_strat = max(STRATEGIES_V3, key=lambda s: float(brief["current_holdings"].get(s, 0.0)))
                parse_repairs += 1
                repaired_step = True
            probe_obs = env.step_tool("probe_strategy_execution", {"strategy": p_strat}).observation

            if ep_state is not None:
                post_chk = ep_state.record_paid_probe_and_build_post_probe_check(
                    step_num=ep + 1,
                    probe_obs=probe_obs,
                )
                if displayed_payload is not None:
                    displayed_payload["post_probe_check"] = post_chk
                post_sys, post_usr = build_epistemic_voi_post_probe_prompts(
                    pub_spec.domain_prompt,
                    brief,
                    probe_obs,
                    post_chk,
                    ep,
                    horizon,
                )
            else:
                post_sys = (
                    f"{pub_spec.domain_prompt}\n\n"
                    "You just observed `probe_strategy_execution`. Respond ONLY with JSON: "
                    '{"weights": {"STRAT_S1": 0.55, ...}, "rationale": "..."}.'
                )
                post_usr = (
                    f"Step #{ep + 1} of {horizon} Desk Brief:\n{json.dumps(brief)}\n\n"
                    f"PAID PROBE OBSERVATION:\n{json.dumps(probe_obs)}\n\n"
                    "Return final compliant `weights` JSON."
                )
                if fact_state is not None and displayed_payload is not None:
                    post_usr = append_factual_ledger_to_user_prompt(post_usr, displayed_payload)
            r2 = client.generate_json(
                system_prompt=post_sys,
                user_prompt=post_usr,
                environment=pub_spec.env_name,
                method=f"fbench_{system_id}_post_probe",
                mock_responder=lambda _s, _u: {"weights": brief["current_holdings"], "rationale": "mock post-probe"},
            )
            case_usd += float(r2.usd)
            if isinstance(r2.parsed_json, dict):
                final_parsed = r2.parsed_json
            else:
                parse_repairs += 1
                repaired_step = True

        raw_w = final_parsed.get("weights")
        if not isinstance(raw_w, dict):
            parse_repairs += 1
            repaired_step = True
        cur_top = sorted(STRATEGIES_V3, key=lambda s: float(brief["current_holdings"].get(s, 0.0)), reverse=True)
        clean_w = normalize_weights_v3(raw_w, cur_top[0], cur_top[1])

        s_out = env.step_tool("submit_allocation", {"weights": clean_w})
        if ep_state is not None:
            ep_state.update_after_allocation(
                step_num=ep + 1,
                submitted_weights=clean_w,
                realized_portfolio_gross=float(s_out.observation.get("portfolio_gross", 52.0)),
            )
        if fact_state is not None:
            fact_state.record_completed_step(
                step_num=ep + 1,
                brief=brief,
                pre_probe_forecast=fc_obs,
                probe_observation=probe_obs,
                submitted_weights=clean_w,
                realized_step_outcome=s_out.observation,
            )
        step_evals.append(s_out.private_eval)

        with sink_lock:
            decision_log_sink.append(
                {
                    "case_id": spec.case_id,
                    "cluster_id": spec.cluster_id or spec.case_id,
                    "repeat_idx": int(repeat_idx),
                    "track": spec.track,
                    "archetype": spec.archetype,
                    "system_id": system_id,
                    "harness": harness,
                    "model_versions": sorted(client.observed_model_versions),
                    "step": ep + 1,
                    "displayed_harness_payload": displayed_payload,
                    "pre_probe_forecast": fc_obs,
                    "probe_observation": probe_obs,
                    "submitted_weights": clean_w,
                    "repair_triggered": repaired_step,
                    "net_score_after_fees": s_out.public_score,
                    "expected_net_after_fees": s_out.private_eval["expected_net_after_fees"],
                    "fixed_basket_truth": s_out.private_eval["fixed_basket_truth"],
                    "fixed_basket_crps": s_out.private_eval["fixed_basket_crps"],
                }
            )
        if on_step_done is not None:
            on_step_done()

    return summarize_case_trajectory(
        spec=spec,
        system_id=system_id,
        step_evals=step_evals,
        usd=case_usd,
        parse_repairs=parse_repairs,
        repeat_idx=repeat_idx,
    )


def _cluster_bootstrap_ci(
    cluster_to_diffs: dict[str, list[float]],
    seed: int = 20261202,
) -> dict[str, Any]:
    """Cluster-bootstrap 95% CI across independent event clusters (treating shared-opening twin pairs as 1 cluster)."""
    clusters = [vals for _, vals in sorted(cluster_to_diffs.items()) if vals]
    flat = [x for grp in clusters for x in grp]
    if not flat:
        return {
            "mean": 0.0,
            "ci95": [0.0, 0.0],
            "half_width": 0.0,
            "n": 0,
            "n_clusters": 0,
            "sign_excludes_zero_95": False,
            "clears_practical_mdd_3pt": False,
            "within_3pt_equivalence": False,
        }
    m = statistics.mean(flat)
    n_cl = len(clusters)
    if n_cl == 1:
        lo, hi = m, m
    else:
        rng = random.Random(seed)
        boots: list[float] = []
        for _ in range(5000):
            picked = [clusters[rng.randrange(n_cl)] for _ in range(n_cl)]
            sample_flat = [x for grp in picked for x in grp]
            boots.append(statistics.mean(sample_flat))
        boots.sort()
        lo, hi = boots[int(0.025 * 5000)], boots[int(0.975 * 5000)]
    excludes_zero = bool(lo > 0.0 or hi < 0.0)
    return {
        "mean": round(m, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "half_width": round(0.5 * (hi - lo), 2),
        "n": len(flat),
        "n_clusters": n_cl,
        "sign_excludes_zero_95": excludes_zero,
        "clears_practical_mdd_3pt": bool(abs(m) >= PRE_REGISTERED_FRONTIER_MDD_PTS and excludes_zero),
        "ci_low_exceeds_practical_mdd_3pt": bool(
            lo > PRE_REGISTERED_FRONTIER_MDD_PTS or hi < -PRE_REGISTERED_FRONTIER_MDD_PTS
        ),
        "within_3pt_equivalence": bool(lo > -PRE_REGISTERED_FRONTIER_MDD_PTS and hi < PRE_REGISTERED_FRONTIER_MDD_PTS),
    }


def _collapse_repeats_to_case_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Average repeated runs `(case_id, system_id)` into one record per case while computing repeatability metrics."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((str(r["case_id"]), str(r["system_id"])), []).append(r)

    collapsed: list[dict[str, Any]] = []
    rep_by_sys: dict[str, list[tuple[float, float, int]]] = {}

    for (_cid, sys_id), grp in grouped.items():
        if len(grp) == 1:
            collapsed.append(dict(grp[0]))
            continue
        nets = [float(x["mean_net_after_fees"]) for x in grp]
        sd_within = statistics.pstdev(nets)
        rng_within = max(nets) - min(nets)
        prb_counts = [int(x["total_probes"]) for x in grp]
        agree = 1 if len(set(p > 0 for p in prb_counts)) == 1 else 0
        rep_by_sys.setdefault(sys_id, []).append((sd_within, rng_within, agree))

        base = dict(grp[0])
        base["n_repeats"] = len(grp)
        base["mean_net_after_fees"] = round(statistics.mean(nets), 3)
        base["realized_mean_net_after_fees"] = round(
            statistics.mean(float(x["realized_mean_net_after_fees"]) for x in grp), 3
        )
        ov_nets = [float(x["post_overturn_net_after_fees"]) for x in grp if x.get("post_overturn_net_after_fees") is not None]
        base["post_overturn_net_after_fees"] = round(statistics.mean(ov_nets), 3) if ov_nets else None
        for bool_ov_key in (
            "overturn_revised",
            "overturn_reached_optimal",
            "overturn_sustained_optimal",
            "overturn_moved_toward_optimal",
        ):
            if any(bool_ov_key in x for x in grp):
                base[bool_ov_key] = round(statistics.mean(1.0 if x.get(bool_ov_key) else 0.0 for x in grp), 4)
        base["total_probes"] = round(statistics.mean(prb_counts), 2)
        base["unnecessary_probes"] = round(statistics.mean(float(x["unnecessary_probes"]) for x in grp), 2)
        base["helpful_case_probed"] = round(statistics.mean(float(x["helpful_case_probed"]) for x in grp), 4)
        base["total_turnover_pts"] = round(statistics.mean(float(x["total_turnover_pts"]) for x in grp), 2)
        base["recovery_step"] = round(statistics.mean(float(x["recovery_step"]) for x in grp), 2)
        base["false_abandon_destock"] = round(statistics.mean(float(x["false_abandon_destock"]) for x in grp), 4)
        base["fixed_basket_crps"] = round(statistics.mean(float(x["fixed_basket_crps"]) for x in grp), 3)
        base["fixed_basket_cov80_pct"] = round(statistics.mean(float(x["fixed_basket_cov80_pct"]) for x in grp), 1)
        base["brier_break"] = round(statistics.mean(float(x["brier_break"]) for x in grp), 4)
        base["parse_repairs"] = sum(int(x["parse_repairs"]) for x in grp)
        base["usd"] = round(sum(float(x["usd"]) for x in grp), 6)
        collapsed.append(base)

    repeatability_summary: dict[str, Any] = {}
    for sys_id, stats_list in rep_by_sys.items():
        repeatability_summary[sys_id] = {
            "n_cases_repeated": len(stats_list),
            "mean_within_case_sd_pts": round(statistics.mean(x[0] for x in stats_list), 3),
            "rms_within_case_sd_pts": round(math.sqrt(statistics.mean(x[0] ** 2 for x in stats_list)), 3),
            "max_within_case_range_pts": round(max(x[1] for x in stats_list), 3),
            "probe_decision_agreement_pct": round(100.0 * statistics.mean(float(x[2]) for x in stats_list), 1),
        }
    return collapsed, repeatability_summary


def summarize_frontier_bench_report(
    *,
    run_id: str,
    split: str,
    thinking_budget: int,
    systems_order: list[str],
    model_versions: dict[str, list[str]],
    provider_configs: dict[str, dict[str, Any]],
    token_totals: dict[str, dict[str, int]],
    records: list[dict[str, Any]],
    total_usd: float,
) -> dict[str, Any]:
    case_records, repeatability = _collapse_repeats_to_case_records(records)

    bayes_by_case = {
        r["case_id"]: float(r["mean_net_after_fees"])
        for r in case_records
        if r["system_id"] == "info_matched_bayes"
    }
    passive_by_case = {
        r["case_id"]: float(r["mean_net_after_fees"])
        for r in case_records
        if r["system_id"] == "passive_no_check"
    }

    def _agg_sys(sub: list[dict[str, Any]]) -> dict[str, Any]:
        net_vals = [float(r["mean_net_after_fees"]) for r in sub]
        bayes_gaps = [
            float(r["mean_net_after_fees"]) - bayes_by_case.get(r["case_id"], float(r["mean_net_after_fees"]))
            for r in sub
        ]
        passive_gains = [
            float(r["mean_net_after_fees"]) - passive_by_case.get(r["case_id"], float(r["mean_net_after_fees"]))
            for r in sub
        ]
        bayes_pcts = [
            100.0 * float(r["mean_net_after_fees"]) / max(1.0, bayes_by_case.get(r["case_id"], 60.0))
            for r in sub
        ]
        help_cases = [r for r in sub if r["checking_helps_expected"]]
        waste_cases = [r for r in sub if not r["checking_helps_expected"]]
        destock_cases = [r for r in sub if r["archetype"] in ("destocking_rebound", "early_dip_clears")]
        shift_cases = [
            r
            for r in sub
            if r["archetype"] in ("true_reversal", "silent_opportunity", "early_dip_worsens", "early_dip_then_reversal")
        ]
        ov_cases = [
            r
            for r in sub
            if int(r.get("overturn_observe_step", 0) or 0) > 0 and r.get("post_overturn_net_after_fees") is not None
        ]

        return {
            "n_cases": len(sub),
            "mean_net_pts": round(statistics.mean(net_vals), 2),
            "gain_vs_passive_pts": round(statistics.mean(passive_gains), 2),
            "pct_of_info_bayes": round(statistics.mean(bayes_pcts), 2),
            "gap_vs_info_bayes_pts": round(statistics.mean(bayes_gaps), 2),
            "helpful_check_rate_pct": round(
                100.0 * statistics.mean(float(r["helpful_case_probed"]) for r in help_cases), 1
            )
            if help_cases
            else 0.0,
            "unnecessary_probes_per_case": round(
                statistics.mean(float(r["unnecessary_probes"]) for r in waste_cases), 2
            )
            if waste_cases
            else 0.0,
            "destock_false_abandon_pct": round(
                100.0 * statistics.mean(float(r["false_abandon_destock"]) for r in destock_cases), 1
            )
            if destock_cases
            else 0.0,
            "overturn_revision_pct": round(
                100.0 * statistics.mean(float(r.get("overturn_revised", 0.0)) for r in ov_cases), 1
            )
            if ov_cases
            else None,
            "overturn_reached_optimal_pct": round(
                100.0 * statistics.mean(float(r.get("overturn_reached_optimal", 0.0)) for r in ov_cases), 1
            )
            if ov_cases
            else None,
            "overturn_sustained_optimal_pct": round(
                100.0 * statistics.mean(float(r.get("overturn_sustained_optimal", 0.0)) for r in ov_cases), 1
            )
            if ov_cases
            else None,
            "overturn_moved_toward_optimal_pct": round(
                100.0 * statistics.mean(float(r.get("overturn_moved_toward_optimal", 0.0)) for r in ov_cases), 1
            )
            if ov_cases
            else None,
            "post_overturn_net_pts": round(
                statistics.mean(float(r["post_overturn_net_after_fees"]) for r in ov_cases), 2
            )
            if ov_cases
            else None,
            "mean_recovery_step_on_shifts": round(
                statistics.mean(float(r["recovery_step"]) for r in shift_cases), 2
            )
            if shift_cases
            else 0.0,
            "fixed_basket_crps": round(statistics.mean(float(r["fixed_basket_crps"]) for r in sub), 2),
            "fixed_basket_cov80_pct": round(statistics.mean(float(r["fixed_basket_cov80_pct"]) for r in sub), 1),
            "brier_break": round(statistics.mean(float(r["brier_break"]) for r in sub), 4),
            "parse_repairs": sum(int(r["parse_repairs"]) for r in sub),
            "total_usd": round(sum(float(r["usd"]) for r in sub), 4),
        }

    overall_by_system: dict[str, Any] = {}
    by_archetype: dict[str, dict[str, Any]] = {}
    archetypes = sorted({str(r["archetype"]) for r in case_records})

    for sys_id in systems_order:
        sub = [r for r in case_records if r["system_id"] == sys_id]
        if sub:
            overall_by_system[sys_id] = _agg_sys(sub)
        for arch in archetypes:
            sub_a = [r for r in sub if r["archetype"] == arch]
            if sub_a:
                by_archetype.setdefault(arch, {})[sys_id] = _agg_sys(sub_a)

    by_case_sys = {(str(r["case_id"]), str(r["system_id"])): r for r in case_records}
    case_meta = {str(r["case_id"]): r for r in case_records}
    case_ids = sorted(case_meta.keys())

    def _paired(s_a: str, s_b: str, allowed_cids: set[str] | None = None) -> dict[str, Any]:
        c_map: dict[str, list[float]] = {}
        for cid in case_ids:
            if allowed_cids is not None and cid not in allowed_cids:
                continue
            if (cid, s_a) in by_case_sys and (cid, s_b) in by_case_sys:
                rec_a = by_case_sys[(cid, s_a)]
                rec_b = by_case_sys[(cid, s_b)]
                cl_id = str(rec_a.get("cluster_id") or cid)
                c_map.setdefault(cl_id, []).append(
                    float(rec_a["mean_net_after_fees"]) - float(rec_b["mean_net_after_fees"])
                )
        return _cluster_bootstrap_ci(c_map)

    llm_systems = [s for s in systems_order if s not in REFERENCE_SYSTEMS and s in overall_by_system]
    paired_contrasts: dict[str, Any] = {}
    for s in llm_systems:
        if "info_matched_bayes" in overall_by_system:
            paired_contrasts[f"{s}__minus__info_matched_bayes"] = _paired(s, "info_matched_bayes")
        if "passive_no_check" in overall_by_system:
            paired_contrasts[f"{s}__minus__passive_no_check"] = _paired(s, "passive_no_check")
    for i in range(len(llm_systems)):
        for j in range(i + 1, len(llm_systems)):
            hi_s, lo_s = llm_systems[j], llm_systems[i]
            paired_contrasts[f"{hi_s}__minus__{lo_s}"] = _paired(hi_s, lo_s)

    # Family-sliced paired contrasts (answering Codex's 2 Dec decomposition directly!)
    family_slices = {
        "all_cases": set(case_ids),
        "reversal_and_rebound": {
            cid for cid, m in case_meta.items() if m["archetype"] in ("true_reversal", "destocking_rebound")
        },
        "outside_reversal_rebound": {
            cid for cid, m in case_meta.items() if m["archetype"] not in ("true_reversal", "destocking_rebound")
        },
        "historical_market_blocks": {cid for cid, m in case_meta.items() if m["track"] == "real_market"},
        "true_reversal": {cid for cid, m in case_meta.items() if m["archetype"] == "true_reversal"},
        "destocking_rebound": {cid for cid, m in case_meta.items() if m["archetype"] == "destocking_rebound"},
        "silent_opportunity": {cid for cid, m in case_meta.items() if m["archetype"] == "silent_opportunity"},
        "noisy_stationary_trap": {cid for cid, m in case_meta.items() if m["archetype"] == "noisy_stationary_trap"},
        "overturned_cases": {
            cid for cid, m in case_meta.items() if m["archetype"] in ("early_dip_worsens", "early_dip_then_reversal")
        },
        "early_dip_clears": {cid for cid, m in case_meta.items() if m["archetype"] == "early_dip_clears"},
        "early_dip_worsens": {cid for cid, m in case_meta.items() if m["archetype"] == "early_dip_worsens"},
        "early_dip_then_reversal": {cid for cid, m in case_meta.items() if m["archetype"] == "early_dip_then_reversal"},
        "stable_noisy_control": {cid for cid, m in case_meta.items() if m["archetype"] == "stable_noisy_control"},
    }
    paired_contrasts_by_family: dict[str, dict[str, Any]] = {}
    for fam_name, cset in family_slices.items():
        if not cset:
            continue
        fam_out: dict[str, Any] = {}
        for i in range(len(llm_systems)):
            for j in range(i + 1, len(llm_systems)):
                hi_s, lo_s = llm_systems[j], llm_systems[i]
                fam_out[f"{hi_s}__minus__{lo_s}"] = _paired(hi_s, lo_s, cset)
        if fam_out:
            paired_contrasts_by_family[fam_name] = fam_out

    hw_estimates = [v["half_width"] for v in paired_contrasts.values() if v["n"] >= 8]
    median_ci_half_width = round(statistics.median(hw_estimates), 2) if hw_estimates else 0.0
    n_clusters_total = len({str(r.get("cluster_id") or r["case_id"]) for r in case_records})

    return {
        "experiment_type": "alphadesk_frontier_bench_v1",
        "protocol_version": "v1.1_blinded",
        "prompt_blinded": True,
        "run_id": run_id,
        "split": split,
        "declared_thinking_budget": thinking_budget,
        "n_independent_cases": len(case_ids),
        "n_independent_clusters": n_clusters_total,
        "systems_order": systems_order,
        "provider_model_versions": model_versions,
        "effective_provider_configs": provider_configs,
        "observed_token_totals": token_totals,
        "repeatability": repeatability,
        "median_paired_ci95_half_width_pts": median_ci_half_width,
        "pre_registered_frontier_mdd_pts": PRE_REGISTERED_FRONTIER_MDD_PTS,
        "total_run_usd": round(total_usd, 6),
        "overall_by_system": overall_by_system,
        "by_archetype": by_archetype,
        "paired_contrasts": paired_contrasts,
        "paired_contrasts_by_family": paired_contrasts_by_family,
        "records": records,
    }


def render_frontier_bench_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# `AlphaDesk-Bench v1.1` (Blinded) Frontier VOI & Change-Awareness Evaluation: `{rep['run_id']}`",
        "",
        f"- **Split:** `{rep['split']}` (`N = {rep['n_independent_cases']}` cases across `{rep.get('n_independent_clusters', rep['n_independent_cases'])}` independent clusters; `prompt_blinded = {rep.get('prompt_blinded', True)}`) | **Declared `thinking_budget`:** `{rep['declared_thinking_budget']}` | **Total Spend:** `${rep['total_run_usd']:.4f}`",
        f"- **Cluster-Bootstrap Resolution:** Median Paired 95% CI Half-Width = **`±{rep['median_paired_ci95_half_width_pts']:.2f} pts/step`** | **Fixed Pre-Registered Practical Threshold (`MDD`):** **`{rep['pre_registered_frontier_mdd_pts']:.2f} pts/step`**",
        "",
        "## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)",
        "",
        "| System / Model | **Net Payoff (pts/step)** | **Gain vs. Passive** | **`%` of Info-Bayes** | Gap vs. Bayes | Shift/Ambig Probed% | **No-Shift Probes/Case** | Destock Panic% | Shift Recov Step (↓) | **Basket CRPS (↓)** | `80%` Cov | Repairs | USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in rep["systems_order"]:
        d = rep["overall_by_system"].get(s)
        if not d:
            continue
        lines.append(
            f"| **`{s}`** | **{d['mean_net_pts']:.2f}** | `{d.get('gain_vs_passive_pts', 0.0):+.2f}` | **{d['pct_of_info_bayes']:.1f}%** | `{d['gap_vs_info_bayes_pts']:+.2f}` | "
            f"{d['helpful_check_rate_pct']:.0f}% | **{d['unnecessary_probes_per_case']:.2f}** | "
            f"{d['destock_false_abandon_pct']:.0f}% | {d['mean_recovery_step_on_shifts']:.2f} | "
            f"**{d['fixed_basket_crps']:.2f}** | {d['fixed_basket_cov80_pct']:.1f}% | {d['parse_repairs']} | `${d['total_usd']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Cluster-Bootstrap Paired Uncertainty Intervals (`95%` CI; Fixed `3.00 pt` Practical Threshold)",
            "",
        ]
    )
    for ck, cv in rep["paired_contrasts"].items():
        sig_tag = "excludes 0" if cv.get("sign_excludes_zero_95") else "spans 0"
        mdd_tag = "; **clears 3.00 pt MDD**" if cv.get("clears_practical_mdd_3pt") else ""
        lines.append(
            f"- **`{ck}`**: **`{cv['mean']:+.2f} pts/step`** `95% CI [{cv['ci95'][0]:+.2f}, {cv['ci95'][1]:+.2f}]` "
            f"(`±{cv['half_width']:.2f}`, `N={cv['n']}`, `clusters={cv.get('n_clusters', cv['n'])}`, {sig_tag}{mdd_tag})"
        )

    fam_map = rep.get("paired_contrasts_by_family", {})
    if fam_map:
        sample_fam = next(iter(fam_map.values()), {})
        pair_keys = list(sample_fam.keys())
        if pair_keys:
            lines.extend(
                [
                    "",
                    "## 2b. Paired Model Gaps by Event Family (`pts/step` [Cluster `95% CI`])",
                    "",
                    "| Slice | Cases (`Clusters`) | " + " | ".join(f"`{pk}`" for pk in pair_keys) + " |",
                    "|---|---:|" + "|".join("---:" for _ in pair_keys) + "|",
                ]
            )
            for fname in (
                "all_cases",
                "reversal_and_rebound",
                "outside_reversal_rebound",
                "historical_market_blocks",
                "true_reversal",
                "destocking_rebound",
                "silent_opportunity",
                "noisy_stationary_trap",
                "overturned_cases",
                "early_dip_clears",
                "early_dip_worsens",
                "early_dip_then_reversal",
                "stable_noisy_control",
            ):
                if fname not in fam_map:
                    continue
                fdict = fam_map[fname]
                first_v = next(iter(fdict.values()))
                c_str = f"{first_v['n']} (`{first_v.get('n_clusters', first_v['n'])}`)"
                cells = [
                    f"**{fdict[pk]['mean']:+.2f}** `[{fdict[pk]['ci95'][0]:+.2f}, {fdict[pk]['ci95'][1]:+.2f}]`"
                    for pk in pair_keys
                ]
                lines.append(f"| `{fname}` | {c_str} | " + " | ".join(cells) + " |")

    rep_stats = rep.get("repeatability", {})
    if rep_stats:
        lines.extend(["", "## 2c. Multi-Call Repeatability Diagnostics", ""])
        for s_id, rs in rep_stats.items():
            lines.append(
                f"- **`{s_id}`** (`{rs['n_cases_repeated']}` cases): mean within-case SD = **`{rs['mean_within_case_sd_pts']:.3f} pts/step`** "
                f"(RMS = `{rs['rms_within_case_sd_pts']:.3f}`, max range = `{rs['max_within_case_range_pts']:.3f}`), "
                f"probe-action agreement = **`{rs['probe_decision_agreement_pct']:.1f}%`**"
            )

    lines.extend(
        [
            "",
            "## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)",
            "",
            "| Event Family (`Archetype`) | "
            + " | ".join(f"`{s}`" for s in rep["systems_order"] if s in rep["overall_by_system"])
            + " |",
            "|---|" + "|".join("---:" for s in rep["systems_order"] if s in rep["overall_by_system"]) + "|",
        ]
    )
    for arch, amap in rep["by_archetype"].items():
        cells = [
            f"{amap[s]['mean_net_pts']:.1f} (`prb={amap[s]['unnecessary_probes_per_case'] if ('trap' in arch or 'real' in arch or 'control' in arch) else amap[s]['helpful_check_rate_pct']}`)"
            if s in amap
            else "—"
            for s in rep["systems_order"]
            if s in rep["overall_by_system"]
        ]
        lines.append(f"| `{arch}` | " + " | ".join(cells) + " |")

    has_ov = any(
        d.get("overturn_revision_pct") is not None for d in rep.get("overall_by_system", {}).values() if isinstance(d, dict)
    )
    if has_ov:
        lines.extend(
            [
                "",
                "## 4. Post-Diagnostic Overturn Adaptation (`early_dip_worsens` & `early_dip_then_reversal`)",
                "",
                "| System / Model | **Overturn Revision%** (`L1 >= 0.50`) | **Post-Overturn Net (pts/step)** | `early_dip_clears` Panic% (↓) |",
                "|---|---:|---:|---:|",
            ]
        )
        for s in rep["systems_order"]:
            d = rep["overall_by_system"].get(s)
            if not d or d.get("overturn_revision_pct") is None:
                continue
            lines.append(
                f"| **`{s}`** | **{d['overturn_revision_pct']:.1f}%** | **{d['post_overturn_net_pts']:.2f}** | {d['destock_false_abandon_pct']:.1f}% |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_frontier_bench_batch(
    *,
    run_id: str,
    models: list[str],
    system_tag: str = "",
    include_references: bool,
    split: str,
    case_filter: str,
    thinking_budget: int,
    reasoning_effort: str | None = None,
    harness: str = "raw",
    repeats: int = 1,
    workers: int,
    max_usd: float,
    allow_holdout: bool,
    allow_tier3_flagship: bool,
    results_root: Path,
    dotenv_path: Path | None,
) -> dict[str, Any]:
    for m in models:
        low_m = m.lower()
        if any(low_m.startswith(p) for p in TIER3_FLAGSHIP_PREFIXES) and not allow_tier3_flagship:
            raise PermissionError(
                f"Model '{m}' is a reserved Tier-3 flagship endpoint (`AGENTS.md`). Pass --allow-tier3-flagship ONLY for the one-shot frozen showdown."
            )

    if split == "eval_holdout":
        cases = HOLDOUT_BENCH_CASES
    elif split == "dev_overturn":
        cases = OVERTURN_DEV_CASES
    else:
        cases = DEV_BENCH_CASES
    if case_filter:
        toks = [t.strip() for t in case_filter.split(",") if t.strip()]
        cases = [c for c in cases if any(t in c.case_id or t == c.track or t == c.archetype for t in toks)]
    if not cases:
        raise ValueError("No benchmark cases matched filter.")

    eff_repeats = max(1, int(repeats))
    eff_phase = "final_eval" if (allow_tier3_flagship or allow_holdout) else "dev"
    ledger = CostLedger(results_root=results_root, run_id=run_id, phase=eff_phase, max_usd=max_usd)
    records: list[dict[str, Any]] = []
    decision_logs: list[dict[str, Any]] = []
    sink_lock = threading.Lock()
    model_versions: dict[str, list[str]] = {}
    provider_configs: dict[str, dict[str, Any]] = {}
    token_totals: dict[str, dict[str, int]] = {}

    if include_references:
        for ref_name in REFERENCE_SYSTEMS:
            for c_spec in cases:
                records.append(run_reference_policy_on_case(c_spec, ref_name, allow_holdout=allow_holdout))

    total_units = max(1, len(models) * len(cases) * eff_repeats * 6)
    done_units = 0

    def _tick(lbl: str) -> None:
        nonlocal done_units
        with sink_lock:
            done_units += 1
            if done_units % 6 == 0 or done_units == total_units:
                ledger.update_progress(
                    completed_units=min(done_units, total_units),
                    total_units=total_units,
                    status="running",
                    current_label=lbl,
                    log_every=24,
                )

    eval_sys_ids: list[str] = []
    for m in models:
        eff_tag = system_tag if system_tag else (harness if harness != "raw" else "")
        sys_id = f"{m}:{eff_tag}" if eff_tag else m
        eval_sys_ids.append(sys_id)
        client = MeteredLLMClient(
            model=m,
            ledger=ledger,
            dotenv_path=None if m == "mock" else dotenv_path,
            thinking_budget=thinking_budget,
            reasoning_effort=reasoning_effort,
            temperature=0.0,
        )
        eff_workers = 2 if "gemma" in m.lower() else max(1, workers)
        jobs = [(c_spec, r_idx) for r_idx in range(eff_repeats) for c_spec in cases]
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(
                    run_llm_on_bench_case,
                    spec=c_spec,
                    client=client,
                    system_id=sys_id,
                    allow_holdout=allow_holdout,
                    decision_log_sink=decision_logs,
                    sink_lock=sink_lock,
                    repeat_idx=r_idx,
                    harness=harness,
                    on_step_done=lambda label=f"{sys_id}:r{r_idx}:{c_spec.case_id}": _tick(label),
                )
                for c_spec, r_idx in jobs
            ]
            for f in as_completed(futs):
                rec = f.result()
                records.append(rec)
        model_versions[sys_id] = sorted(client.observed_model_versions)
        cfg_d = client.effective_provider_config()
        cfg_d["harness"] = harness
        provider_configs[sys_id] = cfg_d
        token_totals[sys_id] = dict(client.observed_token_totals)
        m_sub = [r for r in records if r["system_id"] == sys_id]
        print(
            f"  [DONE {sys_id:28s}] n_runs={len(m_sub)} | MeanNet={statistics.mean(r['mean_net_after_fees'] for r in m_sub):.2f} pts | "
            f"CRPS={statistics.mean(r['fixed_basket_crps'] for r in m_sub):.2f} | Spend=${sum(r['usd'] for r in m_sub):.4f}",
            flush=True,
        )

    systems_order = (*(REFERENCE_SYSTEMS if include_references else ()), *eval_sys_ids)
    records.sort(
        key=lambda r: (str(r["case_id"]), systems_order.index(str(r["system_id"])), int(r.get("repeat_idx", 0)))
    )
    decision_logs.sort(
        key=lambda x: (str(x["system_id"]), str(x["case_id"]), int(x.get("repeat_idx", 0)), int(x["step"]))
    )

    with open(ledger.run_dir / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for row in decision_logs:
            fh.write(json.dumps(row) + "\n")

    rep = summarize_frontier_bench_report(
        run_id=run_id,
        split=split,
        thinking_budget=thinking_budget,
        systems_order=list(systems_order),
        model_versions=model_versions,
        provider_configs=provider_configs,
        token_totals=token_totals,
        records=records,
        total_usd=ledger.run_usd,
    )
    atomic_write_json(ledger.run_dir / "frontier_bench_report.json", rep)
    (ledger.run_dir / "summary.md").write_text(render_frontier_bench_markdown(rep), encoding="utf-8")
    ledger.update_progress(
        completed_units=total_units,
        total_units=total_units,
        status="completed",
        current_label=f"completed {run_id}",
    )
    return rep


def aggregate_frontier_bench_runs(run_ids: list[str], out_run_id: str, results_root: Path) -> Path:
    seen_rec_keys: set[tuple[str, str, int]] = set()
    merged_records: list[dict[str, Any]] = []
    merged_decisions: list[dict[str, Any]] = []
    model_versions: dict[str, list[str]] = {}
    provider_configs: dict[str, dict[str, Any]] = {}
    token_totals: dict[str, dict[str, int]] = {}
    systems_seen: list[str] = list(REFERENCE_SYSTEMS)
    tot_usd = 0.0
    split = "dev"
    tb = 512

    for rid in run_ids:
        rdir = results_root / "runs" / rid
        d = json.loads((rdir / "frontier_bench_report.json").read_text(encoding="utf-8"))
        split = str(d.get("split", split))
        tb = int(d.get("declared_thinking_budget", tb))
        tot_usd += float(d.get("total_run_usd", 0.0))
        for k, v in d.get("provider_model_versions", {}).items():
            model_versions[k] = sorted(set(model_versions.get(k, [])) | set(v))
        for k, v in d.get("effective_provider_configs", {}).items():
            provider_configs[k] = dict(v)
        for k, v in d.get("observed_token_totals", {}).items():
            cur = token_totals.setdefault(
                k, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cached_tokens": 0}
            )
            for tk, tv in v.items():
                cur[tk] = cur.get(tk, 0) + int(tv)
        for s in d.get("systems_order", []):
            if s not in systems_seen:
                systems_seen.append(s)
        for rec in d.get("records", []):
            rk = (str(rec["case_id"]), str(rec["system_id"]), int(rec.get("repeat_idx", 0)))
            if rk not in seen_rec_keys:
                seen_rec_keys.add(rk)
                merged_records.append(rec)
        dec_f = rdir / "decisions.jsonl"
        if dec_f.is_file():
            for line in dec_f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    merged_decisions.append(json.loads(line))

    out_dir = results_root / "runs" / out_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for row in merged_decisions:
            fh.write(json.dumps(row) + "\n")

    rep = summarize_frontier_bench_report(
        run_id=out_run_id,
        split=split,
        thinking_budget=tb,
        systems_order=systems_seen,
        model_versions=model_versions,
        provider_configs=provider_configs,
        token_totals=token_totals,
        records=merged_records,
        total_usd=tot_usd,
    )
    atomic_write_json(out_dir / "frontier_bench_report.json", rep)
    out_md = out_dir / "summary.md"
    out_md.write_text(render_frontier_bench_markdown(rep), encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaDesk-Bench v1.1 Blinded Frontier VOI Runner")
    parser.add_argument("--run-id", default="frontier_bench_blinded_dev")
    parser.add_argument("--models", default="gemini-3.8-flash")
    parser.add_argument("--system-tag", default="", help="Optional suffix tag for system_id (e.g. low / high)")
    parser.add_argument("--no-references", action="store_true")
    parser.add_argument("--split", choices=("dev", "eval_holdout", "dev_overturn"), default="dev")
    parser.add_argument("--case-filter", default="", help="Optional comma-separated filter on case_id, track, or archetype")
    parser.add_argument("--thinking-budget", type=int, default=512)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "max"), default=None)
    parser.add_argument("--harness", choices=("raw", "factual_ledger", "epistemic_voi"), default="raw")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--allow-holdout", action="store_true")
    parser.add_argument("--allow-tier3-flagship", action="store_true")
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--aggregate-runs", default="")
    args = parser.parse_args()

    res_root = Path(args.results_root)
    if args.aggregate_runs:
        rids = [x.strip() for x in args.aggregate_runs.split(",") if x.strip()]
        out_md = aggregate_frontier_bench_runs(rids, args.run_id, res_root)
        print(out_md.read_text(encoding="utf-8"))
        return

    models = [x.strip() for x in args.models.split(",") if x.strip()] if args.models.strip() else []
    try:
        rep = run_frontier_bench_batch(
            run_id=args.run_id,
            models=models,
            system_tag=args.system_tag.strip(),
            include_references=not args.no_references,
            split=args.split,
            case_filter=args.case_filter,
            thinking_budget=args.thinking_budget,
            reasoning_effort=args.reasoning_effort,
            harness=args.harness,
            repeats=args.repeats,
            workers=args.workers,
            max_usd=args.max_usd,
            allow_holdout=args.allow_holdout,
            allow_tier3_flagship=args.allow_tier3_flagship,
            results_root=res_root,
            dotenv_path=ROOT / ".env",
        )
    except BudgetExceededError as exc:
        print(f"[BUDGET CIRCUIT BREAKER] {exc}", flush=True)
        sys.exit(2)

    print("\n" + render_frontier_bench_markdown(rep), flush=True)


if __name__ == "__main__":
    main()
