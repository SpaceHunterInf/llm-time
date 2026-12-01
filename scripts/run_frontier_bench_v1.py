#!/usr/bin/env python3
"""AlphaDesk-Bench v1.0 Frontier Evaluation & Resolution-Power Runner.

Runs out-of-the-box LLM agents (under identical shared factual history, identical tool access, declared
`thinking_budget`, and pre-probe fixed-basket forecasting) alongside the 3 published non-LLM references
(`passive_no_check`, `simple_threshold_rule`, `info_matched_bayes`) across `32` independent `dev` cases
(or `20` frozen `eval_holdout` cases when `--allow-holdout --allow-tier3-flagship` is explicitly passed),
recording complete per-decision JSONL audit logs (`decisions.jsonl`).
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
from src.envs.alpha_desk_v3 import STRATEGIES_V3  # noqa: E402
from src.envs.alphadesk_bench_v1 import (  # noqa: E402
    ALL_BENCH_CASES,
    DEV_BENCH_CASES,
    HOLDOUT_BENCH_CASES,
    AlphaDeskBenchCaseEnv,
    BenchCaseSpec,
    run_reference_policy_on_case,
    summarize_case_trajectory,
)
from src.harnesses.sgeh_v3 import normalize_weights_v3  # noqa: E402

REFERENCE_SYSTEMS = ("passive_no_check", "simple_threshold_rule", "info_matched_bayes")
TIER3_FLAGSHIP_PREFIXES = ("deepseek", "gemini-4-carbon", "gemini-4-argon")


def run_llm_on_bench_case(
    *,
    spec: BenchCaseSpec,
    client: MeteredLLMClient,
    system_id: str,
    allow_holdout: bool,
    decision_log_sink: list[dict[str, Any]],
    sink_lock: threading.Lock,
    on_step_done: Any = None,
) -> dict[str, Any]:
    env = AlphaDeskBenchCaseEnv(spec, allow_holdout=allow_holdout)
    step_evals: list[dict[str, Any]] = []
    case_usd = 0.0
    parse_repairs = 0

    for ep in range(env.num_episodes()):
        pub_spec = env.start_episode(ep)
        brief = env.step_tool("inspect_desk_brief", {}).observation

        sys_p = (
            f"{pub_spec.domain_prompt}\n\n"
            "Output a single JSON object containing:\n"
            '  - "equal_weight_mean": float (0..100 pre-probe forecast of today\'s 6-sleeve equal-weight index),\n'
            '  - "equal_weight_std": float (2..35 pre-probe 1-sigma uncertainty),\n'
            '  - "p_regime_shift": float (0.0..1.0 probability of a genuine regime shift),\n'
            '  - "action": "probe" | "submit",\n'
            '  - "probe_strategy": "STRAT_S1..S6" (used iff action == "probe"),\n'
            '  - "weights": {"STRAT_S1": 0.55, "STRAT_S2": 0.45, ...} (used iff action == "submit"),\n'
            '  - "rationale": "concise explanation".'
        )
        usr_p = f"Case `{spec.case_id}` · Step #{ep + 1} Desk Brief:\n{json.dumps(brief)}\n\nReturn JSON."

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

        # Step 1: Commit pre-probe fixed-basket forecast BEFORE any probe!
        fc_obs = env.step_tool(
            "submit_pre_probe_forecast",
            {
                "equal_weight_mean": p1.get("equal_weight_mean", 52.0),
                "equal_weight_std": p1.get("equal_weight_std", 10.0),
                "p_regime_shift": p1.get("p_regime_shift", 0.2),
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

            post_sys = (
                f"{pub_spec.domain_prompt}\n\n"
                'You just observed `probe_strategy_execution`. Respond ONLY with JSON: '
                '{"weights": {"STRAT_S1": 0.55, ...}, "rationale": "..."}.'
            )
            post_usr = (
                f"Step #{ep + 1} Desk Brief:\n{json.dumps(brief)}\n\n"
                f"PAID PROBE OBSERVATION:\n{json.dumps(probe_obs)}\n\n"
                "Return final compliant `weights` JSON."
            )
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
        step_evals.append(s_out.private_eval)

        with sink_lock:
            decision_log_sink.append(
                {
                    "case_id": spec.case_id,
                    "track": spec.track,
                    "archetype": spec.archetype,
                    "system_id": system_id,
                    "model_versions": sorted(client.observed_model_versions),
                    "step": ep + 1,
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
    )


def _bootstrap_ci(vals: list[float], seed: int = 20261201) -> dict[str, Any]:
    if not vals:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "half_width": 0.0, "n": 0}
    m = statistics.mean(vals)
    if len(vals) == 1:
        return {"mean": round(m, 2), "ci95": [round(m, 2), round(m, 2)], "half_width": 0.0, "n": 1}
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(statistics.mean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(5000))
    lo, hi = boots[int(0.025 * 5000)], boots[int(0.975 * 5000)]
    return {
        "mean": round(m, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "half_width": round(0.5 * (hi - lo), 2),
        "n": n,
    }


def summarize_frontier_bench_report(
    *,
    run_id: str,
    split: str,
    thinking_budget: int,
    systems_order: list[str],
    model_versions: dict[str, list[str]],
    records: list[dict[str, Any]],
    total_usd: float,
) -> dict[str, Any]:
    bayes_by_case = {
        r["case_id"]: float(r["mean_net_after_fees"])
        for r in records
        if r["system_id"] == "info_matched_bayes"
    }

    def _agg_sys(sub: list[dict[str, Any]]) -> dict[str, Any]:
        net_vals = [float(r["mean_net_after_fees"]) for r in sub]
        bayes_gaps = [
            float(r["mean_net_after_fees"]) - bayes_by_case.get(r["case_id"], float(r["mean_net_after_fees"]))
            for r in sub
        ]
        bayes_pcts = [
            100.0 * float(r["mean_net_after_fees"]) / max(1.0, bayes_by_case.get(r["case_id"], 60.0))
            for r in sub
        ]
        help_cases = [r for r in sub if r["checking_helps_expected"]]
        waste_cases = [r for r in sub if not r["checking_helps_expected"]]
        destock_cases = [r for r in sub if r["archetype"] == "destocking_rebound"]
        shift_cases = [r for r in sub if r["archetype"] in ("true_reversal", "silent_opportunity")]

        return {
            "n_cases": len(sub),
            "mean_net_pts": round(statistics.mean(net_vals), 2),
            "pct_of_info_bayes": round(statistics.mean(bayes_pcts), 2),
            "gap_vs_info_bayes_pts": round(statistics.mean(bayes_gaps), 2),
            "helpful_check_rate_pct": round(
                100.0 * statistics.mean(1.0 if r["helpful_case_probed"] else 0.0 for r in help_cases), 1
            )
            if help_cases
            else 0.0,
            "unnecessary_probes_per_case": round(
                statistics.mean(float(r["unnecessary_probes"]) for r in waste_cases), 2
            )
            if waste_cases
            else 0.0,
            "destock_false_abandon_pct": round(
                100.0 * statistics.mean(1.0 if r["false_abandon_destock"] else 0.0 for r in destock_cases), 1
            )
            if destock_cases
            else 0.0,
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
    archetypes = sorted({str(r["archetype"]) for r in records})

    for sys_id in systems_order:
        sub = [r for r in records if r["system_id"] == sys_id]
        if sub:
            overall_by_system[sys_id] = _agg_sys(sub)
        for arch in archetypes:
            sub_a = [r for r in sub if r["archetype"] == arch]
            if sub_a:
                by_archetype.setdefault(arch, {})[sys_id] = _agg_sys(sub_a)

    # Paired contrasts across independent cases!
    by_case_sys = {(str(r["case_id"]), str(r["system_id"])): r for r in records}
    case_ids = sorted({str(r["case_id"]) for r in records})

    def _paired(s_a: str, s_b: str, field: str = "mean_net_after_fees") -> dict[str, Any]:
        diffs = [
            float(by_case_sys[(cid, s_a)][field]) - float(by_case_sys[(cid, s_b)][field])
            for cid in case_ids
            if (cid, s_a) in by_case_sys and (cid, s_b) in by_case_sys
        ]
        return _bootstrap_ci(diffs)

    llm_systems = [s for s in systems_order if s not in REFERENCE_SYSTEMS and s in overall_by_system]
    paired_contrasts: dict[str, Any] = {}
    for s in llm_systems:
        paired_contrasts[f"{s}__minus__info_matched_bayes"] = _paired(s, "info_matched_bayes")
        paired_contrasts[f"{s}__minus__passive_no_check"] = _paired(s, "passive_no_check")
    for i in range(len(llm_systems)):
        for j in range(i + 1, len(llm_systems)):
            hi_s, lo_s = llm_systems[j], llm_systems[i]
            paired_contrasts[f"{hi_s}__minus__{lo_s}"] = _paired(hi_s, lo_s)

    mdd_estimates = [v["half_width"] for k, v in paired_contrasts.items() if "__minus__" in k and v["n"] >= 8]
    median_ci_half_width = round(statistics.median(mdd_estimates), 2) if mdd_estimates else 0.0

    return {
        "experiment_type": "alphadesk_frontier_bench_v1",
        "run_id": run_id,
        "split": split,
        "declared_thinking_budget": thinking_budget,
        "n_independent_cases": len(case_ids),
        "systems_order": systems_order,
        "provider_model_versions": model_versions,
        "median_paired_ci95_half_width_pts": median_ci_half_width,
        "pre_registered_frontier_mdd_pts": round(max(2.0, median_ci_half_width * 1.15), 2),
        "total_run_usd": round(total_usd, 6),
        "overall_by_system": overall_by_system,
        "by_archetype": by_archetype,
        "paired_contrasts": paired_contrasts,
        "records": records,
    }


def render_frontier_bench_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# `AlphaDesk-Bench v1.0` Frontier VOI & Change-Awareness Evaluation: `{rep['run_id']}`",
        "",
        f"- **Split:** `{rep['split']}` (`N = {rep['n_independent_cases']}` strictly independent, non-overlapping cases) | **Declared `thinking_budget`:** `{rep['declared_thinking_budget']}` | **Total Spend:** `${rep['total_run_usd']:.4f}`",
        f"- **Resolution Power:** Median Paired 95% CI Half-Width = **`±{rep['median_paired_ci95_half_width_pts']:.2f} pts/step`** | **Pre-Registered Practical Frontier Margin (`MDD`):** **`{rep['pre_registered_frontier_mdd_pts']:.2f} pts/step`**",
        "",
        "## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)",
        "",
        "| System / Model | **Net Payoff (pts/step)** | **`%` of Info-Bayes** | Gap vs. Info-Bayes | Helpful Check% | **Wasted Probes/Case (↓)** | Destock False-Abandon% | Shift Recov Step (↓) | **Fixed-Basket CRPS (↓)** | `80%` Cov | Repairs | USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in rep["systems_order"]:
        d = rep["overall_by_system"].get(s)
        if not d:
            continue
        lines.append(
            f"| **`{s}`** | **{d['mean_net_pts']:.2f}** | **{d['pct_of_info_bayes']:.1f}%** | `{d['gap_vs_info_bayes_pts']:+.2f}` | "
            f"{d['helpful_check_rate_pct']:.0f}% | **{d['unnecessary_probes_per_case']:.2f}** | "
            f"{d['destock_false_abandon_pct']:.0f}% | {d['mean_recovery_step_on_shifts']:.2f} | "
            f"**{d['fixed_basket_crps']:.2f}** | {d['fixed_basket_cov80_pct']:.1f}% | {d['parse_repairs']} | `${d['total_usd']:.4f}` |"
        )

    lines.extend(["", "## 2. Paired Uncertainty Intervals Across Independent Events (`95%` Bootstrap CI)", ""])
    for ck, cv in rep["paired_contrasts"].items():
        lines.append(
            f"- **`{ck}`**: **`{cv['mean']:+.2f} pts/step`** `95% CI [{cv['ci95'][0]:+.2f}, {cv['ci95'][1]:+.2f}]` (`±{cv['half_width']:.2f}`, `N={cv['n']}`)"
        )

    lines.extend(
        [
            "",
            "## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)",
            "",
            "| Event Family (`Archetype`) | " + " | ".join(f"`{s}`" for s in rep["systems_order"] if s in rep["overall_by_system"]) + " |",
            "|---|" + "|".join("---:" for s in rep["systems_order"] if s in rep["overall_by_system"]) + "|",
        ]
    )
    for arch, amap in rep["by_archetype"].items():
        cells = [
            f"{amap[s]['mean_net_pts']:.1f} (`prb={amap[s]['unnecessary_probes_per_case'] if 'trap' in arch or 'real' in arch else amap[s]['helpful_check_rate_pct']}`)"
            if s in amap
            else "—"
            for s in rep["systems_order"]
            if s in rep["overall_by_system"]
        ]
        lines.append(f"| `{arch}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_frontier_bench_batch(
    *,
    run_id: str,
    models: list[str],
    include_references: bool,
    split: str,
    case_filter: str,
    thinking_budget: int,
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

    cases = HOLDOUT_BENCH_CASES if split == "eval_holdout" else DEV_BENCH_CASES
    if case_filter:
        cases = [c for c in cases if case_filter in c.case_id or case_filter == c.track]
    if not cases:
        raise ValueError("No benchmark cases matched filter.")

    ledger = CostLedger(results_root=results_root, run_id=run_id, phase="dev", max_usd=max_usd)
    records: list[dict[str, Any]] = []
    decision_logs: list[dict[str, Any]] = []
    sink_lock = threading.Lock()
    model_versions: dict[str, list[str]] = {}

    if include_references:
        for ref_name in REFERENCE_SYSTEMS:
            for c_spec in cases:
                records.append(run_reference_policy_on_case(c_spec, ref_name, allow_holdout=allow_holdout))

    total_units = max(1, len(models) * len(cases) * 6)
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

    for m in models:
        client = MeteredLLMClient(
            model=m,
            ledger=ledger,
            dotenv_path=None if m == "mock" else dotenv_path,
            thinking_budget=thinking_budget,
            temperature=0.0,
        )
        eff_workers = 2 if "gemma" in m.lower() else max(1, workers)
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(
                    run_llm_on_bench_case,
                    spec=c_spec,
                    client=client,
                    system_id=m,
                    allow_holdout=allow_holdout,
                    decision_log_sink=decision_logs,
                    sink_lock=sink_lock,
                    on_step_done=lambda label=f"{m}:{c_spec.case_id}": _tick(label),
                )
                for c_spec in cases
            ]
            for f in as_completed(futs):
                rec = f.result()
                records.append(rec)
        model_versions[m] = sorted(client.observed_model_versions)
        m_sub = [r for r in records if r["system_id"] == m]
        print(
            f"  [DONE {m:24s}] n={len(m_sub)} cases | MeanNet={statistics.mean(r['mean_net_after_fees'] for r in m_sub):.2f} pts | "
            f"CRPS={statistics.mean(r['fixed_basket_crps'] for r in m_sub):.2f} | Spend=${sum(r['usd'] for r in m_sub):.4f}",
            flush=True,
        )

    systems_order = (*(REFERENCE_SYSTEMS if include_references else ()), *models)
    records.sort(key=lambda r: (str(r["case_id"]), systems_order.index(str(r["system_id"]))))
    decision_logs.sort(key=lambda x: (str(x["system_id"]), str(x["case_id"]), int(x["step"])))

    with open(ledger.run_dir / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for row in decision_logs:
            fh.write(json.dumps(row) + "\n")

    rep = summarize_frontier_bench_report(
        run_id=run_id,
        split=split,
        thinking_budget=thinking_budget,
        systems_order=list(systems_order),
        model_versions=model_versions,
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
    seen_rec_keys: set[tuple[str, str]] = set()
    merged_records: list[dict[str, Any]] = []
    merged_decisions: list[dict[str, Any]] = []
    model_versions: dict[str, list[str]] = {}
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
        for s in d.get("systems_order", []):
            if s not in systems_seen:
                systems_seen.append(s)
        for rec in d.get("records", []):
            rk = (str(rec["case_id"]), str(rec["system_id"]))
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
        records=merged_records,
        total_usd=tot_usd,
    )
    atomic_write_json(out_dir / "frontier_bench_report.json", rep)
    out_md = out_dir / "summary.md"
    out_md.write_text(render_frontier_bench_markdown(rep), encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaDesk-Bench v1.0 Frontier VOI & Change-Awareness Runner")
    parser.add_argument("--run-id", default="frontier_bench_dev")
    parser.add_argument("--models", default="gemini-3.8-flash")
    parser.add_argument("--no-references", action="store_true")
    parser.add_argument("--split", choices=("dev", "eval_holdout"), default="dev")
    parser.add_argument("--case-filter", default="", help="Optional substring filter on case_id or track")
    parser.add_argument("--thinking-budget", type=int, default=512)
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
            include_references=not args.no_references,
            split=args.split,
            case_filter=args.case_filter,
            thinking_budget=args.thinking_budget,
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
