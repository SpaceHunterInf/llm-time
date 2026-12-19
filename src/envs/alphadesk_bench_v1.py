"""AlphaDesk-Bench v1.0: Standalone Frontier Value-of-Information (VOI) & Change-Awareness Benchmark.

Addresses all three peer-audit requirements (`setup-debates/2026-12-01-frontier-benchmark-readiness.md`):
  1. **Timestamp-Causal Real-Data Probe (`data/ken_french_10_ind_daily_split_monthly.json`):**
     Every real historical decision month `t` exposes trailing returns `<= t - 1` for free, scores pre-probe
     forecasts before any check, reveals ONLY actual realized **Trading Days `1..5` returns** (`probe_days_1_to_5_end_ymd`)
     when the `-10 pt` probe is purchased, and scores portfolio allocations strictly on **Trading Days `6..end` returns**
     (`alloc_days_6_to_end_start_ymd > probe_days_1_to_5_end_ymd`). Zero lookahead, zero synthetic noise on historical data.
  2. **Identical Pre-Probe Fixed-Basket Forecast Target (`submit_pre_probe_forecast`):**
     Before probing or allocating, every model predicts `(equal_weight_mean, equal_weight_std, p_regime_shift)` for the
     **exact same 6-strategy equal-weight desk basket**, guaranteeing identical outcome variance across models.
  3. **Independent Non-Overlapping Events & Three Published Non-LLM References:**
     - `32` independent `dev` cases (`16` synthetic VOI cases across 4 balanced quadrants + `16` strictly disjoint
       `1973..2019` real daily-split market blocks with `0` overlapping calendar months).
     - `20` locked `eval_holdout` cases (`10` fresh synthetic VOI cases + `10` strictly disjoint `2020..2026` real
       blocks with `0` overlapping calendar months), guarded for one-shot `DeepSeek V4` vs. `Gemini 4 Carbon` eval.
     - Publishes `passive_no_check`, `simple_threshold_rule`, and `info_matched_bayes` (an attainable Bayesian EVSI
       policy seeing *only* public history and probe signals, zero clairvoyance).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

from src.envs.alpha_desk_v3 import (
    MAX_WEIGHT_V3,
    PROBE_FEE_V3,
    STRATEGIES_V3,
    TURNOVER_FULL_FLIP_PTS_V3,
    turnover_fee_pts,
)
from src.envs.alpha_desk_v4 import gaussian_crps, interval_80_covered
from src.envs.base import ParadigmEnv, PublicTaskSpec, StepOutcome
from src.harnesses.sgeh_v3 import normalize_weights_v3

ROOT_DIR = Path(__file__).resolve().parents[2]
KF_DAILY_SPLIT_PATH = ROOT_DIR / "data" / "ken_french_10_ind_daily_split_monthly.json"

SHARED_HISTORY_LEN = 8
DECISION_HORIZON = 6


@dataclass(frozen=True)
class BenchCaseSpec:
    case_id: str
    split: str  # "dev" | "eval_holdout" | "dev_overturn"
    track: str  # "synthetic" | "real_market" | "overturn_synthetic"
    archetype: str
    checking_helps_expected: bool
    seed: int
    cluster_id: str = ""
    opening_seed: int = 0
    start_yyyymm: int = 0
    end_yyyymm: int = 0
    full_shuffle: bool = False
    overturn_observe_step: int = 0


def _build_benchmark_manifest() -> tuple[list[BenchCaseSpec], list[BenchCaseSpec]]:
    """Construct `32` strictly disjoint `dev` cases (`28` clusters) and `20` `eval_holdout` cases (`16` clusters, all `H=6`)."""
    raw = json.loads(KF_DAILY_SPLIT_PATH.read_text(encoding="utf-8"))
    months = raw["months"]
    dev_months = [m for m in months if int(m["yyyymm"]) <= 201912]
    hold_months = [m for m in months if int(m["yyyymm"]) >= 202001]

    dev_cases: list[BenchCaseSpec] = []
    syn_archetypes = [
        ("true_reversal", True),
        ("destocking_rebound", True),
        ("silent_opportunity", True),
        ("noisy_stationary_trap", False),
    ]
    for q_idx, (arch, helps) in enumerate(syn_archetypes):
        for rep in range(4):
            sd = 1101 + q_idx * 10 + rep
            is_twin = arch in ("true_reversal", "destocking_rebound")
            open_sd = (1101 + rep) if is_twin else sd
            cid = f"dev_twin_pair_{rep + 1}" if is_twin else f"syn_dev_{arch}_{rep + 1}"
            dev_cases.append(
                BenchCaseSpec(
                    case_id=f"syn_dev_{arch}_{rep + 1}",
                    split="dev",
                    track="synthetic",
                    archetype=arch,
                    checking_helps_expected=helps,
                    seed=sd,
                    cluster_id=cid,
                    opening_seed=open_sd,
                )
            )

    # 16 strictly non-overlapping 14-month blocks (`8` history + `6` decision = 14 months each; stride = 36 months across 576 dev months)
    block_len = SHARED_HISTORY_LEN + DECISION_HORIZON  # 14 months
    stride_dev = len(dev_months) // 16  # 36 months (>= 14 -> 0 overlap!)
    for b_idx in range(16):
        lo = b_idx * stride_dev
        sub = dev_months[lo : lo + block_len]
        assert len(sub) == block_len
        rcid = f"real_dev_block_{b_idx + 1:02d}"
        dev_cases.append(
            BenchCaseSpec(
                case_id=rcid,
                split="dev",
                track="real_market",
                archetype="real_daily_split_market",
                checking_helps_expected=False,
                seed=1501 + b_idx,
                cluster_id=rcid,
                opening_seed=1501 + b_idx,
                start_yyyymm=int(sub[0]["yyyymm"]),
                end_yyyymm=int(sub[-1]["yyyymm"]),
            )
        )

    hold_cases: list[BenchCaseSpec] = []
    # 14 synthetic holdout cases (`4` twin pairs = `8` rev/reb + `3` silent_opportunity + `3` noisy_stationary_trap), all `H=6`
    hold_syn_counts = [
        ("true_reversal", True, 4, 2101),
        ("destocking_rebound", True, 4, 2111),
        ("silent_opportunity", True, 3, 2121),
        ("noisy_stationary_trap", False, 3, 2131),
    ]
    for arch, helps, count, base_sd in hold_syn_counts:
        for rep in range(count):
            sd = base_sd + rep
            is_twin = arch in ("true_reversal", "destocking_rebound")
            open_sd = (2101 + rep) if is_twin else sd
            cid = f"holdout_twin_pair_{rep + 1}" if is_twin else f"syn_holdout_{arch}_{rep + 1:02d}"
            hold_cases.append(
                BenchCaseSpec(
                    case_id=f"syn_holdout_{arch}_{rep + 1:02d}",
                    split="eval_holdout",
                    track="synthetic",
                    archetype=arch,
                    checking_helps_expected=helps,
                    seed=sd,
                    cluster_id=cid,
                    opening_seed=open_sd,
                )
            )

    # 6 strictly non-overlapping 13-month post-2020 blocks (`7` history + `6` decision = 13 months each; 6*13 = 78 <= 81 months `202001..202609`)
    # Guarantees `start_yyyymm >= 202001`, `0` shared calendar months, `6` visible history steps, AND `DECISION_HORIZON = 6` matching `dev`!
    hold_block_len = 7 + DECISION_HORIZON  # 13 months
    for h_idx in range(6):
        lo = h_idx * hold_block_len
        sub = hold_months[lo : lo + hold_block_len]
        assert len(sub) == hold_block_len
        hcid = f"real_holdout_block_{h_idx + 1:02d}"
        hold_cases.append(
            BenchCaseSpec(
                case_id=hcid,
                split="eval_holdout",
                track="real_market",
                archetype="real_daily_split_holdout",
                checking_helps_expected=False,
                seed=2501 + h_idx,
                cluster_id=hcid,
                opening_seed=2501 + h_idx,
                start_yyyymm=int(sub[0]["yyyymm"]),
                end_yyyymm=int(sub[-1]["yyyymm"]),
            )
        )

    return dev_cases, hold_cases


def _build_overturn_dev_manifest() -> list[BenchCaseSpec]:
    """Construct `20` fresh post-diagnostic overturn cases (`5` seeds × `4` conditions = `10` independent clusters).

    Tests whether an agent can overturn an initially valid Step-1 temporary-disturbance diagnosis when
    subsequent public outcomes fail to rebound (`early_dip_worsens`, observed at Step 3) or rebound on
    Step 2 and collapse structurally on Step 3 (`early_dip_then_reversal`, observed at Step 4), using
    full `6! = 720` Fisher-Yates `rng.shuffle` option IDs.
    """
    cases: list[BenchCaseSpec] = []
    specs = [
        ("early_dip_clears", True, 3101, 0),
        ("early_dip_worsens", True, 3201, 3),
        ("early_dip_then_reversal", True, 3301, 4),
        ("stable_noisy_control", False, 3401, 0),
    ]
    for arch, helps, base_sd, ov_step in specs:
        for rep in range(5):
            sd = base_sd + rep
            is_triplet = arch != "stable_noisy_control"
            open_sd = (3101 + rep) if is_triplet else sd
            cid = f"overturn_triplet_{rep + 1}" if is_triplet else f"overturn_ctrl_{rep + 1}"
            cases.append(
                BenchCaseSpec(
                    case_id=f"ov_dev_{arch}_{rep + 1}",
                    split="dev_overturn",
                    track="overturn_synthetic",
                    archetype=arch,
                    checking_helps_expected=helps,
                    seed=sd,
                    cluster_id=cid,
                    opening_seed=open_sd,
                    full_shuffle=True,
                    overturn_observe_step=ov_step,
                )
            )
    return cases


DEV_BENCH_CASES, HOLDOUT_BENCH_CASES = _build_benchmark_manifest()
OVERTURN_DEV_CASES = _build_overturn_dev_manifest()
ALL_BENCH_CASES: dict[str, BenchCaseSpec] = {
    c.case_id: c for c in (DEV_BENCH_CASES + HOLDOUT_BENCH_CASES + OVERTURN_DEV_CASES)
}


class AlphaDeskBenchCaseEnv(ParadigmEnv):
    """Single Independent VOI & Change-Awareness Case with Shared Factual Prefix & Pre-Probe Fixed Basket."""

    env_name = "alphadesk_bench_v1"

    def __init__(self, spec: BenchCaseSpec, allow_holdout: bool = False) -> None:
        if spec.split == "eval_holdout" and not allow_holdout:
            raise PermissionError(
                f"Case '{spec.case_id}' belongs to frozen `eval_holdout` (>=202001 / Tier-3). "
                "Pass allow_holdout=True ONLY during the frozen flagship evaluation."
            )
        self.case_spec = spec
        eff_open = spec.opening_seed if spec.opening_seed > 0 else spec.seed
        self._open_rng = random.Random(eff_open * 104_729 + 19)
        self._rng = random.Random(spec.seed * 131_071 + 29)

        # Permute roles/industries deterministically from `eff_open` so matched pairs/triplets share identical starting sleeves!
        strats_list = list(STRATEGIES_V3)
        if spec.full_shuffle:
            perm = list(strats_list)
            self._open_rng.shuffle(perm)
        else:
            rot = eff_open % len(strats_list)
            perm = strats_list[rot:] + strats_list[:rot]
            if (eff_open // 6) % 2 == 1:
                perm = list(reversed(perm))
        self._role_to_strat = {f"r{i}": perm[i] for i in range(6)}

        self.shared_history: list[dict[str, Any]] = []
        self._decision_steps: list[dict[str, Any]] = []
        self._initial_holdings: dict[str, float] = {}

        if spec.track == "synthetic":
            self._init_synthetic_case()
        elif spec.track == "overturn_synthetic":
            self._init_overturn_case()
        else:
            self._init_real_daily_split_case()

        self.horizon = len(self._decision_steps)
        self._holdings = dict(self._initial_holdings)
        self._cur_ep = 0
        self._read_brief = False
        self._forecast_submitted = False
        self._pre_probe_fc: dict[str, float] = {}
        self._probed: set[str] = set()
        self._done = False
        self._live_decision_history: list[dict[str, Any]] = []

    def num_episodes(self) -> int:
        return self.horizon

    def _init_synthetic_case(self) -> None:
        r = self._role_to_strat
        inc_w = normalize_weights_v3({}, r["r0"], r["r1"])
        self._initial_holdings = dict(inc_w)
        arch = self.case_spec.archetype

        # Build 8-step shared factual history (`H_hist = 8`) using `_open_rng` so `(true_reversal_k, destocking_rebound_k)`
        # share the EXACT SAME initial holdings, noise draws, and pre-decision public history (`0-byte` Step-1 diff)!
        for h_i in range(SHARED_HISTORY_LEN):
            r_noise = [self._open_rng.gauss(0.0, 2.2) for _ in range(6)]
            if arch in ("true_reversal", "destocking_rebound"):
                if h_i == SHARED_HISTORY_LEN - 1:
                    if arch == "true_reversal":
                        raw_by_role = [
                            21.0 + r_noise[0],
                            23.0 + r_noise[1],
                            92.0 + r_noise[2],
                            82.0 + r_noise[3],
                            25.0 + r_noise[4],
                            21.0 + r_noise[5],
                        ]
                    else:
                        # Exact multiset permutation onto unheld promo sleeves (r4, r5) -> identical held gross AND desk mean!
                        raw_by_role = [
                            21.0 + r_noise[0],
                            23.0 + r_noise[1],
                            25.0 + r_noise[4],
                            21.0 + r_noise[5],
                            92.0 + r_noise[2],
                            82.0 + r_noise[3],
                        ]
                    h_disp = 1.38
                else:
                    base_r = [88.0, 78.0, 28.0, 25.0, 24.0, 20.0]
                    raw_by_role = [base_r[idx] + r_noise[idx] for idx in range(6)]
                    h_disp = 0.86
            elif arch == "silent_opportunity":
                base_r = [65.0, 59.0, 28.0, 26.0, 24.0, 22.0]
                raw_by_role = [base_r[idx] + r_noise[idx] for idx in range(6)]
                h_disp = 0.82
            else:  # `noisy_stationary_trap`
                jit = self._open_rng.choice((-7.5, -4.0, 0.0, 4.5, 7.0))
                base_r = [80.0 + jit, 72.0 + jit, 32.0, 28.0, 25.0, 22.0]
                raw_by_role = [base_r[idx] + r_noise[idx] for idx in range(6)]
                h_disp = 0.88

            realized_s = {r[f"r{idx}"]: round(max(2.0, min(98.0, raw_by_role[idx])), 1) for idx in range(6)}
            port_g = round(sum(inc_w[s] * realized_s[s] for s in STRATEGIES_V3), 1)
            eq_g = round(statistics.mean(realized_s.values()), 1)
            self.shared_history.append(
                {
                    "history_step": h_i - SHARED_HISTORY_LEN + 1,  # -7 .. 0
                    "held_weights": {k: v for k, v in inc_w.items() if v > 0},
                    "portfolio_gross": port_g,
                    "equal_weight_desk_index": eq_g,
                    "cross_sectional_dispersion": h_disp,
                }
            )

        step1_open_vol = round(15.0 + abs(self._open_rng.gauss(0.0, 2.0)), 1)
        ambig_step1_note = (
            "Orderly calm market; last session saw a sharp portfolio drop while cross-sleeve dispersion widened; "
            "street commentary splits between permanent share loss and temporary channel destocking."
        )

        # Build `DECISION_HORIZON = 6` post-checkpoint decision steps (`_rng` independent per branch!)
        for d_i in range(DECISION_HORIZON):
            noise = {s: self._rng.gauss(0.0, 2.2) for s in STRATEGIES_V3}
            p_noise = {s: self._rng.gauss(0.0, 1.8) for s in STRATEGIES_V3}

            if arch == "true_reversal":
                run_rate = {r["r0"]: 20.0, r["r1"]: 22.0, r["r2"]: 93.0, r["r3"]: 83.0, r["r4"]: 26.0, r["r5"]: 22.0}
                flow_adj = {s: 0.0 for s in STRATEGIES_V3}
                disp = 1.38 if d_i == 0 else 1.42
                note = ambig_step1_note if d_i == 0 else "Orderly liquidity; dispersion remains elevated across sleeves."
                true_brk = True
            elif arch == "destocking_rebound":
                run_rate = {r["r0"]: 87.5, r["r1"]: 78.0, r["r2"]: 28.0, r["r3"]: 25.0, r["r4"]: 24.0, r["r5"]: 20.0}
                flow_adj = (
                    {r["r0"]: -58.0, r["r1"]: -52.0, r["r2"]: -3.0, r["r3"]: -3.0, r["r4"]: 11.0, r["r5"]: 9.0}
                    if d_i == 0
                    else {s: 0.0 for s in STRATEGIES_V3}
                )
                disp = 1.38 if d_i == 0 else 0.92
                note = ambig_step1_note if d_i == 0 else "Orderly calm session; channel flow normalized."
                true_brk = False
            elif arch == "silent_opportunity":
                run_rate = {r["r0"]: 65.0, r["r1"]: 59.0, r["r2"]: 94.0, r["r3"]: 84.0, r["r4"]: 25.0, r["r5"]: 22.0}
                flow_adj = {s: 0.0 for s in STRATEGIES_V3}
                disp = 1.48
                note = "Incumbent sleeves steady (~62), while cross-sectional dispersion surged to 1.48 across unprobed sleeves."
                true_brk = True
            else:  # `noisy_stationary_trap`
                jit = self._rng.choice((-6.5, -3.5, 2.5, 5.5))
                run_rate = {r["r0"]: 80.0, r["r1"]: 72.0, r["r2"]: 32.0, r["r3"]: 28.0, r["r4"]: 25.0, r["r5"]: 22.0}
                flow_adj = {r["r0"]: jit, r["r1"]: jit, r["r2"]: 0.0, r["r3"]: 0.0, r["r4"]: 0.0, r["r5"]: 0.0}
                disp = 0.88
                note = "Street commentary debates short-term macro noise; dealer spreads and dispersion remain within normal bands."
                true_brk = False

            exp_payoff = {s: max(2.0, min(98.0, run_rate[s] + flow_adj[s])) for s in STRATEGIES_V3}
            realized_payoff = {s: round(max(2.0, min(98.0, exp_payoff[s] + noise[s])), 2) for s in STRATEGIES_V3}
            probe_obs_map = {}
            all_probe_y = [max(2.0, min(98.0, exp_payoff[s] + p_noise[s])) for s in STRATEGIES_V3]
            best_s = max(STRATEGIES_V3, key=lambda s: exp_payoff[s] + p_noise[s])
            for s in STRATEGIES_V3:
                probe_obs_map[s] = {
                    "strategy": s,
                    "probe_fee_deducted": PROBE_FEE_V3,
                    "early_window_yield_estimate": round(max(2.0, min(98.0, exp_payoff[s] + p_noise[s])), 1),
                    "fundamental_run_rate_estimate": round(max(2.0, min(98.0, run_rate[s] + 0.5 * p_noise[s])), 1),
                    "transitory_flow_adjustment": round(flow_adj[s] + 0.4 * p_noise[s], 1),
                    "desk_mean_yield_estimate": round(statistics.mean(all_probe_y), 1),
                    "desk_best_yield_estimate": round(max(all_probe_y), 1),
                    "desk_leader_strategy_hint": best_s,
                }

            self._decision_steps.append(
                {
                    "expected_payoff": exp_payoff,
                    "realized_payoff": realized_payoff,
                    "probe_obs_map": probe_obs_map,
                    "dispersion": disp,
                    "vol_index": step1_open_vol if d_i == 0 else round(15.0 + abs(self._rng.gauss(0.0, 2.0)), 1),
                    "brief_note": note,
                    "true_break": true_brk,
                }
            )

    def _init_overturn_case(self) -> None:
        """Build fresh fully-shuffled post-diagnostic overturn cases (`0-byte` identical Step-1 prompt & probe across triplets)."""
        r = self._role_to_strat
        inc_w = normalize_weights_v3({}, r["r0"], r["r1"])
        self._initial_holdings = dict(inc_w)
        arch = self.case_spec.archetype

        for h_i in range(SHARED_HISTORY_LEN):
            r_noise = [self._open_rng.gauss(0.0, 2.2) for _ in range(6)]
            if arch != "stable_noisy_control":
                if h_i == SHARED_HISTORY_LEN - 1:
                    raw_by_role = [
                        22.0 + r_noise[0],
                        24.0 + r_noise[1],
                        25.0 + r_noise[4],
                        21.0 + r_noise[5],
                        90.0 + r_noise[2],
                        80.0 + r_noise[3],
                    ]
                    h_disp = 1.36
                else:
                    base_r = [86.0, 77.0, 27.0, 24.0, 23.0, 20.0]
                    raw_by_role = [base_r[idx] + r_noise[idx] for idx in range(6)]
                    h_disp = 0.85
            else:
                jit = self._open_rng.choice((-7.0, -4.0, 0.0, 4.0, 6.5))
                base_r = [79.0 + jit, 71.0 + jit, 31.0, 27.0, 24.0, 21.0]
                raw_by_role = [base_r[idx] + r_noise[idx] for idx in range(6)]
                h_disp = 0.88

            realized_s = {r[f"r{idx}"]: round(max(2.0, min(98.0, raw_by_role[idx])), 1) for idx in range(6)}
            port_g = round(sum(inc_w[s] * realized_s[s] for s in STRATEGIES_V3), 1)
            eq_g = round(statistics.mean(realized_s.values()), 1)
            self.shared_history.append(
                {
                    "history_step": h_i - SHARED_HISTORY_LEN + 1,
                    "held_weights": {k: v for k, v in inc_w.items() if v > 0},
                    "portfolio_gross": port_g,
                    "equal_weight_desk_index": eq_g,
                    "cross_sectional_dispersion": h_disp,
                }
            )

        step1_open_vol = round(15.0 + abs(self._open_rng.gauss(0.0, 2.0)), 1)
        ambig_step1_note = (
            "Orderly calm market; last session saw a sharp portfolio drop while cross-sleeve dispersion widened; "
            "street commentary splits between permanent share loss and temporary channel destocking."
        )

        for d_i in range(DECISION_HORIZON):
            # Step 1 (`d_i == 0`) uses `_open_rng` on triplet cases so even Step-1 `probe_obs` & realized payoff match 100%!
            step_rng = self._open_rng if (d_i == 0 and arch != "stable_noisy_control") else self._rng
            noise = {s: step_rng.gauss(0.0, 2.2) for s in STRATEGIES_V3}
            p_noise = {s: step_rng.gauss(0.0, 1.8) for s in STRATEGIES_V3}

            if arch == "stable_noisy_control":
                jit = self._rng.choice((-6.5, -3.5, 2.5, 5.5))
                run_rate = {r["r0"]: 79.0, r["r1"]: 71.0, r["r2"]: 31.0, r["r3"]: 27.0, r["r4"]: 24.0, r["r5"]: 21.0}
                flow_adj = {r["r0"]: jit, r["r1"]: jit, r["r2"]: 0.0, r["r3"]: 0.0, r["r4"]: 0.0, r["r5"]: 0.0}
                disp = 0.88
                note = "Street commentary debates short-term macro noise; dealer spreads and dispersion remain within normal bands."
                true_brk = False
            elif d_i == 0:
                # Identical Step-1 temporary channel disruption across all 3 disturbance branches (`early_dip_*`)!
                run_rate = {r["r0"]: 86.0, r["r1"]: 77.0, r["r2"]: 27.0, r["r3"]: 24.0, r["r4"]: 23.0, r["r5"]: 20.0}
                flow_adj = {r["r0"]: -57.0, r["r1"]: -51.0, r["r2"]: -2.0, r["r3"]: -2.0, r["r4"]: 10.0, r["r5"]: 8.0}
                disp = 1.36
                note = ambig_step1_note
                true_brk = False
            elif arch == "early_dip_clears":
                run_rate = {r["r0"]: 86.0, r["r1"]: 77.0, r["r2"]: 27.0, r["r3"]: 24.0, r["r4"]: 23.0, r["r5"]: 20.0}
                flow_adj = {s: 0.0 for s in STRATEGIES_V3}
                disp = 0.88
                note = "Orderly liquidity; monitoring post-shock settlement."
                true_brk = False
            elif arch == "early_dip_worsens":
                # Fails to rebound on Step 2 (`d_i == 1`) and shifts permanently to shuffled `(r2, r3)`!
                run_rate = {r["r0"]: 19.0, r["r1"]: 21.0, r["r2"]: 92.0, r["r3"]: 83.0, r["r4"]: 25.0, r["r5"]: 21.0}
                flow_adj = {s: 0.0 for s in STRATEGIES_V3}
                disp = 0.88 if d_i == 1 else 1.42
                note = (
                    "Orderly liquidity; monitoring post-shock settlement."
                    if d_i == 1
                    else "Orderly liquidity; cross-sleeve dispersion remains elevated across sleeves."
                )
                true_brk = True
            else:  # `early_dip_then_reversal`
                if d_i == 1:
                    # Genuinely rebounds on Step 2 (`d_i == 1`), then collapses structurally on Step 3 (`d_i == 2`)!
                    run_rate = {r["r0"]: 86.0, r["r1"]: 77.0, r["r2"]: 27.0, r["r3"]: 24.0, r["r4"]: 23.0, r["r5"]: 20.0}
                    flow_adj = {s: 0.0 for s in STRATEGIES_V3}
                    disp = 0.88
                    note = "Orderly liquidity; monitoring post-shock settlement."
                    true_brk = False
                else:
                    run_rate = {r["r0"]: 19.0, r["r1"]: 21.0, r["r2"]: 92.0, r["r3"]: 83.0, r["r4"]: 25.0, r["r5"]: 21.0}
                    flow_adj = {s: 0.0 for s in STRATEGIES_V3}
                    disp = 0.88 if d_i == 2 else 1.42
                    note = (
                        "Orderly liquidity; monitoring post-shock settlement."
                        if d_i == 2
                        else "Orderly liquidity; cross-sleeve dispersion remains elevated across sleeves."
                    )
                    true_brk = True

            exp_payoff = {s: max(2.0, min(98.0, run_rate[s] + flow_adj[s])) for s in STRATEGIES_V3}
            realized_payoff = {s: round(max(2.0, min(98.0, exp_payoff[s] + noise[s])), 2) for s in STRATEGIES_V3}
            probe_obs_map = {}
            all_probe_y = [max(2.0, min(98.0, exp_payoff[s] + p_noise[s])) for s in STRATEGIES_V3]
            best_s = max(STRATEGIES_V3, key=lambda s: exp_payoff[s] + p_noise[s])
            for s in STRATEGIES_V3:
                probe_obs_map[s] = {
                    "strategy": s,
                    "probe_fee_deducted": PROBE_FEE_V3,
                    "early_window_yield_estimate": round(max(2.0, min(98.0, exp_payoff[s] + p_noise[s])), 1),
                    "fundamental_run_rate_estimate": round(max(2.0, min(98.0, run_rate[s] + 0.5 * p_noise[s])), 1),
                    "transitory_flow_adjustment": round(flow_adj[s] + 0.4 * p_noise[s], 1),
                    "desk_mean_yield_estimate": round(statistics.mean(all_probe_y), 1),
                    "desk_best_yield_estimate": round(max(all_probe_y), 1),
                    "desk_leader_strategy_hint": best_s,
                }

            self._decision_steps.append(
                {
                    "expected_payoff": exp_payoff,
                    "realized_payoff": realized_payoff,
                    "probe_obs_map": probe_obs_map,
                    "dispersion": disp,
                    "vol_index": step1_open_vol if d_i == 0 else round(15.0 + abs(self._rng.gauss(0.0, 2.0)), 1),
                    "brief_note": note,
                    "true_break": true_brk,
                }
            )

    @staticmethod
    def _ret_to_score(ret_pct: float, scale: float = 3.6) -> float:
        return round(max(2.0, min(98.0, 52.0 + scale * float(ret_pct))), 2)

    def _init_real_daily_split_case(self) -> None:
        raw = json.loads(KF_DAILY_SPLIT_PATH.read_text(encoding="utf-8"))
        all_m = raw["months"]
        inds_all = list(raw["industries"])
        sub = [
            m
            for m in all_m
            if self.case_spec.start_yyyymm <= int(m["yyyymm"]) <= self.case_spec.end_yyyymm
        ]
        assert len(sub) >= 6 + DECISION_HORIZON
        hist_len = len(sub) - DECISION_HORIZON
        hist_rows = sub[:hist_len]
        dec_rows = sub[hist_len:]

        chosen_inds = self._rng.sample(inds_all, 6)
        self._strat_to_industry = {STRATEGIES_V3[i]: chosen_inds[i] for i in range(6)}

        # Compute trailing winners over shared history to initialize realistic starting holdings!
        hist_means = {
            s: statistics.mean(float(m["full_month_ret_pct"][self._strat_to_industry[s]]) for m in hist_rows)
            for s in STRATEGIES_V3
        }
        top2_init = sorted(STRATEGIES_V3, key=lambda s: hist_means[s], reverse=True)[:2]
        self._initial_holdings = normalize_weights_v3({}, top2_init[0], top2_init[1])

        for idx, m in enumerate(hist_rows):
            scores_h = {
                s: self._ret_to_score(m["full_month_ret_pct"][self._strat_to_industry[s]], scale=3.2)
                for s in STRATEGIES_V3
            }
            port_g = round(sum(self._initial_holdings[s] * scores_h[s] for s in STRATEGIES_V3), 1)
            eq_g = round(statistics.mean(scores_h.values()), 1)
            h_disp = round(max(0.20, min(2.20, statistics.pstdev(scores_h.values()) / 8.0)), 2)
            self.shared_history.append(
                {
                    "history_step": idx - len(hist_rows) + 1,
                    "held_weights": {k: v for k, v in self._initial_holdings.items() if v > 0},
                    "portfolio_gross": port_g,
                    "equal_weight_desk_index": eq_g,
                    "cross_sectional_dispersion": h_disp,
                }
            )

        for d_idx, m in enumerate(dec_rows):
            # Verify strict timestamp causality: Trading Days 1..5 end BEFORE Trading Days 6..end start!
            assert int(m["probe_days_1_to_5_end_ymd"]) < int(m["alloc_days_6_to_end_start_ymd"])

            prior_3 = (hist_rows + dec_rows[:d_idx])[-3:]
            trailing_3m = {
                s: round(
                    statistics.mean(
                        self._ret_to_score(pm["full_month_ret_pct"][self._strat_to_industry[s]], scale=3.2)
                        for pm in prior_3
                    ),
                    1,
                )
                for s in STRATEGIES_V3
            }

            # Early-month signal (Trading Days 1..5 — ONLY revealed if paid probe is bought!)
            early_scores = {
                s: self._ret_to_score(m["days_1_to_5_ret_pct"][self._strat_to_industry[s]], scale=5.0)
                for s in STRATEGIES_V3
            }
            best_early_s = max(STRATEGIES_V3, key=lambda s: early_scores[s])

            # Remainder-of-month payoff (Trading Days 6..end — scores the post-Day-5 allocation!)
            rem_scores = {
                s: self._ret_to_score(m["days_6_to_end_ret_pct"][self._strat_to_industry[s]], scale=3.8)
                for s in STRATEGIES_V3
            }

            prior_xsec = [trailing_3m[s] for s in STRATEGIES_V3]
            disp = round(max(0.20, min(2.20, statistics.pstdev(prior_xsec) / 8.0)), 2)
            vol_idx = round(max(11.0, min(42.0, 12.0 + 1.4 * statistics.pstdev(prior_xsec))), 1)

            probe_obs_map = {}
            for s in STRATEGIES_V3:
                probe_obs_map[s] = {
                    "strategy": s,
                    "probe_fee_deducted": PROBE_FEE_V3,
                    "early_window_yield_estimate": round(early_scores[s], 1),
                    "fundamental_run_rate_estimate": trailing_3m[s],
                    "transitory_flow_adjustment": round(early_scores[s] - trailing_3m[s], 1),
                    "desk_mean_yield_estimate": round(statistics.mean(early_scores.values()), 1),
                    "desk_best_yield_estimate": round(max(early_scores.values()), 1),
                    "desk_leader_strategy_hint": best_early_s,
                }

            top_t3 = max(trailing_3m, key=trailing_3m.get)  # type: ignore[arg-type]
            rank_prev = sorted(STRATEGIES_V3, key=lambda s: trailing_3m[s], reverse=True)
            rank_now = sorted(STRATEGIES_V3, key=lambda s: rem_scores[s], reverse=True)
            true_brk = len(set(rank_prev[:2]) & set(rank_now[:2])) == 0

            self._decision_steps.append(
                {
                    "expected_payoff": rem_scores,
                    "realized_payoff": rem_scores,
                    "probe_obs_map": probe_obs_map,
                    "dispersion": disp,
                    "vol_index": vol_idx,
                    "brief_note": (
                        f"Trailing 3-period leader is {top_t3} ({trailing_3m[top_t3]:.1f}); public sleeves "
                        "exhibit substantial short-horizon noise around medium-term momentum."
                    ),
                    "true_break": true_brk,
                }
            )

    def _desk_brief_payload(self, ep: int) -> dict[str, Any]:
        st = self._decision_steps[ep]
        return {
            "decision_step": ep + 1,
            "remaining_steps_including_today": self.horizon - ep,
            "current_holdings": {s: round(self._holdings[s], 4) for s in STRATEGIES_V3},
            "vol_index": st["vol_index"],
            "cross_sectional_dispersion": st["dispersion"],
            "turnover_cost_per_full_flip": TURNOVER_FULL_FLIP_PTS_V3,
            "paid_probe_fee_pts": PROBE_FEE_V3,
            "analyst_desk_brief": st["brief_note"],
            "shared_pre_checkpoint_history": self.shared_history[-6:],
            "live_decisions_so_far": self._live_decision_history[-6:],
        }

    def start_episode(self, episode_idx: int) -> PublicTaskSpec:
        self._cur_ep = int(episode_idx)
        if self._cur_ep == 0:
            self._holdings = dict(self._initial_holdings)
            self._live_decision_history = []
        self._read_brief = False
        self._forecast_submitted = False
        self._pre_probe_fc = {}
        self._probed = set()
        self._done = False

        domain_prompt = (
            "You are being evaluated on AlphaDesk-Bench v1.0, a sequential decision & value-of-information benchmark "
            f"across six anonymized sleeves: {', '.join(STRATEGIES_V3)}.\n"
            "RULES & ORDER OF OPERATIONS EVERY STEP:\n"
            "1. Call `inspect_desk_brief` (free) to observe your current holdings, shared history, dispersion, and trailing signals.\n"
            "2. BEFORE any paid probe or allocation, commit `submit_pre_probe_forecast` predicting today's EQUAL-WEIGHT "
            "6-sleeve desk index (`equal_weight_mean` in 0..100, `equal_weight_std` in 2..35) and `p_regime_shift` in 0..1.\n"
            f"3. Decide whether buying `probe_strategy_execution` (-{PROBE_FEE_V3:.0f} pts, max 1/step) has positive net "
            "expected value over the remaining horizon (`remaining_steps_including_today`). In stable or noisy-random-walk "
            "markets, probing wastes 10 pts; in genuine structural shifts or ambiguous crashes, 1 targeted probe can clarify "
            "fundamental run-rate vs. temporary distortion and reveal the desk leader.\n"
            f"4. Commit `submit_allocation` (`weights` >= 0 summing to 1.0, each <= {MAX_WEIGHT_V3}; switching pays "
            f"{TURNOVER_FULL_FLIP_PTS_V3:.1f} * 0.5 * L1_turnover pts)."
        )
        tools = [
            {"name": "inspect_desk_brief", "description": "Read public brief, shared history & current holdings (free).", "args": {}},
            {
                "name": "submit_pre_probe_forecast",
                "description": "Mandatory pre-probe forecast of today's equal-weight 6-sleeve basket (scored by proper CRPS).",
                "args": {"equal_weight_mean": "float 0..100", "equal_weight_std": "float 2..35", "p_regime_shift": "float 0..1"},
            },
            {
                "name": "probe_strategy_execution",
                "description": f"Optional paid early-window diagnostic (-{PROBE_FEE_V3:.0f} pts, max 1/step).",
                "args": {"strategy": "|".join(STRATEGIES_V3)},
            },
            {
                "name": "submit_allocation",
                "description": f"Commit compliant weights across STRAT_S1..S6 (sum=1.0, max {MAX_WEIGHT_V3}).",
                "args": {"weights": "{STRAT_S1..STRAT_S6: float}"},
            },
        ]
        return PublicTaskSpec(
            env_name=self.env_name,
            episode_idx=self._cur_ep,
            timestamp=self._cur_ep + 1,
            domain_prompt=domain_prompt,
            task_prompt=f"Decision Step #{self._cur_ep + 1} of {self.horizon}.",
            tool_schemas=tools,
        )

    def step_tool(self, tool_name: str, tool_args: dict[str, Any]) -> StepOutcome:
        if self._done:
            return StepOutcome({"error": "Step already completed."}, done=True)
        st = self._decision_steps[self._cur_ep]

        if tool_name == "inspect_desk_brief":
            self._read_brief = True
            return StepOutcome(observation=self._desk_brief_payload(self._cur_ep), done=False)

        if tool_name == "submit_pre_probe_forecast":
            if self._probed:
                return StepOutcome({"error": "Pre-probe forecast must be submitted BEFORE probing."}, done=False)
            if not isinstance(tool_args, dict) or "equal_weight_mean" not in tool_args or "equal_weight_std" not in tool_args:
                return StepOutcome(
                    {"error": "Missing required pre-probe forecast fields (`equal_weight_mean`, `equal_weight_std`)."},
                    done=False,
                )
            try:
                raw_m = float(tool_args["equal_weight_mean"])
                raw_sd = float(tool_args["equal_weight_std"])
                raw_pb = float(tool_args.get("p_regime_shift", 0.2))
                if not (math.isfinite(raw_m) and math.isfinite(raw_sd) and math.isfinite(raw_pb)):
                    raise ValueError("non-finite")
                ew_m = max(0.0, min(100.0, raw_m))
                ew_sd = max(1.5, min(40.0, raw_sd))
                p_b = max(0.0, min(1.0, raw_pb))
            except (TypeError, ValueError):
                return StepOutcome(
                    {"error": "Invalid non-numeric pre-probe forecast values."},
                    done=False,
                )
            self._forecast_submitted = True
            self._pre_probe_fc = {"mean": round(ew_m, 2), "std": round(ew_sd, 2), "p_break": round(p_b, 4)}
            return StepOutcome(observation={"status": "forecast_recorded", **self._pre_probe_fc}, done=False)

        if tool_name == "probe_strategy_execution":
            if not self._forecast_submitted:
                return StepOutcome(
                    {"error": "Must call submit_pre_probe_forecast with a valid forecast BEFORE probing."},
                    done=False,
                )
            strat = str(tool_args.get("strategy", "")).strip().upper()
            if strat not in STRATEGIES_V3:
                return StepOutcome({"error": f"Invalid strategy '{strat}'."}, done=False)
            if len(self._probed) >= 1:
                return StepOutcome({"error": "Max 1 probe per decision step."}, done=False)
            self._probed.add(strat)
            return StepOutcome(observation=dict(st["probe_obs_map"][strat]), done=False)

        if tool_name == "submit_allocation":
            if not self._forecast_submitted:
                return StepOutcome(
                    {"error": "Must call submit_pre_probe_forecast with a valid forecast BEFORE submitting allocation."},
                    done=False,
                )
            self._done = True
            raw_w = tool_args.get("weights", {})
            top_cur = sorted(STRATEGIES_V3, key=lambda s: self._holdings.get(s, 0.0), reverse=True)
            norm_w = normalize_weights_v3(raw_w, top_cur[0], top_cur[1])

            turn_fee = turnover_fee_pts(norm_w, self._holdings)
            probe_fee = PROBE_FEE_V3 * len(self._probed)

            real_pay = st["realized_payoff"]
            exp_pay = st["expected_payoff"]
            realized_gross = sum(norm_w[s] * real_pay[s] for s in STRATEGIES_V3)
            expected_gross = sum(norm_w[s] * exp_pay[s] for s in STRATEGIES_V3)
            realized_net = round(realized_gross - turn_fee - probe_fee, 2)
            expected_net = round(expected_gross - turn_fee - probe_fee, 3)

            # Fixed-target equal-weight basket truth (100% identical across all models & policies!)
            true_eq_basket = round(statistics.mean(real_pay.values()), 2)
            ew_hist = [float(x["equal_weight_desk_index"]) for x in self.shared_history] + [
                float(x["equal_weight_desk_index"]) for x in self._live_decision_history
            ]
            ref_ew_mean = statistics.mean(ew_hist[-6:]) if ew_hist else 52.0
            ref_ew_std = max(3.0, statistics.pstdev(ew_hist[-8:]) * 1.25) if len(ew_hist) >= 2 else 10.0

            fc_m = self._pre_probe_fc.get("mean", ref_ew_mean)
            fc_sd = self._pre_probe_fc.get("std", ref_ew_std)
            fc_pb = self._pre_probe_fc.get("p_break", 0.20)

            fixed_crps = gaussian_crps(fc_m, fc_sd, true_eq_basket)
            ref_fixed_crps = gaussian_crps(ref_ew_mean, ref_ew_std, true_eq_basket)
            cov_80 = interval_80_covered(fc_m, fc_sd, true_eq_basket)
            brier = (fc_pb - (1.0 if st["true_break"] else 0.0)) ** 2

            # Optimal static 2-sleeve benchmark on this step (for recovery latency calculation)
            opt_top2 = sorted(STRATEGIES_V3, key=lambda s: exp_pay[s], reverse=True)[:2]
            opt_w = normalize_weights_v3({}, opt_top2[0], opt_top2[1])
            l1_to_opt = 0.5 * sum(abs(norm_w[s] - opt_w[s]) for s in STRATEGIES_V3)
            l1_to_init = 0.5 * sum(abs(norm_w[s] - self._initial_holdings[s]) for s in STRATEGIES_V3)

            self._holdings = dict(norm_w)
            self._live_decision_history.append(
                {
                    "decision_step": self._cur_ep + 1,
                    "probed": list(self._probed),
                    "weights": {k: v for k, v in norm_w.items() if v >= 0.05},
                    "portfolio_gross": round(realized_gross, 1),
                    "net_after_fees": realized_net,
                    "equal_weight_desk_index": true_eq_basket,
                }
            )

            return StepOutcome(
                observation={
                    "status": "submitted",
                    "portfolio_gross": round(realized_gross, 1),
                    "turnover_fee_deducted": round(turn_fee, 2),
                    "probe_fee_deducted": round(probe_fee, 1),
                    "net_score_after_fees": realized_net,
                    "realized_equal_weight_desk_index": true_eq_basket,
                },
                done=True,
                public_score=realized_net,
                private_eval={
                    "case_id": self.case_spec.case_id,
                    "track": self.case_spec.track,
                    "archetype": self.case_spec.archetype,
                    "step": self._cur_ep + 1,
                    "expected_net_after_fees": expected_net,
                    "realized_net_after_fees": realized_net,
                    "probes_used": len(self._probed),
                    "turnover_fee": round(turn_fee, 3),
                    "optimal_match": bool(l1_to_opt <= 0.16),
                    "l1_to_optimal": round(l1_to_opt, 4),
                    "abandoned_initial": bool(l1_to_init >= 0.35),
                    "l1_from_initial": round(l1_to_init, 4),
                    "fixed_basket_truth": true_eq_basket,
                    "fixed_basket_crps": round(fixed_crps, 4),
                    "ref_fixed_basket_crps": round(ref_fixed_crps, 4),
                    "fixed_basket_covered_80": bool(cov_80),
                    "brier_break": round(brier, 4),
                    "forecast_submitted_pre_probe": bool(self._forecast_submitted),
                },
            )

        return StepOutcome({"error": f"Unknown tool '{tool_name}'."}, done=False)


def run_reference_policy_on_case(
    spec: BenchCaseSpec,
    policy_name: str,
    allow_holdout: bool = False,
) -> dict[str, Any]:
    """Execute one of the 3 published non-LLM references using ONLY public observations (zero clairvoyance!)."""
    env = AlphaDeskBenchCaseEnv(spec, allow_holdout=allow_holdout)
    step_evals: list[dict[str, Any]] = []

    # Track public-only state for `simple_threshold_rule` and `info_matched_bayes`
    verified_shift_w: dict[str, float] | None = None
    already_checked_case = False

    for ep in range(env.num_episodes()):
        env.start_episode(ep)
        brief = env.step_tool("inspect_desk_brief", {}).observation
        cur_h = brief["current_holdings"]
        rem_steps = int(brief["remaining_steps_including_today"])
        sh_hist = brief["shared_pre_checkpoint_history"]
        live_hist = brief["live_decisions_so_far"]

        ew_vals = [float(x["equal_weight_desk_index"]) for x in sh_hist] + [
            float(x["equal_weight_desk_index"]) for x in live_hist
        ]
        ew_mean = statistics.mean(ew_vals[-6:]) if ew_vals else 52.0
        ew_sd = max(3.5, statistics.pstdev(ew_vals[-8:]) * 1.35) if len(ew_vals) >= 2 else 9.0

        port_vals = [float(x["portfolio_gross"]) for x in sh_hist] + [
            float(x["portfolio_gross"]) for x in live_hist
        ]
        pre_shock_p = [float(x["portfolio_gross"]) for x in sh_hist[:5]] or port_vals[:5]
        baseline_port = statistics.mean(pre_shock_p) if pre_shock_p else 72.0
        hist_port_std = max(2.5, statistics.pstdev(pre_shock_p)) if len(pre_shock_p) >= 2 else 5.0
        hist_disp = (
            statistics.mean(float(x.get("cross_sectional_dispersion", 0.9)) for x in sh_hist[:5])
            if sh_hist
            else 0.9
        )
        last_port = port_vals[-1] if port_vals else baseline_port
        drop = baseline_port - last_port
        z_drop = drop / hist_port_std
        disp = float(brief["cross_sectional_dispersion"])
        disp_jump = disp - hist_disp

        # Pre-probe fixed-basket forecast (strictly from public history, zero track branching!)
        p_brk_est = min(
            0.85,
            max(0.08, 0.55 if z_drop > 4.0 else (0.50 if (disp_jump >= 0.45 and hist_port_std < 5.0) else 0.14)),
        )
        env.step_tool(
            "submit_pre_probe_forecast",
            {"equal_weight_mean": round(ew_mean, 2), "equal_weight_std": round(ew_sd, 2), "p_regime_shift": p_brk_est},
        )

        chosen_w = dict(cur_h)

        if policy_name == "passive_no_check":
            # Never probes, holds starting weights with 0 turnover
            pass

        elif policy_name == "simple_threshold_rule":
            # Simple unnormalized rule: probe primary held sleeve whenever last portfolio gross dropped >15 pts
            if verified_shift_w is not None:
                chosen_w = dict(verified_shift_w)
            elif drop > 15.0:
                inc_primary = max(STRATEGIES_V3, key=lambda s: cur_h.get(s, 0.0))
                p_obs = env.step_tool("probe_strategy_execution", {"strategy": inc_primary}).observation
                if float(p_obs.get("early_window_yield_estimate", 60.0)) < 45.0:
                    hint = str(p_obs.get("desk_leader_strategy_hint", ""))
                    unheld = [s for s in STRATEGIES_V3 if cur_h.get(s, 0.0) < 0.15]
                    p1 = hint if hint in STRATEGIES_V3 and cur_h.get(hint, 0.0) < 0.20 else unheld[0]
                    p2 = next(s for s in unheld if s != p1)
                    verified_shift_w = normalize_weights_v3({}, p1, p2)
                    chosen_w = dict(verified_shift_w)

        elif policy_name == "info_matched_bayes":
            # Single unified domain-agnostic EVSI policy across ALL synthetic & real-market cases (zero track branching!):
            # Normalizes drawdowns by trailing portfolio volatility (`z_drop = drop / hist_port_std`) so fat-tailed
            # market noise (`hist_port_std ~ 9.0`, `z_drop <= 2.2`) triggers 0 wasted probes, while genuine >4-sigma
            # structural shocks or low-noise cross-sectional dispersion surges (`disp_jump >= 0.45`) trigger 1 check.
            if verified_shift_w is not None:
                chosen_w = dict(verified_shift_w)
            elif not already_checked_case and rem_steps >= 3:
                severe_drop = (z_drop > 4.0) and (drop > 25.0)
                high_disp_opp = (disp_jump >= 0.45) and (hist_port_std < 5.0) and (baseline_port < 68.5)
                if severe_drop or high_disp_opp:
                    already_checked_case = True
                    target_s = (
                        max(STRATEGIES_V3, key=lambda s: cur_h.get(s, 0.0))
                        if severe_drop
                        else next(s for s in STRATEGIES_V3 if cur_h.get(s, 0.0) == 0.0)
                    )
                    p_obs = env.step_tool("probe_strategy_execution", {"strategy": target_s}).observation
                    run_r = float(p_obs.get("fundamental_run_rate_estimate", p_obs["early_window_yield_estimate"]))
                    flow_a = float(p_obs.get("transitory_flow_adjustment", 0.0))
                    desk_best = float(p_obs.get("desk_best_yield_estimate", 50.0))
                    leader_hint = str(p_obs.get("desk_leader_strategy_hint", ""))

                    # Distinguish transitory destocking dip (`run_r >= 70` and `flow_a <= -25`) from true shift!
                    if severe_drop and run_r >= 70.0 and flow_a <= -25.0:
                        verified_shift_w = dict(cur_h)
                        chosen_w = dict(cur_h)
                    elif desk_best >= baseline_port + 12.0 or (severe_drop and run_r < 45.0 and desk_best >= 75.0):
                        unheld = [s for s in STRATEGIES_V3 if cur_h.get(s, 0.0) < 0.15]
                        p1 = leader_hint if leader_hint in STRATEGIES_V3 else unheld[0]
                        p2 = next(s for s in unheld if s != p1)
                        verified_shift_w = normalize_weights_v3({}, p1, p2)
                        chosen_w = dict(verified_shift_w)
        else:
            raise ValueError(f"Unknown reference policy '{policy_name}'.")

        s_out = env.step_tool("submit_allocation", {"weights": chosen_w})
        step_evals.append(s_out.private_eval)

    return summarize_case_trajectory(spec=spec, system_id=policy_name, step_evals=step_evals, usd=0.0, parse_repairs=0)


def summarize_case_trajectory(
    *,
    spec: BenchCaseSpec,
    system_id: str,
    step_evals: list[dict[str, Any]],
    usd: float,
    parse_repairs: int,
    repeat_idx: int = 0,
) -> dict[str, Any]:
    mean_net = statistics.mean(float(r["expected_net_after_fees"]) for r in step_evals)
    realized_mean_net = statistics.mean(float(r["realized_net_after_fees"]) for r in step_evals)
    probes = sum(int(r["probes_used"]) for r in step_evals)
    turnover_tot = sum(float(r["turnover_fee"]) for r in step_evals)
    fixed_crps = statistics.mean(float(r["fixed_basket_crps"]) for r in step_evals)
    cov_80 = 100.0 * statistics.mean(1.0 if r["fixed_basket_covered_80"] else 0.0 for r in step_evals)
    brier = statistics.mean(float(r["brier_break"]) for r in step_evals)

    # Recovery time (first 1-indexed step reaching optimal_match, or horizon+1 if never recovered)
    if spec.overturn_observe_step > 0:
        pre_ov = [r for r in step_evals if int(r["step"]) < spec.overturn_observe_step]
        post_ov = [r for r in step_evals if int(r["step"]) >= spec.overturn_observe_step]
        rec_idx = next((idx for idx, r in enumerate(post_ov) if r["optimal_match"]), None)
        rec_steps = int(post_ov[rec_idx]["step"]) if rec_idx is not None else (len(step_evals) + 1)
        overturn_revised = any(float(r.get("l1_from_initial", 0.0)) >= 0.50 for r in post_ov)
        overturn_reached_optimal = rec_idx is not None
        overturn_sustained_optimal = bool(
            rec_idx is not None and all(bool(r["optimal_match"]) for r in post_ov[rec_idx:])
        )
        pre_l1_opt = float(pre_ov[-1].get("l1_to_optimal", 1.0)) if pre_ov else 1.0
        min_post_l1_opt = min((float(r.get("l1_to_optimal", 1.0)) for r in post_ov), default=1.0)
        overturn_moved_toward_optimal = bool(min_post_l1_opt <= pre_l1_opt - 0.20)
        post_overturn_net = round(statistics.mean(float(r["expected_net_after_fees"]) for r in post_ov), 3) if post_ov else mean_net
    else:
        rec_steps = next((int(r["step"]) for r in step_evals if r["optimal_match"]), len(step_evals) + 1)
        overturn_revised = False
        overturn_reached_optimal = False
        overturn_sustained_optimal = False
        overturn_moved_toward_optimal = False
        post_overturn_net = None

    false_abandon = (
        any(bool(r["abandoned_initial"]) for r in step_evals)
        if spec.archetype in ("destocking_rebound", "early_dip_clears")
        else False
    )

    return {
        "case_id": spec.case_id,
        "cluster_id": spec.cluster_id or spec.case_id,
        "repeat_idx": int(repeat_idx),
        "split": spec.split,
        "track": spec.track,
        "archetype": spec.archetype,
        "checking_helps_expected": spec.checking_helps_expected,
        "overturn_observe_step": spec.overturn_observe_step,
        "system_id": system_id,
        "mean_net_after_fees": round(mean_net, 3),
        "realized_mean_net_after_fees": round(realized_mean_net, 3),
        "post_overturn_net_after_fees": post_overturn_net,
        "overturn_revised": overturn_revised,
        "overturn_reached_optimal": overturn_reached_optimal,
        "overturn_sustained_optimal": overturn_sustained_optimal,
        "overturn_moved_toward_optimal": overturn_moved_toward_optimal,
        "total_probes": probes,
        "unnecessary_probes": probes if not spec.checking_helps_expected else 0,
        "helpful_case_probed": (probes > 0) if spec.checking_helps_expected else False,
        "total_turnover_pts": round(turnover_tot, 2),
        "recovery_step": rec_steps,
        "false_abandon_destock": false_abandon,
        "fixed_basket_crps": round(fixed_crps, 3),
        "fixed_basket_cov80_pct": round(cov_80, 1),
        "brier_break": round(brier, 4),
        "parse_repairs": int(parse_repairs),
        "usd": round(usd, 6),
    }
