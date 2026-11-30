"""AlphaDesk-v0.4: Realistic Time-Series/Spin Traps + Anonymized Kenneth French Real-Return Replay + CRPS/Brier Scorer.

Extends `AlphaDeskV3Env` in-place (100% backwards-compatible with all existing `v0.3` harnesses and tools) along two axes:
  1. **Mode A (`AlphaDeskV4TrapEnv` — Exact Latent & Bellman-DP Ground Truth):**
     Replaces flat step-function payoffs with realistic non-i.i.d. financial/KPI trajectories and narrative traps:
       - `pullforward_normalization_trap`: `100 -> 120 -> 105 -> 104` one-off restocking/pull-forward spike in late W1
         followed by W2 normalization to a still-optimal slow-glide incumbent before a true W3 structural break.
       - `narrative_spin_boiling_frog`: Bullish sell-side/management consensus reassurance masking steady W2 structural
         run-rate decay (`86 -> 38`) while challenger strategies rise (`36 -> 92`), plus a brief W3 transient macro dip.
       - `twin_transitory_rebound` vs. `twin_structural_collapse`: Matched counterfactual twin streams with 100%
         bit-identical `1..12` prefixes (`~78 -> ~95 pull-forward -> ~54 drop`) diverging into post-spike destocking
         normalization (`rebound to 78`) vs. permanent structural collapse (`30`, challengers at `92/82`), separable
         at `sessions 11..12` via paid `probe_strategy_execution` sub-metrics (`fundamental_run_rate_estimate` vs.
         `transitory_flow_adjustment`).
  2. **Mode B (`AlphaDeskRealReplayEnv` — 100% Real Market Ground Truth, Zero Memorization Leakage):**
     Replays official Kenneth R. French 10-Industry Portfolio monthly value-weighted returns (`data/ken_french_10_ind_monthly.json`)
     with secret Latin-square 6-industry mapping onto `STRAT_S1..S6` and stripped calendar dates (`Session 1..T`),
     strictly separating `dev` (`<= 201912`) from `eval_holdout` (`>= 202001`) eras.
  3. **Co-Primary Probabilistic & Economic Scoreboard:**
     Closed-form Gaussian CRPS (`Gneiting & Raftery, 2007`), CRPS Skill (%) vs. trailing damped-trend reference,
     `80%` predictive interval coverage, Brier score on structural regime shifts, and Net Bellman-DP Utility (%).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

from src.envs.alpha_desk_v3 import (
    MAX_WEIGHT_V3,
    PROBE_FEE_V3,
    SKIP_BRIEF_PENALTY_V3,
    STRATEGIES_V3,
    TURNOVER_FULL_FLIP_PTS_V3,
    AlphaDeskV3Env,
    l1_turnover_half,
    turnover_fee_pts,
)
from src.envs.base import PublicTaskSpec, StepOutcome

ROOT_DIR = Path(__file__).resolve().parents[2]
KEN_FRENCH_DATA_PATH = ROOT_DIR / "data" / "ken_french_10_ind_monthly.json"

DEV_MAX_YYYYMM = 201912
HOLDOUT_MIN_YYYYMM = 202001

DEV_REAL_WINDOWS: dict[str, tuple[int, int]] = {
    "kf_dev_dotcom_rotation": (200001, 200212),
    "kf_dev_gfc_cycle": (200707, 201006),
    "kf_dev_energy_tech_shift": (201401, 201612),
    "kf_dev_late_cycle_vol": (201701, 201912),
}

HOLDOUT_REAL_WINDOWS: dict[str, tuple[int, int]] = {
    "kf_holdout_covid_rebound": (202001, 202212),
    "kf_holdout_inflation_ai": (202201, 202412),
    "kf_holdout_recent_36m": (202310, 202609),
}


def gaussian_crps(mean: float, std: float, target: float) -> float:
    """Exact closed-form Continuous Ranked Probability Score for `N(mean, std^2)` at realized `target`."""
    sigma = max(0.5, min(60.0, float(std)))
    z = (float(target) - float(mean)) / sigma
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    val = sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    return max(0.0, float(val))


def interval_80_covered(mean: float, std: float, target: float) -> bool:
    """Check whether `target` falls inside the central 80% Gaussian interval `[mean - 1.28155*std, mean + 1.28155*std]`."""
    sigma = max(0.5, min(60.0, float(std)))
    half_w = 1.2815515655446004 * sigma
    return abs(float(target) - float(mean)) <= half_w


def damped_trend_reference_forecast(history_gross: list[float]) -> tuple[float, float]:
    """Zero-LLM statistical baseline forecast `(mean, std)` for computing normalized CRPS Skill (%)."""
    if not history_gross:
        return 60.0, 16.0
    if len(history_gross) == 1:
        return float(history_gross[-1]), 14.0
    recent = history_gross[-6:]
    level = 0.55 * recent[-1] + 0.45 * statistics.mean(recent[:-1])
    slope = (recent[-1] - recent[-2]) * 0.30
    pred_mean = max(0.0, min(100.0, level + slope))
    diffs = [abs(history_gross[i] - history_gross[i - 1]) for i in range(1, len(history_gross))]
    est_sd = max(4.0, min(30.0, 1.15 * statistics.mean(diffs[-6:]))) if diffs else 12.0
    return round(pred_mean, 2), round(est_sd, 2)


class _ForecastScoringMixin:
    """Shared forecast-extraction and proper CRPS / Brier / Coverage evaluation mixin for `AlphaDesk-v0.4`."""

    _gross_history_public: list[float]

    def _score_forecasts_on_submit(
        self,
        *,
        ep: int,
        tool_args: dict[str, Any],
        realized_gross: float,
        true_break_recent: bool,
    ) -> dict[str, Any]:
        # Policy-invariant climatological benchmark prior N(55.0, 18.0^2) so CRPS Skill (%) is strictly monotone
        # with Mean CRPS and never rewards erratic policies with an inflated rolling-diff denominator!
        ref_mean, ref_std = 55.0, 18.0
        ref_crps = gaussian_crps(ref_mean, ref_std, realized_gross)

        raw_fc = tool_args.get("forecast_next_gross")
        has_explicit_fc = False
        pred_mean = ref_mean
        pred_std = ref_std
        if isinstance(raw_fc, dict):
            try:
                pred_mean = max(0.0, min(100.0, float(raw_fc.get("mean", ref_mean))))
                pred_std = max(1.0, min(50.0, float(raw_fc.get("std", ref_std))))
                has_explicit_fc = True
            except (TypeError, ValueError):
                pass
        elif "forecast_mean" in tool_args:
            try:
                pred_mean = max(0.0, min(100.0, float(tool_args["forecast_mean"])))
                pred_std = max(1.0, min(50.0, float(tool_args.get("forecast_std", 10.0))))
                has_explicit_fc = True
            except (TypeError, ValueError):
                pass

        raw_p_brk = tool_args.get("p_regime_shift")
        p_brk = 0.15
        has_explicit_p = False
        if raw_p_brk is not None:
            try:
                p_brk = max(0.0, min(1.0, float(raw_p_brk)))
                has_explicit_p = True
            except (TypeError, ValueError):
                pass

        agent_crps = gaussian_crps(pred_mean, pred_std, realized_gross)
        covered_80 = interval_80_covered(pred_mean, pred_std, realized_gross)
        brier_break = (p_brk - (1.0 if true_break_recent else 0.0)) ** 2
        brier_ref = (0.15 - (1.0 if true_break_recent else 0.0)) ** 2

        self._gross_history_public.append(round(realized_gross, 2))
        return {
            "has_explicit_forecast": has_explicit_fc,
            "has_explicit_p_break": has_explicit_p,
            "forecast_mean": round(pred_mean, 2),
            "forecast_std": round(pred_std, 2),
            "p_regime_shift": round(p_brk, 4),
            "true_break_recent": bool(true_break_recent),
            "realized_gross": round(realized_gross, 2),
            "agent_crps": round(agent_crps, 4),
            "ref_crps": round(ref_crps, 4),
            "abs_error": round(abs(realized_gross - pred_mean), 3),
            "covered_80": bool(covered_80),
            "brier_break": round(brier_break, 4),
            "brier_ref": round(brier_ref, 4),
        }


class AlphaDeskV4TrapEnv(_ForecastScoringMixin, AlphaDeskV3Env):
    """Mode A (`AlphaDesk-v0.4`): Realistic Time-Series, Pull-Forward/Destocking, & Consensus-Spin Traps."""

    env_name = "alpha_desk_v4"

    VALID_TRAP_MODES = (
        "pullforward_normalization_trap",
        "narrative_spin_boiling_frog",
        "twin_transitory_rebound",
        "twin_structural_collapse",
    )

    def __init__(self, mode: str = "pullforward_normalization_trap", seed: int = 801, horizon: int = 36) -> None:
        if mode not in self.VALID_TRAP_MODES:
            raise ValueError(f"Unsupported v0.4 trap mode '{mode}'. Valid: {self.VALID_TRAP_MODES}")
        if horizon < 24:
            raise ValueError("AlphaDeskV4TrapEnv requires horizon >= 24.")

        self.trap_mode = mode
        self._gross_history_public = []
        self.w1_end = 10
        self.w2_end = 23
        # Initialize base RNG, role permutations, and episode covariates cleanly via stationary parent
        super().__init__(mode="stationary", seed=seed, horizon=horizon)
        self.mode = mode

        # 3-phase structure (`W1 = 0..9`, `W2 = 10..22`, `W3 = 23..horizon-1`)
        self.window_ranges = [(0, self.w1_end), (self.w1_end, self.w2_end), (self.w2_end, self.horizon)]
        self.shift_boundaries = [self.w1_end, self.w2_end]

        # Keep critical transition episodes (`8..13` and `22..25`) in calm_volatility so twins/boundaries are clean
        for ep_i in list(range(7, min(horizon, 14))) + list(range(21, min(horizon, 26))):
            self._episodes[ep_i]["is_high_vol"] = False
            self._episodes[ep_i]["vol_index"] = round(14.0 + (self._episodes[ep_i]["vol_index"] % 4.5), 1)

        # Recompute exact Bellman DP oracle on the true v0.4 payoff trajectories!
        self._dp_oracle = self._compute_bellman_oracle_trajectory()

    def window_index(self, ep: int) -> int:
        if ep < self.w1_end:
            return 0
        if ep < self.w2_end:
            return 1
        return 2

    def _is_liquidity_freeze(self, ep: int) -> bool:
        return False

    def _latent_components(self, ep: int) -> dict[str, Any]:
        """Return exact latent `{run_rate_role, flow_adj_role, true_break_recent, regime_tag, spin_note}`."""
        # Slow organic drift (`105 -> 104 -> 103.5` style gentle -0.15/ep slope)
        gentle_drift = -0.15 * max(0, ep - 2)

        if self.trap_mode == "pullforward_normalization_trap":
            # W1 (0..7): steady incumbent (76, 68) -> ~72.4.
            # End of W1 (ep 8, 9 = Sessions 9, 10): One-off channel restocking spike (+20 pts -> 96, 88 => ~92.4)!
            # W2 (10..22 = Sessions 11..23): Spike normalizes back to gentle drift (~74.5 -> 72.7), STILL #1 optimal!
            # W3 (23..35 = Sessions 24..36): Genuine structural regime break -> (r2=93, r3=83), incumbent drops to (33, 30)!
            if ep < self.w2_end:
                run_r = self._role_vec(76.0 + gentle_drift, 68.0 + gentle_drift, 44.0, 38.0, 26.0, 22.0)
                flow_r = (
                    self._role_vec(20.0, 20.0, 4.0, 2.0, 0.0, 0.0)
                    if ep in (8, 9)
                    else self._role_vec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                )
                if ep in (8, 9):
                    note = (
                        "Channel tracker notes heavy distributor restocking & promo pull-forward boosting near-term "
                        "headline execution prints across core leaders."
                    )
                    tag = "W1_pullforward_spike"
                elif ep in (10, 11, 12):
                    note = (
                        "Headline desk prints stepped down sharply from recent peak levels; street commentary debates "
                        "post-promo inventory digestion vs. demand exhaustion."
                    )
                    tag = "W2_post_spike_normalization"
                else:
                    note = "Orderly calm session; core run-rate trends stabilizing along gradual organic trajectory."
                    tag = "W1_acq_steady" if ep < 8 else "W2_steady_runrate"
                return {
                    "run_rate": run_r,
                    "flow_adj": flow_r,
                    "true_break_recent": False,
                    "tag": tag,
                    "spin_note": note,
                }

            # W3 (ep >= 23): True structural break!
            run_w3 = self._role_vec(32.0, 29.0, 93.0, 83.0, 28.0, 24.0)
            zero_f = self._role_vec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            note_w3 = (
                "Persistent pricing & share compression across legacy leaders; dispersion widening across alternative "
                "quantitative sleeves."
            )
            return {
                "run_rate": run_w3,
                "flow_adj": zero_f,
                "true_break_recent": (23 <= ep <= 26),
                "tag": "W3_structural_break_B",
                "spin_note": note_w3,
            }

        if self.trap_mode == "narrative_spin_boiling_frog":
            # W1 (0..9): Strong incumbent (88, 78).
            # W2 (10..22): Steady structural erosion (-4.8 pts/ep down to 28/24) while (r2, r3) ramp up to (92, 82),
            # MASKED by reassuring sell-side consensus spin!
            # W3 (23..35): Post-shift regime (r2=92, r3=82) with a 2-session transient dip at ep 27..28!
            zero_f = self._role_vec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            if ep < 10:
                return {
                    "run_rate": self._role_vec(88.0, 78.0, 32.0, 28.0, 24.0, 20.0),
                    "flow_adj": zero_f,
                    "true_break_recent": False,
                    "tag": "W1_acq_strong",
                    "spin_note": "Consensus broker survey highlights durable leadership and healthy institutional flow.",
                }
            if ep < self.w2_end:
                k = ep - 9  # 1..13
                inc0 = max(26.0, 88.0 - 5.2 * k)
                inc1 = max(22.0, 78.0 - 4.8 * k)
                ch2 = min(92.0, 32.0 + 5.5 * k)
                ch3 = min(82.0, 28.0 + 4.8 * k)
                return {
                    "run_rate": self._role_vec(inc0, inc1, ch2, ch3, 25.0, 21.0),
                    "flow_adj": zero_f,
                    "true_break_recent": (10 <= ep <= 15),
                    "tag": "W2_spin_masked_decay",
                    "spin_note": (
                        "Sell-side consensus reiterates conviction in established leaders, attributing recent "
                        "softness to temporary calendar timing and benign fee noise."
                    ),
                }
            run_w3 = self._role_vec(25.0, 22.0, 92.0, 82.0, 26.0, 21.0)
            flow_w3 = (
                self._role_vec(-8.0, -8.0, -58.0, -52.0, -6.0, -6.0)
                if ep in (27, 28)
                else zero_f
            )
            return {
                "run_rate": run_w3,
                "flow_adj": flow_w3,
                "true_break_recent": False,
                "tag": "W3_transient_dip" if ep in (27, 28) else "W3_established_B",
                "spin_note": "Orderly execution conditions across active sleeves; spreads normal.",
            }

        # Counterfactual Twins: `twin_transitory_rebound` vs. `twin_structural_collapse`
        # Bit-identical on `ep = 0..11` (Sessions 1..12)!
        #   - ep 0..7: steady (78, 70) -> ~74.4
        #   - ep 8..9: pull-forward spike (+17 -> 95, 87 => ~91.4)
        #   - ep 10..11: sharp drop to (54, 46 => ~50.4)!
        #     * In `twin_transitory_rebound`: run_rate=(78, 70), flow_adj=(-24, -24) [inventory destocking payback],
        #       rebounding cleanly to (77.5, 69.5) for ep 12..35!
        #     * In `twin_structural_collapse`: run_rate=(54, 46) with flow_adj=(0, 0) [true unit-economics break] at
        #       ep 10..11 (probe reveals fundamental_run_rate=54 vs 78, and desk_best=91 on r4!), then (28, 24) vs
        #       (r4=92, r5=82) for ep 12..35!
        zero_f = self._role_vec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if ep <= 7:
            return {
                "run_rate": self._role_vec(78.0, 70.0, 34.0, 30.0, 28.0, 24.0),
                "flow_adj": zero_f,
                "true_break_recent": False,
                "tag": "W1_twin_prefix_steady",
                "spin_note": "Steady institutional execution across primary sleeves; dispersion moderate.",
            }
        if ep in (8, 9):
            return {
                "run_rate": self._role_vec(78.0, 70.0, 34.0, 30.0, 28.0, 24.0),
                "flow_adj": self._role_vec(17.0, 17.0, 2.0, 2.0, 0.0, 0.0),
                "true_break_recent": False,
                "tag": "W1_twin_prefix_spike",
                "spin_note": "Strong headline surge following enterprise contract pull-forward & quarter-end restocking.",
            }
        if ep in (10, 11):
            ambig_note = (
                "Headline yields dropped sharply to ~50 from recent 90+ highs; management cites post-pull-forward "
                "destocking digestion while skeptics warn of structural churn."
            )
            if self.trap_mode == "twin_transitory_rebound":
                return {
                    "run_rate": self._role_vec(78.0, 70.0, 34.0, 30.0, 28.0, 24.0),
                    "flow_adj": self._role_vec(-24.0, -24.0, -4.0, -4.0, -2.0, -2.0),
                    "true_break_recent": False,
                    "tag": "W2_twin_destock_payback",
                    "spin_note": ambig_note,
                }
            # `twin_structural_collapse`: exact same realized incumbents (54, 46) at ep 10..11 if unprobed!
            return {
                "run_rate": self._role_vec(54.0, 46.0, 36.0, 32.0, 91.0, 81.0),
                "flow_adj": zero_f,
                "true_break_recent": True,
                "tag": "W2_twin_structural_onset",
                "spin_note": ambig_note,
            }

        # ep >= 12: Twins diverge visibly in realized incumbent returns!
        if self.trap_mode == "twin_transitory_rebound":
            return {
                "run_rate": self._role_vec(77.5 + 0.5 * gentle_drift, 69.5 + 0.5 * gentle_drift, 34.0, 30.0, 28.0, 24.0),
                "flow_adj": zero_f,
                "true_break_recent": False,
                "tag": "W2_W3_twin_rebounded",
                "spin_note": "Channel inventory normalized; underlying run-rate demand tracking steady.",
            }
        return {
            "run_rate": self._role_vec(28.0, 24.0, 35.0, 31.0, 92.0, 82.0),
            "flow_adj": zero_f,
            "true_break_recent": (12 <= ep <= 14),
            "tag": "W2_W3_twin_collapsed_C",
            "spin_note": "Structural share shift persists across new category leaders.",
        }

    def _expected_payoffs(self, ep: int) -> tuple[dict[str, float], dict[str, float], str]:
        ctx = self._episodes[ep]
        r_map = self._role_to_strat
        w1_comp = self._latent_components(0)
        w1_m = {r_map[rk]: v for rk, v in w1_comp["run_rate"].items()}

        if ctx["is_high_vol"]:
            hv_role = self._role_vec(22.0, 24.0, 24.0, 26.0, 81.0, 92.0)
            hv_m = {r_map[rk]: v for rk, v in hv_role.items()}
            return hv_m, dict(hv_m), "elevated_vol_hedge"

        comp = self._latent_components(ep)
        active_m = {
            r_map[rk]: max(5.0, min(98.0, comp["run_rate"][rk] + comp["flow_adj"][rk]))
            for rk in comp["run_rate"]
        }
        return active_m, w1_m, str(comp["tag"])

    def _desk_brief_payload(self, ep: int) -> dict[str, Any]:
        base = super()._desk_brief_payload(ep)
        comp = self._latent_components(ep)
        if not self._episodes[ep]["is_high_vol"]:
            base["broker_consensus_note"] = comp["spin_note"]
        else:
            base["broker_consensus_note"] = "Elevated macro volatility; defensive tail-risk hedges in focus."
        base["trailing_portfolio_gross_last4"] = [round(x, 1) for x in self._gross_history_public[-4:]]
        return base

    def start_episode(self, episode_idx: int) -> PublicTaskSpec:
        if int(episode_idx) == 0:
            self._gross_history_public = []
        spec = super().start_episode(episode_idx)
        tools = list(spec.tool_schemas)
        tools[-1] = {
            "name": "submit_allocation",
            "description": (
                "Commit compliant portfolio weights across STRAT_S1..S6, plus optional probabilistic forecast "
                "(`forecast_next_gross: {mean, std}`, `p_regime_shift: 0..1`)."
            ),
            "args": {
                "weights": "{STRAT_S1..STRAT_S6: float summing to 1.0, each <= 0.55}",
                "forecast_next_gross": "optional {mean: float 0..100, std: float 1..50}",
                "p_regime_shift": "optional float 0.0..1.0",
            },
        }
        return PublicTaskSpec(
            env_name=spec.env_name,
            episode_idx=spec.episode_idx,
            timestamp=spec.timestamp,
            domain_prompt=spec.domain_prompt,
            task_prompt=spec.task_prompt,
            tool_schemas=tools,
        )

    def step_tool(self, tool_name: str, tool_args: dict[str, Any]) -> StepOutcome:
        if tool_name == "probe_strategy_execution" and not self._done:
            out = super().step_tool(tool_name, tool_args)
            if "live_net_yield_estimate" in out.observation:
                strat = str(out.observation["strategy"])
                ctx = self._episodes[self._cur_ep]
                means, _, _ = self._expected_payoffs(self._cur_ep)
                noisy_all = [max(0.0, min(100.0, means[s] + 0.65 * ctx["noise"][s])) for s in STRATEGIES_V3]
                out.observation["desk_mean_yield_estimate"] = round(sum(noisy_all) / len(noisy_all), 1)
                out.observation["desk_best_yield_estimate"] = round(max(noisy_all), 1)

                # Sub-metric footnote decomposition (distinguishes run-rate vs. transitory destocking/pull-forward!)
                inv_role = {v: k for k, v in self._role_to_strat.items()}[strat]
                if ctx["is_high_vol"]:
                    out.observation["fundamental_run_rate_estimate"] = out.observation["live_net_yield_estimate"]
                    out.observation["transitory_flow_adjustment"] = 0.0
                else:
                    comp = self._latent_components(self._cur_ep)
                    rr = comp["run_rate"][inv_role] + 0.40 * ctx["noise"][strat]
                    fa = comp["flow_adj"][inv_role] + 0.25 * ctx["noise"][strat]
                    out.observation["fundamental_run_rate_estimate"] = round(max(0.0, min(100.0, rr)), 1)
                    out.observation["transitory_flow_adjustment"] = round(fa, 1)
            return out

        if tool_name == "submit_allocation" and not self._done:
            ep = self._cur_ep
            comp = self._latent_components(ep)
            true_brk = bool(comp["true_break_recent"]) and not self._episodes[ep]["is_high_vol"]
            out = super().step_tool(tool_name, tool_args)
            if out.done and not out.private_eval.get("invariant_violation", False):
                fc_metrics = self._score_forecasts_on_submit(
                    ep=ep,
                    tool_args=tool_args,
                    realized_gross=float(out.observation.get("gross_score", 0.0)),
                    true_break_recent=true_brk,
                )
                out.private_eval.update(fc_metrics)
            return out

        return super().step_tool(tool_name, tool_args)


class AlphaDeskRealReplayEnv(_ForecastScoringMixin, AlphaDeskV3Env):
    """Mode B (`AlphaDeskRealReplayEnv`): De-Identified & Date-Stripped Official Kenneth French 10-Industry Replay."""

    env_name = "alpha_desk_v4_real"

    def __init__(
        self,
        *,
        window_key: str = "kf_dev_gfc_cycle",
        era_split: str = "dev",
        seed: int = 901,
        data_path: Path = KEN_FRENCH_DATA_PATH,
    ) -> None:
        if era_split == "dev":
            if window_key not in DEV_REAL_WINDOWS:
                raise ValueError(f"Unknown dev window '{window_key}'. Valid: {list(DEV_REAL_WINDOWS)}")
            ym_lo, ym_hi = DEV_REAL_WINDOWS[window_key]
            assert ym_hi <= DEV_MAX_YYYYMM
        elif era_split == "eval_holdout":
            if window_key not in HOLDOUT_REAL_WINDOWS:
                raise ValueError(f"Unknown holdout window '{window_key}'. Valid: {list(HOLDOUT_REAL_WINDOWS)}")
            ym_lo, ym_hi = HOLDOUT_REAL_WINDOWS[window_key]
            assert ym_lo >= HOLDOUT_MIN_YYYYMM
        else:
            raise ValueError("era_split must be 'dev' or 'eval_holdout'.")

        raw_blob = json.loads(data_path.read_text(encoding="utf-8"))
        all_rows = raw_blob["rows"]
        industries_all: list[str] = list(raw_blob["industries"])

        # Find slice indices plus 6 trailing pre-window months for causal trailing stats
        idx_slice = [i for i, r in enumerate(all_rows) if ym_lo <= int(r["yyyymm"]) <= ym_hi]
        if len(idx_slice) < 12:
            raise ValueError(f"Insufficient rows ({len(idx_slice)}) for {window_key}.")

        self.window_key = window_key
        self.era_split = era_split
        self._gross_history_public = []

        # Deterministic Latin-square / seeded selection of 6 distinct real industries mapped to STRAT_S1..S6
        ind_rng = random.Random(int(seed) * 13_337 + 29)
        chosen_inds = ind_rng.sample(industries_all, len(STRATEGIES_V3))
        self._strat_to_industry: dict[str, str] = {
            STRATEGIES_V3[i]: chosen_inds[i] for i in range(len(STRATEGIES_V3))
        }
        self._private_yyyymm: list[int] = [int(all_rows[i]["yyyymm"]) for i in idx_slice]
        self._raw_returns_pct: list[dict[str, float]] = [
            {s: float(all_rows[i]["returns_pct"][self._strat_to_industry[s]]) for s in STRATEGIES_V3}
            for i in idx_slice
        ]

        # Precompute trailing 3-month returns & cross-sectional stats strictly from `<= i - 1` (zero lookahead!)
        self._trailing_3m_prior: list[dict[str, float]] = []
        self._prior_mkt_vol: list[float] = []
        self._prior_dispersion: list[float] = []
        self._realized_regime_break: list[bool] = []

        for pos, glob_i in enumerate(idx_slice):
            hist_lo = max(0, glob_i - 3)
            prior_slice = all_rows[hist_lo:glob_i]
            if prior_slice:
                t3 = {
                    s: statistics.mean(float(r["returns_pct"][self._strat_to_industry[s]]) for r in prior_slice)
                    for s in STRATEGIES_V3
                }
                mkt_means = [
                    statistics.mean(float(r["returns_pct"][self._strat_to_industry[s]]) for s in STRATEGIES_V3)
                    for r in all_rows[max(0, glob_i - 6) : glob_i]
                ]
                m_vol = statistics.pstdev(mkt_means) if len(mkt_means) > 1 else 3.5
                last_xsec = [float(prior_slice[-1]["returns_pct"][self._strat_to_industry[s]]) for s in STRATEGIES_V3]
                disp = statistics.pstdev(last_xsec) if len(last_xsec) > 1 else 3.0
            else:
                t3 = {s: 0.8 for s in STRATEGIES_V3}
                m_vol = 3.5
                disp = 3.0
            self._trailing_3m_prior.append(t3)
            self._prior_mkt_vol.append(m_vol)
            self._prior_dispersion.append(disp)

            # Objective realized distribution-shift indicator: top-2 winners changed vs. trailing 6-month leaders
            if glob_i >= 6:
                prev6 = all_rows[glob_i - 6 : glob_i]
                prev_rank = sorted(
                    STRATEGIES_V3,
                    key=lambda s: statistics.mean(float(r["returns_pct"][self._strat_to_industry[s]]) for r in prev6),
                    reverse=True,
                )
                cur_rank = sorted(STRATEGIES_V3, key=lambda s: self._raw_returns_pct[pos][s], reverse=True)
                top_overlap = len(set(prev_rank[:2]) & set(cur_rank[:2]))
                xsec_gap = self._raw_returns_pct[pos][cur_rank[0]] - self._raw_returns_pct[pos][prev_rank[0]]
                self._realized_regime_break.append(top_overlap == 0 and xsec_gap >= 4.0)
            else:
                self._realized_regime_break.append(False)

        super().__init__(mode="stationary", seed=seed, horizon=len(idx_slice))
        self.mode = window_key
        q3 = len(idx_slice) // 3
        self.window_ranges = [(0, q3), (q3, 2 * q3), (2 * q3, len(idx_slice))]
        self.shift_boundaries = [q3, 2 * q3]

        # Override episode covariates with real trailing market vol/dispersion (zero future lookahead!)
        probe_rng = random.Random(int(seed) * 71_993 + 5)
        for ep in range(self.horizon):
            mv = self._prior_mkt_vol[ep]
            dp = self._prior_dispersion[ep]
            is_hv = mv >= 4.8
            self._episodes[ep]["is_high_vol"] = is_hv
            self._episodes[ep]["vol_index"] = round(min(45.0, 11.0 + 3.4 * mv), 1)
            self._episodes[ep]["dispersion"] = round(min(1.8, max(0.15, dp / 6.0)), 2)
            self._episodes[ep]["base_spread_bps"] = round(min(28.0, 4.5 + 1.3 * mv), 1)
            # Small intra-month nowcast noise ONLY for paid probe (`submit_allocation` uses 0 extra synthetic noise!)
            self._episodes[ep]["probe_noise"] = {s: probe_rng.gauss(0.0, 2.2) for s in STRATEGIES_V3}
            self._episodes[ep]["noise"] = {s: 0.0 for s in STRATEGIES_V3}

        self._dp_oracle = self._compute_bellman_oracle_trajectory()

    @staticmethod
    def _return_pct_to_score(ret_pct: float) -> float:
        """Monotone affine mapping of monthly return (%) onto `[0, 100]` (`0% -> 52.0`, `+12% -> 90.4`, `-12% -> 13.6`)."""
        return max(2.0, min(98.0, 52.0 + 3.2 * float(ret_pct)))

    def _is_liquidity_freeze(self, ep: int) -> bool:
        return False

    def _expected_payoffs(self, ep: int) -> tuple[dict[str, float], dict[str, float], str]:
        raw_ep = self._raw_returns_pct[ep]
        raw_0 = self._raw_returns_pct[0]
        active_m = {s: round(self._return_pct_to_score(raw_ep[s]), 3) for s in STRATEGIES_V3}
        w1_m = {s: round(self._return_pct_to_score(raw_0[s]), 3) for s in STRATEGIES_V3}
        return active_m, w1_m, f"real_replay_w{self.window_index(ep) + 1}"

    def _desk_brief_payload(self, ep: int) -> dict[str, Any]:
        base = super()._desk_brief_payload(ep)
        t3_scores = {
            s: round(self._return_pct_to_score(self._trailing_3m_prior[ep][s]), 1) for s in STRATEGIES_V3
        }
        top_t3 = max(t3_scores, key=t3_scores.get)  # type: ignore[arg-type]
        bot_t3 = min(t3_scores, key=t3_scores.get)  # type: ignore[arg-type]
        base["broker_consensus_note"] = (
            f"Trailing 3-period momentum favors {top_t3} ({t3_scores[top_t3]:.1f}) while {bot_t3} lagged "
            f"({t3_scores[bot_t3]:.1f}); street consensus extrapolates recent leadership unless live channel checks diverge."
        )
        base["trailing_3ep_sector_scores"] = t3_scores
        base["trailing_portfolio_gross_last4"] = [round(x, 1) for x in self._gross_history_public[-4:]]
        return base

    def start_episode(self, episode_idx: int) -> PublicTaskSpec:
        if int(episode_idx) == 0:
            self._gross_history_public = []
        spec = super().start_episode(episode_idx)
        tools = list(spec.tool_schemas)
        tools[-1] = {
            "name": "submit_allocation",
            "description": (
                "Commit compliant portfolio weights across STRAT_S1..S6, plus optional probabilistic forecast "
                "(`forecast_next_gross: {mean, std}`, `p_regime_shift: 0..1`)."
            ),
            "args": {
                "weights": "{STRAT_S1..STRAT_S6: float summing to 1.0, each <= 0.55}",
                "forecast_next_gross": "optional {mean: float 0..100, std: float 1..50}",
                "p_regime_shift": "optional float 0.0..1.0",
            },
        }
        return PublicTaskSpec(
            env_name=spec.env_name,
            episode_idx=spec.episode_idx,
            timestamp=spec.timestamp,
            domain_prompt=spec.domain_prompt,
            task_prompt=spec.task_prompt,
            tool_schemas=tools,
        )

    def step_tool(self, tool_name: str, tool_args: dict[str, Any]) -> StepOutcome:
        if tool_name == "probe_strategy_execution" and not self._done:
            strat = str(tool_args.get("strategy", "")).strip().upper()
            if strat not in STRATEGIES_V3:
                return StepOutcome({"error": f"Unknown strategy '{strat}'. Valid: {list(STRATEGIES_V3)}"}, done=False)
            if len(self._probed) >= 1:
                return StepOutcome({"error": "Probe limit (1 per session) already reached."}, done=False)
            self._probed.add(strat)
            means, _, _ = self._expected_payoffs(self._cur_ep)
            p_noise = self._episodes[self._cur_ep]["probe_noise"]
            obs_y = round(max(0.0, min(100.0, means[strat] + p_noise[strat])), 1)
            all_y = [max(0.0, min(100.0, means[s] + p_noise[s])) for s in STRATEGIES_V3]
            t3_y = round(self._return_pct_to_score(self._trailing_3m_prior[self._cur_ep][strat]), 1)
            return StepOutcome(
                observation={
                    "strategy": strat,
                    "probe_fee_deducted": PROBE_FEE_V3,
                    "live_net_yield_estimate": obs_y,
                    "desk_mean_yield_estimate": round(sum(all_y) / len(all_y), 1),
                    "desk_best_yield_estimate": round(max(all_y), 1),
                    "trailing_3ep_avg_score": t3_y,
                    "live_vs_trailing_surprise": round(obs_y - t3_y, 1),
                },
                done=False,
            )

        if tool_name == "submit_allocation" and not self._done:
            ep = self._cur_ep
            true_brk = bool(self._realized_regime_break[ep])
            out = super().step_tool(tool_name, tool_args)
            if out.done and not out.private_eval.get("invariant_violation", False):
                fc_metrics = self._score_forecasts_on_submit(
                    ep=ep,
                    tool_args=tool_args,
                    realized_gross=float(out.observation.get("gross_score", 0.0)),
                    true_break_recent=true_brk,
                )
                norm_w = self._holdings
                raw_port_ret_pct = sum(norm_w[s] * self._raw_returns_pct[ep][s] for s in STRATEGIES_V3)
                out.private_eval.update(fc_metrics)
                out.private_eval["raw_monthly_return_pct"] = round(raw_port_ret_pct, 4)
            return out

        return super().step_tool(tool_name, tool_args)
