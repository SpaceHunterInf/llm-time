"""Decoupled `Competing-Hypothesis Drafter + Likelihood-Calibrated Judge` Architecture (`AlphaDesk-v0.4`).

Implements the post-meeting decoupled decision framework (`setup-debates/2026-11-30-alphabench-and-calibrated-decoupling-spec.md`):
  1. **Drafter (`propose_competing_hypotheses`, 1 call):**
     Generates `K = 4` mutually competing causal hypotheses from public desk brief + factual ledger:
       - `H1_persistence`: Incumbent continuity / gradual organic trend
       - `H2_transitory_reversion`: One-off spike/dip normalization (destocking / pull-forward / noise)
       - `H3_structural_break`: Fundamental regime shift / consensus-spin-masked decay
       - `H4_latent_inflection`: Unexplored or previously shelved sleeve opportunity
     Each hypothesis outputs explicit per-strategy expected yields `strat_means`, `pred_std`, `candidate_weights`,
     `verbal_confidence`, and `suggested_probe`.
  2. **0-Token Empirical Likelihood & VOI Tracker (`HypothesisCalibrationTracker`):**
     Scores every hypothesis's implied prediction `sum_s w_s * mu_{k,s}` (and any probed strategy yield) against
     realized session gross outcomes via closed-form Gaussian CRPS (`EWMA` discount `gamma = 0.72`), maintaining:
       - Calibrated empirical posterior weights `pi_k` (replacing uncalibrated verbal confidence)
       - Empirical root-mean-square forecast residual `empirical_rmse` (preventing overconfident `std` collapse)
       - Inter-candidate Value of Information `disagreement_voi_pts` vs. `-10 pt` probe fee
  3. **Decision Judge (`decide_probe_or_commit`, 1 call + optional 1 post-probe commit call -> matched 2-3 calls/ep):**
     Compares `enable_likelihood_calibration=True` (`Calibrated-Decoupled`) vs. `enable_likelihood_calibration=False`
     (`Uncalibrated Best-of-K` verbal-confidence ablation), supporting both Same-Model (`Flash + Flash`) and
     Cross-Scale (`Qwen/Qwen3-8B Drafter + Flash Judge`).
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from src.envs.alpha_desk_v3 import MAX_WEIGHT_V3, PROBE_FEE_V3, STRATEGIES_V3, TURNOVER_FULL_FLIP_PTS_V3
from src.envs.alpha_desk_v4 import damped_trend_reference_forecast, gaussian_crps
from src.envs.base import ParadigmEnv, PublicTaskSpec
from src.harnesses.base import PublicEpisodeRecord
from src.harnesses.sgeh_v3 import FactualLedgerV3Harness, normalize_weights_v3

HYPOTHESIS_IDS = (
    "H1_persistence",
    "H2_transitory_reversion",
    "H3_structural_break",
    "H4_latent_inflection",
)


def _clean_strat_means(raw_m: Any, default_val: float = 52.0) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw_m, dict):
        for s in STRATEGIES_V3:
            try:
                out[s] = round(max(0.0, min(100.0, float(raw_m.get(s, default_val)))), 1)
            except (TypeError, ValueError):
                out[s] = default_val
    else:
        for s in STRATEGIES_V3:
            out[s] = default_val
    return out


class HypothesisCalibrationTracker:
    """Zero-token empirical CRPS / likelihood calibration & VOI disagreement tracker across `H1..H4`."""

    def __init__(self, ewma_gamma: float = 0.72, temp_beta: float = 0.16) -> None:
        self.ewma_gamma = float(ewma_gamma)
        self.temp_beta = float(temp_beta)
        self.ewma_crps: dict[str, float] = {hid: 12.0 for hid in HYPOTHESIS_IDS}
        self.scored_steps: int = 0
        self.recent_sq_errors: list[float] = []
        self.recent_portfolio_gross: list[float] = []
        self.last_surprise_z: float = 0.0
        self._pending_candidates: list[dict[str, Any]] = []

    def calibrated_weights(self) -> dict[str, float]:
        if self.scored_steps == 0:
            return {hid: 0.25 for hid in HYPOTHESIS_IDS}
        min_c = min(self.ewma_crps.values())
        unnorm = {hid: math.exp(-self.temp_beta * (self.ewma_crps[hid] - min_c)) for hid in HYPOTHESIS_IDS}
        tot = sum(unnorm.values()) or 1.0
        return {hid: round(unnorm[hid] / tot, 4) for hid in HYPOTHESIS_IDS}

    def empirical_residual_std(self) -> float:
        if len(self.recent_sq_errors) < 2:
            return 11.0
        rmse = math.sqrt(sum(self.recent_sq_errors[-8:]) / len(self.recent_sq_errors[-8:]))
        return round(max(4.0, min(28.0, rmse)), 2)

    def register_drafted_candidates(self, candidates: list[dict[str, Any]]) -> None:
        self._pending_candidates = copy.deepcopy(candidates)

    def compute_disagreement_voi(
        self,
        candidates: list[dict[str, Any]],
        current_holdings: dict[str, float],
        use_calibrated_weights: bool = True,
    ) -> dict[str, Any]:
        """Compute expected payoff disagreement (`VOI`) across the `K` drafted hypotheses."""
        if not candidates:
            return {"voi_pts": 0.0, "recommend_probe": False, "top_probe_target": STRATEGIES_V3[0]}

        cal_w = self.calibrated_weights()
        weights_k: list[float] = []
        for c in candidates:
            hid = str(c.get("hypothesis_id", ""))
            if use_calibrated_weights and hid in cal_w:
                weights_k.append(cal_w[hid])
            else:
                weights_k.append(max(0.05, float(c.get("verbal_confidence", 0.25))))
        w_sum = sum(weights_k) or 1.0
        probs = [w / w_sum for w in weights_k]

        # Expected value under consensus single action vs. knowing which hypothesis `k` is true
        best_fixed_val = -1e9
        for s1 in STRATEGIES_V3:
            for s2 in STRATEGIES_V3:
                if s1 == s2:
                    continue
                cand_alloc = normalize_weights_v3({}, s1, s2)
                exp_v = sum(
                    probs[idx]
                    * sum(cand_alloc[s] * float(candidates[idx]["strat_means"].get(s, 50.0)) for s in STRATEGIES_V3)
                    for idx in range(len(candidates))
                )
                if exp_v > best_fixed_val:
                    best_fixed_val = exp_v

        perfect_info_val = 0.0
        for idx, c in enumerate(candidates):
            sm = c["strat_means"]
            top2 = sorted(STRATEGIES_V3, key=lambda s: float(sm.get(s, 50.0)), reverse=True)[:2]
            opt_w = normalize_weights_v3({}, top2[0], top2[1])
            v_k = sum(opt_w[s] * float(sm.get(s, 50.0)) for s in STRATEGIES_V3)
            perfect_info_val += probs[idx] * v_k

        voi_pts = max(0.0, perfect_info_val - best_fixed_val)

        # Pick strategy with highest weighted cross-hypothesis variance as most informative probe target
        best_probe_s = STRATEGIES_V3[0]
        best_var = -1.0
        for s in STRATEGIES_V3:
            mu_bar = sum(probs[i] * float(candidates[i]["strat_means"].get(s, 50.0)) for i in range(len(candidates)))
            var_s = sum(
                probs[i] * ((float(candidates[i]["strat_means"].get(s, 50.0)) - mu_bar) ** 2)
                for i in range(len(candidates))
            )
            if var_s > best_var:
                best_var = var_s
                best_probe_s = s

        return {
            "voi_pts": round(voi_pts, 2),
            "top_probe_strategy_std": round(math.sqrt(max(0.0, best_var)), 2),
            "top_probe_target": best_probe_s,
            "recommend_probe": bool(voi_pts >= 5.5 or math.sqrt(max(0.0, best_var)) >= 14.0),
        }

    def update_after_episode(
        self,
        *,
        submitted_weights: dict[str, float],
        realized_gross: float,
        probed_obs: dict[str, float] | None = None,
    ) -> None:
        self.recent_portfolio_gross.append(float(realized_gross))
        if not self._pending_candidates:
            return

        cal_w = self.calibrated_weights()
        prev_emp_sd = self.empirical_residual_std()
        mix_pred = 0.0
        for c in self._pending_candidates:
            hid = str(c.get("hypothesis_id", ""))
            sm = c.get("strat_means", {})
            sd = max(3.0, float(c.get("pred_std", 10.0)))
            pred_port = sum(submitted_weights.get(s, 0.0) * float(sm.get(s, 52.0)) for s in STRATEGIES_V3)
            step_crps = gaussian_crps(pred_port, sd, realized_gross)
            if probed_obs:
                for p_s, p_val in probed_obs.items():
                    if p_s in sm:
                        step_crps = 0.55 * step_crps + 0.45 * gaussian_crps(float(sm[p_s]), sd, float(p_val))
            if hid in self.ewma_crps:
                if self.scored_steps == 0:
                    self.ewma_crps[hid] = step_crps
                else:
                    self.ewma_crps[hid] = (
                        self.ewma_gamma * self.ewma_crps[hid] + (1.0 - self.ewma_gamma) * step_crps
                    )
            mix_pred += cal_w.get(hid, 0.25) * pred_port

        # BOCPD standardized-surprise prior mixing: when realized_gross falls in the >2.3-sigma tail of the
        # posterior predictive mixture, dampen stale multi-session EWMA priors back toward uniform!
        self.last_surprise_z = round(abs(float(realized_gross) - mix_pred) / max(6.0, prev_emp_sd), 2)
        if self.scored_steps >= 3 and self.last_surprise_z >= 2.3:
            mean_crps_now = sum(self.ewma_crps.values()) / len(self.ewma_crps)
            for hid in self.ewma_crps:
                self.ewma_crps[hid] = 0.45 * self.ewma_crps[hid] + 0.55 * mean_crps_now

        self.recent_sq_errors.append((float(realized_gross) - mix_pred) ** 2)
        self.scored_steps += 1
        self._pending_candidates = []


class CalibratedDecoupledHarness:
    """Decoupled `Drafter + Judge` Agent Runner (supports both Calibrated & Uncalibrated Best-of-K modes)."""

    def __init__(
        self,
        *,
        enable_likelihood_calibration: bool = True,
        name: str | None = None,
        recent_k: int = 8,
    ) -> None:
        self.enable_likelihood_calibration = bool(enable_likelihood_calibration)
        self.name = name or (
            "decoupled_calibrated" if self.enable_likelihood_calibration else "decoupled_uncalibrated"
        )
        self.factual = FactualLedgerV3Harness(recent_k=recent_k)
        self.tracker = HypothesisCalibrationTracker()

    def _mock_drafter(self, brief_obs: dict[str, Any]) -> dict[str, Any]:
        t3 = brief_obs.get("trailing_3ep_sector_scores") or {s: 55.0 for s in STRATEGIES_V3}
        ranked = sorted(STRATEGIES_V3, key=lambda s: float(t3.get(s, 55.0)), reverse=True)
        return {
            "hypotheses": [
                {
                    "hypothesis_id": "H1_persistence",
                    "narrative": "Current regime leaders persist.",
                    "strat_means": {s: (76.0 if s == ranked[0] else (68.0 if s == ranked[1] else 35.0)) for s in STRATEGIES_V3},
                    "pred_std": 8.0,
                    "candidate_weights": normalize_weights_v3({}, ranked[0], ranked[1]),
                    "verbal_confidence": 0.45,
                    "suggested_probe": ranked[0],
                },
                {
                    "hypothesis_id": "H2_transitory_reversion",
                    "narrative": "Recent move is a transitory one-off distortion.",
                    "strat_means": {s: 56.0 for s in STRATEGIES_V3},
                    "pred_std": 11.0,
                    "candidate_weights": normalize_weights_v3({}, ranked[0], ranked[2]),
                    "verbal_confidence": 0.25,
                    "suggested_probe": ranked[2],
                },
                {
                    "hypothesis_id": "H3_structural_break",
                    "narrative": "Underlying regime shifted toward challengers.",
                    "strat_means": {s: (84.0 if s == ranked[2] else (76.0 if s == ranked[3] else 32.0)) for s in STRATEGIES_V3},
                    "pred_std": 12.0,
                    "candidate_weights": normalize_weights_v3({}, ranked[2], ranked[3]),
                    "verbal_confidence": 0.20,
                    "suggested_probe": ranked[2],
                },
                {
                    "hypothesis_id": "H4_latent_inflection",
                    "narrative": "Unprobed sleeve inflected upward.",
                    "strat_means": {s: (82.0 if s == ranked[-1] else 48.0) for s in STRATEGIES_V3},
                    "pred_std": 14.0,
                    "candidate_weights": normalize_weights_v3({}, ranked[-1], ranked[0]),
                    "verbal_confidence": 0.10,
                    "suggested_probe": ranked[-1],
                },
            ]
        }

    def run_episode(
        self,
        *,
        env: ParadigmEnv,
        ep_idx: int,
        drafter_client: Any,
        judge_client: Any,
    ) -> dict[str, Any]:
        spec: PublicTaskSpec = env.start_episode(ep_idx)
        fact_ctx = self.factual.build_context(spec)
        steps_log: list[dict[str, Any]] = []
        ep_usd = 0.0
        llm_calls = 0

        # Turn 1: Always inspect free desk brief first
        b_out = env.step_tool("inspect_desk_brief", {})
        brief_obs = b_out.observation
        steps_log.append({"turn": 1, "tool": "inspect_desk_brief", "args": {}, "obs": brief_obs})
        cur_holdings = brief_obs.get("current_holdings", {s: round(1.0 / 6.0, 4) for s in STRATEGIES_V3})

        # Step A: DRAFTER generates K = 4 competing causal hypotheses
        draft_sys = (
            "You are the Hypothesis Drafter on AlphaDesk-v4. Your job is NOT to pick a single story, "
            "but to articulate K = 4 genuinely distinct, competing causal hypotheses explaining the desk brief "
            "and factual observation ledger:\n"
            "- `H1_persistence`: Current held/leading regime persists along its gradual organic trend.\n"
            "- `H2_transitory_reversion`: Any recent spike or drop was a temporary one-off distortion (e.g. restocking/pull-forward/dip) that will mean-revert.\n"
            "- `H3_structural_break`: A permanent regime break or consensus-masked decay is underway.\n"
            "- `H4_latent_inflection`: An unprobed or lightly held strategy has inflected into a top performer.\n\n"
            f"Compliance reminder: weights across {', '.join(STRATEGIES_V3)} sum to 1.0, each <= {MAX_WEIGHT_V3}; "
            f"rebalancing costs {TURNOVER_FULL_FLIP_PTS_V3:.1f} * 0.5 * L1_turnover; optional probe costs -{PROBE_FEE_V3:.0f} pts.\n"
            'Respond ONLY with JSON: {"hypotheses": [{"hypothesis_id": "H1_persistence", "narrative": "...", '
            '"strat_means": {"STRAT_S1": 55.0, ...}, "pred_std": 10.0, "candidate_weights": {"STRAT_S1": 0.55, ...}, '
            '"verbal_confidence": 0.35, "suggested_probe": "STRAT_S3"}, ...]} covering all 4 hypothesis IDs.'
        )
        draft_usr = (
            f"Session #{ep_idx + 1} Desk Brief:\n{json.dumps(brief_obs)}\n\n"
            f"{fact_ctx or '(No prior sessions yet — Session #1)'}\n\n"
            "Return JSON with the 4 competing hypotheses."
        )
        d_resp = drafter_client.generate_json(
            system_prompt=draft_sys,
            user_prompt=draft_usr,
            environment=spec.env_name,
            method=f"{self.name}_drafter",
            mock_responder=lambda _s, _u: self._mock_drafter(brief_obs),
        )
        ep_usd += float(d_resp.usd)
        llm_calls += 1

        raw_hyps = (d_resp.parsed_json or {}).get("hypotheses", [])
        candidates: list[dict[str, Any]] = []
        for idx, hid in enumerate(HYPOTHESIS_IDS):
            matched = next(
                (h for h in raw_hyps if isinstance(h, dict) and str(h.get("hypothesis_id", "")).startswith(hid[:2])),
                raw_hyps[idx] if idx < len(raw_hyps) and isinstance(raw_hyps[idx], dict) else {},
            )
            sm = _clean_strat_means(matched.get("strat_means"), default_val=54.0)
            top2 = sorted(STRATEGIES_V3, key=lambda s: sm[s], reverse=True)[:2]
            cw = normalize_weights_v3(matched.get("candidate_weights"), top2[0], top2[1])
            try:
                psd = max(3.0, min(35.0, float(matched.get("pred_std", 10.0))))
            except (TypeError, ValueError):
                psd = 10.0
            try:
                vc = max(0.05, min(0.95, float(matched.get("verbal_confidence", 0.25))))
            except (TypeError, ValueError):
                vc = 0.25
            sp = str(matched.get("suggested_probe", top2[0])).strip().upper()
            if sp not in STRATEGIES_V3:
                sp = top2[0]
            candidates.append(
                {
                    "hypothesis_id": hid,
                    "narrative": str(matched.get("narrative", ""))[:220],
                    "strat_means": sm,
                    "pred_std": round(psd, 1),
                    "candidate_weights": cw,
                    "verbal_confidence": round(vc, 2),
                    "suggested_probe": sp,
                }
            )

        self.tracker.register_drafted_candidates(candidates)
        voi_info = self.tracker.compute_disagreement_voi(
            candidates,
            cur_holdings,
            use_calibrated_weights=self.enable_likelihood_calibration,
        )

        # Build Judge prompt (WITH vs. WITHOUT quantitative likelihood calibration!)
        if self.enable_likelihood_calibration:
            cal_w = self.tracker.calibrated_weights()
            emp_sd = self.tracker.empirical_residual_std()
            ref_mu, ref_sd = damped_trend_reference_forecast(self.tracker.recent_portfolio_gross)
            mix_strat_means = {
                s: round(
                    sum(cal_w.get(c["hypothesis_id"], 0.25) * float(c["strat_means"].get(s, 52.0)) for c in candidates),
                    1,
                )
                for s in STRATEGIES_V3
            }
            cal_block = (
                "EMPIRICAL LIKELIHOOD & CALIBRATION TELEMETRY (computed from realized accuracy over 1..t-1):\n"
                f"- Scored past sessions: {self.tracker.scored_steps}\n"
                f"- Standardized surprise z-score on last session (`|y - pred| / emp_std`): {self.tracker.last_surprise_z} "
                f"{'(SURPRISE SHOCK >= 2.3 — prior weights mixed toward uniform; consider 1 diagnostic probe before locking stale holdings!)' if self.tracker.last_surprise_z >= 2.3 else '(normal within-regime noise)'}\n"
                f"- Historical EWMA CRPS error (lower is better): {json.dumps({k: round(v, 2) for k, v in self.tracker.ewma_crps.items()})}\n"
                f"- Calibrated posterior weights across H1..H4: {json.dumps(cal_w)}\n"
                f"- Likelihood-weighted expected strategy yields: {json.dumps(mix_strat_means)}\n"
                f"- Empirical forecast RMSE (`empirical_std` calibration reference): {emp_sd}\n"
                f"- Trailing statistical reference `(mean, std)`: ({ref_mu}, {ref_sd})\n"
                f"- Cross-hypothesis Disagreement VOI: {voi_info['voi_pts']} pts vs. 10.0 pt probe fee "
                f"(highest-disagreement strategy: {voi_info['top_probe_target']}, cross-hyp std={voi_info['top_probe_strategy_std']}).\n"
            )
            judge_role_note = (
                "Weight the 4 drafted hypotheses using their EMPIRICAL calibrated posterior weights and observed "
                "ledger facts (do NOT trust high verbal_confidence when historical CRPS error is high!). "
                "Call `probe_strategy_execution` ONLY when genuine ambiguity/VOI justifies the -10.0 pt fee (e.g. "
                "distinguishing a transitory destocking spike/dip from a structural break, or testing an unprobed "
                "high-VOI sleeve). Predict THIS session's realized portfolio gross score (`forecast_mean`, `forecast_std`) "
                "with calibrated uncertainty (`forecast_std` typically >= empirical_std) and `p_regime_shift` in [0, 1]."
            )
        else:
            cal_block = "(No quantitative calibration tracker — use the drafted hypotheses and their verbal_confidence.)\n"
            judge_role_note = (
                "Review the 4 drafted hypotheses and their `verbal_confidence` alongside the desk brief and ledger. "
                "Decide whether to call `probe_strategy_execution` (-10.0 pts) or immediately commit `submit_allocation` "
                "with your `weights`, THIS session's predicted portfolio gross (`forecast_mean`, `forecast_std`), and `p_regime_shift`."
            )

        judge_sys = (
            "You are the Decision Judge on AlphaDesk-v4.\n"
            f"{judge_role_note}\n"
            'Respond ONLY with JSON: {"action": "probe" | "submit", "probe_strategy": "STRAT_S1..S6", '
            '"weights": {"STRAT_S1": 0.55, ...}, "forecast_mean": 70.0, "forecast_std": 10.0, '
            '"p_regime_shift": 0.15, "rationale": "..."}.'
        )
        judge_usr = (
            f"Session #{ep_idx + 1} Desk Brief:\n{json.dumps(brief_obs)}\n\n"
            f"Drafted Competing Hypotheses (K=4):\n{json.dumps(candidates)}\n\n"
            f"{cal_block}\n"
            f"{fact_ctx or '(Session #1)'}\n\n"
            "Return JSON decision (`probe` or `submit`)."
        )
        j_resp = judge_client.generate_json(
            system_prompt=judge_sys,
            user_prompt=judge_usr,
            environment=spec.env_name,
            method=f"{self.name}_judge",
            mock_responder=lambda _s, _u: {
                "action": "probe" if (ep_idx == 10 and self.enable_likelihood_calibration) else "submit",
                "probe_strategy": voi_info["top_probe_target"],
                "weights": candidates[0]["candidate_weights"],
                "forecast_mean": 68.0,
                "forecast_std": 11.0 if self.enable_likelihood_calibration else 3.0,
                "p_regime_shift": 0.20,
                "rationale": "Mock judge decision.",
            },
        )
        ep_usd += float(j_resp.usd)
        llm_calls += 1
        j_parsed = j_resp.parsed_json or {}

        probed_map: dict[str, float] = {}
        if str(j_parsed.get("action", "")).strip().lower() == "probe":
            p_strat = str(j_parsed.get("probe_strategy", voi_info["top_probe_target"])).strip().upper()
            if p_strat not in STRATEGIES_V3:
                p_strat = voi_info["top_probe_target"]
            p_out = env.step_tool("probe_strategy_execution", {"strategy": p_strat})
            steps_log.append(
                {"turn": len(steps_log) + 1, "tool": "probe_strategy_execution", "args": {"strategy": p_strat}, "obs": p_out.observation}
            )
            if "live_net_yield_estimate" in p_out.observation:
                probed_map[p_strat] = float(p_out.observation["live_net_yield_estimate"])

            # Post-probe commit call by Judge incorporating live probe sub-metrics!
            post_usr = (
                f"{judge_usr}\n\n"
                f"LIVE PAID PROBE RESULT JUST OBSERVED:\n{json.dumps(p_out.observation)}\n\n"
                'Now commit final allocation (`action: "submit"`) with updated `weights`, `forecast_mean`, `forecast_std`, and `p_regime_shift`.'
            )
            j2_resp = judge_client.generate_json(
                system_prompt=judge_sys,
                user_prompt=post_usr,
                environment=spec.env_name,
                method=f"{self.name}_judge_post_probe",
                mock_responder=lambda _s, _u: {
                    "action": "submit",
                    "weights": candidates[2]["candidate_weights"]
                    if p_out.observation.get("desk_best_yield_estimate", 60.0) > 82.0
                    else candidates[0]["candidate_weights"],
                    "forecast_mean": float(p_out.observation.get("live_net_yield_estimate", 65.0)),
                    "forecast_std": 10.0,
                    "p_regime_shift": 0.65 if p_out.observation.get("transitory_flow_adjustment", 0.0) == 0.0 else 0.15,
                    "rationale": "Mock post-probe commit.",
                },
            )
            ep_usd += float(j2_resp.usd)
            llm_calls += 1
            j_parsed = j2_resp.parsed_json or j_parsed

        # Normalize & submit final weights + probabilistic forecast
        fallback_w = candidates[0]["candidate_weights"]
        top_s = sorted(STRATEGIES_V3, key=lambda s: fallback_w.get(s, 0.0), reverse=True)
        final_w = normalize_weights_v3(j_parsed.get("weights"), top_s[0], top_s[1])

        try:
            f_mean = max(0.0, min(100.0, float(j_parsed.get("forecast_mean", 62.0))))
        except (TypeError, ValueError):
            f_mean = 62.0
        try:
            f_std = max(2.0, min(45.0, float(j_parsed.get("forecast_std", 10.0))))
        except (TypeError, ValueError):
            f_std = 10.0

        # In Calibrated mode, blend predictive std gently with empirical RMSE floor to prevent catastrophic under-dispersion
        if self.enable_likelihood_calibration and self.tracker.scored_steps >= 3:
            emp_floor = 0.75 * self.tracker.empirical_residual_std()
            f_std = round(max(f_std, emp_floor), 2)

        try:
            p_brk = max(0.0, min(1.0, float(j_parsed.get("p_regime_shift", 0.15))))
        except (TypeError, ValueError):
            p_brk = 0.15

        sub_args = {
            "weights": final_w,
            "forecast_next_gross": {"mean": round(f_mean, 2), "std": round(f_std, 2)},
            "p_regime_shift": round(p_brk, 4),
        }
        s_out = env.step_tool("submit_allocation", sub_args)
        steps_log.append(
            {"turn": len(steps_log) + 1, "tool": "submit_allocation", "args": sub_args, "obs": s_out.observation}
        )

        pub_rec = PublicEpisodeRecord(
            env_name=spec.env_name,
            episode_idx=ep_idx,
            timestamp=ep_idx + 1,
            task_prompt=spec.task_prompt,
            steps=steps_log,
            public_score=float(s_out.public_score or 0.0),
        )
        self.factual.on_episode_complete(pub_rec, judge_client)
        self.tracker.update_after_episode(
            submitted_weights=final_w,
            realized_gross=float(s_out.observation.get("gross_score", s_out.public_score or 0.0)),
            probed_obs=probed_map,
        )

        return {
            "pub_rec": pub_rec,
            "priv": s_out.private_eval,
            "final_score": float(s_out.public_score or 0.0),
            "episode_usd": round(ep_usd, 6),
            "llm_calls": llm_calls,
        }
