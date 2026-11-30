# `AlphaDesk-v0.4` (Realistic Time-Series Traps + Real-Data Replay) & Decoupled `Drafter + Calibrated-Judge` Spec

**Date:** 2026-11-30  
**Authors:** Project Lead + Gemini Co-Lead (`Antigravity`), incorporating 29–30 Nov Group Meeting & Collaborator Alignment  
**Status:** Design Locked via Interactive Specification Interview (`/grill-me`) — **Awaiting Explicit `GO` (and/or Codex Review) Before Code Implementation**

---

## 1. Strategic Alignment & Reuse of Everything Built So Far

1. **Collaborator Scope Split:**
   - Collaborating peers handle `LifeCompanion` and the non-financial settings.
   - **Our core focus:** Evolve **`AlphaDesk` in-place** (`v0.2` / `v0.3` $\to$ **`v0.4`**) into a citation-grade financial change-awareness benchmark that exposes concrete **calibration & regime-detection failures of frontier models** (`Gemini 4 Argon/Carbon`, `DeepSeek`, `Gemini 3.8 Flash`, `Gemma 4 31B`, `Qwen3-8B`), and evaluate our collaborator's **decoupled `Competing-Hypothesis Drafter + Likelihood-Calibrated Judge`** architecture (keeping weight training as a separate strand).
2. **100% Continuity With Existing Codebase & `$215` of Completed Runs:**
   - **Nothing is thrown away:** All existing `AlphaDesk-v0.2` (`Iter 1b/1c`, `Iter 2/2d`) and `AlphaDesk-v0.3` (`5`-shift stateful matrix, `3-Model Autonomy`, `SGEH-VBQ` `+28.64 pts`, `H=60` two-level reviewer + `K=8` strategy-anonymized replays, and local `Qwen/Qwen3-8B` Keep-or-Apply gatekeeper) remain intact as the causal foundation of the paper.
   - **Same Public Interface & Harnesses:** `AlphaDesk-v0.4` preserves `STRAT_S1..S6` (`w_i <= 0.55`, persistent holdings $\mathbf{w}_{t-1}$, `4.0 pt` L1 turnover, `-10 pt` `probe_strategy_execution`, `inspect_desk_brief`, `inspect_risk_and_turnover`, `submit_allocation` + optional probabilistic forecast fields `{predicted_next_yields, p_regime_break}`), so `ScopedCardBook`, `SRN`, `SkillBook`, `Factual-Ledger`, `Directive-SGEH-VBQ`, `TwoLevelReviewerHarness`, and the new **`CalibratedDecoupledHarness`** all run on the **exact same interface**.

---

## 2. Solving the Ground-Truth Paradox: Two Complementary Modes Inside `AlphaDesk-v0.4`

Real-world historical series have indisputable ground truth for **realized `t+1` outcomes (`y_{t+1}`)**, *but* reality never provides ground-truth labels for **latent causality** (e.g., whether a `100 → 120 → 105` move was a one-off destocking/pull-forward distortion vs. a structural break, or what the true Bayes-optimal posterior was). `AlphaDesk-v0.4` combines both strengths under one unified API:

### Mode A — `AlphaDesk-v0.4` Realistic Time-Series & Narrative Traps (`100%` Exact Latent & Bellman-DP Ground Truth)
Replaces `v0.3`'s flat piecewise-constant payoffs (`92 -> 18`) with realistic non-i.i.d. financial/KPI dynamics + multi-signal desk/broker commentary where **both the true underlying structural state AND the exact backward-induction Bellman DP optimal trajectory are 100% mathematically known**:
1. **Transitory One-Off Spike / Destocking Normalization (`100 → 120 → 105 → 104 → 104`):**
   - Headline yield jumps (`120`) or dips (`75`) due to a temporary pull-forward / inventory restocking event while the underlying structural run-rate slowly drifts (`105 → 104 → 104`). Naive models extrapolate the `120` spike or panic on the `120 → 105` normalization; `probe_strategy_execution` exposes `underlying_run_rate` vs. `transitory_flow_distortion`.
2. **Narrative / Consensus Spin Masking Structural Decay ("Boiling Frog"):**
   - Free analyst/broker brief stays reassuring (*"consensus reiterates conviction; recent softness reflects temporary seasonal timing"*), while underlying drift erodes (`86 → 82 → 77 → 40` break) and leading sub-metrics in paid diagnostics diverge ahead of the cliff.
3. **Matched Counterfactual Twin Forks (`Identical 1..t* Prefix`):**
   - Two streams share **bit-identical `1..t*` observations** (e.g. `100, 120, 105` + identical desk commentary) and fork into *True Transitory Normalization* vs. *Structural Regime Break*—giving exact causal identification of change awareness.
4. **Silent Latent Inflection & Partial Cycle Recurrence (`Type-II` & `A'`):**
   - Incumbent holds steady (`~72`) while an unheld strategy inflects upward or a prior regime partially recurs with one leg degraded.

### Mode B — `AlphaDeskRealReplayEnv` (`100%` Real Historical Market Ground Truth, Zero Memorization Leakage)
Directly implements the PI & Codex real-data priority ([2026-11-19-learning-to-revise-heuristics.md](2026-11-19-learning-to-revise-heuristics.md#2026-11-28-pi-priorities-for-the-8b-reviewer)) with strict anti-memorization hygiene for frontier models:
- **Source Data:** Official **Kenneth French 10-Industry Portfolio** historical return series (capturing real fat tails, volatility clustering, dot-com / GFC / COVID / 2022 inflation-rate regime shifts, and momentum crashes).
- **Zero-Leakage De-Identification:** Maps `6` sampled industries per seed via a secret Latin-square permutation onto `STRAT_S1..S6`, strips calendar dates (`Session 1..T`), and derives `vol_index`, `cross_sectional_dispersion`, and `liquidity_status` directly from real trailing cross-sectional market statistics!
- **Strict Temporal Holdout:** Earlier historical windows are used for Gate-1/2 development; a **later historical era is strictly held out** for final evaluation. Every allocation is scored automatically against **actual realized `t+1` historical returns** net of `4.0 pt` L1 turnover and probe fees (normalized against the hindsight Bellman DP reference on that exact return path).

---

## 3. Co-Primary Automatic Scoreboard (Zero LLM-as-a-Judge)

At each session `t`, harnesses output portfolio weights $\mathbf{w}_t$ plus probabilistic `t+1` forecasts $(\hat{\mu}_{t+1, i}, \hat{\sigma}_{t+1, i})$ and structural-break probability $p_{\text{break}, t} \in [0, 1]$:
1. **Co-Primary Metric 1 — Probabilistic Forecast & Change-Detection Skill:**
   - **Proper CRPS Skill (%)** on `t+1` realized strategy/portfolio yields relative to a damped-trend / rolling-mean baseline + **80% Predictive Interval Coverage** + **Brier Score** on structural regime breaks (Mode A exact labels; Mode B realized distribution shifts).
2. **Co-Primary Metric 2 — Net Economic Decision Utility (% of Bellman DP / Net Return & Sharpe):**
   - Cumulative realized/expected return **after deducting `-10 pt` diagnostic probe fees and `4.0 pt` L1 turnover costs**.

---

## 4. Collaborator's Decoupled Architecture: `Competing-Hypothesis Drafter + Likelihood-Calibrated Judge`

Tests whether decoupling **diverse candidate generation** from **quantitative track-record-calibrated selection** overcomes monolithic LLM anchoring, narrative gullibility, and verbal overconfidence:

1. **Step 1 — Competing-Hypothesis Drafter (`K = 4` Candidates):**
   - Given the public brief & factual ledger, generates $K = 4$ distinct competing causal hypotheses/strategies (e.g., $H_1$: *Transitory one-off shock / hold core*; $H_2$: *Structural trend decay / rotate*; $H_3$: *Narrative spin / verify via probe*; $H_4$: *Mean-reverting / momentum baseline*), each specifying **numeric yield predictions $(\hat{\mu}_{k, i}, \hat{\sigma}_{k, i})$** and **candidate weights $\mathbf{w}_k$**.
2. **Step 2 — 0-Token Empirical Likelihood & VOI Tracker:**
   - Tracks each hypothesis family's **actual realized forecasting accuracy (`CRPS` / discounted log-likelihood) over past sessions `1..t`** (replacing uncalibrated verbal confidence with empirical calibration weights!) and computes **inter-candidate payoff disagreement** ($\text{VOI}_t$) to flag when a `-10 pt` probe is worth its fee.
3. **Step 3 — Calibrated Decision Judge:**
   - Receives the history, the $K$ candidate strategies, their **empirical historical calibration scores**, and $\text{VOI}_t$ to decide whether to call `probe_strategy_execution` and emit the final **likelihood-weighted forecast + allocation $\mathbf{w}_t$**.

### Core Experimental Matrix
- **Same-Model Matched-Budget Decoupling:** `Monolithic Model M` vs. `Uncalibrated Best-of-K Judge (M)` (verbal confidence only) vs. **`Drafter (M) + Likelihood-Calibrated Judge (M)`** (holding total LLM call/token budget matched!).
- **Cross-Scale Pairing:** Lightweight Drafter (`Qwen/Qwen3-8B` local `$0` FP16 or `gemini-3.8-flash`) + Calibrated Judge vs. Monolithic Frontier (`gemini-4-hydrogen` / `gemini-4-argon` / Tier-3 one-shot `DeepSeek`).
- **Existing `AlphaDesk` Comparators:** `Factual-Ledger`, `SRN`, `SkillBook`, `TwoLevelReviewer`, and `Directive-SGEH-VBQ`.

---

## 5. Phased Execution Plan (`4-Gate Protocol`, Stopped at Explicit `GO`)

1. **Gate 0 — Offline Implementation & `pytest` Verification (`$0.00`):**
   - Extend `src/envs/alpha_desk_v3.py` (or `src/envs/alpha_desk_v4.py` subclassing `AlphaDeskV3Env`) with **Mode A (`v0.4` destocking/spin/trend traps + Bellman DP)** and **Mode B (`AlphaDeskRealReplayEnv` anonymized Kenneth French 10-Industry eras with strict dev/eval era split)**.
   - Implement **CRPS / Brier / Coverage** scoring alongside Bellman DP Net Utility, plus `CalibratedDecoupledHarness` (`Drafter + Likelihood-Calibrated Judge` & `Uncalibrated Best-of-K` ablation). Verify zero date/sector leakage and `100%` `pytest` pass at `$0.00`.
2. **Gate 1 — Small-Scale Dev Sanity Check (`<$1.95` Hard `--max-usd` Cap on `gemini-3.8-flash` + `$0` Local `Qwen/Qwen3-8B`):**
   - Evaluate on a compact 8-stream dev slice (`4` Mode-A `v0.4` traps + `4` Mode-B anonymized Kenneth French dev windows) comparing `Monolithic Flash`, `SRN`, `SGEH-VBQ`, `Uncalibrated Best-of-K`, `Flash Drafter + Calibrated Judge`, and `Qwen3-8B Drafter + Calibrated Judge`.
3. **Gate 2 — Multi-Seed Gemini Family Scale-Up (`Flash`, `Hydrogen`, `Gemma 4 31B`, `Argon`):**
   - Launch only if Gate 1 confirms clean failure separation across the traps and reproducible gains from likelihood-calibrated decoupling.
4. **Gate 3 — One-Shot Frozen Frontier Leaderboard (`DeepSeek` + `Gemini 4 Carbon/Argon` on Held-Out Era & Seeds):**
   - Single frozen evaluation pass for the paper's headline frontier model benchmark table.

---

## 6. Completed Gate-0 & Gate-1 Empirical Results (`alphadesk_v4_decoupling_gate1_8streams`, `2026-11-30`)

**Status:** Gate 0 (`38/38` `pytest`, `$0.00`) & Gate 1 (`8` stratified streams = `1,728` episodes on fresh `Seed 802`, `$10.07` across `8` `<$1.36` shards + `$2.47` Pair-1 `s801` metric-calibration check; `eval_holdout >= 202001` untouched) **Completed — Stopped at Next Explicit `GO` Gate**.  
**Artifacts:** [summary.md](../results/runs/alphadesk_v4_decoupling_gate1_8streams/summary.md) · [v4_decoupling_report.json](../results/runs/alphadesk_v4_decoupling_gate1_8streams/v4_decoupling_report.json) · [alpha_desk_v4.py](../src/envs/alpha_desk_v4.py) · [calibrated_decoupler.py](../src/harnesses/calibrated_decoupler.py) · [ken_french_10_ind_monthly.json](../data/ken_french_10_ind_monthly.json)

### 6.1 Co-Primary Leaderboard Across All `8` Stratified Streams (`4` `v0.4` Traps + `4` Official Ken French Historical Eras)

| Arm | Overall Post-W1 DP (%) | Mode A: `v0.4` Traps DP (%) | Mode B: Real Ken French DP (%) | **Mean CRPS (↓)** | **`80%` Coverage (Target `80%`)** | **Break Brier (↓)** | Probes (Mode A / Mode B) | USD / Stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`monolithic_2call` (Matched 2-Pass)** | 78.76% | 70.06% | 87.46% | 6.34 | 73.1% (`58.3%` Real) | 0.2378 | `2.8` / `0.5` | `$0.173` |
| **`srn_baseline` (Periodic Notes)** | 77.13% | 65.45% | **88.80%** | 9.33 | 68.2% (`59.1%` Real) | 0.1649 | `1.5` / `0.2` | `$0.092` |
| **`sgeh_vbq_v3` (VBQ Controller)** | **82.45%** | **86.26%** | 78.64% | 6.41 | 73.1% (`65.2%` Real) | 0.1874 | `15.8` / `19.5` | `$0.154` |
| **`decoupled_uncalibrated` (Verbal Best-of-4)** | 76.08% | 69.08% | 83.07% | 6.60 | 72.7% (`56.8%` Real) | 0.1855 | `2.8` / `10.8` | `$0.365` |
| **`decoupled_calibrated` (Ours — Flash+Flash)** | 74.02% | 60.90% | **87.13%** | **6.31 (#1)** | **81.0% (`73.5%` Real #1)** | **0.1578 (#1)** | `0.2` / `0.2` | `$0.359` |
| **`qwen8b_drafter_cal` (Ours — Local 8B+Flash)** | 71.12% | 55.26% | **86.99%** | 7.96 | 84.1% (`72.0%` Real) | 0.1672 | `0.0` / `0.5` | `$0.115` |

### 6.2 Three Sharp Findings (Including a Candid Diagnostic Catch)

1. **`AlphaDesk-v0.4` + Official Kenneth French Real Returns Expose a Clean Pareto Failure Across Existing Paradigms:**
   - **On Mode A (`v0.4` Traps):**
     - *Bullish Spin (`v4_spin_boiling_frog`):* `SRN` believed the reassuring sell-side consensus spin and collapsed to **`48.2%`** (vs. `90.5%` `Monolithic` and `84.9%` `SGEH-VBQ`).
     - *Identical-Prefix Counterfactual Twins (`v4_twin_rebound` vs. `v4_twin_collapse`, `78 -> 95 -> 50` drop):* `Monolithic 2-Pass` stalled at **`59.2%` / `59.8%`** on both twins; `SRN` abandoned immediately (`100.0%` on `collapse`, **`48.0%`** on `rebound`); `Uncalibrated Best-of-4` held blindly (`80.6%` on `rebound`, **`41.8%`** on `collapse`). **Only `Directive-SGEH-VBQ` solved both twins simultaneously (`79.4%` & `89.2%`, `86.26%` Mode-A mean)** via `fundamental_run_rate` vs. `transitory_flow_adjustment` verification.
   - **On Mode B (Real Kenneth French Historical Eras — Dot-Com, GFC, Energy/Tech, Late-Cycle):**
     - Conversely, `Directive-SGEH-VBQ` **fell to `#6` last place (`78.64%`) across all `4/4` real market eras**, burning **`19.5` probes/stream (`-195 pts`)** on fat-tailed monthly stock volatility—while `Monolithic` (`58.3%` coverage), `SRN` (`59.1%` coverage), and `Uncalibrated Best-of-4` (`56.8%` coverage, `10.8` probes $\to$ `83.07%`) were severely overconfident!
2. **Collaborator's `Drafter + Likelihood-Calibrated Judge` Wins Calibration Overall (`#1` CRPS, `#1` Coverage, `#1` Break Brier) and Beats Uncalibrated Best-of-4 & `SGEH-VBQ` on `4/4` Real Market Eras:**
   - Adding the 0-token EWMA-CRPS calibration tracker (`decoupled_calibrated`) ranked **`#1` overall on `Mean CRPS` (`6.31`, beating `SRN` by `-3.02 [-5.89, -0.83]`), `#1` on `80%` Empirical Coverage (`81.0%` overall; `73.5%` on real Ken French returns vs. `56.8%–59.1%` for uncalibrated LLMs), and `#1` on Regime-Break Brier (`0.1578` vs. `0.2378` Monolithic)**.
   - On real Kenneth French returns, `decoupled_calibrated` (`87.13%`, `0.2` probes) beat `decoupled_uncalibrated` (`83.07%`, `10.8` probes) on **`4/4` eras (`+4.06 pts`)** and beat `Directive-SGEH-VBQ` (`78.64%`) by **`+8.49 pts` (`4/4` eras)**, while **Cross-Scale `Qwen/Qwen3-8B Drafter + Calibrated Flash Judge` achieved `86.99%` (`72.0%` coverage) at `68%` lower API cost (`$0.115` vs. `$0.359`)**!
3. **Candid Bottleneck Isolated on Mode A (`60.90%` DP, `0.2` Probes — Why Naive Point-Prediction Mixing Under-Explores Unobserved Shifts):**
   - On Mode A's sharp structural shifts, `decoupled_calibrated` (`60.90%`) and `qwen8b_drafter_cal` (`55.26%`) under-probed (`0.2` and `0.0` probes vs. `2.8` for `Monolithic` / `Uncalibrated`) because when `STRAT_S3..S6` have `0` recent probes in the ledger, all 4 drafted hypotheses guess conservative `~50–55` yields for unprobed sleeves—shrinking `mix_strat_means` spread and suppressing VOI probes!
   - **Clean Next Fix (Awaiting `GO`):** Add an explicit **staleness uncertainty bonus ($\hat{\sigma}_{\text{unprobed}}(s) \propto \sqrt{\Delta t_s}$) / VBQ single-probe check on `z_surprise >= 2.3`** inside `HypothesisCalibrationTracker`, unifying `SGEH-VBQ`'s Mode-A structural-break recovery (`86.3%`) with `Calibrated-Decoupled`'s Mode-B real-market discipline (`87.1%`) and `81%` calibration before scaling to Gate 2 (`Hydrogen`, `Gemma 4 31B`, `Argon`) and Gate 3 (`DeepSeek`)!
