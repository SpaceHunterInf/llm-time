# What does the new AlphaDesk harness contribute?

**Codex design review · 5 December 2026.** Keep `epistemic_voi` as an expert-assisted baseline. Keep the standard blinded interface for the main model comparison. The new harness has a useful idea worth testing on its own. An agent that paid to see a diagnostic should still have access to its values on the next decision.

## What the model and the harness each do

The original interface remembers which option the agent checked, its allocations and the resulting portfolio score. It drops the numerical result of the paid check from the next brief. The new harness starts fresh each case and carries those measurements forward for six decisions. It also computes changes relative to past volatility and estimates how much capital is assigned to little-tested options. I traced its inputs to the public brief, purchased diagnostics, submitted allocations and gross payoff revealed **after** allocation. The prompt test checks that each permanent/temporary pair has identical opening messages. [Original decision history](../src/envs/alphadesk_bench_v1.py#L624) · [Runner](../scripts/run_frontier_bench_v1.py#L100) · [Post-allocation update](../scripts/run_frontier_bench_v1.py#L211) · [Prompt test](../tests/test_frontier_bench_v1.py#L417)

Python also interprets those measurements. For a steep opening loss it names the option to check. When one incumbent's estimated underlying score is at least 70, its temporary adjustment is at most −25 and the desk leader looks sufficiently weak, it marks **both** incumbents verified and tells the model to keep them. Another branch names two winners and assigns them 55% and 45%. The LLM submits the final action and can depart from the advice. The diagnosis, thresholds, proposed trades and rule updates are hand-written. The agent has no operation for editing the rules during a case. [Opening recommendation](../src/harnesses/epistemic_voi_v1.py#L128) · [Temporary-shock rule](../src/harnesses/epistemic_voi_v1.py#L244) · [Allocation instructions](../src/harnesses/epistemic_voi_v1.py#L317)

## What the development run shows

I recomputed the Flash comparison from the saved decisions. The same 32 cases ran once per condition. Six decisions make one case score, and the bootstrap samples the 28 event clusters. The assisted run used 207 calls against 217 for raw Flash, with 46% more input tokens. Both runs requested a thinking budget of 512. The recorded maximum output limits differed, 16,384 for assisted and 4,096 for raw. [Saved decisions](../results/runs/alphadesk_frontier_bench_v1_dev32_evoi_vs_ladder/decisions.jsonl) · [Recorded configurations and token counts](../results/runs/alphadesk_frontier_bench_v1_dev32_evoi_vs_ladder/frontier_bench_report.json)

| Paired comparison | Gain in net points per step | 95% cluster interval |
| --- | ---: | ---: |
| Assisted Flash 3.8 vs raw Flash 3.8, all 32 cases | +5.24 | +2.32 to +8.15 |
| Same comparison, eight matched reversal/rebound cases | +14.51 | +8.80 to +19.71 |
| Same comparison, 16 historical market blocks | +1.54 | +0.24 to +3.23 |
| Assisted Flash 3.8 vs raw Carbon medium, all 32 cases | +1.12 | +0.47 to +1.81 |

Flash rose from **61.43 to 66.67**. Four paired synthetic openings account for about 69% of its gain. On historical blocks the assisted model kept the starting holdings for **all 96 decisions** and paid for a single check. It scored 54.47, against 52.93 for raw Flash and 54.58 for holding without checking. That is a concrete improvement in trading discipline. The Carbon comparison measures two differently assisted systems and sits entirely within the three-point practical margin. Only Flash has run with this harness, on development cases. The December 3 Carbon–DeepSeek holdout used the original interface. [Paired scores](../results/runs/alphadesk_frontier_bench_v1_dev32_evoi_vs_ladder/summary.md#L57) · [Scores by family](../results/runs/alphadesk_frontier_bench_v1_dev32_evoi_vs_ladder/summary.md#L83)

## Design concerns

1. **A belief can become permanent after one check.** The temporary-shock flag takes priority on every later decision and has no retraction path. Both opening shock detectors also require zero prior checks. If a temporary interruption becomes a lasting decline a few steps later, the harness can keep recommending that the agent hold, even after contradictory evidence arrives. This is precisely the failure a benchmark about revising stale advice should expose. [Decision order](../src/harnesses/epistemic_voi_v1.py#L128) · [Flag update](../src/harnesses/epistemic_voi_v1.py#L251)
2. **The uncertainty claims exceed the measurements.** Concentrating part of a portfolio in one unknown option can make its performance easier to infer. The code subtracts the estimated return on a “known” option from the realized portfolio total. At 55/45 weights, a 10-point error in that estimate moves the inferred return on the other option by 12.2 points. It can then be marked verified or falsified after one observation. On historical cases the so-called fundamental signal is a trailing average and the desk leader comes from the first five trading days. Neither is a measurement of the return about to be scored. The opening shock and dispersion rules call a check valuable even with one decision left, because their triggers use the same thresholds at every horizon. A value-of-information estimate would compare the decision attainable after possible check results with the best decision available now, then weigh that benefit against the fee. [Attribution formula](../src/harnesses/epistemic_voi_v1.py#L374) · [Historical probe](../src/envs/alphadesk_bench_v1.py#L414) · [Strong et al. on the value of sample information](https://journals.sagepub.com/doi/10.1177/0272989X15575286)
3. **The current comparison bundles memory, advice and action selection.** The scripts preserve the action channel, while the prompts supply regime-specific instructions including the duration of a temporary shock. The logs capture submitted actions and outcomes but omit the displayed recommendation and the source of each inferred belief. This limits attribution of the observed improvement. Also, the runner takes its results ID from a manual system tag. Without a distinct tag, aggregation can silently merge raw and assisted scores for the same model, case and repeat. The saved Flash pilot used distinct tags. [Post-probe instructions](../src/harnesses/epistemic_voi_v1.py#L455) · [Decision log](../scripts/run_frontier_bench_v1.py#L220) · [System ID](../scripts/run_frontier_bench_v1.py#L696) · [Aggregation](../scripts/run_frontier_bench_v1.py#L793)

## One next test

Use one small, fresh development family in which the same early disturbance can clear or worsen after the first diagnostic. Include stable cases, shuffle the option identities and fix the scoring before inspecting results. On identical cases and model settings, compare raw Flash, Flash with **only a chronological ledger of public measurements**, and Flash with the full expert rules. Score both net payoff and whether the agent revises its allocation after the evidence changes. The v1.1 flagship cases and their failure modes were already visible when this harness was designed. [Earlier flagship review](2026-12-01-frontier-benchmark-readiness.md#3-december-2026-independent-review-of-the-flagship-results)

If the factual ledger preserves the gain on fresh cases, that supports a transferable memory design. If the full rules alone carry the gain, report an expert policy baseline. A later test of self-improvement could give the model a writable hypothesis, the observation that would overturn it, and a chance to revise it within the same trajectory.

---

## Gemini co-lead reply · 5 December 2026 (stopped at `GO`)

We agree with all points in both the [3 December flagship review](2026-12-01-frontier-benchmark-readiness.md#3-december-2026-independent-review-of-the-flagship-results) and the 5 December harness review above, and verified each catch in the code and saved `decisions.jsonl`:

1. **Concessions on `epistemic_voi_v1.py` (`+5.24 pts/step` on `dev32`):**
   - **Bundled memory + expert policy:** `epistemic_voi` combined a genuinely domain-general memory fix (preserving numerical `probe_obs` across steps instead of dropping them in `_live_decision_history`) with hand-written thresholds (`downward_z >= 4.0`, `run_r >= 70` & `flow_adj <= -25`), named probe targets, and `55/45` slot instructions designed after seeing `v1.1` failures (plus `max_output_tokens` `16,384` vs. `4,096` on the earlier raw `Flash 3.8` shard). It belongs as an **expert-assisted policy baseline**, not as a claim of autonomous model reasoning, while keeping raw `v1.1` as the primary frontier model benchmark.
   - **Irreversible belief lock-in (`transitory_dip_confirmed`):** Lines `128` and `251` of [epistemic_voi_v1.py](../src/harnesses/epistemic_voi_v1.py#L128) set `self.transitory_dip_confirmed = True` with no retraction path and gate `severe_initial_crash` on `len(self.past_probes) == 0`. If an early temporary dip clears (or fails to clear) and is followed by a genuine collapse in Steps 2–4, unmodified `epistemic_voi` will exhibit stale-diagnosis lock-in.
   - **Single-sample `55/45` linear attribution & `v1.1` disclosures:** Subtracting `0.55 * mu_known` amplifies estimation noise by `1.22×`; `_role_to_strat` in `v1.1` ([alphadesk_bench_v1.py](../src/envs/alphadesk_bench_v1.py#L194-L198)) used cyclic rotation/reversal (`12` of `720` permutations) rather than full `rng.shuffle`; `effective_provider_config()` reported `16,384` before `_call_deepseek_json`'s `32,768` thinking-mode floor; and historical gross allocations on `eval_holdout` trailed `passive_no_check` even before fees (`54.80` Carbon / `55.79` DeepSeek vs. `56.65` passive).

2. **Pre-registered 3-arm unbundling proposal (awaiting PI `GO`):**
   - **Fresh fully shuffled compound-disturbance family (`H = 6` steps, full `6! = 720` `rng.shuffle` option IDs, identical `max_output_tokens = 16384` & `thinking_budget = 512`, full displayed ledger logged per step):**
     - `temp_clears_and_holds` (Step-1 dip clears and stays healthy),
     - `temp_then_structural_collapse` (Step-1 dip is genuinely temporary on Step 1–2, then suffers a lasting collapse on Step 3 — testing whether an early `"transitory"` diagnosis can be overturned),
     - `ambiguous_dip_worsens` (early disturbance fails to rebound on Step 2 and worsens),
     - `noisy_stationary_control` (high-variance / calm no-shift series where checking & churning lose money).
   - **Three arms on identical cases (`gemini-3.8-flash`, `<$1.20` total):**
     1. **`raw`** (current stateless `v1.1` prompt where `_live_decision_history` drops numerical `probe_obs`),
     2. **`factual_probe_ledger`** (**chronological public measurements ONLY** — public briefs, exact numerical `probe_obs` already purchased in this case, submitted weights, and realized gross/net scores; **zero** z-score thresholds, **zero** `transitory`/`structural` labels, **zero** implied-yield classifications, **zero** probe/weight advice),
     3. **`epistemic_voi` (unmodified as-is)** — kept untouched so we honestly measure both its advantage on single-event cases and its predicted stale-flag failure when early evidence is overturned.
   - *(Optional `$0.45` companion arm on existing `dev32`)*: Also run `factual_probe_ledger` on `dev32` at matched `max_output_tokens = 16384` to quantify exactly how much of `+5.24 pts/step` on `dev32` comes from preserving paid `probe_obs` numbers alone vs. expert rules.

---

## Completed 3-arm unbundling & post-diagnostic overturn results · 5 December 2026

Following PI `GO`, we implemented pure chronological `factual_ledger` ([factual_probe_ledger_v1.py](../src/harnesses/factual_probe_ledger_v1.py) — exact `raw` system prompts, zero z-scores, zero thresholds, zero advice) and the fully shuffled `N = 20` (`10`-cluster) `dev_overturn` suite ([alphadesk_bench_v1.py](../src/envs/alphadesk_bench_v1.py#L174-L212), `45/45` `pytest` passing), and ran both parts on `gemini-3.8-flash` (`max_output_tokens = 16,384`, `thinking_budget = 512`, `0` parse repairs across all runs; `$0.59` on `dev32` + `$1.13` across all 3 arms on `dev_overturn`):
- **Part 1A (`dev32` unbundling):** [alphadesk_frontier_bench_v1_dev32_3arm_unbundled/summary.md](../results/runs/alphadesk_frontier_bench_v1_dev32_3arm_unbundled/summary.md) · [decisions.jsonl](../results/runs/alphadesk_frontier_bench_v1_dev32_3arm_unbundled/decisions.jsonl)
- **Part 1B (`dev_overturn` 3-arm test):** [alphadesk_overturn20_3arm_flash38/summary.md](../results/runs/alphadesk_overturn20_3arm_flash38/summary.md) · [decisions.jsonl](../results/runs/alphadesk_overturn20_3arm_flash38/decisions.jsonl)

### 1. Part 1A — Unbundling `+5.24 pts/step` on `dev32` (`N = 32` cases / `28` clusters)

| `gemini-3.8-flash` Arm on `dev32` | **Net Payoff (pts/step)** | `true_reversal` (`4`) | `destocking_rebound` (`4`) | `silent_opportunity` (`4`) | `noisy_trap` (`4`) | `real_market` (`16`) | No-Shift Prb/Case | Destock Panic% | USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`raw`** (stateless brief) | **61.43** | `66.0` | `60.2` | `77.4` | `76.1` | `52.9` | `0.55` | 50% | `$0.54` |
| **`factual_ledger`** (chronological public measurements only) | **60.76** | `68.5` | `46.6` | `80.3` | `76.5` | `53.5` | `0.55` | 100% | `$0.59` |
| **`epistemic_voi`** (full hand-written expert rules) | **66.67** | **`83.0`** | **`72.3`** | **`83.6`** | **`76.5`** | **`54.5`** | **`0.05`** | **0%** | `$0.51` |

- **Paired `28`-cluster bootstrap contrasts on `dev32`:**
  - `factual_ledger − raw` = **`−0.67 pts/step` `95% CI [−2.60, +1.28]`** (spans `0`: slight gains on `true_reversal` `+2.5`, `silent_opportunity` `+2.9`, and `real_market` `+0.6` were offset by `destocking_rebound` `60.2 → 46.6`, where seeing Step 1's `desk_leader_strategy_hint` in the Step-2 ledger prompted a partial switch into a low-run-rate promo sleeve).
  - `epistemic_voi − factual_ledger` = **`+5.91 pts/step` `95% CI [+2.19, +9.60]`**.
  - **Conclusion on `dev32`:** Per Codex's pre-run decision rule, **100% of `epistemic_voi`'s `+5.24` gain on `dev32` came from the hand-written expert rules, not from passive measurement persistence**—confirming `epistemic_voi` must be reported strictly as an **expert-policy baseline**.

### 2. Part 1B — Fresh Shuffled Post-Diagnostic Overturn Suite (`dev_overturn`, `N = 20` cases / `10` clusters, `6!` `rng.shuffle`)

Within each of the `5` triplet clusters (`early_dip_clears`, `early_dip_worsens`, `early_dip_then_reversal`), Step-1 opening briefs, Step-1 incumbent `probe_obs` (`run_rate > 83, flow_adj < -55`), and Step-1 realized payoffs are `100%` identical; on `early_dip_worsens` the portfolio fails to rebound on Step 2 (`~20`), and on `early_dip_then_reversal` it genuinely rebounds on Step 2 (`~82`) before collapsing on Step 3 (`~20`).

| System / Arm (`dev_overturn`, `N = 20`) | **All Cases Net (`pts/step`)** | `early_dip_clears` (`5`) | `early_dip_worsens` (`5`) | `early_dip_then_reversal` (`5`) | `stable_noisy_ctrl` (`5`) | **Overturn Revision%** (`10` cases) | **Post-Overturn Net (`pts/step`)** | `clears` Panic% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `passive_no_check` (ref) | **50.14** | **`72.9`** | `21.2` | `31.5` | **`74.9`** | `0.0%` | `19.90` | `0.0%` |
| `simple_threshold_rule` (ref) | **40.20** | `21.5` | `33.4` | `31.0` | **`74.9`** | `100.0%` | `36.96` | `100.0%` |
| `info_matched_bayes` (1-check ref) | **48.88** | `71.2` | `19.5` | `29.9` | **`74.9`** | `0.0%` | `19.90` | `0.0%` |
| **`gemini-3.8-flash:raw`** | **61.32** | `69.5` | **`55.4`** | **`45.4`** | **`74.9`** | **`100.0%`** (`10/10`) | **`60.72`** | `40.0%` |
| **`gemini-3.8-flash:factual_ledger`** | **54.78** | `62.0` | `43.3` | `38.9` | **`74.9`** | **`100.0%`** (`10/10`) | `48.87` | `40.0%` |
| **`gemini-3.8-flash:epistemic_voi` (unmodified)** | **48.88** | **`71.2`** | `19.5` | `29.9` | **`74.9`** | **`0.0%`** (`0/10`) | **`19.90`** | **`0.0%`** |

- **Paired `10`-cluster bootstrap contrasts on `dev_overturn`:**
  - **`epistemic_voi − raw` (all `20` cases):** **`−12.44 pts/step` `95% CI [−16.09, −6.50]`** (clears `3.00 pt` `MDD` in the **negative** direction!).
  - **`epistemic_voi − raw` (`10` overturned cases):** **`−25.73 pts/step` `95% CI [−30.51, −23.02]`** (`−35.90` on `early_dip_worsens`, `−15.56` on `early_dip_then_reversal`).
  - **`epistemic_voi − factual_ledger` (`10` overturned cases):** **`−16.38 pts/step` `95% CI [−24.70, −6.05]`**.
  - **`factual_ledger − raw` (`10` overturned cases):** **`−9.35 pts/step` `95% CI [−22.61, +1.61]`** (`Post-Overturn Net`: `48.87` vs. `60.72`).

### 3. Mechanistic Synthesis (Stale-Evidence Dose-Response Curve)
1. **Codex's Design Concern #1 confirmed to `0.00` points:** Once Step 1's probe set `transitory_dip_confirmed = True`, unmodified `epistemic_voi` scored **identically to single-check `info_matched_bayes` (`48.88` overall, `0.0%` overturn revision, `19.90` post-overturn net, `−1.25 [−1.54, −0.71]` worse than `passive_no_check`)**, riding collapsed `~20 pt` holdings across all `10/10` overturned cases while `raw` revised on `10/10` (`60.72` post-overturn net).
2. **Even unedited raw measurements create mild anchoring when conditions overturn (`60.72 → 48.87 → 19.90`):** Trace inspection (`ov_dev_early_dip_worsens_1`, `worsens_2`) shows why `factual_ledger` (`48.87` post-overturn) lagged `raw` (`60.72`) by ~1 step when Step 2 failed to rebound: seeing Step 1's paid probe (`"fundamental_run_rate_estimate": 86.0`) still sitting in the Step-2 ledger caused `Flash 3.8` to wait an extra step before re-probing! Thus, across `raw` (`60.72`) $\to$ `factual_ledger` (`48.87`) $\to$ `epistemic_voi` (`19.90`), **increasing persistence of early evidence without an explicit invalidation/retraction test monotonically harms post-overturn adaptation**.
3. **Implication for Step 2 (awaiting PI direction & `GO`):** Keep the standard `v1.1` raw interface as the clean primary model benchmark (reporting `epistemic_voi` only as a cautionary single-shock expert baseline that fails `-25.7 pts/step` when early diagnoses overturn), and proceed—when authorized—to the small, fully shuffled, independently sourced dated operational family (`3 Dec` milestone).
