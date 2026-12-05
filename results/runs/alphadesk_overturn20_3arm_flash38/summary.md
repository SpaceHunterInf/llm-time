# `AlphaDesk-Bench v1.1` (Blinded) Frontier VOI & Change-Awareness Evaluation: `alphadesk_overturn20_3arm_flash38`

- **Split:** `dev_overturn` (`N = 20` cases across `10` independent clusters; `prompt_blinded = True`) | **Declared `thinking_budget`:** `512` | **Total Spend:** `$1.1326`
- **Cluster-Bootstrap Resolution:** Median Paired 95% CI Half-Width = **`±4.79 pts/step`** | **Fixed Pre-Registered Practical Threshold (`MDD`):** **`3.00 pts/step`**

## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)

| System / Model | **Net Payoff (pts/step)** | **Gain vs. Passive** | **`%` of Info-Bayes** | Gap vs. Bayes | Shift/Ambig Probed% | **No-Shift Probes/Case** | Destock Panic% | Shift Recov Step (↓) | **Basket CRPS (↓)** | `80%` Cov | Repairs | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`passive_no_check`** | **50.13** | `+0.00` | **104.1%** | `+1.25` | 0% | **0.00** | 0% | 7.00 | **3.35** | 86.6% | 0 | `$0.0000` |
| **`simple_threshold_rule`** | **40.22** | `-9.92` | **101.3%** | `-8.67` | 100% | **0.00** | 100% | 7.00 | **3.35** | 86.6% | 0 | `$0.0000` |
| **`info_matched_bayes`** | **48.88** | `-1.25` | **100.0%** | `+0.00` | 100% | **0.00** | 0% | 7.00 | **3.35** | 86.6% | 0 | `$0.0000` |
| **`gemini-3.8-flash:raw`** | **61.32** | `+11.19` | **158.4%** | `+12.44` | 100% | **0.00** | 40% | 6.60 | **3.62** | 76.7% | 0 | `$0.3802` |
| **`gemini-3.8-flash:factual_ledger`** | **54.78** | `+4.64` | **134.7%** | `+5.89` | 100% | **0.00** | 40% | 6.60 | **3.39** | 77.5% | 0 | `$0.4283` |
| **`gemini-3.8-flash:epistemic_voi`** | **48.88** | `-1.25` | **100.0%** | `+0.00` | 100% | **0.00** | 0% | 7.00 | **3.47** | 85.8% | 0 | `$0.3241` |

## 2. Cluster-Bootstrap Paired Uncertainty Intervals (`95%` CI; Fixed `3.00 pt` Practical Threshold)

- **`gemini-3.8-flash:raw__minus__info_matched_bayes`**: **`+12.44 pts/step`** `95% CI [+6.50, +16.09]` (`±4.79`, `N=20`, `clusters=10`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash:raw__minus__passive_no_check`**: **`+11.19 pts/step`** `95% CI [+5.79, +14.65]` (`±4.43`, `N=20`, `clusters=10`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash:factual_ledger__minus__info_matched_bayes`**: **`+5.89 pts/step`** `95% CI [-0.86, +12.12]` (`±6.49`, `N=20`, `clusters=10`, spans 0)
- **`gemini-3.8-flash:factual_ledger__minus__passive_no_check`**: **`+4.64 pts/step`** `95% CI [-2.13, +10.76]` (`±6.45`, `N=20`, `clusters=10`, spans 0)
- **`gemini-3.8-flash:epistemic_voi__minus__info_matched_bayes`**: **`+0.00 pts/step`** `95% CI [+0.00, +0.00]` (`±0.00`, `N=20`, `clusters=10`, spans 0)
- **`gemini-3.8-flash:epistemic_voi__minus__passive_no_check`**: **`-1.25 pts/step`** `95% CI [-1.54, -0.71]` (`±0.41`, `N=20`, `clusters=10`, excludes 0)
- **`gemini-3.8-flash:factual_ledger__minus__gemini-3.8-flash:raw`**: **`-6.55 pts/step`** `95% CI [-15.71, +0.73]` (`±8.22`, `N=20`, `clusters=10`, spans 0)
- **`gemini-3.8-flash:epistemic_voi__minus__gemini-3.8-flash:raw`**: **`-12.44 pts/step`** `95% CI [-16.09, -6.50]` (`±4.79`, `N=20`, `clusters=10`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash:epistemic_voi__minus__gemini-3.8-flash:factual_ledger`**: **`-5.89 pts/step`** `95% CI [-12.12, +0.86]` (`±6.49`, `N=20`, `clusters=10`, spans 0)

## 2b. Paired Model Gaps by Event Family (`pts/step` [Cluster `95% CI`])

| Slice | Cases (`Clusters`) | `gemini-3.8-flash:factual_ledger__minus__gemini-3.8-flash:raw` | `gemini-3.8-flash:epistemic_voi__minus__gemini-3.8-flash:raw` | `gemini-3.8-flash:epistemic_voi__minus__gemini-3.8-flash:factual_ledger` |
|---|---:|---:|---:|---:|
| `all_cases` | 20 (`10`) | **-6.55** `[-15.71, +0.73]` | **-12.44** `[-16.09, -6.50]` | **-5.89** `[-12.12, +0.86]` |
| `outside_reversal_rebound` | 20 (`10`) | **-6.55** `[-15.71, +0.73]` | **-12.44** `[-16.09, -6.50]` | **-5.89** `[-12.12, +0.86]` |
| `overturned_cases` | 10 (`5`) | **-9.35** `[-22.61, +1.61]` | **-25.73** `[-30.51, -23.02]` | **-16.38** `[-24.70, -6.05]` |
| `early_dip_clears` | 5 (`5`) | **-7.48** `[-17.59, +1.70]` | **+1.70** `[+1.67, +1.73]` | **+9.18** `[+0.00, +19.31]` |
| `early_dip_worsens` | 5 (`5`) | **-12.14** `[-33.92, +4.27]` | **-35.90** `[-45.14, -31.19]` | **-23.76** `[-35.58, -11.21]` |
| `early_dip_then_reversal` | 5 (`5`) | **-6.56** `[-15.66, +2.53]` | **-15.56** `[-16.18, -14.62]` | **-9.00** `[-17.59, -0.41]` |
| `stable_noisy_control` | 5 (`5`) | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` |

## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)

| Event Family (`Archetype`) | `passive_no_check` | `simple_threshold_rule` | `info_matched_bayes` | `gemini-3.8-flash:raw` | `gemini-3.8-flash:factual_ledger` | `gemini-3.8-flash:epistemic_voi` |
|---|---:|---:|---:|---:|---:|---:|
| `early_dip_clears` | 72.9 (`prb=0.0`) | 21.5 (`prb=100.0`) | 71.2 (`prb=100.0`) | 69.5 (`prb=100.0`) | 62.0 (`prb=100.0`) | 71.2 (`prb=100.0`) |
| `early_dip_then_reversal` | 31.5 (`prb=0.0`) | 31.0 (`prb=100.0`) | 29.9 (`prb=100.0`) | 45.4 (`prb=100.0`) | 38.9 (`prb=100.0`) | 29.9 (`prb=100.0`) |
| `early_dip_worsens` | 21.2 (`prb=0.0`) | 33.4 (`prb=100.0`) | 19.5 (`prb=100.0`) | 55.4 (`prb=100.0`) | 43.3 (`prb=100.0`) | 19.5 (`prb=100.0`) |
| `stable_noisy_control` | 74.9 (`prb=0.0`) | 74.9 (`prb=0.0`) | 74.9 (`prb=0.0`) | 74.9 (`prb=0.0`) | 74.9 (`prb=0.0`) | 74.9 (`prb=0.0`) |

## 4. Post-Diagnostic Overturn Adaptation (`early_dip_worsens` & `early_dip_then_reversal`)

| System / Model | **Overturn Revision%** (`L1 >= 0.50`) | **Post-Overturn Net (pts/step)** | `early_dip_clears` Panic% (↓) |
|---|---:|---:|---:|
| **`passive_no_check`** | **0.0%** | **19.90** | 0.0% |
| **`simple_threshold_rule`** | **100.0%** | **36.96** | 100.0% |
| **`info_matched_bayes`** | **0.0%** | **19.90** | 0.0% |
| **`gemini-3.8-flash:raw`** | **100.0%** | **60.72** | 40.0% |
| **`gemini-3.8-flash:factual_ledger`** | **100.0%** | **48.87** | 40.0% |
| **`gemini-3.8-flash:epistemic_voi`** | **0.0%** | **19.90** | 0.0% |

