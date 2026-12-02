# `AlphaDesk-Bench v1.1` (Blinded) Frontier VOI & Change-Awareness Evaluation: `alphadesk_frontier_bench_v1_blinded_dev32`

- **Split:** `dev` (`N = 32` cases across `28` independent clusters; `prompt_blinded = True`) | **Declared `thinking_budget`:** `512` | **Total Spend:** `$2.9438`
- **Cluster-Bootstrap Resolution:** Median Paired 95% CI Half-Width = **`±3.25 pts/step`** | **Fixed Pre-Registered Practical Threshold (`MDD`):** **`3.00 pts/step`**

## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)

| System / Model | **Net Payoff (pts/step)** | **Gain vs. Passive** | **`%` of Info-Bayes** | Gap vs. Bayes | Shift/Ambig Probed% | **No-Shift Probes/Case** | Destock Panic% | Shift Recov Step (↓) | **Basket CRPS (↓)** | `80%` Cov | Repairs | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`passive_no_check`** | **56.50** | `+0.00` | **91.3%** | `-6.68` | 0% | **0.00** | 0% | 7.00 | **6.53** | 84.4% | 0 | `$0.0000` |
| **`simple_threshold_rule`** | **55.72** | `-0.79` | **89.4%** | `-7.47` | 67% | **0.80** | 100% | 5.50 | **6.53** | 84.4% | 0 | `$0.0000` |
| **`info_matched_bayes`** | **63.18** | `+6.68` | **100.0%** | `+0.00` | 100% | **0.10** | 0% | 4.75 | **6.53** | 84.4% | 0 | `$0.0000` |
| **`gemini-3.5-flash-lite`** | **57.27** | `+0.76` | **92.5%** | `-5.92` | 33% | **0.05** | 50% | 7.00 | **6.21** | 74.5% | 0 | `$0.1811` |
| **`gemini-3.5-flash`** | **60.40** | `+3.90` | **96.9%** | `-2.78` | 100% | **0.70** | 100% | 5.50 | **6.30** | 78.6% | 0 | `$0.4998` |
| **`gemini-3.8-flash`** | **61.43** | `+4.93` | **98.4%** | `-1.75` | 100% | **0.55** | 50% | 7.00 | **6.42** | 75.5% | 0 | `$0.5419` |
| **`gemini-4-hydrogen`** | **63.91** | `+7.41` | **101.9%** | `+0.73` | 100% | **0.10** | 0% | 6.00 | **6.09** | 81.2% | 0 | `$1.7210` |

## 2. Cluster-Bootstrap Paired Uncertainty Intervals (`95%` CI; Fixed `3.00 pt` Practical Threshold)

- **`gemini-3.5-flash-lite__minus__info_matched_bayes`**: **`-5.92 pts/step`** `95% CI [-10.96, -0.90]` (`±5.03`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.5-flash-lite__minus__passive_no_check`**: **`+0.76 pts/step`** `95% CI [+0.04, +1.61]` (`±0.78`, `N=32`, `clusters=28`, excludes 0)
- **`gemini-3.5-flash__minus__gemini-3.5-flash-lite`**: **`+3.13 pts/step`** `95% CI [+0.33, +6.40]` (`±3.04`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.5-flash__minus__info_matched_bayes`**: **`-2.78 pts/step`** `95% CI [-7.42, +2.19]` (`±4.80`, `N=32`, `clusters=28`, spans 0)
- **`gemini-3.5-flash__minus__passive_no_check`**: **`+3.90 pts/step`** `95% CI [+1.07, +7.07]` (`±3.00`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash__minus__gemini-3.5-flash`**: **`+1.03 pts/step`** `95% CI [-1.59, +3.83]` (`±2.71`, `N=32`, `clusters=28`, spans 0)
- **`gemini-3.8-flash__minus__gemini-3.5-flash-lite`**: **`+4.16 pts/step`** `95% CI [+0.79, +7.57]` (`±3.39`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash__minus__info_matched_bayes`**: **`-1.75 pts/step`** `95% CI [-5.61, +2.03]` (`±3.82`, `N=32`, `clusters=28`, spans 0)
- **`gemini-3.8-flash__minus__passive_no_check`**: **`+4.93 pts/step`** `95% CI [+1.22, +8.48]` (`±3.63`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__gemini-3.5-flash`**: **`+3.51 pts/step`** `95% CI [+0.38, +6.58]` (`±3.10`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__gemini-3.5-flash-lite`**: **`+6.64 pts/step`** `95% CI [+2.50, +10.64]` (`±4.07`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__gemini-3.8-flash`**: **`+2.48 pts/step`** `95% CI [+0.84, +4.25]` (`±1.70`, `N=32`, `clusters=28`, excludes 0)
- **`gemini-4-hydrogen__minus__info_matched_bayes`**: **`+0.73 pts/step`** `95% CI [-1.72, +3.51]` (`±2.62`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-hydrogen__minus__passive_no_check`**: **`+7.41 pts/step`** `95% CI [+3.06, +11.55]` (`±4.25`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)

## 2b. Paired Model Gaps by Event Family (`pts/step` [Cluster `95% CI`])

| Slice | Cases (`Clusters`) | `gemini-3.5-flash__minus__gemini-3.5-flash-lite` | `gemini-3.8-flash__minus__gemini-3.5-flash` | `gemini-3.8-flash__minus__gemini-3.5-flash-lite` | `gemini-4-hydrogen__minus__gemini-3.5-flash` | `gemini-4-hydrogen__minus__gemini-3.5-flash-lite` | `gemini-4-hydrogen__minus__gemini-3.8-flash` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all_cases` | 32 (`28`) | **+3.13** `[+0.33, +6.40]` | **+1.03** `[-1.59, +3.83]` | **+4.16** `[+0.79, +7.57]` | **+3.51** `[+0.38, +6.58]` | **+6.64** `[+2.50, +10.64]` | **+2.48** `[+0.84, +4.25]` |
| `reversal_and_rebound` | 8 (`4`) | **+5.61** `[+0.76, +11.83]` | **+7.84** `[-0.55, +14.44]` | **+13.45** `[+8.87, +19.18]` | **+13.92** `[+10.09, +17.71]` | **+19.53** `[+15.17, +22.95]` | **+6.08** `[+2.05, +10.73]` |
| `outside_reversal_rebound` | 24 (`24`) | **+2.31** `[-0.84, +5.87]` | **-1.24** `[-2.51, -0.12]` | **+1.07** `[-1.51, +3.85]` | **+0.04** `[-1.20, +1.39]` | **+2.35** `[-0.09, +5.13]` | **+1.28** `[+0.07, +2.67]` |
| `historical_market_blocks` | 16 (`16`) | **-1.72** `[-3.16, -0.71]` | **-0.33** `[-1.27, +0.48]` | **-2.06** `[-3.78, -0.69]` | **+1.02** `[-0.32, +2.66]` | **-0.70** `[-1.69, +0.01]` | **+1.35** `[-0.19, +3.13]` |
| `true_reversal` | 4 (`4`) | **+22.35** `[-0.38, +45.09]` | **+3.94** `[-1.56, +9.45]` | **+26.30** `[+5.02, +47.57]` | **+4.02** `[-2.24, +10.28]` | **+26.37** `[+5.18, +47.57]` | **+0.08** `[-7.09, +7.31]` |
| `destocking_rebound` | 4 (`4`) | **-11.13** `[-24.17, +1.91]` | **+11.74** `[+0.00, +23.47]` | **+0.61** `[-18.79, +19.64]` | **+23.83** `[+21.19, +25.14]` | **+12.69** `[-1.67, +27.05]` | **+12.09** `[+1.67, +22.51]` |
| `silent_opportunity` | 4 (`4`) | **+20.74** `[+16.62, +24.87]` | **-5.68** `[-9.80, -1.55]` | **+15.06** `[+13.51, +16.62]` | **-3.85** `[-7.14, -1.67]` | **+16.90** `[+14.95, +20.07]` | **+1.83** `[-1.19, +6.02]` |
| `noisy_stationary_trap` | 4 (`4`) | **+0.00** `[+0.00, +0.00]` | **-0.42** `[-1.25, +0.00]` | **-0.42** `[-1.25, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.42** `[+0.00, +1.25]` |

## 2c. Multi-Call Repeatability Diagnostics

- **`gemini-3.8-flash`** (`8` cases): mean within-case SD = **`2.911 pts/step`** (RMS = `4.611`, max range = `18.283`), probe-action agreement = **`87.5%`**

## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)

| Event Family (`Archetype`) | `passive_no_check` | `simple_threshold_rule` | `info_matched_bayes` | `gemini-3.5-flash-lite` | `gemini-3.5-flash` | `gemini-3.8-flash` | `gemini-4-hydrogen` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `destocking_rebound` | 74.0 (`prb=0.0`) | 23.6 (`prb=100.0`) | 72.3 (`prb=100.0`) | 59.6 (`prb=50.0`) | 48.5 (`prb=100.0`) | 60.2 (`prb=100.0`) | 72.3 (`prb=100.0`) |
| `noisy_stationary_trap` | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.1 (`prb=0.25`) | 76.5 (`prb=0.0`) |
| `real_daily_split_market` | 54.6 (`prb=0.0`) | 52.6 (`prb=1.0`) | 54.4 (`prb=0.12`) | 55.0 (`prb=0.06`) | 53.3 (`prb=0.88`) | 52.9 (`prb=0.62`) | 54.3 (`prb=0.12`) |
| `silent_opportunity` | 62.3 (`prb=0.0`) | 62.3 (`prb=0.0`) | 66.2 (`prb=100.0`) | 62.3 (`prb=0.0`) | 83.0 (`prb=100.0`) | 77.4 (`prb=100.0`) | 79.2 (`prb=100.0`) |
| `true_reversal` | 20.9 (`prb=0.0`) | 72.9 (`prb=100.0`) | 72.9 (`prb=100.0`) | 39.7 (`prb=50.0`) | 62.1 (`prb=100.0`) | 66.0 (`prb=100.0`) | 66.1 (`prb=100.0`) |

