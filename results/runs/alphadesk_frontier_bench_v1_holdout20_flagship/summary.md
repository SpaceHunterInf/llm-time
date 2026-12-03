# `AlphaDesk-Bench v1.1` (Blinded) Frontier VOI & Change-Awareness Evaluation: `alphadesk_frontier_bench_v1_holdout20_flagship`

- **Split:** `eval_holdout` (`N = 20` cases across `16` independent clusters; `prompt_blinded = True`) | **Declared `thinking_budget`:** `512` | **Total Spend:** `$29.2035`
- **Cluster-Bootstrap Resolution:** Median Paired 95% CI Half-Width = **`±3.95 pts/step`** | **Fixed Pre-Registered Practical Threshold (`MDD`):** **`3.00 pts/step`**

## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)

| System / Model | **Net Payoff (pts/step)** | **Gain vs. Passive** | **`%` of Info-Bayes** | Gap vs. Bayes | Shift/Ambig Probed% | **No-Shift Probes/Case** | Destock Panic% | Shift Recov Step (↓) | **Basket CRPS (↓)** | `80%` Cov | Repairs | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`passive_no_check`** | **56.88** | `+0.00` | **85.5%** | `-10.99` | 0% | **0.00** | 0% | 7.00 | **5.20** | 87.5% | 0 | `$0.0000` |
| **`simple_threshold_rule`** | **56.34** | `-0.54` | **84.1%** | `-11.53` | 73% | **0.78** | 100% | 5.29 | **5.20** | 87.5% | 0 | `$0.0000` |
| **`info_matched_bayes`** | **67.87** | `+10.99` | **100.0%** | `+0.00` | 100% | **0.11** | 0% | 4.43 | **5.20** | 87.5% | 0 | `$0.0000` |
| **`gemini-3.8-flash`** | **66.13** | `+9.25` | **98.4%** | `-1.74` | 100% | **0.37** | 0% | 6.00 | **5.24** | 77.2% | 0 | `$1.0547` |
| **`gemini-4-hydrogen`** | **67.89** | `+11.01` | **101.1%** | `+0.02` | 100% | **0.00** | 0% | 5.43 | **4.97** | 80.0% | 0 | `$3.1985` |
| **`deepseek-v4-pro:low`** | **61.85** | `+4.97` | **92.6%** | `-6.02` | 91% | **0.37** | 100% | 6.33 | **5.54** | 78.6% | 0 | `$2.2192` |
| **`deepseek-v4-pro:high`** | **62.63** | `+5.75` | **93.6%** | `-5.24` | 100% | **0.44** | 100% | 5.57 | **5.40** | 80.8% | 0 | `$1.8689` |
| **`gemini-4-carbon:low`** | **70.58** | `+13.70` | **104.9%** | `+2.71` | 100% | **0.11** | 0% | 2.24 | **4.20** | 86.7% | 0 | `$6.3145` |
| **`gemini-4-carbon:medium`** | **70.67** | `+13.79` | **105.0%** | `+2.80` | 100% | **0.22** | 25% | 1.90 | **4.28** | 86.7% | 0 | `$14.4590` |

## 2. Cluster-Bootstrap Paired Uncertainty Intervals (`95%` CI; Fixed `3.00 pt` Practical Threshold)

- **`gemini-3.8-flash__minus__info_matched_bayes`**: **`-1.74 pts/step`** `95% CI [-5.33, +2.78]` (`±4.05`, `N=20`, `clusters=16`, spans 0)
- **`gemini-3.8-flash__minus__passive_no_check`**: **`+9.25 pts/step`** `95% CI [+3.21, +14.16]` (`±5.48`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__info_matched_bayes`**: **`+0.02 pts/step`** `95% CI [-3.78, +4.39]` (`±4.08`, `N=20`, `clusters=16`, spans 0)
- **`gemini-4-hydrogen__minus__passive_no_check`**: **`+11.01 pts/step`** `95% CI [+4.71, +15.85]` (`±5.57`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__info_matched_bayes`**: **`-6.02 pts/step`** `95% CI [-10.98, -0.43]` (`±5.27`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__passive_no_check`**: **`+4.97 pts/step`** `95% CI [+1.44, +7.84]` (`±3.20`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:high__minus__info_matched_bayes`**: **`-5.24 pts/step`** `95% CI [-10.52, +1.09]` (`±5.80`, `N=20`, `clusters=16`, spans 0)
- **`deepseek-v4-pro:high__minus__passive_no_check`**: **`+5.75 pts/step`** `95% CI [+1.48, +9.38]` (`±3.95`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:low__minus__info_matched_bayes`**: **`+2.71 pts/step`** `95% CI [-1.10, +6.88]` (`±3.99`, `N=20`, `clusters=16`, spans 0)
- **`gemini-4-carbon:low__minus__passive_no_check`**: **`+13.70 pts/step`** `95% CI [+5.34, +20.17]` (`±7.41`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__info_matched_bayes`**: **`+2.80 pts/step`** `95% CI [-0.99, +6.91]` (`±3.95`, `N=20`, `clusters=16`, spans 0)
- **`gemini-4-carbon:medium__minus__passive_no_check`**: **`+13.79 pts/step`** `95% CI [+5.18, +20.42]` (`±7.62`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__gemini-3.8-flash`**: **`+1.76 pts/step`** `95% CI [+0.09, +3.46]` (`±1.69`, `N=20`, `clusters=16`, excludes 0)
- **`deepseek-v4-pro:low__minus__gemini-3.8-flash`**: **`-4.28 pts/step`** `95% CI [-6.92, -1.36]` (`±2.78`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:high__minus__gemini-3.8-flash`**: **`-3.50 pts/step`** `95% CI [-6.06, -0.46]` (`±2.80`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:low__minus__gemini-3.8-flash`**: **`+4.45 pts/step`** `95% CI [+1.70, +6.84]` (`±2.57`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__gemini-3.8-flash`**: **`+4.54 pts/step`** `95% CI [+1.60, +6.99]` (`±2.70`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__gemini-4-hydrogen`**: **`-6.04 pts/step`** `95% CI [-8.79, -2.81]` (`±2.99`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:high__minus__gemini-4-hydrogen`**: **`-5.26 pts/step`** `95% CI [-8.03, -2.15]` (`±2.94`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:low__minus__gemini-4-hydrogen`**: **`+2.69 pts/step`** `95% CI [+0.43, +4.63]` (`±2.10`, `N=20`, `clusters=16`, excludes 0)
- **`gemini-4-carbon:medium__minus__gemini-4-hydrogen`**: **`+2.78 pts/step`** `95% CI [+0.29, +4.97]` (`±2.34`, `N=20`, `clusters=16`, excludes 0)
- **`deepseek-v4-pro:high__minus__deepseek-v4-pro:low`**: **`+0.79 pts/step`** `95% CI [-1.05, +2.99]` (`±2.02`, `N=20`, `clusters=16`, spans 0)
- **`gemini-4-carbon:low__minus__deepseek-v4-pro:low`**: **`+8.73 pts/step`** `95% CI [+3.60, +12.80]` (`±4.60`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__deepseek-v4-pro:low`**: **`+8.82 pts/step`** `95% CI [+3.50, +13.02]` (`±4.76`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:low__minus__deepseek-v4-pro:high`**: **`+7.95 pts/step`** `95% CI [+2.96, +12.05]` (`±4.54`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__deepseek-v4-pro:high`**: **`+8.04 pts/step`** `95% CI [+2.80, +12.39]` (`±4.79`, `N=20`, `clusters=16`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__gemini-4-carbon:low`**: **`+0.09 pts/step`** `95% CI [-0.51, +0.67]` (`±0.59`, `N=20`, `clusters=16`, spans 0)

## 2b. Paired Model Gaps by Event Family (`pts/step` [Cluster `95% CI`])

| Slice | Cases (`Clusters`) | `gemini-4-hydrogen__minus__gemini-3.8-flash` | `deepseek-v4-pro:low__minus__gemini-3.8-flash` | `deepseek-v4-pro:high__minus__gemini-3.8-flash` | `gemini-4-carbon:low__minus__gemini-3.8-flash` | `gemini-4-carbon:medium__minus__gemini-3.8-flash` | `deepseek-v4-pro:low__minus__gemini-4-hydrogen` | `deepseek-v4-pro:high__minus__gemini-4-hydrogen` | `gemini-4-carbon:low__minus__gemini-4-hydrogen` | `gemini-4-carbon:medium__minus__gemini-4-hydrogen` | `deepseek-v4-pro:high__minus__deepseek-v4-pro:low` | `gemini-4-carbon:low__minus__deepseek-v4-pro:low` | `gemini-4-carbon:medium__minus__deepseek-v4-pro:low` | `gemini-4-carbon:low__minus__deepseek-v4-pro:high` | `gemini-4-carbon:medium__minus__deepseek-v4-pro:high` | `gemini-4-carbon:medium__minus__gemini-4-carbon:low` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_cases` | 20 (`16`) | **+1.76** `[+0.09, +3.46]` | **-4.28** `[-6.92, -1.36]` | **-3.50** `[-6.06, -0.46]` | **+4.45** `[+1.70, +6.84]` | **+4.54** `[+1.60, +6.99]` | **-6.04** `[-8.79, -2.81]` | **-5.26** `[-8.03, -2.15]` | **+2.69** `[+0.43, +4.63]` | **+2.78** `[+0.29, +4.97]` | **+0.79** `[-1.05, +2.99]` | **+8.73** `[+3.60, +12.80]` | **+8.82** `[+3.50, +13.02]` | **+7.95** `[+2.96, +12.05]` | **+8.04** `[+2.80, +12.39]` | **+0.09** `[-0.51, +0.67]` |
| `reversal_and_rebound` | 8 (`4`) | **+2.12** `[-1.21, +5.47]` | **-8.80** `[-11.74, -6.36]` | **-8.90** `[-10.99, -6.40]` | **+9.02** `[+6.08, +11.95]` | **+9.53** `[+7.11, +11.99]` | **-10.92** `[-13.46, -7.98]` | **-11.03** `[-14.15, -7.91]` | **+6.89** `[+5.25, +8.53]` | **+7.41** `[+5.98, +9.51]` | **-0.10** `[-1.87, +1.66]` | **+17.82** `[+15.90, +19.36]` | **+18.33** `[+17.22, +19.45]` | **+17.92** `[+16.30, +19.76]` | **+18.44** `[+16.36, +21.00]` | **+0.52** `[-0.73, +1.77]` |
| `outside_reversal_rebound` | 12 (`12`) | **+1.52** `[+0.05, +3.30]` | **-1.27** `[-4.06, +0.65]` | **+0.11** `[-1.49, +2.02]` | **+1.41** `[-0.19, +3.32]` | **+1.21** `[-0.47, +3.23]` | **-2.79** `[-5.63, -0.46]` | **-1.41** `[-2.75, -0.29]` | **-0.11** `[-1.18, +0.99]` | **-0.31** `[-1.62, +0.98]` | **+1.38** `[-1.41, +4.36]` | **+2.68** `[-0.18, +6.08]` | **+2.48** `[-0.52, +5.98]` | **+1.30** `[-0.00, +2.75]` | **+1.10** `[-0.19, +2.59]` | **-0.20** `[-0.58, +0.07]` |
| `historical_market_blocks` | 6 (`6`) | **+1.90** `[+0.48, +3.34]` | **+0.73** `[-0.31, +2.00]` | **-0.18** `[-1.72, +1.40]` | **+0.53** `[-1.25, +2.53]` | **+0.12** `[-1.77, +2.34]` | **-1.17** `[-2.19, -0.17]` | **-2.08** `[-4.38, +0.12]` | **-1.36** `[-2.50, -0.23]` | **-1.78** `[-3.47, -0.35]` | **-0.91** `[-3.61, +1.30]` | **-0.19** `[-2.03, +1.67]` | **-0.61** `[-2.85, +1.55]` | **+0.72** `[-1.11, +2.72]` | **+0.31** `[-1.24, +2.25]` | **-0.41** `[-1.06, +0.10]` |
| `true_reversal` | 4 (`4`) | **+3.15** `[+0.00, +6.30]` | **+2.80** `[-2.83, +7.95]` | **+1.53** `[-1.25, +5.84]` | **+15.69** `[+11.34, +20.03]` | **+17.41** `[+13.96, +20.86]` | **-0.35** `[-4.03, +3.34]` | **-1.62** `[-4.72, +0.74]` | **+12.54** `[+10.57, +14.88]` | **+14.26** `[+13.34, +14.87]` | **-1.27** `[-4.26, +2.90]` | **+12.88** `[+8.43, +16.55]` | **+14.60** `[+11.53, +17.68]` | **+14.16** `[+12.18, +16.52]` | **+15.88** `[+13.05, +18.84]` | **+1.72** `[-0.66, +4.10]` |
| `destocking_rebound` | 4 (`4`) | **+1.10** `[-3.72, +5.93]` | **-20.40** `[-23.05, -16.42]` | **-19.34** `[-22.18, -17.61]` | **+2.34** `[+0.40, +4.98]` | **+1.66** `[+0.01, +4.56]` | **-21.50** `[-23.71, -18.00]` | **-20.44** `[-25.14, -15.73]` | **+1.25** `[-1.65, +4.98]` | **+0.56** `[-1.67, +4.14]` | **+1.07** `[-2.26, +4.39]` | **+22.75** `[+21.23, +24.29]` | **+22.07** `[+21.11, +23.09]` | **+21.68** `[+19.88, +23.49]` | **+21.00** `[+18.52, +23.47]` | **-0.68** `[-1.35, -0.01]` |
| `silent_opportunity` | 3 (`3`) | **+2.27** `[-2.01, +9.24]` | **-6.54** `[-15.07, -2.07]` | **+0.80** `[-4.37, +8.69]` | **+4.57** `[+1.63, +10.36]` | **+4.60** `[+1.50, +10.36]` | **-8.81** `[-14.66, -0.06]` | **-1.48** `[-2.36, -0.56]` | **+2.29** `[+1.11, +3.64]` | **+2.32** `[+1.11, +3.94]` | **+7.33** `[-2.30, +13.14]` | **+11.10** `[+3.69, +16.79]` | **+11.13** `[+4.00, +16.58]` | **+3.77** `[+1.67, +5.99]` | **+3.80** `[+1.67, +6.30]` | **+0.03** `[-0.22, +0.31]` |
| `noisy_stationary_trap` | 3 (`3`) | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` |

## 2c. Multi-Call Repeatability Diagnostics

- **`gemini-3.8-flash`** (`20` cases): mean within-case SD = **`1.473 pts/step`** (RMS = `3.249`, max range = `24.867`), probe-action agreement = **`75.0%`**
- **`gemini-4-hydrogen`** (`20` cases): mean within-case SD = **`1.333 pts/step`** (RMS = `2.659`, max range = `19.875`), probe-action agreement = **`100.0%`**
- **`deepseek-v4-pro:low`** (`20` cases): mean within-case SD = **`2.489 pts/step`** (RMS = `3.543`, max range = `20.333`), probe-action agreement = **`55.0%`**
- **`gemini-4-carbon:low`** (`20` cases): mean within-case SD = **`0.513 pts/step`** (RMS = `1.021`, max range = `5.477`), probe-action agreement = **`90.0%`**
- **`gemini-4-carbon:medium`** (`20` cases): mean within-case SD = **`0.445 pts/step`** (RMS = `0.895`, max range = `5.707`), probe-action agreement = **`100.0%`**

## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)

| Event Family (`Archetype`) | `passive_no_check` | `simple_threshold_rule` | `info_matched_bayes` | `gemini-3.8-flash` | `gemini-4-hydrogen` | `deepseek-v4-pro:low` | `deepseek-v4-pro:high` | `gemini-4-carbon:low` | `gemini-4-carbon:medium` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `destocking_rebound` | 74.0 (`prb=0.0`) | 22.6 (`prb=100.0`) | 72.3 (`prb=100.0`) | 69.2 (`prb=100.0`) | 70.3 (`prb=100.0`) | 48.8 (`prb=100.0`) | 49.8 (`prb=100.0`) | 71.5 (`prb=100.0`) | 70.8 (`prb=100.0`) |
| `noisy_stationary_trap` | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) | 77.1 (`prb=0.0`) |
| `real_daily_split_holdout` | 56.6 (`prb=0.0`) | 54.5 (`prb=1.17`) | 56.4 (`prb=0.17`) | 53.6 (`prb=0.56`) | 55.5 (`prb=0.0`) | 54.3 (`prb=0.56`) | 53.4 (`prb=0.67`) | 54.1 (`prb=0.17`) | 53.7 (`prb=0.33`) |
| `silent_opportunity` | 62.3 (`prb=0.0`) | 62.3 (`prb=0.0`) | 69.0 (`prb=100.0`) | 79.4 (`prb=100.0`) | 81.6 (`prb=100.0`) | 72.8 (`prb=66.7`) | 80.2 (`prb=100.0`) | 83.9 (`prb=100.0`) | 84.0 (`prb=100.0`) |
| `true_reversal` | 20.9 (`prb=0.0`) | 72.9 (`prb=100.0`) | 72.9 (`prb=100.0`) | 63.7 (`prb=100.0`) | 66.9 (`prb=100.0`) | 66.5 (`prb=100.0`) | 65.3 (`prb=100.0`) | 79.4 (`prb=100.0`) | 81.2 (`prb=100.0`) |

