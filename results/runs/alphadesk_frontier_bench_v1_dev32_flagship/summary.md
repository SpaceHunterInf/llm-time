# `AlphaDesk-Bench v1.1` (Blinded) Frontier VOI & Change-Awareness Evaluation: `alphadesk_frontier_bench_v1_dev32_flagship`

- **Split:** `dev` (`N = 32` cases across `28` independent clusters; `prompt_blinded = True`) | **Declared `thinking_budget`:** `512` | **Total Spend:** `$15.2887`
- **Cluster-Bootstrap Resolution:** Median Paired 95% CI Half-Width = **`±3.23 pts/step`** | **Fixed Pre-Registered Practical Threshold (`MDD`):** **`3.00 pts/step`**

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
| **`deepseek-v4-pro:low`** | **59.13** | `+2.63` | **94.9%** | `-4.05` | 92% | **0.40** | 100% | 6.50 | **6.52** | 77.1% | 0 | `$1.3060` |
| **`gemini-4-carbon:low`** | **65.40** | `+8.90` | **103.9%** | `+2.22` | 100% | **0.35** | 0% | 2.25 | **5.76** | 83.8% | 0 | `$3.2597` |
| **`gemini-4-carbon:medium`** | **65.55** | `+9.04` | **104.1%** | `+2.36` | 100% | **0.25** | 0% | 2.12 | **5.70** | 83.3% | 0 | `$7.7793` |

## 2. Cluster-Bootstrap Paired Uncertainty Intervals (`95%` CI; Fixed `3.00 pt` Practical Threshold)

- **`gemini-3.5-flash-lite__minus__info_matched_bayes`**: **`-5.92 pts/step`** `95% CI [-10.96, -0.90]` (`±5.03`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.5-flash-lite__minus__passive_no_check`**: **`+0.76 pts/step`** `95% CI [+0.04, +1.61]` (`±0.78`, `N=32`, `clusters=28`, excludes 0)
- **`gemini-3.5-flash__minus__info_matched_bayes`**: **`-2.78 pts/step`** `95% CI [-7.42, +2.19]` (`±4.80`, `N=32`, `clusters=28`, spans 0)
- **`gemini-3.5-flash__minus__passive_no_check`**: **`+3.90 pts/step`** `95% CI [+1.07, +7.07]` (`±3.00`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash__minus__info_matched_bayes`**: **`-1.75 pts/step`** `95% CI [-5.61, +2.03]` (`±3.82`, `N=32`, `clusters=28`, spans 0)
- **`gemini-3.8-flash__minus__passive_no_check`**: **`+4.93 pts/step`** `95% CI [+1.22, +8.48]` (`±3.63`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__info_matched_bayes`**: **`+0.73 pts/step`** `95% CI [-1.72, +3.51]` (`±2.62`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-hydrogen__minus__passive_no_check`**: **`+7.41 pts/step`** `95% CI [+3.06, +11.55]` (`±4.25`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__info_matched_bayes`**: **`-4.05 pts/step`** `95% CI [-7.86, -0.22]` (`±3.82`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__passive_no_check`**: **`+2.63 pts/step`** `95% CI [-0.91, +5.91]` (`±3.41`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-carbon:low__minus__info_matched_bayes`**: **`+2.22 pts/step`** `95% CI [-0.52, +5.38]` (`±2.95`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-carbon:low__minus__passive_no_check`**: **`+8.90 pts/step`** `95% CI [+3.12, +14.24]` (`±5.56`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__info_matched_bayes`**: **`+2.36 pts/step`** `95% CI [-0.48, +5.59]` (`±3.04`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-carbon:medium__minus__passive_no_check`**: **`+9.04 pts/step`** `95% CI [+3.01, +14.55]` (`±5.77`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.5-flash__minus__gemini-3.5-flash-lite`**: **`+3.13 pts/step`** `95% CI [+0.33, +6.40]` (`±3.04`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash__minus__gemini-3.5-flash-lite`**: **`+4.16 pts/step`** `95% CI [+0.79, +7.57]` (`±3.39`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__gemini-3.5-flash-lite`**: **`+6.64 pts/step`** `95% CI [+2.50, +10.64]` (`±4.07`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__gemini-3.5-flash-lite`**: **`+1.86 pts/step`** `95% CI [-1.44, +5.02]` (`±3.23`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-carbon:low__minus__gemini-3.5-flash-lite`**: **`+8.14 pts/step`** `95% CI [+2.68, +13.25]` (`±5.28`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__gemini-3.5-flash-lite`**: **`+8.28 pts/step`** `95% CI [+2.56, +13.58]` (`±5.51`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-3.8-flash__minus__gemini-3.5-flash`**: **`+1.03 pts/step`** `95% CI [-1.59, +3.83]` (`±2.71`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-hydrogen__minus__gemini-3.5-flash`**: **`+3.51 pts/step`** `95% CI [+0.38, +6.58]` (`±3.10`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__gemini-3.5-flash`**: **`-1.27 pts/step`** `95% CI [-4.69, +1.81]` (`±3.25`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-carbon:low__minus__gemini-3.5-flash`**: **`+5.00 pts/step`** `95% CI [+0.84, +8.97]` (`±4.06`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__gemini-3.5-flash`**: **`+5.14 pts/step`** `95% CI [+0.66, +9.40]` (`±4.37`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-hydrogen__minus__gemini-3.8-flash`**: **`+2.48 pts/step`** `95% CI [+0.84, +4.25]` (`±1.70`, `N=32`, `clusters=28`, excludes 0)
- **`deepseek-v4-pro:low__minus__gemini-3.8-flash`**: **`-2.30 pts/step`** `95% CI [-4.32, -0.51]` (`±1.90`, `N=32`, `clusters=28`, excludes 0)
- **`gemini-4-carbon:low__minus__gemini-3.8-flash`**: **`+3.97 pts/step`** `95% CI [+1.38, +6.61]` (`±2.62`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__gemini-3.8-flash`**: **`+4.11 pts/step`** `95% CI [+1.34, +6.84]` (`±2.75`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`deepseek-v4-pro:low__minus__gemini-4-hydrogen`**: **`-4.78 pts/step`** `95% CI [-7.12, -2.58]` (`±2.27`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:low__minus__gemini-4-hydrogen`**: **`+1.49 pts/step`** `95% CI [+0.02, +2.85]` (`±1.42`, `N=32`, `clusters=28`, excludes 0)
- **`gemini-4-carbon:medium__minus__gemini-4-hydrogen`**: **`+1.63 pts/step`** `95% CI [-0.07, +3.22]` (`±1.65`, `N=32`, `clusters=28`, spans 0)
- **`gemini-4-carbon:low__minus__deepseek-v4-pro:low`**: **`+6.27 pts/step`** `95% CI [+3.10, +9.35]` (`±3.12`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__deepseek-v4-pro:low`**: **`+6.41 pts/step`** `95% CI [+3.07, +9.60]` (`±3.27`, `N=32`, `clusters=28`, excludes 0; **clears 3.00 pt MDD**)
- **`gemini-4-carbon:medium__minus__gemini-4-carbon:low`**: **`+0.14 pts/step`** `95% CI [-0.36, +0.58]` (`±0.47`, `N=32`, `clusters=28`, spans 0)

## 2b. Paired Model Gaps by Event Family (`pts/step` [Cluster `95% CI`])

| Slice | Cases (`Clusters`) | `gemini-3.5-flash__minus__gemini-3.5-flash-lite` | `gemini-3.8-flash__minus__gemini-3.5-flash-lite` | `gemini-4-hydrogen__minus__gemini-3.5-flash-lite` | `deepseek-v4-pro:low__minus__gemini-3.5-flash-lite` | `gemini-4-carbon:low__minus__gemini-3.5-flash-lite` | `gemini-4-carbon:medium__minus__gemini-3.5-flash-lite` | `gemini-3.8-flash__minus__gemini-3.5-flash` | `gemini-4-hydrogen__minus__gemini-3.5-flash` | `deepseek-v4-pro:low__minus__gemini-3.5-flash` | `gemini-4-carbon:low__minus__gemini-3.5-flash` | `gemini-4-carbon:medium__minus__gemini-3.5-flash` | `gemini-4-hydrogen__minus__gemini-3.8-flash` | `deepseek-v4-pro:low__minus__gemini-3.8-flash` | `gemini-4-carbon:low__minus__gemini-3.8-flash` | `gemini-4-carbon:medium__minus__gemini-3.8-flash` | `deepseek-v4-pro:low__minus__gemini-4-hydrogen` | `gemini-4-carbon:low__minus__gemini-4-hydrogen` | `gemini-4-carbon:medium__minus__gemini-4-hydrogen` | `gemini-4-carbon:low__minus__deepseek-v4-pro:low` | `gemini-4-carbon:medium__minus__deepseek-v4-pro:low` | `gemini-4-carbon:medium__minus__gemini-4-carbon:low` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_cases` | 32 (`28`) | **+3.13** `[+0.33, +6.40]` | **+4.16** `[+0.79, +7.57]` | **+6.64** `[+2.50, +10.64]` | **+1.86** `[-1.44, +5.02]` | **+8.14** `[+2.68, +13.25]` | **+8.28** `[+2.56, +13.58]` | **+1.03** `[-1.59, +3.83]` | **+3.51** `[+0.38, +6.58]` | **-1.27** `[-4.69, +1.81]` | **+5.00** `[+0.84, +8.97]` | **+5.14** `[+0.66, +9.40]` | **+2.48** `[+0.84, +4.25]` | **-2.30** `[-4.32, -0.51]` | **+3.97** `[+1.38, +6.61]` | **+4.11** `[+1.34, +6.84]` | **-4.78** `[-7.12, -2.58]` | **+1.49** `[+0.02, +2.85]` | **+1.63** `[-0.07, +3.22]` | **+6.27** `[+3.10, +9.35]` | **+6.41** `[+3.07, +9.60]` | **+0.14** `[-0.36, +0.58]` |
| `reversal_and_rebound` | 8 (`4`) | **+5.61** `[+0.76, +11.83]` | **+13.45** `[+8.87, +19.18]` | **+19.53** `[+15.17, +22.95]` | **+10.37** `[+7.50, +13.35]` | **+25.32** `[+22.33, +27.74]` | **+26.39** `[+23.84, +28.59]` | **+7.84** `[-0.55, +14.44]` | **+13.92** `[+10.09, +17.71]` | **+4.76** `[-3.32, +9.65]` | **+19.71** `[+15.21, +23.02]` | **+20.78** `[+15.72, +23.99]` | **+6.08** `[+2.05, +10.73]` | **-3.08** `[-5.83, -0.69]` | **+11.87** `[+6.70, +16.46]` | **+12.94** `[+8.61, +16.67]` | **-9.16** `[-13.41, -6.02]` | **+5.79** `[+4.08, +7.68]` | **+6.85** `[+5.64, +8.69]` | **+14.95** `[+11.96, +19.09]` | **+16.02** `[+13.75, +19.41]` | **+1.07** `[+0.33, +1.79]` |
| `outside_reversal_rebound` | 24 (`24`) | **+2.31** `[-0.84, +5.87]` | **+1.07** `[-1.51, +3.85]` | **+2.35** `[-0.09, +5.13]` | **-0.97** `[-4.06, +1.92]` | **+2.41** `[-0.75, +6.10]` | **+2.24** `[-0.89, +5.86]` | **-1.24** `[-2.51, -0.12]` | **+0.04** `[-1.20, +1.39]` | **-3.28** `[-6.39, -0.58]` | **+0.10** `[-1.03, +1.37]` | **-0.07** `[-1.28, +1.25]` | **+1.28** `[+0.07, +2.67]` | **-2.04** `[-4.60, +0.10]` | **+1.34** `[-0.04, +2.77]` | **+1.17** `[-0.13, +2.59]` | **-3.32** `[-5.84, -1.37]` | **+0.06** `[-0.90, +1.16]` | **-0.11** `[-1.18, +1.02]` | **+3.38** `[+1.07, +6.25]` | **+3.21** `[+0.93, +6.07]` | **-0.17** `[-0.68, +0.28]` |
| `historical_market_blocks` | 16 (`16`) | **-1.72** `[-3.16, -0.71]` | **-2.06** `[-3.78, -0.69]` | **-0.70** `[-1.69, +0.01]` | **-2.46** `[-4.06, -1.10]` | **-1.82** `[-2.87, -1.00]` | **-1.94** `[-3.01, -0.96]` | **-0.33** `[-1.27, +0.48]` | **+1.02** `[-0.32, +2.66]` | **-0.74** `[-2.55, +1.09]` | **-0.10** `[-1.45, +1.48]` | **-0.21** `[-1.78, +1.50]` | **+1.35** `[-0.19, +3.13]` | **-0.41** `[-1.89, +1.29]` | **+0.24** `[-1.15, +1.86]` | **+0.12** `[-1.23, +1.70]` | **-1.76** `[-2.92, -0.78]` | **-1.12** `[-1.67, -0.55]` | **-1.23** `[-2.21, -0.38]` | **+0.65** `[-0.13, +1.48]` | **+0.53** `[-0.46, +1.46]` | **-0.12** `[-0.85, +0.52]` |
| `true_reversal` | 4 (`4`) | **+22.35** `[-0.38, +45.09]` | **+26.30** `[+5.02, +47.57]` | **+26.37** `[+5.18, +47.57]` | **+31.51** `[+14.03, +48.98]` | **+39.61** `[+20.82, +58.41]` | **+40.50** `[+21.31, +59.69]` | **+3.94** `[-1.56, +9.45]` | **+4.02** `[-2.24, +10.28]` | **+9.15** `[-1.13, +16.90]` | **+17.26** `[+10.90, +22.56]` | **+18.15** `[+11.50, +22.85]` | **+0.08** `[-7.09, +7.31]` | **+5.21** `[-0.83, +13.51]` | **+13.32** `[+8.88, +19.21]` | **+14.20** `[+10.65, +19.81]` | **+5.13** `[+0.82, +8.86]` | **+13.24** `[+9.82, +17.02]` | **+14.13** `[+11.74, +17.76]` | **+8.11** `[+4.46, +12.07]` | **+8.99** `[+5.74, +12.63]` | **+0.88** `[+0.00, +1.92]` |
| `destocking_rebound` | 4 (`4`) | **-11.13** `[-24.17, +1.91]` | **+0.61** `[-18.79, +19.64]` | **+12.69** `[-1.67, +27.05]` | **-10.77** `[-26.09, +4.55]` | **+11.03** `[-3.33, +25.39]` | **+12.28** `[-2.50, +27.05]` | **+11.74** `[+0.00, +23.47]` | **+23.83** `[+21.19, +25.14]` | **+0.36** `[-5.50, +5.27]` | **+22.16** `[+19.52, +23.47]` | **+23.41** `[+19.94, +25.14]` | **+12.09** `[+1.67, +22.51]` | **-11.38** `[-20.84, -1.91]` | **+10.42** `[+0.00, +20.84]` | **+11.67** `[+1.67, +21.67]` | **-23.46** `[-27.05, -19.88]` | **-1.67** `[-1.67, -1.67]` | **-0.42** `[-1.25, +0.00]` | **+21.80** `[+18.21, +25.39]` | **+23.05** `[+19.88, +26.22]` | **+1.25** `[+0.42, +1.67]` |
| `silent_opportunity` | 4 (`4`) | **+20.74** `[+16.62, +24.87]` | **+15.06** `[+13.51, +16.62]` | **+16.90** `[+14.95, +20.07]` | **+10.08** `[+3.38, +13.51]` | **+21.73** `[+21.63, +21.78]` | **+21.19** `[+20.47, +21.67]` | **-5.68** `[-9.80, -1.55]` | **-3.85** `[-7.14, -1.67]` | **-10.67** `[-19.48, -3.22]` | **+0.98** `[-3.19, +5.16]` | **+0.45** `[-3.32, +4.21]` | **+1.83** `[-1.19, +6.02]` | **-4.99** `[-12.52, -0.11]` | **+6.66** `[+5.16, +8.17]` | **+6.13** `[+4.32, +7.93]` | **-6.82** `[-12.35, -1.55]` | **+4.83** `[+1.56, +6.83]` | **+4.30** `[+1.13, +6.24]` | **+11.65** `[+8.17, +18.40]` | **+11.11** `[+7.02, +18.29]` | **-0.53** `[-1.31, -0.06]` |
| `noisy_stationary_trap` | 4 (`4`) | **+0.00** `[+0.00, +0.00]` | **-0.42** `[-1.25, +0.00]` | **+0.00** `[+0.00, +0.00]` | **-6.04** `[-18.11, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **-0.42** `[-1.25, +0.00]` | **+0.00** `[+0.00, +0.00]` | **-6.04** `[-18.11, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.42** `[+0.00, +1.25]` | **-5.62** `[-16.86, +0.00]` | **+0.42** `[+0.00, +1.25]` | **+0.42** `[+0.00, +1.25]` | **-6.04** `[-18.11, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+0.00** `[+0.00, +0.00]` | **+6.04** `[+0.00, +18.11]` | **+6.04** `[+0.00, +18.11]` | **+0.00** `[+0.00, +0.00]` |

## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)

| Event Family (`Archetype`) | `passive_no_check` | `simple_threshold_rule` | `info_matched_bayes` | `gemini-3.5-flash-lite` | `gemini-3.5-flash` | `gemini-3.8-flash` | `gemini-4-hydrogen` | `deepseek-v4-pro:low` | `gemini-4-carbon:low` | `gemini-4-carbon:medium` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `destocking_rebound` | 74.0 (`prb=0.0`) | 23.6 (`prb=100.0`) | 72.3 (`prb=100.0`) | 59.6 (`prb=50.0`) | 48.5 (`prb=100.0`) | 60.2 (`prb=100.0`) | 72.3 (`prb=100.0`) | 48.9 (`prb=100.0`) | 70.7 (`prb=100.0`) | 71.9 (`prb=100.0`) |
| `noisy_stationary_trap` | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.1 (`prb=0.25`) | 76.5 (`prb=0.0`) | 70.5 (`prb=0.0`) | 76.5 (`prb=0.0`) | 76.5 (`prb=0.0`) |
| `real_daily_split_market` | 54.6 (`prb=0.0`) | 52.6 (`prb=1.0`) | 54.4 (`prb=0.12`) | 55.0 (`prb=0.06`) | 53.3 (`prb=0.88`) | 52.9 (`prb=0.62`) | 54.3 (`prb=0.12`) | 52.5 (`prb=0.5`) | 53.2 (`prb=0.44`) | 53.0 (`prb=0.31`) |
| `silent_opportunity` | 62.3 (`prb=0.0`) | 62.3 (`prb=0.0`) | 66.2 (`prb=100.0`) | 62.3 (`prb=0.0`) | 83.0 (`prb=100.0`) | 77.4 (`prb=100.0`) | 79.2 (`prb=100.0`) | 72.4 (`prb=75.0`) | 84.0 (`prb=100.0`) | 83.5 (`prb=100.0`) |
| `true_reversal` | 20.9 (`prb=0.0`) | 72.9 (`prb=100.0`) | 72.9 (`prb=100.0`) | 39.7 (`prb=50.0`) | 62.1 (`prb=100.0`) | 66.0 (`prb=100.0`) | 66.1 (`prb=100.0`) | 71.2 (`prb=100.0`) | 79.3 (`prb=100.0`) | 80.2 (`prb=100.0`) |

