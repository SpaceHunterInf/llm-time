# `AlphaDesk-Bench v1.0` Frontier VOI & Change-Awareness Evaluation: `alphadesk_frontier_bench_v1_dev32`

- **Split:** `dev` (`N = 32` strictly independent, non-overlapping cases) | **Declared `thinking_budget`:** `512` | **Total Spend:** `$3.0389`
- **Resolution Power:** Median Paired 95% CI Half-Width = **`±4.50 pts/step`** | **Pre-Registered Practical Frontier Margin (`MDD`):** **`5.17 pts/step`**

## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)

| System / Model | **Net Payoff (pts/step)** | **`%` of Info-Bayes** | Gap vs. Info-Bayes | Helpful Check% | **Wasted Probes/Case (↓)** | Destock False-Abandon% | Shift Recov Step (↓) | **Fixed-Basket CRPS (↓)** | `80%` Cov | Repairs | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`passive_no_check`** | **55.86** | **91.3%** | `-6.68` | 0% | **0.00** | 0% | 7.00 | **6.36** | 83.9% | 0 | `$0.0000` |
| **`simple_threshold_rule`** | **54.64** | **88.6%** | `-7.90` | 67% | **0.90** | 100% | 5.50 | **6.36** | 83.9% | 0 | `$0.0000` |
| **`info_matched_bayes`** | **62.54** | **100.0%** | `+0.00` | 100% | **0.10** | 0% | 4.75 | **6.36** | 83.9% | 0 | `$0.0000` |
| **`gemini-3.5-flash-lite`** | **54.76** | **90.2%** | `-7.78` | 58% | **0.05** | 75% | 7.00 | **5.74** | 80.2% | 0 | `$0.1832` |
| **`gemini-3.5-flash`** | **58.07** | **94.5%** | `-4.48` | 100% | **0.55** | 100% | 6.38 | **6.05** | 82.8% | 0 | `$0.4792` |
| **`gemini-3.8-flash`** | **61.55** | **99.5%** | `-0.99` | 100% | **0.50** | 25% | 6.62 | **5.96** | 78.1% | 0 | `$0.5485` |
| **`gemini-4-hydrogen`** | **62.75** | **101.0%** | `+0.21` | 100% | **0.15** | 0% | 5.25 | **5.67** | 80.2% | 0 | `$1.8281` |

## 2. Paired Uncertainty Intervals Across Independent Events (`95%` Bootstrap CI)

- **`gemini-3.5-flash-lite__minus__info_matched_bayes`**: **`-7.78 pts/step`** `95% CI [-14.75, -1.88]` (`±6.43`, `N=32`)
- **`gemini-3.5-flash-lite__minus__passive_no_check`**: **`-1.10 pts/step`** `95% CI [-5.02, +2.84]` (`±3.93`, `N=32`)
- **`gemini-3.5-flash__minus__info_matched_bayes`**: **`-4.48 pts/step`** `95% CI [-8.91, -0.15]` (`±4.38`, `N=32`)
- **`gemini-3.5-flash__minus__passive_no_check`**: **`+2.20 pts/step`** `95% CI [-3.80, +8.29]` (`±6.05`, `N=32`)
- **`gemini-3.8-flash__minus__info_matched_bayes`**: **`-0.99 pts/step`** `95% CI [-4.37, +2.39]` (`±3.38`, `N=32`)
- **`gemini-3.8-flash__minus__passive_no_check`**: **`+5.69 pts/step`** `95% CI [+0.46, +11.61]` (`±5.57`, `N=32`)
- **`gemini-4-hydrogen__minus__info_matched_bayes`**: **`+0.21 pts/step`** `95% CI [-2.42, +3.01]` (`±2.72`, `N=32`)
- **`gemini-4-hydrogen__minus__passive_no_check`**: **`+6.89 pts/step`** `95% CI [+1.68, +12.96]` (`±5.64`, `N=32`)
- **`gemini-3.5-flash__minus__gemini-3.5-flash-lite`**: **`+3.31 pts/step`** `95% CI [-1.13, +8.09]` (`±4.61`, `N=32`)
- **`gemini-3.8-flash__minus__gemini-3.5-flash-lite`**: **`+6.79 pts/step`** `95% CI [+1.66, +12.43]` (`±5.38`, `N=32`)
- **`gemini-4-hydrogen__minus__gemini-3.5-flash-lite`**: **`+7.99 pts/step`** `95% CI [+3.10, +13.57]` (`±5.24`, `N=32`)
- **`gemini-3.8-flash__minus__gemini-3.5-flash`**: **`+3.48 pts/step`** `95% CI [+1.05, +6.40]` (`±2.68`, `N=32`)
- **`gemini-4-hydrogen__minus__gemini-3.5-flash`**: **`+4.68 pts/step`** `95% CI [+1.79, +8.04]` (`±3.13`, `N=32`)
- **`gemini-4-hydrogen__minus__gemini-3.8-flash`**: **`+1.20 pts/step`** `95% CI [-0.14, +2.89]` (`±1.51`, `N=32`)

## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)

| Event Family (`Archetype`) | `passive_no_check` | `simple_threshold_rule` | `info_matched_bayes` | `gemini-3.5-flash-lite` | `gemini-3.5-flash` | `gemini-3.8-flash` | `gemini-4-hydrogen` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `destocking_rebound` | 74.0 (`prb=0.0`) | 22.6 (`prb=100.0`) | 72.3 (`prb=100.0`) | 52.9 (`prb=100.0`) | 45.3 (`prb=100.0`) | 66.5 (`prb=100.0`) | 71.9 (`prb=100.0`) |
| `noisy_stationary_trap` | 76.2 (`prb=0.0`) | 76.2 (`prb=0.0`) | 76.2 (`prb=0.0`) | 76.2 (`prb=0.0`) | 76.2 (`prb=0.0`) | 76.2 (`prb=0.0`) | 76.2 (`prb=0.0`) |
| `real_daily_split_market` | 53.4 (`prb=0.0`) | 50.8 (`prb=1.12`) | 53.2 (`prb=0.12`) | 52.8 (`prb=0.06`) | 51.8 (`prb=0.69`) | 51.7 (`prb=0.62`) | 51.8 (`prb=0.19`) |
| `silent_opportunity` | 62.3 (`prb=0.0`) | 62.3 (`prb=0.0`) | 66.2 (`prb=100.0`) | 67.5 (`prb=50.0`) | 78.3 (`prb=100.0`) | 79.1 (`prb=100.0`) | 79.1 (`prb=100.0`) |
| `true_reversal` | 20.9 (`prb=0.0`) | 72.9 (`prb=100.0`) | 72.9 (`prb=100.0`) | 30.4 (`prb=25.0`) | 57.8 (`prb=100.0`) | 63.7 (`prb=100.0`) | 67.8 (`prb=100.0`) |

