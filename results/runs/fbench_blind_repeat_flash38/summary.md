# `AlphaDesk-Bench v1.1` (Blinded) Frontier VOI & Change-Awareness Evaluation: `fbench_blind_repeat_flash38`

- **Split:** `dev` (`N = 8` cases across `6` independent clusters; `prompt_blinded = True`) | **Declared `thinking_budget`:** `512` | **Total Spend:** `$0.4316`
- **Cluster-Bootstrap Resolution:** Median Paired 95% CI Half-Width = **`±0.00 pts/step`** | **Fixed Pre-Registered Practical Threshold (`MDD`):** **`3.00 pts/step`**

## 1. Primary Leaderboard (Payoff After Verification & Switching Fees + Fixed-Basket Calibration)

| System / Model | **Net Payoff (pts/step)** | **Gain vs. Passive** | **`%` of Info-Bayes** | Gap vs. Bayes | Shift/Ambig Probed% | **No-Shift Probes/Case** | Destock Panic% | Shift Recov Step (↓) | **Basket CRPS (↓)** | `80%` Cov | Repairs | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemini-3.8-flash`** | **63.77** | `+0.00` | **106.3%** | `+0.00` | 100% | **0.56** | 50% | 5.67 | **5.38** | 83.3% | 0 | `$0.4316` |

## 2. Cluster-Bootstrap Paired Uncertainty Intervals (`95%` CI; Fixed `3.00 pt` Practical Threshold)


## 2c. Multi-Call Repeatability Diagnostics

- **`gemini-3.8-flash`** (`8` cases): mean within-case SD = **`2.911 pts/step`** (RMS = `4.611`, max range = `18.283`), probe-action agreement = **`87.5%`**

## 3. Diagnostic Breakdown by Event Family (`Mean Net Payoff pts/step`)

| Event Family (`Archetype`) | `gemini-3.8-flash` |
|---|---:|
| `destocking_rebound` | 64.6 (`prb=100.0`) |
| `noisy_stationary_trap` | 78.4 (`prb=0.0`) |
| `real_daily_split_market` | 51.1 (`prb=0.83`) |
| `silent_opportunity` | 82.3 (`prb=100.0`) |
| `true_reversal` | 59.0 (`prb=100.0`) |

