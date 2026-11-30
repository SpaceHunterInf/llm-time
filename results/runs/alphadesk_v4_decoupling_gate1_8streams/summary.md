# `AlphaDesk-v0.4` & Real Ken French Decoupling Benchmark: `alphadesk_v4_decoupling_gate1_8streams`

- **Main Model:** `gemini-3.8-flash` | **Cross-Scale Local Drafter:** `Qwen/Qwen3-8B` (`$0.00` RTX 8000 FP16)
- **Evaluated Streams (`M = 8`):** `['kf_dev_dotcom_rotation', 'kf_dev_energy_tech_shift', 'kf_dev_gfc_cycle', 'kf_dev_late_cycle_vol', 'v4_pullforward_trap', 'v4_spin_boiling_frog', 'v4_twin_collapse', 'v4_twin_rebound']` | **Total API Spend:** `$10.0709`

## 1. Co-Primary Leaderboard (Probabilistic Forecast Skill + Net Bellman-DP Decision Utility)

| Arm | Post-W1 DP Utility (%) | Full DP Utility (%) | **CRPS Skill (%)** | Mean CRPS (↓) | `80%` Coverage | Break Brier (↓) | Probes | Calls/Stream | USD/Stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`monolithic_2call`** | **78.76%** | 76.24% | **+25.93%** | 6.34 | 73.1% | 0.2378 | 1.6 | 74 | `$0.1729` |
| **`srn_baseline`** | **77.13%** | 73.31% | **+17.52%** | 9.33 | 68.2% | 0.1649 | 0.9 | 49 | `$0.0917` |
| **`sgeh_vbq_v3`** | **82.45%** | 78.92% | **+36.00%** | 6.41 | 73.1% | 0.1874 | 17.6 | 58 | `$0.1544` |
| **`decoupled_uncalibrated`** | **76.08%** | 73.01% | **+26.12%** | 6.60 | 72.7% | 0.1855 | 6.8 | 79 | `$0.3652` |
| **`decoupled_calibrated`** | **74.02%** | 73.66% | **+19.50%** | 6.31 | 81.0% | 0.1578 | 0.2 | 72 | `$0.3590` |
| **`qwen8b_drafter_cal`** | **71.12%** | 69.09% | **+25.46%** | 7.96 | 84.1% | 0.1672 | 0.2 | 72 | `$0.1146` |

## 2.1 Mode A: `AlphaDesk-v0.4` Time-Series, Pull-Forward & Spin Traps (Exact Latent + DP Ground Truth)

| Arm | Post-W1 DP Utility (%) | CRPS Skill (%) | Mean CRPS (↓) | `80%` Coverage | Break Brier (↓) | Probes |
|---|---:|---:|---:|---:|---:|---:|
| `monolithic_2call` | **70.06%** | **+66.06%** | 2.80 | 87.9% | 0.2536 | 2.8 |
| `srn_baseline` | **65.45%** | **+49.37%** | 8.33 | 77.3% | 0.1469 | 1.5 |
| `sgeh_vbq_v3` | **86.26%** | **+66.38%** | 4.68 | 81.0% | 0.1825 | 15.8 |
| `decoupled_uncalibrated` | **69.08%** | **+61.04%** | 4.06 | 88.6% | 0.1741 | 2.8 |
| `decoupled_calibrated` | **60.90%** | **+49.33%** | 3.13 | 88.6% | 0.1349 | 0.2 |
| `qwen8b_drafter_cal` | **55.26%** | **+59.39%** | 6.37 | 96.2% | 0.1527 | 0.0 |

## 2.2 Mode B: De-Identified Official Kenneth French 10-Industry Real Returns (`dev <= 201912`)

| Arm | Post-W1 DP Utility (%) | CRPS Skill (%) | Mean CRPS (↓) | `80%` Coverage | Break Brier (↓) | Probes |
|---|---:|---:|---:|---:|---:|---:|
| `monolithic_2call` | **87.46%** | **-14.20%** | 9.89 | 58.3% | 0.2220 | 0.5 |
| `srn_baseline` | **88.80%** | **-14.33%** | 10.32 | 59.1% | 0.1829 | 0.2 |
| `sgeh_vbq_v3` | **78.64%** | **+5.63%** | 8.15 | 65.2% | 0.1923 | 19.5 |
| `decoupled_uncalibrated` | **83.07%** | **-8.80%** | 9.13 | 56.8% | 0.1970 | 10.8 |
| `decoupled_calibrated` | **87.13%** | **-10.34%** | 9.49 | 73.5% | 0.1807 | 0.2 |
| `qwen8b_drafter_cal` | **86.99%** | **-8.47%** | 9.54 | 72.0% | 0.1817 | 0.5 |

## 3. Paired Bootstrap Contrasts (`N` Stream-Seeds)

- **`util__cal_minus_monolithic`**: **`-4.74`** `95% CI [-12.97, +1.31]` (`n=8`)
- **`util__cal_minus_uncalibrated`**: **`-2.06`** `95% CI [-11.98, +8.23]` (`n=8`)
- **`util__qwen8b_cal_minus_monolithic`**: **`-7.64`** `95% CI [-13.98, -2.04]` (`n=8`)
- **`util__cal_minus_srn`**: **`-3.11`** `95% CI [-13.76, +5.23]` (`n=8`)
- **`crps_skill__cal_minus_monolithic`**: **`-6.43`** `95% CI [-20.07, +4.97]` (`n=8`)
- **`crps_skill__cal_minus_uncalibrated`**: **`-6.62`** `95% CI [-17.60, +2.44]` (`n=8`)
- **`crps_skill__qwen8b_cal_minus_monolithic`**: **`-0.47`** `95% CI [-10.58, +8.28]` (`n=8`)
- **`crps_skill__cal_minus_srn`**: **`+1.98`** `95% CI [-16.90, +20.83]` (`n=8`)
- **`raw_crps__cal_minus_monolithic`**: **`-0.03`** `95% CI [-0.51, +0.37]` (`n=8`)
- **`raw_crps__cal_minus_uncalibrated`**: **`-0.29`** `95% CI [-1.27, +0.58]` (`n=8`)
- **`raw_crps__qwen8b_cal_minus_monolithic`**: **`+1.61`** `95% CI [+0.14, +3.11]` (`n=8`)
- **`raw_crps__cal_minus_srn`**: **`-3.02`** `95% CI [-5.89, -0.83]` (`n=8`)

## 4. Per-Stream Breakdown (`Post-W1 DP Utility %` / `CRPS Skill %`)

| Stream | `monolithic_2call` | `srn_baseline` | `sgeh_vbq_v3` | `decoupled_uncalibrated` | `decoupled_calibrated` | `qwen8b_drafter_cal` |
|---|---:|---:|---:|---:|---:|---:|
| `kf_dev_dotcom_rotation` | 77.4% / `-27.0%` | 82.1% / `-37.8%` | 74.2% / `-3.1%` | 73.6% / `-10.9%` | 79.2% / `-12.8%` | 78.2% / `-20.0%` |
| `kf_dev_energy_tech_shift` | 91.8% / `-7.8%` | 92.0% / `+1.8%` | 77.2% / `-5.4%` | 87.9% / `-17.5%` | 90.7% / `-11.8%` | 91.7% / `-6.2%` |
| `kf_dev_gfc_cycle` | 88.9% / `-17.9%` | 86.7% / `-11.4%` | 77.8% / `+22.5%` | 83.7% / `+0.5%` | 87.0% / `-4.7%` | 88.1% / `-10.6%` |
| `kf_dev_late_cycle_vol` | 91.8% / `-4.1%` | 94.4% / `-9.9%` | 85.4% / `+8.6%` | 87.2% / `-7.3%` | 91.6% / `-12.1%` | 90.0% / `+3.0%` |
| `v4_pullforward_trap` | 70.8% / `+53.3%` | 65.6% / `-2.3%` | 91.5% / `+67.8%` | 71.7% / `+54.4%` | 58.5% / `+51.6%` | 66.2% / `+53.9%` |
| `v4_spin_boiling_frog` | 90.5% / `+77.2%` | 48.2% / `+77.7%` | 84.9% / `+61.2%` | 82.2% / `+54.5%` | 60.5% / `+33.4%` | 77.4% / `+50.7%` |
| `v4_twin_collapse` | 59.8% / `+49.7%` | 100.0% / `+66.7%` | 89.2% / `+75.0%` | 41.8% / `+86.6%` | 64.9% / `+50.6%` | 36.0% / `+66.8%` |
| `v4_twin_rebound` | 59.2% / `+84.0%` | 48.0% / `+55.3%` | 79.4% / `+61.5%` | 80.6% / `+48.7%` | 59.8% / `+61.8%` | 41.4% / `+66.2%` |

