# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_bank_l3_w234_baselines_20261213` (`banking_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W2, W3, W4` (`18` sequential serving + `14` held-out `test_set` tasks/window) · **Total Spend:** `$1.4448` (Cap `$1.95`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`blind`** | **`17/42` (`40.48%`)** | **`4/27` (`14.81%`)** | `13/15` (`86.67%`) | `—` | `288` | `0` | `0` | `$0.4866` |
| **`sgeh_slb`** | **`18/42` (`42.86%`)** | **`5/27` (`18.52%`)** | `13/15` (`86.67%`) | `38/54` (`70.4%`) | `576` | `7` | `0` | `$0.9582` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `blind` | `W2` | `4/14` (`28.6%`) | `0/9` (`0.0%`) | `4/5` (`80.0%`) |
| `blind` | `W3` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |
| `blind` | `W4` | `6/14` (`42.9%`) | `2/9` (`22.2%`) | `4/5` (`80.0%`) |
| `sgeh_slb` | `W2` | `4/14` (`28.6%`) | `0/9` (`0.0%`) | `4/5` (`80.0%`) |
| `sgeh_slb` | `W3` | `6/14` (`42.9%`) | `2/9` (`22.2%`) | `4/5` (`80.0%`) |
| `sgeh_slb` | `W4` | `8/14` (`57.1%`) | `3/9` (`33.3%`) | `5/5` (`100.0%`) |
