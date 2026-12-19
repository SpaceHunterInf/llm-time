# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_bank_l3_mt14_mdfr_20261213` (`banking_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W2, W3, W4` (`18` sequential serving + `14` held-out `test_set` tasks/window) · **Total Spend:** `$1.2740` (Cap `$1.95`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mdfr`** | **`26/42` (`61.90%`)** | **`11/27` (`40.74%`)** | `15/15` (`100.00%`) | `41/54` (`75.9%`) | `592` | `17` | `0` | `$1.2537` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `mdfr` | `W2` | `8/14` (`57.1%`) | `3/9` (`33.3%`) | `5/5` (`100.0%`) |
| `mdfr` | `W3` | `9/14` (`64.3%`) | `4/9` (`44.4%`) | `5/5` (`100.0%`) |
| `mdfr` | `W4` | `9/14` (`64.3%`) | `4/9` (`44.4%`) | `5/5` (`100.0%`) |
