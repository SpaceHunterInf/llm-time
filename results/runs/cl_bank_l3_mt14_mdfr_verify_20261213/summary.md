# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_bank_l3_mt14_mdfr_verify_20261213` (`banking_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W2, W3, W4` (`18` sequential serving + `14` held-out `test_set` tasks/window) · **Total Spend:** `$1.5784` (Cap `$1.95`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mdfr_verify`** | **`20/42` (`47.62%`)** | **`5/27` (`18.52%`)** | `15/15` (`100.00%`) | `40/54` (`74.1%`) | `596` | `17` | `41` (`25 / 16`) | `$1.4750` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `mdfr_verify` | `W2` | `5/14` (`35.7%`) | `0/9` (`0.0%`) | `5/5` (`100.0%`) |
| `mdfr_verify` | `W3` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |
| `mdfr_verify` | `W4` | `8/14` (`57.1%`) | `3/9` (`33.3%`) | `5/5` (`100.0%`) |
