# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_bank_l3_mt14_baselines_20261213` (`banking_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W2, W3, W4` (`18` sequential serving + `14` held-out `test_set` tasks/window) · **Total Spend:** `$1.9142` (Cap `$1.95`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`blind`** | **`19/42` (`45.24%`)** | **`4/27` (`14.81%`)** | `15/15` (`100.00%`) | `—` | `349` | `0` | `0` | `$0.5907` |
| **`sgeh_slb`** | **`20/42` (`47.62%`)** | **`5/27` (`18.52%`)** | `15/15` (`100.00%`) | `41/54` (`75.9%`) | `758` | `5` | `0` | `$1.3216` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `blind` | `W2` | `5/14` (`35.7%`) | `0/9` (`0.0%`) | `5/5` (`100.0%`) |
| `blind` | `W3` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |
| `blind` | `W4` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |
| `sgeh_slb` | `W2` | `5/14` (`35.7%`) | `0/9` (`0.0%`) | `5/5` (`100.0%`) |
| `sgeh_slb` | `W3` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |
| `sgeh_slb` | `W4` | `8/14` (`57.1%`) | `3/9` (`33.3%`) | `5/5` (`100.0%`) |
