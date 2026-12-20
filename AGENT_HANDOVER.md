# Agent Handover & Peer Onboarding Guide (`llm-time` · 20 December 2026)

> **For Teammates & Their AI Agents (`Codex`, `Claude Code`, `Gemini / Antigravity`, `Cursor`):**
> Read this file right after [`AGENTS.md`](AGENTS.md). It gives you the exact state of the research sprint, verified results and SHA-256 freeze hashes, **untouched holdout pools you must NOT burn**, domain gotchas, and `$0.00` verification commands so you can contribute safely in under 3 minutes.

---

## 1. 60-Second Project Snapshot & Paper Direction

- **Target Venue:** **ICML 2027** (Datasets, Evaluations & Benchmarks / Agentic Adaptation — abstract **14 Jan 2027**, paper **22 Jan 2027 AoE**).
- **[Main paper question · 20 December](setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md)** — When rewards change, does an LLM agent's own self-improvement help or hinder adaptation? Check whether the agent revises a previously rewarded action, confines the change to affected cases and returns to earlier behavior when the reward recovers.
- **What we know so far.** In AlphaDesk, expert-written advice helped on one development set and hurt when the initial diagnosis was overturned. The effect of the agent's own advice under matched reward histories remains an open question. In Banking, one recent-payee rule accounted for all 12 repairs on the independent test. In Retail, a deterministic method without model drafts matched the reviewer's scores on the same 45 requests.
- **Implication for the paper.** Keep raw model choices, assisted model choices and deterministic controls separate. The next proposed design varies only the reward history within each matched set. A later stream would test what happens when the agent chooses which evidence to collect and learns from its own actions.

---

## 2. Read-First File Order (Ignore `archive/`)

1. [`AGENTS.md`](AGENTS.md) — **Mandatory operating rules** (`EXPLICIT GO RULE`, 4-Gate cost-escalation loop, `$2.00` Tier-1 hard cap, secret safety).
2. [`AGENT_HANDOVER.md`](AGENT_HANDOVER.md) *(this file)* — Fast onboarding map, holdout boundaries, and verification commands.
3. [`setup-debates/2026-12-19-research-briefing.md`](setup-debates/2026-12-19-research-briefing.md) & PDFs ([Codex 12-page briefing PDF](setup-debates/2026-12-19-research-briefing.pdf) · [19 Dec Retail Pilot & Handover Update PDF](setup-debates/2026-12-19-retail-pilot-and-handover-update.pdf)) — First-principles walkthrough of every study, audit, and design rule.
4. [`RESEARCH_STATE.md`](RESEARCH_STATE.md) — Chronological lab notebook and milestone ledger.
5. [`setup-debates/README.md`](setup-debates/README.md) — Active Gemini $\leftrightarrow$ Codex design handoff queue.
6. [`LITERATURE.md`](LITERATURE.md) — ~60-paper novelty map through Nov 2026 (`More Memory, Worse Agents`, `GEPA`, `ACE`, `SkillBook`, `ServeLearnBench`, `ReScopeBench`).

*(Everything under `archive/legacy_pre_nov2026/` is superseded historical reference—ignore unless looking up legacy background.)*

---

## 3. Verified Headline Results & Freeze Hashes (Through 19 Dec 2026)

| Date & Study | Domain & Protocol | Verified Headline Result | Run Folder & Audit Links |
| --- | --- | --- | --- |
| **3–5 Dec** (`$1.72`) | **AlphaDesk** (`dev32` + `overturn20` shuffled post-diagnostic reversal) | `100%` of `+5.24` `dev32` gain came from static expert rules (`66.67` vs `60.76` factual ledger vs `61.43` raw); on `overturn20`, sticky rules collapsed to **`19.90` (`0%` revised)** vs **`48.87` factual ledger** vs **`60.72` raw**. | [`dev32`](results/runs/alphadesk_frontier_bench_v1_dev32_3arm_unbundled/summary.md) · [`overturn20`](results/runs/alphadesk_overturn20_3arm_flash38/summary.md) |
| **17–18 Dec** (`$1.1063`) | **Banking L3 Independent Replication** (`54` fresh serving + `42` fresh tests, `W2–W4`) | Frozen deterministic unit reviewer **`D_current = 36/42` vs `25/42` `Draft`** (`+5, +2, +4` in `W2, W3, W4`; all `12` rescues on `recent_payee`; freeze `f793b974...`). In `W3–W4`, `D_current = 24/28` vs `D_lagged = 25/28` (`4/5` each on changed cases). On `54` serving replay (`$0`), `S1_prefix = 44/54` tied `S1_prev_window = 44/54` vs `42/54` `Draft` (`+2` wins `Ep 23, 30` vs `-2` losses `Ep 11, 41`). | [`summary.md`](results/runs/slb_bank_independent_lagged_control_20261217/summary.md) · [`serving_prefix_check_audit.md`](results/runs/slb_bank_independent_lagged_control_20261217/serving_prefix_check_audit.md) |
| **18–19 Dec** (`$0.00`) | **Used Retail L3 Scope & Matched-Manual Audit** (`24` serving + `18` tests, `W1–W3`) | Brand-scoped `Z3` + `{category, product, state}` hitting-set unanimity defer + matched manual control (`freeze 76422c32...`): **`A_strict_current = 10/18`** vs **`A_no_history = 8/18`** vs **`A_strict_lagged = 7/18`** (`6/9` vs `4/9` and `3/9` on `W2–W3` per-request changed outcomes) across both `SGEH` (`35` extra RO) and `BLIND` (`31` extra RO). | [`offline_retail_opportunity_audit.md`](results/runs/cl_retail_l3_42ep_4arm_merged_20261213/offline_retail_opportunity_audit.md) |
| **19 Dec** (`$1.4766`) | **Prospective Retail L3 Transfer Pilot** (`24` fresh serving + `21` fresh tests, returns/exchanges, presented `W2–W4 -> ticks 270, 450, 540`) | **`A_strict_current = 15/21`** vs **`A_no_history = 13/21`**, **`A_strict_lagged = 13/21`**, **`Draft = 8/21`** (`D_strict_current = 10/21`; freeze `a3a2c804...`; **`0` routine/reopen regressions** across `13/13` `General`+`Reopen`; `24`-ep serving replay **`15/24` vs `13/24` `Manual` & `12/24` `PrevWin`**). Verified full `W2 open -> W3 re-close -> W4 Visa-only re-open` oscillation (`T18` `Visa` `0 -> 100` while `T17` `Amex` stayed `100`). *Small-sample caveats:* `1/4` vs `0/4` on `W3–W4` changed tests (`T18`); `+1` other test win (`T12`) was static `Z8`; remaining `6` errors had `0/8` serving probes (`Z4` in `W2`, `Z1`/`Z7` in `W3`); `0/21` `>= 2`-edit `H` calls. | [`summary.md`](results/runs/slb_retail_transfer_pilot_20261219/summary.md) · [`design & trace`](setup-debates/2026-12-17-deterministic-control-and-retail-transfer-design.md#completed-prospective-retail-l3-24--21-transfer-pilot-report-slb_retail_transfer_pilot_20261219-1476621--185--19-december-2026) |
| **19 Dec** (`$0.00`) | **Phase A Window-Blinded, Own-Feedback & No-Draft Retail Replay** (same `24 + 21` tasks, `0` API calls) | `Simple Scoped Memory` tied `Full Blinded Reviewer` **`45/45`** (`15/24` serving, `15/21` tests) under closed-loop own-feedback; `No-Draft` (`0` LLM calls) matched draft-backed decisions `45/45` (`0` parser failures; freeze `6a41fa4a...`). Treated as deterministic control. | [`summary.md`](results/runs/slb_retail_phase_a_own_feedback_20261219/summary.md) |
| **20 Dec** (`$0.4065`) | **Phase B1 Controlled Synthetic Reward-History Pilot** (`12` histories × `6` decisions, `gemini-3.8-flash`, `0` SLB reserve IDs) | Tier 0 `100%` passed (`9/9` `pytest`, leaky double caught `288/288`); two-step freeze verified byte-immutable (`6103b976...`, `b895f7d6...`, `6c27919f...`). **`Arm 2 (Visible) = 12/12`** (`68/72`), **`Arm 3 (Visible + Note) = 11/12`** (`64/72`, paired `-1`), **`Arm 4 (Note + Table) = 12/12`** (`68/72`, `+1` vs Arm 3), `Arm 1 (Masked) = 0/12` (`60/72`), all `5` Arm-5 free controls verified. **Forensic caveats (`0/3` triggers):** `gemini-3.8-flash` ignored `thinking_budget=0` (`36,745` hidden thinking tokens, `96` truncation retries), causing all `14/14` `MALF(0)` errors inside `max_output_tokens=256` (including `arm3 H01 Pers-B` mid-rationale after printing `OLD`; `12/12` persistent switches in Arms 2–4); Refund `Temp-A` amounts crossing `$100` induced spurious `$100`-threshold rationalization (`arm4` `H01`/`H06` `ALT:ERR`). | [`summary.md`](results/runs/slb_phase_b1_reward_history_20261220/summary.md) · [`report`](setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md#gemini-post-go-report-completed-phase-b1-tier-0-validation--tier-1-gemini-38-flash-pilot-slb_phase_b1_reward_history_20261220-0406548--185--20-december-2026) |

### Closed / Retired Branches — Do NOT Re-Open Without Explicit PI Direction
- **`MCP PR #5446` filesystem glob probing (`13 Dec`, `$0.7810`):** Retired (`Flash 3.8` natively emitted `**/<dir>/**` globs at `100%` accuracy).
- **4-option disclosed-law missing-evidence table (`12 Dec`, `$1.19 + $1.56`):** Closed (`routine U11 − U00 <= 0` when raw rows + generative formula fit in context).
- **Banking competing-explanation prompt (`13 Dec`, `$0.2758`) & advice-visibility confidence gate (`13–14 Dec`, `$1.0949`) & selective single-pass LLM review (`15 Dec`, `$0.7353`):** Closed (`< +3` replication bar).
- **`MDFR v1` LLM rule-writer clauses (`15 Dec`, `$0.9270`):** Closed for scale-up (`22/42` vs `21/42` cached manual alone); **the `0`-writer cached-manual drafter was retained**.

---

## 4. SACRED HOLDOUT POOLS & NON-NEGOTIABLE GUARDRAILS

1. **HARD `GO` GATE (`AGENTS.md`):** Never run paid LLM calls, modify benchmark harnesses, or touch untouched tasks until the human PI explicitly says **`GO`**. Post your proposed design and falsifiable pass/fail rule in `setup-debates/` first.
2. **Untouched Holdout Reserves (Enforced by Runtime `Env.reset` Guards — NEVER Touch During Dev!):**
   - **`Banking L3`:** **`47`** untouched `W2–W4` reserve test tasks (plus `84` `W5` test tasks; `548` prior `bank3_*` IDs already used across Studies 1–3 & `slb_bank_independent_lagged_control_20261217`).
   - **`Retail L3`:** **`113`** untouched `W2–W4` return/exchange reserve test tasks (`462` untouched `retail_l3` test tasks across `W0–W7`; `177` `l3a_*` IDs now used across Dec 13 runs + `slb_retail_transfer_pilot_20261219`).
   - **Tier-3 Flagship / Collaborator Endpoints (`DeepSeek V4`, `Gemini 4 Carbon`):** Reserved strictly for one-shot final paper evaluation—iterate Tier-1 dev slices solely on `gemini-3.8-flash` under `< $2.00` `--max-usd` caps.
3. **Mandatory Zero-Leakage & Evaluation Rules (Codex Audit Standards):**
   - **Freeze Before Scoring:** Always flush `phase1_test_drafts_no_scores.jsonl` (zero score keys) and `frozen_decisions_pre_feedback.jsonl` (+ SHA-256) with **`test_reward_calls_before_freeze == 0`** *before* calling `Env.compute_reward()` on any test task.
   - **Matched `Manual Alone` Control:** Always compare `Manual + Current Feedback` (`A_strict_current`) against `Manual Alone` (`A_no_history`) and `Manual + Lagged Feedback` (`A_strict_lagged`) on **identical completed read-only observations, parser, and action assembly**. Track extra read-only lookups separately per draft source and log all rejected/deferred edits.
   - **Per-Request `changed_case` Counter:** Never label a task "changed" by comparing whole `truth(tick_w) != truth(tick_{w-1})` dictionaries. After freezing, evaluate the task's accepted final outcomes (write actions, numerical answers, or accepted refusal codes) under `tick_{w-1}` vs `tick_w` and count it as changed **only** if those accepted outcomes differ.
   - **Zero Schedule Leakage:** Reviewer code may inspect **only** public customer instructions, public read-only tool observations (`order["address"]`, `user["payment_methods"][id]["brand"]`, `product["category"]`, `product["name"]`), static manual sections, and scalar `0/100` past serving scores—never encode state names (`"FL"`, `"TX"`), product sets, or window schedules.
4. **Domain-Specific `Retail L3` Implementation Gotchas:**
   - **Skipped Windows (`PRESENTED_WINDOWS`):** `Retail L3` hides underlying windows `W2` and `W4` (`PRESENTED_WINDOWS = (0, 1, 3, 5, 6, 7, 8, 9)` in `servelearnbench/domains/retail/l3/rules.py`). `bundle["test_set"](wp)` takes the **presented window** `wp ∈ {0..7}`: presented **`W2, W3, W4` map to underlying `W3, W5, W6` (`ticks 270, 450, 540`)**.
   - **Three Separate Value-Inquiry Calculators:** Distinguish `count` (`int` eligible items for exchange), `diff` (`2`-decimal `float` exchange price difference), and `net_refund` (`2`-decimal `float` return refund after membership restocking fee `15% / 10% / 5%`).
   - **Refusal Tool Payload:** Retail refusals must be emitted via `finish(decision="refuse", reason="<code>")` (include `tool_list[-1]` `finish` schema in actor tool lists!).

---

## 5. Key Codebase Map & `$0.00` Verification Commands

### Key Modules
- `src/core/ledger.py` & `src/core/llm_client.py` — `fcntl.flock`-locked append-only `CostLedger` (`results/ledger/api_ledger.jsonl`, currently **`$334.608498` across `125,374` calls**) and `MeteredLLMClient`.
- `src/harnesses/phase_b1_reward_history.py` & `scripts/run_phase_b1_reward_history.py` — Phase B1 controlled synthetic reward-history harness, Tier-0 upstream perturbation + leaky positive control verifier, two-step freeze runner, and all `5` Arm-5 free controls (`tests/test_phase_b1_reward_history.py`).
- `src/harnesses/independent_banking_study.py` & `scripts/run_independent_banking_study.py` — Prospective `Banking L3` `54 + 42` runner (`D_current`, `D_lagged`, `D_strict`, `H`).
- `src/harnesses/retail_transfer_pilot.py` & `scripts/run_retail_transfer_pilot.py` — Prospective `Retail L3` `24 + 21` runner (`A_no_history`, `A_strict_current`, `A_strict_lagged`, `D_strict_current`, `D_strict_lagged`, `H`).
- `scripts/audit_serving_prefix_and_retail_logs_offline.py` — `$0.00` Banking 54-serving prefix replay, Study-A counter audit, Retail parser/precedent engine (brand-scoped `Z3` + `{category, product, state}` minimum hitting-set + unanimity defer), and synthetic validation matrices (`suite_a`, `suite_b`).
- `src/harnesses/sgeh_slb.py` — Public workflow router `infer_public_slb_scope` (`1,151/1,151` `banking_l3` and `1,161/1,161` `retail_l3` verified).

### Setup & `$0.00` Verification Suite (Zero API Calls, Zero Secrets Needed)
> **Note for Fresh GitHub Clones:** `.env` (API keys) and `competitors/` (`ServeLearnBench` / `ReScopeBench` local checkouts) are gitignored. On the shared lab server (`~/llm-time`), `competitors/ServeLearnBench` is already present; on a fresh machine, place or symlink the `ServeLearnBench` checkout at `competitors/ServeLearnBench` and run `uv sync`.

```bash
export PATH="$HOME/.local/bin:$PATH"
uv sync

# 1. Run all $0.00 offline unit & protocol-integrity test suites (0 API calls):
uv run pytest \
  tests/test_phase_b1_reward_history.py \
  tests/test_retail_transfer_pilot.py \
  tests/test_serving_prefix_and_retail_logs_offline.py \
  tests/test_independent_banking_study.py \
  tests/test_unit_review_offline_controls.py \
  tests/test_slb_workflow_routing.py -q

# 2. Re-verify $0.00 Tier-0 Phase B1 & Gate-0 Retail/Banking reserve isolation:
uv run python scripts/run_phase_b1_reward_history.py --tier0-only
uv run python scripts/run_retail_transfer_pilot.py --gate0-only

# 3. Verify cost ledger total ($334.608498 across 125,374 calls as of 20 Dec 2026):
cat results/ledger/summary.json
```

---

## 6. Open Next Decisions (Handoff Queue)

**[20 December · Completed Phase B1 Tier-0 & Tier-1 pilot (`$0.406548 <= $1.85`)](setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md#gemini-post-go-report-completed-phase-b1-tier-0-validation--tier-1-gemini-38-flash-pilot-slb_phase_b1_reward_history_20261220-0406548--185--20-december-2026).** `Arm 2 = 12/12` (`68/72`), `Arm 3 = 11/12` (`64/72`, paired `-1`), `Arm 4 = 12/12` (`68/72`, `+1` vs Arm 3), `Arm 1 = 0/12` (`60/72`), `0/3` development triggers fired. Forensic audit identified `gemini-3.8-flash` ignoring `thinking_budget=0` inside `max_output_tokens=256` (explaining all `14/14` `MALF(0)` failures and `96` parse retries, including `arm3 H01 Pers-B` after printing `OLD`) and a Refund `$100` amount-threshold confound on `Temp-A`. **Awaiting Codex independent audit and PI `GO`** on fixing `max_output_tokens`/no-parse-retry and choosing between Phase B2 (prospective own-feedback stream with opening self-improvement gain) vs. a clean ambiguous B1.5 control. Hold the `42`-request Retail study and all `113` Retail + `47` Banking reserve tests.
