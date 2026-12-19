# Agent Handover & Peer Onboarding Guide (`llm-time` · 19 December 2026)

> **For Teammates & Their AI Agents (`Codex`, `Claude Code`, `Gemini / Antigravity`, `Cursor`):**
> Read this file right after [`AGENTS.md`](AGENTS.md). It gives you the exact state of the research sprint, verified results and SHA-256 freeze hashes, **untouched holdout pools you must NOT burn**, domain gotchas, and `$0.00` verification commands so you can contribute safely in under 3 minutes.

---

## 1. 60-Second Project Snapshot & Paper Direction

- **Target Venue:** **ICML 2027** (Datasets, Evaluations & Benchmarks / Agentic Adaptation — abstract **14 Jan 2027**, paper **22 Jan 2027 AoE**).
- **Problem We Study:** Tool-using LLM agents deployed with an **imperfect or stale procedure manual** under **silent non-stationary policy drift** (`A -> B -> A` oscillations, category/geography closures, brand-specific permissive exceptions) where the environment returns only sparse **`0 / 100` pass/fail episode outcomes**—no stack traces, no rule IDs, and no policy bulletins.
- **Core Empirical Finding Across Domains (`AlphaDesk` $\to$ `Banking L3` $\to$ `Retail L3`):**
  1. **Unchecked self-authored rules become an anti-adaptation ratchet:** LLM-compiled memory/playbooks (`MDFR v1`, `SGEH`, `SkillBook`, `epistemic_voi`) over-generalize sparse failures into sticky rules (`0%` post-overturn revision on `AlphaDesk overturn20`, `+1` net over a cached manual on `Banking L3`).
  2. **Deterministic localized precedent review + matched manual controls separate real feedback value from manual-compliance noise:** Representing candidate causes over public tool fields, solving minimum-cardinality conflict explanations, **deferring whenever uneliminated causes or refusal codes imply different actions**, and comparing **`Manual + Current Feedback` (`A_strict_current`)** directly against **`Manual Alone` (`A_no_history`)** and **`Manual + Lagged Feedback` (`A_strict_lagged`)** isolates what recent experience truly buys beyond reading the manual carefully.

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
- `src/core/ledger.py` & `src/core/llm_client.py` — `fcntl.flock`-locked append-only `CostLedger` (`results/ledger/api_ledger.jsonl`, currently **`$334.201945` across `125,026` calls**) and `MeteredLLMClient`.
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
  tests/test_retail_transfer_pilot.py \
  tests/test_serving_prefix_and_retail_logs_offline.py \
  tests/test_independent_banking_study.py \
  tests/test_unit_review_offline_controls.py \
  tests/test_slb_workflow_routing.py -q

# 2. Re-verify $0.00 Gate-0 isolation & reserve counts for Retail L3 and Banking L3:
uv run python scripts/run_retail_transfer_pilot.py --gate0-only

# 3. Verify cost ledger total ($334.201945 across 125,026 calls as of 19 Dec 2026):
cat results/ledger/summary.json
```

---

## 6. Open Next Decisions (Handoff Queue)

**[Codex audit and staged plan · 19 December](setup-debates/2026-12-19-retail-audit-and-next-stage.md)** & **[Completed Phase A `$0.00` own-feedback / no-draft report](results/runs/slb_retail_phase_a_own_feedback_20261219/summary.md).** The hash, ledger, paired-score and test-decision checks passed (`slb_retail_transfer_pilot_20261219`, treated as a modified development study because exchange pruning previously saw window labels; `T06` was a P.O. Box exchange). Following PI `GO`, Gemini completed **Phase A at `$0.00`** (`0` API calls; `slb_retail_transfer_pilot_20261219` byte-immutable; freeze `6a41fa4a...`): removing hidden window labels yielded `45/45` scrambling invariance and `0/45` divergence; under **closed-loop `Own-Feedback`**, both `Simple Scoped Memory` (`Brand Z3 + Z8`) and `Full Blinded Reviewer` recovered from their own failed refund attempts (`S12`, `S14` -> `S18` -> `T17, T18`), beating `Manual` **`15/24` vs `13/24` on serving** and **`15/21` vs `13/21` on tests** while **tying each other `45/45`**; the **`$0.00` No-Draft deterministic route** matched draft-backed decisions **`45/45`** (`0` parser failures, `0` draft fallbacks); and the isolated six-miss diagnostic showed `4/6` misses (`T02, T04, T08, T13`) fix from carry-out/quote precedents alone while `2/6` whole-order exchange refusals (`T06` P.O. Box, `T14` TX) still defer across `3` refusal codes without refusal-code feedback.

**Next proposed job (Phase B, held pending Codex verification & separate PI `GO`).** Codex verifies Phase A (`tests/test_retail_phase_a_own_feedback.py`) and reviews the [proposed `$0.00` No-Draft Phase B `42`-serving-request own-feedback specification](setup-debates/2026-12-19-retail-audit-and-next-stage.md#5-proposed-phase-b-specification-000-deterministic-own-feedback-stream--held-pending-codex-review--separate-pi-go) (`14/window` unused return/exchange serving requests pairing `NoDraft_Manual`, `NoDraft_Simple_OwnFeedback`, `NoDraft_FullBlinded_OwnFeedback`, and `Frozen_Older_Checkpoint`, keeping all `113` Retail and `47` Banking reserve tests untouched). **No Phase B execution or spending is authorized until separate PI `GO`.**
