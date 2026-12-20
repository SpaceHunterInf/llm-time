# RSI under Non-Stationary Reward Paradigms (`llm-time`)

Investigating how tool-using and self-evolving LLM agents behave—and when they should change their mind—when an underlying **policy or reward paradigm shifts silently** over a continuous deployment stream with only sparse pass/fail feedback.

## Start Here (20 December 2026)
- **Onboarding a Teammate or Peer AI Agent (`Codex`, `Claude Code`, `Gemini`, `Cursor`)?** Read **[`AGENT_HANDOVER.md`](AGENT_HANDOVER.md)** first (3-minute quickstart, verified results scoreboard, untouched holdout reserves, domain gotchas, and `$0.00` test commands), alongside **[`AGENTS.md`](AGENTS.md)** (mandatory operating rules and hard `GO` execution gate).
- **[20 December research direction and audit](setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md)**
- **19 December briefing and results**
  - **[When should an AI agent change its mind? (`2026-12-19-research-briefing.md`)](setup-debates/2026-12-19-research-briefing.md)** · **[Codex 12-page Briefing PDF](setup-debates/2026-12-19-research-briefing.pdf)** · **[19 Dec Retail Pilot & Handover Update PDF](setup-debates/2026-12-19-retail-pilot-and-handover-update.pdf)**
  - **[Active Design Handoff (`setup-debates/README.md`)](setup-debates/README.md)** · **[Live Lab Notebook (`RESEARCH_STATE.md`)](RESEARCH_STATE.md)** · **[Offline Interactive Dashboard (`results/supervisor_dashboard.html`)](results/supervisor_dashboard.html)**

## Core Thesis & Current Findings
**How do LLM agents adapt to non-stationary rewards?** We study whether an agent can revise a previously rewarded action, retain what still works and recover when a temporary change ends. We measure what the model does with feedback separately from what its surrounding software can accomplish. See the [20 December research direction, Phase A audit and proposed study](setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md).

Our deterministic reviewer provides a comparison for model behavior. In Retail, a simple memory reproduced the full reviewer's decisions across 45 development requests. The workflow uses two steps.
1. **Represent candidate causes of failed actions over public tool fields**, eliminate causes falsified by clean successes, and **defer (`abstain`) whenever uneliminated causes or refusal codes imply different actions** on a new request.
2. **Separate repairing a sloppy draft from tracking a changing policy** by comparing **`Manual + Current Feedback` (`A_strict_current`)** directly against **`Manual Alone` (`A_no_history`)**, **`Manual + Lagged Feedback` (`A_strict_lagged`)**, and **`Draft`** on pre-frozen decisions (`test_reward_calls_before_freeze == 0`):
   - **Banking L3 (`slb_bank_independent_lagged_control_20261217`, `$1.1063`):** Frozen deterministic unit review lifted `Draft` from **`25/42` to `36/42`** across an independent serving history (`44/54` vs `42/54` `Draft` on serving-prefix replay, tying older-window history at `44/54` with `+2` wins and `-2` losses).
   - **Retail L3 (`slb_retail_transfer_pilot_20261219`, `$1.4766`):** On `24` fresh return/exchange serving episodes + `21` fresh held-out tests across presented `W2–W4` (`ticks 270, 450, 540`), `Manual Alone` lifted `Draft` from **`8/21` to `13/21`**, and **`Manual + Current Feedback` (`A_strict_current`) reached `15/21`** (`+2` over `Manual Alone`, `+2` over `Manual + Lagged Feedback = 13/21`, `0/13` routine/reopen regressions, and **`15/24` vs `13/24` `Manual` & `12/24` `PrevWin`** on serving replay), tracking a full `W2 open -> W3 re-close -> W4 Visa-only re-open` oscillation (`T18` `Visa` `0 -> 100` while preserving `T17` `Amex` `100`).

## Repository Structure
- [`AGENTS.md`](AGENTS.md) — Mandatory operating rules (`EXPLICIT GO RULE`, 4-Gate cost escalation, secret safety).
- [`AGENT_HANDOVER.md`](AGENT_HANDOVER.md) — Peer-agent onboarding README, holdout reserve boundaries (`47` Banking & `113` Retail `W2–W4` reserve tests), and `$0.00` verification suite.
- [`RESEARCH_STATE.md`](RESEARCH_STATE.md) — Chronological lab notebook and milestone ledger.
- [`setup-debates/`](setup-debates/README.md) — Research design debates, audits, replies, and PDFs.
- [`LITERATURE.md`](LITERATURE.md) — Categorized ~60-paper literature map (through Nov 2026) and novelty boundaries.
- `src/` — Core ledger/LLM client (`src/core/`), environments (`src/envs/`), and evaluation harnesses (`src/harnesses/`).
- `scripts/` — Single-shot prospective runners and `$0.00` offline audit scripts.
- `tests/` — Offline (`$0.00`) unit and protocol-integrity `pytest` suites.
- `results/` — Tracked run summaries (`results/runs/`), raw trajectories (`results/raw/`), append-only cost ledger (`results/ledger/`), and standalone dashboards.
- `competitors/` — Local checkouts of `ServeLearnBench` and `ReScopeBench` (gitignored).
- `archive/` — Superseded pre-November 2026 materials.

## Quickstart (Quadro / CSD3 / Collaborators)
```bash
export PATH="$HOME/.local/bin:$HOME/miniconda3/bin:$PATH"
cp .env.example .env   # Fill GEMINI_API_KEY / DEEPSEEK_API_KEY only if running paid API evals
uv sync
uv run pytest tests/test_retail_transfer_pilot.py tests/test_serving_prefix_and_retail_logs_offline.py -q
```
