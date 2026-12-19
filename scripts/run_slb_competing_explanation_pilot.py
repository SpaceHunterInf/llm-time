#!/usr/bin/env python3
"""Run Gate 0 + <=62-call Flash 3.8 Banking L3 W0-W2 Competing-Explanation Replay Pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.competing_explanation_pilot import (  # noqa: E402
    run_competing_explanation_pilot,
)

DEFAULT_SERVE_JSONL = (
    ROOT / "results/raw/slb_es9_sgeh/slb_banking_l3__sgeh_slb__gemini-3.8-flash_s1__serve.jsonl"
)
ALLOWED_DEV_MODELS = frozenset({"gemini-3.8-flash", "mock"})


def _render_summary_md(run_id: str, model: str, result: dict[str, Any], ledger_usd: float) -> str:
    g0 = result["gate0"]
    if not result.get("tier1_executed"):
        return (
            f"# Gate 0 Replay Verification (`{run_id}`)\n\n"
            f"- **Retained W0–W2 cases:** `{g0['n_retained_cases']}` (unreproducible excluded: `{g0['n_excluded_unreproducible']}`)\n"
            f"- **Pre-decision observation parity:** `{g0['all_obs_replay_exact']}`\n"
            f"- **Recorded draft score recovery:** `{g0['all_scores_recovered']}` "
            f"(`{g0['draft_correct_count']}` correct / `{g0['draft_wrong_count']}` wrong; "
            f"`{g0['draft_wrong_with_visible_prior_failure']}` wrong with visible prior failure)\n"
            f"- **Prompt hygiene verified pairs:** `{g0['prompt_hygiene_verified_pairs']}` (`$0.00` spent)\n"
        )

    s = result["summary"]
    dr = s["draft"]
    or_s = s["ordinary_review"]
    ce_s = s["competing_explanation_review"]
    h2h = s["head_to_head_competing_vs_ordinary"]
    rg = s["replication_gate"]

    lines = [
        f"# Banking L3 W0–W2 Competing-Explanation Replay Pilot (`{run_id}`)",
        "",
        f"- **Timestamp (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Model:** `{model}` (`thinking_budget=1024`, `max_output_tokens=2048`, `temperature=0.0`)",
        f"- **Gate 0 Replay Fidelity:** `{g0['n_retained_cases']}/31` exact score & observation recovery "
        f"(`{g0['n_excluded_unreproducible']}` excluded; `{g0['prompt_hygiene_verified_pairs']}` prompt pairs verified clean)",
        f"- **Total Metered API Calls / Spend:** `{s['totals']['total_llm_calls']}` calls · **`${ledger_usd:.6f}`** (`<= $1.95` cap)",
        f"- **Codex Replication Bar (`>= +3` net over stronger baseline across `>= 2` workflows):** "
        f"**`{'PASS' if rg['passes_codex_replication_bar'] else 'FAIL — STOP LINE'}`** "
        f"(net vs. `{rg['stronger_baseline_name']}`: `{rg['net_gain_over_stronger_baseline']:+d}` cases; "
        f"workflows with gain: `{rg['workflows_with_gain_over_stronger_baseline']}`)",
        "",
        "## 1. Overall Matched-Case Comparison (`N = 31`)",
        "",
        "| Policy | Correct (`/31`) | Mean Score | Net vs. Draft | Rescues (`0→100`) | Regressions (`100→0`) | Switched Draft | Invalid/Error | Calls | Input / Out / Think Tokens | Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Original SGEH Draft** | `{dr['correct_cases']}/31` | `{dr['mean_score_100']:.2f}` | `+0` | `0` | `0` | `0` | `0` | `0` | `0 / 0 / 0` | `$0.000000` |",
        f"| **Ordinary Review** | `{or_s['correct_cases']}/31` | `{or_s['mean_score_100']:.2f}` | `{or_s['net_delta_cases_vs_draft']:+d}` | `{or_s['rescued_0_to_100_count']}` (`{or_s['rescued_episodes']}`) | `{or_s['regressed_100_to_0_count']}` (`{or_s['regressed_episodes']}`) | `{or_s['switched_from_draft_count']}` | `{or_s['invalid_or_error_decision_count']}` | `{or_s['calls']}` | `{or_s['input_tokens']} / {or_s['output_tokens']} / {or_s['thinking_tokens']}` | `${or_s['usd']:.6f}` |",
        f"| **Competing-Explanation Review** | `{ce_s['correct_cases']}/31` | `{ce_s['mean_score_100']:.2f}` | `{ce_s['net_delta_cases_vs_draft']:+d}` | `{ce_s['rescued_0_to_100_count']}` (`{ce_s['rescued_episodes']}`) | `{ce_s['regressed_100_to_0_count']}` (`{ce_s['regressed_episodes']}`) | `{ce_s['switched_from_draft_count']}` | `{ce_s['invalid_or_error_decision_count']}` | `{ce_s['calls']}` | `{ce_s['input_tokens']} / {ce_s['output_tokens']} / {ce_s['thinking_tokens']}` | `${ce_s['usd']:.6f}` |",
        "",
        f"*Head-to-head (`Competing-Explanation` vs. `Ordinary Review`):* Competing wins on `{h2h['competing_wins_episodes']}`, "
        f"Ordinary wins on `{h2h['ordinary_wins_episodes']}`, ties on `{h2h['ties_count']}/31` (`net = {h2h['net_case_diff']:+d}` cases).",
        "",
        "## 2. Breakdown by Public Workflow (`infer_public_slb_scope`)",
        "",
        "| Public Workflow | Cases | Draft Correct | Ordinary Correct (Resc / Regr) | Competing Correct (Resc / Regr) | Competing − Stronger Baseline |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for wf, st in s["by_public_workflow"].items():
        lines.append(
            f"| `{wf}` | `{st['n_cases']}` | `{st['draft_correct']}` | "
            f"`{st['ordinary_correct']}` (`{st['ordinary_rescues']}` / `{st['ordinary_regressions']}`) | "
            f"`{st['competing_correct']}` (`{st['competing_rescues']}` / `{st['competing_regressions']}`) | "
            f"`{st['competing_minus_stronger_baseline']:+d}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Breakdown by Public Request Form (`kind` / `legs` / `lines`)",
            "",
            "| Request Form | Cases | Draft Correct | Ordinary Correct | Competing Correct | Competing − Stronger Baseline |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rf, st in s["by_request_form"].items():
        lines.append(
            f"| `{rf}` | `{st['n_cases']}` | `{st['draft_correct']}` | "
            f"`{st['ordinary_correct']}` | `{st['competing_correct']}` | `{st['competing_minus_stronger_baseline']:+d}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-Episode Decisions Where Either Review Changed the Draft or Score",
            "",
            "| Ep | Workflow | Vis `<Ep` | Prior `F/S` | Draft (`Score`) | Ordinary Review (`Score`) | Competing-Explanation Review (`Score`) |",
            "| ---: | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for row in result["cases"]:
        if not (row["ordinary_review"]["changed_from_draft"] or row["competing_explanation_review"]["changed_from_draft"]):
            continue
        d = row["draft"]
        o = row["ordinary_review"]
        c = row["competing_explanation_review"]
        lines.append(
            f"| `{row['serving_episode']}` | `{row['public_workflow']}` | `<{row['batch_visible_before_episode']}` | "
            f"`{row['prior_visible_failures_in_workflow']}F/{row['prior_visible_successes_in_workflow']}S` | "
            f"`{d['tool']}({json.dumps(d['args'], sort_keys=True)})` (`{d['public_score']:.0f}`) | "
            f"`{o['tool']}({json.dumps(o['args'], sort_keys=True)})` (`{o['public_score']:.0f}`) | "
            f"`{c['tool']}({json.dumps(c['args'], sort_keys=True)})` (`{c['public_score']:.0f}`) |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default="slb_banking_l3_competing_explanation_w012_flash38",
        help="Run directory name under results/runs/.",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.8-flash",
        help="Allowed Tier-1 model (`gemini-3.8-flash` or `mock`).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=1.95,
        help="Hard USD budget cap (<= 1.95 for Tier 1).",
    )
    parser.add_argument(
        "--serve-jsonl",
        type=Path,
        default=DEFAULT_SERVE_JSONL,
        help="Path to frozen SGEH serving JSONL inside workspace.",
    )
    parser.add_argument(
        "--gate0-only",
        action="store_true",
        help="Run Gate 0 offline replay and hygiene checks only ($0.00, 0 API calls).",
    )
    args = parser.parse_args()

    if args.model not in ALLOWED_DEV_MODELS:
        raise ValueError(f"Tier-1 guardrail: model '{args.model}' not in {sorted(ALLOWED_DEV_MODELS)}")
    if args.max_usd <= 0.0 or args.max_usd > 1.95:
        raise ValueError(f"Tier-1 guardrail: --max-usd must be in (0, 1.95], got {args.max_usd}")

    serve_path = args.serve_jsonl.resolve()
    if not serve_path.is_relative_to(ROOT):
        raise ValueError(f"--serve-jsonl must reside inside workspace ROOT: {serve_path}")

    if args.gate0_only:
        res = run_competing_explanation_pilot(
            serve_jsonl_path=serve_path,
            client=None,
            gate0_only=True,
        )
        print(json.dumps(res["gate0"], indent=2, sort_keys=True))
        return 0

    results_root = (ROOT / "results").resolve()
    ledger = CostLedger(
        results_root=results_root,
        run_id=args.run_id,
        phase="dev",
        max_usd=args.max_usd,
    )
    # TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes pilot runners.
    client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=1024,
        max_output_tokens=2048,
        temperature=0.0,
    )

    result = run_competing_explanation_pilot(
        serve_jsonl_path=serve_path,
        client=client,
        gate0_only=False,
    )

    run_dir = ledger.run_dir.resolve()
    if not run_dir.is_relative_to(results_root):
        raise RuntimeError(f"Resolved run_dir escaped results_root: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    cases_path = run_dir / "cases.jsonl"
    with open(cases_path, "w", encoding="utf-8") as fh:
        for row in result["cases"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    report_payload = {
        "run_id": ledger.run_id,
        "model": args.model,
        "observed_model_versions": sorted(client.observed_model_versions),
        "parse_failure_count": client.parse_failure_count,
        "max_usd_cap": args.max_usd,
        "ledger_run_usd": round(ledger.run_usd, 6),
        "gate0": result["gate0"],
        "summary": result["summary"],
    }
    atomic_write_json(run_dir / "report.json", report_payload)

    summary_md = _render_summary_md(ledger.run_id, args.model, result, ledger.run_usd)
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
