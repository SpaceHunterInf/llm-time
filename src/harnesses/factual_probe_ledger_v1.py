"""Pure Chronological Public-Measurement Ledger (`factual_ledger`) for `AlphaDesk-Bench`.

Implements the unbundled memory arm from the 5 December 2026 design review
(`setup-debates/2026-12-05-epistemic-voi-harness-review.md`):
  - Uses the EXACT SAME system prompt and post-probe system prompt as `raw`
    (`zero` prompt-instruction differences, `zero` z-scores, `zero` thresholds,
    `zero` transitory/structural labels, `zero` implied-yield subtractions, and
    `zero` probe or allocation advice).
  - Appends ONLY the chronological list of exact public measurements already
    observed by the agent during completed steps `1 .. t-1` of the current case
    (specifically preserving the numerical `paid_probe_observation` payload that
    `_live_decision_history` omits on subsequent steps).
"""

from __future__ import annotations

import json
from typing import Any


class FactualProbeLedgerState:
    """Chronological within-case log of exact public observations (`0` derived rules or advice)."""

    def __init__(self) -> None:
        self.completed_steps: list[dict[str, Any]] = []

    def snapshot_payload(self) -> dict[str, Any]:
        return {"completed_case_steps": list(self.completed_steps)}

    def record_completed_step(
        self,
        *,
        step_num: int,
        brief: dict[str, Any],
        pre_probe_forecast: dict[str, Any],
        probe_observation: dict[str, Any] | None,
        submitted_weights: dict[str, float],
        realized_step_outcome: dict[str, Any],
    ) -> None:
        self.completed_steps.append(
            {
                "decision_step": int(step_num),
                "vol_index": brief.get("vol_index"),
                "cross_sectional_dispersion": brief.get("cross_sectional_dispersion"),
                "pre_probe_forecast": dict(pre_probe_forecast),
                "paid_probe_observation": dict(probe_observation) if isinstance(probe_observation, dict) else None,
                "submitted_weights": {k: round(float(v), 4) for k, v in submitted_weights.items() if float(v) > 0.0},
                "realized_step_outcome": dict(realized_step_outcome),
            }
        )


def append_factual_ledger_to_user_prompt(base_user_prompt: str, ledger_payload: dict[str, Any]) -> str:
    """Append chronological public measurements to `user_prompt` without altering `system_prompt`."""
    return (
        f"{base_user_prompt}\n\n"
        "CHRONOLOGICAL_CASE_MEASUREMENT_LEDGER (exact public measurements from completed steps in this case):\n"
        f"{json.dumps(ledger_payload)}"
    )
