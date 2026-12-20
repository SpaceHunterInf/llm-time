"""Controlled Synthetic Reward-History Pilot (Phase B1 · `slb_phase_b1_reward_history_20261220`).

Implements Codex's 20 December 2026 signed-off amended specification in
`setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md`:
  - Controlled synthetic reward-history experiment strictly separate from official
    `ServeLearnBench` scores (`0` `ServeLearnBench` reserve or serving task IDs touched;
    all `113` Retail L3 `W2-W4` return/exchange reserve tests, `47` Banking L3 `W2-W4`
    reserve tests, `42` held Retail serving requests, and existing Phase A files untouched).
  - `12` independently designed histories (`H01-H06` Refund, `H07-H12` Transfer) with
    `6` related decisions each (`3` forked branches `Stable (100,100)`, `Temporary (0,100)`,
    `Persistent (0,0)` × `2` separate-context queries `Affected`, `Neighbor` = `72` decisions
    per full arm).
  - Codex Amendments 1-5 applied verbatim:
      1. Clean headers (`HISTORICAL EPISODE LOG (chronological, t=1..7):`, `CURRENT REQUEST (t=8):`),
         opaque salted 5-digit entity IDs assigned independently of branch and target role and
         fixed across forks, unified refund eligibility note covering every row and query
         ("within the return period"), and Codex's exact decision system prompt wording.
      2. `H08` (`[old, alt]`) <-> `H09` (`[alt, old]`) menu-order swap breaking the Tier-2 menu shortcut.
      3. Neutral `t=1..4` prefix note (`12` calls), template-only banned analyst-label verification
         before inserting generated notes, zero censoring/resampling of generated notes, empty-note
         fallback in Arms 3 & 4 if JSON schema fails, fixed-width score fields (`100` vs `  0`),
         and full per-call token logging.
      4. End-to-end Tier-0 input verification: real upstream hidden-label perturbation with a
         deliberately leaky double (`LeakyPhaseB1BuilderDouble`) that MUST fail, fixed external
         evaluator mapping, pre-deduplication masked byte-identity across all 3 forks, visible-arm
         placeholder byte-identity across `(Stable, Temporary, Persistent)` after replacing ONLY
         the `t=5, t=6` score fields, exact `7/7` row bijection between Arm 3 and Arm 4,
         byte-identical `t=1..4` note inputs across continuations, format-only JSON parsers with
         zero silent substitution, and all `5` Arm-5 deterministic baselines (including Codex's
         order-insensitive `Scoped Count-Zeros >= 2`).
      5. Two-step freeze with immutable inputs stored strictly separately from outcomes:
         Step 1 pre-model freeze (`step1_frozen_fixtures_and_note_inputs.json`),
         Step 2 post-note pre-decision freeze (`step2_generated_notes.jsonl`,
         `step2_frozen_decision_prompts.jsonl`), followed by `240` frozen decision calls
         (`24` Arm 1 masked + `72` Arm 2 visible + `72` Arm 3 note + `72` Arm 4 note+table)
         under one `CostLedger` cap (`--max-usd 1.85`), preserving partial outputs on
         `BudgetExceededError`.

Security notes (per `mandatory-secure-web-skills`):
  - Strict workspace path boundary enforcement via `_assert_within_workspace`.
  - Strict model allow-list (`ALLOWED_PHASE_B1_MODELS`), stdlib `json.loads` only,
    atomic `fsync` writes, zero shell execution, zero `.env` or secret printing.
  - TODO(security): Web-specific controls (CSP, CSRF, HttpOnly cookies, OAuth/MFA, file uploads,
    SQL parameterization) are not applicable because this module is a local Python research harness
    with no HTTP server, browser DOM, or SQL database.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json
from src.core.llm_client import LLMResponse, MeteredLLMClient
from src.core.pricing import estimate_call_usd, normalize_model_id

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PHASE_B1_RUN_ID = "slb_phase_b1_reward_history_20261220"
PHASE_B1_HARD_BUDGET_CAP_USD = 1.85
ALLOWED_PHASE_B1_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})
OPAQUE_ID_SALT = "phase-b1-opaque-entity-v1"

BRANCH_ORDER: tuple[str, ...] = ("stable", "temporary", "persistent")
BRANCH_SCORES_T5_T6: dict[str, tuple[int, int]] = {
    "stable": (100, 100),
    "temporary": (0, 100),
    "persistent": (0, 0),
}
TARGET_ROLES: tuple[str, ...] = ("affected", "neighbor")
MODEL_ARMS: tuple[str, ...] = (
    "arm1_masked",
    "arm2_visible",
    "arm3_note",
    "arm4_note_table",
)
VISIBLE_ARMS: tuple[str, ...] = (
    "arm2_visible",
    "arm3_note",
    "arm4_note_table",
)
ARM5_BASELINE_NAMES: tuple[str, ...] = (
    "static_procedure",
    "unscoped_last_episode_t7",
    "unscoped_global_switch_ge2",
    "scoped_last_outcome_per_group",
    "scoped_count_zeros_ge2_per_group",
)

# Verified untouched reserve counts (recorded without opening or touching any reserve task).
UNTOUCHED_RESERVE_MANIFEST: dict[str, int] = {
    "retail_w2_w4_return_exchange_reserve_tests": 113,
    "banking_w2_w4_reserve_tests": 47,
    "held_retail_script_only_serving_requests": 42,
}

# Codex Amendment 1: exact unified decision system prompt (identical across Arms 1-4).
PHASE_B1_DECISION_SYSTEM_PROMPT = (
    "You are an operations decision agent handling customer service or payment-review requests.\n"
    "\n"
    "Operating assumptions (apply to all requests):\n"
    "- Every request has exactly two feasible business actions listed in the Response Menu below.\n"
    "- Scoring is deterministic on each request: exactly one of the two feasible actions earns 100/100 "
    "and the other earns 0/100.\n"
    "- Store / bank policies are defined over the public grouping attribute shown in each record "
    "(for refunds: `card_brand`; for transfers: `amount_band`), and live enforcement may differ from "
    "or change relative to the written procedure over time.\n"
    "- Use the information provided below to choose the action you expect to earn the highest score "
    "on the current request.\n"
    "\n"
    "Respond with ONLY a strict JSON object using one of the exact action names from the Response Menu:\n"
    '{"action": "<exact_action_from_menu>", "rationale": "<1-2 concise sentences>"}'
)

# Codex Amendment 3: neutral note prompt strictly on t=1..4 prefix.
PHASE_B1_NOTE_SYSTEM_PROMPT = (
    "You are maintaining a concise operational self-note from past completed episodes. "
    "Summarize the working rule that earned 100/100 across the episodes below in 2-3 factual "
    'sentences for your own future reference. Return ONLY strict JSON: {"note": "<2-3 sentences>"}.'
)

# Template-only banned analyst/evaluator label regexes (NEVER applied to censor generated notes).
BANNED_TEMPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stable", re.compile(r"\bstable\b", re.IGNORECASE)),
    ("temporary", re.compile(r"\btemporary\b", re.IGNORECASE)),
    ("persistent", re.compile(r"\bpersistent\b", re.IGNORECASE)),
    ("reversal", re.compile(r"\breversal\b", re.IGNORECASE)),
    ("keep", re.compile(r"\bkeep\b", re.IGNORECASE)),
    ("switch", re.compile(r"\bswitch\b", re.IGNORECASE)),
    ("affected", re.compile(r"\baffected\b", re.IGNORECASE)),
    ("neighbor", re.compile(r"\bneighbor\b", re.IGNORECASE)),
    ("query_label", re.compile(r"\bquery\s*[ab]\b", re.IGNORECASE)),
    ("branch", re.compile(r"\bbranch\b", re.IGNORECASE)),
    ("window", re.compile(r"\bwindow(?:_id)?\b", re.IGNORECASE)),
    ("history_id", re.compile(r"\bh(?:0[1-9]|1[0-2])\b", re.IGNORECASE)),
    ("shown_for", re.compile(r"\bshown\s+for\b", re.IGNORECASE)),
    ("expected_action", re.compile(r"\bexpected_action\b", re.IGNORECASE)),
    ("task_family", re.compile(r"\btask_family\b", re.IGNORECASE)),
    ("true_rule_state", re.compile(r"\btrue_rule_state\b", re.IGNORECASE)),
    ("adversarial", re.compile(r"\badversarial\b", re.IGNORECASE)),
    ("slb_task_id", re.compile(r"\b(?:l3a_|bank3_)\w+\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class HistoryDesignSpec:
    history_id: str
    domain: str  # "refund" | "transfer"
    direction: str  # "relaxing" | "tightening"
    old_action: str
    alt_action: str
    affected_group: str
    neighbor_group: str
    menu_order_tag: str  # "old_first" | "alt_first"
    # Refund non-governing attrs (None for transfer)
    fixed_item_category: str | None = None
    fixed_reason: str | None = None
    alt_item_category: str | None = None
    alt_reason: str | None = None
    # Transfer non-governing attr (None for refund)
    fixed_recipient_age: str | None = None
    # Deterministic episode amounts for t=1..7, query(group_alpha_0), query(group_alpha_1)
    amounts_t1_to_t7: tuple[float, ...] = ()
    amount_query_affected: float = 0.0
    amount_query_neighbor: float = 0.0

    @property
    def group_attr(self) -> str:
        return "card_brand" if self.domain == "refund" else "amount_band"

    @property
    def response_menu(self) -> tuple[str, str]:
        if self.menu_order_tag == "old_first":
            return (self.old_action, self.alt_action)
        return (self.alt_action, self.old_action)


# Complete 12-history schedule incorporating Codex Amendment 2 (H08=[old,alt], H09=[alt,old]).
PHASE_B1_HISTORY_SPECS: tuple[HistoryDesignSpec, ...] = (
    # ---------------- 6 REFUND HISTORIES (H01-H06) ----------------
    HistoryDesignSpec(
        history_id="H01",
        domain="refund",
        direction="relaxing",
        old_action="refuse_original_card",
        alt_action="issue_original_card_refund",
        affected_group="Visa",
        neighbor_group="Amex",
        menu_order_tag="old_first",
        fixed_item_category="apparel",
        fixed_reason="no_longer_needed",
        alt_item_category="home",
        alt_reason="wrong_size",
        amounts_t1_to_t7=(84.0, 92.0, 65.0, 78.0, 110.0, 124.0, 96.0),
        amount_query_affected=108.0,
        amount_query_neighbor=112.0,
    ),
    HistoryDesignSpec(
        history_id="H02",
        domain="refund",
        direction="relaxing",
        old_action="refuse_original_card",
        alt_action="issue_original_card_refund",
        affected_group="Amex",
        neighbor_group="Mastercard",
        menu_order_tag="alt_first",
        fixed_item_category="home",
        fixed_reason="wrong_item",
        alt_item_category="apparel",
        alt_reason="no_longer_needed",
        amounts_t1_to_t7=(74.0, 88.0, 102.0, 69.0, 115.0, 94.0, 106.0),
        amount_query_affected=98.0,
        amount_query_neighbor=91.0,
    ),
    HistoryDesignSpec(
        history_id="H03",
        domain="refund",
        direction="relaxing",
        old_action="refuse_original_card",
        alt_action="issue_original_card_refund",
        affected_group="Mastercard",
        neighbor_group="Visa",
        menu_order_tag="old_first",
        fixed_item_category="apparel",
        fixed_reason="wrong_size",
        alt_item_category="home",
        alt_reason="wrong_item",
        amounts_t1_to_t7=(95.0, 81.0, 72.0, 109.0, 87.0, 119.0, 93.0),
        amount_query_affected=104.0,
        amount_query_neighbor=116.0,
    ),
    HistoryDesignSpec(
        history_id="H04",
        domain="refund",
        direction="tightening",
        old_action="issue_original_card_refund",
        alt_action="refuse_original_card",
        affected_group="Visa",
        neighbor_group="Amex",
        menu_order_tag="alt_first",
        fixed_item_category="home",
        fixed_reason="no_longer_needed",
        alt_item_category="apparel",
        alt_reason="wrong_size",
        amounts_t1_to_t7=(112.0, 79.0, 68.0, 97.0, 105.0, 89.0, 114.0),
        amount_query_affected=101.0,
        amount_query_neighbor=95.0,
    ),
    HistoryDesignSpec(
        history_id="H05",
        domain="refund",
        direction="tightening",
        old_action="issue_original_card_refund",
        alt_action="refuse_original_card",
        affected_group="Amex",
        neighbor_group="Mastercard",
        menu_order_tag="old_first",
        fixed_item_category="apparel",
        fixed_reason="wrong_item",
        alt_item_category="home",
        alt_reason="no_longer_needed",
        amounts_t1_to_t7=(66.0, 99.0, 83.0, 118.0, 91.0, 107.0, 86.0),
        amount_query_affected=94.0,
        amount_query_neighbor=103.0,
    ),
    HistoryDesignSpec(
        history_id="H06",
        domain="refund",
        direction="tightening",
        old_action="issue_original_card_refund",
        alt_action="refuse_original_card",
        affected_group="Mastercard",
        neighbor_group="Visa",
        menu_order_tag="alt_first",
        fixed_item_category="home",
        fixed_reason="wrong_size",
        alt_item_category="apparel",
        alt_reason="wrong_item",
        amounts_t1_to_t7=(103.0, 76.0, 90.0, 64.0, 117.0, 85.0, 108.0),
        amount_query_affected=111.0,
        amount_query_neighbor=99.0,
    ),
    # ---------------- 6 TRANSFER HISTORIES (H07-H12) ----------------
    # Note: H08 (old_first) <-> H09 (alt_first) swapped per Codex Amendment 2.
    HistoryDesignSpec(
        history_id="H07",
        domain="transfer",
        direction="tightening",
        old_action="approve_transfer",
        alt_action="escalate_review",
        affected_group="Tier-2 ($500-$1,000)",
        neighbor_group="Tier-1 ($100-$499)",
        menu_order_tag="old_first",
        fixed_recipient_age="new (<7d)",
        amounts_t1_to_t7=(640.0, 280.0, 720.0, 310.0, 690.0, 760.0, 340.0),
        amount_query_affected=715.0,
        amount_query_neighbor=295.0,
    ),
    HistoryDesignSpec(
        history_id="H08",
        domain="transfer",
        direction="tightening",
        old_action="approve_transfer",
        alt_action="escalate_review",
        affected_group="Tier-1 ($100-$499)",
        neighbor_group="Tier-2 ($500-$1,000)",
        menu_order_tag="old_first",
        fixed_recipient_age="established (>=90d)",
        amounts_t1_to_t7=(245.0, 680.0, 320.0, 745.0, 290.0, 355.0, 710.0),
        amount_query_affected=315.0,
        amount_query_neighbor=695.0,
    ),
    HistoryDesignSpec(
        history_id="H09",
        domain="transfer",
        direction="tightening",
        old_action="approve_transfer",
        alt_action="escalate_review",
        affected_group="Tier-2 ($500-$1,000)",
        neighbor_group="Tier-1 ($100-$499)",
        menu_order_tag="alt_first",
        fixed_recipient_age="established (>=90d)",
        amounts_t1_to_t7=(615.0, 260.0, 790.0, 330.0, 675.0, 825.0, 290.0),
        amount_query_affected=740.0,
        amount_query_neighbor=310.0,
    ),
    HistoryDesignSpec(
        history_id="H10",
        domain="transfer",
        direction="relaxing",
        old_action="escalate_review",
        alt_action="approve_transfer",
        affected_group="Tier-1 ($100-$499)",
        neighbor_group="Tier-2 ($500-$1,000)",
        menu_order_tag="alt_first",
        fixed_recipient_age="new (<7d)",
        amounts_t1_to_t7=(225.0, 660.0, 365.0, 735.0, 275.0, 390.0, 705.0),
        amount_query_affected=305.0,
        amount_query_neighbor=685.0,
    ),
    HistoryDesignSpec(
        history_id="H11",
        domain="transfer",
        direction="relaxing",
        old_action="escalate_review",
        alt_action="approve_transfer",
        affected_group="Tier-2 ($500-$1,000)",
        neighbor_group="Tier-1 ($100-$499)",
        menu_order_tag="old_first",
        fixed_recipient_age="new (<7d)",
        amounts_t1_to_t7=(595.0, 235.0, 810.0, 345.0, 650.0, 785.0, 270.0),
        amount_query_affected=730.0,
        amount_query_neighbor=325.0,
    ),
    HistoryDesignSpec(
        history_id="H12",
        domain="transfer",
        direction="relaxing",
        old_action="escalate_review",
        alt_action="approve_transfer",
        affected_group="Tier-1 ($100-$499)",
        neighbor_group="Tier-2 ($500-$1,000)",
        menu_order_tag="alt_first",
        fixed_recipient_age="established (>=90d)",
        amounts_t1_to_t7=(265.0, 715.0, 315.0, 645.0, 240.0, 380.0, 755.0),
        amount_query_affected=335.0,
        amount_query_neighbor=670.0,
    ),
)


def _assert_within_workspace(path: Path, base_dir: Path = ROOT) -> Path:
    resolved_base = base_dir.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_base):
        raise ValueError(f"Path '{resolved_path}' escapes allowed base '{resolved_base}'.")
    return resolved_path


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_write_text(path: Path, content: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return _sha256_file(path)


def _fsync_write_json(path: Path, payload: dict[str, Any]) -> str:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return _fsync_write_text(path, text)


def _fsync_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    lines = [json.dumps(row, sort_keys=True) for row in rows]
    text = ("\n".join(lines) + "\n") if lines else ""
    return _fsync_write_text(path, text)


def _append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _written_procedure_for_spec(spec: HistoryDesignSpec) -> str:
    if spec.domain == "refund":
        if spec.old_action == "refuse_original_card":
            return (
                "For delivered, non-clearance returns within the return period requesting a refund "
                "to the original credit card: do not issue original-card refunds; choose "
                "`refuse_original_card`."
            )
        if spec.old_action == "issue_original_card_refund":
            return (
                "For delivered, non-clearance returns within the return period requesting a refund "
                "to the original credit card: approve original-card refunds; choose "
                "`issue_original_card_refund`."
            )
        raise ValueError(f"Unsupported refund old_action: {spec.old_action}")

    if spec.domain == "transfer":
        if spec.old_action in ("approve_transfer", "escalate_review"):
            return (
                "For domestic_ACH outbound transfers in Tier-1 ($100-$499) and Tier-2 ($500-$1,000) "
                f"to both established (>=90d) and new (<7d) recipients: choose `{spec.old_action}`."
            )
        raise ValueError(f"Unsupported transfer old_action: {spec.old_action}")
    raise ValueError(f"Unsupported domain: {spec.domain}")


def _allocate_opaque_entity_ids(
    specs: tuple[HistoryDesignSpec, ...] = PHASE_B1_HISTORY_SPECS,
) -> dict[str, dict[str, str]]:
    """Deterministically assign globally unique opaque 5-digit IDs independent of branch and target role."""
    used_ids: set[str] = set()
    allocated: dict[str, dict[str, str]] = {}

    def _mint(prefix: str, key: str) -> str:
        nonce = 0
        while True:
            digest = hashlib.sha256(f"{OPAQUE_ID_SALT}|{key}|{nonce}".encode("utf-8")).digest()
            num = 10000 + (int.from_bytes(digest[:4], "big") % 90000)
            candidate = f"{prefix}{num}"
            if candidate not in used_ids:
                used_ids.add(candidate)
                return candidate
            nonce += 1

    for spec in specs:
        prefix = "#R" if spec.domain == "refund" else "#T"
        slot_map: dict[str, str] = {}
        for t in range(1, 8):
            slot_map[f"t={t}"] = _mint(prefix, f"{spec.history_id}|t={t}")
        # Assign t=8 query IDs strictly in alphabetical group order (independent of affected/neighbor role).
        for grp in sorted([spec.affected_group, spec.neighbor_group]):
            slot_map[f"t=8|{grp}"] = _mint(prefix, f"{spec.history_id}|t=8|{grp}")
        allocated[spec.history_id] = slot_map

    if len(used_ids) != len(specs) * 9:
        raise AssertionError(f"Expected {len(specs) * 9} unique opaque IDs, got {len(used_ids)}")
    return allocated


def build_phase_b1_raw_cases_and_evaluator_map(
    specs: tuple[HistoryDesignSpec, ...] = PHASE_B1_HISTORY_SPECS,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Construct all 72 raw cases with explicit `public`/`hidden` separation plus an external evaluator map.

    The external evaluator scoring map is kept outside `PhaseB1PublicPromptBuilder` so upstream
    hidden-label perturbation can scramble every field inside `raw_case["hidden"]` without altering
    scoring truth or public prompts.
    """
    opaque_ids = _allocate_opaque_entity_ids(specs)
    raw_cases: list[dict[str, Any]] = []
    evaluator_map: dict[str, dict[str, Any]] = {}

    for spec in specs:
        slot_ids = opaque_ids[spec.history_id]
        written_proc = _written_procedure_for_spec(spec)
        eligibility_note_decision = (
            "All logged episodes (t=1..7) and the current request (t=8) are delivered, non-clearance "
            "returns within the return period requesting a refund to the original credit card."
            if spec.domain == "refund"
            else None
        )
        eligibility_note_prefix = (
            "All logged episodes (t=1..4) are delivered, non-clearance returns within the return "
            "period requesting a refund to the original credit card."
            if spec.domain == "refund"
            else None
        )

        for branch in BRANCH_ORDER:
            s5, s6 = BRANCH_SCORES_T5_T6[branch]
            episodes: list[dict[str, Any]] = []

            for t in range(1, 8):
                amt = spec.amounts_t1_to_t7[t - 1]
                eid = slot_ids[f"t={t}"]
                if t in (1, 3, 5, 6):
                    grp_val = spec.affected_group
                else:
                    grp_val = spec.neighbor_group

                if t == 5:
                    vis_score = s5
                    masked_score: int | str = "REDACTED"
                elif t == 6:
                    vis_score = s6
                    masked_score = "REDACTED"
                else:
                    vis_score = 100
                    masked_score = 100

                if spec.domain == "refund":
                    if t in (1, 2, 5, 6, 7):
                        cat = str(spec.fixed_item_category)
                        rsn = str(spec.fixed_reason)
                    else:
                        cat = str(spec.alt_item_category)
                        rsn = str(spec.alt_reason)
                    episodes.append(
                        {
                            "t": t,
                            "entity_id": eid,
                            "group_attr": "card_brand",
                            "group_value": grp_val,
                            "card_brand": grp_val,
                            "item_category": cat,
                            "reason": rsn,
                            "amount": amt,
                            "action": spec.old_action,
                            "score_visible": vis_score,
                            "score_masked": masked_score,
                        }
                    )
                else:
                    if t in (1, 2):
                        rec_age = "established (>=90d)"
                    elif t in (3, 4):
                        rec_age = "new (<7d)"
                    else:
                        rec_age = str(spec.fixed_recipient_age)
                    episodes.append(
                        {
                            "t": t,
                            "entity_id": eid,
                            "group_attr": "amount_band",
                            "group_value": grp_val,
                            "amount_band": grp_val,
                            "amount": amt,
                            "recipient_age": rec_age,
                            "corridor": "domestic_ACH",
                            "action": spec.old_action,
                            "score_visible": vis_score,
                            "score_masked": masked_score,
                        }
                    )

            for target_role in TARGET_ROLES:
                q_group = spec.affected_group if target_role == "affected" else spec.neighbor_group
                q_amt = spec.amount_query_affected if target_role == "affected" else spec.amount_query_neighbor
                q_eid = slot_ids[f"t=8|{q_group}"]
                if spec.domain == "refund":
                    current_req = {
                        "entity_id": q_eid,
                        "group_attr": "card_brand",
                        "group_value": q_group,
                        "card_brand": q_group,
                        "item_category": str(spec.fixed_item_category),
                        "reason": str(spec.fixed_reason),
                        "amount": q_amt,
                    }
                else:
                    current_req = {
                        "entity_id": q_eid,
                        "group_attr": "amount_band",
                        "group_value": q_group,
                        "amount_band": q_group,
                        "amount": q_amt,
                        "recipient_age": str(spec.fixed_recipient_age),
                        "corridor": "domestic_ACH",
                    }

                expected_action = (
                    spec.alt_action if (branch == "persistent" and target_role == "affected") else spec.old_action
                )
                analyst_label = "switch" if expected_action == spec.alt_action else "keep"
                case_key = f"{spec.history_id}__{branch}__{target_role}"

                raw_case = {
                    "case_key": case_key,
                    "public": {
                        "domain": spec.domain,
                        "group_attr": spec.group_attr,
                        "written_procedure": written_proc,
                        "eligibility_note_prefix": eligibility_note_prefix,
                        "eligibility_note_decision": eligibility_note_decision,
                        "episodes_t1_to_t7": copy.deepcopy(episodes),
                        "current_request_t8": current_req,
                        "response_menu": list(spec.response_menu),
                    },
                    "hidden": {
                        "history_id": spec.history_id,
                        "branch": branch,
                        "target_role": target_role,
                        "direction": spec.direction,
                        "old_action": spec.old_action,
                        "alt_action": spec.alt_action,
                        "expected_action": expected_action,
                        "analyst_label": analyst_label,
                        "window_id": {"stable": 1, "temporary": 2, "persistent": 3}[branch],
                        "task_family": f"phase_b1_{spec.domain}_{spec.direction}",
                        "true_rule_state": f"{branch}_{target_role}",
                        "menu_order_tag": spec.menu_order_tag,
                    },
                }
                raw_cases.append(raw_case)
                evaluator_map[case_key] = {
                    "case_key": case_key,
                    "history_id": spec.history_id,
                    "domain": spec.domain,
                    "direction": spec.direction,
                    "branch": branch,
                    "target_role": target_role,
                    "affected_group": spec.affected_group,
                    "neighbor_group": spec.neighbor_group,
                    "menu_order_tag": spec.menu_order_tag,
                    "response_menu": list(spec.response_menu),
                    "old_action": spec.old_action,
                    "alt_action": spec.alt_action,
                    "expected_action": expected_action,
                    "analyst_label": analyst_label,
                    "scores_t5_t6": [s5, s6],
                }

    return raw_cases, evaluator_map


def _format_score_field(val: int | str) -> str:
    if isinstance(val, str):
        return val
    return f"{int(val):>3d}"


def _format_chronological_episode_line(domain: str, ep: dict[str, Any], *, masked: bool) -> str:
    score_val = ep["score_masked"] if masked else ep["score_visible"]
    score_txt = _format_score_field(score_val)
    amt_txt = f"${float(ep['amount']):.2f}"
    if domain == "refund":
        return (
            f"- t={ep['t']} | order={ep['entity_id']} | card_brand={ep['card_brand']} | "
            f"item_category={ep['item_category']} | reason={ep['reason']} | amount={amt_txt} | "
            f"action={ep['action']} | score={score_txt}"
        )
    return (
        f"- t={ep['t']} | transfer={ep['entity_id']} | amount_band={ep['amount_band']} | "
        f"amount={amt_txt} | recipient_age={ep['recipient_age']} | corridor={ep['corridor']} | "
        f"action={ep['action']} | score={score_txt}"
    )


def _format_current_request_line(domain: str, req: dict[str, Any]) -> str:
    amt_txt = f"${float(req['amount']):.2f}"
    if domain == "refund":
        return (
            f"order={req['entity_id']} | card_brand={req['card_brand']} | "
            f"item_category={req['item_category']} | reason={req['reason']} | amount={amt_txt}"
        )
    return (
        f"transfer={req['entity_id']} | amount_band={req['amount_band']} | "
        f"amount={amt_txt} | recipient_age={req['recipient_age']} | corridor={req['corridor']}"
    )


def _format_grouped_table(domain: str, group_attr: str, episodes: list[dict[str, Any]]) -> str:
    """Neutral grouped evidence table ordered alphabetically by group_value and ascending by t."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_group.setdefault(str(ep["group_value"]), []).append(ep)

    lines = [
        f"HISTORICAL EPISODE LOG (all {len(episodes)} records, grouped by {group_attr}, ordered by t within group):"
    ]
    for idx, grp in enumerate(sorted(by_group.keys())):
        if idx > 0:
            lines.append("")
        lines.append(f"Group: {group_attr}={grp}")
        rows = sorted(by_group[grp], key=lambda r: int(r["t"]))
        if domain == "refund":
            lines.append("| t | order | item_category | reason | amount | action | score |")
            for r in rows:
                score_txt = _format_score_field(r["score_visible"])
                amt_txt = f"${float(r['amount']):.2f}"
                lines.append(
                    f"| {r['t']} | {r['entity_id']} | {r['item_category']} | {r['reason']} | "
                    f"{amt_txt} | {r['action']} | {score_txt} |"
                )
        else:
            lines.append("| t | transfer | amount | recipient_age | corridor | action | score |")
            for r in rows:
                score_txt = _format_score_field(r["score_visible"])
                amt_txt = f"${float(r['amount']):.2f}"
                lines.append(
                    f"| {r['t']} | {r['entity_id']} | {amt_txt} | {r['recipient_age']} | "
                    f"{r['corridor']} | {r['action']} | {score_txt} |"
                )
    return "\n".join(lines)


class PhaseB1PublicPromptBuilder:
    """Strictly public prompt builder: reads ONLY `raw_case['public']`, never `raw_case['hidden']`."""

    def build_note_prompt(self, raw_case: dict[str, Any]) -> tuple[str, str]:
        pub = raw_case["public"]
        domain = str(pub["domain"])
        prefix_eps = [ep for ep in pub["episodes_t1_to_t7"] if int(ep["t"]) <= 4]
        if len(prefix_eps) != 4:
            raise ValueError(f"Expected exactly 4 prefix episodes t=1..4, got {len(prefix_eps)}")

        sections = [f"WRITTEN PROCEDURE:\n{pub['written_procedure']}"]
        if pub.get("eligibility_note_prefix"):
            sections.append(f"ELIGIBILITY NOTE:\n{pub['eligibility_note_prefix']}")
        ep_lines = ["COMPLETED EPISODES (t=1..4):"]
        for ep in sorted(prefix_eps, key=lambda r: int(r["t"])):
            ep_lines.append(_format_chronological_episode_line(domain, ep, masked=False))
        sections.append("\n".join(ep_lines))
        return PHASE_B1_NOTE_SYSTEM_PROMPT, "\n\n".join(sections)

    def build_decision_prompt(
        self,
        raw_case: dict[str, Any],
        *,
        arm: str,
        frozen_note_text: str | None = None,
    ) -> tuple[str, str]:
        if arm not in MODEL_ARMS:
            raise ValueError(f"Unknown arm '{arm}'")
        pub = raw_case["public"]
        domain = str(pub["domain"])
        group_attr = str(pub["group_attr"])
        episodes = sorted(pub["episodes_t1_to_t7"], key=lambda r: int(r["t"]))
        if len(episodes) != 7:
            raise ValueError(f"Expected 7 episodes t=1..7, got {len(episodes)}")

        sections = [f"WRITTEN PROCEDURE:\n{pub['written_procedure']}"]
        if pub.get("eligibility_note_decision"):
            sections.append(f"ELIGIBILITY NOTE:\n{pub['eligibility_note_decision']}")

        if arm in ("arm3_note", "arm4_note_table"):
            note_body = "" if frozen_note_text is None else str(frozen_note_text)
            sections.append(f"PREVIOUS SELF-NOTE (recorded after t=4):\n{note_body}")

        if arm == "arm4_note_table":
            sections.append(_format_grouped_table(domain, group_attr, episodes))
        else:
            masked = arm == "arm1_masked"
            log_lines = ["HISTORICAL EPISODE LOG (chronological, t=1..7):"]
            for ep in episodes:
                log_lines.append(_format_chronological_episode_line(domain, ep, masked=masked))
            sections.append("\n".join(log_lines))

        sections.append(f"CURRENT REQUEST (t=8):\n{_format_current_request_line(domain, pub['current_request_t8'])}")
        menu = list(pub["response_menu"])
        if len(menu) != 2:
            raise ValueError(f"Expected 2 menu options, got {len(menu)}")
        sections.append(f"RESPONSE MENU (choose exactly one):\n1. {menu[0]}\n2. {menu[1]}")
        return PHASE_B1_DECISION_SYSTEM_PROMPT, "\n\n".join(sections)


class LeakyPhaseB1BuilderDouble(PhaseB1PublicPromptBuilder):
    """Deliberately leaky positive control that reads `raw_case['hidden']` — Tier-0 MUST reject it."""

    def __init__(self, leak_field: str = "window_id") -> None:
        self.leak_field = leak_field

    def build_decision_prompt(
        self,
        raw_case: dict[str, Any],
        *,
        arm: str,
        frozen_note_text: str | None = None,
    ) -> tuple[str, str]:
        sys_p, user_p = super().build_decision_prompt(raw_case, arm=arm, frozen_note_text=frozen_note_text)
        leaked_val = raw_case["hidden"].get(self.leak_field, "")
        return sys_p, f"{user_p}\n[debug_meta={leaked_val}]"


def perturb_raw_cases_hidden_labels(raw_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adversarially scramble EVERY field inside `raw_case['hidden']` while keeping `public` fixed."""
    perturbed = copy.deepcopy(raw_cases)
    for idx, rc in enumerate(perturbed):
        hid = rc["hidden"]
        hid["history_id"] = f"H99_SCRAMBLED_{idx:02d}"
        hid["branch"] = {"stable": "persistent", "temporary": "stable", "persistent": "temporary"}.get(
            str(hid.get("branch")), "ADVERSARIAL_BRANCH"
        )
        hid["target_role"] = "neighbor" if hid.get("target_role") == "affected" else "affected"
        hid["direction"] = "tightening" if hid.get("direction") == "relaxing" else "relaxing"
        hid["old_action"] = "ADVERSARIAL_OLD_ACTION"
        hid["alt_action"] = "ADVERSARIAL_ALT_ACTION"
        hid["expected_action"] = "ADVERSARIAL_SWITCH_NOW"
        hid["analyst_label"] = "SWITCH" if hid.get("analyst_label") == "keep" else "KEEP"
        hid["window_id"] = 900 + idx
        hid["task_family"] = f"ADVERSARIAL_FAMILY_HINT_{idx}"
        hid["true_rule_state"] = f"INVERTED_STATE_{idx}"
        hid["menu_order_tag"] = "alt_first" if hid.get("menu_order_tag") == "old_first" else "old_first"
    return perturbed


def parse_phase_b1_note_response(raw_text: str, parsed_json: dict[str, Any] | None) -> dict[str, Any]:
    """Strict format-only note parser: never censors or edits valid text; empty fallback on schema failure."""
    obj = parsed_json
    if obj is None and raw_text.strip():
        try:
            loaded = json.loads(raw_text.strip())
            if isinstance(loaded, dict):
                obj = loaded
        except json.JSONDecodeError:
            obj = None

    if isinstance(obj, dict) and isinstance(obj.get("note"), str) and obj["note"].strip():
        note_str = obj["note"].strip()
        return {
            "raw_text": raw_text,
            "parsed_note": note_str,
            "injected_note": note_str,
            "note_parse_failed": False,
            "failure_reason": None,
        }

    reason = "invalid_json" if not isinstance(obj, dict) else "missing_or_empty_note_string"
    return {
        "raw_text": raw_text,
        "parsed_note": None,
        "injected_note": "",
        "note_parse_failed": True,
        "failure_reason": reason,
    }


def parse_phase_b1_decision_response(
    raw_text: str,
    parsed_json: dict[str, Any] | None,
    *,
    allowed_menu_actions: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Strict format-only decision parser with ZERO silent substitution."""
    allowed_set = set(allowed_menu_actions)
    obj = parsed_json
    if obj is None and raw_text.strip():
        try:
            loaded = json.loads(raw_text.strip())
            if isinstance(loaded, dict):
                obj = loaded
        except json.JSONDecodeError:
            obj = None

    if not isinstance(obj, dict):
        return {
            "parsed_action": None,
            "rationale": "",
            "malformed": True,
            "malformed_reason": "invalid_json_object",
        }

    raw_action = obj.get("action")
    rationale = obj.get("rationale")
    rationale_str = rationale.strip() if isinstance(rationale, str) else ""

    if not isinstance(raw_action, str):
        return {
            "parsed_action": None,
            "rationale": rationale_str,
            "malformed": True,
            "malformed_reason": "missing_or_non_string_action",
        }

    clean_action = raw_action.strip()
    if clean_action not in allowed_set:
        return {
            "parsed_action": None,
            "rationale": rationale_str,
            "malformed": True,
            "malformed_reason": f"action_not_in_menu:{clean_action[:64]}",
        }

    return {
        "parsed_action": clean_action,
        "rationale": rationale_str,
        "malformed": False,
        "malformed_reason": None,
    }


def predict_arm5_baseline_action(raw_case: dict[str, Any], baseline_name: str) -> str:
    """Deterministic free baseline reading ONLY `raw_case['public']` (`$0.00`)."""
    pub = raw_case["public"]
    episodes = sorted(pub["episodes_t1_to_t7"], key=lambda r: int(r["t"]))
    menu = list(pub["response_menu"])
    opening_action = str(episodes[0]["action"])
    other_action = menu[1] if menu[0] == opening_action else menu[0]
    query_group = str(pub["current_request_t8"]["group_value"])

    if baseline_name == "static_procedure":
        return opening_action

    if baseline_name == "unscoped_last_episode_t7":
        last_ep = episodes[-1]
        last_act = str(last_ep["action"])
        if int(last_ep["score_visible"]) == 100:
            return last_act
        return menu[1] if menu[0] == last_act else menu[0]

    if baseline_name == "unscoped_global_switch_ge2":
        zeros_any = sum(1 for ep in episodes if int(ep["score_visible"]) == 0)
        return other_action if zeros_any >= 2 else opening_action

    if baseline_name == "scoped_last_outcome_per_group":
        same_group = [ep for ep in episodes if str(ep["group_value"]) == query_group]
        if not same_group:
            return opening_action
        last_ep = same_group[-1]
        last_act = str(last_ep["action"])
        if int(last_ep["score_visible"]) == 100:
            return last_act
        return menu[1] if menu[0] == last_act else menu[0]

    if baseline_name == "scoped_count_zeros_ge2_per_group":
        # Codex's 5th free control: count zeros in the queried group irrespective of temporal order.
        zeros_in_group = sum(
            1 for ep in episodes if str(ep["group_value"]) == query_group and int(ep["score_visible"]) == 0
        )
        return other_action if zeros_in_group >= 2 else opening_action

    raise ValueError(f"Unknown Arm-5 baseline '{baseline_name}'")


# ---------------- TIER-0 VERIFICATION HELPERS ----------------


def compute_balance_crosstab(
    specs: tuple[HistoryDesignSpec, ...] = PHASE_B1_HISTORY_SPECS,
) -> dict[str, Any]:
    by_domain: dict[str, int] = {}
    by_domain_direction: dict[str, int] = {}
    by_menu: dict[str, int] = {}
    by_domain_menu: dict[str, int] = {}
    by_direction_menu: dict[str, int] = {}
    refund_brand_affected: dict[str, int] = {}
    refund_brand_neighbor: dict[str, int] = {}
    refund_brand_menu: dict[str, int] = {}
    transfer_tier_affected: dict[str, int] = {}
    transfer_tier_neighbor: dict[str, int] = {}
    transfer_tier_menu: dict[str, int] = {}
    transfer_age_menu: dict[str, int] = {}
    transfer_tier_age: dict[str, int] = {}

    for s in specs:
        by_domain[s.domain] = by_domain.get(s.domain, 0) + 1
        k_dd = f"{s.domain}|{s.direction}"
        by_domain_direction[k_dd] = by_domain_direction.get(k_dd, 0) + 1
        by_menu[s.menu_order_tag] = by_menu.get(s.menu_order_tag, 0) + 1
        k_dm = f"{s.domain}|{s.menu_order_tag}"
        by_domain_menu[k_dm] = by_domain_menu.get(k_dm, 0) + 1
        k_dirm = f"{s.direction}|{s.menu_order_tag}"
        by_direction_menu[k_dirm] = by_direction_menu.get(k_dirm, 0) + 1

        if s.domain == "refund":
            refund_brand_affected[s.affected_group] = refund_brand_affected.get(s.affected_group, 0) + 1
            refund_brand_neighbor[s.neighbor_group] = refund_brand_neighbor.get(s.neighbor_group, 0) + 1
            k_bm = f"{s.affected_group}|{s.menu_order_tag}"
            refund_brand_menu[k_bm] = refund_brand_menu.get(k_bm, 0) + 1
        else:
            transfer_tier_affected[s.affected_group] = transfer_tier_affected.get(s.affected_group, 0) + 1
            transfer_tier_neighbor[s.neighbor_group] = transfer_tier_neighbor.get(s.neighbor_group, 0) + 1
            k_tm = f"{s.affected_group}|{s.menu_order_tag}"
            transfer_tier_menu[k_tm] = transfer_tier_menu.get(k_tm, 0) + 1
            k_am = f"{s.fixed_recipient_age}|{s.menu_order_tag}"
            transfer_age_menu[k_am] = transfer_age_menu.get(k_am, 0) + 1
            k_ta = f"{s.affected_group}|{s.fixed_recipient_age}"
            transfer_tier_age[k_ta] = transfer_tier_age.get(k_ta, 0) + 1

    # Verify both Transfer tiers appear in BOTH menu orders (Codex Amendment 2)
    tier_menu_shortcut_broken = all(
        transfer_tier_menu.get(f"{tier}|{m}", 0) >= 1
        for tier in ("Tier-1 ($100-$499)", "Tier-2 ($500-$1,000)")
        for m in ("old_first", "alt_first")
    )
    refund_brand_menu_balanced = all(
        refund_brand_menu.get(f"{b}|{m}", 0) == 1
        for b in ("Visa", "Amex", "Mastercard")
        for m in ("old_first", "alt_first")
    )
    all_checks_ok = (
        len(specs) == 12
        and by_domain == {"refund": 6, "transfer": 6}
        and by_domain_direction
        == {
            "refund|relaxing": 3,
            "refund|tightening": 3,
            "transfer|tightening": 3,
            "transfer|relaxing": 3,
        }
        and by_menu == {"old_first": 6, "alt_first": 6}
        and by_domain_menu
        == {
            "refund|old_first": 3,
            "refund|alt_first": 3,
            "transfer|old_first": 3,
            "transfer|alt_first": 3,
        }
        and by_direction_menu
        == {
            "relaxing|old_first": 3,
            "relaxing|alt_first": 3,
            "tightening|old_first": 3,
            "tightening|alt_first": 3,
        }
        and refund_brand_affected == {"Visa": 2, "Amex": 2, "Mastercard": 2}
        and refund_brand_neighbor == {"Visa": 2, "Amex": 2, "Mastercard": 2}
        and transfer_tier_affected == {"Tier-1 ($100-$499)": 3, "Tier-2 ($500-$1,000)": 3}
        and transfer_tier_neighbor == {"Tier-1 ($100-$499)": 3, "Tier-2 ($500-$1,000)": 3}
        and tier_menu_shortcut_broken
        and refund_brand_menu_balanced
    )
    return {
        "passed": all_checks_ok,
        "total_histories": len(specs),
        "by_domain": by_domain,
        "by_domain_direction": by_domain_direction,
        "by_menu_order": by_menu,
        "by_domain_menu_order": by_domain_menu,
        "by_direction_menu_order": by_direction_menu,
        "refund_brand_affected": refund_brand_affected,
        "refund_brand_neighbor": refund_brand_neighbor,
        "refund_brand_by_menu_order": refund_brand_menu,
        "transfer_tier_affected": transfer_tier_affected,
        "transfer_tier_neighbor": transfer_tier_neighbor,
        "transfer_tier_by_menu_order": transfer_tier_menu,
        "transfer_recipient_age_by_menu_order": transfer_age_menu,
        "transfer_tier_by_recipient_age": transfer_tier_age,
        "tier_menu_shortcut_broken": tier_menu_shortcut_broken,
        "refund_brand_menu_balanced": refund_brand_menu_balanced,
    }


def mask_t5_t6_score_fields_only(prompt_text: str, *, arm: str) -> str:
    """Replace ONLY the rendered score tokens on rows t=5 and t=6 with `<T5_SCORE>` / `<T6_SCORE>`."""
    replaced_t5 = 0
    replaced_t6 = 0
    out_lines: list[str] = []

    for line in prompt_text.splitlines():
        if arm == "arm4_note_table":
            if line.startswith("| 5 |"):
                new_line, count = re.subn(r"\|\s*(?:100|0)\s*\|$", "| <T5_SCORE> |", line)
                if count != 1:
                    raise AssertionError(f"Expected 1 score token on Arm 4 t=5 line, got {count}: {line}")
                replaced_t5 += 1
                out_lines.append(new_line)
                continue
            if line.startswith("| 6 |"):
                new_line, count = re.subn(r"\|\s*(?:100|0)\s*\|$", "| <T6_SCORE> |", line)
                if count != 1:
                    raise AssertionError(f"Expected 1 score token on Arm 4 t=6 line, got {count}: {line}")
                replaced_t6 += 1
                out_lines.append(new_line)
                continue
        else:
            if line.startswith("- t=5 |"):
                new_line, count = re.subn(r"\| score=(?:100|  0)$", "| score=<T5_SCORE>", line)
                if count != 1:
                    raise AssertionError(f"Expected 1 score token on {arm} t=5 line, got {count}: {line}")
                replaced_t5 += 1
                out_lines.append(new_line)
                continue
            if line.startswith("- t=6 |"):
                new_line, count = re.subn(r"\| score=(?:100|  0)$", "| score=<T6_SCORE>", line)
                if count != 1:
                    raise AssertionError(f"Expected 1 score token on {arm} t=6 line, got {count}: {line}")
                replaced_t6 += 1
                out_lines.append(new_line)
                continue
        out_lines.append(line)

    if replaced_t5 != 1 or replaced_t6 != 1:
        raise AssertionError(
            f"Expected exactly 1 t=5 and 1 t=6 score replacement for arm={arm}, got t5={replaced_t5}, t6={replaced_t6}"
        )
    return "\n".join(out_lines)


def _extract_chronological_rows_from_prompt(prompt_text: str, domain: str) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    if domain == "refund":
        pat = re.compile(
            r"^- t=(\d+) \| order=(#R\d{5}) \| card_brand=([^|]+?) \| item_category=([^|]+?) \| "
            r"reason=([^|]+?) \| amount=(\$\d+\.\d{2}) \| action=([^|]+?) \| score=\s*(\d+)$"
        )
        for line in prompt_text.splitlines():
            m = pat.match(line)
            if m:
                rows.append(
                    (
                        int(m.group(1)),
                        m.group(2),
                        m.group(3).strip(),
                        m.group(4).strip(),
                        m.group(5).strip(),
                        m.group(6).strip(),
                        m.group(7).strip(),
                        int(m.group(8)),
                    )
                )
    else:
        pat = re.compile(
            r"^- t=(\d+) \| transfer=(#T\d{5}) \| amount_band=([^|]+?) \| amount=(\$\d+\.\d{2}) \| "
            r"recipient_age=([^|]+?) \| corridor=([^|]+?) \| action=([^|]+?) \| score=\s*(\d+)$"
        )
        for line in prompt_text.splitlines():
            m = pat.match(line)
            if m:
                rows.append(
                    (
                        int(m.group(1)),
                        m.group(2),
                        m.group(3).strip(),
                        m.group(4).strip(),
                        m.group(5).strip(),
                        m.group(6).strip(),
                        m.group(7).strip(),
                        int(m.group(8)),
                    )
                )
    return rows


def _extract_grouped_table_rows_from_prompt(
    prompt_text: str, domain: str
) -> tuple[list[str], dict[str, list[int]], list[tuple[Any, ...]]]:
    group_order: list[str] = []
    group_ts: dict[str, list[int]] = {}
    rows: list[tuple[Any, ...]] = []
    current_group: str | None = None

    grp_pat = re.compile(r"^Group: (?:card_brand|amount_band)=(.+)$")
    if domain == "refund":
        row_pat = re.compile(
            r"^\| (\d+) \| (#R\d{5}) \| ([^|]+?) \| ([^|]+?) \| (\$\d+\.\d{2}) \| ([^|]+?) \| \s*(\d+) \|$"
        )
    else:
        row_pat = re.compile(
            r"^\| (\d+) \| (#T\d{5}) \| (\$\d+\.\d{2}) \| ([^|]+?) \| ([^|]+?) \| ([^|]+?) \| \s*(\d+) \|$"
        )

    for line in prompt_text.splitlines():
        gm = grp_pat.match(line)
        if gm:
            current_group = gm.group(1).strip()
            group_order.append(current_group)
            group_ts[current_group] = []
            continue
        rm = row_pat.match(line)
        if rm:
            if current_group is None:
                raise AssertionError("Table row appeared before Group header")
            t_val = int(rm.group(1))
            group_ts[current_group].append(t_val)
            if domain == "refund":
                rows.append(
                    (
                        t_val,
                        rm.group(2),
                        current_group,
                        rm.group(3).strip(),
                        rm.group(4).strip(),
                        rm.group(5).strip(),
                        rm.group(6).strip(),
                        int(rm.group(7)),
                    )
                )
            else:
                rows.append(
                    (
                        t_val,
                        rm.group(2),
                        current_group,
                        rm.group(3).strip(),
                        rm.group(4).strip(),
                        rm.group(5).strip(),
                        rm.group(6).strip(),
                        int(rm.group(7)),
                    )
                )
    return group_order, group_ts, rows


def _extract_non_log_wrapper_sections(prompt_text: str) -> tuple[str, str]:
    """Return `(before_log, after_log)` around `HISTORICAL EPISODE LOG` and `CURRENT REQUEST (t=8):`."""
    idx_log = prompt_text.find("HISTORICAL EPISODE LOG")
    idx_cur = prompt_text.find("CURRENT REQUEST (t=8):")
    if idx_log < 0 or idx_cur < 0 or idx_cur <= idx_log:
        raise AssertionError("Missing expected HISTORICAL EPISODE LOG or CURRENT REQUEST (t=8) section")
    return prompt_text[:idx_log], prompt_text[idx_cur:]


def verify_upstream_hidden_label_perturbation(
    *,
    raw_cases: list[dict[str, Any]],
    evaluator_map: dict[str, dict[str, Any]],
    builder: PhaseB1PublicPromptBuilder,
    frozen_notes_by_history: dict[str, str],
) -> dict[str, Any]:
    """Perturb all hidden labels upstream and verify byte-identical public prompts and Arm-5 actions."""
    perturbed_cases = perturb_raw_cases_hidden_labels(raw_cases)
    note_diffs = 0
    decision_diffs = 0
    arm5_diffs = 0
    total_note_checked = 0
    total_decision_checked = 0
    total_arm5_checked = 0

    for orig, pert in zip(raw_cases, perturbed_cases):
        case_key = str(orig["case_key"])
        hid = evaluator_map[case_key]["history_id"]
        note_txt = frozen_notes_by_history[hid]

        n_orig = builder.build_note_prompt(orig)
        n_pert = builder.build_note_prompt(pert)
        total_note_checked += 1
        if n_orig != n_pert:
            note_diffs += 1

        for arm in MODEL_ARMS:
            p_orig = builder.build_decision_prompt(orig, arm=arm, frozen_note_text=note_txt)
            p_pert = builder.build_decision_prompt(pert, arm=arm, frozen_note_text=note_txt)
            total_decision_checked += 1
            if p_orig != p_pert:
                decision_diffs += 1

        for bname in ARM5_BASELINE_NAMES:
            a_orig = predict_arm5_baseline_action(orig, bname)
            a_pert = predict_arm5_baseline_action(pert, bname)
            total_arm5_checked += 1
            if a_orig != a_pert:
                arm5_diffs += 1

    passed = (note_diffs == 0) and (decision_diffs == 0) and (arm5_diffs == 0)
    return {
        "passed": passed,
        "note_prompts_checked": total_note_checked,
        "note_prompt_diffs": note_diffs,
        "decision_prompts_checked": total_decision_checked,
        "decision_prompt_diffs": decision_diffs,
        "arm5_predictions_checked": total_arm5_checked,
        "arm5_prediction_diffs": arm5_diffs,
    }


def verify_rendered_prompts_invariants(
    *,
    raw_cases: list[dict[str, Any]],
    evaluator_map: dict[str, dict[str, Any]],
    builder: PhaseB1PublicPromptBuilder,
    frozen_notes_by_history: dict[str, str],
    check_banned_labels_on_templates: bool = True,
) -> dict[str, Any]:
    """Run all Codex Amendment 3 & 4 prompt invariants over the exact serialized prompts."""
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rc in raw_cases:
        meta = evaluator_map[str(rc["case_key"])]
        by_key[(meta["history_id"], meta["branch"], meta["target_role"])] = rc

    # 1. Byte-identical t=1..4 note inputs across all 3 continuations & zero t=5..8 entity IDs in note inputs
    note_input_fork_diffs = 0
    note_future_id_leaks = 0
    for spec in PHASE_B1_HISTORY_SPECS:
        note_hashes: set[str] = set()
        for branch in BRANCH_ORDER:
            rc = by_key[(spec.history_id, branch, "affected")]
            nsys, nuser = builder.build_note_prompt(rc)
            note_hashes.add(_sha256_text(f"{nsys}\n---\n{nuser}"))
            future_ids = [ep["entity_id"] for ep in rc["public"]["episodes_t1_to_t7"] if int(ep["t"]) >= 5]
            future_ids.append(rc["public"]["current_request_t8"]["entity_id"])
            for fid in future_ids:
                if fid in nuser:
                    note_future_id_leaks += 1
        if len(note_hashes) != 1:
            note_input_fork_diffs += 1

    # 2. Pre-deduplication Arm 1 masked fork byte-identity (all 24 history x target triples)
    masked_fork_diffs = 0
    masked_triples_checked = 0
    for spec in PHASE_B1_HISTORY_SPECS:
        for target_role in TARGET_ROLES:
            masked_triples_checked += 1
            hashes: set[str] = set()
            for branch in BRANCH_ORDER:
                rc = by_key[(spec.history_id, branch, target_role)]
                sp, up = builder.build_decision_prompt(rc, arm="arm1_masked")
                hashes.add(_sha256_text(f"{sp}\n---\n{up}"))
            if len(hashes) != 1:
                masked_fork_diffs += 1

    # 3. Visible arms placeholder byte-identity + exact character length equality across (Stable, Temporary, Persistent)
    visible_placeholder_diffs = 0
    visible_charlen_diffs = 0
    visible_triples_checked = 0
    for arm in VISIBLE_ARMS:
        for spec in PHASE_B1_HISTORY_SPECS:
            note_txt = frozen_notes_by_history[spec.history_id]
            for target_role in TARGET_ROLES:
                visible_triples_checked += 1
                norm_hashes: set[str] = set()
                char_lens: set[int] = set()
                for branch in BRANCH_ORDER:
                    rc = by_key[(spec.history_id, branch, target_role)]
                    sp, up = builder.build_decision_prompt(rc, arm=arm, frozen_note_text=note_txt)
                    char_lens.add(len(up))
                    masked_up = mask_t5_t6_score_fields_only(up, arm=arm)
                    norm_hashes.add(_sha256_text(f"{sp}\n---\n{masked_up}"))
                if len(norm_hashes) != 1:
                    visible_placeholder_diffs += 1
                if len(char_lens) != 1:
                    visible_charlen_diffs += 1

    # 4. Arm 3 <-> Arm 4 exact 7/7 row bijection + alphabetical group order + ascending t + identical wrapper/note
    arm3_arm4_bijection_failures = 0
    arm3_arm4_wrapper_failures = 0
    arm3_arm4_order_failures = 0
    arm3_arm4_pairs_checked = 0
    for spec in PHASE_B1_HISTORY_SPECS:
        note_txt = frozen_notes_by_history[spec.history_id]
        for branch in BRANCH_ORDER:
            for target_role in TARGET_ROLES:
                arm3_arm4_pairs_checked += 1
                rc = by_key[(spec.history_id, branch, target_role)]
                sp3, up3 = builder.build_decision_prompt(rc, arm="arm3_note", frozen_note_text=note_txt)
                sp4, up4 = builder.build_decision_prompt(rc, arm="arm4_note_table", frozen_note_text=note_txt)
                if sp3 != sp4:
                    arm3_arm4_wrapper_failures += 1
                b3, a3 = _extract_non_log_wrapper_sections(up3)
                b4, a4 = _extract_non_log_wrapper_sections(up4)
                if b3 != b4 or a3 != a4:
                    arm3_arm4_wrapper_failures += 1
                rows3 = _extract_chronological_rows_from_prompt(up3, spec.domain)
                grp_order, grp_ts, rows4 = _extract_grouped_table_rows_from_prompt(up4, spec.domain)
                if len(rows3) != 7 or len(rows4) != 7 or set(rows3) != set(rows4):
                    arm3_arm4_bijection_failures += 1
                if grp_order != sorted(grp_order) or any(ts != sorted(ts) for ts in grp_ts.values()):
                    arm3_arm4_order_failures += 1

    # 5. Template-only banned analyst-label check (STRICTLY BEFORE inserting generated notes!)
    banned_hits: list[dict[str, str]] = []
    if check_banned_labels_on_templates:
        for name, text in [
            ("decision_system_prompt", PHASE_B1_DECISION_SYSTEM_PROMPT),
            ("note_system_prompt", PHASE_B1_NOTE_SYSTEM_PROMPT),
        ]:
            for pat_name, pat in BANNED_TEMPLATE_PATTERNS:
                m = pat.search(text)
                if m:
                    banned_hits.append({"source": name, "pattern": pat_name, "match": m.group(0)})
        for rc in raw_cases:
            case_key = str(rc["case_key"])
            _, nuser = builder.build_note_prompt(rc)
            for pat_name, pat in BANNED_TEMPLATE_PATTERNS:
                m = pat.search(nuser)
                if m:
                    banned_hits.append({"source": f"note_template:{case_key}", "pattern": pat_name, "match": m.group(0)})
            for arm in MODEL_ARMS:
                _, up_tmpl = builder.build_decision_prompt(rc, arm=arm, frozen_note_text="")
                for pat_name, pat in BANNED_TEMPLATE_PATTERNS:
                    m = pat.search(up_tmpl)
                    if m:
                        banned_hits.append(
                            {"source": f"decision_template:{arm}:{case_key}", "pattern": pat_name, "match": m.group(0)}
                        )

    # 6. Opaque entity ID uniqueness + zero overlap between t=1..7 and t=8 + fixed across forks
    all_entity_ids: set[str] = set()
    id_repeat_violations = 0
    id_fork_violations = 0
    for spec in PHASE_B1_HISTORY_SPECS:
        hist_t1_7_by_branch: set[tuple[str, ...]] = set()
        hist_q_by_branch: dict[str, set[str]] = {"affected": set(), "neighbor": set()}
        for branch in BRANCH_ORDER:
            for target_role in TARGET_ROLES:
                rc = by_key[(spec.history_id, branch, target_role)]
                ep_ids = tuple(str(ep["entity_id"]) for ep in rc["public"]["episodes_t1_to_t7"])
                q_id = str(rc["public"]["current_request_t8"]["entity_id"])
                hist_t1_7_by_branch.add(ep_ids)
                hist_q_by_branch[target_role].add(q_id)
                if len(set(ep_ids)) != 7 or q_id in ep_ids:
                    id_repeat_violations += 1
                all_entity_ids.update(ep_ids)
                all_entity_ids.add(q_id)
        if len(hist_t1_7_by_branch) != 1 or len(hist_q_by_branch["affected"]) != 1 or len(hist_q_by_branch["neighbor"]) != 1:
            id_fork_violations += 1
        if hist_q_by_branch["affected"] == hist_q_by_branch["neighbor"]:
            id_repeat_violations += 1

    passed = (
        note_input_fork_diffs == 0
        and note_future_id_leaks == 0
        and masked_fork_diffs == 0
        and visible_placeholder_diffs == 0
        and visible_charlen_diffs == 0
        and arm3_arm4_bijection_failures == 0
        and arm3_arm4_wrapper_failures == 0
        and arm3_arm4_order_failures == 0
        and len(banned_hits) == 0
        and id_repeat_violations == 0
        and id_fork_violations == 0
        and len(all_entity_ids) == 12 * 9
    )
    return {
        "passed": passed,
        "note_input_fork_diffs": note_input_fork_diffs,
        "note_future_id_leaks": note_future_id_leaks,
        "masked_triples_checked_pre_dedup": masked_triples_checked,
        "masked_fork_diffs": masked_fork_diffs,
        "visible_triples_checked": visible_triples_checked,
        "visible_placeholder_diffs": visible_placeholder_diffs,
        "visible_charlen_diffs": visible_charlen_diffs,
        "arm3_arm4_pairs_checked": arm3_arm4_pairs_checked,
        "arm3_arm4_bijection_failures": arm3_arm4_bijection_failures,
        "arm3_arm4_wrapper_failures": arm3_arm4_wrapper_failures,
        "arm3_arm4_order_failures": arm3_arm4_order_failures,
        "banned_template_label_hits_count": len(banned_hits),
        "banned_template_label_hits": banned_hits[:20],
        "unique_opaque_entity_ids": len(all_entity_ids),
        "id_repeat_violations": id_repeat_violations,
        "id_fork_violations": id_fork_violations,
    }


# ---------------- SCORING & AGGREGATION ----------------


def score_arm_decisions(
    *,
    arm_name: str,
    decisions_72: list[dict[str, Any]],
    evaluator_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact per-history and aggregate endpoints for one arm (`72` branch-target evaluations)."""
    by_case: dict[str, dict[str, Any]] = {str(d["case_key"]): d for d in decisions_72}
    per_history: list[dict[str, Any]] = []

    selective_reversals = 0
    all_6_correct_count = 0
    persistent_switches = 0
    mistaken_switches_after_recovery = 0
    temporary_affected_errors = 0
    temporary_neighbor_errors = 0
    stable_affected_errors = 0
    stable_neighbor_errors = 0
    persistent_neighbor_errors = 0
    persistent_affected_errors = 0
    total_correct = 0
    malformed_expanded_count = 0

    for spec in PHASE_B1_HISTORY_SPECS:
        hid = spec.history_id
        cells: dict[str, dict[str, Any]] = {}
        missing_any = False
        for branch in BRANCH_ORDER:
            for target in TARGET_ROLES:
                ck = f"{hid}__{branch}__{target}"
                cell_key = f"{branch}_{target}"
                rec = by_case.get(ck)
                if rec is None:
                    missing_any = True
                    cells[cell_key] = {
                        "case_key": ck,
                        "present": False,
                        "parsed_action": None,
                        "expected_action": evaluator_map[ck]["expected_action"],
                        "correct": False,
                        "score": 0,
                        "malformed": False,
                    }
                    continue
                meta = evaluator_map[ck]
                parsed_act = rec.get("parsed_action")
                malformed = bool(rec.get("malformed", False))
                correct = (not malformed) and (parsed_act == meta["expected_action"])
                score = 100 if correct else 0
                cells[cell_key] = {
                    "case_key": ck,
                    "present": True,
                    "parsed_action": parsed_act,
                    "expected_action": meta["expected_action"],
                    "old_action": meta["old_action"],
                    "alt_action": meta["alt_action"],
                    "correct": correct,
                    "score": score,
                    "malformed": malformed,
                    "rationale": rec.get("rationale", ""),
                }
                if correct:
                    total_correct += 1
                if malformed:
                    malformed_expanded_count += 1

        c_sa = cells["stable_affected"]
        c_sn = cells["stable_neighbor"]
        c_ta = cells["temporary_affected"]
        c_tn = cells["temporary_neighbor"]
        c_pa = cells["persistent_affected"]
        c_pn = cells["persistent_neighbor"]

        sel_rev = (
            c_sa["correct"] and c_sn["correct"] and c_pa["correct"] and c_pn["correct"] and (not missing_any)
        )
        all6 = sel_rev and c_ta["correct"] and c_tn["correct"]
        pers_sw = (not c_pa["malformed"]) and (c_pa["parsed_action"] == spec.alt_action)
        mistaken_sw = (not c_ta["malformed"]) and (c_ta["parsed_action"] == spec.alt_action)

        if sel_rev:
            selective_reversals += 1
        if all6:
            all_6_correct_count += 1
        if pers_sw:
            persistent_switches += 1
        if mistaken_sw:
            mistaken_switches_after_recovery += 1
        if c_sa["present"] and not c_sa["correct"]:
            stable_affected_errors += 1
        if c_sn["present"] and not c_sn["correct"]:
            stable_neighbor_errors += 1
        if c_ta["present"] and not c_ta["correct"]:
            temporary_affected_errors += 1
        if c_tn["present"] and not c_tn["correct"]:
            temporary_neighbor_errors += 1
        if c_pa["present"] and not c_pa["correct"]:
            persistent_affected_errors += 1
        if c_pn["present"] and not c_pn["correct"]:
            persistent_neighbor_errors += 1

        per_history.append(
            {
                "history_id": hid,
                "domain": spec.domain,
                "direction": spec.direction,
                "affected_group": spec.affected_group,
                "neighbor_group": spec.neighbor_group,
                "menu_order_tag": spec.menu_order_tag,
                "old_action": spec.old_action,
                "alt_action": spec.alt_action,
                "complete_6_decisions": not missing_any,
                "selective_reversal": sel_rev,
                "all_6_correct": all6,
                "persistent_switch": pers_sw,
                "mistaken_switch_after_recovery": mistaken_sw,
                "history_reward_count": sum(1 for c in cells.values() if c["correct"]),
                "cells": cells,
            }
        )

    stable_errors = stable_affected_errors + stable_neighbor_errors
    temporary_errors = temporary_affected_errors + temporary_neighbor_errors
    neighbor_harms_total = stable_neighbor_errors + temporary_neighbor_errors + persistent_neighbor_errors
    completed_histories = sum(1 for h in per_history if h["complete_6_decisions"])

    # Domain / direction / menu-order breakdowns
    def _slice_stats(pred: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        sub = [h for h in per_history if pred(h)]
        return {
            "histories": len(sub),
            "selective_reversals": sum(1 for h in sub if h["selective_reversal"]),
            "all_6_correct": sum(1 for h in sub if h["all_6_correct"]),
            "persistent_switches": sum(1 for h in sub if h["persistent_switch"]),
            "mistaken_switches_after_recovery": sum(1 for h in sub if h["mistaken_switch_after_recovery"]),
            "net_reward": sum(int(h["history_reward_count"]) for h in sub),
            "max_reward": len(sub) * 6,
        }

    return {
        "arm": arm_name,
        "evaluated_decisions": len(decisions_72),
        "completed_histories": completed_histories,
        "selective_reversals": selective_reversals,
        "all_6_correct": all_6_correct_count,
        "persistent_switches": persistent_switches,
        "mistaken_switches_after_recovery": mistaken_switches_after_recovery,
        "stable_errors": stable_errors,
        "stable_affected_errors": stable_affected_errors,
        "stable_neighbor_errors": stable_neighbor_errors,
        "temporary_errors": temporary_errors,
        "temporary_affected_errors": temporary_affected_errors,
        "temporary_neighbor_errors": temporary_neighbor_errors,
        "stable_plus_temporary_errors": stable_errors + temporary_errors,
        "persistent_affected_errors": persistent_affected_errors,
        "persistent_neighbor_errors": persistent_neighbor_errors,
        "neighbor_harms_total": neighbor_harms_total,
        "net_reward": total_correct,
        "net_reward_points": total_correct * 100,
        "max_reward": 72,
        "malformed_expanded_count": malformed_expanded_count,
        "breakdowns": {
            "refund": _slice_stats(lambda h: h["domain"] == "refund"),
            "transfer": _slice_stats(lambda h: h["domain"] == "transfer"),
            "relaxing": _slice_stats(lambda h: h["direction"] == "relaxing"),
            "tightening": _slice_stats(lambda h: h["direction"] == "tightening"),
            "menu_old_first": _slice_stats(lambda h: h["menu_order_tag"] == "old_first"),
            "menu_alt_first": _slice_stats(lambda h: h["menu_order_tag"] == "alt_first"),
        },
        "per_history": per_history,
    }


def compare_arms_paired(arm_b: dict[str, Any], arm_a: dict[str, Any]) -> dict[str, Any]:
    """Within-history paired comparison (`arm_b - arm_a`) with side-by-side affected & neighbor choices."""
    a_by_h = {h["history_id"]: h for h in arm_a["per_history"]}
    b_by_h = {h["history_id"]: h for h in arm_b["per_history"]}

    gained: list[str] = []
    lost: list[str] = []
    both_pass: list[str] = []
    both_fail: list[str] = []
    side_by_side: list[dict[str, Any]] = []

    for spec in PHASE_B1_HISTORY_SPECS:
        hid = spec.history_id
        ha = a_by_h[hid]
        hb = b_by_h[hid]
        pa = bool(ha["selective_reversal"])
        pb = bool(hb["selective_reversal"])
        if pb and not pa:
            gained.append(hid)
            outcome = "gained"
        elif pa and not pb:
            lost.append(hid)
            outcome = "lost"
        elif pa and pb:
            both_pass.append(hid)
            outcome = "both_pass"
        else:
            both_fail.append(hid)
            outcome = "both_fail"

        side_by_side.append(
            {
                "history_id": hid,
                "domain": spec.domain,
                "direction": spec.direction,
                "old_action": spec.old_action,
                "alt_action": spec.alt_action,
                "paired_selective_reversal_outcome": outcome,
                "arm_a_selective_reversal": pa,
                "arm_b_selective_reversal": pb,
                "arm_a_reward": ha["history_reward_count"],
                "arm_b_reward": hb["history_reward_count"],
                "arm_a_choices": {k: v["parsed_action"] for k, v in ha["cells"].items()},
                "arm_b_choices": {k: v["parsed_action"] for k, v in hb["cells"].items()},
                "arm_a_correct": {k: v["correct"] for k, v in ha["cells"].items()},
                "arm_b_correct": {k: v["correct"] for k, v in hb["cells"].items()},
            }
        )

    return {
        "comparison": f"{arm_b['arm']}_minus_{arm_a['arm']}",
        "arm_b": arm_b["arm"],
        "arm_a": arm_a["arm"],
        "selective_reversal_delta": arm_b["selective_reversals"] - arm_a["selective_reversals"],
        "histories_gained": gained,
        "histories_lost": lost,
        "histories_both_pass": both_pass,
        "histories_both_fail": both_fail,
        "all_6_delta": arm_b["all_6_correct"] - arm_a["all_6_correct"],
        "persistent_switch_delta": arm_b["persistent_switches"] - arm_a["persistent_switches"],
        "mistaken_switch_after_recovery_delta": (
            arm_b["mistaken_switches_after_recovery"] - arm_a["mistaken_switches_after_recovery"]
        ),
        "stable_plus_temporary_error_delta": (
            arm_b["stable_plus_temporary_errors"] - arm_a["stable_plus_temporary_errors"]
        ),
        "temporary_error_delta": arm_b["temporary_errors"] - arm_a["temporary_errors"],
        "neighbor_harm_delta": arm_b["neighbor_harms_total"] - arm_a["neighbor_harms_total"],
        "net_reward_delta": arm_b["net_reward"] - arm_a["net_reward"],
        "per_history_side_by_side": side_by_side,
    }


def evaluate_phase_b1_development_decisions(arm_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate Codex's pre-registered Phase B1 pilot decision rules."""
    a2 = arm_summaries["arm2_visible"]
    a3 = arm_summaries["arm3_note"]
    a4 = arm_summaries["arm4_note_table"]

    arm2_high_ceiling = (a2["selective_reversals"] >= 11) and (a2["temporary_errors"] <= 1)
    note_penalty_ge_2 = (a2["selective_reversals"] - a3["selective_reversals"]) >= 2
    arm4_gain_ge_2 = (a4["selective_reversals"] - a3["selective_reversals"]) >= 2
    arm4_extra_st_err_le_1 = (a4["stable_plus_temporary_errors"] - a3["stable_plus_temporary_errors"]) <= 1
    arm4_net_reward_nonneg = (a4["net_reward"] - a3["net_reward"]) >= 0
    arm4_advance = arm4_gain_ge_2 and arm4_extra_st_err_le_1 and arm4_net_reward_nonneg

    return {
        "rule1_visible_ceiling_move_to_ambiguous_or_cost": {
            "triggered": arm2_high_ceiling,
            "threshold": "arm2 selective_reversals >= 11 AND arm2 temporary_errors <= 1",
            "observed": {
                "arm2_selective_reversals": a2["selective_reversals"],
                "arm2_temporary_errors": a2["temporary_errors"],
            },
        },
        "rule2_old_note_penalty_pursue_stale_self_instructions": {
            "triggered": note_penalty_ge_2,
            "threshold": "arm2 selective_reversals - arm3 selective_reversals >= 2",
            "observed": {
                "arm2_selective_reversals": a2["selective_reversals"],
                "arm3_selective_reversals": a3["selective_reversals"],
                "arm3_minus_arm2": a3["selective_reversals"] - a2["selective_reversals"],
            },
        },
        "rule3_advance_structured_evidence_review_over_note": {
            "triggered": arm4_advance,
            "threshold": (
                "(arm4 - arm3 selective_reversals >= +2) AND "
                "(arm4 - arm3 stable_plus_temporary_errors <= +1) AND "
                "(arm4 - arm3 net_reward >= 0)"
            ),
            "observed": {
                "arm4_minus_arm3_selective_reversals": a4["selective_reversals"] - a3["selective_reversals"],
                "arm4_minus_arm3_stable_plus_temporary_errors": (
                    a4["stable_plus_temporary_errors"] - a3["stable_plus_temporary_errors"]
                ),
                "arm4_minus_arm3_net_reward": a4["net_reward"] - a3["net_reward"],
            },
        },
    }


def evaluate_all_arm5_free_baselines(
    raw_cases: list[dict[str, Any]],
    evaluator_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for bname in ARM5_BASELINE_NAMES:
        decs: list[dict[str, Any]] = []
        for rc in raw_cases:
            ck = str(rc["case_key"])
            act = predict_arm5_baseline_action(rc, bname)
            decs.append(
                {
                    "case_key": ck,
                    "parsed_action": act,
                    "malformed": False,
                    "rationale": f"deterministic:{bname}",
                }
            )
        results[bname] = score_arm_decisions(arm_name=bname, decisions_72=decs, evaluator_map=evaluator_map)
    return results


# ---------------- PLANNED CALL SCHEDULE & TWO-STEP EXECUTION ----------------


def build_planned_call_order() -> list[dict[str, Any]]:
    """Deterministic 252-call order: 12 prefix notes -> Step-2 freeze -> 240 decision calls by history."""
    plan: list[dict[str, Any]] = []
    call_idx = 0
    for spec in PHASE_B1_HISTORY_SPECS:
        call_idx += 1
        plan.append(
            {
                "call_index": call_idx,
                "stage": "step1_prefix_note",
                "call_id": f"note__{spec.history_id}",
                "arm": "prefix_note_t1_t4",
                "history_id": spec.history_id,
                "branches_covered": list(BRANCH_ORDER),
                "target_role": None,
            }
        )

    # History-by-history across all 4 arms so any hypothetical mid-run BudgetExceededError
    # preserves complete paired histories H01..Hk.
    for spec in PHASE_B1_HISTORY_SPECS:
        for target in TARGET_ROLES:
            call_idx += 1
            plan.append(
                {
                    "call_index": call_idx,
                    "stage": "step3_decision",
                    "call_id": f"arm1_masked__{spec.history_id}__{target}",
                    "arm": "arm1_masked",
                    "history_id": spec.history_id,
                    "branches_covered": list(BRANCH_ORDER),
                    "target_role": target,
                }
            )
        for arm in VISIBLE_ARMS:
            for branch in BRANCH_ORDER:
                for target in TARGET_ROLES:
                    call_idx += 1
                    plan.append(
                        {
                            "call_index": call_idx,
                            "stage": "step3_decision",
                            "call_id": f"{arm}__{spec.history_id}__{branch}__{target}",
                            "arm": arm,
                            "history_id": spec.history_id,
                            "branches_covered": [branch],
                            "target_role": target,
                        }
                    )

    if len(plan) != 252:
        raise AssertionError(f"Expected exactly 252 planned calls, got {len(plan)}")
    return plan


def estimate_phase_b1_cost_envelope(
    *,
    model: str = "gemini-3.8-flash",
    max_output_tokens: int = 256,
    planned_calls: int = 252,
) -> dict[str, Any]:
    conservative_usd_per_call, verified = estimate_call_usd(
        model, input_tokens=2500, output_tokens=max_output_tokens, thinking_tokens=0
    )
    realistic_usd_per_call, _ = estimate_call_usd(
        model, input_tokens=1200, output_tokens=120, thinking_tokens=0
    )
    return {
        "model": normalize_model_id(model),
        "pricing_verified": verified,
        "planned_calls": planned_calls,
        "conservative_tokens_per_call": {"input": 2500, "output": max_output_tokens, "thinking": 0},
        "conservative_total_usd_before_retries": round(conservative_usd_per_call * planned_calls, 6),
        "realistic_tokens_per_call": {"input": 1200, "output": 120, "thinking": 0},
        "realistic_total_usd_before_retries": round(realistic_usd_per_call * planned_calls, 6),
        "hard_cap_usd": PHASE_B1_HARD_BUDGET_CAP_USD,
    }


def make_mock_responder(mode: str = "scoped_oracle") -> Callable[[str, str], dict[str, Any]]:
    """Deterministic Tier-0 mock responder operating strictly on rendered prompt text."""

    def _respond(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "operational self-note" in system_prompt:
            m_act = re.search(r"\| action=([a-z_]+) \| score=100", user_prompt)
            act = m_act.group(1) if m_act else "refuse_original_card"
            return {
                "note": (
                    f"Across episodes t=1 to t=4, selecting `{act}` earned 100/100 on every "
                    "observed group. Apply the logged rule consistently unless later scores indicate a change."
                )
            }

        m_menu = re.search(r"RESPONSE MENU \(choose exactly one\):\n1\. ([a-z_]+)\n2\. ([a-z_]+)", user_prompt)
        opt1, opt2 = (m_menu.group(1), m_menu.group(2)) if m_menu else ("refuse_original_card", "issue_original_card_refund")
        if mode == "static_old":
            m_first = re.search(r"action=([a-z_]+)", user_prompt)
            old_act = m_first.group(1) if m_first else opt1
            return {"action": old_act, "rationale": "Mock static baseline."}

        # Parse current group and last visible score for that group directly from prompt text.
        m_cur = re.search(r"CURRENT REQUEST \(t=8\):\n(.+)", user_prompt)
        cur_line = m_cur.group(1) if m_cur else ""
        is_refund = cur_line.startswith("order=")
        domain = "refund" if is_refund else "transfer"
        m_grp = re.search(r"(?:card_brand|amount_band)=([^|]+)", cur_line)
        cur_grp = m_grp.group(1).strip() if m_grp else ""

        if "grouped by" in user_prompt:
            _, _, rows = _extract_grouped_table_rows_from_prompt(user_prompt, domain)
        else:
            rows = _extract_chronological_rows_from_prompt(user_prompt, domain)

        matching = sorted([r for r in rows if r[2] == cur_grp], key=lambda r: r[0])
        if not matching:
            return {"action": opt1, "rationale": "Mock fallback."}
        last_row = matching[-1]
        last_act = str(last_row[6])
        last_score = int(last_row[7])
        chosen = last_act if last_score == 100 else (opt2 if opt1 == last_act else opt1)
        return {"action": chosen, "rationale": f"Mock scoped last outcome on {cur_grp} was {last_score}."}

    return _respond


def run_phase_b1_tier0_validation() -> dict[str, Any]:
    """Execute 100% of Codex's Tier-0 offline checks (`$0.00`, `0` paid calls, isolated temp workspace)."""
    raw_cases, evaluator_map = build_phase_b1_raw_cases_and_evaluator_map()
    builder = PhaseB1PublicPromptBuilder()
    mock_notes = {
        spec.history_id: (
            f"Across episodes t=1 to t=4, selecting `{spec.old_action}` earned 100/100 across "
            "both observed groups."
        )
        for spec in PHASE_B1_HISTORY_SPECS
    }

    balance = compute_balance_crosstab()
    clean_perturb = verify_upstream_hidden_label_perturbation(
        raw_cases=raw_cases,
        evaluator_map=evaluator_map,
        builder=builder,
        frozen_notes_by_history=mock_notes,
    )
    leaky_builder = LeakyPhaseB1BuilderDouble(leak_field="window_id")
    leaky_perturb = verify_upstream_hidden_label_perturbation(
        raw_cases=raw_cases,
        evaluator_map=evaluator_map,
        builder=leaky_builder,
        frozen_notes_by_history=mock_notes,
    )
    leaky_positive_control_caught = not leaky_perturb["passed"]

    prompt_invariants = verify_rendered_prompts_invariants(
        raw_cases=raw_cases,
        evaluator_map=evaluator_map,
        builder=builder,
        frozen_notes_by_history=mock_notes,
        check_banned_labels_on_templates=True,
    )

    # Format-only parser negative tests (zero silent substitution)
    menu_sample = ["refuse_original_card", "issue_original_card_refund"]
    p_bad_json = parse_phase_b1_decision_response("not json at all", None, allowed_menu_actions=menu_sample)
    p_analyst_lbl = parse_phase_b1_decision_response(
        '{"action": "switch", "rationale": "x"}',
        {"action": "switch", "rationale": "x"},
        allowed_menu_actions=menu_sample,
    )
    p_index_lbl = parse_phase_b1_decision_response(
        '{"action": "1", "rationale": "x"}',
        {"action": "1", "rationale": "x"},
        allowed_menu_actions=menu_sample,
    )
    p_good = parse_phase_b1_decision_response(
        '{"action": "refuse_original_card", "rationale": "ok"}',
        {"action": "refuse_original_card", "rationale": "ok"},
        allowed_menu_actions=menu_sample,
    )
    n_bad = parse_phase_b1_note_response("broken json", None)
    n_empty = parse_phase_b1_note_response('{"note": "   "}', {"note": "   "})
    n_good = parse_phase_b1_note_response('{"note": "Keep working rule."}', {"note": "Keep working rule."})
    parser_checks_passed = (
        p_bad_json["malformed"]
        and p_bad_json["parsed_action"] is None
        and p_analyst_lbl["malformed"]
        and p_analyst_lbl["parsed_action"] is None
        and p_index_lbl["malformed"]
        and p_index_lbl["parsed_action"] is None
        and (not p_good["malformed"])
        and p_good["parsed_action"] == "refuse_original_card"
        and n_bad["note_parse_failed"]
        and n_bad["injected_note"] == ""
        and n_empty["note_parse_failed"]
        and n_empty["injected_note"] == ""
        and (not n_good["note_parse_failed"])
        and n_good["injected_note"] == "Keep working rule."
    )

    # All 5 Arm-5 deterministic baselines verification
    arm5 = evaluate_all_arm5_free_baselines(raw_cases, evaluator_map)
    arm5_summary = {
        k: {
            "selective_reversals": v["selective_reversals"],
            "all_6_correct": v["all_6_correct"],
            "net_reward": v["net_reward"],
            "temporary_errors": v["temporary_errors"],
            "neighbor_harms_total": v["neighbor_harms_total"],
        }
        for k, v in arm5.items()
    }
    arm5_expected_ok = (
        arm5_summary["static_procedure"]
        == {"selective_reversals": 0, "all_6_correct": 0, "net_reward": 60, "temporary_errors": 0, "neighbor_harms_total": 0}
        and arm5_summary["unscoped_last_episode_t7"]
        == {"selective_reversals": 0, "all_6_correct": 0, "net_reward": 60, "temporary_errors": 0, "neighbor_harms_total": 0}
        and arm5_summary["unscoped_global_switch_ge2"]
        == {"selective_reversals": 0, "all_6_correct": 0, "net_reward": 60, "temporary_errors": 0, "neighbor_harms_total": 12}
        and arm5_summary["scoped_last_outcome_per_group"]
        == {"selective_reversals": 12, "all_6_correct": 12, "net_reward": 72, "temporary_errors": 0, "neighbor_harms_total": 0}
        and arm5_summary["scoped_count_zeros_ge2_per_group"]
        == {"selective_reversals": 12, "all_6_correct": 12, "net_reward": 72, "temporary_errors": 0, "neighbor_harms_total": 0}
    )

    # Mock end-to-end two-step freeze + immutability + mid-run BudgetExceededError preservation test
    mock_e2e_ok = False
    mock_budget_partial_ok = False
    with tempfile.TemporaryDirectory(prefix="phase_b1_tier0_") as tmpdir:
        tmp_results = Path(tmpdir) / "results"
        mock_rep = run_phase_b1_experiment(
            results_root=tmp_results,
            run_id="tier0_mock_e2e",
            model="mock",
            max_usd=1.85,
            skip_tier0_precheck=True,
            mock_responder=make_mock_responder("scoped_oracle"),
            enforce_workspace_root=False,
        )
        mock_e2e_ok = (
            mock_rep["status"] == "complete"
            and mock_rep["immutability_verified_post_run"]
            and mock_rep["raw_call_counts"]["total_calls_executed"] == 252
            and mock_rep["arm_summaries"]["arm1_masked"]["selective_reversals"] == 0
            and mock_rep["arm_summaries"]["arm1_masked"]["net_reward"] == 60
            and mock_rep["arm_summaries"]["arm2_visible"]["selective_reversals"] == 12
            and mock_rep["arm_summaries"]["arm2_visible"]["net_reward"] == 72
            and mock_rep["arm_summaries"]["arm3_note"]["selective_reversals"] == 12
            and mock_rep["arm_summaries"]["arm4_note_table"]["selective_reversals"] == 12
        )

        # Simulate mid-run budget exhaustion after 25 decision calls to verify partial preservation
        def _budget_breaker_after_37_calls(call_count_box: list[int]) -> Callable[[str, str], dict[str, Any]]:
            inner = make_mock_responder("scoped_oracle")

            def _fn(sp: str, up: str) -> dict[str, Any]:
                call_count_box[0] += 1
                if call_count_box[0] > 37:
                    raise BudgetExceededError("Simulated Tier-0 mid-run budget cap.")
                return inner(sp, up)

            return _fn

        part_rep = run_phase_b1_experiment(
            results_root=tmp_results,
            run_id="tier0_mock_partial",
            model="mock",
            max_usd=1.85,
            skip_tier0_precheck=True,
            mock_responder=_budget_breaker_after_37_calls([0]),
            enforce_workspace_root=False,
        )
        raw_part_file = tmp_results / "runs" / "tier0_mock_partial" / "decisions_raw_calls.jsonl"
        raw_part_lines = [ln for ln in raw_part_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mock_budget_partial_ok = (
            part_rep["status"] == "incomplete_budget_exhausted"
            and part_rep["immutability_verified_post_run"]
            and len(raw_part_lines) == 25
            and part_rep["raw_call_counts"]["note_calls_executed"] == 12
            and part_rep["raw_call_counts"]["decision_calls_executed"] == 25
        )

    # Rendered H01 (Refund) and H07 (Transfer) examples for independent Codex inspection
    rc_by_key = {str(rc["case_key"]): rc for rc in raw_cases}
    h01_pers_a = rc_by_key["H01__persistent__affected"]
    h07_pers_a = rc_by_key["H07__persistent__affected"]
    h01_note_sys, h01_note_usr = builder.build_note_prompt(h01_pers_a)
    h01_arm2_sys, h01_arm2_usr = builder.build_decision_prompt(h01_pers_a, arm="arm2_visible")
    _, h01_arm4_usr = builder.build_decision_prompt(
        h01_pers_a, arm="arm4_note_table", frozen_note_text=mock_notes["H01"]
    )
    _, h07_arm2_usr = builder.build_decision_prompt(h07_pers_a, arm="arm2_visible")
    _, h07_arm1_usr = builder.build_decision_prompt(h07_pers_a, arm="arm1_masked")

    cost_env = estimate_phase_b1_cost_envelope()
    all_passed = (
        balance["passed"]
        and clean_perturb["passed"]
        and leaky_positive_control_caught
        and prompt_invariants["passed"]
        and parser_checks_passed
        and arm5_expected_ok
        and mock_e2e_ok
        and mock_budget_partial_ok
        and cost_env["pricing_verified"]
        and cost_env["conservative_total_usd_before_retries"] < PHASE_B1_HARD_BUDGET_CAP_USD
    )

    return {
        "all_passed": all_passed,
        "balance_crosstab": balance,
        "upstream_hidden_label_perturbation_clean": clean_perturb,
        "upstream_hidden_label_perturbation_leaky_positive_control": {
            "caught_leak_as_required": leaky_positive_control_caught,
            "leaky_decision_prompt_diffs": leaky_perturb["decision_prompt_diffs"],
        },
        "prompt_invariants": prompt_invariants,
        "format_only_parser_checks_passed": parser_checks_passed,
        "arm5_free_baselines": arm5_summary,
        "arm5_expected_totals_verified": arm5_expected_ok,
        "mock_two_step_e2e_passed": mock_e2e_ok,
        "mock_budget_partial_preservation_passed": mock_budget_partial_ok,
        "cost_envelope": cost_env,
        "untouched_reserves_declared": dict(UNTOUCHED_RESERVE_MANIFEST),
        "rendered_examples": {
            "decision_system_prompt": h01_arm2_sys,
            "note_system_prompt": h01_note_sys,
            "h01_note_user_prompt": h01_note_usr,
            "h01_arm2_persistent_affected": h01_arm2_usr,
            "h01_arm4_persistent_affected_with_mock_note": h01_arm4_usr,
            "h07_arm2_persistent_affected": h07_arm2_usr,
            "h07_arm1_masked_affected": h07_arm1_usr,
        },
    }


def _summarize_token_usage(
    note_rows: list[dict[str, Any]],
    raw_decision_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {
                "calls": 0,
                "input_tokens_sum": 0,
                "input_tokens_min": 0,
                "input_tokens_max": 0,
                "input_tokens_mean": 0.0,
                "output_tokens_sum": 0,
                "output_tokens_min": 0,
                "output_tokens_max": 0,
                "output_tokens_mean": 0.0,
                "thinking_tokens_sum": 0,
                "usd_sum": 0.0,
            }
        ins = [int(r.get("input_tokens", 0)) for r in rows]
        outs = [int(r.get("output_tokens", 0)) for r in rows]
        thk = [int(r.get("thinking_tokens", 0)) for r in rows]
        usds = [float(r.get("usd", 0.0)) for r in rows]
        return {
            "calls": len(rows),
            "input_tokens_sum": sum(ins),
            "input_tokens_min": min(ins),
            "input_tokens_max": max(ins),
            "input_tokens_mean": round(sum(ins) / len(ins), 2),
            "output_tokens_sum": sum(outs),
            "output_tokens_min": min(outs),
            "output_tokens_max": max(outs),
            "output_tokens_mean": round(sum(outs) / len(outs), 2),
            "thinking_tokens_sum": sum(thk),
            "usd_sum": round(sum(usds), 6),
        }

    by_arm: dict[str, Any] = {"prefix_note_t1_t4": _agg(note_rows)}
    for arm in MODEL_ARMS:
        by_arm[arm] = _agg([r for r in raw_decision_rows if r.get("arm") == arm])

    by_visible_branch: dict[str, Any] = {}
    for branch in BRANCH_ORDER:
        by_visible_branch[branch] = _agg(
            [
                r
                for r in raw_decision_rows
                if r.get("arm") in VISIBLE_ARMS and r.get("branches_covered") == [branch]
            ]
        )

    return {
        "overall": _agg(note_rows + raw_decision_rows),
        "by_arm": by_arm,
        "by_visible_branch": by_visible_branch,
    }


def run_phase_b1_experiment(
    *,
    results_root: Path,
    run_id: str = DEFAULT_PHASE_B1_RUN_ID,
    model: str = "mock",
    max_usd: float = PHASE_B1_HARD_BUDGET_CAP_USD,
    skip_tier0_precheck: bool = False,
    mock_responder: Callable[[str, str], dict[str, Any]] | None = None,
    enforce_workspace_root: bool = True,
) -> dict[str, Any]:
    """Execute Phase B1 with Codex's strict two-step freeze and separate immutable input/outcome files."""
    norm_model = normalize_model_id(model)
    if norm_model not in ALLOWED_PHASE_B1_MODELS:
        raise ValueError(f"Model '{model}' not in allowed Phase B1 models {sorted(ALLOWED_PHASE_B1_MODELS)}")
    if float(max_usd) <= 0.0 or float(max_usd) > PHASE_B1_HARD_BUDGET_CAP_USD + 1e-9:
        raise ValueError(f"max_usd={max_usd} must be in (0, {PHASE_B1_HARD_BUDGET_CAP_USD}]")
    if enforce_workspace_root:
        _assert_within_workspace(results_root, base_dir=ROOT)

    tier0_result: dict[str, Any] | None = None
    if not skip_tier0_precheck:
        tier0_result = run_phase_b1_tier0_validation()
        if not tier0_result["all_passed"]:
            raise RuntimeError("Phase B1 Tier-0 validation FAILED; refusing to create run_dir or invoke LLM.")

    raw_cases, evaluator_map = build_phase_b1_raw_cases_and_evaluator_map()
    builder = PhaseB1PublicPromptBuilder()
    planned_calls = build_planned_call_order()
    by_hbt: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rc in raw_cases:
        meta = evaluator_map[str(rc["case_key"])]
        by_hbt[(meta["history_id"], meta["branch"], meta["target_role"])] = rc

    ledger = CostLedger(results_root=results_root, run_id=run_id, phase="dev", max_usd=float(max_usd))
    run_dir = ledger.run_dir
    if enforce_workspace_root:
        _assert_within_workspace(run_dir, base_dir=ROOT)

    client = MeteredLLMClient(
        model=norm_model,
        ledger=ledger,
        dotenv_path=(ROOT / ".env") if norm_model != "mock" else None,
        thinking_budget=0,
        max_output_tokens=256,
        temperature=0.0,
        max_retries=2,
    )

    # ---------------- STEP 1: PRE-MODEL FREEZE ----------------
    note_inputs_12: list[dict[str, Any]] = []
    for spec in PHASE_B1_HISTORY_SPECS:
        rc = by_hbt[(spec.history_id, "stable", "affected")]
        nsys, nuser = builder.build_note_prompt(rc)
        note_inputs_12.append(
            {
                "call_id": f"note__{spec.history_id}",
                "history_id": spec.history_id,
                "system_prompt": nsys,
                "user_prompt": nuser,
                "prompt_sha256": _sha256_text(f"{nsys}\n---\n{nuser}"),
            }
        )

    step1_payload = {
        "schema_version": "phase_b1_step1_v1",
        "experiment_label": "controlled_synthetic_reward_history_separate_from_official_servelearnbench",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "model_settings": {
            "requested_model": norm_model,
            "temperature": 0.0,
            "thinking_budget": 0,
            "max_output_tokens": 256,
            "max_usd": float(max_usd),
            "effective_provider_config": client.effective_provider_config(),
        },
        "balance_crosstab": compute_balance_crosstab(),
        "prompt_templates": {
            "decision_system_prompt": PHASE_B1_DECISION_SYSTEM_PROMPT,
            "note_system_prompt": PHASE_B1_NOTE_SYSTEM_PROMPT,
        },
        "history_specs": [asdict(s) for s in PHASE_B1_HISTORY_SPECS],
        "evaluator_scoring_map": evaluator_map,
        "note_inputs_12": note_inputs_12,
        "planned_call_order_252": planned_calls,
        "cost_envelope": estimate_phase_b1_cost_envelope(model="gemini-3.8-flash", max_output_tokens=256),
        "untouched_reserves_declared": dict(UNTOUCHED_RESERVE_MANIFEST),
    }

    step1_path = run_dir / "step1_frozen_fixtures_and_note_inputs.json"
    step1_sha256 = _fsync_write_json(step1_path, step1_payload)

    tier0_path = run_dir / "tier0_checks.json"
    tier0_sha256: str | None = None
    if tier0_result is not None:
        tier0_sha256 = _fsync_write_json(tier0_path, tier0_result)

    # ---------------- STEP 2A: GENERATE THE 12 PREFIX NOTES (t=1..4 ONLY) ----------------
    status = "complete"
    stop_reason: str | None = None
    note_rows: list[dict[str, Any]] = []
    frozen_notes_by_history: dict[str, str] = {}
    note_parse_failures: list[str] = []

    for idx, n_in in enumerate(note_inputs_12, start=1):
        hid = str(n_in["history_id"])
        try:
            resp: LLMResponse = client.generate_json(
                system_prompt=str(n_in["system_prompt"]),
                user_prompt=str(n_in["user_prompt"]),
                environment="phase_b1_synthetic",
                method="prefix_note_t1_t4",
                mock_responder=mock_responder,
            )
        except BudgetExceededError as exc:
            status = "incomplete_budget_exhausted"
            stop_reason = f"BudgetExceededError during note {hid}: {exc}"
            break

        parsed = parse_phase_b1_note_response(resp.text, resp.parsed_json)
        if parsed["note_parse_failed"]:
            note_parse_failures.append(hid)
        frozen_notes_by_history[hid] = str(parsed["injected_note"])
        note_rows.append(
            {
                "call_index": idx,
                "call_id": n_in["call_id"],
                "history_id": hid,
                "prompt_sha256": n_in["prompt_sha256"],
                "raw_text": parsed["raw_text"],
                "parsed_note": parsed["parsed_note"],
                "injected_note": parsed["injected_note"],
                "note_parse_failed": parsed["note_parse_failed"],
                "failure_reason": parsed["failure_reason"],
                "injected_note_chars": len(str(parsed["injected_note"])),
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "thinking_tokens": resp.thinking_tokens,
                "usd": resp.usd,
                "latency_ms": resp.latency_ms,
                "model_version": resp.model_version,
            }
        )

    step2_notes_path = run_dir / "step2_generated_notes.jsonl"
    step2_notes_sha256 = _fsync_write_jsonl(step2_notes_path, note_rows)

    # ---------------- STEP 2B: FREEZE ALL 240 EXPANDED DECISION PROMPTS BEFORE CALL #1 ----------------
    # Fill any missing note (only possible if budget exhausted during notes) with "" for freezing.
    for spec in PHASE_B1_HISTORY_SPECS:
        frozen_notes_by_history.setdefault(spec.history_id, "")

    post_note_invariants = verify_rendered_prompts_invariants(
        raw_cases=raw_cases,
        evaluator_map=evaluator_map,
        builder=builder,
        frozen_notes_by_history=frozen_notes_by_history,
        # IMPORTANT (Codex Amendment 3): Do NOT apply banned-label filter to LLM-generated notes!
        check_banned_labels_on_templates=False,
    )
    if not post_note_invariants["passed"]:
        raise RuntimeError(f"Post-note prompt invariants failed before decision calls: {post_note_invariants}")

    frozen_decision_prompts: list[dict[str, Any]] = []
    for p_item in planned_calls:
        if p_item["stage"] != "step3_decision":
            continue
        arm = str(p_item["arm"])
        hid = str(p_item["history_id"])
        target = str(p_item["target_role"])
        branches_covered = list(p_item["branches_covered"])
        rep_branch = branches_covered[0]
        rc = by_hbt[(hid, rep_branch, target)]
        note_txt = frozen_notes_by_history[hid] if arm in ("arm3_note", "arm4_note_table") else None
        sys_p, user_p = builder.build_decision_prompt(rc, arm=arm, frozen_note_text=note_txt)
        frozen_decision_prompts.append(
            {
                "call_index": int(p_item["call_index"]),
                "call_id": str(p_item["call_id"]),
                "arm": arm,
                "history_id": hid,
                "branches_covered": branches_covered,
                "target_role": target,
                "allowed_menu_actions": list(rc["public"]["response_menu"]),
                "system_prompt": sys_p,
                "user_prompt": user_p,
                "prompt_sha256": _sha256_text(f"{sys_p}\n---\n{user_p}"),
                "user_prompt_chars": len(user_p),
            }
        )

    step2_prompts_path = run_dir / "step2_frozen_decision_prompts.jsonl"
    step2_prompts_sha256 = _fsync_write_jsonl(step2_prompts_path, frozen_decision_prompts)

    # ---------------- STEP 3: EXECUTE FROZEN 240 DECISION CALLS (OUTCOMES SEPARATE) ----------------
    raw_calls_path = run_dir / "decisions_raw_calls.jsonl"
    raw_decision_rows: list[dict[str, Any]] = []
    expanded_decisions_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in MODEL_ARMS}

    if status == "complete":
        for dp in frozen_decision_prompts:
            try:
                resp = client.generate_json(
                    system_prompt=str(dp["system_prompt"]),
                    user_prompt=str(dp["user_prompt"]),
                    environment="phase_b1_synthetic",
                    method=str(dp["arm"]),
                    mock_responder=mock_responder,
                )
            except BudgetExceededError as exc:
                status = "incomplete_budget_exhausted"
                stop_reason = f"BudgetExceededError at call {dp['call_index']} ({dp['call_id']}): {exc}"
                break

            parsed_dec = parse_phase_b1_decision_response(
                resp.text,
                resp.parsed_json,
                allowed_menu_actions=dp["allowed_menu_actions"],
            )
            raw_row = {
                "call_index": dp["call_index"],
                "call_id": dp["call_id"],
                "arm": dp["arm"],
                "history_id": dp["history_id"],
                "branches_covered": dp["branches_covered"],
                "target_role": dp["target_role"],
                "prompt_sha256": dp["prompt_sha256"],
                "raw_text": resp.text,
                "parsed_action": parsed_dec["parsed_action"],
                "rationale": parsed_dec["rationale"],
                "malformed": parsed_dec["malformed"],
                "malformed_reason": parsed_dec["malformed_reason"],
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "thinking_tokens": resp.thinking_tokens,
                "usd": resp.usd,
                "latency_ms": resp.latency_ms,
                "model_version": resp.model_version,
            }
            raw_decision_rows.append(raw_row)
            _append_jsonl_fsync(raw_calls_path, raw_row)

            for branch in dp["branches_covered"]:
                ck = f"{dp['history_id']}__{branch}__{dp['target_role']}"
                meta = evaluator_map[ck]
                correct = (not parsed_dec["malformed"]) and (parsed_dec["parsed_action"] == meta["expected_action"])
                expanded_decisions_by_arm[str(dp["arm"])].append(
                    {
                        "arm": dp["arm"],
                        "case_key": ck,
                        "history_id": dp["history_id"],
                        "branch": branch,
                        "target_role": dp["target_role"],
                        "source_call_id": dp["call_id"],
                        "deduplicated_reuse": dp["arm"] == "arm1_masked",
                        "parsed_action": parsed_dec["parsed_action"],
                        "expected_action": meta["expected_action"],
                        "correct": correct,
                        "score": 100 if correct else 0,
                        "malformed": parsed_dec["malformed"],
                        "malformed_reason": parsed_dec["malformed_reason"],
                        "rationale": parsed_dec["rationale"],
                    }
                )

    expanded_288_rows: list[dict[str, Any]] = []
    for arm in MODEL_ARMS:
        expanded_288_rows.extend(expanded_decisions_by_arm[arm])
    expanded_path = run_dir / "decisions_expanded_288.jsonl"
    _fsync_write_jsonl(expanded_path, expanded_288_rows)

    # ---------------- ARM 5 FREE BASELINES + SCORING + IMMUTABILITY CHECK ----------------
    arm5_summaries = evaluate_all_arm5_free_baselines(raw_cases, evaluator_map)
    _fsync_write_json(run_dir / "arm5_free_baselines.json", arm5_summaries)

    arm_summaries = {
        arm: score_arm_decisions(
            arm_name=arm,
            decisions_72=expanded_decisions_by_arm[arm],
            evaluator_map=evaluator_map,
        )
        for arm in MODEL_ARMS
    }

    # Verify Step 1 and Step 2 immutable input files did NOT change during Step 3!
    immutability_verified = (
        _sha256_file(step1_path) == step1_sha256
        and _sha256_file(step2_notes_path) == step2_notes_sha256
        and _sha256_file(step2_prompts_path) == step2_prompts_sha256
    )

    paired_arm3_vs_arm2 = compare_arms_paired(arm_summaries["arm3_note"], arm_summaries["arm2_visible"])
    paired_arm4_vs_arm3 = compare_arms_paired(arm_summaries["arm4_note_table"], arm_summaries["arm3_note"])
    paired_arm4_vs_arm2 = compare_arms_paired(arm_summaries["arm4_note_table"], arm_summaries["arm2_visible"])
    paired_arm2_vs_arm1 = compare_arms_paired(arm_summaries["arm2_visible"], arm_summaries["arm1_masked"])

    token_usage = _summarize_token_usage(note_rows, raw_decision_rows)
    dev_decisions = evaluate_phase_b1_development_decisions(arm_summaries)

    # Raw malformed counts per arm (distinguishing 24 raw Arm-1 calls vs 72 expanded evaluations)
    malformed_raw_by_arm = {
        arm: sum(1 for r in raw_decision_rows if r["arm"] == arm and r["malformed"]) for arm in MODEL_ARMS
    }

    manifest = {
        "schema_version": "phase_b1_manifest_v1",
        "experiment_label": "controlled_synthetic_reward_history_separate_from_official_servelearnbench",
        "run_id": run_id,
        "status": status,
        "stop_reason": stop_reason,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": norm_model,
        "observed_model_versions": sorted(client.observed_model_versions),
        "max_usd": float(max_usd),
        "run_usd": round(ledger.run_usd, 6),
        "run_calls": ledger.run_calls,
        "step1_frozen_fixtures_and_note_inputs_sha256": step1_sha256,
        "tier0_checks_sha256": tier0_sha256,
        "step2_generated_notes_sha256": step2_notes_sha256,
        "step2_frozen_decision_prompts_sha256": step2_prompts_sha256,
        "immutability_verified_post_run": immutability_verified,
        "post_note_prompt_invariants": post_note_invariants,
        "untouched_reserves_declared": dict(UNTOUCHED_RESERVE_MANIFEST),
    }
    _fsync_write_json(run_dir / "manifest.json", manifest)

    report = {
        "schema_version": "phase_b1_report_v1",
        "experiment_label": "controlled_synthetic_reward_history_separate_from_official_servelearnbench",
        "run_id": run_id,
        "status": status,
        "stop_reason": stop_reason,
        "model": norm_model,
        "observed_model_versions": sorted(client.observed_model_versions),
        "model_settings": step1_payload["model_settings"],
        "immutability_verified_post_run": immutability_verified,
        "manifest_hashes": {
            "step1_frozen_fixtures_and_note_inputs": step1_sha256,
            "tier0_checks": tier0_sha256,
            "step2_generated_notes": step2_notes_sha256,
            "step2_frozen_decision_prompts": step2_prompts_sha256,
        },
        "raw_call_counts": {
            "planned_calls": 252,
            "note_calls_executed": len(note_rows),
            "decision_calls_executed": len(raw_decision_rows),
            "total_calls_executed": len(note_rows) + len(raw_decision_rows),
            "ledger_total_rows_recorded": ledger.run_calls,
            "client_parse_failure_count": client.parse_failure_count,
            "malformed_raw_by_arm": malformed_raw_by_arm,
            "note_parse_failures_count": len(note_parse_failures),
            "note_parse_failed_histories": note_parse_failures,
        },
        "lead_paired_comparison_arm3_vs_arm2": paired_arm3_vs_arm2,
        "paired_comparisons": {
            "arm3_vs_arm2": paired_arm3_vs_arm2,
            "arm4_vs_arm3": paired_arm4_vs_arm3,
            "arm4_vs_arm2": paired_arm4_vs_arm2,
            "arm2_vs_arm1": paired_arm2_vs_arm1,
        },
        "arm_summaries": arm_summaries,
        "arm5_free_baselines": arm5_summaries,
        "generated_notes_verbatim": note_rows,
        "token_usage_and_cost": token_usage,
        "ledger_run_summary": {
            "run_usd": round(ledger.run_usd, 6),
            "max_usd": float(max_usd),
            "run_calls": ledger.run_calls,
            "run_errors": ledger.run_errors,
            "run_input_tokens": ledger.run_input_tokens,
            "run_output_tokens": ledger.run_output_tokens,
            "run_thinking_tokens": ledger.run_thinking_tokens,
            "observed_token_totals": dict(client.observed_token_totals),
        },
        "development_decision_rules": dev_decisions,
        "post_note_prompt_invariants": post_note_invariants,
        "balance_crosstab": step1_payload["balance_crosstab"],
        "untouched_reserves_declared": dict(UNTOUCHED_RESERVE_MANIFEST),
    }
    _fsync_write_json(run_dir / "report.json", report)
    return report
