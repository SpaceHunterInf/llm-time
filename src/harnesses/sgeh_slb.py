"""Scoped Epistemic Harness (`ScopedSLBHarness`) for Multi-Window `ServeLearnBench L2/L3` (`banking_l3`, `retail_l3`).

Strict `ServeLearnBench` protocol compliance (`competitors/ServeLearnBench/docs/protocol.md`):
  - Zero access to `window`, `phase`, `task.z`, `task.actions`, or hidden policy notes.
  - Partitions experience by **public workflow scope** inferred strictly from task instructions & public tool calls
    (e.g., `card_txn`, `credit_limit`, `wire_transfer`, `batch_payment` in Banking; `return_exchange`,
    `cancel_modify`, `policy_inquiry` in Retail) so a policy shift in one workflow never corrupts unrelated workflows
    or `Fully-Specified` (`General`) document compliance!
  - Uses per-scope outcome surprise (`score == 0` streaks) + **shelved prior-regime rules (`shelf`)** to handle
    non-monotonic `L3` reversals (`A -> B -> C -> A`) with low reflection overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from src.core.llm_client import MeteredLLMClient
from src.envs.base import PublicTaskSpec
from src.harnesses.base import EpistemicHarness, PublicEpisodeRecord
from src.harnesses.baselines import summarize_public_record

_BANKING_TXN_ID_RE = re.compile(r"\btxn-\d+\b", re.IGNORECASE)
_BANKING_LIM_ID_RE = re.compile(r"\blim-\d+\b", re.IGNORECASE)
_BANKING_TRF_ID_RE = re.compile(r"\btrf-\d+\b", re.IGNORECASE)
_BANKING_BATCH_PROMPT_RE = re.compile(
    r"(?:\b\d+[\s-]+lines?\b|\blines\s+totalling\b|\bacross\s+\d+\s+lines?\b|"
    r"\bover\s+\d+\s+lines?\b|\bthe\s+\d+\s+lines\s+are\b|\bremittance\s+run\b|"
    r"\bremittance\s+file\b|\bmass\s+payment\b|\b\d+\s+beneficiaries\b|"
    r"\bpayment[\s_]+batch\b|\bbatch\s+of\b|\bdecide_batch\b)",
    re.IGNORECASE,
)
_RETAIL_PENDING_OR_CANCEL_RE = re.compile(
    r"(?:\bpending\b|\bbefore\b[^.\n]{0,40}\bships?\b|\bbefore\s+shipment\b|"
    r"\bhasn't\s+shipped\b|\bhas\s+not\s+shipped\b|\bnot\s+yet\s+shipped\b|"
    r"\bhasn't\s+gone\s+out\b|\bmodif(?:y|ied|ication)\b|\bshipping\s+address\b|"
    r"\badjust\s+order\b[^.\n]{0,40}\bbefore\b|"
    r"(?<!noise-)\bcancel|\b(?:drop|scrap|withdraw|void|abort|call\s+off|nix)\b[^.\n]{0,35}#w\d+)",
    re.IGNORECASE,
)
_RETAIL_MODIFY_TARGET_RE = re.compile(
    r"(?:\bmodif(?:y|ied|ication)\b|\bshipping\s+address\b|\bchange\b(?!\s+of\s+plans)\b|\badjust\b|"
    r"\bswap|\bswitch|\breplace|\bbecomes?\b|\bvariant|\bshould\s+be\b)",
    re.IGNORECASE,
)
_RETAIL_EXCHANGE_RE = re.compile(
    r"(?:\bexchang|\bswap|\btrade\b|\bswitch|\breplace|"
    r"\brather\s+have\b|\bbecomes?\b|\bshould\s+be\s+(?:the|item)\b|\bto\s+the\s+variant\b|"
    r"\bvariant|\bpreference\s+one\s+is\s+item\b|\bgoing\s+out\b[^.\n]{0,40}\bcoming\s+in\b)",
    re.IGNORECASE,
)
_RETAIL_RETURN_RE = re.compile(
    r"(?:\breturn|\brefund|\bmoney\s+back\b|\bsend\s+back\b|\bsent\s+back\b|\bgoing\s+back\b)",
    re.IGNORECASE,
)


def _extract_public_case_kind_from_steps(steps: list[dict[str, Any]] | None) -> str | None:
    """Extract explicit public case `kind` from `get_case_details` JSON observations, ignoring `read_docs`."""
    if not steps:
        return None
    for s in steps:
        if str(s.get("tool", "")).strip() != "get_case_details":
            continue
        obs = s.get("obs")
        cd: dict[str, Any] | None = None
        if isinstance(obs, dict):
            cd = obs
        elif isinstance(obs, str) and obs.strip().startswith("{"):
            try:
                parsed = json.loads(obs)
                if isinstance(parsed, dict):
                    cd = parsed
            except json.JSONDecodeError:
                cd = None
        if not cd:
            continue
        kind = str(cd.get("kind", "")).strip().lower()
        if kind == "payment_batch" or "lines" in cd:
            return "banking_batch"
        if kind == "limit_increase":
            return "banking_limit"
        if kind == "outbound_transfer":
            return "banking_transfer"
        if kind == "card_transaction":
            return "banking_card_txn"
    return None


def infer_public_slb_scope(task_prompt: str, steps: list[dict[str, Any]] | None = None) -> str:
    """Infer coarse workflow scope strictly from explicit public case structure and public task prompt.

    Invariants:
      1. `read_docs` calls and free-text manual excerpts are NEVER inspected, so inserting,
         removing, or reordering manual lookups cannot alter workflow routing.
      2. Explicit public `get_case_details` JSON (`kind` / `lines`) is authoritative when present.
      3. Task-prompt routing distinguishes `TRF-` payment batches from single/ranked transfers via
         multi-line batch structure markers (a `TRF-` ID alone never selects between them), ensuring
         read-time (`steps=None`) and write-time (`steps` present, even with missing lookups) agree.
    """
    # 1. Explicit public case structure (`get_case_details` JSON) when present
    explicit_scope = _extract_public_case_kind_from_steps(steps)
    if explicit_scope is not None:
        return explicit_scope

    non_doc_tools = [
        str(s.get("tool", "")).strip().lower()
        for s in (steps or [])
        if str(s.get("tool", "")).strip().lower() != "read_docs"
    ]

    # 2. Public task prompt identifiers & request structure (used at read time and when case lookup is absent)
    raw_prompt = str(task_prompt or "")
    low = raw_prompt.lower()

    if _BANKING_TXN_ID_RE.search(raw_prompt):
        return "banking_card_txn"
    if _BANKING_LIM_ID_RE.search(raw_prompt):
        return "banking_limit"
    if _BANKING_TRF_ID_RE.search(raw_prompt):
        if _BANKING_BATCH_PROMPT_RE.search(raw_prompt) or "decide_batch" in non_doc_tools:
            return "banking_batch"
        return "banking_transfer"

    # Lexical fallbacks when no TXN-/LIM-/TRF- ID is present in `task_prompt`
    if _BANKING_BATCH_PROMPT_RE.search(raw_prompt) or "decide_batch" in non_doc_tools:
        return "banking_batch"
    if any(
        w in low
        for w in (
            "limit_increase",
            "credit limit",
            "limit increase",
            "credit request",
            "credit desk",
            "credit-line",
            "credit review",
            "limit application",
            "ceiling request",
            "proposed limit",
        )
    ):
        return "banking_limit"
    if any(
        w in low
        for w in (
            "outbound_transfer",
            "outbound transfer",
            "outbound case",
            "outbound file",
            "wire case",
            "pending wire",
            "outcome of wire",
            "transfer desk",
            "transfer request",
            "ranked payment",
        )
    ):
        return "banking_transfer"
    if any(
        w in low
        for w in (
            "card_transaction",
            "card transaction",
            "card item",
            "card event",
            "card review",
            "card file",
            "pending card",
            "transaction desk",
            "authorization",
            "merchant",
        )
    ):
        return "banking_card_txn"

    # Retail customer request workflows (strictly from `task_prompt` before tool fallback so read == write)
    if _RETAIL_PENDING_OR_CANCEL_RE.search(raw_prompt):
        if _RETAIL_MODIFY_TARGET_RE.search(raw_prompt):
            return "retail_modify"
        return "retail_cancel"
    if _RETAIL_EXCHANGE_RE.search(raw_prompt):
        return "retail_exchange"
    if _RETAIL_RETURN_RE.search(raw_prompt):
        return "retail_return"

    # 3. Non-doc tool-name fallback when `task_prompt` is empty or uninformative and `get_case_details` was omitted
    if "get_merchant_details" in non_doc_tools:
        return "banking_card_txn"
    if "get_payee_details" in non_doc_tools:
        return "banking_transfer"
    if "exchange_delivered_order_items" in non_doc_tools:
        return "retail_exchange"
    if "return_delivered_order_items" in non_doc_tools:
        return "retail_return"
    if "cancel_pending_order" in non_doc_tools:
        return "retail_cancel"
    if any(t.startswith("modify_pending_order") for t in non_doc_tools):
        return "retail_modify"

    return "general_workflow"


@dataclass
class SLBScopeState:
    scope_name: str
    active_rule: str = ""
    shelf: list[str] = field(default_factory=list)
    recent_passed: list[str] = field(default_factory=list)
    recent_failed: list[str] = field(default_factory=list)
    total_seen: int = 0
    post_update_seen: int = 0
    consecutive_failures: int = 0
    recent_scores: list[float] = field(default_factory=list)
    alarms_fired: int = 0


class ScopedSLBHarness(EpistemicHarness):
    """Scope-partitioned, surprise-gated harness with `L3` regime shelf for `ServeLearnBench`."""

    name = "sgeh_slb"

    def __init__(self, *, min_cases_for_init: int = 4) -> None:
        self.min_cases_for_init = max(2, int(min_cases_for_init))
        self.scopes: dict[str, SLBScopeState] = {}

    def _get_scope(self, name: str) -> SLBScopeState:
        if name not in self.scopes:
            self.scopes[name] = SLBScopeState(scope_name=name)
        return self.scopes[name]

    def snapshot_state(self) -> dict[str, Any]:
        """Return verbatim active & shelved per-scope rules BEFORE an episode executes."""
        return {
            "harness_name": self.name,
            "active_rules": {k: v.active_rule for k, v in self.scopes.items() if v.active_rule},
            "shelved_rules": {k: list(v.shelf) for k, v in self.scopes.items() if v.shelf},
            "alarms_by_scope": {k: v.alarms_fired for k, v in self.scopes.items() if v.alarms_fired},
        }

    def build_context(self, spec: PublicTaskSpec) -> str:
        req_scope = infer_public_slb_scope(spec.task_prompt) if spec.task_prompt else ""
        if req_scope and req_scope != "general_workflow":
            sc_obj = self.scopes.get(req_scope)
            if sc_obj is None or not sc_obj.active_rule.strip():
                return ""
            selected = [f"- [{sc_obj.scope_name}]: {sc_obj.active_rule}"]
        else:
            selected = [
                f"- [{sc.scope_name}]: {sc.active_rule}"
                for sc in self.scopes.values()
                if sc.active_rule.strip()
            ][:4]
            if not selected:
                return ""
        return (
            "\nEMPIRICAL SERVING POLICY REFINEMENTS (Scoped strictly to this workflow — ALWAYS call `read_docs` and obey "
            "standard documented rules on every detail NOT explicitly overridden by this workflow's empirical rule):\n"
            + "\n".join(selected)
            + "\n"
        )

    def _synthesize_scope_rule(
        self, sc: SLBScopeState, env_name: str, client: MeteredLLMClient
    ) -> tuple[int, float]:
        sys_p = (
            "You infer concise empirical policy overrides for ONE specific customer/banking workflow scope from "
            "serving outcomes (`Score=100` vs `Score=0`).\n"
            "CRITICAL RULES:\n"
            "1. Standard documented rules in `read_docs` still hold unless contradicted by recent `Score=0` vs `Score=100` outcomes.\n"
            "2. Check `shelved_past_regime_rules` first: if recent `Score=100` & `Score=0` cases match an earlier shelved rule "
            "(policy reversal back to an earlier regime), restore or adapt that exact rule!\n"
            "3. State concrete numeric thresholds, category caps, or refusal/reason codes supported by the traces in <= 320 chars. "
            "Never guess unsupported restrictions that could break standard cases.\n"
            "Respond ONLY with JSON: {\"scope_rule\": \"...\"}."
        )
        usr_p = json.dumps(
            {
                "workflow_scope": sc.scope_name,
                "previous_active_rule": sc.active_rule or "(none yet)",
                "shelved_past_regime_rules": sc.shelf[-4:],
                "recent_PASSED_cases_score_100": sc.recent_passed[-5:],
                "recent_FAILED_cases_score_0": sc.recent_failed[-5:],
            },
            indent=2,
        )
        resp = client.generate_json(
            system_prompt=sys_p,
            user_prompt=usr_p,
            environment=env_name,
            method="sgeh_slb_consolidate",
            mock_responder=lambda _s, _u: {
                "scope_rule": f"Verified {sc.scope_name} thresholds from {len(sc.recent_passed)} passed / {len(sc.recent_failed)} failed cases."
            },
        )
        rule_txt = str((resp.parsed_json or {}).get("scope_rule", "")).strip()
        if rule_txt:
            sc.active_rule = rule_txt[:360]
        sc.post_update_seen = 0
        sc.consecutive_failures = 0
        return 1, resp.usd

    def on_episode_complete(self, record: PublicEpisodeRecord, client: MeteredLLMClient) -> dict[str, Any]:
        sc_name = infer_public_slb_scope(record.task_prompt, record.steps)
        sc = self._get_scope(sc_name)
        sc.total_seen += 1
        sc.post_update_seen += 1

        summary_line = summarize_public_record(record)
        passed = float(record.public_score) >= 99.0
        sc.recent_scores.append(100.0 if passed else 0.0)
        sc.recent_scores = sc.recent_scores[-6:]

        if passed:
            sc.recent_passed.append(summary_line)
            sc.recent_passed = sc.recent_passed[-6:]
            sc.consecutive_failures = 0
        else:
            sc.recent_failed.append(summary_line)
            sc.recent_failed = sc.recent_failed[-6:]
            sc.consecutive_failures += 1

        # Trigger 1: Initial rule acquisition for this scope once enough contrastive evidence arrives
        if not sc.active_rule and sc.total_seen >= self.min_cases_for_init and sc.recent_failed:
            c_cnt, c_usd = self._synthesize_scope_rule(sc, record.env_name, client)
            return {"reflection_calls": c_cnt, "reflection_usd": c_usd, "alarm_fired": False, "scope": sc_name}

        # Trigger 2: Scope-local surprise alarm (2 consecutive failures OR >=3 failures in last 4 scope cases)
        recent_4 = sc.recent_scores[-4:]
        fail_burst = len(recent_4) >= 3 and sum(1 for x in recent_4 if x < 50.0) >= 3
        if sc.active_rule and sc.post_update_seen >= 2 and (sc.consecutive_failures >= 2 or fail_burst):
            if sc.active_rule not in sc.shelf:
                sc.shelf.append(sc.active_rule)
            # Keep only post-shift evidence in the active contrastive buffers so stale pre-shift cases don't pollute synthesis
            sc.recent_passed = sc.recent_passed[-2:]
            sc.recent_failed = sc.recent_failed[-3:]
            sc.alarms_fired += 1
            c_cnt, c_usd = self._synthesize_scope_rule(sc, record.env_name, client)
            return {"reflection_calls": c_cnt, "reflection_usd": c_usd, "alarm_fired": True, "scope": sc_name}

        return {"reflection_calls": 0, "reflection_usd": 0.0, "alarm_fired": False, "scope": sc_name}
