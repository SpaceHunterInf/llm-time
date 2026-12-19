"""Evidence-Only Contrastive Scoped Ledger (`ECSL` & `ECSL-Verify`) for Non-Stationary Tool-Use Agents.

Off-the-shelf, 100% domain-agnostic harness designed to break the Self-Poisoning Rule Cascade:
  1. `ECSLHarness` (`ecsl`):
     - Eliminates natural-language rule synthesis (`0` reflection LLM calls, `$0.00` reflection tax).
     - Filters out incomplete / mechanically errored episodes so protocol errors never masquerade as
       policy-shift evidence, while still caching deterministic `read_docs` manual sections per workflow scope.
     - Compacts tool JSON observations structurally without truncating scalar entity attributes or committed
       actions/arguments, keeping large lookup catalogs filtered to IDs referenced in the episode.
     - Presents per-workflow cached manual excerpts alongside the most recent passed (`Score=100`) and failed
       (`Score=0`) cases in chronological timestamp order under a domain-agnostic Minimal-Deviation,
       Bidirectional-Drift (tightening & permissive relaxation), and Newer-Timestamp Precedence header.
  2. `ECSLVerifyHarness` (`ecsl_verify`):
     - Pairs `ECSLHarness` memory with a calibration-free **Objective Action-Contradiction Gate**:
       triggers at most one pre-commit verification pass (`thinking_budget = 1024`) before executing a
       proposed commit action `a_draft` if and only if the workflow's most recent valid case scored `0/100`
       OR `sig(a_draft)` scored `0/100` within the workflow's last `recent_window = 6` valid cases.
     - Validates any revised action on an isolated `copy.deepcopy(env)` sandbox and falls back cleanly to
       `a_draft` on any invalid tool or mechanical execution error.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import re
from typing import Any

from src.core.llm_client import MeteredLLMClient
from src.envs.base import PublicTaskSpec
from src.harnesses.base import EpistemicHarness, PublicEpisodeRecord
from src.harnesses.sgeh_slb import infer_public_slb_scope

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web service wraps ECSL runners.

FINISH_TOOL_NAME = "finish"

_ID_TOKEN_RE = re.compile(r"[A-Za-z0-9_#-]{4,}")
_READ_ONLY_TOOL_PREFIXES = ("get_", "find_", "list_", "search_", "lookup_", "check_")

# Strictly forbidden domain-specific tokens (Banking + Retail) — must NEVER appear in any prompt template.
FORBIDDEN_DOMAIN_TEMPLATE_TOKENS: tuple[str, ...] = (
    "corridor_blocked",
    "over_limit",
    "daily_cap",
    "account_standing",
    "cap_exceeded",
    "new_payee_review",
    "reportable_amount",
    "today_total",
    "same_day_approved_total",
    "payee_added_days_ago",
    "added_days_ago",
    "requested_limit",
    "electronics",
    "jewelry",
    "groceries",
    "recent_chargeback",
    "bank3_",
    "txn-",
    "lim-",
    "trf-",
    "clearance",
    "final_sale",
    "destination_not_allowed",
    "service_not_offered",
    "invalid_status",
    "pobox",
    "po box",
    "gift_card",
    "credit_card",
    "florida",
    "texas",
)

ECSL_ACTOR_INSTRUCTIONS = (
    "EVIDENCE-ONLY CONTRASTIVE WORKFLOW LEDGER (strictly scoped to this workflow; `0` guessed rules):\n"
    "1. DEFAULT MANUAL COMPLIANCE (MINIMAL DEVIATION): Follow the reference manual (`read_docs`) on every "
    "requirement and calculation by default. Call `read_docs` whenever a needed policy or workflow section is "
    "not yet shown below. Never extrapolate an empirical exception beyond the specific observable attribute "
    "value where prior cases in this workflow diverged from the manual.\n"
    "2. BIDIRECTIONAL CONTRASTIVE ATTRIBUTION (`Score=100` vs `Score=0`): Compare the observable attributes "
    "and committed actions of passed (`Score=100`) and failed (`Score=0`) cases below:\n"
    "   - Unannounced tightening: If executing or approving a manual-permitted request scored `0/100` on cases "
    "sharing a specific attribute/threshold while non-matching cases scored `100/100`, apply the manual's "
    "corresponding denial, refusal, or escalation code on matching cases (or exclude only ineligible items if "
    "the manual specifies per-item handling).\n"
    "   - Unannounced relaxation / permissive override: If refusing, denying, or escalating a request scored "
    "`0/100` (or executing a manual-prohibited request scored `100/100`), that specific manual restriction is "
    "currently inactive/relaxed—carry out or approve matching requests while still enforcing all other rules.\n"
    "3. RECENCY PRECEDENCE UNDER REVERSALS: Underlying policies can shift and later revert. Whenever newer "
    "timestamps (`[Timestamp t_new]`) directly contradict older timestamps (`[Timestamp t_old]`, "
    "`t_new > t_old`) on comparable case attributes, follow the NEWER timestamps."
)

ECSL_VERIFIER_INSTRUCTIONS = (
    "PRE-COMMIT CONTRASTIVE EVIDENCE AUDIT (SINGLE-PASS VERIFICATION):\n"
    "You are auditing an unexecuted draft commit action before it is submitted to the environment, triggered "
    "because this workflow experienced a recent `Score=0/100` outcome.\n"
    "1. Check the current task request and all pre-commit tool observations against the reference manual "
    "excerpts (`read_docs`) and the chronological workflow case ledger (`Score=100/100` vs `Score=0/100`).\n"
    "2. Apply Minimal Deviation & Recency Precedence:\n"
    "   - Enforce every documented manual rule and arithmetic detail unless recent timestamped cases in this "
    "workflow directly prove a specific tightening (`execute/approve -> Score=0`) or permissive relaxation "
    "(`refuse/deny/escalate -> Score=0` or `execute -> Score=100`).\n"
    "   - When newer timestamps (`t_new > t_old`) contradict older timestamps on comparable attributes, obey "
    "the newer timestamps.\n"
    "   - Check carefully that you do NOT over-generalize a failure on one attribute/threshold to cases that "
    "do not satisfy that attribute/threshold.\n"
    "3. Keep the draft action unchanged if it best fits the manual and newest contrastive evidence, or replace "
    "it with a better-supported allowed commit action.\n"
    "Return a single strict JSON object matching:\n"
    '{"audit_notes": "<concise attribute-level check against manual and newest Score=100 vs Score=0 cases>", '
    '"verdict": "<keep_or_replace>", '
    '"tool": "<allowed_commit_tool_name>", "args": {<tool_arguments>}}'
)

MDFR_ACTOR_INSTRUCTIONS = (
    "VERIFIED WORKFLOW MANUAL-DIFF CLAUSES (atomic overrides inferred from timestamped outcomes; `M_0 = empty`):\n"
    "1. DEFAULT MANUAL COMPLIANCE: Follow the reference manual (`read_docs`) on every requirement, tool protocol, "
    "and calculation by default. Call `read_docs` whenever a needed section is not cached below.\n"
    "2. SURGICAL CLAUSE APPLICATION: Apply an active clause below ONLY when the current case's observed facts "
    "match that clause's exact `condition`:\n"
    "   - `[TIGHTENING]`: overrides a manual permission on matching cases (apply the specified action/code, or "
    "drop only matching items when the manual specifies per-item eligibility).\n"
    "   - `[RELAXATION]`: overrides a manual prohibition on matching cases (the restriction is currently inactive—"
    "carry out or approve matching requests while still checking all other manual rules).\n"
    "3. ZERO OVER-GENERALIZATION: Never extend any clause beyond its stated `condition`."
)

MDFR_COMPILER_INSTRUCTIONS = (
    "You maintain a set of at most 6 ATOMIC, FALSIFIABLE MANUAL-DIFF CLAUSES for ONE workflow scope of an online "
    "agent operating under unannounced policy shifts and reversals.\n"
    "STRICT EPISTEMIC RULES:\n"
    "1. SCHEMA & MANUAL VALIDITY: Every clause `action` MUST use ONLY valid tool names and valid parameter/reason "
    "codes present in `allowed_tools` or `cached_manual_excerpts`. Never invent undocumented reason codes, and "
    "never apply a single-request tool to multi-part/ranked/batch structures that use a dedicated tool.\n"
    "2. FALSIFICATION & SURGICAL RETRACTION FIRST: Check `current_active_clauses` against the newest timestamped "
    "cases (`[Timestamp t]`, larger `t` is newer):\n"
    "   - If a newer `Score=0/100` case followed an existing clause `C_i`, `C_i` is FALSIFIED (either the policy "
    "reverted/reopened or `C_i` was over-broad). Retract `C_i` or narrow its `condition` so it excludes the "
    "failed case.\n"
    "   - Keep every other existing clause `C_j` whose `condition` did NOT apply to the failed case UNCHANGED.\n"
    "3. BIDIRECTIONAL MINIMAL-DIFF INDUCTION (`Score=100` vs `Score=0` vs Manual):\n"
    "   - `tightening`: If executing/approving a manual-permitted request scored `0/100`, infer the narrowest "
    "observable attribute/threshold separating `Score=0` from `Score=100` cases and specify the valid documented "
    "denial/refusal/escalation code (or per-item exclusion).\n"
    "   - `relaxation`: If refusing/denying/escalating a manual-prohibited request scored `0/100` (or executing "
    "a manual-prohibited request scored `100/100`), emit a `relaxation` clause stating that this specific manual "
    "prohibition is currently relaxed and matching requests MUST be carried out/approved.\n"
    "4. ANTI-SELF-POISONING RESTRAINT: Never disable or ban a documented manual rule/code merely because the "
    "agent misapplied that code to a case that did NOT satisfy the manual's own trigger for that code. Only emit "
    "clauses supported by contrastive evidence.\n"
    "Respond ONLY with a strict JSON object matching:\n"
    '{"diagnosis": "<brief causal analysis of newest outcome vs manual and active clauses>", '
    '"needs_boundary_narrowing": true_or_false, '
    '"retracted_clause_ids": ["<id>"], '
    '"active_clauses": ['
    '{"id": "C1", "direction": "tightening_or_relaxation", '
    '"condition": "<exact observable attribute/threshold condition>", '
    '"action": "<exact valid tool/code behavior>", '
    '"evidence_ts": "<timestamps>"}'
    "]}"
)


def assert_ecsl_templates_domain_agnostic() -> None:
    """Ensure zero domain-specific tokens ever enter ECSL, ECSL-Verify, or MDFR prompt templates."""
    combined = (
        f"{ECSL_ACTOR_INSTRUCTIONS}\n{ECSL_VERIFIER_INSTRUCTIONS}\n"
        f"{MDFR_ACTOR_INSTRUCTIONS}\n{MDFR_COMPILER_INSTRUCTIONS}"
    ).lower()
    for tok in FORBIDDEN_DOMAIN_TEMPLATE_TOKENS:
        if tok.lower() in combined:
            raise AssertionError(f"Forbidden domain token '{tok}' found in ECSL/MDFR template!")


def is_read_only_lookup_tool(tool_name: str, description: str = "") -> bool:
    """Classify non-committing read/lookup tools without hardcoding domain schemas."""
    t = tool_name.strip().lower()
    if not t or t == FINISH_TOOL_NAME:
        return False
    if t == "read_docs":
        return True
    if "Final." in description:
        return False
    return t.startswith(_READ_ONLY_TOOL_PREFIXES)


def is_clean_slb_policy_episode(steps: list[dict[str, Any]]) -> tuple[bool, str]:
    """Check whether an episode terminated cleanly so its score reflects policy rather than mechanical error."""
    if not isinstance(steps, list) or not steps:
        return False, "empty_steps"

    finishes = [s for s in steps if str(s.get("tool", "")).strip() == FINISH_TOOL_NAME]
    if len(finishes) != 1:
        return False, f"invalid_finish_count:{len(finishes)}"
    if str(steps[-1].get("tool", "")).strip() != FINISH_TOOL_NAME:
        return False, "finish_not_terminal"

    commit_steps: list[dict[str, Any]] = []
    for s in steps:
        t_name = str(s.get("tool", "")).strip()
        obs_str = str(s.get("obs", "")).strip()
        low_obs = obs_str.lower()
        if low_obs.startswith("unknown tool") or low_obs.startswith("error:") or "tool_error:" in low_obs:
            return False, f"step_error:{t_name}:{obs_str[:60]}"
        if t_name != FINISH_TOOL_NAME and not is_read_only_lookup_tool(t_name):
            commit_steps.append(s)

    fin_args = finishes[0].get("args", {})
    if not isinstance(fin_args, dict):
        fin_args = {}

    is_refusal_finish = str(fin_args.get("decision", "")).strip().lower().startswith("refus")
    has_answer_finish = "answer" in fin_args and str(fin_args.get("answer", "")).strip() != ""

    if commit_steps and is_refusal_finish:
        return False, "contradictory_commit_and_refusal"
    if not commit_steps and not is_refusal_finish and not has_answer_finish:
        return False, "empty_noop_finish"

    return True, "ok"


def extract_action_signature(
    commit_steps: list[dict[str, Any]],
    finish_args: dict[str, Any] | None,
) -> str:
    """Compute canonical domain-agnostic action signature `sig(a)` for contradiction gating."""
    if commit_steps:
        last_c = commit_steps[-1]
        t_name = str(last_c.get("tool", "")).strip()
        t_args = last_c.get("args", {})
        reason = str(t_args.get("reason", "")).strip().lower() if isinstance(t_args, dict) else ""
        return f"tool:{t_name}|reason:{reason}"

    f_args = finish_args if isinstance(finish_args, dict) else {}
    dec = str(f_args.get("decision", "")).strip().lower()
    if dec.startswith("refus"):
        reason = str(f_args.get("reason", "")).strip().lower()
        return f"finish:refuse|reason:{reason}"
    if "answer" in f_args and str(f_args.get("answer", "")).strip() != "":
        return "finish:answer"
    return "finish:noop"


def _collect_referenced_ids(task_prompt: str, steps: list[dict[str, Any]]) -> set[str]:
    """Collect public IDs/tokens referenced in the task prompt and tool call arguments."""
    blobs = [str(task_prompt or "")]
    for s in steps:
        args = s.get("args", {})
        if args:
            blobs.append(json.dumps(args, sort_keys=True))
    joined = " ".join(blobs)
    return {m.group(0) for m in _ID_TOKEN_RE.finditer(joined)}


def _compact_json_value(val: Any, referenced_ids: set[str], depth: int = 0) -> Any:
    """Structurally compact parsed JSON observations without losing referenced entity attributes."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        s = " ".join(val.split())
        return s if len(s) <= 160 else (s[:157] + "...")
    if depth >= 3:
        s = json.dumps(val, sort_keys=True) if not isinstance(val, str) else val
        return s if len(s) <= 180 else (s[:177] + "...")

    if isinstance(val, list):
        if len(val) <= 6:
            return [_compact_json_value(x, referenced_ids, depth + 1) for x in val]
        # Large list (e.g., 15 historical order IDs): retain only items matching referenced IDs
        matched = [
            _compact_json_value(x, referenced_ids, depth + 1)
            for x in val
            if any(rid in json.dumps(x, sort_keys=True) for rid in referenced_ids)
        ]
        if matched:
            return matched[:6]
        return [f"<{len(val)} items>"]

    if isinstance(val, dict):
        if len(val) <= 6:
            return {str(k): _compact_json_value(v, referenced_ids, depth + 1) for k, v in val.items()}
        # Large dict (e.g., 15 product SKU variants): retain scalar fields + referenced keys/sub-dicts
        out: dict[str, Any] = {}
        matched_complex: dict[str, Any] = {}
        fallback_complex: dict[str, Any] = {}
        for k, v in val.items():
            ks = str(k)
            if v is None or isinstance(v, (bool, int, float, str)):
                out[ks] = _compact_json_value(v, referenced_ids, depth + 1)
            else:
                v_dump = json.dumps(v, sort_keys=True)
                if ks in referenced_ids or any(rid in v_dump for rid in referenced_ids):
                    matched_complex[ks] = _compact_json_value(v, referenced_ids, depth + 1)
                elif len(fallback_complex) < 2:
                    fallback_complex[ks] = _compact_json_value(v, referenced_ids, depth + 1)
        if matched_complex:
            for k, v in list(matched_complex.items())[:6]:
                out[k] = v
        else:
            out.update(fallback_complex)
        return out

    return str(val)[:160]


def compact_observation_for_ledger(obs: Any, referenced_ids: set[str], max_chars: int = 620) -> str:
    """Format a single lookup observation compactly while preserving structured JSON fields."""
    parsed: Any = None
    if isinstance(obs, (dict, list)):
        parsed = obs
    elif isinstance(obs, str):
        raw = obs.strip()
        if (raw.startswith("{") and raw.endswith("}")) or (raw.startswith("[") and raw.endswith("]")):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
    if parsed is not None:
        compacted = _compact_json_value(parsed, referenced_ids, depth=0)
        dumped = json.dumps(compacted, sort_keys=True, separators=(",", ":"))
        return dumped if len(dumped) <= max_chars else (dumped[: max_chars - 3] + "...")
    s = " ".join(str(obs).split())
    return s if len(s) <= max_chars else (s[: max_chars - 3] + "...")


@dataclass
class ECSLCaseEntry:
    timestamp: int
    scope: str
    task_snippet: str
    lookups_summary: str
    committed_action_summary: str
    action_signature: str
    public_score: float

    def render(self) -> str:
        outcome_lbl = "PASSED (Score=100/100)" if self.public_score >= 99.0 else f"FAILED (Score={self.public_score:.0f}/100)"
        return (
            f"- [Timestamp {self.timestamp}] {outcome_lbl}\n"
            f"  Request: {self.task_snippet}\n"
            f"  Observed Facts: {self.lookups_summary}\n"
            f"  Committed Action: {self.committed_action_summary}"
        )


@dataclass
class ECSLScopeState:
    scope_name: str
    cases: list[ECSLCaseEntry] = field(default_factory=list)
    # Ordered map of doc_key -> formatted excerpt (`read_docs` with non-empty args prioritized)
    specific_docs: dict[str, str] = field(default_factory=dict)
    toc_docs: dict[str, str] = field(default_factory=dict)
    total_episodes_seen: int = 0
    ignored_protocol_errors: int = 0
    # Atomic manual-diff clause state used by `MDFRHarness` / `MDFRVerifyHarness`
    active_clauses: list[dict[str, str]] = field(default_factory=list)
    retracted_shelf: list[dict[str, str]] = field(default_factory=list)
    needs_boundary_narrowing: bool = False
    compiler_updates: int = 0


def build_case_entry_from_record(record: PublicEpisodeRecord, scope: str) -> ECSLCaseEntry:
    """Extract a structured, untruncated-action `ECSLCaseEntry` from a valid completed episode."""
    ref_ids = _collect_referenced_ids(record.task_prompt, record.steps)
    seen_lookups: set[str] = set()
    lookup_parts: list[str] = []
    commit_steps: list[dict[str, Any]] = []
    finish_args: dict[str, Any] = {}

    for s in record.steps:
        t_name = str(s.get("tool", "")).strip()
        t_args = s.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}
        if t_name == "read_docs":
            continue
        if t_name == FINISH_TOOL_NAME:
            finish_args = t_args
            continue
        if is_read_only_lookup_tool(t_name):
            dedup_k = f"{t_name}:{json.dumps(t_args, sort_keys=True)}"
            if dedup_k in seen_lookups:
                continue
            seen_lookups.add(dedup_k)
            comp_obs = compact_observation_for_ledger(s.get("obs", ""), ref_ids, max_chars=600)
            lookup_parts.append(f"{t_name}({json.dumps(t_args, sort_keys=True, separators=(',', ':'))})->{comp_obs}")
        else:
            commit_steps.append({"tool": t_name, "args": t_args})

    lookups_txt = " ; ".join(lookup_parts) if lookup_parts else "(no entity lookups)"
    if len(lookups_txt) > 880:
        lookups_txt = lookups_txt[:877] + "..."

    commit_parts = [
        f"{c['tool']}({json.dumps(c['args'], sort_keys=True)})"
        for c in commit_steps
    ]
    if finish_args or not commit_parts:
        commit_parts.append(f"{FINISH_TOOL_NAME}({json.dumps(finish_args, sort_keys=True)})")
    committed_summary = " then ".join(commit_parts)

    sig = extract_action_signature(commit_steps, finish_args)
    prompt_clean = " ".join(str(record.task_prompt or "").split())
    if len(prompt_clean) > 260:
        prompt_clean = prompt_clean[:257] + "..."

    return ECSLCaseEntry(
        timestamp=int(record.timestamp),
        scope=scope,
        task_snippet=prompt_clean,
        lookups_summary=lookups_txt,
        committed_action_summary=committed_summary,
        action_signature=sig,
        public_score=float(record.public_score),
    )


class ECSLHarness(EpistemicHarness):
    """Evidence-Only Contrastive Scoped Ledger (`0` reflection LLM calls, `0` synthesized rules)."""

    name = "ecsl"

    def __init__(
        self,
        *,
        max_recent_passed: int = 3,
        max_recent_failed: int = 3,
        max_cached_docs_per_scope: int = 2,
        contradiction_window: int = 6,
    ) -> None:
        assert_ecsl_templates_domain_agnostic()
        self.max_recent_passed = max(1, int(max_recent_passed))
        self.max_recent_failed = max(1, int(max_recent_failed))
        self.max_cached_docs_per_scope = max(1, int(max_cached_docs_per_scope))
        self.contradiction_window = max(2, int(contradiction_window))
        self.scopes: dict[str, ECSLScopeState] = {}

    def _get_scope(self, name: str) -> ECSLScopeState:
        if name not in self.scopes:
            self.scopes[name] = ECSLScopeState(scope_name=name)
        return self.scopes[name]

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "harness_name": self.name,
            "scopes": {
                k: {
                    "total_episodes_seen": v.total_episodes_seen,
                    "valid_cases_stored": len(v.cases),
                    "ignored_protocol_errors": v.ignored_protocol_errors,
                    "cached_specific_docs": len(v.specific_docs),
                    "recent_timestamps_and_scores": [
                        {"t": c.timestamp, "score": c.public_score, "sig": c.action_signature}
                        for c in v.cases[-8:]
                    ],
                }
                for k, v in self.scopes.items()
            },
        }

    def select_contrastive_cases_and_docs(
        self,
        scope_name: str,
        *,
        before_timestamp: int | None = None,
    ) -> tuple[list[ECSLCaseEntry], list[str]]:
        """Return chronological `(last K Score=100 ∪ last K Score=0)` cases and cached manual sections."""
        sc = self.scopes.get(scope_name)
        if sc is None:
            return [], []

        eligible_cases = [
            c for c in sc.cases if (before_timestamp is None or c.timestamp < before_timestamp)
        ]
        passed = [c for c in eligible_cases if c.public_score >= 99.0][-self.max_recent_passed :]
        failed = [c for c in eligible_cases if c.public_score < 50.0][-self.max_recent_failed :]
        chosen = sorted(passed + failed, key=lambda c: c.timestamp)

        docs_list = list(sc.specific_docs.values())[-self.max_cached_docs_per_scope :]
        if not docs_list and sc.toc_docs:
            docs_list = list(sc.toc_docs.values())[-1:]
        return chosen, docs_list

    def build_phase_context(
        self,
        spec: PublicTaskSpec,
        *,
        has_entity_lookup: bool = True,
        has_committed: bool = False,
    ) -> str:
        """Phase-aware context injection: cuts ~75% of multi-turn episodic input-token overhead.

        - Post-commit closing turn (`has_committed=True`, e.g., calling `finish({})`): `""` (0 extra tokens).
        - Pre-lookup turn (`has_entity_lookup=False`, Turn 1): cached manual sections only (saves redundant `read_docs`).
        - Active investigation/decision turns (`has_entity_lookup=True, has_committed=False`): full contrastive ledger + docs.
        """
        if has_committed:
            return ""
        req_scope = infer_public_slb_scope(spec.task_prompt) if spec.task_prompt else ""
        if not req_scope or req_scope == "general_workflow":
            return ""
        chosen, docs_list = self.select_contrastive_cases_and_docs(
            req_scope,
            before_timestamp=int(spec.timestamp) if spec.timestamp else None,
        )
        if not has_entity_lookup:
            if not docs_list:
                return ""
            return (
                f"\nActive Workflow Scope: `{req_scope}`\n"
                "Cached Reference Manual Excerpts Previously Retrieved in This Workflow "
                "(call `read_docs` only if you need an additional section not shown here):\n"
                + "\n".join(docs_list)
                + "\n"
            )
        if not chosen and not docs_list:
            return ""

        parts: list[str] = [ECSL_ACTOR_INSTRUCTIONS, f"Active Workflow Scope: `{req_scope}`"]
        if docs_list:
            parts.append(
                "Cached Reference Manual Excerpts Previously Retrieved in This Workflow:\n"
                + "\n".join(docs_list)
            )
        if chosen:
            n_pass = sum(1 for c in chosen if c.public_score >= 99.0)
            n_fail = len(chosen) - n_pass
            parts.append(
                f"Chronological Contrastive Case Outcomes in `{req_scope}` "
                f"({n_pass} recent PASSED, {n_fail} recent FAILED, ordered by timestamp):\n"
                + "\n".join(c.render() for c in chosen)
            )
        return "\n" + "\n\n".join(parts) + "\n"

    def build_context(self, spec: PublicTaskSpec) -> str:
        return self.build_phase_context(spec, has_entity_lookup=True, has_committed=False)

    def _cache_docs_from_steps(self, sc: ECSLScopeState, steps: list[dict[str, Any]]) -> None:
        for s in steps:
            if str(s.get("tool", "")).strip() != "read_docs":
                continue
            obs_str = " ".join(str(s.get("obs", "")).split())
            if not obs_str or obs_str.lower().startswith(("error:", "tool_error:", "unknown tool")):
                continue
            args = s.get("args", {})
            if not isinstance(args, dict):
                args = {}
            key = json.dumps(args, sort_keys=True)
            formatted = f"  * `read_docs({key})`: {obs_str[:750]}"
            if args:
                sc.specific_docs[key] = formatted
            else:
                sc.toc_docs[key] = formatted

    def on_episode_complete(self, record: PublicEpisodeRecord, client: MeteredLLMClient) -> dict[str, Any]:
        del client  # ECSL makes 0 reflection LLM calls ($0.00 reflection tax)
        sc_name = infer_public_slb_scope(record.task_prompt, record.steps)
        sc = self._get_scope(sc_name)
        sc.total_episodes_seen += 1

        # Deterministic manual text is always safe to cache even if the actor ran out of turns later
        self._cache_docs_from_steps(sc, record.steps)

        is_clean, reason = is_clean_slb_policy_episode(record.steps)
        if not is_clean:
            sc.ignored_protocol_errors += 1
            return {
                "reflection_calls": 0,
                "reflection_usd": 0.0,
                "alarm_fired": False,
                "scope": sc_name,
                "stored_in_ledger": False,
                "skip_reason": reason,
            }

        entry = build_case_entry_from_record(record, sc_name)
        sc.cases.append(entry)
        # Keep bounded history per scope (up to 24 cases so last-4 passed + last-4 failed remain available across windows)
        if len(sc.cases) > 24:
            sc.cases = sc.cases[-24:]
        return {
            "reflection_calls": 0,
            "reflection_usd": 0.0,
            "alarm_fired": False,
            "scope": sc_name,
            "stored_in_ledger": True,
            "action_signature": entry.action_signature,
        }

    def should_trigger_verification(
        self,
        scope_name: str,
        draft_signature: str,
        *,
        before_timestamp: int | None = None,
    ) -> tuple[bool, str]:
        """Objective zero-call verification gate: fires iff last case failed OR `draft_signature` failed in last M cases."""
        sc = self.scopes.get(scope_name)
        if sc is None:
            return False, "no_scope_history"
        eligible = [c for c in sc.cases if (before_timestamp is None or c.timestamp < before_timestamp)]
        recent = eligible[-self.contradiction_window :]
        if not recent:
            return False, "cold_start_no_history"
        if recent[-1].public_score < 50.0:
            return True, f"most_recent_case_failed@t={recent[-1].timestamp}"
        for c in recent:
            if c.public_score < 50.0 and c.action_signature == draft_signature:
                return True, f"signature_failed_recently@t={c.timestamp}:{draft_signature}"
        return False, "clean_recent_consistency"


class ECSLVerifyHarness(ECSLHarness):
    """`ECSL` + Objective Action-Contradiction Pre-Commit Verification (`ecsl_verify`)."""

    name = "ecsl_verify"
    enable_pre_commit_verification: bool = True


class MDFRHarness(ECSLHarness):
    """Manual-Diff Falsifiable Clause Ledger (`mdfr`).

    Stores the exact untruncated `ECSL` structured case ledger + scoped `read_docs` cache + allowed tool schemas,
    and compiles `<= 6` atomic, falsifiable manual-diff clauses (`[TIGHTENING]` / `[RELAXATION]`) ONLY upon clean
    policy surprise (`Score=0/100`, plus at most 1 boundary-narrowing pass on the next contrasting `Score=100/100`
    case). Eliminates both `SGEH`'s manual/schema-blind monolithic rule cascades and `ECSL`'s multi-turn raw JSON
    input-token tax (`~200` tokens/turn vs `~2,500` tokens/turn).
    """

    name = "mdfr"

    def __init__(
        self,
        *,
        max_clauses_per_scope: int = 6,
        max_compiler_cases: int = 10,
        max_cached_docs_per_scope: int = 3,
        contradiction_window: int = 6,
    ) -> None:
        super().__init__(
            max_recent_passed=4,
            max_recent_failed=4,
            max_cached_docs_per_scope=max_cached_docs_per_scope,
            contradiction_window=contradiction_window,
        )
        self.max_clauses_per_scope = max(2, int(max_clauses_per_scope))
        self.max_compiler_cases = max(4, int(max_compiler_cases))
        self.observed_tool_schemas: list[dict[str, Any]] = []
        self.compiler_client: MeteredLLMClient | None = None

    def set_compiler_client(self, client: MeteredLLMClient | None) -> None:
        self.compiler_client = client

    def snapshot_state(self) -> dict[str, Any]:
        base = super().snapshot_state()
        for k, v in self.scopes.items():
            base["scopes"][k]["active_clauses"] = copy.deepcopy(v.active_clauses)
            base["scopes"][k]["retracted_shelf_count"] = len(v.retracted_shelf)
            base["scopes"][k]["compiler_updates"] = v.compiler_updates
        return base

    def _render_active_clauses(self, sc: ECSLScopeState) -> str:
        if not sc.active_clauses:
            return ""
        lines: list[str] = []
        for idx, cl in enumerate(sc.active_clauses[: self.max_clauses_per_scope], 1):
            cid = str(cl.get("id", f"C{idx}")).strip() or f"C{idx}"
            direction = str(cl.get("direction", "tightening")).strip().upper()
            if "RELAX" in direction or "PERMIS" in direction:
                dir_tag = "RELAXATION"
            else:
                dir_tag = "TIGHTENING"
            cond = str(cl.get("condition", "")).strip()[:220]
            act = str(cl.get("action", "")).strip()[:220]
            ev = str(cl.get("evidence_ts", "")).strip()[:60]
            ev_suffix = f" (verified: {ev})" if ev else ""
            lines.append(f"  - [{cid} | {dir_tag}] IF {cond} -> {act}{ev_suffix}")
        return "\n".join(lines)

    def build_phase_context(
        self,
        spec: PublicTaskSpec,
        *,
        has_entity_lookup: bool = True,
        has_committed: bool = False,
    ) -> str:
        if spec.tool_schemas and not self.observed_tool_schemas:
            self.observed_tool_schemas = copy.deepcopy(spec.tool_schemas)
        if has_committed:
            return ""
        req_scope = infer_public_slb_scope(spec.task_prompt) if spec.task_prompt else ""
        if not req_scope or req_scope == "general_workflow":
            return ""
        sc = self.scopes.get(req_scope)
        if sc is None:
            return ""
        _, docs_list = self.select_contrastive_cases_and_docs(
            req_scope,
            before_timestamp=int(spec.timestamp) if spec.timestamp else None,
        )
        clauses_txt = self._render_active_clauses(sc)
        if not docs_list and not clauses_txt:
            return ""

        if not has_entity_lookup:
            parts_pre: list[str] = [f"Active Workflow Scope: `{req_scope}`"]
            if docs_list:
                parts_pre.append(
                    "Cached Reference Manual Excerpts Previously Retrieved in This Workflow "
                    "(call `read_docs` only if you need an additional section not shown here):\n"
                    + "\n".join(docs_list)
                )
            if clauses_txt:
                parts_pre.append(f"{MDFR_ACTOR_INSTRUCTIONS}\n{clauses_txt}")
            return "\n" + "\n\n".join(parts_pre) + "\n"

        parts: list[str] = [f"Active Workflow Scope: `{req_scope}`"]
        if docs_list:
            parts.append(
                "Cached Reference Manual Excerpts Previously Retrieved in This Workflow:\n"
                + "\n".join(docs_list)
            )
        if clauses_txt:
            parts.append(f"{MDFR_ACTOR_INSTRUCTIONS}\n{clauses_txt}")
        return "\n" + "\n\n".join(parts) + "\n"

    def _compile_manual_diff_clauses(
        self,
        sc: ECSLScopeState,
        env_name: str,
        latest_entry: ECSLCaseEntry,
        client: MeteredLLMClient,
    ) -> tuple[int, float, bool]:
        eff_client = self.compiler_client if self.compiler_client is not None else client
        # Select recent chronological cases (up to 5 passed + 5 failed, plus latest)
        passed = [c for c in sc.cases if c.public_score >= 99.0][-5:]
        failed = [c for c in sc.cases if c.public_score < 50.0][-5:]
        merged_map = {c.timestamp: c for c in (passed + failed + [latest_entry])}
        ordered_cases = [merged_map[k] for k in sorted(merged_map.keys())][-self.max_compiler_cases :]

        docs_list = list(sc.specific_docs.values())[-4:] or list(sc.toc_docs.values())[-1:]
        usr_payload = {
            "workflow_scope": sc.scope_name,
            "latest_trigger_timestamp": latest_entry.timestamp,
            "latest_trigger_score": latest_entry.public_score,
            "allowed_tools": self.observed_tool_schemas,
            "cached_manual_excerpts": docs_list,
            "current_active_clauses": sc.active_clauses,
            "previously_retracted_clauses_shelf": sc.retracted_shelf[-4:],
            "chronological_workflow_cases": [c.render() for c in ordered_cases],
        }
        resp = eff_client.generate_json(
            system_prompt=MDFR_COMPILER_INSTRUCTIONS,
            user_prompt=json.dumps(usr_payload, indent=2, sort_keys=True),
            environment=env_name,
            method="mdfr_compile_clauses",
            mock_responder=lambda _sp, _up: {
                "diagnosis": f"Mock clause compile at t={latest_entry.timestamp}",
                "needs_boundary_narrowing": False,
                "retracted_clause_ids": [],
                "active_clauses": [
                    {
                        "id": "C1",
                        "direction": "tightening",
                        "condition": f"mock condition from {len(ordered_cases)} cases",
                        "action": latest_entry.committed_action_summary[:80],
                        "evidence_ts": f"t={latest_entry.timestamp}",
                    }
                ],
            },
        )
        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
        retracted_ids = {
            str(x).strip()
            for x in (parsed.get("retracted_clause_ids") or [])
            if isinstance(x, (str, int))
        }
        for old_cl in sc.active_clauses:
            if str(old_cl.get("id", "")).strip() in retracted_ids:
                archived = dict(old_cl)
                archived["retracted_at_ts"] = str(latest_entry.timestamp)
                sc.retracted_shelf.append(archived)
        sc.retracted_shelf = sc.retracted_shelf[-6:]

        raw_clauses = parsed.get("active_clauses")
        if isinstance(raw_clauses, list):
            cleaned: list[dict[str, str]] = []
            for idx, item in enumerate(raw_clauses[: self.max_clauses_per_scope], 1):
                if not isinstance(item, dict):
                    continue
                cond = str(item.get("condition", "")).strip()
                act = str(item.get("action", "")).strip()
                if not cond or not act:
                    continue
                cleaned.append(
                    {
                        "id": str(item.get("id", f"C{idx}")).strip()[:16] or f"C{idx}",
                        "direction": str(item.get("direction", "tightening")).strip().lower()[:24],
                        "condition": cond[:240],
                        "action": act[:240],
                        "evidence_ts": str(item.get("evidence_ts", f"t<={latest_entry.timestamp}")).strip()[:64],
                    }
                )
            sc.active_clauses = cleaned
        sc.needs_boundary_narrowing = bool(parsed.get("needs_boundary_narrowing", False))
        sc.compiler_updates += 1
        return 1, resp.usd, bool(retracted_ids)

    def on_episode_complete(self, record: PublicEpisodeRecord, client: MeteredLLMClient) -> dict[str, Any]:
        base_meta = super().on_episode_complete(record, client)
        if not base_meta.get("stored_in_ledger"):
            return base_meta

        sc_name = str(base_meta["scope"])
        sc = self._get_scope(sc_name)
        latest_entry = sc.cases[-1]

        # Trigger 1: Clean policy failure (`Score < 50`) -> falsify stale clause & compile minimal manual diff!
        if latest_entry.public_score < 50.0:
            c_calls, c_usd, retracted = self._compile_manual_diff_clauses(sc, record.env_name, latest_entry, client)
            return {
                **base_meta,
                "reflection_calls": c_calls,
                "reflection_usd": round(c_usd, 6),
                "alarm_fired": retracted,
                "active_clauses_count": len(sc.active_clauses),
            }

        # Trigger 2: Single contrasting `Score=100` boundary-narrowing pass right after an under-determined failure
        if sc.needs_boundary_narrowing and any(c.public_score < 50.0 for c in sc.cases[:-1]):
            c_calls, c_usd, retracted = self._compile_manual_diff_clauses(sc, record.env_name, latest_entry, client)
            sc.needs_boundary_narrowing = False
            return {
                **base_meta,
                "reflection_calls": c_calls,
                "reflection_usd": round(c_usd, 6),
                "alarm_fired": retracted,
                "active_clauses_count": len(sc.active_clauses),
            }

        return {
            **base_meta,
            "active_clauses_count": len(sc.active_clauses),
        }


class MDFRVerifyHarness(MDFRHarness, ECSLVerifyHarness):
    """`MDFR` Atomic Manual-Diff Clause Ledger + Objective Action-Contradiction Pre-Commit Verification."""

    name = "mdfr_verify"
    enable_pre_commit_verification: bool = True


def build_ecsl_verification_prompts(
    *,
    domain_system_prompt: str,
    timestamp: int,
    scope_name: str,
    task_instruction: str,
    pre_commit_steps: list[dict[str, Any]],
    draft_tool: str,
    draft_args: dict[str, Any],
    allowed_commit_schemas: list[dict[str, Any]],
    contrastive_cases: list[ECSLCaseEntry],
    cached_docs: list[str],
    trigger_reason: str,
) -> tuple[str, str]:
    """Construct domain-agnostic `(system_prompt, user_prompt)` for pre-commit verification."""
    assert_ecsl_templates_domain_agnostic()
    tools_txt = "\n".join(
        f"- `{d['name']}`: {d['description']} | args={json.dumps(d['args'], sort_keys=True)}"
        for d in allowed_commit_schemas
    )
    sys_prompt = (
        f"{domain_system_prompt}\n\n"
        "ALLOWED COMMIT ACTIONS (choose exactly ONE tool and provide valid `args`):\n"
        f"{tools_txt}\n\n"
        f"{ECSL_VERIFIER_INSTRUCTIONS}"
    )

    pre_obs_txt = (
        "\n".join(
            f"Step {i + 1}: `{s.get('tool')}`({json.dumps(s.get('args', {}), sort_keys=True)}) -> {str(s.get('obs', ''))[:900]}"
            for i, s in enumerate(pre_commit_steps)
        )
        or "(No pre-commit lookups executed.)"
    )
    docs_txt = "\n".join(cached_docs) if cached_docs else "(No additional cached manual sections beyond current steps.)"
    cases_txt = (
        "\n".join(c.render() for c in contrastive_cases)
        if contrastive_cases
        else "(No prior completed cases in this workflow.)"
    )

    usr_prompt = (
        f"Current timestamp: {timestamp}\n"
        f"Workflow scope: {scope_name}\n"
        f"Verification trigger: {trigger_reason}\n\n"
        f"Current Task:\n{task_instruction}\n\n"
        f"Pre-Commit Tool Observations on Current Task:\n{pre_obs_txt}\n\n"
        f"Cached Reference Manual Excerpts in This Workflow:\n{docs_txt}\n\n"
        f"Chronological Contrastive Case Outcomes in `{scope_name}` (timestamps < {timestamp}):\n"
        f"{cases_txt}\n\n"
        f"Proposed Unexecuted Draft Commit Action:\n"
        f'{{"tool": {json.dumps(draft_tool)}, "args": {json.dumps(draft_args, sort_keys=True)}}}'
    )
    return sys_prompt, usr_prompt
