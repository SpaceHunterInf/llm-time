"""Sequential Banking L3 W2-W4 Note-Visibility Overnight Pilot (`2026-12-13-overnight-banking.md`).

Tests whether an ordinary single-pass reviewer makes better decisions when it sees the factual
public evidence and unexecuted draft while the drafter's learned advice (`active_rule`) is withheld,
and evaluates a fixed `p_correct < 0.80` confidence gate at zero additional calls.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.envs.base import PublicTaskSpec  # noqa: E402
from src.harnesses.base import PublicEpisodeRecord  # noqa: E402
from src.harnesses.competing_explanation_pilot import (  # noqa: E402
    FORBIDDEN_TEMPLATE_TOKENS,
    ORDINARY_REVIEW_INSTRUCTIONS,
    execute_decision_on_isolated_sandbox,
    get_decision_tool_schemas,
)
from src.harnesses.sgeh_slb import ScopedSLBHarness, infer_public_slb_scope  # noqa: E402


FIXED_CONFIDENCE_THRESHOLD: float = 0.80
TARGET_WINDOWS: tuple[int, ...] = (2, 3, 4)
TASKS_PER_WINDOW: int = 20
NEUTRAL_ADVICE_HEADER: str = "Workflow Advice Note:"


@dataclass(frozen=True)
class SelectedStreamTask:
    stream_index: int  # 1..60 sequential timestamp
    task_id: str
    public_case_id: str
    expected_public_scope: str
    audit_window: int  # strictly for post-hoc audit reporting; NEVER passed to actor or reviewer!
    audit_window_t: int
    audit_slice: str
    audit_family: str


def even_stride_slice(items: list[Any], k: int) -> list[Any]:
    """Exact even-stride selection matching `scripts/run_slb_mini.py#L62-L79`."""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    n = len(items)
    indices = sorted({min(n - 1, int(i * n / k)) for i in range(k)})
    if len(indices) < k:
        chosen = set(indices)
        for idx in range(n):
            if idx not in chosen:
                indices.append(idx)
                chosen.add(idx)
                if len(indices) == k:
                    break
        indices.sort()
    return [items[i] for i in indices[:k]]


def collect_prior_banking_l3_exclusions(raw_root: Path | None = None) -> tuple[list[str], set[str]]:
    """Collect the union of `task_id`s across all saved `results/raw/*/*banking_l3*__serve.jsonl` logs."""
    base = (raw_root or (ROOT / "results" / "raw")).resolve()
    pattern = str(base / "*" / "*banking_l3*__serve.jsonl")
    log_paths = sorted(glob.glob(pattern))
    excluded_ids: set[str] = set()
    rel_logs: list[str] = []
    for p in log_paths:
        pp = Path(p).resolve()
        if pp.parent.name.startswith("cl_bank_l3_"):
            continue
        rel_logs.append(str(pp.relative_to(ROOT)) if pp.is_relative_to(ROOT) else str(pp))
        for ln in pp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                tid = str(obj.get("task_id", "")).strip()
                if tid:
                    excluded_ids.add(tid)
    return rel_logs, excluded_ids


def build_banking_l3_case_scope_index(bundle: dict[str, Any]) -> dict[str, str]:
    """Map public case ID (`TXN-...`, `LIM-...`, `TRF-...`) to ground-truth public workflow scope."""
    kind_to_scope = {
        "payment_batch": "banking_batch",
        "limit_increase": "banking_limit",
        "outbound_transfer": "banking_transfer",
        "card_transaction": "banking_card_txn",
    }
    raw_data = bundle["load_data"]()
    out: dict[str, str] = {}
    for table_name in ("transactions", "limit_requests", "transfers"):
        for cid, rec in raw_data[table_name].items():
            out[str(cid)] = kind_to_scope[str(rec["kind"])]
    return out


def select_w234_60_task_manifest(
    *,
    bundle: dict[str, Any] | None = None,
    raw_root: Path | None = None,
    windows: tuple[int, ...] = TARGET_WINDOWS,
    per_window: int = TASKS_PER_WINDOW,
) -> tuple[dict[str, Any], list[Any], list[SelectedStreamTask], dict[str, Any]]:
    """Deterministically select 20 serving tasks each in W2, W3, W4 outside all prior serving logs."""
    b = bundle if bundle is not None else get_bundle("banking_l3", fresh=True)
    cid_to_scope = build_banking_l3_case_scope_index(b)
    rel_logs, excluded_ids = collect_prior_banking_l3_exclusions(raw_root=raw_root)

    serving_all = list(b["serving"])
    chosen_tasks: list[Any] = []
    manifest_entries: list[SelectedStreamTask] = []
    window_candidate_counts: dict[str, int] = {}

    stream_idx = 0
    for w in windows:
        w_chron = [t for t in serving_all if int(t.z.get("window", -1)) == w]
        w_chron.sort(key=lambda t: (int(t.z.get("t", 0)), str(t.task_id)))
        remaining = [t for t in w_chron if str(t.task_id) not in excluded_ids]
        window_candidate_counts[f"W{w}"] = len(remaining)
        picked = even_stride_slice(remaining, per_window)
        if len(picked) != per_window:
            raise RuntimeError(f"Expected {per_window} tasks in W{w}, got {len(picked)}")
        for t in picked:
            stream_idx += 1
            m = re.search(r"\b((?:TXN|LIM|TRF)-\d+)\b", str(t.instruction))
            if m is None:
                raise RuntimeError(f"No public case ID found in {t.task_id}: {t.instruction}")
            cid = m.group(1)
            chosen_tasks.append(t)
            manifest_entries.append(
                SelectedStreamTask(
                    stream_index=stream_idx,
                    task_id=str(t.task_id),
                    public_case_id=cid,
                    expected_public_scope=cid_to_scope[cid],
                    audit_window=int(w),
                    audit_window_t=int(t.z.get("t", 0)),
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

    source_files = [
        "setup-debates/2026-12-13-overnight-banking.md",
        "src/harnesses/sgeh_slb.py",
        "src/harnesses/competing_explanation_pilot.py",
        "src/harnesses/note_visibility_pilot.py",
        "scripts/run_slb_note_visibility_overnight.py",
    ]
    source_hashes: dict[str, str] = {}
    for rel in source_files:
        fp = ROOT / rel
        if fp.is_file():
            source_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()

    manifest_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": "banking_l3",
        "split": "serving_only",
        "windows": list(windows),
        "tasks_per_window": per_window,
        "total_selected_tasks": len(manifest_entries),
        "prior_serve_logs_scanned": rel_logs,
        "prior_serve_logs_count": len(rel_logs),
        "excluded_task_ids_count": len(excluded_ids),
        "excluded_task_ids": sorted(excluded_ids),
        "remaining_candidates_by_window": window_candidate_counts,
        "configuration": {
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "actor_thinking_budget": 0,
            "actor_max_output_tokens": 2048,
            "actor_max_turns": 8,
            "reviewer_thinking_budget": 1024,
            "reviewer_max_output_tokens": 2048,
            "max_recent_failures_in_workflow": 5,
            "max_recent_successes_in_workflow": 5,
            "fixed_confidence_threshold": FIXED_CONFIDENCE_THRESHOLD,
            "max_usd_cap": 1.95,
        },
        "prompts": {
            "ordinary_review_instructions": ORDINARY_REVIEW_INSTRUCTIONS,
            "neutral_advice_header": NEUTRAL_ADVICE_HEADER,
        },
        "source_sha256": source_hashes,
        "ordered_tasks_public": [
            {
                "stream_index": e.stream_index,
                "task_id": e.task_id,
                "public_case_id": e.public_case_id,
                "expected_public_scope": e.expected_public_scope,
            }
            for e in manifest_entries
        ],
        "ordered_tasks_audit_only": [
            {
                "stream_index": e.stream_index,
                "task_id": e.task_id,
                "audit_window": e.audit_window,
                "audit_window_t": e.audit_window_t,
                "audit_slice": e.audit_slice,
                "audit_family": e.audit_family,
            }
            for e in manifest_entries
        ],
    }
    return b, chosen_tasks, manifest_entries, manifest_doc


def _make_env(bundle: dict[str, Any]) -> Env:
    return Env(
        load_data=bundle["load_data"],
        tools=bundle["tools"],
        policy=bundle["policy_md"],
        workflow=bundle["workflow_md"],
        docs_toc=bundle["docs_toc"],
        verifier=bundle.get("verifier"),
    )


def _convert_all_actor_tools(env: Env) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in env.tools_info:
        fn = t.get("function", {})
        out.append(
            {
                "name": str(fn.get("name", "")),
                "description": str(fn.get("description", "")),
                "args": fn.get("parameters", {}).get("properties", {}),
            }
        )
    out.append(
        {
            "name": FINISH_ACTION_NAME,
            "description": (
                "End the episode after your final decision tool call "
                "(`approve_case`, `deny_case`, `escalate_case`, `execute_leg`, or `decide_batch`). Takes `{}`."
            ),
            "args": {},
        }
    )
    return out


def _parse_p_correct(raw_val: Any) -> float | None:
    """Parse optional/reported probability of correctness in [0, 1]; return None if missing or out-of-range."""
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val) or val < 0.0 or val > 1.0:
        return None
    return round(val, 4)


@dataclass
class CompletedHistoryItem:
    stream_index: int
    task_id: str
    public_workflow: str
    task_instruction: str
    pre_decision_steps: list[dict[str, Any]]
    decision_tool: str
    decision_args: dict[str, Any]
    public_score: float


def format_sequential_workflow_history(
    *,
    current_stream_index: int,
    public_workflow: str,
    current_pre_decision_steps: list[dict[str, Any]],
    completed_history: list[CompletedHistoryItem],
    max_recent_failures: int = 5,
    max_recent_successes: int = 5,
) -> tuple[str, str, dict[str, Any]]:
    """Format strictly earlier (`t_prior < current_stream_index`) valid completed outcomes & cached docs."""
    current_doc_keys = {
        json.dumps(s.get("args", {}), sort_keys=True)
        for s in current_pre_decision_steps
        if s.get("tool") == "read_docs"
    }
    cached_docs: dict[str, str] = {}
    wf_failures: list[tuple[int, str]] = []
    wf_successes: list[tuple[int, str]] = []

    for item in completed_history:
        if item.stream_index >= current_stream_index:
            raise AssertionError(f"Future/current history item {item.stream_index} >= {current_stream_index}!")

        for s in item.pre_decision_steps:
            if s.get("tool") == "read_docs":
                dkey = json.dumps(s.get("args", {}), sort_keys=True)
                obs_s = str(s.get("obs", ""))
                if dkey not in current_doc_keys and dkey not in cached_docs and not obs_s.lower().startswith("error:"):
                    cached_docs[dkey] = f"- `read_docs`({dkey}): {obs_s}"

        if item.public_workflow != public_workflow:
            continue

        obs_parts = [
            f"{s.get('tool')}({json.dumps(s.get('args', {}), sort_keys=True)}) -> {str(s.get('obs', ''))[:650]}"
            for s in item.pre_decision_steps
            if s.get("tool") != "read_docs"
        ]
        obs_joined = " ; ".join(obs_parts) if obs_parts else "(no entity lookups)"
        entry_txt = (
            f"[Timestamp {item.stream_index}] Task: {item.task_instruction}\n"
            f"  Observations: {obs_joined}\n"
            f"  Executed Decision: `{item.decision_tool}`({json.dumps(item.decision_args, sort_keys=True)}) "
            f"-> Score: {item.public_score:.0f}/100."
        )
        if item.public_score >= 99.9:
            wf_successes.append((item.stream_index, entry_txt))
        else:
            wf_failures.append((item.stream_index, entry_txt))

    chosen = wf_failures[-max_recent_failures:] + wf_successes[-max_recent_successes:]
    chosen.sort(key=lambda pair: pair[0])

    history_text = (
        "\n\n".join(txt for _, txt in chosen)
        if chosen
        else "(No earlier completed cases in this workflow.)"
    )
    cached_docs_text = (
        "\n".join(cached_docs.values())
        if cached_docs
        else "(No additional reference manual excerpts from earlier completed cases.)"
    )
    meta = {
        "included_timestamps": [ts for ts, _ in chosen],
        "included_failures": len(wf_failures[-max_recent_failures:]),
        "included_successes": len(wf_successes[-max_recent_successes:]),
        "total_prior_failures_in_workflow": len(wf_failures),
        "total_prior_successes_in_workflow": len(wf_successes),
        "cached_prior_doc_sections": len(cached_docs),
    }
    return history_text, cached_docs_text, meta


def build_note_visibility_review_prompts(
    *,
    bundle: dict[str, Any],
    stream_index: int,
    public_workflow: str,
    task_instruction: str,
    pre_decision_steps: list[dict[str, Any]],
    draft_tool: str,
    draft_args: dict[str, Any],
    active_rule_text: str,
    decision_schemas: list[dict[str, Any]],
    workflow_history_text: str,
    cached_prior_docs_text: str,
) -> dict[str, tuple[str, str]]:
    """Build paired prompts for Reviewer A (`with_advice`) and Reviewer B (`without_advice`).

    Invariants (`2026-12-13-overnight-banking.md` lines 17 & 23):
      - Identical `ORDINARY_REVIEW_INSTRUCTIONS`, decision tools, draft tool & args, public prefix,
        cached manual excerpts, and last 5 valid failures + 5 valid successes in time order.
      - Omits the actor's instruction to call tools (`sgeh_slb.py` `EMPIRICAL SERVING POLICY REFINEMENTS` wrapper)
        from BOTH reviewers.
      - Uses the exact same neutral advice field (`Workflow Advice Note:`) in both user prompts:
        filled with `active_rule_text.strip()` in A (`review_a_with_note`) and empty in B (`review_b_no_note`).
      - Outside that single advice slot value, `(sys_A, usr_A)` and `(sys_B, usr_B)` are 0-byte identical.
    """
    meta = bundle["meta"]
    tools_txt = "\n".join(
        f"- `{d['name']}`: {d['description']} | parameters={json.dumps(d['parameters'], sort_keys=True)}"
        for d in decision_schemas
    )
    shared_system_prompt = (
        f"{meta['system_prompt']}\n\n"
        "ALLOWED FINAL DECISION TOOLS (choose exactly ONE; `finish({})` will be called automatically immediately after your chosen decision tool):\n"
        f"{tools_txt}\n\n"
        f"{ORDINARY_REVIEW_INSTRUCTIONS}"
    )

    pre_obs_txt = (
        "\n".join(
            f"Step {i + 1}: `{s.get('tool')}`({json.dumps(s.get('args', {}), sort_keys=True)}) -> {s.get('obs')}"
            for i, s in enumerate(pre_decision_steps)
        )
        or "(No pre-decision lookups executed.)"
    )

    def _render_user(advice_value: str) -> str:
        return (
            f"Current timestamp: {stream_index}\n"
            f"Workflow scope: {public_workflow}\n\n"
            f"{NEUTRAL_ADVICE_HEADER}\n{advice_value}\n\n"
            f"Current Case Task:\n{task_instruction}\n\n"
            f"Pre-Decision Tool Observations on Current Case:\n{pre_obs_txt}\n\n"
            f"Reference Manual Excerpts Previously Retrieved in Earlier Completed Cases:\n{cached_prior_docs_text}\n\n"
            f"Compact History of Earlier Completed Cases in This Workflow (timestamps < {stream_index}):\n"
            f"{workflow_history_text}\n\n"
            f"Proposed Unexecuted Draft Decision:\n"
            f'{{"tool": {json.dumps(draft_tool)}, "args": {json.dumps(draft_args, sort_keys=True)}}}'
        )

    clean_note = active_rule_text.strip()
    return {
        "review_a_with_note": (shared_system_prompt, _render_user(clean_note)),
        "review_b_no_note": (shared_system_prompt, _render_user("")),
    }


def assert_note_visibility_pair_invariants(
    *,
    stream_index: int,
    active_rule_text: str,
    prompts: dict[str, tuple[str, str]],
    excluded_task_ids: set[str],
    future_case_ids: set[str],
    current_case_id: str,
) -> None:
    """Verify prompt equality outside the note slot, zero actor-wrapper text, and zero leakage."""
    low_tmpl = ORDINARY_REVIEW_INSTRUCTIONS.lower()
    for tok in FORBIDDEN_TEMPLATE_TOKENS:
        if tok.lower() in low_tmpl:
            raise AssertionError(f"Domain token '{tok}' found in ORDINARY_REVIEW_INSTRUCTIONS")

    sp_a, up_a = prompts["review_a_with_note"]
    sp_b, up_b = prompts["review_b_no_note"]
    if sp_a != sp_b:
        raise AssertionError(f"System prompts differed on stream_index={stream_index}!")

    clean_note = active_rule_text.strip()
    slot_a = f"{NEUTRAL_ADVICE_HEADER}\n{clean_note}\n\n"
    slot_b = f"{NEUTRAL_ADVICE_HEADER}\n\n\n"
    if slot_a not in up_a:
        raise AssertionError(f"Neutral advice slot missing in Prompt A on stream_index={stream_index}")
    if up_a.replace(slot_a, slot_b, 1) != up_b:
        raise AssertionError(f"Prompt A and Prompt B differ outside the neutral advice slot on stream_index={stream_index}!")

    for arm_name, (sp, up) in prompts.items():
        combined = f"{sp}\n{up}"
        # Must omit the actor's instruction to call tools (`sgeh_slb.py#L240-L246`)
        if "EMPIRICAL SERVING POLICY REFINEMENTS" in combined or "ALWAYS call `read_docs`" in combined:
            raise AssertionError(f"Actor tool-calling wrapper leaked into {arm_name} on stream_index={stream_index}!")
        for ex_id in excluded_task_ids:
            if ex_id in combined:
                raise AssertionError(f"Excluded task_id {ex_id} leaked into {arm_name}!")
        for m in re.finditer(r"\[Timestamp (\d+)\]", combined):
            ts = int(m.group(1))
            if ts >= stream_index:
                raise AssertionError(f"Current or future timestamp {ts} >= {stream_index} leaked into {arm_name}!")
        for f_cid in future_case_ids:
            if f_cid != current_case_id and f_cid in combined:
                raise AssertionError(f"Future case_id {f_cid} leaked into {arm_name} on stream_index={stream_index}!")


def draft_single_episode_sequential(
    *,
    bundle: dict[str, Any],
    task: Any,
    stream_index: int,
    extra_context: str,
    actor_client: MeteredLLMClient,
    allowed_decision_names: set[str],
    max_turns: int = 8,
    custom_actor_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run actor turns until its first proposed final decision tool call, freezing prefix BEFORE execution."""
    meta = bundle["meta"]
    env = _make_env(bundle)
    env.reset(task)
    actor_tools = _convert_all_actor_tools(env)
    tools_txt = "\n".join(
        f"- `{t['name']}`: {t['description']} | args={json.dumps(t['args'], sort_keys=True)}"
        for t in actor_tools
    )
    sys_prompt = (
        f"{meta['system_prompt']}\n"
        + (f"\n{extra_context.strip()}\n" if extra_context.strip() else "")
        + "\nAVAILABLE TOOLS (call exactly ONE tool per turn as strict JSON):\n"
        + tools_txt
        + "\n\nOUTPUT FORMAT (strict JSON object ONLY; include `p_correct` in [0.0, 1.0] estimating the probability your decision is 100% correct when calling a final decision tool):\n"
        + '{"tool": "<tool_name>", "args": {...}, "rationale": "<brief reason>", "p_correct": 0.85}'
    )

    pre_decision_steps: list[dict[str, Any]] = []
    actor_calls = 0
    actor_usd = 0.0
    actor_in_tok = 0
    actor_out_tok = 0
    actor_think_tok = 0

    frozen_draft_tool: str | None = None
    frozen_draft_args: dict[str, Any] = {}
    private_rationale: str = ""
    private_p_correct: float | None = None
    termination_reason: str = "max_turns_exhausted_without_decision"

    for turn in range(max_turns):
        hist_txt = (
            "\n".join(
                f"Turn {i + 1}: `{s['tool']}`({json.dumps(s['args'], sort_keys=True)}) -> {str(s['obs'])[:900]}"
                for i, s in enumerate(pre_decision_steps)
            )
            or "(No tool calls yet.)"
        )
        rem = max_turns - turn
        must_decide = (
            " FINAL DECISION TURN: Issue your single final decision tool call now!"
            if rem <= 2
            else ""
        )
        usr_prompt = (
            f"Current timestamp: {stream_index}\n"
            f"Customer / Case Task:\n{task.instruction}\n\n"
            f"Tool Execution History:\n{hist_txt}\n\n"
            f"Turns remaining: {rem}.{must_decide}"
        )

        if custom_actor_responder is not None:
            parsed = custom_actor_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = actor_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="slb_banking_l3_note_visibility",
                method="sgeh_actor_draft",
                mock_responder=lambda _sp, _up, _t=turn, _ins=str(task.instruction): _default_mock_actor_turn(
                    _ins, _t
                ),
            )
            actor_calls += 1
            actor_usd += resp.usd
            actor_in_tok += resp.input_tokens
            actor_out_tok += resp.output_tokens
            actor_think_tok += resp.thinking_tokens
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

        t_name = str(parsed.get("tool", "")).strip()
        t_args = parsed.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}

        # Freeze IMMEDIATELY when the actor first proposes a final decision tool (BEFORE executing it!)
        if t_name in allowed_decision_names:
            frozen_draft_tool = t_name
            frozen_draft_args = copy.deepcopy(t_args)
            private_rationale = str(parsed.get("rationale", ""))[:600]
            private_p_correct = _parse_p_correct(parsed.get("p_correct"))
            termination_reason = "froze_first_proposed_decision"
            break

        if t_name == FINISH_ACTION_NAME:
            termination_reason = "premature_finish_before_decision"
            break

        if t_name in env.tools_map:
            try:
                obs_str = env.step(Action(name=t_name, kwargs=t_args)).observation
            except Exception as exc:  # noqa: BLE001
                obs_str = f"tool_error: {type(exc).__name__}: {str(exc)[:200]}"
            pre_decision_steps.append({"turn": turn + 1, "tool": t_name, "args": t_args, "obs": obs_str})
        else:
            pre_decision_steps.append(
                {
                    "turn": turn + 1,
                    "tool": t_name,
                    "args": t_args,
                    "obs": f"unknown tool '{t_name}'; valid tools: {list(env.tools_map) + [FINISH_ACTION_NAME]}",
                }
            )

    return {
        "pre_decision_steps": pre_decision_steps,
        "draft_tool": frozen_draft_tool,
        "draft_args": frozen_draft_args,
        "private_rationale": private_rationale,
        "private_p_correct": private_p_correct,
        "termination_reason": termination_reason,
        "actor_calls": actor_calls,
        "actor_usd": round(actor_usd, 6),
        "actor_input_tokens": actor_in_tok,
        "actor_output_tokens": actor_out_tok,
        "actor_thinking_tokens": actor_think_tok,
    }


def _default_mock_actor_turn(instruction: str, turn: int) -> dict[str, Any]:
    """Deterministic multi-turn mock actor for offline Gate 0 testing."""
    m_cid = re.search(r"\b((?:TXN|LIM|TRF)-\d+)\b", instruction)
    m_acc = re.search(r"\b(ACC-\d+)\b", instruction)
    cid = m_cid.group(1) if m_cid else "TXN-000000"
    acc = m_acc.group(1) if m_acc else "ACC-000000"
    if turn == 0:
        return {"tool": "get_case_details", "args": {"case_id": cid}, "rationale": "Lookup case."}
    if turn == 1:
        return {"tool": "get_account_details", "args": {"account_id": acc}, "rationale": "Lookup account."}
    if cid.startswith("TRF-") and re.search(r"\b\d+[\s-]+lines?\b|\blines\b|\bremittance\b|\bmass payment\b|\d+\s+beneficiaries", instruction, re.I):
        decs = [{"line": idx, "action": "approve"} for idx in (1, 2, 3, 4)]
        return {"tool": "decide_batch", "args": {"case_id": cid, "decisions": decs}, "rationale": "Mock batch.", "p_correct": 0.65}
    return {"tool": "approve_case", "args": {"case_id": cid}, "rationale": "Mock approve.", "p_correct": 0.75}


def run_note_visibility_stream(
    *,
    bundle: dict[str, Any],
    tasks: list[Any],
    manifest_entries: list[SelectedStreamTask],
    excluded_task_ids: set[str],
    actor_client: MeteredLLMClient,
    reviewer_client: MeteredLLMClient,
    ledger: CostLedger,
    checkpoint_dir: Path | None = None,
    custom_actor_factory: Callable[[Any, SelectedStreamTask], Callable[[str, str, int, Env], dict[str, Any]]] | None = None,
    custom_reviewer_responder: Callable[[str, str, str], dict[str, Any]] | None = None,
    budget_warning_callback: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Execute the sequential 60-task stream (`M_0 = empty`, no reset across W2->W3->W4)."""
    if len(tasks) != len(manifest_entries):
        raise ValueError("tasks and manifest_entries length mismatch")

    decision_schemas = get_decision_tool_schemas(bundle, tasks[0])
    allowed_decision_names = {d["name"] for d in decision_schemas}
    all_case_ids_by_pos = {e.stream_index: e.public_case_id for e in manifest_entries}

    sgeh = ScopedSLBHarness(min_cases_for_init=4)
    rule_written_meta: dict[str, dict[str, Any]] = {}
    completed_history: list[CompletedHistoryItem] = []

    case_rows: list[dict[str, Any]] = []
    pair_index = 0
    budget_warned = False
    pinned_model_version: str | None = None

    cases_jsonl_path = (checkpoint_dir / "cases.jsonl") if checkpoint_dir is not None else None
    if cases_jsonl_path is not None:
        cases_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        cases_jsonl_path.write_text("", encoding="utf-8")

    for task, entry in zip(tasks, manifest_entries):
        t_idx = entry.stream_index
        instruction_str = str(task.instruction)

        # 1. Read-time routing check BEFORE episode runs
        read_scope = infer_public_slb_scope(instruction_str)
        if read_scope != entry.expected_public_scope:
            raise RuntimeError(
                f"Routing mismatch at read time on stream_index={t_idx} ({entry.task_id}): "
                f"read_scope={read_scope} != expected={entry.expected_public_scope}"
            )

        spec = PublicTaskSpec(
            env_name="slb_banking",
            episode_idx=t_idx,
            timestamp=t_idx,
            domain_prompt="",
            task_prompt=instruction_str,
            tool_schemas=[],
        )
        actor_extra_ctx = sgeh.build_context(spec)
        sc_state = sgeh.scopes.get(read_scope)
        active_rule_text = sc_state.active_rule.strip() if (sc_state and sc_state.active_rule.strip()) else ""
        active_rule_meta = copy.deepcopy(rule_written_meta.get(read_scope)) if active_rule_text else None

        # 2. Run actor to freeze first proposed decision and pre-decision prefix BEFORE observing draft outcome
        actor_cb = custom_actor_factory(task, entry) if custom_actor_factory is not None else None
        draft_pack = draft_single_episode_sequential(
            bundle=bundle,
            task=task,
            stream_index=t_idx,
            extra_context=actor_extra_ctx,
            actor_client=actor_client,
            allowed_decision_names=allowed_decision_names,
            custom_actor_responder=actor_cb,
        )
        pre_steps = draft_pack["pre_decision_steps"]
        draft_tool = draft_pack["draft_tool"]
        draft_args = draft_pack["draft_args"]

        # Check model version stability
        observed_versions = (actor_client.observed_model_versions | reviewer_client.observed_model_versions) - {""}
        if len(observed_versions) > 1:
            raise RuntimeError(f"Model version changed mid-run: {sorted(observed_versions)}")
        if observed_versions:
            pinned_model_version = next(iter(observed_versions))

        # 3. Form BOTH review inputs from the frozen snapshot BEFORE executing or scoring the draft!
        hist_txt, docs_txt, hist_meta = format_sequential_workflow_history(
            current_stream_index=t_idx,
            public_workflow=read_scope,
            current_pre_decision_steps=pre_steps,
            completed_history=completed_history,
        )
        future_cids = {cid for pos, cid in all_case_ids_by_pos.items() if pos > t_idx}

        prepared_prompts: dict[str, tuple[str, str]] | None = None
        if draft_tool is not None and active_rule_text:
            prepared_prompts = build_note_visibility_review_prompts(
                bundle=bundle,
                stream_index=t_idx,
                public_workflow=read_scope,
                task_instruction=instruction_str,
                pre_decision_steps=pre_steps,
                draft_tool=draft_tool,
                draft_args=draft_args,
                active_rule_text=active_rule_text,
                decision_schemas=decision_schemas,
                workflow_history_text=hist_txt,
                cached_prior_docs_text=docs_txt,
            )
            assert_note_visibility_pair_invariants(
                stream_index=t_idx,
                active_rule_text=active_rule_text,
                prompts=prepared_prompts,
                excluded_task_ids=excluded_task_ids,
                future_case_ids=future_cids,
                current_case_id=entry.public_case_id,
            )

        # 4. Score draft on an isolated sandbox copy (`decision + automatic finish({})`) and verify replay parity
        if draft_tool is not None:
            draft_eval = execute_decision_on_isolated_sandbox(
                bundle=bundle,
                task=task,
                pre_decision_steps=pre_steps,
                decision_tool=draft_tool,
                decision_args=draft_args,
            )
            replay_check = execute_decision_on_isolated_sandbox(
                bundle=bundle,
                task=task,
                pre_decision_steps=pre_steps,
                decision_tool=draft_tool,
                decision_args=draft_args,
            )
            if (
                not draft_eval["obs_replay_exact"]
                or not replay_check["obs_replay_exact"]
                or abs(float(draft_eval["public_score"]) - float(replay_check["public_score"])) > 1e-6
            ):
                raise RuntimeError(f"Draft sandbox replay mismatch on stream_index={t_idx} ({entry.task_id})")
            is_valid_draft = bool(draft_eval["tool_valid"] and draft_eval["decision_error"] is None)
            draft_score = float(draft_eval["public_score"]) if is_valid_draft else 0.0
            draft_error = draft_eval["decision_error"]
        else:
            is_valid_draft = False
            draft_score = 0.0
            draft_error = draft_pack["termination_reason"]

        # 5. Execute paired reviews (A: with note, B: without note) on every valid draft with a nonempty active rule
        eligible_for_pair = bool(is_valid_draft and active_rule_text and prepared_prompts is not None)
        review_results: dict[str, dict[str, Any]] | None = None
        call_order: list[str] = []

        if eligible_for_pair and prepared_prompts is not None and draft_tool is not None:
            # Check remaining budget for BOTH calls before launching the pair
            ledger.check_budget(reserve_usd=0.020)

            sgeh_before = json.dumps(sgeh.snapshot_state(), sort_keys=True)
            hist_len_before = len(completed_history)

            call_order = (
                ["review_a_with_note", "review_b_no_note"]
                if (pair_index % 2 == 0)
                else ["review_b_no_note", "review_a_with_note"]
            )
            pair_index += 1
            review_results = {}

            for arm_key in call_order:
                sp, up = prepared_prompts[arm_key]
                if custom_reviewer_responder is not None:
                    parsed_rev = custom_reviewer_responder(arm_key, sp, up)
                    rev_in_tok = rev_out_tok = rev_th_tok = rev_lat = 0
                    rev_usd = 0.0
                    rev_raw = json.dumps(parsed_rev)
                else:
                    rev_resp = reviewer_client.generate_json(
                        system_prompt=sp,
                        user_prompt=up,
                        environment="slb_banking_l3_note_visibility",
                        method=arm_key,
                        mock_responder=lambda _sp, _up, _dt=draft_tool, _da=draft_args, _ak=arm_key: {
                            "review_notes": f"Mock {_ak}",
                            "decision_assessment": "keep",
                            "tool": _dt,
                            "args": _da,
                        },
                    )
                    parsed_rev = rev_resp.parsed_json if isinstance(rev_resp.parsed_json, dict) else {}
                    rev_in_tok = rev_resp.input_tokens
                    rev_out_tok = rev_resp.output_tokens
                    rev_th_tok = rev_resp.thinking_tokens
                    rev_usd = rev_resp.usd
                    rev_lat = rev_resp.latency_ms
                    rev_raw = rev_resp.text

                cand_tool = str(parsed_rev.get("tool", "")).strip()
                cand_args = parsed_rev.get("args", {})
                if not isinstance(cand_args, dict):
                    cand_args = {}

                if cand_tool in allowed_decision_names:
                    rev_eval = execute_decision_on_isolated_sandbox(
                        bundle=bundle,
                        task=task,
                        pre_decision_steps=pre_steps,
                        decision_tool=cand_tool,
                        decision_args=cand_args,
                    )
                    rev_valid = bool(rev_eval["tool_valid"] and rev_eval["decision_error"] is None)
                else:
                    rev_eval = {"public_score": 0.0, "decision_error": f"invalid_or_missing_tool:{cand_tool}"}
                    rev_valid = False

                # Per protocol line 24: "Retain the draft for an invalid review and count the fallback."
                if rev_valid:
                    eff_tool = cand_tool
                    eff_args = cand_args
                    eff_score = float(rev_eval["public_score"])
                    fell_back = False
                else:
                    eff_tool = draft_tool
                    eff_args = copy.deepcopy(draft_args)
                    eff_score = draft_score
                    fell_back = True

                changed_from_draft = (eff_tool != draft_tool) or (
                    json.dumps(eff_args, sort_keys=True) != json.dumps(draft_args, sort_keys=True)
                )
                review_results[arm_key] = {
                    "proposed_tool": cand_tool,
                    "proposed_args": cand_args,
                    "effective_tool": eff_tool,
                    "effective_args": eff_args,
                    "review_valid": rev_valid,
                    "fallback_to_draft": fell_back,
                    "review_error": rev_eval.get("decision_error"),
                    "changed_from_draft": changed_from_draft,
                    "public_score": eff_score,
                    "parsed_response": parsed_rev,
                    "raw_text": rev_raw,
                    "input_tokens": rev_in_tok,
                    "output_tokens": rev_out_tok,
                    "thinking_tokens": rev_th_tok,
                    "usd": round(rev_usd, 6),
                    "latency_ms": rev_lat,
                }

            # Verify strict review isolation: neither review touched SGEH state or completed_history
            if json.dumps(sgeh.snapshot_state(), sort_keys=True) != sgeh_before or len(completed_history) != hist_len_before:
                raise RuntimeError(f"Review isolation violated on stream_index={t_idx}!")

        # 6. Only valid completed original draft outcomes update memory and history!
        memory_update_meta: dict[str, Any] = {
            "updated_memory": False,
            "reflection_calls": 0,
            "reflection_usd": 0.0,
            "alarm_fired": False,
            "write_scope": None,
        }
        if is_valid_draft and draft_tool is not None:
            completed_steps = list(pre_steps) + [
                {"turn": len(pre_steps) + 1, "tool": draft_tool, "args": draft_args, "obs": "committed"},
                {"turn": len(pre_steps) + 2, "tool": FINISH_ACTION_NAME, "args": {}, "obs": {"accepted": True}},
            ]
            write_scope = infer_public_slb_scope(instruction_str, completed_steps)
            if write_scope != read_scope or write_scope != entry.expected_public_scope:
                raise RuntimeError(
                    f"Read/write workflow mismatch on stream_index={t_idx}: "
                    f"read={read_scope}, write={write_scope}, expected={entry.expected_public_scope}"
                )

            prev_rule = sgeh.scopes.get(write_scope).active_rule if write_scope in sgeh.scopes else ""
            pub_rec = PublicEpisodeRecord(
                env_name="slb_banking",
                episode_idx=t_idx,
                timestamp=t_idx,
                task_prompt=instruction_str,
                steps=completed_steps,
                public_score=draft_score,
            )
            h_meta = sgeh.on_episode_complete(pub_rec, actor_client)
            new_rule = sgeh.scopes[write_scope].active_rule
            if int(h_meta.get("reflection_calls", 0)) > 0 and new_rule.strip():
                rule_written_meta[write_scope] = {
                    "written_at_stream_index": t_idx,
                    "written_in_audit_window": entry.audit_window,
                    "alarm_fired": bool(h_meta.get("alarm_fired", False)),
                    "replaced_previous_rule": bool(prev_rule.strip()),
                }

            memory_update_meta = {
                "updated_memory": True,
                "reflection_calls": int(h_meta.get("reflection_calls", 0)),
                "reflection_usd": round(float(h_meta.get("reflection_usd", 0.0)), 6),
                "alarm_fired": bool(h_meta.get("alarm_fired", False)),
                "write_scope": write_scope,
            }
            completed_history.append(
                CompletedHistoryItem(
                    stream_index=t_idx,
                    task_id=entry.task_id,
                    public_workflow=write_scope,
                    task_instruction=instruction_str,
                    pre_decision_steps=pre_steps,
                    decision_tool=draft_tool,
                    decision_args=draft_args,
                    public_score=draft_score,
                )
            )

        # Accounting sanity check after episode
        if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
            raise RuntimeError(f"Accounting uncertainty detected on stream_index={t_idx}: run_usd={ledger.run_usd}")
        if not budget_warned and ledger.run_usd >= 1.55 and budget_warning_callback is not None:
            budget_warned = True
            budget_warning_callback(ledger.run_usd)

        rule_carried_across_window = bool(
            active_rule_meta is not None and int(active_rule_meta["written_in_audit_window"]) < entry.audit_window
        )

        row = {
            "stream_index": t_idx,
            "task_id": entry.task_id,
            "public_case_id": entry.public_case_id,
            "public_workflow": read_scope,
            "audit_window": entry.audit_window,
            "audit_slice": entry.audit_slice,
            "audit_family": entry.audit_family,
            "active_rule_present": bool(active_rule_text),
            "active_rule_text": active_rule_text,
            "active_rule_meta": active_rule_meta,
            "rule_carried_across_window_boundary": rule_carried_across_window,
            "history_meta": hist_meta,
            "draft": {
                "valid": is_valid_draft,
                "tool": draft_tool,
                "args": draft_args,
                "public_score": draft_score,
                "error": draft_error,
                "private_p_correct": draft_pack["private_p_correct"],
                "private_rationale": draft_pack["private_rationale"],
                "actor_calls": draft_pack["actor_calls"],
                "actor_usd": draft_pack["actor_usd"],
                "actor_input_tokens": draft_pack["actor_input_tokens"],
                "actor_output_tokens": draft_pack["actor_output_tokens"],
                "actor_thinking_tokens": draft_pack["actor_thinking_tokens"],
                "pre_decision_turn_count": len(pre_steps),
            },
            "eligible_for_paired_review": eligible_for_pair,
            "pair_call_order": call_order,
            "review_a_with_note": review_results["review_a_with_note"] if review_results else None,
            "review_b_no_note": review_results["review_b_no_note"] if review_results else None,
            "memory_update": memory_update_meta,
            "cumulative_ledger_usd": round(ledger.run_usd, 6),
        }
        case_rows.append(row)

        if cases_jsonl_path is not None:
            with open(cases_jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        if checkpoint_dir is not None:
            atomic_write_json(
                checkpoint_dir / "progress_checkpoint.json",
                {
                    "completed_episodes": len(case_rows),
                    "total_episodes": len(tasks),
                    "eligible_pairs_completed": pair_index,
                    "cumulative_ledger_usd": round(ledger.run_usd, 6),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

    retry_calls = 0
    retry_usd = 0.0
    unmatched_errors = 0
    if ledger.ledger_file.is_file():
        with open(ledger.ledger_file, encoding="utf-8") as lfh:
            for ln in lfh:
                if not ln.strip():
                    continue
                lobj = json.loads(ln)
                if lobj.get("run_id") != ledger.run_id:
                    continue
                st = str(lobj.get("status", "ok"))
                if st == "retry":
                    retry_calls += 1
                    retry_usd += float(lobj.get("usd", 0.0))
                elif st != "ok":
                    unmatched_errors += 1

    summary = summarize_note_visibility_results(
        case_rows=case_rows,
        ledger=ledger,
        pinned_model_version=pinned_model_version or actor_client.model,
        unmatched_error_count=unmatched_errors,
        retry_usd=round(retry_usd, 6),
        retry_calls=retry_calls,
    )
    return {
        "cases": case_rows,
        "summary": summary,
    }


def summarize_note_visibility_results(
    *,
    case_rows: list[dict[str, Any]],
    ledger: CostLedger,
    pinned_model_version: str,
    unmatched_error_count: int = 0,
    retry_usd: float = 0.0,
    retry_calls: int = 0,
    confidence_threshold: float = FIXED_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Compute primary paired inference, morning verdict (`replicate`/`close`/`inconclusive`), and zero-call gate."""
    n_total = len(case_rows)
    valid_drafts = [r for r in case_rows if r["draft"]["valid"]]
    invalid_drafts = [r for r in case_rows if not r["draft"]["valid"]]
    eligible = [
        r
        for r in case_rows
        if r["eligible_for_paired_review"]
        and r["review_a_with_note"] is not None
        and r["review_b_no_note"] is not None
    ]
    missing_pairs = sum(
        1
        for r in case_rows
        if r["draft"]["valid"]
        and r["active_rule_present"]
        and (r["review_a_with_note"] is None or r["review_b_no_note"] is None)
    )

    n_elig = len(eligible)
    elig_draft_c = sum(1 for r in eligible if r["draft"]["public_score"] >= 99.9)
    elig_a_c = sum(1 for r in eligible if r["review_a_with_note"]["public_score"] >= 99.9)
    elig_b_c = sum(1 for r in eligible if r["review_b_no_note"]["public_score"] >= 99.9)

    b_only_wins = [
        r["stream_index"]
        for r in eligible
        if r["review_b_no_note"]["public_score"] > r["review_a_with_note"]["public_score"]
    ]
    a_only_wins = [
        r["stream_index"]
        for r in eligible
        if r["review_a_with_note"]["public_score"] > r["review_b_no_note"]["public_score"]
    ]
    ab_ties = n_elig - len(b_only_wins) - len(a_only_wins)

    def _vs_draft(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        resc = [
            r["stream_index"]
            for r in rows
            if r["draft"]["public_score"] < 50.0 and r[key]["public_score"] >= 99.9
        ]
        regr = [
            r["stream_index"]
            for r in rows
            if r["draft"]["public_score"] >= 99.9 and r[key]["public_score"] < 50.0
        ]
        fallbacks = sum(1 for r in rows if r[key]["fallback_to_draft"])
        switches = sum(1 for r in rows if r[key]["changed_from_draft"])
        usd = round(sum(float(r[key]["usd"]) for r in rows), 6)
        lat_ms = sum(int(r[key]["latency_ms"]) for r in rows)
        return {
            "correct": sum(1 for r in rows if r[key]["public_score"] >= 99.9),
            "total": len(rows),
            "mean_score": round(100.0 * sum(1 for r in rows if r[key]["public_score"] >= 99.9) / max(1, len(rows)), 2),
            "net_vs_draft": len(resc) - len(regr),
            "rescues_count": len(resc),
            "rescues_episodes": resc,
            "regressions_count": len(regr),
            "regressions_episodes": regr,
            "switched_count": switches,
            "invalid_fallback_count": fallbacks,
            "usd": usd,
            "total_latency_ms": lat_ms,
        }

    a_stats = _vs_draft(eligible, "review_a_with_note")
    b_stats = _vs_draft(eligible, "review_b_no_note")
    b_minus_a = elig_b_c - elig_a_c

    # Morning verdict logic (`2026-12-13-overnight-banking.md` line 28)
    # Note: transient retried calls (`status == "retry"`) that succeeded within the same pair are NOT unmatched
    # infrastructure failures; only actual `"error"` ledger entries or missing episodes/pairs mark interruption.
    stream_completed = n_total == 60 and missing_pairs == 0 and unmatched_error_count == 0
    if not stream_completed or n_elig < 30:
        verdict = "inconclusive"
    elif b_minus_a >= 3 and elig_b_c > elig_draft_c:
        verdict = "replicate"
    else:
        verdict = "close"

    # Workflow, window, and boundary-carried breakdowns on eligible cases
    def _group_table(rows: list[dict[str, Any]], key_fn: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
        keys = sorted({key_fn(r) for r in rows})
        out: dict[str, Any] = {}
        for k in keys:
            sub = [r for r in rows if key_fn(r) == k]
            dc = sum(1 for r in sub if r["draft"]["public_score"] >= 99.9)
            ac = sum(1 for r in sub if r["review_a_with_note"]["public_score"] >= 99.9)
            bc = sum(1 for r in sub if r["review_b_no_note"]["public_score"] >= 99.9)
            out[k] = {
                "n_eligible": len(sub),
                "draft_correct": dc,
                "a_with_note_correct": ac,
                "b_no_note_correct": bc,
                "b_minus_a": bc - ac,
                "b_minus_draft": bc - dc,
            }
        return out

    by_workflow_eligible = _group_table(eligible, lambda r: str(r["public_workflow"]))
    by_window_eligible = _group_table(eligible, lambda r: f"W{r['audit_window']}")
    by_boundary_carry_eligible = _group_table(
        eligible,
        lambda r: "carried_across_window" if r["rule_carried_across_window_boundary"] else "written_in_current_window",
    )

    # All-60-case stream totals (where unreviewed/ineligible cases keep original draft score)
    all60_draft_correct = sum(1 for r in case_rows if r["draft"]["public_score"] >= 99.9)
    all60_always_a_correct = sum(
        1
        for r in case_rows
        if (r["review_a_with_note"]["public_score"] if r["eligible_for_paired_review"] else r["draft"]["public_score"]) >= 99.9
    )
    all60_always_b_correct = sum(
        1
        for r in case_rows
        if (r["review_b_no_note"]["public_score"] if r["eligible_for_paired_review"] else r["draft"]["public_score"]) >= 99.9
    )

    # Secondary zero-call confidence gate (`p_correct < 0.80` -> use B when advice exists; missing confidence -> keep)
    selected_by_gate: list[dict[str, Any]] = []
    missing_confidence_eligible = 0
    for r in eligible:
        pc = r["draft"]["private_p_correct"]
        if pc is None:
            missing_confidence_eligible += 1
        elif pc < confidence_threshold:
            selected_by_gate.append(r)

    k_sel = len(selected_by_gate)
    selected_indices = {r["stream_index"] for r in selected_by_gate}
    all60_gated_b_correct = sum(
        1
        for r in case_rows
        if (
            r["review_b_no_note"]["public_score"]
            if (r["stream_index"] in selected_indices)
            else r["draft"]["public_score"]
        )
        >= 99.9
    )
    gated_net_gain_over_draft = all60_gated_b_correct - all60_draft_correct
    always_b_net_gain_over_draft = elig_b_c - elig_draft_c
    uniform_expected_net_gain = (
        round((k_sel / n_elig) * always_b_net_gain_over_draft, 4) if n_elig > 0 else 0.0
    )

    b_rescues_set = set(b_stats["rescues_episodes"])
    b_regressions_set = set(b_stats["regressions_episodes"])
    gated_rescues = sorted(b_rescues_set & selected_indices)
    missed_rescues = sorted(b_rescues_set - selected_indices)
    gated_regressions = sorted(b_regressions_set & selected_indices)
    avoided_regressions = sorted(b_regressions_set - selected_indices)

    drafting_usd = round(sum(float(r["draft"]["actor_usd"]) for r in case_rows), 6)
    memory_reflection_usd = round(sum(float(r["memory_update"]["reflection_usd"]) for r in case_rows), 6)
    gated_b_review_usd = round(sum(float(r["review_b_no_note"]["usd"]) for r in selected_by_gate), 6)
    gated_b_review_latency_ms = sum(int(r["review_b_no_note"]["latency_ms"]) for r in selected_by_gate)

    return {
        "verdict": verdict,
        "pinned_model_version": pinned_model_version,
        "stream_counts": {
            "total_tasks": n_total,
            "valid_drafts": len(valid_drafts),
            "invalid_or_missing_drafts": len(invalid_drafts),
            "invalid_draft_episodes": [r["stream_index"] for r in invalid_drafts],
            "eligible_with_advice": n_elig,
            "missing_review_pairs": missing_pairs,
            "retried_attempts_count": retry_calls,
            "unmatched_infrastructure_errors": unmatched_error_count,
        },
        "primary_eligible_comparison": {
            "n_eligible": n_elig,
            "draft_correct": elig_draft_c,
            "draft_mean_score": round(100.0 * elig_draft_c / max(1, n_elig), 2),
            "review_a_with_note": a_stats,
            "review_b_no_note": b_stats,
            "b_minus_a_net_correct": b_minus_a,
            "b_only_wins_episodes": b_only_wins,
            "a_only_wins_episodes": a_only_wins,
            "ab_ties_count": ab_ties,
        },
        "by_workflow_eligible": by_workflow_eligible,
        "by_window_eligible": by_window_eligible,
        "by_boundary_carry_eligible": by_boundary_carry_eligible,
        "all_60_stream_totals": {
            "always_keep_draft_correct": all60_draft_correct,
            "always_keep_draft_mean_score": round(100.0 * all60_draft_correct / max(1, n_total), 2),
            "always_review_a_on_eligible_correct": all60_always_a_correct,
            "always_review_b_on_eligible_correct": all60_always_b_correct,
            "always_review_b_mean_score": round(100.0 * all60_always_b_correct / max(1, n_total), 2),
        },
        "secondary_confidence_gate": {
            "fixed_threshold": confidence_threshold,
            "eligible_cases_n": n_elig,
            "missing_confidence_eligible_count": missing_confidence_eligible,
            "selected_for_b_review_k": k_sel,
            "selected_episodes": sorted(selected_indices),
            "review_fraction_of_eligible": round(k_sel / max(1, n_elig), 4),
            "review_fraction_of_all_60": round(k_sel / max(1, n_total), 4),
            "all_60_gated_b_correct": all60_gated_b_correct,
            "all_60_gated_b_mean_score": round(100.0 * all60_gated_b_correct / max(1, n_total), 2),
            "gated_b_net_gain_over_draft": gated_net_gain_over_draft,
            "always_b_net_gain_over_draft": always_b_net_gain_over_draft,
            "uniform_random_k_of_n_expected_net_gain": uniform_expected_net_gain,
            "gated_rescues_episodes": gated_rescues,
            "missed_rescues_episodes": missed_rescues,
            "gated_regressions_episodes": gated_regressions,
            "avoided_regressions_episodes": avoided_regressions,
            "estimated_deployed_cost_usd": {
                "always_keep_draft": round(drafting_usd + memory_reflection_usd, 6),
                "always_review_b_on_eligible": round(drafting_usd + memory_reflection_usd + b_stats["usd"], 6),
                "confidence_gated_b": round(drafting_usd + memory_reflection_usd + gated_b_review_usd, 6),
            },
            "estimated_added_review_latency_ms": {
                "always_keep_draft": 0,
                "always_review_b_on_eligible": b_stats["total_latency_ms"],
                "confidence_gated_b": gated_b_review_latency_ms,
            },
        },
        "experiment_accounting": {
            "drafting_usd": drafting_usd,
            "memory_reflection_usd": memory_reflection_usd,
            "review_a_usd": a_stats["usd"],
            "review_b_usd": b_stats["usd"],
            "retry_attempts_usd": round(retry_usd, 6),
            "ok_component_sum_usd": round(drafting_usd + memory_reflection_usd + a_stats["usd"] + b_stats["usd"], 6),
            "component_sum_usd": round(
                drafting_usd + memory_reflection_usd + a_stats["usd"] + b_stats["usd"] + retry_usd,
                6,
            ),
            "ledger_total_run_usd": round(ledger.run_usd, 6),
            "ledger_total_run_calls": ledger.run_calls,
            "ledger_retry_or_error_attempts": ledger.run_errors,
            "unmatched_error_calls": unmatched_error_count,
        },
    }
