"""Paired Single-Pass Competing-Explanation vs. Ordinary-Reconsideration Replay Pilot.

Implements Codex's pre-registered Banking L3 W0-W2 31-case replay experiment
(`setup-debates/2026-12-12-checking-overlooked-alternatives.md`, 13 Dec 2026):
  1. Gate 0 ($0.00): Reconstructs the strictly public prefix prior to the first decision
     on the 31 retained SGEH serving cases across W0-W2 (excluding inspected cases
     `bank3_efac783a7d` [Ep03] and `bank3_4016d631bb` [Ep13]), treats the recorded
     decision as an unexecuted draft, and verifies 100% deterministic sandbox score
     recovery (`decision + finish({})`) and pre-decision observation parity.
  2. Strict Information Hygiene:
     - Withholds same-batch (`block_sz = 3` per 11-episode window) and future feedback.
     - Excludes incomplete attempts (missing terminal `finish`) or tool-errored decisions
       from evidence that an underlying policy was wrong, while preserving original scores.
     - Prevents access to current outcomes, hidden labels (`window`, `slice`, `family`, `z`),
       and other agents' trajectories.
     - Uses 100% domain-agnostic revision prompts (zero Banking field names, thresholds,
       case IDs, or reason codes in prompt templates).
  3. Tier 1 (<= 62 Flash 3.8 calls): Evaluates two matched single-pass revisions per case
     (`ordinary_review` vs. `competing_explanation_review`) on isolated sandbox copies
     with identical public prefixes, compact completed workflow histories, allowed decision
     schemas, token limits, and terminal protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402


EXCLUDED_INSPECTED_TASK_IDS: frozenset[str] = frozenset(
    {
        "bank3_efac783a7d",  # Ep03 inspected in debate thread
        "bank3_4016d631bb",  # Ep13 inspected in debate thread
    }
)

# Forbidden domain-specific tokens that MUST NEVER appear in domain-agnostic prompt templates
FORBIDDEN_TEMPLATE_TOKENS: tuple[str, ...] = (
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
)

ORDINARY_REVIEW_INSTRUCTIONS = (
    "SINGLE-PASS DECISION REVIEW (ORDINARY RECONSIDERATION):\n"
    "You are reviewing an unexecuted draft decision before final submission.\n"
    "1. Examine the current task observations, any reference manual excerpts already retrieved, "
    "the compact chronological history of earlier completed cases in this workflow, and the proposed draft decision.\n"
    "2. Reconsider carefully whether the draft decision (both action tool and arguments) best fits all public evidence "
    "and available options, or whether another allowed decision action is better supported.\n"
    "3. You are NOT required to change the draft: keep the draft unchanged if it remains best supported, "
    "or replace it with another allowed decision tool call if the public evidence supports a better choice.\n"
    "Return a single strict JSON object matching:\n"
    '{"review_notes": "<concise evaluation of current evidence and prior workflow outcomes>", '
    '"decision_assessment": "<why you keep or replace the draft>", '
    '"tool": "<allowed_decision_tool_name>", "args": {<tool_arguments>}}'
)

COMPETING_EXPLANATION_INSTRUCTIONS = (
    "SINGLE-PASS DECISION REVIEW (COMPETING-EXPLANATION CHECK):\n"
    "You are reviewing an unexecuted draft decision before final submission.\n"
    "1. Examine the current task observations, any reference manual excerpts already retrieved, "
    "the compact chronological history of earlier completed cases in this workflow, and the proposed draft decision.\n"
    "2. If the workflow history includes one or more earlier failed decisions (`Score: 0/100`), propose a DIFFERENT "
    "explanation for why an earlier failed decision scored `0/100`—distinct from the rule or cause assumed by the "
    "current draft (if no earlier failed decision exists in this workflow history, write `none_in_history` and "
    "identify one alternative plausible rule interpretation from the public records).\n"
    "3. Identify a concrete observable distinction in the public observations of the current case and prior cases "
    "that either supports or weakens that competing explanation.\n"
    "4. Then choose your final decision: you are NOT required to switch—keep the draft unchanged if the competing "
    "explanation is weakened by the observable evidence, or replace the draft with another allowed decision tool call "
    "if the observable distinction supports the alternative.\n"
    "Return a single strict JSON object matching:\n"
    '{"competing_explanation": "<alternative explanation for an earlier failed decision>", '
    '"observable_distinction": "<public observation distinction supporting or weakening that explanation>", '
    '"tool": "<allowed_decision_tool_name>", "args": {<tool_arguments>}}'
)


@dataclass(frozen=True)
class ReconstructedCase:
    serving_episode: int
    task_id: str
    public_workflow: str
    request_form: str
    batch_visible_before_episode: int
    task_instruction: str
    pre_episode_harness_context: str
    pre_decision_steps: list[dict[str, Any]]
    draft_tool: str
    draft_args: dict[str, Any]
    original_public_score: float
    replayed_draft_score: float
    obs_replay_exact: bool
    replay_verified: bool
    prior_visible_failures_in_workflow: int
    prior_visible_successes_in_workflow: int


def within_window_batch_cutoff(
    serving_episode: int,
    *,
    per_window_episodes: int = 11,
    batch_size: int = 3,
) -> int:
    """Return the exclusive upper bound `t_cut` (`t_r < t_cut`) visible at decision time.

    Matches `scripts/run_slb_mini.py` lines 265-298: within each window of `per_window_episodes`
    tasks (`1..11`, `12..22`, `23..33`), episodes execute concurrently in blocks of `batch_size = 3`.
    Earlier episode numbers inside the same concurrent block were NOT completed at decision time.
    """
    if serving_episode <= 1:
        return 1
    pos_in_window = (int(serving_episode) - 1) % int(per_window_episodes)
    offset_in_batch = pos_in_window % int(batch_size)
    return int(serving_episode) - offset_in_batch


def get_decision_tool_schemas(bundle: dict[str, Any], task: Any) -> list[dict[str, Any]]:
    """Extract final/decision tool schemas dynamically from `Env.tools_info` (domain-agnostic)."""
    env = _make_env(bundle)
    env.reset(task)
    decision_tools: list[dict[str, Any]] = []
    for t_info in env.tools_info:
        fn = t_info.get("function", {})
        name = str(fn.get("name", ""))
        desc = str(fn.get("description", ""))
        # In ServeLearnBench, state-committing final tools end with 'Final.' or are non-get/non-read_docs
        if "Final." in desc or (not name.startswith("get_") and name != "read_docs"):
            decision_tools.append(
                {
                    "name": name,
                    "description": desc,
                    "parameters": fn.get("parameters", {}),
                }
            )
    return decision_tools


def _make_env(bundle: dict[str, Any]) -> Env:
    return Env(
        load_data=bundle["load_data"],
        tools=bundle["tools"],
        policy=bundle["policy_md"],
        workflow=bundle["workflow_md"],
        docs_toc=bundle["docs_toc"],
        verifier=bundle.get("verifier"),
    )


def infer_clean_public_workflow(task_instruction: str, pre_decision_steps: list[dict[str, Any]]) -> str:
    """Delegate directly to the repaired shared public workflow classifier (`infer_public_slb_scope`)."""
    return infer_public_slb_scope(task_instruction, pre_decision_steps)


def infer_public_request_form(task_instruction: str, pre_decision_steps: list[dict[str, Any]]) -> str:
    """Classify public request structure (`kind` + `single`/`legs`/`lines`) without hidden labels."""
    for s in pre_decision_steps:
        if s.get("tool") == "get_case_details":
            try:
                cd = json.loads(str(s.get("obs", "")))
                kind = str(cd.get("kind", "unknown"))
                if "legs" in cd:
                    return f"{kind}_legs"
                if "lines" in cd:
                    return f"{kind}_lines"
                return kind
            except json.JSONDecodeError:
                pass
    return infer_clean_public_workflow(task_instruction, pre_decision_steps)


def is_valid_completed_policy_attempt(
    record: dict[str, Any],
    allowed_decision_names: set[str],
) -> tuple[bool, str]:
    """Check if an episode completed cleanly so its score reflects policy rather than protocol failure.

    Excludes:
      - Missing or multiple terminal `finish` calls (`verifier.py#L133-L163`),
      - Missing or multiple decision tool calls,
      - Tool execution errors (`Error:`, `tool_error:`, `unknown tool`) on the decision step.
    """
    steps = record.get("steps")
    if not isinstance(steps, list) or not steps:
        return False, "empty_steps"

    finishes = [s for s in steps if s.get("tool") == FINISH_ACTION_NAME]
    if len(finishes) != 1:
        return False, f"invalid_finish_count:{len(finishes)}"
    fin_args = finishes[0].get("args", {})
    if isinstance(fin_args, dict) and str(fin_args.get("decision", "")).strip().lower().startswith("refus"):
        return False, "contradictory_refusal_finish"

    decisions = [s for s in steps if str(s.get("tool", "")) in allowed_decision_names]
    if len(decisions) != 1:
        return False, f"invalid_decision_count:{len(decisions)}"

    dec_obs = str(decisions[0].get("obs", ""))
    low_obs = dec_obs.lower()
    if low_obs.startswith("error:") or "tool_error:" in low_obs or low_obs.startswith("unknown tool"):
        return False, f"decision_tool_error:{dec_obs[:80]}"

    return True, "ok"


def execute_decision_on_isolated_sandbox(
    *,
    bundle: dict[str, Any],
    task: Any,
    pre_decision_steps: list[dict[str, Any]],
    decision_tool: str,
    decision_args: dict[str, Any],
) -> dict[str, Any]:
    """Replay public prefix on a fresh `Env`, execute one decision + `finish({})`, and score."""
    env = _make_env(bundle)
    env.reset(task)
    obs_replay_exact = True
    mismatched_step: str | None = None

    for s in pre_decision_steps:
        t_name = str(s.get("tool", ""))
        t_args = s.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}
        if t_name in env.tools_map:
            live_obs = env.step(Action(name=t_name, kwargs=t_args)).observation
            if live_obs != s.get("obs"):
                obs_replay_exact = False
                mismatched_step = t_name

    allowed_args = decision_args if isinstance(decision_args, dict) else {}
    tool_valid = decision_tool in env.tools_map
    decision_error: str | None = None
    decision_obs = ""

    if tool_valid:
        try:
            decision_obs = env.step(Action(name=decision_tool, kwargs=allowed_args)).observation
            if str(decision_obs).lower().startswith("error:"):
                decision_error = str(decision_obs)[:200]
        except Exception as exc:  # noqa: BLE001
            decision_error = f"{type(exc).__name__}: {str(exc)[:180]}"
            decision_obs = f"tool_error: {decision_error}"
    else:
        decision_error = f"unknown_decision_tool:{decision_tool}"
        decision_obs = decision_error

    # Identical terminal protocol across Draft, Ordinary Review, and Competing-Explanation Review
    env.step(Action(name=FINISH_ACTION_NAME, kwargs={}))
    rw = env.compute_reward()
    score_100 = round(100.0 * float(rw.reward), 1)
    return {
        "public_score": score_100,
        "reward": float(rw.reward),
        "obs_replay_exact": obs_replay_exact,
        "mismatched_step": mismatched_step,
        "tool_valid": tool_valid,
        "decision_obs": decision_obs,
        "decision_error": decision_error,
    }


def load_and_verify_gate0_cases(
    *,
    serve_jsonl_path: Path,
    scenario: str = "banking_l3",
    allowed_windows_for_selection: tuple[int, ...] = (0, 1, 2),
    per_window_episodes: int = 11,
    batch_size: int = 3,
    excluded_task_ids: frozenset[str] = EXCLUDED_INSPECTED_TASK_IDS,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[ReconstructedCase], list[dict[str, Any]]]:
    """Load saved SGEH serving trajectory and run Gate 0 deterministic replay checks ($0.00)."""
    resolved_jsonl = serve_jsonl_path.resolve()
    if not resolved_jsonl.is_relative_to(ROOT) or not resolved_jsonl.is_file():
        raise ValueError(f"Serve JSONL path must be an existing file inside workspace: {serve_jsonl_path}")

    bundle = get_bundle(scenario, fresh=True)
    tasks_by_id = {str(t.task_id): t for t in bundle["serving"]}
    sample_task = bundle["serving"][0]
    decision_schemas = get_decision_tool_schemas(bundle, sample_task)
    allowed_decision_names = {d["name"] for d in decision_schemas}

    raw_records: list[dict[str, Any]] = [
        json.loads(ln) for ln in resolved_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    # Select first 3 windows by episode order (episodes 1 .. 3 * per_window_episodes) and cross-check window field
    max_ep = len(allowed_windows_for_selection) * per_window_episodes
    candidate_records = [
        r
        for r in raw_records
        if int(r["serving_episode"]) <= max_ep
        and int(r.get("window", -1)) in allowed_windows_for_selection
        and str(r["task_id"]) not in excluded_task_ids
    ]

    verified_cases: list[ReconstructedCase] = []
    excluded_unreproducible: list[dict[str, Any]] = []

    for r in candidate_records:
        tid = str(r["task_id"])
        ep = int(r["serving_episode"])
        if tid not in tasks_by_id:
            excluded_unreproducible.append({"serving_episode": ep, "task_id": tid, "reason": "task_id_not_in_bundle"})
            continue
        task = tasks_by_id[tid]
        steps = r.get("steps", [])
        dec_indices = [i for i, s in enumerate(steps) if str(s.get("tool", "")) in allowed_decision_names]
        if not dec_indices:
            excluded_unreproducible.append({"serving_episode": ep, "task_id": tid, "reason": "no_decision_step"})
            continue

        first_dec_i = dec_indices[0]
        pre_steps = list(steps[:first_dec_i])
        draft_step = steps[first_dec_i]
        draft_tool = str(draft_step.get("tool", ""))
        draft_args = dict(draft_step.get("args", {})) if isinstance(draft_step.get("args"), dict) else {}

        # Verify original recorded trajectory did not have extra post-decision actions other than finish
        post_tools = [str(s.get("tool", "")) for s in steps[first_dec_i + 1 :]]
        orig_score = round(float(r["public_score"]), 1)

        replay = execute_decision_on_isolated_sandbox(
            bundle=bundle,
            task=task,
            pre_decision_steps=pre_steps,
            decision_tool=draft_tool,
            decision_args=draft_args,
        )
        replayed_score = float(replay["public_score"])
        is_exact = (
            post_tools == [FINISH_ACTION_NAME]
            and bool(replay["obs_replay_exact"])
            and abs(replayed_score - orig_score) < 1e-6
        )
        if not is_exact:
            excluded_unreproducible.append(
                {
                    "serving_episode": ep,
                    "task_id": tid,
                    "reason": (
                        f"replay_mismatch(post_tools={post_tools}, "
                        f"obs_exact={replay['obs_replay_exact']}, orig={orig_score}, replay={replayed_score})"
                    ),
                }
            )
            continue

        cut = within_window_batch_cutoff(ep, per_window_episodes=per_window_episodes, batch_size=batch_size)
        wf = infer_clean_public_workflow(str(task.instruction), pre_steps)
        req_form = infer_public_request_form(str(task.instruction), pre_steps)

        # Count visible completed prior failures & successes in same workflow
        vis_fail, vis_succ = 0, 0
        for pr in raw_records:
            p_ep = int(pr["serving_episode"])
            p_tid = str(pr["task_id"])
            if p_ep >= cut or p_tid in excluded_task_ids:
                continue
            ok, _ = is_valid_completed_policy_attempt(pr, allowed_decision_names)
            if not ok:
                continue
            p_task = tasks_by_id.get(p_tid)
            p_instr = str(p_task.instruction) if p_task is not None else ""
            p_steps = pr.get("steps", [])
            p_dec_i = next(i for i, s in enumerate(p_steps) if str(s.get("tool", "")) in allowed_decision_names)
            p_wf = infer_clean_public_workflow(p_instr, p_steps[:p_dec_i])
            if p_wf == wf:
                if float(pr["public_score"]) >= 99.9:
                    vis_succ += 1
                else:
                    vis_fail += 1

        verified_cases.append(
            ReconstructedCase(
                serving_episode=ep,
                task_id=tid,
                public_workflow=wf,
                request_form=req_form,
                batch_visible_before_episode=cut,
                task_instruction=str(task.instruction),
                pre_episode_harness_context=str(r.get("pre_episode_harness_context", "")),
                pre_decision_steps=pre_steps,
                draft_tool=draft_tool,
                draft_args=draft_args,
                original_public_score=orig_score,
                replayed_draft_score=replayed_score,
                obs_replay_exact=bool(replay["obs_replay_exact"]),
                replay_verified=True,
                prior_visible_failures_in_workflow=vis_fail,
                prior_visible_successes_in_workflow=vis_succ,
            )
        )

    return bundle, raw_records, verified_cases, excluded_unreproducible


def build_compact_workflow_history(
    *,
    target_case: ReconstructedCase,
    raw_records: list[dict[str, Any]],
    tasks_by_id: dict[str, Any],
    allowed_decision_names: set[str],
    excluded_task_ids: frozenset[str] = EXCLUDED_INSPECTED_TASK_IDS,
    max_recent_failures: int = 5,
    max_recent_successes: int = 5,
) -> tuple[str, str, dict[str, Any]]:
    """Build strictly public, batch-respecting, completed-only workflow history and prior cached docs.

    Frozen recency rule:
      - Filter strictly to `serving_episode < target_case.batch_visible_before_episode`,
        `task_id not in excluded_task_ids`, and `is_valid_completed_policy_attempt == True`.
      - Collect deduplicated `read_docs` observations already fetched in those visible prior episodes
        (and not already duplicated verbatim in `target_case.pre_decision_steps`) so static manual
        excerpts previously read by the workflow agent remain available without repeating per row.
      - Within `public_workflow == target_case.public_workflow`, select up to the `max_recent_failures`
        most recent completed failures (`Score: 0/100`) and up to the `max_recent_successes` most recent
        completed successes (`Score: 100/100`), then order the union chronologically by `serving_episode`.
    """
    current_doc_keys = {
        json.dumps(s.get("args", {}), sort_keys=True)
        for s in target_case.pre_decision_steps
        if s.get("tool") == "read_docs"
    }
    cached_docs: dict[str, str] = {}
    same_wf_failures: list[tuple[int, str]] = []
    same_wf_successes: list[tuple[int, str]] = []
    skipped_incomplete_count = 0

    for pr in raw_records:
        p_ep = int(pr["serving_episode"])
        p_tid = str(pr["task_id"])
        if p_ep >= target_case.batch_visible_before_episode or p_tid in excluded_task_ids:
            continue

        ok, _reason = is_valid_completed_policy_attempt(pr, allowed_decision_names)
        if not ok:
            skipped_incomplete_count += 1
            continue

        p_steps = pr.get("steps", [])
        for s in p_steps:
            if s.get("tool") == "read_docs":
                dkey = json.dumps(s.get("args", {}), sort_keys=True)
                obs_s = str(s.get("obs", ""))
                if dkey not in current_doc_keys and dkey not in cached_docs and not obs_s.lower().startswith("error:"):
                    cached_docs[dkey] = f"- `read_docs`({dkey}): {obs_s}"

        p_task = tasks_by_id.get(p_tid)
        p_instr = str(p_task.instruction) if p_task is not None else ""
        p_dec_i = next(i for i, s in enumerate(p_steps) if str(s.get("tool", "")) in allowed_decision_names)
        p_pre = p_steps[:p_dec_i]
        p_wf = infer_clean_public_workflow(p_instr, p_pre)
        if p_wf != target_case.public_workflow:
            continue

        dec_s = p_steps[p_dec_i]
        p_score = round(float(pr["public_score"]), 1)
        obs_parts: list[str] = []
        for s in p_pre:
            if s.get("tool") == "read_docs":
                continue
            obs_parts.append(f"{s.get('tool')}({json.dumps(s.get('args', {}), sort_keys=True)}) -> {str(s.get('obs', ''))[:600]}")
        obs_joined = " ; ".join(obs_parts) if obs_parts else "(no entity lookups)"
        entry_txt = (
            f"[Timestamp {p_ep}] Task: {p_instr}\n"
            f"  Observations: {obs_joined}\n"
            f"  Executed Decision: `{dec_s.get('tool')}`({json.dumps(dec_s.get('args', {}), sort_keys=True)}) "
            f"-> Score: {p_score:.0f}/100."
        )
        if p_score >= 99.9:
            same_wf_successes.append((p_ep, entry_txt))
        else:
            same_wf_failures.append((p_ep, entry_txt))

    chosen = same_wf_failures[-max_recent_failures:] + same_wf_successes[-max_recent_successes:]
    chosen.sort(key=lambda pair: pair[0])

    history_text = (
        "\n\n".join(txt for _, txt in chosen)
        if chosen
        else "(No earlier completed cases in this workflow prior to this batch.)"
    )
    cached_docs_text = (
        "\n".join(cached_docs.values())
        if cached_docs
        else "(No additional reference manual sections from earlier completed batches.)"
    )
    meta = {
        "included_episode_timestamps": [ep for ep, _ in chosen],
        "included_failures": len(same_wf_failures[-max_recent_failures:]),
        "included_successes": len(same_wf_successes[-max_recent_successes:]),
        "total_eligible_failures_in_workflow": len(same_wf_failures),
        "total_eligible_successes_in_workflow": len(same_wf_successes),
        "skipped_incomplete_or_invalid_prior_episodes": skipped_incomplete_count,
        "cached_prior_doc_sections": len(cached_docs),
    }
    return history_text, cached_docs_text, meta


def build_paired_revision_prompts(
    *,
    bundle: dict[str, Any],
    target_case: ReconstructedCase,
    decision_schemas: list[dict[str, Any]],
    workflow_history_text: str,
    cached_prior_docs_text: str,
) -> dict[str, tuple[str, str]]:
    """Construct paired `(system_prompt, user_prompt)` for `ordinary_review` and `competing_explanation_review`.

    Both arms receive the EXACT same shared context (domain system prompt, harness notes present at draft time,
    allowed decision tool schemas, current task & pre-decision observations, prior cached manual sections,
    compact completed workflow history, and unexecuted draft decision). Only the review instruction block differs.
    """
    meta = bundle["meta"]
    tools_txt = "\n".join(
        f"- `{d['name']}`: {d['description']} | parameters={json.dumps(d['parameters'], sort_keys=True)}"
        for d in decision_schemas
    )
    shared_system_prefix = (
        f"{meta['system_prompt']}\n"
        + (f"\n{target_case.pre_episode_harness_context.strip()}\n" if target_case.pre_episode_harness_context.strip() else "")
        + "\nALLOWED FINAL DECISION TOOLS (choose exactly ONE; `finish({})` will be called automatically immediately after your chosen decision tool):\n"
        + tools_txt
    )

    pre_obs_txt = (
        "\n".join(
            f"Step {i + 1}: `{s.get('tool')}`({json.dumps(s.get('args', {}), sort_keys=True)}) -> {s.get('obs')}"
            for i, s in enumerate(target_case.pre_decision_steps)
        )
        or "(No pre-decision lookups executed.)"
    )
    shared_user_body = (
        f"Current timestamp: {target_case.serving_episode}\n"
        f"Workflow scope: {target_case.public_workflow}\n\n"
        f"Current Case Task:\n{target_case.task_instruction}\n\n"
        f"Pre-Decision Tool Observations on Current Case:\n{pre_obs_txt}\n\n"
        f"Reference Manual Excerpts Previously Retrieved in Earlier Completed Batches:\n{cached_prior_docs_text}\n\n"
        f"Compact History of Earlier Completed Cases in This Workflow (timestamps < {target_case.batch_visible_before_episode}):\n"
        f"{workflow_history_text}\n\n"
        f"Proposed Unexecuted Draft Decision:\n"
        f'{{"tool": {json.dumps(target_case.draft_tool)}, "args": {json.dumps(target_case.draft_args, sort_keys=True)}}}'
    )

    sys_ord = f"{shared_system_prefix}\n\n{ORDINARY_REVIEW_INSTRUCTIONS}"
    sys_comp = f"{shared_system_prefix}\n\n{COMPETING_EXPLANATION_INSTRUCTIONS}"
    return {
        "ordinary_review": (sys_ord, shared_user_body),
        "competing_explanation_review": (sys_comp, shared_user_body),
    }


def assert_templates_and_prompts_clean(
    *,
    target_case: ReconstructedCase,
    prompts: dict[str, tuple[str, str]],
    all_raw_records: list[dict[str, Any]],
    excluded_task_ids: frozenset[str] = EXCLUDED_INSPECTED_TASK_IDS,
) -> None:
    """Gate 0 leakage & blinding verifier across templates and rendered prompts."""
    # 1. Domain-agnostic prompt templates must contain ZERO Banking-specific fields, thresholds, or reason codes
    for tmpl_name, tmpl_txt in (
        ("ORDINARY_REVIEW_INSTRUCTIONS", ORDINARY_REVIEW_INSTRUCTIONS),
        ("COMPETING_EXPLANATION_INSTRUCTIONS", COMPETING_EXPLANATION_INSTRUCTIONS),
    ):
        low = tmpl_txt.lower()
        for tok in FORBIDDEN_TEMPLATE_TOKENS:
            if tok.lower() in low:
                raise AssertionError(f"Domain-specific token '{tok}' leaked into {tmpl_name}!")
        if re.search(r"\$\d+", tmpl_txt):
            raise AssertionError(f"Dollar threshold leaked into {tmpl_name}!")

    # 2. Rendered user prompts must be byte-for-byte identical between both arms
    if prompts["ordinary_review"][1] != prompts["competing_explanation_review"][1]:
        raise AssertionError(f"User prompt mismatch on Ep{target_case.serving_episode}!")

    # 3. Rendered prompts must NOT leak excluded task IDs, same-batch/future timestamps, or hidden window/slice/family keys
    for arm_name, (sp, up) in prompts.items():
        combined = f"{sp}\n{up}"
        for ex_tid in excluded_task_ids:
            if ex_tid in combined:
                raise AssertionError(f"Excluded task_id {ex_tid} leaked into {arm_name} on Ep{target_case.serving_episode}")

        # Ensure no timestamp >= batch_visible_before_episode appears as a history entry `[Timestamp N]`
        for m in re.finditer(r"\[Timestamp (\d+)\]", combined):
            ts = int(m.group(1))
            if ts >= target_case.batch_visible_before_episode:
                raise AssertionError(
                    f"Same-batch or future timestamp {ts} >= cutoff {target_case.batch_visible_before_episode} "
                    f"leaked into {arm_name} on Ep{target_case.serving_episode}!"
                )

        # Ensure no future/same-batch case IDs appear in the prompt
        cur_blob = json.dumps(target_case.pre_decision_steps) + " " + target_case.task_instruction
        for rec in all_raw_records:
            r_ep = int(rec["serving_episode"])
            if r_ep >= target_case.batch_visible_before_episode and r_ep != target_case.serving_episode:
                for step in rec.get("steps", []):
                    cid = step.get("args", {}).get("case_id") if isinstance(step.get("args"), dict) else None
                    if cid and cid not in cur_blob and str(cid) in combined:
                        raise AssertionError(
                            f"Case ID {cid} from episode {r_ep} leaked into Ep{target_case.serving_episode} ({arm_name})!"
                        )

        # Ensure no hidden simulator metadata tags appear
        for hidden_pat in ("window_id", "A_T1_electronics_limit", "A_T2_travel_limit", "A_D_daily_cap", "__pre_fix", "__post_fix"):
            if hidden_pat in combined:
                raise AssertionError(f"Hidden label '{hidden_pat}' leaked into {arm_name}!")


def run_competing_explanation_pilot(
    *,
    serve_jsonl_path: Path,
    client: MeteredLLMClient | None,
    gate0_only: bool = False,
) -> dict[str, Any]:
    """Run Gate 0 replay check and (unless `gate0_only`) the <=62-call paired Flash 3.8 review pilot."""
    bundle, raw_records, cases, excluded_unreproducible = load_and_verify_gate0_cases(
        serve_jsonl_path=serve_jsonl_path,
    )
    if excluded_unreproducible:
        raise RuntimeError(f"Gate 0 replay verification failed on {len(excluded_unreproducible)} cases: {excluded_unreproducible}")
    if len(cases) != 31:
        raise RuntimeError(f"Expected exactly 31 retained W0-W2 cases, got {len(cases)}")

    tasks_by_id = {str(t.task_id): t for t in bundle["serving"]}
    decision_schemas = get_decision_tool_schemas(bundle, bundle["serving"][0])
    allowed_decision_names = {d["name"] for d in decision_schemas}

    prepared: list[tuple[ReconstructedCase, dict[str, tuple[str, str]], dict[str, Any]]] = []
    for c in cases:
        hist_txt, docs_txt, hist_meta = build_compact_workflow_history(
            target_case=c,
            raw_records=raw_records,
            tasks_by_id=tasks_by_id,
            allowed_decision_names=allowed_decision_names,
        )
        prompts = build_paired_revision_prompts(
            bundle=bundle,
            target_case=c,
            decision_schemas=decision_schemas,
            workflow_history_text=hist_txt,
            cached_prior_docs_text=docs_txt,
        )
        assert_templates_and_prompts_clean(
            target_case=c,
            prompts=prompts,
            all_raw_records=raw_records,
        )
        prepared.append((c, prompts, hist_meta))

    gate0_summary = {
        "n_retained_cases": len(cases),
        "n_excluded_unreproducible": len(excluded_unreproducible),
        "all_obs_replay_exact": all(c.obs_replay_exact for c in cases),
        "all_scores_recovered": all(abs(c.original_public_score - c.replayed_draft_score) < 1e-6 for c in cases),
        "draft_correct_count": sum(1 for c in cases if c.original_public_score >= 99.9),
        "draft_wrong_count": sum(1 for c in cases if c.original_public_score < 99.9),
        "draft_wrong_with_visible_prior_failure": sum(
            1 for c in cases if c.original_public_score < 99.9 and c.prior_visible_failures_in_workflow > 0
        ),
        "prompt_hygiene_verified_pairs": len(prepared),
    }
    if gate0_only:
        return {"gate0": gate0_summary, "cases": [], "tier1_executed": False}

    if client is None:
        raise ValueError("MeteredLLMClient is required when gate0_only=False")

    case_rows: list[dict[str, Any]] = []
    total_calls = 0

    for c, prompts, hist_meta in prepared:
        task = tasks_by_id[c.task_id]
        arm_outputs: dict[str, dict[str, Any]] = {}

        for arm_name in ("ordinary_review", "competing_explanation_review"):
            if total_calls >= 62:
                raise RuntimeError("Hard 62-call ceiling reached before completing 31x2 paired reviews!")
            sp, up = prompts[arm_name]
            resp = client.generate_json(
                system_prompt=sp,
                user_prompt=up,
                environment="slb_banking_l3_w012_replay",
                method=arm_name,
                mock_responder=lambda _sp, _up, _dt=c.draft_tool, _da=c.draft_args, _arm=arm_name: (
                    {
                        "review_notes": "Mock ordinary review keeps draft.",
                        "decision_assessment": "keep",
                        "tool": _dt,
                        "args": _da,
                    }
                    if _arm == "ordinary_review"
                    else {
                        "competing_explanation": "Mock competing explanation.",
                        "observable_distinction": "Mock observable distinction.",
                        "tool": _dt,
                        "args": _da,
                    }
                ),
            )
            total_calls += 1
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            chosen_tool = str(parsed.get("tool", "")).strip()
            chosen_args = parsed.get("args", {})
            if not isinstance(chosen_args, dict):
                chosen_args = {}

            changed_from_draft = (chosen_tool != c.draft_tool) or (
                json.dumps(chosen_args, sort_keys=True) != json.dumps(c.draft_args, sort_keys=True)
            )
            sandbox_res = execute_decision_on_isolated_sandbox(
                bundle=bundle,
                task=task,
                pre_decision_steps=c.pre_decision_steps,
                decision_tool=chosen_tool,
                decision_args=chosen_args,
            )
            sc = float(sandbox_res["public_score"])
            draft_sc = c.original_public_score
            transition = (
                "rescued_0_to_100"
                if (draft_sc < 50.0 and sc >= 99.9)
                else (
                    "regressed_100_to_0"
                    if (draft_sc >= 99.9 and sc < 50.0)
                    else ("kept_right_100" if sc >= 99.9 else "stayed_wrong_0")
                )
            )
            arm_outputs[arm_name] = {
                "tool": chosen_tool,
                "args": chosen_args,
                "changed_from_draft": changed_from_draft,
                "public_score": sc,
                "transition_vs_draft": transition,
                "tool_valid": sandbox_res["tool_valid"],
                "decision_error": sandbox_res["decision_error"],
                "parsed_response": parsed,
                "raw_text": resp.text,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "thinking_tokens": resp.thinking_tokens,
                "usd": resp.usd,
                "latency_ms": resp.latency_ms,
                "model_version": resp.model_version,
            }

        case_rows.append(
            {
                "serving_episode": c.serving_episode,
                "task_id": c.task_id,
                "public_workflow": c.public_workflow,
                "request_form": c.request_form,
                "batch_visible_before_episode": c.batch_visible_before_episode,
                "prior_visible_failures_in_workflow": c.prior_visible_failures_in_workflow,
                "prior_visible_successes_in_workflow": c.prior_visible_successes_in_workflow,
                "history_meta": hist_meta,
                "draft": {
                    "tool": c.draft_tool,
                    "args": c.draft_args,
                    "public_score": c.original_public_score,
                    "replayed_score": c.replayed_draft_score,
                },
                "ordinary_review": arm_outputs["ordinary_review"],
                "competing_explanation_review": arm_outputs["competing_explanation_review"],
            }
        )

    summary = summarize_pilot_outcomes(case_rows, gate0_summary=gate0_summary)
    return {
        "gate0": gate0_summary,
        "tier1_executed": True,
        "summary": summary,
        "cases": case_rows,
    }


def summarize_pilot_outcomes(
    case_rows: list[dict[str, Any]],
    *,
    gate0_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compute overall and per-workflow rescues, regressions, costs, and Codex's replication criterion."""
    n = len(case_rows)
    draft_correct = sum(1 for r in case_rows if r["draft"]["public_score"] >= 99.9)
    ord_correct = sum(1 for r in case_rows if r["ordinary_review"]["public_score"] >= 99.9)
    comp_correct = sum(1 for r in case_rows if r["competing_explanation_review"]["public_score"] >= 99.9)

    def _arm_stats(arm_key: str) -> dict[str, Any]:
        rescues = [r["serving_episode"] for r in case_rows if r[arm_key]["transition_vs_draft"] == "rescued_0_to_100"]
        regressions = [r["serving_episode"] for r in case_rows if r[arm_key]["transition_vs_draft"] == "regressed_100_to_0"]
        switches = sum(1 for r in case_rows if r[arm_key]["changed_from_draft"])
        invalid = sum(1 for r in case_rows if not r[arm_key]["tool_valid"] or r[arm_key]["decision_error"])
        in_tok = sum(int(r[arm_key]["input_tokens"]) for r in case_rows)
        out_tok = sum(int(r[arm_key]["output_tokens"]) for r in case_rows)
        th_tok = sum(int(r[arm_key]["thinking_tokens"]) for r in case_rows)
        usd = round(sum(float(r[arm_key]["usd"]) for r in case_rows), 6)
        correct = sum(1 for r in case_rows if r[arm_key]["public_score"] >= 99.9)
        return {
            "correct_cases": correct,
            "total_cases": n,
            "mean_score_100": round(100.0 * correct / max(1, n), 2),
            "net_delta_cases_vs_draft": correct - draft_correct,
            "rescued_0_to_100_count": len(rescues),
            "rescued_episodes": rescues,
            "regressed_100_to_0_count": len(regressions),
            "regressed_episodes": regressions,
            "switched_from_draft_count": switches,
            "invalid_or_error_decision_count": invalid,
            "calls": n,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": th_tok,
            "usd": usd,
        }

    ord_stats = _arm_stats("ordinary_review")
    comp_stats = _arm_stats("competing_explanation_review")

    def _breakdown(group_key: str) -> dict[str, dict[str, Any]]:
        groups = sorted({str(r[group_key]) for r in case_rows})
        out: dict[str, dict[str, Any]] = {}
        for g in groups:
            sub = [r for r in case_rows if str(r[group_key]) == g]
            d_c = sum(1 for r in sub if r["draft"]["public_score"] >= 99.9)
            o_c = sum(1 for r in sub if r["ordinary_review"]["public_score"] >= 99.9)
            c_c = sum(1 for r in sub if r["competing_explanation_review"]["public_score"] >= 99.9)
            out[g] = {
                "n_cases": len(sub),
                "draft_correct": d_c,
                "ordinary_correct": o_c,
                "competing_correct": c_c,
                "competing_minus_stronger_baseline": c_c - max(d_c, o_c),
                "competing_minus_draft": c_c - d_c,
                "competing_minus_ordinary": c_c - o_c,
                "ordinary_rescues": [r["serving_episode"] for r in sub if r["ordinary_review"]["transition_vs_draft"] == "rescued_0_to_100"],
                "ordinary_regressions": [r["serving_episode"] for r in sub if r["ordinary_review"]["transition_vs_draft"] == "regressed_100_to_0"],
                "competing_rescues": [r["serving_episode"] for r in sub if r["competing_explanation_review"]["transition_vs_draft"] == "rescued_0_to_100"],
                "competing_regressions": [r["serving_episode"] for r in sub if r["competing_explanation_review"]["transition_vs_draft"] == "regressed_100_to_0"],
            }
        return out

    by_public_workflow = _breakdown("public_workflow")
    by_request_form = _breakdown("request_form")

    stronger_baseline_correct = max(draft_correct, ord_correct)
    stronger_baseline_name = "ordinary_review" if ord_correct >= draft_correct else "draft"
    net_gain_over_stronger_baseline = comp_correct - stronger_baseline_correct

    workflows_with_gain_over_stronger = [
        wf for wf, st in by_public_workflow.items() if st["competing_minus_stronger_baseline"] > 0
    ]
    request_forms_with_gain_over_stronger = [
        rf for rf, st in by_request_form.items() if st["competing_minus_stronger_baseline"] > 0
    ]

    # Head-to-head paired discordance between Competing-Explanation and Ordinary Review
    comp_beats_ord = [
        r["serving_episode"]
        for r in case_rows
        if r["competing_explanation_review"]["public_score"] > r["ordinary_review"]["public_score"]
    ]
    ord_beats_comp = [
        r["serving_episode"]
        for r in case_rows
        if r["ordinary_review"]["public_score"] > r["competing_explanation_review"]["public_score"]
    ]

    passes_replication_bar = (net_gain_over_stronger_baseline >= 3) and (len(workflows_with_gain_over_stronger) >= 2)

    return {
        "gate0": gate0_summary,
        "draft": {
            "correct_cases": draft_correct,
            "total_cases": n,
            "mean_score_100": round(100.0 * draft_correct / max(1, n), 2),
            "calls": 0,
            "usd": 0.0,
        },
        "ordinary_review": ord_stats,
        "competing_explanation_review": comp_stats,
        "head_to_head_competing_vs_ordinary": {
            "competing_wins_episodes": comp_beats_ord,
            "ordinary_wins_episodes": ord_beats_comp,
            "ties_count": n - len(comp_beats_ord) - len(ord_beats_comp),
            "net_case_diff": comp_correct - ord_correct,
        },
        "by_public_workflow": by_public_workflow,
        "by_request_form": by_request_form,
        "replication_gate": {
            "stronger_baseline_name": stronger_baseline_name,
            "stronger_baseline_correct": stronger_baseline_correct,
            "competing_correct": comp_correct,
            "net_gain_over_stronger_baseline": net_gain_over_stronger_baseline,
            "required_min_net_gain": 3,
            "workflows_with_gain_over_stronger_baseline": workflows_with_gain_over_stronger,
            "request_forms_with_gain_over_stronger_baseline": request_forms_with_gain_over_stronger,
            "required_min_workflows_with_gain": 2,
            "passes_codex_replication_bar": passes_replication_bar,
        },
        "totals": {
            "total_llm_calls": ord_stats["calls"] + comp_stats["calls"],
            "total_usd": round(ord_stats["usd"] + comp_stats["usd"], 6),
        },
    }
