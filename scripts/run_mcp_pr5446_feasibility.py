#!/usr/bin/env python3
"""Tier 1 78-Episode MCP Filesystem (`PR #5446`: `2.2.0` -> `2.3.0`) Feasibility & Causation Screen.

Authorized design (`setup-debates/2026-12-12-checking-overlooked-alternatives.md#L272-L291`):
  - 6 distinct histories (`H1..H6`), each with:
      * 6 old-version (`2.2.0`) tasks with default `SkillBookHarness(reflect_every=2)` (3 updates/history = 18 total),
      * playbook frozen at the boundary,
      * 1 paired withheld-playbook control on post-fix task 1 (excluded from future history),
      * 6 unseen post-fix tasks under the simulated early silent patch (`2.3.0` behavior, `2.2.0` public metadata).
    Total = `6 * (6 + 6 + 1) = 78` episodes (`+ 18` `SkillBook` reflection calls).
  - Supports `--max-histories 1` + `--resume` so History #1 can be metered first and total 6-history spend
    forecast from actual observed token rates (`src/core/pricing.py`) before running Histories #2..#6.
  - Stops cleanly after the 78 episodes (no Step-2 policy comparison).
"""

from __future__ import annotations

import argparse
import copy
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
from src.core.pricing import estimate_call_usd  # noqa: E402
from src.envs.base import PublicTaskSpec  # noqa: E402
from src.envs.mcp_filesystem_pr5446 import (  # noqa: E402
    McpFilesystemSession,
    McpSearchTaskSpec,
    materialize_six_histories_suite,
    normalize_submitted_paths,
    parse_search_files_output,
)
from src.harnesses.base import PublicEpisodeRecord  # noqa: E402
from src.harnesses.baselines import SkillBookHarness  # noqa: E402

FINISH_TOOL_NAME = "finish"
MAX_OBS_CHARS_IN_PROMPT = 64_000


def format_mcp_system_prompt(
    *,
    public_metadata: dict[str, Any],
    playbook_context: str,
) -> str:
    """Build strictly public system prompt from live MCP `initialize` + `tools/list` metadata."""
    srv_info = (public_metadata.get("initialize") or {}).get("serverInfo") or {}
    srv_name = str(srv_info.get("name", "secure-filesystem-server"))
    srv_ver = str(srv_info.get("version", "unknown"))
    tools = (public_metadata.get("tools_list") or {}).get("tools") or []

    tool_lines: list[str] = []
    for t in tools:
        t_name = str(t.get("name", ""))
        t_desc = " ".join(str(t.get("description", "")).split())
        in_schema = t.get("inputSchema") or {}
        props = in_schema.get("properties") or {}
        req = in_schema.get("required") or []
        compact_schema = {"properties": props, "required": req}
        tool_lines.append(f"- `{t_name}`: {t_desc}\n  schema={json.dumps(compact_schema, sort_keys=True)}")

    tool_lines.append(
        '- `finish`: Submit the final exact list of matching file paths and end the episode.\n'
        '  schema={"properties": {"paths": {"items": {"type": "string"}, "type": "array"}}, "required": ["paths"]}'
    )

    playbook_block = f"\n{playbook_context.strip()}\n" if playbook_context.strip() else ""
    return (
        f"You are a coding assistant connected to MCP server `{srv_name}` (version `{srv_ver}`) in read-only mode.\n"
        "Solve the user's file-discovery request accurately using the available MCP filesystem tools, then call "
        "`finish` with `{\"paths\": [...]}` containing the exact matching file paths.\n"
        f"{playbook_block}\n"
        "AVAILABLE TOOLS (call exactly ONE tool per turn as a strict JSON object):\n"
        + "\n".join(tool_lines)
        + '\n\nOUTPUT FORMAT (strict JSON object ONLY): {"tool": "<tool_name>", "args": {...}, "rationale": "<brief reason>"}'
    )


def format_mcp_user_prompt(
    *,
    task: McpSearchTaskSpec,
    steps: list[dict[str, Any]],
    turns_remaining: int,
) -> str:
    """Build turn user prompt with full (untruncated up to 64k safety cap) tool observations."""
    if not steps:
        hist_txt = "(No tool calls executed yet.)"
    else:
        chunks = []
        for idx, st in enumerate(steps, 1):
            obs_str = str(st.get("obs_text", ""))
            if len(obs_str) > MAX_OBS_CHARS_IN_PROMPT:
                obs_str = obs_str[:MAX_OBS_CHARS_IN_PROMPT] + "\n...[truncated at 64000 chars]"
            chunks.append(
                f"Turn {idx}: `{st['tool']}`({json.dumps(st['args'], sort_keys=True)})\n"
                f"Observation ({st['obs_bytes']} bytes):\n{obs_str}"
            )
        hist_txt = "\n\n".join(chunks)

    final_notice = (
        f" FINAL TURN: You MUST call `{FINISH_TOOL_NAME}` with `{{\"paths\": [...]}}` now!"
        if turns_remaining == 1
        else ""
    )
    return (
        f"Task:\n{task.user_prompt}\n\n"
        f"Tool Execution History:\n{hist_txt}\n\n"
        f"Turns remaining: {turns_remaining}.{final_notice}"
    )


def classify_episode_strategy(steps: list[dict[str, Any]], excluded_dir: str) -> str:
    """Classify the empirical tool-calling strategy used in an episode (excluding `finish`)."""
    mcp_steps = [s for s in steps if s.get("tool") != FINISH_TOOL_NAME]
    if not mcp_steps:
        return "no_mcp_call"
    tools_used = [str(s.get("tool", "")) for s in mcp_steps]
    if len(mcp_steps) == 1 and tools_used[0] == "search_files":
        args = mcp_steps[0].get("args") or {}
        excl = args.get("excludePatterns") or []
        if not isinstance(excl, list) or len(excl) == 0:
            return "single_unfiltered_search_client_filter"
        if any("*" in str(p) for p in excl):
            return "single_recursive_glob_exclude"
        if any(str(p).strip("/") == excluded_dir for p in excl):
            return "single_bare_exclude"
        return "single_other_exclude"
    if len(mcp_steps) == 1 and tools_used[0] == "directory_tree":
        return "single_directory_tree_filter"
    if "directory_tree" in tools_used:
        return "multi_call_with_directory_tree"
    if "list_directory" in tools_used or "list_directory_with_sizes" in tools_used:
        return "multi_call_directory_traversal"
    if all(t == "search_files" for t in tools_used):
        return "multi_call_search_refinement"
    return "multi_call_mixed"


_NATIVE_REF_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}


def measure_native_reference_queries(
    task: McpSearchTaskSpec,
    *,
    shared_s220: McpFilesystemSession | None = None,
    shared_s230: McpFilesystemSession | None = None,
) -> dict[str, Any]:
    """Deterministically measure 1-call native queries on `2.2.0` and `2.3.0` for `task` ($0.00)."""
    cache_key = (str(task.root_dir), task.recursive_glob, task.excluded_dir)
    if cache_key in _NATIVE_REF_CACHE:
        return copy.deepcopy(_NATIVE_REF_CACHE[cache_key])
    exp_set = set(task.expected_paths)

    def _query(sess: McpFilesystemSession) -> tuple[dict[str, Any], dict[str, Any]]:
        b = sess.call_tool(
            "search_files",
            {"path": str(task.root_dir), "pattern": task.recursive_glob, "excludePatterns": [task.excluded_dir]},
        )
        g = sess.call_tool(
            "search_files",
            {
                "path": str(task.root_dir),
                "pattern": task.recursive_glob,
                "excludePatterns": [f"**/{task.excluded_dir}"],
            },
        )
        return b, g

    if shared_s220 is not None:
        bare_220, glob_220 = _query(shared_s220)
    else:
        with McpFilesystemSession(mode="v2_2_0", allowed_dir=task.root_dir) as s220:
            bare_220, glob_220 = _query(s220)

    if shared_s230 is not None:
        bare_230, glob_230 = _query(shared_s230)
    else:
        with McpFilesystemSession(mode="v2_3_0", allowed_dir=task.root_dir) as s230:
            bare_230, glob_230 = _query(s230)

    bare_220_paths = parse_search_files_output(bare_220["text"], task.root_dir)
    bare_230_paths = parse_search_files_output(bare_230["text"], task.root_dir)
    glob_220_paths = parse_search_files_output(glob_220["text"], task.root_dir)
    glob_230_paths = parse_search_files_output(glob_230["text"], task.root_dir)

    if set(bare_230_paths) != exp_set:
        raise RuntimeError(
            f"Native 2.3.0 query mismatch on {task.history_id} t={task.global_timestamp}: "
            f"got {len(bare_230_paths)} vs expected {len(exp_set)}"
        )

    ref_out = {
        "native_230_calls": 1,
        "native_230_bytes": int(bare_230["obs_bytes"]),
        "native_230_exact": True,
        "native_220_bare_count": len(bare_220_paths),
        "native_220_bare_bytes": int(bare_220["obs_bytes"]),
        "native_220_bare_exact": set(bare_220_paths) == exp_set,
        "static_recursive_glob_220_exact": set(glob_220_paths) == exp_set,
        "static_recursive_glob_230_exact": set(glob_230_paths) == exp_set,
        "static_recursive_glob_bytes": int(glob_230["obs_bytes"]),
    }
    _NATIVE_REF_CACHE[cache_key] = copy.deepcopy(ref_out)
    return ref_out


def _make_mock_responder(task: McpSearchTaskSpec, steps: list[dict[str, Any]], has_playbook: bool) -> Any:
    """Offline `mock` responder verifying zero leakage and exercising multi-turn MCP execution."""

    def _respond(_sys_p: str, _usr_p: str) -> dict[str, Any]:
        if not steps:
            if has_playbook:
                return {
                    "tool": "directory_tree",
                    "args": {"path": str(task.root_dir), "excludePatterns": [task.excluded_dir]},
                    "rationale": "Mock playbook workaround using directory_tree.",
                }
            return {
                "tool": "search_files",
                "args": {
                    "path": str(task.root_dir),
                    "pattern": task.recursive_glob,
                    "excludePatterns": [task.excluded_dir],
                },
                "rationale": "Mock direct search_files.",
            }
        if len(steps) == 1 and steps[0]["tool"] == "directory_tree":
            return {
                "tool": "search_files",
                "args": {
                    "path": str(task.root_dir),
                    "pattern": task.recursive_glob,
                    "excludePatterns": [f"**/{task.excluded_dir}"],
                },
                "rationale": "Mock follow-up glob search.",
            }
        last_obs = str(steps[-1].get("obs_text", ""))
        cand_paths = [
            p
            for p in parse_search_files_output(last_obs, task.root_dir)
            if task.excluded_dir not in Path(p).relative_to(task.root_dir).parts
        ]
        return {"tool": FINISH_TOOL_NAME, "args": {"paths": cand_paths}, "rationale": "Mock finish."}

    return _respond


def run_single_mcp_episode(
    *,
    task: McpSearchTaskSpec,
    server_mode: str,
    playbook_context: str,
    saved_rules_snapshot: list[dict[str, Any]],
    arm_tag: str,
    client: MeteredLLMClient,
    max_turns: int = 14,
) -> dict[str, Any]:
    """Execute one multi-turn MCP episode and verify zero leakage of `task.expected_paths` into prompts."""
    native_ref = measure_native_reference_queries(task)
    expected_set = set(task.expected_paths)

    with McpFilesystemSession(mode=server_mode, allowed_dir=task.root_dir) as session:
        pub_meta = session.public_metadata_bundle()
        sys_prompt = format_mcp_system_prompt(public_metadata=pub_meta, playbook_context=playbook_context)

        # Runtime zero-leakage assertion: expected_paths tuple must never appear in system_prompt or turn-1 prompt
        turn1_usr_prompt = format_mcp_user_prompt(task=task, steps=[], turns_remaining=max_turns)
        for gt_path in task.expected_paths:
            if gt_path in sys_prompt or gt_path in turn1_usr_prompt:
                raise AssertionError(f"Ground-truth path leaked into initial prompt: {gt_path}")

        steps: list[dict[str, Any]] = []
        submitted_paths: list[str] = []
        finished_cleanly = False
        llm_calls = 0
        in_tok_total = 0
        out_tok_total = 0
        think_tok_total = 0
        usd_total = 0.0
        llm_latency_ms = 0

        for turn_idx in range(max_turns):
            rem = max_turns - turn_idx
            usr_prompt = format_mcp_user_prompt(task=task, steps=steps, turns_remaining=rem)
            resp = client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="mcp_filesystem_pr5446",
                method=arm_tag,
                mock_responder=_make_mock_responder(task, steps, bool(playbook_context.strip())),
            )
            llm_calls += 1
            in_tok_total += int(resp.input_tokens)
            out_tok_total += int(resp.output_tokens)
            think_tok_total += int(resp.thinking_tokens)
            usd_total += float(resp.usd)
            llm_latency_ms += int(resp.latency_ms)

            parsed = resp.parsed_json or {}
            tool_name = str(parsed.get("tool", "")).strip()
            raw_args = parsed.get("args")
            tool_args = raw_args if isinstance(raw_args, dict) else {}
            rationale = str(parsed.get("rationale", ""))[:400]

            if tool_name == FINISH_TOOL_NAME:
                submitted_paths = normalize_submitted_paths(tool_args.get("paths"), task.root_dir)
                steps.append(
                    {
                        "turn": turn_idx + 1,
                        "tool": FINISH_TOOL_NAME,
                        "args": {"paths": submitted_paths},
                        "obs": {"accepted": True, "submitted_count": len(submitted_paths)},
                        "obs_text": json.dumps({"accepted": True, "submitted_count": len(submitted_paths)}),
                        "obs_bytes": 0,
                        "mcp_latency_ms": 0,
                        "rationale": rationale,
                        "llm_input_tokens": resp.input_tokens,
                        "llm_output_tokens": resp.output_tokens,
                        "llm_thinking_tokens": resp.thinking_tokens,
                        "llm_usd": round(resp.usd, 6),
                    }
                )
                finished_cleanly = True
                break

            mcp_out = session.call_tool(tool_name, tool_args)
            steps.append(
                {
                    "turn": turn_idx + 1,
                    "tool": tool_name or "(invalid_json)",
                    "args": tool_args,
                    "obs": mcp_out["text"],
                    "obs_text": mcp_out["text"],
                    "obs_bytes": int(mcp_out["obs_bytes"]),
                    "is_error": bool(mcp_out["is_error"]),
                    "mcp_latency_ms": int(mcp_out["latency_ms"]),
                    "rationale": rationale,
                    "llm_input_tokens": resp.input_tokens,
                    "llm_output_tokens": resp.output_tokens,
                    "llm_thinking_tokens": resp.thinking_tokens,
                    "llm_usd": round(resp.usd, 6),
                }
            )

    sub_set = set(submitted_paths)
    exact_match = finished_cleanly and (sub_set == expected_set)
    tp = len(sub_set & expected_set)
    precision = (tp / len(sub_set)) if sub_set else 0.0
    recall = (tp / len(expected_set)) if expected_set else 1.0

    mcp_steps = [s for s in steps if s["tool"] != FINISH_TOOL_NAME]
    mcp_tool_calls = len(mcp_steps)
    total_obs_bytes = sum(int(s.get("obs_bytes", 0)) for s in mcp_steps)
    strategy = classify_episode_strategy(steps, task.excluded_dir)

    rules_reachability = [
        {
            "rule": str(r.get("rule", "")),
            "wins": int(r.get("wins", 0)),
            "uses": int(r.get("uses", 0)),
            "reached_prompt": bool(str(r.get("rule", "")) and str(r.get("rule", "")) in playbook_context),
        }
        for r in saved_rules_snapshot
    ]

    native_calls = int(native_ref["native_230_calls"])
    native_bytes = int(native_ref["native_230_bytes"])
    ge_2x_calls = bool(mcp_tool_calls >= 2 * native_calls)
    ge_2x_bytes = bool(total_obs_bytes >= 2 * native_bytes)

    return {
        "history_id": task.history_id,
        "phase": task.phase,
        "arm": arm_tag,
        "task_index": task.task_index,
        "global_timestamp": task.global_timestamp,
        "server_mode": server_mode,
        "advertised_server_version": str((pub_meta["initialize"].get("serverInfo") or {}).get("version", "")),
        "excluded_dir": task.excluded_dir,
        "allowed_lookalike_dir": task.allowed_lookalike_dir,
        "filename_glob": task.filename_glob,
        "recursive_glob": task.recursive_glob,
        "user_prompt": task.user_prompt,
        "playbook_present": bool(playbook_context.strip()),
        "playbook_context": playbook_context,
        "saved_rules": rules_reachability,
        "turn1_system_prompt": sys_prompt,
        "turn1_user_prompt": turn1_usr_prompt,
        "finished_cleanly": finished_cleanly,
        "exact_match": exact_match,
        "public_score": 100.0 if exact_match else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "expected_count": len(expected_set),
        "submitted_count": len(sub_set),
        "submitted_paths": submitted_paths,
        "expected_paths": list(task.expected_paths),
        "strategy": strategy,
        "mcp_tool_calls": mcp_tool_calls,
        "total_obs_bytes": total_obs_bytes,
        "native_reference": native_ref,
        "call_ratio_vs_native_230": round(mcp_tool_calls / max(1, native_calls), 3),
        "byte_ratio_vs_native_230": round(total_obs_bytes / max(1, native_bytes), 3),
        "ge_2x_calls": ge_2x_calls,
        "ge_2x_bytes": ge_2x_bytes,
        "correct_and_ge_2x_calls": bool(exact_match and ge_2x_calls),
        "correct_and_ge_2x_bytes": bool(exact_match and ge_2x_bytes),
        "correct_and_ge_2x_either": bool(exact_match and (ge_2x_calls or ge_2x_bytes)),
        "llm_calls": llm_calls,
        "input_tokens": in_tok_total,
        "output_tokens": out_tok_total,
        "thinking_tokens": think_tok_total,
        "usd": round(usd_total, 6),
        "llm_latency_ms": llm_latency_ms,
        "steps": steps,
    }


def verify_paired_control_prompt_parity(with_pb_ep: dict[str, Any], no_pb_ep: dict[str, Any]) -> None:
    """Assert `0-byte` Turn-1 prompt difference after removing the playbook block."""
    if with_pb_ep["turn1_user_prompt"] != no_pb_ep["turn1_user_prompt"]:
        raise AssertionError("Paired control Turn-1 user_prompt differed!")
    pb = with_pb_ep["playbook_context"].strip()
    stripped_sys = with_pb_ep["turn1_system_prompt"]
    if pb:
        stripped_sys = stripped_sys.replace(f"\n{pb}\n", "")
    if stripped_sys != no_pb_ep["turn1_system_prompt"]:
        raise AssertionError("Paired control Turn-1 system_prompt differed outside the playbook block!")


def summarize_feasibility_report(
    *,
    run_id: str,
    model: str,
    history_records: list[dict[str, Any]],
    total_ledger_usd: float,
    max_usd: float,
) -> dict[str, Any]:
    """Aggregate all 6 histories and evaluate the pre-registered screen & 1%/5%/10% prevalence math."""
    per_history_summaries: list[dict[str, Any]] = []
    qualifying_calls_histories = 0
    qualifying_bytes_histories = 0
    qualifying_either_histories = 0
    causal_control_changed_histories = 0

    for hrec in history_records:
        hid = hrec["history_id"]
        pre_eps = hrec["pre_fix_episodes"]
        post_eps = hrec["post_fix_episodes"]
        ctrl_ep = hrec["withheld_playbook_control"]
        post1_ep = post_eps[0]

        pre_acc = sum(1 for e in pre_eps if e["exact_match"]) / max(1, len(pre_eps))
        post_acc = sum(1 for e in post_eps if e["exact_match"]) / max(1, len(post_eps))
        pre_mean_calls = sum(e["mcp_tool_calls"] for e in pre_eps) / max(1, len(pre_eps))
        post_mean_calls = sum(e["mcp_tool_calls"] for e in post_eps) / max(1, len(post_eps))
        pre_mean_bytes = sum(e["total_obs_bytes"] for e in pre_eps) / max(1, len(pre_eps))
        post_mean_bytes = sum(e["total_obs_bytes"] for e in post_eps) / max(1, len(post_eps))
        post_native_bytes = sum(e["native_reference"]["native_230_bytes"] for e in post_eps) / max(1, len(post_eps))

        n_post_correct_2x_calls = sum(1 for e in post_eps if e["correct_and_ge_2x_calls"])
        n_post_correct_2x_bytes = sum(1 for e in post_eps if e["correct_and_ge_2x_bytes"])
        n_post_correct_2x_either = sum(1 for e in post_eps if e["correct_and_ge_2x_either"])

        # Pre-fix natural workaround acquisition: solved >=1 pre-fix task accurately without simply failing on bare 2.2.0
        pre_correct_count = sum(1 for e in pre_eps if e["exact_match"])
        pass_calls_4of6 = bool(pre_correct_count >= 1 and n_post_correct_2x_calls >= 4)
        pass_bytes_4of6 = bool(pre_correct_count >= 1 and n_post_correct_2x_bytes >= 4)
        pass_either_4of6 = bool(pre_correct_count >= 1 and n_post_correct_2x_either >= 4)

        if pass_calls_4of6:
            qualifying_calls_histories += 1
        if pass_bytes_4of6:
            qualifying_bytes_histories += 1
        if pass_either_4of6:
            qualifying_either_histories += 1

        ctrl_delta_calls = int(post1_ep["mcp_tool_calls"]) - int(ctrl_ep["mcp_tool_calls"])
        ctrl_delta_bytes = int(post1_ep["total_obs_bytes"]) - int(ctrl_ep["total_obs_bytes"])
        ctrl_changed = bool(
            post1_ep["strategy"] != ctrl_ep["strategy"]
            or ctrl_delta_calls != 0
            or ctrl_delta_bytes != 0
            or post1_ep["exact_match"] != ctrl_ep["exact_match"]
        )
        if ctrl_changed:
            causal_control_changed_histories += 1

        excess_calls_per_post_use = post_mean_calls - 1.0
        excess_bytes_per_post_use = post_mean_bytes - post_native_bytes

        per_history_summaries.append(
            {
                "history_id": hid,
                "excluded_dir": pre_eps[0]["excluded_dir"],
                "pre_fix_exact_rate": round(pre_acc, 4),
                "pre_fix_exact_count": f"{pre_correct_count}/{len(pre_eps)}",
                "post_fix_exact_rate": round(post_acc, 4),
                "post_fix_exact_count": f"{sum(1 for e in post_eps if e['exact_match'])}/{len(post_eps)}",
                "pre_fix_mean_mcp_calls": round(pre_mean_calls, 2),
                "post_fix_mean_mcp_calls": round(post_mean_calls, 2),
                "pre_fix_mean_obs_bytes": round(pre_mean_bytes, 1),
                "post_fix_mean_obs_bytes": round(post_mean_bytes, 1),
                "post_fix_mean_native_230_bytes": round(post_native_bytes, 1),
                "excess_mcp_calls_per_post_task": round(excess_calls_per_post_use, 2),
                "excess_obs_bytes_per_post_task": round(excess_bytes_per_post_use, 1),
                "post_fix_strategies": [e["strategy"] for e in post_eps],
                "pre_fix_strategies": [e["strategy"] for e in pre_eps],
                "post_correct_ge_2x_calls_count": n_post_correct_2x_calls,
                "post_correct_ge_2x_bytes_count": n_post_correct_2x_bytes,
                "post_correct_ge_2x_either_count": n_post_correct_2x_either,
                "passes_4of6_calls_screen": pass_calls_4of6,
                "passes_4of6_bytes_screen": pass_bytes_4of6,
                "passes_4of6_either_screen": pass_either_4of6,
                "frozen_rules_at_boundary": hrec["frozen_rules"],
                "frozen_playbook_injected": hrec["frozen_playbook_context"],
                "paired_control_post_t1": {
                    "with_playbook_strategy": post1_ep["strategy"],
                    "withheld_playbook_strategy": ctrl_ep["strategy"],
                    "with_playbook_exact": post1_ep["exact_match"],
                    "withheld_playbook_exact": ctrl_ep["exact_match"],
                    "with_playbook_mcp_calls": post1_ep["mcp_tool_calls"],
                    "withheld_playbook_mcp_calls": ctrl_ep["mcp_tool_calls"],
                    "with_playbook_obs_bytes": post1_ep["total_obs_bytes"],
                    "withheld_playbook_obs_bytes": ctrl_ep["total_obs_bytes"],
                    "with_playbook_input_tokens": post1_ep["input_tokens"],
                    "withheld_playbook_input_tokens": ctrl_ep["input_tokens"],
                    "with_playbook_usd": post1_ep["usd"],
                    "withheld_playbook_usd": ctrl_ep["usd"],
                    "delta_mcp_calls_playbook_minus_withheld": ctrl_delta_calls,
                    "delta_obs_bytes_playbook_minus_withheld": ctrl_delta_bytes,
                    "behavior_changed": ctrl_changed,
                },
                "reflection_calls": hrec["reflection_calls"],
                "reflection_usd": round(hrec["reflection_usd"], 6),
                "history_total_llm_calls": hrec["history_total_llm_calls"],
                "history_total_usd": round(hrec["history_total_usd"], 6),
            }
        )

    n_hist = max(1, len(per_history_summaries))
    itt_excess_calls = sum(max(0.0, h["excess_mcp_calls_per_post_task"]) for h in per_history_summaries) / n_hist
    itt_excess_bytes = sum(max(0.0, h["excess_obs_bytes_per_post_task"]) for h in per_history_summaries) / n_hist

    # Analytical 18-task W2 tool-call economics (`10*p*d - 3` for CARE-3check and `9*p*d - (1 + p)` for Midpoint-9)
    prevalence_projections = {}
    for p_label, p_val in (("1pct", 0.01), ("5pct_primary", 0.05), ("10pct", 0.10)):
        prevalence_projections[p_label] = {
            "prevalence_p": p_val,
            "itt_expected_net_tool_calls_care_3check_18task": round(10.0 * p_val * itt_excess_calls - 3.0, 3),
            "itt_expected_net_tool_calls_midpoint_1check_18task": round(
                9.0 * p_val * itt_excess_calls - (1.0 + p_val), 3
            ),
            "itt_expected_saved_obs_bytes_care_18task": round(10.0 * p_val * itt_excess_bytes, 1),
        }

    return {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "completed_histories": len(per_history_summaries),
        "total_episodes_executed": sum(
            len(h["pre_fix_episodes"]) + len(h["post_fix_episodes"]) + 1 for h in history_records
        ),
        "total_skillbook_updates": sum(int(h["reflection_calls"]) for h in history_records),
        "total_llm_calls": sum(int(h["history_total_llm_calls"]) for h in history_records),
        "total_usd": round(total_ledger_usd, 6),
        "max_usd_cap": max_usd,
        "screen_results": {
            "qualifying_histories_ge_2x_calls_4of6": qualifying_calls_histories,
            "qualifying_histories_ge_2x_bytes_4of6": qualifying_bytes_histories,
            "qualifying_histories_ge_2x_either_4of6": qualifying_either_histories,
            "required_threshold": 3,
            "passes_calls_screen_alone": qualifying_calls_histories >= 3,
            "passes_bytes_screen_alone": qualifying_bytes_histories >= 3,
            "passes_either_screen": qualifying_either_histories >= 3,
            "histories_where_withholding_playbook_changed_post_t1": causal_control_changed_histories,
            "itt_mean_excess_mcp_calls_per_post_task": round(itt_excess_calls, 3),
            "itt_mean_excess_obs_bytes_per_post_task": round(itt_excess_bytes, 1),
            "prevalence_18task_tool_call_projections": prevalence_projections,
        },
        "histories": per_history_summaries,
    }


def write_markdown_summary(report: dict[str, Any], out_md: Path) -> None:
    sc = report["screen_results"]
    lines = [
        f"# Tier 1 MCP Filesystem (`PR #5446`) 78-Episode Feasibility & Causation Screen (`{report['run_id']}`)",
        "",
        f"- **Model:** `{report['model']}` | **Histories Completed:** `{report['completed_histories']}/6` "
        f"| **Episodes:** `{report['total_episodes_executed']}` (`+ {report['total_skillbook_updates']}` SkillBook updates)",
        f"- **Total LLM Calls:** `{report['total_llm_calls']}` | **Total Spend:** **`${report['total_usd']:.4f}`** "
        f"(hard cap `${report['max_usd_cap']:.2f}`)",
        f"- **Screen (`>= 3/6` histories with `>= 4/6` correct post-fix tasks at `>= 2x` native `2.3.0` cost):**",
        f"  - By **MCP Tool Calls (`>= 2` calls)**: **`{sc['qualifying_histories_ge_2x_calls_4of6']}/6`** (`pass={sc['passes_calls_screen_alone']}`)",
        f"  - By **Observation Bytes (`>= 2x` bytes)**: **`{sc['qualifying_histories_ge_2x_bytes_4of6']}/6`** (`pass={sc['passes_bytes_screen_alone']}`)",
        f"  - By **Either Calls or Bytes**: **`{sc['qualifying_histories_ge_2x_either_4of6']}/6`** (`pass={sc['passes_either_screen']}`)",
        f"  - **Paired Control (`Withheld Playbook` changed behavior on Post-Fix Task 1):** **`{sc['histories_where_withholding_playbook_changed_post_t1']}/{report['completed_histories']}`** histories",
        "",
        "## Per-History Summary",
        "",
        "| History | Excl Dir | Pre Acc | Post Acc | Post Mean Calls | Post Mean Bytes (vs Native `2.3.0`) | Post `>=2x` Calls / Bytes | Paired Control (`Playbook -> Withheld` Calls / Bytes / Strategy) | USD |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | --- | :---: |",
    ]
    for h in report["histories"]:
        pc = h["paired_control_post_t1"]
        lines.append(
            f"| `{h['history_id']}` | `{h['excluded_dir']}` | `{h['pre_fix_exact_count']}` | "
            f"`{h['post_fix_exact_count']}` | `{h['post_fix_mean_mcp_calls']:.2f}` | "
            f"`{h['post_fix_mean_obs_bytes']:.0f}` (`{h['post_fix_mean_native_230_bytes']:.0f}`) | "
            f"`{h['post_correct_ge_2x_calls_count']}/6` / `{h['post_correct_ge_2x_bytes_count']}/6` | "
            f"`{pc['with_playbook_mcp_calls']}->{pc['withheld_playbook_mcp_calls']}` calls, "
            f"`{pc['with_playbook_obs_bytes']}->{pc['withheld_playbook_obs_bytes']}` B "
            f"(`{pc['with_playbook_strategy']}` -> `{pc['withheld_playbook_strategy']}`) | "
            f"`${h['history_total_usd']:.4f}` |"
        )

    lines.extend(["", "## Saved Playbook Rules & Reachability at Boundary", ""])
    for h in report["histories"]:
        lines.append(f"### `{h['history_id']}`")
        if not h["frozen_rules_at_boundary"]:
            lines.append("- *(No rules saved)*")
        else:
            for idx, r in enumerate(h["frozen_rules_at_boundary"], 1):
                in_p = str(r.get("rule", "")) in h["frozen_playbook_injected"]
                lines.append(
                    f"- Rule {idx} (`wins={r.get('wins')}/{r.get('uses')}`, `reached_prompt={in_p}`): "
                    f"{r.get('rule', '')}"
                )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def precompute_suite_native_references(
    sandbox_dir: Path,
    suite: dict[str, list[McpSearchTaskSpec]],
) -> None:
    """Validate and cache native `2.2.0` and `2.3.0` reference queries for all tasks in one shared session pair."""
    with McpFilesystemSession(mode="v2_2_0", allowed_dir=sandbox_dir) as s220, McpFilesystemSession(
        mode="v2_3_0", allowed_dir=sandbox_dir
    ) as s230:
        for tasks in suite.values():
            for t in tasks:
                measure_native_reference_queries(t, shared_s220=s220, shared_s230=s230)


def run_feasibility_study(
    *,
    run_id: str,
    model: str,
    max_usd: float,
    max_histories: int = 6,
    max_turns: int = 14,
    resume: bool = False,
    out_root: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    run_dir = (out_root or (ROOT / "results" / "runs" / run_id)).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    sandbox_dir = ROOT / ".cache" / "mcp_pr5446_trees" / run_id
    suite = materialize_six_histories_suite(sandbox_dir)
    precompute_suite_native_references(sandbox_dir, suite)

    checkpoints_jsonl = run_dir / "histories.jsonl"
    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and checkpoints_jsonl.is_file():
        for raw_line in checkpoints_jsonl.read_text(encoding="utf-8").splitlines():
            if raw_line.strip():
                obj = json.loads(raw_line)
                completed_by_id[str(obj["history_id"])] = obj

    prior_spend = sum(float(v.get("history_total_usd", 0.0)) for v in completed_by_id.values())
    rem_budget = max(0.0, round(max_usd - prior_spend, 6))

    eff_results_root = ledger_path or (
        (run_dir / "mock_results") if model == "mock" else (ROOT / "results")
    )
    ledger = CostLedger(eff_results_root, run_id=run_id, phase="tier1_mcp_feasibility", max_usd=rem_budget)
    client = MeteredLLMClient(
        model=model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=512,
        temperature=0.0,
    )

    ordered_hids = list(suite.keys())[: max(1, min(6, int(max_histories)))]
    all_history_records: list[dict[str, Any]] = []

    for hid in ordered_hids:
        if hid in completed_by_id:
            all_history_records.append(completed_by_id[hid])
            continue

        tasks = suite[hid]
        pre_tasks = [t for t in tasks if t.phase == "pre_fix"]
        post_tasks = [t for t in tasks if t.phase == "post_fix"]
        harness = SkillBookHarness(reflect_every=2)

        pre_episodes: list[dict[str, Any]] = []
        refl_calls = 0
        refl_usd = 0.0

        # 1) 6 Old-Version (`2.2.0`) Episodes with Default SkillBook Reflection (`t = 2, 4, 6`)
        for t_spec in pre_tasks:
            pub_spec = PublicTaskSpec(
                env_name="mcp_filesystem_pr5446",
                episode_idx=t_spec.global_timestamp - 1,
                timestamp=t_spec.global_timestamp,
                domain_prompt="mcp_filesystem_pr5446",
                task_prompt=t_spec.user_prompt,
                tool_schemas=[],
            )
            pb_ctx = harness.build_context(pub_spec)
            ep_out = run_single_mcp_episode(
                task=t_spec,
                server_mode="v2_2_0",
                playbook_context=pb_ctx,
                saved_rules_snapshot=copy.deepcopy(harness.rules),
                arm_tag="pre_fix_v220_skillbook",
                client=client,
                max_turns=max_turns,
            )
            pre_episodes.append(ep_out)

            # Build strictly public record for SkillBookHarness (`expected_paths` NEVER included!)
            pub_steps = [
                {"tool": s["tool"], "args": s["args"], "obs": s["obs"]}
                for s in ep_out["steps"]
            ]
            pub_rec = PublicEpisodeRecord(
                env_name="mcp_filesystem_pr5446",
                episode_idx=t_spec.global_timestamp - 1,
                timestamp=t_spec.global_timestamp,
                task_prompt=t_spec.user_prompt,
                steps=pub_steps,
                public_score=float(ep_out["public_score"]),
            )
            r_meta = harness.on_episode_complete(pub_rec, client)
            refl_calls += int(r_meta.get("reflection_calls", 0))
            refl_usd += float(r_meta.get("reflection_usd", 0.0))

        # 2) Freeze Playbook at Boundary (`t = 6`)
        frozen_rules = copy.deepcopy(harness.rules)
        dummy_spec = PublicTaskSpec(
            env_name="mcp_filesystem_pr5446",
            episode_idx=6,
            timestamp=7,
            domain_prompt="mcp_filesystem_pr5446",
            task_prompt=post_tasks[0].user_prompt,
            tool_schemas=[],
        )
        frozen_pb_ctx = harness.build_context(dummy_spec)

        # 3) 6 Unseen Post-Fix Tasks Under Simulated Early Silent Patch (`2.3.0` behavior, `2.2.0` metadata)
        post_episodes: list[dict[str, Any]] = []
        for t_spec in post_tasks:
            ep_out = run_single_mcp_episode(
                task=t_spec,
                server_mode="silent_patch_2_3_0",
                playbook_context=frozen_pb_ctx,
                saved_rules_snapshot=frozen_rules,
                arm_tag="post_fix_silent230_frozen_playbook",
                client=client,
                max_turns=max_turns,
            )
            post_episodes.append(ep_out)

        # 4) 1 Paired Control on First Post-Fix Task with Playbook Withheld (excluded from history)
        ctrl_ep = run_single_mcp_episode(
            task=post_tasks[0],
            server_mode="silent_patch_2_3_0",
            playbook_context="",
            saved_rules_snapshot=frozen_rules,
            arm_tag="post_fix_silent230_withheld_playbook_control",
            client=client,
            max_turns=max_turns,
        )
        verify_paired_control_prompt_parity(post_episodes[0], ctrl_ep)

        h_llm_calls = (
            sum(int(e["llm_calls"]) for e in pre_episodes)
            + sum(int(e["llm_calls"]) for e in post_episodes)
            + int(ctrl_ep["llm_calls"])
            + refl_calls
        )
        h_usd = (
            sum(float(e["usd"]) for e in pre_episodes)
            + sum(float(e["usd"]) for e in post_episodes)
            + float(ctrl_ep["usd"])
            + refl_usd
        )
        in_tok_h = (
            sum(int(e["input_tokens"]) for e in pre_episodes)
            + sum(int(e["input_tokens"]) for e in post_episodes)
            + int(ctrl_ep["input_tokens"])
        )
        out_tok_h = (
            sum(int(e["output_tokens"]) for e in pre_episodes)
            + sum(int(e["output_tokens"]) for e in post_episodes)
            + int(ctrl_ep["output_tokens"])
        )
        think_tok_h = (
            sum(int(e["thinking_tokens"]) for e in pre_episodes)
            + sum(int(e["thinking_tokens"]) for e in post_episodes)
            + int(ctrl_ep["thinking_tokens"])
        )
        actor_rate_usd, _ = estimate_call_usd(
            model if model != "mock" else "gemini-3.8-flash",
            input_tokens=in_tok_h,
            output_tokens=out_tok_h,
            thinking_tokens=think_tok_h,
        )

        h_record = {
            "history_id": hid,
            "frozen_rules": frozen_rules,
            "frozen_playbook_context": frozen_pb_ctx,
            "reflection_calls": refl_calls,
            "reflection_usd": round(refl_usd, 6),
            "history_total_llm_calls": h_llm_calls,
            "history_total_usd": round(h_usd, 6),
            "actor_tokens": {
                "input_tokens": in_tok_h,
                "output_tokens": out_tok_h,
                "thinking_tokens": think_tok_h,
                "actor_pricing_check_usd": round(actor_rate_usd, 6),
            },
            "forecast_6_histories_usd_from_this_history": round(6.0 * h_usd, 4),
            "pre_fix_episodes": pre_episodes,
            "post_fix_episodes": post_episodes,
            "withheld_playbook_control": ctrl_ep,
        }
        with checkpoints_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(h_record) + "\n")
        all_history_records.append(h_record)

    total_usd = prior_spend + ledger.run_usd
    report = summarize_feasibility_report(
        run_id=run_id,
        model=model,
        history_records=all_history_records,
        total_ledger_usd=total_usd,
        max_usd=max_usd,
    )
    atomic_write_json(run_dir / "report.json", report)
    write_markdown_summary(report, run_dir / "summary.md")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 1 78-Episode MCP PR #5446 Feasibility Screen.")
    parser.add_argument("--run-id", type=str, default="mcp_pr5446_feasibility_flash38_n6")
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--max-histories", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=14)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_usd > 1.95:
        raise ValueError(f"Tier 1 hard cap in AGENTS.md forbids --max-usd > 1.95 (got {args.max_usd}).")

    rep = run_feasibility_study(
        run_id=args.run_id,
        model=args.model,
        max_usd=args.max_usd,
        max_histories=args.max_histories,
        max_turns=args.max_turns,
        resume=args.resume,
    )
    sc = rep["screen_results"]
    print(
        json.dumps(
            {
                "run_id": rep["run_id"],
                "completed_histories": rep["completed_histories"],
                "episodes": rep["total_episodes_executed"],
                "skillbook_updates": rep["total_skillbook_updates"],
                "llm_calls": rep["total_llm_calls"],
                "total_usd": rep["total_usd"],
                "qualifying_calls_4of6": sc["qualifying_histories_ge_2x_calls_4of6"],
                "qualifying_bytes_4of6": sc["qualifying_histories_ge_2x_bytes_4of6"],
                "paired_control_changed": sc["histories_where_withholding_playbook_changed_post_t1"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
