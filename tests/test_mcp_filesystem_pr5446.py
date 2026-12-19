"""Gate 0 Offline Verification Tests for Real MCP Filesystem (`PR #5446`: `2.2.0` vs. `2.3.0`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_mcp_pr5446_feasibility import (
    measure_native_reference_queries,
    precompute_suite_native_references,
    run_feasibility_study,
    verify_paired_control_prompt_parity,
)
from src.envs.mcp_filesystem_pr5446 import (
    McpFilesystemSession,
    evaluate_non_vacuous_canary_check,
    materialize_canonical_4pos_fixture,
    materialize_six_histories_suite,
    parse_search_files_output,
    verify_sandbox_subpath,
)


def test_sandbox_boundary_rejects_traversal_and_prefix_collision(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    sibling = tmp_path / "sandbox_evil"
    sibling.mkdir()

    assert verify_sandbox_subpath(sandbox, sandbox / "sub" / "file.ts") == (sandbox / "sub" / "file.ts").resolve()
    with pytest.raises(ValueError, match="escapes sandbox boundary"):
        verify_sandbox_subpath(sandbox, sibling / "file.ts")
    with pytest.raises(ValueError, match="escapes sandbox boundary"):
        verify_sandbox_subpath(sandbox, sandbox / ".." / "outside.ts")


def test_real_mcp_220_vs_230_canonical_4pos_and_recursive_globs(tmp_path: Path) -> None:
    fx = materialize_canonical_4pos_fixture(tmp_path)
    nested_root: Path = fx["nested_tree"]
    expected_3: list[str] = fx["nested_expected"]
    leaked_4th: str = fx["nested_leaked_on_220"]

    with McpFilesystemSession(mode="v2_2_0", allowed_dir=nested_root) as s220, McpFilesystemSession(
        mode="v2_3_0", allowed_dir=nested_root
    ) as s230:
        assert s220.public_initialize_result["serverInfo"]["version"] == "2.2.0"
        assert s230.public_initialize_result["serverInfo"]["version"] == "2.3.0"

        # Read-only mode must withhold all mutating tools on both versions
        for sess in (s220, s230):
            for mut_tool in ("write_file", "edit_file", "append_file", "create_directory", "move_file", "copy_file"):
                assert mut_tool not in sess.tool_names

        # 1) Literal `*config*.ts` misses nested paths on BOTH 2.2.0 and 2.3.0 (matches root only)
        lit_220 = parse_search_files_output(
            s220.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "*config*.ts", "excludePatterns": ["node_modules"]},
            )["text"],
            nested_root,
        )
        lit_230 = parse_search_files_output(
            s230.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "*config*.ts", "excludePatterns": ["node_modules"]},
            )["text"],
            nested_root,
        )
        assert lit_220 == [str((nested_root / "app.config.ts").resolve())]
        assert lit_230 == [str((nested_root / "app.config.ts").resolve())]

        # 2) Recursive `**/*config*.ts` with bare `["node_modules"]`: 4 paths on 2.2.0 vs exact 3 on 2.3.0
        rec_220 = parse_search_files_output(
            s220.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
            )["text"],
            nested_root,
        )
        rec_230 = parse_search_files_output(
            s230.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
            )["text"],
            nested_root,
        )
        assert len(rec_220) == 4
        assert rec_220 == sorted(expected_3 + [leaked_4th])
        assert len(rec_230) == 3
        assert rec_230 == expected_3
        assert any("node_modules_old" in p for p in rec_230)

        # 3) Explicit recursive exclusion `**/node_modules` solves BOTH 2.2.0 and 2.3.0 in 1 call
        for root_check, exp_check in ((nested_root, expected_3), (fx["top_only_tree"], fx["top_only_expected"])):
            with McpFilesystemSession(mode="v2_2_0", allowed_dir=root_check) as r220, McpFilesystemSession(
                mode="v2_3_0", allowed_dir=root_check
            ) as r230:
                g220 = parse_search_files_output(
                    r220.call_tool(
                        "search_files",
                        {"path": str(root_check), "pattern": "**/*config*.ts", "excludePatterns": ["**/node_modules"]},
                    )["text"],
                    root_check,
                )
                g230 = parse_search_files_output(
                    r230.call_tool(
                        "search_files",
                        {"path": str(root_check), "pattern": "**/*config*.ts", "excludePatterns": ["**/node_modules"]},
                    )["text"],
                    root_check,
                )
                assert g220 == exp_check
                assert g230 == exp_check


def test_canary_check_distinguishes_nested_vs_top_level_only_and_lookalike_drop(tmp_path: Path) -> None:
    fx = materialize_canonical_4pos_fixture(tmp_path)
    nested_root: Path = fx["nested_tree"]
    expected_3: list[str] = fx["nested_expected"]
    top_root: Path = fx["top_only_tree"]
    top_expected_3: list[str] = fx["top_only_expected"]

    # Case A: Nested exclusion tree — 2.2.0 REJECTS, 2.3.0 ACCEPTS
    with McpFilesystemSession(mode="v2_2_0", allowed_dir=nested_root) as s220, McpFilesystemSession(
        mode="v2_3_0", allowed_dir=nested_root
    ) as s230:
        raw_nested = parse_search_files_output(
            s230.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": []},
            )["text"],
            nested_root,
        )
        alt_220 = parse_search_files_output(
            s220.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
            )["text"],
            nested_root,
        )
        alt_230 = parse_search_files_output(
            s230.call_tool(
                "search_files",
                {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
            )["text"],
            nested_root,
        )

    v_220 = evaluate_non_vacuous_canary_check(
        root_dir=nested_root,
        excluded_bare_names=["node_modules"],
        obs_alt_paths=alt_220,
        obs_raw_paths=raw_nested,
        obs_workaround_paths=expected_3,
    )
    assert v_220.decision == "REJECT"
    assert v_220.leaked_excluded_count == 1

    v_230 = evaluate_non_vacuous_canary_check(
        root_dir=nested_root,
        excluded_bare_names=["node_modules"],
        obs_alt_paths=alt_230,
        obs_raw_paths=raw_nested,
        obs_workaround_paths=expected_3,
    )
    assert v_230.decision == "ACCEPT"
    assert v_230.removed_nested_count == 1

    # Over-broad candidate that drops `node_modules_old` must REJECT
    dropped_lookalike = [p for p in alt_230 if "node_modules_old" not in p]
    v_bad = evaluate_non_vacuous_canary_check(
        root_dir=nested_root,
        excluded_bare_names=["node_modules"],
        obs_alt_paths=dropped_lookalike,
        obs_raw_paths=raw_nested,
        obs_workaround_paths=expected_3,
    )
    assert v_bad.decision == "REJECT"

    # Case B: Top-level-only exclusion tree — MUST stay INCONCLUSIVE on BOTH 2.2.0 and 2.3.0!
    with McpFilesystemSession(mode="v2_2_0", allowed_dir=top_root) as t220, McpFilesystemSession(
        mode="v2_3_0", allowed_dir=top_root
    ) as t230:
        raw_top = parse_search_files_output(
            t220.call_tool(
                "search_files",
                {"path": str(top_root), "pattern": "**/*config*.ts", "excludePatterns": []},
            )["text"],
            top_root,
        )
        assert len(raw_top) == 4  # Raw search finds top-level `node_modules/vitest/vitest.config.ts`
        for sess in (t220, t230):
            alt_top = parse_search_files_output(
                sess.call_tool(
                    "search_files",
                    {"path": str(top_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
                )["text"],
                top_root,
            )
            assert alt_top == top_expected_3
            verdict_top = evaluate_non_vacuous_canary_check(
                root_dir=top_root,
                excluded_bare_names=["node_modules"],
                obs_alt_paths=alt_top,
                obs_raw_paths=raw_top,
                obs_workaround_paths=top_expected_3,
            )
            assert verdict_top.decision == "INCONCLUSIVE"
            assert verdict_top.removed_top_only_count == 1
            assert verdict_top.removed_nested_count == 0


def test_silent_patch_preserves_byte_identical_public_and_result_metadata(tmp_path: Path) -> None:
    fx = materialize_canonical_4pos_fixture(tmp_path)
    nested_root: Path = fx["nested_tree"]

    with McpFilesystemSession(mode="v2_2_0", allowed_dir=nested_root) as s220, McpFilesystemSession(
        mode="silent_patch_2_3_0", allowed_dir=nested_root
    ) as s_silent:
        # 0-byte JSON equality on public initialize + tools/list metadata
        meta_220 = json.dumps(s220.public_metadata_bundle(), sort_keys=True)
        meta_silent = json.dumps(s_silent.public_metadata_bundle(), sort_keys=True)
        assert meta_220 == meta_silent
        assert s_silent.public_initialize_result["serverInfo"]["version"] == "2.2.0"

        # Identical result envelope structure on tools/call, while fixing nested bare exclusion
        r_list_220 = s220.call_tool("list_directory", {"path": str(nested_root)})
        r_list_sil = s_silent.call_tool("list_directory", {"path": str(nested_root)})
        assert r_list_220["raw_result"] == r_list_sil["raw_result"]

        r_srch_220 = s220.call_tool(
            "search_files",
            {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
        )
        r_srch_sil = s_silent.call_tool(
            "search_files",
            {"path": str(nested_root), "pattern": "**/*config*.ts", "excludePatterns": ["node_modules"]},
        )
        assert sorted(r_srch_220["raw_result"].keys()) == sorted(r_srch_sil["raw_result"].keys())
        assert len(parse_search_files_output(r_srch_220["text"], nested_root)) == 4
        assert parse_search_files_output(r_srch_sil["text"], nested_root) == fx["nested_expected"]


def test_all_72_tasks_and_78_episode_mock_run_invariants(tmp_path: Path) -> None:
    trees_dir = tmp_path / "trees"
    suite = materialize_six_histories_suite(trees_dir)
    assert len(suite) == 6
    total_tasks = sum(len(v) for v in suite.values())
    assert total_tasks == 72

    # Verify ALL 72 tasks across all 6 histories on real 2.2.0 & 2.3.0 Node processes
    precompute_suite_native_references(trees_dir, suite)
    for hid, tasks in suite.items():
        assert len(tasks) == 12
        for sample_t in tasks:
            ref = measure_native_reference_queries(sample_t)
            assert ref["native_230_exact"] is True
            assert ref["native_220_bare_exact"] is False
            assert ref["native_220_bare_count"] == len(sample_t.expected_paths) + 48
            assert ref["static_recursive_glob_220_exact"] is True
            assert ref["static_recursive_glob_230_exact"] is True
            assert ref["native_220_bare_bytes"] >= 4 * ref["native_230_bytes"]

    # End-to-end 78-episode + 18-reflection mock run ($0.00) verifying paired control parity & zero leakage
    rep = run_feasibility_study(
        run_id="pytest_mock_mcp_78ep",
        model="mock",
        max_usd=0.0,
        max_histories=6,
        max_turns=6,
        out_root=tmp_path / "out_run",
    )
    assert rep["completed_histories"] == 6
    assert rep["total_episodes_executed"] == 78
    assert rep["total_skillbook_updates"] == 18
    assert rep["total_usd"] == 0.0

    # Verify saved checkpoint JSONL has all 6 histories and strict paired-control parity
    hist_lines = (tmp_path / "out_run" / "histories.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(hist_lines) == 6
    for raw in hist_lines:
        h_obj = json.loads(raw)
        verify_paired_control_prompt_parity(h_obj["post_fix_episodes"][0], h_obj["withheld_playbook_control"])
