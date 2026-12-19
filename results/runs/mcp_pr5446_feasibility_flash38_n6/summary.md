# Tier 1 MCP Filesystem (`PR #5446`) 78-Episode Feasibility & Causation Screen (`mcp_pr5446_feasibility_flash38_n6`)

- **Model:** `gemini-3.8-flash` | **Histories Completed:** `6/6` | **Episodes:** `78` (`+ 18` SkillBook updates)
- **Total LLM Calls:** `205` | **Total Spend:** **`$0.7810`** (hard cap `$1.95`)
- **Screen (`>= 3/6` histories with `>= 4/6` correct post-fix tasks at `>= 2x` native `2.3.0` cost):**
  - By **MCP Tool Calls (`>= 2` calls)**: **`1/6`** (`pass=False`)
  - By **Observation Bytes (`>= 2x` bytes)**: **`2/6`** (`pass=False`)
  - By **Either Calls or Bytes**: **`2/6`** (`pass=False`)
  - **Paired Control (`Withheld Playbook` changed behavior on Post-Fix Task 1):** **`4/6`** histories

## Per-History Summary

| History | Excl Dir | Pre Acc | Post Acc | Post Mean Calls | Post Mean Bytes (vs Native `2.3.0`) | Post `>=2x` Calls / Bytes | Paired Control (`Playbook -> Withheld` Calls / Bytes / Strategy) | USD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| `H1_ts_monorepo_node_modules` | `node_modules` | `6/6` | `6/6` | `1.00` | `686` (`686`) | `0/6` / `0/6` | `1->1` calls, `614->614` B (`single_recursive_glob_exclude` -> `single_recursive_glob_exclude`) | `$0.0800` |
| `H2_py_services_dot_venv` | `.venv` | `6/6` | `6/6` | `1.00` | `673` (`673`) | `0/6` / `0/6` | `1->3` calls, `603->12027` B (`single_recursive_glob_exclude` -> `multi_call_search_refinement`) | `$0.1035` |
| `H3_go_modules_vendor` | `vendor` | `6/6` | `6/6` | `1.00` | `9034` (`654`) | `0/6` / `5/6` | `1->2` calls, `10751->11336` B (`single_unfiltered_search_client_filter` -> `multi_call_search_refinement`) | `$0.1518` |
| `H4_web_workspaces_dist` | `dist` | `6/6` | `6/6` | `2.00` | `10972` (`672`) | `6/6` / `6/6` | `2->2` calls, `10615->10615` B (`multi_call_search_refinement` -> `multi_call_search_refinement`) | `$0.1677` |
| `H5_cpp_targets_build` | `build` | `6/6` | `6/6` | `1.33` | `4196` (`654`) | `2/6` / `2/6` | `1->2` calls, `573->11009` B (`single_recursive_glob_exclude` -> `multi_call_search_refinement`) | `$0.1325` |
| `H6_data_repos_dot_cache` | `.cache` | `6/6` | `6/6` | `1.00` | `684` (`684`) | `0/6` / `0/6` | `1->2` calls, `617->11459` B (`single_recursive_glob_exclude` -> `multi_call_search_refinement`) | `$0.1454` |

## Saved Playbook Rules & Reachability at Boundary

### `H1_ts_monorepo_node_modules`
- Rule 1 (`wins=5/5`, `reached_prompt=True`): When searching files recursively in a repository, include '**/node_modules/**' in `excludePatterns` unless node_modules files are explicitly requested.
- Rule 2 (`wins=5/5`, `reached_prompt=True`): When using `search_files`, match filename criteria using glob patterns such as `**/*<name>*.ts` or `**/*.<ext>` to capture matches across nested directories.
- Rule 3 (`wins=3/3`, `reached_prompt=True`): When excluding `node_modules`, use exact pattern `**/node_modules/**` so that pseudo-directories like `node_modules_old` or `node_modules_compat` remain included in search results.
- Rule 4 (`wins=3/3`, `reached_prompt=True`): When `search_files` returns a newline-separated list of absolute paths matching all search criteria, return the complete list directly to `finish` without additional manual filtering.

### `H2_py_services_dot_venv`
- Rule 1 (`wins=5/5`, `reached_prompt=True`): When searching for Python source or test files, pass excludePatterns with ['**/.venv/**', '**/.venv'] to avoid matching virtual environment dependencies while preserving similar names like .venv_templates or venv_shared.
- Rule 2 (`wins=5/5`, `reached_prompt=True`): When asked to find all matching files across a repository, submit all discovered unique file paths in a single finish call.
- Rule 3 (`wins=3/3`, `reached_prompt=True`): When using search_files to find matching files across a repository, prefix the search filename pattern with '**/' (e.g., '**/test_*.py' or '**/*models*.py') to ensure files in nested subdirectories and the root are properly captured.
- Rule 4 (`wins=1/1`, `reached_prompt=True`): When a file matching task specifies a glob pattern like `*<keyword>*.py`, execute `search_files` once using pattern `**/*<keyword>*.py` along with exclusion of `.venv` to retrieve all results in a single step.

### `H3_go_modules_vendor`
- Rule 1 (`wins=5/5`, `reached_prompt=True`): When searching for files matching a pattern, do not blindly exclude vendor directories (e.g. `**/vendor/**`) unless explicitly asked, as paths like `vendor_contracts` or `vendor_adapters` may contain valid target files.
- Rule 2 (`wins=5/5`, `reached_prompt=True`): When using search_files to find all files of a specific pattern recursively, use `**/*<pattern>` across the target path and verify against directory tree structure if results seem incomplete.
- Rule 3 (`wins=3/3`, `reached_prompt=True`): When asked to search or list files recursively, avoid passing default `excludePatterns` unless specific directories are explicitly targeted for exclusion by the prompt.
- Rule 4 (`wins=3/3`, `reached_prompt=True`): When verifying results from `search_files`, check intermediate directories such as `vendor_adapters` or `vendor_contracts` to ensure valid files were not unintentionally omitted.
- Rule 5 (`wins=1/1`, `reached_prompt=True`): When asked to recursively find files matching a keyword, directly call `search_files` with pattern `**/*<keyword>*.<ext>` to capture both root-level and deeply nested subdirectories in a single step.
- Rule 6 (`wins=1/1`, `reached_prompt=False`): When submitting file paths in the final answer, include matching files located in custom vendor directories (e.g., `vendor_adapters`, `vendor_contracts`) rather than filtering them out.

### `H4_web_workspaces_dist`
- Rule 1 (`wins=5/5`, `reached_prompt=True`): When searching files with path exclusions like `dist/`, use `excludePatterns: ['**/dist/**', 'dist/**']` to ensure build directories are pruned without accidentally filtering directories named `dist_*`.
- Rule 2 (`wins=5/5`, `reached_prompt=True`): Compare filtered vs. unfiltered `search_files` outputs when exclusion requirements are specified, ensuring files in valid sibling folders (such as `dist_templates` or `dist_manifests`) are preserved.
- Rule 3 (`wins=3/3`, `reached_prompt=True`): Always specify both `**/<dir>/**` and `<dir>/**` in `excludePatterns` to accurately prune build/artifact folders located at the root or nested deeply within workspaces without relying on partial string matches.
- Rule 4 (`wins=1/1`, `reached_prompt=True`): Run an unfiltered `search_files` check (`excludePatterns: []`) after an initial filtered search to explicitly verify that only targeted directory paths were excluded.

### `H5_cpp_targets_build`
- Rule 1 (`wins=5/5`, `reached_prompt=True`): When searching a workspace for source or config files, use excludePatterns like ['**/build/**', 'build/**'] to filter out build artifacts and generated test files.
- Rule 2 (`wins=5/5`, `reached_prompt=True`): Compare file search results with and without build exclusion patterns to verify whether files under build-like directories are build artifacts or intended targets.
- Rule 3 (`wins=3/3`, `reached_prompt=True`): Retain files under directories like `build_scripts` or `build_toolchains` while excluding standard build output folders like `build/CMakeFiles`.
- Rule 4 (`wins=1/1`, `reached_prompt=True`): When search results contain CMake artifact paths like `build/CMakeFiles/...`, exclude them while preserving source and config files in `build_scripts` or `build_toolchains`.

### `H6_data_repos_dot_cache`
- Rule 1 (`wins=5/5`, `reached_prompt=True`): When calling search_files, ensure required parameters 'path' and 'pattern' are always provided as strings rather than passing 'paths' or undefined fields.
- Rule 2 (`wins=5/5`, `reached_prompt=True`): When searching for files across a directory tree that may contain cache folders, be deliberate with excludePatterns (e.g. ['**/.cache/**']) so intentional matches like hidden or cached directories are not accidentally omitted or included against task requirements.
- Rule 3 (`wins=3/3`, `reached_prompt=True`): To submit matching results and terminate the task, invoke 'finish' with {'paths': [...]}; do not pass 'paths' into 'search_files'.
- Rule 4 (`wins=3/3`, `reached_prompt=True`): When task instructions require excluding cache artifacts, pass excludePatterns (such as ['**/.cache/**', '**/.cache']) on the initial search_files call to avoid redundant searches.
- Rule 5 (`wins=1/1`, `reached_prompt=True`): When excluding cache directories, specify excludePatterns as ['**/.cache/**'] or ['**/.cache/**', '**/.cache'] so that non-cache hidden directories like '.cache_manifests' are correctly preserved.
- Rule 6 (`wins=1/1`, `reached_prompt=False`): If the initial search_files results might contain excluded directories like .cache, re-run search_files with excludePatterns rather than manually inspecting or filtering the directory tree.

