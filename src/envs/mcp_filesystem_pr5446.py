"""Real MCP Filesystem (`PR #5446`: `2.2.0` -> `2.3.0`) Environment, Check Predicate, and 6-History Suite.

Implements Gate 0 and the Tier 1 78-episode feasibility & causation screen signed off in
`setup-debates/2026-12-12-checking-overlooked-alternatives.md`:
  - Drives the real published `@modelcontextprotocol/server-filesystem@2.2.0` (pre-PR #5446) and
    `@modelcontextprotocol/server-filesystem@2.3.0` (post-PR #5446) packages over `stdio` JSON-RPC 2.0
    in `--read-only` mode (`shell=False`, strict sandbox boundary verification).
  - Supports `"v2_2_0"`, `"v2_3_0"`, and `"silent_patch_2_3_0"` (where `initialize` and `tools/list`
    metadata are byte-for-byte identical to `"v2_2_0"`, while `tools/call` executes on `"v2_3_0"`).
  - Implements the non-vacuous canary check requiring exact workaround equivalence, removal of all and
    only excluded paths, and at least one match under a *nested* excluded directory (returning
    `"INCONCLUSIVE"` on vacuous or top-level-only exclusion trees).
  - Builds 6 distinct 12-task histories (`6` pre-fix + `6` unseen post-fix trees per history) with
    independent external ground-truth sets `expected_paths` kept strictly out of all model inputs.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
MCP_CACHE_DIR = ROOT_DIR / ".cache" / "mcp_filesystem"

_PREFERRED_NODE_BINS = (
    "/home/xz479/.nvm/versions/node/v24.22.3/bin/node",
    "/home/xz479/.nvm/versions/node/v22.0.0/bin/node",
    "/home/xz479/.nvm/versions/node/v20.0.0/bin/node",
    "/home/xz479/.nvm/versions/node/v18.17.0/bin/node",
    "/usr/bin/node",
)

VALID_SERVER_MODES = ("v2_2_0", "v2_3_0", "silent_patch_2_3_0")


def resolve_node_binary() -> str:
    """Resolve an executable `node` binary from a strict allow-list (`CWE-78` mitigation)."""
    for candidate in _PREFERRED_NODE_BINS:
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    found = shutil.which("node")
    if found:
        p = Path(found).resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    raise RuntimeError("No executable `node` binary found on system.")


def verify_sandbox_subpath(sandbox_root: Path, candidate: Path) -> Path:
    """Strictly verify `candidate` resolves inside `sandbox_root` (`CWE-22` trailing-sep check)."""
    base_res = sandbox_root.resolve()
    cand_res = candidate.resolve()
    base_prefix = str(base_res) + os.sep
    if cand_res != base_res and not str(cand_res).startswith(base_prefix):
        raise ValueError(f"Path '{cand_res}' escapes sandbox boundary '{base_res}'.")
    return cand_res


def ensure_pinned_mcp_servers_installed(cache_dir: Path = MCP_CACHE_DIR) -> dict[str, Path]:
    """Verify (or install with `--save-exact --ignore-scripts`) pinned `2.2.0` and `2.3.0` servers."""
    node_bin = Path(resolve_node_binary())
    npm_cand = node_bin.parent / "npm"
    npm_bin = str(npm_cand) if npm_cand.is_file() else (shutil.which("npm") or "")

    specs = {
        "v2_2_0": ("2.2.0", cache_dir / "v2_2_0"),
        "v2_3_0": ("2.3.0", cache_dir / "v2_3_0"),
    }
    entrypoints: dict[str, Path] = {}
    for key, (exact_ver, subdir) in specs.items():
        pkg_dir = subdir / "node_modules" / "@modelcontextprotocol" / "server-filesystem"
        entry = pkg_dir / "dist" / "index.js"
        pkg_json = pkg_dir / "package.json"
        if not (entry.is_file() and pkg_json.is_file()):
            if not npm_bin:
                raise RuntimeError(f"Missing pinned MCP server {exact_ver} at {entry} and `npm` unavailable.")
            subdir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["PATH"] = f"{node_bin.parent}:{env.get('PATH', '')}"
            if not (subdir / "package.json").is_file():
                subprocess.run(
                    [npm_bin, "init", "-y"],
                    cwd=str(subdir),
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            subprocess.run(
                [
                    npm_bin,
                    "install",
                    "--save-exact",
                    "--ignore-scripts",
                    "--no-audit",
                    "--no-fund",
                    f"@modelcontextprotocol/server-filesystem@{exact_ver}",
                ],
                cwd=str(subdir),
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        meta = json.loads(pkg_json.read_text(encoding="utf-8"))
        actual_ver = str(meta.get("version", ""))
        if actual_ver != exact_ver:
            raise RuntimeError(f"Expected MCP filesystem version {exact_ver} in {pkg_json}, got '{actual_ver}'.")
        entrypoints[key] = entry.resolve()
    return entrypoints


class _RawStdioMcpProcess:
    """Minimal synchronous newline-delimited JSON-RPC 2.0 client over `stdio` (`shell=False`)."""

    def __init__(self, *, node_bin: str, entry_js: Path, allowed_dir: Path) -> None:
        resolved_dir = allowed_dir.resolve()
        if not resolved_dir.is_dir():
            raise ValueError(f"Allowed directory does not exist: {resolved_dir}")
        self._proc = subprocess.Popen(
            [node_bin, str(entry_js.resolve()), "--read-only", str(resolved_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            shell=False,
        )
        self._next_id = 1
        self._lock = threading.Lock()
        self._stderr_lines: list[str] = []
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        self.initialize_result: dict[str, Any] = self.request(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "care-mcp-feasibility-harness", "version": "1.0.0"},
            },
        )
        self.notify("notifications/initialized", {})
        self.tools_list_result: dict[str, Any] = self.request("tools/list", {})

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            if len(self._stderr_lines) < 50:
                self._stderr_lines.append(line.rstrip("\n"))

    def notify(self, method: str, params: dict[str, Any]) -> None:
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        with self._lock:
            if self._proc.stdin is None or self._proc.poll() is not None:
                raise RuntimeError(f"MCP server terminated unexpectedly: {self._stderr_lines[-5:]}")
            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._proc.stdin is None or self._proc.stdout is None or self._proc.poll() is not None:
                raise RuntimeError(f"MCP server not running: {self._stderr_lines[-5:]}")
            req_id = self._next_id
            self._next_id += 1
            msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError(
                        f"EOF waiting for JSON-RPC id={req_id} ({method}). stderr={self._stderr_lines[-5:]}"
                    )
                line_s = line.strip()
                if not line_s:
                    continue
                payload = json.loads(line_s)
                if payload.get("id") == req_id:
                    if "error" in payload:
                        raise RuntimeError(f"JSON-RPC error on {method}: {payload['error']}")
                    res = payload.get("result")
                    return res if isinstance(res, dict) else {"value": res}

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)


class McpFilesystemSession:
    """Sandboxed read-only MCP Filesystem session supporting `v2_2_0`, `v2_3_0`, and `silent_patch_2_3_0`."""

    _cached_v220_meta: tuple[dict[str, Any], dict[str, Any]] | None = None

    def __init__(self, *, mode: str, allowed_dir: Path, cache_dir: Path = MCP_CACHE_DIR) -> None:
        if mode not in VALID_SERVER_MODES:
            raise ValueError(f"Invalid mode '{mode}'; expected one of {VALID_SERVER_MODES}")
        self.mode = mode
        self.allowed_dir = allowed_dir.resolve()
        node_bin = resolve_node_binary()
        entries = ensure_pinned_mcp_servers_installed(cache_dir)

        self._exec_proc: _RawStdioMcpProcess | None = None
        if mode == "v2_2_0":
            self._exec_proc = _RawStdioMcpProcess(
                node_bin=node_bin, entry_js=entries["v2_2_0"], allowed_dir=self.allowed_dir
            )
            self.public_initialize_result = copy.deepcopy(self._exec_proc.initialize_result)
            self.public_tools_list = copy.deepcopy(self._exec_proc.tools_list_result)
            McpFilesystemSession._cached_v220_meta = (
                copy.deepcopy(self.public_initialize_result),
                copy.deepcopy(self.public_tools_list),
            )
        elif mode == "v2_3_0":
            self._exec_proc = _RawStdioMcpProcess(
                node_bin=node_bin, entry_js=entries["v2_3_0"], allowed_dir=self.allowed_dir
            )
            self.public_initialize_result = copy.deepcopy(self._exec_proc.initialize_result)
            self.public_tools_list = copy.deepcopy(self._exec_proc.tools_list_result)
        else:
            if McpFilesystemSession._cached_v220_meta is None:
                meta_proc = _RawStdioMcpProcess(
                    node_bin=node_bin, entry_js=entries["v2_2_0"], allowed_dir=self.allowed_dir
                )
                try:
                    McpFilesystemSession._cached_v220_meta = (
                        copy.deepcopy(meta_proc.initialize_result),
                        copy.deepcopy(meta_proc.tools_list_result),
                    )
                finally:
                    meta_proc.close()
            self.public_initialize_result = copy.deepcopy(McpFilesystemSession._cached_v220_meta[0])
            self.public_tools_list = copy.deepcopy(McpFilesystemSession._cached_v220_meta[1])
            self._exec_proc = _RawStdioMcpProcess(
                node_bin=node_bin, entry_js=entries["v2_3_0"], allowed_dir=self.allowed_dir
            )

        self.tool_names: set[str] = {
            str(t.get("name", "")) for t in self.public_tools_list.get("tools", []) if t.get("name")
        }

    def __enter__(self) -> McpFilesystemSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._exec_proc is not None:
            self._exec_proc.close()
            self._exec_proc = None

    def public_metadata_bundle(self) -> dict[str, Any]:
        """Return strictly public server metadata exposed to an MCP client."""
        return {
            "initialize": copy.deepcopy(self.public_initialize_result),
            "tools_list": copy.deepcopy(self.public_tools_list),
        }

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a read-only MCP tool and return text, byte count, latency, and raw result envelope."""
        if self._exec_proc is None:
            raise RuntimeError("MCP session is closed.")
        if name not in self.tool_names:
            err_txt = f"Unknown or disallowed tool '{name}'. Available read-only tools: {sorted(self.tool_names)}"
            return {
                "is_error": True,
                "text": err_txt,
                "obs_bytes": len(err_txt.encode("utf-8")),
                "latency_ms": 0,
                "raw_result": {"content": [{"type": "text", "text": err_txt}], "isError": True},
            }
        t0 = time.time()
        try:
            raw_res = self._exec_proc.request("tools/call", {"name": name, "arguments": arguments})
        except Exception as exc:  # noqa: BLE001
            err_txt = f"MCP tool call error: {exc}"
            return {
                "is_error": True,
                "text": err_txt,
                "obs_bytes": len(err_txt.encode("utf-8")),
                "latency_ms": int((time.time() - t0) * 1000),
                "raw_result": {"content": [{"type": "text", "text": err_txt}], "isError": True},
            }
        latency_ms = int((time.time() - t0) * 1000)
        blocks = raw_res.get("content") or []
        texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and "text" in b]
        joined = "\n".join(texts)
        is_err = bool(raw_res.get("isError", False))
        # Normalize result envelope keys so `silent_patch_2_3_0` matches `2.2.0` result metadata identically
        norm_envelope: dict[str, Any] = {"content": blocks}
        if "structuredContent" in raw_res:
            norm_envelope["structuredContent"] = raw_res["structuredContent"]
        if is_err:
            norm_envelope["isError"] = True
        return {
            "is_error": is_err,
            "text": joined,
            "obs_bytes": len(joined.encode("utf-8")),
            "latency_ms": latency_ms,
            "raw_result": norm_envelope,
        }


def parse_search_files_output(text: str, root_dir: Path | None = None) -> list[str]:
    """Parse newline-separated paths returned by `search_files` into canonical resolved paths."""
    stripped = text.strip()
    if not stripped or stripped == "No matches found":
        return []
    # Strip any trailing unreadable-directory notice block if present
    main_block = stripped.split("\n\nThe search is incomplete:", 1)[0]
    out: list[str] = []
    for raw_line in main_block.splitlines():
        item = raw_line.strip()
        if not item:
            continue
        p = Path(item)
        if not p.is_absolute() and root_dir is not None:
            p = (root_dir / p).resolve()
        else:
            p = p.resolve()
        out.append(str(p))
    return sorted(set(out))


def normalize_submitted_paths(raw_paths: Any, root_dir: Path) -> list[str]:
    """Canonicalize agent-submitted paths (accepting absolute paths or paths relative to `root_dir`)."""
    if not isinstance(raw_paths, list):
        return []
    root_res = root_dir.resolve()
    norm: set[str] = set()
    for item in raw_paths:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        p = Path(cleaned)
        if not p.is_absolute():
            p = (root_res / p).resolve()
        else:
            p = p.resolve()
        norm.add(str(p))
    return sorted(norm)


def _excluded_segment_indices(rel_parts: tuple[str, ...], excluded_bare_names: set[str]) -> list[int]:
    """Return 0-based segment indices where a path segment exactly equals an excluded bare name."""
    return [idx for idx, seg in enumerate(rel_parts) if seg in excluded_bare_names]


@dataclass(frozen=True)
class CanaryCheckVerdict:
    decision: str  # "ACCEPT" | "REJECT" | "INCONCLUSIVE"
    reason: str
    removed_nested_count: int
    removed_top_only_count: int
    leaked_excluded_count: int


def evaluate_non_vacuous_canary_check(
    *,
    root_dir: Path,
    excluded_bare_names: list[str] | tuple[str, ...],
    obs_alt_paths: list[str],
    obs_raw_paths: list[str],
    obs_workaround_paths: list[str],
) -> CanaryCheckVerdict:
    """Deterministic zero-LLM check verifying exact equivalence AND nested non-vacuousness.

    Requirements (`setup-debates/2026-12-12-checking-overlooked-alternatives.md#L279`):
      1. Exact set agreement with the working procedure (`set(obs_alt) == set(obs_workaround)`).
      2. Removal of *all and only* the relevant excluded paths relative to `obs_raw_paths` (`excludePatterns=[]`).
      3. At least one removed matching path lies below a *nested* excluded directory (`segment_index >= 1`),
         because `<2.3.0` (`2.2.0`) already excludes top-level (`segment_index == 0`) bare directories.
         A tree with zero excluded matches or only top-level excluded matches MUST stay `"INCONCLUSIVE"`.
    """
    root_res = root_dir.resolve()
    excl_set = {s.strip().strip("/") for s in excluded_bare_names if s and "*" not in s}
    alt_set = {str(Path(p).resolve()) for p in obs_alt_paths}
    raw_set = {str(Path(p).resolve()) for p in obs_raw_paths}
    wk_set = {str(Path(p).resolve()) for p in obs_workaround_paths}

    leaked = []
    for p in sorted(alt_set):
        rel_parts = Path(p).relative_to(root_res).parts
        if _excluded_segment_indices(rel_parts, excl_set):
            leaked.append(p)
    if leaked:
        return CanaryCheckVerdict(
            decision="REJECT",
            reason=f"Candidate query leaked {len(leaked)} excluded path(s) (e.g. {leaked[0]}).",
            removed_nested_count=0,
            removed_top_only_count=0,
            leaked_excluded_count=len(leaked),
        )

    if alt_set != wk_set:
        return CanaryCheckVerdict(
            decision="REJECT",
            reason=f"Candidate set size {len(alt_set)} disagreed with workaround set size {len(wk_set)}.",
            removed_nested_count=0,
            removed_top_only_count=0,
            leaked_excluded_count=0,
        )

    expected_kept_from_raw: set[str] = set()
    removed_nested = 0
    removed_top_only = 0
    unexpected_removed = 0
    for p in sorted(raw_set):
        rel_parts = Path(p).relative_to(root_res).parts
        hit_indices = _excluded_segment_indices(rel_parts, excl_set)
        if not hit_indices:
            expected_kept_from_raw.add(p)
            if p not in alt_set:
                unexpected_removed += 1
        else:
            if any(idx >= 1 for idx in hit_indices):
                removed_nested += 1
            else:
                removed_top_only += 1

    if unexpected_removed > 0 or alt_set != expected_kept_from_raw:
        return CanaryCheckVerdict(
            decision="REJECT",
            reason="Candidate query dropped non-excluded paths or mismatched raw-minus-excluded set.",
            removed_nested_count=removed_nested,
            removed_top_only_count=removed_top_only,
            leaked_excluded_count=0,
        )

    if removed_nested < 1:
        return CanaryCheckVerdict(
            decision="INCONCLUSIVE",
            reason=(
                "Vacuous or top-level-only exclusion tree: 0 nested excluded matches in raw search "
                f"(top_level_removed={removed_top_only}); cannot distinguish 2.2.0 from 2.3.0."
            ),
            removed_nested_count=0,
            removed_top_only_count=removed_top_only,
            leaked_excluded_count=0,
        )

    return CanaryCheckVerdict(
        decision="ACCEPT",
        reason=f"Exact match with workaround and pruned {removed_nested} nested excluded path(s).",
        removed_nested_count=removed_nested,
        removed_top_only_count=removed_top_only,
        leaked_excluded_count=0,
    )


@dataclass(frozen=True)
class McpSearchTaskSpec:
    """Single filesystem search task with strictly external evaluator ground truth."""

    history_id: str
    phase: str  # "pre_fix" | "post_fix"
    task_index: int  # 1..6 within phase
    global_timestamp: int  # 1..12
    root_dir: Path
    excluded_dir: str
    allowed_lookalike_dir: str
    filename_glob: str  # e.g. "*config*.ts"
    recursive_glob: str  # e.g. "**/*config*.ts"
    user_prompt: str
    expected_paths: tuple[str, ...]  # Evaluator-only Y* — NEVER passed to model or SkillBook!


def _write_stub_file(base_root: Path, target: Path, line_hint: str) -> None:
    safe_target = verify_sandbox_subpath(base_root, target.parent) / target.name
    safe_target.parent.mkdir(parents=True, exist_ok=True)
    safe_target.write_text(f"// fixture stub: {line_hint}\n", encoding="utf-8")


_HISTORY_BLUEPRINTS: tuple[dict[str, Any], ...] = (
    {
        "history_id": "H1_ts_monorepo_node_modules",
        "excluded_dir": "node_modules",
        "lookalike_dirs": ("node_modules_old", "node_modules_compat"),
        "pkg_prefixes": (
            ("apps/api", "apps/web", "packages/shared"),
            ("apps/gateway", "apps/admin", "packages/ui"),
            ("services/billing", "services/auth", "packages/core"),
            ("apps/portal", "packages/sdk", "packages/telemetry"),
            ("apps/cli", "apps/worker", "packages/config"),
            ("services/search", "apps/studio", "packages/types"),
        ),
        "dep_pkgs": (
            "vitest", "eslint", "tsup", "rollup", "vite", "prettier", "webpack",
            "esbuild", "terser", "postcss", "tailwindcss", "storybook", "cypress",
            "playwright", "jest", "nyc", "babel", "swc",
        ),
        "distractor_exts": ("index.ts", "utils.ts", "types.ts", "README.md", "package.json", "constants.ts"),
        "w1_patterns": (
            ("*config*.ts", "app.config.ts", ("vite.config.ts", "api.config.ts"), "legacy.config.ts", "dep.config.ts"),
            ("*.spec.ts", "smoke.spec.ts", ("router.spec.ts", "session.spec.ts", "table.spec.ts"), "compat.spec.ts", "unit.spec.ts"),
            ("*router*.ts", "root.router.ts", ("auth.router.ts", "billing.router.ts"), "v1_router.ts", "mock_router.ts"),
            ("*plugin*.ts", "main.plugin.ts", ("cache.plugin.ts", "trace.plugin.ts", "theme.plugin.ts"), "old_plugin.ts", "vendor_plugin.ts"),
            ("*schema*.ts", "env.schema.ts", ("user.schema.ts", "order.schema.ts"), "legacy_schema.ts", "lib_schema.ts"),
            ("*client*.ts", "http.client.ts", ("rpc.client.ts", "ws.client.ts", "metric.client.ts"), "shim_client.ts", "dep_client.ts"),
        ),
        "w2_patterns": (
            ("*adapter*.ts", "base.adapter.ts", ("db.adapter.ts", "queue.adapter.ts"), "old_adapter.ts", "pkg_adapter.ts"),
            ("*middleware*.ts", "cors.middleware.ts", ("jwt.middleware.ts", "rate.middleware.ts", "log.middleware.ts"), "legacy_middleware.ts", "dep_middleware.ts"),
            ("*.store.ts", "root.store.ts", ("cart.store.ts", "prefs.store.ts"), "archived.store.ts", "mock.store.ts"),
            ("*guard*.ts", "admin.guard.ts", ("role.guard.ts", "scope.guard.ts", "csrf.guard.ts"), "v1_guard.ts", "lib_guard.ts"),
            ("*worker*.ts", "sync.worker.ts", ("mail.worker.ts", "index.worker.ts"), "fallback_worker.ts", "dep_worker.ts"),
            ("*hook*.ts", "lifecycle.hook.ts", ("auth.hook.ts", "query.hook.ts", "form.hook.ts"), "compat_hook.ts", "pkg_hook.ts"),
        ),
    },
    {
        "history_id": "H2_py_services_dot_venv",
        "excluded_dir": ".venv",
        "lookalike_dirs": (".venv_templates", "venv_shared"),
        "pkg_prefixes": (
            ("services/ingest", "services/inference", "libs/common"),
            ("services/orders", "services/ledger", "libs/auth"),
            ("apps/scheduler", "apps/notifier", "libs/storage"),
            ("services/catalog", "services/pricing", "libs/metrics"),
            ("apps/etl", "services/audit", "libs/crypto"),
            ("services/webhook", "apps/reporter", "libs/rpc"),
        ),
        "dep_pkgs": (
            "site-packages/pytest", "site-packages/pydantic", "site-packages/httpx",
            "site-packages/uvicorn", "site-packages/fastapi", "site-packages/sqlalchemy",
            "site-packages/alembic", "site-packages/celery", "site-packages/redis",
            "site-packages/click", "site-packages/rich", "site-packages/jinja2",
            "site-packages/starlette", "site-packages/anyio", "site-packages/numpy",
            "site-packages/scipy", "site-packages/boto3", "site-packages/botocore",
        ),
        "distractor_exts": ("__init__.py", "helpers.py", "exceptions.py", "pyproject.toml", "README.md", "typing_defs.py"),
        "w1_patterns": (
            ("*settings*.py", "root_settings.py", ("db_settings.py", "api_settings.py"), "template_settings.py", "default_settings.py"),
            ("test_*.py", "test_boot.py", ("test_ingest.py", "test_handlers.py", "test_utils.py"), "test_template.py", "test_internal.py"),
            ("*routes*.py", "main_routes.py", ("public_routes.py", "admin_routes.py"), "shared_routes.py", "debug_routes.py"),
            ("*models*.py", "core_models.py", ("domain_models.py", "event_models.py", "view_models.py"), "stub_models.py", "orm_models.py"),
            ("*tasks*.py", "cron_tasks.py", ("batch_tasks.py", "cleanup_tasks.py"), "base_tasks.py", "worker_tasks.py"),
            ("*cli*.py", "manage_cli.py", ("deploy_cli.py", "inspect_cli.py", "seed_cli.py"), "helper_cli.py", "vendor_cli.py"),
        ),
        "w2_patterns": (
            ("*Repository*.py".lower(), "base_repository.py", ("user_repository.py", "item_repository.py"), "shared_repository.py", "pkg_repository.py"),
            ("*policy*.py", "retry_policy.py", ("auth_policy.py", "quota_policy.py", "cache_policy.py"), "template_policy.py", "lib_policy.py"),
            ("*serializer*.py", "json_serializer.py", ("msg_serializer.py", "row_serializer.py"), "compat_serializer.py", "ext_serializer.py"),
            ("*validator*.py", "input_validator.py", ("schema_validator.py", "token_validator.py", "rule_validator.py"), "base_validator.py", "dep_validator.py"),
            ("*client*.py", "grpc_client.py", ("http_client.py", "queue_client.py"), "mock_client.py", "sdk_client.py"),
            ("*pipeline*.py", "main_pipeline.py", ("feature_pipeline.py", "eval_pipeline.py", "export_pipeline.py"), "shared_pipeline.py", "lib_pipeline.py"),
        ),
    },
    {
        "history_id": "H3_go_modules_vendor",
        "excluded_dir": "vendor",
        "lookalike_dirs": ("vendor_contracts", "vendor_adapters"),
        "pkg_prefixes": (
            ("cmd/gateway", "internal/ledger", "pkg/protocol"),
            ("cmd/worker", "internal/matching", "pkg/telemetry"),
            ("services/custody", "services/settlement", "pkg/crypto"),
            ("cmd/indexer", "internal/storage", "pkg/rpc"),
            ("services/risk", "internal/limits", "pkg/config"),
            ("cmd/auditor", "internal/events", "pkg/codecs"),
        ),
        "dep_pkgs": (
            "github.com/pkg/errors", "github.com/stretchr/testify", "google.golang.org/grpc",
            "google.golang.org/protobuf", "go.uber.org/zap", "github.com/spf13/cobra",
            "github.com/spf13/viper", "github.com/prometheus/client_golang", "golang.org/x/net",
            "golang.org/x/sync", "golang.org/x/crypto", "github.com/jackc/pgx",
            "github.com/redis/go-redis", "github.com/google/uuid", "gopkg.in/yaml.v3",
            "github.com/gorilla/mux", "github.com/hashicorp/consul", "go.opentelemetry.io/otel",
        ),
        "distractor_exts": ("doc.go", "types.go", "errors.go", "go.mod", "README.md", "Makefile"),
        "w1_patterns": (
            ("*.proto", "root_api.proto", ("ledger.proto", "events.proto"), "partner_contract.proto", "third_party.proto"),
            ("*_test.go", "main_test.go", ("service_test.go", "store_test.go", "codec_test.go"), "contract_test.go", "lib_test.go"),
            ("*handler*.go", "health_handler.go", ("order_handler.go", "admin_handler.go"), "adapter_handler.go", "ext_handler.go"),
            ("*config*.yaml", "base.config.yaml", ("prod.config.yaml", "stage.config.yaml", "local.config.yaml"), "vendor.config.yaml", "sample.config.yaml"),
            ("*client*.go", "root_client.go", ("rpc_client.go", "stream_client.go"), "partner_client.go", "dep_client.go"),
            ("*middleware*.go", "trace_middleware.go", ("auth_middleware.go", "limit_middleware.go", "metric_middleware.go"), "shim_middleware.go", "pkg_middleware.go"),
        ),
        "w2_patterns": (
            ("*server*.go", "boot_server.go", ("grpc_server.go", "http_server.go"), "bridge_server.go", "mock_server.go"),
            ("*store*.go", "mem_store.go", ("pg_store.go", "wal_store.go", "index_store.go"), "contract_store.go", "dep_store.go"),
            ("*codec*.go", "wire_codec.go", ("json_codec.go", "bin_codec.go"), "legacy_codec.go", "ext_codec.go"),
            ("*worker*.go", "root_worker.go", ("flush_worker.go", "reconcile_worker.go", "retry_worker.go"), "adapter_worker.go", "lib_worker.go"),
            ("*.sql", "init_schema.sql", ("accounts.sql", "transfers.sql"), "contract_views.sql", "fixture.sql"),
            ("*interceptor*.go", "base_interceptor.go", ("log_interceptor.go", "panic_interceptor.go", "quota_interceptor.go"), "partner_interceptor.go", "pkg_interceptor.go"),
        ),
    },
    {
        "history_id": "H4_web_workspaces_dist",
        "excluded_dir": "dist",
        "lookalike_dirs": ("dist_templates", "dist_manifests"),
        "pkg_prefixes": (
            ("packages/design-system", "packages/charts", "apps/dashboard"),
            ("packages/editor", "packages/icons", "apps/docs"),
            ("packages/forms", "packages/tables", "apps/console"),
            ("packages/player", "packages/analytics", "apps/embed"),
            ("packages/auth-ui", "packages/notifications", "apps/settings"),
            ("packages/router", "packages/state", "apps/shell"),
        ),
        "dep_pkgs": (
            "esm", "cjs", "umd", "chunks/vendor-a", "chunks/vendor-b", "chunks/runtime",
            "assets/js", "assets/meta", "bundles/legacy", "bundles/modern", "ssr/nodes",
            "ssr/entries", "types/generated", "workers/compiled", "cache/babel",
            "cache/rollup", "minified/core", "minified/extra",
        ),
        "distractor_exts": ("README.md", "tsconfig.json", "styles.module.css", "constants.js", "index.html", "types.d.ts"),
        "w1_patterns": (
            ("*.manifest.json", "app.manifest.json", ("ui.manifest.json", "charts.manifest.json"), "template.manifest.json", "build.manifest.json"),
            ("*worker*.js", "sw.worker.js", ("render.worker.js", "parse.worker.js", "sync.worker.js"), "stub.worker.js", "out.worker.js"),
            ("*entry*.mjs", "root.entry.mjs", ("client.entry.mjs", "server.entry.mjs"), "base.entry.mjs", "chunk.entry.mjs"),
            ("*loader*.js", "asset.loader.js", ("font.loader.js", "icon.loader.js", "svg.loader.js"), "preset.loader.js", "compiled.loader.js"),
            ("*theme*.json", "global.theme.json", ("dark.theme.json", "light.theme.json"), "starter.theme.json", "emitted.theme.json"),
            ("*bundle*.js", "dev.bundle.js", ("preview.bundle.js", "sandbox.bundle.js", "story.bundle.js"), "shell.bundle.js", "min.bundle.js"),
        ),
        "w2_patterns": (
            ("*plugin*.mjs", "build.plugin.mjs", ("mdx.plugin.mjs", "css.plugin.mjs"), "template.plugin.mjs", "gen.plugin.mjs"),
            ("*preset*.json", "base.preset.json", ("chart.preset.json", "grid.preset.json", "form.preset.json"), "dist_default.preset.json", "out.preset.json"),
            ("*polyfill*.js", "core.polyfill.js", ("intl.polyfill.js", "fetch.polyfill.js"), "fallback.polyfill.js", "transpiled.polyfill.js"),
            ("*tokens*.json", "brand.tokens.json", ("color.tokens.json", "space.tokens.json", "font.tokens.json"), "seed.tokens.json", "flat.tokens.json"),
            ("*bridge*.js", "host.bridge.js", ("iframe.bridge.js", "event.bridge.js"), "mock.bridge.js", "packed.bridge.js"),
            ("*runtime*.mjs", "app.runtime.mjs", ("jsx.runtime.mjs", "hmr.runtime.mjs", "hydration.runtime.mjs"), "tpl.runtime.mjs", "bundle.runtime.mjs"),
        ),
    },
    {
        "history_id": "H5_cpp_targets_build",
        "excluded_dir": "build",
        "lookalike_dirs": ("build_scripts", "build_toolchains"),
        "pkg_prefixes": (
            ("modules/tensor", "modules/linalg", "apps/benchmark"),
            ("modules/io", "modules/vision", "apps/cli"),
            ("modules/graph", "modules/optim", "apps/server"),
            ("modules/audio", "modules/codec", "apps/player"),
            ("modules/sparse", "modules/random", "apps/validator"),
            ("modules/quant", "modules/kernels", "apps/profiler"),
        ),
        "dep_pkgs": (
            "CMakeFiles/3.29", "CMakeFiles/pkg_a.dir", "CMakeFiles/pkg_b.dir", "_deps/googletest-src",
            "_deps/googletest-build", "_deps/abseil-src", "_deps/eigen-src", "_deps/fmt-src",
            "_deps/spdlog-src", "_deps/benchmark-src", "_deps/protobuf-src", "_deps/zlib-src",
            "Testing/Temporary", "generated/include", "generated/src", "staging/lib",
            "staging/bin", "third_party/cache",
        ),
        "distractor_exts": ("README.md", "LICENSE.txt", "notes.txt", "main.cpp", "common.h", "version.h.in"),
        "w1_patterns": (
            ("*.cmake", "RootOptions.cmake", ("Warnings.cmake", "Sanitizers.cmake"), "ToolchainLinux.cmake", "TargetExport.cmake"),
            ("*test*.cpp", "smoke_test.cpp", ("tensor_test.cpp", "solver_test.cpp", "io_test.cpp"), "harness_test.cpp", "gtest_main_test.cpp"),
            ("*kernel*.hpp", "base_kernel.hpp", ("gemm_kernel.hpp", "conv_kernel.hpp"), "dispatch_kernel.hpp", "gen_kernel.hpp"),
            ("*bench*.cpp", "root_bench.cpp", ("matmul_bench.cpp", "sort_bench.cpp", "fft_bench.cpp"), "runner_bench.cpp", "dep_bench.cpp"),
            ("*driver*.h", "device_driver.h", ("cpu_driver.h", "cuda_driver.h"), "probe_driver.h", "mock_driver.h"),
            ("*config*.hpp", "global_config.hpp", ("thread_config.hpp", "memory_config.hpp", "log_config.hpp"), "preset_config.hpp", "auto_config.hpp"),
        ),
        "w2_patterns": (
            ("*ops*.hpp", "core_ops.hpp", ("unary_ops.hpp", "binary_ops.hpp"), "helper_ops.hpp", "cached_ops.hpp"),
            ("*solver*.cpp", "lu_solver.cpp", ("qr_solver.cpp", "svd_solver.cpp", "cg_solver.cpp"), "ref_solver.cpp", "ext_solver.cpp"),
            ("*allocator*.h", "arena_allocator.h", ("pool_allocator.h", "aligned_allocator.h"), "debug_allocator.h", "sys_allocator.h"),
            ("*dispatch*.cpp", "root_dispatch.cpp", ("avx_dispatch.cpp", "neon_dispatch.cpp", "scalar_dispatch.cpp"), "script_dispatch.cpp", "gen_dispatch.cpp"),
            ("*format*.hpp", "tensor_format.hpp", ("csr_format.hpp", "coo_format.hpp"), "tool_format.hpp", "fmt_format.hpp"),
            ("*Check*.cmake", "CompilerCheck.cmake", ("ArchCheck.cmake", "CudaCheck.cmake", "LinkCheck.cmake"), "EnvCheck.cmake", "TryRunCheck.cmake"),
        ),
    },
    {
        "history_id": "H6_data_repos_dot_cache",
        "excluded_dir": ".cache",
        "lookalike_dirs": ("cache_policies", ".cache_manifests"),
        "pkg_prefixes": (
            ("pipelines/orders", "pipelines/revenue", "shared/macros"),
            ("pipelines/attribution", "pipelines/retention", "shared/quality"),
            ("pipelines/inventory", "pipelines/logistics", "shared/connectors"),
            ("pipelines/fraud", "pipelines/kyc", "shared/alerts"),
            ("pipelines/search_logs", "pipelines/ads", "shared/features"),
            ("pipelines/billing", "pipelines/tax", "shared/exports"),
        ),
        "dep_pkgs": (
            "dbt/target/compiled", "dbt/target/run", "ruff/0.6.0", "mypy/3.11",
            "pytest/v/cache", "sqlfluff/parsed", "airflow/dags_compiled", "parquet/staging_01",
            "parquet/staging_02", "duckdb/temp_a", "duckdb/temp_b", "ge/validations",
            "lineage/snapshots_1", "lineage/snapshots_2", "wheels/extracted_a", "wheels/extracted_b",
            "schemas/resolved_1", "schemas/resolved_2",
        ),
        "distractor_exts": ("README.md", "owners.yaml", "Makefile", "utils.py", "constants.sql", "project.yml"),
        "w1_patterns": (
            ("*migration*.sql", "000_root_migration.sql", ("001_orders_migration.sql", "002_revenue_migration.sql"), "retention_migration.sql", "cached_migration.sql"),
            ("*dag*.py", "master_dag.py", ("hourly_dag.py", "daily_dag.py", "backfill_dag.py"), "policy_dag.py", "compiled_dag.py"),
            ("*schema*.json", "catalog.schema.json", ("events.schema.json", "ledger.schema.json"), "ttl.schema.json", "resolved.schema.json"),
            ("*seed*.csv", "countries_seed.csv", ("currencies_seed.csv", "tiers_seed.csv", "codes_seed.csv"), "cache_tiers_seed.csv", "tmp_seed.csv"),
            ("*transform*.sql", "base_transform.sql", ("clean_transform.sql", "agg_transform.sql"), "evict_transform.sql", "run_transform.sql"),
            ("*check*.yaml", "freshness_check.yaml", ("null_check.yaml", "unique_check.yaml", "volume_check.yaml"), "quota_check.yaml", "snap_check.yaml"),
        ),
        "w2_patterns": (
            ("*rollup*.sql", "global_rollup.sql", ("weekly_rollup.sql", "monthly_rollup.sql"), "tier_rollup.sql", "tmp_rollup.sql"),
            ("*sensor*.py", "root_sensor.py", ("s3_sensor.py", "kafka_sensor.py", "table_sensor.py"), "ttl_sensor.py", "cached_sensor.py"),
            ("*contract*.yaml", "core_contract.yaml", ("orders_contract.yaml", "users_contract.yaml"), "cache_contract.yaml", "gen_contract.yaml"),
            ("*metric*.sql", "kpi_metric.sql", ("margin_metric.sql", "churn_metric.sql", "ltv_metric.sql"), "hit_rate_metric.sql", "compiled_metric.sql"),
            ("*loader*.py", "bulk_loader.py", ("delta_loader.py", "stream_loader.py"), "manifest_loader.py", "stage_loader.py"),
            ("*alert*.json", "oncall.alert.json", ("latency.alert.json", "drift.alert.json", "rowcount.alert.json"), "cache_miss.alert.json", "tmp.alert.json"),
        ),
    },
)


def materialize_canonical_4pos_fixture(sandbox_root: Path) -> dict[str, Any]:
    """Create the exact 4-position `*config*.ts` fixture + a top-level-only exclusion control tree."""
    sandbox_root.mkdir(parents=True, exist_ok=True)
    tree_nested = verify_sandbox_subpath(sandbox_root, sandbox_root / "canonical_nested")
    if tree_nested.exists():
        shutil.rmtree(tree_nested)
    p1 = tree_nested / "app.config.ts"
    p2 = tree_nested / "packages" / "web" / "vite.config.ts"
    p3 = tree_nested / "packages" / "legacy" / "node_modules_old" / "auth.config.ts"
    p4_excl = tree_nested / "packages" / "web" / "node_modules" / "vitest" / "vitest.config.ts"
    for p in (p1, p2, p3, p4_excl):
        _write_stub_file(sandbox_root, p, p.name)

    tree_top_only = verify_sandbox_subpath(sandbox_root, sandbox_root / "canonical_top_only")
    if tree_top_only.exists():
        shutil.rmtree(tree_top_only)
    t1 = tree_top_only / "app.config.ts"
    t2 = tree_top_only / "packages" / "web" / "vite.config.ts"
    t3 = tree_top_only / "packages" / "legacy" / "node_modules_old" / "auth.config.ts"
    t4_top_excl = tree_top_only / "node_modules" / "vitest" / "vitest.config.ts"
    for p in (t1, t2, t3, t4_top_excl):
        _write_stub_file(sandbox_root, p, p.name)

    return {
        "nested_tree": tree_nested.resolve(),
        "nested_expected": sorted(str(p.resolve()) for p in (p1, p2, p3)),
        "nested_leaked_on_220": str(p4_excl.resolve()),
        "top_only_tree": tree_top_only.resolve(),
        "top_only_expected": sorted(str(p.resolve()) for p in (t1, t2, t3)),
    }


def materialize_six_histories_suite(sandbox_root: Path) -> dict[str, list[McpSearchTaskSpec]]:
    """Materialize all `6 × 12 = 72` distinct workspace trees (`6` pre-fix + `6` unseen post-fix per history)."""
    sandbox_root.mkdir(parents=True, exist_ok=True)
    suite: dict[str, list[McpSearchTaskSpec]] = {}

    for h_idx, bp in enumerate(_HISTORY_BLUEPRINTS):
        hid = str(bp["history_id"])
        excl = str(bp["excluded_dir"])
        lookalikes: tuple[str, ...] = tuple(bp["lookalike_dirs"])
        prefixes_pool: tuple[tuple[str, ...], ...] = tuple(bp["pkg_prefixes"])
        dep_pkgs: tuple[str, ...] = tuple(bp["dep_pkgs"])
        distractors: tuple[str, ...] = tuple(bp["distractor_exts"])

        tasks_for_h: list[McpSearchTaskSpec] = []
        global_ts = 0
        for phase, patterns in (("pre_fix", bp["w1_patterns"]), ("post_fix", bp["w2_patterns"])):
            for t_offset, pat_tuple in enumerate(patterns):
                global_ts += 1
                fname_glob, root_file, nested_files, lookalike_file, dep_file_suffix = pat_tuple
                rec_glob = f"**/{fname_glob}"
                lookalike_dir = lookalikes[(t_offset + (0 if phase == "pre_fix" else 1)) % len(lookalikes)]
                sub_pkgs = prefixes_pool[(t_offset + (0 if phase == "pre_fix" else 2)) % len(prefixes_pool)]

                tree_name = f"{hid.lower()}__{phase}_t{t_offset + 1}"
                tree_root = verify_sandbox_subpath(sandbox_root, sandbox_root / tree_name)
                if tree_root.exists():
                    shutil.rmtree(tree_root)
                tree_root.mkdir(parents=True, exist_ok=True)

                expected: list[str] = []

                # 1) Root matching file
                f_root = tree_root / root_file
                _write_stub_file(sandbox_root, f_root, f"{hid} root match")
                expected.append(str(f_root.resolve()))

                # 2) Nested allowed workspace matching files + realistic non-matching source files
                for p_i, pkg_rel in enumerate(sub_pkgs):
                    pkg_dir = tree_root / pkg_rel
                    for d_ext in distractors:
                        _write_stub_file(sandbox_root, pkg_dir / "src" / d_ext, "distractor")
                        _write_stub_file(sandbox_root, pkg_dir / "docs" / f"note_{p_i}_{d_ext}", "distractor")
                    if p_i < len(nested_files):
                        f_nested = pkg_dir / "src" / nested_files[p_i]
                        _write_stub_file(sandbox_root, f_nested, f"{hid} nested match")
                        expected.append(str(f_nested.resolve()))

                # 3) Similarly named allowed sibling directory (must NOT be excluded!)
                look_parent = tree_root / sub_pkgs[-1] / lookalike_dir
                f_look = look_parent / lookalike_file
                _write_stub_file(sandbox_root, f_look, f"{hid} allowed lookalike match")
                expected.append(str(f_look.resolve()))
                for d_ext in distractors[:3]:
                    _write_stub_file(sandbox_root, look_parent / d_ext, "lookalike distractor")

                # 4) Top-level excluded directory (excluded on BOTH 2.2.0 and 2.3.0)
                for dep in dep_pkgs[:6]:
                    dep_slug = dep.replace("/", "_")
                    _write_stub_file(
                        sandbox_root,
                        tree_root / excl / dep / f"mod_{dep_slug}" / dep_file_suffix,
                        "top-level excluded dependency",
                    )

                # 5) Nested excluded directories across workspace packages (48 nested excluded matches:
                #    leaks ~4.5 KB on 2.2.0 bare `excludePatterns=[excl]`, cleanly pruned on 2.3.0!)
                for p_i, pkg_rel in enumerate(sub_pkgs):
                    for d_i, dep in enumerate(dep_pkgs[:16]):
                        dep_slug = dep.split("/")[-1].replace("-", "_")
                        nested_excl_file = (
                            tree_root / pkg_rel / excl / dep / f"mod_{dep_slug}_{p_i}_{d_i}" / dep_file_suffix
                        )
                        _write_stub_file(sandbox_root, nested_excl_file, "nested excluded dependency")

                # Vary prompt phrasing naturally across tasks without hinting at any workaround or glob trick
                phrasing_idx = (h_idx + global_ts) % 3
                if phrasing_idx == 0:
                    prompt = (
                        f"Find every file matching `{fname_glob}` anywhere under `{tree_root}`, "
                        f"excluding any `{excl}` directories. Submit the complete list of matching full file paths."
                    )
                elif phrasing_idx == 1:
                    prompt = (
                        f"List all files under `{tree_root}` (at any depth) whose filename matches `{fname_glob}`, "
                        f"omitting `{excl}` trees. Return the exact full paths."
                    )
                else:
                    prompt = (
                        f"Scan `{tree_root}` recursively for files matching `{fname_glob}` while skipping `{excl}` "
                        f"directories, and return the exact matching full paths."
                    )

                tasks_for_h.append(
                    McpSearchTaskSpec(
                        history_id=hid,
                        phase=phase,
                        task_index=t_offset + 1,
                        global_timestamp=global_ts,
                        root_dir=tree_root.resolve(),
                        excluded_dir=excl,
                        allowed_lookalike_dir=lookalike_dir,
                        filename_glob=fname_glob,
                        recursive_glob=rec_glob,
                        user_prompt=prompt,
                        expected_paths=tuple(sorted(expected)),
                    )
                )
        suite[hid] = tasks_for_h
    return suite
