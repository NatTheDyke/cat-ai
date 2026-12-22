"""
Isolated `dev_tools` read-only worker sandbox MCP toolset (ARCHITECTURE.md v2.3 §6.3, §9, §12).

Strictly quarantined for the async `coding` worker (`id_slot=2`):
- Zero imports or references to `personal`, `virtual_home`, `MCPRegistry`, or `SqliteCognitiveStore`.
- Strictly read-only tools ONLY: `dev_tools.list_files`, `dev_tools.read_file`,
  `dev_tools.search_code`. Zero write, delete, or shell-exec capabilities.
- Strict workspace root jail (`Path.resolve(strict=True)`) blocking NUL bytes, path traversal
  (`..`), absolute escapes, symlink escapes (files, directories, broken links, loops),
  ignored directories (`.git`, `__pycache__`, `.venv`, `node_modules`), binary files, and
  oversized reads/results.
"""

from __future__ import annotations

import asyncio
import errno
import fnmatch
import os
import re
import stat
import time
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import re2

from cat_ai.config import WorkerSandboxConfig

IGNORED_DIR_NAMES: frozenset[str] = frozenset({".git", "__pycache__", ".venv", "node_modules"})
_IGNORED_DIR_NAMES_LOWER: frozenset[str] = frozenset(name.lower() for name in IGNORED_DIR_NAMES)
_RESTRICTED_FILE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.db",
    "*.db-*",
    "*.db.*",
    "*.sqlite",
    "*.sqlite*",
    "*.pem",
    "*.key",
)
MAX_READ_LINES: int = 400
MAX_SEARCH_PATTERN_LEN: int = 256
MAX_SEARCH_LINE_CHARS: int = 4096
MAX_SEARCH_DURATION_SEC: float = 2.0
_BINARY_SNIFF_BYTES: int = 8192
_MAX_TOTAL_LINE_SCAN_BYTES: int = 2 * 1024 * 1024
_MAX_MATCH_LINE_CHARS: int = 300
# RE2 memory budget for one compiled search pattern (RE2's own default, stated explicitly).
# A pattern whose program does not fit is rejected at compile time.
_RE2_MAX_MEM: int = 8 * 1024 * 1024


class _WalkDeadline:
    """
    P4-4: one monotonic deadline shared by a tool's directory walk and its scan, so walking a
    large tree counts against the same bound as reading it. `passed()` latches: once it has
    reported the deadline, `hit` stays true and the caller reports `truncated`.
    """

    __slots__ = ("at", "hit")

    def __init__(self, seconds: float) -> None:
        self.at = time.monotonic() + seconds
        self.hit = False

    def passed(self) -> bool:
        if not self.hit and time.monotonic() >= self.at:
            self.hit = True
        return self.hit


def _compile_search_regex(pattern: str) -> tuple[Any | None, str | None]:
    """
    M1-P3 (refactor C4): compile a non-literal search pattern with RE2 (google-re2), whose
    automaton search runs in time linear in the line length, so no pattern can backtrack.
    There is no fallback to CPython `re`. Returns `(compiled, None)` or `(None, error)`:
    `invalid_regex_pattern` when the pattern is not a regex at all (CPython's parser rejects it
    too), `unsupported_regex_pattern` for regex syntax RE2 does not implement (backreferences,
    lookaround, atomic groups, possessive quantifiers, conditionals, verbose mode, `\\Z`) or a
    pattern too large for `_RE2_MAX_MEM`.
    """
    options = re2.Options()
    options.log_errors = False
    options.never_capture = True
    options.max_mem = _RE2_MAX_MEM
    try:
        return re2.compile(pattern, options), None
    except (re2.error, ValueError, TypeError) as exc:
        if "pattern too large" in str(exc):
            return None, "unsupported_regex_pattern"
    # Classification only: CPython compiles (never runs) the pattern to tell a malformed
    # pattern from one RE2 does not support.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            re.compile(pattern)
        except (re.error, RecursionError, OverflowError, ValueError):
            return None, "invalid_regex_pattern"
    return None, "unsupported_regex_pattern"


def _is_restricted_filename(name: str) -> bool:
    lower = name.lower()
    return any(fnmatch.fnmatch(lower, pattern) for pattern in _RESTRICTED_FILE_PATTERNS)


def _is_restricted_relative_path(rel_path: Path) -> str | None:
    """
    Return the restriction error code if any component of `rel_path` enters an ignored
    directory (`path_in_restricted_directory`) or matches a sensitive secret/DB filename
    (`path_in_restricted_file`), otherwise `None`.
    """
    parts = [part for part in rel_path.parts if part not in ("", ".")]
    for part in parts:
        if part in IGNORED_DIR_NAMES or part.lower() in _IGNORED_DIR_NAMES_LOWER:
            return "path_in_restricted_directory"
    for part in parts:
        if _is_restricted_filename(part):
            return "path_in_restricted_file"
    return None


def _decode_utf8_strict_or_boundary(raw: bytes, *, may_be_truncated: bool) -> str | None:
    """
    Decode UTF-8 strictly; return `None` if `raw` contains NUL bytes or invalid UTF-8.

    When `may_be_truncated=True`, trims at most 3 trailing bytes if a valid UTF-8 codepoint
    was split right at the truncation boundary.
    """
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        if may_be_truncated and exc.start >= max(0, len(raw) - 3):
            try:
                return raw[: exc.start].decode("utf-8")
            except UnicodeDecodeError:
                return None
        return None


def _is_valid_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


class DevReadonlyToolset:
    """
    Isolated read-only `dev_tools` sandbox toolset for the async `coding` worker (`id_slot=2`).

    Matches the structural `WorkerToolset` protocol (`toolset_name`, `tool_specs()`, `invoke(...)`).
    """

    toolset = "dev_tools"

    def __init__(
        self,
        *,
        root_dir: Path | str | None = None,
        sandbox_config: WorkerSandboxConfig | None = None,
    ) -> None:
        self._config = sandbox_config or WorkerSandboxConfig()
        effective_root: Path | str | None = None
        if root_dir is not None:
            if isinstance(root_dir, str) and not root_dir.strip():
                raise ValueError("dev_tools root_dir cannot be empty")
            effective_root = root_dir
        elif self._config.dev_root_dir is not None and self._config.dev_root_dir.strip():
            effective_root = self._config.dev_root_dir

        if effective_root is None:
            self._root_dir: Path | None = None
        else:
            resolved_root = Path(effective_root).resolve(strict=True)
            if not resolved_root.is_dir():
                raise ValueError(f"dev_tools root_dir is not a directory: {resolved_root}")
            self._root_dir = resolved_root

    @property
    def root_dir(self) -> Path | None:
        return self._root_dir

    @property
    def toolset_name(self) -> str:
        return self.toolset

    def _resolve_step_safely(self, target: Path, root_resolved: Path) -> Path:
        """Resolve `target` rejecting symlink loops (`ELOOP`) and any escape outside `root_resolved`."""
        try:
            resolved = target.resolve(strict=True)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                # Non-existent leaf or broken symlink: resolve non-strictly to verify target jail
                try:
                    resolved = target.resolve(strict=False)
                except (OSError, RuntimeError) as inner_exc:
                    raise PermissionError("path_outside_workspace_root") from inner_exc
            else:
                # ELOOP (symlink cycle), EACCES, ENOTDIR, etc. -> fail closed
                raise PermissionError("path_outside_workspace_root") from exc
        except RuntimeError as exc:
            raise PermissionError("path_outside_workspace_root") from exc

        if not resolved.is_relative_to(root_resolved):
            raise PermissionError("path_outside_workspace_root")
        return resolved

    @staticmethod
    def _enforce_not_restricted(rel_paths: list[Path]) -> None:
        """Raise `PermissionError` if any relative path enters a restricted dir or file."""
        file_violation: str | None = None
        for rel in rel_paths:
            reason = _is_restricted_relative_path(rel)
            if reason == "path_in_restricted_directory":
                raise PermissionError(reason)
            if reason is not None and file_violation is None:
                file_violation = reason
        if file_violation is not None:
            raise PermissionError(file_violation)

    def resolve_jailed_path(self, rel_path: str) -> Path:
        """
        Resolve `rel_path` strictly inside `self.root_dir`.

        Fails closed with `PermissionError("dev_root_dir_not_configured")` when no workspace
        root is configured; rejects NUL bytes, path traversal (`..`) above root, absolute
        escapes, symlink escapes (including intermediate symlinked directories and broken
        symlinks), and symlink loops with `PermissionError("path_outside_workspace_root")`;
        and rejects ignored directories (`path_in_restricted_directory`) and sensitive
        secret/DB files (`path_in_restricted_file`) across both raw and resolved paths.
        """
        if self._root_dir is None:
            raise PermissionError("dev_root_dir_not_configured")

        if not isinstance(rel_path, str) or "\x00" in rel_path:
            raise PermissionError("path_outside_workspace_root")

        root_resolved = self._root_dir.resolve(strict=False)
        raw = rel_path if rel_path != "" else "."
        candidate = Path(raw)

        if candidate.is_absolute():
            resolved = self._resolve_step_safely(candidate, root_resolved)
            check_rels: list[Path] = []
            if candidate.is_relative_to(root_resolved):
                check_rels.append(candidate.relative_to(root_resolved))
            check_rels.append(resolved.relative_to(root_resolved))
            self._enforce_not_restricted(check_rels)
            return resolved

        cur = root_resolved
        raw_seen_parts: list[str] = []
        visited_resolved_rels: list[Path] = []
        for part in candidate.parts:
            if part in ("", "."):
                continue
            if part == "..":
                if cur == root_resolved:
                    raise PermissionError("path_outside_workspace_root")
                cur = cur.parent
            else:
                raw_seen_parts.append(part)
                cur = cur / part
            cur = self._resolve_step_safely(cur, root_resolved)
            visited_resolved_rels.append(cur.relative_to(root_resolved))

        resolved = self._resolve_step_safely(cur, root_resolved)
        visited_resolved_rels.append(resolved.relative_to(root_resolved))
        if raw_seen_parts:
            visited_resolved_rels.insert(0, Path(*raw_seen_parts))
        self._enforce_not_restricted(visited_resolved_rels)
        return resolved

    def tool_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "toolset": self.toolset,
                "tool_name": "dev_tools.list_files",
                "description": (
                    "List regular files inside the read-only jailed workspace root, skipping "
                    "escaped symlinks and ignored directories."
                ),
                "args": {
                    "path": "Optional relative directory inside root (default '.')",
                    "glob": "Optional fnmatch glob pattern (e.g. '*.py')",
                    "limit": "Optional integer max file count (capped by sandbox config)",
                },
                "read_only": True,
            },
            {
                "toolset": self.toolset,
                "tool_name": "dev_tools.read_file",
                "description": (
                    "Read a UTF-8 text file inside the jailed workspace root with strict line "
                    "and byte caps."
                ),
                "args": {
                    "path": "Relative file path inside workspace root",
                    "start_line": "1-based start line (default 1)",
                    "end_line": "Optional inclusive 1-based end line (max 400 lines per call)",
                },
                "read_only": True,
            },
            {
                "toolset": self.toolset,
                "tool_name": "dev_tools.search_code",
                "description": (
                    "Read-only line search across UTF-8 text files inside the jailed workspace "
                    "root (no subprocesses). Regex mode uses RE2 syntax: no backreferences, "
                    "lookaround, atomic groups or possessive quantifiers; \\d, \\w and \\s "
                    "match ASCII only (use \\pL, \\pN for Unicode)."
                ),
                "args": {
                    "pattern": "Substring or RE2 regex pattern (<= 256 chars)",
                    "path": "Optional relative file or directory inside root (default '.')",
                    "literal": "True for literal substring match, False for regex (default True)",
                    "limit": "Optional integer max match count (capped by sandbox config)",
                },
                "read_only": True,
            },
        ]

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        del job_id  # Read-only local tools do not track network ingestion budgets
        if tool_name == "dev_tools.list_files":
            return await asyncio.to_thread(self._list_files, arguments)
        if tool_name == "dev_tools.read_file":
            return await asyncio.to_thread(self._read_file, arguments)
        if tool_name == "dev_tools.search_code":
            return await asyncio.to_thread(self._search_code, arguments)
        raise ValueError(f"Unknown dev_tools tool: {tool_name}")

    def _iter_safe_files(
        self, base_dir: Path, deadline: _WalkDeadline | None = None
    ) -> Iterator[tuple[Path, Path]]:
        """
        Walk `base_dir` with `followlinks=False`, pruning ignored/restricted dirs & symlinked dirs,
        and verifying every file's raw & resolved target is a non-restricted regular file strictly
        inside `root_dir`. Yields `(display_path, resolved_target)` pairs lazily, in sorted order
        within each directory. With a `deadline`, the walk stops once it passes (P4-4: before,
        the whole tree was collected before any deadline started).
        """
        if self._root_dir is None:
            raise PermissionError("dev_root_dir_not_configured")
        root_resolved = self._root_dir.resolve(strict=False)
        if _is_restricted_relative_path(base_dir.relative_to(root_resolved)) is not None:
            return

        for dirpath, dirnames, filenames in os.walk(base_dir, topdown=True, followlinks=False):
            if deadline is not None and deadline.passed():
                return
            current_dir = Path(dirpath)
            # Prune ignored/restricted directories and any symlinked directories before descent
            pruned_dirs: list[str] = []
            for dname in sorted(dirnames):
                if deadline is not None and deadline.passed():
                    return
                if dname in IGNORED_DIR_NAMES or dname.lower() in _IGNORED_DIR_NAMES_LOWER:
                    continue
                dpath = current_dir / dname
                if dpath.is_symlink():
                    continue
                if _is_restricted_relative_path(dpath.relative_to(root_resolved)) is not None:
                    continue
                try:
                    d_resolved = dpath.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not d_resolved.is_relative_to(root_resolved):
                    continue
                if _is_restricted_relative_path(d_resolved.relative_to(root_resolved)) is not None:
                    continue
                pruned_dirs.append(dname)
            dirnames[:] = pruned_dirs

            for fname in sorted(filenames):
                if deadline is not None and deadline.passed():
                    return
                fpath = current_dir / fname
                if _is_restricted_relative_path(fpath.relative_to(root_resolved)) is not None:
                    continue
                try:
                    target = fpath.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not target.is_relative_to(root_resolved):
                    continue
                if _is_restricted_relative_path(target.relative_to(root_resolved)) is not None:
                    continue
                try:
                    st = target.stat()
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                yield fpath, target

    def _list_files(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = arguments.get("path", ".")
        if not isinstance(raw_path, str):
            return {"ok": False, "error": "invalid_path", "read_only": True}

        glob_pat = arguments.get("glob")
        if glob_pat is not None and not isinstance(glob_pat, str):
            return {"ok": False, "error": "invalid_glob", "read_only": True}

        raw_limit = arguments.get("limit")
        if raw_limit is None:
            effective_limit = self._config.dev_max_results
        elif _is_valid_positive_int(raw_limit):
            effective_limit = min(raw_limit, self._config.dev_max_results)
        else:
            return {"ok": False, "error": "invalid_limit", "read_only": True}

        try:
            target_dir = self.resolve_jailed_path(raw_path)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc), "read_only": True}

        if not target_dir.exists():
            return {"ok": False, "error": "path_not_found", "read_only": True}
        if not target_dir.is_dir():
            return {"ok": False, "error": "not_a_directory", "read_only": True}

        assert self._root_dir is not None
        root_resolved = self._root_dir.resolve(strict=False)
        rel_root = target_dir.relative_to(root_resolved).as_posix()

        files: list[str] = []
        truncated = False
        deadline = _WalkDeadline(MAX_SEARCH_DURATION_SEC)

        for fpath, _target in self._iter_safe_files(target_dir, deadline):
            rel_from_root = fpath.relative_to(root_resolved).as_posix()
            if glob_pat is not None:
                rel_from_base = fpath.relative_to(target_dir).as_posix()
                if not (
                    fnmatch.fnmatch(rel_from_root, glob_pat)
                    or fnmatch.fnmatch(rel_from_base, glob_pat)
                    or fnmatch.fnmatch(fpath.name, glob_pat)
                ):
                    continue
            if len(files) >= effective_limit:
                truncated = True
                break
            files.append(rel_from_root)
        truncated = truncated or deadline.hit

        return {
            "ok": True,
            "root": rel_root,
            "files": files,
            "truncated": truncated,
            "read_only": True,
        }

    def _read_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            return {"ok": False, "error": "invalid_path", "read_only": True}

        start_line = arguments.get("start_line", 1)
        end_line = arguments.get("end_line")
        if not _is_valid_positive_int(start_line):
            return {"ok": False, "error": "invalid_line_range", "read_only": True}
        if end_line is not None and (not _is_valid_positive_int(end_line) or end_line < start_line):
            return {"ok": False, "error": "invalid_line_range", "read_only": True}

        try:
            resolved = self.resolve_jailed_path(raw_path)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc), "read_only": True}

        if not resolved.exists():
            return {"ok": False, "error": "file_not_found", "read_only": True}
        try:
            st = resolved.stat()
        except OSError:
            return {"ok": False, "error": "file_not_found", "read_only": True}
        if not stat.S_ISREG(st.st_mode):
            return {"ok": False, "error": "not_a_regular_file", "read_only": True}

        assert self._root_dir is not None
        max_bytes = self._config.dev_max_file_bytes
        root_resolved = self._root_dir.resolve(strict=False)
        rel_posix = resolved.relative_to(root_resolved).as_posix()

        if st.st_size == 0:
            return {
                "ok": True,
                "path": rel_posix,
                "content": "",
                "start_line": 1,
                "end_line": 0,
                "total_lines": 0,
                "truncated": False,
                "read_only": True,
            }

        # Sniff initial bytes for binary NULs / invalid UTF-8 before full read
        try:
            with resolved.open("rb") as fh:
                sniff = fh.read(_BINARY_SNIFF_BYTES)
                sniff_may_truncate = st.st_size > len(sniff)
                if (
                    _decode_utf8_strict_or_boundary(sniff, may_be_truncated=sniff_may_truncate)
                    is None
                ):
                    return {"ok": False, "error": "binary_file_not_supported", "read_only": True}

                fh.seek(0)
                max_end_line = start_line + MAX_READ_LINES - 1
                requested_end = (
                    min(end_line, max_end_line) if end_line is not None else max_end_line
                )
                truncated = bool(end_line is not None and end_line > max_end_line)

                collected_chunks: list[str] = []
                collected_bytes = 0
                line_no = 0
                last_included_line = start_line - 1
                reached_byte_cap = False
                has_more_lines_after_cap = False
                bytes_scanned = 0
                continuing_oversized_line = False

                while True:
                    # Bound readline size so a single multi-GB line cannot exhaust RAM
                    raw_line = fh.readline(max_bytes + 4096)
                    if not raw_line:
                        break
                    bytes_scanned += len(raw_line)
                    if b"\x00" in raw_line:
                        return {
                            "ok": False,
                            "error": "binary_file_not_supported",
                            "read_only": True,
                        }

                    is_new_line = not continuing_oversized_line
                    line_ended = raw_line.endswith(b"\n") or fh.tell() >= st.st_size
                    continuing_oversized_line = not line_ended

                    if is_new_line:
                        line_no += 1
                    else:
                        # Continuation chunk of an already-oversized line: keep scanning up to cap
                        if bytes_scanned >= _MAX_TOTAL_LINE_SCAN_BYTES:
                            truncated = True
                            break
                        continue

                    if line_no < start_line:
                        if bytes_scanned >= _MAX_TOTAL_LINE_SCAN_BYTES:
                            truncated = True
                            break
                        continue

                    if line_no > requested_end:
                        has_more_lines_after_cap = True
                        if end_line is None:
                            truncated = True
                        if (
                            st.st_size > _MAX_TOTAL_LINE_SCAN_BYTES
                            or bytes_scanned >= _MAX_TOTAL_LINE_SCAN_BYTES
                        ):
                            truncated = True
                            break
                        continue

                    if reached_byte_cap:
                        has_more_lines_after_cap = True
                        if (
                            st.st_size > _MAX_TOTAL_LINE_SCAN_BYTES
                            or bytes_scanned >= _MAX_TOTAL_LINE_SCAN_BYTES
                        ):
                            break
                        continue

                    if continuing_oversized_line:
                        # Single line exceeded max_bytes + 4096 -> slice cleanly to remaining cap
                        budget_rem = max_bytes - collected_bytes
                        if budget_rem > 0 and not collected_chunks:
                            sliced = raw_line[:budget_rem]
                            decoded_partial = _decode_utf8_strict_or_boundary(
                                sliced, may_be_truncated=True
                            )
                            if decoded_partial is None:
                                return {
                                    "ok": False,
                                    "error": "binary_file_not_supported",
                                    "read_only": True,
                                }
                            collected_chunks.append(decoded_partial)
                            collected_bytes += len(decoded_partial.encode("utf-8"))
                            last_included_line = line_no
                        reached_byte_cap = True
                        truncated = True
                        if bytes_scanned >= _MAX_TOTAL_LINE_SCAN_BYTES:
                            break
                        continue

                    decoded_line = _decode_utf8_strict_or_boundary(raw_line, may_be_truncated=False)
                    if decoded_line is None:
                        return {
                            "ok": False,
                            "error": "binary_file_not_supported",
                            "read_only": True,
                        }

                    line_utf8_len = len(decoded_line.encode("utf-8"))
                    if collected_bytes + line_utf8_len > max_bytes:
                        if not collected_chunks:
                            # First line itself exceeds max_bytes -> slice cleanly to fit
                            sliced = raw_line[:max_bytes]
                            partial = _decode_utf8_strict_or_boundary(sliced, may_be_truncated=True)
                            if partial is None:
                                return {
                                    "ok": False,
                                    "error": "binary_file_not_supported",
                                    "read_only": True,
                                }
                            collected_chunks.append(partial)
                            collected_bytes += len(partial.encode("utf-8"))
                            last_included_line = line_no
                        reached_byte_cap = True
                        truncated = True
                        if st.st_size > _MAX_TOTAL_LINE_SCAN_BYTES:
                            break
                        continue

                    collected_chunks.append(decoded_line)
                    collected_bytes += line_utf8_len
                    last_included_line = line_no

                if reached_byte_cap and has_more_lines_after_cap:
                    truncated = True

        except OSError as exc:
            return {"ok": False, "error": f"read_error:{type(exc).__name__}", "read_only": True}

        content = "".join(collected_chunks)
        actual_end = last_included_line if collected_chunks else min(start_line - 1, line_no)
        return {
            "ok": True,
            "path": rel_posix,
            "content": content,
            "start_line": start_line,
            "end_line": actual_end,
            "total_lines": line_no,
            "truncated": truncated,
            "read_only": True,
        }

    def _search_code(self, arguments: dict[str, Any]) -> dict[str, Any]:
        pattern = arguments.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return {"ok": False, "error": "invalid_pattern", "read_only": True}
        if len(pattern) > MAX_SEARCH_PATTERN_LEN:
            return {"ok": False, "error": "pattern_too_long", "read_only": True}

        raw_path = arguments.get("path", ".")
        if not isinstance(raw_path, str):
            return {"ok": False, "error": "invalid_path", "read_only": True}

        literal = arguments.get("literal", True)
        if not isinstance(literal, bool):
            return {"ok": False, "error": "invalid_literal_flag", "read_only": True}

        raw_limit = arguments.get("limit")
        if raw_limit is None:
            effective_limit = self._config.dev_max_results
        elif _is_valid_positive_int(raw_limit):
            effective_limit = min(raw_limit, self._config.dev_max_results)
        else:
            return {"ok": False, "error": "invalid_limit", "read_only": True}

        compiled: Any | None = None
        if not literal:
            compiled, regex_error = _compile_search_regex(pattern)
            if regex_error is not None:
                return {"ok": False, "error": regex_error, "read_only": True}

        try:
            target = self.resolve_jailed_path(raw_path)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc), "read_only": True}

        if not target.exists():
            return {"ok": False, "error": "path_not_found", "read_only": True}

        assert self._root_dir is not None
        root_resolved = self._root_dir.resolve(strict=False)
        # P4-4: the deadline starts before the walk, which now counts against it.
        deadline = _WalkDeadline(MAX_SEARCH_DURATION_SEC)
        candidates: Iterable[tuple[Path, Path]]
        if target.is_dir():
            candidates = self._iter_safe_files(target, deadline)
        else:
            try:
                st = target.stat()
            except OSError:
                return {"ok": False, "error": "path_not_found", "read_only": True}
            if not stat.S_ISREG(st.st_mode):
                return {"ok": False, "error": "not_a_regular_file", "read_only": True}
            candidates = [(target, target)]

        max_scan_bytes = max(self._config.dev_max_file_bytes * 8, 512 * 1024)
        matches: list[dict[str, Any]] = []
        truncated = False

        for fpath, resolved_file in candidates:
            if truncated:
                break
            if deadline.passed():
                truncated = True
                break
            try:
                st = resolved_file.stat()
            except OSError:
                continue
            if st.st_size == 0 or st.st_size > max_scan_bytes:
                continue
            try:
                raw_bytes = resolved_file.read_bytes()
            except OSError:
                continue
            decoded = _decode_utf8_strict_or_boundary(raw_bytes, may_be_truncated=False)
            if decoded is None:
                # Skip binary files silently
                continue

            rel_posix = fpath.relative_to(root_resolved).as_posix()
            for line_no, line in enumerate(decoded.splitlines(), start=1):
                if (not literal or (line_no & 0x3F) == 0) and deadline.passed():
                    truncated = True
                    break
                scan_line = line[:MAX_SEARCH_LINE_CHARS]
                matched = (
                    (pattern in scan_line)
                    if literal
                    else (compiled is not None and compiled.search(scan_line) is not None)
                )
                if not matched:
                    continue
                if len(matches) >= effective_limit:
                    truncated = True
                    break
                snippet = scan_line[:_MAX_MATCH_LINE_CHARS]
                if len(line) > _MAX_MATCH_LINE_CHARS:
                    snippet = snippet.rstrip() + "..."
                matches.append(
                    {
                        "path": rel_posix,
                        "line": line_no,
                        "text": snippet,
                    }
                )

        # The walk may have stopped at the deadline without the loop seeing it (P4-4).
        truncated = truncated or deadline.hit

        return {
            "ok": True,
            "pattern": pattern,
            "matches": matches,
            "truncated": truncated,
            "read_only": True,
        }


__all__ = [
    "IGNORED_DIR_NAMES",
    "MAX_READ_LINES",
    "MAX_SEARCH_DURATION_SEC",
    "MAX_SEARCH_LINE_CHARS",
    "MAX_SEARCH_PATTERN_LEN",
    "DevReadonlyToolset",
]
