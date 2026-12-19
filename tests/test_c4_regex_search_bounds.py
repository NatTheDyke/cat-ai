"""
C4 (M1-P3): bounded regex search in `DevReadonlyToolset.search_code`
(docs/phase2_runtime_refactor_plan.md C4; OUTSTANDING_ISSUES.md §2.2).

Regex mode compiles with RE2 (google-re2), whose search is linear in the line length, so no
pattern can backtrack. Constructs RE2 lacks are rejected as `unsupported_regex_pattern`, and there
is no fallback to CPython `re`. Per-line caps, result caps and the overall search budget still
apply, and a cancelled search's worker thread stops within that budget.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from cat_ai.mcp.builtin_servers import dev_readonly
from cat_ai.mcp.builtin_servers.dev_readonly import (
    MAX_SEARCH_LINE_CHARS,
    DevReadonlyToolset,
    _compile_search_regex,
)

pytestmark = pytest.mark.asyncio

ADVERSARIAL_LINE = "a" * (MAX_SEARCH_LINE_CHARS - 1) + "!"

# OUTSTANDING_ISSUES.md §2.2: fixed repeats after an overlapping loop, 6.7-8+ s each on CPython.
LEDGER_PATTERNS = (
    r"a+(?:aa){16}$",
    r"a+(?:aa){256}$",
    r"a+(?:aa){512}$",
    r"a+(?:aa){512}a?a?a?a?$",
    r"\w+?(?:\w\w){32}$",
    r"a+?(?:aa){256}a?a?$",
)
# Linear but expensive for RE2 on a 4096-char line (the costliest found, ~40-60 ms per line).
HEAVY_PATTERNS = (r".{1000}x", r"(?:.{0,1000})x", r"[^x]{1000}y", r"(?s)(?:.*a){1000}")


async def _search(toolset: DevReadonlyToolset, pattern: str, path: str = ".") -> dict[str, Any]:
    return await toolset.invoke(
        "dev_tools.search_code", {"path": path, "pattern": pattern, "literal": False}
    )


def _repo(tmp_path: Path, lines: list[str], *, files: int = 1) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    for i in range(files):
        (root / f"f{i}.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("pattern", LEDGER_PATTERNS)
async def test_ledger_fixed_repeat_patterns_complete_fast(tmp_path: Path, pattern: str) -> None:
    toolset = DevReadonlyToolset(root_dir=_repo(tmp_path, [ADVERSARIAL_LINE]))
    started = time.perf_counter()
    res = await _search(toolset, pattern)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert res["ok"] is True and res["matches"] == []
    assert elapsed_ms < 50.0, f"{pattern!r} took {elapsed_ms:.1f} ms"


@pytest.mark.parametrize("pattern", HEAVY_PATTERNS)
async def test_heaviest_linear_patterns_stay_bounded_per_line(
    tmp_path: Path, pattern: str
) -> None:
    toolset = DevReadonlyToolset(root_dir=_repo(tmp_path, [_costly_line()]))
    started = time.perf_counter()
    res = await _search(toolset, pattern)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert res["ok"] is True
    assert elapsed_ms < 250.0, f"{pattern!r} took {elapsed_ms:.1f} ms on one line"


def _costly_line() -> str:
    return "".join("abcdefghij"[i % 10] for i in range(MAX_SEARCH_LINE_CHARS))


async def test_corpus_search_stops_at_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RE2's DFA caches states, so after the first costly line a corpus scans in microseconds per
    # line; a 1 ms budget makes the deadline, checked before every regex line, cut in.
    toolset = DevReadonlyToolset(root_dir=_repo(tmp_path, [_costly_line()] * 100, files=4))
    monkeypatch.setattr(dev_readonly, "MAX_SEARCH_DURATION_SEC", 0.001)
    started = time.perf_counter()
    res = await _search(toolset, r".{1000}x")
    elapsed = time.perf_counter() - started
    assert res["ok"] is True and res["truncated"] is True and res["matches"] == []
    # It overruns the budget by at most one line's work.
    assert elapsed < 0.25, f"search ran {elapsed:.2f} s against a 1 ms budget"


async def test_cancelled_search_leaves_no_runaway_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = _costly_line()
    toolset = DevReadonlyToolset(root_dir=_repo(tmp_path, [line] * 100, files=4))
    monkeypatch.setattr(dev_readonly, "MAX_SEARCH_DURATION_SEC", 0.3)
    started_evt = threading.Event()
    finished_evt = threading.Event()
    original = toolset._search_code

    def _tracked(arguments: dict[str, Any]) -> dict[str, Any]:
        started_evt.set()
        try:
            return original(arguments)
        finally:
            finished_evt.set()

    monkeypatch.setattr(toolset, "_search_code", _tracked)
    task = asyncio.create_task(_search(toolset, r".{1000}x"))
    assert await asyncio.to_thread(started_evt.wait, 2.0)
    cancelled_at = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The thread cannot be interrupted, but it ends at the search budget.
    assert await asyncio.to_thread(finished_evt.wait, 2.0)
    assert time.perf_counter() - cancelled_at < 0.3 + 0.25


@pytest.mark.parametrize(
    ("pattern", "error"),
    [
        (r"(a)\1", "unsupported_regex_pattern"),  # backreference
        (r"(?=a)b", "unsupported_regex_pattern"),  # lookahead
        (r"(?<!a)b", "unsupported_regex_pattern"),  # lookbehind
        (r"(?>a)b", "unsupported_regex_pattern"),  # atomic group
        (r"a++", "unsupported_regex_pattern"),  # possessive quantifier
        (r"(a)?(?(1)b|c)", "unsupported_regex_pattern"),  # conditional
        (r"\pL{1000}", "unsupported_regex_pattern"),  # program exceeds the RE2 memory budget
        (r"[unclosed", "invalid_regex_pattern"),
        (r"x{2,1}", "invalid_regex_pattern"),
        (r"(", "invalid_regex_pattern"),
    ],
)
async def test_unsupported_and_invalid_patterns_fail_predictably(
    tmp_path: Path, pattern: str, error: str
) -> None:
    toolset = DevReadonlyToolset(root_dir=_repo(tmp_path, ["abc"]))
    assert await _search(toolset, pattern) == {"ok": False, "error": error, "read_only": True}


async def test_no_fallback_to_cpython_re(monkeypatch: pytest.MonkeyPatch) -> None:
    compiled, error = _compile_search_regex(r"def\s+\w+\(")
    assert error is None and not isinstance(compiled, re.Pattern)

    class _NoCPythonRe:
        error = re.error

        @staticmethod
        def compile(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("CPython re must not compile a searchable pattern")

    # Replace only dev_readonly's reference to `re`, not the shared module.
    monkeypatch.setattr(dev_readonly, "re", _NoCPythonRe)
    for pattern in (*LEDGER_PATTERNS, *HEAVY_PATTERNS, r"(?i)todo|fixme"):
        _, error = _compile_search_regex(pattern)
        assert error is None, pattern


async def test_regex_and_literal_semantics(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        [
            "def compute_total(x):",
            "    # TODO: café a.b",
            "class Widget:",
            "axb",
        ],
    )
    toolset = DevReadonlyToolset(root_dir=root)

    async def lines(pattern: str, *, literal: bool) -> list[int]:
        res = await toolset.invoke(
            "dev_tools.search_code", {"pattern": pattern, "path": ".", "literal": literal}
        )
        assert res["ok"] is True and res["read_only"] is True
        return [m["line"] for m in res["matches"]]

    assert await lines(r"def\s+[a-z_]+\(", literal=False) == [1]
    assert await lines(r"(?i)todo|fixme", literal=False) == [2]
    assert await lines(r"^class\s+\w+:$", literal=False) == [3]
    assert await lines(r"caf\pL", literal=False) == [2]  # Unicode class
    assert await lines(r"caf\w", literal=False) == []  # \w is ASCII-only in RE2
    assert await lines(r"a.b", literal=False) == [2, 4]
    assert await lines("a.b", literal=True) == [2]  # literal mode is unchanged
