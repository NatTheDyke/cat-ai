"""
Branch-arm coverage for selected modules, measured with `sys.monitoring` (CPython 3.14+).

Runs the test suite in-process with a small pytest plugin that records every taken branch arm
(`BRANCH_LEFT` / `BRANCH_RIGHT`) in the target files, then compares them with every branch the
compiler emitted (`code.co_branches()`). Line coverage overstates protection of fail-closed
guards, because a multi-condition `if a or b or c:` line counts as covered when any one arm
runs; this tool counts each arm.

Usage (from the repository root):

    .venv/bin/python tools/branch_coverage.py                    # whole suite, default targets
    .venv/bin/python tools/branch_coverage.py tests/test_c0_*.py  # extra args go to pytest
    .venv/bin/python tools/branch_coverage.py --target src/cat_ai/output/coordinator.py
    .venv/bin/python tools/branch_coverage.py --json cov.json --top 20

`__annotate__` functions are compiler-generated (PEP 649) and are reported separately, not
counted in the adjusted total. Used for the Phase 2 refactor baselines in
docs/phase2_refactor_c0_branch_inventory.md §1.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_TARGETS = ("src/cat_ai/runtime/engine.py", "src/cat_ai/memory/privacy.py")
_TOOL_ID = 5  # sys.monitoring.COVERAGE_ID; this tool is a coverage tool
_ANNOTATE = "__annotate__"

Arm = tuple[str, int, int, int]  # (qualname, first line, source offset, destination offset)


class BranchRecorder:
    """Pytest plugin object recording taken branch arms in the target files."""

    def __init__(self, targets: list[Path]) -> None:
        self.targets = {str(t.resolve()): t for t in targets}
        self.taken: dict[str, set[Arm]] = {key: set() for key in self.targets}

    def _on_branch(self, code: types.CodeType, src: int, dest: int) -> Any:
        key = code.co_filename
        arms = self.taken.get(key)
        if arms is None:
            return sys.monitoring.DISABLE
        arms.add((code.co_qualname, code.co_firstlineno, src, dest))
        return None

    def pytest_configure(self, config: Any) -> None:
        mon = sys.monitoring
        mon.use_tool_id(_TOOL_ID, "branch_coverage")
        mon.register_callback(_TOOL_ID, mon.events.BRANCH_LEFT, self._on_branch)
        mon.register_callback(_TOOL_ID, mon.events.BRANCH_RIGHT, self._on_branch)
        mon.set_events(_TOOL_ID, mon.events.BRANCH_LEFT | mon.events.BRANCH_RIGHT)

    def pytest_unconfigure(self, config: Any) -> None:
        sys.monitoring.set_events(_TOOL_ID, 0)
        sys.monitoring.free_tool_id(_TOOL_ID)


def _code_objects(path: Path) -> list[types.CodeType]:
    found: list[types.CodeType] = []

    def walk(code: types.CodeType) -> None:
        found.append(code)
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                walk(const)

    walk(compile(path.read_text(encoding="utf-8"), str(path.resolve()), "exec"))
    return found


def _line_of(code: types.CodeType, offset: int) -> int | None:
    for start, end, line in code.co_lines():
        if start <= offset < end:
            return line
    return None


def branch_rows(path: Path, taken: set[Arm]) -> list[dict[str, Any]]:
    """One row per compiled branch: where it is and which of its two arms ran."""
    rows = []
    for code in _code_objects(path):
        for src, left, right in code.co_branches():
            key = (code.co_qualname, code.co_firstlineno)
            rows.append(
                {
                    "function": code.co_qualname,
                    "line": _line_of(code, src),
                    "left_taken": (*key, src, left) in taken,
                    "right_taken": (*key, src, right) in taken,
                }
            )
    return rows


def _owner(qualname: str) -> str:
    return qualname.split(".<locals>")[0]


def report(path: Path, rows: list[dict[str, Any]], top: int) -> dict[str, Any]:
    total = 2 * len(rows)
    hit = sum(r["left_taken"] + r["right_taken"] for r in rows)
    real = [r for r in rows if not r["function"].endswith(_ANNOTATE)]
    real_total = 2 * len(real)
    real_hit = sum(r["left_taken"] + r["right_taken"] for r in real)
    per_function: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        counts = per_function[_owner(r["function"])]
        counts[0] += 2
        counts[1] += r["left_taken"] + r["right_taken"]

    pct = 100 * hit / total if total else 100.0
    real_pct = 100 * real_hit / real_total if real_total else 100.0
    print(f"{path}: branch arms {hit}/{total} = {pct:.1f}%")
    print(f"  excluding {_ANNOTATE}: {real_hit}/{real_total} = {real_pct:.1f}%")
    ranked = sorted(per_function.items(), key=lambda kv: kv[1][1] - kv[1][0])
    for name, (arms, taken_arms) in ranked[:top]:
        if arms == taken_arms:
            break
        print(f"  {name:60} {taken_arms:5}/{arms:<5} ({arms - taken_arms} arms untaken)")
    return {
        "arms_taken": hit,
        "arms_total": total,
        "arms_taken_excluding_annotate": real_hit,
        "arms_total_excluding_annotate": real_total,
        "per_function": {k: {"taken": v[1], "total": v[0]} for k, v in per_function.items()},
        "branches": rows,
    }


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 14):
        print("branch_coverage needs CPython 3.14+ (sys.monitoring BRANCH_LEFT/RIGHT).")
        return 2
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--target",
        action="append",
        type=Path,
        help="Source file to measure (repeatable). Default: engine.py and privacy.py.",
    )
    parser.add_argument("--json", type=Path, help="Write per-branch results to this file.")
    parser.add_argument("--top", type=int, default=8, help="Functions to list per file.")
    args, pytest_args = parser.parse_known_args(argv)
    targets = args.target or [Path(t) for t in DEFAULT_TARGETS]
    for target in targets:
        if not target.is_file():
            parser.error(f"no such file: {target}")

    import pytest

    recorder = BranchRecorder(targets)
    exit_code = int(pytest.main(["-q", *pytest_args], plugins=[recorder]))

    results = {}
    for key, target in recorder.targets.items():
        rows = branch_rows(target, recorder.taken[key])
        results[str(target)] = report(target, rows, args.top)
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
