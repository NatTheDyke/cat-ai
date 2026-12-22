"""
P4-4 (Pass 4): the dev tools' directory walk counts against the search deadline.

`search_code` and `list_files` collected the whole tree before `search_code` started its
deadline, and `list_files` had none; on a 232k-file root each took about 15 s. The walk is now
lazy and checks one deadline shared with the scan, and both tools report `truncated` when
it passes.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cat_ai.mcp.builtin_servers import dev_readonly
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset

_DIRS = 40
_PER_DIR_SEC = 0.05
_DEADLINE_SEC = 0.2


def _tree(root: Path) -> None:
    for i in range(_DIRS):
        d = root / f"d{i:03d}"
        d.mkdir(parents=True)
        (d / "a.py").write_text("x = 1\n", encoding="utf-8")


@pytest.fixture
def slow_walk(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make each directory the walk visits cost `_PER_DIR_SEC`, as on a large slow tree."""
    visited: list[str] = []
    real_walk = os.walk

    def _walk(*args: Any, **kwargs: Any) -> Iterator[tuple[str, list[str], list[str]]]:
        for entry in real_walk(*args, **kwargs):
            time.sleep(_PER_DIR_SEC)
            visited.append(entry[0])
            yield entry

    monkeypatch.setattr(dev_readonly.os, "walk", _walk)
    monkeypatch.setattr(dev_readonly, "MAX_SEARCH_DURATION_SEC", _DEADLINE_SEC)
    return visited


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("_search_code", {"pattern": "no_such_text_p44", "literal": True}),
        ("_list_files", {"glob": "*.no_such_ext"}),
    ],
)
def test_walk_stops_at_the_deadline(
    tmp_path: Path, slow_walk: list[str], tool: str, args: dict[str, Any]
) -> None:
    _tree(tmp_path)
    toolset = DevReadonlyToolset(root_dir=tmp_path)
    t0 = time.monotonic()
    res = getattr(toolset, tool)(args)
    elapsed = time.monotonic() - t0
    assert res["ok"] is True and res["truncated"] is True
    # The full walk would take _DIRS * _PER_DIR_SEC = 2 s.
    assert elapsed < _DEADLINE_SEC + 0.5
    assert len(slow_walk) < _DIRS


def test_results_within_the_deadline_are_unchanged(tmp_path: Path) -> None:
    """Under the deadline both tools return what the eager walk returned, in the same order."""
    _tree(tmp_path)
    (tmp_path / "d000" / "b.txt").write_text("needle\n", encoding="utf-8")
    (tmp_path / "d000" / "sub").mkdir()
    (tmp_path / "d000" / "sub" / "c.py").write_text("needle = 2\n", encoding="utf-8")
    toolset = DevReadonlyToolset(root_dir=tmp_path)

    listed = toolset._list_files({"limit": 1000})
    expected = ["d000/a.py", "d000/b.txt", "d000/sub/c.py"] + [
        f"d{i:03d}/a.py" for i in range(1, _DIRS)
    ]
    assert listed["truncated"] is False
    assert listed["files"] == expected

    found = toolset._search_code({"pattern": "needle", "literal": True})
    assert found["truncated"] is False
    assert [(m["path"], m["line"]) for m in found["matches"]] == [
        ("d000/b.txt", 1),
        ("d000/sub/c.py", 1),
    ]


def test_walk_of_directories_with_no_files_stops_at_the_deadline(
    tmp_path: Path, slow_walk: list[str]
) -> None:
    """Only the per-directory check can stop a walk that finds no files."""
    for i in range(_DIRS):
        (tmp_path / f"e{i:03d}" / "inner").mkdir(parents=True)
    toolset = DevReadonlyToolset(root_dir=tmp_path)
    res = toolset._list_files({})
    assert res["ok"] is True and res["truncated"] is True and res["files"] == []
    assert len(slow_walk) < _DIRS


def test_walk_of_one_large_directory_stops_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the per-file check can stop a walk inside one directory of slow-to-check files."""
    files = 60
    for i in range(files):
        (tmp_path / f"f{i:03d}.py").write_text("x = 1\n", encoding="utf-8")
    checked: list[str] = []
    real_check = dev_readonly._is_restricted_relative_path

    def _slow_check(rel: Any) -> Any:
        if str(rel).endswith(".py"):
            time.sleep(0.02)
            checked.append(str(rel))
        return real_check(rel)

    monkeypatch.setattr(dev_readonly, "_is_restricted_relative_path", _slow_check)
    monkeypatch.setattr(dev_readonly, "MAX_SEARCH_DURATION_SEC", _DEADLINE_SEC)
    toolset = DevReadonlyToolset(root_dir=tmp_path)
    res = toolset._list_files({"glob": "*.no_such_ext"})
    assert res["ok"] is True and res["truncated"] is True
    # Each file is checked twice (raw path and resolved target).
    assert len(checked) < 2 * files


def test_walk_of_one_directory_with_many_subdirs_stops_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the per-subdirectory check in the prune loop can stop a wide dir of slow subdirs."""
    subdirs = 60
    for i in range(subdirs):
        (tmp_path / f"sub{i:03d}").mkdir()
    checked: list[str] = []
    real_check = dev_readonly._is_restricted_relative_path

    def _slow_check(rel: Any) -> Any:
        if str(rel).startswith("sub"):
            time.sleep(0.02)
            checked.append(str(rel))
        return real_check(rel)

    monkeypatch.setattr(dev_readonly, "_is_restricted_relative_path", _slow_check)
    monkeypatch.setattr(dev_readonly, "MAX_SEARCH_DURATION_SEC", _DEADLINE_SEC)
    toolset = DevReadonlyToolset(root_dir=tmp_path)
    res = toolset._list_files({})
    assert res["ok"] is True and res["truncated"] is True
    assert len(checked) < 2 * subdirs
