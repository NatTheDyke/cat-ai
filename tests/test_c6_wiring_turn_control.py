"""
C6: wiring and turn control extracted from `CognitiveEngine` (docs/phase2_runtime_refactor_plan.md).

Pins what the move must preserve: one `TurnControl` per engine whose registries are left empty
after normal completion, an exception, concurrent streams and shutdown; turn and goal abort
bindings that clean each other up; `close()` cancelling in-flight turns; and composition that
starts nothing, reuses injected fakes and never imports the engine.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.wiring import build_engine_components
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness

pytestmark = pytest.mark.asyncio

RUNTIME = Path(__file__).resolve().parents[1] / "src" / "cat_ai" / "runtime"


def _mock_client() -> LlamaServerClient:
    return LlamaServerClient(
        base_url="http://mock-c6.local",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={})),
    )


def _registries_empty(turns: TurnControl) -> bool:
    return not (
        turns._active_turn_aborts
        or turns._active_turn_owners
        or turns._active_goal_aborts
        or turns._abort_event_goals
        or turns._active_turn_tasks
    )


# ---------------------------------------------------------------------------
# TurnControl unit contracts
# ---------------------------------------------------------------------------


async def test_turn_and_goal_abort_bindings_clean_each_other_up() -> None:
    turns = TurnControl()
    g1, g2 = uuid4(), uuid4()
    a, b = asyncio.Event(), asyncio.Event()
    turns.register_turn_abort("s1", a, owner_person_id="alice")
    turns.register_turn_abort("s1", b, owner_person_id="bob")
    turns.register_goal_abort(g1, a)
    turns.register_goal_abort(g2, a)
    turns.register_goal_abort(g2, b)
    assert turns.has_inflight_turns("s1") and not turns.has_inflight_turns("s2")
    assert set(turns.goal_ids_with_turns()) == {g1, g2}

    # Scoped stream abort signals only the owner's turn; repeats count nothing new.
    assert turns.abort_stream_turns("s1", only_owner_person_id="bob") == 1
    assert b.is_set() and not a.is_set()
    assert turns.abort_stream_turns("s1", only_owner_person_id="bob") == 0
    assert turns.abort_goal_turns(g2) == 1  # `b` was already set
    assert a.is_set()

    # Unregistering a turn also drops every goal binding of its event.
    turns.unregister_turn_abort("s1", a)
    assert set(turns.goal_ids_with_turns()) == {g2}
    turns.unregister_goal_abort(g2, b)
    turns.unregister_turn_abort("s1", b)
    assert _registries_empty(turns)
    # Unregistering twice is harmless.
    turns.unregister_turn_abort("s1", b)
    turns.unregister_goal_abort(g2, b)
    assert _registries_empty(turns)


async def test_abort_all_turns_and_stream_locks() -> None:
    turns = TurnControl()
    evs = [asyncio.Event() for _ in range(3)]
    turns.register_turn_abort("s1", evs[0])
    turns.register_turn_abort("s2", evs[1])
    turns.register_goal_abort(uuid4(), evs[2])  # bound to a goal only (worker re-entry shape)
    turns.abort_all_turns()
    assert all(ev.is_set() for ev in evs)
    assert turns.stream_lock("s1") is turns.stream_lock("s1")
    assert turns.stream_lock("s1") is not turns.stream_lock("s2")


async def test_task_tracking_wait_idle_and_cancel() -> None:
    turns = TurnControl()

    class _Workers:
        waits = 0

        async def wait_idle(self) -> None:
            self.waits += 1

        def active_job_ids(self) -> tuple[str, ...]:
            return ()

    workers = _Workers()
    done: list[str] = []

    async def _second() -> None:
        await asyncio.sleep(0.02)
        done.append("second")

    async def _first() -> None:
        await asyncio.sleep(0)
        # A task spawned while `wait_idle` is gathering is waited for too.
        turns.track_task(asyncio.create_task(_second()))
        done.append("first")

    turns.track_task(asyncio.create_task(_first()))
    await turns.wait_idle(workers)
    assert done == ["first", "second"] and workers.waits >= 1
    assert not turns._active_turn_tasks  # done tasks discard themselves

    blocker = asyncio.Event()
    task = asyncio.create_task(blocker.wait())
    turns.track_task(task)
    await turns.cancel_tasks()
    assert task.cancelled() and not turns._active_turn_tasks


# ---------------------------------------------------------------------------
# Engine integration
# ---------------------------------------------------------------------------


def _block_full_parser(engine: CognitiveEngine, entered: asyncio.Event, release: asyncio.Event) -> None:
    async def _blocked(*_: Any, **__: Any) -> Any:
        entered.set()
        await release.wait()
        raise RuntimeError("released")

    engine.full_parser.parse = _blocked  # type: ignore[method-assign]
    engine.full_parser.parse_public = _blocked  # type: ignore[method-assign]


async def test_turn_registrations_released_after_exception_and_concurrent_streams(
    tmp_path: Path,
) -> None:
    async with CognitiveEngine(
        db_path=tmp_path / "c6_exc.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        streams = ("room:c6_a", "room:c6_b")
        for sid in streams:
            engine.configure_stream(sid, audience_mode="complete_member_list", known_audience_ids=("alice",))
        entered, release = asyncio.Event(), asyncio.Event()
        _block_full_parser(engine, entered, release)

        turns = [
            asyncio.create_task(
                engine.handle_percept(_percept("alice", "@cat hello", stream_id=sid, mention=True))
            )
            for sid in streams
        ]
        await asyncio.wait_for(entered.wait(), timeout=5)
        for _ in range(20):
            if all(engine._turns.has_inflight_turns(sid) for sid in streams):
                break
            await asyncio.sleep(0.01)
        assert all(engine._turns.has_inflight_turns(sid) for sid in streams)

        release.set()
        await asyncio.gather(*turns, return_exceptions=True)
        await engine.wait_idle()
        assert _registries_empty(engine._turns)


async def test_close_cancels_inflight_turn_and_leaves_no_registration(tmp_path: Path) -> None:
    engine = CognitiveEngine(
        db_path=tmp_path / "c6_close.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    )
    await engine.start()
    engine.configure_stream("room:c6_close", audience_mode="complete_member_list", known_audience_ids=("alice",))
    entered, never = asyncio.Event(), asyncio.Event()
    _block_full_parser(engine, entered, never)
    await engine.submit_percept(
        _percept("alice", "@cat hello", stream_id="room:c6_close", mention=True)
    )
    await asyncio.wait_for(entered.wait(), timeout=5)
    assert engine._turns.has_inflight_turns("room:c6_close")
    turns = engine._turns
    await engine.close()
    assert turns.closing
    assert _registries_empty(turns)


async def test_engine_owns_one_turn_control(tmp_path: Path) -> None:
    engine = CognitiveEngine(
        db_path=tmp_path / "c6_one.db", config_dir="config", llama_client=_mock_client()
    )
    assert isinstance(engine._turns, TurnControl)
    assert not engine._turns.closing
    assert not [v for v in vars(engine).values() if isinstance(v, TurnControl) and v is not engine._turns]


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def _wiring_kwargs(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    async def _resync(_: set[str]) -> None:
        return None

    kwargs: dict[str, Any] = {
        "db_path": tmp_path / "c6_wiring.db",
        "config": load_config("config"),
        "config_dir": "config",
        "llama_client": _mock_client(),
        "output_sinks": (),
        "stream_sinks": (),
        "slot_release_checker": None,
        "embedder": None,
        "memory_merger": None,
        "research_toolset": None,
        "coding_toolset": None,
        "web_research_toolset": None,
        "dev_tools_toolset": None,
        "workers": None,
        "consolidator": None,
        "enable_background_consolidation": True,
        "on_ram_evict": lambda _ids: None,
        "on_retention_ram_evict": lambda _ids: None,
        "on_retention_goals_changed": _resync,
        "current_client": lambda: kwargs["llama_client"],
        "current_queue": lambda: None,
    }
    kwargs.update(overrides)
    return kwargs


async def test_wiring_starts_nothing_and_reuses_injected_dependencies(tmp_path: Path) -> None:
    c = build_engine_components(**_wiring_kwargs(tmp_path))
    # Background consolidation is enabled, but composition never starts it (start() does).
    assert c.enable_background_consolidation and not c.consolidator.is_running
    assert c.store._conn is None  # not opened
    assert not c.owns_client and not c.bus._percept_handlers

    research = c.research_toolset
    c2 = build_engine_components(
        **_wiring_kwargs(
            tmp_path,
            web_research_toolset=research,
            workers=c.workers,
            consolidator=c.consolidator,
            embedder=c.embedder,
            memory_merger=c.memory_merger,
        )
    )
    assert c2.research_toolset is research
    assert c2.workers is c.workers and c2.research_worker is None and c2.coding_worker is None
    assert c2.consolidator is c.consolidator and not c2.owns_embedder
    assert c2.memory_merger is c.memory_merger

    with pytest.raises(ValueError, match="research_toolset or web_research_toolset"):
        build_engine_components(
            **_wiring_kwargs(
                tmp_path, research_toolset=research, web_research_toolset=c2.coding_toolset
            )
        )


async def test_engine_start_starts_background_consolidation_once(tmp_path: Path) -> None:
    async with CognitiveEngine(
        db_path=tmp_path / "c6_start.db",
        config_dir="config",
        llama_client=_mock_client(),
        enable_background_consolidation=True,
    ) as engine:
        task = engine.consolidator._task
        assert engine.consolidator.is_running and task is not None
        engine.consolidator.start()  # idempotent: no second loop
        assert engine.consolidator._task is task
    assert not engine.consolidator.is_running


@pytest.mark.parametrize("module", ["wiring.py", "turn_control.py"])
async def test_extracted_runtime_modules_do_not_import_the_engine(module: str) -> None:
    source = (RUNTIME / module).read_text()
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert "cat_ai.runtime.engine" not in imported
