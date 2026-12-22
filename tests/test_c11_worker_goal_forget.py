"""
Refactor C11: worker re-entry, the goal-operation bridge and the forget flow
(docs/phase2_runtime_refactor_plan.md).

The moved bodies are unchanged (checked by AST comparison when the change was made). These
tests pin what the new structure must keep:

- the goal bridge prunes the hand-off confidence the worker re-entry reads, and a cancelled
  goal's turns are aborted through the engine's one turn-control registry;
- every holder of the hand-off map, the turn registry and the stream event index shares the
  engine's single instance, and worker re-entry floors untrusted output with the engine's
  configured retention;
- goal transitions and the forget command reach their owners as bound methods;
- `SqliteCognitiveStore.is_open` reports exactly whether the write connection is open;
- no new module imports the engine or reaches into another module's private members, and the
  engine no longer reads the store's private connection.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.forget_flow import ForgetFlow
from cat_ai.runtime.goal_ops import GoalOps
from cat_ai.schemas.common import PermissionTier, utc_now
from cat_ai.security.context_assembler import untrusted_worker_floor
from test_phase1_v23_pass5_fixes import _mock_client

pytestmark = pytest.mark.asyncio

ROOM = "room:c11"
MODULES = ("goal_ops", "worker_reentry", "forget_flow")
RUNTIME = Path(__file__).resolve().parents[1] / "src" / "cat_ai" / "runtime"


def _engine(tmp_path: Path) -> CognitiveEngine:
    return CognitiveEngine(
        db_path=tmp_path / "c11.db", config_dir="config", llama_client=_mock_client([])
    )


async def _goal(engine: CognitiveEngine, owner: str = "alice") -> Any:
    engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=(owner,))
    sit = engine.world_state.get_situation(ROOM)
    return await engine.goals.create_goal(
        stream_id=ROOM,
        owner_person_id=owner,
        visibility_scope="household",
        audience_revision=sit.audience_revision,
        summary="C11 goal",
    )


# ---------------------------------------------------------------------------
# Goal bridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["completed", "cancelled", "superseded", "awaiting_worker"])
async def test_terminal_transition_prunes_the_shared_handoff_confidence(
    tmp_path: Path, status: str
) -> None:
    async with _engine(tmp_path) as engine:
        goal = await _goal(engine)
        engine._goal_handoff_confidence[goal.goal_id] = 0.95
        await engine._goal_ops.update_goal_status(goal.goal_id, status)  # type: ignore[arg-type]
        pruned = goal.goal_id not in engine._goal_handoff_confidence
    assert pruned is (status != "awaiting_worker")


async def test_cancel_handle_aborts_the_goals_turns_and_prunes_its_confidence(
    tmp_path: Path,
) -> None:
    async with _engine(tmp_path) as engine:
        goal = await _goal(engine)
        turn_abort = asyncio.Event()
        engine._turns.register_goal_abort(goal.goal_id, turn_abort)
        engine._goal_handoff_confidence[goal.goal_id] = 0.95
        ident = SimpleNamespace(
            person_id="alice",
            permission_tier=PermissionTier.HOUSEHOLD,
            identity_confidence=1.0,
            identity_basis="authenticated",
        )
        await engine._goal_ops.apply_cancel_handles(
            out=SimpleNamespace(cancel_goal_handles=("g1",)),
            handle_map={"g1": goal.goal_id},
            ident=ident,  # type: ignore[arg-type]
        )
        assert turn_abort.is_set()
        assert goal.goal_id not in engine._goal_handoff_confidence
        assert engine.goals.get_goal(goal.goal_id) is None  # cancelled and dropped from RAM
        engine._turns.unregister_goal_abort(goal.goal_id, turn_abort)


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


async def test_c11_holders_share_the_engines_state(tmp_path: Path) -> None:
    async with _engine(tmp_path) as engine:
        holders = (engine._goal_ops, engine._worker_reentry, engine._forget)
        shared = 0
        for holder in holders:
            for name, value in vars(holder).items():
                if not name.startswith("_") and hasattr(engine, name):
                    assert value is getattr(engine, name), (type(holder).__name__, name)
                    shared += 1
        assert shared == 20
        for holder in (engine._goal_ops, engine._worker_reentry):
            assert holder._turns is engine._turns, type(holder).__name__
            assert holder._goal_handoff_confidence is engine._goal_handoff_confidence
        assert engine._worker_reentry._deliberation is engine._deliberation
        assert engine._worker_reentry._goal_context is engine._goal_context
        # The perception lane records each stream's events; the forget flow reads them.
        assert engine._forget._last_event_by_stream is engine._last_event_by_stream
        assert engine._perception._last_event_by_stream is engine._last_event_by_stream
        # Untrusted worker output is floored with the configured retention.
        days = engine._untrusted_retention_days
        assert engine._worker_reentry._untrusted_retention_days == days
        now = utc_now()
        assert engine._worker_reentry._untrusted_worker_floor(now) == untrusted_worker_floor(now, days)


# holder -> {callback attribute: (owner of the bound method, class, method)}
CALLBACKS: dict[str, dict[str, tuple[str | None, type[Any], str]]] = {
    "_control": {"_update_goal_status": ("_goal_ops", GoalOps, "update_goal_status")},
    "_watch_lane": {"_update_goal_status": ("_goal_ops", GoalOps, "update_goal_status")},
    "_perception": {
        "_handle_forget_request": ("_forget", ForgetFlow, "handle_forget_request"),
        "_allowed_scopes_for_stream": (None, CognitiveEngine, "_allowed_scopes_for_stream"),
    },
    "_worker_reentry": {
        "_allowed_scopes_for_stream": (None, CognitiveEngine, "_allowed_scopes_for_stream"),
        "_update_goal_status": ("_goal_ops", GoalOps, "update_goal_status"),
        "_release_stranded_worker_goal": ("_goal_ops", GoalOps, "release_stranded_worker_goal"),
    },
    "_forget": {"_evict_ram_ids": (None, CognitiveEngine, "_evict_ram_ids")},
}


async def test_operations_are_passed_as_bound_methods_of_their_owners(tmp_path: Path) -> None:
    async with _engine(tmp_path) as engine:
        for holder_name, callbacks in CALLBACKS.items():
            holder = getattr(engine, holder_name)
            for name, (owner, cls, method) in callbacks.items():
                bound = getattr(holder, name)
                assert bound.__self__ is (engine if owner is None else getattr(engine, owner))
                assert bound.__func__ is getattr(cls, method), (holder_name, name)


# ---------------------------------------------------------------------------
# Store open state
# ---------------------------------------------------------------------------


async def test_store_is_open_tracks_the_write_connection(tmp_path: Path) -> None:
    store = SqliteCognitiveStore(tmp_path / "c11_store.db")
    assert store.is_open is False
    await store.open()
    try:
        assert store.is_open is True
    finally:
        await store.close()
    assert store.is_open is False


# ---------------------------------------------------------------------------
# Module boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", MODULES)
async def test_module_does_not_import_the_engine_or_reach_into_private_members(
    module: str,
) -> None:
    tree = ast.parse((RUNTIME / f"{module}.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "cat_ai.runtime.engine"
            assert all(not a.name.startswith("_") for a in node.names), node.module
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            assert isinstance(node.value, ast.Name) and node.value.id == "self", ast.unparse(node)


async def test_engine_does_not_read_the_stores_private_connection() -> None:
    tree = ast.parse((RUNTIME / "engine.py").read_text(encoding="utf-8"))
    reads = [
        ast.unparse(n)
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr == "_conn"
    ]
    assert reads == []
