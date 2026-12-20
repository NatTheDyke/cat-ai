"""
C8 semantic decisions (docs/phase2_refactor_c0_branch_inventory.md §8.5; plan C8).

- Decision 1: the thinking escalation checks the audience revision explicitly before its
  deeper pass, as the recall escalation does; a revision change that did not abort the turn
  still ends it before the deeper call.
- Decision 2: the `executive_escalated_think` trace records `context_tainted` and
  `taint_sources`, like `executive_reentry_memory`.
- Decision 5a: once a foreground tool batch has run, a stop that ends the turn before the
  receipt reply still settles the goal from the outcomes. An explicit cancel is kept, and a
  purge fence ends the turn without touching the goal.

Decision 3 (worker observe_only delivers a coding worker's verbatim_block) is pinned in
tests/test_c0_worker_reentry_characterization.py; decision 6 removed unreachable code only.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from cat_ai.bus.event_bus import CancelGoalSignal, SpeechStopSignal
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.stance_handlers import StanceHandlers
from test_c0_foreground_guard_characterization import ROOM as GROOM
from test_c0_foreground_guard_characterization import _GuardRig
from test_c0_turn_characterization import _ESC, _RESPOND, _TOGGLE, ROOM, _TurnRig

pytestmark = pytest.mark.asyncio

_CREATE = dict(_RESPOND, goal_op="create")


# ---------------------------------------------------------------------------
# Decisions 1 and 2: the thinking escalation
# ---------------------------------------------------------------------------


async def test_thinking_escalation_checks_audience_revision_before_deeper_pass(
    tmp_path: Path,
) -> None:
    rig = _TurnRig(tmp_path, [])

    async def _bump_revision_without_abort() -> None:
        # Changes the audience as `configure_stream` would, but bypasses the engine's turn
        # abort, so only the explicit check can end the turn.
        assert rig.engine is not None
        rig.engine.world_state.configure_stream(ROOM, known_audience_ids=("alice", "bob"))

    rig.script.extend(
        [{"before_return": _bump_revision_without_abort, "json": _ESC}, {"json": _CREATE}]
    )
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    assert len(rig.harness.queues[1]) == 1, "the deeper pass must not be called"
    assert effects["traces"][-1] == "executive_plan:escalate_think"
    assert (effects["goals"], effects["emitted"]) == ([], [])


async def _trace_payloads(engine: CognitiveEngine, stage: str) -> list[dict[str, Any]]:
    async with engine.store.read_conn.execute(
        "SELECT payload_json FROM cognitive_traces WHERE stage = ? ORDER BY rowid", (stage,)
    ) as cur:
        return [json.loads(r[0]) for r in await cur.fetchall()]


async def test_thinking_escalation_trace_records_taint(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [{"json": _ESC}, {"json": _CREATE}])
    captured: dict[str, list[dict[str, Any]]] = {}
    async with CognitiveEngine(
        db_path=tmp_path / "c8_trace.db",
        config_dir="config",
        llama_client=rig.harness.client,
        output_sinks=(rig._sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(rig.percept)
        await engine.wait_idle()
        for stage in ("executive_plan", "executive_escalated_think"):
            captured[stage] = await _trace_payloads(engine, stage)
    (plan,) = captured["executive_plan"]
    (deep,) = captured["executive_escalated_think"]
    assert deep["output"]["stance"] == "respond"
    # The thinking pass adds no inputs, so its taint is the first pass's.
    assert (deep["context_tainted"], deep["taint_sources"]) == (
        plan["context_tainted"],
        plan["taint_sources"],
    )
    assert list(deep) == [
        "output",
        "context_tainted",
        "taint_sources",
        "ungrounded_claim",
        "streamed_chars",
        "wall_ms",
    ]


# ---------------------------------------------------------------------------
# Decision 5a: settling the goal when the receipt reply is stopped
# ---------------------------------------------------------------------------

# The registry rejects a room outside the tool's schema, so the only outcome is a failure.
_BAD_TOGGLE = {
    "toolset": "home",
    "tool_name": "home.toggle_light",
    "arguments": {"room": "garage", "on": True},
}


def _exec(*calls: dict[str, Any]) -> dict[str, Any]:
    return {
        "stance": "execute_tools",
        "goal_op": "create",
        "goal_summary": "Light",
        "direct_tool_calls": list(calls),
    }


def _signal(rig: _TurnRig, kind: str) -> Callable[[], Awaitable[None]]:
    async def _send() -> None:
        engine = rig.engine
        assert engine is not None
        if kind == "stop":
            await engine.bus.publish_control(
                SpeechStopSignal(stream_id=ROOM, speaker_person_id="alice")
            )
        else:
            await rig.purge_turn_event()

    return _send


# scenario -> (tool calls, signal during the receipt call, expected goal row status)
RECEIPT_SCENARIOS: dict[str, tuple[tuple[dict[str, Any], ...], str, str | None]] = {
    "stop_after_success_completes": ((_TOGGLE,), "stop", "completed"),
    "stop_after_all_failed_cancels": ((_BAD_TOGGLE,), "stop", "cancelled"),
}


@pytest.mark.parametrize("scenario", sorted(RECEIPT_SCENARIOS))
async def test_goal_settles_when_receipt_reply_is_stopped(tmp_path: Path, scenario: str) -> None:
    calls, kind, status = RECEIPT_SCENARIOS[scenario]
    rig = _TurnRig(tmp_path, [])
    rig.script.extend(
        [
            {"json": _exec(*calls)},
            {
                "before_return": _signal(rig, kind),
                "json": {"stance": "respond", "streamable_reply": "LATE"},
            },
        ]
    )
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    assert effects["emitted"] == []
    assert [(s, st) for s, st, _, _ in effects["goals"]] == [(ROOM, status)]
    assert effects["ram_goals"] == []


async def test_purge_during_receipt_ends_turn_without_settling(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.extend(
        [
            {"json": _exec(_TOGGLE)},
            {
                "before_return": _signal(rig, "purge"),
                "json": {"stance": "respond", "streamable_reply": "LATE"},
            },
        ]
    )
    rig.harness.queues[1] = list(rig.script)
    settled: list[object] = []
    result, effects = await _run_with_settle_spy(rig, settled)
    assert result is None
    assert settled == []  # the purge path never settles the goal from outcomes
    assert effects["emitted"] == []
    assert [st for _, st, _, _ in effects["goals"]] == ["cancelled"]  # set by the purge


async def _run_with_settle_spy(rig: _TurnRig, settled: list[object]) -> tuple[Any, dict[str, Any]]:
    original = StanceHandlers.settle_goal_after_tools

    async def _spy(self: StanceHandlers, *args: Any) -> None:
        settled.append(args)
        await original(self, *args)

    StanceHandlers.settle_goal_after_tools = _spy  # type: ignore[method-assign]
    try:
        return await rig.run()
    finally:
        StanceHandlers.settle_goal_after_tools = original  # type: ignore[method-assign]


async def test_stop_after_batch_before_receipt_settles_goal(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat turn on the kitchen light")],
        slot1=[_exec(_TOGGLE), {"stance": "respond", "streamable_reply": "LATE"}],
    )
    rig.pause_after_first_tool = True

    async def _stop(engine: CognitiveEngine) -> None:
        await engine.bus.publish_control(
            SpeechStopSignal(stream_id=GROOM, speaker_person_id="alice")
        )

    effects = await rig.run(while_paused=_stop)
    assert effects["executive_calls"] == 1, "no receipt call after the stop"
    assert effects["actions"] == [("home.toggle_light", "succeeded")]
    assert effects["goals"] == [(GROOM, "completed", "Light", "alice")]
    assert effects["emitted"] == []


async def test_cancel_during_receipt_keeps_goal_cancelled(tmp_path: Path) -> None:
    """The settle step is a CAS from an active status, so an explicit cancel is kept. The
    cancel is issued from the test task while the receipt call is paused (as in C0)."""
    rig = _TurnRig(tmp_path, [])
    paused, release = asyncio.Event(), asyncio.Event()

    async def _pause() -> None:
        paused.set()
        await release.wait()

    rig.script.extend(
        [
            {"json": _exec(_TOGGLE)},
            {"before_return": _pause, "json": {"stance": "respond", "streamable_reply": "LATE"}},
        ]
    )
    rig.harness.queues[1] = list(rig.script)
    settled: list[object] = []

    async def _cancel_while_paused() -> None:
        await asyncio.wait_for(paused.wait(), timeout=5)
        engine = rig.engine
        assert engine is not None
        (goal,) = engine.goals.active_goals_for_stream(ROOM)
        await engine.bus.publish_control(
            CancelGoalSignal(
                stream_id=ROOM,
                speaker_person_id="alice",
                cancel_scope="most_recent_owned",
                target_goal_ids=(goal.goal_id,),
            )
        )
        release.set()

    canceller = asyncio.ensure_future(_cancel_while_paused())
    result, effects = await _run_with_settle_spy(rig, settled)
    await canceller
    assert result is None
    assert len(settled) == 1  # the settle step ran ...
    assert effects["goals"] == [(ROOM, "cancelled", "Light", "alice")]  # ... and kept the cancel
    assert effects["emitted"] == []
