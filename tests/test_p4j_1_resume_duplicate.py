"""
P4J-1 (Pass 4 re-run 9): a reminder whose delivery is still waiting on a slow sink
must not be delivered again when playback resumes on its stream.

`resume_stream_playback` re-fires every `due` reminder with
``expected_statuses=(DUE,)``, and ``claim_reminder_due`` allows DUE -> DUE. The
first delivery is still inside ``_fire_reminder``'s ``publish_internal`` await
(``_on_internal_event`` -> ``output.emit`` -> sink), so the resume claimed and
published a second ``timer_fired`` for the same reminder (same ``delivery_id``)
and the sink got it twice.

Now a reminder with a delivery attempt in flight is not re-fired; a deferred
reminder whose attempt has finished (e.g. under SpeechStop) still fires on resume.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import ReminderDeliveryState
from cat_ai.schemas.executive import OutgoingAction
from test_phase1_v23_acceptance import _mock_client

pytestmark = pytest.mark.asyncio

ROOM = "room:living_room"


async def test_resume_during_a_slow_delivery_does_not_duplicate(tmp_path: Path) -> None:
    delivered: list[OutgoingAction] = []
    sink_entered = asyncio.Event()
    release_sink = asyncio.Event()
    first_call = True

    async def slow_sink(act: OutgoingAction) -> None:
        nonlocal first_call
        delivered.append(act)
        if "REM_P4J_DUP" not in (act.text or ""):
            return
        if first_call:
            # Only the first delivery blocks; a duplicate (the bug) returns at once,
            # so resume completes either way and the count tells the story.
            first_call = False
            sink_entered.set()
            await release_sink.wait()

    async with CognitiveEngine(
        db_path=tmp_path / "p4j.db",
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(slow_sink,),
    ) as eng:
        eng.configure_stream(ROOM, audience_mode="partial_unknown")
        res = await eng.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_P4J_DUP", "delay_sec": 0.02},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope="household",
        )
        rem_id = res["reminder_id"]
        timer_task = eng.personal_mcp._timer_tasks.get(rem_id)
        assert timer_task is not None

        # First delivery is now blocked inside the sink, still in _fire_reminder.
        await asyncio.wait_for(sink_entered.wait(), timeout=2.0)
        assert len(delivered) == 1

        resumed = await eng.resume_stream_playback(ROOM)

        release_sink.set()
        await asyncio.wait_for(timer_task, timeout=2.0)

        # The in-flight delivery was not re-fired: no second publish, no second sink hit.
        assert resumed == 0
        assert len(delivered) == 1
        assert delivered[0].delivery_id == res["delivery_id"]
        row = await eng.store.get_reminder(rem_id)
        assert row is not None and row.status == ReminderDeliveryState.DELIVERED.value


async def test_resume_still_delivers_a_deferred_reminder_once(tmp_path: Path) -> None:
    """Control: a SpeechStop-deferred reminder (attempt finished) fires once on resume."""
    delivered: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        delivered.append(act)

    async with CognitiveEngine(
        db_path=tmp_path / "p4j-control.db",
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(sink,),
    ) as eng:
        eng.configure_stream(ROOM, audience_mode="partial_unknown")
        eng.output.handle_speech_stop(ROOM)
        res = await eng.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_P4J_DEFERRED", "delay_sec": 0.02},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope="household",
        )
        rem_id = res["reminder_id"]
        timer_task = eng.personal_mcp._timer_tasks.get(rem_id)
        assert timer_task is not None
        await asyncio.wait_for(timer_task, timeout=2.0)

        row = await eng.store.get_reminder(rem_id)
        assert row is not None and row.status == ReminderDeliveryState.DUE.value
        assert delivered == []

        assert await eng.resume_stream_playback(ROOM) == 1
        assert len(delivered) == 1
        assert delivered[0].delivery_id == res["delivery_id"]
        row = await eng.store.get_reminder(rem_id)
        assert row is not None and row.status == ReminderDeliveryState.DELIVERED.value


async def test_concurrent_resumes_do_not_duplicate_ephemeral_reminder(tmp_path: Path) -> None:
    """Overlapping resumes after pre-DB candidate snapshot deliver an ephemeral reminder once."""
    delivered: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        delivered.append(act)

    async with CognitiveEngine(
        db_path=tmp_path / "p4j-ephemeral.db",
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(sink,),
    ) as eng:
        eng.configure_stream(ROOM, audience_mode="partial_unknown")
        eng.output.handle_speech_stop(ROOM)
        res = await eng.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_P4J_EPHEMERAL", "delay_sec": 0.02},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope="household",
            ephemeral=True,
        )
        rem_id = res["reminder_id"]
        timer_task = eng.personal_mcp._timer_tasks.get(rem_id)
        assert timer_task is not None
        await asyncio.wait_for(timer_task, timeout=2.0)
        assert rem_id in eng.personal_mcp._due_reminders
        assert delivered == []

        r1, r2 = await asyncio.gather(
            eng.resume_stream_playback(ROOM),
            eng.resume_stream_playback(ROOM),
        )
        assert sorted((r1, r2)) == [0, 1]
        assert len(delivered) == 1
        assert delivered[0].delivery_id == res["delivery_id"]
        assert rem_id not in eng.personal_mcp._due_reminders
