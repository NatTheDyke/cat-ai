"""
P4F-3 (Pass 4 re-run 5): P4E-2 holds when the engine has not restarted.

The P4E-2 fix ignored a reminder's tombstoned sources at delivery, but the retention sweep runs
only at engine start. In a process that stayed up past the request's 90-day raw retention, the
request's STM row was still live with a past `retention_expires_at`, so the delivered copy
expired at birth and a trusted household reminder was recorded `failed`. A source already past
its retention no longer binds a reminder with a recorded label, swept or not.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import InformationLabel, ReminderDeliveryState, utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4f3"
TEXT = "renew passport for bob"


async def _run(tmp_path: Path, *, legacy: bool) -> tuple[str, list[OutgoingAction]]:
    t0 = utc_now() - timedelta(days=100)
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Remind")}],
        slot1=[
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Reminder",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": TEXT, "delay_sec": 100 * 86400 + 2.0},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "Saved."}},
        ],
    )
    seen: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        if TEXT in (action.text or ""):
            seen.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "nr.db",
        config_dir="config",
        llama_client=h.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("bob",)
        )
        await engine.handle_percept(
            _percept(
                "bob",
                "@cat remind me to renew my passport",
                stream_id=ROOM,
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute("SELECT label_json FROM reminders") as cur:
            ((label_json,),) = list(await cur.fetchall())
        assert InformationLabel.model_validate_json(label_json).content_expires_at is None
        if legacy:
            # A reminder stored before v6 has no recorded label.
            async with engine.store.transaction() as conn:
                await conn.execute("UPDATE reminders SET label_json = NULL")
            for rem in engine.personal_mcp._reminders.values():
                rem.label = None
        # The process stays up: the 100-day timer fires now (simulated by re-arming it at 0 s).
        # No restart happened, so the start-up retention sweep never saw the 90-day-old request.
        (entry,) = list(engine.personal_mcp._reminders.values())
        engine.personal_mcp._schedule_timer(entry, 0.0)
        await asyncio.sleep(1.0)
        await engine.wait_idle()
        async with engine.store.read_conn.execute("SELECT status FROM reminders") as cur:
            ((status,),) = list(await cur.fetchall())
        async with engine.store.read_conn.execute(
            "SELECT retention_expires_at, tombstoned_at FROM short_term_events "
            "WHERE retention_class = 'raw'"
        ) as cur:
            ((_exp, tomb),) = list(await cur.fetchall())
        assert tomb is None  # not swept: the engine never restarted
    return status, seen


async def test_household_reminder_due_after_retention_without_restart(tmp_path: Path) -> None:
    status, seen = await _run(tmp_path, legacy=False)
    # Architect decision (P4E-2): a trusted reminder is delivered after its request's retention.
    assert status == ReminderDeliveryState.DELIVERED.value
    assert seen


async def test_legacy_reminder_still_expires_with_its_live_source(tmp_path: Path) -> None:
    """A reminder with no recorded label is unclassified: it still expires with its sources,
    so nothing is sent and it is recorded failed (I-10)."""
    status, seen = await _run(tmp_path, legacy=True)
    assert status == ReminderDeliveryState.FAILED.value
    assert not seen
