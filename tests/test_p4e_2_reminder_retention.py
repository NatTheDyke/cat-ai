"""
P4E-2 (Pass 4 re-run 4): a reminder from trusted content is not bound by the raw-retention
window of the request it came from.

Since P4-1 a reminder stores the label it was created under. A request's label expires with its
raw text (90 days for a household member), so a household reminder due after day 90 was refused
at delivery, dropped from listings, and the refusal was recorded as `outcome_unknown` although
no sink was tried (I-10).

- A clean (untainted, trusted) label drops that expiry when the reminder is stored, and when an
  already-stored reminder is loaded back. Tainted or untrusted content keeps its binding expiry
  (Decision 1).
- At delivery, a source the retention sweep has already tombstoned no longer binds a reminder
  with a recorded label (its stale retention deadline made the delivered copy expire at birth).
- A reminder whose label has expired is recorded as `failed`, not `outcome_unknown`.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    CapturePolicy,
    InformationLabel,
    ReminderDeliveryState,
    utc_now,
)
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.security.commitment_labels import commitment_storage_label
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4e2"
SCOPES = (f"stream:{ROOM}", "household", "private:bob", "public")


def _harness(text: str, delay_sec: float) -> _SlotRoutedMockHarness:
    return _SlotRoutedMockHarness(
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
                            "arguments": {"text": text, "delay_sec": delay_sec},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "Saved."}},
        ],
    )


async def _rows(engine: CognitiveEngine, sql: str, args: tuple[Any, ...] = ()) -> list[Any]:
    async with engine.store.read_conn.execute(sql, args) as cur:
        return list(await cur.fetchall())


async def _request_100_days_ago(db: Path, text: str, delay_sec: float) -> None:
    """Bob (household) asked for the reminder 100 days ago."""
    t0 = utc_now() - timedelta(days=100)
    h = _harness(text, delay_sec)
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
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
        ((label_json,),) = await _rows(engine, "SELECT label_json FROM reminders")
        stored = InformationLabel.model_validate_json(label_json)
        assert stored.context_tainted is False
        assert stored.content_expires_at is None


async def test_household_reminder_due_after_retention_is_delivered(tmp_path: Path) -> None:
    db = tmp_path / "d.db"
    text = "renew passport for bob"
    await _request_100_days_ago(db, text, 100 * 86400 + 2.0)
    delivered = asyncio.Event()
    seen: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        if text in (action.text or ""):
            seen.append(action)
            delivered.set()

    h2 = _SlotRoutedMockHarness(slot0=[], slot1=[])
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("bob",)
        )
        engine.register_text_sink(_sink)
        # The request's raw STM is past its 90-day retention: the sweep tombstones it and keeps
        # the protected reminder.
        await engine.privacy.sweep_expired_retention(now=utc_now())
        ((tomb,),) = await _rows(
            engine,
            "SELECT tombstoned_at FROM short_term_events WHERE retention_class = 'raw'",
        )
        assert tomb is not None
        await asyncio.wait_for(delivered.wait(), timeout=8.0)
        await asyncio.sleep(0.2)
        assert await _rows(engine, "SELECT status FROM reminders") == [
            (ReminderDeliveryState.DELIVERED.value,)
        ]
    (action,) = seen
    assert action.target_stream_id == ROOM


async def test_household_reminder_listed_after_retention(tmp_path: Path) -> None:
    db = tmp_path / "l.db"
    await _request_100_days_ago(db, "renew passport for bob", 200 * 86400)
    h2 = _SlotRoutedMockHarness(slot0=[], slot1=[])
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("bob",)
        )
        out = await engine.personal_mcp.invoke(
            "personal.list_reminders",
            {},
            caller_person_id="bob",
            stream_id=ROOM,
            allowed_scopes=SCOPES,
        )
        admitted, _label = engine.mcp._admit_reminder_listing(
            out, allowed_scopes=SCOPES, now=utc_now()
        )
    assert [r["text"] for r in admitted["reminders"]] == ["renew passport for bob"]


def _label(**update: Any) -> InformationLabel:
    base = InformationLabel(
        visibility_constraints=("household",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=False,
        retention_class="raw",
        content_expires_at=utc_now() + timedelta(days=90),
        source_ids=("e1",),
    )
    return base.model_copy(update=update)


async def test_commitment_storage_label_drops_only_a_clean_expiry() -> None:
    clean = _label()
    stored = commitment_storage_label(clean)
    assert stored is not None
    assert stored.content_expires_at is None
    assert stored.model_copy(update={"content_expires_at": clean.content_expires_at}) == clean
    assert commitment_storage_label(_label(provenance="system_internal")).content_expires_at is None
    for binding in (
        _label(context_tainted=True),
        _label(provenance="external_untrusted"),
        _label(provenance="inferred"),
    ):
        assert commitment_storage_label(binding) == binding
    assert commitment_storage_label(None) is None


async def _create(engine: CognitiveEngine, label: InformationLabel, **kw: Any) -> str:
    out = await engine.personal_mcp.invoke(
        "personal.create_reminder",
        {"text": kw.pop("text", "water the ferns"), "delay_sec": kw.pop("delay_sec", 3600)},
        caller_person_id="bob",
        stream_id=ROOM,
        visibility_scope="household",
        label=label,
        **kw,
    )
    assert out["ok"], out
    return str(out["reminder_id"])


async def _store_label(engine: CognitiveEngine, rid: str, label: InformationLabel) -> None:
    """Write `label` as a pre-fix (v6/v7) row would have recorded it."""
    async with engine.store.transaction() as conn:
        await conn.execute(
            "UPDATE reminders SET label_json = ? WHERE reminder_id = ?",
            (label.model_dump_json(), rid),
        )


async def test_already_stored_clean_expiry_is_dropped_on_load(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    past = _label(content_expires_at=utc_now() - timedelta(days=3), source_ids=())
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine:
        rid = await _create(engine, past)
        await _store_label(engine, rid, past)
        # A second one was already claimed due when the engine stopped.
        due_rid = await _create(engine, past, text="call the vet")
        await _store_label(engine, due_rid, past)
        assert await engine.store.claim_reminder_due(
            due_rid, expected_statuses=(ReminderDeliveryState.PENDING.value,)
        )
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine:
        loaded = [engine.personal_mcp.get_reminder_label(r) for r in (rid, due_rid)]
    for lbl in loaded:
        assert lbl is not None
        assert lbl.content_expires_at is None
        assert lbl.context_tainted is False


async def test_playback_resume_drops_an_already_stored_clean_expiry(tmp_path: Path) -> None:
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    past = _label(content_expires_at=utc_now() - timedelta(days=3), source_ids=())
    async with CognitiveEngine(
        db_path=tmp_path / "r.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("bob",)
        )
        rid = await _create(engine, past, text="feed the fish")
        await _store_label(engine, rid, past)
        # Due while playback was stopped, and recovered from SQLite (not held in RAM).
        assert await engine.store.claim_reminder_due(
            rid, expected_statuses=(ReminderDeliveryState.PENDING.value,)
        )
        engine.personal_mcp._reminders.pop(rid, None)
        engine.personal_mcp._due_reminders.pop(rid, None)
        assert await engine.resume_stream_playback(ROOM) == 1
        await engine.wait_idle()
        await asyncio.sleep(0.2)
        status = await _rows(engine, "SELECT status FROM reminders WHERE reminder_id = ?", (rid,))
    assert [a for a in emitted if "feed the fish" in (a.text or "")]
    assert status == [(ReminderDeliveryState.DELIVERED.value,)]


async def test_expired_label_is_recorded_failed_not_outcome_unknown(tmp_path: Path) -> None:
    """I-10: no sink is tried for a reminder whose (tainted) label has expired."""
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    tainted = _label(
        provenance="external_untrusted",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=utc_now() - timedelta(hours=1),
        source_ids=(),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "f.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("bob",)
        )
        rid = await _create(
            engine,
            tainted,
            text="read the pasted article",
            delay_sec=0,
            now=utc_now() - timedelta(hours=2),
        )
        status: list[Any] = []
        for _ in range(50):
            await asyncio.sleep(0.1)
            status = await _rows(
                engine, "SELECT status FROM reminders WHERE reminder_id = ?", (rid,)
            )
            if status != [(ReminderDeliveryState.PENDING.value,)] and status != [
                (ReminderDeliveryState.DUE.value,)
            ]:
                break
    assert status == [(ReminderDeliveryState.FAILED.value,)]
    assert not [a for a in emitted if "read the pasted article" in (a.text or "")]
