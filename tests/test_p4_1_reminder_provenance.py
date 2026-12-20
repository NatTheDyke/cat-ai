"""
P4-1 (Pass 4; R-TOP1 reclassified High): stored reminder text keeps the label it was created
under when a read tool returns it into a receipt prompt and when it comes due.

Before the fix, receipt prompts labelled tool results by the call, and reminder delivery built
an untainted label by hand. A guest's text that became an owner's reminder therefore reached an
UNTAINTED prompt after a restart, its reply copies outlived the guest's retention, and the next
owner write ran without confirmation (Pass 4 reproduction).
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.mcp.registry import WITHHELD_REMINDER_TEXT
from cat_ai.memory.sqlite_store import SCHEMA_VERSION, SqliteCognitiveStore, StoredReminder
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_c0_worker_reentry_characterization import ROOM as WROOM
from test_c0_worker_reentry_characterization import _WorkerRig
from test_phase2_acceptance import (
    _gate,
    _live_db_wal_shm_bytes,
    _percept,
    _SlotRoutedMockHarness,
    _stage2,
)

pytestmark = pytest.mark.asyncio

ROOM = "room:k"
# The trust header as it appears in the JSON-encoded prompt the mock harness checks. Matching
# the whole line matters: "UNTAINTED" contains "TAINTED".
TRUST_TAINTED = "=== TRUST STATUS ===\\nTAINTED"
TRUST_UNTAINTED = "=== TRUST STATUS ===\\nUNTAINTED"


async def _rows(engine: CognitiveEngine, sql: str, args: tuple[Any, ...] = ()) -> list[Any]:
    async with engine.store.read_conn.execute(sql, args) as cur:
        return list(await cur.fetchall())


def _label(
    *,
    vis: tuple[str, ...] = ("household",),
    tainted: bool = False,
    expires_at: Any = None,
    sources: tuple[str, ...] = (),
) -> InformationLabel:
    return InformationLabel(
        visibility_constraints=vis,
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted" if tainted else "user_verified",
        context_tainted=tainted,
        retention_class="derived",
        content_expires_at=expires_at,
        source_ids=sources,
    )


def _guest_reminder_harness(canary: str, *, delay_sec: float) -> _SlotRoutedMockHarness:
    """Charlie (guest) says the canary; Alice has it saved as a reminder and confirms."""
    return _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Remind")}],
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
                            "arguments": {"text": f"pick up {canary}", "delay_sec": delay_sec},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "Saved."}},
        ],
    )


async def _create_guest_reminder(engine: CognitiveEngine, canary: str, t0: Any) -> None:
    engine.configure_stream(
        ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "charlie")
    )
    await engine.handle_percept(
        _percept("charlie", f"my locker combo is {canary}", stream_id=ROOM, timestamp=t0)
    )
    await engine.wait_idle()
    await engine.handle_percept(
        _percept(
            "alice",
            "@cat remind me about that next month",
            stream_id=ROOM,
            mention=True,
            timestamp=t0 + timedelta(seconds=5),
        )
    )
    await engine.wait_idle()
    await engine.handle_percept(
        _percept("alice", "yes", stream_id=ROOM, timestamp=t0 + timedelta(seconds=7))
    )
    await engine.wait_idle()


def _list_reminders_slot1(
    reply: str = "Here they are.", **receipt_asserts: Any
) -> list[dict[str, Any]]:
    return [
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "List reminders",
                "direct_tool_calls": [
                    {"toolset": "personal", "tool_name": "personal.list_reminders", "arguments": {}}
                ],
            }
        },
        {**receipt_asserts, "json": {"stance": "respond", "streamable_reply": reply}},
    ]


async def test_guest_reminder_text_keeps_the_guest_label_through_receipts(tmp_path: Path) -> None:
    """
    The Pass 4 scenario: after a restart, Alice lists her reminders. The receipt prompt is
    tainted, the reply copy carries the guest's expiry, the next owner write needs
    confirmation, and the day-8 sweep leaves no copy of the guest's text anywhere.
    """
    canary = "CANARY_P41_GUEST_SECRET"
    t0 = utc_now() - timedelta(days=1)
    db = tmp_path / "p41_guest.db"
    h1 = _guest_reminder_harness(canary, delay_sec=30 * 86400)
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h1.client) as engine:
        await _create_guest_reminder(engine, canary, t0)
        (guest_exp,) = (
            r[0]
            for r in await _rows(
                engine,
                "SELECT retention_expires_at FROM short_term_events WHERE speaker_person_id = ?",
                ("charlie",),
            )
        )
        assert guest_exp is not None
        (rem_label_json,) = (r[0] for r in await _rows(engine, "SELECT label_json FROM reminders"))
        rem_label = InformationLabel.model_validate_json(rem_label_json)
        assert rem_label.context_tainted
        assert rem_label.content_expires_at is not None

    h2 = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="List")}, {"json": _stage2(topic_summary="Heat")}],
        slot1=[
            *_list_reminders_slot1(
                reply=f"You have: pick up {canary}.",
                assert_prompt_contains=[canary, TRUST_TAINTED],
            ),
            {
                "assert_prompt_contains": TRUST_TAINTED,
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Heat",
                    "direct_tool_calls": [
                        {
                            "toolset": "home",
                            "tool_name": "home.set_thermostat",
                            "arguments": {"room": "living_room", "target_f": 90},
                        }
                    ],
                },
            },
            {"json": {"stance": "respond", "streamable_reply": "Done."}},
        ],
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",))
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat what reminders do I have?",
                stream_id=ROOM,
                mention=True,
                timestamp=t0 + timedelta(minutes=10),
            )
        )
        await engine.wait_idle()
        # Every stored reply copy of the guest's text is tainted and expires with the guest.
        copies = await _rows(
            engine,
            "SELECT context_tainted, retention_expires_at FROM short_term_events "
            "WHERE is_efference_copy = 1 AND raw_content LIKE ?",
            (f"%{canary}%",),
        )
        assert copies
        assert all(tainted == 1 and exp is not None and exp <= guest_exp for tainted, exp in copies)

        await engine.handle_percept(
            _percept(
                "alice",
                "@cat ok go ahead",
                stream_id=ROOM,
                mention=True,
                timestamp=t0 + timedelta(minutes=11),
            )
        )
        await engine.wait_idle()
        # The laundered prompt let this write run unconfirmed; now it waits for confirmation.
        assert engine.home_mcp.thermostats["living_room"]["target_f"] != 90
        assert await _rows(
            engine,
            "SELECT state FROM action_records WHERE tool_name = 'home.set_thermostat'",
        ) == [("proposed",)]

        await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=8))
        await engine.store.checkpoint_wal_truncate()
        tables = [
            r[0] for r in await _rows(engine, "SELECT name FROM sqlite_master WHERE type='table'")
        ]
        leaked = []
        for table in tables:
            try:
                rows = await _rows(engine, f'SELECT * FROM "{table}"')
            except sqlite3.Error:
                continue
            if any(canary in repr(r) for r in rows):
                leaked.append(table)
        assert leaked == []
    assert all(canary.encode() not in part for part in _live_db_wal_shm_bytes(db))


async def test_due_guest_reminder_is_delivered_under_the_guest_label(tmp_path: Path) -> None:
    """
    Delivery keeps the creation label. After a restart the room's window no longer shows the
    guest, so the overdue reminder is delivered into the room and its copy stored: before the
    fix that copy was untainted and did not expire with the guest's turn.
    """
    canary = "CANARY_P41_DUE_SECRET"
    t0 = utc_now() - timedelta(minutes=1)
    db = tmp_path / "p41_due.db"
    got_reminder = asyncio.Event()

    async def _sink(action: OutgoingAction) -> None:
        if canary in (action.text or "") and "reminder" in (action.text or ""):
            got_reminder.set()

    # Due 10 s after the (backdated) confirmation, so already overdue by the restart, but the
    # first engine closes long before its 10 s timer could fire.
    h1 = _guest_reminder_harness(canary, delay_sec=10)
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h1.client) as engine:
        await _create_guest_reminder(engine, canary, t0)
        (guest_exp,) = (
            r[0]
            for r in await _rows(
                engine,
                "SELECT retention_expires_at FROM short_term_events WHERE speaker_person_id = ?",
                ("charlie",),
            )
        )
        assert guest_exp is not None

    h2 = _SlotRoutedMockHarness(slot0=[], slot1=[])
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",))
        engine.register_text_sink(_sink)
        await asyncio.wait_for(got_reminder.wait(), timeout=5.0)
        # The copy is stored after the sink returns, on the delivery task, which `wait_idle`
        # does not track for a reminder recovered at startup: poll for it.
        copies = await _poll_delivery_copies(engine, f"reminder: pick up {canary}")
        assert [c[0] for c in copies] == [ROOM], "expected one stored in-room delivery copy"
        # The guest's own label, not the legacy fallback (which would record `inferred`).
        assert all(
            tainted == 1 and prov == "external_untrusted" and exp is not None and exp <= guest_exp
            for _s, tainted, exp, prov in copies
        )


async def _poll_delivery_copies(engine: CognitiveEngine, needle: str) -> list[Any]:
    """
    A delivered reminder's copy is stored after the sink returns, on the delivery task, which
    `wait_idle` does not track for a reminder recovered at startup: poll for it.
    """
    copies: list[Any] = []
    for _ in range(100):
        copies = await _rows(
            engine,
            "SELECT stream_id, context_tainted, retention_expires_at, provenance "
            "FROM short_term_events WHERE is_efference_copy = 1 AND raw_content LIKE ?",
            (f"%{needle}%",),
        )
        if copies:
            return copies
        await asyncio.sleep(0.05)
    return copies


async def test_clean_owner_reminder_is_delivered_untainted(tmp_path: Path) -> None:
    """A clean reminder's stored delivery copy stays untainted: the fix adds no false taint."""
    db = tmp_path / "p41_clean_due.db"
    got_reminder = asyncio.Event()

    async def _sink(action: OutgoingAction) -> None:
        if "water the ferns" in (action.text or ""):
            got_reminder.set()

    h = _SlotRoutedMockHarness(slot0=[], slot1=[])
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",))
        engine.register_text_sink(_sink)
        created = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "water the ferns", "delay_sec": 0.1},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope=f"stream:{ROOM}",
            label=_label(vis=(f"stream:{ROOM}",)),
            now=utc_now(),
        )
        assert created["ok"] is True
        await asyncio.wait_for(got_reminder.wait(), timeout=5.0)
        copies = await _poll_delivery_copies(engine, "reminder: water the ferns")
        assert [(c[0], c[1], c[2]) for c in copies] == [(ROOM, 0, None)]


async def test_listing_admits_each_reminder_by_its_own_label(tmp_path: Path) -> None:
    """
    I-01 at the tool boundary: a reminder whose label the audience may not read, whose label
    has expired or whose source is fenced never reaches the receipt prompt or the stored
    receipt. A legacy reminder keeps its ID and due time with its text withheld, and taints.
    """
    t0 = utc_now() - timedelta(minutes=5)
    db = tmp_path / "p41_admit.db"
    secrets = {
        "bob_only": "CANARY_P41_BOB_ONLY",
        "expired": "CANARY_P41_EXPIRED",
        "fenced": "CANARY_P41_FENCED",
        "legacy": "CANARY_P41_LEGACY",
    }
    clean = "water the ferns"
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="List")}],
        slot1=_list_reminders_slot1(
            assert_prompt_contains=[clean, WITHHELD_REMINDER_TEXT, TRUST_TAINTED],
            assert_prompt_not_contains=list(secrets.values()),
        ),
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",))
        labels: dict[str, InformationLabel | None] = {
            "clean": _label(),
            "bob_only": _label(vis=("private:bob",)),
            # P4E-2: only tainted or untrusted content keeps a binding expiry on a reminder.
            "expired": _label(tainted=True, expires_at=t0 - timedelta(minutes=1)),
            "fenced": _label(sources=("ev_p41_fenced_root",)),
            "legacy": None,
        }
        for key, label in labels.items():
            created = await engine.personal_mcp.invoke(
                "personal.create_reminder",
                {"text": secrets.get(key, clean), "delay_sec": 86400},
                caller_person_id="alice",
                stream_id=ROOM,
                visibility_scope="household",
                label=label,
                now=t0,
            )
            assert created["ok"] is True
        engine.privacy.add_to_purge_fence({"ev_p41_fenced_root"})

        await engine.handle_percept(
            _percept("alice", "@cat list my reminders", stream_id=ROOM, mention=True, timestamp=t0)
        )
        await engine.wait_idle()
        (receipt,) = (
            r[0]
            for r in await _rows(
                engine,
                "SELECT receipt_summary FROM action_records "
                "WHERE tool_name = 'personal.list_reminders'",
            )
        )
        assert clean in receipt and WITHHELD_REMINDER_TEXT in receipt
        assert not any(secret in receipt for secret in secrets.values())


async def test_clean_owner_reminder_listing_is_unchanged(tmp_path: Path) -> None:
    """An owner's own clean reminder still lists with its text in an untainted receipt."""
    t0 = utc_now() - timedelta(minutes=5)
    db = tmp_path / "p41_clean.db"
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="List")}],
        slot1=_list_reminders_slot1(
            assert_prompt_contains=["water the ferns", TRUST_UNTAINTED],
        ),
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",))
        created = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "water the ferns", "delay_sec": 86400},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope="household",
            label=_label(),
            now=t0,
        )
        assert created["ok"] is True
        await engine.handle_percept(
            _percept("alice", "@cat list my reminders", stream_id=ROOM, mention=True, timestamp=t0)
        )
        await engine.wait_idle()


async def test_reminder_label_survives_restart(tmp_path: Path) -> None:
    """The creation label is persisted (schema v6) and reloaded with the reminder."""
    db = tmp_path / "p41_restart.db"
    t0 = utc_now()
    label = _label(tainted=True, expires_at=t0 + timedelta(days=7), sources=("ev_p41_root",))
    h = _SlotRoutedMockHarness(slot0=[], slot1=[])
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        created = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "restart check", "delay_sec": 86400},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope="household",
            label=label,
            now=t0,
        )
        rid = created["reminder_id"]
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        assert engine.personal_mcp.get_reminder_label(rid) == label
        stored = await engine.store.get_reminder(rid)
        assert stored is not None and stored.label == label


async def test_v5_database_migrates_reminders_unclassified(tmp_path: Path) -> None:
    """A v5 reminder gains a NULL `label_json`: it is not given a guessed label."""
    db = tmp_path / "p41_v5.db"
    async with SqliteCognitiveStore(db) as store:
        assert await store.upsert_reminder(
            StoredReminder(
                reminder_id="rem_v5",
                goal_id=None,
                source_event_id=None,
                owner_person_id="alice",
                stream_id=ROOM,
                visibility_scope="household",
                text="legacy text",
                due_at_utc=None,
                due_at_label="unspecified",
                status="pending",
                created_at=utc_now().isoformat(),
            )
        )
    with closing(sqlite3.connect(db)) as raw, raw:
        raw.execute("ALTER TABLE reminders DROP COLUMN label_json")
        raw.execute("PRAGMA user_version = 5")
    for _reopen in range(2):  # idempotent across reopen
        async with SqliteCognitiveStore(db) as store:
            async with store.read_conn.execute("PRAGMA user_version") as cur:
                assert (await cur.fetchone())[0] == SCHEMA_VERSION == 7
            stored = await store.get_reminder("rem_v5")
            assert stored is not None and stored.label is None and stored.text == "legacy text"


async def test_worker_receipt_labels_listed_reminders_by_their_own_label(tmp_path: Path) -> None:
    """The worker receipt path folds a listed reminder's label in, like the foreground one."""
    canary = "CANARY_P41_WORKER_LIST"
    list_call = {"toolset": "personal", "tool_name": "personal.list_reminders", "arguments": {}}
    rig = _WorkerRig(
        tmp_path,
        [
            {"stance": "execute_tools", "direct_tool_calls": [list_call]},
            {"stance": "respond", "streamable_reply": "Listed."},
        ],
    )

    async def _hook(handler: Callable[[Any], Awaitable[None]], event: Any) -> None:
        engine = rig.engine
        assert engine is not None
        created = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": canary, "delay_sec": 86400},
            caller_person_id="alice",
            stream_id=WROOM,
            visibility_scope=f"stream:{WROOM}",
            label=_label(
                vis=(f"stream:{WROOM}",),
                tainted=True,
                expires_at=utc_now() + timedelta(days=1),
                sources=("ev_p41_worker_root",),
            ),
            now=utc_now(),
        )
        assert created["ok"] is True
        await handler(event)

    rig.on_completion = _hook
    await rig.run()
    _ack, reentry, receipt = list(rig.harness.recorded_prompts[1])
    assert "TAINTED (" not in reentry
    assert canary in receipt and "TAINTED (" in receipt
