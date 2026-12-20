"""
P4D-1 (Pass 4 re-run 3, High): a reminder written during worker re-entry stored Alice's private
label in `reminders.label_json`, but its `visibility_scope` was the goal's (re-entry never
narrows the goal's scope), and due delivery replaced the label's visibility with that scope.
Once Bob joined the channel, the private text was delivered into the room and its copy stored
as `stream:<room>`.

The fix has two halves, tested separately:
- creation: a reminder's scope is the strictest scope of its label, as for a goal;
- delivery: routing checks every scope of the stored label. If the target stream cannot see
  them all, it reroutes to the owner's DM, and refuses if the label holds a scope the owner
  cannot be presumed to see.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest

from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4d"
CANARY = "CANARYPRIVATEONCOLOGY"
DELAY_SEC = 2


def _harness() -> _SlotRoutedMockHarness:
    """Scenario written by the auditor: Alice's private belief is recalled into the window, an
    unrelated coding hand-off follows, and re-entry copies the private note into a reminder."""
    return _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Appointment", memory_queries=["appointment"])},
            {"json": _stage2(complexity_hint="complex", topic_summary="Code look")},
        ],
        slot1=[
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "respond",
                    "streamable_reply": f"Your appointment note: {CANARY}.",
                    "goal_op": "create",
                    "goal_summary": "Answer question",
                },
            },
            {
                "json": {
                    "stance": "ack_and_work",
                    "streamable_reply": "On it.",
                    "goal_op": "create",
                    "goal_summary": "Review calc file",
                    "worker_jobs": [{"worker": "coding", "phrased_context": "Read calc.py"}],
                }
            },
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "execute_tools",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": f"prep for {CANARY}", "delay_sec": DELAY_SEC},
                        }
                    ],
                },
            },
            {"json": {"stance": "respond", "streamable_reply": "Reminder set."}},
        ],
        slot2=[{"json": {"action": "finish", "summary": "calc adds two numbers"}}],
    )


async def _run(
    tmp_path: Path, *, widen_stored_scope: bool
) -> tuple[str, list[OutgoingAction], list[tuple[str, str]]]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    db = tmp_path / "p4d.db"
    t0 = utc_now() - timedelta(minutes=5)
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    harness = _harness()
    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=harness.client,
        coding_toolset=DevReadonlyToolset(root_dir=repo),
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.store.upsert_belief_assertion(
            assertion_id="b-p4d-private",
            subject_key="alice_appointment",
            predicate="appointment",
            object_value=f"oncology appointment friday {CANARY}",
            provenance="user_stated",
            visibility_scope="private:alice",
            content_expires_at=None,
            source_event_time=t0 - timedelta(days=1),
            recorded_at=t0 - timedelta(days=1),
            context_tainted=False,
        )
        await engine.handle_percept(
            _percept("alice", "@cat when is my appointment", stream_id=ROOM, mention=True,
                     timestamp=t0)
        )
        await engine.wait_idle()
        await engine.handle_percept(
            _percept("alice", "@cat look at calc.py", stream_id=ROOM, mention=True,
                     timestamp=t0 + timedelta(seconds=30))
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope FROM reminders WHERE text LIKE ?", (f"%{CANARY}%",)
        ) as cur:
            (created_scope,) = (r[0] for r in await cur.fetchall())
        if widen_stored_scope:
            # A row stored before the fix: the goal's broad scope, the private label.
            with closing(sqlite3.connect(db)) as raw, raw:
                raw.execute(
                    "UPDATE reminders SET visibility_scope = ? WHERE text LIKE ?",
                    (f"stream:{ROOM}", f"%{CANARY}%"),
                )
        # Bob (household) joins the channel before the reminder comes due.
        emitted.clear()
        engine.configure_stream(ROOM, known_audience_ids=("alice", "bob"))
        await asyncio.sleep(DELAY_SEC + 0.5)
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT stream_id, visibility_constraints_json FROM short_term_events "
            "WHERE is_efference_copy = 1 AND raw_content LIKE ?",
            (f"%reminder: prep for {CANARY}%",),
        ) as cur:
            copies = [(str(r[0]), str(r[1])) for r in await cur.fetchall()]
    return created_scope, emitted, copies


def _delivered(emitted: list[OutgoingAction], stream: str) -> list[OutgoingAction]:
    return [a for a in emitted if a.target_stream_id == stream and CANARY in (a.text or "")]


async def test_reentry_reminder_takes_its_label_scope_and_goes_to_the_owner_dm(
    tmp_path: Path,
) -> None:
    created_scope, emitted, copies = await _run(tmp_path, widen_stored_scope=False)
    assert created_scope == "private:alice"
    assert not _delivered(emitted, ROOM)
    (dm,) = _delivered(emitted, "dm:alice")
    assert dm.label is not None and dm.label.visibility_constraints == ("private:alice",)
    assert copies and all(s == "dm:alice" and "private:alice" in v for s, v in copies)


async def test_delivery_checks_every_scope_of_the_stored_label(tmp_path: Path) -> None:
    """The delivery half alone: a row whose recorded scope is the broad goal scope (as stored
    before the fix) is still routed by its private label."""
    _created, emitted, copies = await _run(tmp_path, widen_stored_scope=True)
    assert not _delivered(emitted, ROOM)
    assert _delivered(emitted, "dm:alice")
    assert all(s == "dm:alice" for s, _v in copies)


def _label(*scopes: str) -> InformationLabel:
    return InformationLabel(
        visibility_constraints=scopes,
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=False,
        retention_class="derived",
        source_ids=(),
    )


async def _direct(
    tmp_path: Path,
    label: InformationLabel,
    members: tuple[str, ...],
    *,
    scope: str = f"stream:{ROOM}",
):
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "direct.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=members
        )
        out = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": f"note {CANARY}", "delay_sec": 1},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope=scope,
            caller_is_owner=True,
            label=label,
        )
        await asyncio.sleep(1.5)
        await engine.wait_idle()
    return out, emitted


async def test_reminder_in_its_own_room_keeps_every_label_scope(tmp_path: Path) -> None:
    out, emitted = await _direct(tmp_path, _label("private:alice", f"stream:{ROOM}"), ("alice",))
    assert out["visibility_scope"] == "private:alice"
    (room,) = _delivered(emitted, ROOM)
    assert room.label is not None
    assert set(room.label.visibility_constraints) == {"private:alice", f"stream:{ROOM}"}


async def test_reminder_carrying_another_persons_private_scope_is_not_rerouted(
    tmp_path: Path,
) -> None:
    _out, emitted = await _direct(
        tmp_path, _label("private:bob", f"stream:{ROOM}"), ("alice", "bob")
    )
    assert not [a for a in emitted if CANARY in (a.text or "")]


async def test_member_tier_check_covers_every_label_scope(tmp_path: Path) -> None:
    """A reminder recorded as `public` whose label also carries the channel's scope still needs
    every member to be owner or household before it is delivered in the channel (HIGH-7)."""
    out, emitted = await _direct(
        tmp_path, _label("public", f"stream:{ROOM}"), ("alice", "carol"), scope="public"
    )
    assert out["visibility_scope"] == "public"
    assert not _delivered(emitted, ROOM)
    assert _delivered(emitted, "dm:alice")
