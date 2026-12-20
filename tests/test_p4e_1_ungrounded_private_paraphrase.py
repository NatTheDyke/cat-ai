"""
P4E-1 (Pass 4 re-run 4, High): when a durable proposal is not grounded in the restricted
commitment context, the fallback folded in only other-speaker or lower-trust turns (MEDIUM-2).
Alice's own private recall, quoted back to her in an untainted reply, was skipped, so a
paraphrase of it ("prep for the hospital visit") was stored as a reminder under the channel's
label and delivered into the channel once Bob joined; a goal summary paraphrasing it was kept.

The fallback, and goal-summary eligibility, now also count anything in view whose label is
narrower than the commitment context (visibility, capture or taint).
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.security.commitment_labels import label_narrows
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4e1"
CANARY = "CANARYPRIVATEONCOLOGY"
PARAPHRASE = "prep for the hospital visit"
DELAY_SEC = 2


def _harness(*, reminder: bool) -> _SlotRoutedMockHarness:
    """Scenario written by the auditor: a private recall is quoted back, then the next turn
    writes a paraphrase of it that shares no words with the restricted context."""
    second: dict[str, Any] = (
        {
            "stance": "execute_tools",
            "goal_op": "create",
            "goal_summary": "Reminder",
            "direct_tool_calls": [
                {
                    "toolset": "personal",
                    "tool_name": "personal.create_reminder",
                    "arguments": {"text": PARAPHRASE, "delay_sec": DELAY_SEC},
                }
            ],
        }
        if reminder
        else {
            "stance": "respond",
            "streamable_reply": "Noted.",
            "goal_op": "create",
            "goal_summary": PARAPHRASE,
        }
    )
    slot1: list[dict[str, Any]] = [
        {
            "assert_prompt_contains": CANARY,
            "json": {
                "stance": "respond",
                "streamable_reply": f"Your appointment note: {CANARY}.",
                "goal_op": "create",
                "goal_summary": "Answer question",
            },
        },
        {"assert_prompt_contains": CANARY, "json": second},
    ]
    if reminder:
        slot1.append({"json": {"stance": "respond", "streamable_reply": "Reminder set."}})
    return _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Appointment", memory_queries=["appointment"])},
            {"json": _stage2(topic_summary="Remind")},
        ],
        slot1=slot1,
    )


async def _run(tmp_path: Path, *, private: bool, reminder: bool) -> dict[str, Any]:
    t0 = utc_now() - timedelta(minutes=5)
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "p4e1.db",
        config_dir="config",
        llama_client=_harness(reminder=reminder).client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.store.upsert_belief_assertion(
            assertion_id="b-p4e1",
            subject_key="alice_appointment",
            predicate="appointment",
            object_value=f"oncology appointment friday {CANARY}",
            provenance="user_stated",
            visibility_scope="private:alice" if private else f"stream:{ROOM}",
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
            _percept("alice", "@cat remind me about it in a bit", stream_id=ROOM,
                     mention=True, timestamp=t0 + timedelta(seconds=30))
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope, label_json FROM reminders WHERE text = ?", (PARAPHRASE,)
        ) as cur:
            reminders = list(await cur.fetchall())
        summaries = [g.summary for g in engine.goals.active_goals_for_stream(ROOM)]
        async with engine.store.read_conn.execute("SELECT summary FROM goals") as cur:
            summaries += [r[0] for r in await cur.fetchall()]
        emitted.clear()
        if reminder:
            engine.configure_stream(ROOM, known_audience_ids=("alice", "bob"))
            await asyncio.sleep(DELAY_SEC + 1.0)
            await engine.wait_idle()
    return {"reminders": reminders, "summaries": summaries, "emitted": emitted}


def _delivered(emitted: list[OutgoingAction], stream: str) -> list[OutgoingAction]:
    return [a for a in emitted if a.target_stream_id == stream and PARAPHRASE in (a.text or "")]


async def test_paraphrase_of_a_private_recall_keeps_the_private_label(tmp_path: Path) -> None:
    res = await _run(tmp_path, private=True, reminder=True)
    ((scope, label_json),) = res["reminders"]
    label = InformationLabel.model_validate_json(label_json)
    assert "private:alice" in label.visibility_constraints
    assert scope == "private:alice"
    assert not _delivered(res["emitted"], ROOM)
    assert _delivered(res["emitted"], "dm:alice")


async def test_paraphrase_of_channel_content_keeps_the_channel_scope(tmp_path: Path) -> None:
    """Control: nothing narrower was in view, so the reminder is not narrowed."""
    res = await _run(tmp_path, private=False, reminder=True)
    ((scope, label_json),) = res["reminders"]
    label = InformationLabel.model_validate_json(label_json)
    assert scope == f"stream:{ROOM}"
    assert not any(s.startswith("private:") for s in label.visibility_constraints)


async def test_goal_summary_paraphrasing_a_private_recall_is_not_stored(tmp_path: Path) -> None:
    res = await _run(tmp_path, private=True, reminder=False)
    assert PARAPHRASE not in res["summaries"]
    control = await _run(tmp_path / "control", private=False, reminder=False)
    assert PARAPHRASE in control["summaries"]


def _lbl(*scopes: str, **kw: Any) -> InformationLabel:
    base: dict[str, Any] = {
        "visibility_constraints": scopes,
        "capture_policy": CapturePolicy.NORMAL,
        "provenance": "user_stated",
        "context_tainted": False,
        "retention_class": "raw",
        "content_expires_at": None,
        "source_ids": (),
    }
    return InformationLabel(**{**base, **kw})


async def test_label_narrows_compares_visibility_capture_and_taint_only() -> None:
    base = _lbl("stream:c")
    assert label_narrows(base, _lbl("private:alice", "stream:c"))
    assert label_narrows(base, _lbl("stream:c", capture_policy=CapturePolicy.PRIVATE_ONLY))
    assert label_narrows(base, _lbl("stream:c", context_tainted=True))
    assert not label_narrows(base, _lbl("stream:c"))
    assert not label_narrows(base, _lbl("stream:c", provenance="self_output"))
    assert not label_narrows(base, _lbl("stream:c", content_expires_at=utc_now()))


async def test_paraphrase_of_a_private_goal_in_view_keeps_the_private_label(
    tmp_path: Path,
) -> None:
    """A goal whose label is private is shown to Alice alone; a reminder paraphrasing it
    (no shared words) is narrowed by that goal's label."""
    room = "chan:p4e1goal"
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Remind")}],
        slot1=[
            {
                "assert_prompt_contains": "oncology checkup tuesday",
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Reminder",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": "prep for the clinic trip", "delay_sec": 3600},
                        }
                    ],
                },
            },
            {"json": {"stance": "respond", "streamable_reply": "Reminder set."}},
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "goal.db", config_dir="config", llama_client=h.client
    ) as engine:
        sit = engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.goals.create_goal(
            stream_id=room,
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary="oncology checkup tuesday",
            visibility_constraints=("private:alice", f"stream:{room}"),
            audience_revision=sit.audience_revision,
            label=_lbl("private:alice", f"stream:{room}", retention_class="derived"),
        )
        await engine.handle_percept(
            _percept("alice", "@cat remind me later", stream_id=room, mention=True,
                     timestamp=utc_now())
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope FROM reminders WHERE text = 'prep for the clinic trip'"
        ) as cur:
            ((scope,),) = list(await cur.fetchall())
    assert scope == "private:alice"
