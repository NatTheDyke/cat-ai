"""
P4G-2 (Pass 4 re-run 6): the private watch lane's DM goal is linked to every source of its label.

The DM goal is stored under its whole DM bundle's label (room window turns included), and its
summary is model text written from that bundle. It was linked only to the triggering percept
and the matched watches' sources. Forgetting a room turn the summary paraphrased left the goal
active, and it was rendered again after a restart once the fence was gone (I-08). A guest's text
copied into the summary outlived the guest's 7-day retention (§7.3 Decision 1). The goal is
now linked to its label's sources, as foreground goals are.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.state import WatchItem
from test_p4_1_reminder_provenance import _gate
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

DM = "dm:alice"


def _clarify(summary: str) -> dict[str, Any]:
    return {
        "json": {
            "stance": "clarify",
            "streamable_reply": "The package is here. Want me to follow up?",
            "goal_summary": summary,
        }
    }


async def _rows(engine: CognitiveEngine, sql: str, args: tuple[Any, ...] = ()) -> list[Any]:
    async with engine.store.read_conn.execute(sql, args) as cur:
        return list(await cur.fetchall())


async def _ambient_match(engine: CognitiveEngine, room: str, speaker: str, at: Any) -> None:
    """A room turn matches Alice's private package watch; the lane nudges her by DM."""
    sit = engine.world_state.get_situation(room)
    allowed = await engine._allowed_scopes_for_stream(sit)
    recent = engine.world_state.get_recent_turns(room, limit=8, allowed_scopes=allowed, now=at)
    trig = _percept(speaker, "the package arrived", stream_id=room, timestamp=at)
    ident = await engine.identity.resolve(trig.source, audience_mode=sit.audience_mode)
    watch = WatchItem(
        owner_person_id="alice",
        visibility_scope="private:alice",
        delivery_policy="private_dm_only",
        description="package: arrival",
        match_hints=("package",),
        label=InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            context_tainted=False,
            retention_class="derived",
            source_ids=(),
        ),
    )
    trig_label = InformationLabel(
        visibility_constraints=(f"stream:{room}",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=False,
        retention_class="raw",
        source_ids=(str(trig.percept_id),),
    )
    await engine._handle_ambient_private_watches(
        percept=trig,
        sit=sit,
        ident=ident,
        event_id=str(trig.percept_id),
        effective_capture=CapturePolicy.NORMAL,
        is_ephemeral=False,
        percept_label=trig_label,
        private_by_owner={"alice": [watch]},
        recent_admitted=recent,
        recent_before_raw=recent,
        allowed_scopes=allowed,
        parsed=engine.full_parser._fallback_parse("Package"),
        turn_abort=asyncio.Event(),
    )
    await engine.wait_idle()


async def test_dm_goal_is_purged_with_the_room_turn_it_paraphrases(tmp_path: Path) -> None:
    room, canary, paraphrase = "chan:p4g2", "CANARYBOBBIOPSY", "check on Bob's medical news"
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="News")}],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Sorry to hear.",
                    "goal_op": "create",
                    "goal_summary": "Respond",
                }
            },
            {"assert_prompt_contains": canary, **_clarify(paraphrase)},
        ],
    )
    t0 = utc_now() - timedelta(minutes=5)
    db = tmp_path / "g.db"
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        await engine.handle_percept(
            _percept(
                "bob",
                f"@cat my biopsy came back {canary}",
                stream_id=room,
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()
        bob_ids = [
            r[0]
            for r in await _rows(
                engine,
                "SELECT event_id FROM short_term_events WHERE raw_content LIKE ?",
                (f"%{canary}%",),
            )
        ]
        await _ambient_match(engine, room, "bob", t0 + timedelta(seconds=30))
        (dm_goal,) = engine.goals.active_goals_for_stream(DM)
        assert dm_goal.summary == paraphrase
        assert set(bob_ids) & set(dm_goal.label.source_ids)
        # Bob asks to forget what he said.
        await engine.privacy.purge_events(bob_ids)
        goal_rows = await _rows(
            engine,
            "SELECT summary FROM goals WHERE stream_id = ? AND tombstoned_at IS NULL",
            (DM,),
        )
        ram = [g.summary for g in engine.goals.active_goals_for_stream(DM)]
    assert not goal_rows
    assert not ram
    # After a restart (no fence in memory), nothing of it is rendered for Alice.
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as e2:
        e2.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        allowed = await e2._allowed_scopes_for_stream(e2.world_state.get_situation(DM))
        frags = e2.goals.context_fragments(DM, allowed_scopes=allowed, now=utc_now())
    assert not [f for f in frags if paraphrase in f.content]


async def test_guest_text_in_a_dm_goal_ends_with_the_guest_retention(tmp_path: Path) -> None:
    room, canary = "chan:p4g2b", "CANARYGUESTLOCKER7731"
    h = _SlotRoutedMockHarness(
        slot0=[_gate("S")],
        slot1=[{"assert_prompt_contains": canary, **_clarify(f"ask about locker {canary}")}],
    )
    t0 = utc_now() - timedelta(days=9)
    db = tmp_path / "gb.db"
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice", "charlie")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        await engine.handle_percept(
            _percept("charlie", f"my locker combo is {canary}", stream_id=room, timestamp=t0)
        )
        await engine.wait_idle()
        await _ambient_match(engine, room, "alice", t0 + timedelta(seconds=30))
        (dm_goal,) = engine.goals.active_goals_for_stream(DM)
        assert dm_goal.label.context_tainted
        # Day 9: the guest's 7-day retention has passed.
        await engine.privacy.sweep_expired_retention(now=utc_now())
        await engine.store.checkpoint_wal_truncate()
        goal_left = await _rows(
            engine,
            "SELECT summary FROM goals WHERE summary LIKE ? AND tombstoned_at IS NULL",
            (f"%{canary}%",),
        )
        ram = engine.goals.active_goals_for_stream(DM)
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("gb.db"))
    assert not goal_left
    assert not ram
    assert canary.encode() not in raw
