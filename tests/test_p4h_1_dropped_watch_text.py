"""
P4H-1 (Pass 4 re-run 7): the private watch lane uses only the watches the DM may show.

A watch proposed from Alice's private recall in a channel carries a label holding both her
private scope and that channel's scope (§7.4 made it private-routed). When Bob's turn in another
room matched it, the DM bundle dropped the watch fragment, since the channel scope is not allowed
in her DM. But the lane still put every matched watch's description into the DM prompt (the
matched note) and used it as the DM goal's summary, linked to none of the watch label's sources.
Forgetting the fact left its text in the goal, rendered again after a restart (I-08, I-01, I-02).

Now the ambient path uses only the watches the DM bundle admitted, and sends nothing when none
was; the direct out-of-band nudge leaves out a watch whose label the DM may not show, so the
others are still delivered (before, one such watch made the whole nudge fail at emit).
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
from cat_ai.schemas.state import WatchItem
from test_c14_label_class_sweep import CANARY, ROOM, _private_belief
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM2 = "chan:p4h-other"
DM = "dm:alice"
BELIEF = f"b-{CANARY[:12]}"
OK_TEXT = "package: arrival"
BAD_TEXT = "CANARYCHANNELWATCH"


async def _find_text(engine: CognitiveEngine, needle: str) -> list[tuple[str, str]]:
    """Every (table, column) whose text holds `needle` (FTS shadow tables included)."""
    conn = engine.store.read_conn
    async with conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
        "AND sql NOT LIKE 'CREATE VIRTUAL%'"
    ) as cur:
        tables = [r[0] for r in await cur.fetchall()]
    hits: list[tuple[str, str]] = []
    for table in tables:
        async with conn.execute(f'SELECT * FROM "{table}"') as cur:
            cols = [d[0] for d in cur.description]
            for row in await cur.fetchall():
                hits.extend(
                    (table, c)
                    for c, v in zip(cols, row, strict=False)
                    if isinstance(v, str) and needle in v
                )
    return hits


async def test_a_dropped_watch_never_reaches_the_dm(tmp_path: Path) -> None:
    """End to end: Bob's unaddressed turn in another room matches Alice's watch, which carries
    the channel scope it was proposed in. Nothing of it reaches her DM prompt or a DM goal, and
    nothing of the fact is left after she forgets it."""
    t0 = utc_now() - timedelta(minutes=5)
    h = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Appointment", memory_queries=["appointment"])},
            _gate("E"),
            {
                "json": _stage2(
                    target_kind="ambient",
                    intent="statement_of_fact",
                    matched_watch_indices=[0],
                )
            },
        ],
        slot1=[
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "respond",
                    "streamable_reply": "I'll keep an eye out.",
                    "goal_op": "create",
                    "goal_summary": "Watch appointment",
                    "memory_proposals": [
                        {
                            "kind": "watch_item",
                            "subject": "alice",
                            "predicate": "appointment",
                            "value": f"alert when {CANARY} oncology comes up",
                        }
                    ],
                },
            },
            {
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Your appointment came up. Follow up?",
                }
            },
        ],
    )
    db = tmp_path / "f.db"
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        engine.configure_stream(
            ROOM2, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        await _private_belief(engine, CANARY, expires=False)
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat watch for my appointment coming up",
                stream_id=ROOM,
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()
        (watch,) = list(engine.agenda._items.values())
        assert watch.label is not None
        assert f"stream:{ROOM}" in watch.label.visibility_constraints
        n1 = len(h.recorded_prompts[1])
        await engine.handle_percept(
            _percept(
                "bob",
                "the clinic wing is busy today",
                stream_id=ROOM2,
                timestamp=t0 + timedelta(seconds=60),
            )
        )
        await engine.wait_idle()
        later_prompts = [str(p) for p in h.recorded_prompts[1][n1:]]
        dm_goals = [g for g in engine.goals._goals.values() if g.stream_id == DM]
        await engine.privacy.purge_events([BELIEF])
        after = await _find_text(engine, CANARY)
    assert not [p for p in later_prompts if CANARY in p]
    assert not dm_goals
    assert not after, after


def _watch(description: str, *scopes: str) -> WatchItem:
    return WatchItem(
        owner_person_id="alice",
        visibility_scope="private:alice",
        delivery_policy="private_dm_only",
        description=description,
        match_hints=("package",),
        label=InformationLabel(
            visibility_constraints=("private:alice", *scopes),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            context_tainted=False,
            retention_class="derived",
            source_ids=(),
        ),
    )


def _trigger(at: Any) -> tuple[Any, InformationLabel]:
    trig = _percept("bob", "the package arrived", stream_id=ROOM2, timestamp=at)
    label = InformationLabel(
        visibility_constraints=(f"stream:{ROOM2}",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=False,
        retention_class="raw",
        source_ids=(str(trig.percept_id),),
    )
    return trig, label


async def test_ambient_nudge_uses_only_the_admitted_watches(tmp_path: Path) -> None:
    h = _SlotRoutedMockHarness(
        slot1=[
            {
                "assert_prompt_contains": OK_TEXT,
                "json": {"stance": "clarify", "streamable_reply": "The package is here."},
            }
        ]
    )
    async with CognitiveEngine(
        db_path=tmp_path / "a.db", config_dir="config", llama_client=h.client
    ) as engine:
        engine.configure_stream(
            ROOM2, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        sit = engine.world_state.get_situation(ROOM2)
        allowed = await engine._allowed_scopes_for_stream(sit)
        trig, trig_label = _trigger(utc_now())
        ident = await engine.identity.resolve(trig.source, audience_mode=sit.audience_mode)
        await engine._handle_ambient_private_watches(
            percept=trig,
            sit=sit,
            ident=ident,
            event_id=str(trig.percept_id),
            effective_capture=CapturePolicy.NORMAL,
            is_ephemeral=False,
            percept_label=trig_label,
            private_by_owner={
                "alice": [_watch(OK_TEXT), _watch(BAD_TEXT, f"stream:{ROOM}")]
            },
            recent_admitted=(),
            recent_before_raw=(),
            allowed_scopes=allowed,
            parsed=engine.full_parser._fallback_parse("Package"),
            turn_abort=asyncio.Event(),
        )
        await engine.wait_idle()
        (dm_prompt,) = [str(p) for p in h.recorded_prompts[1]]
        (dm_goal,) = [g for g in engine.goals._goals.values() if g.stream_id == DM]
    assert OK_TEXT in dm_prompt and BAD_TEXT not in dm_prompt
    assert dm_goal.summary == OK_TEXT


async def test_out_of_band_nudge_leaves_out_a_watch_the_dm_may_not_show(
    tmp_path: Path,
) -> None:
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "o.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        trig, trig_label = _trigger(utc_now())
        await engine._watch_lane.emit_out_of_band(
            percept=trig,
            event_id=str(trig.percept_id),
            is_ephemeral=False,
            percept_label=trig_label,
            private_by_owner={
                "alice": [_watch(OK_TEXT), _watch(BAD_TEXT, f"stream:{ROOM}")]
            },
        )
        await engine.wait_idle()
    (nudge,) = [a for a in emitted if a.target_stream_id == DM]
    assert OK_TEXT in (nudge.text or "")
    assert BAD_TEXT not in (nudge.text or "")
