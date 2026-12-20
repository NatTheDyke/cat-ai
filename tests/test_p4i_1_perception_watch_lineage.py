"""
P4I-1 (Pass 4 re-run 8): perception output written from a prompt that listed watches is linked
to those watches and to the sources their labels record.

The Stage 1/2 prompts list every eligible public watch's description. What is stored from them
(the `stage2_full_parse` trace, and the parse written onto the request's STM row when no window
turn was in view) was linked only to the window turns, the request and the matched watches'
requests; and with no window turn in view a new goal took Stage 2's `topic_summary`. A parse
paraphrasing a watch derived from a recalled fact therefore survived the purge of the fact
(the watch itself is purged, `P4G-1`), and so did a goal summarized by it (I-08, I-02).

Now the Stage 1/2 traces are linked to every rendered watch, its request, its goal and its
label's sources; a parse is written onto the request's row only when nothing else (no window
turn, no watch) was in view; and a goal's default summary is the request when watches were shown.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import InformationLabel, utc_now
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4i1"
CANARY = "CANARYBOBSURGERYKNEE"
PRED = "arrange post-op care"
BELIEF = "b-bob-surgery-p4i1"
PARSE_TEXT = "BOB PLANS POSTOP CARE VISITS"  # Stage 2's paraphrase of the watch it was shown
REQUEST = "@cat anything on the calendar this week"


async def _rows(engine: CognitiveEngine, sql: str, args: tuple[Any, ...] = ()) -> list[Any]:
    async with engine.store.read_conn.execute(sql, args) as cur:
        return list(await cur.fetchall())


async def _residue(engine: CognitiveEngine) -> dict[str, int]:
    stm = await _rows(
        engine,
        "SELECT COUNT(*) FROM short_term_events "
        "WHERE parsed_json LIKE ? AND tombstoned_at IS NULL",
        (f"%{PARSE_TEXT}%",),
    )
    traces = await _rows(
        engine,
        "SELECT COUNT(*) FROM cognitive_traces "
        "WHERE payload_json LIKE ? AND tombstoned_at IS NULL",
        (f"%{PARSE_TEXT}%",),
    )
    return {"stm_parsed": stm[0][0], "traces": traces[0][0]}


async def _bob_asks(engine: CognitiveEngine, t0: Any, text: str, seconds: int) -> None:
    await engine.handle_percept(
        _percept(
            "bob", text, stream_id=ROOM, mention=True, timestamp=t0 + timedelta(seconds=seconds)
        )
    )
    await engine.wait_idle()


async def _seed_watch(db: Path, t0: Any) -> None:
    h1 = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Bob", memory_queries=["bob surgery"])},
            {"json": _stage2(topic_summary="Follow up")},
        ],
        slot1=[
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "respond",
                    "streamable_reply": f"Bob mentioned: {CANARY}.",
                    "goal_op": "create",
                    "goal_summary": "Answer question",
                },
            },
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "observe_only",
                    "memory_proposals": [
                        {
                            "kind": "watch_item",
                            "subject": "alice",
                            "predicate": PRED,
                            "value": "visits",
                        }
                    ],
                },
            },
        ],
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h1.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        await engine.store.upsert_belief_assertion(
            assertion_id=BELIEF,
            subject_key="bob_surgery",
            predicate="surgery",
            object_value=f"bob knee surgery {CANARY}",
            provenance="user_stated",
            visibility_scope=f"stream:{ROOM}",
            content_expires_at=t0 + timedelta(days=30),
            source_event_time=t0 - timedelta(days=10),
            recorded_at=t0 - timedelta(days=10),
            context_tainted=False,
        )
        for i, text in enumerate(
            ("@cat what did bob say about his surgery", "@cat keep an eye out for that")
        ):
            await engine.handle_percept(
                _percept(
                    "alice",
                    text,
                    stream_id=ROOM,
                    mention=True,
                    timestamp=t0 + timedelta(seconds=30 * i),
                )
            )
            await engine.wait_idle()
        (row,) = await _rows(
            engine,
            "SELECT label_json FROM watch_items WHERE description LIKE ?",
            (f"{PRED}%",),
        )
        assert BELIEF in InformationLabel.model_validate_json(row[0]).source_ids



async def test_a_parse_of_a_shown_watch_goes_with_the_fact(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(minutes=10)
    db = tmp_path / "w.db"
    await _seed_watch(db, t0)
    # After a restart the window is empty; Bob's turn shows Stage 1/2 the public watch.
    h2 = _SlotRoutedMockHarness(
        slot0=[
            {
                "assert_prompt_contains": PRED,
                "json": _stage2(topic_summary=f"Bob asks: {PARSE_TEXT}"),
            }
        ],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Nothing planned yet."}}],
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        await _bob_asks(engine, t0, REQUEST, 120)
        before = await _residue(engine)
        # Alice forgets the fact: the watch derived from it goes (P4G-1), and so does the parse.
        await engine.privacy.purge_events([BELIEF])
        after = await _residue(engine)
    assert before == {"stm_parsed": 0, "traces": 1}  # kept only as a linked trace
    assert after == {"stm_parsed": 0, "traces": 0}


async def test_a_goal_is_not_summarized_by_a_parse_of_a_shown_watch(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(minutes=10)
    db = tmp_path / "w.db"
    await _seed_watch(db, t0)
    h2 = _SlotRoutedMockHarness(
        slot0=[
            {"assert_prompt_contains": PRED, "json": _stage2(topic_summary=PARSE_TEXT)},
            {"json": _stage2(topic_summary="Hello")},
        ],
        slot1=[
            {"json": {"stance": "clarify", "streamable_reply": "Which day?", "goal_op": "create"}},
            {"json": {"stance": "respond", "streamable_reply": "Hi."}},
        ],
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        await _bob_asks(engine, t0, REQUEST, 120)
        summaries = [g.summary for g in engine.goals._goals.values()]
        await engine.privacy.purge_events([BELIEF])
        n1 = len(h2.recorded_prompts[1])
        await _bob_asks(engine, t0, "@cat hello there", 180)
        later = [p for p in h2.recorded_prompts[1][n1:] if PARSE_TEXT in p]
        residue = await _rows(
            engine,
            "SELECT COUNT(*) FROM goals WHERE summary LIKE ? AND tombstoned_at IS NULL",
            (f"%{PARSE_TEXT}%",),
        )
    assert REQUEST in summaries  # the goal is summarized by Bob's request
    assert not [s for s in summaries if PARSE_TEXT in s]
    assert residue == [(0,)]
    assert not later


async def test_control_a_self_contained_parse_is_still_kept_on_the_request(
    tmp_path: Path,
) -> None:
    """No window turn and no watch in view: the parse is stored on the request's row."""
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary=f"Bob asks: {PARSE_TEXT}")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Nothing planned yet."}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c.db", config_dir="config", llama_client=h.client
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        await _bob_asks(engine, utc_now() - timedelta(minutes=1), REQUEST, 0)
        res = await _residue(engine)
    assert res["stm_parsed"] == 1
