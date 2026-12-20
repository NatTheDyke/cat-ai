"""
P4G-1 (Pass 4 re-run 6): a stored watch item is linked to every source its label records.

`P4F-2` folds everything in view into an ungrounded watch's label, so a watch paraphrasing a
fact the assistant had quoted back records that fact in its `source_ids`. But the agenda linked
a watch only to its request and its goal. An `observe_only` turn has no goal, so forgetting the
fact left the watch stored, held in RAM and rendered into later prompts (I-08, I-02). A watch
is now linked to its label's sources, fenced by them and evicted with them, as a reminder is
(`P4B-1`).
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.state import WatchItem
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4g1"
CANARY = "CANARYBOBSURGERYKNEE"
PRED = "arrange post-op care"
BELIEF = "b-bob-surgery-g1"


def _harness(stance: str) -> _SlotRoutedMockHarness:
    second: dict[str, Any] = {
        "stance": stance,
        "memory_proposals": [
            {"kind": "watch_item", "subject": "alice", "predicate": PRED, "value": "visits"}
        ],
    }
    if stance == "respond":
        second.update(
            {"streamable_reply": "Will do.", "goal_op": "create", "goal_summary": "Watch"}
        )
    return _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Bob", memory_queries=["bob surgery"])},
            {"json": _stage2(topic_summary="Follow up")},
            {"json": _stage2(topic_summary="Hello")},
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
            {"assert_prompt_contains": CANARY, "json": second},
            {"json": {"stance": "respond", "streamable_reply": "Hi."}},
        ],
    )


async def _rows(engine: CognitiveEngine, sql: str, args: tuple[Any, ...] = ()) -> list[Any]:
    async with engine.store.read_conn.execute(sql, args) as cur:
        return list(await cur.fetchall())


async def _run(tmp_path: Path, stance: str) -> dict[str, Any]:
    t0 = utc_now() - timedelta(minutes=5)
    h = _harness(stance)
    async with CognitiveEngine(
        db_path=tmp_path / "w.db", config_dir="config", llama_client=h.client
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.store.upsert_belief_assertion(
            assertion_id=BELIEF,
            subject_key="bob_surgery",
            predicate="surgery",
            object_value=f"bob knee surgery {CANARY}",
            provenance="user_stated",
            visibility_scope=f"stream:{ROOM}",
            content_expires_at=t0 + timedelta(days=30),
            source_event_time=t0 - timedelta(days=335),
            recorded_at=t0 - timedelta(days=335),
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
        labels = [
            InformationLabel.model_validate_json(r[0])
            for r in await _rows(
                engine,
                "SELECT label_json FROM watch_items WHERE description LIKE ?",
                (f"{PRED}%",),
            )
        ]
        # The fact is forgotten.
        await engine.privacy.purge_events([BELIEF])
        db_after = await _rows(
            engine,
            "SELECT description FROM watch_items "
            "WHERE description LIKE ? AND tombstoned_at IS NULL",
            (f"{PRED}%",),
        )
        ram_after = [
            w.description for w in engine.agenda._items.values() if w.description.startswith(PRED)
        ]
        n0, n1 = len(h.recorded_prompts[0]), len(h.recorded_prompts[1])
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat hello there",
                stream_id=ROOM,
                mention=True,
                timestamp=t0 + timedelta(seconds=90),
            )
        )
        await engine.wait_idle()
        later = [str(p) for p in (*h.recorded_prompts[0][n0:], *h.recorded_prompts[1][n1:])]
    return {
        "labels": labels,
        "db_after": db_after,
        "ram_after": ram_after,
        "later_hits": [p for p in later if PRED in p],
    }


async def test_observe_only_watch_is_purged_with_the_fact_it_paraphrases(
    tmp_path: Path,
) -> None:
    res = await _run(tmp_path, "observe_only")
    (label,) = res["labels"]
    assert BELIEF in label.source_ids
    assert not res["db_after"]
    assert not res["ram_after"]
    assert not res["later_hits"]


async def test_control_goal_bearing_watch_is_purged(tmp_path: Path) -> None:
    res = await _run(tmp_path, "respond")
    assert not res["db_after"]
    assert not res["ram_after"]


async def test_watch_is_evicted_and_fenced_by_its_label_sources(tmp_path: Path) -> None:
    def _watch(source: str) -> WatchItem:
        return WatchItem(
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
                source_ids=(source,),
            ),
        )

    async with CognitiveEngine(
        db_path=tmp_path / "e.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        kept = await engine.agenda.add_watch_item(_watch("src-a"))
        assert kept is not None
        edges = await _rows(
            engine,
            "SELECT parent_id FROM derivation_edges WHERE child_id = ?",
            (str(kept.watch_id),),
        )
        assert ("src-a",) in edges
        assert engine.agenda.evict_ids({"src-a"}) == 1
        engine.privacy.add_to_purge_fence({"src-b"})
        assert await engine.agenda.add_watch_item(_watch("src-b")) is None
