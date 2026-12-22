"""
C3: durable goal labels across restart (docs/phase2_runtime_refactor_plan.md, C3).

Schema v4 stores each goal's complete InformationLabel in `goals.label_json`, so a goal's
taint, expiry, provenance and lineage survive a restart and R-IF1 holds on the reloaded goal.
A legacy v3 goal has no recorded label: it migrates unclassified (no guessed label), its
summary stays withheld, it counts as tainted wherever its label is combined, and it never
gains a label later.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.executive.goals import GoalManager, goal_label_or_floor
from cat_ai.memory.sqlite_store import SCHEMA_VERSION, SqliteCognitiveStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

STREAM = "room:living_room"


def _label(
    *,
    tainted: bool,
    expires_at: datetime | None,
    source_id: str,
    constraints: tuple[str, ...] = ("household",),
) -> InformationLabel:
    return InformationLabel(
        visibility_constraints=constraints,
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted" if tainted else "user_stated",
        context_tainted=tainted,
        retention_class="derived",
        content_expires_at=expires_at,
        source_ids=(source_id,),
    )


async def _persist_goal(
    goals: GoalManager,
    *,
    summary: str,
    label: InformationLabel | None,
    now: datetime,
    source_event_id: str | None = None,
) -> Any:
    goal = await goals.create_goal(
        stream_id=STREAM,
        owner_person_id="alice",
        visibility_scope="household",
        visibility_constraints=("household",),
        summary=summary,
        label=label,
        source_event_id=source_event_id,
        now=now,
    )
    assert not goals.is_ephemeral(goal.goal_id)
    return goal


async def _raw_label_json(db_path: Path, goal_id: Any) -> str | None:
    with closing(sqlite3.connect(db_path)) as raw, raw:
        row = raw.execute(
            "SELECT label_json FROM goals WHERE goal_id = ?", (str(goal_id),)
        ).fetchone()
    assert row is not None
    return row[0]


def _make_v3_database(db_path: Path, goal_id: Any) -> None:
    """Turn a freshly written database back into the v3 layout: no `label_json`, version 3."""
    with closing(sqlite3.connect(db_path)) as raw, raw:
        raw.execute("ALTER TABLE goals DROP COLUMN label_json")
        raw.execute("PRAGMA user_version = 3")
        cols = [r[1] for r in raw.execute("PRAGMA table_info(goals)")]
        assert "label_json" not in cols and cols[-1] == "tombstoned_at"
        row = raw.execute("SELECT summary FROM goals WHERE goal_id = ?", (str(goal_id),))
        assert row.fetchone() is not None


async def test_tainted_goal_label_survives_restart(tmp_path: Path) -> None:
    """R-IF1 after restart: a reloaded goal's taint, expiry and lineage reach the prompt label."""
    canary = "CANARY_C3_PERSISTED_GOAL"
    db = tmp_path / "c3_restart.db"
    t0 = utc_now() - timedelta(minutes=5)
    expiry = t0 + timedelta(hours=6)
    label = _label(tainted=True, expires_at=expiry, source_id="ev_c3_untrusted_root")

    async with SqliteCognitiveStore(db) as store:
        goals = GoalManager(store)
        goal = await _persist_goal(goals, summary=f"Track {canary}", label=label, now=t0)
    stored = await _raw_label_json(db, goal.goal_id)
    assert stored is not None and InformationLabel.model_validate_json(stored) == label

    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Greeting")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Hello there."}}],
    )
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=harness.client
    ) as engine:
        reloaded = engine.goals.get_goal(goal.goal_id)
        assert reloaded is not None and reloaded.label == label

        p = _percept("alice", "@cat hello", mention=True, timestamp=t0 + timedelta(seconds=5))
        await engine.handle_percept(p)
        await engine.wait_idle()

        assert canary in harness.recorded_prompts[1][-1]
        assert "summary withheld" not in harness.recorded_prompts[1][-1]
        async with engine.store.read_conn.execute(
            "SELECT payload_json FROM cognitive_traces WHERE event_id = ? AND stage = ?",
            (str(p.percept_id), "executive_plan"),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None and json.loads(row[0])["context_tainted"] is True

        reply = [
            t
            for t in engine.world_state.get_recent_turns(STREAM, now=t0 + timedelta(seconds=6))
            if t.is_efference_copy
        ]
        assert len(reply) == 1
        assert reply[0].effective_label.context_tainted
        assert reply[0].effective_label.content_expires_at == expiry
        assert "ev_c3_untrusted_root" in reply[0].effective_label.source_ids


async def test_expired_goal_is_not_rendered_after_restart(tmp_path: Path) -> None:
    canary = "CANARY_C3_EXPIRED_GOAL"
    db = tmp_path / "c3_expired.db"
    t0 = utc_now() - timedelta(minutes=5)
    async with SqliteCognitiveStore(db) as store:
        goal = await _persist_goal(
            GoalManager(store),
            summary=f"Track {canary}",
            label=_label(
                tainted=False, expires_at=t0 + timedelta(seconds=2), source_id="ev_c3_short"
            ),
            now=t0,
        )

    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Greeting")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Hi."}}],
    )
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=harness.client
    ) as engine:
        assert engine.goals.get_goal(goal.goal_id) is not None
        await engine.handle_percept(
            _percept("alice", "@cat hello", mention=True, timestamp=t0 + timedelta(seconds=10))
        )
        await engine.wait_idle()
        prompt = harness.recorded_prompts[1][-1]
        assert canary not in prompt
        assert "g1:" not in prompt


async def test_narrowed_label_is_stored_and_reloaded(tmp_path: Path) -> None:
    db = tmp_path / "c3_narrow.db"
    t0 = utc_now() - timedelta(minutes=5)
    expiry = t0 + timedelta(hours=1)
    async with SqliteCognitiveStore(db) as store:
        goals = GoalManager(store)
        goal = await _persist_goal(
            goals,
            summary="Water the plants",
            label=_label(tainted=False, expires_at=None, source_id="ev_c3_clean"),
            now=t0,
        )
        narrowed = await goals.narrow_goal_label(
            goal.goal_id,
            _label(tainted=True, expires_at=expiry, source_id="ev_c3_later_untrusted"),
            now=t0 + timedelta(seconds=1),
        )
        assert narrowed is not None and narrowed.label is not None

    async with SqliteCognitiveStore(db) as store:
        goals = GoalManager(store)
        await goals.load_from_store()
        reloaded = goals.get_goal(goal.goal_id)
        assert reloaded is not None and reloaded.label is not None
        assert reloaded.label.context_tainted
        assert reloaded.label.content_expires_at == expiry
        assert {"ev_c3_clean", "ev_c3_later_untrusted"} <= set(reloaded.label.source_ids)


async def test_legacy_v3_goal_migrates_unclassified(tmp_path: Path) -> None:
    """A v3 goal has no recorded label: it is not given a guessed one, and stays fail-closed."""
    canary = "CANARY_C3_LEGACY_GOAL"
    db = tmp_path / "c3_legacy.db"
    t0 = utc_now() - timedelta(minutes=5)
    async with SqliteCognitiveStore(db) as store:
        legacy = await _persist_goal(
            GoalManager(store), summary=f"Track {canary}", label=None, now=t0
        )
    _make_v3_database(db, legacy.goal_id)

    for _reopen in range(2):  # the migration is idempotent across reopen
        async with SqliteCognitiveStore(db) as store:
            async with store.read_conn.execute("PRAGMA user_version") as cur:
                assert (await cur.fetchone())[0] == SCHEMA_VERSION == 8
            goals = GoalManager(store)
            await goals.load_from_store()
            g = goals.get_goal(legacy.goal_id)
            assert g is not None and g.label is None
            assert g.summary == f"Track {canary}"  # no data changed or deleted

            handle_map, block = goals.assign_handles(
                STREAM, allowed_scopes=("household",), admitted_ids=()
            )
            assert legacy.goal_id in handle_map.values()
            assert canary not in block and "summary withheld" in block
            assert goals.context_fragments(STREAM, allowed_scopes=("household",), now=t0) == ()

            # Wherever its label is combined, the unclassified goal counts as tainted.
            floor = goal_label_or_floor(g)
            assert floor.context_tainted and floor.provenance == "inferred"
            assert floor.visibility_constraints == ("household",)
    assert await _raw_label_json(db, legacy.goal_id) is None

    # Goals created after the migration carry their label.
    async with SqliteCognitiveStore(db) as store:
        label = _label(tainted=False, expires_at=None, source_id="ev_c3_post_migration")
        fresh = await _persist_goal(GoalManager(store), summary="New goal", label=label, now=t0)
    stored = await _raw_label_json(db, fresh.goal_id)
    assert stored is not None and InformationLabel.model_validate_json(stored) == label


async def test_narrowing_an_unclassified_goal_never_attaches_a_label(tmp_path: Path) -> None:
    db = tmp_path / "c3_legacy_narrow.db"
    t0 = utc_now() - timedelta(minutes=5)
    async with SqliteCognitiveStore(db) as store:
        legacy = await _persist_goal(GoalManager(store), summary="Legacy", label=None, now=t0)
    _make_v3_database(db, legacy.goal_id)

    async with SqliteCognitiveStore(db) as store:
        goals = GoalManager(store)
        await goals.load_from_store()
        narrowed = await goals.narrow_goal_label(
            legacy.goal_id,
            _label(
                tainted=False,
                expires_at=None,
                source_id="ev_c3_clean_continue",
                constraints=("private:alice",),
            ),
            now=t0 + timedelta(seconds=1),
        )
        assert narrowed is not None
        # Visibility still narrows, but the goal stays unclassified rather than becoming
        # "clean" from an assumed-clean starting label.
        assert narrowed.label is None
        assert narrowed.visibility_constraints == ("household", "private:alice")
        assert goal_label_or_floor(narrowed).context_tainted
    assert await _raw_label_json(db, legacy.goal_id) is None

    async with SqliteCognitiveStore(db) as store:
        goals = GoalManager(store)
        await goals.load_from_store()
        g = goals.get_goal(legacy.goal_id)
        assert g is not None and g.label is None
        assert g.visibility_constraints == ("household", "private:alice")


async def test_purge_clears_the_stored_goal_label(tmp_path: Path) -> None:
    db = tmp_path / "c3_purge.db"
    t0 = utc_now() - timedelta(minutes=5)
    async with CognitiveEngine(db_path=db, config_dir="config") as engine:
        goal = await _persist_goal(
            engine.goals,
            summary="Derived from a purged event",
            label=_label(tainted=False, expires_at=None, source_id="ev_c3_purged_root"),
            now=t0,
            source_event_id="ev_c3_purged_root",
        )
        assert await _raw_label_json(db, goal.goal_id) is not None
        await engine.privacy.purge_events(["ev_c3_purged_root"], now=t0 + timedelta(seconds=1))
    with closing(sqlite3.connect(db)) as raw, raw:
        row = raw.execute(
            "SELECT tombstoned_at, summary, label_json FROM goals WHERE goal_id = ?",
            (str(goal.goal_id),),
        ).fetchone()
    assert row is not None and row[0] is not None
    assert row[1] == "" and row[2] is None


async def test_unparseable_stored_label_fails_closed(tmp_path: Path) -> None:
    db = tmp_path / "c3_corrupt.db"
    t0 = utc_now() - timedelta(minutes=5)
    async with SqliteCognitiveStore(db) as store:
        goal = await _persist_goal(
            GoalManager(store),
            summary="Goal",
            label=_label(tainted=False, expires_at=None, source_id="ev_c3_x"),
            now=t0,
        )
    with closing(sqlite3.connect(db)) as raw, raw:
        raw.execute(
            "UPDATE goals SET label_json = ? WHERE goal_id = ?",
            ('{"capture_policy": "nonsense"}', str(goal.goal_id)),
        )
    async with SqliteCognitiveStore(db) as store:
        reloaded = await store.get_goal(goal.goal_id)
        assert reloaded is not None and reloaded.label is None


@pytest.mark.parametrize("unclassified", [False, True])
async def test_unclassified_goal_taints_worker_reentry(tmp_path: Path, unclassified: bool) -> None:
    """Worker re-entry combines the goal's label; an unclassified goal adds the tainted floor."""
    from test_c0_worker_reentry_characterization import ROOM, _WorkerRig

    rig = _WorkerRig(tmp_path, [{"stance": "respond", "streamable_reply": "Here it is."}])
    rig.pause_worker()

    async def _strip_label(engine: CognitiveEngine) -> None:
        # A continued legacy goal: live worker job, no recorded label.
        (goal,) = engine.goals.active_goals_for_stream(ROOM)
        if unclassified:
            async with engine.store.transaction() as conn:
                await conn.execute(
                    "UPDATE goals SET label_json = NULL WHERE goal_id = ?", (str(goal.goal_id),)
                )
            engine.goals._goals[goal.goal_id] = goal.model_copy(update={"label": None})
            engine.goals._goal_labels.pop(goal.goal_id, None)

    await rig.run(while_paused=_strip_label)
    replies = [a for a in rig.emitted if a.text == "Here it is."]
    assert len(replies) == 1 and replies[0].label is not None
    assert replies[0].label.context_tainted is unclassified
