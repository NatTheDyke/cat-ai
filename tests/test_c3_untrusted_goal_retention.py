"""
C3 (H1-P3 remediations 2-3): untrusted-derived goals in the retention sweep
(docs/phase2_runtime_refactor_plan.md C3; OUTSTANDING_ISSUES.md §2.1).

A goal descending from an expiring untrusted, tainted or guest root is wiped by the sweep even
when its owner holds a protected tier. It is kept as a redacted stub (summary, preapproved
actions and grants removed, untrusted lineage severed, version bumped) only while an independent
clean commitment still refers to it. A live `awaiting_confirmation` goal left without
confirmations is cancelled. RAM follows the committed sweep. Clean controls are untouched.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas import ActionRecord, ActionState, PendingConfirmation
from cat_ai.schemas.common import to_utc_iso, utc_now
from test_c0_sweep_characterization import PERSONS, SWEEP_AT, T0, _Fixture, _snapshot
from test_phase2_acceptance import (
    _live_db_wal_shm_bytes,
    _percept,
    _SlotRoutedMockHarness,
    _stage2,
)

pytestmark = pytest.mark.asyncio

ROOM = "room:c3"
BELIEF_ID = "bel_c3_untrusted"


def _recall_harness(canary: str) -> _SlotRoutedMockHarness:
    """Alice (verified OWNER) asks a question; the reply's goal echoes a recalled untrusted belief."""
    return _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Ferry plan", memory_queries=["ferry"])}],
        slot1=[
            {
                "assert_prompt_contains": canary,  # precondition: the belief was recalled
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Which day?",
                    "goal_op": "create",
                    "goal_summary": f"Plan around {canary}",
                },
            }
        ],
    )


async def _create_untrusted_goal(engine: CognitiveEngine, t0: datetime, canary: str) -> UUID:
    engine.configure_stream(ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",))
    await engine.store.upsert_belief_assertion(
        assertion_id=BELIEF_ID,
        subject_key="ferry",
        predicate="schedule",
        object_value=f"ferry departs hourly {canary}",
        provenance="external_untrusted",
        visibility_scope="household",
        content_expires_at=t0 + timedelta(days=1),
        source_event_time=t0 - timedelta(minutes=1),
        recorded_at=t0 - timedelta(minutes=1),
        context_tainted=True,
    )
    await engine.handle_percept(
        _percept("alice", "@cat plan my ferry trip", stream_id=ROOM, mention=True, timestamp=t0)
    )
    await engine.wait_idle()
    (goal,) = engine.goals.active_goals_for_stream(ROOM)
    assert goal.owner_person_id == "alice"  # a protected owner: the tier no longer exempts it
    assert goal.label is not None and goal.label.context_tainted
    return goal.goal_id


async def _count(store: SqliteCognitiveStore, sql: str, params: tuple[Any, ...] = ()) -> int:
    async with store.read_conn.execute(sql, params) as cur:
        return int((await cur.fetchone())[0])


async def _orphan_anchors(store: SqliteCognitiveStore) -> int:
    return await _count(
        store,
        "SELECT COUNT(*) FROM source_anchors a WHERE NOT EXISTS "
        "(SELECT 1 FROM derivation_edges e WHERE e.parent_id = a.source_id)",
    )


def _assert_no_canary_bytes(db_path: Path, canary: str) -> None:
    for blob in _live_db_wal_shm_bytes(db_path):
        assert canary.encode() not in blob


async def test_untrusted_goal_wiped_when_swept_after_restart(tmp_path: Path) -> None:
    """D3 after restart: the reloaded goal keeps its label, then the sweep wipes it and RAM."""
    canary = "CANARY_C3_RESTART"
    t0 = utc_now() - timedelta(minutes=5)
    db_path = tmp_path / "c3_restart.db"
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_recall_harness(canary).client
    ) as engine_a:
        goal_id = await _create_untrusted_goal(engine_a, t0, canary)

    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine_b:
        (reloaded,) = engine_b.goals.active_goals_for_stream(ROOM)  # not yet expired at start
        assert reloaded.goal_id == goal_id
        assert reloaded.label is not None and reloaded.label.context_tainted

        rep = await engine_b.privacy.sweep_expired_retention(now=t0 + timedelta(days=2))
        assert (rep.goals_purged, rep.goals_redacted, rep.wal_truncated) == (1, 0, True)
        assert not engine_b.goals.active_goals_for_stream(ROOM)
        assert engine_b.goals.get_goal(goal_id) is None
        assert await _count(
            engine_b.store, "SELECT COUNT(*) FROM goals WHERE summary LIKE ?", (f"%{canary}%",)
        ) == 0
        assert await _orphan_anchors(engine_b.store) == 0
        _assert_no_canary_bytes(db_path, canary)

    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine_c:
        assert not engine_c.goals.active_goals_for_stream(ROOM)


async def test_untrusted_goal_with_independent_reminder_is_redacted(tmp_path: Path) -> None:
    canary = "CANARY_C3_REDACT"
    t0 = utc_now() - timedelta(minutes=5)
    db_path = tmp_path / "c3_redact.db"
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_recall_harness(canary).client
    ) as engine:
        goal_id = await _create_untrusted_goal(engine, t0, canary)
        store = engine.store
        # An independent clean commitment on the goal (no lineage to the belief).
        assert await store.upsert_reminder(
            StoredReminder(
                reminder_id="rem_c3_clean",
                goal_id=str(goal_id),
                source_event_id=None,
                owner_person_id="alice",
                stream_id=ROOM,
                visibility_scope="household",
                text="R_C3_CLEAN",
                due_at_utc=to_utc_iso(t0 + timedelta(days=9)),
                due_at_label="later",
                status="pending",
                created_at=to_utc_iso(t0),
            )
        )
        # A grant frozen from the goal, carrying the untrusted text in its arguments.
        conn = store._conn
        assert conn is not None
        await conn.execute(
            """
            INSERT INTO preapproved_grants (
                grant_id, goal_id, goal_version, toolset, tool_name, target_resource,
                canonical_args_json, authorized_by_person_id, remaining_uses, authorized_at
            ) VALUES (?, ?, 1, 'personal', 'personal.create_reminder', NULL, ?,
                      'alice', 1, ?)
            """,
            (str(uuid4()), str(goal_id), f'{{"text": "{canary}"}}', to_utc_iso(t0)),
        )
        await conn.commit()
        stale = engine.goals.get_goal(goal_id)
        assert stale is not None and canary in stale.summary

        rep = await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=2))
        assert (rep.goals_purged, rep.goals_redacted) == (0, 1)

        stored = await store.get_goal(goal_id)
        assert stored is not None
        assert (stored.summary, stored.status) == ("", "active")
        assert stored.goal_version == stale.goal_version + 1
        assert stored.label is not None and stored.label.context_tainted  # still fails closed
        assert BELIEF_ID not in stored.label.source_ids
        ram = engine.goals.get_goal(goal_id)
        assert ram is not None
        assert (ram.summary, ram.goal_version) == ("", stored.goal_version)
        assert await _count(
            store,
            "SELECT COUNT(*) FROM derivation_edges WHERE parent_id = ? AND child_id = ?",
            (BELIEF_ID, str(goal_id)),
        ) == 0
        assert await _count(
            store, "SELECT COUNT(*) FROM preapproved_grants WHERE goal_id = ?", (str(goal_id),)
        ) == 0
        reminders = await store.list_reminders(owner_person_id="alice")
        assert [r.text for r in reminders if r.reminder_id == "rem_c3_clean"] == ["R_C3_CLEAN"]
        assert await _orphan_anchors(store) == 0
        _assert_no_canary_bytes(db_path, canary)

        # A late writer holding the pre-sweep copy cannot CAS the summary back.
        assert not await store.upsert_goal_cas(stale, expected_version=stale.goal_version)
        after = await store.get_goal(goal_id)
        assert after is not None and after.summary == ""
        _assert_no_canary_bytes(db_path, canary)

        # The redacted goal is still a working goal for its owner.
        done = await engine.goals.update_status(goal_id, "completed", now=t0 + timedelta(days=2))
        assert done is not None
        final = await store.get_goal(goal_id)
        assert final is not None and final.status == "completed"


async def test_orphaned_awaiting_confirmation_goal_is_cancelled(tmp_path: Path) -> None:
    now = utc_now()
    async with CognitiveEngine(
        db_path=tmp_path / "c3_orphan.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        waiting: dict[str, int] = {}
        for name, conf_ttls in (("orphaned", (1,)), ("still_waiting", (1, 48))):
            goal = await engine.goals.create_goal(
                stream_id=ROOM,
                owner_person_id="alice",
                visibility_scope="household",
                summary=f"C3 {name}",
                now=now,
            )
            for i, ttl_h in enumerate(conf_ttls):
                action = ActionRecord(
                    idempotency_key=f"key_{name}_{i}",
                    goal_id=goal.goal_id,
                    goal_version=goal.goal_version,
                    toolset="home",
                    tool_name="home.toggle_light",
                    target_resource="home.light:kitchen",
                    arguments={"on": True},
                    state=ActionState.PROPOSED,
                    created_at=now,
                    updated_at=now,
                )
                assert await engine.store.upsert_action_record(action)
                assert await engine.store.upsert_pending_confirmation(
                    PendingConfirmation(
                        action_id=action.action_id,
                        goal_id=goal.goal_id,
                        goal_version=goal.goal_version,
                        stream_id=ROOM,
                        toolset="home",
                        tool_name="home.toggle_light",
                        arguments={"on": True},
                        action_summary=f"C_{name}_{i}",
                        required_approver_ids=("alice",),
                        reason="tainted_write",
                        created_at=now,
                        expires_at=now + timedelta(hours=ttl_h),
                    )
                )
            updated = await engine.goals.update_status(
                goal.goal_id, "awaiting_confirmation", now=now
            )
            assert updated is not None
            waiting[name] = updated.goal_version
        ids = {g.summary: g.goal_id for g in engine.goals.active_goals_for_stream(ROOM)}

        rep = await engine.privacy.sweep_expired_retention(now=now + timedelta(hours=2))
        assert (rep.confirmations_deleted, rep.goals_reconciled) == (2, 1)

        orphaned = await engine.store.get_goal(ids["C3 orphaned"])
        assert orphaned is not None
        assert (orphaned.status, orphaned.goal_version) == ("cancelled", waiting["orphaned"] + 1)
        assert orphaned.summary == "C3 orphaned"  # clean content is not redacted
        kept = await engine.store.get_goal(ids["C3 still_waiting"])
        assert kept is not None
        assert (kept.status, kept.goal_version) == (
            "awaiting_confirmation",
            waiting["still_waiting"],
        )
        assert [g.summary for g in engine.goals.active_goals_for_stream(ROOM)] == [
            "C3 still_waiting"
        ]


async def _status_and_version(store: SqliteCognitiveStore, goal_id: UUID) -> tuple[str, int]:
    goal = await store.get_goal(goal_id)
    assert goal is not None
    return goal.status, goal.goal_version


async def test_controls_survive_and_failed_sweep_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "c3_controls.db"
    security = load_config("config").security
    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=security)
        for pid, tier in PERSONS.items():
            await store.upsert_person(person_id=pid, display_name=pid, permission_tier=tier)
        fx = _Fixture(store)
        guest_root = await fx.stm("guest_root", speaker="gus", expires=T0 + timedelta(days=1))
        owner_root = await fx.stm("owner_root", speaker="olive", expires=T0 + timedelta(days=1))
        # Control: a clean owner goal derived from an expiring OWNER turn.
        clean = await fx.goal("clean_owner", "olive", parent=owner_root)
        # Control: a clean owner goal that is the parent (not a descendant) of an expiring
        # untrusted worker result.
        worker_parent = await fx.goal("worker_parent", "olive", parent=None)
        result = await fx.stm("worker_result", speaker="gus", expires=T0 + timedelta(days=1))
        await fx.edge(str(worker_parent.goal_id), "goal", result, "short_term_event")
        # Untrusted-derived owner goal awaiting a worker, with an independent reminder.
        tainted = await fx.goal("tainted_owner", "olive", parent=guest_root)
        await fx.reminder("independent", "olive", goal=tainted)
        conn = store._conn
        assert conn is not None
        await conn.execute(
            "UPDATE goals SET status = 'awaiting_worker' WHERE goal_id = ?",
            (str(tainted.goal_id),),
        )
        grant_ids = {"clean": str(uuid4()), "tainted": str(uuid4())}
        for gid, grant in (
            (clean.goal_id, grant_ids["clean"]),
            (tainted.goal_id, grant_ids["tainted"]),
        ):
            await conn.execute(
                """
                INSERT INTO preapproved_grants (
                    grant_id, goal_id, goal_version, toolset, tool_name, target_resource,
                    canonical_args_json, authorized_by_person_id, remaining_uses, authorized_at
                ) VALUES (?, ?, 1, 'home', 'home.toggle_light', NULL, '{}', 'olive', 1, ?)
                """,
                (grant, str(gid), to_utc_iso(T0)),
            )
        await conn.commit()

        # Rollback: a failure late in the sweep's transaction leaves nothing changed.
        before = await _snapshot(fx)
        versions_before = await _status_and_version(store, tainted.goal_id)

        async def _fail(*_args: Any, **_kwargs: Any) -> tuple[int, int]:
            raise RuntimeError("injected sweep failure")

        monkeypatch.setattr(store, "_gc_orphan_source_anchors_in_tx", _fail)
        with pytest.raises(RuntimeError, match="injected"):
            await privacy.sweep_expired_retention(now=SWEEP_AT)
        monkeypatch.undo()
        assert await _snapshot(fx) == before
        assert await _status_and_version(store, tainted.goal_id) == versions_before
        assert not privacy.is_fenced(guest_root)

        rep = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert (rep.goals_purged, rep.goals_redacted) == (0, 1)

        goals = {row[0]: row[1:] for row in (await _snapshot(fx))["goals"]}
        assert goals["clean_owner"] == ("active", "G_clean_owner", 0)
        assert goals["worker_parent"] == ("active", "G_worker_parent", 0)
        # Redacted, and released from awaiting_worker by the version bump.
        assert goals["tainted_owner"] == ("active", "", 0)
        assert await _status_and_version(store, tainted.goal_id) == ("active", 2)
        for kind, expected in (("clean", 1), ("tainted", 0)):
            assert await _count(
                store,
                "SELECT COUNT(*) FROM preapproved_grants WHERE grant_id = ?",
                (grant_ids[kind],),
            ) == expected
        reminders = {row[0]: row[1:] for row in (await _snapshot(fx))["reminders"]}
        assert reminders["rem_independent"] == ("R_independent", "pending", 0)
        # Anchors: the clean owner turn keeps an authorized indefinite anchor for its goal; the
        # guest turn gets none for the redacted goal, and no anchor is left orphaned.
        async with store.read_conn.execute(
            "SELECT source_id, content_expires_at FROM source_anchors"
        ) as cur:
            anchors = {str(r[0]): r[1] for r in await cur.fetchall()}
        assert anchors == {owner_root: None}
        assert await _count(
            store,
            "SELECT COUNT(*) FROM derivation_edges WHERE parent_id = ? AND child_id = ?",
            (owner_root, str(clean.goal_id)),
        ) == 1
        assert await _orphan_anchors(store) == 0
        after = await _snapshot(fx)

    # Reopen: the result is durable and a second sweep finds nothing more to do.
    async with SqliteCognitiveStore(db_path) as store2:
        privacy2 = PrivacyManager(store2, security_cfg=security)
        fx2 = _Fixture(store2)
        fx2.names = fx.names
        assert await _snapshot(fx2) == after
        again = await privacy2.sweep_expired_retention(now=SWEEP_AT)
        assert (again.goals_purged, again.goals_redacted, again.goals_reconciled) == (0, 0, 0)
        assert await _snapshot(fx2) == after
