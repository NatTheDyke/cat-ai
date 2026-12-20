"""
C12: the retention sweep split into planning and application (docs/phase2_runtime_refactor_plan.md
C12, exit criteria). Checks storage contents, not only counts, and again after a restart.

Scenario (all rows in one stream, sweep two days after T0):

- root A: Hank's (HOUSEHOLD) turn, expired. An approved LTM belief derives from it and survives
  under Hank's 365-day cap, so the root leaves a content-free source anchor and the belief's
  expiry is tightened to the cap.
- root B: Gus's (GUEST) turn, expired. A goal Olive (OWNER) holds derives from it and is redacted
  in place, since Olive's reminder still refers to it by goal id.
- a derived belief with both roots as parents (overlapping roots), wiped once.
- an orphan source anchor from earlier, removed.
- Olive's unexpired turn, untouched.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.retention_sweep import (
    RetentionSweepApplier,
    RetentionSweepPlanner,
    SweepTransaction,
)
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import to_utc_iso
from test_c0_sweep_characterization import PERSONS, SWEEP_AT, T0, _Fixture

pytestmark = pytest.mark.asyncio

ROOT_A, ROOT_B, CONTROL = "ev_root_a", "ev_root_b", "ev_control"
LTM, SHARED, ORPHAN = "bel_ltm", "bel_shared", "anc_orphan"
NOOP = PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)


class _Scenario:
    def __init__(self, store: SqliteCognitiveStore) -> None:
        self.store = store
        self.evicted: list[set[str]] = []
        self.suppressed: list[set[str]] = []
        self.resynced: list[set[str]] = []
        self.privacy = self.manager()
        self.goal_id = ""

    def manager(self) -> PrivacyManager:
        def _evict(ids: set[str]) -> None:
            self.evicted.append(set(ids))
            self.suppressed.append(set(privacy._retention_anchor_fence_suppress))

        async def _resync(ids: set[str]) -> None:
            self.resynced.append(set(ids))

        privacy = PrivacyManager(
            self.store,
            security_cfg=load_config("config").security,
            on_retention_ram_evict=_evict,
            on_retention_goals_changed=_resync,
        )
        return privacy

    async def build(self) -> None:
        store = self.store
        for pid, tier in PERSONS.items():
            await store.upsert_person(person_id=pid, display_name=pid, permission_tier=tier)
        fx = _Fixture(store)
        expired = T0 + timedelta(days=1)
        await fx.stm("root_a", speaker="hank", expires=expired)
        await fx.stm("root_b", speaker="gus", expires=expired)
        await fx.stm("control", speaker="olive", expires=T0 + timedelta(days=30))
        await store.upsert_belief_assertion(
            assertion_id=LTM,
            subject_key="hank",
            predicate="likes",
            object_value="LTM_tea",
            retention_class="approved_ltm",
            source_event_time=T0,
            recorded_at=T0,
        )
        await store.upsert_belief_assertion(
            assertion_id=SHARED,
            subject_key="room",
            predicate="mood",
            object_value="DERIVED_shared",
            retention_class="derived",
            source_event_time=T0,
            recorded_at=T0,
        )
        await fx.edge(ROOT_A, "short_term_event", LTM, "belief_assertion")
        await fx.edge(ROOT_A, "short_term_event", SHARED, "belief_assertion")
        await fx.edge(ROOT_B, "short_term_event", SHARED, "belief_assertion")
        goal = await fx.goal("redact", "olive", parent=ROOT_B)
        self.goal_id = str(goal.goal_id)
        await fx.reminder("keep", "olive", goal=goal)
        await store.upsert_source_anchor(
            source_id=ORPHAN,
            author_person_id="hank",
            visibility_scope="household",
            created_at=T0,
        )


async def _dump(store: SqliteCognitiveStore) -> dict[str, list[tuple[Any, ...]]]:
    out: dict[str, list[tuple[Any, ...]]] = {}
    async with store.read_conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
    ) as cur:
        tables = [(r[0], r[1] or "") for r in await cur.fetchall()]
    for name, sql in tables:
        if name.endswith(("_fts_data", "_fts_idx", "_fts_docsize", "_fts_config")):
            continue  # FTS5's own index state, which reopening the store may rewrite
        if sql.upper().startswith("CREATE VIRTUAL") and "fts5" not in sql:
            continue  # vec0's shadow tables hold the vectors
        async with store.read_conn.execute(f'SELECT * FROM "{name}"') as cur:
            out[name] = sorted((tuple(r) for r in await cur.fetchall()), key=repr)
    return out


async def _rows(store: SqliteCognitiveStore, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    async with store.read_conn.execute(sql, params) as cur:
        return sorted(tuple(r) for r in await cur.fetchall())


async def _assert_swept(store: SqliteCognitiveStore, goal_id: str) -> None:
    """The scenario's committed outcome, read back from storage."""
    assert await _rows(
        store, "SELECT event_id, raw_content, tombstoned_at IS NOT NULL FROM short_term_events"
    ) == [(CONTROL, "STM_control", 0), (ROOT_A, "", 1), (ROOT_B, "", 1)]
    assert await _rows(store, "SELECT event_id FROM short_term_events_fts") == [(CONTROL,)]
    assert await _rows(
        store,
        "SELECT assertion_id, object_value, content_expires_at, tombstoned_at IS NOT NULL "
        "FROM belief_assertions",
    ) == [
        (LTM, "LTM_tea", to_utc_iso(T0 + timedelta(days=365)), 0),  # tightened to Hank's cap
        (SHARED, "", None, 1),
    ]
    # Root A survives only as a content-free anchor of the surviving belief; the orphan is gone.
    assert await _rows(
        store, "SELECT source_id, author_person_id, retention_class FROM source_anchors"
    ) == [(ROOT_A, "hank", "approved_ltm")]
    assert await _rows(
        store, "SELECT parent_id, parent_kind, child_id, child_kind FROM derivation_edges"
    ) == [(ROOT_A, "source_anchor", LTM, "belief_assertion")]
    # The goal is redacted in place, not wiped, and keeps no lineage to root B.
    assert await _rows(
        store, "SELECT goal_id, status, summary, goal_version, tombstoned_at IS NOT NULL FROM goals"
    ) == [(goal_id, "active", "", 2, 0)]
    assert await _rows(store, "SELECT reminder_id, text, tombstoned_at FROM reminders") == [
        ("rem_keep", "R_keep", None)
    ]


async def test_sweep_outcome_is_stored_and_survives_restart(tmp_path: Path) -> None:
    db = tmp_path / "c12.db"
    async with SqliteCognitiveStore(db) as store:
        sc = _Scenario(store)
        await sc.build()
        rep = await sc.privacy.sweep_expired_retention(now=SWEEP_AT)
        assert sorted(rep.root_event_ids) == [ROOT_A, ROOT_B]
        assert (rep.stm_purged, rep.fts_deleted, rep.beliefs_purged, rep.goals_purged) == (2, 2, 1, 0)
        assert (rep.goals_redacted, rep.anchors_removed, rep.wal_truncated) == (1, 1, True)
        await _assert_swept(store, sc.goal_id)

        # Fences: wiped IDs and the removed orphan, never the surviving anchor.
        for rid in (ROOT_B, SHARED, ORPHAN):
            assert sc.privacy.is_fenced(rid)
        assert not sc.privacy.is_fenced(ROOT_A) and not sc.privacy.is_fenced(LTM)
        assert sc.privacy._fence_claims == {}
        # RAM eviction covers the same IDs, with the surviving anchor suppressed from the fence.
        assert sc.evicted == [{ROOT_A, ROOT_B, SHARED, ORPHAN}]
        assert sc.suppressed == [{ROOT_A}]
        assert sc.resynced == [{sc.goal_id}]
        # An in-flight writer cannot re-attach to a wiped root after the commit.
        assert not await store.add_derivation_edge(
            parent_id=ROOT_B, parent_kind="short_term_event", child_id=LTM,
            child_kind="belief_assertion", now=SWEEP_AT,
        )
        committed = await _dump(store)

    async with SqliteCognitiveStore(db) as store:
        assert await _dump(store) == committed
        await _assert_swept(store, sc.goal_id)
        # A duplicate sweep, after restart, finds nothing left to do.
        again = _Scenario(store)
        assert await again.privacy.sweep_expired_retention(now=SWEEP_AT) == NOOP
        assert await _dump(store) == committed
        assert again.evicted == [] and again.resynced == []


async def test_noop_sweep_leaves_storage_fence_and_ram_untouched(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "c12_noop.db") as store:
        sc = _Scenario(store)
        await sc.build()
        await store.add_derivation_edge(  # the orphan anchor is in use: nothing to collect
            parent_id=ORPHAN, parent_kind="source_anchor", child_id=LTM,
            child_kind="belief_assertion", now=T0,
        )
        before = await _dump(store)
        assert await sc.privacy.sweep_expired_retention(now=T0) == NOOP
        assert await _dump(store) == before
        assert sc.privacy._purge_fence == set() and sc.privacy._fence_claims == {}
        assert sc.evicted == [] and sc.resynced == []


async def test_planning_only_reads_and_carries_no_content(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "c12_plan.db") as store:
        sc = _Scenario(store)
        await sc.build()
        before = await _dump(store)
        planner = RetentionSweepPlanner(
            select_ids=PrivacyManager._select_ids,
            collect_descendants=store.collect_descendants,
            compute_ltm_retention_expiry=sc.privacy.compute_ltm_retention_expiry,
        )
        async with store.transaction() as conn:
            changes = conn.total_changes
            tx = SweepTransaction(conn)
            roots = await planner.collect_roots(conn, now_iso=to_utc_iso(SWEEP_AT))
            assert not roots.is_empty()
            plan = await planner.plan(
                conn, roots, tx=tx, now_dt=SWEEP_AT, now_iso=to_utc_iso(SWEEP_AT)
            )
            assert conn.total_changes == changes  # planning wrote nothing
            tx.close()
        assert await _dump(store) == before
        # The in-plan writes are recorded for apply, as IDs and dispositions.
        assert plan.ltm_expiry_tightenings == (
            ("belief_assertions", "assertion_id", LTM, to_utc_iso(T0 + timedelta(days=365))),
        )
        assert set(plan.anchors_needed) == {ROOT_A} and plan.surviving_anchor_ids == {ROOT_A}
        assert plan.wipe_stm_ids == {ROOT_A, ROOT_B} and plan.wipe_belief_ids == {SHARED}
        assert plan.redact_goal_ids == {sc.goal_id} and plan.wipe_goal_ids == set()
        assert plan.all_wiped == {ROOT_A, ROOT_B, SHARED}
        for content in ("STM_", "LTM_tea", "DERIVED_shared", "G_redact", "R_keep"):
            assert content not in repr(plan)


async def test_a_plan_applies_once_and_only_inside_its_transaction(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "c12_tx.db") as store:
        sc = _Scenario(store)
        await sc.build()
        before = await _dump(store)
        planner = RetentionSweepPlanner(
            select_ids=PrivacyManager._select_ids,
            collect_descendants=store.collect_descendants,
            compute_ltm_retention_expiry=sc.privacy.compute_ltm_retention_expiry,
        )
        applier = RetentionSweepApplier(
            select_ids=PrivacyManager._select_ids,
            wipe=PrivacyManager._wipe,
            upsert_source_anchor=store._upsert_source_anchor_in_tx,
            gc_orphan_source_anchors=store._gc_orphan_source_anchors_in_tx,
        )
        now_iso = to_utc_iso(SWEEP_AT)
        async with store.transaction() as conn:
            tx = SweepTransaction(conn)
            roots = await planner.collect_roots(conn, now_iso=now_iso)
            plan = await planner.plan(conn, roots, tx=tx, now_dt=SWEEP_AT, now_iso=now_iso)
            tx.close()
        # A later transaction on the same connection cannot apply it.
        with pytest.raises(RuntimeError, match="outside the transaction"):
            async with store.transaction() as conn:
                await applier.apply(conn, plan)
        assert await _dump(store) == before

        async with store.transaction() as conn:
            tx = SweepTransaction(conn)
            roots = await planner.collect_roots(conn, now_iso=now_iso)
            plan = await planner.plan(conn, roots, tx=tx, now_dt=SWEEP_AT, now_iso=now_iso)
            await applier.apply(conn, plan)
            with pytest.raises(RuntimeError, match="already applied"):
                await applier.apply(conn, plan)
            tx.close()
        await _assert_swept(store, sc.goal_id)


@pytest.mark.parametrize("stage", ["planning", "apply"])
async def test_rollback_before_and_after_fence_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """
    A failure while planning (before the sweep fences anything) or while applying (after it
    fenced the plan) rolls the whole sweep back: storage, restart, fence, claims and RAM. A fence
    another flow installed earlier is kept.
    """
    db = tmp_path / f"c12_rollback_{stage}.db"
    async with SqliteCognitiveStore(db) as store:
        sc = _Scenario(store)
        await sc.build()
        sc.privacy.add_to_purge_fence({ROOT_B})  # a committed purge's fence, from earlier
        before = await _dump(store)
        seen_fence: list[set[str]] = []
        if stage == "planning":
            orig_collect = store.collect_descendants

            async def _failing_collect(root_ids: list[str]) -> dict[str, set[str]]:
                if set(root_ids) & {ROOT_A}:
                    seen_fence.append(set(sc.privacy._purge_fence))
                    raise RuntimeError("injected planning failure")
                return await orig_collect(root_ids)

            monkeypatch.setattr(store, "collect_descendants", _failing_collect)
        else:
            orig_wipe = PrivacyManager._wipe
            calls = 0

            async def _failing_wipe(conn: Any, sql: str, ids: set[str], extra: list[str]) -> int:
                nonlocal calls
                calls += 1
                if calls == 3:  # after the STM and FTS wipes
                    seen_fence.append(set(sc.privacy._purge_fence))
                    raise RuntimeError("injected apply failure")
                return await orig_wipe(conn, sql, ids, extra)

            monkeypatch.setattr(PrivacyManager, "_wipe", staticmethod(_failing_wipe))

        with pytest.raises(RuntimeError, match=f"injected {stage} failure"):
            await sc.privacy.sweep_expired_retention(now=SWEEP_AT)
        # The fault hit before, or after, the sweep fenced its plan.
        assert seen_fence == ([{ROOT_B}] if stage == "planning" else [{ROOT_B, SHARED}])
        assert await _dump(store) == before
        assert sc.privacy._purge_fence == {ROOT_B} and sc.privacy._fence_claims == {}
        assert sc.evicted == [] and sc.resynced == []

    async with SqliteCognitiveStore(db) as store:
        assert await _dump(store) == before


async def test_sweep_reports_an_incomplete_checkpoint_while_a_reader_holds_the_wal(
    tmp_path: Path,
) -> None:
    db = tmp_path / "c12_wal.db"
    async with SqliteCognitiveStore(db) as store:
        sc = _Scenario(store)
        await sc.build()
        reader = sqlite3.connect(str(db), isolation_level=None)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM short_term_events").fetchone()  # holds a snapshot
            # Each checkpoint attempt would wait out the store's busy timeout: shorten it.
            await store.conn.execute("PRAGMA busy_timeout = 20")
            rep = await sc.privacy.sweep_expired_retention(now=SWEEP_AT)
            assert (rep.wal_truncated, rep.incomplete_checkpoint) == (False, True)
            # The reader's snapshot predates the sweep; the sweep itself is committed.
            assert reader.execute(
                "SELECT raw_content FROM short_term_events WHERE event_id = ?", (ROOT_B,)
            ).fetchone() == ("STM_root_b",)
            await _assert_swept(store, sc.goal_id)
        finally:
            reader.execute("ROLLBACK")
            reader.close()
        assert await store.checkpoint_wal_truncate()
    async with SqliteCognitiveStore(db) as store:
        await _assert_swept(store, sc.goal_id)


async def test_concurrent_sweeps_apply_once(tmp_path: Path) -> None:
    """Two sweeps racing: the store's write lock serializes them and the second finds nothing."""
    async with SqliteCognitiveStore(tmp_path / "c12_dup.db") as store:
        sc = _Scenario(store)
        await sc.build()
        first, second = await asyncio.gather(
            sc.privacy.sweep_expired_retention(now=SWEEP_AT),
            sc.privacy.sweep_expired_retention(now=SWEEP_AT),
        )
        reports = sorted([first, second], key=lambda r: r.stm_purged)
        assert reports[0] == NOOP and reports[1].stm_purged == 2
        await _assert_swept(store, sc.goal_id)
        assert len(sc.evicted) == 1 and sc.privacy._fence_claims == {}


async def test_lineage_survives_an_expiring_efference_copy(tmp_path: Path) -> None:
    """
    An approved belief derived from Olive's turn through an expiring efference copy keeps a
    direct edge to her turn once the copy is wiped. The copy's own edges go.
    """
    db = tmp_path / "c12_direct_edge.db"
    async with SqliteCognitiveStore(db) as store:
        for pid, tier in PERSONS.items():
            await store.upsert_person(person_id=pid, display_name=pid, permission_tier=tier)
        fx = _Fixture(store)
        await fx.stm("olive_turn", speaker="olive", expires=None)
        await fx.stm("echo", speaker="self", expires=T0 + timedelta(days=1), efference=True)
        await store.upsert_belief_assertion(
            assertion_id="bel_via_echo",
            subject_key="olive",
            predicate="plans",
            object_value="LTM_trip",
            retention_class="approved_ltm",
            source_event_time=T0,
            recorded_at=T0,
        )
        await fx.edge("ev_olive_turn", "short_term_event", "ev_echo", "short_term_event")
        await fx.edge("ev_echo", "short_term_event", "bel_via_echo", "belief_assertion")
        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        rep = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert rep.root_event_ids == ("ev_echo",) and rep.beliefs_purged == 0
    async with SqliteCognitiveStore(db) as store:
        assert await _rows(
            store, "SELECT parent_id, parent_kind, child_id, child_kind FROM derivation_edges"
        ) == [("ev_olive_turn", "short_term_event", "bel_via_echo", "belief_assertion")]
        assert await _rows(
            store, "SELECT assertion_id, object_value, tombstoned_at FROM belief_assertions"
        ) == [("bel_via_echo", "LTM_trip", None)]
        assert await _rows(
            store, "SELECT event_id, raw_content FROM short_term_events"
        ) == [("ev_echo", ""), ("ev_olive_turn", "STM_olive_turn")]


async def test_orphan_anchor_cleanup_when_nothing_expired(tmp_path: Path) -> None:
    """With no expired roots the sweep still removes an orphan anchor, and reports it."""
    db = tmp_path / "c12_orphan.db"
    async with SqliteCognitiveStore(db) as store:
        sc = _Scenario(store)
        await sc.build()
        rep = await sc.privacy.sweep_expired_retention(now=T0)
        assert rep.root_event_ids == () and rep.stm_purged == 0
        assert (rep.anchors_removed, rep.wal_truncated) == (1, True)
        assert sc.privacy.is_fenced(ORPHAN) and sc.privacy._fence_claims == {}
        assert sc.evicted == [{ORPHAN}] and sc.resynced == []
    async with SqliteCognitiveStore(db) as store:
        assert await _rows(store, "SELECT source_id FROM source_anchors") == []
        assert len(await _rows(store, "SELECT event_id FROM short_term_events_fts")) == 3
