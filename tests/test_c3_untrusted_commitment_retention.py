"""
C3 follow-up: untrusted-derived reminders and watch items, and the v5 legacy cleanup
(docs/phase2_runtime_refactor_plan.md, C3 close-out; decided by the architect after C5).

1. A reminder or watch item derived from expiring untrusted, tainted or guest material is wiped
   by the retention sweep whoever owns it: by derivation edge (directly, through an efference
   copy or through a goal) or by `source_event_id`. No anchor is minted for that material, and
   an untrusted-derived reminder never keeps a goal alive as a redacted stub.
2. Databases swept before the fix may hold leftovers: commitments kept alive by an indefinite
   anchor of an untrusted root. The v5 migration marks those anchors expired, once, and the
   next sweep processes them through the expired-anchor path. Anchors of protected authors,
   of `self` and with their own expiry are untouched.
"""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SCHEMA_VERSION, SqliteCognitiveStore
from cat_ai.schemas.common import to_utc_iso, utc_now
from test_c0_sweep_characterization import PERSONS, SWEEP_AT, T0, _Fixture

pytestmark = pytest.mark.asyncio


async def _rows(store: SqliteCognitiveStore, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    conn = store._conn
    assert conn is not None
    return list(await conn.execute_fetchall(sql, params))


async def _alive(store: SqliteCognitiveStore, table: str, pk: str, rid: str) -> bool:
    rows = await _rows(store, f"SELECT tombstoned_at FROM {table} WHERE {pk} = ?", (rid,))
    return bool(rows) and rows[0][0] is None


async def _seed_persons(store: SqliteCognitiveStore) -> None:
    for pid, tier in PERSONS.items():
        await store.upsert_person(person_id=pid, display_name=pid, permission_tier=tier)


async def test_untrusted_derived_reminders_and_watches_are_swept(tmp_path: Path) -> None:
    evicted: list[set[str]] = []
    async with SqliteCognitiveStore(tmp_path / "c3f.db") as store:
        privacy = PrivacyManager(
            store,
            security_cfg=load_config("config").security,
            on_retention_ram_evict=evicted.append,
        )
        await _seed_persons(store)
        fx = _Fixture(store)
        expiry = T0 + timedelta(days=1)
        root = await fx.stm("guest_root", speaker="gus", expires=expiry)
        trusted = await fx.stm("owner_root", speaker="olive", expires=expiry)

        # Untrusted-derived, protected owners: by edge, through an efference copy, by
        # source_event_id, and through an untrusted-derived goal.
        await fx.reminder("edge", "olive")
        await fx.edge(root, "short_term_event", "rem_edge", "reminder")
        hop = await fx.stm("hop_eff", speaker="self", expires=None, efference=True)
        await fx.edge(root, "short_term_event", hop, "short_term_event")
        await fx.reminder("two_hop", "hank")
        await fx.edge(hop, "short_term_event", "rem_two_hop", "reminder")
        await fx.watch("src_owner", "olive", source_event=root)
        await fx.reminder("src_household", "hank", source_event=root)
        owner_goal = await fx.goal("owner_goal", "olive", parent=root)
        await fx.reminder("via_goal", "olive", goal=owner_goal)
        await fx.edge(str(owner_goal.goal_id), "goal", "rem_via_goal", "reminder")
        # Attached to its goal by id and to the root only by source_event_id (no edge): it is
        # decided before the goal, so it cannot keep the goal as a redacted stub.
        fk_goal = await fx.goal("fk_goal", "olive", parent=root)
        await fx.reminder("fk_on_goal", "olive", goal=fk_goal, source_event=root)

        # Controls: derived from an expiring OWNER root (anchored, source cleared), and unlinked.
        await fx.reminder("trusted_src", "olive", source_event=trusted)
        await fx.watch("unlinked", "olive")

        watch_ids = {
            name: str(wid)
            for wid, name in (
                (row[0], fx.names.get(str(row[0])))
                for row in await _rows(store, "SELECT watch_id FROM watch_items")
            )
        }

        rep = await privacy.sweep_expired_retention(now=SWEEP_AT)
        for rid in (
            "rem_edge",
            "rem_two_hop",
            "rem_src_household",
            "rem_via_goal",
            "rem_fk_on_goal",
        ):
            assert not await _alive(store, "reminders", "reminder_id", rid), rid
            assert rid in evicted[-1], rid
        assert not await _alive(store, "watch_items", "watch_id", watch_ids["src_owner"])
        assert watch_ids["src_owner"] in evicted[-1]
        # The goal's only reminder is untrusted-derived, so nothing independent keeps it.
        assert not await _alive(store, "goals", "goal_id", str(owner_goal.goal_id))
        assert not await _alive(store, "goals", "goal_id", str(fk_goal.goal_id))
        assert (rep.reminders_purged, rep.watch_items_purged, rep.goals_redacted) == (5, 1, 0)
        assert not await _rows(
            store, "SELECT text FROM reminders WHERE text != '' AND tombstoned_at IS NOT NULL"
        )

        # Controls survive; the trusted root's reminder is re-anchored, the guest root is not.
        assert await _alive(store, "reminders", "reminder_id", "rem_trusted_src")
        assert await _alive(store, "watch_items", "watch_id", watch_ids["unlinked"])
        assert await _rows(
            store, "SELECT source_event_id FROM reminders WHERE reminder_id = 'rem_trusted_src'"
        ) == [(None,)]
        anchors = {r[0] for r in await _rows(store, "SELECT source_id FROM source_anchors")}
        assert anchors == {trusted}

        again = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert (again.reminders_purged, again.watch_items_purged, again.goals_purged) == (0, 0, 0)


# ---------------------------------------------------------------------------
# v5 legacy cleanup
# ---------------------------------------------------------------------------


def _legacy_anchor(raw: sqlite3.Connection, source_id: str, author: str | None, exp: str | None) -> None:
    raw.execute(
        "INSERT INTO source_anchors (source_id, author_person_id, visibility_scope,"
        " retention_class, created_at, content_expires_at) VALUES (?, ?, ?, 'derived', ?, ?)",
        (source_id, author, "household", to_utc_iso(T0), exp),
    )


def _legacy_edge(raw: sqlite3.Connection, anchor: str, child: str, kind: str) -> None:
    raw.execute(
        "INSERT INTO derivation_edges (parent_id, parent_kind, child_id, child_kind, created_at)"
        " VALUES (?, 'source_anchor', ?, ?, ?)",
        (anchor, child, kind, to_utc_iso(T0)),
    )


async def test_v5_migration_cleans_up_pre_fix_untrusted_leftovers(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    future_exp = to_utc_iso(utc_now() + timedelta(days=3))

    # A database as a pre-fix sweep left it: the untrusted roots are gone, their commitments
    # survive under indefinite anchors.
    async with SqliteCognitiveStore(db_path) as store:
        await _seed_persons(store)
        fx = _Fixture(store)
        guest_goal = await fx.goal("guest_lineage", "olive", parent=None)
        await fx.reminder("guest_lineage", "olive")
        await fx.watch("guest_lineage", "olive")
        unknown_goal = await fx.goal("unknown_author", "hank", parent=None)
        null_goal = await fx.goal("null_author", "olive", parent=None)
        kept_goal = await fx.goal("independent", "olive", parent=None)
        await fx.reminder("independent", "olive", goal=kept_goal)  # by goal id only: clean
        owner_goal = await fx.goal("owner_author", "olive", parent=None)
        self_goal = await fx.goal("self_author", "olive", parent=None)
        dated_goal = await fx.goal("dated_guest", "olive", parent=None)
        watch_ids = {
            fx.names[str(r[0])]: str(r[0])
            for r in await _rows(store, "SELECT watch_id FROM watch_items")
        }

    raw = sqlite3.connect(db_path)
    try:
        _legacy_anchor(raw, "anc_guest", "gus", None)
        for child, kind in (
            (str(guest_goal.goal_id), "goal"),
            ("rem_guest_lineage", "reminder"),
            (watch_ids["guest_lineage"], "watch_item"),
            (str(kept_goal.goal_id), "goal"),
        ):
            _legacy_edge(raw, "anc_guest", child, kind)
        _legacy_anchor(raw, "anc_unknown", "ghost", None)
        _legacy_edge(raw, "anc_unknown", str(unknown_goal.goal_id), "goal")
        _legacy_anchor(raw, "anc_null", None, None)
        _legacy_edge(raw, "anc_null", str(null_goal.goal_id), "goal")
        _legacy_anchor(raw, "anc_owner", "olive", None)
        _legacy_edge(raw, "anc_owner", str(owner_goal.goal_id), "goal")
        _legacy_anchor(raw, "anc_self", "self", None)
        _legacy_edge(raw, "anc_self", str(self_goal.goal_id), "goal")
        _legacy_anchor(raw, "anc_dated", "gus", future_exp)
        _legacy_edge(raw, "anc_dated", str(dated_goal.goal_id), "goal")
        raw.execute("PRAGMA user_version = 4")
        raw.commit()
    finally:
        raw.close()

    async with SqliteCognitiveStore(db_path) as store:
        assert (await _rows(store, "PRAGMA user_version"))[0][0] == SCHEMA_VERSION == 7
        marked = dict(await _rows(store, "SELECT source_id, content_expires_at FROM source_anchors"))
        created = to_utc_iso(T0)
        assert marked == {
            "anc_guest": created,
            "anc_unknown": created,
            "anc_null": created,
            "anc_owner": None,
            "anc_self": None,
            "anc_dated": future_exp,
        }

        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        rep = await privacy.sweep_expired_retention()
        for goal in (guest_goal, unknown_goal, null_goal):
            assert not await _alive(store, "goals", "goal_id", str(goal.goal_id))
        assert not await _alive(store, "reminders", "reminder_id", "rem_guest_lineage")
        assert not await _alive(store, "watch_items", "watch_id", watch_ids["guest_lineage"])
        # Kept as a redacted stub by its independent reminder.
        assert await _rows(
            store,
            "SELECT summary, goal_version, tombstoned_at FROM goals WHERE goal_id = ?",
            (str(kept_goal.goal_id),),
        ) == [("", 2, None)]
        assert await _alive(store, "reminders", "reminder_id", "rem_independent")
        for goal in (owner_goal, self_goal, dated_goal):
            assert await _alive(store, "goals", "goal_id", str(goal.goal_id))
        assert (rep.goals_purged, rep.goals_redacted, rep.reminders_purged) == (3, 1, 1)
        anchors = {r[0] for r in await _rows(store, "SELECT source_id FROM source_anchors")}
        assert anchors == {"anc_owner", "anc_self", "anc_dated"}

        again = await privacy.sweep_expired_retention()
        assert (again.root_event_ids, again.goals_purged, again.goals_redacted) == ((), 0, 0)

    # One-time: reopening a v5 database marks nothing, even an anchor that now qualifies.
    raw = sqlite3.connect(db_path)
    try:
        _legacy_anchor(raw, "anc_late", "gus", None)
        raw.commit()
    finally:
        raw.close()
    async with SqliteCognitiveStore(db_path) as store:
        assert await _rows(
            store, "SELECT content_expires_at FROM source_anchors WHERE source_id = 'anc_late'"
        ) == [(None,)]


async def test_expired_untrusted_anchor_with_only_commitments_is_processed(
    tmp_path: Path,
) -> None:
    """The sweep's early exit no longer skips an expired untrusted anchor whose only live
    descendants are goals, reminders or watch items (it used to wait for unrelated expiry)."""
    async with SqliteCognitiveStore(tmp_path / "gate.db") as store:
        await _seed_persons(store)
        fx = _Fixture(store)
        goal = await fx.goal("anchored", "olive", parent=None)
        owner_goal = await fx.goal("owner_anchored", "olive", parent=None)
        conn = store._conn
        assert conn is not None
        for anchor, author, child in (
            ("anc_guest_expired", "gus", goal),
            ("anc_owner_expired", "olive", owner_goal),
        ):
            await conn.execute(
                "INSERT INTO source_anchors (source_id, author_person_id, visibility_scope,"
                " retention_class, created_at, content_expires_at)"
                " VALUES (?, ?, 'household', 'derived', ?, ?)",
                (anchor, author, to_utc_iso(T0), to_utc_iso(T0 + timedelta(days=1))),
            )
            await conn.commit()
            await fx.edge(anchor, "source_anchor", str(child.goal_id), "goal")

        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        rep = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert rep.goals_purged == 1
        assert not await _alive(store, "goals", "goal_id", str(goal.goal_id))
        # A protected author's expired anchor is not untrusted lineage: its goal stays.
        assert await _alive(store, "goals", "goal_id", str(owner_goal.goal_id))
        again = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert (again.root_event_ids, again.goals_purged) == ((), 0)


async def test_expired_self_anchor_alone_does_not_trigger_the_sweep(tmp_path: Path) -> None:
    """An anchor records no taint, so an expired `self` (efference) anchor is not evidence of
    untrusted lineage: on its own it does not start a sweep, and its goal is left alone."""
    async with SqliteCognitiveStore(tmp_path / "gate_self.db") as store:
        await _seed_persons(store)
        fx = _Fixture(store)
        goal = await fx.goal("self_anchored", "olive", parent=None)
        conn = store._conn
        assert conn is not None
        await conn.execute(
            "INSERT INTO source_anchors (source_id, author_person_id, visibility_scope,"
            " retention_class, created_at, content_expires_at)"
            " VALUES ('anc_self_expired', 'self', 'household', 'derived', ?, ?)",
            (to_utc_iso(T0), to_utc_iso(T0 + timedelta(days=1))),
        )
        await conn.commit()
        await fx.edge("anc_self_expired", "source_anchor", str(goal.goal_id), "goal")

        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        rep = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert (rep.root_event_ids, rep.goals_purged) == ((), 0)
        assert await _alive(store, "goals", "goal_id", str(goal.goal_id))
