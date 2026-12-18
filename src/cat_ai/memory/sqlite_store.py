"""
Unified single-SQLite cognitive store (ARCHITECTURE.md v2.2 §7.2).

Every durable structure — persons, raw STM + FTS5, bi-temporal beliefs, LTM episodes,
DERIVATION_EDGES, goals, write-ahead actions, pending confirmations, watch items,
observed entities, and cognitive traces — lives in one WAL SQLite database with
`PRAGMA secure_delete = ON` so restarts recover cleanly and `PrivacyManager.purge()`
executes atomically inside a single transaction.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Self
from uuid import UUID, uuid4

import aiosqlite

from cat_ai.schemas.common import ActionState, CapturePolicy, PermissionTier, to_utc_iso, utc_now
from cat_ai.schemas.executive import (
    ActionRecord,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.schemas.state import ObservedEntityState, SituationalState, WatchItem

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS persons (
    person_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    permission_tier TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS person_identities (
    identity_id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    channel TEXT NOT NULL,
    external_id TEXT,
    alias TEXT,
    biometric_embedding BLOB,
    confidence REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_person_identities_channel_ext
    ON person_identities(channel, external_id);
CREATE INDEX IF NOT EXISTS idx_person_identities_alias
    ON person_identities(lower(alias));

CREATE TABLE IF NOT EXISTS person_relationships (
    rel_id TEXT PRIMARY KEY,
    src_person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    dst_person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.5,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT
);

CREATE TABLE IF NOT EXISTS short_term_events (
    event_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    goal_id TEXT,
    stream_id TEXT NOT NULL,
    visibility_scope TEXT NOT NULL,
    speaker_person_id TEXT,
    raw_content TEXT NOT NULL,
    parsed_json TEXT,
    provenance TEXT NOT NULL,
    is_efference_copy INTEGER NOT NULL DEFAULT 0,
    trainable INTEGER NOT NULL DEFAULT 0,
    event_timestamp TEXT NOT NULL,
    consolidated_at TEXT,
    retention_expires_at TEXT,
    tombstoned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_stm_stream_ts
    ON short_term_events(stream_id, event_timestamp);
CREATE INDEX IF NOT EXISTS idx_stm_retention
    ON short_term_events(retention_expires_at);

CREATE VIRTUAL TABLE IF NOT EXISTS short_term_events_fts USING fts5(
    event_id UNINDEXED,
    stream_id UNINDEXED,
    visibility_scope UNINDEXED,
    raw_content,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS belief_assertions (
    assertion_id TEXT PRIMARY KEY,
    subject_key TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_value TEXT NOT NULL,
    assertion_status TEXT NOT NULL DEFAULT 'active',
    provenance TEXT NOT NULL,
    visibility_scope TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.8,
    source_event_time TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_until TEXT,
    valid_time_precision TEXT NOT NULL DEFAULT 'exact',
    recorded_at TEXT NOT NULL,
    invalidated_at TEXT,
    superseded_by_id TEXT,
    tombstoned_at TEXT
);

CREATE TABLE IF NOT EXISTS ltm_episodes (
    episode_summary_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL,
    visibility_scope TEXT NOT NULL,
    participant_ids_json TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    provenance TEXT NOT NULL,
    importance_score REAL NOT NULL DEFAULT 0.5,
    episode_start TEXT NOT NULL,
    episode_end TEXT NOT NULL,
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);

CREATE TABLE IF NOT EXISTS derivation_edges (
    parent_id TEXT NOT NULL,
    parent_kind TEXT NOT NULL,
    child_id TEXT NOT NULL,
    child_kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (parent_id, parent_kind, child_id, child_kind)
);
CREATE INDEX IF NOT EXISTS idx_derivation_parent ON derivation_edges(parent_id);
CREATE INDEX IF NOT EXISTS idx_derivation_child ON derivation_edges(child_id);

CREATE TABLE IF NOT EXISTS goals (
    goal_id TEXT PRIMARY KEY,
    goal_version INTEGER NOT NULL DEFAULT 1,
    stream_id TEXT NOT NULL,
    owner_person_id TEXT,
    visibility_scope TEXT NOT NULL,
    summary TEXT NOT NULL,
    preapproved_actions_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_goals_stream_status ON goals(stream_id, status);

CREATE TABLE IF NOT EXISTS action_records (
    action_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL,
    goal_id TEXT NOT NULL REFERENCES goals(goal_id) ON DELETE CASCADE,
    goal_version INTEGER NOT NULL,
    toolset TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    target_resource TEXT,
    arguments_json TEXT NOT NULL,
    state TEXT NOT NULL,
    receipt_summary TEXT,
    reversible INTEGER NOT NULL DEFAULT 0,
    reconciliation_hint TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_actions_goal ON action_records(goal_id);

CREATE TABLE IF NOT EXISTS pending_confirmations (
    confirmation_id TEXT PRIMARY KEY,
    action_id TEXT NOT NULL REFERENCES action_records(action_id) ON DELETE CASCADE,
    goal_id TEXT NOT NULL REFERENCES goals(goal_id) ON DELETE CASCADE,
    goal_version INTEGER NOT NULL,
    stream_id TEXT NOT NULL,
    toolset TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    target_resource TEXT,
    arguments_json TEXT NOT NULL,
    action_summary TEXT NOT NULL,
    required_approver_ids_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pending_conf_stream ON pending_confirmations(stream_id);

CREATE TABLE IF NOT EXISTS watch_items (
    watch_id TEXT PRIMARY KEY,
    source_goal_id TEXT,
    source_event_id TEXT,
    owner_person_id TEXT NOT NULL,
    visibility_scope TEXT NOT NULL,
    delivery_policy TEXT NOT NULL,
    description TEXT NOT NULL,
    match_hints_json TEXT NOT NULL DEFAULT '[]',
    priority TEXT NOT NULL DEFAULT 'normal',
    on_match TEXT NOT NULL DEFAULT 'engage',
    cooldown_sec INTEGER NOT NULL DEFAULT 300,
    fired_at TEXT,
    expires_at TEXT,
    tombstoned_at TEXT
);

CREATE TABLE IF NOT EXISTS observed_entities (
    entity_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL,
    state_json TEXT NOT NULL,
    source TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    stale_after_sec INTEGER NOT NULL DEFAULT 300,
    uncertainty TEXT NOT NULL DEFAULT 'authoritative'
);

CREATE TABLE IF NOT EXISTS stream_situations (
    stream_id TEXT PRIMARY KEY,
    capture_policy TEXT NOT NULL,
    audience_mode TEXT NOT NULL,
    known_audience_ids_json TEXT NOT NULL,
    floor_holder_person_id TEXT,
    last_ai_utterance_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    reminder_id TEXT PRIMARY KEY,
    goal_id TEXT,
    source_event_id TEXT,
    owner_person_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    visibility_scope TEXT NOT NULL,
    text TEXT NOT NULL,
    due_at_utc TEXT,
    due_at_label TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_reminders_status_due ON reminders(status, due_at_utc);

CREATE TABLE IF NOT EXISTS cognitive_traces (
    trace_row_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    event_id TEXT,
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    trainable INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE TABLE IF NOT EXISTS trace_context_events (
    trace_row_id TEXT NOT NULL REFERENCES cognitive_traces(trace_row_id) ON DELETE CASCADE,
    context_event_id TEXT NOT NULL,
    PRIMARY KEY (trace_row_id, context_event_id)
);
CREATE INDEX IF NOT EXISTS idx_traces_trace_id ON cognitive_traces(trace_id);
CREATE INDEX IF NOT EXISTS idx_traces_event_id ON cognitive_traces(event_id);
CREATE INDEX IF NOT EXISTS idx_trace_ctx_event_id ON trace_context_events(context_event_id);
"""


@dataclass(frozen=True)
class PersonRecord:
    person_id: str
    display_name: str
    permission_tier: PermissionTier
    notes: str
    first_seen_at: str
    last_seen_at: str


@dataclass(frozen=True)
class StoredEvent:
    event_id: str
    trace_id: str
    goal_id: str | None
    stream_id: str
    visibility_scope: str
    speaker_person_id: str | None
    raw_content: str
    provenance: str
    is_efference_copy: bool
    event_timestamp: str


@dataclass(frozen=True)
class StoredReminder:
    reminder_id: str
    goal_id: str | None
    source_event_id: str | None
    owner_person_id: str
    stream_id: str
    visibility_scope: str
    text: str
    due_at_utc: str | None
    due_at_label: str
    status: str
    created_at: str


class SqliteCognitiveStore:
    """Async single-database store backing all Phase 1-2 cognitive state."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._read_conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._purge_fence_checker: Callable[[list[str]], bool] | None = None

    @property
    def write_lock(self) -> asyncio.Lock:
        """Serializes multi-statement SQLite transactions across concurrent async tasks (M1)."""
        return self._write_lock

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Run an atomic BEGIN IMMEDIATE ... COMMIT/ROLLBACK transaction under write_lock (H3)."""
        async with self._write_lock:
            conn = self.conn
            await conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                await conn.execute("COMMIT")
            except BaseException:
                try:
                    if conn.in_transaction:
                        await conn.execute("ROLLBACK")
                except sqlite3.OperationalError:
                    pass
                raise

    async def checkpoint_wal_truncate(self) -> bool:
        """Run PRAGMA wal_checkpoint(TRUNCATE) under write_lock and verify clean truncation (H3)."""
        async with (
            self._write_lock,
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);") as cur,
        ):
            ckpt_row = await cur.fetchone()
        return bool(
            ckpt_row is not None and ckpt_row[0] == 0 and ckpt_row[1] == ckpt_row[2]
        )

    def set_purge_fence_checker(self, checker: Callable[[list[str]], bool]) -> None:
        """Register a Purge Fence callback evaluated inside write_lock before writes (HIGH-1)."""
        self._purge_fence_checker = checker

    def _is_fenced(self, ids: Sequence[str | None]) -> bool:
        if self._purge_fence_checker is None:
            return False
        clean = [str(i) for i in ids if i]
        if not clean:
            return False
        return bool(self._purge_fence_checker(clean))

    def is_fenced(self, ids: Sequence[str | None]) -> bool:
        """Return True if any non-null ID in `ids` is blocked by the registered Purge Fence."""
        return self._is_fenced(ids)

    async def _any_row_tombstoned(
        self, table: str, id_col: str, ids: Sequence[str | None]
    ) -> bool:
        clean = [str(i) for i in ids if i]
        if not clean:
            return False
        ph = ",".join("?" for _ in clean)
        async with self.conn.execute(
            f"SELECT 1 FROM {table} WHERE {id_col} IN ({ph}) AND tombstoned_at IS NOT NULL LIMIT 1",
            clean,
        ) as cur:
            return (await cur.fetchone()) is not None

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
        try:
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.execute("PRAGMA busy_timeout = 5000;")
            await conn.execute("PRAGMA secure_delete = ON;")
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.executescript(SCHEMA_SQL)
            # Enable FTS5 secure-delete if supported by the bundled SQLite build (3.42+)
            try:
                await conn.execute(
                    "INSERT INTO short_term_events_fts(short_term_events_fts, rank) "
                    "VALUES('secure-delete', 1);"
                )
            except sqlite3.OperationalError:
                pass

            read_conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
            try:
                await read_conn.execute("PRAGMA query_only = ON;")
                await read_conn.execute("PRAGMA busy_timeout = 5000;")
            except BaseException:
                await read_conn.close()
                raise
        except BaseException:
            await conn.close()
            raise
        self._conn = conn
        self._read_conn = read_conn

    async def close(self) -> None:
        read_conn = self._read_conn
        self._read_conn = None
        conn = self._conn
        self._conn = None
        try:
            if read_conn is not None:
                await read_conn.close()
        finally:
            if conn is not None:
                await conn.close()

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteCognitiveStore is not open.")
        return self._conn

    @property
    def read_conn(self) -> aiosqlite.Connection:
        """Dedicated read-only WAL connection isolated from uncommitted write transactions (H3)."""
        if self._read_conn is None:
            raise RuntimeError("SqliteCognitiveStore is not open.")
        return self._read_conn

    # ------------------------------------------------------------------
    # Persons & Identities (Static RBAC strictly config/admin managed)
    # ------------------------------------------------------------------

    async def upsert_person(
        self,
        *,
        person_id: str,
        display_name: str,
        permission_tier: PermissionTier,
        notes: str = "",
        now: datetime | None = None,
    ) -> PersonRecord:
        ts = to_utc_iso(now or utc_now())
        async with self.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO persons (
                    person_id, display_name, permission_tier, notes, first_seen_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(person_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    permission_tier = excluded.permission_tier,
                    notes = excluded.notes,
                    last_seen_at = excluded.last_seen_at
                """,
                (person_id, display_name, permission_tier.value, notes, ts, ts),
            )
        return PersonRecord(person_id, display_name, permission_tier, notes, ts, ts)

    async def upsert_identity(
        self,
        *,
        person_id: str,
        channel: str,
        external_id: str | None = None,
        alias: str | None = None,
        confidence: float = 1.0,
    ) -> str:
        ident_id = f"{person_id}:{channel}:{external_id or alias or uuid4().hex[:8]}"
        async with self.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO person_identities (
                    identity_id, person_id, channel, external_id, alias, confidence
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(identity_id) DO UPDATE SET
                    alias = COALESCE(excluded.alias, person_identities.alias),
                    confidence = excluded.confidence
                """,
                (ident_id, person_id, channel, external_id, alias, confidence),
            )
        return ident_id

    async def get_person(self, person_id: str) -> PersonRecord | None:
        async with self.read_conn.execute(
            """
            SELECT person_id, display_name, permission_tier, notes, first_seen_at, last_seen_at
            FROM persons WHERE person_id = ?
            """,
            (person_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return PersonRecord(
            person_id=row[0],
            display_name=row[1],
            permission_tier=PermissionTier(row[2]),
            notes=row[3],
            first_seen_at=row[4],
            last_seen_at=row[5],
        )

    async def find_person_by_channel_external_id(
        self, channel: str, external_id: str
    ) -> tuple[PersonRecord, float] | None:
        async with self.read_conn.execute(
            """
            SELECT p.person_id, p.display_name, p.permission_tier, p.notes,
                   p.first_seen_at, p.last_seen_at, pi.confidence
            FROM person_identities pi
            JOIN persons p ON p.person_id = pi.person_id
            WHERE pi.channel = ? AND lower(pi.external_id) = lower(?)
            ORDER BY pi.confidence DESC
            LIMIT 1
            """,
            (channel, external_id),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return (
            PersonRecord(row[0], row[1], PermissionTier(row[2]), row[3], row[4], row[5]),
            float(row[6]),
        )

    async def find_persons_by_alias(self, alias: str) -> list[tuple[PersonRecord, float]]:
        """Return ALL distinct persons matching alias or display_name, ordered by max confidence DESC (M8)."""
        async with self.read_conn.execute(
            """
            SELECT p.person_id, p.display_name, p.permission_tier, p.notes,
                   p.first_seen_at, p.last_seen_at,
                   MAX(COALESCE(pi.confidence, 1.0)) AS max_conf
            FROM persons p
            LEFT JOIN person_identities pi ON pi.person_id = p.person_id
            WHERE lower(pi.alias) = lower(?) OR lower(p.display_name) = lower(?)
            GROUP BY p.person_id, p.display_name, p.permission_tier, p.notes,
                     p.first_seen_at, p.last_seen_at
            ORDER BY max_conf DESC, p.person_id ASC
            """,
            (alias, alias),
        ) as cur:
            rows = await cur.fetchall()
        return [
            (
                PersonRecord(r[0], r[1], PermissionTier(r[2]), r[3], r[4], r[5]),
                float(r[6]),
            )
            for r in rows
        ]

    async def find_person_by_alias(self, alias: str) -> tuple[PersonRecord, float] | None:
        matches = await self.find_persons_by_alias(alias)
        return matches[0] if matches else None

    async def list_owners(self) -> tuple[str, ...]:
        async with self.read_conn.execute(
            "SELECT person_id FROM persons WHERE permission_tier = ? ORDER BY person_id",
            (PermissionTier.OWNER.value,),
        ) as cur:
            rows = await cur.fetchall()
        return tuple(r[0] for r in rows)

    async def get_person_tiers(self, person_ids: tuple[str, ...]) -> dict[str, PermissionTier]:
        """Lookup static permission tiers for a roster of person_ids (HIGH-6)."""
        if not person_ids:
            return {}
        ph = ",".join("?" for _ in person_ids)
        async with self.read_conn.execute(
            f"SELECT person_id, permission_tier FROM persons WHERE person_id IN ({ph})",
            list(person_ids),
        ) as cur:
            rows = await cur.fetchall()
        return {r[0]: PermissionTier(r[1]) for r in rows}

    # ------------------------------------------------------------------
    # Raw Short-Term Events + FTS5 + Derivation Lineage
    # ------------------------------------------------------------------

    async def append_short_term_event(
        self,
        *,
        event_id: str,
        trace_id: str,
        stream_id: str,
        visibility_scope: str,
        speaker_person_id: str | None,
        raw_content: str,
        provenance: str,
        event_timestamp: datetime,
        goal_id: str | None = None,
        parsed_json: dict[str, Any] | None = None,
        is_efference_copy: bool = False,
        trainable: bool = False,
        retention_expires_at: datetime | None = None,
        capture_policy: CapturePolicy = CapturePolicy.NORMAL,
        parent_event_ids: Sequence[str] = (),
    ) -> bool:
        if capture_policy == CapturePolicy.NO_STORE:
            return False
        ts = to_utc_iso(event_timestamp)
        exp = to_utc_iso(retention_expires_at) if retention_expires_at is not None else None
        async with self.transaction() as conn:
            if self._is_fenced([event_id, goal_id, *(str(p) for p in parent_event_ids)]):
                return False
            if await self._any_row_tombstoned("goals", "goal_id", [goal_id]):
                return False
            if await self._any_row_tombstoned(
                "short_term_events", "event_id", [event_id, *parent_event_ids]
            ):
                return False
            await conn.execute(
                """
                INSERT INTO short_term_events (
                    event_id, trace_id, goal_id, stream_id, visibility_scope,
                    speaker_person_id, raw_content, parsed_json, provenance,
                    is_efference_copy, trainable, event_timestamp, retention_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    trace_id,
                    goal_id,
                    stream_id,
                    visibility_scope,
                    speaker_person_id,
                    raw_content,
                    json.dumps(parsed_json, default=str) if parsed_json is not None else None,
                    provenance,
                    1 if is_efference_copy else 0,
                    1 if trainable else 0,
                    ts,
                    exp,
                ),
            )
            await conn.execute(
                """
                INSERT INTO short_term_events_fts (event_id, stream_id, visibility_scope, raw_content)
                VALUES (?, ?, ?, ?)
                """,
                (event_id, stream_id, visibility_scope, raw_content),
            )
        return True

    async def update_short_term_event_parsed(
        self, event_id: str, parsed_json: dict[str, Any]
    ) -> bool:
        """Persist Stage 2 FullParseLLMOutput onto an existing non-tombstoned STM row (Review S3 / HIGH-1)."""
        async with self.transaction() as conn:
            if self._is_fenced([event_id]):
                return False
            async with conn.execute(
                """
                UPDATE short_term_events
                SET parsed_json = ?
                WHERE event_id = ? AND tombstoned_at IS NULL
                """,
                (json.dumps(parsed_json, default=str), event_id),
            ) as cur:
                return cur.rowcount > 0

    async def search_stm_fts(
        self,
        *,
        query: str,
        allowed_visibility_scopes: tuple[str, ...],
        limit: int = 8,
        require_all_tokens: bool = False,
    ) -> list[StoredEvent]:
        if not query.strip() or not allowed_visibility_scopes:
            return []
        # Sanitize FTS5 query tokens cleanly
        tokens = [
            "".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-"))
            for tok in query.split()
        ]
        safe_tokens = [f'"{t}"' for t in tokens if t]
        if not safe_tokens:
            return []
        joiner = " AND " if require_all_tokens else " OR "
        fts_query = joiner.join(safe_tokens)
        placeholders = ",".join("?" for _ in allowed_visibility_scopes)
        async with self.read_conn.execute(
            f"""
            SELECT e.event_id, e.trace_id, e.goal_id, e.stream_id, e.visibility_scope,
                   e.speaker_person_id, e.raw_content, e.provenance,
                   e.is_efference_copy, e.event_timestamp
            FROM short_term_events_fts f
            JOIN short_term_events e ON e.event_id = f.event_id
            WHERE short_term_events_fts MATCH ?
              AND e.tombstoned_at IS NULL
              AND e.visibility_scope IN ({placeholders})
            ORDER BY bm25(short_term_events_fts)
            LIMIT ?
            """,
            [fts_query, *allowed_visibility_scopes, limit],
        ) as cur:
            rows = await cur.fetchall()
        return [
            StoredEvent(
                event_id=r[0],
                trace_id=r[1],
                goal_id=r[2],
                stream_id=r[3],
                visibility_scope=r[4],
                speaker_person_id=r[5],
                raw_content=r[6],
                provenance=r[7],
                is_efference_copy=bool(r[8]),
                event_timestamp=r[9],
            )
            for r in rows
        ]

    async def recent_stm_events(
        self,
        *,
        stream_id: str,
        allowed_visibility_scopes: tuple[str, ...],
        limit: int = 12,
    ) -> list[StoredEvent]:
        if not allowed_visibility_scopes:
            return []
        placeholders = ",".join("?" for _ in allowed_visibility_scopes)
        async with self.read_conn.execute(
            f"""
            SELECT event_id, trace_id, goal_id, stream_id, visibility_scope,
                   speaker_person_id, raw_content, provenance,
                   is_efference_copy, event_timestamp
            FROM short_term_events
            WHERE stream_id = ?
              AND tombstoned_at IS NULL
              AND visibility_scope IN ({placeholders})
            ORDER BY event_timestamp DESC
            LIMIT ?
            """,
            [stream_id, *allowed_visibility_scopes, limit],
        ) as cur:
            rows = await cur.fetchall()
        return [
            StoredEvent(
                event_id=r[0],
                trace_id=r[1],
                goal_id=r[2],
                stream_id=r[3],
                visibility_scope=r[4],
                speaker_person_id=r[5],
                raw_content=r[6],
                provenance=r[7],
                is_efference_copy=bool(r[8]),
                event_timestamp=r[9],
            )
            for r in reversed(rows)
        ]

    async def recent_non_efference_event_ids(
        self, stream_id: str, limit: int = 1
    ) -> list[str]:
        """Return the most recent non-tombstoned non-efference event IDs in `stream_id` (M5)."""
        if limit <= 0:
            return []
        async with self.read_conn.execute(
            """
            SELECT event_id
            FROM short_term_events
            WHERE stream_id = ?
              AND is_efference_copy = 0
              AND tombstoned_at IS NULL
            ORDER BY event_timestamp DESC, rowid DESC
            LIMIT ?
            """,
            (stream_id, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [str(r[0]) for r in rows]

    async def add_derivation_edge(
        self,
        *,
        parent_id: str,
        parent_kind: str,
        child_id: str,
        child_kind: str,
        now: datetime | None = None,
    ) -> bool:
        ts = to_utc_iso(now or utc_now())
        async with self.transaction() as conn:
            if self._is_fenced([parent_id, child_id]):
                return False
            await conn.execute(
                """
                INSERT OR IGNORE INTO derivation_edges (
                    parent_id, parent_kind, child_id, child_kind, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (parent_id, parent_kind, child_id, child_kind, ts),
            )
        return True

    async def list_parent_events_for_node(self, child_id: str) -> tuple[str, ...]:
        """Walk DERIVATION_EDGES upwards to find all ancestor short_term_event IDs (HIGH-2)."""
        visited: set[str] = {str(child_id)}
        queue: deque[str] = deque([str(child_id)])
        parent_events: list[str] = []
        seen_events: set[str] = set()
        while queue:
            cid = queue.popleft()
            async with self.read_conn.execute(
                "SELECT parent_id, parent_kind FROM derivation_edges WHERE child_id = ?",
                (cid,),
            ) as cur:
                rows = await cur.fetchall()
            for parent_id, parent_kind in rows:
                if parent_kind == "short_term_event" and parent_id not in seen_events:
                    seen_events.add(parent_id)
                    parent_events.append(parent_id)
                if parent_id not in visited:
                    visited.add(parent_id)
                    queue.append(parent_id)
        return tuple(parent_events)

    async def collect_descendants(self, root_ids: list[str]) -> dict[str, set[str]]:
        """Walk DERIVATION_EDGES breadth-first to find every derived child grouped by kind."""
        visited: set[str] = set(root_ids)
        queue: deque[str] = deque(root_ids)
        by_kind: dict[str, set[str]] = {}
        while queue:
            pid = queue.popleft()
            async with self.conn.execute(
                "SELECT child_id, child_kind FROM derivation_edges WHERE parent_id = ?",
                (pid,),
            ) as cur:
                rows = await cur.fetchall()
            for child_id, child_kind in rows:
                by_kind.setdefault(child_kind, set()).add(child_id)
                if child_id not in visited:
                    visited.add(child_id)
                    queue.append(child_id)
        return by_kind

    # ------------------------------------------------------------------
    # Goals, Write-Ahead ActionRecords & PendingConfirmations
    # ------------------------------------------------------------------

    async def upsert_goal(
        self, goal: GoalRecord, *, source_event_ids: Sequence[str] = ()
    ) -> bool:
        preapproved_json = json.dumps(
            [p.model_dump(mode="json") for p in goal.preapproved_actions]
        )
        async with self.transaction() as conn:
            if self._is_fenced([str(goal.goal_id), *(str(e) for e in source_event_ids)]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", source_event_ids):
                return False
            async with conn.execute(
                """
                INSERT INTO goals (
                    goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                    summary, preapproved_actions_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(goal_id) DO UPDATE SET
                    goal_version = excluded.goal_version,
                    summary = excluded.summary,
                    preapproved_actions_json = excluded.preapproved_actions_json,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                WHERE goals.tombstoned_at IS NULL
                """,
                (
                    str(goal.goal_id),
                    goal.goal_version,
                    goal.stream_id,
                    goal.owner_person_id,
                    goal.visibility_scope,
                    goal.summary,
                    preapproved_json,
                    goal.status,
                    to_utc_iso(goal.created_at),
                    to_utc_iso(goal.updated_at),
                ),
            ) as cur:
                return cur.rowcount > 0

    def _row_to_goal(self, row: tuple[Any, ...], action_ids: tuple[UUID, ...] = ()) -> GoalRecord:
        raw_pre = json.loads(row[6]) if row[6] else []
        pre = tuple(PreApprovedAction.model_validate(item) for item in raw_pre)
        return GoalRecord(
            goal_id=UUID(row[0]),
            goal_version=int(row[1]),
            stream_id=row[2],
            owner_person_id=row[3],
            visibility_scope=row[4],
            summary=row[5],
            preapproved_actions=pre,
            status=row[7],
            action_ids=action_ids,
            created_at=datetime.fromisoformat(row[8]),
            updated_at=datetime.fromisoformat(row[9]),
        )

    async def get_goal(self, goal_id: UUID) -> GoalRecord | None:
        async with self.read_conn.execute(
            """
            SELECT goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                   summary, preapproved_actions_json, status, created_at, updated_at
            FROM goals
            WHERE goal_id = ? AND tombstoned_at IS NULL
            """,
            (str(goal_id),),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        actions = await self.list_actions_for_goal(goal_id)
        return self._row_to_goal(row, tuple(a.action_id for a in actions))

    async def list_active_goals(self, stream_id: str | None = None) -> list[GoalRecord]:
        if stream_id is not None:
            async with self.read_conn.execute(
                """
                SELECT goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                       summary, preapproved_actions_json, status, created_at, updated_at
                FROM goals
                WHERE stream_id = ?
                  AND status IN ('active', 'awaiting_worker', 'awaiting_confirmation')
                  AND tombstoned_at IS NULL
                ORDER BY updated_at DESC
                """,
                (stream_id,),
            ) as cur:
                rows = await cur.fetchall()
        else:
            async with self.read_conn.execute(
                """
                SELECT goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                       summary, preapproved_actions_json, status, created_at, updated_at
                FROM goals
                WHERE status IN ('active', 'awaiting_worker', 'awaiting_confirmation')
                  AND tombstoned_at IS NULL
                ORDER BY updated_at DESC
                """
            ) as cur:
                rows = await cur.fetchall()
        out: list[GoalRecord] = []
        for r in rows:
            gid = UUID(r[0])
            actions = await self.list_actions_for_goal(gid)
            out.append(self._row_to_goal(r, tuple(a.action_id for a in actions)))
        return out

    async def upsert_action_record(
        self, action: ActionRecord, *, source_event_ids: Sequence[str] = ()
    ) -> bool:
        async with self.transaction() as conn:
            if self._is_fenced(
                [str(action.action_id), str(action.goal_id), *(str(e) for e in source_event_ids)]
            ):
                return False
            if await self._any_row_tombstoned("goals", "goal_id", [str(action.goal_id)]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", source_event_ids):
                return False
            async with conn.execute(
                """
                INSERT INTO action_records (
                    action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                    target_resource, arguments_json, state, receipt_summary, reversible,
                    reconciliation_hint, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(action_id) DO UPDATE SET
                    state = excluded.state,
                    receipt_summary = excluded.receipt_summary,
                    updated_at = excluded.updated_at
                WHERE action_records.tombstoned_at IS NULL
                """,
                (
                    str(action.action_id),
                    action.idempotency_key,
                    str(action.goal_id),
                    action.goal_version,
                    action.toolset,
                    action.tool_name,
                    action.target_resource,
                    json.dumps(action.arguments, sort_keys=True),
                    action.state.value,
                    action.receipt_summary,
                    1 if action.reversible else 0,
                    action.reconciliation_hint,
                    to_utc_iso(action.created_at),
                    to_utc_iso(action.updated_at),
                ),
            ) as cur:
                return cur.rowcount > 0

    def _row_to_action(self, r: tuple[Any, ...]) -> ActionRecord:
        return ActionRecord(
            action_id=UUID(r[0]),
            idempotency_key=r[1],
            goal_id=UUID(r[2]),
            goal_version=int(r[3]),
            toolset=r[4],
            tool_name=r[5],
            target_resource=r[6],
            arguments=json.loads(r[7]),
            state=ActionState(r[8]),
            receipt_summary=r[9],
            reversible=bool(r[10]),
            reconciliation_hint=r[11],
            created_at=datetime.fromisoformat(r[12]),
            updated_at=datetime.fromisoformat(r[13]),
        )

    async def get_action_record(self, action_id: UUID) -> ActionRecord | None:
        async with self.read_conn.execute(
            """
            SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                   target_resource, arguments_json, state, receipt_summary, reversible,
                   reconciliation_hint, created_at, updated_at
            FROM action_records
            WHERE action_id = ? AND tombstoned_at IS NULL
            """,
            (str(action_id),),
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_action(row) if row is not None else None

    async def list_actions_for_goal(self, goal_id: UUID) -> list[ActionRecord]:
        async with self.read_conn.execute(
            """
            SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                   target_resource, arguments_json, state, receipt_summary, reversible,
                   reconciliation_hint, created_at, updated_at
            FROM action_records
            WHERE goal_id = ? AND tombstoned_at IS NULL
            ORDER BY created_at ASC
            """,
            (str(goal_id),),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_action(r) for r in rows]

    async def list_actions_by_state(self, state: ActionState) -> list[ActionRecord]:
        async with self.read_conn.execute(
            """
            SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                   target_resource, arguments_json, state, receipt_summary, reversible,
                   reconciliation_hint, created_at, updated_at
            FROM action_records
            WHERE state = ? AND tombstoned_at IS NULL
            ORDER BY created_at ASC
            """,
            (state.value,),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_action(r) for r in rows]

    async def upsert_pending_confirmation(
        self, conf: PendingConfirmation, *, source_event_ids: Sequence[str] = ()
    ) -> bool:
        async with self.transaction() as conn:
            if self._is_fenced(
                [
                    str(conf.confirmation_id),
                    str(conf.action_id),
                    str(conf.goal_id),
                    *(str(e) for e in source_event_ids),
                ]
            ):
                return False
            if await self._any_row_tombstoned("goals", "goal_id", [str(conf.goal_id)]):
                return False
            if await self._any_row_tombstoned("action_records", "action_id", [str(conf.action_id)]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", source_event_ids):
                return False
            async with conn.execute(
                """
                INSERT INTO pending_confirmations (
                    confirmation_id, action_id, goal_id, goal_version, stream_id, toolset,
                    tool_name, target_resource, arguments_json, action_summary,
                    required_approver_ids_json, reason, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(confirmation_id) DO UPDATE SET
                    expires_at = excluded.expires_at
                """,
                (
                    str(conf.confirmation_id),
                    str(conf.action_id),
                    str(conf.goal_id),
                    conf.goal_version,
                    conf.stream_id,
                    conf.toolset,
                    conf.tool_name,
                    conf.target_resource,
                    json.dumps(conf.arguments, sort_keys=True),
                    conf.action_summary,
                    json.dumps(list(conf.required_approver_ids)),
                    conf.reason,
                    to_utc_iso(conf.created_at),
                    to_utc_iso(conf.expires_at),
                ),
            ) as cur:
                return cur.rowcount > 0

    async def delete_pending_confirmation(self, confirmation_id: UUID) -> None:
        async with self.transaction() as conn:
            await conn.execute(
                "DELETE FROM pending_confirmations WHERE confirmation_id = ?",
                (str(confirmation_id),),
            )

    async def list_pending_confirmations(
        self, stream_id: str | None = None
    ) -> list[PendingConfirmation]:
        if stream_id is not None:
            async with self.read_conn.execute(
                """
                SELECT confirmation_id, action_id, goal_id, goal_version, stream_id, toolset,
                       tool_name, target_resource, arguments_json, action_summary,
                       required_approver_ids_json, reason, created_at, expires_at
                FROM pending_confirmations
                WHERE stream_id = ?
                ORDER BY created_at ASC
                """,
                (stream_id,),
            ) as cur:
                rows = await cur.fetchall()
        else:
            async with self.read_conn.execute(
                """
                SELECT confirmation_id, action_id, goal_id, goal_version, stream_id, toolset,
                       tool_name, target_resource, arguments_json, action_summary,
                       required_approver_ids_json, reason, created_at, expires_at
                FROM pending_confirmations
                ORDER BY created_at ASC
                """
            ) as cur:
                rows = await cur.fetchall()
        out: list[PendingConfirmation] = []
        for r in rows:
            out.append(
                PendingConfirmation(
                    confirmation_id=UUID(r[0]),
                    action_id=UUID(r[1]),
                    goal_id=UUID(r[2]),
                    goal_version=int(r[3]),
                    stream_id=r[4],
                    toolset=r[5],
                    tool_name=r[6],
                    target_resource=r[7],
                    arguments=json.loads(r[8]),
                    action_summary=r[9],
                    required_approver_ids=tuple(json.loads(r[10])),
                    reason=r[11],
                    created_at=datetime.fromisoformat(r[12]),
                    expires_at=datetime.fromisoformat(r[13]),
                )
            )
        return out

    # ------------------------------------------------------------------
    # WatchItems & ObservedEntities (Present-State Checkpointing)
    # ------------------------------------------------------------------

    async def upsert_watch_item(
        self, item: WatchItem, *, source_event_ids: Sequence[str] = ()
    ) -> bool:
        goal_id = str(item.source_goal_id) if item.source_goal_id else None
        event_id = str(item.source_event_id) if item.source_event_id else None
        async with self.transaction() as conn:
            if self._is_fenced(
                [str(item.watch_id), goal_id, event_id, *(str(e) for e in source_event_ids)]
            ):
                return False
            if await self._any_row_tombstoned("goals", "goal_id", [goal_id]):
                return False
            if await self._any_row_tombstoned(
                "short_term_events", "event_id", [event_id, *source_event_ids]
            ):
                return False
            async with conn.execute(
                """
                INSERT INTO watch_items (
                    watch_id, source_goal_id, source_event_id, owner_person_id, visibility_scope,
                    delivery_policy, description, match_hints_json, priority, on_match,
                    cooldown_sec, fired_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(watch_id) DO UPDATE SET
                    description = excluded.description,
                    fired_at = excluded.fired_at,
                    expires_at = excluded.expires_at
                WHERE watch_items.tombstoned_at IS NULL
                """,
                (
                    str(item.watch_id),
                    goal_id,
                    event_id,
                    item.owner_person_id,
                    item.visibility_scope,
                    item.delivery_policy,
                    item.description,
                    json.dumps(list(item.match_hints)),
                    item.priority,
                    item.on_match,
                    item.cooldown_sec,
                    to_utc_iso(item.fired_at) if item.fired_at else None,
                    to_utc_iso(item.expires_at) if item.expires_at else None,
                ),
            ) as cur:
                return cur.rowcount > 0

    async def mark_watch_item_fired(
        self, watch_id: UUID | str, *, fired_at: datetime | None = None
    ) -> bool:
        """Update fired_at on an existing non-tombstoned WatchItem respecting Purge Fence (HIGH-1)."""
        ts = to_utc_iso(fired_at or utc_now())
        wid = str(watch_id)
        async with self.transaction() as conn:
            if self._is_fenced([wid]):
                return False
            async with conn.execute(
                """
                UPDATE watch_items
                SET fired_at = ?
                WHERE watch_id = ? AND tombstoned_at IS NULL
                """,
                (ts, wid),
            ) as cur:
                return cur.rowcount > 0

    async def tombstone_watch_item(
        self, watch_id: UUID | str, *, now: datetime | None = None
    ) -> None:
        """Tombstone an evicted WatchItem so it never resurrects on restart (M4)."""
        ts = to_utc_iso(now or utc_now())
        async with self.transaction() as conn:
            await conn.execute(
                """
                UPDATE watch_items
                SET description = '', match_hints_json = '[]', tombstoned_at = ?
                WHERE watch_id = ? AND tombstoned_at IS NULL
                """,
                (ts, str(watch_id)),
            )

    async def list_watch_items(self) -> list[WatchItem]:
        async with self.read_conn.execute(
            """
            SELECT watch_id, source_goal_id, source_event_id, owner_person_id, visibility_scope,
                   delivery_policy, description, match_hints_json, priority, on_match,
                   cooldown_sec, fired_at, expires_at
            FROM watch_items
            WHERE tombstoned_at IS NULL
            ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END
            """
        ) as cur:
            rows = await cur.fetchall()
        out: list[WatchItem] = []
        for r in rows:
            out.append(
                WatchItem(
                    watch_id=UUID(r[0]),
                    source_goal_id=UUID(r[1]) if r[1] else None,
                    source_event_id=UUID(r[2]) if r[2] else None,
                    owner_person_id=r[3],
                    visibility_scope=r[4],
                    delivery_policy=r[5],
                    description=r[6],
                    match_hints=tuple(json.loads(r[7])),
                    priority=r[8],
                    on_match=r[9],
                    cooldown_sec=int(r[10]),
                    fired_at=datetime.fromisoformat(r[11]) if r[11] else None,
                    expires_at=datetime.fromisoformat(r[12]) if r[12] else None,
                )
            )
        return out

    async def upsert_observed_entity(self, stream_id: str, entity: ObservedEntityState) -> None:
        async with self.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO observed_entities (
                    entity_id, stream_id, state_json, source, observed_at, stale_after_sec, uncertainty
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    stream_id = excluded.stream_id,
                    state_json = excluded.state_json,
                    source = excluded.source,
                    observed_at = excluded.observed_at,
                    stale_after_sec = excluded.stale_after_sec,
                    uncertainty = excluded.uncertainty
                """,
                (
                    entity.entity_id,
                    stream_id,
                    json.dumps(entity.state, sort_keys=True),
                    entity.source,
                    to_utc_iso(entity.observed_at),
                    entity.stale_after_sec,
                    entity.uncertainty,
                ),
            )

    async def list_observed_entities(self) -> list[tuple[str, ObservedEntityState]]:
        async with self.read_conn.execute(
            """
            SELECT stream_id, entity_id, state_json, source, observed_at,
                   stale_after_sec, uncertainty
            FROM observed_entities
            """
        ) as cur:
            rows = await cur.fetchall()
        out: list[tuple[str, ObservedEntityState]] = []
        for r in rows:
            out.append(
                (
                    r[0],
                    ObservedEntityState(
                        entity_id=r[1],
                        state=json.loads(r[2]),
                        source=r[3],
                        observed_at=datetime.fromisoformat(r[4]),
                        stale_after_sec=int(r[5]),
                        uncertainty=r[6],
                    ),
                )
            )
        return out

    async def upsert_stream_situation(self, situation: SituationalState) -> None:
        """Persist per-stream audience_mode, capture_policy, and metadata across restarts (HIGH-5)."""
        is_no_store = situation.capture_policy == CapturePolicy.NO_STORE
        floor_holder = None if is_no_store else situation.floor_holder_person_id
        last_ai_at = (
            None
            if is_no_store or situation.last_ai_utterance_at is None
            else to_utc_iso(situation.last_ai_utterance_at)
        )
        async with self.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO stream_situations (
                    stream_id, capture_policy, audience_mode, known_audience_ids_json,
                    floor_holder_person_id, last_ai_utterance_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stream_id) DO UPDATE SET
                    capture_policy = excluded.capture_policy,
                    audience_mode = excluded.audience_mode,
                    known_audience_ids_json = excluded.known_audience_ids_json,
                    floor_holder_person_id = excluded.floor_holder_person_id,
                    last_ai_utterance_at = excluded.last_ai_utterance_at,
                    updated_at = excluded.updated_at
                """,
                (
                    situation.stream_id,
                    situation.capture_policy.value,
                    situation.audience_mode,
                    json.dumps(list(situation.known_audience_ids)),
                    floor_holder,
                    last_ai_at,
                    to_utc_iso(situation.updated_at),
                ),
            )

    async def list_stream_situations(self) -> list[SituationalState]:
        """Restore persisted per-stream SituationalState metadata on startup/restart (HIGH-5)."""
        async with self.read_conn.execute(
            """
            SELECT stream_id, capture_policy, audience_mode, known_audience_ids_json,
                   floor_holder_person_id, last_ai_utterance_at, updated_at
            FROM stream_situations
            ORDER BY stream_id ASC
            """
        ) as cur:
            rows = await cur.fetchall()
        out: list[SituationalState] = []
        for r in rows:
            out.append(
                SituationalState(
                    stream_id=r[0],
                    capture_policy=CapturePolicy(r[1]),
                    audience_mode=r[2],
                    known_audience_ids=tuple(json.loads(r[3])),
                    floor_holder_person_id=r[4],
                    last_ai_utterance_at=datetime.fromisoformat(r[5]) if r[5] else None,
                    updated_at=datetime.fromisoformat(r[6]),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Persistent Reminders (Review N3)
    # ------------------------------------------------------------------

    async def upsert_reminder(
        self, reminder: StoredReminder, *, source_event_ids: Sequence[str] = ()
    ) -> bool:
        async with self.transaction() as conn:
            if self._is_fenced(
                [
                    reminder.reminder_id,
                    reminder.goal_id,
                    reminder.source_event_id,
                    *(str(e) for e in source_event_ids),
                ]
            ):
                return False
            if await self._any_row_tombstoned("goals", "goal_id", [reminder.goal_id]):
                return False
            if await self._any_row_tombstoned(
                "short_term_events", "event_id", [reminder.source_event_id, *source_event_ids]
            ):
                return False
            async with conn.execute(
                """
                INSERT INTO reminders (
                    reminder_id, goal_id, source_event_id, owner_person_id, stream_id,
                    visibility_scope, text, due_at_utc, due_at_label, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(reminder_id) DO UPDATE SET
                    status = excluded.status,
                    due_at_utc = excluded.due_at_utc,
                    due_at_label = excluded.due_at_label
                WHERE reminders.tombstoned_at IS NULL
                """,
                (
                    reminder.reminder_id,
                    reminder.goal_id,
                    reminder.source_event_id,
                    reminder.owner_person_id,
                    reminder.stream_id,
                    reminder.visibility_scope,
                    reminder.text,
                    reminder.due_at_utc,
                    reminder.due_at_label,
                    reminder.status,
                    reminder.created_at,
                ),
            ) as cur:
                return cur.rowcount > 0

    async def update_reminder_status(self, reminder_id: str, status: str) -> bool:
        async with self.transaction() as conn:
            if self._is_fenced([reminder_id]):
                return False
            async with conn.execute(
                "UPDATE reminders SET status = ? WHERE reminder_id = ? AND tombstoned_at IS NULL",
                (status, reminder_id),
            ) as cur:
                return cur.rowcount > 0

    async def list_reminders(
        self, *, owner_person_id: str | None = None, status: str | None = "pending"
    ) -> list[StoredReminder]:
        clauses = ["tombstoned_at IS NULL"]
        params: list[Any] = []
        if owner_person_id is not None:
            clauses.append("owner_person_id = ?")
            params.append(owner_person_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = " AND ".join(clauses)
        async with self.read_conn.execute(
            f"""
            SELECT reminder_id, goal_id, source_event_id, owner_person_id, stream_id,
                   visibility_scope, text, due_at_utc, due_at_label, status, created_at
            FROM reminders
            WHERE {where}
            ORDER BY created_at ASC
            """,
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [
            StoredReminder(
                reminder_id=r[0],
                goal_id=r[1],
                source_event_id=r[2],
                owner_person_id=r[3],
                stream_id=r[4],
                visibility_scope=r[5],
                text=r[6],
                due_at_utc=r[7],
                due_at_label=r[8],
                status=r[9],
                created_at=r[10],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Transactional Cognitive Traces (Same DB as PrivacyManager)
    # ------------------------------------------------------------------

    async def record_trace(
        self,
        *,
        trace_id: UUID | str,
        stage: str,
        payload: dict[str, Any],
        event_id: UUID | str | None = None,
        context_event_ids: Sequence[str] = (),
        capture_policy: CapturePolicy = CapturePolicy.NORMAL,
        trainable: bool = False,
    ) -> str | None:
        if capture_policy == CapturePolicy.NO_STORE:
            return None
        row_id = str(uuid4())
        event_id_str = str(event_id) if event_id is not None else None
        ctx_strs = [str(cid) for cid in (context_event_ids or ())]
        async with self.transaction() as conn:
            if self._is_fenced([event_id_str, *ctx_strs]):
                return None
            if await self._any_row_tombstoned(
                "short_term_events", "event_id", [event_id_str, *ctx_strs]
            ):
                return None
            await conn.execute(
                """
                INSERT INTO cognitive_traces (
                    trace_row_id, trace_id, event_id, stage, payload_json, trainable, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id,
                    str(trace_id),
                    event_id_str,
                    stage,
                    json.dumps(payload, default=str, ensure_ascii=False),
                    1 if trainable else 0,
                    to_utc_iso(utc_now()),
                ),
            )
            linked = set(ctx_strs)
            if event_id_str is not None:
                linked.add(event_id_str)
            if linked:
                await conn.executemany(
                    """
                    INSERT OR IGNORE INTO trace_context_events (trace_row_id, context_event_id)
                    VALUES (?, ?)
                    """,
                    [(row_id, cid) for cid in linked],
                )
        return row_id

    async def list_traces_by_trace_id(self, trace_id: UUID | str) -> list[dict[str, Any]]:
        async with self.read_conn.execute(
            """
            SELECT trace_row_id, trace_id, event_id, stage, payload_json, trainable, created_at
            FROM cognitive_traces
            WHERE trace_id = ? AND tombstoned_at IS NULL
            ORDER BY created_at ASC
            """,
            (str(trace_id),),
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "trace_row_id": r[0],
                "trace_id": r[1],
                "event_id": r[2],
                "stage": r[3],
                "payload": json.loads(r[4]),
                "trainable": bool(r[5]),
                "created_at": r[6],
            }
            for r in rows
        ]
