"""
Unified single-SQLite cognitive store (ARCHITECTURE.md v2.3 §7.2).

Every durable structure — persons, raw STM + FTS5, bi-temporal beliefs, LTM episodes,
SOURCE_ANCHORS, DERIVATION_EDGES, goals, PREAPPROVED_GRANTS, ACTION_GRANT_CLAIMS,
write-ahead actions, pending confirmations, watch items, reminders, observed entities,
stream situations, and cognitive traces — lives in one WAL SQLite database with
`PRAGMA secure_delete = ON` so restarts recover cleanly and `PrivacyManager.purge_events()`
executes atomically inside a single transaction.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Self
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import aiosqlite

from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
    PermissionTier,
    ReminderDeliveryState,
    RetentionClass,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import (
    ActionRecord,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.schemas.state import ObservedEntityState, SituationalState, WatchItem

SCHEMA_VERSION = 2
_SQL_CHUNK_SIZE = 500
_TERMINAL_GOAL_STATUSES = frozenset({"cancelled", "superseded", "completed"})
_TERMINAL_REMINDER_STATUSES = frozenset(
    {
        ReminderDeliveryState.CANCELLED.value,
        ReminderDeliveryState.PURGED.value,
        "deleted",
    }
)
_FAIL_CLOSED_SCOPE = "private:__none__"


def _chunked[T](seq: Iterable[T], size: int = _SQL_CHUNK_SIZE) -> Iterator[list[T]]:
    """Yield slices of at most `size` items to stay safely below SQLite's variable limit."""
    items = list(seq)
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def _is_valid_scope(scope: str | None) -> bool:
    if not scope:
        return False
    s = scope.strip()
    if s in ("public", "household"):
        return True
    if s.startswith("private:") and len(s) > len("private:"):
        return True
    return s.startswith("stream:") and len(s) > len("stream:")


def _normalize_visibility_constraints(
    visibility_scope: str | None,
    constraints: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """
    Normalize a visibility constraint conjunction conservatively (fail-closed on empty/unknown).
    Drops `"public"` if any stricter constraint is present; keeps `("public",)` if all are public.
    """
    raw: list[str]
    if constraints:
        raw = [str(c).strip() for c in constraints]
    elif visibility_scope is not None:
        raw = [str(visibility_scope).strip()]
    else:
        raw = []

    if not raw:
        return (_FAIL_CLOSED_SCOPE,)

    cleaned: list[str] = []
    for item in raw:
        if not _is_valid_scope(item):
            return (_FAIL_CLOSED_SCOPE,)
        cleaned.append(item)

    unique = sorted(set(cleaned))
    if len(unique) > 1 and "public" in unique:
        unique = [c for c in unique if c != "public"]
    return tuple(unique) if unique else (_FAIL_CLOSED_SCOPE,)


def _parse_visibility_constraints_json(
    raw_json: str | None, fallback_scope: str | None
) -> tuple[str, ...]:
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list) and parsed:
                return _normalize_visibility_constraints(
                    fallback_scope, [str(x) for x in parsed]
                )
        except (TypeError, ValueError):
            return (_FAIL_CLOSED_SCOPE,)
    return _normalize_visibility_constraints(fallback_scope)


def _normalize_iso_opt(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return to_utc_iso(value)
    return to_utc_iso(datetime.fromisoformat(value))


def _normalize_iso_req(value: datetime | str | None, default: datetime) -> str:
    if value is None:
        return to_utc_iso(default)
    if isinstance(value, datetime):
        return to_utc_iso(value)
    return to_utc_iso(datetime.fromisoformat(value))


def _strict_values_equal(a: Any, b: Any) -> bool:
    """Deep equality that rejects Python's bool == int quirk (True != 1, False != 0)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _strict_values_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    return type(a) is type(b) and a == b


def _canonicalize_args_for_claim(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize tool arguments identically to policy.py without creating circular imports."""
    out = dict(arguments)
    if tool_name in ("home.get_thermostat", "home.set_thermostat", "home.toggle_light"):
        raw_room = out.get("room")
        out["room"] = (
            str(raw_room).strip().lower()
            if raw_room is not None and str(raw_room).strip()
            else "living_room"
        )
    elif tool_name == "home.get_lights":
        raw_room = out.get("room")
        if raw_room is not None and str(raw_room).strip():
            out["room"] = str(raw_room).strip().lower()
        else:
            out.pop("room", None)
    elif tool_name == "home.unlock_door":
        raw_door = out.get("door")
        out["door"] = (
            str(raw_door).strip().lower()
            if raw_door is not None and str(raw_door).strip()
            else "front"
        )
    return out


class _ClaimRollback(Exception):
    """Internal sentinel used to roll back a BEGIN IMMEDIATE transaction cleanly."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# Base DDL creates tables cleanly on both fresh and pre-v2.3 databases.
# Indexes on v2.3-added columns are created AFTER column migrations run in open().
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
    visibility_constraints_json TEXT,
    capture_policy TEXT NOT NULL DEFAULT 'normal',
    speaker_person_id TEXT,
    raw_content TEXT NOT NULL,
    parsed_json TEXT,
    provenance TEXT NOT NULL,
    context_tainted INTEGER NOT NULL DEFAULT 0,
    retention_class TEXT NOT NULL DEFAULT 'raw',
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
CREATE INDEX IF NOT EXISTS idx_stm_goal_id
    ON short_term_events(goal_id);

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
    visibility_constraints_json TEXT,
    retention_class TEXT NOT NULL DEFAULT 'approved_ltm',
    content_expires_at TEXT,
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
    visibility_constraints_json TEXT,
    participant_ids_json TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    provenance TEXT NOT NULL,
    retention_class TEXT NOT NULL DEFAULT 'approved_ltm',
    content_expires_at TEXT,
    importance_score REAL NOT NULL DEFAULT 0.5,
    episode_start TEXT NOT NULL,
    episode_end TEXT NOT NULL,
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);

CREATE TABLE IF NOT EXISTS source_anchors (
    source_id TEXT PRIMARY KEY,
    author_person_id TEXT,
    visibility_scope TEXT NOT NULL,
    retention_class TEXT NOT NULL,
    created_at TEXT NOT NULL,
    content_expires_at TEXT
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
    visibility_constraints_json TEXT,
    summary TEXT NOT NULL,
    preapproved_actions_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_goals_stream_status ON goals(stream_id, status);

CREATE TABLE IF NOT EXISTS preapproved_grants (
    grant_id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL,
    goal_version INTEGER NOT NULL,
    toolset TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    target_resource TEXT,
    canonical_args_json TEXT NOT NULL,
    authorized_by_person_id TEXT NOT NULL,
    remaining_uses INTEGER NOT NULL DEFAULT 1,
    authorized_at TEXT NOT NULL,
    expires_at TEXT,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS action_grant_claims (
    action_id TEXT PRIMARY KEY,
    grant_id TEXT NOT NULL,
    goal_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL
);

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
    consumed_grant_id TEXT,
    redacted_reason TEXT,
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
    created_at TEXT,
    label_json TEXT,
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
    audience_revision INTEGER NOT NULL DEFAULT 1,
    floor_holder_person_id TEXT,
    last_ai_utterance_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    reminder_id TEXT PRIMARY KEY,
    delivery_id TEXT,
    goal_id TEXT,
    source_event_id TEXT,
    owner_person_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    visibility_scope TEXT NOT NULL,
    text TEXT NOT NULL,
    due_at_utc TEXT,
    due_at_label TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    delivery_ack_at TEXT,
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

# Indexes on v2.3 columns/tables created after ALTER TABLE migrations succeed.
POST_MIGRATION_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_beliefs_expires ON belief_assertions(content_expires_at);
CREATE INDEX IF NOT EXISTS idx_episodes_expires ON ltm_episodes(content_expires_at);
CREATE INDEX IF NOT EXISTS idx_source_anchors_author ON source_anchors(author_person_id);
CREATE INDEX IF NOT EXISTS idx_preapproved_grants_goal ON preapproved_grants(goal_id);
CREATE INDEX IF NOT EXISTS idx_action_grant_claims_goal ON action_grant_claims(goal_id);
CREATE INDEX IF NOT EXISTS idx_action_grant_claims_grant ON action_grant_claims(grant_id);
"""

_V23_COLUMN_MIGRATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "short_term_events": (
        ("visibility_constraints_json", "TEXT"),
        ("capture_policy", "TEXT NOT NULL DEFAULT 'normal'"),
        ("context_tainted", "INTEGER NOT NULL DEFAULT 0"),
        ("retention_class", "TEXT NOT NULL DEFAULT 'raw'"),
    ),
    "belief_assertions": (
        ("visibility_constraints_json", "TEXT"),
        ("retention_class", "TEXT NOT NULL DEFAULT 'approved_ltm'"),
        ("content_expires_at", "TEXT"),
    ),
    "ltm_episodes": (
        ("visibility_constraints_json", "TEXT"),
        ("retention_class", "TEXT NOT NULL DEFAULT 'approved_ltm'"),
        ("content_expires_at", "TEXT"),
    ),
    "goals": (("visibility_constraints_json", "TEXT"),),
    "action_records": (
        ("consumed_grant_id", "TEXT"),
        ("redacted_reason", "TEXT"),
    ),
    "stream_situations": (("audience_revision", "INTEGER NOT NULL DEFAULT 1"),),
    "reminders": (
        ("delivery_id", "TEXT"),
        ("delivery_ack_at", "TEXT"),
    ),
    "watch_items": (
        ("created_at", "TEXT"),
        ("label_json", "TEXT"),
    ),
}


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
    visibility_constraints: tuple[str, ...] = ()
    capture_policy: CapturePolicy = CapturePolicy.NORMAL
    context_tainted: bool = False
    retention_class: RetentionClass = "raw"
    retention_expires_at: str | None = None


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
    delivery_id: str | None = None
    delivery_ack_at: str | None = None


@dataclass(frozen=True)
class SourceAnchor:
    """Content-free provenance anchor retained while authorized LTM outlives expired STM."""

    source_id: str
    author_person_id: str | None
    visibility_scope: str
    retention_class: RetentionClass
    created_at: str
    content_expires_at: str | None = None


@dataclass(frozen=True)
class StoredBeliefAssertion:
    """Bi-temporal LTM belief assertion row (Phase 1 fixture / Phase 2 memory)."""

    assertion_id: str
    subject_key: str
    predicate: str
    object_value: str
    assertion_status: str
    provenance: str
    visibility_scope: str
    confidence: float
    source_event_time: str
    valid_from: str
    recorded_at: str
    visibility_constraints: tuple[str, ...] = ()
    retention_class: RetentionClass = "approved_ltm"
    content_expires_at: str | None = None
    valid_until: str | None = None
    valid_time_precision: str = "exact"
    invalidated_at: str | None = None
    superseded_by_id: str | None = None


@dataclass(frozen=True)
class StoredLtmEpisode:
    """Consolidated LTM episode summary row (Phase 1 fixture / Phase 2 memory)."""

    episode_summary_id: str
    stream_id: str
    visibility_scope: str
    participant_ids: tuple[str, ...]
    summary_text: str
    provenance: str
    episode_start: str
    episode_end: str
    created_at: str
    visibility_constraints: tuple[str, ...] = ()
    retention_class: RetentionClass = "approved_ltm"
    content_expires_at: str | None = None
    importance_score: float = 0.5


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
            try:
                try:
                    await conn.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as exc:
                    if "within a transaction" not in str(exc).lower():
                        raise
                    try:
                        await asyncio.shield(conn.execute("ROLLBACK"))
                    except (sqlite3.OperationalError, asyncio.CancelledError):
                        pass
                    await conn.execute("BEGIN IMMEDIATE")
                yield conn
                await conn.execute("COMMIT")
            except BaseException:
                # Enqueue ROLLBACK unconditionally on aiosqlite's FIFO worker queue rather than
                # relying on main-thread `conn.in_transaction` (which can race with queued BEGIN).
                try:
                    await asyncio.shield(conn.execute("ROLLBACK"))
                except (sqlite3.OperationalError, asyncio.CancelledError):
                    pass
                raise

    async def checkpoint_wal_truncate(self, *, max_attempts: int = 3) -> bool:
        """Run PRAGMA wal_checkpoint(TRUNCATE) with short retries on busy and verify completion."""
        attempts = max(int(max_attempts), 1)
        for attempt in range(attempts):
            async with (
                self._write_lock,
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);") as cur,
            ):
                ckpt_row = await cur.fetchone()
            if ckpt_row is not None and ckpt_row[0] == 0 and ckpt_row[1] == ckpt_row[2]:
                return True
            if attempt + 1 < attempts:
                await asyncio.sleep(0.01)
        return False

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
        for batch in _chunked(clean):
            ph = ",".join("?" for _ in batch)
            async with self.conn.execute(
                f"SELECT 1 FROM {table} WHERE {id_col} IN ({ph}) "
                "AND tombstoned_at IS NOT NULL LIMIT 1",
                batch,
            ) as cur:
                if (await cur.fetchone()) is not None:
                    return True
        return False

    async def _migrate_schema(self, conn: aiosqlite.Connection) -> None:
        """Idempotently migrate pre-v2.3 databases to SCHEMA_VERSION = 2."""
        async with conn.execute("PRAGMA user_version;") as cur:
            row = await cur.fetchone()
        current_version = int(row[0]) if row is not None else 0

        # 1. Inspect existing tables and apply missing ALTER TABLE ADD COLUMN statements
        for table_name, columns in _V23_COLUMN_MIGRATIONS.items():
            async with conn.execute(f"PRAGMA table_info({table_name});") as cur:
                existing_cols = {str(r[1]) for r in await cur.fetchall()}
            for col_name, col_def in columns:
                if col_name not in existing_cols:
                    await conn.execute(
                        f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};"
                    )

        # 2. Ensure post-migration indexes exist on all v2.3 columns/tables
        await conn.executescript(POST_MIGRATION_INDEX_SQL)

        # 3. Backfill legacy rows conservatively inside one atomic transaction
        await conn.execute("BEGIN IMMEDIATE")
        try:
            # Backfill missing visibility_constraints_json fail-closed on legacy rows
            for table_name, pk_col in (
                ("short_term_events", "event_id"),
                ("belief_assertions", "assertion_id"),
                ("ltm_episodes", "episode_summary_id"),
                ("goals", "goal_id"),
            ):
                async with conn.execute(
                    f"SELECT {pk_col}, visibility_scope FROM {table_name} "
                    "WHERE visibility_constraints_json IS NULL"
                ) as cur:
                    legacy_rows = await cur.fetchall()
                for pk_val, vis_scope in legacy_rows:
                    constraints = _normalize_visibility_constraints(vis_scope)
                    await conn.execute(
                        f"UPDATE {table_name} SET visibility_constraints_json = ? "
                        f"WHERE {pk_col} = ?",
                        (json.dumps(list(constraints)), pk_val),
                    )

            # Legacy efference copies created before v2.3 belong to 'derived' retention class
            if current_version < SCHEMA_VERSION:
                await conn.execute(
                    """
                    UPDATE short_term_events
                    SET retention_class = 'derived'
                    WHERE is_efference_copy = 1 AND retention_class = 'raw'
                    """
                )

            # Map legacy reminders.status='fired' -> 'delivered' + deterministic delivery_id
            await conn.execute(
                """
                UPDATE reminders
                SET status = 'delivered',
                    delivery_id = COALESCE(delivery_id, reminder_id)
                WHERE status = 'fired'
                """
            )

            # Sync legacy goals.preapproved_actions_json into preapproved_grants if absent
            async with conn.execute(
                """
                SELECT goal_id, goal_version, preapproved_actions_json, status, updated_at
                FROM goals
                WHERE tombstoned_at IS NULL
                  AND preapproved_actions_json IS NOT NULL
                  AND preapproved_actions_json != '[]'
                """
            ) as cur:
                goal_rows = await cur.fetchall()

            for gid, gver, pre_json, gstatus, gupdated in goal_rows:
                async with conn.execute(
                    "SELECT 1 FROM preapproved_grants WHERE goal_id = ? LIMIT 1",
                    (gid,),
                ) as cur_exists:
                    if (await cur_exists.fetchone()) is not None:
                        continue
                try:
                    raw_items = json.loads(pre_json) if pre_json else []
                except (TypeError, ValueError):
                    raw_items = []
                if not isinstance(raw_items, list) or not raw_items:
                    continue
                migrated_grants: list[PreApprovedAction] = []
                for idx, item in enumerate(raw_items):
                    if not isinstance(item, dict):
                        continue
                    patched = dict(item)
                    if "grant_id" not in patched or not patched["grant_id"]:
                        patched["grant_id"] = str(
                            uuid5(NAMESPACE_URL, f"cat-ai:legacy-grant:{gid}:{idx}")
                        )
                    if "goal_version" not in patched or patched["goal_version"] is None:
                        patched["goal_version"] = int(gver)
                    if gstatus in _TERMINAL_GOAL_STATUSES and not patched.get("revoked_at"):
                        patched["revoked_at"] = gupdated
                    grant = PreApprovedAction.model_validate(patched)
                    migrated_grants.append(grant)
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO preapproved_grants (
                            grant_id, goal_id, goal_version, toolset, tool_name,
                            target_resource, canonical_args_json, authorized_by_person_id,
                            remaining_uses, authorized_at, expires_at, revoked_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(grant.grant_id),
                            str(gid),
                            grant.goal_version,
                            grant.toolset,
                            grant.tool_name,
                            grant.target_resource,
                            json.dumps(grant.arguments, sort_keys=True),
                            grant.authorized_by_person_id,
                            grant.remaining_uses,
                            to_utc_iso(grant.authorized_at),
                            to_utc_iso(grant.expires_at) if grant.expires_at else None,
                            to_utc_iso(grant.revoked_at) if grant.revoked_at else None,
                        ),
                    )
                if migrated_grants:
                    await conn.execute(
                        "UPDATE goals SET preapproved_actions_json = ? WHERE goal_id = ?",
                        (
                            json.dumps([g.model_dump(mode="json") for g in migrated_grants]),
                            gid,
                        ),
                    )

            await conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                await conn.execute("ROLLBACK")
            raise

        if current_version < SCHEMA_VERSION:
            await conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
        try:
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.execute("PRAGMA busy_timeout = 5000;")
            await conn.execute("PRAGMA secure_delete = ON;")
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.executescript(SCHEMA_SQL)
            await self._migrate_schema(conn)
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
        """Return ALL distinct persons matching alias or display_name, ordered by max confidence DESC."""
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
        out: dict[str, PermissionTier] = {}
        for batch in _chunked(person_ids):
            ph = ",".join("?" for _ in batch)
            async with self.read_conn.execute(
                f"SELECT person_id, permission_tier FROM persons WHERE person_id IN ({ph})",
                batch,
            ) as cur:
                for r in await cur.fetchall():
                    out[r[0]] = PermissionTier(r[1])
        return out

    # ------------------------------------------------------------------
    # Raw Short-Term Events + FTS5 + Derivation Lineage
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_stored_event(r: tuple[Any, ...]) -> StoredEvent:
        vis_constraints = _parse_visibility_constraints_json(r[10], r[4])
        raw_cap = str(r[11]) if r[11] else CapturePolicy.NORMAL.value
        try:
            cap_policy = CapturePolicy(raw_cap)
        except ValueError:
            cap_policy = CapturePolicy.NO_STORE
        ret_class: RetentionClass = (
            r[13] if r[13] in ("raw", "derived", "approved_ltm") else "raw"
        )
        return StoredEvent(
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
            visibility_constraints=vis_constraints,
            capture_policy=cap_policy,
            context_tainted=bool(r[12]),
            retention_class=ret_class,
            retention_expires_at=r[14],
        )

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
        visibility_constraints: Sequence[str] | None = None,
        context_tainted: bool = False,
        retention_class: RetentionClass | None = None,
    ) -> bool:
        if capture_policy == CapturePolicy.NO_STORE:
            return False
        ts = to_utc_iso(event_timestamp)
        exp = to_utc_iso(retention_expires_at) if retention_expires_at is not None else None
        norm_constraints = _normalize_visibility_constraints(
            visibility_scope, visibility_constraints
        )
        eff_retention_class: RetentionClass = (
            retention_class
            if retention_class is not None
            else ("derived" if is_efference_copy else "raw")
        )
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
                    visibility_constraints_json, capture_policy, speaker_person_id,
                    raw_content, parsed_json, provenance, context_tainted,
                    retention_class, is_efference_copy, trainable, event_timestamp,
                    retention_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    trace_id,
                    goal_id,
                    stream_id,
                    visibility_scope,
                    json.dumps(list(norm_constraints)),
                    capture_policy.value,
                    speaker_person_id,
                    raw_content,
                    json.dumps(parsed_json, default=str) if parsed_json is not None else None,
                    provenance,
                    1 if context_tainted else 0,
                    eff_retention_class,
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

    async def get_short_term_event(self, event_id: str) -> StoredEvent | None:
        async with self.read_conn.execute(
            """
            SELECT event_id, trace_id, goal_id, stream_id, visibility_scope,
                   speaker_person_id, raw_content, provenance, is_efference_copy,
                   event_timestamp, visibility_constraints_json, capture_policy,
                   context_tainted, retention_class, retention_expires_at
            FROM short_term_events
            WHERE event_id = ? AND tombstoned_at IS NULL
            """,
            (event_id,),
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_stored_event(row) if row is not None else None

    async def update_short_term_event_parsed(
        self, event_id: str, parsed_json: dict[str, Any]
    ) -> bool:
        """Persist Stage 2 FullParseLLMOutput onto an existing non-tombstoned STM row."""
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
        if not query.strip() or not allowed_visibility_scopes or limit <= 0:
            return []
        tokens = [
            "".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-"))
            for tok in query.split()
        ]
        safe_tokens = [f'"{t}"' for t in tokens if t]
        if not safe_tokens:
            return []
        joiner = " AND " if require_all_tokens else " OR "
        fts_query = joiner.join(safe_tokens)
        allowed_set = set(allowed_visibility_scopes)
        placeholders = ",".join("?" for _ in allowed_visibility_scopes)
        fetch_limit = max(limit * 4, limit + 16)
        async with self.read_conn.execute(
            f"""
            SELECT e.event_id, e.trace_id, e.goal_id, e.stream_id, e.visibility_scope,
                   e.speaker_person_id, e.raw_content, e.provenance,
                   e.is_efference_copy, e.event_timestamp,
                   e.visibility_constraints_json, e.capture_policy,
                   e.context_tainted, e.retention_class, e.retention_expires_at
            FROM short_term_events_fts f
            JOIN short_term_events e ON e.event_id = f.event_id
            WHERE short_term_events_fts MATCH ?
              AND e.tombstoned_at IS NULL
              AND e.visibility_scope IN ({placeholders})
            ORDER BY bm25(short_term_events_fts)
            LIMIT ?
            """,
            [fts_query, *allowed_visibility_scopes, fetch_limit],
        ) as cur:
            rows = await cur.fetchall()
        results: list[StoredEvent] = []
        for r in rows:
            ev = self._row_to_stored_event(r)
            if ev.visibility_constraints and all(
                c in allowed_set for c in ev.visibility_constraints
            ):
                results.append(ev)
                if len(results) >= limit:
                    break
        return results

    async def recent_stm_events(
        self,
        *,
        stream_id: str,
        allowed_visibility_scopes: tuple[str, ...],
        limit: int = 12,
    ) -> list[StoredEvent]:
        if not allowed_visibility_scopes or limit <= 0:
            return []
        allowed_set = set(allowed_visibility_scopes)
        placeholders = ",".join("?" for _ in allowed_visibility_scopes)
        fetch_limit = max(limit * 4, limit + 16)
        async with self.read_conn.execute(
            f"""
            SELECT event_id, trace_id, goal_id, stream_id, visibility_scope,
                   speaker_person_id, raw_content, provenance,
                   is_efference_copy, event_timestamp,
                   visibility_constraints_json, capture_policy,
                   context_tainted, retention_class, retention_expires_at
            FROM short_term_events
            WHERE stream_id = ?
              AND tombstoned_at IS NULL
              AND visibility_scope IN ({placeholders})
            ORDER BY event_timestamp DESC
            LIMIT ?
            """,
            [stream_id, *allowed_visibility_scopes, fetch_limit],
        ) as cur:
            rows = await cur.fetchall()
        filtered: list[StoredEvent] = []
        for r in rows:
            ev = self._row_to_stored_event(r)
            if ev.visibility_constraints and all(
                c in allowed_set for c in ev.visibility_constraints
            ):
                filtered.append(ev)
                if len(filtered) >= limit:
                    break
        filtered.reverse()
        return filtered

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
        """Walk DERIVATION_EDGES breadth-first in <=500-ID batches grouped by child_kind."""
        visited: set[str] = {str(r) for r in root_ids if r}
        frontier: list[str] = list(visited)
        by_kind: dict[str, set[str]] = {}
        while frontier:
            next_frontier: list[str] = []
            for batch in _chunked(frontier):
                ph = ",".join("?" for _ in batch)
                async with self.conn.execute(
                    f"SELECT child_id, child_kind FROM derivation_edges WHERE parent_id IN ({ph})",
                    batch,
                ) as cur:
                    rows = await cur.fetchall()
                for child_id, child_kind in rows:
                    cid = str(child_id)
                    by_kind.setdefault(str(child_kind), set()).add(cid)
                    if cid not in visited:
                        visited.add(cid)
                        next_frontier.append(cid)
            frontier = next_frontier
        return by_kind

    # ------------------------------------------------------------------
    # Source Anchors & Phase 1 LTM Fixture Helpers (HIGH-3 / P5)
    # ------------------------------------------------------------------

    async def upsert_source_anchor(
        self,
        anchor: SourceAnchor | None = None,
        *,
        source_id: str | None = None,
        author_person_id: str | None = None,
        visibility_scope: str | None = None,
        retention_class: RetentionClass = "approved_ltm",
        created_at: datetime | str | None = None,
        content_expires_at: datetime | str | None = None,
    ) -> SourceAnchor:
        now_dt = utc_now()
        if anchor is None:
            if not source_id or not visibility_scope:
                raise ValueError("upsert_source_anchor requires SourceAnchor or source_id + visibility_scope.")
            anchor = SourceAnchor(
                source_id=str(source_id),
                author_person_id=author_person_id,
                visibility_scope=visibility_scope,
                retention_class=retention_class,
                created_at=_normalize_iso_req(created_at, now_dt),
                content_expires_at=_normalize_iso_opt(content_expires_at),
            )
        async with self.transaction() as conn:
            await self._upsert_source_anchor_in_tx(conn, anchor)
        return anchor

    @staticmethod
    async def _upsert_source_anchor_in_tx(
        conn: aiosqlite.Connection, anchor: SourceAnchor
    ) -> None:
        await conn.execute(
            """
            INSERT INTO source_anchors (
                source_id, author_person_id, visibility_scope, retention_class,
                created_at, content_expires_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                author_person_id = COALESCE(source_anchors.author_person_id, excluded.author_person_id),
                visibility_scope = excluded.visibility_scope,
                retention_class = excluded.retention_class,
                content_expires_at = CASE
                    WHEN source_anchors.content_expires_at IS NULL THEN excluded.content_expires_at
                    WHEN excluded.content_expires_at IS NULL THEN source_anchors.content_expires_at
                    WHEN excluded.content_expires_at < source_anchors.content_expires_at
                        THEN excluded.content_expires_at
                    ELSE source_anchors.content_expires_at
                END
            """,
            (
                anchor.source_id,
                anchor.author_person_id,
                anchor.visibility_scope,
                anchor.retention_class,
                anchor.created_at,
                anchor.content_expires_at,
            ),
        )

    async def get_source_anchor(self, source_id: str) -> SourceAnchor | None:
        async with self.read_conn.execute(
            """
            SELECT source_id, author_person_id, visibility_scope, retention_class,
                   created_at, content_expires_at
            FROM source_anchors
            WHERE source_id = ?
            """,
            (source_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return SourceAnchor(
            source_id=row[0],
            author_person_id=row[1],
            visibility_scope=row[2],
            retention_class=row[3],
            created_at=row[4],
            content_expires_at=row[5],
        )

    async def find_source_anchors_by_author(self, author_person_id: str) -> list[SourceAnchor]:
        async with self.read_conn.execute(
            """
            SELECT source_id, author_person_id, visibility_scope, retention_class,
                   created_at, content_expires_at
            FROM source_anchors
            WHERE author_person_id = ?
            ORDER BY created_at ASC, source_id ASC
            """,
            (author_person_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [
            SourceAnchor(
                source_id=r[0],
                author_person_id=r[1],
                visibility_scope=r[2],
                retention_class=r[3],
                created_at=r[4],
                content_expires_at=r[5],
            )
            for r in rows
        ]

    @staticmethod
    async def _is_node_live_in_tx(
        conn: aiosqlite.Connection, kind: str, node_ids: set[str]
    ) -> set[str]:
        table_map = {
            "belief_assertion": ("belief_assertions", "assertion_id"),
            "ltm_episode": ("ltm_episodes", "episode_summary_id"),
            "short_term_event": ("short_term_events", "event_id"),
            "goal": ("goals", "goal_id"),
            "watch_item": ("watch_items", "watch_id"),
            "reminder": ("reminders", "reminder_id"),
            "action_record": ("action_records", "action_id"),
        }
        entry = table_map.get(kind)
        if entry is None or not node_ids:
            return set()
        table, pk_col = entry
        live: set[str] = set()
        for batch in _chunked(node_ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"SELECT {pk_col} FROM {table} WHERE {pk_col} IN ({ph}) AND tombstoned_at IS NULL",
                batch,
            ) as cur:
                live |= {str(r[0]) for r in await cur.fetchall()}
        return live

    async def _gc_orphan_source_anchors_in_tx(
        self, conn: aiosqlite.Connection
    ) -> tuple[int, int]:
        """
        Remove every source_anchor that has zero non-tombstoned surviving descendants,
        plus any obsolete edges attached to removed anchors. Returns (anchors_removed, edges_deleted).
        """
        async with conn.execute("SELECT source_id FROM source_anchors") as cur:
            anchor_ids = [str(r[0]) for r in await cur.fetchall()]
        if not anchor_ids:
            return 0, 0

        # Collect direct/transitive descendants per anchor
        orphan_ids: list[str] = []
        for aid in anchor_ids:
            descendants = await self.collect_descendants([aid])
            has_live = False
            for kind, ids in descendants.items():
                if await self._is_node_live_in_tx(conn, kind, ids):
                    has_live = True
                    break
            if not has_live:
                orphan_ids.append(aid)

        if not orphan_ids:
            return 0, 0

        anchors_removed = 0
        edges_deleted = 0
        for batch in _chunked(orphan_ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"DELETE FROM source_anchors WHERE source_id IN ({ph})",
                batch,
            ) as cur:
                anchors_removed += cur.rowcount
            async with conn.execute(
                f"DELETE FROM derivation_edges WHERE parent_id IN ({ph})",
                batch,
            ) as cur:
                edges_deleted += cur.rowcount
            async with conn.execute(
                f"DELETE FROM derivation_edges WHERE child_id IN ({ph})",
                batch,
            ) as cur:
                edges_deleted += cur.rowcount
        return anchors_removed, edges_deleted

    async def gc_orphan_source_anchors(self) -> int:
        """Delete source_anchors with zero surviving descendants and clean obsolete edges."""
        async with self.transaction() as conn:
            removed, _ = await self._gc_orphan_source_anchors_in_tx(conn)
        return removed

    async def upsert_belief_assertion(
        self,
        *,
        assertion_id: str,
        subject_key: str,
        predicate: str,
        object_value: str,
        provenance: str = "user_stated",
        visibility_scope: str = "household",
        visibility_constraints: Sequence[str] | None = None,
        retention_class: RetentionClass = "approved_ltm",
        content_expires_at: datetime | str | None = None,
        confidence: float = 0.8,
        source_event_time: datetime | str | None = None,
        valid_from: datetime | str | None = None,
        valid_until: datetime | str | None = None,
        valid_time_precision: str = "exact",
        recorded_at: datetime | str | None = None,
        assertion_status: str = "active",
        source_event_ids: Sequence[str] = (),
    ) -> bool:
        now_dt = utc_now()
        src_iso = _normalize_iso_req(source_event_time, now_dt)
        vf_iso = _normalize_iso_req(valid_from, datetime.fromisoformat(src_iso))
        vu_iso = _normalize_iso_opt(valid_until)
        rec_iso = _normalize_iso_req(recorded_at, now_dt)
        exp_iso = _normalize_iso_opt(content_expires_at)
        norm_constraints = _normalize_visibility_constraints(
            visibility_scope, visibility_constraints
        )
        src_list = [str(e) for e in source_event_ids if e]
        async with self.transaction() as conn:
            if self._is_fenced([assertion_id, *src_list]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", src_list):
                return False
            async with conn.execute(
                """
                INSERT INTO belief_assertions (
                    assertion_id, subject_key, predicate, object_value, assertion_status,
                    provenance, visibility_scope, visibility_constraints_json,
                    retention_class, content_expires_at, confidence, source_event_time,
                    valid_from, valid_until, valid_time_precision, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(assertion_id) DO UPDATE SET
                    subject_key = excluded.subject_key,
                    predicate = excluded.predicate,
                    object_value = excluded.object_value,
                    assertion_status = excluded.assertion_status,
                    visibility_scope = excluded.visibility_scope,
                    visibility_constraints_json = excluded.visibility_constraints_json,
                    retention_class = excluded.retention_class,
                    content_expires_at = CASE
                        WHEN belief_assertions.content_expires_at IS NULL
                            THEN excluded.content_expires_at
                        WHEN excluded.content_expires_at IS NULL
                            THEN belief_assertions.content_expires_at
                        WHEN excluded.content_expires_at < belief_assertions.content_expires_at
                            THEN excluded.content_expires_at
                        ELSE belief_assertions.content_expires_at
                    END,
                    confidence = excluded.confidence
                WHERE belief_assertions.tombstoned_at IS NULL
                """,
                (
                    assertion_id,
                    subject_key,
                    predicate,
                    object_value,
                    assertion_status,
                    provenance,
                    visibility_scope,
                    json.dumps(list(norm_constraints)),
                    retention_class,
                    exp_iso,
                    float(confidence),
                    src_iso,
                    vf_iso,
                    vu_iso,
                    valid_time_precision,
                    rec_iso,
                ),
            ) as cur:
                if cur.rowcount <= 0:
                    return False
            for sid in src_list:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO derivation_edges (
                        parent_id, parent_kind, child_id, child_kind, created_at
                    ) VALUES (?, 'short_term_event', ?, 'belief_assertion', ?)
                    """,
                    (sid, assertion_id, rec_iso),
                )
        return True

    async def list_belief_assertions(
        self,
        *,
        allowed_visibility_scopes: Sequence[str] | None = None,
        include_expired: bool = False,
        now: datetime | None = None,
    ) -> list[StoredBeliefAssertion]:
        if allowed_visibility_scopes is not None and not allowed_visibility_scopes:
            return []
        clauses = ["tombstoned_at IS NULL"]
        params: list[Any] = []
        if not include_expired:
            effective_now = now if now is not None else utc_now()
            clauses.append("(content_expires_at IS NULL OR content_expires_at > ?)")
            params.append(to_utc_iso(effective_now))
        where = " AND ".join(clauses)
        async with self.read_conn.execute(
            f"""
            SELECT assertion_id, subject_key, predicate, object_value, assertion_status,
                   provenance, visibility_scope, visibility_constraints_json,
                   retention_class, content_expires_at, confidence, source_event_time,
                   valid_from, valid_until, valid_time_precision, recorded_at,
                   invalidated_at, superseded_by_id
            FROM belief_assertions
            WHERE {where}
            ORDER BY recorded_at ASC, assertion_id ASC
            """,
            params,
        ) as cur:
            rows = await cur.fetchall()
        allowed_set = set(allowed_visibility_scopes) if allowed_visibility_scopes is not None else None
        out: list[StoredBeliefAssertion] = []
        for r in rows:
            constraints = _parse_visibility_constraints_json(r[7], r[6])
            if allowed_set is not None and not all(c in allowed_set for c in constraints):
                continue
            out.append(
                StoredBeliefAssertion(
                    assertion_id=r[0],
                    subject_key=r[1],
                    predicate=r[2],
                    object_value=r[3],
                    assertion_status=r[4],
                    provenance=r[5],
                    visibility_scope=r[6],
                    visibility_constraints=constraints,
                    retention_class=r[8],
                    content_expires_at=r[9],
                    confidence=float(r[10]),
                    source_event_time=r[11],
                    valid_from=r[12],
                    valid_until=r[13],
                    valid_time_precision=r[14],
                    recorded_at=r[15],
                    invalidated_at=r[16],
                    superseded_by_id=r[17],
                )
            )
        return out

    async def upsert_ltm_episode(
        self,
        *,
        episode_summary_id: str,
        stream_id: str,
        visibility_scope: str,
        participant_ids: Sequence[str],
        summary_text: str,
        provenance: str = "user_stated",
        visibility_constraints: Sequence[str] | None = None,
        retention_class: RetentionClass = "approved_ltm",
        content_expires_at: datetime | str | None = None,
        importance_score: float = 0.5,
        episode_start: datetime | str | None = None,
        episode_end: datetime | str | None = None,
        created_at: datetime | str | None = None,
        source_event_ids: Sequence[str] = (),
    ) -> bool:
        now_dt = utc_now()
        start_iso = _normalize_iso_req(episode_start, now_dt)
        end_iso = _normalize_iso_req(episode_end, datetime.fromisoformat(start_iso))
        created_iso = _normalize_iso_req(created_at, now_dt)
        exp_iso = _normalize_iso_opt(content_expires_at)
        norm_constraints = _normalize_visibility_constraints(
            visibility_scope, visibility_constraints
        )
        src_list = [str(e) for e in source_event_ids if e]
        async with self.transaction() as conn:
            if self._is_fenced([episode_summary_id, *src_list]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", src_list):
                return False
            async with conn.execute(
                """
                INSERT INTO ltm_episodes (
                    episode_summary_id, stream_id, visibility_scope,
                    visibility_constraints_json, participant_ids_json, summary_text,
                    provenance, retention_class, content_expires_at, importance_score,
                    episode_start, episode_end, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_summary_id) DO UPDATE SET
                    visibility_scope = excluded.visibility_scope,
                    visibility_constraints_json = excluded.visibility_constraints_json,
                    participant_ids_json = excluded.participant_ids_json,
                    summary_text = excluded.summary_text,
                    retention_class = excluded.retention_class,
                    content_expires_at = CASE
                        WHEN ltm_episodes.content_expires_at IS NULL
                            THEN excluded.content_expires_at
                        WHEN excluded.content_expires_at IS NULL
                            THEN ltm_episodes.content_expires_at
                        WHEN excluded.content_expires_at < ltm_episodes.content_expires_at
                            THEN excluded.content_expires_at
                        ELSE ltm_episodes.content_expires_at
                    END,
                    importance_score = excluded.importance_score
                WHERE ltm_episodes.tombstoned_at IS NULL
                """,
                (
                    episode_summary_id,
                    stream_id,
                    visibility_scope,
                    json.dumps(list(norm_constraints)),
                    json.dumps(list(participant_ids)),
                    summary_text,
                    provenance,
                    retention_class,
                    exp_iso,
                    float(importance_score),
                    start_iso,
                    end_iso,
                    created_iso,
                ),
            ) as cur:
                if cur.rowcount <= 0:
                    return False
            for sid in src_list:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO derivation_edges (
                        parent_id, parent_kind, child_id, child_kind, created_at
                    ) VALUES (?, 'short_term_event', ?, 'ltm_episode', ?)
                    """,
                    (sid, episode_summary_id, created_iso),
                )
        return True

    async def list_ltm_episodes(
        self,
        *,
        allowed_visibility_scopes: Sequence[str] | None = None,
        include_expired: bool = False,
        now: datetime | None = None,
    ) -> list[StoredLtmEpisode]:
        if allowed_visibility_scopes is not None and not allowed_visibility_scopes:
            return []
        clauses = ["tombstoned_at IS NULL"]
        params: list[Any] = []
        if not include_expired:
            effective_now = now if now is not None else utc_now()
            clauses.append("(content_expires_at IS NULL OR content_expires_at > ?)")
            params.append(to_utc_iso(effective_now))
        where = " AND ".join(clauses)
        async with self.read_conn.execute(
            f"""
            SELECT episode_summary_id, stream_id, visibility_scope,
                   visibility_constraints_json, participant_ids_json, summary_text,
                   provenance, retention_class, content_expires_at, importance_score,
                   episode_start, episode_end, created_at
            FROM ltm_episodes
            WHERE {where}
            ORDER BY created_at ASC, episode_summary_id ASC
            """,
            params,
        ) as cur:
            rows = await cur.fetchall()
        allowed_set = set(allowed_visibility_scopes) if allowed_visibility_scopes is not None else None
        out: list[StoredLtmEpisode] = []
        for r in rows:
            constraints = _parse_visibility_constraints_json(r[3], r[2])
            if allowed_set is not None and not all(c in allowed_set for c in constraints):
                continue
            out.append(
                StoredLtmEpisode(
                    episode_summary_id=r[0],
                    stream_id=r[1],
                    visibility_scope=r[2],
                    visibility_constraints=constraints,
                    participant_ids=tuple(json.loads(r[4])) if r[4] else (),
                    summary_text=r[5],
                    provenance=r[6],
                    retention_class=r[7],
                    content_expires_at=r[8],
                    importance_score=float(r[9]),
                    episode_start=r[10],
                    episode_end=r[11],
                    created_at=r[12],
                )
            )
        return out

    # ------------------------------------------------------------------
    # Goals, Bounded PreApprovedAction Grants, Atomic Dispatch Claims & Confirmations
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_preapproved_grant(r: tuple[Any, ...]) -> PreApprovedAction:
        return PreApprovedAction(
            grant_id=UUID(r[0]),
            goal_version=int(r[1]),
            toolset=r[2],
            tool_name=r[3],
            target_resource=r[4],
            arguments=json.loads(r[5]) if r[5] else {},
            authorized_by_person_id=r[6],
            remaining_uses=int(r[7]),
            authorized_at=datetime.fromisoformat(r[8]),
            expires_at=datetime.fromisoformat(r[9]) if r[9] else None,
            revoked_at=datetime.fromisoformat(r[10]) if r[10] else None,
        )

    async def _list_preapproved_grants_with_conn(
        self, conn: aiosqlite.Connection, goal_id: UUID | str
    ) -> tuple[PreApprovedAction, ...]:
        async with conn.execute(
            """
            SELECT grant_id, goal_version, toolset, tool_name, target_resource,
                   canonical_args_json, authorized_by_person_id, remaining_uses,
                   authorized_at, expires_at, revoked_at
            FROM preapproved_grants
            WHERE goal_id = ?
            ORDER BY authorized_at ASC, grant_id ASC
            """,
            (str(goal_id),),
        ) as cur:
            rows = await cur.fetchall()
        return tuple(self._row_to_preapproved_grant(r) for r in rows)

    async def _refresh_goal_grants_json_in_tx(
        self, conn: aiosqlite.Connection, goal_id: UUID | str
    ) -> None:
        grants = await self._list_preapproved_grants_with_conn(conn, goal_id)
        if not grants:
            return
        await conn.execute(
            """
            UPDATE goals
            SET preapproved_actions_json = ?
            WHERE goal_id = ? AND tombstoned_at IS NULL
            """,
            (json.dumps([g.model_dump(mode="json") for g in grants]), str(goal_id)),
        )

    async def _sync_preapproved_grants_in_tx(
        self,
        conn: aiosqlite.Connection,
        goal_id: UUID | str,
        goal_version: int,
        grants: Sequence[PreApprovedAction],
    ) -> None:
        """
        Upsert PreApprovedAction grants into `preapproved_grants` monotonically:
        NEVER increases remaining_uses, NEVER clears revoked_at, and NEVER extends expires_at.
        """
        gid = str(goal_id)
        for grant in grants:
            eff_version = int(grant.goal_version) if grant.goal_version else int(goal_version)
            await conn.execute(
                """
                INSERT INTO preapproved_grants (
                    grant_id, goal_id, goal_version, toolset, tool_name, target_resource,
                    canonical_args_json, authorized_by_person_id, remaining_uses,
                    authorized_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(grant_id) DO UPDATE SET
                    remaining_uses = MIN(preapproved_grants.remaining_uses, excluded.remaining_uses),
                    revoked_at = COALESCE(preapproved_grants.revoked_at, excluded.revoked_at),
                    expires_at = CASE
                        WHEN preapproved_grants.expires_at IS NULL THEN excluded.expires_at
                        WHEN excluded.expires_at IS NULL THEN preapproved_grants.expires_at
                        WHEN excluded.expires_at < preapproved_grants.expires_at
                            THEN excluded.expires_at
                        ELSE preapproved_grants.expires_at
                    END
                """,
                (
                    str(grant.grant_id),
                    gid,
                    eff_version,
                    grant.toolset,
                    grant.tool_name,
                    grant.target_resource,
                    json.dumps(grant.arguments, sort_keys=True),
                    grant.authorized_by_person_id,
                    int(grant.remaining_uses),
                    to_utc_iso(grant.authorized_at),
                    to_utc_iso(grant.expires_at) if grant.expires_at else None,
                    to_utc_iso(grant.revoked_at) if grant.revoked_at else None,
                ),
            )
        await self._refresh_goal_grants_json_in_tx(conn, gid)

    async def sync_preapproved_grants(
        self, goal_id: UUID, goal_version: int, grants: Sequence[PreApprovedAction]
    ) -> None:
        async with self.transaction() as conn:
            if self._is_fenced([str(goal_id)]):
                return
            if await self._any_row_tombstoned("goals", "goal_id", [str(goal_id)]):
                return
            await self._sync_preapproved_grants_in_tx(conn, goal_id, goal_version, grants)

    async def list_preapproved_grants(self, goal_id: UUID) -> tuple[PreApprovedAction, ...]:
        async with self.read_conn.execute(
            "SELECT tombstoned_at FROM goals WHERE goal_id = ?",
            (str(goal_id),),
        ) as cur:
            row = await cur.fetchone()
        if row is not None and row[0] is not None:
            return ()
        return await self._list_preapproved_grants_with_conn(self.read_conn, goal_id)

    async def revoke_goal_grants(self, goal_id: UUID, *, now: datetime | None = None) -> int:
        ts = to_utc_iso(now or utc_now())
        async with self.transaction() as conn:
            async with conn.execute(
                """
                UPDATE preapproved_grants
                SET revoked_at = ?
                WHERE goal_id = ? AND revoked_at IS NULL
                """,
                (ts, str(goal_id)),
            ) as cur:
                revoked = cur.rowcount
            await self._refresh_goal_grants_json_in_tx(conn, goal_id)
        return revoked

    async def upsert_goal(
        self, goal: GoalRecord, *, source_event_ids: Sequence[str] = ()
    ) -> bool:
        """
        Persist or update a GoalRecord, preventing equal/lower-version stale writes from
        regressing version or resurrecting terminal (`cancelled`, `superseded`, `completed`) goals.
        """
        vis_constraints = _normalize_visibility_constraints(
            goal.visibility_scope, goal.visibility_constraints or None
        )
        preapproved_json = json.dumps(
            [p.model_dump(mode="json") for p in goal.preapproved_actions]
        )
        updated_iso = to_utc_iso(goal.updated_at)
        async with self.transaction() as conn:
            if self._is_fenced([str(goal.goal_id), *(str(e) for e in source_event_ids)]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", source_event_ids):
                return False
            async with conn.execute(
                """
                INSERT INTO goals (
                    goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                    visibility_constraints_json, summary, preapproved_actions_json,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(goal_id) DO UPDATE SET
                    goal_version = excluded.goal_version,
                    visibility_scope = excluded.visibility_scope,
                    visibility_constraints_json = excluded.visibility_constraints_json,
                    summary = excluded.summary,
                    preapproved_actions_json = excluded.preapproved_actions_json,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                WHERE goals.tombstoned_at IS NULL
                  AND excluded.goal_version >= goals.goal_version
                  AND (
                      goals.status NOT IN ('cancelled', 'superseded', 'completed')
                      OR (
                          excluded.status IN ('cancelled', 'superseded', 'completed')
                          AND excluded.goal_version > goals.goal_version
                      )
                  )
                """,
                (
                    str(goal.goal_id),
                    goal.goal_version,
                    goal.stream_id,
                    goal.owner_person_id,
                    goal.visibility_scope,
                    json.dumps(list(vis_constraints)),
                    goal.summary,
                    preapproved_json,
                    goal.status,
                    to_utc_iso(goal.created_at),
                    updated_iso,
                ),
            ) as cur:
                if cur.rowcount <= 0:
                    return False

            if goal.preapproved_actions:
                await self._sync_preapproved_grants_in_tx(
                    conn, goal.goal_id, goal.goal_version, goal.preapproved_actions
                )
            if goal.status in _TERMINAL_GOAL_STATUSES:
                await conn.execute(
                    """
                    UPDATE preapproved_grants
                    SET revoked_at = COALESCE(revoked_at, ?)
                    WHERE goal_id = ?
                    """,
                    (updated_iso, str(goal.goal_id)),
                )
            await self._refresh_goal_grants_json_in_tx(conn, goal.goal_id)
            return True

    async def upsert_goal_cas(
        self,
        goal: GoalRecord,
        *,
        expected_version: int | None = None,
        allowed_statuses: Sequence[str] | None = None,
        source_event_ids: Sequence[str] = (),
    ) -> bool:
        """
        Compare-and-swap goal persistence (M5, ADD-1):
        - `expected_version is None`: insert-only (rejects if goal_id already exists).
        - `expected_version is not None`: conditional UPDATE matching exact `goal_version`
          and `allowed_statuses` (never resurrecting terminal goals or regressing version).
        """
        vis_constraints = _normalize_visibility_constraints(
            goal.visibility_scope, goal.visibility_constraints or None
        )
        preapproved_json = json.dumps(
            [p.model_dump(mode="json") for p in goal.preapproved_actions]
        )
        updated_iso = to_utc_iso(goal.updated_at)
        async with self.transaction() as conn:
            if self._is_fenced([str(goal.goal_id), *(str(e) for e in source_event_ids)]):
                return False
            if await self._any_row_tombstoned("short_term_events", "event_id", source_event_ids):
                return False

            if expected_version is None:
                async with conn.execute(
                    """
                    INSERT OR IGNORE INTO goals (
                        goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                        visibility_constraints_json, summary, preapproved_actions_json,
                        status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(goal.goal_id),
                        goal.goal_version,
                        goal.stream_id,
                        goal.owner_person_id,
                        goal.visibility_scope,
                        json.dumps(list(vis_constraints)),
                        goal.summary,
                        preapproved_json,
                        goal.status,
                        to_utc_iso(goal.created_at),
                        updated_iso,
                    ),
                ) as cur:
                    if cur.rowcount <= 0:
                        return False
            else:
                if goal.goal_version < expected_version:
                    return False
                params: list[Any] = [
                    goal.goal_version,
                    goal.visibility_scope,
                    json.dumps(list(vis_constraints)),
                    goal.summary,
                    preapproved_json,
                    goal.status,
                    updated_iso,
                    str(goal.goal_id),
                    expected_version,
                ]
                if allowed_statuses is not None:
                    allowed_list = [
                        s
                        for s in allowed_statuses
                        if goal.status in _TERMINAL_GOAL_STATUSES
                        or s not in _TERMINAL_GOAL_STATUSES
                    ]
                    if not allowed_list:
                        return False
                    ph = ",".join("?" for _ in allowed_list)
                    status_clause = f"AND status IN ({ph})"
                    params.extend(allowed_list)
                else:
                    status_clause = (
                        "AND (status NOT IN ('cancelled', 'superseded', 'completed') "
                        "OR (? IN ('cancelled', 'superseded', 'completed') AND ? > goal_version))"
                    )
                    params.extend([goal.status, goal.goal_version])

                async with conn.execute(
                    f"""
                    UPDATE goals
                    SET goal_version = ?,
                        visibility_scope = ?,
                        visibility_constraints_json = ?,
                        summary = ?,
                        preapproved_actions_json = ?,
                        status = ?,
                        updated_at = ?
                    WHERE goal_id = ?
                      AND goal_version = ?
                      AND tombstoned_at IS NULL
                      {status_clause}
                    """,
                    params,
                ) as cur:
                    if cur.rowcount <= 0:
                        return False

            if goal.preapproved_actions:
                await self._sync_preapproved_grants_in_tx(
                    conn, goal.goal_id, goal.goal_version, goal.preapproved_actions
                )
            if goal.status in _TERMINAL_GOAL_STATUSES:
                await conn.execute(
                    """
                    UPDATE preapproved_grants
                    SET revoked_at = COALESCE(revoked_at, ?)
                    WHERE goal_id = ?
                    """,
                    (updated_iso, str(goal.goal_id)),
                )
            await self._refresh_goal_grants_json_in_tx(conn, goal.goal_id)
            return True

    def _row_to_goal(
        self,
        row: tuple[Any, ...],
        action_ids: tuple[UUID, ...] = (),
        grants: tuple[PreApprovedAction, ...] | None = None,
    ) -> GoalRecord:
        if grants is not None and len(grants) > 0:
            pre = grants
        else:
            raw_pre = json.loads(row[7]) if row[7] else []
            pre = tuple(PreApprovedAction.model_validate(item) for item in raw_pre)
        vis_constraints = _parse_visibility_constraints_json(row[5], row[4])
        return GoalRecord(
            goal_id=UUID(row[0]),
            goal_version=int(row[1]),
            stream_id=row[2],
            owner_person_id=row[3],
            visibility_scope=row[4],
            visibility_constraints=vis_constraints,
            summary=row[6],
            preapproved_actions=pre,
            status=row[8],
            action_ids=action_ids,
            created_at=datetime.fromisoformat(row[9]),
            updated_at=datetime.fromisoformat(row[10]),
        )

    async def get_goal(self, goal_id: UUID) -> GoalRecord | None:
        async with self.read_conn.execute(
            """
            SELECT goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                   visibility_constraints_json, summary, preapproved_actions_json,
                   status, created_at, updated_at
            FROM goals
            WHERE goal_id = ? AND tombstoned_at IS NULL
            """,
            (str(goal_id),),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        actions = await self.list_actions_for_goal(goal_id)
        grants = await self._list_preapproved_grants_with_conn(self.read_conn, goal_id)
        return self._row_to_goal(row, tuple(a.action_id for a in actions), grants=grants)

    async def list_active_goals(self, stream_id: str | None = None) -> list[GoalRecord]:
        if stream_id is not None:
            async with self.read_conn.execute(
                """
                SELECT goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                       visibility_constraints_json, summary, preapproved_actions_json,
                       status, created_at, updated_at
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
                       visibility_constraints_json, summary, preapproved_actions_json,
                       status, created_at, updated_at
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
            grants = await self._list_preapproved_grants_with_conn(self.read_conn, gid)
            out.append(self._row_to_goal(r, tuple(a.action_id for a in actions), grants=grants))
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
                    target_resource, arguments_json, state, receipt_summary,
                    consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(action_id) DO UPDATE SET
                    state = excluded.state,
                    receipt_summary = excluded.receipt_summary,
                    consumed_grant_id = COALESCE(
                        excluded.consumed_grant_id, action_records.consumed_grant_id
                    ),
                    updated_at = excluded.updated_at
                WHERE action_records.tombstoned_at IS NULL
                  AND action_records.redacted_reason IS NULL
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
                    str(action.consumed_grant_id) if action.consumed_grant_id else None,
                    action.redacted_reason,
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
            consumed_grant_id=UUID(r[10]) if r[10] else None,
            redacted_reason=r[11],
            reversible=bool(r[12]),
            reconciliation_hint=r[13],
            created_at=datetime.fromisoformat(r[14]),
            updated_at=datetime.fromisoformat(r[15]),
        )

    async def claim_action_for_execution(
        self,
        *,
        action: ActionRecord,
        expected_goal_version: int,
        allowed_goal_statuses: Sequence[str] = (
            "active",
            "awaiting_worker",
            "awaiting_confirmation",
        ),
        expected_action_states: Sequence[ActionState] = (
            ActionState.PROPOSED,
            ActionState.AUTHORIZED,
        ),
        source_event_ids: Sequence[str] = (),
        require_grant_id: UUID | None = None,
        consume_confirmation_id: UUID | None = None,
        now: datetime | None = None,
    ) -> tuple[bool, str, ActionRecord | None]:
        """
        Atomic BEGIN IMMEDIATE dispatch claim (ADD-1, HIGH-4, P6, P7):
        Verifies fence, goal status/version, action canonical identity & state, optional
        confirmation expiry/consumption, optional bounded grant consumption, and transitions
        `action_records.state -> executing` in one serialized transaction before MCP invocation.
        """
        ts_dt = now or utc_now()
        ts_iso = to_utc_iso(ts_dt)
        action_id_str = str(action.action_id)
        goal_id_str = str(action.goal_id)
        grant_id_str = str(require_grant_id) if require_grant_id is not None else None
        conf_id_str = str(consume_confirmation_id) if consume_confirmation_id is not None else None
        allowed_state_vals = tuple(s.value for s in expected_action_states)
        allowed_goal_set = set(allowed_goal_statuses)
        canonical_action_args = json.dumps(action.arguments, sort_keys=True)

        if not allowed_state_vals or not allowed_goal_set:
            return False, "invalid_expected_states", None

        try:
            async with self.transaction() as conn:
                # 1. Fence & tombstoned-source check
                fence_ids: list[str | None] = [
                    action_id_str,
                    goal_id_str,
                    *(str(e) for e in source_event_ids),
                ]
                if conf_id_str is not None:
                    fence_ids.append(conf_id_str)
                if self._is_fenced(fence_ids):
                    return False, "fenced", None
                if source_event_ids and await self._any_row_tombstoned(
                    "short_term_events", "event_id", source_event_ids
                ):
                    return False, "source_tombstoned", None

                # 2. Verify goal exists, active, and exact version
                async with conn.execute(
                    "SELECT goal_version, status, tombstoned_at FROM goals WHERE goal_id = ?",
                    (goal_id_str,),
                ) as cur:
                    goal_row = await cur.fetchone()
                if goal_row is None:
                    return False, "goal_not_found", None
                if goal_row[2] is not None:
                    return False, "goal_tombstoned", None
                if int(goal_row[0]) != expected_goal_version:
                    return False, "stale_goal_version", None
                if str(goal_row[1]) not in allowed_goal_set:
                    return False, f"goal_status_{goal_row[1]}", None

                # 3. Verify action exists, non-tombstoned, non-redacted, canonical match & state
                async with conn.execute(
                    """
                    SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                           target_resource, arguments_json, state, receipt_summary,
                           consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                           created_at, updated_at, tombstoned_at
                    FROM action_records
                    WHERE action_id = ?
                    """,
                    (action_id_str,),
                ) as cur:
                    act_row = await cur.fetchone()
                if act_row is None:
                    return False, "action_not_found", None
                if act_row[16] is not None or act_row[11] is not None:
                    return False, "action_purged_or_redacted", None
                if str(act_row[8]) not in allowed_state_vals:
                    return False, f"unexpected_action_state_{act_row[8]}", None
                if str(act_row[2]) != goal_id_str or int(act_row[3]) != expected_goal_version:
                    return False, "action_goal_mismatch", None
                if str(act_row[5]) != action.tool_name or act_row[6] != action.target_resource:
                    return False, "action_target_mismatch", None
                stored_canon_args = json.dumps(json.loads(act_row[7]), sort_keys=True)
                if stored_canon_args != canonical_action_args:
                    return False, "action_arguments_mismatch", None

                # 4. Pre-validate confirmation (before any DML)
                if conf_id_str is not None:
                    async with conn.execute(
                        """
                        SELECT action_id, goal_id, goal_version, expires_at
                        FROM pending_confirmations
                        WHERE confirmation_id = ?
                        """,
                        (conf_id_str,),
                    ) as cur:
                        conf_row = await cur.fetchone()
                    if conf_row is None:
                        return False, "confirmation_not_found", None
                    if (
                        str(conf_row[0]) != action_id_str
                        or str(conf_row[1]) != goal_id_str
                        or int(conf_row[2]) != expected_goal_version
                    ):
                        return False, "confirmation_mismatch", None
                    if datetime.fromisoformat(str(conf_row[3])) <= ts_dt:
                        return False, "confirmation_expired", None

                # 5. Pre-validate bounded grant (before any DML)
                if grant_id_str is not None:
                    async with conn.execute(
                        """
                        SELECT goal_id, goal_version, toolset, tool_name, target_resource,
                               canonical_args_json, remaining_uses, expires_at, revoked_at
                        FROM preapproved_grants
                        WHERE grant_id = ?
                        """,
                        (grant_id_str,),
                    ) as cur:
                        grant_row = await cur.fetchone()
                    if grant_row is None:
                        return False, "grant_not_found", None
                    if str(grant_row[0]) != goal_id_str:
                        return False, "grant_goal_mismatch", None
                    if int(grant_row[1]) != expected_goal_version:
                        return False, "grant_version_mismatch", None
                    if str(grant_row[2]) != action.toolset or str(grant_row[3]) != action.tool_name:
                        return False, "grant_tool_mismatch", None
                    if (
                        grant_row[4] is not None
                        and action.target_resource is not None
                        and str(grant_row[4]) != action.target_resource
                    ):
                        return False, "grant_target_mismatch", None
                    grant_args = json.loads(grant_row[5]) if grant_row[5] else {}
                    if not _strict_values_equal(
                        _canonicalize_args_for_claim(action.tool_name, action.arguments),
                        _canonicalize_args_for_claim(str(grant_row[3]), grant_args),
                    ):
                        return False, "grant_arguments_mismatch", None
                    if grant_row[8] is not None:
                        return False, "grant_revoked", None
                    if grant_row[7] is not None and datetime.fromisoformat(str(grant_row[7])) <= ts_dt:
                        return False, "grant_expired", None
                    if int(grant_row[6]) <= 0:
                        return False, "grant_exhausted", None

                # --- All preconditions passed; perform atomic DML ---
                if conf_id_str is not None:
                    async with conn.execute(
                        """
                        DELETE FROM pending_confirmations
                        WHERE confirmation_id = ?
                          AND action_id = ?
                          AND goal_id = ?
                          AND goal_version = ?
                        """,
                        (conf_id_str, action_id_str, goal_id_str, expected_goal_version),
                    ) as cur:
                        if cur.rowcount != 1:
                            raise _ClaimRollback("confirmation_consume_failed")

                if grant_id_str is not None:
                    async with conn.execute(
                        """
                        UPDATE preapproved_grants
                        SET remaining_uses = remaining_uses - 1
                        WHERE grant_id = ?
                          AND goal_id = ?
                          AND goal_version = ?
                          AND revoked_at IS NULL
                          AND remaining_uses > 0
                        """,
                        (grant_id_str, goal_id_str, expected_goal_version),
                    ) as cur:
                        if cur.rowcount != 1:
                            raise _ClaimRollback("grant_exhausted")
                    try:
                        await conn.execute(
                            """
                            INSERT INTO action_grant_claims (
                                action_id, grant_id, goal_id, claimed_at
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (action_id_str, grant_id_str, goal_id_str, ts_iso),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise _ClaimRollback("action_already_claimed_grant") from exc
                    await self._refresh_goal_grants_json_in_tx(conn, goal_id_str)

                ph_states = ",".join("?" for _ in allowed_state_vals)
                async with conn.execute(
                    f"""
                    UPDATE action_records
                    SET state = ?,
                        consumed_grant_id = COALESCE(?, consumed_grant_id),
                        updated_at = ?
                    WHERE action_id = ?
                      AND state IN ({ph_states})
                      AND tombstoned_at IS NULL
                      AND redacted_reason IS NULL
                    """,
                    [
                        ActionState.EXECUTING.value,
                        grant_id_str,
                        ts_iso,
                        action_id_str,
                        *allowed_state_vals,
                    ],
                ) as cur:
                    if cur.rowcount != 1:
                        raise _ClaimRollback("action_claim_failed")

                async with conn.execute(
                    """
                    SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                           target_resource, arguments_json, state, receipt_summary,
                           consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                           created_at, updated_at
                    FROM action_records
                    WHERE action_id = ?
                    """,
                    (action_id_str,),
                ) as cur:
                    updated_row = await cur.fetchone()
                if updated_row is None:
                    raise _ClaimRollback("action_claim_failed")
                return True, "claimed", self._row_to_action(updated_row)
        except _ClaimRollback as abort:
            return False, abort.reason, None

    async def complete_claimed_action(
        self,
        action_id: UUID,
        new_state: ActionState,
        *,
        receipt_summary: str | None = None,
        now: datetime | None = None,
    ) -> tuple[bool, ActionRecord | None]:
        """
        Complete a claimed EXECUTING action atomically (Decision 2 aware):
        - If the action was purged into a safety stub while EXECUTING (`redacted_reason IS NOT NULL`),
          update ONLY `state` (for SUCCEEDED/FAILED/OUTCOME_UNKNOWN) and `updated_at`, NEVER writing
          `receipt_summary` or restoring arguments!
        - If tombstoned or fenced without a stub, return (False, None).
        """
        ts_iso = to_utc_iso(now or utc_now())
        aid = str(action_id)
        async with self.transaction() as conn:
            async with conn.execute(
                """
                SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                       target_resource, arguments_json, state, receipt_summary,
                       consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                       created_at, updated_at, tombstoned_at
                FROM action_records
                WHERE action_id = ?
                """,
                (aid,),
            ) as cur:
                row = await cur.fetchone()
            if row is None or row[16] is not None:
                return False, None

            # Locked Decision 2: post-deletion safety stub completion (status-only, zero content!)
            if row[11] is not None:
                if new_state not in (
                    ActionState.SUCCEEDED,
                    ActionState.FAILED,
                    ActionState.OUTCOME_UNKNOWN,
                ):
                    return False, None
                clear_resource_sql = (
                    ", target_resource = NULL" if new_state == ActionState.FAILED else ""
                )
                async with conn.execute(
                    f"""
                    UPDATE action_records
                    SET state = ?, updated_at = ?{clear_resource_sql}
                    WHERE action_id = ?
                      AND redacted_reason IS NOT NULL
                      AND tombstoned_at IS NULL
                    """,
                    (new_state.value, ts_iso, aid),
                ) as cur:
                    if cur.rowcount != 1:
                        return False, None
            else:
                if self._is_fenced([aid, str(row[2])]):
                    return False, None
                if str(row[8]) != ActionState.EXECUTING.value:
                    return False, None
                async with conn.execute(
                    """
                    UPDATE action_records
                    SET state = ?, receipt_summary = ?, updated_at = ?
                    WHERE action_id = ?
                      AND state = ?
                      AND tombstoned_at IS NULL
                      AND redacted_reason IS NULL
                    """,
                    (new_state.value, receipt_summary, ts_iso, aid, ActionState.EXECUTING.value),
                ) as cur:
                    if cur.rowcount != 1:
                        return False, None

            async with conn.execute(
                """
                SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                       target_resource, arguments_json, state, receipt_summary,
                       consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                       created_at, updated_at
                FROM action_records
                WHERE action_id = ?
                """,
                (aid,),
            ) as cur:
                updated_row = await cur.fetchone()
            return (True, self._row_to_action(updated_row)) if updated_row else (False, None)

    async def get_action_record(self, action_id: UUID) -> ActionRecord | None:
        async with self.read_conn.execute(
            """
            SELECT action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                   target_resource, arguments_json, state, receipt_summary,
                   consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                   created_at, updated_at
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
                   target_resource, arguments_json, state, receipt_summary,
                   consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                   created_at, updated_at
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
                   target_resource, arguments_json, state, receipt_summary,
                   consumed_grant_id, redacted_reason, reversible, reconciliation_hint,
                   created_at, updated_at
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
        created_iso = to_utc_iso(item.created_at) if item.created_at else to_utc_iso(utc_now())
        label_json = item.label.model_dump_json() if item.label is not None else None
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
                    cooldown_sec, fired_at, expires_at, created_at, label_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(watch_id) DO UPDATE SET
                    description = excluded.description,
                    fired_at = excluded.fired_at,
                    expires_at = excluded.expires_at,
                    created_at = COALESCE(watch_items.created_at, excluded.created_at),
                    label_json = COALESCE(excluded.label_json, watch_items.label_json)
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
                    created_iso,
                    label_json,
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
                SET description = '', match_hints_json = '[]', label_json = NULL, tombstoned_at = ?
                WHERE watch_id = ? AND tombstoned_at IS NULL
                """,
                (ts, str(watch_id)),
            )

    async def list_watch_items(self) -> list[WatchItem]:
        async with self.read_conn.execute(
            """
            SELECT watch_id, source_goal_id, source_event_id, owner_person_id, visibility_scope,
                   delivery_policy, description, match_hints_json, priority, on_match,
                   cooldown_sec, fired_at, expires_at, created_at, label_json
            FROM watch_items
            WHERE tombstoned_at IS NULL
            ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END,
                     created_at ASC, watch_id ASC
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
                    created_at=datetime.fromisoformat(r[13]) if r[13] else None,
                    label=InformationLabel.model_validate_json(r[14]) if r[14] else None,
                )
            )
        return out

    async def upsert_observed_entity(self, stream_id: str, entity: ObservedEntityState) -> None:
        async with self.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO observed_entities (
                    entity_id, stream_id, state_json, source, observed_at,
                    stale_after_sec, uncertainty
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
        """Persist per-stream audience_mode, audience_revision, capture_policy across restarts."""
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
                    audience_revision, floor_holder_person_id, last_ai_utterance_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stream_id) DO UPDATE SET
                    capture_policy = excluded.capture_policy,
                    audience_mode = excluded.audience_mode,
                    known_audience_ids_json = excluded.known_audience_ids_json,
                    audience_revision = MAX(
                        stream_situations.audience_revision, excluded.audience_revision
                    ),
                    floor_holder_person_id = excluded.floor_holder_person_id,
                    last_ai_utterance_at = excluded.last_ai_utterance_at,
                    updated_at = excluded.updated_at
                """,
                (
                    situation.stream_id,
                    situation.capture_policy.value,
                    situation.audience_mode,
                    json.dumps(list(situation.known_audience_ids)),
                    max(int(situation.audience_revision), 1),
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
                   audience_revision, floor_holder_person_id, last_ai_utterance_at, updated_at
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
                    audience_revision=max(int(r[4]) if r[4] is not None else 1, 1),
                    floor_holder_person_id=r[5],
                    last_ai_utterance_at=datetime.fromisoformat(r[6]) if r[6] else None,
                    updated_at=datetime.fromisoformat(r[7]),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Persistent Reminders & Delivery Lifecycle (HIGH-6 / P8)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_reminder(r: tuple[Any, ...]) -> StoredReminder:
        return StoredReminder(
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
            delivery_id=r[11],
            delivery_ack_at=r[12],
        )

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
                    reminder_id, delivery_id, goal_id, source_event_id, owner_person_id,
                    stream_id, visibility_scope, text, due_at_utc, due_at_label,
                    status, delivery_ack_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(reminder_id) DO UPDATE SET
                    status = excluded.status,
                    due_at_utc = excluded.due_at_utc,
                    due_at_label = excluded.due_at_label,
                    delivery_id = COALESCE(excluded.delivery_id, reminders.delivery_id),
                    delivery_ack_at = COALESCE(excluded.delivery_ack_at, reminders.delivery_ack_at)
                WHERE reminders.tombstoned_at IS NULL
                  AND reminders.status NOT IN ('cancelled', 'purged', 'deleted')
                """,
                (
                    reminder.reminder_id,
                    reminder.delivery_id,
                    reminder.goal_id,
                    reminder.source_event_id,
                    reminder.owner_person_id,
                    reminder.stream_id,
                    reminder.visibility_scope,
                    reminder.text,
                    reminder.due_at_utc,
                    reminder.due_at_label,
                    reminder.status,
                    reminder.delivery_ack_at,
                    reminder.created_at,
                ),
            ) as cur:
                return cur.rowcount > 0

    async def update_reminder_status(self, reminder_id: str, status: str) -> bool:
        async with self.transaction() as conn:
            if self._is_fenced([reminder_id]):
                return False
            async with conn.execute(
                """
                SELECT goal_id, source_event_id, status, tombstoned_at
                FROM reminders
                WHERE reminder_id = ?
                """,
                (reminder_id,),
            ) as cur:
                row = await cur.fetchone()
            if row is None or row[3] is not None:
                return False
            if self._is_fenced([reminder_id, row[0], row[1]]):
                return False
            if str(row[2]) in _TERMINAL_REMINDER_STATUSES:
                return False
            async with conn.execute(
                """
                UPDATE reminders
                SET status = ?
                WHERE reminder_id = ?
                  AND tombstoned_at IS NULL
                  AND status NOT IN ('cancelled', 'purged', 'deleted')
                """,
                (status, reminder_id),
            ) as cur:
                return cur.rowcount > 0

    async def claim_reminder_due(
        self,
        reminder_id: str,
        *,
        expected_statuses: Sequence[str] = ("pending",),
        now: datetime | None = None,
    ) -> StoredReminder | None:
        """
        Atomically claim a due reminder (pending -> due), checking purge fence and
        tombstoned source/goal records inside a single BEGIN IMMEDIATE transaction.
        """
        _ = now  # reserved for callers passing deterministic clock
        expected = tuple(str(s) for s in expected_statuses)
        if not expected:
            return None
        async with self.transaction() as conn:
            async with conn.execute(
                """
                SELECT reminder_id, goal_id, source_event_id, owner_person_id, stream_id,
                       visibility_scope, text, due_at_utc, due_at_label, status, created_at,
                       delivery_id, delivery_ack_at, tombstoned_at
                FROM reminders
                WHERE reminder_id = ?
                """,
                (reminder_id,),
            ) as cur:
                row = await cur.fetchone()
            if row is None or row[13] is not None:
                return None
            if str(row[9]) not in expected:
                return None
            if self._is_fenced([reminder_id, row[1], row[2]]):
                return None
            if await self._any_row_tombstoned("goals", "goal_id", [row[1]]):
                return None
            if await self._any_row_tombstoned("short_term_events", "event_id", [row[2]]):
                return None

            assigned_delivery_id = row[11] or f"deliv:{reminder_id}:{uuid4().hex[:12]}"
            ph = ",".join("?" for _ in expected)
            async with conn.execute(
                f"""
                UPDATE reminders
                SET status = ?,
                    delivery_id = COALESCE(delivery_id, ?)
                WHERE reminder_id = ?
                  AND status IN ({ph})
                  AND tombstoned_at IS NULL
                """,
                [ReminderDeliveryState.DUE.value, assigned_delivery_id, reminder_id, *expected],
            ) as cur:
                if cur.rowcount != 1:
                    return None

            return StoredReminder(
                reminder_id=row[0],
                goal_id=row[1],
                source_event_id=row[2],
                owner_person_id=row[3],
                stream_id=row[4],
                visibility_scope=row[5],
                text=row[6],
                due_at_utc=row[7],
                due_at_label=row[8],
                status=ReminderDeliveryState.DUE.value,
                created_at=row[10],
                delivery_id=assigned_delivery_id,
                delivery_ack_at=row[12],
            )

    async def mark_reminder_delivered(
        self,
        reminder_id: str,
        *,
        delivery_id: str | None = None,
        ack_at: datetime | None = None,
    ) -> bool:
        """Mark a due/pending reminder delivered only after adapter acknowledgement."""
        ack_iso = to_utc_iso(ack_at or utc_now())
        async with self.transaction() as conn:
            async with conn.execute(
                """
                SELECT goal_id, source_event_id, status, delivery_id, tombstoned_at
                FROM reminders
                WHERE reminder_id = ?
                """,
                (reminder_id,),
            ) as cur:
                row = await cur.fetchone()
            if row is None or row[4] is not None:
                return False
            if self._is_fenced([reminder_id, row[0], row[1]]):
                return False
            if str(row[2]) not in (
                ReminderDeliveryState.DUE.value,
                ReminderDeliveryState.PENDING.value,
            ):
                return False
            if delivery_id is not None and row[3] is not None and str(row[3]) != delivery_id:
                return False

            params: list[Any] = [
                ReminderDeliveryState.DELIVERED.value,
                delivery_id,
                ack_iso,
                reminder_id,
            ]
            delivery_clause = ""
            if delivery_id is not None:
                delivery_clause = "AND (delivery_id IS NULL OR delivery_id = ?)"
                params.append(delivery_id)
            async with conn.execute(
                f"""
                UPDATE reminders
                SET status = ?,
                    delivery_id = COALESCE(?, delivery_id, reminder_id),
                    delivery_ack_at = ?
                WHERE reminder_id = ?
                  AND status IN ('due', 'pending')
                  AND tombstoned_at IS NULL
                  {delivery_clause}
                """,
                params,
            ) as cur:
                return cur.rowcount > 0

    async def mark_reminder_delivery_outcome(
        self,
        reminder_id: str,
        status: ReminderDeliveryState,
        *,
        now: datetime | None = None,
    ) -> bool:
        """
        Transition a `due` reminder to `failed`, `outcome_unknown`, or `pending`
        (or cancel a non-terminal reminder), never reviving cancelled/purged/delivered rows.
        """
        _ = now
        if status in (
            ReminderDeliveryState.FAILED,
            ReminderDeliveryState.OUTCOME_UNKNOWN,
            ReminderDeliveryState.PENDING,
        ):
            allowed_from = (ReminderDeliveryState.DUE.value,)
        elif status == ReminderDeliveryState.CANCELLED:
            allowed_from = (
                ReminderDeliveryState.PENDING.value,
                ReminderDeliveryState.DUE.value,
                ReminderDeliveryState.FAILED.value,
                ReminderDeliveryState.OUTCOME_UNKNOWN.value,
            )
        else:
            return False

        async with self.transaction() as conn:
            async with conn.execute(
                """
                SELECT goal_id, source_event_id, status, tombstoned_at
                FROM reminders
                WHERE reminder_id = ?
                """,
                (reminder_id,),
            ) as cur:
                row = await cur.fetchone()
            if row is None or row[3] is not None:
                return False
            if self._is_fenced([reminder_id, row[0], row[1]]):
                return False
            if str(row[2]) not in allowed_from:
                return False
            ph = ",".join("?" for _ in allowed_from)
            async with conn.execute(
                f"""
                UPDATE reminders
                SET status = ?
                WHERE reminder_id = ?
                  AND status IN ({ph})
                  AND tombstoned_at IS NULL
                """,
                [status.value, reminder_id, *allowed_from],
            ) as cur:
                return cur.rowcount > 0

    async def get_reminder(self, reminder_id: str) -> StoredReminder | None:
        async with self.read_conn.execute(
            """
            SELECT reminder_id, goal_id, source_event_id, owner_person_id, stream_id,
                   visibility_scope, text, due_at_utc, due_at_label, status, created_at,
                   delivery_id, delivery_ack_at
            FROM reminders
            WHERE reminder_id = ? AND tombstoned_at IS NULL
            """,
            (reminder_id,),
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_reminder(row) if row is not None else None

    async def list_due_reminders_for_recovery(self) -> list[StoredReminder]:
        """List non-tombstoned reminders currently in `due` state for restart/resume recovery."""
        return await self.list_reminders(status=ReminderDeliveryState.DUE.value)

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
                   visibility_scope, text, due_at_utc, due_at_label, status, created_at,
                   delivery_id, delivery_ack_at
            FROM reminders
            WHERE {where}
            ORDER BY created_at ASC
            """,
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_reminder(r) for r in rows]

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
        effective_trainable = (
            False if capture_policy == CapturePolicy.PRIVATE_ONLY else trainable
        )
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
                    1 if effective_trainable else 0,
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
