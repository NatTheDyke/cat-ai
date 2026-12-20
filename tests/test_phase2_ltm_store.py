"""Phase 2 Contract C2 tests: Schema v3 migrations, 3-time bi-temporal LTM, FTS5, sqlite-vec,
unconsolidated STM batch commits, and byte-level forensic privacy erasure."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.executive.goals import GoalManager
from cat_ai.mcp.builtin_servers.readability_fetch import ReadabilityFetchToolset
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import (
    EMBEDDING_DIMENSIONS,
    SCHEMA_VERSION,
    ConsolidationBeliefWrite,
    ConsolidationEpisodeWrite,
    SourceAnchor,
    SqliteCognitiveStore,
    StoredReminder,
)
from cat_ai.runtime.embeddings import HashMockEmbedder
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    Modality,
    PermissionTier,
    ReminderDeliveryState,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import (
    ActionRecord,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint

pytestmark = pytest.mark.asyncio


def _unit_vec(seed_idx: int, *, weight_b: float = 0.0, seed_b: int | None = None) -> tuple[float, ...]:
    """Build a deterministic dense 384-dim unit-norm vector with a unique float32 fingerprint."""
    vals = [
        0.0007 * (((seed_idx + 3) * 19 + (i + 1) * 7) % 23 + 1)
        for i in range(EMBEDDING_DIMENSIONS)
    ]
    vals[seed_idx % EMBEDDING_DIMENSIONS] += 1.0
    if seed_b is not None:
        vals[seed_b % EMBEDDING_DIMENSIONS] += weight_b
    norm = math.sqrt(sum(v * v for v in vals))
    return tuple(v / norm for v in vals)


def _pack_f32(vec: tuple[float, ...]) -> bytes:
    return struct.pack(f"<{EMBEDDING_DIMENSIONS}f", *vec)


def _live_db_and_wal_bytes(db_path: Path) -> tuple[bytes, bytes]:
    db_bytes = db_path.read_bytes() if db_path.exists() else b""
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    wal_bytes = wal_path.read_bytes() if wal_path.exists() else b""
    return db_bytes, wal_bytes


# Authentic Phase 0 / v1 DDL (lacks v2 & v3 columns, source_anchors, grants, and v3 virtual tables)
V1_SCHEMA_DDL = """
CREATE TABLE persons (
    person_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    permission_tier TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);
CREATE TABLE person_identities (
    identity_id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    channel TEXT NOT NULL,
    external_id TEXT,
    alias TEXT,
    biometric_embedding BLOB,
    confidence REAL NOT NULL DEFAULT 1.0
);
CREATE TABLE person_relationships (
    rel_id TEXT PRIMARY KEY,
    src_person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    dst_person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.5,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE TABLE short_term_events (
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
CREATE VIRTUAL TABLE short_term_events_fts USING fts5(
    event_id UNINDEXED,
    stream_id UNINDEXED,
    visibility_scope UNINDEXED,
    raw_content,
    tokenize='porter unicode61'
);
CREATE TABLE belief_assertions (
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
CREATE TABLE ltm_episodes (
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
CREATE TABLE derivation_edges (
    parent_id TEXT NOT NULL,
    parent_kind TEXT NOT NULL,
    child_id TEXT NOT NULL,
    child_kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (parent_id, parent_kind, child_id, child_kind)
);
CREATE TABLE goals (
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
CREATE TABLE action_records (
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
CREATE TABLE pending_confirmations (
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
CREATE TABLE watch_items (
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
CREATE TABLE observed_entities (
    entity_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL,
    state_json TEXT NOT NULL,
    source TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    stale_after_sec INTEGER NOT NULL DEFAULT 300,
    uncertainty TEXT NOT NULL DEFAULT 'authoritative'
);
CREATE TABLE stream_situations (
    stream_id TEXT PRIMARY KEY,
    capture_policy TEXT NOT NULL,
    audience_mode TEXT NOT NULL,
    known_audience_ids_json TEXT NOT NULL,
    floor_holder_person_id TEXT,
    last_ai_utterance_at TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE reminders (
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
CREATE TABLE cognitive_traces (
    trace_row_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    event_id TEXT,
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    trainable INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE TABLE trace_context_events (
    trace_row_id TEXT NOT NULL REFERENCES cognitive_traces(trace_row_id) ON DELETE CASCADE,
    context_event_id TEXT NOT NULL,
    PRIMARY KEY (trace_row_id, context_event_id)
);
"""

# Authentic Phase 1 / v2 DDL (has v2.3 columns/anchors/grants, lacks v3 columns & virtual tables)
V2_SCHEMA_DDL = """
CREATE TABLE persons (
    person_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    permission_tier TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);
CREATE TABLE person_identities (
    identity_id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    channel TEXT NOT NULL,
    external_id TEXT,
    alias TEXT,
    biometric_embedding BLOB,
    confidence REAL NOT NULL DEFAULT 1.0
);
CREATE TABLE person_relationships (
    rel_id TEXT PRIMARY KEY,
    src_person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    dst_person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.5,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE TABLE short_term_events (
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
CREATE VIRTUAL TABLE short_term_events_fts USING fts5(
    event_id UNINDEXED,
    stream_id UNINDEXED,
    visibility_scope UNINDEXED,
    raw_content,
    tokenize='porter unicode61'
);
CREATE TABLE belief_assertions (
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
CREATE TABLE ltm_episodes (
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
CREATE TABLE source_anchors (
    source_id TEXT PRIMARY KEY,
    author_person_id TEXT,
    visibility_scope TEXT NOT NULL,
    retention_class TEXT NOT NULL,
    created_at TEXT NOT NULL,
    content_expires_at TEXT
);
CREATE TABLE derivation_edges (
    parent_id TEXT NOT NULL,
    parent_kind TEXT NOT NULL,
    child_id TEXT NOT NULL,
    child_kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (parent_id, parent_kind, child_id, child_kind)
);
CREATE TABLE goals (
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
CREATE TABLE preapproved_grants (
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
CREATE TABLE action_grant_claims (
    action_id TEXT PRIMARY KEY,
    grant_id TEXT NOT NULL,
    goal_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL
);
CREATE TABLE action_records (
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
CREATE TABLE pending_confirmations (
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
CREATE TABLE watch_items (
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
CREATE TABLE observed_entities (
    entity_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL,
    state_json TEXT NOT NULL,
    source TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    stale_after_sec INTEGER NOT NULL DEFAULT 300,
    uncertainty TEXT NOT NULL DEFAULT 'authoritative'
);
CREATE TABLE stream_situations (
    stream_id TEXT PRIMARY KEY,
    capture_policy TEXT NOT NULL,
    audience_mode TEXT NOT NULL,
    known_audience_ids_json TEXT NOT NULL,
    audience_revision INTEGER NOT NULL DEFAULT 1,
    floor_holder_person_id TEXT,
    last_ai_utterance_at TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE reminders (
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
CREATE TABLE cognitive_traces (
    trace_row_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    event_id TEXT,
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    trainable INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);
CREATE TABLE trace_context_events (
    trace_row_id TEXT NOT NULL REFERENCES cognitive_traces(trace_row_id) ON DELETE CASCADE,
    context_event_id TEXT NOT NULL,
    PRIMARY KEY (trace_row_id, context_event_id)
);
"""


# ---------------------------------------------------------------------------
# 1. Idempotent Schema Migrations: v1 -> v3 and v2 -> v3
# ---------------------------------------------------------------------------


async def test_v1_to_v3_migration_idempotent_backfills_and_virtual_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    now = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
    now_iso = to_utc_iso(now)
    goal_id = uuid4()

    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(V1_SCHEMA_DDL)
        raw.execute("PRAGMA user_version = 1;")
        raw.execute(
            """
            INSERT INTO short_term_events (
                event_id, trace_id, stream_id, visibility_scope, speaker_person_id,
                raw_content, provenance, is_efference_copy, event_timestamp
            ) VALUES ('ev_v1_eff', ?, 'room:living_room', 'household', 'self',
                      'Legacy AI reply', 'self_output', 1, ?)
            """,
            (str(uuid4()), now_iso),
        )
        raw.execute(
            """
            INSERT INTO belief_assertions (
                assertion_id, subject_key, predicate, object_value, provenance,
                visibility_scope, source_event_time, valid_from, recorded_at
            ) VALUES
                ('b_v1_priv', 'alice', 'diary', 'secret greenhouse', 'user_stated',
                 'private:alice', ?, ?, ?),
                ('b_v1_untrusted', 'weather', 'forecast', 'snowstorm web scrape',
                 'external_untrusted', 'household', ?, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO ltm_episodes (
                episode_summary_id, stream_id, visibility_scope, participant_ids_json,
                summary_text, provenance, episode_start, episode_end, created_at, tombstoned_at
            ) VALUES
                ('ep_v1_priv', 'dm:alice', 'private:alice', '["alice"]',
                 'Alice planned orchid repotting in the greenhouse', 'user_stated',
                 ?, ?, ?, NULL),
                ('ep_v1_untrusted', 'room:living_room', 'household', '["bob"]',
                 'External article warned about blizzards', 'external_untrusted',
                 ?, ?, ?, NULL),
                ('ep_v1_tomb', 'dm:alice', 'private:alice', '[]',
                 '', 'user_stated', ?, ?, ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO reminders (
                reminder_id, owner_person_id, stream_id, visibility_scope,
                text, due_at_utc, due_at_label, status, created_at
            ) VALUES ('rem_v1', 'alice', 'dm:alice', 'private:alice',
                      'Legacy fired', ?, 'now', 'fired', ?)
            """,
            (now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO goals (
                goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                summary, preapproved_actions_json, status, created_at, updated_at
            ) VALUES (?, 1, 'room:living_room', 'alice', 'household', 'v1 goal', ?, 'active', ?, ?)
            """,
            (
                str(goal_id),
                json.dumps(
                    [
                        {
                            "toolset": "home",
                            "tool_name": "home.toggle_light",
                            "target_resource": "home.light:living_room",
                            "arguments": {"room": "living_room", "on": True},
                            "authorized_by_person_id": "alice",
                            "authorized_at": now_iso,
                        }
                    ]
                ),
                now_iso,
                now_iso,
            ),
        )
        raw.commit()
    finally:
        raw.close()

    # First open: v1 -> v3
    async with SqliteCognitiveStore(db_path) as store:
        assert SCHEMA_VERSION == 6
        async with store.read_conn.execute("PRAGMA user_version;") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION == 6

        # Verify v3 virtual tables and indexes exist
        async with store.read_conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
        ) as cur:
            objs = {str(r[0]) for r in await cur.fetchall()}
        assert {"ltm_episodes_fts", "ltm_episodes_vec", "belief_assertions_vec"} <= objs
        assert {"idx_beliefs_bitemporal", "idx_stm_unconsolidated"} <= objs

        # Verify v2 + v3 backfills on migrated rows
        ev_eff = await store.get_short_term_event("ev_v1_eff")
        assert ev_eff is not None and ev_eff.retention_class == "derived"

        b_priv = await store.get_belief_assertion("b_v1_priv")
        assert b_priv is not None
        assert b_priv.capture_policy == CapturePolicy.PRIVATE_ONLY
        assert b_priv.context_tainted is False
        assert b_priv.visibility_constraints == ("private:alice",)

        b_unt = await store.get_belief_assertion("b_v1_untrusted")
        assert b_unt is not None
        assert b_unt.capture_policy == CapturePolicy.NORMAL
        assert b_unt.context_tainted is True

        # Verify ltm_episodes_fts backfilled live rows ONLY (tombstoned excluded!)
        fts_priv = await store.search_ltm_episodes_fts(
            query="orchid greenhouse",
            allowed_visibility_scopes=("private:alice",),
            now=now,
        )
        assert [h.episode.episode_summary_id for h in fts_priv] == ["ep_v1_priv"]
        assert fts_priv[0].episode.capture_policy == CapturePolicy.PRIVATE_ONLY

        fts_unt = await store.search_ltm_episodes_fts(
            query="blizzards",
            allowed_visibility_scopes=("household",),
            now=now,
        )
        assert [h.episode.episode_summary_id for h in fts_unt] == ["ep_v1_untrusted"]
        assert fts_unt[0].episode.context_tainted is True

        async with store.read_conn.execute("SELECT COUNT(*) FROM ltm_episodes_fts") as cur:
            assert (await cur.fetchone())[0] == 2

        rem = await store.get_reminder("rem_v1")
        assert rem is not None and rem.status == ReminderDeliveryState.DELIVERED.value
        assert len(await store.list_preapproved_grants(goal_id)) == 1

        # Verify vectors work immediately on migrated DB
        v_ep = _unit_vec(11)
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_v1_vec_new",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="Added after v1->v3 migration",
            episode_start=now,
            episode_end=now,
            created_at=now,
            embedding=v_ep,
        )
        vec_hits = await store.search_ltm_episodes_vec(
            query_embedding=v_ep,
            allowed_visibility_scopes=("household",),
            now=now,
        )
        assert [h.episode.episode_summary_id for h in vec_hits] == ["ep_v1_vec_new"]

    # Second open: 100% idempotent no-op preserving all rows, vectors, and FTS entries
    async with SqliteCognitiveStore(db_path) as store2:
        async with store2.read_conn.execute("PRAGMA user_version;") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION == 6
        async with store2.read_conn.execute("SELECT COUNT(*) FROM ltm_episodes_fts") as cur:
            assert (await cur.fetchone())[0] == 3
        vec_hits2 = await store2.search_ltm_episodes_vec(
            query_embedding=_unit_vec(11),
            allowed_visibility_scopes=("household",),
            now=now,
        )
        assert [h.episode.episode_summary_id for h in vec_hits2] == ["ep_v1_vec_new"]


async def test_v2_to_v3_migration_preserves_anchors_grants_edges_and_purges_cleanly(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v2.db"
    now = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    now_iso = to_utc_iso(now)
    grant_id = str(uuid4())
    goal_id = str(uuid4())
    canary_ep = "CANARY_V2_EPISODE_MAGNOLIA"

    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(V2_SCHEMA_DDL)
        raw.execute("PRAGMA user_version = 2;")
        raw.execute(
            """
            INSERT INTO source_anchors (
                source_id, author_person_id, visibility_scope, retention_class, created_at
            ) VALUES ('anc_v2_1', 'bob', 'household', 'approved_ltm', ?)
            """,
            (now_iso,),
        )
        raw.execute(
            """
            INSERT INTO ltm_episodes (
                episode_summary_id, stream_id, visibility_scope, visibility_constraints_json,
                participant_ids_json, summary_text, provenance, retention_class,
                episode_start, episode_end, created_at
            ) VALUES
                ('ep_v2_1', 'room:living_room', 'household', '["household"]', '["bob"]',
                 ?, 'external_untrusted', 'approved_ltm', ?, ?, ?),
                ('ep_v2_priv', 'dm:alice', 'private:alice', '["private:alice"]', '["alice"]',
                 'Alice private note from v2', 'user_stated', 'approved_ltm', ?, ?, ?)
            """,
            (f"Bob mentioned {canary_ep}", now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO derivation_edges (parent_id, parent_kind, child_id, child_kind, created_at)
            VALUES ('anc_v2_1', 'source_anchor', 'ep_v2_1', 'ltm_episode', ?)
            """,
            (now_iso,),
        )
        raw.execute(
            """
            INSERT INTO goals (
                goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                visibility_constraints_json, summary, preapproved_actions_json,
                status, created_at, updated_at
            ) VALUES (?, 1, 'room:living_room', 'alice', 'household', '["household"]',
                      'v2 goal', '[]', 'active', ?, ?)
            """,
            (goal_id, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO preapproved_grants (
                grant_id, goal_id, goal_version, toolset, tool_name, target_resource,
                canonical_args_json, authorized_by_person_id, remaining_uses, authorized_at
            ) VALUES (?, ?, 1, 'home', 'home.set_thermostat', 'home.thermostat:living_room',
                      '{"room":"living_room","target_f":70}', 'alice', 1, ?)
            """,
            (grant_id, goal_id, now_iso),
        )
        raw.commit()
    finally:
        raw.close()

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)
        async with store.read_conn.execute("PRAGMA user_version;") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION == 6

        # Preserves anchors and grants intact
        anc = await store.get_source_anchor("anc_v2_1")
        assert anc is not None and anc.author_person_id == "bob"
        grants = await store.list_preapproved_grants(UUID(goal_id))
        assert len(grants) == 1 and str(grants[0].grant_id) == grant_id

        # Backfilled FTS5 + taint + capture_policy
        hits = await store.search_ltm_episodes_fts(
            query=canary_ep,
            allowed_visibility_scopes=("household",),
            now=now,
        )
        assert len(hits) == 1
        assert hits[0].episode.episode_summary_id == "ep_v2_1"
        assert hits[0].episode.context_tainted is True

        priv_hits = await store.search_ltm_episodes_fts(
            query="private note",
            allowed_visibility_scopes=("private:alice",),
            now=now,
        )
        assert len(priv_hits) == 1
        assert priv_hits[0].episode.capture_policy == CapturePolicy.PRIVATE_ONLY

        # Purge via anchor cascades into backfilled ltm_episodes_fts and wipes bytes cleanly
        rep = await privacy.purge_events(["anc_v2_1"], now=now + timedelta(seconds=10))
        assert rep.episodes_purged == 1
        assert rep.ltm_fts_deleted == 1
        assert rep.anchors_removed == 1
        assert rep.wal_truncated is True
        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert canary_ep.encode() not in db_bytes
        assert canary_ep.encode() not in wal_bytes
        assert b"anc_v2_1" not in db_bytes
        assert b"anc_v2_1" not in wal_bytes

    # Idempotent reopen
    async with SqliteCognitiveStore(db_path) as store2:
        assert await store2.search_ltm_episodes_fts(
            query=canary_ep, allowed_visibility_scopes=("household",), now=now
        ) == []
        priv_again = await store2.search_ltm_episodes_fts(
            query="private note", allowed_visibility_scopes=("private:alice",), now=now
        )
        assert [h.episode.episode_summary_id for h in priv_again] == ["ep_v2_priv"]


# ---------------------------------------------------------------------------
# 2. 3-Time Bi-Temporal Point-in-Time Queries & Competing Belief Transitions
# ---------------------------------------------------------------------------


async def test_bitemporal_three_time_queries_and_belief_transitions(tmp_path: Path) -> None:
    t_2020 = datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
    t_rec1 = datetime(2025, 1, 10, 12, 0, tzinfo=UTC)
    t_mar = datetime(2025, 3, 1, 0, 0, tzinfo=UTC)
    t_may1 = datetime(2025, 5, 1, 0, 0, tzinfo=UTC)
    t_may20 = datetime(2025, 5, 20, 0, 0, tzinfo=UTC)
    t_rec2 = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
    t_jun15 = datetime(2025, 6, 15, 12, 0, tzinfo=UTC)

    async with SqliteCognitiveStore(tmp_path / "bitemp.db") as store:
        # World-time move: Portland (2020..May 2025) -> Seattle (May 2025..)
        v_portland = _unit_vec(1)
        v_seattle = _unit_vec(2)
        assert await store.upsert_belief_assertion(
            assertion_id="b_portland",
            subject_key="alice",
            predicate="lives_in",
            object_value="Portland",
            visibility_scope="household",
            source_event_time=t_rec1,
            valid_from=t_2020,
            recorded_at=t_rec1,
            confidence=0.9,
            embedding=v_portland,
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_seattle",
            subject_key="alice",
            predicate="lives_in",
            object_value="Seattle",
            visibility_scope="household",
            source_event_time=t_rec2,
            valid_from=t_may1,
            valid_time_precision="month",
            recorded_at=t_rec2,
            confidence=0.95,
            embedding=v_seattle,
        )
        assert await store.supersede_belief_assertion(
            old_assertion_id="b_portland",
            new_assertion_id="b_seattle",
            valid_until=t_may1,
        )

        # Verify superseded row keeps invalidated_at=None for world-time history
        old_b = await store.get_belief_assertion("b_portland")
        assert old_b is not None
        assert old_b.assertion_status == "superseded"
        assert old_b.superseded_by_id == "b_seattle"
        assert old_b.valid_until == to_utc_iso(t_may1)
        assert old_b.invalidated_at is None

        # Current world + current belief -> Seattle ONLY
        curr = await store.query_belief_assertions(
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="ALICE",
            predicate="LIVES_IN",
        )
        assert [b.assertion_id for b in curr] == ["b_seattle"]
        assert curr[0].valid_time_precision == "month"

        # Exact boundary valid_from == valid_until == May 1 -> half-open returns Seattle ONLY
        boundary = await store.query_belief_assertions(
            world_time_utc=t_may1,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="alice",
            predicate="lives_in",
        )
        assert [b.assertion_id for b in boundary] == ["b_seattle"]

        # Historical world (March 2025) + current belief -> Portland (even though superseded!)
        hist_world = await store.query_belief_assertions(
            world_time_utc=t_mar,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="alice",
            predicate="lives_in",
        )
        assert [b.assertion_id for b in hist_world] == ["b_portland"]

        # Explicit statuses=('active',) excludes superseded historical row
        assert (
            await store.query_belief_assertions(
                world_time_utc=t_mar,
                belief_time_utc=t_jun15,
                allowed_visibility_scopes=("household",),
                now=t_jun15,
                statuses=("active",),
            )
            == []
        )

        # Vector search ALSO honors 3-time point-in-time predicates!
        vec_hist = await store.search_belief_assertions_vec(
            query_embedding=v_portland,
            allowed_visibility_scopes=("household",),
            world_time_utc=t_mar,
            belief_time_utc=t_jun15,
            now=t_jun15,
        )
        assert [h.belief.assertion_id for h in vec_hist] == ["b_portland"]

        vec_curr = await store.search_belief_assertions_vec(
            query_embedding=v_portland,
            allowed_visibility_scopes=("household",),
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            now=t_jun15,
        )
        assert [h.belief.assertion_id for h in vec_curr] == ["b_seattle"]

        # Transaction-time correction: supersede with both valid_until/invalidated_at=None defaults invalidated_at
        assert await store.upsert_belief_assertion(
            assertion_id="b_err",
            subject_key="bob",
            predicate="coffee",
            object_value="decaf",
            visibility_scope="household",
            source_event_time=t_rec1,
            valid_from=t_rec1,
            recorded_at=t_rec1,
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_fix",
            subject_key="bob",
            predicate="coffee",
            object_value="espresso",
            visibility_scope="household",
            source_event_time=t_rec2,
            valid_from=t_rec1,
            recorded_at=t_rec2,
        )
        assert await store.supersede_belief_assertion(
            old_assertion_id="b_err",
            new_assertion_id="b_fix",
            invalidated_at=t_rec2,
        )
        # Before correction recorded -> saw decaf; after -> saw espresso
        before_corr = await store.query_belief_assertions(
            world_time_utc=t_may20,
            belief_time_utc=t_may20,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="bob",
            predicate="coffee",
        )
        assert [b.assertion_id for b in before_corr] == ["b_err"]
        after_corr = await store.query_belief_assertions(
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="bob",
            predicate="coffee",
        )
        assert [b.assertion_id for b in after_corr] == ["b_fix"]

        # Default invalidated_at when both valid_until & invalidated_at omitted
        assert await store.upsert_belief_assertion(
            assertion_id="b_default_sup",
            subject_key="bob",
            predicate="team",
            object_value="alpha",
            visibility_scope="household",
            source_event_time=t_rec1,
            valid_from=t_rec1,
            recorded_at=t_rec1,
        )
        assert await store.supersede_belief_assertion(
            old_assertion_id="b_default_sup",
            new_assertion_id="b_default_new",
        )
        sup_row = await store.get_belief_assertion("b_default_sup")
        assert sup_row is not None and sup_row.invalidated_at is not None

        # Competing beliefs (contested) + Retraction
        assert await store.upsert_belief_assertion(
            assertion_id="b_c1",
            subject_key="cat",
            predicate="favorite_toy",
            object_value="feather wand",
            visibility_scope="household",
            source_event_time=t_rec1,
            valid_from=t_rec1,
            recorded_at=t_rec1,
            embedding=_unit_vec(20),
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_c2",
            subject_key="cat",
            predicate="favorite_toy",
            object_value="laser pointer",
            visibility_scope="household",
            source_event_time=t_rec2,
            valid_from=t_rec2,
            recorded_at=t_rec2,
            embedding=_unit_vec(20, weight_b=0.1, seed_b=21),
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_ret",
            subject_key="cat",
            predicate="favorite_toy",
            object_value="cardboard box",
            visibility_scope="household",
            source_event_time=t_rec1,
            valid_from=t_rec1,
            recorded_at=t_rec1,
        )
        assert await store.retract_belief_assertion("b_ret", invalidated_at=t_rec2) is True
        # Contest must update b_c1 & b_c2 but NEVER overwrite retracted b_ret!
        assert await store.contest_belief_assertion(["b_c1", "b_c2", "b_ret"]) == 2
        b_ret_row = await store.get_belief_assertion("b_ret")
        assert b_ret_row is not None and b_ret_row.assertion_status == "retracted"

        with_contested = await store.query_belief_assertions(
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="cat",
            predicate="favorite_toy",
            include_contested=True,
        )
        assert {b.assertion_id for b in with_contested} == {"b_c1", "b_c2"}
        assert all(b.assertion_status == "contested" for b in with_contested)
        assert all(b.valid_until is None and b.invalidated_at is None for b in with_contested)

        without_contested = await store.query_belief_assertions(
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            subject_key="cat",
            predicate="favorite_toy",
            include_contested=False,
        )
        assert without_contested == []

        vec_no_contested = await store.search_belief_assertions_vec(
            query_embedding=_unit_vec(20),
            allowed_visibility_scopes=("household",),
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            now=t_jun15,
            include_contested=False,
        )
        assert all(h.belief.assertion_id not in ("b_c1", "b_c2") for h in vec_no_contested)

        # Text query token overlap scoring
        txt_hits = await store.query_belief_assertions(
            world_time_utc=t_jun15,
            belief_time_utc=t_jun15,
            allowed_visibility_scopes=("household",),
            now=t_jun15,
            text_query="laser pointer cat",
        )
        assert txt_hits and txt_hits[0].assertion_id == "b_c2"

        # Naive datetime is rejected with ValueError
        with pytest.raises(ValueError):
            await store.query_belief_assertions(
                world_time_utc=datetime(2025, 6, 15, 12, 0),
                allowed_visibility_scopes=("household",),
            )


# ---------------------------------------------------------------------------
# 3. Hybrid FTS5 + sqlite-vec, Scope Conjunction, Zero-Vector, Expiry, NO_STORE
# ---------------------------------------------------------------------------


async def test_hybrid_search_monotonicity_visibility_zero_vec_expiry_and_no_store(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    v_a = _unit_vec(3)
    v_b = _unit_vec(4)
    v_zero = tuple(0.0 for _ in range(EMBEDDING_DIMENSIONS))

    async with SqliteCognitiveStore(tmp_path / "hybrid.db") as store:
        privacy = PrivacyManager(store)

        # 1. NO_STORE rejected with zero writes in main table, FTS5, and vec0
        assert (
            await store.upsert_belief_assertion(
                assertion_id="b_nostore",
                subject_key="alice",
                predicate="pin",
                object_value="9999",
                visibility_scope="private:alice",
                capture_policy=CapturePolicy.NO_STORE,
                embedding=v_a,
            )
            is False
        )
        assert (
            await store.upsert_ltm_episode(
                episode_summary_id="ep_nostore",
                stream_id="dm:alice",
                visibility_scope="private:alice",
                participant_ids=("alice",),
                summary_text="Off the record secret",
                capture_policy=CapturePolicy.NO_STORE,
                embedding=v_a,
            )
            is False
        )
        assert await store.get_belief_assertion("b_nostore") is None
        async with store.read_conn.execute("SELECT COUNT(*) FROM belief_assertions_vec") as cur:
            assert (await cur.fetchone())[0] == 0
        async with store.read_conn.execute("SELECT COUNT(*) FROM ltm_episodes_fts") as cur:
            assert (await cur.fetchone())[0] == 0
        async with store.read_conn.execute("SELECT COUNT(*) FROM ltm_episodes_vec") as cur:
            assert (await cur.fetchone())[0] == 0

        # 2. Vector validation rejects wrong dim, bool, NaN, Inf
        for bad_vec in ([1.0, 2.0], [True] * EMBEDDING_DIMENSIONS, [math.nan] * EMBEDDING_DIMENSIONS, [math.inf] * EMBEDDING_DIMENSIONS):
            with pytest.raises(ValueError):
                await store.upsert_belief_assertion(
                    assertion_id="b_bad_vec",
                    subject_key="x",
                    predicate="y",
                    object_value="z",
                    embedding=bad_vec,
                )

        # 3. Upsert conflict: vec0 DELETE+INSERT succeeds AND monotonic taint/provenance/capture/expiry hold!
        t_exp_early = now + timedelta(days=5)
        t_exp_late = now + timedelta(days=50)
        assert await store.upsert_belief_assertion(
            assertion_id="b_mono",
            subject_key="alice",
            predicate="note",
            object_value="initial web quote",
            provenance="external_untrusted",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            context_tainted=False,  # provenance=external_untrusted forces context_tainted=True!
            content_expires_at=t_exp_early,
            source_event_time=now,
            recorded_at=now,
            embedding=v_a,
        )
        # Re-upsert trying to downgrade taint, upgrade provenance, relax capture_policy & constraints,
        # extend expiry, AND replace embedding on same TEXT PRIMARY KEY!
        assert await store.upsert_belief_assertion(
            assertion_id="b_mono",
            subject_key="alice",
            predicate="note",
            object_value="updated quote",
            provenance="user_verified",
            visibility_scope="household",
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            context_tainted=False,
            content_expires_at=t_exp_late,
            source_event_time=now,
            recorded_at=now,
            embedding=v_b,
        )
        mono = await store.get_belief_assertion("b_mono")
        assert mono is not None
        assert mono.object_value == "updated quote"
        assert mono.provenance == "external_untrusted"
        assert mono.context_tainted is True
        assert mono.capture_policy == CapturePolicy.PRIVATE_ONLY
        assert mono.content_expires_at == to_utc_iso(t_exp_early)
        assert mono.visibility_constraints == ("household", "private:alice")

        # Multi-constraint conjunction blocks ("household",) alone and ("private:alice",) alone, admits BOTH!
        assert (
            await store.query_belief_assertions(
                allowed_visibility_scopes=("household",), now=now
            )
            == []
        )
        assert (
            await store.query_belief_assertions(
                allowed_visibility_scopes=("private:alice",), now=now
            )
            == []
        )
        assert (
            await store.search_belief_assertions_vec(
                query_embedding=v_b, allowed_visibility_scopes=("household",), now=now
            )
            == []
        )
        both_hits = await store.search_belief_assertions_vec(
            query_embedding=v_b,
            allowed_visibility_scopes=("household", "private:alice"),
            now=now,
        )
        assert len(both_hits) == 1
        assert both_hits[0].belief.assertion_id == "b_mono"
        assert both_hits[0].score > 0.99

        # Same re-upsert FTS5 + vec0 replacement & monotonicity on ltm_episodes
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_mono",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            participant_ids=("alice",),
            summary_text="OldKeywordAlpha only",
            provenance="external_untrusted",
            content_expires_at=t_exp_early,
            episode_start=now,
            episode_end=now,
            created_at=now,
            embedding=v_a,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_mono",
            stream_id="dm:alice",
            visibility_scope="household",
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            participant_ids=("alice",),
            summary_text="NewKeywordBeta fresh",
            provenance="user_verified",
            content_expires_at=t_exp_late,
            episode_start=now,
            episode_end=now,
            created_at=now,
            embedding=v_b,
        )
        # Old FTS keyword is gone, new FTS keyword works ONLY with BOTH scopes
        assert (
            await store.search_ltm_episodes_fts(
                query="OldKeywordAlpha",
                allowed_visibility_scopes=("household", "private:alice"),
                now=now,
            )
            == []
        )
        assert (
            await store.search_ltm_episodes_fts(
                query="NewKeywordBeta",
                allowed_visibility_scopes=("household",),
                now=now,
            )
            == []
        )
        ep_fts = await store.search_ltm_episodes_fts(
            query="NewKeywordBeta",
            allowed_visibility_scopes=("household", "private:alice"),
            now=now,
        )
        assert len(ep_fts) == 1
        assert ep_fts[0].episode.episode_summary_id == "ep_mono"
        assert ep_fts[0].episode.provenance == "external_untrusted"
        assert ep_fts[0].episode.context_tainted is True
        assert ep_fts[0].episode.capture_policy == CapturePolicy.PRIVATE_ONLY
        assert ep_fts[0].score > 0.0
        assert ep_fts[0].distance is None

        # 4. Zero-vector cosine distance=None maps safely to distance=1.0, score=0.0 and ranks LAST
        assert await store.upsert_belief_assertion(
            assertion_id="b_zero",
            subject_key="zero",
            predicate="vec",
            object_value="null dist",
            visibility_scope="household",
            source_event_time=now,
            recorded_at=now,
            embedding=v_zero,
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_real",
            subject_key="real",
            predicate="vec",
            object_value="unit match",
            visibility_scope="household",
            source_event_time=now,
            recorded_at=now,
            embedding=v_a,
        )
        z_belief_hits = await store.search_belief_assertions_vec(
            query_embedding=v_a,
            allowed_visibility_scopes=("household",),
            now=now,
            limit=5,
        )
        assert [h.belief.assertion_id for h in z_belief_hits] == ["b_real", "b_zero"]
        assert z_belief_hits[0].score > 0.99
        assert z_belief_hits[1].distance == 1.0 and z_belief_hits[1].score == 0.0

        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_zero",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="Zero vector episode",
            episode_start=now,
            episode_end=now,
            created_at=now,
            embedding=v_zero,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_real",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="Real vector episode",
            episode_start=now,
            episode_end=now,
            created_at=now,
            embedding=v_a,
        )
        z_ep_hits = await store.search_ltm_episodes_vec(
            query_embedding=v_a,
            allowed_visibility_scopes=("household",),
            now=now,
            limit=5,
        )
        assert [h.episode.episode_summary_id for h in z_ep_hits] == ["ep_real", "ep_zero"]
        assert z_ep_hits[0].score > 0.99
        assert z_ep_hits[1].distance == 1.0 and z_ep_hits[1].score == 0.0

        # 5. Progressive KNN oversampling steps past k=64 when 70 restricted rows precede permitted rows
        for idx in range(70):
            assert await store.upsert_ltm_episode(
                episode_summary_id=f"ep_priv_crowd_{idx:03d}",
                stream_id="dm:alice",
                visibility_scope="private:alice",
                participant_ids=("alice",),
                summary_text=f"Private crowd item {idx}",
                episode_start=now,
                episode_end=now,
                created_at=now,
                embedding=v_a,
            )
        crowd_hits = await store.search_ltm_episodes_vec(
            query_embedding=v_a,
            allowed_visibility_scopes=("household",),
            now=now,
            limit=4,
        )
        assert [h.episode.episode_summary_id for h in crowd_hits] == ["ep_real", "ep_zero"]

        # 6. Fail-closed empty scopes & FAIL_CLOSED_SCOPE & expiry filtering & purge fence
        for bad_scopes in ((), ("private:__none__",), ("",)):
            assert (
                await store.query_belief_assertions(allowed_visibility_scopes=bad_scopes, now=now)
                == []
            )
            assert (
                await store.search_belief_assertions_vec(
                    query_embedding=v_a, allowed_visibility_scopes=bad_scopes, now=now
                )
                == []
            )
            assert (
                await store.search_ltm_episodes_fts(
                    query="Real", allowed_visibility_scopes=bad_scopes, now=now
                )
                == []
            )
            assert (
                await store.search_ltm_episodes_vec(
                    query_embedding=v_a, allowed_visibility_scopes=bad_scopes, now=now
                )
                == []
            )

        # Expiry filtering across beliefs, episodes, and search_stm_fts(include_expired=False)
        t_after_exp = t_exp_early + timedelta(seconds=1)
        assert (
            await store.query_belief_assertions(
                allowed_visibility_scopes=("household", "private:alice"),
                now=t_after_exp,
                include_expired=False,
                subject_key="alice",
            )
            == []
        )
        assert (
            len(
                await store.query_belief_assertions(
                    allowed_visibility_scopes=("household", "private:alice"),
                    now=t_after_exp,
                    include_expired=True,
                    subject_key="alice",
                )
            )
            == 1
        )
        assert (
            await store.search_ltm_episodes_fts(
                query="NewKeywordBeta",
                allowed_visibility_scopes=("household", "private:alice"),
                now=t_after_exp,
                include_expired=False,
            )
            == []
        )
        assert (
            len(
                await store.search_ltm_episodes_fts(
                    query="NewKeywordBeta",
                    allowed_visibility_scopes=("household", "private:alice"),
                    now=t_after_exp,
                    include_expired=True,
                )
            )
            == 1
        )

        # search_stm_fts backward-compatible include_expired default (True) vs False
        await store.append_short_term_event(
            event_id="ev_stm_exp",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Expiring STM telescope note",
            provenance="user_stated",
            event_timestamp=now,
            retention_expires_at=t_exp_early,
        )
        assert (
            len(
                await store.search_stm_fts(
                    query="telescope",
                    allowed_visibility_scopes=("household",),
                )
            )
            == 1
        )
        assert (
            await store.search_stm_fts(
                query="telescope",
                allowed_visibility_scopes=("household",),
                now=t_after_exp,
                include_expired=False,
            )
            == []
        )

        # Purge fence immediately hides fenced rows from all search/query methods
        privacy.add_to_purge_fence({"b_real", "ep_real", "ev_stm_exp"})
        assert all(
            b.assertion_id != "b_real"
            for b in await store.query_belief_assertions(
                allowed_visibility_scopes=("household",), now=now
            )
        )
        assert all(
            h.belief.assertion_id != "b_real"
            for h in await store.search_belief_assertions_vec(
                query_embedding=v_a, allowed_visibility_scopes=("household",), now=now
            )
        )
        assert all(
            h.episode.episode_summary_id != "ep_real"
            for h in await store.search_ltm_episodes_fts(
                query="Real", allowed_visibility_scopes=("household",), now=now
            )
        )
        assert all(
            h.episode.episode_summary_id != "ep_real"
            for h in await store.search_ltm_episodes_vec(
                query_embedding=v_a, allowed_visibility_scopes=("household",), now=now
            )
        )
        assert (
            await store.search_stm_fts(
                query="telescope", allowed_visibility_scopes=("household",)
            )
            == []
        )


# ---------------------------------------------------------------------------
# 4. Byte-Level Forensic Verification: Explicit Purge + Retention Expiry
# ---------------------------------------------------------------------------


async def test_forensic_explicit_purge_and_retention_expiry_live_db_and_wal(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "forensic_ltm.db"
    sec_cfg = load_config("config").security
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)

    # Distinct canaries for text, vectors, and IDs
    raw_canary_explicit = "RAW_EXPLICIT_FORGET_SAFFRON_404"
    belief_subj_explicit = "SUBJ_SAFFRON_404"
    belief_pred_explicit = "PRED_SAFFRON_404"
    belief_val_explicit = "VAL_SAFFRON_404"
    ep_canary_explicit = "EPISODE_FORGET_SAFFRON_404"
    raw_canary_retention = "RAW_RETENTION_PAPRIKA_505"
    belief_val_retention = "VAL_RETENTION_PAPRIKA_505"
    ep_canary_retention = "EPISODE_RETENTION_PAPRIKA_505"
    anchor_standalone_id = "ANCHOR_STANDALONE_CANARY_606"

    vec_belief_explicit = _unit_vec(41)
    vec_ep_explicit = _unit_vec(42)
    vec_belief_retention = _unit_vec(43)
    vec_ep_retention = _unit_vec(44)
    vec_keep = _unit_vec(45)

    b_vec_exp_bytes = _pack_f32(vec_belief_explicit)
    e_vec_exp_bytes = _pack_f32(vec_ep_explicit)
    b_vec_ret_bytes = _pack_f32(vec_belief_retention)
    e_vec_ret_bytes = _pack_f32(vec_ep_retention)
    keep_vec_bytes = _pack_f32(vec_keep)

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD, now=t0
        )
        await store.upsert_person(
            person_id="charlie", display_name="Charlie", permission_tier=PermissionTier.GUEST, now=t0
        )

        # Surviving neighbor in the SAME vec0 chunk to verify partial-chunk erasure zeroes bytes!
        await store.upsert_belief_assertion(
            assertion_id="b_keep_neighbor",
            subject_key="alice",
            predicate="drink",
            object_value="matcha",
            visibility_scope="household",
            source_event_time=t0,
            recorded_at=t0,
            embedding=vec_keep,
        )
        await store.upsert_ltm_episode(
            episode_summary_id="ep_keep_neighbor",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="Alice brewed matcha tea",
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
            embedding=vec_keep,
        )

        # --- Target A: Explicit forget via resolve_forget_targets (FTS5 Porter stemming!) ---
        ev_explicit = "ev_bob_explicit_404"
        await store.append_short_term_event(
            event_id=ev_explicit,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content=f"Bob was jogging with {raw_canary_explicit}",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        await store.upsert_belief_assertion(
            assertion_id="b_explicit_404",
            subject_key=belief_subj_explicit,
            predicate=belief_pred_explicit,
            object_value=belief_val_explicit,
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD),
            source_event_time=t0,
            recorded_at=t0,
            source_event_ids=(ev_explicit,),
            embedding=vec_belief_explicit,
        )
        await store.upsert_ltm_episode(
            episode_summary_id="ep_explicit_404",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("bob",),
            summary_text=f"Bob talked about jogging routes and {ep_canary_explicit}",
            retention_class="approved_ltm",
            content_expires_at=privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD),
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
            source_event_ids=(ev_explicit,),
            embedding=vec_ep_explicit,
        )
        # Link surviving belief's superseded_by_id to b_explicit_404 to test ref cleanup
        await store.supersede_belief_assertion(
            old_assertion_id="b_keep_neighbor",
            new_assertion_id="b_explicit_404",
            valid_until=t0 + timedelta(days=1000),
        )

        # Standalone source anchor to verify 0 bytes of purged anchor ID in live DB + WAL
        await store.upsert_source_anchor(
            SourceAnchor(
                source_id=anchor_standalone_id,
                author_person_id="bob",
                visibility_scope="household",
                retention_class="approved_ltm",
                created_at=to_utc_iso(t0),
            )
        )
        await store.add_derivation_edge(
            parent_id=anchor_standalone_id,
            parent_kind="source_anchor",
            child_id="ep_explicit_404",
            child_kind="ltm_episode",
            now=t0,
        )

        # --- Target B: Retention expiry (Guest 7d / Household 365d) ---
        ev_retention = "ev_bob_retention_505"
        await store.append_short_term_event(
            event_id=ev_retention,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content=f"Bob cooked with {raw_canary_retention}",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        await store.upsert_belief_assertion(
            assertion_id="b_retention_505",
            subject_key="bob",
            predicate="spice",
            object_value=belief_val_retention,
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD),
            source_event_time=t0,
            recorded_at=t0,
            source_event_ids=(ev_retention,),
            embedding=vec_belief_retention,
        )
        await store.upsert_ltm_episode(
            episode_summary_id="ep_retention_505",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("bob",),
            summary_text=f"Bob shared recipe featuring {ep_canary_retention}",
            retention_class="approved_ltm",
            content_expires_at=privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD),
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
            source_event_ids=(ev_retention,),
            embedding=vec_ep_retention,
        )

        # Verify resolve_forget_targets uses ltm_episodes_fts (Porter stem: "jog" matches "jogging")
        # Guest Charlie is denied, Bob is authorized!
        assert (
            await privacy.resolve_forget_targets(
                queries=[f"jog {ep_canary_explicit}"],
                actor_person_id="charlie",
                actor_permission=PermissionTier.GUEST,
                allowed_visibility_scopes=("household",),
            )
            == []
        )
        bob_targets = await privacy.resolve_forget_targets(
            queries=[f"jog {ep_canary_explicit}"],
            actor_person_id="bob",
            actor_permission=PermissionTier.HOUSEHOLD,
            allowed_visibility_scopes=("household",),
        )
        assert set(bob_targets) == {ev_explicit, anchor_standalone_id}

        # Execute explicit purge WHILE STORE IS STILL OPEN
        rep_exp = await privacy.purge_events(bob_targets, now=t0 + timedelta(days=2))
        assert rep_exp.wal_truncated is True
        assert rep_exp.incomplete_checkpoint is False
        assert rep_exp.beliefs_purged == 1
        assert rep_exp.episodes_purged == 1
        assert rep_exp.ltm_fts_deleted == 1
        assert rep_exp.episode_vecs_deleted == 1
        assert rep_exp.belief_vecs_deleted == 1
        assert rep_exp.anchors_removed == 1

        # Verify live DB + WAL byte scan right now (before closing!)
        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert wal_bytes == b""
        for canary_bytes in (
            raw_canary_explicit.encode(),
            belief_subj_explicit.encode(),
            belief_pred_explicit.encode(),
            belief_val_explicit.encode(),
            ep_canary_explicit.encode(),
            anchor_standalone_id.encode(),
            b_vec_exp_bytes,
            b_vec_exp_bytes[:16],
            e_vec_exp_bytes,
            e_vec_exp_bytes[:16],
        ):
            assert canary_bytes not in db_bytes
            assert canary_bytes not in wal_bytes

        # Zero purged IDs in virtual tables, shadow rowid tables, edges, and anchors
        for sql, target_id in (
            ("SELECT COUNT(*) FROM ltm_episodes_fts WHERE episode_summary_id = ?", "ep_explicit_404"),
            ("SELECT COUNT(*) FROM ltm_episodes_vec_rowids WHERE id = ?", "ep_explicit_404"),
            ("SELECT COUNT(*) FROM belief_assertions_vec_rowids WHERE id = ?", "b_explicit_404"),
            ("SELECT COUNT(*) FROM derivation_edges WHERE parent_id = ? OR child_id = ?", "ep_explicit_404"),
            ("SELECT COUNT(*) FROM derivation_edges WHERE parent_id = ? OR child_id = ?", "b_explicit_404"),
            ("SELECT COUNT(*) FROM source_anchors WHERE source_id = ?", anchor_standalone_id),
        ):
            n = sql.count("?")
            async with store.read_conn.execute(sql, [target_id] * n) as cur:
                assert (await cur.fetchone())[0] == 0

        # Tombstoned rows have fail-closed constraints and cannot be resurrected
        async with store.read_conn.execute(
            "SELECT visibility_scope, visibility_constraints_json, superseded_by_id, tombstoned_at "
            "FROM belief_assertions WHERE assertion_id = 'b_explicit_404'"
        ) as cur:
            brow = await cur.fetchone()
            assert brow is not None
            assert brow[0] == "private:__none__"
            assert brow[1] == '["private:__none__"]'
            assert brow[2] is None and brow[3] is not None
        async with store.read_conn.execute(
            "SELECT visibility_scope, visibility_constraints_json, tombstoned_at "
            "FROM ltm_episodes WHERE episode_summary_id = 'ep_explicit_404'"
        ) as cur:
            erow = await cur.fetchone()
            assert erow is not None
            assert erow[0] == "private:__none__"
            assert erow[1] == '["private:__none__"]'
            assert erow[2] is not None
        assert (
            await store.upsert_belief_assertion(
                assertion_id="b_explicit_404",
                subject_key="revived",
                predicate="revived",
                object_value="revived",
                embedding=vec_belief_explicit,
            )
            is False
        )
        assert (
            await store.upsert_ltm_episode(
                episode_summary_id="ep_explicit_404",
                stream_id="room:living_room",
                visibility_scope="household",
                participant_ids=("bob",),
                summary_text="revived",
                embedding=vec_ep_explicit,
            )
            is False
        )
        # Surviving neighbor's superseded_by_id reference to b_explicit_404 was cleaned too!
        keep_b = await store.get_belief_assertion("b_keep_neighbor")
        assert keep_b is not None and keep_b.superseded_by_id is None
        assert keep_vec_bytes in db_bytes

        # --- Retention Sweep Step 1 (Day 100): raw STM expires, LTM + vecs + anchor survive ---
        t100 = t0 + timedelta(days=100)
        rep_100 = await privacy.sweep_expired_retention(now=t100)
        assert rep_100.stm_purged == 1
        assert rep_100.beliefs_purged == 0
        assert rep_100.episodes_purged == 0
        assert rep_100.wal_truncated is True
        assert await store.get_source_anchor(ev_retention) is not None
        db_100, wal_100 = _live_db_and_wal_bytes(db_path)
        assert raw_canary_retention.encode() not in db_100
        assert raw_canary_retention.encode() not in wal_100
        # Surviving LTM still searchable via FTS5 and sqlite-vec!
        assert any(
            h.belief.assertion_id == "b_retention_505"
            for h in await store.search_belief_assertions_vec(
                query_embedding=vec_belief_retention,
                allowed_visibility_scopes=("household",),
                world_time_utc=t100,
                belief_time_utc=t100,
                now=t100,
            )
        )
        assert any(
            h.episode.episode_summary_id == "ep_retention_505"
            for h in await store.search_ltm_episodes_vec(
                query_embedding=vec_ep_retention,
                allowed_visibility_scopes=("household",),
                now=t100,
            )
        )

        # --- Retention Sweep Step 2 (Day 366): household LTM + FTS5 + vec0 + anchor all erased ---
        t366 = t0 + timedelta(days=366)
        rep_366 = await privacy.sweep_expired_retention(now=t366)
        assert rep_366.beliefs_purged == 1
        assert rep_366.episodes_purged == 1
        assert rep_366.ltm_fts_deleted == 1
        assert rep_366.episode_vecs_deleted == 1
        assert rep_366.belief_vecs_deleted == 1
        assert rep_366.anchors_removed == 1
        assert rep_366.wal_truncated is True
        assert await store.get_source_anchor(ev_retention) is None

        db_366, wal_366 = _live_db_and_wal_bytes(db_path)
        assert wal_366 == b""
        for canary_bytes in (
            belief_val_retention.encode(),
            ep_canary_retention.encode(),
            b_vec_ret_bytes,
            b_vec_ret_bytes[:16],
            e_vec_ret_bytes,
            e_vec_ret_bytes[:16],
        ):
            assert canary_bytes not in db_366
            assert canary_bytes not in wal_366

        # Neighbor vector still intact and retrievable!
        keep_ep_hits = await store.search_ltm_episodes_vec(
            query_embedding=vec_keep,
            allowed_visibility_scopes=("household",),
            now=t366,
        )
        assert [h.episode.episode_summary_id for h in keep_ep_hits] == ["ep_keep_neighbor"]


async def test_chunked_purge_over_500_beliefs_and_episodes_with_vectors(tmp_path: Path) -> None:
    now = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    now_iso = to_utc_iso(now)
    v_chunk = _unit_vec(77)
    v_bytes = _pack_f32(v_chunk)
    db_path = tmp_path / "chunk_ltm_520.db"

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)
        root_ev = "ev_root_chunk_520"
        await store.append_short_term_event(
            event_id=root_ev,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Root event for 520 derived LTM rows",
            provenance="user_stated",
            event_timestamp=now,
        )
        async with store.transaction() as conn:
            for idx in range(520):
                bid = f"b_chunk_{idx:04d}"
                eid = f"ep_chunk_{idx:04d}"
                await conn.execute(
                    """
                    INSERT INTO belief_assertions (
                        assertion_id, subject_key, predicate, object_value, provenance,
                        visibility_scope, visibility_constraints_json, source_event_time,
                        valid_from, recorded_at
                    ) VALUES (?, 's', 'p', ?, 'user_stated', 'household', '["household"]', ?, ?, ?)
                    """,
                    (bid, f"CHUNK_BELIEF_CANARY_{idx}", now_iso, now_iso, now_iso),
                )
                await conn.execute(
                    "INSERT INTO belief_assertions_vec (assertion_id, embedding) VALUES (?, ?)",
                    (bid, v_bytes),
                )
                await conn.execute(
                    """
                    INSERT INTO derivation_edges (parent_id, parent_kind, child_id, child_kind, created_at)
                    VALUES (?, 'short_term_event', ?, 'belief_assertion', ?)
                    """,
                    (root_ev, bid, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO ltm_episodes (
                        episode_summary_id, stream_id, visibility_scope, visibility_constraints_json,
                        participant_ids_json, summary_text, provenance, episode_start, episode_end, created_at
                    ) VALUES (?, 'room:living_room', 'household', '["household"]', '["alice"]',
                              ?, 'user_stated', ?, ?, ?)
                    """,
                    (eid, f"CHUNK_EP_CANARY_{idx}", now_iso, now_iso, now_iso),
                )
                await conn.execute(
                    """
                    INSERT INTO ltm_episodes_fts (
                        episode_summary_id, stream_id, visibility_scope, summary_text
                    ) VALUES (?, 'room:living_room', 'household', ?)
                    """,
                    (eid, f"CHUNK_EP_CANARY_{idx}"),
                )
                await conn.execute(
                    "INSERT INTO ltm_episodes_vec (episode_summary_id, embedding) VALUES (?, ?)",
                    (eid, v_bytes),
                )
                await conn.execute(
                    """
                    INSERT INTO derivation_edges (parent_id, parent_kind, child_id, child_kind, created_at)
                    VALUES (?, 'short_term_event', ?, 'ltm_episode', ?)
                    """,
                    (root_ev, eid, now_iso),
                )

        rep = await privacy.purge_events([root_ev], now=now + timedelta(seconds=5))
        assert rep.beliefs_purged == 520
        assert rep.belief_vecs_deleted == 520
        assert rep.episodes_purged == 520
        assert rep.ltm_fts_deleted == 520
        assert rep.episode_vecs_deleted == 520
        assert rep.wal_truncated is True

        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert b"CHUNK_BELIEF_CANARY" not in db_bytes
        assert b"CHUNK_EP_CANARY" not in db_bytes
        assert v_bytes not in db_bytes
        assert wal_bytes == b""


# ---------------------------------------------------------------------------
# 5. Unconsolidated STM Queue, mark_stm_events_consolidated & commit_consolidation_batch
# ---------------------------------------------------------------------------


async def test_unconsolidated_stm_queue_and_atomic_commit_consolidation_batch(
    tmp_path: Path,
) -> None:
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    async with SqliteCognitiveStore(tmp_path / "consolidate.db") as store:
        privacy = PrivacyManager(store)

        # Seed chronological STM events: human, efference, expired, and fenced
        await store.append_short_term_event(
            event_id="ev_1",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="First human turn",
            provenance="user_stated",
            event_timestamp=t0,
        )
        await store.append_short_term_event(
            event_id="ev_2_eff",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content="AI efference reply",
            provenance="self_output",
            is_efference_copy=True,
            event_timestamp=t0 + timedelta(seconds=1),
        )
        await store.append_short_term_event(
            event_id="ev_3_expired",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="charlie",
            raw_content="Already expired guest turn",
            provenance="external_untrusted",
            event_timestamp=t0 - timedelta(days=10),
            retention_expires_at=t0 - timedelta(days=3),
        )
        await store.append_short_term_event(
            event_id="ev_4_fenced",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Fenced turn",
            provenance="user_stated",
            event_timestamp=t0 + timedelta(seconds=2),
        )
        await store.append_short_term_event(
            event_id="ev_5",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Second human turn",
            provenance="user_stated",
            event_timestamp=t0 + timedelta(seconds=3),
        )
        privacy.add_to_purge_fence({"ev_4_fenced"})

        # list_unconsolidated_stm_events filters expired + fenced, honors exclude_efference & order
        all_uncons = await store.list_unconsolidated_stm_events(limit=10, now=t0 + timedelta(seconds=10))
        assert [e.event_id for e in all_uncons] == ["ev_1", "ev_2_eff", "ev_5"]

        human_only = await store.list_unconsolidated_stm_events(
            limit=10, exclude_efference=True, now=t0 + timedelta(seconds=10)
        )
        assert [e.event_id for e in human_only] == ["ev_1", "ev_5"]

        # Seed existing beliefs to test atomic supersede & contest inside commit_consolidation_batch
        assert await store.upsert_belief_assertion(
            assertion_id="b_old_sup",
            subject_key="alice",
            predicate="car",
            object_value="sedan",
            visibility_scope="household",
            source_event_time=t0 - timedelta(days=30),
            valid_from=t0 - timedelta(days=30),
            recorded_at=t0 - timedelta(days=30),
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_old_contest",
            subject_key="bob",
            predicate="lunch",
            object_value="ramen",
            visibility_scope="household",
            source_event_time=t0 - timedelta(days=5),
            valid_from=t0 - timedelta(days=5),
            recorded_at=t0 - timedelta(days=5),
        )

        t_commit = t0 + timedelta(minutes=5)
        v_b = _unit_vec(90)
        v_ep = _unit_vec(91)

        # Rejection 1: fenced STM ID -> returns False, zero partial writes
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("ev_1", "ev_4_fenced"),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_should_rollback_1",
                        subject_key="alice",
                        predicate="car",
                        object_value="hatchback",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        confidence=0.9,
                        source_event_time=t0,
                        valid_from=t0,
                        source_event_ids=("ev_1",),
                        embedding=v_b,
                    ),
                ),
                consolidated_at=t_commit,
            )
            is False
        )
        assert await store.get_belief_assertion("b_should_rollback_1") is None

        # Rejection 2: NO_STORE belief in batch -> returns False, zero partial writes
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("ev_1",),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_ok_first",
                        subject_key="alice",
                        predicate="car",
                        object_value="hatchback",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        confidence=0.9,
                        source_event_time=t0,
                        valid_from=t0,
                    ),
                    ConsolidationBeliefWrite(
                        assertion_id="b_nostore_second",
                        subject_key="alice",
                        predicate="secret",
                        object_value="nope",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="private:alice",
                        visibility_constraints=("private:alice",),
                        capture_policy=CapturePolicy.NO_STORE,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        confidence=0.9,
                        source_event_time=t0,
                        valid_from=t0,
                    ),
                ),
                consolidated_at=t_commit,
            )
            is False
        )
        assert await store.get_belief_assertion("b_ok_first") is None

        # Rejection 3: missing STM event ID -> returns False
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("ev_1", "ev_missing_999"),
                consolidated_at=t_commit,
            )
            is False
        )

        # Rejection 3b: target belief already tombstoned -> entire batch rolls back (zero partial writes)
        assert await store.upsert_belief_assertion(
            assertion_id="b_already_tomb",
            subject_key="alice",
            predicate="tmp",
            object_value="val",
            visibility_scope="household",
            source_event_time=t0,
            recorded_at=t0,
        )
        await privacy.purge_events(["b_already_tomb"], now=t0 + timedelta(seconds=5))
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("ev_1",),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_partial_rollback_check",
                        subject_key="alice",
                        predicate="car",
                        object_value="wagon",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        confidence=0.9,
                        source_event_time=t0,
                        valid_from=t0,
                        embedding=v_b,
                    ),
                    ConsolidationBeliefWrite(
                        assertion_id="b_already_tomb",
                        subject_key="alice",
                        predicate="tmp",
                        object_value="resurrect",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        confidence=0.9,
                        source_event_time=t0,
                        valid_from=t0,
                    ),
                ),
                consolidated_at=t_commit,
            )
            is False
        )
        assert await store.get_belief_assertion("b_partial_rollback_check") is None
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM belief_assertions_vec WHERE assertion_id = 'b_partial_rollback_check'"
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        # ev_1 still unconsolidated!
        assert any(
            e.event_id == "ev_1"
            for e in await store.list_unconsolidated_stm_events(limit=10, now=t_commit)
        )

        # Rejection 4: atomic commit succeeds cleanly!
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("ev_1", "ev_2_eff"),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_new_car",
                        subject_key="alice",
                        predicate="car",
                        object_value="electric suv",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        confidence=0.92,
                        source_event_time=t0,
                        valid_from=t0,
                        source_event_ids=("ev_1",),
                        embedding=v_b,
                        supersede_ids=("b_old_sup",),
                        supersede_valid_until=t0,
                    ),
                    ConsolidationBeliefWrite(
                        assertion_id="b_new_lunch",
                        subject_key="bob",
                        predicate="lunch",
                        object_value="sushi",
                        assertion_status="contested",
                        provenance="external_untrusted",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,  # external_untrusted forces True!
                        retention_class="approved_ltm",
                        content_expires_at=t0 + timedelta(days=7),
                        confidence=0.6,
                        source_event_time=t0,
                        valid_from=t0,
                        source_event_ids=("ev_1", "ev_2_eff"),
                        contest_ids=("b_old_contest",),
                    ),
                ),
                episodes=(
                    ConsolidationEpisodeWrite(
                        episode_summary_id="ep_batch_1",
                        stream_id="room:living_room",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        participant_ids=("alice",),
                        summary_text="Alice discussed buying an electric suv",
                        provenance="user_stated",
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=None,
                        importance_score=0.8,
                        episode_start=t0,
                        episode_end=t0 + timedelta(seconds=1),
                        source_event_ids=("ev_1", "ev_2_eff"),
                        embedding=v_ep,
                    ),
                ),
                consolidated_at=t_commit,
            )
            is True
        )

        # Verify all atomic effects: beliefs, transitions, vectors, FTS5, edges, consolidated_at!
        b_car = await store.get_belief_assertion("b_new_car")
        assert b_car is not None and b_car.object_value == "electric suv"
        b_old_sup = await store.get_belief_assertion("b_old_sup")
        assert b_old_sup is not None
        assert b_old_sup.assertion_status == "superseded"
        assert b_old_sup.superseded_by_id == "b_new_car"
        assert b_old_sup.valid_until == to_utc_iso(t0)
        assert b_old_sup.invalidated_at is None

        b_lunch = await store.get_belief_assertion("b_new_lunch")
        assert b_lunch is not None and b_lunch.context_tainted is True
        b_old_c = await store.get_belief_assertion("b_old_contest")
        assert b_old_c is not None and b_old_c.assertion_status == "contested"

        assert [
            h.belief.assertion_id
            for h in await store.search_belief_assertions_vec(
                query_embedding=v_b, allowed_visibility_scopes=("household",), now=t_commit
            )
        ] == ["b_new_car"]
        assert [
            h.episode.episode_summary_id
            for h in await store.search_ltm_episodes_fts(
                query="electric suv", allowed_visibility_scopes=("household",), now=t_commit
            )
        ] == ["ep_batch_1"]
        assert [
            h.episode.episode_summary_id
            for h in await store.search_ltm_episodes_vec(
                query_embedding=v_ep, allowed_visibility_scopes=("household",), now=t_commit
            )
        ] == ["ep_batch_1"]

        # ev_1 and ev_2_eff are now consolidated; only ev_5 remains unconsolidated
        remaining = await store.list_unconsolidated_stm_events(limit=10, now=t_commit)
        assert [e.event_id for e in remaining] == ["ev_5"]

        # Re-committing already consolidated ev_1 is rejected!
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("ev_1",),
                consolidated_at=t_commit,
            )
            is False
        )

        # mark_stm_events_consolidated marks ev_5 and skips fenced ev_4_fenced & consolidated ev_1
        marked = await store.mark_stm_events_consolidated(
            ["ev_1", "ev_4_fenced", "ev_5"], consolidated_at=t_commit
        )
        assert marked == 1
        assert await store.list_unconsolidated_stm_events(limit=10, now=t_commit) == []


# ---------------------------------------------------------------------------
# 6. D1 Drift Remediation Regressions (Recalled LTM Trace Erasure & Monotonic Scope)
# ---------------------------------------------------------------------------


async def test_purge_and_ltm_retention_wipe_traces_exposed_to_recalled_belief_and_episode(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ltm_trace_exposure.db"
    sec_cfg = load_config("config").security
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    t100 = t0 + timedelta(days=100)
    t150 = t0 + timedelta(days=150)
    t366 = t0 + timedelta(days=366)

    trace_canary_purge_b = "TRACE_RECALLED_BELIEF_PURGE_CANARY_701"
    trace_canary_purge_ep = "TRACE_RECALLED_EPISODE_PURGE_CANARY_702"
    trace_canary_ret_b = "TRACE_RECALLED_BELIEF_RETENTION_CANARY_703"
    trace_canary_ret_ep = "TRACE_RECALLED_EPISODE_RETENTION_CANARY_704"

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD, now=t0
        )

        # Unrelated Alice event, goal, and reminder that MUST survive both purges
        alice_ev_id = "ev_alice_unrelated_day150"
        alice_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice unrelated surviving goal",
            status="active",
            goal_version=1,
            created_at=t150,
            updated_at=t150,
        )
        assert await store.upsert_goal_cas(alice_goal, expected_version=None) is True
        await store.append_short_term_event(
            event_id=alice_ev_id,
            trace_id=str(uuid4()),
            goal_id=str(alice_goal.goal_id),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Alice asks a question on day 150",
            provenance="user_stated",
            event_timestamp=t150,
            retention_expires_at=None,
        )
        alice_rem = StoredReminder(
            reminder_id="rem_alice_unrelated",
            goal_id=str(alice_goal.goal_id),
            source_event_id=alice_ev_id,
            owner_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
            text="Alice surviving reminder",
            due_at_utc=to_utc_iso(t366 + timedelta(days=10)),
            due_at_label="next week",
            status="pending",
            created_at=to_utc_iso(t150),
        )
        assert await store.upsert_reminder(alice_rem) is True

        hh_exp = privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD)
        # Seed Bob's two source events (A for explicit purge via anchor; B for Day-366 expiry)
        for tag, ev_id, b_id, ep_id in (
            ("explicit", "ev_bob_src_a", "b_bob_a", "ep_bob_a"),
            ("retention", "ev_bob_src_b", "b_bob_b", "ep_bob_b"),
        ):
            await store.append_short_term_event(
                event_id=ev_id,
                trace_id=str(uuid4()),
                stream_id="room:living_room",
                visibility_scope="household",
                speaker_person_id="bob",
                raw_content=f"Bob raw statement {tag}",
                provenance="user_stated",
                event_timestamp=t0,
                retention_expires_at=t0 + timedelta(days=90),
            )
            assert await store.upsert_belief_assertion(
                assertion_id=b_id,
                subject_key="bob",
                predicate=f"fact_{tag}",
                object_value=f"value_{tag}",
                visibility_scope="household",
                retention_class="approved_ltm",
                content_expires_at=hh_exp,
                source_event_time=t0,
                recorded_at=t0,
                source_event_ids=(ev_id,),
            )
            assert await store.upsert_ltm_episode(
                episode_summary_id=ep_id,
                stream_id="room:living_room",
                visibility_scope="household",
                participant_ids=("bob",),
                summary_text=f"Bob episode summary {tag}",
                retention_class="approved_ltm",
                content_expires_at=hh_exp,
                episode_start=t0,
                episode_end=t0,
                created_at=t0,
                source_event_ids=(ev_id,),
            )

        # Day 100 sweep: raw STM ev_bob_src_a & ev_bob_src_b expire; source_anchors & LTM survive
        rep100 = await privacy.sweep_expired_retention(now=t100)
        assert rep100.stm_purged == 2
        assert rep100.beliefs_purged == 0
        assert rep100.episodes_purged == 0
        assert await store.get_source_anchor("ev_bob_src_a") is not None
        assert await store.get_source_anchor("ev_bob_src_b") is not None

        # Day 150 recall: cognitive_traces linked ONLY via trace_context_events to LTM IDs!
        tr_purge_b = await store.record_trace(
            trace_id=uuid4(),
            event_id=alice_ev_id,
            stage="executive_plan",
            payload={"recalled_belief": trace_canary_purge_b},
            context_event_ids=("b_bob_a",),
        )
        tr_purge_ep = await store.record_trace(
            trace_id=uuid4(),
            event_id=alice_ev_id,
            stage="executive_plan",
            payload={"recalled_episode": trace_canary_purge_ep},
            context_event_ids=("ep_bob_a",),
        )
        tr_ret_b = await store.record_trace(
            trace_id=uuid4(),
            event_id=alice_ev_id,
            stage="executive_plan",
            payload={"recalled_belief": trace_canary_ret_b},
            context_event_ids=("b_bob_b",),
        )
        tr_ret_ep = await store.record_trace(
            trace_id=uuid4(),
            event_id=alice_ev_id,
            stage="executive_plan",
            payload={"recalled_episode": trace_canary_ret_ep},
            context_event_ids=("ep_bob_b",),
        )
        assert all(tid is not None for tid in (tr_purge_b, tr_purge_ep, tr_ret_b, tr_ret_ep))

        # (a) Explicit purge from surviving source_anchor wipes traces exposed to b_bob_a & ep_bob_a
        rep_purge = await privacy.purge_events(["ev_bob_src_a"], now=t150 + timedelta(seconds=10))
        assert rep_purge.beliefs_purged == 1
        assert rep_purge.episodes_purged == 1
        assert rep_purge.traces_purged == 2
        assert rep_purge.anchors_removed == 1
        assert rep_purge.wal_truncated is True

        for tid in (tr_purge_b, tr_purge_ep):
            async with store.read_conn.execute(
                "SELECT payload_json, tombstoned_at FROM cognitive_traces WHERE trace_row_id = ?",
                (tid,),
            ) as cur:
                row = await cur.fetchone()
                assert row is not None and row[0] == "{}" and row[1] is not None
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM trace_context_events WHERE context_event_id IN ('b_bob_a', 'ep_bob_a')"
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        db_after_purge, wal_after_purge = _live_db_and_wal_bytes(db_path)
        assert wal_after_purge == b""
        assert trace_canary_purge_b.encode() not in db_after_purge
        assert trace_canary_purge_ep.encode() not in db_after_purge

        # Alice's unrelated goal, reminder, and STM turn survive intact!
        assert await store.get_goal(alice_goal.goal_id) is not None
        assert await store.get_reminder(alice_rem.reminder_id) is not None
        assert await store.get_short_term_event(alice_ev_id) is not None

        # (b) Day 366 retention sweep wipes traces exposed to expired b_bob_b & ep_bob_b
        rep366 = await privacy.sweep_expired_retention(now=t366)
        assert rep366.beliefs_purged == 1
        assert rep366.episodes_purged == 1
        assert rep366.traces_purged == 2
        assert rep366.anchors_removed == 1
        assert rep366.wal_truncated is True

        for tid in (tr_ret_b, tr_ret_ep):
            async with store.read_conn.execute(
                "SELECT payload_json, tombstoned_at FROM cognitive_traces WHERE trace_row_id = ?",
                (tid,),
            ) as cur:
                row = await cur.fetchone()
                assert row is not None and row[0] == "{}" and row[1] is not None
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM trace_context_events WHERE context_event_id IN ('b_bob_b', 'ep_bob_b')"
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        db_after_ret, wal_after_ret = _live_db_and_wal_bytes(db_path)
        assert wal_after_ret == b""
        assert trace_canary_ret_b.encode() not in db_after_ret
        assert trace_canary_ret_ep.encode() not in db_after_ret

        # Unrelated Alice goal, reminder, and STM turn STILL survive intact!
        assert await store.get_goal(alice_goal.goal_id) is not None
        assert await store.get_reminder(alice_rem.reminder_id) is not None
        assert await store.get_short_term_event(alice_ev_id) is not None


async def test_ltm_upsert_conflict_preserves_strictest_visibility_scope(tmp_path: Path) -> None:
    now = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    async with SqliteCognitiveStore(tmp_path / "strictest_scope.db") as store:
        # 1. Insert private:alice belief & episode
        assert await store.upsert_belief_assertion(
            assertion_id="b_scope_mono",
            subject_key="alice",
            predicate="journal",
            object_value="private entry 1",
            visibility_scope="private:alice",
            source_event_time=now,
            recorded_at=now,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_scope_mono",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            participant_ids=("alice",),
            summary_text="Alice private journal discussion",
            episode_start=now,
            episode_end=now,
            created_at=now,
        )

        # 2. Upsert same IDs with broader visibility_scope='household' -> MUST NOT broaden!
        assert await store.upsert_belief_assertion(
            assertion_id="b_scope_mono",
            subject_key="alice",
            predicate="journal",
            object_value="private entry 2",
            visibility_scope="household",
            source_event_time=now,
            recorded_at=now,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_scope_mono",
            stream_id="dm:alice",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="Alice private journal updated",
            episode_start=now,
            episode_end=now,
            created_at=now,
        )

        b_row = await store.get_belief_assertion("b_scope_mono")
        assert b_row is not None
        assert b_row.visibility_scope == "private:alice"
        assert b_row.visibility_constraints == ("household", "private:alice")

        eps = await store.list_ltm_episodes(
            allowed_visibility_scopes=("household", "private:alice"), now=now
        )
        assert len(eps) == 1
        assert eps[0].episode_summary_id == "ep_scope_mono"
        assert eps[0].visibility_scope == "private:alice"
        assert eps[0].visibility_constraints == ("household", "private:alice")

        async with store.read_conn.execute(
            "SELECT visibility_scope FROM ltm_episodes_fts WHERE episode_summary_id = 'ep_scope_mono'"
        ) as cur:
            fts_row = await cur.fetchone()
            assert fts_row is not None and fts_row[0] == "private:alice"

        # 3. Conflicting distinct private principals (private:alice + private:bob) fail closed!
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_scope_mono",
            stream_id="dm:bob",
            visibility_scope="private:bob",
            participant_ids=("alice", "bob"),
            summary_text="Conflicting private scope",
            episode_start=now,
            episode_end=now,
            created_at=now,
        )
        async with store.read_conn.execute(
            "SELECT visibility_scope FROM ltm_episodes WHERE episode_summary_id = 'ep_scope_mono'"
        ) as cur:
            assert (await cur.fetchone())[0] == "private:__none__"
        async with store.read_conn.execute(
            "SELECT visibility_scope FROM ltm_episodes_fts WHERE episode_summary_id = 'ep_scope_mono'"
        ) as cur:
            assert (await cur.fetchone())[0] == "private:__none__"
        assert (
            await store.search_ltm_episodes_fts(
                query="Conflicting",
                allowed_visibility_scopes=("household", "private:alice"),
                now=now,
            )
            == []
        )


# ---------------------------------------------------------------------------
# 7. Audit Pass 1 Remediation Regressions (R3 / C9.3: H3 & L2a)
# ---------------------------------------------------------------------------


async def test_r3_day366_sweep_cascades_expiring_ltm_into_derived_stm_and_gc_anchor(
    tmp_path: Path,
) -> None:
    """
    H3 (C9.3): On Day 366, sweep_expired_retention MUST iterate to fixed point starting from
    expiring LTM beliefs/episodes, cascading through derivation_edges into derived STM efference
    copies (even when eff_hop2.retention_expires_at = Day 392!), derived LTM rows, non-protected
    goals, and exposed traces BEFORE GC'ing orphan source_anchors — leaving 0 leaked text/vector
    bytes in DB+WAL while preserving Alice's unrelated human STM turn and protected goals intact.
    """
    db_path = tmp_path / "r3_day366_cascade.db"
    sec_cfg = load_config("config").security
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    t100 = t0 + timedelta(days=100)
    t300 = t0 + timedelta(days=300)
    t301 = t0 + timedelta(days=301)
    t302 = t0 + timedelta(days=302)
    t366 = t0 + timedelta(days=366)
    t392 = t0 + timedelta(days=392)

    canary_bob_raw = "CANARY_H3_BOB_RAW_DAY0"
    canary_belief1 = "CANARY_H3_BELIEF1_VINTAGE_LEICA"
    canary_ep1 = "CANARY_H3_EP1_CAMERA_TALK"
    canary_eff1 = "CANARY_H3_EFF1_DAY300"
    canary_bhop1 = "CANARY_H3_BHOP1_RECONSOLIDATED"
    canary_ephop1 = "CANARY_H3_EPHOP1_RECONSOLIDATED"
    canary_eff_hop2 = "CANARY_H3_EFF_HOP2_DAY392"
    canary_eff_ep2 = "CANARY_H3_EFF_EP_CHILD_DAY392"
    canary_guest_goal = "CANARY_H3_GUEST_GOAL_DERIVED"
    canary_guest_eff = "CANARY_H3_GUEST_GOAL_EFF"
    canary_trace_hop2 = "CANARY_H3_TRACE_HOP2_EXPOSED"
    canary_alice_human = "CANARY_H3_ALICE_HUMAN_SURVIVES"
    canary_alice_goal = "CANARY_H3_ALICE_PROTECTED_GOAL_SURVIVES"
    canary_alice_goal_eff = "CANARY_H3_ALICE_PROTECTED_GOAL_EFF_SURVIVES"
    canary_approved_eff = "CANARY_H3_APPROVED_LTM_EFF_SURVIVES"

    vec_b1 = _unit_vec(121)
    vec_bhop1 = _unit_vec(122)
    vec_ep1 = _unit_vec(123)
    vec_ephop1 = _unit_vec(124)

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD, now=t0
        )
        await store.upsert_person(
            person_id="charlie", display_name="Charlie", permission_tier=PermissionTier.GUEST, now=t0
        )

        # Day 0: Bob's raw STM (90d) -> belief_1 (365d) + ep_1 (365d)
        hh_exp = privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD)
        assert hh_exp == t0 + timedelta(days=365)

        assert await store.append_short_term_event(
            event_id="ev_bob_d0",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content=f"Bob said {canary_bob_raw}",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        assert await store.upsert_belief_assertion(
            assertion_id="belief_1",
            subject_key="bob",
            predicate="camera",
            object_value=canary_belief1,
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=hh_exp,
            source_event_time=t0,
            recorded_at=t0,
            source_event_ids=("ev_bob_d0",),
            embedding=vec_b1,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_1",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("bob",),
            summary_text=f"Bob discussed {canary_ep1}",
            retention_class="approved_ltm",
            content_expires_at=hh_exp,
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
            source_event_ids=("ev_bob_d0",),
            embedding=vec_ep1,
        )

        # Day 100: Raw STM expires; source_anchor('ev_bob_d0') + belief_1 + ep_1 survive
        rep100 = await privacy.sweep_expired_retention(now=t100)
        assert rep100.stm_purged == 1
        assert rep100.beliefs_purged == 0
        assert rep100.episodes_purged == 0
        assert await store.get_source_anchor("ev_bob_d0") is not None

        # Day 300: Alice's human STM turn (indefinite) + AI recalls belief_1 -> eff_1
        assert await store.append_short_term_event(
            event_id="ev_alice_human_d300",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content=f"Alice asks about photography {canary_alice_human}",
            provenance="user_stated",
            is_efference_copy=False,
            event_timestamp=t300,
            retention_expires_at=None,
        )
        assert await store.append_short_term_event(
            event_id="eff_1",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content=f"Recalled {canary_eff1}",
            provenance="self_output",
            is_efference_copy=True,
            retention_class="derived",
            event_timestamp=t300,
            retention_expires_at=t392,  # Intentionally past Day 366 to prove LTM->STM cascade!
        )
        assert await store.add_derivation_edge(
            parent_id="belief_1",
            parent_kind="belief_assertion",
            child_id="eff_1",
            child_kind="short_term_event",
            now=t300,
        )
        assert await store.add_derivation_edge(
            parent_id="ev_alice_human_d300",
            parent_kind="short_term_event",
            child_id="eff_1",
            child_kind="short_term_event",
            now=t300,
        )
        # Even if a bizarre edge pointed to a human turn or an approved_ltm efference,
        # the cascade MUST NEVER wipe non-efference human turns or approved_ltm rows!
        assert await store.append_short_term_event(
            event_id="eff_approved_ltm",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content=f"Pinned {canary_approved_eff}",
            provenance="self_output",
            is_efference_copy=True,
            retention_class="approved_ltm",
            event_timestamp=t300,
            retention_expires_at=None,
        )
        assert await store.add_derivation_edge(
            parent_id="belief_1",
            parent_kind="belief_assertion",
            child_id="eff_approved_ltm",
            child_kind="short_term_event",
            now=t300,
        )

        # Day 301: Multi-hop re-consolidated LTM (content_expires_at=None simulates legacy/laundered LTM)
        assert await store.upsert_belief_assertion(
            assertion_id="b_hop1",
            subject_key="bob",
            predicate="camera_hop1",
            object_value=canary_bhop1,
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=None,
            source_event_time=t301,
            recorded_at=t301,
            source_event_ids=("eff_1", "ev_alice_human_d300"),
            embedding=vec_bhop1,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_hop1",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text=f"Followup {canary_ephop1}",
            retention_class="approved_ltm",
            content_expires_at=None,
            episode_start=t301,
            episode_end=t301,
            created_at=t301,
            source_event_ids=("eff_1",),
            embedding=vec_ephop1,
        )

        # Day 302: Second-hop efference copies with retention_expires_at = Day 392!
        assert await store.append_short_term_event(
            event_id="eff_hop2",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content=f"Second hop {canary_eff_hop2}",
            provenance="self_output",
            is_efference_copy=True,
            retention_class="derived",
            event_timestamp=t302,
            retention_expires_at=t392,
        )
        assert await store.add_derivation_edge(
            parent_id="b_hop1",
            parent_kind="belief_assertion",
            child_id="eff_hop2",
            child_kind="short_term_event",
            now=t302,
        )
        assert await store.append_short_term_event(
            event_id="eff_ep_hop2",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content=f"Episode child {canary_eff_ep2}",
            provenance="self_output",
            is_efference_copy=True,
            retention_class="derived",
            event_timestamp=t302,
            retention_expires_at=t392,
        )
        assert await store.add_derivation_edge(
            parent_id="ep_1",
            parent_kind="ltm_episode",
            child_id="eff_ep_hop2",
            child_kind="short_term_event",
            now=t302,
        )

        # Non-protected guest goal derived from belief_1 (MUST be wiped + its goal-linked efference)
        guest_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="charlie",
            visibility_scope="household",
            summary=canary_guest_goal,
            status="active",
            goal_version=1,
            created_at=t302,
            updated_at=t302,
        )
        assert await store.upsert_goal_cas(guest_goal, expected_version=None) is True
        assert await store.add_derivation_edge(
            parent_id="belief_1",
            parent_kind="belief_assertion",
            child_id=str(guest_goal.goal_id),
            child_kind="goal",
            now=t302,
        )
        assert await store.append_short_term_event(
            event_id="eff_guest_goal_child",
            trace_id=str(uuid4()),
            goal_id=str(guest_goal.goal_id),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content=canary_guest_eff,
            provenance="self_output",
            is_efference_copy=True,
            retention_class="derived",
            event_timestamp=t302,
            retention_expires_at=t392,
        )

        # Protected OWNER goal derived from belief_1 (MUST survive AND stop cascade to its efference)
        alice_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary=canary_alice_goal,
            status="active",
            goal_version=1,
            created_at=t302,
            updated_at=t302,
        )
        assert await store.upsert_goal_cas(alice_goal, expected_version=None) is True
        assert await store.add_derivation_edge(
            parent_id="belief_1",
            parent_kind="belief_assertion",
            child_id=str(alice_goal.goal_id),
            child_kind="goal",
            now=t302,
        )
        assert await store.append_short_term_event(
            event_id="eff_alice_protected_goal",
            trace_id=str(uuid4()),
            goal_id=str(alice_goal.goal_id),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content=canary_alice_goal_eff,
            provenance="self_output",
            is_efference_copy=True,
            retention_class="derived",
            event_timestamp=t302,
            retention_expires_at=None,
        )
        assert await store.add_derivation_edge(
            parent_id=str(alice_goal.goal_id),
            parent_kind="goal",
            child_id="eff_alice_protected_goal",
            child_kind="short_term_event",
            now=t302,
        )

        # Exposed cognitive_trace referencing eff_hop2 & b_hop1
        tr_hop2 = await store.record_trace(
            trace_id=uuid4(),
            event_id="ev_alice_human_d300",
            stage="executive_plan",
            payload={"exposed": canary_trace_hop2},
            context_event_ids=("b_hop1", "eff_hop2"),
        )
        assert tr_hop2 is not None

        # --- Day 366 sweep ---
        rep366 = await privacy.sweep_expired_retention(now=t366)
        assert rep366.wal_truncated is True
        assert rep366.beliefs_purged == 2  # belief_1 + b_hop1
        assert rep366.belief_vecs_deleted == 2
        assert rep366.episodes_purged == 2  # ep_1 + ep_hop1
        assert rep366.ltm_fts_deleted == 2
        assert rep366.episode_vecs_deleted == 2
        assert rep366.stm_purged == 4  # eff_1, eff_hop2, eff_ep_hop2, eff_guest_goal_child
        assert rep366.goals_purged == 1  # guest_goal ONLY
        assert rep366.traces_purged == 1  # tr_hop2
        # Note: source_anchor('ev_bob_d0') was attached to belief_1 & ep_1, and alice_goal was
        # linked via belief_1 (whose outgoing edges are deleted), so ev_bob_d0 is now orphaned
        # and cleanly GC'd!
        assert rep366.anchors_removed == 1
        assert await store.get_source_anchor("ev_bob_d0") is None

        # All derived efference & LTM rows are gone
        for wiped_stm in ("eff_1", "eff_hop2", "eff_ep_hop2", "eff_guest_goal_child"):
            assert await store.get_short_term_event(wiped_stm) is None
        for wiped_b in ("belief_1", "b_hop1"):
            assert await store.get_belief_assertion(wiped_b) is None
        assert await store.list_ltm_episodes(include_expired=True) == []
        assert await store.get_goal(guest_goal.goal_id) is None

        # Alice's human STM turn, protected goal (+ its efference), and approved_ltm efference survive!
        alice_ev = await store.get_short_term_event("ev_alice_human_d300")
        assert alice_ev is not None and canary_alice_human in alice_ev.raw_content
        assert await store.get_goal(alice_goal.goal_id) is not None
        alice_g_eff = await store.get_short_term_event("eff_alice_protected_goal")
        assert alice_g_eff is not None and canary_alice_goal_eff in alice_g_eff.raw_content
        approved_eff = await store.get_short_term_event("eff_approved_ltm")
        assert approved_eff is not None and canary_approved_eff in approved_eff.raw_content

        # Forensic DB + WAL raw byte scan: ZERO leaked text or float32 vector bytes!
        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert wal_bytes == b""
        for canary in (
            canary_bob_raw,
            canary_belief1,
            canary_ep1,
            canary_eff1,
            canary_bhop1,
            canary_ephop1,
            canary_eff_hop2,
            canary_eff_ep2,
            canary_guest_goal,
            canary_guest_eff,
            canary_trace_hop2,
        ):
            assert canary.encode() not in db_bytes
        for vec in (vec_b1, vec_bhop1, vec_ep1, vec_ephop1):
            assert _pack_f32(vec) not in db_bytes


async def test_r3_commit_consolidation_batch_source_anchor_ids_accept_and_fence(
    tmp_path: Path,
) -> None:
    """
    H3 (C9.3): commit_consolidation_batch accepts source_anchor_ids (even when the original
    short_term_events row is tombstoned, both in-process right after Day-100 sweep AND after
    restart), writes ('source_anchor' -> child) derivation_edges, rejects fenced or missing
    source_anchor_ids with zero partial writes, and allows explicit forget to cascade via the
    new source_anchor edges.
    """
    db_path = tmp_path / "r3_anchor_commit.db"
    sec_cfg = load_config("config").security
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    t100 = t0 + timedelta(days=100)
    t300 = t0 + timedelta(days=300)
    t301 = t0 + timedelta(days=301)

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD, now=t0
        )

        # Day 0: Bob's STM -> belief_1 (365d)
        hh_exp = privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD)
        assert await store.append_short_term_event(
            event_id="ev_bob_anchor_src",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Bob owns a telescope",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_bob_orig",
            subject_key="bob",
            predicate="hobby",
            object_value="astronomy",
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=hh_exp,
            source_event_time=t0,
            recorded_at=t0,
            source_event_ids=("ev_bob_anchor_src",),
        )

        # Day 100: ev_bob_anchor_src is tombstoned in short_term_events, lives in source_anchors!
        rep100 = await privacy.sweep_expired_retention(now=t100)
        assert rep100.stm_purged == 1
        assert await store.get_short_term_event("ev_bob_anchor_src") is None
        assert await store.get_source_anchor("ev_bob_anchor_src") is not None

        # Seed Day 300 efference events to consolidate in-process
        for eid in ("eff_recons_1", "eff_recons_missing", "eff_recons_fenced"):
            assert await store.append_short_term_event(
                event_id=eid,
                trace_id=str(uuid4()),
                stream_id="room:living_room",
                visibility_scope="household",
                speaker_person_id="self",
                raw_content=f"Efference {eid}",
                provenance="self_output",
                is_efference_copy=True,
                retention_class="derived",
                event_timestamp=t300,
                retention_expires_at=hh_exp,
            )

        # 1. Passing tombstoned ev_bob_anchor_src in source_anchor_ids SUCCEEDS in-process!
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("eff_recons_1",),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_recons_from_anchor",
                        subject_key="bob",
                        predicate="telescope",
                        object_value="refractor",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=hh_exp,
                        confidence=0.9,
                        source_event_time=t0,
                        valid_from=t0,
                        source_event_ids=("eff_recons_1",),
                        source_anchor_ids=("ev_bob_anchor_src",),
                    ),
                ),
                episodes=(
                    ConsolidationEpisodeWrite(
                        episode_summary_id="ep_recons_from_anchor",
                        stream_id="room:living_room",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        participant_ids=("alice", "bob"),
                        summary_text="Alice recalled Bob's telescope",
                        provenance="user_stated",
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=hh_exp,
                        importance_score=0.7,
                        episode_start=t300,
                        episode_end=t300,
                        source_event_ids=("eff_recons_1",),
                        source_anchor_ids=("ev_bob_anchor_src",),
                    ),
                ),
                consolidated_at=t301,
            )
            is True
        )

        # Verify source_anchor derivation_edges were inserted accurately for BOTH belief & episode!
        async with store.read_conn.execute(
            """
            SELECT parent_id, parent_kind, child_id, child_kind, created_at
            FROM derivation_edges
            WHERE parent_id = 'ev_bob_anchor_src' AND parent_kind = 'source_anchor'
            ORDER BY child_id ASC
            """
        ) as cur:
            edges = await cur.fetchall()
        assert (
            "ev_bob_anchor_src",
            "source_anchor",
            "b_recons_from_anchor",
            "belief_assertion",
            to_utc_iso(t301),
        ) in edges
        assert (
            "ev_bob_anchor_src",
            "source_anchor",
            "ep_recons_from_anchor",
            "ltm_episode",
            to_utc_iso(t301),
        ) in edges

        # 2. Non-existent source_anchor_id is rejected fail-closed with zero partial writes!
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("eff_recons_missing",),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_missing_anchor_rollback",
                        subject_key="bob",
                        predicate="missing",
                        object_value="nope",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=hh_exp,
                        confidence=0.8,
                        source_event_time=t0,
                        valid_from=t0,
                        source_event_ids=("eff_recons_missing",),
                        source_anchor_ids=("nonexistent_anchor_xyz",),
                    ),
                ),
                consolidated_at=t301,
            )
            is False
        )
        assert await store.get_belief_assertion("b_missing_anchor_rollback") is None
        assert any(
            e.event_id == "eff_recons_missing"
            for e in await store.list_unconsolidated_stm_events(limit=10, now=t301)
        )

        # 3. Fenced source_anchor_id is rejected fail-closed with zero partial writes!
        await store.upsert_source_anchor(
            source_id="anc_fenced_1",
            author_person_id="bob",
            visibility_scope="household",
            retention_class="approved_ltm",
            created_at=t0,
            content_expires_at=hh_exp,
        )
        privacy.add_to_purge_fence({"anc_fenced_1"})
        assert (
            await store.commit_consolidation_batch(
                stm_event_ids=("eff_recons_fenced",),
                beliefs=(
                    ConsolidationBeliefWrite(
                        assertion_id="b_fenced_anchor_rollback",
                        subject_key="bob",
                        predicate="fenced",
                        object_value="blocked",
                        assertion_status="active",
                        provenance="user_stated",
                        visibility_scope="household",
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        context_tainted=False,
                        retention_class="approved_ltm",
                        content_expires_at=hh_exp,
                        confidence=0.8,
                        source_event_time=t0,
                        valid_from=t0,
                        source_event_ids=("eff_recons_fenced",),
                        source_anchor_ids=("anc_fenced_1",),
                    ),
                ),
                consolidated_at=t301,
            )
            is False
        )
        assert await store.get_belief_assertion("b_fenced_anchor_rollback") is None
        assert any(
            e.event_id == "eff_recons_fenced"
            for e in await store.list_unconsolidated_stm_events(limit=10, now=t301)
        )

        # 4. Explicit forget on ev_bob_anchor_src cascades via new source_anchor edges!
        rep_forget = await privacy.purge_events(["ev_bob_anchor_src"], now=t301 + timedelta(seconds=5))
        assert rep_forget.beliefs_purged == 2  # b_bob_orig + b_recons_from_anchor
        assert rep_forget.episodes_purged == 1  # ep_recons_from_anchor
        assert rep_forget.anchors_removed >= 1
        assert await store.get_belief_assertion("b_recons_from_anchor") is None
        assert await store.list_ltm_episodes(include_expired=True) == []
        assert await store.get_source_anchor("ev_bob_anchor_src") is None


async def test_r3_classify_node_kinds_accuracy_precedence_and_chunking(tmp_path: Path) -> None:
    """
    H3 (C9.3): classify_node_kinds accurately classifies belief_assertions, ltm_episodes,
    source_anchors (taking precedence over tombstoned short_term_events with the same ID),
    and live short_term_events in <=500-ID chunks, omitting missing/tombstoned IDs.
    """
    t0 = datetime(2025, 4, 1, 12, 0, tzinfo=UTC)
    sec_cfg = load_config("config").security

    async with SqliteCognitiveStore(tmp_path / "r3_classify.db") as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD, now=t0
        )

        assert await store.classify_node_kinds([]) == {}
        assert await store.classify_node_kinds(["", "does_not_exist"]) == {}

        # Live STM, expired-STM-turned-anchor, standalone anchor, live belief, live episode,
        # and tombstoned-without-anchor STM/belief
        assert await store.append_short_term_event(
            event_id="ev_live",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Live STM event",
            provenance="user_stated",
            event_timestamp=t0,
        )
        assert await store.append_short_term_event(
            event_id="ev_to_anchor",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Will expire into anchor",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_live",
            subject_key="bob",
            predicate="city",
            object_value="Denver",
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=t0 + timedelta(days=365),
            source_event_time=t0,
            recorded_at=t0,
            source_event_ids=("ev_to_anchor",),
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_live",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("bob",),
            summary_text="Bob talked about Denver",
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
        )
        assert await store.append_short_term_event(
            event_id="ev_tomb_only",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Will be purged completely",
            provenance="user_stated",
            event_timestamp=t0,
        )
        await privacy.purge_events(["ev_tomb_only"], now=t0 + timedelta(seconds=5))

        # Expire ev_to_anchor into source_anchor on Day 100
        rep100 = await privacy.sweep_expired_retention(now=t0 + timedelta(days=100))
        assert rep100.stm_purged == 1
        assert await store.get_source_anchor("ev_to_anchor") is not None

        # Standalone source_anchor created after sweep (so orphan GC does not remove it)
        await store.upsert_source_anchor(
            source_id="anc_standalone",
            author_person_id="bob",
            visibility_scope="household",
            retention_class="approved_ltm",
            created_at=t0,
        )

        # Chunking stress (> 500 IDs in one call; place real IDs in BOTH chunk 1 and chunk 2)
        filler_missing = [f"missing_id_{i}" for i in range(530)]
        kinds = await store.classify_node_kinds(
            [
                "ev_to_anchor",
                "b_live",
                "ep_live",
                "ev_tomb_only",
                *filler_missing,
                "ev_live",
                "anc_standalone",
                "ev_live",  # duplicate
            ]
        )
        assert kinds == {
            "ev_live": "short_term_event",
            "ev_to_anchor": "source_anchor",
            "b_live": "belief_assertion",
            "ep_live": "ltm_episode",
            "anc_standalone": "source_anchor",
        }


async def test_r3_record_trace_rejects_tombstoned_belief_and_episode_ids(tmp_path: Path) -> None:
    """
    L2a (C9.3): record_trace MUST return None (and write zero trace rows) whenever ANY ID in
    [event_id, *context_event_ids] is tombstoned in short_term_events, belief_assertions, OR
    ltm_episodes — even after restart when the in-RAM _purge_fence is empty!
    """
    db_path = tmp_path / "r3_trace_tombstones.db"
    t0 = datetime(2025, 5, 1, 12, 0, tzinfo=UTC)

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)
        assert await store.append_short_term_event(
            event_id="ev_live_ctx",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Live user turn",
            provenance="user_stated",
            event_timestamp=t0,
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_live_ok",
            subject_key="alice",
            predicate="tea",
            object_value="oolong",
            visibility_scope="household",
            source_event_time=t0,
            recorded_at=t0,
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_tomb_ref",
            subject_key="alice",
            predicate="secret",
            object_value="erased_belief",
            visibility_scope="private:alice",
            source_event_time=t0,
            recorded_at=t0,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_live_ok",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="Live episode",
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_tomb_ref",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            participant_ids=("alice",),
            summary_text="Erased episode",
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
        )
        rep = await privacy.purge_events(["b_tomb_ref", "ep_tomb_ref"], now=t0 + timedelta(seconds=5))
        assert rep.beliefs_purged == 1
        assert rep.episodes_purged == 1

    # Reopen cleanly (simulates restart: zero in-RAM _purge_fence!)
    async with SqliteCognitiveStore(db_path) as store2:
        # Tombstoned belief in context_event_ids -> rejected!
        assert (
            await store2.record_trace(
                trace_id=uuid4(),
                event_id="ev_live_ctx",
                stage="executive_plan",
                payload={"should_not_persist": "tomb_belief"},
                context_event_ids=("b_live_ok", "b_tomb_ref"),
            )
            is None
        )
        # Tombstoned episode in context_event_ids -> rejected!
        assert (
            await store2.record_trace(
                trace_id=uuid4(),
                event_id="ev_live_ctx",
                stage="executive_plan",
                payload={"should_not_persist": "tomb_episode"},
                context_event_ids=("ep_live_ok", "ep_tomb_ref"),
            )
            is None
        )
        # Tombstoned belief or episode passed as event_id -> rejected!
        assert (
            await store2.record_trace(
                trace_id=uuid4(),
                event_id="b_tomb_ref",
                stage="executive_plan",
                payload={"should_not_persist": "tomb_belief_ev"},
            )
            is None
        )
        assert (
            await store2.record_trace(
                trace_id=uuid4(),
                event_id="ep_tomb_ref",
                stage="executive_plan",
                payload={"should_not_persist": "tomb_episode_ev"},
            )
            is None
        )

        # Verify ZERO trace rows were persisted for rejected attempts
        async with store2.read_conn.execute("SELECT COUNT(*) FROM cognitive_traces") as cur:
            assert (await cur.fetchone())[0] == 0
        async with store2.read_conn.execute("SELECT COUNT(*) FROM trace_context_events") as cur:
            assert (await cur.fetchone())[0] == 0

        # Live belief + live episode context_event_ids still succeed cleanly!
        ok_trace_id = uuid4()
        row_id = await store2.record_trace(
            trace_id=ok_trace_id,
            event_id="ev_live_ctx",
            stage="executive_plan",
            payload={"ok": True},
            context_event_ids=("b_live_ok", "ep_live_ok"),
        )
        assert row_id is not None
        traces = await store2.list_traces_by_trace_id(ok_trace_id)
        assert len(traces) == 1 and traces[0]["trace_row_id"] == row_id


async def test_r8_record_trace_ephemeral_anchor_rejects_no_store_fenced_and_tombstoned(
    tmp_path: Path,
) -> None:
    """
    R8 (C9.7): `record_trace(..., ephemeral_source_anchor=...)` MUST create ZERO
    `cognitive_traces` and ZERO `source_anchors` whenever `capture_policy == NO_STORE`,
    any check ID (including `ephemeral_source_anchor.source_id`) is fenced, OR any parent
    in STM/beliefs/episodes/goals is tombstoned (even after restart with empty RAM fence).
    """
    db_path = tmp_path / "r8_trace_anchor_guards.db"
    t0 = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
    exp_iso = to_utc_iso(t0 + timedelta(days=1))

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        assert await store.append_short_term_event(
            event_id="ev_live",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Live owner event",
            provenance="user_stated",
            event_timestamp=t0,
        )
        assert await store.append_short_term_event(
            event_id="ev_tomb",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Will be tombstoned",
            provenance="user_stated",
            event_timestamp=t0,
        )
        assert await store.upsert_belief_assertion(
            assertion_id="b_tomb",
            subject_key="alice",
            predicate="secret",
            object_value="erased_b",
            visibility_scope="household",
            source_event_time=t0,
            recorded_at=t0,
        )
        assert await store.upsert_ltm_episode(
            episode_summary_id="ep_tomb",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("alice",),
            summary_text="erased_ep",
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
        )
        tomb_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Goal to purge",
            status="active",
            goal_version=1,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_goal_cas(tomb_goal, expected_version=None) is True
        tomb_goal_id = str(tomb_goal.goal_id)

        # 1. NO_STORE writes ZERO traces and ZERO source_anchors
        no_store_anchor = SourceAnchor(
            source_id="job_no_store",
            author_person_id=None,
            visibility_scope="household",
            retention_class="derived",
            created_at=to_utc_iso(t0),
            content_expires_at=exp_iso,
        )
        assert (
            await store.record_trace(
                trace_id=uuid4(),
                event_id="ev_live",
                stage="executive_worker_reentry",
                payload={"secret": "MUST_NOT_PERSIST_NO_STORE"},
                context_event_ids=("ev_live",),
                capture_policy=CapturePolicy.NO_STORE,
                ephemeral_source_anchor=no_store_anchor,
            )
            is None
        )

        # 2. Fenced anchor source_id or fenced parent writes ZERO traces and ZERO source_anchors
        privacy.add_to_purge_fence({"job_fenced_anchor", "ev_fenced_parent"})
        assert (
            await store.record_trace(
                trace_id=uuid4(),
                event_id="ev_live",
                stage="executive_worker_reentry",
                payload={"secret": "MUST_NOT_PERSIST_FENCED_ANCHOR"},
                context_event_ids=("ev_live",),
                ephemeral_source_anchor=SourceAnchor(
                    source_id="job_fenced_anchor",
                    author_person_id=None,
                    visibility_scope="household",
                    retention_class="derived",
                    created_at=to_utc_iso(t0),
                    content_expires_at=exp_iso,
                ),
            )
            is None
        )
        assert (
            await store.record_trace(
                trace_id=uuid4(),
                event_id="ev_live",
                stage="executive_worker_reentry",
                payload={"secret": "MUST_NOT_PERSIST_FENCED_PARENT"},
                context_event_ids=("ev_fenced_parent",),
                ephemeral_source_anchor=SourceAnchor(
                    source_id="job_clean_with_fenced_parent",
                    author_person_id=None,
                    visibility_scope="household",
                    retention_class="derived",
                    created_at=to_utc_iso(t0),
                    content_expires_at=exp_iso,
                ),
            )
            is None
        )

        # Purge tombstoned fixtures before simulating restart
        rep = await privacy.purge_events(
            ["ev_tomb", "b_tomb", "ep_tomb", tomb_goal_id],
            now=t0 + timedelta(seconds=5),
        )
        assert rep.stm_purged == 1
        assert rep.beliefs_purged == 1
        assert rep.episodes_purged == 1
        assert rep.goals_purged == 1

    # Reopen cleanly (empty in-RAM _purge_fence -> pure SQLite tombstone guards)
    async with SqliteCognitiveStore(db_path) as store2:
        for idx, (ev_arg, ctx_arg, anc_id) in enumerate(
            [
                ("ev_tomb", ("ev_live",), "job_tomb_stm_ev"),
                ("ev_live", ("ev_tomb",), "job_tomb_stm_ctx"),
                ("ev_live", ("b_tomb",), "job_tomb_belief_ctx"),
                ("ev_live", ("ep_tomb",), "job_tomb_ep_ctx"),
                ("ev_live", (tomb_goal_id,), "job_tomb_goal_ctx"),
                ("ev_live", (), "ev_tomb"),
            ]
        ):
            res = await store2.record_trace(
                trace_id=uuid4(),
                event_id=ev_arg,
                stage=f"rejected_{idx}",
                payload={"rejected": idx},
                context_event_ids=ctx_arg,
                ephemeral_source_anchor=SourceAnchor(
                    source_id=anc_id,
                    author_person_id=None,
                    visibility_scope="household",
                    retention_class="derived",
                    created_at=to_utc_iso(t0),
                    content_expires_at=exp_iso,
                ),
            )
            assert res is None

        for sql in (
            "SELECT COUNT(*) FROM cognitive_traces",
            "SELECT COUNT(*) FROM source_anchors",
            "SELECT COUNT(*) FROM trace_context_events",
            "SELECT COUNT(*) FROM derivation_edges",
        ):
            async with store2.read_conn.execute(sql) as cur:
                assert (await cur.fetchone())[0] == 0, f"Unexpected rows in {sql}"

        # Valid live call atomically writes trace + source_anchor + trace_context_events + edge
        ok_trace_id = uuid4()
        ok_row_id = await store2.record_trace(
            trace_id=ok_trace_id,
            event_id="ev_live",
            stage="executive_worker_reentry",
            payload={"ok": True},
            context_event_ids=("ev_live",),
            ephemeral_source_anchor=SourceAnchor(
                source_id="job_valid_live",
                author_person_id=None,
                visibility_scope="household",
                retention_class="derived",
                created_at=to_utc_iso(t0),
                content_expires_at=exp_iso,
            ),
        )
        assert ok_row_id is not None
        anchor = await store2.get_source_anchor("job_valid_live")
        assert anchor is not None
        assert anchor.content_expires_at == exp_iso
        async with store2.read_conn.execute(
            "SELECT context_event_id FROM trace_context_events WHERE trace_row_id = ?",
            (ok_row_id,),
        ) as cur:
            linked_ctx = {str(r[0]) for r in await cur.fetchall()}
        assert {"ev_live", "job_valid_live"}.issubset(linked_ctx)
        async with store2.read_conn.execute(
            """
            SELECT parent_id, parent_kind, child_id, child_kind
            FROM derivation_edges
            WHERE parent_id = 'job_valid_live' AND child_id = ?
            """,
            (ok_row_id,),
        ) as cur:
            edge = await cur.fetchone()
        assert edge == ("job_valid_live", "source_anchor", ok_row_id, "cognitive_trace")


async def test_r8_ephemeral_trace_anchor_survives_intermediate_sweep_until_expiry(
    tmp_path: Path,
) -> None:
    """
    R8 (C9.7 / P2-2): Live traces anchored to an ephemeral `source_anchor` (`t0 + 1d`) MUST
    survive intermediate `sweep_expired_retention(now=t0 + 12h)` runs (both no-op orphan GC
    and sweeps expiring unrelated rows) with BOTH `cognitive_traces` and `source_anchors` intact,
    then expire monotonically (`parents & wipe_nodes`) with 0 leaked bytes at `t0 + 2d`.
    """
    db_path = tmp_path / "r8_intermediate_sweep.db"
    t0 = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
    exp_1d = t0 + timedelta(days=1)
    canary = "CANARY_R8_INTERMEDIATE_SURVIVE_901"

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        await store.upsert_person(
            person_id="charlie", display_name="Charlie", permission_tier=PermissionTier.GUEST, now=t0
        )
        assert await store.append_short_term_event(
            event_id="ev_alice_owner",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Owner indefinite turn",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=None,
        )
        assert await store.append_short_term_event(
            event_id="ev_unrelated_short",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="charlie",
            raw_content="Unrelated 6h expiring turn",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(hours=6),
        )
        owner_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Research task",
            status="completed",
            goal_version=1,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_goal_cas(owner_goal, expected_version=None) is True

        shared_anchor = SourceAnchor(
            source_id="job_r8_survive",
            author_person_id=None,
            visibility_scope="household",
            retention_class="derived",
            created_at=to_utc_iso(t0),
            content_expires_at=to_utc_iso(exp_1d),
        )
        tr_id = uuid4()
        row1 = await store.record_trace(
            trace_id=tr_id,
            event_id="ev_alice_owner",
            context_event_ids=("ev_alice_owner", str(owner_goal.goal_id), "job_r8_survive"),
            stage="executive_worker_reentry",
            payload={"summary": f"Reentry {canary}"},
            ephemeral_source_anchor=shared_anchor,
        )
        row2 = await store.record_trace(
            trace_id=tr_id,
            event_id="ev_alice_owner",
            context_event_ids=("ev_alice_owner", str(owner_goal.goal_id), "job_r8_survive"),
            stage="executive_worker_receipt_reply",
            payload={"reply": f"Receipt {canary}"},
            ephemeral_source_anchor=shared_anchor,
        )
        assert row1 is not None and row2 is not None

        # Attach an additional unexpired OWNER parent edge to row1 to prove monotonic expiry
        # (`parents & wipe_nodes`, NOT `parents.issubset(wipe_nodes)`!).
        async with store.transaction() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO derivation_edges (
                    parent_id, parent_kind, child_id, child_kind, created_at
                ) VALUES (?, 'short_term_event', ?, 'cognitive_trace', ?)
                """,
                ("ev_alice_owner", row1, to_utc_iso(t0)),
            )

        # Intermediate sweep #1 (t0 + 3h): zero rows expire -> orphan GC MUST keep live trace anchor
        rep_3h = await privacy.sweep_expired_retention(now=t0 + timedelta(hours=3))
        assert rep_3h.traces_purged == 0
        assert rep_3h.anchors_removed == 0
        assert await store.get_source_anchor("job_r8_survive") is not None
        assert len(await store.list_traces_by_trace_id(tr_id)) == 2

        # Intermediate sweep #2 (t0 + 12h): unrelated STM expires -> BOTH traces + anchor survive!
        rep_12h = await privacy.sweep_expired_retention(now=t0 + timedelta(hours=12))
        assert rep_12h.stm_purged == 1
        assert rep_12h.traces_purged == 0
        assert rep_12h.anchors_removed == 0
        assert await store.get_source_anchor("job_r8_survive") is not None
        live_traces_12h = await store.list_traces_by_trace_id(tr_id)
        assert len(live_traces_12h) == 2
        assert all(canary in json.dumps(t["payload"]) for t in live_traces_12h)

        # Expiry sweep at t0 + 2d: BOTH traces wipe monotonically & anchor GCs cleanly
        rep_2d = await privacy.sweep_expired_retention(now=t0 + timedelta(days=2))
        assert rep_2d.traces_purged == 2
        assert rep_2d.anchors_removed == 1
        assert rep_2d.wal_truncated is True
        assert await store.list_traces_by_trace_id(tr_id) == []
        assert await store.get_source_anchor("job_r8_survive") is None
        assert await store.get_short_term_event("ev_alice_owner") is not None
        assert await store.get_goal(owner_goal.goal_id) is not None

        for sql in (
            "SELECT COUNT(*) FROM source_anchors",
            "SELECT COUNT(*) FROM trace_context_events",
            "SELECT COUNT(*) FROM derivation_edges WHERE parent_id = 'job_r8_survive' OR child_id IN (?, ?)",
        ):
            params = (row1, row2) if "?" in sql else ()
            async with store.read_conn.execute(sql, params) as cur:
                assert (await cur.fetchone())[0] == 0, f"Residual rows in {sql}"

        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert wal_bytes == b""
        assert canary.encode() not in db_bytes


async def test_r8_trace_only_observe_only_worker_expiry_wipes_trace_and_gcs_anchor(
    tmp_path: Path,
) -> None:
    """
    R8 (C9.7): End-to-end `CognitiveEngine` + `ResearchWorker` -> `ObserveOnlyOutput` re-entry
    (writing ZERO efference STM and ZERO LTM rows — ONLY `cognitive_traces` + ephemeral anchor):
    - Survives `t0 + 12h` intermediate sweep.
    - Expires cleanly at `t0 + 2d` wiping `cognitive_traces.payload_json = '{}'`, deleting
      `trace_context_events` & `derivation_edges`, GC'ing `source_anchors` (`0` orphan anchors),
      truncating WAL, and leaving `0` canary bytes in live DB + WAL, while preserving an unrelated
      expired anchor still held by a protected `OWNER` reminder.
    """
    t0 = utc_now()
    db_path = tmp_path / "r8_observe_only_worker.db"
    canary = "CANARY_R8_OBSERVE_ONLY_WEB_TRACE_777"
    feed_url = "https://r8.example.test/silent-feed"

    research_toolset = ReadabilityFetchToolset(
        fixtures={
            feed_url: (
                "<html><head><title>Silent Feed</title></head>"
                f"<body><p>Observed alert item: {canary}.</p></body></html>"
            )
        }
    )

    slot_queues: dict[int, list[dict[str, Any]]] = {
        0: [
            {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "complex",
                "topic_summary": "Check silent alert feed",
                "memory_queries": [],
                "mentioned_entities": [],
                "matched_watch_indices": [],
            }
        ],
        1: [
            # Turn 1: dispatch ResearchWorker
            {
                "stance": "ack_and_work",
                "streamable_reply": "Checking the silent feed now.",
                "goal_op": "create",
                "goal_summary": "Check silent alert feed",
                "worker_jobs": [
                    {
                        "worker": "research",
                        "phrased_context": f"Fetch {feed_url}",
                        "timeout_ms": 30000,
                    }
                ],
            },
            # Worker re-entry: ObserveOnlyOutput (writes ZERO STM efference, ONLY trace!)
            {
                "stance": "observe_only",
                "goal_summary": f"Noted silently without reply: {canary}",
            },
        ],
        2: [
            # ResearchWorker Round 1: call web_research.fetch_page
            {
                "action": "call_tools",
                "tool_calls": [
                    {"tool_name": "web_research.fetch_page", "arguments": {"url": feed_url}}
                ],
            },
            # ResearchWorker Round 2: finish with canary
            {
                "action": "finish",
                "summary": f"Feed reported {canary}",
                "structured_data": {"alert": canary},
            },
        ],
    }

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/slots":
            return httpx.Response(
                200,
                json=[{"id": sid, "is_processing": False, "state": 0} for sid in (0, 1, 2)],
            )
        if path == "/tokenize":
            body_tok = json.loads(request.content.decode("utf-8"))
            txt = str(body_tok.get("content", ""))
            return httpx.Response(200, json={"tokens": list(range(max(len(txt) // 3, 1)))})
        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            rendered = json.dumps(body.get("messages", []), ensure_ascii=False)
            return httpx.Response(200, json={"prompt": f"{rendered}\n<|im_start|>assistant\n"})
        if (
            path == "/v1/chat/completions"
            and body.get("stream")
            and body.get("chat_template_kwargs", {}).get("enable_thinking")
        ):
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"ok"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        slot_id = int(body.get("id_slot", 0))
        payload = slot_queues[slot_id].pop(0)
        if path == "/completion":
            return httpx.Response(
                200,
                json={
                    "id_slot": slot_id,
                    "content": json.dumps(payload),
                    "stop_type": "eos",
                    "timings": {"cache_n": 100, "prompt_n": 30, "predicted_n": 20},
                },
            )
        if body.get("stream"):
            sse = (
                f"data: {json.dumps({'choices': [{'delta': {'content': json.dumps(payload)}, 'finish_reason': 'stop'}]})}\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        return httpx.Response(
            200,
            json={
                "id_slot": slot_id,
                "choices": [
                    {"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}
                ],
                "timings": {"cache_n": 100, "prompt_n": 30, "predicted_n": 20},
            },
        )

    client = LlamaServerClient(
        base_url="http://mock-r8.local",
        transport=httpx.MockTransport(_mock_handler),
    )

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=client,
        embedder=HashMockEmbedder(dimensions=EMBEDDING_DIMENSIONS),
        research_toolset=research_toolset,
    ) as engine:
        engine.configure_stream("room:r8_obs", audience_mode="partial_unknown")
        percept = Percept(
            timestamp=t0,
            stream_id="room:r8_obs",
            modality=Modality.TEXT,
            source=SourceHint(
                channel="cli_sim",
                external_id="alice",
                display_name="Alice",
                confidence=1.0,
            ),
            content="@cat check silent alert feed",
            signals=AttentionSignals(direct_mention=True),
        )
        ack = await engine.handle_percept(percept)
        assert ack is not None
        await asyncio.wait_for(engine.wait_idle(), timeout=5.0)
        t_after = utc_now()

        # Verify ObserveOnlyOutput wrote ZERO STM/LTM containing canary — ONLY cognitive_traces!
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            (f"%{canary}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        assert await engine.store.list_belief_assertions(include_expired=True) == []
        assert await engine.store.list_ltm_episodes(include_expired=True) == []

        async with engine.store.read_conn.execute(
            """
            SELECT trace_row_id, payload_json
            FROM cognitive_traces
            WHERE stage = 'executive_worker_reentry' AND tombstoned_at IS NULL
            """
        ) as cur:
            reentry_rows = await cur.fetchall()
        assert len(reentry_rows) == 1
        trace_row_id = str(reentry_rows[0][0])
        reentry_payload = json.loads(str(reentry_rows[0][1]))
        assert canary in json.dumps(reentry_payload)
        job_id_str = str(reentry_payload["job_id"])
        goal_id_str = str(reentry_payload["goal_id"])

        anchor = await engine.store.get_source_anchor(job_id_str)
        assert anchor is not None
        assert anchor.author_person_id is None
        assert anchor.retention_class == "derived"
        assert anchor.content_expires_at is not None
        assert datetime.fromisoformat(anchor.content_expires_at) <= t_after + timedelta(
            days=1, seconds=5
        )

        # Both goal_id and job_id are linked in trace_context_events
        async with engine.store.read_conn.execute(
            "SELECT context_event_id FROM trace_context_events WHERE trace_row_id = ?",
            (trace_row_id,),
        ) as cur:
            ctx_ids = {str(r[0]) for r in await cur.fetchall()}
        assert {job_id_str, goal_id_str, str(percept.percept_id)}.issubset(ctx_ids)

        # Intermediate sweep at +12h keeps trace + ephemeral anchor intact
        rep_12h = await engine.privacy.sweep_expired_retention(now=t_after + timedelta(hours=12))
        assert rep_12h.traces_purged == 0
        assert rep_12h.anchors_removed == 0
        assert await engine.store.get_source_anchor(job_id_str) is not None

        # Also verify an expired anchor still held by a protected OWNER reminder is preserved
        # while its expired trace IS wiped during the Day +2 sweep!
        protected_rem = StoredReminder(
            reminder_id="rem_owner_protected_r8",
            goal_id=None,
            source_event_id=None,
            owner_person_id="alice",
            stream_id="room:r8_obs",
            visibility_scope="household",
            text="Alice protected reminder",
            due_at_utc=to_utc_iso(t_after + timedelta(days=30)),
            due_at_label="next month",
            status=ReminderDeliveryState.PENDING.value,
            created_at=to_utc_iso(t_after),
        )
        assert await engine.store.upsert_reminder(protected_rem) is True
        await engine.store.upsert_source_anchor(
            source_id="anc_owner_protected_r8",
            author_person_id="alice",
            visibility_scope="household",
            retention_class="derived",
            created_at=t_after,
            content_expires_at=t_after + timedelta(days=1),
        )
        async with engine.store.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO derivation_edges (
                    parent_id, parent_kind, child_id, child_kind, created_at
                ) VALUES ('anc_owner_protected_r8', 'source_anchor', ?, 'reminder', ?)
                """,
                (protected_rem.reminder_id, to_utc_iso(t_after)),
            )

        # Trace-only expiry sweep at +2d (zero STM/LTM rows expire!)
        rep_2d = await engine.privacy.sweep_expired_retention(now=t_after + timedelta(days=2))
        assert rep_2d.stm_purged == 0
        assert rep_2d.beliefs_purged == 0
        assert rep_2d.episodes_purged == 0
        assert rep_2d.traces_purged >= 1
        assert rep_2d.anchors_removed == 1
        assert rep_2d.wal_truncated is True

        # Worker trace wiped, links & edges deleted, worker anchor GC'd
        async with engine.store.read_conn.execute(
            "SELECT payload_json, tombstoned_at FROM cognitive_traces WHERE trace_row_id = ?",
            (trace_row_id,),
        ) as cur:
            wiped_row = await cur.fetchone()
        assert wiped_row is not None
        assert wiped_row[0] == "{}"
        assert wiped_row[1] is not None
        assert await engine.store.get_source_anchor(job_id_str) is None

        # Protected OWNER anchor & reminder survived intact!
        assert await engine.store.get_source_anchor("anc_owner_protected_r8") is not None
        async with engine.store.read_conn.execute(
            "SELECT tombstoned_at FROM reminders WHERE reminder_id = ?",
            (protected_rem.reminder_id,),
        ) as cur:
            assert (await cur.fetchone())[0] is None

        async with engine.store.read_conn.execute(
            """
            SELECT COUNT(*) FROM trace_context_events
            WHERE trace_row_id = ? OR context_event_id = ?
            """,
            (trace_row_id, job_id_str),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        async with engine.store.read_conn.execute(
            """
            SELECT COUNT(*) FROM derivation_edges
            WHERE parent_id = ? OR child_id IN (?, ?)
            """,
            (job_id_str, job_id_str, trace_row_id),
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert wal_bytes == b""
        assert canary.encode() not in db_bytes


async def test_r8_explicit_purge_event_or_goal_tombstones_live_trace_and_gcs_anchor(
    tmp_path: Path,
) -> None:
    """
    R8 (C9.7): Explicit `purge_events([ev_alice])` AND explicit `purge_events([goal_id])` while
    a worker trace is live MUST tombstone the trace, immediately GC its `job_id` `source_anchor`
    (`0` orphan anchors), pass GC'd anchors to `_on_ram_evict`, and leave `0` canary bytes in
    live DB + WAL.
    """
    t0 = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
    exp_iso = to_utc_iso(t0 + timedelta(days=1))

    # --- Sub-case (a): purge_events([ev_alice]) while worker trace is live ---
    db_ev = tmp_path / "r8_purge_event.db"
    canary_ev = "CANARY_R8_PURGE_BY_EVENT_404"
    evicted_a: list[set[str]] = []

    async with SqliteCognitiveStore(db_ev) as store:
        privacy = PrivacyManager(store, on_ram_evict=lambda ids: evicted_a.append(set(ids)))
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        assert await store.append_short_term_event(
            event_id="ev_alice",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Alice research prompt",
            provenance="user_stated",
            event_timestamp=t0,
        )
        goal_a = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Research goal A",
            status="completed",
            goal_version=1,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_goal_cas(goal_a, expected_version=None) is True
        async with store.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO derivation_edges (
                    parent_id, parent_kind, child_id, child_kind, created_at
                ) VALUES ('ev_alice', 'short_term_event', ?, 'goal', ?)
                """,
                (str(goal_a.goal_id), to_utc_iso(t0)),
            )
        row_a = await store.record_trace(
            trace_id=uuid4(),
            event_id="ev_alice",
            context_event_ids=("ev_alice", str(goal_a.goal_id), "job_purge_ev"),
            stage="executive_worker_reentry",
            payload={"result": canary_ev},
            ephemeral_source_anchor=SourceAnchor(
                source_id="job_purge_ev",
                author_person_id=None,
                visibility_scope="household",
                retention_class="derived",
                created_at=to_utc_iso(t0),
                content_expires_at=exp_iso,
            ),
        )
        assert row_a is not None

        rep_a = await privacy.purge_events(["ev_alice"], now=t0 + timedelta(hours=1))
        assert rep_a.stm_purged == 1
        assert rep_a.goals_purged == 1
        assert rep_a.traces_purged == 1
        assert rep_a.anchors_removed == 1
        assert rep_a.wal_truncated is True
        assert privacy.is_fenced("job_purge_ev") is True
        assert evicted_a and "job_purge_ev" in evicted_a[-1]
        assert await store.get_source_anchor("job_purge_ev") is None

        for sql in (
            "SELECT COUNT(*) FROM source_anchors",
            "SELECT COUNT(*) FROM trace_context_events",
            "SELECT COUNT(*) FROM derivation_edges",
            "SELECT COUNT(*) FROM cognitive_traces WHERE tombstoned_at IS NULL",
        ):
            async with store.read_conn.execute(sql) as cur:
                assert (await cur.fetchone())[0] == 0, f"Residual rows in {sql}"

        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_ev)
        assert wal_bytes == b""
        assert canary_ev.encode() not in db_bytes

    # --- Sub-case (b): purge_events([goal_id]) while trace is live (ev_alice stays live!) ---
    db_goal = tmp_path / "r8_purge_goal.db"
    canary_goal = "CANARY_R8_PURGE_BY_GOAL_505"
    evicted_b: list[set[str]] = []

    async with SqliteCognitiveStore(db_goal) as store:
        privacy = PrivacyManager(store, on_ram_evict=lambda ids: evicted_b.append(set(ids)))
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        assert await store.append_short_term_event(
            event_id="ev_alice_keep",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Alice surviving turn",
            provenance="user_stated",
            event_timestamp=t0,
        )
        goal_b = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Research goal B",
            status="completed",
            goal_version=1,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_goal_cas(goal_b, expected_version=None) is True
        goal_b_id = str(goal_b.goal_id)

        row_b = await store.record_trace(
            trace_id=uuid4(),
            event_id="ev_alice_keep",
            context_event_ids=("ev_alice_keep", goal_b_id, "job_purge_goal"),
            stage="executive_worker_reentry",
            payload={"result": canary_goal},
            ephemeral_source_anchor=SourceAnchor(
                source_id="job_purge_goal",
                author_person_id=None,
                visibility_scope="household",
                retention_class="derived",
                created_at=to_utc_iso(t0),
                content_expires_at=exp_iso,
            ),
        )
        assert row_b is not None

        rep_b = await privacy.purge_events([goal_b_id], now=t0 + timedelta(hours=1))
        assert rep_b.goals_purged == 1
        assert rep_b.traces_purged == 1
        assert rep_b.anchors_removed == 1
        assert rep_b.wal_truncated is True
        assert privacy.is_fenced("job_purge_goal") is True
        assert evicted_b and "job_purge_goal" in evicted_b[-1]
        assert await store.get_source_anchor("job_purge_goal") is None
        assert await store.get_short_term_event("ev_alice_keep") is not None

        for sql in (
            "SELECT COUNT(*) FROM source_anchors",
            "SELECT COUNT(*) FROM trace_context_events",
            "SELECT COUNT(*) FROM derivation_edges",
            "SELECT COUNT(*) FROM cognitive_traces WHERE tombstoned_at IS NULL",
        ):
            async with store.read_conn.execute(sql) as cur:
                assert (await cur.fetchone())[0] == 0, f"Residual rows in {sql}"

        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_goal)
        assert wal_bytes == b""
        assert canary_goal.encode() not in db_bytes


# ---------------------------------------------------------------------------
# 10. Pass 2 Audit Remediation R11 (C10.3 — L2-P2a & M2-P2 Store/Privacy)
# ---------------------------------------------------------------------------


async def test_r11_v1_and_v2_to_v3_migration_backfills_stm_context_tainted(
    tmp_path: Path,
) -> None:
    """
    R11 (C10.3 / L2-P2a):
    - Synthetic v1 DB (`short_term_events` lacking `context_tainted`, `provenance='external_untrusted'`)
      migrates to v3 with SQL `context_tainted == 1` and `StoredEvent.context_tainted is True`.
    - Synthetic v2 DB with `short_term_events(provenance='external_untrusted', context_tainted=0)`
      migrates to v3 with SQL `context_tainted == 1` and `StoredEvent.context_tainted is True`.
    - Clean `user_stated` STM rows remain `context_tainted is False`.
    - `_row_to_stored_event` enforces fail-closed `context_tainted == True` whenever
      `provenance == 'external_untrusted'` even on an already-v3 DB row with `context_tainted = 0`.
    """
    now = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    now_iso = to_utc_iso(now)

    # --- Sub-case (a): synthetic v1 DB ---
    db_v1 = tmp_path / "r11_v1_stm_taint.db"
    raw1 = sqlite3.connect(str(db_v1))
    try:
        raw1.executescript(V1_SCHEMA_DDL)
        raw1.execute("PRAGMA user_version = 1;")
        raw1.execute(
            """
            INSERT INTO short_term_events (
                event_id, trace_id, stream_id, visibility_scope, speaker_person_id,
                raw_content, provenance, is_efference_copy, event_timestamp
            ) VALUES
                ('ev_v1_ext', ?, 'room:living_room', 'household', 'alice',
                 'Untrusted legacy v1 STM', 'external_untrusted', 0, ?),
                ('ev_v1_clean', ?, 'room:living_room', 'household', 'alice',
                 'Clean legacy v1 STM', 'user_stated', 0, ?)
            """,
            (str(uuid4()), now_iso, str(uuid4()), now_iso),
        )
        raw1.commit()
    finally:
        raw1.close()

    async with SqliteCognitiveStore(db_v1) as store1:
        async with store1.read_conn.execute("PRAGMA user_version;") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION == 6
        async with store1.read_conn.execute(
            "SELECT event_id, context_tainted FROM short_term_events ORDER BY event_id"
        ) as cur:
            col_map = {str(r[0]): int(r[1]) for r in await cur.fetchall()}
        assert col_map == {"ev_v1_clean": 0, "ev_v1_ext": 1}

        ev_ext = await store1.get_short_term_event("ev_v1_ext")
        ev_clean = await store1.get_short_term_event("ev_v1_clean")
        assert ev_ext is not None and ev_ext.context_tainted is True
        assert ev_clean is not None and ev_clean.context_tainted is False

    # --- Sub-case (b): synthetic v2 DB with explicit context_tainted = 0 ---
    db_v2 = tmp_path / "r11_v2_stm_taint.db"
    raw2 = sqlite3.connect(str(db_v2))
    try:
        raw2.executescript(V2_SCHEMA_DDL)
        raw2.execute("PRAGMA user_version = 2;")
        raw2.execute(
            """
            INSERT INTO short_term_events (
                event_id, trace_id, stream_id, visibility_scope, visibility_constraints_json,
                capture_policy, speaker_person_id, raw_content, provenance, context_tainted,
                retention_class, is_efference_copy, event_timestamp
            ) VALUES (
                'ev_v2_ext_zero', ?, 'room:living_room', 'household', '["household"]',
                'normal', 'alice', 'Untrusted v2 STM with 0 flag', 'external_untrusted', 0,
                'raw', 0, ?
            )
            """,
            (str(uuid4()), now_iso),
        )
        raw2.commit()
    finally:
        raw2.close()

    async with SqliteCognitiveStore(db_v2) as store2:
        async with store2.read_conn.execute("PRAGMA user_version;") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION == 6
        async with store2.read_conn.execute(
            "SELECT context_tainted FROM short_term_events WHERE event_id = 'ev_v2_ext_zero'"
        ) as cur:
            assert (await cur.fetchone())[0] == 1
        ev_v2 = await store2.get_short_term_event("ev_v2_ext_zero")
        assert ev_v2 is not None and ev_v2.context_tainted is True

        # Defense-in-depth: even if SQL column is corrupted back to 0 on a v3 DB,
        # _row_to_stored_event MUST still return context_tainted == True.
        async with store2.transaction() as conn:
            await conn.execute(
                "UPDATE short_term_events SET context_tainted = 0 WHERE event_id = 'ev_v2_ext_zero'"
            )
        ev_v2_again = await store2.get_short_term_event("ev_v2_ext_zero")
        assert ev_v2_again is not None and ev_v2_again.context_tainted is True


async def test_r11_untrusted_proposals_wiped_and_exec_redacted_while_owner_grant_and_household_survive(
    tmp_path: Path,
) -> None:
    """
    R11 (C10.3 / M2-P2):
    - Unexecuted `proposed` and `cancelled` `action_records` + `pending_confirmations` linked to
      an expiring `worker_trace_anchor` OR low-confidence untrusted STM OR expiring untrusted LTM
      on a protected `OWNER` goal are 100% wiped on Day +2 `sweep_expired_retention` (`0` canary
      bytes in live DB + WAL, `0` orphan anchors, RAM eviction notified for deleted confirmations).
    - Executed non-grant action (`consumed_grant_id IS NULL`) linked to an expiring untrusted
      `worker_trace_anchor` on a protected `OWNER` goal is redacted (`redacted_reason =
      'retention_expired_untrusted_args'`, `arguments_json='{}'`, `target_resource=NULL`,
      `receipt_summary=NULL`, `reconciliation_hint=NULL`) and its anchor edge removed so the
      expired anchor GCs cleanly (`0` canary bytes, `0` orphan anchors).
    - The protected `OWNER` goal, clean pre-approved grant executed action (`consumed_grant_id IS
      NOT NULL`), AND clean `HOUSEHOLD` Day-100 executed action all survive 100% untouched!
    """
    t0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    db_path = tmp_path / "r11_untrusted_proposals.db"
    sec_cfg = load_config("config").security

    canary_rw_prop = "CANARY_R11_RW_PROPOSED_ARGS_101"
    canary_rw_canc = "CANARY_R11_RW_CANCELLED_ARGS_202"
    canary_rw_exec = "CANARY_R11_RW_EXEC_NONGRANT_303"
    canary_lc_prop = "CANARY_R11_LOWCONF_PROPOSED_404"
    canary_lc_canc = "CANARY_R11_LOWCONF_CANCELLED_505"
    canary_ltm_prop = "CANARY_R11_LTM_UNTRUSTED_PROP_606"

    evicted_batches: list[set[str]] = []

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(
            store,
            security_cfg=sec_cfg,
            on_retention_ram_evict=lambda ids: evicted_batches.append(set(ids)),
        )
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD, now=t0
        )

        # Clean Alice OWNER turn + protected OWNER goal with a pre-approved grant
        assert await store.append_short_term_event(
            event_id="ev_alice_clean",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Alice clean indefinite prompt",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=None,
        )
        grant = PreApprovedAction(
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 70},
            authorized_by_person_id="alice",
            authorized_at=t0,
            goal_version=1,
            remaining_uses=1,
        )
        owner_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice protected owner goal",
            preapproved_actions=(grant,),
            status="active",
            goal_version=1,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_goal_cas(
            owner_goal, expected_version=None, source_event_ids=("ev_alice_clean",)
        )
        await store.add_derivation_edge(
            parent_id="ev_alice_clean",
            parent_kind="short_term_event",
            child_id=str(owner_goal.goal_id),
            child_kind="goal",
            now=t0,
        )

        # Clean pre-approved grant executed action on owner_goal -> MUST survive untouched!
        act_grant = ActionRecord(
            idempotency_key="r11-grant-clean",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 70},
            state=ActionState.PROPOSED,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_action_record(act_grant) is True
        ok_claim, _, _ = await store.claim_action_for_execution(
            action=act_grant,
            expected_goal_version=1,
            require_grant_id=grant.grant_id,
            now=t0,
        )
        assert ok_claim is True
        ok_done, _ = await store.complete_claimed_action(
            act_grant.action_id,
            ActionState.SUCCEEDED,
            receipt_summary="Thermostat set to 70 via clean grant",
            now=t0 + timedelta(seconds=1),
        )
        assert ok_done is True

        # 1. Expiring ResearchWorker trace anchor (author_person_id=None, 1d expiry)
        worker_anchor_id = "job_r11_research_worker"
        await store.upsert_source_anchor(
            SourceAnchor(
                source_id=worker_anchor_id,
                author_person_id=None,
                visibility_scope="household",
                retention_class="derived",
                created_at=to_utc_iso(t0),
                content_expires_at=to_utc_iso(t0 + timedelta(days=1)),
            )
        )
        act_rw_prop = ActionRecord(
            idempotency_key="r11-rw-prop",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_rw_prop, "due_at_label": "in 1 hour"},
            state=ActionState.PROPOSED,
            created_at=t0,
            updated_at=t0,
        )
        conf_rw_prop = PendingConfirmation(
            action_id=act_rw_prop.action_id,
            goal_id=owner_goal.goal_id,
            goal_version=1,
            stream_id="room:living_room",
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_rw_prop, "due_at_label": "in 1 hour"},
            action_summary=f"personal.create_reminder({canary_rw_prop})",
            required_approver_ids=("alice",),
            reason="context_tainted_out_of_grant",
            created_at=t0,
            # Intentionally far-future expires_at to prove anchor expiry deletes it anyway!
            expires_at=t0 + timedelta(days=10),
        )
        act_rw_canc = ActionRecord(
            idempotency_key="r11-rw-canc",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_rw_canc},
            state=ActionState.CANCELLED,
            receipt_summary=f"confirmation_expired:{canary_rw_canc}",
            created_at=t0,
            updated_at=t0,
        )
        act_rw_exec = ActionRecord(
            idempotency_key="r11-rw-exec",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_rw_exec},
            state=ActionState.SUCCEEDED,
            receipt_summary=f"Created reminder {canary_rw_exec}",
            reconciliation_hint=f"check:{canary_rw_exec}",
            consumed_grant_id=None,
            created_at=t0,
            updated_at=t0,
        )
        for act in (act_rw_prop, act_rw_canc, act_rw_exec):
            assert await store.upsert_action_record(act) is True
            await store.add_derivation_edge(
                parent_id=worker_anchor_id,
                parent_kind="source_anchor",
                child_id=str(act.action_id),
                child_kind="action_record",
                now=t0,
            )
        assert await store.upsert_pending_confirmation(conf_rw_prop) is True
        await store.add_derivation_edge(
            parent_id=worker_anchor_id,
            parent_kind="source_anchor",
            child_id=str(conf_rw_prop.confirmation_id),
            child_kind="pending_confirmation",
            now=t0,
        )

        # 2. Low-confidence OWNER untrusted STM (provenance='external_untrusted', 1d expiry)
        assert await store.append_short_term_event(
            event_id="ev_alice_low_conf",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content=f"Low confidence turn {canary_lc_prop}",
            provenance="external_untrusted",
            context_tainted=True,
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=1),
        )
        act_lc_prop = ActionRecord(
            idempotency_key="r11-lc-prop",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_lc_prop},
            state=ActionState.PROPOSED,
            created_at=t0,
            updated_at=t0,
        )
        conf_lc_prop = PendingConfirmation(
            action_id=act_lc_prop.action_id,
            goal_id=owner_goal.goal_id,
            goal_version=1,
            stream_id="room:living_room",
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_lc_prop},
            action_summary=f"personal.create_reminder({canary_lc_prop})",
            required_approver_ids=("alice",),
            reason="low_confidence_untrusted",
            created_at=t0,
            expires_at=t0 + timedelta(days=10),
        )
        act_lc_canc = ActionRecord(
            idempotency_key="r11-lc-canc",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_lc_canc},
            state=ActionState.CANCELLED,
            receipt_summary="confirmation_expired",
            created_at=t0,
            updated_at=t0,
        )
        for act in (act_lc_prop, act_lc_canc):
            assert await store.upsert_action_record(act) is True
            await store.add_derivation_edge(
                parent_id="ev_alice_low_conf",
                parent_kind="short_term_event",
                child_id=str(act.action_id),
                child_kind="action_record",
                now=t0,
            )
        assert await store.upsert_pending_confirmation(conf_lc_prop) is True
        await store.add_derivation_edge(
            parent_id="ev_alice_low_conf",
            parent_kind="short_term_event",
            child_id=str(conf_lc_prop.confirmation_id),
            child_kind="pending_confirmation",
            now=t0,
        )

        # 3. Expiring external_untrusted LTM belief linked to an unexecuted action on owner_goal
        assert await store.upsert_belief_assertion(
            assertion_id="b_r11_untrusted",
            subject_key="web",
            predicate="snippet",
            object_value=canary_ltm_prop,
            provenance="external_untrusted",
            context_tainted=True,
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=t0 + timedelta(days=1),
            source_event_time=t0,
        )
        act_ltm_prop = ActionRecord(
            idempotency_key="r11-ltm-prop",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": canary_ltm_prop},
            state=ActionState.PROPOSED,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_action_record(act_ltm_prop) is True
        await store.add_derivation_edge(
            parent_id="b_r11_untrusted",
            parent_kind="belief_assertion",
            child_id=str(act_ltm_prop.action_id),
            child_kind="action_record",
            now=t0,
        )

        # 4. Clean HOUSEHOLD Bob turn + clean efference + Bob goal + clean executed action (Day 100 check)
        assert await store.append_short_term_event(
            event_id="ev_bob_clean",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Bob sets living room to 71",
            provenance="user_stated",
            context_tainted=False,
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        assert await store.append_short_term_event(
            event_id="ev_bob_clean_eff",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content="Set living room to 71 for Bob.",
            provenance="self_output",
            context_tainted=False,
            is_efference_copy=True,
            event_timestamp=t0 + timedelta(seconds=1),
            retention_expires_at=t0 + timedelta(days=90),
        )
        bob_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            summary="Bob clean household goal",
            status="completed",
            goal_version=1,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_goal_cas(
            bob_goal, expected_version=None, source_event_ids=("ev_bob_clean",)
        )
        act_bob_clean = ActionRecord(
            idempotency_key="r11-bob-clean",
            goal_id=bob_goal.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 71},
            state=ActionState.SUCCEEDED,
            receipt_summary="Thermostat set to 71 for Bob",
            consumed_grant_id=None,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_action_record(act_bob_clean) is True
        await store.add_derivation_edge(
            parent_id="ev_bob_clean",
            parent_kind="short_term_event",
            child_id=str(act_bob_clean.action_id),
            child_kind="action_record",
            now=t0,
        )
        await store.add_derivation_edge(
            parent_id="ev_bob_clean_eff",
            parent_kind="short_term_event",
            child_id=str(act_bob_clean.action_id),
            child_kind="action_record",
            now=t0,
        )

        # Intermediate sweep at +12h: nothing expired yet; worker anchor & actions survive
        rep_12h = await privacy.sweep_expired_retention(now=t0 + timedelta(hours=12))
        assert rep_12h.actions_purged == 0
        assert rep_12h.actions_redacted_stubs == 0
        assert rep_12h.confirmations_deleted == 0
        assert rep_12h.anchors_removed == 0
        assert await store.get_source_anchor(worker_anchor_id) is not None

        # Day +2 sweep: all 5 unexecuted untrusted actions wiped, both confs deleted,
        # 1 executed non-grant untrusted action redacted, worker anchor GC'd!
        rep_d2 = await privacy.sweep_expired_retention(now=t0 + timedelta(days=2))
        assert rep_d2.stm_purged == 1
        assert rep_d2.beliefs_purged == 1
        assert rep_d2.actions_purged == 5
        assert rep_d2.actions_redacted_stubs == 1
        assert rep_d2.confirmations_deleted == 2
        assert rep_d2.anchors_removed == 1
        assert rep_d2.wal_truncated is True

        # Every unexecuted untrusted action is tombstoned & content-wiped
        for aid in (
            act_rw_prop.action_id,
            act_rw_canc.action_id,
            act_lc_prop.action_id,
            act_lc_canc.action_id,
            act_ltm_prop.action_id,
        ):
            assert await store.get_action_record(aid) is None
            async with store.read_conn.execute(
                "SELECT arguments_json, target_resource, receipt_summary, state, tombstoned_at "
                "FROM action_records WHERE action_id = ?",
                (str(aid),),
            ) as cur:
                row = await cur.fetchone()
            assert row is not None
            assert row[0] == "{}"
            assert row[1] is None
            assert row[2] is None
            assert row[3] == ActionState.CANCELLED.value
            assert row[4] is not None

        # Executed non-grant untrusted action is redacted to safety audit stub (not tombstoned)
        redacted_exec = await store.get_action_record(act_rw_exec.action_id)
        assert redacted_exec is not None
        assert redacted_exec.state == ActionState.SUCCEEDED
        assert redacted_exec.arguments == {}
        assert redacted_exec.target_resource is None
        assert redacted_exec.receipt_summary is None
        assert redacted_exec.reconciliation_hint is None
        assert redacted_exec.redacted_reason == "retention_expired_untrusted_args"

        # Confirmations deleted from SQLite, evicted from RAM callback, and fenced
        assert await store.list_pending_confirmations() == []
        assert evicted_batches
        evicted_all = set().union(*evicted_batches)
        assert str(conf_rw_prop.confirmation_id) in evicted_all
        assert str(conf_lc_prop.confirmation_id) in evicted_all
        assert privacy.is_fenced(str(conf_rw_prop.confirmation_id)) is True
        assert privacy.is_fenced(str(conf_lc_prop.confirmation_id)) is True

        # Zero orphan source_anchors remain
        assert await store.get_source_anchor(worker_anchor_id) is None
        async with store.read_conn.execute("SELECT COUNT(*) FROM source_anchors") as cur:
            assert (await cur.fetchone())[0] == 0

        # Protected OWNER goal AND clean pre-approved grant executed action survive 100% untouched!
        surviving_owner_goal = await store.get_goal(owner_goal.goal_id)
        assert surviving_owner_goal is not None
        assert surviving_owner_goal.status == "active"
        surviving_grant_act = await store.get_action_record(act_grant.action_id)
        assert surviving_grant_act is not None
        assert surviving_grant_act.state == ActionState.SUCCEEDED
        assert surviving_grant_act.consumed_grant_id == grant.grant_id
        assert surviving_grant_act.arguments == {"room": "living_room", "target_f": 70}
        assert surviving_grant_act.receipt_summary == "Thermostat set to 70 via clean grant"
        assert surviving_grant_act.redacted_reason is None

        # Byte-level forensic check: ZERO canary bytes in live DB + WAL!
        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert wal_bytes == b""
        for canary in (
            canary_rw_prop,
            canary_rw_canc,
            canary_rw_exec,
            canary_lc_prop,
            canary_lc_canc,
            canary_ltm_prop,
        ):
            assert canary.encode() not in db_bytes

        # Day +100 sweep: Bob's raw STM & clean efference expire, while Bob's HOUSEHOLD goal
        # AND clean executed action survive 100% untouched (NOT redacted, NOT wiped)!
        rep_d100 = await privacy.sweep_expired_retention(now=t0 + timedelta(days=100))
        assert rep_d100.stm_purged == 2
        assert rep_d100.actions_purged == 0
        assert rep_d100.actions_redacted_stubs == 0
        surviving_bob_goal = await store.get_goal(bob_goal.goal_id)
        assert surviving_bob_goal is not None
        surviving_bob_act = await store.get_action_record(act_bob_clean.action_id)
        assert surviving_bob_act is not None
        assert surviving_bob_act.arguments == {"room": "living_room", "target_f": 71}
        assert surviving_bob_act.receipt_summary == "Thermostat set to 71 for Bob"
        assert surviving_bob_act.redacted_reason is None


async def test_r11_expired_pending_confirmations_swept_on_owner_goal_and_anchor_liveness(
    tmp_path: Path,
) -> None:
    """
    R11 (C10.3 / M2-P2):
    - `_is_node_live_in_tx` treats live `pending_confirmations` as live descendants so a
      `source_anchor` attached ONLY to a live unexpired confirmation is NOT prematurely GC'd.
    - Once `pending_confirmations.expires_at <= now` on an `OWNER` goal, `sweep_expired_retention`
      deletes it, cleans its `derivation_edges`, GCs the now-orphaned anchor, evicts it from
      `GoalManager` RAM, and leaves `0` canary bytes in live DB + WAL even when
      `sweep_expired_confirmations` was NEVER called and ZERO STM/LTM/traces expire!
    """
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    db_path = tmp_path / "r11_expired_confs_only.db"
    canary = "CANARY_R11_UNSWEPT_OWNER_CONFIRMATION_909"

    async with SqliteCognitiveStore(db_path) as store:
        goals = GoalManager(store)
        privacy = PrivacyManager(
            store,
            on_retention_ram_evict=lambda ids: goals.evict_ids(ids, cascade=False),
        )
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER, now=t0
        )

        owner_goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice owner confirmation goal",
            now=t0,
        )
        act = ActionRecord(
            idempotency_key="r11-exp-conf-act",
            goal_id=owner_goal.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.unlock_door",
            target_resource="home.lock:front",
            arguments={"door": "front"},
            state=ActionState.PROPOSED,
            created_at=t0,
            updated_at=t0,
        )
        assert await store.upsert_action_record(act) is True
        conf = await goals.register_confirmation(
            action=act,
            stream_id="room:living_room",
            action_summary=f"home.unlock_door({canary})",
            required_approver_ids=("alice",),
            reason="high_risk_write",
            ttl_sec=120,
            now=t0,
        )
        # Update confirmation arguments_json to include canary as well
        async with store.transaction() as conn:
            await conn.execute(
                "UPDATE pending_confirmations SET arguments_json = ? WHERE confirmation_id = ?",
                (json.dumps({"door": "front", "note": canary}), str(conf.confirmation_id)),
            )

        # Attach a source_anchor whose ONLY child in derivation_edges is `conf`
        anchor_id = "anc_r11_conf_only"
        await store.upsert_source_anchor(
            SourceAnchor(
                source_id=anchor_id,
                author_person_id=None,
                visibility_scope="household",
                retention_class="derived",
                created_at=to_utc_iso(t0),
                content_expires_at=to_utc_iso(t0 + timedelta(days=1)),
            )
        )
        await store.add_derivation_edge(
            parent_id=anchor_id,
            parent_kind="source_anchor",
            child_id=str(conf.confirmation_id),
            child_kind="pending_confirmation",
            now=t0,
        )

        # Before confirmation expires (+30s): sweep runs orphan GC; `_is_node_live_in_tx` MUST
        # see `pending_confirmation` as live and keep BOTH confirmation and anchor!
        rep_30s = await privacy.sweep_expired_retention(now=t0 + timedelta(seconds=30))
        assert rep_30s.confirmations_deleted == 0
        assert rep_30s.anchors_removed == 0
        assert await store.get_source_anchor(anchor_id) is not None
        assert goals.get_confirmation(conf.confirmation_id) is not None
        assert len(await store.list_pending_confirmations()) == 1

        # After confirmation expires (+5m, BEFORE anchor's 1d TTL, with ZERO STM/LTM/traces expiring
        # and sweep_expired_confirmations NEVER called!): sweep_expired_retention cleans it up!
        rep_5m = await privacy.sweep_expired_retention(now=t0 + timedelta(minutes=5))
        assert rep_5m.confirmations_deleted == 1
        assert rep_5m.anchors_removed == 1
        assert rep_5m.wal_truncated is True
        assert await store.list_pending_confirmations() == []
        assert goals.get_confirmation(conf.confirmation_id) is None
        assert await store.get_source_anchor(anchor_id) is None
        assert await store.get_goal(owner_goal.goal_id) is not None
        assert goals.get_goal(owner_goal.goal_id) is not None

        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM derivation_edges WHERE child_id = ? OR parent_id = ?",
            (str(conf.confirmation_id), anchor_id),
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        db_bytes, wal_bytes = _live_db_and_wal_bytes(db_path)
        assert wal_bytes == b""
        assert canary.encode() not in db_bytes
