"""v2.3 Wave 1A component contract tests: SQLite migrations, CAS/atomic claims, privacy & retention."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager, compute_ltm_retention_expiry
from cat_ai.memory.sqlite_store import (
    SCHEMA_VERSION,
    SourceAnchor,
    SqliteCognitiveStore,
    StoredReminder,
)
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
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
from cat_ai.schemas.state import SituationalState, WatchItem

# Exact pre-v2.3 (v2.2) DDL used to test live schema migration cleanly.
V22_LEGACY_DDL = """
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


# ---------------------------------------------------------------------------
# 1. Old-schema v2.2 -> v2.3 Idempotent Migration & Conservative Backfills
# ---------------------------------------------------------------------------


async def test_v22_to_v23_schema_migration_idempotent_and_conservative(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v22.db"
    now = utc_now()
    now_iso = to_utc_iso(now)
    goal_active_id = uuid4()
    goal_cancelled_id = uuid4()
    watch_id = uuid4()
    action_id = uuid4()

    # Build a raw pre-v2.3 SQLite DB using sqlite3 directly (user_version = 0)
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(V22_LEGACY_DDL)
        # Legacy events: valid private scope, efference copy, and empty/unknown scope (fail-closed!)
        raw.execute(
            """
            INSERT INTO short_term_events (
                event_id, trace_id, stream_id, visibility_scope, speaker_person_id,
                raw_content, provenance, is_efference_copy, event_timestamp
            ) VALUES (?, ?, 'dm:alice', 'private:alice', 'alice', 'legacy alice note',
                      'user_stated', 0, ?)
            """,
            ("ev_alice_legacy", str(uuid4()), now_iso),
        )
        raw.execute(
            "INSERT INTO short_term_events_fts VALUES ('ev_alice_legacy', 'dm:alice', 'private:alice', 'legacy alice note')"
        )
        raw.execute(
            """
            INSERT INTO short_term_events (
                event_id, trace_id, stream_id, visibility_scope, speaker_person_id,
                raw_content, provenance, is_efference_copy, event_timestamp
            ) VALUES (?, ?, 'dm:alice', 'private:alice', NULL, 'legacy ai reply',
                      'self_output', 1, ?)
            """,
            ("ev_eff_legacy", str(uuid4()), now_iso),
        )
        raw.execute(
            """
            INSERT INTO short_term_events (
                event_id, trace_id, stream_id, visibility_scope, speaker_person_id,
                raw_content, provenance, is_efference_copy, event_timestamp
            ) VALUES (?, ?, 'room:unknown', '', 'alice', 'malformed scope secret',
                      'user_stated', 0, ?)
            """,
            ("ev_blank_scope", str(uuid4()), now_iso),
        )
        raw.execute(
            "INSERT INTO short_term_events_fts VALUES ('ev_blank_scope', 'room:unknown', '', 'malformed scope secret')"
        )

        # Legacy reminders: 'fired' must migrate to 'delivered' with delivery_id = reminder_id
        raw.execute(
            """
            INSERT INTO reminders (
                reminder_id, goal_id, source_event_id, owner_person_id, stream_id,
                visibility_scope, text, due_at_utc, due_at_label, status, created_at
            ) VALUES ('rem_fired_legacy', NULL, NULL, 'alice', 'dm:alice',
                      'private:alice', 'Old fired reminder', ?, 'now', 'fired', ?)
            """,
            (now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO reminders (
                reminder_id, goal_id, source_event_id, owner_person_id, stream_id,
                visibility_scope, text, due_at_utc, due_at_label, status, created_at
            ) VALUES ('rem_pending_legacy', NULL, NULL, 'alice', 'dm:alice',
                      'private:alice', 'Pending legacy reminder', ?, 'soon', 'pending', ?)
            """,
            (now_iso, now_iso),
        )

        # Legacy goals with v2.2 preapproved_actions_json (no grant_id / goal_version / remaining_uses)
        legacy_pre = json.dumps(
            [
                {
                    "toolset": "home",
                    "tool_name": "home.set_thermostat",
                    "target_resource": "home.thermostat:living_room",
                    "arguments": {"room": "living_room", "target_f": 70},
                    "authorized_by_person_id": "alice",
                    "authorized_at": now_iso,
                }
            ]
        )
        raw.execute(
            """
            INSERT INTO goals (
                goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                summary, preapproved_actions_json, status, created_at, updated_at
            ) VALUES (?, 2, 'room:living_room', 'alice', 'household',
                      'Legacy active goal', ?, 'active', ?, ?)
            """,
            (str(goal_active_id), legacy_pre, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO goals (
                goal_id, goal_version, stream_id, owner_person_id, visibility_scope,
                summary, preapproved_actions_json, status, created_at, updated_at
            ) VALUES (?, 1, 'room:living_room', 'alice', 'household',
                      'Legacy cancelled goal', ?, 'cancelled', ?, ?)
            """,
            (str(goal_cancelled_id), legacy_pre, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO action_records (
                action_id, idempotency_key, goal_id, goal_version, toolset, tool_name,
                target_resource, arguments_json, state, created_at, updated_at
            ) VALUES (?, 'idem-1', ?, 2, 'home', 'home.set_thermostat',
                      'home.thermostat:living_room', '{"room":"living_room","target_f":70}',
                      'succeeded', ?, ?)
            """,
            (str(action_id), str(goal_active_id), now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO stream_situations (
                stream_id, capture_policy, audience_mode, known_audience_ids_json, updated_at
            ) VALUES ('dm:alice', 'private_only', 'private_dm', '["alice"]', ?)
            """,
            (now_iso,),
        )
        raw.execute(
            """
            INSERT INTO watch_items (
                watch_id, owner_person_id, visibility_scope, delivery_policy,
                description, match_hints_json
            ) VALUES (?, 'alice', 'private:alice', 'private_dm_only', 'Legacy watch', '["test"]')
            """,
            (str(watch_id),),
        )
        raw.execute(
            """
            INSERT INTO belief_assertions (
                assertion_id, subject_key, predicate, object_value, provenance,
                visibility_scope, source_event_time, valid_from, recorded_at
            ) VALUES ('b_legacy', 'alice', 'likes', 'tea', 'user_stated', 'private:alice', ?, ?, ?)
            """,
            (now_iso, now_iso, now_iso),
        )
        raw.execute(
            """
            INSERT INTO ltm_episodes (
                episode_summary_id, stream_id, visibility_scope, participant_ids_json,
                summary_text, provenance, episode_start, episode_end, created_at
            ) VALUES ('ep_legacy', 'dm:alice', 'private:alice', '["alice"]',
                      'Legacy episode', 'user_stated', ?, ?, ?)
            """,
            (now_iso, now_iso, now_iso),
        )
        raw.commit()
    finally:
        raw.close()

    # Open with v2.3 SqliteCognitiveStore -> triggers migration
    async with SqliteCognitiveStore(db_path) as store:
        async with store.read_conn.execute("PRAGMA user_version;") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION

        # Verify conservative visibility_constraints backfill & efference retention_class
        ev_alice = await store.get_short_term_event("ev_alice_legacy")
        assert ev_alice is not None
        assert ev_alice.visibility_constraints == ("private:alice",)
        assert ev_alice.capture_policy == CapturePolicy.NORMAL
        assert ev_alice.retention_class == "raw"

        ev_eff = await store.get_short_term_event("ev_eff_legacy")
        assert ev_eff is not None
        assert ev_eff.retention_class == "derived"

        ev_blank = await store.get_short_term_event("ev_blank_scope")
        assert ev_blank is not None
        assert ev_blank.visibility_constraints == ("private:__none__",)
        # Fail-closed blank-scope row is NEVER surfaced by search or recent reads
        assert (
            await store.search_stm_fts(
                query="malformed",
                allowed_visibility_scopes=("public", "household", "private:alice", ""),
            )
            == []
        )

        # Verify legacy fired reminder migrated cleanly to delivered + delivery_id
        rem_fired = await store.get_reminder("rem_fired_legacy")
        assert rem_fired is not None
        assert rem_fired.status == ReminderDeliveryState.DELIVERED.value
        assert rem_fired.delivery_id == "rem_fired_legacy"

        rem_pending = await store.get_reminder("rem_pending_legacy")
        assert rem_pending is not None
        assert rem_pending.status == ReminderDeliveryState.PENDING.value

        # Verify legacy preapproved_actions hydrated into preapproved_grants cleanly
        active_grants = await store.list_preapproved_grants(goal_active_id)
        assert len(active_grants) == 1
        assert active_grants[0].goal_version == 2
        assert active_grants[0].remaining_uses == 1
        assert active_grants[0].revoked_at is None
        first_grant_id = active_grants[0].grant_id

        hydrated_goal = await store.get_goal(goal_active_id)
        assert hydrated_goal is not None
        assert hydrated_goal.visibility_constraints == ("household",)
        assert len(hydrated_goal.preapproved_actions) == 1
        assert hydrated_goal.preapproved_actions[0].grant_id == first_grant_id

        cancelled_grants = await store.list_preapproved_grants(goal_cancelled_id)
        assert len(cancelled_grants) == 1
        assert cancelled_grants[0].revoked_at is not None

        # Verify stream_situations, watch_items, beliefs, episodes, actions all hydrate cleanly
        sits = await store.list_stream_situations()
        assert len(sits) == 1 and sits[0].audience_revision == 1
        watches = await store.list_watch_items()
        assert len(watches) == 1 and watches[0].watch_id == watch_id
        beliefs = await store.list_belief_assertions(allowed_visibility_scopes=("private:alice",))
        assert len(beliefs) == 1 and beliefs[0].visibility_constraints == ("private:alice",)
        episodes = await store.list_ltm_episodes(allowed_visibility_scopes=("private:alice",))
        assert len(episodes) == 1 and episodes[0].visibility_constraints == ("private:alice",)
        act = await store.get_action_record(action_id)
        assert act is not None and act.consumed_grant_id is None and act.redacted_reason is None

    # Re-open a SECOND time to prove migration is 100% idempotent
    async with SqliteCognitiveStore(db_path) as store2:
        grants_again = await store2.list_preapproved_grants(goal_active_id)
        assert len(grants_again) == 1
        assert grants_again[0].grant_id == first_grant_id


# ---------------------------------------------------------------------------
# 2. CAS Goal Persistence & Terminal Non-Resurrection (M5 / ADD-1)
# ---------------------------------------------------------------------------


async def test_goal_cas_and_terminal_non_resurrection(tmp_path: Path) -> None:
    now = utc_now()
    async with SqliteCognitiveStore(tmp_path / "goal_cas.db") as store:
        grant = PreApprovedAction(
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 70},
            authorized_by_person_id="alice",
            authorized_at=now,
            goal_version=1,
            remaining_uses=1,
        )
        goal_v1 = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            visibility_constraints=("household",),
            summary="Heat living room",
            preapproved_actions=(grant,),
            status="active",
            goal_version=1,
            created_at=now,
            updated_at=now,
        )

        # Insert-only CAS succeeds once, rejects duplicate
        assert await store.upsert_goal_cas(goal_v1, expected_version=None) is True
        assert await store.upsert_goal_cas(goal_v1, expected_version=None) is False

        # Consume the grant via an action claim so remaining_uses = 0
        act = ActionRecord(
            idempotency_key="k1",
            goal_id=goal_v1.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 70},
            state=ActionState.PROPOSED,
            created_at=now,
            updated_at=now,
        )
        assert await store.upsert_action_record(act) is True
        ok, reason, _ = await store.claim_action_for_execution(
            action=act,
            expected_goal_version=1,
            require_grant_id=grant.grant_id,
            now=now,
        )
        assert ok is True and reason == "claimed"

        # CAS v1 -> v2 with stale RAM goal (still showing remaining_uses=1) MUST NOT resurrect grant!
        goal_v2 = goal_v1.model_copy(
            update={"goal_version": 2, "status": "awaiting_worker", "updated_at": now + timedelta(seconds=1)}
        )
        assert (
            await store.upsert_goal_cas(
                goal_v2, expected_version=1, allowed_statuses=("active",)
            )
            is True
        )
        persisted_v2 = await store.get_goal(goal_v1.goal_id)
        assert persisted_v2 is not None and persisted_v2.goal_version == 2
        assert persisted_v2.preapproved_actions[0].remaining_uses == 0

        # Stale v1 CAS and version regression rejected
        assert await store.upsert_goal_cas(goal_v2, expected_version=1) is False
        assert await store.upsert_goal(goal_v1) is False

        # Cancel v2 -> v3 revokes grants
        goal_v3_cancel = goal_v2.model_copy(
            update={"goal_version": 3, "status": "cancelled", "updated_at": now + timedelta(seconds=2)}
        )
        assert (
            await store.upsert_goal_cas(
                goal_v3_cancel,
                expected_version=2,
                allowed_statuses=("active", "awaiting_worker"),
            )
            is True
        )
        grants_after_cancel = await store.list_preapproved_grants(goal_v1.goal_id)
        assert grants_after_cancel[0].revoked_at is not None

        # Equal-version, lower-version, and even higher-version active writes CANNOT resurrect cancelled goal!
        resurrect_eq = goal_v3_cancel.model_copy(update={"status": "active"})
        resurrect_hi = goal_v3_cancel.model_copy(update={"goal_version": 4, "status": "active"})
        assert await store.upsert_goal(resurrect_eq) is False
        assert await store.upsert_goal(resurrect_hi) is False
        assert await store.upsert_goal_cas(resurrect_eq, expected_version=3) is False
        assert (
            await store.upsert_goal_cas(
                resurrect_hi, expected_version=3, allowed_statuses=("cancelled",)
            )
            is False
        )
        final_goal = await store.get_goal(goal_v1.goal_id)
        assert final_goal is not None and final_goal.status == "cancelled" and final_goal.goal_version == 3


# ---------------------------------------------------------------------------
# 3. Atomic Dispatch Claim & Bounded Grants (ADD-1 / HIGH-4 / P6 / P7)
# ---------------------------------------------------------------------------


async def test_atomic_claim_action_for_execution_guards_and_grant_consumption(
    tmp_path: Path,
) -> None:
    now = utc_now()
    async with SqliteCognitiveStore(tmp_path / "claim.db") as store:
        privacy = PrivacyManager(store)

        src_ev = str(uuid4())
        await store.append_short_term_event(
            event_id=src_ev,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Set heat to 70 if freezing",
            provenance="user_stated",
            event_timestamp=now,
        )

        grant_valid = PreApprovedAction(
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 70},
            authorized_by_person_id="alice",
            authorized_at=now,
            goal_version=1,
            remaining_uses=1,
            expires_at=now + timedelta(minutes=10),
        )
        grant_expired = PreApprovedAction(
            toolset="home",
            tool_name="home.toggle_light",
            target_resource="home.light:living_room",
            arguments={"room": "living_room", "on": True},
            authorized_by_person_id="alice",
            authorized_at=now - timedelta(minutes=5),
            goal_version=1,
            remaining_uses=1,
            expires_at=now - timedelta(seconds=1),
        )
        goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Freeze guard",
            preapproved_actions=(grant_valid, grant_expired),
            status="active",
            goal_version=1,
            created_at=now,
            updated_at=now,
        )
        assert await store.upsert_goal_cas(goal, expected_version=None, source_event_ids=(src_ev,))

        def _make_action(
            *,
            tool_name: str = "home.set_thermostat",
            resource: str = "home.thermostat:living_room",
            args: dict[str, object] | None = None,
            goal_version: int = 1,
        ) -> ActionRecord:
            return ActionRecord(
                idempotency_key=f"idem:{uuid4().hex}",
                goal_id=goal.goal_id,
                goal_version=goal_version,
                toolset="home",
                tool_name=tool_name,
                target_resource=resource,
                arguments=dict(args or {"room": "living_room", "target_f": 70}),
                state=ActionState.PROPOSED,
                created_at=now,
                updated_at=now,
            )

        a1 = _make_action()
        a2 = _make_action()
        a_tampered = _make_action(args={"room": "living_room", "target_f": 85})
        a_exp_grant = _make_action(
            tool_name="home.toggle_light",
            resource="home.light:living_room",
            args={"room": "living_room", "on": True},
        )
        a_conf = _make_action(
            tool_name="home.unlock_door",
            resource="home.lock:front",
            args={"door": "front"},
        )
        for a in (a1, a2, a_tampered, a_exp_grant, a_conf):
            assert await store.upsert_action_record(a) is True

        # Rejection checks
        assert (
            await store.claim_action_for_execution(
                action=a1, expected_goal_version=2, require_grant_id=grant_valid.grant_id, now=now
            )
        )[:2] == (False, "stale_goal_version")

        assert (
            await store.claim_action_for_execution(
                action=a1,
                expected_goal_version=1,
                allowed_goal_statuses=("awaiting_confirmation",),
                require_grant_id=grant_valid.grant_id,
                now=now,
            )
        )[:2] == (False, "goal_status_active")

        assert (
            await store.claim_action_for_execution(
                action=a_tampered,
                expected_goal_version=1,
                require_grant_id=grant_valid.grant_id,
                now=now,
            )
        )[:2] == (False, "grant_arguments_mismatch")

        assert (
            await store.claim_action_for_execution(
                action=a_exp_grant,
                expected_goal_version=1,
                require_grant_id=grant_expired.grant_id,
                now=now,
            )
        )[:2] == (False, "grant_expired")

        # Expired confirmation rejected without deleting action or claiming
        conf_expired = PendingConfirmation(
            action_id=a_conf.action_id,
            goal_id=goal.goal_id,
            goal_version=1,
            stream_id="room:living_room",
            toolset="home",
            tool_name="home.unlock_door",
            target_resource="home.lock:front",
            arguments={"door": "front"},
            action_summary="Unlock front",
            required_approver_ids=("alice",),
            reason="high_risk_write",
            created_at=now - timedelta(seconds=120),
            expires_at=now - timedelta(seconds=1),
        )
        assert await store.upsert_pending_confirmation(conf_expired) is True
        assert (
            await store.claim_action_for_execution(
                action=a_conf,
                expected_goal_version=1,
                consume_confirmation_id=conf_expired.confirmation_id,
                now=now,
            )
        )[:2] == (False, "confirmation_expired")

        # Valid confirmation atomically consumed and moves action to EXECUTING
        conf_valid = conf_expired.model_copy(
            update={"confirmation_id": uuid4(), "expires_at": now + timedelta(seconds=60)}
        )
        assert await store.upsert_pending_confirmation(conf_valid) is True
        ok_c, reason_c, claimed_c = await store.claim_action_for_execution(
            action=a_conf,
            expected_goal_version=1,
            consume_confirmation_id=conf_valid.confirmation_id,
            now=now,
        )
        assert ok_c is True and reason_c == "claimed"
        assert claimed_c is not None and claimed_c.state == ActionState.EXECUTING
        remaining_confs = await store.list_pending_confirmations("room:living_room")
        assert all(c.confirmation_id != conf_valid.confirmation_id for c in remaining_confs)

        # Concurrent race on a 1-use grant: EXACTLY ONE succeeds, the other gets grant_exhausted!
        r1, r2 = await asyncio.gather(
            store.claim_action_for_execution(
                action=a1,
                expected_goal_version=1,
                source_event_ids=(src_ev,),
                require_grant_id=grant_valid.grant_id,
                now=now,
            ),
            store.claim_action_for_execution(
                action=a2,
                expected_goal_version=1,
                source_event_ids=(src_ev,),
                require_grant_id=grant_valid.grant_id,
                now=now,
            ),
        )
        winners = [r for r in (r1, r2) if r[0]]
        losers = [r for r in (r1, r2) if not r[0]]
        assert len(winners) == 1 and len(losers) == 1
        assert winners[0][2] is not None
        assert winners[0][2].state == ActionState.EXECUTING
        assert winners[0][2].consumed_grant_id == grant_valid.grant_id
        assert losers[0][1] == "grant_exhausted"

        # Verify preapproved_grants.remaining_uses == 0 AND goals.preapproved_actions synced
        grants_now = {g.grant_id: g for g in await store.list_preapproved_grants(goal.goal_id)}
        assert grants_now[grant_valid.grant_id].remaining_uses == 0
        reloaded_goal = await store.get_goal(goal.goal_id)
        assert reloaded_goal is not None
        assert {g.grant_id: g.remaining_uses for g in reloaded_goal.preapproved_actions}[
            grant_valid.grant_id
        ] == 0

        # Fenced source blocks claim
        a_fenced = _make_action()
        assert await store.upsert_action_record(a_fenced) is True
        privacy.add_to_purge_fence({src_ev})
        assert (
            await store.claim_action_for_execution(
                action=a_fenced,
                expected_goal_version=1,
                source_event_ids=(src_ev,),
                now=now,
            )
        )[:2] == (False, "fenced")


# ---------------------------------------------------------------------------
# 4. Decision 2: Post-Deletion Safety Stubs & Late Completion After Purge
# ---------------------------------------------------------------------------


async def test_decision2_post_deletion_action_safety_stubs_and_late_completion(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "decision2.db"
    now = utc_now()
    sec_cfg = load_config("config").security
    secret = "CANARY_SECRET_STUB_888"
    late_secret = "LATE_RECEIPT_SECRET_999"

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)

        ev_id = str(uuid4())
        await store.append_short_term_event(
            event_id=ev_id,
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content=f"Turn heat up and note {secret}",
            provenance="user_stated",
            event_timestamp=now,
        )
        goal = GoalRecord(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary=f"Goal {secret}",
            status="active",
            goal_version=1,
            created_at=now,
            updated_at=now,
        )
        assert await store.upsert_goal_cas(goal, expected_version=None, source_event_ids=(ev_id,))
        await store.add_derivation_edge(
            parent_id=ev_id, parent_kind="short_term_event", child_id=str(goal.goal_id), child_kind="goal"
        )

        # 1. Allowlisted tool + allowlisted resource prefix, currently EXECUTING when purged
        a_thermo = ActionRecord(
            idempotency_key="stub-1",
            goal_id=goal.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.set_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room", "target_f": 70, "note": secret},
            state=ActionState.PROPOSED,
            reconciliation_hint=f"read_back:{secret}",
            created_at=now,
            updated_at=now,
        )
        # 2. Allowlisted tool + sensitive resource prefix (personal.reminder:alice), SUCCEEDED
        a_rem = ActionRecord(
            idempotency_key="stub-2",
            goal_id=goal.goal_id,
            goal_version=1,
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": secret},
            state=ActionState.PROPOSED,
            created_at=now,
            updated_at=now,
        )
        # 3. Allowlisted tool, still PROPOSED (unclaimed -> MUST be cancelled & purged, no stub!)
        a_proposed = ActionRecord(
            idempotency_key="stub-3",
            goal_id=goal.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.toggle_light",
            target_resource="home.light:kitchen",
            arguments={"room": "kitchen", "note": secret},
            state=ActionState.PROPOSED,
            created_at=now,
            updated_at=now,
        )
        # 4. Non-allowlisted tool, SUCCEEDED -> MUST be fully purged & tombstoned, no stub!
        a_non_allow = ActionRecord(
            idempotency_key="stub-4",
            goal_id=goal.goal_id,
            goal_version=1,
            toolset="external",
            tool_name="external.send_email",
            target_resource="mailto:secret@example.com",
            arguments={"body": secret},
            state=ActionState.PROPOSED,
            created_at=now,
            updated_at=now,
        )
        for act in (a_thermo, a_rem, a_proposed, a_non_allow):
            assert await store.upsert_action_record(act) is True

        # Claim a_thermo (stays EXECUTING), complete a_rem and a_non_allow as SUCCEEDED
        ok, _, _ = await store.claim_action_for_execution(
            action=a_thermo, expected_goal_version=1, now=now
        )
        assert ok is True
        for act in (a_rem, a_non_allow):
            ok_c, _, _ = await store.claim_action_for_execution(
                action=act, expected_goal_version=1, now=now
            )
            assert ok_c is True
            ok_d, _ = await store.complete_claimed_action(
                act.action_id,
                ActionState.SUCCEEDED,
                receipt_summary=f"Done with {secret}",
                now=now,
            )
            assert ok_d is True

        # Purge root event WHILE a_thermo is EXECUTING!
        report = await privacy.purge_events([ev_id], now=now + timedelta(seconds=2))
        assert report.actions_redacted_stubs == 2
        assert report.actions_purged == 2
        assert report.wal_truncated is True
        assert report.incomplete_checkpoint is False

        # Verify a_thermo stub: OUTCOME_UNKNOWN, allowlisted target_resource retained, zero secrets
        stub_thermo = await store.get_action_record(a_thermo.action_id)
        assert stub_thermo is not None
        assert stub_thermo.state == ActionState.OUTCOME_UNKNOWN
        assert stub_thermo.arguments == {}
        assert stub_thermo.receipt_summary is None
        assert stub_thermo.reconciliation_hint is None
        assert stub_thermo.redacted_reason == "erased_source"
        assert stub_thermo.target_resource == "home.thermostat:living_room"

        # Verify a_rem stub: SUCCEEDED, sensitive target_resource WIPED to None, zero secrets
        stub_rem = await store.get_action_record(a_rem.action_id)
        assert stub_rem is not None
        assert stub_rem.state == ActionState.SUCCEEDED
        assert stub_rem.arguments == {}
        assert stub_rem.receipt_summary is None
        assert stub_rem.redacted_reason == "erased_source"
        assert stub_rem.target_resource is None

        # Verify a_proposed and a_non_allow completely tombstoned
        assert await store.get_action_record(a_proposed.action_id) is None
        assert await store.get_action_record(a_non_allow.action_id) is None
        async with store.read_conn.execute(
            "SELECT state, tombstoned_at FROM action_records WHERE action_id = ?",
            (str(a_proposed.action_id),),
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == ActionState.CANCELLED.value and row[1] is not None

        # Late completion on a_thermo updates ONLY minimal state, NEVER writing late_secret!
        ok_late, updated_stub = await store.complete_claimed_action(
            a_thermo.action_id,
            ActionState.SUCCEEDED,
            receipt_summary=f"Thermostat set for {late_secret}",
            now=now + timedelta(seconds=5),
        )
        assert ok_late is True and updated_stub is not None
        assert updated_stub.state == ActionState.SUCCEEDED
        assert updated_stub.receipt_summary is None
        assert updated_stub.arguments == {}
        assert updated_stub.redacted_reason == "erased_source"
        assert updated_stub.target_resource == "home.thermostat:living_room"

        # Stale upsert_action_record cannot resurrect secrets onto a redacted stub
        assert (
            await store.upsert_action_record(
                a_thermo.model_copy(
                    update={"state": ActionState.SUCCEEDED, "receipt_summary": late_secret}
                )
            )
            is False
        )
        # Tombstoned non-allowlisted action cannot complete
        assert (
            await store.complete_claimed_action(
                a_non_allow.action_id, ActionState.FAILED, receipt_summary=late_secret
            )
            == (False, None)
        )
        await store.checkpoint_wal_truncate()

    # Byte-level canary check on .db and .db-wal
    raw_db = db_path.read_bytes()
    assert secret.encode() not in raw_db
    assert late_secret.encode() not in raw_db
    wal_path = Path(f"{db_path}-wal")
    if wal_path.exists():
        wal_bytes = wal_path.read_bytes()
        assert secret.encode() not in wal_bytes
        assert late_secret.encode() not in wal_bytes


# ---------------------------------------------------------------------------
# 5. Fixed-Point Purge >550 IDs (Chunked SQL), Cancel Efference, Edges & WAL
# ---------------------------------------------------------------------------


async def test_fixed_point_purge_over_550_ids_cancel_efference_edges_and_raw_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "chunk550.db"
    now = utc_now()
    canary = "CHUNK_550_CANARY_TOKEN_777"

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)
        root_id = str(uuid4())
        trace_id = str(uuid4())

        await store.append_short_term_event(
            event_id=root_id,
            trace_id=trace_id,
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content=f"Root secret {canary}",
            provenance="user_stated",
            event_timestamp=now,
        )

        goal = GoalRecord(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary=f"Goal {canary}",
            status="active",
            goal_version=1,
            created_at=now,
            updated_at=now,
        )
        assert await store.upsert_goal_cas(goal, expected_version=None)
        await store.add_derivation_edge(
            parent_id=root_id,
            parent_kind="short_term_event",
            child_id=str(goal.goal_id),
            child_kind="goal",
        )

        # Bulk-insert 560 derived short_term_events + derivation_edges (> SQLite 500 chunk size!)
        derived_ids: list[str] = []
        async with store.transaction() as conn:
            for idx in range(560):
                cid = f"derived_ev_{idx:04d}"
                derived_ids.append(cid)
                ts_iso = to_utc_iso(now + timedelta(milliseconds=idx + 1))
                await conn.execute(
                    """
                    INSERT INTO short_term_events (
                        event_id, trace_id, stream_id, visibility_scope,
                        visibility_constraints_json, capture_policy, speaker_person_id,
                        raw_content, provenance, is_efference_copy, retention_class, event_timestamp
                    ) VALUES (?, ?, 'dm:alice', 'private:alice', '["private:alice"]',
                              'normal', NULL, ?, 'self_output', 1, 'derived', ?)
                    """,
                    (cid, trace_id, f"Copy {idx} {canary}", ts_iso),
                )
                await conn.execute(
                    "INSERT INTO short_term_events_fts VALUES (?, 'dm:alice', 'private:alice', ?)",
                    (cid, f"Copy {idx} {canary}"),
                )
                await conn.execute(
                    """
                    INSERT INTO derivation_edges (
                        parent_id, parent_kind, child_id, child_kind, created_at
                    ) VALUES (?, 'short_term_event', ?, 'short_term_event', ?)
                    """,
                    (root_id, cid, ts_iso),
                )

        # Cancel efference linked ONLY via short_term_events.goal_id (NO derivation edge from root!)
        # Plus a 2nd-hop efference derived from that cancel efference (requires fixed-point iteration!)
        cancel_ev_id = "cancel_efference_via_goal_id"
        cancel_child_id = "cancel_efference_child_hop2"
        await store.append_short_term_event(
            event_id=cancel_ev_id,
            trace_id=trace_id,
            goal_id=str(goal.goal_id),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id=None,
            raw_content=f"Cancelled goal about {canary}",
            provenance="self_output",
            is_efference_copy=True,
            event_timestamp=now + timedelta(seconds=2),
        )
        await store.append_short_term_event(
            event_id=cancel_child_id,
            trace_id=trace_id,
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id=None,
            raw_content=f"Follow-up on {canary}",
            provenance="self_output",
            is_efference_copy=True,
            event_timestamp=now + timedelta(seconds=3),
        )
        await store.add_derivation_edge(
            parent_id=cancel_ev_id,
            parent_kind="short_term_event",
            child_id=cancel_child_id,
            child_kind="short_term_event",
        )

        # Unrelated commitment whose ONLY overlap with root_id is prompt exposure (trace_context_events)
        unrelated_ev_id = str(uuid4())
        unrelated_goal = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            summary="Bob unrelated surviving goal",
            status="active",
            goal_version=1,
            created_at=now,
            updated_at=now,
        )
        assert await store.upsert_goal_cas(unrelated_goal, expected_version=None)
        await store.append_short_term_event(
            event_id=unrelated_ev_id,
            trace_id=str(uuid4()),
            goal_id=str(unrelated_goal.goal_id),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Bob unrelated message",
            provenance="user_stated",
            event_timestamp=now + timedelta(seconds=4),
        )
        await store.record_trace(
            trace_id=uuid4(),
            event_id=unrelated_ev_id,
            stage="executive_plan",
            payload={"quoted_window": canary},
            context_event_ids=[root_id, unrelated_ev_id],
        )

        report = await privacy.purge_events([root_id], now=now + timedelta(seconds=5))
        # root + 560 derived + cancel_ev_id + cancel_child_id = 563 STM rows
        assert report.stm_purged == 563
        assert report.fts_deleted == 563
        assert report.goals_purged == 1
        assert report.traces_purged == 1
        assert report.edges_deleted >= 562
        assert report.wal_truncated is True
        assert report.incomplete_checkpoint is False

        # Zero lingering edges referencing root_id, goal, cancel_ev_id, or any derived_id
        async with store.read_conn.execute("SELECT COUNT(*) FROM derivation_edges") as cur:
            assert (await cur.fetchone())[0] == 0

        # Unrelated Bob goal & event SURVIVED (trace_context_events did NOT cascade to them!)
        assert await store.get_goal(unrelated_goal.goal_id) is not None
        assert await store.get_short_term_event(unrelated_ev_id) is not None

        # Verify incomplete_checkpoint flag when WAL truncation fails
        async def _busy_wal(*, max_attempts: int = 3) -> bool:
            _ = max_attempts
            return False

        monkeypatch.setattr(store, "checkpoint_wal_truncate", _busy_wal)
        ev_extra = str(uuid4())
        await store.append_short_term_event(
            event_id=ev_extra,
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content="ephemeral check",
            provenance="user_stated",
            event_timestamp=now + timedelta(seconds=6),
        )
        rep_incomplete = await privacy.purge_events([ev_extra], now=now + timedelta(seconds=7))
        assert rep_incomplete.wal_truncated is False
        assert rep_incomplete.incomplete_checkpoint is True

    # Byte-level canary check on .db and .db-wal after close
    assert canary.encode() not in db_path.read_bytes()
    wal_path = Path(f"{db_path}-wal")
    if wal_path.exists():
        assert canary.encode() not in wal_path.read_bytes()


# ---------------------------------------------------------------------------
# 6. Explicit Forget Root Authorization (CRITICAL-1 / A2)
# ---------------------------------------------------------------------------


async def test_authorize_forget_roots_no_transitive_hijack(tmp_path: Path) -> None:
    now = utc_now()
    async with SqliteCognitiveStore(tmp_path / "auth_roots.db") as store:
        privacy = PrivacyManager(store)

        e_charlie = str(uuid4())
        e_alice = str(uuid4())
        e_bob = str(uuid4())
        e_eff_mixed = str(uuid4())
        e_eff_bob = str(uuid4())
        e_eff_hop1 = str(uuid4())
        e_eff_hop2 = str(uuid4())

        for eid, speaker, is_eff in (
            (e_charlie, "charlie", False),
            (e_alice, "alice", False),
            (e_bob, "bob", False),
            (e_eff_mixed, None, True),
            (e_eff_bob, None, True),
            (e_eff_hop1, None, True),
            (e_eff_hop2, None, True),
        ):
            await store.append_short_term_event(
                event_id=eid,
                trace_id=str(uuid4()),
                stream_id="room:living_room",
                visibility_scope="household",
                speaker_person_id=speaker,
                raw_content=f"msg {eid}",
                provenance="self_output" if is_eff else "user_stated",
                is_efference_copy=is_eff,
                event_timestamp=now,
            )

        g_alice = GoalRecord(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice goal",
            status="active",
            goal_version=1,
            created_at=now,
            updated_at=now,
        )
        assert await store.upsert_goal_cas(g_alice, expected_version=None)
        r_alice = StoredReminder(
            reminder_id="rem_alice_1",
            goal_id=str(g_alice.goal_id),
            source_event_id=e_charlie,  # even if source_event_id linked, owner is alice!
            owner_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
            text="Alice reminder",
            due_at_utc=None,
            due_at_label="later",
            status="pending",
            created_at=to_utc_iso(now),
        )
        assert await store.upsert_reminder(r_alice) is True
        w_alice = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            description="Alice watch",
        )
        assert await store.upsert_watch_item(w_alice) is True

        # Edges: transitive link e_charlie -> g_alice -> r_alice; mixed efference; multi-hop efference
        await store.add_derivation_edge(
            parent_id=e_charlie, parent_kind="short_term_event", child_id=str(g_alice.goal_id), child_kind="goal"
        )
        await store.add_derivation_edge(
            parent_id=str(g_alice.goal_id), parent_kind="goal", child_id=r_alice.reminder_id, child_kind="reminder"
        )
        await store.add_derivation_edge(
            parent_id=e_charlie, parent_kind="short_term_event", child_id=e_eff_mixed, child_kind="short_term_event"
        )
        await store.add_derivation_edge(
            parent_id=e_alice, parent_kind="short_term_event", child_id=e_eff_mixed, child_kind="short_term_event"
        )
        await store.add_derivation_edge(
            parent_id=e_bob, parent_kind="short_term_event", child_id=e_eff_bob, child_kind="short_term_event"
        )
        await store.add_derivation_edge(
            parent_id=e_charlie, parent_kind="short_term_event", child_id=e_eff_hop1, child_kind="short_term_event"
        )
        await store.add_derivation_edge(
            parent_id=e_eff_hop1, parent_kind="short_term_event", child_id=e_eff_hop2, child_kind="short_term_event"
        )

        # Guest Charlie CANNOT authorize Alice's goal/reminder/watch, mixed efference, or 2-hop efference!
        all_roots = [
            str(g_alice.goal_id),
            r_alice.reminder_id,
            str(w_alice.watch_id),
            e_alice,
            e_eff_mixed,
            e_eff_bob,
            e_eff_hop2,
            e_charlie,
        ]
        charlie_auth = await privacy.authorize_forget_roots(
            all_roots,
            actor_person_id="charlie",
            actor_permission=PermissionTier.GUEST,
        )
        assert charlie_auth == [e_charlie]

        # Bob CAN authorize his own 1-hop exclusive efference copy, NOT mixed or Alice's goal
        bob_auth = await privacy.authorize_forget_roots(
            [e_eff_bob, e_eff_mixed, str(g_alice.goal_id)],
            actor_person_id="bob",
            actor_permission=PermissionTier.HOUSEHOLD,
        )
        assert bob_auth == [e_eff_bob]

        # Low-confidence actor gets []
        assert (
            await privacy.authorize_forget_roots(
                [e_charlie],
                actor_person_id="charlie",
                actor_permission=PermissionTier.GUEST,
                actor_confidence=0.65,
            )
            == []
        )

        # Verified OWNER can authorize any root
        owner_auth = await privacy.authorize_forget_roots(
            all_roots,
            actor_person_id="alice",
            actor_permission=PermissionTier.OWNER,
            actor_confidence=1.0,
        )
        assert owner_auth == all_roots


# ---------------------------------------------------------------------------
# 7. Decision 1: Retention Sweep, Content-Free Source Anchors & Guest Caps
# ---------------------------------------------------------------------------


async def test_decision1_retention_sweep_anchors_forget_and_guest_caps(tmp_path: Path) -> None:
    db_path = tmp_path / "decision1.db"
    sec_cfg = load_config("config").security
    t0 = utc_now() - timedelta(days=400)

    # Verify strict source-event-time anchor math & opt-in toggle
    assert compute_ltm_retention_expiry(t0, PermissionTier.OWNER, security_cfg=sec_cfg) is None
    assert (
        compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD, security_cfg=sec_cfg)
        == t0 + timedelta(days=365)
    )
    assert (
        compute_ltm_retention_expiry(t0, PermissionTier.GUEST, security_cfg=sec_cfg)
        == t0 + timedelta(days=7)
    )
    assert (
        compute_ltm_retention_expiry(t0, PermissionTier.UNTRUSTED, security_cfg=sec_cfg)
        == t0 + timedelta(days=1)
    )
    opt_in_cfg = sec_cfg.model_copy(update={"household_ltm_indefinite_opt_in": True})
    assert (
        compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD, security_cfg=opt_in_cfg) is None
    )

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

        # --- Subtest A: Household 100d sweep -> STM expires, LTM survives + source_anchor ---
        e_bob_1 = "ev_bob_allergy_1"
        e_bob_2 = "ev_bob_trip_2"
        raw_canary_1 = "RAW_BOB_ALLERGY_CANARY_111"
        ltm_canary_1 = "SHELLFISH_ALLERGY_CANARY_111"
        ltm_canary_2 = "KYOTO_TRIP_EPISODE_CANARY_222"

        await store.append_short_term_event(
            event_id=e_bob_1,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content=f"I am allergic to shellfish ({raw_canary_1})",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        await store.record_trace(
            trace_id=uuid4(),
            event_id=e_bob_1,
            stage="stage2_full_parse",
            payload={"raw": raw_canary_1},
        )
        await store.upsert_belief_assertion(
            assertion_id="b_bob_allergy",
            subject_key="bob",
            predicate="allergy",
            object_value=ltm_canary_1,
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD),
            source_event_time=t0,
            source_event_ids=(e_bob_1,),
        )

        await store.append_short_term_event(
            event_id=e_bob_2,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Planning Kyoto trip in spring",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        await store.upsert_ltm_episode(
            episode_summary_id="ep_bob_trip",
            stream_id="room:living_room",
            visibility_scope="household",
            participant_ids=("bob",),
            summary_text=f"Bob discussed {ltm_canary_2}",
            retention_class="approved_ltm",
            content_expires_at=privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD),
            episode_start=t0,
            episode_end=t0 + timedelta(minutes=5),
            created_at=t0 + timedelta(days=5),  # consolidated later — expiry MUST still be t0+365d!
            source_event_ids=(e_bob_2,),
        )

        # --- Subtest B: Guest LTM linked to Owner + Guest efference copy ---
        e_charlie = "ev_charlie_guest_1"
        e_alice = "ev_alice_owner_1"
        e_eff_charlie = "ev_eff_charlie_1"
        await store.append_short_term_event(
            event_id=e_charlie,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="stream:room:living_room",
            speaker_person_id="charlie",
            raw_content="Guest Charlie likes jazz",
            provenance="external_untrusted",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=7),
        )
        await store.append_short_term_event(
            event_id=e_alice,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Owner Alice indefinite note",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=None,
        )
        # Guest efference copy (even without explicit retention_expires_at, MUST expire at Day 7!)
        await store.append_short_term_event(
            event_id=e_eff_charlie,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="stream:room:living_room",
            speaker_person_id=None,
            raw_content="Nice to hear you like jazz, Charlie!",
            provenance="self_output",
            is_efference_copy=True,
            event_timestamp=t0 + timedelta(seconds=1),
            retention_expires_at=None,
        )
        await store.add_derivation_edge(
            parent_id=e_charlie,
            parent_kind="short_term_event",
            child_id=e_eff_charlie,
            child_kind="short_term_event",
        )
        # Mixed Guest + Owner LTM with content_expires_at=None & private:alice scope -> STILL capped at 7d!
        await store.upsert_belief_assertion(
            assertion_id="b_guest_owner_mixed",
            subject_key="charlie",
            predicate="music",
            object_value="jazz_guest_mixed",
            visibility_scope="private:alice",
            retention_class="approved_ltm",
            content_expires_at=None,
            source_event_time=t0,
            source_event_ids=(e_charlie, e_alice),
        )

        # === Step 1: Day 8 sweep -> Guest STM, Guest efference, AND Guest-linked LTM all expire ===
        rep_day8 = await privacy.sweep_expired_retention(now=t0 + timedelta(days=8))
        assert rep_day8.stm_purged == 2  # e_charlie + e_eff_charlie!
        assert rep_day8.beliefs_purged == 1  # b_guest_owner_mixed capped at 7d even though linked to Alice!
        assert await store.get_short_term_event(e_charlie) is None
        assert await store.get_short_term_event(e_eff_charlie) is None
        assert await store.get_short_term_event(e_alice) is not None
        assert await store.get_source_anchor(e_charlie) is None
        assert all(
            b.assertion_id != "b_guest_owner_mixed"
            for b in await store.list_belief_assertions(include_expired=True)
        )

        # === Step 2: Day 100 sweep -> Bob's raw STM expires, approved_ltm survives + source_anchors ===
        t100 = t0 + timedelta(days=100)
        rep_day100 = await privacy.sweep_expired_retention(now=t100)
        assert rep_day100.stm_purged == 2  # e_bob_1 + e_bob_2
        assert rep_day100.beliefs_purged == 0
        assert rep_day100.episodes_purged == 0
        assert await store.get_short_term_event(e_bob_1) is None
        assert await store.get_short_term_event(e_bob_2) is None
        assert (
            await store.search_stm_fts(
                query=raw_canary_1, allowed_visibility_scopes=("household",)
            )
            == []
        )

        # Surviving LTM & content-free source anchors exist!
        beliefs_100 = await store.list_belief_assertions(
            allowed_visibility_scopes=("household",), now=t100
        )
        assert [b.assertion_id for b in beliefs_100] == ["b_bob_allergy"]
        episodes_100 = await store.list_ltm_episodes(
            allowed_visibility_scopes=("household",), now=t100
        )
        assert [e.episode_summary_id for e in episodes_100] == ["ep_bob_trip"]

        anchor_1 = await store.get_source_anchor(e_bob_1)
        anchor_2 = await store.get_source_anchor(e_bob_2)
        assert anchor_1 is not None and anchor_2 is not None
        assert anchor_1 == SourceAnchor(
            source_id=e_bob_1,
            author_person_id="bob",
            visibility_scope="household",
            retention_class="approved_ltm",
            created_at=to_utc_iso(t0),
            content_expires_at=to_utc_iso(t0 + timedelta(days=365)),
        )
        assert len(await store.find_source_anchors_by_author("bob")) == 2

        # === Step 3: Day 150 explicit forget via source_anchor ===
        # Guest Charlie cannot resolve/authorize Bob's anchor!
        assert (
            await privacy.resolve_forget_targets(
                queries=[ltm_canary_1],
                actor_person_id="charlie",
                actor_permission=PermissionTier.GUEST,
                allowed_visibility_scopes=("household",),
            )
            == []
        )
        # Bob resolves his own surviving belief back to anchor e_bob_1 and purges it cleanly!
        bob_roots = await privacy.resolve_forget_targets(
            queries=[ltm_canary_1],
            actor_person_id="bob",
            actor_permission=PermissionTier.HOUSEHOLD,
            allowed_visibility_scopes=("household",),
        )
        assert bob_roots == [e_bob_1]
        t150 = t0 + timedelta(days=150)
        rep_forget = await privacy.purge_events(bob_roots, now=t150)
        assert rep_forget.beliefs_purged == 1
        assert rep_forget.anchors_removed == 1
        assert await store.get_source_anchor(e_bob_1) is None
        assert await store.list_belief_assertions(include_expired=True) == []
        # Bob's second episode & anchor still survive!
        assert await store.get_source_anchor(e_bob_2) is not None
        assert (
            len(await store.list_ltm_episodes(allowed_visibility_scopes=("household",), now=t150))
            == 1
        )

        # === Step 4: Day 366 sweep -> Household LTM expires & orphan anchor GC'd! ===
        rep_day366 = await privacy.sweep_expired_retention(now=t0 + timedelta(days=366))
        assert rep_day366.episodes_purged == 1
        assert rep_day366.anchors_removed == 1
        assert await store.list_ltm_episodes(include_expired=True) == []
        assert await store.get_source_anchor(e_bob_2) is None
        assert await store.find_source_anchors_by_author("bob") == []
        assert await store.gc_orphan_source_anchors() == 0

    # Raw DB bytes check: zero raw or forgotten LTM canaries remain
    raw_bytes = db_path.read_bytes()
    assert raw_canary_1.encode() not in raw_bytes
    assert ltm_canary_1.encode() not in raw_bytes
    assert ltm_canary_2.encode() not in raw_bytes


# ---------------------------------------------------------------------------
# 8. Reminder Delivery Lifecycle (HIGH-6 / P8)
# ---------------------------------------------------------------------------


async def test_reminder_delivery_lifecycle_claim_deliver_recover_and_fence(
    tmp_path: Path,
) -> None:
    now = utc_now()
    now_iso = to_utc_iso(now)

    async with SqliteCognitiveStore(tmp_path / "reminders.db") as store:
        privacy = PrivacyManager(store)
        ev_src = str(uuid4())
        await store.append_short_term_event(
            event_id=ev_src,
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content="Remind me at 6",
            provenance="user_stated",
            event_timestamp=now,
        )

        def _rem(rid: str, *, src: str | None = None) -> StoredReminder:
            return StoredReminder(
                reminder_id=rid,
                goal_id=None,
                source_event_id=src,
                owner_person_id="alice",
                stream_id="dm:alice",
                visibility_scope="private:alice",
                text=f"Reminder {rid}",
                due_at_utc=now_iso,
                due_at_label="now",
                status=ReminderDeliveryState.PENDING.value,
                created_at=now_iso,
            )

        for rid, src in (("r1", None), ("r2", None), ("r3", None), ("r_fenced", ev_src)):
            assert await store.upsert_reminder(_rem(rid, src=src)) is True

        # Claim r1: pending -> due + delivery_id generated; second claim rejected
        claimed_r1 = await store.claim_reminder_due("r1", now=now)
        assert claimed_r1 is not None
        assert claimed_r1.status == ReminderDeliveryState.DUE.value
        assert claimed_r1.delivery_id is not None
        assert await store.claim_reminder_due("r1", now=now) is None

        # Due reminder appears in recovery list
        due_list = await store.list_due_reminders_for_recovery()
        assert [r.reminder_id for r in due_list] == ["r1"]

        # Transition due -> outcome_unknown, verify non-due cannot transition back via outcome
        assert (
            await store.mark_reminder_delivery_outcome(
                "r1", ReminderDeliveryState.OUTCOME_UNKNOWN, now=now
            )
            is True
        )
        assert (
            await store.mark_reminder_delivery_outcome(
                "r1", ReminderDeliveryState.PENDING, now=now
            )
            is False
        )
        assert await store.list_due_reminders_for_recovery() == []

        # Claim r2 -> defer back to pending cleanly -> re-claim -> cancel -> terminal cannot revive!
        assert await store.claim_reminder_due("r2", now=now) is not None
        assert (
            await store.mark_reminder_delivery_outcome("r2", ReminderDeliveryState.PENDING, now=now)
            is True
        )
        assert await store.claim_reminder_due("r2", now=now) is not None
        assert (
            await store.mark_reminder_delivery_outcome(
                "r2", ReminderDeliveryState.CANCELLED, now=now
            )
            is True
        )
        assert await store.update_reminder_status("r2", "pending") is False
        assert await store.upsert_reminder(_rem("r2")) is False
        assert await store.claim_reminder_due("r2", now=now) is None
        assert await store.mark_reminder_delivered("r2") is False

        # Claim r3 -> mismatched delivery_id rejected -> exact delivery_id succeeds
        claimed_r3 = await store.claim_reminder_due("r3", now=now)
        assert claimed_r3 is not None and claimed_r3.delivery_id is not None
        assert await store.mark_reminder_delivered("r3", delivery_id="wrong-id", ack_at=now) is False
        assert (
            await store.mark_reminder_delivered(
                "r3", delivery_id=claimed_r3.delivery_id, ack_at=now + timedelta(seconds=1)
            )
            is True
        )
        delivered_r3 = await store.get_reminder("r3")
        assert delivered_r3 is not None
        assert delivered_r3.status == ReminderDeliveryState.DELIVERED.value
        assert delivered_r3.delivery_ack_at == to_utc_iso(now + timedelta(seconds=1))
        # Delivered reminder cannot transition via delivery outcome
        assert (
            await store.mark_reminder_delivery_outcome("r3", ReminderDeliveryState.FAILED) is False
        )

        # Fenced source_event_id blocks claim_reminder_due, mark_reminder_delivered, and status update!
        privacy.add_to_purge_fence({ev_src})
        assert await store.claim_reminder_due("r_fenced", now=now) is None
        assert await store.mark_reminder_delivered("r_fenced", ack_at=now) is False
        assert await store.update_reminder_status("r_fenced", "due") is False


# ---------------------------------------------------------------------------
# 9. WatchItem Labels, StreamSituation Revisions & Visibility Conjunctions
# ---------------------------------------------------------------------------


async def test_watch_item_label_situation_revision_and_conjunction_visibility(
    tmp_path: Path,
) -> None:
    now = utc_now()
    async with SqliteCognitiveStore(tmp_path / "labels_rev.db") as store:
        # WatchItem round-trips created_at + InformationLabel; tombstone wipes label_json
        label = InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            context_tainted=False,
            retention_class="derived",
            source_ids=("ev_1",),
        )
        watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="Private watch with label",
            match_hints=("paper",),
            created_at=now,
            label=label,
        )
        assert await store.upsert_watch_item(watch) is True
        loaded = await store.list_watch_items()
        assert len(loaded) == 1
        assert loaded[0].created_at == now
        assert loaded[0].label == label

        await store.tombstone_watch_item(watch.watch_id, now=now + timedelta(seconds=1))
        assert await store.list_watch_items() == []
        async with store.read_conn.execute(
            "SELECT label_json, tombstoned_at FROM watch_items WHERE watch_id = ?",
            (str(watch.watch_id),),
        ) as cur:
            wrow = await cur.fetchone()
            assert wrow is not None and wrow[0] is None and wrow[1] is not None

        # StreamSituation audience_revision persists monotonically (never regresses 3 -> 2)
        sit_v3 = SituationalState(
            stream_id="room:kitchen",
            capture_policy=CapturePolicy.NORMAL,
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
            audience_revision=3,
            updated_at=now,
        )
        await store.upsert_stream_situation(sit_v3)
        await store.upsert_stream_situation(sit_v3.model_copy(update={"audience_revision": 2}))
        restored_sits = await store.list_stream_situations()
        assert len(restored_sits) == 1 and restored_sits[0].audience_revision == 3

        # Visibility conjunction enforcement: ("household", "private:alice") requires BOTH scopes!
        await store.append_short_term_event(
            event_id="ev_conj_1",
            trace_id=str(uuid4()),
            stream_id="room:kitchen",
            visibility_scope="household",
            visibility_constraints=("household", "private:alice"),
            speaker_person_id="alice",
            raw_content="conjunction secret mango",
            provenance="user_stated",
            event_timestamp=now,
        )
        assert (
            await store.search_stm_fts(
                query="mango", allowed_visibility_scopes=("public", "household")
            )
            == []
        )
        assert (
            await store.recent_stm_events(
                stream_id="room:kitchen", allowed_visibility_scopes=("public", "household")
            )
            == []
        )
        hits_both = await store.search_stm_fts(
            query="mango", allowed_visibility_scopes=("public", "household", "private:alice")
        )
        assert len(hits_both) == 1
        assert hits_both[0].visibility_constraints == ("household", "private:alice")
