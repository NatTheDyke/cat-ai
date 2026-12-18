"""Phase 1 tests for PrivacyManager cascading purge, NO_STORE, retention, and crash recovery."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from uuid import uuid4

from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas import (
    ActionState,
    CapturePolicy,
    DirectToolCallSpec,
    ObservedEntityState,
    PermissionTier,
    PreApprovedAction,
    WatchItem,
    utc_now,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager


async def test_cascading_purge_across_all_derived_tables_and_purge_fence(tmp_path: Path) -> None:
    db_path = tmp_path / "privacy.db"
    now = utc_now()
    secret_event_id = str(uuid4())
    trace_id = uuid4()

    async with SqliteCognitiveStore(db_path) as store:
        ws = WorldStateManager(store)
        agenda = AttentionAgendaManager(store)
        goals = GoalManager(store)
        actions = ActionLedger(store)
        privacy = PrivacyManager(
            store,
            on_ram_evict=lambda ids: (ws.evict_ids(ids), agenda.evict_ids(ids), goals.evict_ids(ids)),
        )
        output = OutputCoordinator(store=store, world_state=ws, privacy=privacy)

        # 1. Store raw secret event + RAM turn
        ws.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        ws.record_turn(
            WindowTurn(
                event_id=secret_event_id,
                stream_id="dm:alice",
                speaker_person_id="alice",
                speaker_label="Alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                content="My secret vault passphrase is blue-giraffe-99.",
                is_efference_copy=False,
                timestamp=now,
            )
        )
        await store.append_short_term_event(
            event_id=secret_event_id,
            trace_id=str(trace_id),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content="My secret vault passphrase is blue-giraffe-99.",
            provenance="user_stated",
            event_timestamp=now,
        )
        await store.record_trace(
            trace_id=trace_id,
            event_id=secret_event_id,
            stage="stage2_full_parse",
            payload={"raw": "blue-giraffe-99"},
        )
        # Downstream trace recorded for a DIFFERENT event that quoted secret_event_id in its 8-turn window
        later_event_id = str(uuid4())
        await store.record_trace(
            trace_id=trace_id,
            event_id=later_event_id,
            stage="stage1_micro_gate",
            payload={"window": "My secret vault passphrase is blue-giraffe-99."},
            context_event_ids=[secret_event_id, later_event_id],
        )

        # 2. Create derived Goal, Action, PendingConfirmation, WatchItem, and Efference Copy
        goal = await goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary="Remember blue-giraffe-99",
            source_event_id=secret_event_id,
            now=now,
        )
        act = await actions.propose(
            goal_id=goal.goal_id,
            goal_version=1,
            call=DirectToolCallSpec(
                toolset="personal",
                tool_name="personal.create_reminder",
                arguments={"text": "blue-giraffe-99"},
            ),
            source_event_id=secret_event_id,
            now=now,
        )
        await goals.register_confirmation(
            action=act,
            stream_id="dm:alice",
            action_summary="Confirm blue-giraffe-99",
            required_approver_ids=("alice",),
            reason="test",
            ttl_sec=120,
            source_event_id=secret_event_id,
            now=now,
        )
        await agenda.add_watch_item(
            WatchItem(
                source_goal_id=goal.goal_id,
                source_event_id=uuid4() if False else None,
                owner_person_id="alice",
                visibility_scope="private:alice",
                description="Watch for blue-giraffe-99",
            )
        )
        # Also link a watch item directly via source_event_id
        from uuid import UUID

        await agenda.add_watch_item(
            WatchItem(
                source_goal_id=goal.goal_id,
                source_event_id=UUID(secret_event_id),
                owner_person_id="alice",
                visibility_scope="private:alice",
                description="Derived watch for blue-giraffe-99",
            )
        )
        await output.emit(
            trace_id=trace_id,
            goal_id=goal.goal_id,
            target_stream_id="dm:alice",
            text="Got it, I heard blue-giraffe-99.",
            source_event_ids=[secret_event_id],
            visibility_scope="private:alice",
        )

        # Verify searchable before purge
        hits_before = await store.search_stm_fts(
            query="giraffe", allowed_visibility_scopes=("private:alice",)
        )
        assert len(hits_before) == 2  # original + efference copy!

        # 3. Execute atomic cascading purge
        report = await privacy.purge_events([secret_event_id], now=now + timedelta(seconds=5))
        assert report.stm_purged == 2  # BOTH raw event AND efference copy purged!
        assert report.fts_deleted == 2
        assert report.goals_purged == 1
        assert report.actions_purged == 1
        assert report.confirmations_deleted == 1
        assert report.watch_items_purged == 2  # BOTH goal-linked AND event-linked watch items purged!
        assert report.traces_purged == 2  # BOTH direct trace AND downstream window trace purged!
        assert report.wal_truncated is True

        # Zero FTS5 hits, zero active traces, zero RAM turns, zero pending confirmations, zero watch items
        hits_after = await store.search_stm_fts(
            query="giraffe", allowed_visibility_scopes=("private:alice",)
        )
        assert hits_after == []
        assert await store.list_traces_by_trace_id(trace_id) == []
        assert ws.get_recent_turns("dm:alice") == ()
        assert goals.pending_confirmations_for_stream("dm:alice") == ()
        assert agenda.active_agenda().items == ()

        # 4. Purge Fence blocks late output referencing the forgotten source event
        blocked_emit = await output.emit(
            trace_id=trace_id,
            goal_id=goal.goal_id,
            target_stream_id="dm:alice",
            text="Late leak of blue-giraffe-99",
            source_event_ids=[secret_event_id],
            visibility_scope="private:alice",
        )
        assert blocked_emit is None


async def test_no_store_and_retention_expiry(tmp_path: Path) -> None:
    db_path = tmp_path / "retention.db"
    now = utc_now()
    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store)

        # NO_STORE writes nothing
        written = await store.append_short_term_event(
            event_id=str(uuid4()),
            trace_id=str(uuid4()),
            stream_id="room:private",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="off the record secret",
            provenance="user_stated",
            event_timestamp=now,
            capture_policy=CapturePolicy.NO_STORE,
        )
        assert written is False
        assert await store.search_stm_fts(query="record", allowed_visibility_scopes=("household",)) == []

        # Expired guest event gets swept cleanly
        expired_id = str(uuid4())
        await store.append_short_term_event(
            event_id=expired_id,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="charlie",
            raw_content="temporary guest chatter",
            provenance="external_untrusted",
            event_timestamp=now - timedelta(days=10),
            retention_expires_at=now - timedelta(days=3),
        )
        rep = await privacy.sweep_expired_retention(now=now)
        assert rep.stm_purged == 1
        assert await store.search_stm_fts(query="chatter", allowed_visibility_scopes=("household",)) == []


async def test_crash_and_restart_state_recovery(tmp_path: Path) -> None:
    """Closing and reopening CognitiveEngine recovers GOALS, PENDING_CONFIRMATIONS, WATCH_ITEMS, OBSERVED_ENTITIES."""
    db_path = tmp_path / "restart.db"
    now = utc_now()

    async with CognitiveEngine(db_path=db_path) as eng1:
        eng1.configure_stream("room:living_room", audience_mode="partial_unknown")
        goal = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Survive restart goal",
            preapproved_actions=(
                PreApprovedAction(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    target_resource="home.thermostat:living_room",
                    arguments={"room": "living_room", "target_f": 70},
                    authorized_by_person_id="alice",
                    authorized_at=now,
                ),
            ),
            now=now,
        )
        act = await eng1.actions.propose(
            goal_id=goal.goal_id,
            goal_version=1,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                target_resource="home.lock:front",
                arguments={"door": "front"},
            ),
            now=now,
        )
        await eng1.actions.transition(act, ActionState.OUTCOME_UNKNOWN, receipt_summary="timeout")
        conf = await eng1.goals.register_confirmation(
            action=act,
            stream_id="room:living_room",
            action_summary="Unlock front door",
            required_approver_ids=("alice",),
            reason="high_risk_write",
            ttl_sec=120,
            now=now,
        )
        watch = await eng1.agenda.add_watch_item(
            WatchItem(
                source_goal_id=goal.goal_id,
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Wednesday paper deadline",
                match_hints=("wednesday", "evening"),
                cooldown_sec=300,
                fired_at=now,
            )
        )
        await eng1.world_state.update_observed_entity(
            "room:living_room",
            ObservedEntityState(
                entity_id="home.thermostat:living_room",
                state={"temp_f": 66, "target_f": 70, "mode": "heat"},
                source="home_mcp",
                observed_at=now,
            ),
        )
        saved_goal_id = goal.goal_id
        saved_conf_id = conf.confirmation_id
        saved_watch_id = watch.watch_id

    # Simulate fresh process boot against the SAME SQLite file
    async with CognitiveEngine(db_path=db_path) as eng2:
        restored_goal = eng2.goals.get_goal(saved_goal_id)
        assert restored_goal is not None
        assert restored_goal.summary == "Survive restart goal"
        assert len(restored_goal.preapproved_actions) == 1
        assert restored_goal.preapproved_actions[0].arguments["target_f"] == 70

        restored_confs = eng2.goals.pending_confirmations_for_stream("room:living_room", now=now)
        assert len(restored_confs) == 1
        assert restored_confs[0].confirmation_id == saved_conf_id

        # WatchItem restored WITH its fired_at cooldown intact!
        assert len(eng2.agenda.active_agenda(now=now + timedelta(seconds=10)).items) == 0
        after_cooldown = eng2.agenda.active_agenda(now=now + timedelta(seconds=310))
        assert len(after_cooldown.items) == 1
        assert after_cooldown.items[0].watch_id == saved_watch_id

        restored_sit = eng2.world_state.get_situation("room:living_room")
        assert "home.thermostat:living_room" in restored_sit.observed_entities
        assert restored_sit.observed_entities["home.thermostat:living_room"].state["target_f"] == 70
