"""
v2.3 Wave 1B deterministic verification suite for:
- A3 CAS GoalManager mutations & M5 freeze/cancel TOCTOU protection (`goals.py`)
- Atomic BEGIN IMMEDIATE ActionLedger claims, Decision-2 completion & hardened transitions (`actions.py`)
- MCPRegistry dispatch linearization, live permission/goal revalidation, Durable Side-Effect Gate,
  bounded PreApprovedAction grants, and at-most-once confirmation consumption (`registry.py`)
- PersonalMcpServer linear-time bounded time parser & `pending -> due -> delivered` lifecycle
  with fence checks and restart recovery (`personal.py`).

Uses deterministic `asyncio.Event` barriers for all concurrency & race scenarios (zero flaky sleeps).
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import load_config
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.mcp.builtin_servers.personal import (
    MAX_REMINDER_TIME_LEN,
    PersonalMcpServer,
    _parse_relative_duration_seconds,
    parse_reminder_time,
)
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
    PermissionTier,
    PolicyDecision,
    ReminderDeliveryState,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import DirectToolCallSpec, PreApprovedAction
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.policy import SecurityPolicyEngine
from cat_ai.state.world_state import WorldStateManager


class _CountingHomeServer(VirtualHomeMcpServer):
    """VirtualHomeMcpServer spy with optional deterministic asyncio.Event barriers."""

    def __init__(self) -> None:
        super().__init__()
        self.invocations: list[tuple[str, dict[str, Any]]] = []
        self.entered_event: asyncio.Event | None = None
        self.release_event: asyncio.Event | None = None

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], tuple[str, dict[str, Any]] | None]:
        self.invocations.append((tool_name, dict(arguments)))
        if self.entered_event is not None:
            self.entered_event.set()
        if self.release_event is not None:
            await self.release_event.wait()
        return await super().invoke(tool_name, arguments)


async def _seed_persons(store: SqliteCognitiveStore) -> None:
    await store.upsert_person(
        person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER
    )
    await store.upsert_person(
        person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD
    )
    await store.upsert_person(
        person_id="charlie", display_name="Charlie", permission_tier=PermissionTier.GUEST
    )


async def _build_stack(
    db_path: Path,
    *,
    can_deliver: Any = None,
) -> tuple[
    SqliteCognitiveStore,
    PrivacyManager,
    SecurityPolicyEngine,
    WorldStateManager,
    GoalManager,
    ActionLedger,
    EventBus,
    PersonalMcpServer,
    _CountingHomeServer,
    MCPRegistry,
]:
    cfg = load_config("config")
    store = SqliteCognitiveStore(db_path)
    await store.open()
    await _seed_persons(store)
    bus = EventBus()
    policy = SecurityPolicyEngine(cfg.security)
    world_state = WorldStateManager(store)
    goals = GoalManager(store)
    actions = ActionLedger(store)
    personal = PersonalMcpServer(bus, store=store, can_deliver=can_deliver)
    home = _CountingHomeServer()
    registry = MCPRegistry(
        store=store,
        policy=policy,
        goals=goals,
        actions=actions,
        world_state=world_state,
        personal_server=personal,
        home_server=home,
    )

    def _evict(ids: set[str]) -> None:
        goals.evict_ids(ids)
        actions.evict_ids(ids)
        personal.evict_ids(ids)
        world_state.evict_ids(ids)

    privacy = PrivacyManager(store, security_cfg=cfg.security, on_ram_evict=_evict)
    world_state.configure_stream("room:living_room", audience_mode="partial_unknown")
    return store, privacy, policy, world_state, goals, actions, bus, personal, home, registry


# ---------------------------------------------------------------------------
# ADD-1 & P6: Stale cancelled goal, cancel between propose & claim,
# permission revocation before claim, M5 freeze/cancel race, hardened transition
# ---------------------------------------------------------------------------


async def test_add1_p6_stale_cancelled_goal_and_cancel_between_propose_and_claim(
    tmp_path: Path,
) -> None:
    (
        store,
        _privacy,
        _policy,
        _ws,
        goals,
        actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(tmp_path / "p6_cancel.db")
    try:
        now = utc_now()
        # 1. Stale cancelled GoalRecord passed to execute_call -> 0 invocations!
        goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Heat living room",
            now=now,
        )
        stale_snapshot = goal  # Still has status="active", goal_version=1
        cancelled = await goals.cancel_goal(goal.goal_id, actions=actions, now=now)
        assert cancelled is not None
        assert cancelled.status == "cancelled"
        assert cancelled.goal_version == 2

        outcome_stale = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 72},
            ),
            goal=stale_snapshot,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert outcome_stale.decision == PolicyDecision.DENY
        assert "goal_inactive:cancelled" in outcome_stale.reason
        assert home.invocations == []
        assert home.thermostats["living_room"]["target_f"] == 68

        # 2. Cancel between propose() and claim_for_execution() using deterministic Event barrier -> 0 invocations!
        goal2 = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Toggle kitchen light",
            now=now,
        )
        proposed_ev = asyncio.Event()
        continue_claim_ev = asyncio.Event()
        orig_propose = actions.propose

        async def _paused_propose(*args: Any, **kwargs: Any) -> Any:
            act = await orig_propose(*args, **kwargs)
            proposed_ev.set()
            await continue_claim_ev.wait()
            return act

        actions.propose = _paused_propose  # type: ignore[method-assign]

        dispatch_task = asyncio.create_task(
            registry.execute_call(
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.toggle_light",
                    arguments={"room": "kitchen", "on": False},
                ),
                goal=goal2,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=False,
                now=now,
            )
        )
        await proposed_ev.wait()
        # Cancel goal while dispatch is parked between propose and claim!
        cancelled2 = await goals.cancel_goal(goal2.goal_id, actions=actions, now=now)
        assert cancelled2 is not None and cancelled2.goal_version == 2
        continue_claim_ev.set()

        outcome_race = await dispatch_task
        assert outcome_race.decision == PolicyDecision.DENY
        assert outcome_race.action.state == ActionState.CANCELLED
        assert home.invocations == []
        assert home.lights["kitchen"]["on"] is True
    finally:
        await personal.aclose()
        await store.close()


async def test_p6_permission_revocation_before_claim_and_confirmation_approval(
    tmp_path: Path,
) -> None:
    (
        store,
        _privacy,
        _policy,
        _ws,
        goals,
        actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(tmp_path / "p6_revoke.db")
    try:
        now = utc_now()
        # 1. Permission revoked between propose() and claim_for_execution() in execute_call -> 0 invocations!
        goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            summary="Bob adjusts heat",
            now=now,
        )
        proposed_ev = asyncio.Event()
        resume_ev = asyncio.Event()
        orig_propose = actions.propose

        async def _paused_propose(*args: Any, **kwargs: Any) -> Any:
            act = await orig_propose(*args, **kwargs)
            proposed_ev.set()
            await resume_ev.wait()
            return act

        actions.propose = _paused_propose  # type: ignore[method-assign]
        call_task = asyncio.create_task(
            registry.execute_call(
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    arguments={"room": "living_room", "target_f": 73},
                ),
                goal=goal,
                speaker_person_id="bob",
                speaker_permission=PermissionTier.HOUSEHOLD,
                identity_confidence=0.95,
                context_tainted=False,
                now=now,
            )
        )
        await proposed_ev.wait()
        # Admin revokes Bob to GUEST mid-turn before claim!
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.GUEST
        )
        resume_ev.set()

        res = await call_task
        assert res.decision == PolicyDecision.DENY
        assert res.action.state == ActionState.DENIED
        assert home.invocations == []
        assert home.thermostats["living_room"]["target_f"] == 68

        # Restore normal propose
        actions.propose = orig_propose  # type: ignore[method-assign]

        # 2. Owner permission revoked AFTER PendingConfirmation created -> execute_approved_confirmation blocks!
        goal_lock = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Unlock front door",
            now=now,
        )
        confirm_res = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                arguments={"door": "front"},
            ),
            goal=goal_lock,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert confirm_res.decision == PolicyDecision.CONFIRM_REQUIRED
        assert confirm_res.pending_confirmation is not None
        conf_id = confirm_res.pending_confirmation.confirmation_id

        # Revoke Alice from OWNER to HOUSEHOLD before approval
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.HOUSEHOLD
        )
        approved_after_revoke = await registry.execute_approved_confirmation(
            conf_id,
            approver_person_id="alice",
            approver_is_owner=True,  # Even with stale caller flag, live DB check blocks!
            approver_confidence=1.0,
            now=now + timedelta(seconds=2),
        )
        assert approved_after_revoke is None
        assert home.invocations == []
        assert home.locks["front"]["locked"] is True
    finally:
        await personal.aclose()
        await store.close()


async def test_m5_freeze_preapproved_concurrent_with_cancel_cannot_resurrect_goal(
    tmp_path: Path,
) -> None:
    (
        store,
        _privacy,
        policy,
        _ws,
        goals,
        actions,
        _bus,
        personal,
        _home,
        _registry,
    ) = await _build_stack(tmp_path / "m5_race.db")
    try:
        now = utc_now()
        goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Freeze vs cancel race",
            now=now,
        )

        # Deterministic barrier right before freeze writes CAS to SQLite!
        freeze_entered_cas = asyncio.Event()
        allow_freeze_cas = asyncio.Event()
        orig_cas = store.upsert_goal_cas

        async def _hooked_cas(g: Any, **kwargs: Any) -> bool:
            if g.status != "cancelled" and kwargs.get("expected_version") is not None:
                freeze_entered_cas.set()
                await allow_freeze_cas.wait()
            return await orig_cas(g, **kwargs)

        store.upsert_goal_cas = _hooked_cas  # type: ignore[method-assign]

        freeze_task = asyncio.create_task(
            goals.freeze_preapproved_actions(
                goal.goal_id,
                (
                    DirectToolCallSpec(
                        toolset="home",
                        tool_name="home.set_thermostat",
                        arguments={"room": "living_room", "target_f": 71},
                    ),
                ),
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=False,
                policy=policy,
                now=now,
            )
        )
        await freeze_entered_cas.wait()

        # Concurrent cancellation commits v2 cancelled + revokes grants BEFORE freeze executes CAS!
        cancelled = await goals.cancel_goal(goal.goal_id, actions=actions, now=now)
        assert cancelled is not None
        assert cancelled.status == "cancelled"
        assert cancelled.goal_version == 2

        allow_freeze_cas.set()
        freeze_result = await freeze_task
        assert freeze_result is None

        # Goal MUST remain cancelled (v2) in BOTH RAM and SQLite with zero active grants!
        assert goals.get_goal(goal.goal_id) is None
        db_goal = await store.get_goal(goal.goal_id)
        assert db_goal is not None
        assert db_goal.status == "cancelled"
        assert db_goal.goal_version == 2
        grants = await store.list_preapproved_grants(goal.goal_id)
        assert all(g.revoked_at is not None for g in grants)

        # Also test cancel_goals_for_speaker singular vs plural scoping
        g_alice_1 = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice older",
            now=now + timedelta(seconds=1),
        )
        g_alice_2 = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice newer",
            now=now + timedelta(seconds=2),
        )
        g_bob_1 = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            summary="Bob goal",
            now=now + timedelta(seconds=3),
        )
        sing = await goals.cancel_goals_for_speaker(
            "room:living_room", "alice", cancel_all=False, actions=actions, now=now
        )
        assert [g.goal_id for g in sing] == [g_alice_2.goal_id]
        assert goals.get_goal(g_alice_1.goal_id) is not None
        assert goals.get_goal(g_bob_1.goal_id) is not None

        all_owner = await goals.cancel_goals_for_speaker(
            "room:living_room",
            "alice",
            cancel_all=True,
            speaker_is_owner=True,
            actions=actions,
            now=now,
        )
        assert {g.goal_id for g in all_owner} == {g_alice_1.goal_id, g_bob_1.goal_id}
    finally:
        await personal.aclose()
        await store.close()


async def test_action_ledger_hardened_transition_rejects_resurrection(tmp_path: Path) -> None:
    (
        store,
        privacy,
        _policy,
        _ws,
        goals,
        actions,
        _bus,
        personal,
        _home,
        _registry,
    ) = await _build_stack(tmp_path / "ledger_guard.db")
    try:
        now = utc_now()
        ev_id = str(uuid4())
        await store.append_short_term_event(
            event_id=ev_id,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Set heat",
            provenance="user_stated",
            event_timestamp=now,
        )
        goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Guard test",
            source_event_id=ev_id,
            now=now,
        )
        act = await actions.propose(
            goal_id=goal.goal_id,
            goal_version=1,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                target_resource="home.thermostat:living_room",
                arguments={"target_f": 70},  # room omitted -> canonicalized to living_room!
            ),
            source_event_id=ev_id,
            now=now,
        )
        assert act.arguments == {"room": "living_room", "target_f": 70}

        # Cancel action -> cannot transition back to EXECUTING or AUTHORIZED
        cancelled = await actions.transition(act, ActionState.CANCELLED, now=now)
        assert cancelled.state == ActionState.CANCELLED
        revived_exec = await actions.transition(act, ActionState.EXECUTING, now=now)
        assert revived_exec.state == ActionState.CANCELLED
        revived_auth = await actions.transition(act, ActionState.AUTHORIZED, now=now)
        assert revived_auth.state == ActionState.CANCELLED
        db_act = await actions.get(act.action_id)
        assert db_act is not None and db_act.state == ActionState.CANCELLED

        # Tombstoned action cannot be re-inserted or transitioned via transition()
        await privacy.purge_events([ev_id], now=now + timedelta(seconds=1))
        assert await actions.get(act.action_id) is None
        res_tomb = await actions.transition(act, ActionState.EXECUTING, now=now)
        assert res_tomb.state != ActionState.EXECUTING
        assert await actions.get(act.action_id) is None
    finally:
        await personal.aclose()
        await store.close()


# ---------------------------------------------------------------------------
# HIGH-4 & P7: Bounded PreApprovedAction replay (sequential batch, concurrent
# gather, post-restart), HIGH_RISK always confirms, untainted direct write,
# ambiguous simultaneous confirmations, at-most-once approval consumption
# ---------------------------------------------------------------------------


async def test_high4_p7_bounded_grant_sequential_concurrent_and_restart_at_most_once(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "p7_grants.db"
    now = utc_now()
    (
        store,
        _privacy,
        policy,
        _ws,
        goals,
        _actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(db_path)
    try:
        thermo_call = DirectToolCallSpec(
            toolset="home",
            tool_name="home.set_thermostat",
            arguments={"room": "living_room", "target_f": 71},
        )
        light_call = DirectToolCallSpec(
            toolset="home",
            tool_name="home.toggle_light",
            arguments={"room": "porch", "on": True},
        )

        # 1. Sequential batch replay on tainted turn: single grant (remaining_uses=1) runs ONCE!
        g_seq = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Seq grant test",
            now=now,
        )
        g_seq = await goals.freeze_preapproved_actions(
            g_seq.goal_id,
            (thermo_call,),
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            policy=policy,
            now=now,
        )
        assert g_seq is not None
        assert len(g_seq.preapproved_actions) == 1
        assert g_seq.preapproved_actions[0].remaining_uses == 1
        assert g_seq.preapproved_actions[0].goal_version == 1

        # Even passing the SAME `g_seq` snapshot twice in one batch executes AT MOST ONCE!
        out1 = await registry.execute_call(
            call=thermo_call,
            goal=g_seq,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=True,
            now=now,
        )
        out2 = await registry.execute_call(
            call=thermo_call,
            goal=g_seq,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=True,
            now=now,
        )
        assert out1.decision == PolicyDecision.ALLOW
        assert out1.action.state == ActionState.SUCCEEDED
        assert out1.action.consumed_grant_id == g_seq.preapproved_actions[0].grant_id
        assert out2.decision == PolicyDecision.CONFIRM_REQUIRED
        assert out2.pending_confirmation is not None
        assert len(home.invocations) == 1

        # 2. Concurrent asyncio.gather replay on tainted turn: EXACTLY 1 ALLOW + 1 CONFIRM_REQUIRED!
        home.invocations.clear()
        g_conc = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Concurrent grant test",
            now=now,
        )
        g_conc = await goals.freeze_preapproved_actions(
            g_conc.goal_id,
            (light_call,),
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            policy=policy,
            now=now,
        )
        assert g_conc is not None

        r1, r2 = await asyncio.gather(
            registry.execute_call(
                call=light_call,
                goal=g_conc,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=True,
                now=now,
            ),
            registry.execute_call(
                call=light_call,
                goal=g_conc,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=True,
                now=now,
            ),
        )
        decisions = sorted([r1.decision.value, r2.decision.value])
        assert decisions == [PolicyDecision.ALLOW.value, PolicyDecision.CONFIRM_REQUIRED.value]
        assert len(home.invocations) == 1
        saved_conc_id = g_conc.goal_id

        # 3. HIGH_RISK_WRITE always confirms even if a matching PreApprovedAction is manually attached!
        home.invocations.clear()
        unlock_call = DirectToolCallSpec(
            toolset="home",
            tool_name="home.unlock_door",
            arguments={"door": "front"},
        )
        g_high = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="High risk test",
            preapproved_actions=(
                PreApprovedAction(
                    toolset="home",
                    tool_name="home.unlock_door",
                    target_resource="home.lock:front",
                    arguments={"door": "front"},
                    authorized_by_person_id="alice",
                    authorized_at=now,
                    goal_version=1,
                    remaining_uses=1,
                ),
            ),
            now=now,
        )
        out_high = await registry.execute_call(
            call=unlock_call,
            goal=g_high,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=True,
            now=now,
        )
        assert out_high.decision == PolicyDecision.CONFIRM_REQUIRED
        assert out_high.pending_confirmation is not None
        assert home.invocations == []

        # 4. Untainted direct write works WITHOUT any grant!
        g_clean = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Untainted write",
            now=now,
        )
        out_clean = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 72},
            ),
            goal=g_clean,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert out_clean.decision == PolicyDecision.ALLOW
        assert out_clean.action.state == ActionState.SUCCEEDED
        assert out_clean.action.consumed_grant_id is None
        assert len(home.invocations) == 1
    finally:
        await personal.aclose()
        await store.close()

    # 5. Restart against SAME SQLite DB -> consumed grant from `g_conc` MUST NOT replay!
    (
        store2,
        _privacy2,
        _policy2,
        _ws2,
        goals2,
        _actions2,
        _bus2,
        personal2,
        home2,
        registry2,
    ) = await _build_stack(db_path)
    try:
        await goals2.load_from_store()
        reloaded = goals2.get_goal(saved_conc_id)
        assert reloaded is not None
        assert reloaded.preapproved_actions[0].remaining_uses == 0

        out_post_restart = await registry2.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "porch", "on": True},
            ),
            goal=reloaded,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=True,
            now=now + timedelta(seconds=5),
        )
        assert out_post_restart.decision == PolicyDecision.CONFIRM_REQUIRED
        assert home2.invocations == []
    finally:
        await personal2.aclose()
        await store2.close()


async def test_p7_ambiguous_simultaneous_confirmations_and_at_most_once_approval(
    tmp_path: Path,
) -> None:
    (
        store,
        _privacy,
        _policy,
        _ws,
        goals,
        _actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(tmp_path / "p7_confirm.db")
    try:
        now = utc_now()
        # Empty stream -> ("none")
        assert goals.find_unique_pending_confirmation(
            "room:living_room", approver_person_id="alice", now=now
        ) == (None, "none")

        g1 = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Unlock front",
            now=now,
        )
        c1_out = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home", tool_name="home.unlock_door", arguments={"door": "front"}
            ),
            goal=g1,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert c1_out.pending_confirmation is not None

        # Exactly 1 eligible confirmation -> ("unique")
        u_conf, u_status = goals.find_unique_pending_confirmation(
            "room:living_room", approver_person_id="alice", now=now
        )
        assert u_status == "unique" and u_conf is not None
        assert u_conf.confirmation_id == c1_out.pending_confirmation.confirmation_id
        # Ineligible approver -> ("none")
        assert goals.find_unique_pending_confirmation(
            "room:living_room", approver_person_id="bob", now=now
        ) == (None, "none")

        # Add second simultaneous confirmation in same stream -> ("ambiguous"), NEVER guess by recency!
        g2 = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Unlock back",
            now=now + timedelta(seconds=1),
        )
        c2_out = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home", tool_name="home.unlock_door", arguments={"door": "back"}
            ),
            goal=g2,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now + timedelta(seconds=1),
        )
        assert c2_out.pending_confirmation is not None
        assert goals.find_unique_pending_confirmation(
            "room:living_room", approver_person_id="alice", now=now + timedelta(seconds=2)
        ) == (None, "ambiguous")

        # Concurrent double approval of c1 -> AT MOST ONCE execution!
        conf1_id = c1_out.pending_confirmation.confirmation_id
        a1, a2 = await asyncio.gather(
            registry.execute_approved_confirmation(
                conf1_id,
                approver_person_id="alice",
                approver_is_owner=True,
                approver_confidence=1.0,
                now=now + timedelta(seconds=3),
            ),
            registry.execute_approved_confirmation(
                conf1_id,
                approver_person_id="alice",
                approver_is_owner=True,
                approver_confidence=1.0,
                now=now + timedelta(seconds=3),
            ),
        )
        non_none = [r for r in (a1, a2) if r is not None]
        assert len(non_none) == 1
        assert non_none[0].action.state == ActionState.SUCCEEDED
        assert len(home.invocations) == 1
        assert home.locks["front"]["locked"] is False
        assert home.locks["back"]["locked"] is True

        # Replay after approval also executes 0 times!
        replay = await registry.execute_approved_confirmation(
            conf1_id,
            approver_person_id="alice",
            approver_is_owner=True,
            approver_confidence=1.0,
            now=now + timedelta(seconds=4),
        )
        assert replay is None
        assert len(home.invocations) == 1
    finally:
        await personal.aclose()
        await store.close()


# ---------------------------------------------------------------------------
# P2 / P6: Durable Side-Effect Gate (NO_STORE / ephemeral writes blocked)
# ---------------------------------------------------------------------------


async def test_p2_p6_durable_side_effect_gate_blocks_no_store_writes(tmp_path: Path) -> None:
    (
        store,
        _privacy,
        _policy,
        ws,
        goals,
        actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(tmp_path / "p2_nostore.db")
    try:
        now = utc_now()
        ws.configure_stream(
            "room:secret", audience_mode="partial_unknown", capture_policy=CapturePolicy.NO_STORE
        )
        g_secret = await goals.create_goal(
            stream_id="room:secret",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Secret room task",
            ephemeral=True,
            now=now,
        )

        # 1. Write in NO_STORE stream declined with 0 invocations & 0 SQLite rows
        for write_call in (
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 74},
            ),
            DirectToolCallSpec(
                toolset="personal",
                tool_name="personal.create_reminder",
                arguments={"text": "secret reminder", "delay_sec": 60},
            ),
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                arguments={"door": "front"},
            ),
        ):
            res = await registry.execute_call(
                call=write_call,
                goal=g_secret,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=False,
                now=now,
            )
            assert res.decision == PolicyDecision.DENY
            assert res.reason == "durable_side_effect_blocked_under_no_store"
            assert res.pending_confirmation is None

        assert home.invocations == []
        assert personal._reminders == {}
        for table in ("goals", "action_records", "pending_confirmations", "reminders"):
            async with store.read_conn.execute(f"SELECT COUNT(*) FROM {table}") as cur:
                row = await cur.fetchone()
            assert row is not None and row[0] == 0

        # 2. READ_ONLY in NO_STORE stream still succeeds ephemerally (0 SQLite writes!)
        read_res = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.get_thermostat",
                arguments={"room": "living_room"},
            ),
            goal=g_secret,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert read_res.decision == PolicyDecision.ALLOW
        assert read_res.action.state == ActionState.SUCCEEDED
        assert read_res.result_payload is not None and read_res.result_payload["ok"] is True
        async with store.read_conn.execute("SELECT COUNT(*) FROM action_records") as cur:
            assert (await cur.fetchone())[0] == 0

        # 3. NO_STORE effective_label on a NORMAL stream ALSO blocks writes!
        home.invocations.clear()
        g_norm = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Normal stream with NO_STORE label",
            now=now,
        )
        no_store_label = InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="user_stated",
            context_tainted=False,
            retention_class="derived",
        )
        lbl_res = await registry.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 75},
            ),
            goal=g_norm,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            effective_label=no_store_label,
            now=now,
        )
        assert lbl_res.decision == PolicyDecision.DENY
        assert lbl_res.reason == "durable_side_effect_blocked_under_no_store"
        assert home.invocations == []

        # 4. ActionLedger.claim_for_execution directly rejects ephemeral action for durable write!
        eph_act = await actions.propose(
            goal_id=g_secret.goal_id,
            goal_version=1,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "kitchen", "on": False},
            ),
            ephemeral=True,
            now=now,
        )
        ok_claim, reason_claim, claimed_act = await actions.claim_for_execution(
            action=eph_act,
            expected_goal_version=1,
            is_read_only=False,
            now=now,
        )
        assert ok_claim is False
        assert reason_claim == "ephemeral_action_forbidden_for_durable_write"
        assert claimed_act is None
    finally:
        await personal.aclose()
        await store.close()


# ---------------------------------------------------------------------------
# P4 / Decision 2: Purge during slow EXECUTING tool + late receipt updates
# minimal status stub only without restoring erased arguments/receipt
# ---------------------------------------------------------------------------


async def test_p4_decision2_purge_during_executing_keeps_redacted_stub_only(
    tmp_path: Path,
) -> None:
    (
        store,
        privacy,
        _policy,
        ws,
        goals,
        actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(tmp_path / "p4_stub.db")
    try:
        now = utc_now()
        ev_id = str(uuid4())
        await store.append_short_term_event(
            event_id=ev_id,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content="Secret thermostat temperature 77 because of fever",
            provenance="user_stated",
            event_timestamp=now,
        )
        goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Fever heat setting",
            source_event_id=ev_id,
            now=now,
        )

        # Deterministic barrier inside slow MCP tool execution
        home.entered_event = asyncio.Event()
        home.release_event = asyncio.Event()

        exec_task = asyncio.create_task(
            registry.execute_call(
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    arguments={"room": "living_room", "target_f": 77},
                ),
                goal=goal,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=False,
                source_event_id=ev_id,
                now=now,
            )
        )

        # Wait until action is claimed EXECUTING and inside MCP handler
        await home.entered_event.wait()
        goal_acts = await actions.list_for_goal(goal.goal_id)
        assert len(goal_acts) == 1
        assert goal_acts[0].state == ActionState.EXECUTING
        aid = goal_acts[0].action_id

        # Run cascading PrivacyManager purge WHILE tool is EXECUTING!
        report = await privacy.purge_events([ev_id], now=now + timedelta(seconds=1))
        assert report.actions_redacted_stubs == 1

        mid_stub = await store.get_action_record(aid)
        assert mid_stub is not None
        assert mid_stub.state == ActionState.OUTCOME_UNKNOWN
        assert mid_stub.redacted_reason == "erased_source"
        assert mid_stub.arguments == {}
        assert mid_stub.receipt_summary is None
        assert mid_stub.target_resource == "home.thermostat:living_room"

        # Release slow MCP tool -> late receipt arrives!
        home.release_event.set()
        outcome = await exec_task

        # Registry suppresses fenced payload & does not restore erased arguments/receipt!
        assert outcome.decision == PolicyDecision.DENY
        assert outcome.reason == "purged_by_privacy_fence"
        assert outcome.result_payload is None
        assert "home.thermostat:living_room" not in ws.get_situation("room:living_room").observed_entities

        # Verify SQLite row updated ONLY minimal status (`succeeded`), zero restored secrets!
        final_stub = await store.get_action_record(aid)
        assert final_stub is not None
        assert final_stub.state == ActionState.SUCCEEDED
        assert final_stub.redacted_reason == "erased_source"
        assert final_stub.arguments == {}
        assert final_stub.receipt_summary is None
        assert final_stub.reconciliation_hint is None
    finally:
        await personal.aclose()
        await store.close()


async def test_p4_read_only_suppressed_when_cancelled_during_read(tmp_path: Path) -> None:
    (
        store,
        _privacy,
        _policy,
        _ws,
        goals,
        actions,
        _bus,
        personal,
        home,
        registry,
    ) = await _build_stack(tmp_path / "p4_read_cancel.db")
    try:
        now = utc_now()
        goal = await goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Check thermostat",
            now=now,
        )
        home.entered_event = asyncio.Event()
        home.release_event = asyncio.Event()

        read_task = asyncio.create_task(
            registry.execute_call(
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.get_thermostat",
                    arguments={"room": "living_room"},
                ),
                goal=goal,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=False,
                now=now,
            )
        )
        await home.entered_event.wait()
        await goals.cancel_goal(goal.goal_id, actions=actions, now=now)
        home.release_event.set()

        outcome = await read_task
        assert outcome.decision == PolicyDecision.DENY
        assert outcome.reason == "goal_cancelled_during_read"
        assert outcome.result_payload is None
    finally:
        await personal.aclose()
        await store.close()


# ---------------------------------------------------------------------------
# HIGH-1 & P9: Linear-time bounded reminder time parser (zero ReDoS!)
# ---------------------------------------------------------------------------


def test_high1_p9_linear_time_bounded_reminder_parser() -> None:
    la = ZoneInfo("America/Los_Angeles")
    ref = datetime(2026, 12, 18, 17, 0, 0, tzinfo=la)

    # 1. 22-token & 50-token adversarial strings rejected in < 5 ms (no catastrophic backtracking!)
    adv_22 = " ".join(["1s"] * 22) + " X"
    assert len(adv_22) <= MAX_REMINDER_TIME_LEN
    t0 = time.perf_counter()
    assert parse_reminder_time(adv_22, now=ref, default_tz=la) is None
    elapsed_22_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_22_ms < 5.0, f"22-token parse took {elapsed_22_ms:.2f}ms!"

    adv_50 = " ".join(["1s"] * 50) + " X"
    t1 = time.perf_counter()
    assert parse_reminder_time(adv_50, now=ref, default_tz=la) is None
    elapsed_50_ms = (time.perf_counter() - t1) * 1000.0
    assert elapsed_50_ms < 5.0, f"50-token parse took {elapsed_50_ms:.2f}ms!"

    # Direct scanner on 50-token input (bypassing length cap) also strictly O(n) < 5 ms!
    t2 = time.perf_counter()
    assert _parse_relative_duration_seconds(adv_50) is None
    elapsed_direct_ms = (time.perf_counter() - t2) * 1000.0
    assert elapsed_direct_ms < 5.0, f"direct 50-token scan took {elapsed_direct_ms:.2f}ms!"

    # 2. Oversized > 128 char input rejected cleanly
    oversized = "in " + " ".join(["1s"] * 50)
    assert len(oversized) > MAX_REMINDER_TIME_LEN
    assert parse_reminder_time(oversized, now=ref, default_tz=la) is None
    assert parse_reminder_time(" " * 600 + "in 5m", now=ref, default_tz=la) is None

    # 3. Valid durations, compact forms, ISO-8601, dated & IANA wall-clock cases still pass
    t_rel1 = parse_reminder_time("in 15 minutes", now=ref, default_tz=la)
    assert t_rel1 == (ref + timedelta(minutes=15)).astimezone(UTC)

    t_rel2 = parse_reminder_time("in 50ms", now=ref, default_tz=la)
    assert t_rel2 is not None and abs((t_rel2 - ref).total_seconds() - 0.05) < 1e-6

    t_rel3 = parse_reminder_time("1h 30m", now=ref, default_tz=la)
    assert t_rel3 == (ref + timedelta(hours=1, minutes=30)).astimezone(UTC)

    t_rel4 = parse_reminder_time("1h30m", now=ref, default_tz=la)
    assert t_rel4 == (ref + timedelta(hours=1, minutes=30)).astimezone(UTC)

    t_rel5 = parse_reminder_time("1 hour, and 30 mins", now=ref, default_tz=la)
    assert t_rel5 == (ref + timedelta(hours=1, minutes=30)).astimezone(UTC)

    t_6pm = parse_reminder_time("6pm", now=ref, default_tz=la)
    assert t_6pm == datetime(2026, 12, 19, 2, 0, 0, tzinfo=UTC)

    t_tmrw = parse_reminder_time("tomorrow at 9am", now=ref, default_tz=la)
    assert t_tmrw == datetime(2026, 12, 19, 17, 0, 0, tzinfo=UTC)

    t_date = parse_reminder_time("2026-12-20 at 6pm", now=ref, default_tz=la)
    assert t_date == datetime(2026, 12, 21, 2, 0, 0, tzinfo=UTC)

    t_iso = parse_reminder_time("2026-12-20T18:00:00", now=ref, default_tz=la)
    assert t_iso == datetime(2026, 12, 21, 2, 0, 0, tzinfo=UTC)

    # 4. Malformed / past / recurring phrases rejected cleanly
    for bad in ("10 mins ago", "every 2 hours", "each day at 9am", "13pm", "0am", "10s,", "10s and", "in"):
        assert parse_reminder_time(bad, now=ref, default_tz=la) is None


# ---------------------------------------------------------------------------
# HIGH-6 & P8: Reminder delivery lifecycle (pending -> due -> delivered),
# fence blocking (even with source_event_id=None), and startup due recovery
# ---------------------------------------------------------------------------


async def test_high6_p8_reminder_delivery_lifecycle_fence_and_startup_recovery(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "p8_reminders.db"
    now = utc_now()
    can_deliver_flag = [True]

    (
        store,
        privacy,
        _policy,
        _ws,
        goals,
        _actions,
        bus,
        personal,
        _home,
        _registry,
    ) = await _build_stack(db_path, can_deliver=lambda: can_deliver_flag[0])

    fired_events: list[InternalEvent] = []
    fired_signal = asyncio.Event()

    async def _on_internal(ev: InternalEvent) -> None:
        if ev.cause == "timer_fired":
            fired_events.append(ev)
            fired_signal.set()

    bus.subscribe_internal(_on_internal)

    try:
        goal = await goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary="Medication reminder",
            now=now,
        )

        # 1. Created reminder has stable delivery_id and status='pending'
        created = await personal.invoke(
            "personal.create_reminder",
            {"text": "Take evening vitamins", "delay_sec": 0},
            caller_person_id="alice",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            goal_id=goal.goal_id,
            now=now,
        )
        assert created["ok"] is True
        rid = created["reminder_id"]
        delivery_id = created["delivery_id"]
        assert delivery_id

        # Wait deterministically for timer_fired event
        await asyncio.wait_for(fired_signal.wait(), timeout=2.0)
        assert len(fired_events) == 1
        ev = fired_events[0]
        assert ev.payload["reminder_id"] == rid
        assert ev.payload["delivery_id"] == delivery_id
        assert ev.payload["goal_id"] == str(goal.goal_id)
        assert ev.payload["owner_person_id"] == "alice"
        assert ev.payload["visibility_scope"] == "private:alice"

        # Status MUST stay 'due' (NEVER 'delivered') until explicit acknowledge_delivery!
        due_row = await store.get_reminder(rid)
        assert due_row is not None
        assert due_row.status == ReminderDeliveryState.DUE.value
        assert due_row.delivery_id == delivery_id
        assert due_row.delivery_ack_at is None

        # Wrong delivery_id rejected; matching delivery_id transitions due -> delivered!
        assert (
            await personal.acknowledge_delivery(
                rid, delivery_id="wrong-delivery-id", outcome=ReminderDeliveryState.DELIVERED
            )
            is False
        )
        assert (
            await personal.acknowledge_delivery(
                rid, delivery_id=delivery_id, outcome=ReminderDeliveryState.DELIVERED, now=now
            )
            is True
        )
        delivered_row = await store.get_reminder(rid)
        assert delivered_row is not None
        assert delivered_row.status == ReminderDeliveryState.DELIVERED.value
        assert delivered_row.delivery_ack_at is not None

        # 2. Fenced reminder with source_event_id=None MUST NOT fire!
        fired_events.clear()
        fenced_created = await personal.invoke(
            "personal.create_reminder",
            {"text": "Secret without source_event_id", "delay_sec": 300},
            caller_person_id="alice",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            source_event_id=None,
            now=now,
        )
        fenced_rid = fenced_created["reminder_id"]
        fenced_entry = personal._reminders[fenced_rid]
        # Fence directly by reminder_id (even though source_event_id is None!)
        privacy.add_to_purge_fence({fenced_rid})
        assert await store.claim_reminder_due(fenced_rid) is None
        assert await personal._fire_reminder(fenced_entry) is False
        assert fired_events == []
        # Purge fenced_rid cleanly in SQLite so restart only sees unacked_rid + fenced_due_rid
        await privacy.purge_events([fenced_rid], now=now)

        # 2b. Test FAILED / PENDING delivery outcomes via acknowledge_delivery
        fired_signal.clear()
        outcome_rem = await personal.invoke(
            "personal.create_reminder",
            {"text": "Outcome test reminder", "delay_sec": 0},
            caller_person_id="alice",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            now=now,
        )
        out_rid = outcome_rem["reminder_id"]
        out_deliv = outcome_rem["delivery_id"]
        await asyncio.wait_for(fired_signal.wait(), timeout=2.0)
        # Requeue back to PENDING -> re-claim -> mark FAILED
        assert (
            await personal.acknowledge_delivery(
                out_rid, delivery_id=out_deliv, outcome=ReminderDeliveryState.PENDING, now=now
            )
            is True
        )
        assert (await store.get_reminder(out_rid)).status == ReminderDeliveryState.PENDING.value
        assert await store.claim_reminder_due(out_rid) is not None
        assert (
            await personal.acknowledge_delivery(
                out_rid, delivery_id=out_deliv, outcome=ReminderDeliveryState.FAILED, now=now
            )
            is True
        )
        assert (await store.get_reminder(out_rid)).status == ReminderDeliveryState.FAILED.value

        # 3. Create a reminder that transitions to 'due' (e.g. SpeechStop deferred delivery)
        #    and leave it UNACKNOWLEDGED across restart!
        fired_signal.clear()
        unacked = await personal.invoke(
            "personal.create_reminder",
            {"text": "Survive SpeechStop and restart", "delay_sec": 0},
            caller_person_id="alice",
            stream_id="dm:alice",
            visibility_scope="private:alice",
            now=now,
        )
        unacked_rid = unacked["reminder_id"]
        unacked_deliv = unacked["delivery_id"]
        await asyncio.wait_for(fired_signal.wait(), timeout=2.0)
        unacked_row = await store.get_reminder(unacked_rid)
        assert unacked_row is not None and unacked_row.status == ReminderDeliveryState.DUE.value

        # Also seed a second 'due' reminder directly in SQLite that will be fenced on restart
        fenced_due_rid = "rem_fenced_due"
        await store.upsert_reminder(
            StoredReminder(
                reminder_id=fenced_due_rid,
                goal_id=None,
                source_event_id=None,
                owner_person_id="alice",
                stream_id="dm:alice",
                visibility_scope="private:alice",
                text="Should not recover when fenced",
                due_at_utc=to_utc_iso(now - timedelta(seconds=10)),
                due_at_label="10s ago",
                status=ReminderDeliveryState.DUE.value,
                created_at=to_utc_iso(now - timedelta(seconds=60)),
                delivery_id="deliv-fenced-due",
            )
        )
    finally:
        await personal.aclose()
        await store.close()

    # 4. Restart against SAME SQLite DB: start_from_store recovers 'due' reminder cleanly
    #    with SAME delivery_id, defers when can_deliver() is False, and emits on flush_due_timers!
    can_deliver_2 = [False]
    (
        store2,
        privacy2,
        _policy2,
        _ws2,
        _goals2,
        _actions2,
        bus2,
        personal2,
        _home2,
        _registry2,
    ) = await _build_stack(db_path, can_deliver=lambda: can_deliver_2[0])

    recovered_events: list[InternalEvent] = []
    recovered_signal = asyncio.Event()

    async def _on_internal_2(ev: InternalEvent) -> None:
        if ev.cause == "timer_fired":
            recovered_events.append(ev)
            recovered_signal.set()

    bus2.subscribe_internal(_on_internal_2)

    try:
        privacy2.add_to_purge_fence({fenced_due_rid})
        loaded = await personal2.start_from_store(now=now + timedelta(seconds=5))
        assert loaded == 1  # unacked_rid recovered; fenced_due_rid skipped!
        assert unacked_rid in personal2._due_reminders
        assert unacked_rid in personal2._deferred_due
        assert recovered_events == []

        # Attach sink -> flush_due_timers re-emits timer_fired with identical delivery_id!
        can_deliver_2[0] = True
        flushed = personal2.flush_due_timers()
        assert flushed == 1
        await asyncio.wait_for(recovered_signal.wait(), timeout=2.0)
        assert len(recovered_events) == 1
        assert recovered_events[0].payload["reminder_id"] == unacked_rid
        assert recovered_events[0].payload["delivery_id"] == unacked_deliv

        # Still 'due' until acknowledged; test FAILED outcome too
        assert (await store2.get_reminder(unacked_rid)).status == ReminderDeliveryState.DUE.value
        assert (
            await personal2.acknowledge_delivery(
                unacked_rid,
                delivery_id=unacked_deliv,
                outcome=ReminderDeliveryState.DELIVERED,
                now=now + timedelta(seconds=6),
            )
            is True
        )
        assert (
            await store2.get_reminder(unacked_rid)
        ).status == ReminderDeliveryState.DELIVERED.value
        assert [r.reminder_id for r in await store2.list_due_reminders_for_recovery()] == [
            fenced_due_rid
        ]
    finally:
        await personal2.aclose()
        await store2.close()
