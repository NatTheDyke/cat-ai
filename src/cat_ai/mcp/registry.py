"""
MCPRegistry: fixed canonical Executive tool definitions wired strictly through
SecurityPolicyEngine (code-derived target_resource + ACLs + confidence floors),
write-ahead ActionLedger (never stranded in EXECUTING; ephemeral on NO_STORE),
PendingConfirmations, and OutcomeUnknown reconciliation.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from cat_ai.bus.event_bus import EventBus
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    PermissionTier,
    PolicyDecision,
    utc_now,
)
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
)
from cat_ai.schemas.state import ObservedEntityState, SituationalState
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    allowed_visibility_scopes,
    canonicalize_tool_arguments,
    derive_target_resource,
)
from cat_ai.state.world_state import WorldStateManager


@dataclass(frozen=True)
class ToolExecutionOutcome:
    action: ActionRecord
    decision: PolicyDecision
    reason: str
    result_payload: dict[str, Any] | None = None
    pending_confirmation: PendingConfirmation | None = None
    reconciled_entity: ObservedEntityState | None = None
    source_event_ids: tuple[str, ...] = ()


class MCPRegistry:
    """Single policy-enforced gateway for all fast Executive MCP tool invocations."""

    def __init__(
        self,
        *,
        store: SqliteCognitiveStore,
        policy: SecurityPolicyEngine,
        goals: GoalManager,
        actions: ActionLedger,
        world_state: WorldStateManager,
        personal_server: PersonalMcpServer,
        home_server: VirtualHomeMcpServer,
    ) -> None:
        self._store = store
        self._policy = policy
        self._goals = goals
        self._actions = actions
        self._world_state = world_state
        self.personal = personal_server
        self.home = home_server
        self._meta_by_name: dict[str, dict[str, Any]] = {}
        for spec in (*self.personal.tool_specs(), *self.home.tool_specs()):
            self._meta_by_name[spec["tool_name"]] = spec

    def fixed_executive_tool_prompt_block(self) -> str:
        """
        Fixed canonical ordering of `personal` + `home` tools for Executive's static prefix.
        Never reorders or toggles dynamically so llama-server KV prefix stays 100% cached.
        """
        lines = ["Available fast MCP tools (call ONLY via stance='execute_tools'):"]
        for spec in (*self.personal.tool_specs(), *self.home.tool_specs()):
            lines.append(
                f"  - [{spec['toolset']}] {spec['tool_name']}({json.dumps(spec['args'], sort_keys=True)})"
            )
        return "\n".join(lines)

    async def _fallback_allowed_scopes(
        self,
        sit: SituationalState,
        *,
        speaker_person_id: str | None = None,
        speaker_permission: PermissionTier | None = None,
        identity_confidence: float = 1.0,
    ) -> tuple[str, ...]:
        """Compute fail-closed audience scopes when caller omitted allowed_scopes (CRITICAL-2, C1)."""
        all_trusted = False
        speaker_verified_member = True
        if sit.audience_mode in ("private_dm", "complete_member_list"):
            if len(sit.known_audience_ids) >= 1:
                tiers = await self._store.get_person_tiers(sit.known_audience_ids)
                all_trusted = all(
                    tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                    for pid in sit.known_audience_ids
                )
            recent = self._world_state.get_recent_turns(sit.stream_id, limit=8)
            has_untrusted_recent = any(
                (not t.is_efference_copy)
                and (
                    t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                    or t.identity_confidence < 0.80
                    or t.speaker_person_id is None
                    or t.speaker_person_id not in sit.known_audience_ids
                )
                for t in recent
            )
            speaker_verified_member = (
                speaker_person_id is not None
                and speaker_person_id in sit.known_audience_ids
                and speaker_permission != PermissionTier.UNTRUSTED
                and identity_confidence >= 0.80
                and not has_untrusted_recent
            )
        room_has_untrusted = False
        if sit.audience_mode == "partial_unknown":
            if (
                speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                or identity_confidence < 0.80
            ):
                room_has_untrusted = True
            else:
                recent = self._world_state.get_recent_turns(sit.stream_id, limit=8)
                room_has_untrusted = any(
                    (not t.is_efference_copy)
                    and (
                        t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                        or t.identity_confidence < 0.80
                    )
                    for t in recent
                )
        return allowed_visibility_scopes(
            sit,
            all_members_trusted=all_trusted,
            room_has_untrusted_present=room_has_untrusted,
            speaker_verified_member=speaker_verified_member,
        )

    async def execute_call(
        self,
        *,
        call: DirectToolCallSpec,
        goal: GoalRecord,
        speaker_person_id: str | None,
        speaker_permission: PermissionTier,
        identity_confidence: float,
        context_tainted: bool,
        allowed_scopes: tuple[str, ...] | None = None,
        source_event_id: str | None = None,
        ephemeral: bool = False,
        is_internal_goal_resume: bool = False,
        now: datetime | None = None,
    ) -> ToolExecutionOutcome:
        ts = now or utc_now()
        meta = self._meta_by_name.get(call.tool_name, {})
        sit = self._world_state.get_situation(goal.stream_id)
        is_eph = (
            ephemeral
            or self._goals.is_ephemeral(goal.goal_id)
            or sit.capture_policy == CapturePolicy.NO_STORE
        )
        call_source_ids: tuple[str, ...] = (source_event_id,) if source_event_id is not None else ()

        # Canonicalize arguments and derive target_resource strictly in code (Review N7, Pass 3 M2)
        canon_args = canonicalize_tool_arguments(call.tool_name, call.arguments)
        derived_res = derive_target_resource(
            call.tool_name,
            canon_args,
            caller_person_id=speaker_person_id,
            reminder_owner_lookup=self.personal.get_reminder_owner,
        )
        normalized_call = call.model_copy(
            update={"arguments": canon_args, "target_resource": derived_res}
        )

        action = await self._actions.propose(
            goal_id=goal.goal_id,
            goal_version=goal.goal_version,
            call=normalized_call,
            reversible=bool(meta.get("reversible", False)),
            reconciliation_hint=meta.get("reconciliation_hint"),
            source_event_id=source_event_id,
            ephemeral=is_eph,
            now=ts,
        )
        if self._store.is_fenced([str(action.action_id), str(goal.goal_id), *call_source_ids]):
            return ToolExecutionOutcome(
                action=action.model_copy(update={"state": ActionState.CANCELLED}),
                decision=PolicyDecision.DENY,
                reason="purged_by_privacy_fence",
                source_event_ids=call_source_ids,
            )

        owners = await self._store.list_owners()
        eval_res = self._policy.evaluate(
            call=normalized_call,
            speaker_person_id=speaker_person_id,
            speaker_permission=speaker_permission,
            identity_confidence=identity_confidence,
            context_tainted=context_tainted,
            goal=goal,
            owners=owners,
            reminder_owner_lookup=self.personal.get_reminder_owner,
            is_internal_goal_resume=is_internal_goal_resume,
        )

        if eval_res.decision == PolicyDecision.DENY:
            denied = await self._actions.transition(
                action, ActionState.DENIED, receipt_summary=eval_res.reason, now=ts
            )
            return ToolExecutionOutcome(
                action=denied,
                decision=PolicyDecision.DENY,
                reason=eval_res.reason,
                source_event_ids=call_source_ids,
            )

        if eval_res.decision == PolicyDecision.CONFIRM_REQUIRED:
            summary = f"{normalized_call.tool_name}({json.dumps(normalized_call.arguments, sort_keys=True)})"
            conf = await self._goals.register_confirmation(
                action=action,
                stream_id=goal.stream_id,
                action_summary=summary,
                required_approver_ids=eval_res.required_approver_ids,
                reason=eval_res.reason,
                ttl_sec=eval_res.confirmation_ttl_sec,
                source_event_id=source_event_id,
                ephemeral=is_eph,
                now=ts,
            )
            return ToolExecutionOutcome(
                action=action,
                decision=PolicyDecision.CONFIRM_REQUIRED,
                reason=eval_res.reason,
                pending_confirmation=conf,
                source_event_ids=call_source_ids,
            )

        # Compute audience-filtered scopes for read tools like personal.list_reminders (CRITICAL-2, C1)
        scopes = (
            allowed_scopes
            if allowed_scopes is not None
            else await self._fallback_allowed_scopes(
                sit,
                speaker_person_id=speaker_person_id,
                speaker_permission=speaker_permission,
                identity_confidence=identity_confidence,
            )
        )

        # ALLOW -> Authorized -> Executing -> Invoke
        auth_action = await self._actions.transition(action, ActionState.AUTHORIZED, now=ts)
        return await self._invoke_authorized_action(
            action=auth_action,
            caller_person_id=speaker_person_id,
            caller_is_owner=(speaker_permission == PermissionTier.OWNER),
            stream_id=goal.stream_id,
            visibility_scope=goal.visibility_scope,
            allowed_scopes=scopes,
            source_event_id=source_event_id,
            source_event_ids=call_source_ids,
            ephemeral=is_eph,
            now=ts,
        )

    async def execute_approved_confirmation(
        self,
        confirmation_id: UUID,
        *,
        approver_person_id: str | None,
        approver_is_owner: bool = False,
        approver_confidence: float = 1.0,
        allowed_scopes: tuple[str, ...] | None = None,
        bus: EventBus | None = None,
        now: datetime | None = None,
    ) -> ToolExecutionOutcome | None:
        """Validate PendingConfirmation (approver, confidence, TTL, goal_version) and execute."""
        ts = now or utc_now()
        pending = self._goals.get_confirmation(confirmation_id)
        if pending is None:
            return None

        # Capture ephemeral status & original source_event_id lineage BEFORE approve_confirmation
        # deletes the pending confirmation record (Pass 2 HIGH-2 & HIGH-5).
        sit = self._world_state.get_situation(pending.stream_id)
        is_eph = (
            self._goals.is_ephemeral(pending.goal_id)
            or self._goals.is_confirmation_ephemeral(confirmation_id)
            or sit.capture_policy == CapturePolicy.NO_STORE
        )
        orig_source_event_id = self._goals.source_event_for_confirmation(confirmation_id)
        goal_src_ids = self._goals.source_events_for_goal(pending.goal_id)
        if orig_source_event_id is None and not is_eph:
            async with self._store.read_conn.execute(
                """
                SELECT parent_id FROM derivation_edges
                WHERE parent_kind = 'short_term_event'
                  AND (
                    (child_id = ? AND child_kind = 'pending_confirmation')
                    OR (child_id = ? AND child_kind = 'action_record')
                    OR (child_id = ? AND child_kind = 'goal')
                  )
                ORDER BY CASE child_kind
                    WHEN 'pending_confirmation' THEN 0
                    WHEN 'action_record' THEN 1
                    ELSE 2
                END, created_at ASC
                """,
                (str(confirmation_id), str(pending.action_id), str(pending.goal_id)),
            ) as cur:
                db_parents = list(dict.fromkeys(str(r[0]) for r in await cur.fetchall()))
            if db_parents:
                orig_source_event_id = db_parents[0]
                if not goal_src_ids:
                    goal_src_ids = tuple(db_parents)
        outcome_source_ids: tuple[str, ...] = tuple(
            dict.fromkeys(pid for pid in (orig_source_event_id, *goal_src_ids) if pid is not None)
        )

        req_conf = self._policy.confidence_floor_for_tool(pending.tool_name)
        conf, _status_reason = await self._goals.approve_confirmation(
            confirmation_id,
            approver_person_id=approver_person_id,
            approver_confidence=approver_confidence,
            required_confidence=req_conf,
            actions=self._actions,
            bus=bus,
            now=ts,
        )
        if conf is None:
            return None
        action = await self._actions.get(conf.action_id)
        if action is None:
            return None
        canon_args = canonicalize_tool_arguments(action.tool_name, action.arguments)
        if canon_args != action.arguments:
            action = action.model_copy(update={"arguments": canon_args})
        goal = self._goals.get_goal(conf.goal_id) or (
            None if is_eph else await self._store.get_goal(conf.goal_id)
        )
        vis_scope = goal.visibility_scope if goal is not None else "household"
        approver_tier = PermissionTier.OWNER if approver_is_owner else None
        if approver_tier is None and approver_person_id is not None:
            tiers = await self._store.get_person_tiers((approver_person_id,))
            approver_tier = tiers.get(approver_person_id)
        scopes = (
            allowed_scopes
            if allowed_scopes is not None
            else await self._fallback_allowed_scopes(
                sit,
                speaker_person_id=approver_person_id,
                speaker_permission=approver_tier,
                identity_confidence=approver_confidence,
            )
        )

        auth_action = await self._actions.transition(
            action,
            ActionState.AUTHORIZED,
            receipt_summary=f"approved_by:{approver_person_id}",
            now=ts,
        )
        return await self._invoke_authorized_action(
            action=auth_action,
            caller_person_id=approver_person_id,
            caller_is_owner=approver_is_owner,
            stream_id=conf.stream_id,
            visibility_scope=vis_scope,
            allowed_scopes=scopes,
            source_event_id=orig_source_event_id,
            source_event_ids=outcome_source_ids,
            ephemeral=is_eph,
            now=ts,
        )

    async def reconcile_startup_unknowns(self, recovered: list[ActionRecord]) -> int:
        """Attempt read-back reconciliation on startup-recovered OUTCOME_UNKNOWN actions (Review N4)."""
        reconciled_count = 0
        for act in recovered:
            goal = self._goals.get_goal(act.goal_id) or await self._store.get_goal(act.goal_id)
            stream_id = goal.stream_id if goal is not None else "room:default"
            sit = self._world_state.get_situation(stream_id)
            ent = await self._reconcile_outcome_unknown(
                act,
                stream_id=stream_id,
                ephemeral=(sit.capture_policy == CapturePolicy.NO_STORE),
            )
            if ent is not None:
                reconciled_count += 1
        return reconciled_count

    async def _invoke_authorized_action(
        self,
        *,
        action: ActionRecord,
        caller_person_id: str | None,
        caller_is_owner: bool,
        stream_id: str,
        visibility_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str | None,
        source_event_ids: tuple[str, ...] = (),
        ephemeral: bool,
        now: datetime,
    ) -> ToolExecutionOutcome:
        lineage_ids: tuple[str, ...] = source_event_ids or (
            (source_event_id,) if source_event_id is not None else ()
        )
        # Write-ahead transition BEFORE invoking external tool
        exec_action = await self._actions.transition(action, ActionState.EXECUTING, now=now)
        try:
            entity_update: tuple[str, dict[str, Any]] | None = None
            if exec_action.toolset == "personal":
                payload = await self.personal.invoke(
                    exec_action.tool_name,
                    exec_action.arguments,
                    caller_person_id=caller_person_id,
                    stream_id=stream_id,
                    visibility_scope=visibility_scope,
                    allowed_scopes=allowed_scopes,
                    goal_id=exec_action.goal_id,
                    source_event_id=source_event_id,
                    caller_is_owner=caller_is_owner,
                    ephemeral=ephemeral,
                    now=now,
                )
            elif exec_action.toolset == "home":
                payload, entity_update = await self.home.invoke(
                    exec_action.tool_name,
                    exec_action.arguments,
                )
            else:
                raise ValueError(f"Unsupported toolset: {exec_action.toolset}")

            reconciled_ent: ObservedEntityState | None = None
            if entity_update is not None:
                eid, state_dict = entity_update
                reconciled_ent = ObservedEntityState(
                    entity_id=eid,
                    state=state_dict,
                    source=f"{exec_action.toolset}_mcp",
                    observed_at=utc_now(),
                )
                await self._world_state.update_observed_entity(
                    stream_id, reconciled_ent, ephemeral=ephemeral
                )

            receipt = json.dumps(payload, sort_keys=True)
            done = await self._actions.transition(
                exec_action, ActionState.SUCCEEDED, receipt_summary=receipt
            )
            return ToolExecutionOutcome(
                action=done,
                decision=PolicyDecision.ALLOW,
                reason="executed_ok",
                result_payload=payload,
                reconciled_entity=reconciled_ent,
                source_event_ids=lineage_ids,
            )

        except TimeoutError as exc:
            unknown = await self._actions.transition(
                exec_action,
                ActionState.OUTCOME_UNKNOWN,
                receipt_summary=f"timeout: {exc}",
            )
            reconciled = await self._reconcile_outcome_unknown(
                unknown,
                stream_id=stream_id,
                caller_person_id=caller_person_id,
                allowed_scopes=allowed_scopes,
                ephemeral=ephemeral,
            )
            return ToolExecutionOutcome(
                action=unknown,
                decision=PolicyDecision.ALLOW,
                reason="outcome_unknown_timeout",
                reconciled_entity=reconciled,
                source_event_ids=lineage_ids,
            )
        except asyncio.CancelledError:
            await asyncio.shield(
                self._actions.transition(
                    exec_action,
                    ActionState.OUTCOME_UNKNOWN,
                    receipt_summary="cancelled_while_executing",
                )
            )
            raise
        except Exception as exc:  # noqa: BLE001 — fail-closed boundary: never strand action in EXECUTING
            failed = await self._actions.transition(
                exec_action,
                ActionState.FAILED,
                receipt_summary=f"{type(exc).__name__}: {exc}",
            )
            return ToolExecutionOutcome(
                action=failed,
                decision=PolicyDecision.ALLOW,
                reason=f"tool_failed: {type(exc).__name__}: {exc}",
                source_event_ids=lineage_ids,
            )

    async def _reconcile_outcome_unknown(
        self,
        action: ActionRecord,
        *,
        stream_id: str,
        caller_person_id: str | None = None,
        allowed_scopes: tuple[str, ...] | None = None,
        ephemeral: bool = False,
    ) -> ObservedEntityState | None:
        """Read authoritative device/reminder state back into OBSERVED_ENTITIES after timeout (§9)."""
        is_eph = (
            ephemeral
            or self._world_state.get_situation(stream_id).capture_policy == CapturePolicy.NO_STORE
        )
        hint = action.reconciliation_hint or ""
        if hint.startswith("read_back:home."):
            read_tool = hint.removeprefix("read_back:")
            canon_args = canonicalize_tool_arguments(action.tool_name, action.arguments)
            read_args = {k: canon_args[k] for k in ("room", "door") if k in canon_args}
            try:
                _, entity_update = await self.home.invoke(read_tool, read_args)
            except Exception:  # noqa: BLE001 — best-effort read-back must never mask original timeout
                return None
            if entity_update is None:
                return None
            eid, state_dict = entity_update
            entity = ObservedEntityState(
                entity_id=eid,
                state=state_dict,
                source="home_mcp_reconciliation",
                observed_at=utc_now(),
            )
            await self._world_state.update_observed_entity(stream_id, entity, ephemeral=is_eph)
            return entity

        if hint == "read_back:personal.list_reminders":
            try:
                payload = await self.personal.invoke(
                    "personal.list_reminders",
                    {},
                    caller_person_id=caller_person_id,
                    stream_id=stream_id,
                    allowed_scopes=allowed_scopes,
                    ephemeral=is_eph,
                )
            except Exception:  # noqa: BLE001
                return None
            return ObservedEntityState(
                entity_id=f"personal.reminders:{caller_person_id or 'unknown'}",
                state={"count": len(payload.get("reminders", []))},
                source="personal_mcp_reconciliation",
                observed_at=utc_now(),
            )

        return None
