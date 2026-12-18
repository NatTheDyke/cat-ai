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

from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import ActionState, PermissionTier, PolicyDecision, utc_now
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
)
from cat_ai.schemas.state import ObservedEntityState
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    allowed_visibility_scopes,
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
        is_eph = ephemeral or self._goals.is_ephemeral(goal.goal_id)

        # Derive target_resource strictly in code from tool_name + arguments (Review N7)
        derived_res = derive_target_resource(
            call.tool_name,
            call.arguments,
            caller_person_id=speaker_person_id,
            reminder_owner_lookup=self.personal.get_reminder_owner,
        )
        normalized_call = call.model_copy(update={"target_resource": derived_res})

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
                action=denied, decision=PolicyDecision.DENY, reason=eval_res.reason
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
            )

        # Compute audience-filtered scopes for read tools like personal.list_reminders (CRITICAL-2)
        scopes = allowed_scopes
        if scopes is None:
            sit = self._world_state.get_situation(goal.stream_id)
            scopes = allowed_visibility_scopes(sit)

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
        now: datetime | None = None,
    ) -> ToolExecutionOutcome | None:
        """Validate PendingConfirmation (approver, confidence, TTL, goal_version) and execute."""
        ts = now or utc_now()
        pending = self._goals.get_confirmation(confirmation_id)
        if pending is None:
            return None
        req_conf = self._policy.confidence_floor_for_tool(pending.tool_name)
        conf, _status_reason = await self._goals.approve_confirmation(
            confirmation_id,
            approver_person_id=approver_person_id,
            approver_confidence=approver_confidence,
            required_confidence=req_conf,
            now=ts,
        )
        if conf is None:
            return None
        action = await self._actions.get(conf.action_id)
        if action is None:
            return None
        goal = self._goals.get_goal(conf.goal_id) or await self._store.get_goal(conf.goal_id)
        vis_scope = goal.visibility_scope if goal is not None else "household"
        is_eph = self._goals.is_ephemeral(conf.goal_id)
        scopes = allowed_scopes
        if scopes is None:
            sit = self._world_state.get_situation(conf.stream_id)
            scopes = allowed_visibility_scopes(sit)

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
            source_event_id=None,
            ephemeral=is_eph,
            now=ts,
        )

    async def reconcile_startup_unknowns(self, recovered: list[ActionRecord]) -> int:
        """Attempt read-back reconciliation on startup-recovered OUTCOME_UNKNOWN actions (Review N4)."""
        reconciled_count = 0
        for act in recovered:
            goal = self._goals.get_goal(act.goal_id) or await self._store.get_goal(act.goal_id)
            stream_id = goal.stream_id if goal is not None else "room:default"
            ent = await self._reconcile_outcome_unknown(act, stream_id=stream_id)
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
        ephemeral: bool,
        now: datetime,
    ) -> ToolExecutionOutcome:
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
                if not ephemeral:
                    await self._world_state.update_observed_entity(stream_id, reconciled_ent)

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
            )
            return ToolExecutionOutcome(
                action=unknown,
                decision=PolicyDecision.ALLOW,
                reason="outcome_unknown_timeout",
                reconciled_entity=reconciled,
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
            )

    async def _reconcile_outcome_unknown(
        self,
        action: ActionRecord,
        *,
        stream_id: str,
        caller_person_id: str | None = None,
        allowed_scopes: tuple[str, ...] | None = None,
    ) -> ObservedEntityState | None:
        """Read authoritative device/reminder state back into OBSERVED_ENTITIES after timeout (§9)."""
        hint = action.reconciliation_hint or ""
        if hint.startswith("read_back:home."):
            read_tool = hint.removeprefix("read_back:")
            room_arg = {"room": action.arguments["room"]} if "room" in action.arguments else {}
            try:
                _, entity_update = await self.home.invoke(read_tool, room_arg)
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
            await self._world_state.update_observed_entity(stream_id, entity)
            return entity

        if hint == "read_back:personal.list_reminders":
            try:
                payload = await self.personal.invoke(
                    "personal.list_reminders",
                    {},
                    caller_person_id=caller_person_id,
                    stream_id=stream_id,
                    allowed_scopes=allowed_scopes,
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
