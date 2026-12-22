"""
MCPRegistry: fixed canonical Executive tool definitions wired strictly through
SecurityPolicyEngine (code-derived target_resource + live RBAC/ACLs + confidence floors),
Durable Side-Effect Gate (NO_STORE blocks writes), atomic BEGIN IMMEDIATE ActionLedger
dispatch claims, bounded PreApprovedAction consumption, PendingConfirmations, and
Decision-2-safe OutcomeUnknown reconciliation (ARCHITECTURE.md v2.3 §6.2, §6.3, §7.3, §9).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from cat_ai.bus.event_bus import EventBus
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import (
    ACTIVE_GOAL_STATUSES,
    GoalManager,
    confirmation_proposal_label,
)
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    IdentityBasis,
    InformationLabel,
    PermissionTier,
    PolicyDecision,
    ToolRiskTier,
    utc_now,
)
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
)
from cat_ai.schemas.state import ObservedEntityState, SituationalState
from cat_ai.security.context_assembler import (
    combine_labels,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    allowed_visibility_scopes,
    canonicalize_tool_arguments,
    derive_target_resource,
    is_sender_admitted_to_stream,
)
from cat_ai.state.world_state import WorldStateManager

_TIER_RANK: dict[PermissionTier, int] = {
    PermissionTier.UNTRUSTED: 0,
    PermissionTier.GUEST: 1,
    PermissionTier.HOUSEHOLD: 2,
    PermissionTier.OWNER: 3,
}


@dataclass(frozen=True)
class ToolExecutionOutcome:
    action: ActionRecord
    decision: PolicyDecision
    reason: str
    result_payload: dict[str, Any] | None = None
    pending_confirmation: PendingConfirmation | None = None
    reconciled_entity: ObservedEntityState | None = None
    source_event_ids: tuple[str, ...] = ()
    # P4-1: combined label of the stored content `result_payload` returns (a listed reminder's
    # text), or None when the result carries none. Receipt prompts and replies fold it in.
    result_label: InformationLabel | None = None


# P4-1: what a receipt shows in place of a legacy (pre-v6) reminder's text, which has no label.
WITHHELD_REMINDER_TEXT = "[text withheld: reminder has no recorded label]"


def _content_label(
    *labels: InformationLabel | None, extra_source_ids: Sequence[str] = ()
) -> InformationLabel | None:
    """
    The label a call's stored output inherits: its context's labels combined, or None. A call's
    extra sources (the worker output or recalled memory a proposal came from, which the action
    record is linked to) join its `source_ids`, so stored output is linked to them as well
    (P4B-1).
    """
    present = [lbl for lbl in labels if lbl is not None]
    if not present:
        return None
    combined = combine_labels(present, retention_class="derived")
    if extra_source_ids:
        combined = combined.model_copy(
            update={
                "source_ids": tuple(
                    dict.fromkeys([*combined.source_ids, *(s for s in extra_source_ids if s)])
                )
            }
        )
    return combined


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
        enabled_toolsets: frozenset[str] | Sequence[str] | None = None,
    ) -> None:
        self._store = store
        self._policy = policy
        self._goals = goals
        self._actions = actions
        self._world_state = world_state
        self.personal = personal_server
        self.home = home_server
        self.enabled_toolsets: frozenset[str] = (
            frozenset(enabled_toolsets)
            if enabled_toolsets is not None
            else frozenset({"personal", "home"})
        )
        self._meta_by_name: dict[str, dict[str, Any]] = {}
        for spec in self._enabled_tool_specs():
            self._meta_by_name[spec["tool_name"]] = spec

    def _enabled_tool_specs(self) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        if "personal" in self.enabled_toolsets:
            specs.extend(self.personal.tool_specs())
        if "home" in self.enabled_toolsets:
            specs.extend(self.home.tool_specs())
        return specs

    def _is_tool_enabled(self, toolset: str, tool_name: str) -> bool:
        if toolset not in self.enabled_toolsets:
            return False
        prefix = tool_name.split(".", 1)[0] if "." in tool_name else ""
        return not (prefix in ("personal", "home") and prefix not in self.enabled_toolsets)

    def fixed_executive_tool_prompt_block(self) -> str:
        """
        Fixed canonical ordering of enabled Executive fast tools for Executive's static prefix.
        Never reorders or toggles dynamically so llama-server KV prefix stays 100% cached.
        """
        lines = ["Available fast MCP tools (call ONLY via stance='execute_tools'):"]
        for spec in self._enabled_tool_specs():
            lines.append(
                f"  - [{spec['toolset']}] {spec['tool_name']}({json.dumps(spec['args'], sort_keys=True)})"
            )
        return "\n".join(lines)

    async def _resolve_live_permission(
        self,
        person_id: str | None,
        passed_permission: PermissionTier,
    ) -> PermissionTier:
        """
        Re-check live static permission tier from SQLite `persons` so mid-turn permission
        revocation blocks dispatch (fail-closed: most restrictive of live DB and passed tier).
        """
        if not person_id:
            return passed_permission
        person = await self._store.get_person(person_id)
        if person is None:
            return passed_permission
        if _TIER_RANK[person.permission_tier] < _TIER_RANK[passed_permission]:
            return person.permission_tier
        return passed_permission

    @staticmethod
    def _validate_dispatch_context(
        *,
        sit: SituationalState,
        acting_person_id: str | None,
        acting_confidence: float,
        acting_identity_basis: IdentityBasis = "authenticated",
        expected_audience_revision: int | None = None,
        bound_audience_revisions: tuple[int | None, ...] = (),
        labels: tuple[InformationLabel | None, ...],
        now: datetime,
    ) -> str | None:
        """
        Enforce HIGH-6 / P6-CRIT-1 dispatch invariants prior to proposal and prior to atomic claim:
        1. No expired InformationLabel (`information_label_expired`)
        2. Current stream admission (`sender_no_longer_admitted_to_stream`)
        3. ALL bound `audience_revision` values (caller AND goal) unchanged
           (`audience_revision_changed_before_dispatch`) — caller revision NEVER shadows goal revision!
        """
        for lbl in labels:
            if lbl is not None and not label_not_expired(lbl, now=now):
                return "information_label_expired"
        if not is_sender_admitted_to_stream(
            sit,
            speaker_person_id=acting_person_id,
            identity_confidence=acting_confidence,
            identity_basis=acting_identity_basis,
        ):
            return "sender_no_longer_admitted_to_stream"
        for rev in (expected_audience_revision, *bound_audience_revisions):
            if rev is not None and sit.audience_revision != rev:
                return "audience_revision_changed_before_dispatch"
        return None

    @staticmethod
    def _synthetic_blocked_action(
        *,
        goal: GoalRecord,
        call: DirectToolCallSpec,
        state: ActionState,
        reason: str,
        meta: dict[str, Any],
        ts: datetime,
    ) -> ActionRecord:
        return ActionRecord(
            idempotency_key=f"{goal.goal_id}:v{goal.goal_version}:{call.tool_name}:blocked",
            goal_id=goal.goal_id,
            goal_version=goal.goal_version,
            toolset=call.toolset,
            tool_name=call.tool_name,
            target_resource=call.target_resource,
            arguments=dict(call.arguments),
            state=state,
            receipt_summary=reason,
            reversible=bool(meta.get("reversible", False)),
            reconciliation_hint=meta.get("reconciliation_hint"),
            created_at=ts,
            updated_at=ts,
        )

    async def _fallback_allowed_scopes(
        self,
        sit: SituationalState,
        *,
        speaker_person_id: str | None = None,
        speaker_permission: PermissionTier | None = None,
        identity_confidence: float = 1.0,
        identity_basis: IdentityBasis = "authenticated",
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
                    or t.identity_basis != "authenticated"
                    or t.speaker_person_id is None
                    or t.speaker_person_id not in sit.known_audience_ids
                )
                for t in recent
            )
            speaker_verified_member = (
                identity_basis == "authenticated"
                and speaker_person_id is not None
                and speaker_person_id in sit.known_audience_ids
                and speaker_permission != PermissionTier.UNTRUSTED
                and identity_confidence >= 0.80
                and not has_untrusted_recent
            )
        room_has_untrusted = False
        if sit.audience_mode == "partial_unknown":
            if (
                identity_basis != "authenticated"
                or speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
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
                        or t.identity_basis != "authenticated"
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
        identity_basis: IdentityBasis = "authenticated",
        allowed_scopes: tuple[str, ...] | None = None,
        source_event_id: str | None = None,
        extra_source_ids: Sequence[str] = (),
        ephemeral: bool = False,
        effective_label: InformationLabel | None = None,
        expected_audience_revision: int | None = None,
        is_internal_goal_resume: bool = False,
        now: datetime | None = None,
    ) -> ToolExecutionOutcome:
        ts = now or utc_now()
        meta = self._meta_by_name.get(call.tool_name, {})
        sit = self._world_state.get_situation(goal.stream_id)
        risk = self._policy.risk_tier_for(call.tool_name)
        is_write = risk != ToolRiskTier.READ_ONLY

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

        call_source_ids: tuple[str, ...] = (source_event_id,) if source_event_id is not None else ()
        label_source_ids = effective_label.source_ids if effective_label is not None else ()
        norm_extra_source_ids: tuple[str, ...] = tuple(
            dict.fromkeys(str(sid) for sid in extra_source_ids if sid)
        )
        fence_source_ids: tuple[str, ...] = tuple(
            dict.fromkeys(
                [
                    *call_source_ids,
                    *label_source_ids,
                    *norm_extra_source_ids,
                    *self._goals.source_events_for_goal(goal.goal_id),
                ]
            )
        )

        # 0. Pre-proposal privacy fence check
        if self._store.is_fenced([str(goal.goal_id), *fence_source_ids]):
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=goal,
                    call=normalized_call,
                    state=ActionState.CANCELLED,
                    reason="purged_by_privacy_fence",
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason="purged_by_privacy_fence",
                source_event_ids=call_source_ids,
            )

        # 0b. Disabled toolset gate (fail-closed: never propose, confirm, or invoke disabled MCP servers)
        if not self._is_tool_enabled(normalized_call.toolset, normalized_call.tool_name):
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=goal,
                    call=normalized_call,
                    state=ActionState.DENIED,
                    reason="toolset_disabled",
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason="toolset_disabled",
                source_event_ids=call_source_ids,
            )

        # 1. Durable Side-Effect Gate (P2, P6): NO_STORE / ephemeral contexts NEVER dispatch writes!
        label_blocks_store = effective_label is not None and not label_permits_persistence(
            effective_label
        )
        goal_label_blocks_store = goal.label is not None and not label_permits_persistence(
            goal.label
        )
        is_eph = (
            ephemeral
            or self._goals.is_ephemeral(goal.goal_id)
            or sit.capture_policy == CapturePolicy.NO_STORE
            or label_blocks_store
            or goal_label_blocks_store
        )
        if is_write and is_eph:
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=goal,
                    call=normalized_call,
                    state=ActionState.DENIED,
                    reason="durable_side_effect_blocked_under_no_store",
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason="durable_side_effect_blocked_under_no_store",
                source_event_ids=call_source_ids,
            )

        # 2. Reload CURRENT GoalRecord from authoritative store/manager (ADD-1, P6)
        if goal.status not in ACTIVE_GOAL_STATUSES:
            reason = f"goal_inactive:{goal.status}"
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=goal,
                    call=normalized_call,
                    state=ActionState.CANCELLED,
                    reason=reason,
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason=reason,
                source_event_ids=call_source_ids,
            )

        fresh_goal = (
            self._goals.get_goal(goal.goal_id)
            if is_eph
            else await self._goals.refresh_goal_from_store(goal.goal_id)
        )
        if fresh_goal is None:
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=goal,
                    call=normalized_call,
                    state=ActionState.CANCELLED,
                    reason="goal_not_found",
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason="goal_not_found",
                source_event_ids=call_source_ids,
            )
        if fresh_goal.status not in ACTIVE_GOAL_STATUSES:
            reason = f"goal_inactive:{fresh_goal.status}"
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=fresh_goal,
                    call=normalized_call,
                    state=ActionState.CANCELLED,
                    reason=reason,
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason=reason,
                source_event_ids=call_source_ids,
            )
        if fresh_goal.goal_version != goal.goal_version:
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=fresh_goal,
                    call=normalized_call,
                    state=ActionState.CANCELLED,
                    reason="stale_goal_version",
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason="stale_goal_version",
                source_event_ids=call_source_ids,
            )
        if (
            is_write
            and fresh_goal.label is not None
            and not label_permits_persistence(fresh_goal.label)
        ):
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=fresh_goal,
                    call=normalized_call,
                    state=ActionState.DENIED,
                    reason="durable_side_effect_blocked_under_no_store",
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason="durable_side_effect_blocked_under_no_store",
                source_event_ids=call_source_ids,
            )

        # 2b. Pre-evaluation/proposal HIGH-6 / P6-CRIT-1 checks: label expiry, current stream
        # admission, and EVERY bound audience_revision (caller AND goal; ZERO invocations on drift!)
        acting_person_id = (
            fresh_goal.owner_person_id if is_internal_goal_resume else speaker_person_id
        )
        bound_revs = (
            expected_audience_revision,
            fresh_goal.audience_revision,
            goal.audience_revision,
            sit.audience_revision,
        )
        sit_pre = self._world_state.get_situation(fresh_goal.stream_id)
        pre_block_reason = self._validate_dispatch_context(
            sit=sit_pre,
            acting_person_id=acting_person_id,
            acting_confidence=identity_confidence,
            acting_identity_basis=identity_basis,
            bound_audience_revisions=bound_revs,
            labels=(effective_label, goal.label, fresh_goal.label),
            now=ts,
        )
        if pre_block_reason is not None:
            return ToolExecutionOutcome(
                action=self._synthetic_blocked_action(
                    goal=fresh_goal,
                    call=normalized_call,
                    state=ActionState.DENIED,
                    reason=pre_block_reason,
                    meta=meta,
                    ts=ts,
                ),
                decision=PolicyDecision.DENY,
                reason=pre_block_reason,
                source_event_ids=call_source_ids,
            )

        # 3. Revalidate live speaker permission & policy against FRESH goal (with live grants!)
        live_permission = await self._resolve_live_permission(speaker_person_id, speaker_permission)
        effective_tainted = context_tainted or (
            effective_label.context_tainted if effective_label is not None else False
        )
        owners = await self._store.list_owners()
        eval_res = self._policy.evaluate(
            call=normalized_call,
            speaker_person_id=speaker_person_id,
            speaker_permission=live_permission,
            identity_confidence=identity_confidence,
            context_tainted=effective_tainted,
            goal=fresh_goal,
            owners=owners,
            reminder_owner_lookup=self.personal.get_reminder_owner,
            is_internal_goal_resume=is_internal_goal_resume,
            now=ts,
            identity_basis=identity_basis,
        )

        # 4. Write-ahead proposal
        action = await self._actions.propose(
            goal_id=fresh_goal.goal_id,
            goal_version=fresh_goal.goal_version,
            call=normalized_call,
            reversible=bool(meta.get("reversible", False)),
            reconciliation_hint=meta.get("reconciliation_hint"),
            source_event_id=source_event_id,
            ephemeral=is_eph,
            now=ts,
        )
        if self._store.is_fenced(
            [str(action.action_id), str(fresh_goal.goal_id), *fence_source_ids]
        ):
            return ToolExecutionOutcome(
                action=action.model_copy(update={"state": ActionState.CANCELLED}),
                decision=PolicyDecision.DENY,
                reason="purged_by_privacy_fence",
                source_event_ids=call_source_ids,
            )

        # M2-P2 (C10.4): Record accurate classified derivation_edges from contributing
        # label/worker sources onto un-granted actions and pending confirmations so Decision 1
        # untrusted retention sweeps erase unexecuted proposals & GC expired anchors cleanly
        # while preserving executed pre-approved grant actions.
        edge_sources: tuple[str, ...] = (
            tuple(
                dict.fromkeys(
                    sid
                    for sid in (*label_source_ids, *norm_extra_source_ids)
                    if sid and sid != source_event_id and sid != str(fresh_goal.goal_id)
                )
            )
            if not is_eph
            else ()
        )
        edge_node_kinds: dict[str, str] | None = None
        action_edges_linked = False

        async def _link_edge_sources(child_id: str, child_kind: str) -> None:
            nonlocal edge_node_kinds
            if is_eph or not edge_sources:
                return
            if edge_node_kinds is None:
                edge_node_kinds = await self._store.classify_node_kinds(edge_sources)
            for pid in edge_sources:
                await self._store.add_derivation_edge(
                    parent_id=pid,
                    parent_kind=edge_node_kinds.get(pid, "short_term_event"),
                    child_id=child_id,
                    child_kind=child_kind,
                    now=ts,
                )

        if not is_eph and eval_res.matched_grant_id is None and edge_sources:
            await _link_edge_sources(str(action.action_id), "action_record")
            action_edges_linked = True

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
            if is_eph:
                denied = await self._actions.transition(
                    action,
                    ActionState.DENIED,
                    receipt_summary="durable_side_effect_blocked_under_no_store",
                    now=ts,
                )
                return ToolExecutionOutcome(
                    action=denied,
                    decision=PolicyDecision.DENY,
                    reason="durable_side_effect_blocked_under_no_store",
                    source_event_ids=call_source_ids,
                )
            summary = f"{normalized_call.tool_name}({json.dumps(normalized_call.arguments, sort_keys=True)})"
            conf = await self._goals.register_confirmation(
                action=action,
                stream_id=fresh_goal.stream_id,
                action_summary=summary,
                required_approver_ids=eval_res.required_approver_ids,
                reason=eval_res.reason,
                ttl_sec=eval_res.confirmation_ttl_sec,
                source_event_id=source_event_id,
                ephemeral=False,
                label=_content_label(
                    effective_label, fresh_goal.label, extra_source_ids=norm_extra_source_ids
                ),
                now=ts,
            )
            if self._goals.get_confirmation(conf.confirmation_id) is None:
                cancelled = await self._actions.transition(
                    action,
                    ActionState.CANCELLED,
                    receipt_summary="goal_cancelled_or_fenced",
                    now=ts,
                )
                return ToolExecutionOutcome(
                    action=cancelled,
                    decision=PolicyDecision.DENY,
                    reason="goal_cancelled_or_fenced",
                    source_event_ids=call_source_ids,
                )
            await _link_edge_sources(str(conf.confirmation_id), "pending_confirmation")
            return ToolExecutionOutcome(
                action=action,
                decision=PolicyDecision.CONFIRM_REQUIRED,
                reason=eval_res.reason,
                pending_confirmation=conf,
                source_event_ids=call_source_ids,
            )

        # 5. Linearization check right before atomic claim (catch mid-turn revocation/policy flip!)
        check_ts = now or utc_now()
        sit_now = self._world_state.get_situation(fresh_goal.stream_id)
        if is_write and sit_now.capture_policy == CapturePolicy.NO_STORE:
            if not action_edges_linked:
                await _link_edge_sources(str(action.action_id), "action_record")
                action_edges_linked = True
            denied = await self._actions.transition(
                action,
                ActionState.DENIED,
                receipt_summary="durable_side_effect_blocked_under_no_store",
                now=check_ts,
            )
            return ToolExecutionOutcome(
                action=denied,
                decision=PolicyDecision.DENY,
                reason="durable_side_effect_blocked_under_no_store",
                source_event_ids=call_source_ids,
            )

        step5_block_reason = self._validate_dispatch_context(
            sit=sit_now,
            acting_person_id=acting_person_id,
            acting_confidence=identity_confidence,
            acting_identity_basis=identity_basis,
            bound_audience_revisions=bound_revs,
            labels=(effective_label, goal.label, fresh_goal.label),
            now=check_ts,
        )
        if step5_block_reason is not None:
            if not action_edges_linked:
                await _link_edge_sources(str(action.action_id), "action_record")
                action_edges_linked = True
            denied = await self._actions.transition(
                action,
                ActionState.DENIED,
                receipt_summary=step5_block_reason,
                now=check_ts,
            )
            return ToolExecutionOutcome(
                action=denied,
                decision=PolicyDecision.DENY,
                reason=step5_block_reason,
                source_event_ids=call_source_ids,
            )

        live_perm_now = await self._resolve_live_permission(speaker_person_id, live_permission)
        if live_perm_now != live_permission:
            re_eval = self._policy.evaluate(
                call=normalized_call,
                speaker_person_id=speaker_person_id,
                speaker_permission=live_perm_now,
                identity_confidence=identity_confidence,
                context_tainted=effective_tainted,
                goal=fresh_goal,
                owners=await self._store.list_owners(),
                reminder_owner_lookup=self.personal.get_reminder_owner,
                is_internal_goal_resume=is_internal_goal_resume,
                now=ts,
                identity_basis=identity_basis,
            )
            if re_eval.decision != PolicyDecision.ALLOW:
                if not action_edges_linked:
                    await _link_edge_sources(str(action.action_id), "action_record")
                    action_edges_linked = True
                denied = await self._actions.transition(
                    action, ActionState.DENIED, receipt_summary=re_eval.reason, now=ts
                )
                return ToolExecutionOutcome(
                    action=denied,
                    decision=PolicyDecision.DENY,
                    reason=re_eval.reason,
                    source_event_ids=call_source_ids,
                )
            live_permission = live_perm_now

        # Compute audience-filtered scopes for read tools like personal.list_reminders (CRITICAL-2, C1)
        scopes = (
            allowed_scopes
            if allowed_scopes is not None
            else await self._fallback_allowed_scopes(
                sit_now,
                speaker_person_id=speaker_person_id,
                speaker_permission=live_permission,
                identity_confidence=identity_confidence,
                identity_basis=identity_basis,
            )
        )

        # 6. Atomic BEGIN IMMEDIATE claim BEFORE invoking MCP handler!
        claimed, claim_reason, exec_action = await self._actions.claim_for_execution(
            action=action,
            expected_goal_version=fresh_goal.goal_version,
            source_event_ids=fence_source_ids,
            require_grant_id=eval_res.matched_grant_id if is_write else None,
            is_read_only=(not is_write),
            now=ts,
        )

        if not claimed or exec_action is None:
            refreshed = (
                None if is_eph else await self._goals.refresh_goal_from_store(fresh_goal.goal_id)
            )
            # If a concurrent call exhausted the bounded grant on a still-active goal,
            # cleanly downgrade to CONFIRM_REQUIRED (ZERO duplicate tool invocations!).
            if (
                is_write
                and not is_eph
                and claim_reason in ("grant_exhausted", "grant_expired")
                and refreshed is not None
                and refreshed.status in ACTIVE_GOAL_STATUSES
                and refreshed.goal_version == fresh_goal.goal_version
            ):
                re_eval_grant = self._policy.evaluate(
                    call=normalized_call,
                    speaker_person_id=speaker_person_id,
                    speaker_permission=live_permission,
                    identity_confidence=identity_confidence,
                    context_tainted=effective_tainted,
                    goal=refreshed,
                    owners=await self._store.list_owners(),
                    reminder_owner_lookup=self.personal.get_reminder_owner,
                    is_internal_goal_resume=is_internal_goal_resume,
                    now=ts,
                    identity_basis=identity_basis,
                )
                if re_eval_grant.decision == PolicyDecision.CONFIRM_REQUIRED:
                    summary = (
                        f"{normalized_call.tool_name}("
                        f"{json.dumps(normalized_call.arguments, sort_keys=True)})"
                    )
                    conf = await self._goals.register_confirmation(
                        action=action,
                        stream_id=refreshed.stream_id,
                        action_summary=summary,
                        required_approver_ids=re_eval_grant.required_approver_ids,
                        reason=re_eval_grant.reason,
                        ttl_sec=re_eval_grant.confirmation_ttl_sec,
                        source_event_id=source_event_id,
                        ephemeral=False,
                        label=_content_label(
                            effective_label,
                            refreshed.label,
                            extra_source_ids=norm_extra_source_ids,
                        ),
                        now=ts,
                    )
                    if self._goals.get_confirmation(conf.confirmation_id) is not None:
                        if not action_edges_linked:
                            await _link_edge_sources(str(action.action_id), "action_record")
                            action_edges_linked = True
                        await _link_edge_sources(str(conf.confirmation_id), "pending_confirmation")
                        return ToolExecutionOutcome(
                            action=action,
                            decision=PolicyDecision.CONFIRM_REQUIRED,
                            reason=re_eval_grant.reason,
                            pending_confirmation=conf,
                            source_event_ids=call_source_ids,
                        )

            if not action_edges_linked:
                await _link_edge_sources(str(action.action_id), "action_record")
                action_edges_linked = True
            cancelled = await self._actions.transition(
                action, ActionState.CANCELLED, receipt_summary=claim_reason, now=ts
            )
            return ToolExecutionOutcome(
                action=cancelled,
                decision=PolicyDecision.DENY,
                reason="purged_by_privacy_fence" if claim_reason == "fenced" else claim_reason,
                source_event_ids=call_source_ids,
            )

        # Immediately sync GoalManager RAM cache so subsequent calls in the SAME batch observe
        # decremented remaining_uses (0) before they evaluate!
        if not is_eph:
            await self._goals.refresh_goal_from_store(fresh_goal.goal_id)

        return await self._invoke_claimed_action(
            exec_action=exec_action,
            caller_person_id=speaker_person_id,
            caller_is_owner=(live_permission == PermissionTier.OWNER),
            stream_id=fresh_goal.stream_id,
            visibility_scope=fresh_goal.visibility_scope,
            allowed_scopes=scopes,
            source_event_id=source_event_id,
            source_event_ids=call_source_ids,
            fence_source_ids=fence_source_ids,
            is_read_only=(not is_write),
            ephemeral=is_eph,
            content_label=_content_label(
                effective_label, fresh_goal.label, extra_source_ids=norm_extra_source_ids
            ),
            now=ts,
        )

    async def execute_approved_confirmation(
        self,
        confirmation_id: UUID,
        *,
        approver_person_id: str | None,
        approver_is_owner: bool = False,
        approver_confidence: float = 1.0,
        approver_permission: PermissionTier | None = None,
        approver_identity_basis: IdentityBasis = "authenticated",
        allowed_scopes: tuple[str, ...] | None = None,
        expected_audience_revision: int | None = None,
        effective_label: InformationLabel | None = None,
        bus: EventBus | None = None,
        now: datetime | None = None,
    ) -> ToolExecutionOutcome | None:
        """
        Revalidate PendingConfirmation against live goal, live approver permission/ACL,
        authenticated identity basis (A-C1), stream admission, bound audience_revision,
        label expiry, durable side-effect gate, and privacy fence, then atomically claim
        & consume the confirmation inside SQLite's `BEGIN IMMEDIATE` transaction before
        invoking MCP.
        """
        # A-C1: Voice-only attribution or unverified identity can NEVER approve a confirmation.
        if approver_identity_basis != "authenticated":
            return None
        ts = now or utc_now()
        pending = self._goals.get_confirmation(confirmation_id)
        if pending is None:
            return None
        if not self._is_tool_enabled(pending.toolset, pending.tool_name):
            return None

        sit = self._world_state.get_situation(pending.stream_id)
        risk = self._policy.risk_tier_for(pending.tool_name)
        is_write = risk != ToolRiskTier.READ_ONLY

        is_eph = (
            self._goals.is_ephemeral(pending.goal_id)
            or self._goals.is_confirmation_ephemeral(confirmation_id)
            or sit.capture_policy == CapturePolicy.NO_STORE
            or (pending.label is not None and not label_permits_persistence(pending.label))
        )
        # Durable Side-Effect Gate: never execute writes under NO_STORE / ephemeral mode
        if is_write and is_eph:
            return None

        # Pre-approval HIGH-6 / P6-CRIT-1 checks (before consuming/approving confirmation)
        cached_goal = self._goals.get_goal(pending.goal_id)
        if (
            self._validate_dispatch_context(
                sit=sit,
                acting_person_id=approver_person_id,
                acting_confidence=approver_confidence,
                acting_identity_basis=approver_identity_basis,
                bound_audience_revisions=(
                    expected_audience_revision,
                    cached_goal.audience_revision if cached_goal is not None else None,
                ),
                labels=(
                    effective_label,
                    cached_goal.label if cached_goal is not None else None,
                    pending.label,
                ),
                now=ts,
            )
            is not None
        ):
            return None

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
        # P4B-1: the proposal's own sources (worker output, recalled memory) count too, so a
        # forgotten source fences the approval and lineage reaches the approved output.
        proposal_src_ids = pending.label.source_ids if pending.label is not None else ()
        outcome_source_ids: tuple[str, ...] = tuple(
            dict.fromkeys(
                pid
                for pid in (orig_source_event_id, *goal_src_ids, *proposal_src_ids)
                if pid is not None
            )
        )

        # Fence check before approval/dispatch
        if self._store.is_fenced(
            [
                str(confirmation_id),
                str(pending.action_id),
                str(pending.goal_id),
                *outcome_source_ids,
            ]
        ):
            return None

        # Live approver RBAC / ACL / confidence revalidation (catches revocation after confirm creation!)
        person_rec = (
            await self._store.get_person(approver_person_id)
            if approver_person_id is not None
            else None
        )
        if person_rec is not None:
            live_tier = person_rec.permission_tier
            if (
                approver_permission is not None
                and _TIER_RANK[approver_permission] < _TIER_RANK[live_tier]
            ):
                live_tier = approver_permission
        else:
            live_tier = approver_permission or (
                PermissionTier.OWNER if approver_is_owner else PermissionTier.UNTRUSTED
            )
        effective_is_owner = live_tier == PermissionTier.OWNER

        req_conf = self._policy.confidence_floor_for_tool(pending.tool_name)
        # Validate confirmation (expiry, approver list, confidence, active goal_version)
        # WITHOUT deleting durable SQLite confirmation before atomic claim!
        conf, _status_reason = await self._goals.approve_confirmation(
            confirmation_id,
            approver_person_id=approver_person_id,
            approver_confidence=approver_confidence,
            required_confidence=req_conf,
            actions=self._actions,
            bus=bus,
            consume=is_eph,
            now=ts,
        )
        if conf is None:
            return None

        # Re-check live RBAC & per-resource ACL against the canonical pending tool call
        canon_pending_args = canonicalize_tool_arguments(conf.tool_name, conf.arguments)
        derived_pending_res = derive_target_resource(
            conf.tool_name,
            canon_pending_args,
            caller_person_id=approver_person_id,
            reminder_owner_lookup=self.personal.get_reminder_owner,
        )
        pending_spec = DirectToolCallSpec(
            toolset="personal" if conf.toolset == "personal" else "home",
            tool_name=conf.tool_name,
            target_resource=derived_pending_res,
            arguments=canon_pending_args,
        )
        live_eval = self._policy.evaluate(
            call=pending_spec,
            speaker_person_id=approver_person_id,
            speaker_permission=live_tier,
            identity_confidence=approver_confidence,
            context_tainted=False,
            goal=None,
            owners=await self._store.list_owners(),
            reminder_owner_lookup=self.personal.get_reminder_owner,
            now=ts,
            identity_basis=approver_identity_basis,
        )
        if live_eval.decision == PolicyDecision.DENY:
            return None

        fresh_goal = (
            self._goals.get_goal(conf.goal_id)
            if is_eph
            else await self._goals.refresh_goal_from_store(conf.goal_id)
        )
        if (
            fresh_goal is None
            or fresh_goal.status not in ACTIVE_GOAL_STATUSES
            or fresh_goal.goal_version != conf.goal_version
        ):
            return None
        if (
            is_write
            and fresh_goal.label is not None
            and not label_permits_persistence(fresh_goal.label)
        ):
            return None

        # Pre-claim HIGH-6 / P6-CRIT-1 linearization checks (label expiry, stream admission, audience_revision)
        check_ts = now or utc_now()
        sit_now = self._world_state.get_situation(conf.stream_id)
        if is_write and sit_now.capture_policy == CapturePolicy.NO_STORE:
            return None
        if (
            self._validate_dispatch_context(
                sit=sit_now,
                acting_person_id=approver_person_id,
                acting_confidence=approver_confidence,
                acting_identity_basis=approver_identity_basis,
                bound_audience_revisions=(
                    expected_audience_revision,
                    fresh_goal.audience_revision,
                    sit.audience_revision,
                ),
                labels=(effective_label, fresh_goal.label, conf.label),
                now=check_ts,
            )
            is not None
        ):
            return None

        action = await self._actions.get(conf.action_id)
        if action is None:
            return None
        canon_args = canonicalize_tool_arguments(action.tool_name, action.arguments)
        if canon_args != action.arguments:
            action = action.model_copy(update={"arguments": canon_args})

        vis_scope = fresh_goal.visibility_scope
        scopes = (
            allowed_scopes
            if allowed_scopes is not None
            else await self._fallback_allowed_scopes(
                sit_now,
                speaker_person_id=approver_person_id,
                speaker_permission=live_tier,
                identity_confidence=approver_confidence,
                identity_basis=approver_identity_basis,
            )
        )

        # Atomic BEGIN IMMEDIATE claim + confirmation consumption (at-most-once execution!)
        claimed, claim_reason, exec_action = await self._actions.claim_for_execution(
            action=action,
            expected_goal_version=conf.goal_version,
            source_event_ids=outcome_source_ids,
            consume_confirmation_id=None if is_eph else conf.confirmation_id,
            is_read_only=(not is_write),
            now=ts,
        )
        if not claimed or exec_action is None:
            if not is_eph and (
                claim_reason
                in (
                    "confirmation_not_found",
                    "confirmation_expired",
                    "confirmation_consume_failed",
                    "stale_goal_version",
                    "goal_not_found",
                    "goal_tombstoned",
                    "fenced",
                )
                or claim_reason.startswith("goal_status_")
            ):
                await self._goals.finalize_consumed_confirmation(
                    conf.confirmation_id,
                    goal_id=conf.goal_id,
                    update_goal_status=False,
                    now=ts,
                )
                await self._goals.refresh_goal_from_store(conf.goal_id)
            return None

        if not is_eph:
            await self._goals.finalize_consumed_confirmation(
                conf.confirmation_id,
                goal_id=conf.goal_id,
                update_goal_status=True,
                now=ts,
            )

        return await self._invoke_claimed_action(
            exec_action=exec_action,
            caller_person_id=approver_person_id,
            caller_is_owner=effective_is_owner,
            stream_id=conf.stream_id,
            visibility_scope=vis_scope,
            allowed_scopes=scopes,
            source_event_id=orig_source_event_id,
            source_event_ids=outcome_source_ids,
            fence_source_ids=outcome_source_ids,
            is_read_only=(not is_write),
            ephemeral=is_eph,
            # P4B-1: the approver's "yes" does not relabel the proposal: its label is folded in.
            content_label=_content_label(
                effective_label, fresh_goal.label, confirmation_proposal_label(conf, fresh_goal)
            ),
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

    async def _invoke_claimed_action(
        self,
        *,
        exec_action: ActionRecord,
        caller_person_id: str | None,
        caller_is_owner: bool,
        stream_id: str,
        visibility_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str | None,
        source_event_ids: tuple[str, ...] = (),
        fence_source_ids: tuple[str, ...] = (),
        is_read_only: bool = False,
        ephemeral: bool,
        content_label: InformationLabel | None = None,
        now: datetime,
    ) -> ToolExecutionOutcome:
        """
        Invoke the MCP handler strictly AFTER `claim_for_execution` has committed `EXECUTING`
        (and outside any SQLite transaction), then complete via Decision-2-safe `complete_claimed`.

        P4-1: `content_label` is the label the calling context ran under; a created reminder
        stores it. A reminder listing is admitted item by item before its receipt is stored
        (`_admit_reminder_listing`), and the admitted items' sources are linked to the action.
        """
        lineage_ids: tuple[str, ...] = source_event_ids or (
            (source_event_id,) if source_event_id is not None else ()
        )
        fence_check_ids = [
            str(exec_action.action_id),
            str(exec_action.goal_id),
            *(fence_source_ids or lineage_ids),
        ]
        try:
            entity_update: tuple[str, dict[str, Any]] | None = None
            if not self._is_tool_enabled(exec_action.toolset, exec_action.tool_name):
                raise ValueError(f"Disabled toolset: {exec_action.toolset}")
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
                    label=content_label,
                    now=now,
                )
            elif exec_action.toolset == "home":
                payload, entity_update = await self.home.invoke(
                    exec_action.tool_name,
                    exec_action.arguments,
                )
            else:
                raise ValueError(f"Unsupported toolset: {exec_action.toolset}")

            fenced_after = self._store.is_fenced(fence_check_ids)
            if is_read_only:
                cur_goal = (
                    self._goals.get_goal(exec_action.goal_id)
                    if ephemeral
                    else await self._goals.refresh_goal_from_store(exec_action.goal_id)
                )
                goal_cancelled_during_read = (
                    cur_goal is None
                    or cur_goal.status not in ACTIVE_GOAL_STATUSES
                    or cur_goal.goal_version != exec_action.goal_version
                )
                if fenced_after or goal_cancelled_during_read:
                    _ok, completed = await self._actions.complete_claimed(
                        exec_action,
                        ActionState.SUCCEEDED,
                        receipt_summary=None if fenced_after else "read_suppressed_goal_cancelled",
                    )
                    reason = (
                        "purged_by_privacy_fence" if fenced_after else "goal_cancelled_during_read"
                    )
                    return ToolExecutionOutcome(
                        action=completed
                        or exec_action.model_copy(update={"state": ActionState.CANCELLED}),
                        decision=PolicyDecision.DENY,
                        reason=reason,
                        result_payload=None,
                        reconciled_entity=None,
                        source_event_ids=lineage_ids,
                    )

            result_label: InformationLabel | None = None
            if exec_action.tool_name == "personal.list_reminders":
                payload, result_label = self._admit_reminder_listing(
                    payload, allowed_scopes=allowed_scopes, now=now
                )
                if result_label is not None and not ephemeral:
                    await self._link_result_sources(
                        exec_action, result_label, skip=lineage_ids, now=now
                    )

            receipt = json.dumps(payload, sort_keys=True)
            ok, done = await self._actions.complete_claimed(
                exec_action,
                ActionState.SUCCEEDED,
                receipt_summary=receipt,
            )

            # Locked Decision 2 (P4): if purged while EXECUTING (fenced or safety stub redacted),
            # never restore erased data into world_state or publish suppressed payloads!
            was_redacted_stub = done is not None and done.redacted_reason is not None
            if fenced_after or was_redacted_stub or not ok:
                safe_action = done or exec_action.model_copy(
                    update={
                        "state": ActionState.OUTCOME_UNKNOWN,
                        "arguments": {},
                        "receipt_summary": None,
                    }
                )
                return ToolExecutionOutcome(
                    action=safe_action,
                    decision=PolicyDecision.DENY,
                    reason="purged_by_privacy_fence",
                    result_payload=None,
                    reconciled_entity=None,
                    source_event_ids=lineage_ids,
                )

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

            return ToolExecutionOutcome(
                action=done,
                decision=PolicyDecision.ALLOW,
                reason="executed_ok",
                result_payload=payload,
                reconciled_entity=reconciled_ent,
                source_event_ids=lineage_ids,
                result_label=result_label,
            )

        except TimeoutError as exc:
            _ok, unknown = await self._actions.complete_claimed(
                exec_action,
                ActionState.OUTCOME_UNKNOWN,
                receipt_summary=f"timeout: {exc}",
            )
            unknown_act = unknown or exec_action.model_copy(
                update={"state": ActionState.OUTCOME_UNKNOWN}
            )
            fenced_after = self._store.is_fenced(fence_check_ids) or (
                unknown_act.redacted_reason is not None
            )
            reconciled = (
                None
                if fenced_after
                else await self._reconcile_outcome_unknown(
                    unknown_act,
                    stream_id=stream_id,
                    caller_person_id=caller_person_id,
                    allowed_scopes=allowed_scopes,
                    ephemeral=ephemeral,
                )
            )
            return ToolExecutionOutcome(
                action=unknown_act,
                decision=PolicyDecision.DENY if fenced_after else PolicyDecision.ALLOW,
                reason="purged_by_privacy_fence" if fenced_after else "outcome_unknown_timeout",
                reconciled_entity=reconciled,
                source_event_ids=lineage_ids,
            )
        except asyncio.CancelledError:
            await asyncio.shield(
                self._actions.complete_claimed(
                    exec_action,
                    ActionState.OUTCOME_UNKNOWN,
                    receipt_summary="cancelled_while_executing",
                )
            )
            raise
        except Exception as exc:  # noqa: BLE001 — fail-closed boundary: never strand action in EXECUTING
            _ok, failed = await self._actions.complete_claimed(
                exec_action,
                ActionState.FAILED,
                receipt_summary=f"{type(exc).__name__}: {exc}",
            )
            failed_act = failed or exec_action.model_copy(update={"state": ActionState.FAILED})
            fenced_after = self._store.is_fenced(fence_check_ids) or (
                failed_act.redacted_reason is not None
            )
            return ToolExecutionOutcome(
                action=failed_act,
                decision=PolicyDecision.DENY if fenced_after else PolicyDecision.ALLOW,
                reason=(
                    "purged_by_privacy_fence"
                    if fenced_after
                    else f"tool_failed: {type(exc).__name__}: {exc}"
                ),
                source_event_ids=lineage_ids,
            )

    def _admit_reminder_listing(
        self,
        payload: dict[str, Any],
        *,
        allowed_scopes: tuple[str, ...],
        now: datetime,
    ) -> tuple[dict[str, Any], InformationLabel | None]:
        """
        P4-1 (exact admission, I-01): admit each listed reminder by the label it was created
        under before its text can reach a receipt prompt or the stored receipt. A reminder
        whose label the current audience may not read, whose label has expired, or whose
        sources are fenced is dropped. A legacy reminder (no recorded label) keeps its ID and
        due time, its text is withheld, and it counts as tainted. Returns the filtered payload
        and the combined label of what it still carries (None when it carries no reminder).
        """
        items = payload.get("reminders")
        if not isinstance(items, list):
            return payload, None
        kept: list[dict[str, Any]] = []
        labels: list[InformationLabel] = []
        for item in items:
            rid = str(item.get("reminder_id", ""))
            label = self.personal.get_reminder_label(rid)
            if label is None:
                kept.append({**item, "text": WITHHELD_REMINDER_TEXT})
                labels.append(
                    InformationLabel(
                        visibility_constraints=(str(item.get("visibility_scope", "")),),
                        capture_policy=CapturePolicy.NORMAL,
                        provenance="inferred",
                        context_tainted=True,
                        retention_class="derived",
                        content_expires_at=None,
                        source_ids=(),
                    )
                )
                continue
            if (
                not label_permitted_for_audience(label, allowed_scopes)
                or not label_not_expired(label, now=now)
                or self._store.is_fenced([rid, *label.source_ids])
            ):
                continue
            kept.append(item)
            labels.append(label)
        filtered = {**payload, "reminders": kept}
        return filtered, (combine_labels(labels, retention_class="derived") if labels else None)

    async def _link_result_sources(
        self,
        action: ActionRecord,
        result_label: InformationLabel,
        *,
        skip: Sequence[str],
        now: datetime,
    ) -> None:
        """
        P4-1: link the sources of the stored content a read returned to its action record, so
        the retention sweep and forgetting reach the stored receipt along with that content.
        """
        skip_ids = {*skip, str(action.goal_id)}
        sources = [sid for sid in result_label.source_ids if sid and sid not in skip_ids]
        if not sources:
            return
        kinds = await self._store.classify_node_kinds(sources)
        for sid in sources:
            await self._store.add_derivation_edge(
                parent_id=sid,
                parent_kind=kinds.get(sid, "short_term_event"),
                child_id=str(action.action_id),
                child_kind="action_record",
                now=now,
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
        if hint.startswith("read_back:home.") and "home" in self.enabled_toolsets:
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

        if hint == "read_back:personal.list_reminders" and "personal" in self.enabled_toolsets:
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
