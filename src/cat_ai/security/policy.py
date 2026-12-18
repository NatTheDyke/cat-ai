"""
Deterministic 3-Question Security Policy Engine, Taint Model & Audience Visibility
(ARCHITECTURE.md v2.2 §6).

Security decisions and `target_resource` identifiers are computed strictly in Python code —
never trusted from LLM-generated fields.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cat_ai.config import ResourceAclRule, SecurityConfig
from cat_ai.schemas.common import PermissionTier, PolicyDecision, ToolRiskTier
from cat_ai.schemas.executive import DirectToolCallSpec, GoalRecord, PreApprovedAction
from cat_ai.schemas.state import SituationalState
from cat_ai.state.world_state import WindowTurn

_TIER_RANK: dict[PermissionTier, int] = {
    PermissionTier.UNTRUSTED: 0,
    PermissionTier.GUEST: 1,
    PermissionTier.HOUSEHOLD: 2,
    PermissionTier.OWNER: 3,
}

_RISK_MIN_TIER: dict[ToolRiskTier, PermissionTier] = {
    ToolRiskTier.READ_ONLY: PermissionTier.GUEST,
    ToolRiskTier.LOW_IMPACT_WRITE: PermissionTier.HOUSEHOLD,
    ToolRiskTier.MEDIUM_IMPACT_WRITE: PermissionTier.HOUSEHOLD,
    ToolRiskTier.HIGH_RISK_WRITE: PermissionTier.OWNER,
}


def derive_target_resource(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    caller_person_id: str | None = None,
    reminder_owner_lookup: Callable[[str], str | None] | None = None,
) -> str:
    """
    Deterministically derive the canonical `target_resource` strictly from tool_name + arguments
    (ignoring any LLM-supplied `target_resource` to prevent ACL spoofing — Review N7).
    """
    if tool_name in ("home.get_thermostat", "home.set_thermostat"):
        room = str(arguments.get("room", "living_room")).strip().lower() or "living_room"
        return f"home.thermostat:{room}"
    if tool_name in ("home.get_lights", "home.toggle_light"):
        room = arguments.get("room")
        if room is not None and str(room).strip():
            return f"home.light:{str(room).strip().lower()}"
        return "home.light:*"
    if tool_name == "home.unlock_door":
        door = str(arguments.get("door", "front")).strip().lower() or "front"
        return f"home.lock:{door}"
    if tool_name == "home.disarm_alarm":
        return "home.alarm:main"
    if tool_name in ("personal.create_reminder", "personal.list_reminders"):
        return f"personal.reminder:{caller_person_id or 'unknown'}"
    if tool_name == "personal.delete_reminder":
        rid = str(arguments.get("reminder_id", "")).strip()
        owner = reminder_owner_lookup(rid) if (rid and reminder_owner_lookup is not None) else None
        return f"personal.reminder:{owner or caller_person_id or 'unknown'}"
    return f"{tool_name}:unknown"


@dataclass(frozen=True)
class PolicyEvaluation:
    decision: PolicyDecision
    risk_tier: ToolRiskTier
    reason: str
    derived_resource: str = ""
    required_approver_ids: tuple[str, ...] = ()
    confirmation_ttl_sec: int = 120
    matched_preapproved: bool = False


def allowed_visibility_scopes(situation: SituationalState) -> tuple[str, ...]:
    """
    Compute permitted memory visibility scopes strictly from audience_mode (§6.3).
    `private:<person_id>` is NEVER permitted in `partial_unknown` rooms or multi-member channels!
    """
    base = [f"stream:{situation.stream_id}", "public"]
    if situation.audience_mode == "private_dm" and len(situation.known_audience_ids) == 1:
        peer = situation.known_audience_ids[0]
        return (f"private:{peer}", "household", *base)
    if (
        situation.audience_mode == "complete_member_list"
        and len(situation.known_audience_ids) == 1
    ):
        only_member = situation.known_audience_ids[0]
        return (f"private:{only_member}", "household", *base)
    # Shared or unknown-bystander stream: never surface private:<person_id>
    return ("household", *base)


def compute_turn_taint(
    *,
    recent_turns: tuple[WindowTurn, ...],
    speaker_permission: PermissionTier,
    identity_confidence: float,
    has_untrusted_worker: bool = False,
    has_untrusted_memory: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """
    Compute complete context_tainted flag across all 4 untrusted sources (§6.2):
    1. external_untrusted worker outputs
    2. recalled external_untrusted memories
    3. recent guest / untrusted speakers in the adjacency window
    4. unverified speakers / chat-bridge users (identity_confidence < 0.80)
    """
    sources: list[str] = []
    if has_untrusted_worker:
        sources.append("external_untrusted_worker")
    if has_untrusted_memory:
        sources.append("external_untrusted_memory")
    if speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED):
        sources.append(f"speaker_tier:{speaker_permission.value}")
    if identity_confidence < 0.80:
        sources.append(f"low_identity_confidence:{identity_confidence:.2f}")
    if any(
        t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
        and not t.is_efference_copy
        for t in recent_turns
    ):
        sources.append("untrusted_speaker_in_window")
    return (len(sources) > 0, tuple(sources))


def matches_preapproved(
    call: DirectToolCallSpec,
    grant: PreApprovedAction,
    *,
    derived_resource: str | None = None,
) -> bool:
    """Exact match on toolset, tool_name, derived target_resource, and arguments."""
    res = derived_resource if derived_resource is not None else call.target_resource
    return (
        call.toolset == grant.toolset
        and call.tool_name == grant.tool_name
        and res == grant.target_resource
        and call.arguments == grant.arguments
    )


class SecurityPolicyEngine:
    """Deterministic 3-question MCP authorization engine (Identity + Permission/ACL + Intent)."""

    def __init__(self, security_cfg: SecurityConfig) -> None:
        self._cfg = security_cfg

    def risk_tier_for(self, tool_name: str) -> ToolRiskTier:
        # Fail closed: unknown tools default to HIGH_RISK_WRITE
        return self._cfg.tool_risk_tiers.get(tool_name, ToolRiskTier.HIGH_RISK_WRITE)

    def _match_resource_acl(self, resource: str) -> tuple[str, ResourceAclRule] | None:
        """Return the most specific matching ACL rule (exact/longest pattern first)."""
        matched: list[tuple[int, str, ResourceAclRule]] = []
        for pattern, rule in self._cfg.resource_acls.items():
            if fnmatch.fnmatchcase(resource, pattern):
                specificity = (1000 if "*" not in pattern else 0) + len(pattern.replace("*", ""))
                matched.append((specificity, pattern, rule))
        if not matched:
            return None
        matched.sort(key=lambda item: item[0], reverse=True)
        _, pat, rule = matched[0]
        return pat, rule

    def _check_resource_acl(
        self,
        *,
        resource: str,
        is_write: bool,
        speaker_person_id: str | None,
        speaker_permission: PermissionTier,
    ) -> str | None:
        """Return denial reason if per-resource ACL rejects the caller, else None."""
        found = self._match_resource_acl(resource)
        if found is None:
            return None
        pattern, rule = found
        required_tier = rule.write if is_write else rule.read
        if _TIER_RANK[speaker_permission] < _TIER_RANK[required_tier]:
            return (
                f"Resource ACL denied ({pattern}): {'write' if is_write else 'read'} on "
                f"{resource} requires {required_tier.value}, caller is {speaker_permission.value}."
            )
        if rule.owner_scoped and speaker_permission != PermissionTier.OWNER:
            target_owner = resource.split(":", 1)[1] if ":" in resource else ""
            if not speaker_person_id or target_owner != speaker_person_id:
                return (
                    f"Resource ACL denied ({pattern}): {resource} is owner-scoped and cannot "
                    f"be accessed by {speaker_person_id or 'unknown'}."
                )
        return None

    def can_preapprove(
        self,
        *,
        call: DirectToolCallSpec,
        speaker_person_id: str | None = None,
        speaker_permission: PermissionTier,
        identity_confidence: float,
        context_tainted: bool,
        reminder_owner_lookup: Callable[[str], str | None] | None = None,
    ) -> bool:
        """
        PreApprovedAction grants may ONLY be frozen on an UNTAINTED turn by a speaker
        who holds permission, per-resource ACL, and confidence for the tool (never HIGH_RISK_WRITE).
        """
        if context_tainted:
            return False
        risk = self.risk_tier_for(call.tool_name)
        if risk == ToolRiskTier.HIGH_RISK_WRITE:
            return False
        min_tier = _RISK_MIN_TIER[risk]
        min_conf = self._cfg.identity_confidence_floors[risk]
        if _TIER_RANK[speaker_permission] < _TIER_RANK[min_tier] or identity_confidence < min_conf:
            return False
        derived_res = derive_target_resource(
            call.tool_name,
            call.arguments,
            caller_person_id=speaker_person_id,
            reminder_owner_lookup=reminder_owner_lookup,
        )
        acl_denial = self._check_resource_acl(
            resource=derived_res,
            is_write=(risk != ToolRiskTier.READ_ONLY),
            speaker_person_id=speaker_person_id,
            speaker_permission=speaker_permission,
        )
        return acl_denial is None

    def evaluate(
        self,
        *,
        call: DirectToolCallSpec,
        speaker_person_id: str | None,
        speaker_permission: PermissionTier,
        identity_confidence: float,
        context_tainted: bool,
        goal: GoalRecord | None,
        owners: tuple[str, ...],
        reminder_owner_lookup: Callable[[str], str | None] | None = None,
    ) -> PolicyEvaluation:
        risk = self.risk_tier_for(call.tool_name)
        min_tier = _RISK_MIN_TIER[risk]
        min_conf = self._cfg.identity_confidence_floors[risk]
        # Always derive target_resource in code from tool_name + arguments (never trust LLM field!)
        derived_res = derive_target_resource(
            call.tool_name,
            call.arguments,
            caller_person_id=speaker_person_id,
            reminder_owner_lookup=reminder_owner_lookup,
        )

        # Question 1 & 2: Identity confidence + static RBAC tier + per-resource ACL
        if _TIER_RANK[speaker_permission] < _TIER_RANK[min_tier]:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                risk_tier=risk,
                derived_resource=derived_res,
                reason=(
                    f"Permission denied: {call.tool_name} ({risk.value}) requires "
                    f"{min_tier.value}, caller is {speaker_permission.value}."
                ),
            )
        if identity_confidence < min_conf:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                risk_tier=risk,
                derived_resource=derived_res,
                reason=(
                    f"Identity confidence too low ({identity_confidence:.2f} < {min_conf:.2f}) "
                    f"for {call.tool_name}."
                ),
            )
        acl_denial = self._check_resource_acl(
            resource=derived_res,
            is_write=(risk != ToolRiskTier.READ_ONLY),
            speaker_person_id=speaker_person_id,
            speaker_permission=speaker_permission,
        )
        if acl_denial is not None:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                risk_tier=risk,
                derived_resource=derived_res,
                reason=acl_denial,
            )

        # Read-only tools allowed once RBAC + confidence + ACL pass
        if risk == ToolRiskTier.READ_ONLY:
            return PolicyEvaluation(
                decision=PolicyDecision.ALLOW,
                risk_tier=risk,
                derived_resource=derived_res,
                reason="read_only_allowed",
            )

        # HIGH_RISK_WRITE ALWAYS requires fresh owner confirmation (even untainted or preapproved!)
        if risk == ToolRiskTier.HIGH_RISK_WRITE:
            approvers = owners if owners else ((speaker_person_id,) if speaker_person_id else ())
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_REQUIRED,
                risk_tier=risk,
                derived_resource=derived_res,
                reason="high_risk_write_always_requires_owner_confirmation",
                required_approver_ids=approvers,
                confirmation_ttl_sec=self._cfg.confirmation.high_risk_ttl_sec,
            )

        # LOW_IMPACT_WRITE / MEDIUM_IMPACT_WRITE
        if not context_tainted:
            return PolicyEvaluation(
                decision=PolicyDecision.ALLOW,
                risk_tier=risk,
                derived_resource=derived_res,
                reason="untainted_authorized_write",
            )

        # Question 3 (Tainted write): allow ONLY if exact match in untainted goal.preapproved_actions
        if goal is not None:
            for grant in goal.preapproved_actions:
                if matches_preapproved(call, grant, derived_resource=derived_res):
                    return PolicyEvaluation(
                        decision=PolicyDecision.ALLOW,
                        risk_tier=risk,
                        derived_resource=derived_res,
                        reason="matched_untainted_preapproved_action",
                        matched_preapproved=True,
                    )

        # Otherwise force fresh action-bound confirmation from an authorized approver
        approvers = (
            (speaker_person_id,)
            if (speaker_person_id and _TIER_RANK[speaker_permission] >= _TIER_RANK[min_tier])
            else owners
        )
        return PolicyEvaluation(
            decision=PolicyDecision.CONFIRM_REQUIRED,
            risk_tier=risk,
            derived_resource=derived_res,
            reason="tainted_write_outside_preapproved_grants",
            required_approver_ids=approvers,
            confirmation_ttl_sec=self._cfg.confirmation.default_ttl_sec,
        )
