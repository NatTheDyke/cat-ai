"""
Deterministic 3-Question Security Policy Engine, Taint Model & Audience Visibility
(ARCHITECTURE.md v2.2 §6).

Security decisions are computed strictly in Python code — never trusted from LLM fields.
"""

from __future__ import annotations

from dataclasses import dataclass

from cat_ai.config import SecurityConfig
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


@dataclass(frozen=True)
class PolicyEvaluation:
    decision: PolicyDecision
    risk_tier: ToolRiskTier
    reason: str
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


def matches_preapproved(call: DirectToolCallSpec, grant: PreApprovedAction) -> bool:
    """Exact match on toolset, tool_name, target_resource, and arguments."""
    return (
        call.toolset == grant.toolset
        and call.tool_name == grant.tool_name
        and call.target_resource == grant.target_resource
        and call.arguments == grant.arguments
    )


class SecurityPolicyEngine:
    """Deterministic 3-question MCP authorization engine (Identity + Permission + Intent)."""

    def __init__(self, security_cfg: SecurityConfig) -> None:
        self._cfg = security_cfg

    def risk_tier_for(self, tool_name: str) -> ToolRiskTier:
        # Fail closed: unknown tools default to HIGH_RISK_WRITE
        return self._cfg.tool_risk_tiers.get(tool_name, ToolRiskTier.HIGH_RISK_WRITE)

    def can_preapprove(
        self,
        *,
        call: DirectToolCallSpec,
        speaker_permission: PermissionTier,
        identity_confidence: float,
        context_tainted: bool,
    ) -> bool:
        """
        PreApprovedAction grants may ONLY be frozen on an UNTAINTED turn by a speaker
        who holds permission & confidence for the tool (and never bypass HIGH_RISK_WRITE).
        """
        if context_tainted:
            return False
        risk = self.risk_tier_for(call.tool_name)
        if risk == ToolRiskTier.HIGH_RISK_WRITE:
            return False
        min_tier = _RISK_MIN_TIER[risk]
        min_conf = self._cfg.identity_confidence_floors[risk]
        return (
            _TIER_RANK[speaker_permission] >= _TIER_RANK[min_tier]
            and identity_confidence >= min_conf
        )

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
    ) -> PolicyEvaluation:
        risk = self.risk_tier_for(call.tool_name)
        min_tier = _RISK_MIN_TIER[risk]
        min_conf = self._cfg.identity_confidence_floors[risk]

        # Question 1 & 2: Identity confidence + static RBAC permission tier
        if _TIER_RANK[speaker_permission] < _TIER_RANK[min_tier]:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                risk_tier=risk,
                reason=(
                    f"Permission denied: {call.tool_name} ({risk.value}) requires "
                    f"{min_tier.value}, caller is {speaker_permission.value}."
                ),
            )
        if identity_confidence < min_conf:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                risk_tier=risk,
                reason=(
                    f"Identity confidence too low ({identity_confidence:.2f} < {min_conf:.2f}) "
                    f"for {call.tool_name}."
                ),
            )

        # Read-only tools allowed once RBAC + confidence pass
        if risk == ToolRiskTier.READ_ONLY:
            return PolicyEvaluation(
                decision=PolicyDecision.ALLOW,
                risk_tier=risk,
                reason="read_only_allowed",
            )

        # HIGH_RISK_WRITE ALWAYS requires fresh owner confirmation (even untainted or preapproved!)
        if risk == ToolRiskTier.HIGH_RISK_WRITE:
            approvers = owners if owners else ((speaker_person_id,) if speaker_person_id else ())
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_REQUIRED,
                risk_tier=risk,
                reason="high_risk_write_always_requires_owner_confirmation",
                required_approver_ids=approvers,
                confirmation_ttl_sec=self._cfg.confirmation.high_risk_ttl_sec,
            )

        # LOW_IMPACT_WRITE / MEDIUM_IMPACT_WRITE
        if not context_tainted:
            return PolicyEvaluation(
                decision=PolicyDecision.ALLOW,
                risk_tier=risk,
                reason="untainted_authorized_write",
            )

        # Question 3 (Tainted write): allow ONLY if exact match in untainted goal.preapproved_actions
        if goal is not None:
            for grant in goal.preapproved_actions:
                if matches_preapproved(call, grant):
                    return PolicyEvaluation(
                        decision=PolicyDecision.ALLOW,
                        risk_tier=risk,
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
            reason="tainted_write_outside_preapproved_grants",
            required_approver_ids=approvers,
            confirmation_ttl_sec=self._cfg.confirmation.default_ttl_sec,
        )
