"""
Deterministic 3-Question Security Policy Engine, Verified Stream Admission,
Taint Model & Audience Visibility (ARCHITECTURE.md v2.3 §6).

Security decisions, canonical arguments, and `target_resource` identifiers are computed
strictly in Python code — never trusted from LLM-generated fields.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from cat_ai.config import ResourceAclRule, SecurityConfig
from cat_ai.schemas.common import (
    CapturePolicy,
    IdentityBasis,
    PermissionTier,
    PolicyDecision,
    ToolRiskTier,
    utc_now,
)
from cat_ai.schemas.executive import DirectToolCallSpec, GoalRecord, PreApprovedAction
from cat_ai.schemas.state import SituationalState

if TYPE_CHECKING:
    from cat_ai.perception.identity import ResolvedIdentity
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
        raw_room = arguments.get("room")
        room = (
            str(raw_room).strip().lower()
            if raw_room is not None and str(raw_room).strip()
            else "living_room"
        )
        return f"home.thermostat:{room}"
    if tool_name == "home.toggle_light":
        raw_room = arguments.get("room")
        room = (
            str(raw_room).strip().lower()
            if raw_room is not None and str(raw_room).strip()
            else "living_room"
        )
        return f"home.light:{room}"
    if tool_name == "home.get_lights":
        raw_room = arguments.get("room")
        if raw_room is not None and str(raw_room).strip():
            return f"home.light:{str(raw_room).strip().lower()}"
        return "home.light:*"
    if tool_name == "home.unlock_door":
        raw_door = arguments.get("door")
        door = (
            str(raw_door).strip().lower()
            if raw_door is not None and str(raw_door).strip()
            else "front"
        )
        return f"home.lock:{door}"
    if tool_name == "home.disarm_alarm":
        return "home.alarm:main"
    if tool_name in ("personal.create_reminder", "personal.list_reminders"):
        return f"personal.reminder:{caller_person_id or 'unknown'}"
    if tool_name == "personal.delete_reminder":
        raw_rid = arguments.get("reminder_id")
        rid = str(raw_rid).strip() if raw_rid is not None else ""
        owner = reminder_owner_lookup(rid) if (rid and reminder_owner_lookup is not None) else None
        return f"personal.reminder:{owner or caller_person_id or 'unknown'}"
    return f"{tool_name}:unknown"


def canonicalize_tool_arguments(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """
    Canonicalize tool arguments for strict exact-grant matching (Phase 2 readiness + HIGH-2):
    fills known default keys (e.g. room='living_room') so omitted defaults match cleanly.
    """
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


@dataclass(frozen=True)
class PolicyEvaluation:
    decision: PolicyDecision
    risk_tier: ToolRiskTier
    reason: str
    derived_resource: str = ""
    required_approver_ids: tuple[str, ...] = ()
    confirmation_ttl_sec: int = 120
    matched_preapproved: bool = False
    matched_grant_id: UUID | None = None


def is_sender_admitted_to_stream(
    situation: SituationalState,
    *,
    speaker_person_id: str | None,
    identity_confidence: float,
    min_confidence: float = 0.80,
    identity_basis: IdentityBasis = "authenticated",
) -> bool:
    """
    Verified sender admission predicate evaluated before Stage 0 shortcuts or context assembly
    (ARCHITECTURE.md v2.3 §6.4, A-C1):
    - On `private_dm` or `complete_member_list`: True iff `identity_basis == "authenticated"`,
      `speaker_person_id` is non-empty, `identity_confidence >= min_confidence`, and
      `speaker_person_id in situation.known_audience_ids`.
    - On `partial_unknown`: True (ambient rooms admit speakers into room sensing while
      visibility and control checks separately gate access).
    """
    if situation.audience_mode == "partial_unknown":
        return True
    if situation.audience_mode in ("private_dm", "complete_member_list"):
        return (
            identity_basis == "authenticated"
            and bool(speaker_person_id)
            and identity_confidence >= min_confidence
            and speaker_person_id in situation.known_audience_ids
        )
    return False


def can_issue_stream_control(
    situation: SituationalState,
    *,
    speaker_person_id: str | None,
    speaker_permission: PermissionTier,
    identity_confidence: float,
    control_kind: Literal["speech_stop", "goal_cancel", "confirm"],
    identity_basis: IdentityBasis = "authenticated",
) -> bool:
    """
    Control authority predicate (HIGH-5, ARCHITECTURE.md v2.3 §6.4 & §8.1, A-C1):
    - On `private_dm` or `complete_member_list`: MUST pass `is_sender_admitted_to_stream`
      (requiring `identity_basis == "authenticated"`) and not be `UNTRUSTED`.
      `confirm` additionally requires OWNER or HOUSEHOLD tier.
    - On `partial_unknown`:
      - `speech_stop`: allows local room playback stop (addressed-to-AI check still enforced).
      - `goal_cancel`: requires `identity_basis == "authenticated"`, verified `speaker_person_id`,
        non-UNTRUSTED tier, and confidence >= 0.75 (voice-only attribution NEVER cancels durable goals).
      - `confirm`: requires `identity_basis == "authenticated"`, verified `speaker_person_id`,
        OWNER or HOUSEHOLD tier, and confidence >= 0.75 (voice-only attribution NEVER confirms).
    """
    if situation.audience_mode in ("private_dm", "complete_member_list"):
        if not is_sender_admitted_to_stream(
            situation,
            speaker_person_id=speaker_person_id,
            identity_confidence=identity_confidence,
            identity_basis=identity_basis,
        ):
            return False
        if speaker_permission == PermissionTier.UNTRUSTED:
            return False
        if control_kind in ("speech_stop", "goal_cancel"):
            return True
        if control_kind == "confirm":
            return speaker_permission in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
        return False

    if situation.audience_mode == "partial_unknown":
        if control_kind == "speech_stop":
            return True
        if identity_basis != "authenticated":
            return False
        if control_kind == "goal_cancel":
            return (
                bool(speaker_person_id)
                and speaker_permission != PermissionTier.UNTRUSTED
                and identity_confidence >= 0.75
            )
        if control_kind == "confirm":
            return (
                bool(speaker_person_id)
                and speaker_permission in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                and identity_confidence >= 0.75
            )
        return False

    return False


def visibility_scope_for_capture(
    *,
    situation: SituationalState,
    speaker_person_id: str | None,
    speaker_permission: PermissionTier,
    identity_confidence: float,
    effective_capture: CapturePolicy,
    identity_basis: IdentityBasis = "authenticated",
) -> str:
    """
    Compute capture visibility scope enforcing confidence, authentication & physical audience
    floors (M7, §6.4, A-C1, A-C2):
    - When `situation.physical_audience_unverified` is True: NEVER assign `"household"` or
      `private:<person_id>` (silent bystander protection); always use `stream:<stream_id>`.
    - Never assign `private:<person_id>` or `"household"` unless `identity_basis == "authenticated"`,
      `speaker_person_id` is non-empty, and `identity_confidence >= 0.80`.
    """
    if situation.physical_audience_unverified:
        return f"stream:{situation.stream_id}"

    is_verified = (
        identity_basis == "authenticated"
        and bool(speaker_person_id)
        and speaker_permission != PermissionTier.UNTRUSTED
        and identity_confidence >= 0.80
    )
    is_trusted_verified = is_verified and speaker_permission in (
        PermissionTier.OWNER,
        PermissionTier.HOUSEHOLD,
    )

    if situation.audience_mode == "private_dm":
        if is_verified and speaker_person_id in situation.known_audience_ids:
            return f"private:{speaker_person_id}"
        return "public"

    if situation.audience_mode == "complete_member_list":
        if not (is_verified and speaker_person_id in situation.known_audience_ids):
            return "public"
        if (
            effective_capture == CapturePolicy.PRIVATE_ONLY
            or situation.capture_policy == CapturePolicy.PRIVATE_ONLY
        ):
            return f"private:{speaker_person_id}"
        return f"stream:{situation.stream_id}"

    if situation.audience_mode == "partial_unknown":
        if (
            effective_capture == CapturePolicy.PRIVATE_ONLY
            or situation.capture_policy == CapturePolicy.PRIVATE_ONLY
        ):
            if is_verified:
                return f"private:{speaker_person_id}"
            return f"stream:{situation.stream_id}"
        if is_trusted_verified:
            return "household"
        return f"stream:{situation.stream_id}"

    return "public"


def allowed_visibility_scopes(
    situation: SituationalState,
    *,
    all_members_trusted: bool = False,
    room_has_untrusted_present: bool = False,
    speaker_verified_member: bool = True,
) -> tuple[str, ...]:
    """
    Compute permitted memory visibility scopes strictly from audience_mode (§6.4, CRITICAL-2, A-C2):
    - When `situation.physical_audience_unverified` is True: ALWAYS withhold `private:*` and
      `"household"` regardless of recognized speaker or `audience_mode` (silent bystander
      protection), returning ONLY `(f"stream:{stream_id}", "public")`.
    - `private:<person_id>` is ONLY permitted in single-peer `private_dm` or 1-member
      `complete_member_list` when `speaker_verified_member=True`, NEVER in `partial_unknown`
      rooms, multi-member channels, or for unverified/non-member speakers.
    """
    base = [f"stream:{situation.stream_id}", "public"]
    if situation.physical_audience_unverified:
        return tuple(base)
    if situation.audience_mode == "private_dm":
        if not speaker_verified_member:
            return ("public",)
        scopes: list[str] = []
        if len(situation.known_audience_ids) == 1 and situation.known_audience_ids[0]:
            scopes.append(f"private:{situation.known_audience_ids[0]}")
        if len(situation.known_audience_ids) >= 1 and all_members_trusted:
            scopes.append("household")
        scopes.extend(base)
        return tuple(scopes)
    if situation.audience_mode == "complete_member_list":
        if not speaker_verified_member:
            return ("public",)
        scopes = []
        if len(situation.known_audience_ids) == 1 and situation.known_audience_ids[0]:
            scopes.append(f"private:{situation.known_audience_ids[0]}")
        if len(situation.known_audience_ids) >= 1 and all_members_trusted:
            scopes.append("household")
        scopes.extend(base)
        return tuple(scopes)
    # Shared physical room (partial_unknown): never surface private:<person_id>,
    # and withhold "household" whenever a guest, untrusted, or low-confidence speaker is present.
    if situation.audience_mode == "partial_unknown":
        if not room_has_untrusted_present:
            return ("household", *base)
        return tuple(base)
    return tuple(base)


def evaluate_stream_scopes(
    sit: SituationalState,
    *,
    member_tiers: Mapping[str, PermissionTier],
    current_speaker_id: str | None = None,
    current_speaker_tier: PermissionTier | None = None,
    current_speaker_confidence: float = 1.0,
    current_speaker_identity_basis: IdentityBasis = "authenticated",
    recent_turns: tuple[WindowTurn, ...] = (),
) -> tuple[str, ...]:
    """
    Compute audience-filtered visibility scopes enforcing full member & trust verification.
    `member_tiers` is the static tier of each `known_audience_ids` member, as the caller read
    it from storage (a member missing from it counts as untrusted for `"household"`).
    """
    all_trusted = False
    speaker_verified_member = True
    has_speaker_ctx = (
        current_speaker_id is not None
        or current_speaker_tier is not None
        or current_speaker_confidence < 1.0
        or current_speaker_identity_basis != "authenticated"
    )

    if sit.audience_mode in ("private_dm", "complete_member_list"):
        if len(sit.known_audience_ids) >= 1:
            all_trusted = all(
                member_tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                for pid in sit.known_audience_ids
            )
        if has_speaker_ctx and (
            not is_sender_admitted_to_stream(
                sit,
                speaker_person_id=current_speaker_id,
                identity_confidence=current_speaker_confidence,
                identity_basis=current_speaker_identity_basis,
            )
            or current_speaker_tier == PermissionTier.UNTRUSTED
        ):
            speaker_verified_member = False

        if speaker_verified_member and any(
            (not t.is_efference_copy)
            and (
                t.speaker_permission == PermissionTier.UNTRUSTED
                or t.identity_confidence < 0.80
                or t.identity_basis != "authenticated"
                or t.speaker_person_id is None
                or t.speaker_person_id not in sit.known_audience_ids
            )
            for t in recent_turns
        ):
            speaker_verified_member = False

    room_has_untrusted_present = False
    if sit.audience_mode == "partial_unknown":
        room_has_untrusted_present = (
            current_speaker_tier in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
            or current_speaker_confidence < 0.80
            or current_speaker_identity_basis != "authenticated"
            or any(
                (not t.is_efference_copy)
                and (
                    t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                    or t.identity_confidence < 0.80
                    or t.identity_basis != "authenticated"
                )
                for t in recent_turns
            )
        )

    return allowed_visibility_scopes(
        sit,
        all_members_trusted=all_trusted,
        room_has_untrusted_present=room_has_untrusted_present,
        speaker_verified_member=speaker_verified_member,
    )


def is_sender_admitted_for_turn(sit: SituationalState, ident: ResolvedIdentity) -> bool:
    """
    Stream admission for a percept: `is_sender_admitted_to_stream` (enforcing `identity_basis`),
    and an UNTRUSTED speaker is admitted only to a `partial_unknown` room.
    """
    admitted = is_sender_admitted_to_stream(
        sit,
        speaker_person_id=ident.person_id,
        identity_confidence=ident.identity_confidence,
        identity_basis=ident.identity_basis,
    )
    if not admitted:
        return False
    return (
        sit.audience_mode == "partial_unknown" or ident.permission_tier != PermissionTier.UNTRUSTED
    )


def audience_capped_read_tier(
    *,
    sit: SituationalState,
    ident: ResolvedIdentity,
    allowed_scopes: tuple[str, ...],
    recent_turns: tuple[WindowTurn, ...] = (),
) -> PermissionTier:
    """Compute audience-capped static READ ACL tier for present-state snapshots."""
    if "household" not in allowed_scopes or ident.identity_basis != "authenticated":
        return (
            PermissionTier.UNTRUSTED
            if ident.permission_tier == PermissionTier.UNTRUSTED
            else PermissionTier.GUEST
        )
    if ident.permission_tier == PermissionTier.OWNER and sit.audience_mode != "private_dm":
        has_non_owner_recent = any(
            (not t.is_efference_copy) and t.speaker_permission != PermissionTier.OWNER
            for t in recent_turns
        )
        has_other_audience = any(pid != ident.person_id for pid in sit.known_audience_ids)
        if has_non_owner_recent or has_other_audience:
            return PermissionTier.HOUSEHOLD
    return ident.permission_tier


def compute_turn_taint(
    *,
    recent_turns: tuple[WindowTurn, ...],
    speaker_permission: PermissionTier,
    identity_confidence: float,
    has_untrusted_worker: bool = False,
    has_untrusted_memory: bool = False,
    identity_basis: IdentityBasis = "authenticated",
) -> tuple[bool, tuple[str, ...]]:
    """
    Compute complete context_tainted flag across all untrusted sources (§6.2, HIGH-1, A-C1):
    1. external_untrusted worker outputs
    2. recalled external_untrusted memories
    3. recent guest / untrusted speakers in the adjacency window
    4. unverified speakers, low identity confidence (< 0.80), or non-authenticated identity basis
       (e.g. voice-only attribution) on current turn OR in window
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
    if identity_basis != "authenticated":
        sources.append(f"unauthenticated_identity_basis:{identity_basis}")
    if any(
        (
            t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
            or t.identity_confidence < 0.80
            or t.identity_basis != "authenticated"
        )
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
    speaker_person_id: str | None = None,
    require_same_authorizer: bool = True,
    goal_version: int | None = None,
    now: datetime | None = None,
) -> bool:
    """
    Exact match on toolset, tool_name, derived target_resource, canonicalized arguments
    (rejecting bool==int quirks), authorizer ownership, AND bounded grant lifecycle
    (`revoked_at`, `remaining_uses > 0`, `expires_at`, `goal_version` — v2.3 §6.2).
    """
    if grant.revoked_at is not None:
        return False
    if grant.remaining_uses <= 0:
        return False
    if grant.expires_at is not None and (now or utc_now()) >= grant.expires_at:
        return False
    if goal_version is not None and grant.goal_version != goal_version:
        return False
    if require_same_authorizer and (
        speaker_person_id is None or grant.authorized_by_person_id != speaker_person_id
    ):
        return False
    res = (
        derived_resource
        if derived_resource is not None
        else derive_target_resource(
            call.tool_name, call.arguments, caller_person_id=speaker_person_id
        )
    )
    canon_call = canonicalize_tool_arguments(call.tool_name, call.arguments)
    canon_grant = canonicalize_tool_arguments(grant.tool_name, grant.arguments)
    return (
        call.toolset == grant.toolset
        and call.tool_name == grant.tool_name
        and res == grant.target_resource
        and _strict_values_equal(canon_call, canon_grant)
    )


class SecurityPolicyEngine:
    """Deterministic 3-question MCP authorization engine (Identity + Permission/ACL + Intent)."""

    def __init__(self, security_cfg: SecurityConfig) -> None:
        self._cfg = security_cfg

    def risk_tier_for(self, tool_name: str) -> ToolRiskTier:
        # Fail closed: unknown tools default to HIGH_RISK_WRITE
        return self._cfg.tool_risk_tiers.get(tool_name, ToolRiskTier.HIGH_RISK_WRITE)

    def confidence_floor_for_tool(self, tool_name: str) -> float:
        """Return minimum identity_confidence required to authorize or confirm `tool_name`."""
        risk = self.risk_tier_for(tool_name)
        return self._cfg.identity_confidence_floors[risk]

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
        """Return denial reason if per-resource ACL rejects the caller, else None (fail-closed)."""
        if not self._cfg.resource_acls:
            return None
        found = self._match_resource_acl(resource)
        if found is None:
            # Fail closed for unknown/unmapped resources when ACLs are configured
            if speaker_permission != PermissionTier.OWNER:
                return (
                    f"Resource ACL denied (unmatched resource): {resource} requires owner "
                    f"permission, caller is {speaker_permission.value}."
                )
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

    def can_read_resource(
        self,
        resource: str,
        *,
        permission_tier: PermissionTier,
        speaker_person_id: str | None = None,
    ) -> bool:
        """Return True iff `permission_tier` satisfies the static per-resource READ ACL (C2)."""
        return (
            self._check_resource_acl(
                resource=resource,
                is_write=False,
                speaker_person_id=speaker_person_id,
                speaker_permission=permission_tier,
            )
            is None
        )

    def entity_read_filter(
        self,
        *,
        permission_tier: PermissionTier,
        speaker_person_id: str | None,
    ) -> Callable[[str], bool]:
        """
        The present-snapshot entity filter: `can_read_resource` at the audience-capped
        `permission_tier` (see `audience_capped_read_tier`), never the speaker's raw tier (C5).
        """

        def _can_read_entity(entity_id: str) -> bool:
            return self.can_read_resource(
                entity_id,
                permission_tier=permission_tier,
                speaker_person_id=speaker_person_id,
            )

        return _can_read_entity

    def can_preapprove(
        self,
        *,
        call: DirectToolCallSpec,
        speaker_person_id: str | None = None,
        speaker_permission: PermissionTier,
        identity_confidence: float,
        context_tainted: bool,
        reminder_owner_lookup: Callable[[str], str | None] | None = None,
        identity_basis: IdentityBasis = "authenticated",
    ) -> bool:
        """
        PreApprovedAction grants may ONLY be frozen on an UNTAINTED, AUTHENTICATED turn by a
        speaker who holds permission, per-resource ACL, and confidence for the tool (never
        HIGH_RISK_WRITE and never from voice-only attribution — A-C1).
        """
        if context_tainted or identity_basis != "authenticated":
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
        is_internal_goal_resume: bool = False,
        now: datetime | None = None,
        identity_basis: IdentityBasis = "authenticated",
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

        # A-C1: Non-authenticated identity basis (e.g. voice-only attribution) NEVER executes
        # persistent writes directly and NEVER consumes PreApprovedAction grants. It may only
        # propose a bound confirmation to be approved over an authenticated channel.
        if identity_basis != "authenticated":
            approvers = (
                (speaker_person_id,)
                if (speaker_person_id and _TIER_RANK[speaker_permission] >= _TIER_RANK[min_tier])
                else owners
            )
            return PolicyEvaluation(
                decision=PolicyDecision.CONFIRM_REQUIRED,
                risk_tier=risk,
                derived_resource=derived_res,
                reason="voice_attribution_requires_authenticated_confirmation",
                required_approver_ids=approvers,
                confirmation_ttl_sec=self._cfg.confirmation.default_ttl_sec,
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
        # authorized by THIS speaker (or goal owner during internal worker resume — Review HIGH-2!)
        if goal is not None:
            effective_auth = goal.owner_person_id if is_internal_goal_resume else speaker_person_id
            for grant in goal.preapproved_actions:
                if matches_preapproved(
                    call,
                    grant,
                    derived_resource=derived_res,
                    speaker_person_id=effective_auth,
                    require_same_authorizer=True,
                    goal_version=goal.goal_version,
                    now=now,
                ):
                    return PolicyEvaluation(
                        decision=PolicyDecision.ALLOW,
                        risk_tier=risk,
                        derived_resource=derived_res,
                        reason="matched_untainted_preapproved_action",
                        matched_preapproved=True,
                        matched_grant_id=grant.grant_id,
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


def add_label_taint(
    tainted: bool,
    taint_sources: tuple[str, ...],
    *,
    label_tainted: bool,
    source: str,
) -> tuple[bool, tuple[str, ...]]:
    """
    Fold a context label's taint into a turn's taint: when the label is tainted and the turn
    is not yet, mark it tainted and record `source`. An already tainted turn is unchanged.
    """
    if label_tainted and not tainted:
        return True, (*taint_sources, source)
    return tainted, taint_sources
