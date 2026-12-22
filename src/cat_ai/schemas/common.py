"""Shared primitives, enums, and timestamp helpers for cat-ai contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class FrozenModel(BaseModel):
    """Base model for all immutable cat-ai schemas."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def utc_now() -> datetime:
    """Return a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def to_utc_iso(dt: datetime) -> str:
    """Normalize any timezone-aware datetime to fixed-width UTC ISO-8601 with microseconds."""
    if dt.tzinfo is None:
        raise ValueError("Naive datetimes are forbidden; pass a timezone-aware datetime.")
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Modality(str, Enum):
    TEXT = "text"
    AUDIO = "audio"
    VISION = "vision"


class CapturePolicy(str, Enum):
    NORMAL = "normal"
    PRIVATE_ONLY = "private_only"
    NO_STORE = "no_store"


class PermissionTier(str, Enum):
    OWNER = "owner"
    HOUSEHOLD = "household"
    GUEST = "guest"
    UNTRUSTED = "untrusted"


class ToolRiskTier(str, Enum):
    READ_ONLY = "read_only"
    LOW_IMPACT_WRITE = "low_impact_write"
    MEDIUM_IMPACT_WRITE = "medium_impact_write"
    HIGH_RISK_WRITE = "high_risk_write"


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    CONFIRM_REQUIRED = "confirm_required"
    DENY = "deny"


class ActionState(str, Enum):
    PROPOSED = "proposed"
    AUTHORIZED = "authorized"
    EXECUTING = "executing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"
    DENIED = "denied"
    CANCELLED = "cancelled"


ProvenanceLevel = Literal[
    "user_verified",
    "user_stated",
    "system_internal",
    "external_untrusted",
    "inferred",
    "self_output",
]

RetentionClass = Literal["raw", "derived", "approved_ltm"]

IdentityBasis = Literal["authenticated", "voice_attribution", "unverified"]


class ReminderDeliveryState(str, Enum):
    """Explicit reminder delivery lifecycle separate from playback SpeechStop (v2.3 A3 / P8)."""

    PENDING = "pending"
    DUE = "due"
    DELIVERED = "delivered"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"
    CANCELLED = "cancelled"
    PURGED = "purged"


class InformationLabel(FrozenModel):
    """Code-assigned privacy, trust, and retention label for every content fragment (v2.3 A1)."""

    visibility_constraints: tuple[str, ...] = ("public",)
    capture_policy: CapturePolicy = CapturePolicy.NORMAL
    provenance: ProvenanceLevel = "user_stated"
    context_tainted: bool = False
    retention_class: RetentionClass = "raw"
    content_expires_at: AwareDatetime | None = None
    source_ids: tuple[str, ...] = ()


class ContextFragment(FrozenModel):
    """Single content-bearing fragment admitted into a prompt, RAM buffer, or handoff."""

    fragment_id: str
    kind: str
    content: str
    label: InformationLabel


class ContextBundle(FrozenModel):
    """Policy-filtered prompt context bound to an audience_revision snapshot (v2.3 A1)."""

    purpose: str
    target_stream_id: str
    audience_revision: int = Field(default=1, ge=1)
    fragments: tuple[ContextFragment, ...] = ()
    effective_label: InformationLabel
