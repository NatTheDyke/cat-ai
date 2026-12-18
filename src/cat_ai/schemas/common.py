"""Shared primitives, enums, and timestamp helpers for cat-ai contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict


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
