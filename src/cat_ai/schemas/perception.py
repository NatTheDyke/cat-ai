"""Sensory envelopes, InternalEvents, and 3-Stage Perception contracts (v2.2 §5.2)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field

from cat_ai.schemas.common import FrozenModel, Modality, PermissionTier


class IntentType(str, Enum):
    DIRECT_REQUEST = "direct_request"
    QUESTION = "question"
    CASUAL_CHAT = "casual_chat"
    SIDE_CONVERSATION = "side_conversation"
    STATEMENT_OF_FACT = "statement_of_fact"
    CONFIRMATION_REPLY = "confirmation_reply"
    CORRECTION = "correction"
    FORGET_REQUEST = "forget_request"
    CANCEL_INTERRUPT = "cancel_interrupt"
    NOISE = "noise"


class SourceHint(FrozenModel):
    channel: str
    external_id: str | None = None
    display_name: str | None = None
    biometric_ref: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class AttentionSignals(FrozenModel):
    direct_mention: bool = False
    reply_to_self: bool = False
    reply_to_message_id: str | None = None
    is_private_channel: bool = False
    urgency_hint: Literal["low", "normal", "high", "interrupt"] = "normal"


class Percept(FrozenModel):
    percept_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID = Field(default_factory=uuid4)
    timestamp: AwareDatetime
    stream_id: str
    modality: Modality
    source: SourceHint
    content: str
    structured_payload: dict[str, Any] = Field(default_factory=dict)
    signals: AttentionSignals = Field(default_factory=AttentionSignals)


class SensoryEpisode(FrozenModel):
    """Aggregated burst of 1..N rapid percepts framed for Perception."""

    episode_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    stream_id: str
    started_at: AwareDatetime
    ended_at: AwareDatetime
    percepts: tuple[Percept, ...] = Field(min_length=1)
    merged_text: str


class InternalEvent(FrozenModel):
    """Internal cognitive wakeups routed directly to GoalManager / Executive (rate-limited)."""

    event_id: UUID = Field(default_factory=uuid4)
    cause: Literal[
        "worker_completed",
        "timer_fired",
        "goal_overdue",
        "confirmation_expired",
        "entity_state_changed",
        "belief_conflict_detected",
        "watch_item_triggered",
    ]
    goal_id: UUID | None = None
    goal_version: int | None = None
    stream_id: str | None = None
    priority: Literal["low", "normal", "high"] = "normal"
    rate_limit_key: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: AwareDatetime


class MicroGateResult(FrozenModel):
    """Code-constructed from Slot 0 1-token pre-sampling logprobs (S / N / E)."""

    decision: Literal["S", "N", "E"]
    prob_silent: float = Field(ge=0.0, le=1.0)
    prob_note: float = Field(ge=0.0, le=1.0)
    prob_engage: float = Field(ge=0.0, le=1.0)
    candidate_mass: float = Field(default=1.0, ge=0.0, le=1.0)
    low_confidence_fallback: bool = False
    matched_watch_indices: tuple[int, ...] = ()
    triggered_by: Literal["code_pregate", "logprob_gate"]
    latency_ms: int = Field(ge=0)


class FullParseLLMOutput(FrozenModel):
    """Stage 2 LLM schema — runs ONLY on N or E as a suffix extension of Stage 1."""

    target_kind: Literal["self", "person", "group", "ambient", "unknown"]
    target_name: str | None = None
    intent: IntentType
    fact_worthiness: Literal["none", "low", "high"]
    complexity_hint: Literal["trivial", "tool_simple", "complex"]
    topic_summary: str = Field(max_length=200)
    memory_queries: tuple[str, ...] = Field(default=(), max_length=3)
    mentioned_entities: tuple[str, ...] = Field(default=(), max_length=6)
    matched_watch_indices: tuple[int, ...] = Field(default=(), max_length=6)


class ParsedSituationEnvelope(FrozenModel):
    """Code-stamped perception envelope wrapping IdentityResolver, MicroGate, and FullParse."""

    episode_id: UUID
    trace_id: UUID
    timestamp: AwareDatetime
    stream_id: str
    speaker_person_id: str | None
    speaker_label: str
    speaker_permission: PermissionTier = PermissionTier.UNTRUSTED
    identity_confidence: float = Field(ge=0.0, le=1.0)
    gate: MicroGateResult
    parse: FullParseLLMOutput | None = None
