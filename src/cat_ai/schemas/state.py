"""Present-tense WorldState and persistent AttentionAgenda schemas (ARCHITECTURE.md v2.2 §5.1)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field

from cat_ai.schemas.common import CapturePolicy, FrozenModel, InformationLabel


class ObservedEntityState(FrozenModel):
    """Deterministic present snapshot of an external resource or device."""

    entity_id: str
    state: dict[str, Any]
    source: str
    observed_at: AwareDatetime
    stale_after_sec: int = Field(default=300, ge=1)
    uncertainty: Literal["authoritative", "estimated", "disconnected"] = "authoritative"


class SituationalState(FrozenModel):
    """'What is happening right now in this stream?' — deterministically maintained."""

    stream_id: str
    capture_policy: CapturePolicy = CapturePolicy.NORMAL
    audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = (
        "partial_unknown"
    )
    physical_audience_unverified: bool = False
    known_audience_ids: tuple[str, ...] = ()
    audience_revision: int = Field(default=1, ge=1)
    recent_speaker_ids: tuple[str, ...] = ()
    floor_holder_person_id: str | None = None
    last_ai_utterance_at: AwareDatetime | None = None
    observed_entities: dict[str, ObservedEntityState] = Field(default_factory=dict)
    updated_at: AwareDatetime


class WatchItem(FrozenModel):
    """Persisted commitment steering Stage 1 perception (with cooldown after firing)."""

    watch_id: UUID = Field(default_factory=uuid4)
    source_goal_id: UUID | None = None
    source_event_id: UUID | None = None
    owner_person_id: str
    visibility_scope: str
    delivery_policy: Literal["private_dm_only", "current_stream"] = "private_dm_only"
    description: str = Field(max_length=160)
    match_hints: tuple[str, ...] = ()
    priority: Literal["low", "normal", "high"] = "normal"
    on_match: Literal["note", "engage"] = "engage"
    cooldown_sec: int = Field(default=300, ge=0)
    fired_at: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None
    created_at: AwareDatetime | None = None
    label: InformationLabel | None = None


class AttentionAgenda(FrozenModel):
    """Hard-capped active WatchItems injected into Stage 1 prefix (backed by WATCH_ITEMS)."""

    items: tuple[WatchItem, ...] = Field(default=(), max_length=12)
    updated_at: AwareDatetime


class OperationalState(FrozenModel):
    """'What commitments, tasks, confirmations, and handles am I managing right now?'"""

    active_goal_ids: tuple[UUID, ...] = ()
    active_worker_job_ids: tuple[UUID, ...] = ()
    open_action_ids: tuple[UUID, ...] = ()
    pending_confirmation_ids: tuple[UUID, ...] = ()
    active_output_streams: tuple[str, ...] = ()
    attention_agenda: AttentionAgenda
    updated_at: AwareDatetime


class WorldState(FrozenModel):
    """Complete present-tense state maintained outside episodic memory and checkpointed."""

    situational: dict[str, SituationalState] = Field(default_factory=dict)
    operational: OperationalState
    checkpointed_at: AwareDatetime
