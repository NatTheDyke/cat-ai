"""Executive outputs, Goals, Write-Ahead ActionLedger, and Worker contracts (v2.2 §5.3)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, model_validator

from cat_ai.schemas.common import ActionState, FrozenModel, Modality, ProvenanceLevel


class DirectToolCallSpec(FrozenModel):
    """LLM-proposed tool call (NO requires_confirmation — computed strictly by policy.py)."""

    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class PreApprovedAction(FrozenModel):
    """Exact action+resource+args frozen onto GoalRecord from an UNTAINTED user turn."""

    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    authorized_by_person_id: str
    authorized_at: AwareDatetime


class WorkerJobSpec(FrozenModel):
    worker: Literal["research", "coding"]
    phrased_context: str
    timeout_ms: int = Field(default=60000, ge=5000, le=180000)


class MemoryProposalSpec(FrozenModel):
    kind: Literal["belief_assertion", "watch_item", "episode_note"]
    subject: str
    predicate: str
    value: str
    valid_from_hint: str | None = None
    valid_until_hint: str | None = None
    valid_time_precision: Literal["exact", "day", "month", "year", "approx", "unknown"] = "exact"


class ExecutiveLLMOutput(FrozenModel):
    """
    LLM-generated schema ONLY (zero raw UUIDs; short handles 'g1', 'g2' mapped by runtime).
    Stream safety invariant: streamable_reply is forbidden when stance == 'execute_tools',
    and direct_tool_calls is forbidden on any tool-free stance.
    """

    stance: Literal[
        "respond",
        "clarify",
        "ack_and_work",
        "execute_tools",
        "ask_confirm",
        "observe_only",
        "escalate_think",
        "request_more_memory",
    ]
    streamable_reply: str | None = None
    goal_op: Literal["create", "continue", "none"] = "none"
    target_goal_handle: str | None = None
    goal_summary: str | None = None
    proposed_preapproved_actions: tuple[DirectToolCallSpec, ...] = ()
    direct_tool_calls: tuple[DirectToolCallSpec, ...] = ()
    worker_jobs: tuple[WorkerJobSpec, ...] = ()
    cancel_goal_handles: tuple[str, ...] = ()
    memory_proposals: tuple[MemoryProposalSpec, ...] = ()
    extra_memory_query: str | None = None

    @model_validator(mode="after")
    def enforce_stream_safety(self) -> ExecutiveLLMOutput:
        if self.direct_tool_calls and self.stance != "execute_tools":
            raise ValueError("direct_tool_calls only permitted when stance == 'execute_tools'")
        if self.stance == "execute_tools" and self.streamable_reply is not None:
            raise ValueError(
                "streamable_reply forbidden on 'execute_tools' (no premature action claims)"
            )
        return self


class ExecutivePlanEnvelope(FrozenModel):
    """Code-stamped envelope wrapping ExecutiveLLMOutput."""

    plan_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    goal_id: UUID
    goal_version: int = Field(ge=1)
    created_at: AwareDatetime
    context_tainted: bool
    taint_sources: tuple[str, ...] = ()
    reasoning_trace: str | None = None
    output: ExecutiveLLMOutput


class ActionRecord(FrozenModel):
    """Write-ahead durable lifecycle for every tool invocation (backed by ACTION_RECORDS)."""

    action_id: UUID = Field(default_factory=uuid4)
    idempotency_key: str
    goal_id: UUID
    goal_version: int = Field(ge=1)
    toolset: str
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any]
    state: ActionState
    receipt_summary: str | None = None
    reversible: bool = False
    reconciliation_hint: str | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime


class PendingConfirmation(FrozenModel):
    """Persisted in PENDING_CONFIRMATIONS so restarts never drop open approvals."""

    confirmation_id: UUID = Field(default_factory=uuid4)
    action_id: UUID
    goal_id: UUID
    goal_version: int = Field(ge=1)
    stream_id: str
    toolset: str
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any]
    action_summary: str
    required_approver_ids: tuple[str, ...]
    reason: str
    created_at: AwareDatetime
    expires_at: AwareDatetime


class GoalRecord(FrozenModel):
    """Versioned independent goal lifecycle (backed by GOALS)."""

    goal_id: UUID = Field(default_factory=uuid4)
    goal_version: int = Field(default=1, ge=1)
    stream_id: str
    owner_person_id: str | None
    visibility_scope: str
    summary: str
    preapproved_actions: tuple[PreApprovedAction, ...] = ()
    status: Literal[
        "active",
        "awaiting_worker",
        "awaiting_confirmation",
        "completed",
        "cancelled",
        "superseded",
    ]
    active_worker_job_ids: tuple[UUID, ...] = ()
    action_ids: tuple[UUID, ...] = ()
    created_at: AwareDatetime
    updated_at: AwareDatetime


class WorkerResult(FrozenModel):
    job_id: UUID
    goal_id: UUID
    goal_version: int = Field(ge=1)
    worker: Literal["research", "coding"]
    status: Literal["ok", "partial", "failed", "cancelled"]
    provenance: ProvenanceLevel
    summary: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    verbatim_block: str | None = None
    latency_ms: int = Field(ge=0)
    error: str | None = None


class OutgoingAction(FrozenModel):
    action_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    goal_id: UUID
    target_stream_id: str
    target_modality: Modality = Modality.TEXT
    text: str | None = None
    verbatim_block: str | None = None
    action_ids: tuple[UUID, ...] = ()
    created_at: AwareDatetime
