"""Executive outputs, Goals, Write-Ahead ActionLedger, and Worker contracts (v2.2 §5.3).

ExecutiveLLMOutput is modeled as a Pydantic v2 discriminated union on `stance` so that
GBNF JSON-schema constrained decoding mathematically prevents `streamable_reply` on
`execute_tools` and prevents `direct_tool_calls` on tool-free stances.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, TypeAdapter

from cat_ai.schemas.common import (
    ActionState,
    FrozenModel,
    InformationLabel,
    Modality,
    ProvenanceLevel,
)


class DirectToolCallSpec(FrozenModel):
    """LLM-proposed tool call (NO requires_confirmation — computed strictly by policy.py)."""

    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class PreApprovedAction(FrozenModel):
    """Bounded capability frozen onto GoalRecord from an UNTAINTED, clean commitment turn (v2.3 A3)."""

    grant_id: UUID = Field(default_factory=uuid4)
    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    authorized_by_person_id: str
    authorized_at: AwareDatetime
    goal_version: int = Field(default=1, ge=1)
    remaining_uses: int = Field(default=1, ge=0)
    expires_at: AwareDatetime | None = None
    revoked_at: AwareDatetime | None = None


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


class _ExecutiveCommonTail(FrozenModel):
    """Shared trailing fields placed AFTER `stance` and `streamable_reply` for SSE streaming."""

    goal_op: Literal["create", "continue", "none"] = "none"
    target_goal_handle: str | None = None
    goal_summary: str | None = None
    proposed_preapproved_actions: tuple[DirectToolCallSpec, ...] = ()
    cancel_goal_handles: tuple[str, ...] = ()
    memory_proposals: tuple[MemoryProposalSpec, ...] = ()


class RespondOutput(_ExecutiveCommonTail):
    """Tool-free direct conversational reply (stream-safe; NO direct_tool_calls field)."""

    stance: Literal["respond"] = "respond"
    streamable_reply: str = Field(min_length=1)


class ClarifyOutput(_ExecutiveCommonTail):
    """Tool-free clarifying question (stream-safe)."""

    stance: Literal["clarify"] = "clarify"
    streamable_reply: str = Field(min_length=1)


class AckAndWorkOutput(_ExecutiveCommonTail):
    """Tool-free acknowledgment while spawning async background workers (stream-safe)."""

    stance: Literal["ack_and_work"] = "ack_and_work"
    streamable_reply: str | None = None
    worker_jobs: tuple[WorkerJobSpec, ...] = Field(min_length=1)


class AskConfirmOutput(_ExecutiveCommonTail):
    """Prompt an authorized approver for a PendingConfirmation (stream-safe)."""

    stance: Literal["ask_confirm"] = "ask_confirm"
    streamable_reply: str = Field(min_length=1)


class ExecuteToolsOutput(_ExecutiveCommonTail):
    """
    Fast MCP tool execution stance.
    Intentionally has NO `streamable_reply` field so GBNF prevents premature action claims.
    """

    stance: Literal["execute_tools"] = "execute_tools"
    direct_tool_calls: tuple[DirectToolCallSpec, ...] = Field(min_length=1, max_length=8)


class ObserveOnlyOutput(_ExecutiveCommonTail):
    """Executive veto: stay completely silent after inspecting context."""

    stance: Literal["observe_only"] = "observe_only"


class EscalateThinkOutput(_ExecutiveCommonTail):
    """Request one bounded deeper-thinking pass on ambiguous multi-step input."""

    stance: Literal["escalate_think"] = "escalate_think"
    escalation_reason: str = Field(max_length=200)


class RequestMoreMemoryOutput(_ExecutiveCommonTail):
    """Request one bounded additional memory search before finalizing."""

    stance: Literal["request_more_memory"] = "request_more_memory"
    extra_memory_query: str = Field(min_length=1, max_length=200)


ExecutiveLLMOutput = Annotated[
    RespondOutput
    | ClarifyOutput
    | AckAndWorkOutput
    | AskConfirmOutput
    | ExecuteToolsOutput
    | ObserveOnlyOutput
    | EscalateThinkOutput
    | RequestMoreMemoryOutput,
    Field(discriminator="stance"),
]

EXECUTIVE_OUTPUT_ADAPTER: TypeAdapter[ExecutiveLLMOutput] = TypeAdapter(ExecutiveLLMOutput)


_BRANCH_PRIMARY_FIELDS: tuple[str, ...] = (
    "stance",
    "streamable_reply",
    "direct_tool_calls",
    "worker_jobs",
    "escalation_reason",
    "extra_memory_query",
)


def executive_output_json_schema() -> dict[str, Any]:
    """
    Return the discriminated-union JSON schema normalized for llama-server GBNF:
    - `stance` is strictly FIRST in both `properties` and `required` on every branch
      (no `default`, so llama.cpp never demotes `stance` behind other required fields).
    - `streamable_reply` is strictly SECOND in `properties` and `required` on streamable
      stances so `SafeReplyStreamer` begins streaming before trailing metadata fields.
    """
    schema: dict[str, Any] = EXECUTIVE_OUTPUT_ADAPTER.json_schema()
    defs = schema.get("$defs", {})
    for def_name, branch in defs.items():
        if not def_name.endswith("Output") or "properties" not in branch:
            continue
        props = dict(branch["properties"])
        if "stance" in props:
            stance_prop = dict(props["stance"])
            stance_prop.pop("default", None)
            props["stance"] = stance_prop

        ordered_props: dict[str, Any] = {}
        for key in _BRANCH_PRIMARY_FIELDS:
            if key in props:
                ordered_props[key] = props[key]
        for key, val in props.items():
            if key not in ordered_props:
                ordered_props[key] = val
        branch["properties"] = ordered_props

        req_set = set(branch.get("required") or [])
        req_set.add("stance")
        if "streamable_reply" in ordered_props:
            req_set.add("streamable_reply")
        branch["required"] = [k for k in ordered_props if k in req_set]
    return schema


def parse_executive_output_json(raw_json: str) -> ExecutiveLLMOutput:
    """Validate raw JSON from llama-server against the ExecutiveLLMOutput union."""
    return EXECUTIVE_OUTPUT_ADAPTER.validate_json(raw_json)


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
    consumed_grant_id: UUID | None = None
    redacted_reason: str | None = None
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
    # P4B-1 (schema v7): the label the proposing call ran under (its context's label combined
    # with the goal's). Approval folds it back in, so an approved action's stored output keeps
    # the proposal's taint, expiry and lineage. None for a confirmation stored before v7.
    label: InformationLabel | None = None


class GoalRecord(FrozenModel):
    """Versioned independent goal lifecycle (backed by GOALS)."""

    goal_id: UUID = Field(default_factory=uuid4)
    goal_version: int = Field(default=1, ge=1)
    stream_id: str
    owner_person_id: str | None
    visibility_scope: str
    visibility_constraints: tuple[str, ...] = ()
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
    audience_revision: int | None = None
    delivery_id: str | None = None
    label: InformationLabel | None = None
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
    audience_revision: int | None = None
    delivery_id: str | None = None
    label: InformationLabel | None = None
    created_at: AwareDatetime
