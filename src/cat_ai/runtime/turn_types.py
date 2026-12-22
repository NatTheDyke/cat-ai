"""
Turn-state types for the foreground turn and worker re-entry
(refactor C7; docs/phase2_runtime_refactor_plan.md §5.1).

The foreground turn runs as explicit phases: perception, first executive pass, commitment
resolution, optional second pass, then dispatch. These types carry what crosses a phase
boundary:

- `TurnContext`: the turn's frozen inputs. Its cancellation handle may be signalled
  at any time; a frozen snapshot is never continuing authorization, so phases keep their own
  fresh abort, fence and audience checks after each await.
- `PerceptionResult` and `ExecutiveContext`: frozen phase results that no later phase replaces.
- `TurnState`: the small mutable carrier for what later phases genuinely replace:
  the deliberation context a memory escalation rebuilds, the current output, and the
  commitment and goal it resolves to. It holds no services and no authority.

A phase that ends the turn returns the turn's result. Otherwise the perception and first-pass
phases return their result type, and the other phases return `CONTINUE_TURN`.

Before the phases (refactor C9), `AdmittedPercept` carries what admission built for the turn,
and `CapturedTurn` what capture recorded. The control lane's Stage 0 shortcuts also return
`CONTINUE_TURN` when none applies.

Worker re-entry (`InternalEvent(cause="worker_completed")`) has comparable boundaries:
authoritative validation, re-entry context, deliberation, then dispatch. `WorkerTurnContext`
holds what the one-shot job claim established; `WorkerReentryAdmission`,
`WorkerReentryContext` and `WorkerDeliberation` are the frozen phase results. A phase that
ends the re-entry returns `None`. The claim, abort registration, the live-goal check and the
job and stranded-goal clean-up stay in the engine's handler around the phases.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from datetime import datetime
    from uuid import UUID

    from cat_ai.config import RoleModelConfig
    from cat_ai.executive.planner import ExecutiveCallResult
    from cat_ai.mcp.registry import ToolExecutionOutcome
    from cat_ai.memory.merger import MemoryQueryContext, MergedMemoryPacket
    from cat_ai.memory.sqlite_store import SourceAnchor
    from cat_ai.perception.identity import ResolvedIdentity
    from cat_ai.schemas.common import (
        CapturePolicy,
        ContextBundle,
        ContextFragment,
        IdentityBasis,
        InformationLabel,
        PermissionTier,
        ProvenanceLevel,
    )
    from cat_ai.schemas.executive import GoalRecord, WorkerResult
    from cat_ai.schemas.perception import FullParseLLMOutput, InternalEvent, Percept
    from cat_ai.schemas.state import SituationalState, WatchItem
    from cat_ai.state.world_state import WindowTurn
    from cat_ai.workers.base import SubmittedWorkerJob


class ContinueTurn(Enum):
    """Returned by a phase that does not end the turn and has no result of its own."""

    CONTINUE_TURN = "continue_turn"


CONTINUE_TURN: Final = ContinueTurn.CONTINUE_TURN



@dataclass(frozen=True)
class AdmittedPercept:
    """An admitted percept with its capture policy, label and audience-filtered window."""

    percept: Percept
    sit: SituationalState
    ident: ResolvedIdentity
    event_id: str
    effective_capture: CapturePolicy
    is_ephemeral: bool
    forget_candidate: bool
    recent_before_raw: tuple[WindowTurn, ...]
    allowed_scopes: tuple[str, ...]
    vis_scope: str
    provenance: ProvenanceLevel
    retention_expires_at: datetime | None
    percept_tainted: bool
    percept_label: InformationLabel
    percept_fragment: ContextFragment
    recent_admitted: tuple[WindowTurn, ...]
    history_for_context: tuple[str, ...]
    window_event_ids_for_context: list[str]
    window_fragments: tuple[ContextFragment, ...]


@dataclass(frozen=True)
class CapturedTurn:
    """
    What capture recorded. `persist_stm` writes the STM row once (if still permitted);
    `persisted_to_stm` is whether capture already wrote it.
    """

    window_turn: WindowTurn
    persisted_to_stm: bool
    persist_stm: Callable[[], Awaitable[None]]

@dataclass(frozen=True)
class TurnContext:
    """The foreground turn's inputs, as admission and Stage 0 produced them."""

    percept: Percept
    sit: SituationalState
    ident: ResolvedIdentity
    event_id: str
    vis_scope: str
    effective_capture: CapturePolicy
    is_ephemeral: bool
    forget_candidate: bool
    persisted_to_stm: bool
    persist_stm_cb: Callable[[], Awaitable[None]]
    current_window_turn: WindowTurn
    percept_label: InformationLabel
    percept_fragment: ContextFragment
    recent_before_raw: tuple[WindowTurn, ...]
    recent_admitted: tuple[WindowTurn, ...]
    history_for_context: tuple[str, ...]
    window_event_ids_for_context: list[str]
    window_fragments: tuple[ContextFragment, ...]
    allowed_scopes: tuple[str, ...]
    pre: Any
    turn_abort: asyncio.Event


@dataclass(frozen=True)
class PerceptionResult:
    """Stage 1 / Stage 2 outcome for a turn that continues to the Executive."""

    private_agenda_present: bool
    private_watches: list[WatchItem]
    public_watches: list[WatchItem]
    public_watch_src_ids: list[str]
    # The parse the public reply is planned from (re-parsed without private-lane context).
    public_parsed: FullParseLLMOutput
    # P4I-1: whether any watch was rendered into the Stage 1/2 prompts (context the parse,
    # and so its topic summary, may paraphrase).
    agenda_rendered: bool = False


@dataclass(frozen=True)
class ExecutiveContext:
    """Output target, rendered context and budgets fixed by the first executive pass."""

    stream_target: str
    output_sit: SituationalState
    output_allowed_scopes: tuple[str, ...]
    base_recall_ctx: MemoryQueryContext
    public_watch_fragments: tuple[ContextFragment, ...]
    handle_map: dict[str, UUID]
    goals_block: str
    pending_conf_block: str
    admitted_goal_frags: tuple[ContextFragment, ...]
    admitted_window_lines: tuple[str, ...]
    admitted_window_turns: tuple[WindowTurn, ...]
    exec_role: RoleModelConfig
    budget: int
    can_read_entity: Callable[[str], bool]
    snapshot: str


class TurnState:
    """
    What later phases replace. A memory escalation rebuilds the deliberation context; the
    restricted commitment pass and the second pass replace the output and its commitment; goal
    association sets the goal. Attributes are assigned where the original locals were, and
    reading one before that raises, as reading an unbound local did.
    """

    __slots__ = (
        "active_goal",
        "admitted_recalled_lines",
        "broad_bundle",
        "broad_is_ephemeral",
        "broad_source_ids",
        "broad_trace_capture",
        "commitment_bundle",
        "commitment_ephemeral",
        "commitment_isolated",
        "commitment_label",
        "context_tainted",
        "exec_ctx_ids",
        "exec_res",
        "goal_created_here",
        "has_untrusted_mem",
        "out",
        "recall_packet",
        "recalled_fragments",
        "request_summary",
        "safe_default_summary",
        "taint_sources",
        "tool_outcomes",
    )

    # Deliberation context (rebuilt by a memory escalation).
    recall_packet: MergedMemoryPacket
    recalled_fragments: list[ContextFragment]
    has_untrusted_mem: bool
    broad_bundle: ContextBundle
    commitment_bundle: ContextBundle
    admitted_recalled_lines: list[str]
    broad_is_ephemeral: bool
    broad_trace_capture: CapturePolicy
    broad_source_ids: list[str]
    context_tainted: bool
    taint_sources: tuple[str, ...]
    exec_ctx_ids: list[str]
    # Current output and its commitment.
    exec_res: ExecutiveCallResult
    out: Any
    safe_default_summary: str
    request_summary: str
    commitment_label: InformationLabel
    commitment_isolated: bool
    commitment_ephemeral: bool
    active_goal: GoalRecord | None
    goal_created_here: bool
    # The foreground tool batch's outcomes so far, for the turn-level settle (P4-3, R-EXC1).
    tool_outcomes: list[ToolExecutionOutcome]


@dataclass(frozen=True)
class WorkerTurnContext:
    """Worker re-entry inputs: the event, and what the one-shot job claim established."""

    event: InternalEvent
    goal_id: UUID
    event_goal_version: int
    stream_id: str
    job_uuid: UUID
    now: datetime
    submitted: SubmittedWorkerJob
    worker_result: WorkerResult
    job_id_str: str
    worker_name: str
    status: str
    worker_label: InformationLabel
    summary: str
    structured_data: dict[str, Any]
    verbatim_block: str | None
    error_text: str
    handoff_audience_revision: int
    trace_id: UUID
    submitted_owner_person_id: str | None


@dataclass(frozen=True)
class WorkerReentryAdmission:
    """What the authoritative job/goal validation established for a re-entry that continues."""

    goal_src_ids: list[str]
    is_goal_ephemeral: bool
    # The goal as validated; the deliberation phase re-reads it live (`WorkerDeliberation`).
    goal: GoalRecord
    owner_person_id: str | None
    effective_label: InformationLabel
    sit: SituationalState
    owner_tier: PermissionTier
    owner_display: str
    owner_confidence: float
    owner_identity_basis: IdentityBasis
    recent_before_raw: tuple[WindowTurn, ...]
    allowed_scopes: tuple[str, ...]


@dataclass(frozen=True)
class WorkerReentryContext:
    """The re-entry prompt inputs, labels, exposure and dependency IDs, and trace policy."""

    worker_result_block: str
    goal_allows_no_store: bool
    resume_bundle: ContextBundle
    goals_block: str
    pending_conf_block: str
    admitted_window_lines: tuple[str, ...]
    context_tainted: bool
    taint_sources: tuple[str, ...]
    can_read_entity: Callable[[str], bool]
    snapshot: str
    primary_source_event_id: str | None
    fence_check_ids: list[str]
    resume_ctx_ids: list[str]
    resume_ephemeral: bool
    resume_trace_capture: CapturePolicy
    vis_scope: str
    worker_trace_anchor: SourceAnchor | None
    reentry_budget: int
    speaker_header: str
    utterance: str


@dataclass(frozen=True)
class WorkerDeliberation:
    """The re-entry deliberation, and the goal as re-read live after it."""

    goal: GoalRecord
    exec_res: ExecutiveCallResult
    out: Any


__all__ = [
    "CONTINUE_TURN",
    "ExecutiveContext",
    "PerceptionResult",
    "TurnContext",
    "TurnState",
    "WorkerDeliberation",
    "WorkerReentryAdmission",
    "WorkerReentryContext",
    "WorkerTurnContext",
]
