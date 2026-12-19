"""
Phase 1 CognitiveEngine (ARCHITECTURE.md v2.3 §2-9, P1-P12).

Integrates all v2.3 normative amendments:
- A1 (Information Flow & Verified Admission): verified sender admission and control authority
  before Stage 0, labelled RAM windows & ContextBundles, NO_STORE dominance, audience_revision
  stream invalidation, and isolated private WatchItem matching lanes (CRITICAL-2, HIGH-5, ADD-2,
  ADD-3, M1, M2, M7).
- A2 (Lineage, Retention & Erasure): exposure (TRACE_CONTEXT_EVENTS) vs. content dependency
  (DERIVATION_EDGES) split, restricted commitment context with anti-rewrap validation, always-
  ephemeral pre-capture forget commands, direct-authorship forget root authorization, and
  derived efference retention deadlines (CRITICAL-1, HIGH-2, HIGH-3, M4).
- A3 (Atomic Dispatch, Bounded Grants & Delivery Lifecycle): durable side-effect gate, atomic
  BEGIN IMMEDIATE action claims & bounded grant consumption via MCPRegistry/ActionLedger,
  ambiguous simultaneous confirmation disambiguation, and SpeechStop-separated reminder
  delivery acknowledgement & recovery (ADD-1, HIGH-4, HIGH-6, M5).
- A4 (Scheduler, Concurrent Interrupt Lane & Grounded Output): InferenceQueue pinned slot
  sessions with server-confirmed release, non-blocking submit_percept fast control lane with
  serialized state arbiter, monotonic latch timing, and receipt-grounded output validation
  (ADD-4, M3, M6, M8, M9, M10).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID, uuid4

import httpx

from cat_ai.bus.event_bus import CancelGoalSignal, EventBus, SpeechStopSignal
from cat_ai.config import AppConfig, RoleModelConfig, SecurityConfig, load_config
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import (
    ACTIVE_GOAL_STATUSES,
    CONFIRMATION_FRAGMENT_KIND,
    GOAL_FRAGMENT_KIND,
    GoalManager,
    goal_label_or_floor,
    unclassified_goal_label,
)
from cat_ai.executive.planner import (
    ExecutiveCallResult,
    ExecutiveFunction,
    build_receipt_grounded_fallback,
)
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer, ReminderEntry
from cat_ai.mcp.builtin_servers.readability_fetch import ReadabilityFetchToolset
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry, ToolExecutionOutcome
from cat_ai.memory.consolidator import ConsolidationDaemon
from cat_ai.memory.merger import (
    MemoryMerger,
    MemoryQueryContext,
    merge_memory_packets,
)
from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.sqlite_store import SourceAnchor, SqliteCognitiveStore, StoredEvent
from cat_ai.output.coordinator import (
    OutputCoordinator,
    OutputSink,
    StreamDeltaSink,
    StreamEndSink,
)
from cat_ai.perception.full_parser import FullParser, select_thinking_budget
from cat_ai.perception.identity import IdentityResolver, ResolvedIdentity
from cat_ai.perception.micro_gate import (
    MicroGate,
    build_stage1_messages,
    detect_matched_watch_items,
)
from cat_ai.perception.pre_gate import (
    _normalize_text,
    _strip_leading_mention,
    evaluate_pre_gate,
)
from cat_ai.runtime.embeddings import (
    EmbeddingProvider,
    HashMockEmbedder,
    create_embedding_provider,
)
from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    PRIORITY_PERCEPTION,
    InferenceQueue,
    InferenceQueueError,
    ReservationAbortedError,
    SlotReleaseChecker,
)
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    ProvenanceLevel,
    ReminderDeliveryState,
    ToolRiskTier,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import (
    AckAndWorkOutput,
    AskConfirmOutput,
    ClarifyOutput,
    EscalateThinkOutput,
    ExecuteToolsOutput,
    GoalRecord,
    ObserveOnlyOutput,
    OutgoingAction,
    RequestMoreMemoryOutput,
    RespondOutput,
)
from cat_ai.schemas.perception import FullParseLLMOutput, IntentType, InternalEvent, Percept
from cat_ai.schemas.state import AttentionAgenda, SituationalState, WatchItem
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    assemble_context_bundle,
    build_restricted_commitment_bundle,
    combine_labels,
    fail_closed_label,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    allowed_visibility_scopes,
    can_issue_stream_control,
    compute_turn_taint,
    is_sender_admitted_to_stream,
    visibility_scope_for_capture,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import InheritedRestriction, WindowTurn, WorldStateManager
from cat_ai.workers import (
    CodingWorker,
    ResearchWorker,
    WorkerRunner,
    WorkerToolset,
)
from cat_ai.workers.base import (
    SubmittedWorkerJob,
    WorkerExecutionRecord,
    wrap_untrusted_external_data,
)

logger = logging.getLogger(__name__)

# Deterministic pre-capture detector for explicit forget/erase commands (HIGH-2, P4).
# Held strictly in RAM until Stage 2 confirms non-forget intent; uncertain candidates fail closed.
_FORGET_CANDIDATE_RE = re.compile(
    r"(?:\b(?:forget|erase|wipe|purge|scrub)\b|"
    r"\b(?:don['’]?t|do\s+not)\s+remember\b|"
    r"\bdelete\s+(?:that|this|my\s+(?:last|previous|secret|message|note|memory|record)|"
    r"what\s+i\s+(?:just\s+)?said)\b)",
    re.IGNORECASE,
)

_TOKEN_EXTRACT_RE = re.compile(r"[a-z0-9][a-z0-9_'-]{2,}", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"\b(\d+(?:\.\d+)?)(?:°?[fc])?\b", re.IGNORECASE)
_WORD_BIGRAM_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_TIME_EXPR_RE = re.compile(
    r"(?:\b(?:soon|later|tonight|tomorrow|today|morning|afternoon|evening|noon|midnight|"
    r"sec(?:ond)?s?|min(?:ute)?s?|hrs?|hours?|days?|weeks?|am|pm|half\s+an\s+hour|quarter)\b|"
    r"\bin\s+\d+|\bat\s+\d+)",
    re.IGNORECASE,
)
_STOPWORD_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "you",
        "your",
        "our",
        "their",
        "about",
        "please",
        "remind",
        "reminder",
        "set",
        "use",
        "turn",
        "home",
        "personal",
        "true",
        "false",
        "none",
        "text",
        "delay_sec",
        "target_f",
        "watch",
        "alert",
        "track",
        "goal",
        "user",
        "request",
        "unspecified",
        "cat",
        "cat-ai",
        "hey",
        "just",
        "now",
        "today",
        "tomorrow",
        "minutes",
        "minute",
        "hours",
        "hour",
        "seconds",
        "second",
        "sounds",
        "good",
        "great",
        "sure",
        "okay",
        "thanks",
        "thank",
        "sorry",
        "noted",
        "done",
        "hello",
        "check",
        "ready",
        "small",
        "talk",
        "number",
        "thing",
        "right",
        "there",
        "here",
        "help",
        "happy",
        "certainly",
        "welcome",
        "still",
    }
)
_VALID_PROVENANCES: frozenset[str] = frozenset(
    {
        "user_verified",
        "user_stated",
        "self_output",
        "system_internal",
        "inferred",
        "external_untrusted",
    }
)
def _resolve_untrusted_retention_days(security_cfg: SecurityConfig) -> int:
    """Resolve bounded Decision 1 untrusted retention days in [1, 7] (C9.5 / H2)."""
    raw_days = security_cfg.retention_days.get(PermissionTier.UNTRUSTED)
    ltm_days = security_cfg.effective_ltm_retention_days(PermissionTier.UNTRUSTED)
    candidates = [
        int(d)
        for d in (raw_days, ltm_days)
        if d is not None and not isinstance(d, bool) and int(d) >= 1
    ]
    days = min(candidates) if candidates else 1
    return max(1, min(days, 7))


def _untrusted_worker_floor(now: datetime, untrusted_days: int = 1) -> InformationLabel:
    """Dynamic untrusted worker floor stamping concrete Decision 1 expiry (C9.5 / H2)."""
    days = max(1, min(int(untrusted_days), 7))
    return InformationLabel(
        visibility_constraints=("public",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=now + timedelta(days=days),
        source_ids=(),
    )


_MAX_CONFLICT_NOTES_PER_STREAM: int = 32


def _is_forget_candidate(text: str) -> bool:
    """Return True if `text` is a deterministic forget/erase command candidate (HIGH-2)."""
    return bool(text and _FORGET_CANDIDATE_RE.search(text))


def _extract_content_tokens(text: str) -> set[str]:
    """
    Extract distinctive content tokens for dependency checks (MEDIUM-2):
    - Word/identifier tokens (len >= 3, excluding boilerplate stopwords, keeping physical targets)
    - ALL numeric tokens (including 1-2 digit numbers like 85, 72, 6)
    - Underscore/space normalization (`living_room` <-> `living`, `room`, `living_room`)
    """
    out: set[str] = set()
    low = text.lower()
    for num_match in _NUM_TOKEN_RE.finditer(low):
        out.add(num_match.group(1))
    for match in _TOKEN_EXTRACT_RE.finditer(low):
        tok = match.group(0).strip("'\"")
        if len(tok) < 3:
            continue
        if "_" in tok:
            if tok not in _STOPWORD_TOKENS:
                out.add(tok)
            for part in tok.split("_"):
                part = part.strip("'\"")
                if not part:
                    continue
                if part.isdigit() or (len(part) >= 3 and part not in _STOPWORD_TOKENS):
                    out.add(part)
        elif tok not in _STOPWORD_TOKENS:
            out.add(tok)
    words = _WORD_BIGRAM_RE.findall(low)
    for w1, w2 in itertools.pairwise(words):
        if (
            len(w1) >= 3
            and len(w2) >= 3
            and w1 not in _STOPWORD_TOKENS
            and w2 not in _STOPWORD_TOKENS
        ):
            compound = f"{w1}_{w2}"
            if compound not in _STOPWORD_TOKENS:
                out.add(compound)
    return out


def _flatten_argument_values(value: object) -> list[str]:
    """Flatten tool/grant argument values (excluding dict schema keys and None; preserving bools)."""
    if value is None:
        return []
    if isinstance(value, bool):
        return ["on" if value else "off"]
    if isinstance(value, dict):
        out: list[str] = []
        for v in value.values():
            out.extend(_flatten_argument_values(v))
        return out
    if isinstance(value, (list, tuple, set)):
        out = []
        for v in value:
            out.extend(_flatten_argument_values(v))
        return out
    return [str(value)]


def _estimate_prompt_tokens(chars: int, *, chars_per_token: float = 2.8) -> int:
    if chars <= 0:
        return 1
    return max(math.ceil(chars / chars_per_token), 1)


def _label_from_stored_event(event: StoredEvent) -> InformationLabel:
    """Reconstruct a code-assigned InformationLabel from a persisted StoredEvent (P2, P5)."""
    constraints = event.visibility_constraints or (
        (event.visibility_scope,) if event.visibility_scope else (FAIL_CLOSED_SCOPE,)
    )
    exp = (
        datetime.fromisoformat(event.retention_expires_at)
        if event.retention_expires_at
        else None
    )
    prov: ProvenanceLevel = (
        event.provenance  # type: ignore[assignment]
        if event.provenance in _VALID_PROVENANCES
        else "external_untrusted"
    )
    return InformationLabel(
        visibility_constraints=constraints,
        capture_policy=event.capture_policy,
        provenance=prov,
        context_tainted=bool(event.context_tainted or prov == "external_untrusted"),
        retention_class=event.retention_class,
        content_expires_at=exp,
        source_ids=(event.event_id,),
    )


def _label_from_watch_item(watch: WatchItem) -> InformationLabel:
    """Extract or synthesize a conservative InformationLabel for a WatchItem (P2)."""
    if watch.label is not None:
        return watch.label
    src_ids = tuple(
        s
        for s in (
            str(watch.source_event_id) if watch.source_event_id is not None else "",
            str(watch.source_goal_id) if watch.source_goal_id is not None else "",
        )
        if s
    )
    vis = (watch.visibility_scope,) if watch.visibility_scope else (FAIL_CLOSED_SCOPE,)
    return InformationLabel(
        visibility_constraints=vis,
        capture_policy=(
            CapturePolicy.PRIVATE_ONLY
            if watch.visibility_scope.startswith("private:")
            else CapturePolicy.NORMAL
        ),
        provenance="user_stated",
        context_tainted=False,
        retention_class="derived",
        content_expires_at=watch.expires_at,
        source_ids=src_ids,
    )


def _extract_durable_proposal_text(out: object) -> str:
    """Flatten durable commitment values (tool arg values, grant values, watches, goal summary)."""
    parts: list[str] = []
    if isinstance(out, ExecuteToolsOutput):
        for call in out.direct_tool_calls:
            parts.extend(_flatten_argument_values(call.arguments))
    for grant_spec in getattr(out, "proposed_preapproved_actions", ()):
        parts.extend(_flatten_argument_values(grant_spec.arguments))
    for prop in getattr(out, "memory_proposals", ()):
        if prop.kind == "watch_item":
            parts.append(f"{prop.predicate} {prop.value}")
    goal_summary = getattr(out, "goal_summary", None)
    if goal_summary:
        parts.append(str(goal_summary))
    return " ".join(parts)


def _has_ungrounded_durable_args(
    out: object,
    *,
    bundle_text: str,
    bundle_tokens: set[str],
) -> bool:
    """
    Return True iff ANY proposed durable commitment tool/grant argument value (string or number!)
    or watch item value is NOT grounded in `commitment_bundle` (MEDIUM-2).
    """
    bundle_low = bundle_text.lower()
    has_time_expr = bool(_TIME_EXPR_RE.search(bundle_low))

    def _value_grounded(arg_key: str, val: object) -> bool:
        if val is None:
            return True
        if isinstance(val, bool):
            # P6-MED-2: Ground boolean polarity (e.g. home.toggle_light on=False vs on=True)
            # so guest-supplied polarity ("turn it off") cannot be dropped as independent!
            if arg_key == "on":
                pat = (
                    r"\b(on|enable|turn\s+on|switch\s+on|brighten|light\s+up)\b"
                    if val
                    else r"\b(off|shut|kill|disable|turn\s+off|switch\s+off|out)\b"
                )
                return re.search(pat, bundle_low) is not None
            pat = (
                r"\b(true|yes|on|enable|enabled)\b"
                if val
                else r"\b(false|no|off|disable|disabled)\b"
            )
            return re.search(pat, bundle_low) is not None
        if isinstance(val, dict):
            return all(_value_grounded(str(k), v) for k, v in val.items())
        if isinstance(val, (list, tuple, set)):
            return all(_value_grounded(arg_key, v) for v in val)
        if arg_key == "delay_sec":
            if has_time_expr:
                return True
            num_toks = _extract_content_tokens(str(val))
            return bool(num_toks) and num_toks <= bundle_tokens
        raw_s = str(val).strip()
        if not raw_s:
            return True
        val_tokens = _extract_content_tokens(raw_s)
        if val_tokens:
            return val_tokens <= bundle_tokens
        # Short literal value (e.g. "on", "ok", single char) -> require word match in request text
        return re.search(rf"(?<!\w){re.escape(raw_s.lower())}(?!\w)", bundle_low) is not None

    tool_calls = list(out.direct_tool_calls) if isinstance(out, ExecuteToolsOutput) else []
    grant_calls = list(getattr(out, "proposed_preapproved_actions", ()))
    for spec in (*tool_calls, *grant_calls):
        args = getattr(spec, "arguments", {}) or {}
        if args:
            for k, v in args.items():
                if not _value_grounded(str(k), v):
                    return True
        else:
            # Zero-argument durable call (e.g. home.disarm_alarm): require action/target token in request
            tool_name = str(getattr(spec, "tool_name", ""))
            action_part = tool_name.split(".", 1)[-1]
            action_tokens = _extract_content_tokens(action_part)
            if action_tokens and not (action_tokens & bundle_tokens):
                return True

    for prop in getattr(out, "memory_proposals", ()):
        if prop.kind == "watch_item":
            val_tokens = _extract_content_tokens(str(prop.value))
            if val_tokens and not (val_tokens <= bundle_tokens):
                return True
    return False


# D-G (R-IF2): a reply inherits a prior reply's restrictions unconditionally while the turn
# that introduced them is among the stream's last EFFERENCE_HORIZON_TURNS turns.
EFFERENCE_HORIZON_TURNS = 8


def _is_other_or_lower_trust_turn(turn: WindowTurn, speaker_person_id: str | None) -> bool:
    """
    A window turn whose content the current speaker cannot vouch for (MEDIUM-2): another
    speaker's, a guest's or untrusted speaker's, an unverified (< 0.80) or tainted human turn,
    or a tainted efference copy.
    """
    if turn.is_efference_copy:
        return turn.effective_label.context_tainted
    return (
        turn.speaker_person_id != speaker_person_id
        or turn.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
        or turn.identity_confidence < 0.80
        or turn.effective_label.context_tainted
    )


def _merge_restrictions(
    parts: Sequence[InheritedRestriction],
) -> tuple[InheritedRestriction, ...]:
    """Combine restrictions sharing an introducing turn, so a reply carries at most one per turn."""
    by_seq: dict[int, list[InformationLabel]] = {}
    for part in parts:
        by_seq.setdefault(part.introduced_seq, []).append(part.label)
    return tuple(
        InheritedRestriction(
            label=labels[0]
            if len(labels) == 1
            else combine_labels(labels, retention_class="derived"),
            introduced_seq=seq,
        )
        for seq, labels in sorted(by_seq.items())
    )


def _goal_context_fragments_of(bundle: ContextBundle) -> tuple[ContextFragment, ...]:
    """The admitted `active_goal` / `pending_confirmation` fragments of `bundle` (R-IF1)."""
    return tuple(
        f
        for f in bundle.fragments
        if f.kind in (GOAL_FRAGMENT_KIND, CONFIRMATION_FRAGMENT_KIND)
    )


class CognitiveEngine:
    """End-to-end Phase 2 cognitive runtime (v2.3) with restart persistence and full observability."""

    def __init__(
        self,
        *,
        db_path: Path | str,
        config: AppConfig | None = None,
        config_dir: Path | str = "config",
        llama_client: LlamaServerClient | None = None,
        output_sinks: tuple[OutputSink, ...] = (),
        stream_sinks: tuple[StreamDeltaSink, ...] = (),
        slot_release_checker: SlotReleaseChecker | None = None,
        use_monotonic_latch: bool = True,
        embedder: EmbeddingProvider | None = None,
        memory_merger: MemoryMerger | None = None,
        research_toolset: WorkerToolset | None = None,
        coding_toolset: WorkerToolset | None = None,
        web_research_toolset: WorkerToolset | None = None,
        dev_tools_toolset: WorkerToolset | None = None,
        workers: WorkerRunner | None = None,
        consolidator: ConsolidationDaemon | None = None,
        enable_background_consolidation: bool | None = None,
    ) -> None:
        self.config = config or load_config(config_dir)
        profile = self.config.models.current_profile
        base_url = profile.roles["executive"].base_url
        self._owns_client = llama_client is None
        self.client = llama_client or LlamaServerClient(base_url=base_url)
        self._use_monotonic_latch = use_monotonic_latch

        transport = getattr(getattr(self.client, "_client", None), "_transport", None)
        is_mock_transport = isinstance(transport, httpx.MockTransport)

        effective_checker = slot_release_checker
        if effective_checker is None and llama_client is not None and is_mock_transport:
            effective_checker = self._make_mock_aware_slot_checker()

        if profile.server is not None:
            self.inference_queue = InferenceQueue.from_server_config(
                profile.server,
                slot_release_checker=effective_checker,
                client=self.client,
            )
        else:
            self.inference_queue = InferenceQueue(
                slot_release_checker=effective_checker,
                client=self.client,
            )

        self.store = SqliteCognitiveStore(db_path)
        self.bus = EventBus()
        self.world_state = WorldStateManager(self.store)
        self.agenda = AttentionAgendaManager(
            self.store, max_items=self.config.salience.stage1_micro_gate.max_watch_items
        )
        self.identity = IdentityResolver(self.store)
        self.policy = SecurityPolicyEngine(self.config.security)
        self.goals = GoalManager(self.store)
        self.actions = ActionLedger(self.store)
        self.privacy = PrivacyManager(
            self.store,
            security_cfg=self.config.security,
            on_ram_evict=self._evict_ram_ids,
            on_retention_ram_evict=self._evict_retention_ram_ids,
            on_retention_goals_changed=self._resync_retention_goals,
        )
        self.output = OutputCoordinator(
            store=self.store,
            world_state=self.world_state,
            privacy=self.privacy,
        )
        for s in output_sinks:
            self.output.register_sink(s)
        for ss in stream_sinks:
            self.output.register_stream_sink(ss)

        self.personal_mcp = PersonalMcpServer(
            self.bus,
            store=self.store,
            can_deliver=lambda: self.output.has_output_sinks or self.output.has_text_sinks,
        )
        self.home_mcp = VirtualHomeMcpServer()
        self.mcp = MCPRegistry(
            store=self.store,
            policy=self.policy,
            goals=self.goals,
            actions=self.actions,
            world_state=self.world_state,
            personal_server=self.personal_mcp,
            home_server=self.home_mcp,
        )

        self.micro_gate = MicroGate(
            client=self.client,
            role_config=profile.roles["perception_micro"],
            salience_config=self.config.salience,
        )
        self.full_parser = FullParser(
            client=self.client,
            role_config=profile.roles["perception_full"],
        )
        self.executive = ExecutiveFunction(
            client=self.client,
            role_config=profile.roles["executive"],
            mcp_registry=self.mcp,
            server_config=profile.server,
        )

        # Phase 2: CPU Embeddings, Adaptive MemoryMerger, Isolated Slot 2 Workers & ConsolidationDaemon
        if embedder is not None:
            self.embedder: EmbeddingProvider = embedder
            self._owns_embedder = False
        elif is_mock_transport:
            self.embedder = HashMockEmbedder(dimensions=self.config.embeddings.dimensions)
            self._owns_embedder = True
        else:
            self.embedder = create_embedding_provider(self.config.embeddings)
            self._owns_embedder = True

        self.memory_merger: MemoryMerger = (
            memory_merger
            if memory_merger is not None
            else MemoryMerger(store=self.store, embedder=self.embedder)
        )

        if (
            research_toolset is not None
            and web_research_toolset is not None
            and research_toolset is not web_research_toolset
        ):
            raise ValueError("Pass only one of research_toolset or web_research_toolset.")
        resolved_research_toolset: WorkerToolset = (
            research_toolset
            if research_toolset is not None
            else (
                web_research_toolset
                if web_research_toolset is not None
                else ReadabilityFetchToolset(sandbox_config=self.config.worker_sandbox)
            )
        )
        if (
            coding_toolset is not None
            and dev_tools_toolset is not None
            and coding_toolset is not dev_tools_toolset
        ):
            raise ValueError("Pass only one of coding_toolset or dev_tools_toolset.")
        resolved_coding_toolset: WorkerToolset = (
            coding_toolset
            if coding_toolset is not None
            else (
                dev_tools_toolset
                if dev_tools_toolset is not None
                else DevReadonlyToolset(sandbox_config=self.config.worker_sandbox)
            )
        )
        self.research_toolset: WorkerToolset = resolved_research_toolset
        self.web_research_toolset: WorkerToolset = resolved_research_toolset
        self.coding_toolset: WorkerToolset = resolved_coding_toolset
        self.dev_tools_toolset: WorkerToolset = resolved_coding_toolset

        research_role = self._resolve_slot2_role(profile.roles, "worker_research")
        coding_role = self._resolve_slot2_role(profile.roles, "worker_coding")
        consolidator_role = self._resolve_slot2_role(profile.roles, "consolidator")
        self._untrusted_retention_days: int = _resolve_untrusted_retention_days(
            self.config.security
        )

        if workers is not None:
            self.research_worker: ResearchWorker | None = None
            self.coding_worker: CodingWorker | None = None
            self.workers: WorkerRunner = workers
        else:
            self.research_worker = ResearchWorker(
                client=self.client,
                role_config=research_role,
                toolset=self.research_toolset,
                server_config=profile.server,
                max_tokens_per_page=self.config.worker_sandbox.research_max_tokens_per_page,
                max_ingestion_tokens=self.config.worker_sandbox.research_max_ingestion_tokens,
                untrusted_retention_days=self._untrusted_retention_days,
            )
            self.coding_worker = CodingWorker(
                client=self.client,
                role_config=coding_role,
                toolset=self.coding_toolset,
                server_config=profile.server,
                untrusted_retention_days=self._untrusted_retention_days,
            )
            self.workers = WorkerRunner(
                bus=self.bus,
                inference_queue=self.inference_queue,
                research_worker=self.research_worker,
                coding_worker=self.coding_worker,
                is_fenced=self.privacy.any_parent_fenced,
            )

        if enable_background_consolidation is not None:
            self._enable_background_consolidation = bool(enable_background_consolidation)
        elif is_mock_transport:
            self._enable_background_consolidation = False
        else:
            self._enable_background_consolidation = bool(self.config.consolidation.enabled)

        consolidator_cfg = (
            self.config.consolidation.model_copy(update={"enabled": True})
            if (self._enable_background_consolidation and not self.config.consolidation.enabled)
            else self.config.consolidation
        )
        self.consolidator: ConsolidationDaemon = (
            consolidator
            if consolidator is not None
            else ConsolidationDaemon(
                store=self.store,
                privacy=self.privacy,
                client=self.client,
                inference_queue=self.inference_queue,
                role_config=consolidator_role,
                consolidation_config=consolidator_cfg,
                security_config=self.config.security,
                embedder=self.embedder,
                bus=self.bus,
                server_config=profile.server,
            )
        )

        # Concurrency, interrupt-lane abort tracking, and serialized state arbiter (ADD-4 / P10)
        self._closing = False
        self._arbiter_lock = asyncio.Lock()
        self._stream_turn_locks: dict[str, asyncio.Lock] = {}
        self._active_turn_aborts: dict[str, set[asyncio.Event]] = {}
        self._active_turn_owners: dict[str, dict[asyncio.Event, str | None]] = {}
        self._active_goal_aborts: dict[UUID, set[asyncio.Event]] = {}
        self._abort_event_goals: dict[asyncio.Event, set[UUID]] = {}
        self._active_turn_tasks: set[asyncio.Task[Any]] = set()
        self._last_event_by_stream: dict[str, list[str]] = {}
        self._goal_handoff_confidence: dict[UUID, float] = {}
        self._belief_conflicts_by_stream: dict[str, list[dict[str, Any]]] = {}

        self.bus.subscribe_percepts(self._on_percept)
        self.bus.subscribe_internal(self._on_internal_event)
        self.bus.subscribe_control(self._on_control_signal)

    @staticmethod
    def _resolve_slot2_role(
        roles: dict[str, RoleModelConfig],
        role_name: str,
    ) -> RoleModelConfig:
        """Resolve a configured Slot 2 role, or derive a safe Slot 2 fallback from `executive`."""
        configured = roles.get(role_name)
        if configured is not None:
            return configured
        exec_role = roles["executive"]
        return exec_role.model_copy(
            update={
                "id_slot": 2,
                "thinking_budget": 512 if role_name != "consolidator" else 384,
                "thinking_budgets": {},
                "max_tokens": 2048 if role_name == "worker_coding" else 1024,
                "max_input_tokens": (
                    10000
                    if role_name == "worker_research"
                    else (9500 if role_name == "worker_coding" else 6000)
                ),
            }
        )

    def _make_mock_aware_slot_checker(self) -> SlotReleaseChecker:
        """
        Use real `wait_slot_released` when a MockTransport implements `/slots` (e.g., P10 tests),
        while cleanly bypassing unstubbed legacy test mocks whose handler crashes before returning
        a response on `GET /slots`.
        """

        async def _check(id_slot: int) -> tuple[bool, float]:
            t0 = time.perf_counter()
            try:
                resp = await self.client._client.get("/slots")
            except (AssertionError, json.JSONDecodeError):
                return True, 0.0
            except (httpx.HTTPError, TimeoutError, ValueError, OSError):
                return await self.client.wait_slot_released(
                    id_slot,
                    timeout_sec=self.inference_queue.server_release_timeout_sec,
                    poll_interval_sec=self.inference_queue.poll_interval_sec,
                )
            try:
                resp.raise_for_status()
                raw = resp.json()
                slots = raw if isinstance(raw, list) else [raw]
            except (httpx.HTTPError, ValueError):
                return await self.client.wait_slot_released(
                    id_slot,
                    timeout_sec=self.inference_queue.server_release_timeout_sec,
                    poll_interval_sec=self.inference_queue.poll_interval_sec,
                )
            for s in slots:
                if (
                    isinstance(s, dict)
                    and not isinstance(s.get("id"), bool)
                    and s.get("id") == id_slot
                    and not bool(s.get("is_processing", False))
                    and int(s.get("state", 0) or 0) == 0
                ):
                    return True, (time.perf_counter() - t0) * 1000.0
            return await self.client.wait_slot_released(
                id_slot,
                timeout_sec=self.inference_queue.server_release_timeout_sec,
                poll_interval_sec=self.inference_queue.poll_interval_sec,
            )

        return _check

    def _stream_lock(self, stream_id: str) -> asyncio.Lock:
        lock = self._stream_turn_locks.get(stream_id)
        if lock is None:
            lock = asyncio.Lock()
            self._stream_turn_locks[stream_id] = lock
        return lock

    def _register_turn_abort(
        self, stream_id: str, ev: asyncio.Event, *, owner_person_id: str | None = None
    ) -> None:
        self._active_turn_aborts.setdefault(stream_id, set()).add(ev)
        self._active_turn_owners.setdefault(stream_id, {})[ev] = owner_person_id

    def _unregister_turn_abort(self, stream_id: str, ev: asyncio.Event) -> None:
        evs = self._active_turn_aborts.get(stream_id)
        if evs is not None:
            evs.discard(ev)
            if not evs:
                self._active_turn_aborts.pop(stream_id, None)
        owners = self._active_turn_owners.get(stream_id)
        if owners is not None:
            owners.pop(ev, None)
            if not owners:
                self._active_turn_owners.pop(stream_id, None)
        bound_gids = self._abort_event_goals.pop(ev, None)
        if bound_gids:
            for gid in bound_gids:
                goal_evs = self._active_goal_aborts.get(gid)
                if goal_evs is not None:
                    goal_evs.discard(ev)
                    if not goal_evs:
                        self._active_goal_aborts.pop(gid, None)

    def _untrusted_worker_floor(self, now: datetime) -> InformationLabel:
        """Build dynamic untrusted research floor bound to configured untrusted retention days."""
        return _untrusted_worker_floor(now, self._untrusted_retention_days)

    def _register_goal_abort(self, goal_id: UUID, ev: asyncio.Event) -> None:
        self._active_goal_aborts.setdefault(goal_id, set()).add(ev)
        self._abort_event_goals.setdefault(ev, set()).add(goal_id)

    def _unregister_goal_abort(self, goal_id: UUID, ev: asyncio.Event) -> None:
        evs = self._active_goal_aborts.get(goal_id)
        if evs is not None:
            evs.discard(ev)
            if not evs:
                self._active_goal_aborts.pop(goal_id, None)
        gids = self._abort_event_goals.get(ev)
        if gids is not None:
            gids.discard(goal_id)
            if not gids:
                self._abort_event_goals.pop(ev, None)

    def _abort_goal_turns(self, goal_id: UUID) -> int:
        """Signal abort on all in-flight turns/re-entries bound to `goal_id` (M3)."""
        evs = list(self._active_goal_aborts.get(goal_id, ()))
        count = 0
        for ev in evs:
            if not ev.is_set():
                ev.set()
                count += 1
        return count

    def _abort_stream_turns(
        self,
        stream_id: str,
        *,
        only_owner_person_id: str | None = None,
    ) -> int:
        """Signal abort on active turn events in `stream_id` (optionally scoped by speaker)."""
        evs = list(self._active_turn_aborts.get(stream_id, ()))
        owners = self._active_turn_owners.get(stream_id, {})
        count = 0
        for ev in evs:
            if only_owner_person_id is not None and owners.get(ev) != only_owner_person_id:
                continue
            if not ev.is_set():
                ev.set()
                count += 1
        return count

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        self._active_turn_tasks.add(task)
        task.add_done_callback(self._active_turn_tasks.discard)

    async def wait_idle(self) -> None:
        """Await completion of all pending turn tasks and active Slot 2 worker jobs."""
        while True:
            if self._active_turn_tasks:
                tasks = list(self._active_turn_tasks)
                await asyncio.gather(*tasks, return_exceptions=True)
            await self.workers.wait_idle()
            if not self._active_turn_tasks and not self.workers.active_job_ids():
                break

    async def _update_goal_status(
        self,
        goal_id: UUID,
        status: Literal[
            "active",
            "awaiting_worker",
            "awaiting_confirmation",
            "completed",
            "cancelled",
            "superseded",
        ],
        *,
        bump_version: bool = False,
        expected_version: int | None = None,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """Transition goal status via CAS and prune handoff confidence on terminal transitions."""
        updated = await self.goals.update_status(
            goal_id,
            status,
            bump_version=bump_version,
            expected_version=expected_version,
            now=now,
        )
        if status in ("completed", "cancelled", "superseded"):
            self._goal_handoff_confidence.pop(goal_id, None)
        return updated

    async def _release_stranded_worker_goal(
        self, goal_id: UUID, *, expected_version: int, now: datetime
    ) -> None:
        """
        R-WK1 / D-I: an exit dropped this goal's worker work without ending the goal, so CAS it
        from `awaiting_worker` back to `active` (version bump, no active job). Skipped while
        closing: the next start releases every reloaded `awaiting_worker` goal instead.
        """
        if self._closing:
            return
        released = await self.goals.release_stranded_worker_goal(
            goal_id, expected_version=expected_version, now=now
        )
        if released is not None:
            self._goal_handoff_confidence.pop(goal_id, None)
            # TODO(D-I): tell the owner privately that the work was dropped. Deferred in this
            # phase (docs/REMAINING_WORK.md §4).

    def _evict_belief_conflicts(self, target_ids: set[str]) -> None:
        if not target_ids or not self._belief_conflicts_by_stream:
            return
        for sid in list(self._belief_conflicts_by_stream):
            kept = [
                entry
                for entry in self._belief_conflicts_by_stream[sid]
                if not (set(entry.get("assertion_ids", ())) & target_ids)
            ]
            if kept:
                self._belief_conflicts_by_stream[sid] = kept
            else:
                self._belief_conflicts_by_stream.pop(sid, None)

    def _evict_ram_ids(self, purged_ids: set[str]) -> None:
        all_ids = set(purged_ids)
        evicted_goals = self.goals.evict_ids(all_ids)
        all_ids.update(evicted_goals)
        self.privacy.add_to_purge_fence(all_ids)
        self.workers.signal_fenced_jobs(all_ids)
        self.world_state.evict_ids(all_ids)
        self.agenda.evict_ids(all_ids)
        self.actions.evict_ids(all_ids)
        self.personal_mcp.evict_ids(all_ids)
        self.inference_queue.evict_resident_cache()
        for gid in list(self._goal_handoff_confidence):
            if str(gid) in all_ids:
                self._goal_handoff_confidence.pop(gid, None)
        for gid in list(self._active_goal_aborts):
            if str(gid) in all_ids:
                self._abort_goal_turns(gid)
        self._evict_belief_conflicts(all_ids)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in all_ids]

    def _evict_retention_ram_ids(self, wiped_ids: set[str]) -> None:
        """Evict strictly exact retention-wiped IDs from RAM without cascading into OWNER/HOUSEHOLD records."""
        if not wiped_ids:
            return
        self.privacy.add_to_purge_fence(wiped_ids)
        self.workers.signal_fenced_jobs(wiped_ids)
        self.world_state.evict_ids(wiped_ids)
        self.goals.evict_ids(wiped_ids, cascade=False)
        self.agenda.evict_ids(wiped_ids, cascade=False)
        # Detach retention-expired raw STM source_event_ids on surviving RAM WatchItems
        # (matching SQLite watch_items.source_event_id = NULL & source_anchor handoff — HIGH-3)
        for wid, watch in list(self.agenda._items.items()):
            updates: dict[str, Any] = {}
            if watch.source_event_id is not None and str(watch.source_event_id) in wiped_ids:
                updates["source_event_id"] = None
            if watch.label is not None and (set(watch.label.source_ids) & wiped_ids):
                clean_srcs = tuple(s for s in watch.label.source_ids if s not in wiped_ids)
                # P6-MED-1: Also replace raw STM's expired content_expires_at with watch.expires_at
                # (matching SQLite label_json update in sweep_expired_retention)
                updates["label"] = watch.label.model_copy(
                    update={"source_ids": clean_srcs, "content_expires_at": watch.expires_at}
                )
            if updates:
                self.agenda._items[wid] = watch.model_copy(update=updates)
        self.actions.evict_ids(wiped_ids, cascade=False)
        self.personal_mcp.evict_ids(wiped_ids, cascade=False)
        self.inference_queue.evict_resident_cache()
        for gid in list(self._goal_handoff_confidence):
            if str(gid) in wiped_ids:
                self._goal_handoff_confidence.pop(gid, None)
        for gid in list(self._active_goal_aborts):
            if str(gid) in wiped_ids:
                self._abort_goal_turns(gid)
        self._evict_belief_conflicts(wiped_ids)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in wiped_ids]

    async def _resync_retention_goals(self, goal_ids: set[str]) -> None:
        """
        H1-P3 (C3): the retention sweep redacted these goals or cancelled them as orphaned
        `awaiting_confirmation` goals, bumping their version. Reload them into RAM and abort
        any in-flight turn bound to one, since its prompt may hold the old summary.
        """
        for gid in await self.goals.resync_goals_from_store(goal_ids):
            self._abort_goal_turns(gid)
            goal = self.goals.get_goal(gid)
            if goal is None or goal.status != "awaiting_worker":
                self._goal_handoff_confidence.pop(gid, None)

    async def start(self) -> None:
        """Open SQLite, seed RBAC, sweep expired records, restore state, and recover stuck actions/reminders."""
        self._closing = False
        await self.store.open()
        await self.identity.bootstrap_from_config(self.config.security)
        await self.privacy.sweep_expired_retention()
        await self.world_state.load_from_store()
        await self.agenda.load_from_store()
        await self.goals.load_from_store()
        await self.goals.sweep_expired_confirmations(actions=self.actions, bus=self.bus)
        await self.personal_mcp.start_from_store()
        recovered = await self.actions.recover_stuck_executing()
        if recovered:
            await self.mcp.reconcile_startup_unknowns(recovered)
        if self._enable_background_consolidation:
            self.consolidator.start()

    async def close(self) -> None:
        self._closing = True
        try:
            for sid in list(self._active_turn_aborts):
                self._abort_stream_turns(sid)
            for gid in list(self._active_goal_aborts):
                self._abort_goal_turns(gid)
            await self.consolidator.stop()
            await self.workers.close()
            tasks = list(self._active_turn_tasks)
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._active_turn_tasks.clear()

            await self.personal_mcp.aclose()
            if self.store._conn is not None:
                await self.world_state.persist_all_situations()
        finally:
            try:
                if self._owns_embedder:
                    close_embedder = getattr(self.embedder, "close", None)
                    if callable(close_embedder):
                        close_embedder()
            finally:
                try:
                    await self.store.close()
                finally:
                    if self._owns_client:
                        await self.client.close()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def register_output_sink(self, sink: OutputSink) -> None:
        self.output.register_sink(sink)
        self.personal_mcp.flush_due_timers()

    def register_text_sink(self, sink: OutputSink) -> None:
        """Register an eligible non-audio text sink usable for reminders under SpeechStop (P8)."""
        self.output.register_text_sink(sink)
        self.personal_mcp.flush_due_timers()

    def register_stream_sink(
        self, sink: StreamDeltaSink, *, on_end: StreamEndSink | None = None
    ) -> None:
        self.output.register_stream_sink(sink, on_end=on_end)

    def configure_stream(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        """
        Configure or update stream audience/capture policy.
        Whenever `audience_revision` bumps on an existing stream, immediately invalidates
        active in-flight streams and resident KV caches (M2, P2).
        """
        existed = stream_id in self.world_state._situations
        old_rev = self.world_state.get_audience_revision(stream_id) if existed else 0
        new_sit = self.world_state.configure_stream(
            stream_id,
            audience_mode=audience_mode,
            known_audience_ids=known_audience_ids,
            capture_policy=capture_policy,
        )
        if existed and new_sit.audience_revision != old_rev:
            self._abort_stream_turns(stream_id)
            self.inference_queue.evict_resident_cache()
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                task = loop.create_task(
                    self.output.invalidate_stream(stream_id, reason="stream_config_changed")
                )
                self._track_task(task)
        return new_sit

    async def update_stream_config(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        """Async variant of `configure_stream` awaiting active-stream invalidation & persistence (P2)."""
        existed = stream_id in self.world_state._situations
        old_rev = self.world_state.get_audience_revision(stream_id) if existed else 0
        new_sit = self.world_state.configure_stream(
            stream_id,
            audience_mode=audience_mode,
            known_audience_ids=known_audience_ids,
            capture_policy=capture_policy,
        )
        if existed and new_sit.audience_revision != old_rev:
            self._abort_stream_turns(stream_id)
            await self.output.invalidate_stream(stream_id, reason="stream_config_changed")
            self.inference_queue.evict_resident_cache()
        if self.store._conn is not None:
            await self.world_state.persist_situation(stream_id)
        return new_sit

    async def resume_stream_playback(self, stream_id: str) -> int:
        """
        Clear SpeechStop playback suppression on `stream_id` and deliver any deferred `due`
        reminders waiting for playback resumption (HIGH-6, P8).
        """
        self.output.clear_speech_stop(stream_id)
        delivered = 0
        candidates: dict[str, ReminderEntry] = {}

        for rid, entry in list(self.personal_mcp._due_reminders.items()):
            if entry.stream_id == stream_id:
                candidates[rid] = entry

        if self.store._conn is not None:
            for row in await self.store.list_due_reminders_for_recovery():
                if row.stream_id != stream_id or row.reminder_id in candidates:
                    continue
                if self.privacy.any_parent_fenced(
                    [p for p in (row.reminder_id, row.goal_id, row.source_event_id) if p]
                ):
                    continue
                due_dt = datetime.fromisoformat(row.due_at_utc) if row.due_at_utc else None
                entry = ReminderEntry(
                    reminder_id=row.reminder_id,
                    goal_id=row.goal_id,
                    source_event_id=row.source_event_id,
                    owner_person_id=row.owner_person_id,
                    stream_id=row.stream_id,
                    visibility_scope=row.visibility_scope,
                    text=row.text,
                    due_at_utc=due_dt,
                    due_at_label=row.due_at_label,
                    created_at=row.created_at,
                    delivery_id=row.delivery_id or str(uuid4()),
                    status=ReminderDeliveryState.DUE.value,
                )
                self.personal_mcp._due_reminders[entry.reminder_id] = entry
                candidates[entry.reminder_id] = entry

        for entry in candidates.values():
            fired = await self.personal_mcp._fire_reminder(
                entry, expected_statuses=(ReminderDeliveryState.DUE.value,)
            )
            if fired:
                delivered += 1
        return delivered

    async def forget_last_in_stream(self, stream_id: str, count: int = 1) -> PurgeReport:
        """Purge the most recent `count` non-efference events (SQLite + RAM) in `stream_id`."""
        if count <= 0:
            return await self.privacy.purge_events([])
        targets = await self.store.recent_non_efference_event_ids(stream_id, limit=count)
        if not targets:
            evs = self._last_event_by_stream.get(stream_id, [])
            targets = list(evs[-count:])

        ram_ids: set[str] = set()
        if not targets:
            window_turns = self.world_state.get_recent_turns(
                stream_id, limit=20, include_expired=True
            )
            human_indices = [
                idx for idx, t in enumerate(window_turns) if not t.is_efference_copy
            ]
            for idx in human_indices[-count:]:
                ram_ids.add(window_turns[idx].event_id)
                for later in window_turns[idx + 1 :]:
                    if not later.is_efference_copy:
                        break
                    ram_ids.add(later.event_id)
            if not ram_ids:
                ram_ids = {t.event_id for t in window_turns[-count:]}

        report = await self.privacy.purge_events(targets)
        if ram_ids:
            self._evict_ram_ids(ram_ids)
        await self.output.invalidate_stream(stream_id, reason="privacy_purge")
        self.inference_queue.evict_resident_cache()
        return report

    # ------------------------------------------------------------------
    # Concurrent Interrupt-Capable Ingress (`submit_percept`) & Main Loop
    # ------------------------------------------------------------------

    @staticmethod
    def _is_sender_admitted(sit: SituationalState, ident: ResolvedIdentity) -> bool:
        admitted = is_sender_admitted_to_stream(
            sit,
            speaker_person_id=ident.person_id,
            identity_confidence=ident.identity_confidence,
        )
        if not admitted:
            return False
        return (
            sit.audience_mode == "partial_unknown"
            or ident.permission_tier != PermissionTier.UNTRUSTED
        )

    def _compute_latch_mono_args(
        self, stream_id: str, percept_ts: datetime
    ) -> tuple[float | None, float | None]:
        """Return (last_ai_utterance_mono, now_mono) in live mode, or (None, None) in replay mode (M10)."""
        mono_ts = self.world_state.get_last_ai_utterance_mono(stream_id)
        if (
            self._use_monotonic_latch
            and mono_ts is not None
            and abs((utc_now() - percept_ts).total_seconds()) < 10.0
        ):
            return mono_ts, time.monotonic()
        return None, None

    def _is_cancel_phrase(self, text: str) -> Literal["plural", "singular"] | None:
        norm = _normalize_text(text)
        stripped, _ = _strip_leading_mention(norm, self.config.salience.assistant_names)
        plural = frozenset(p.lower() for p in self.config.salience.stage0_shortcuts.plural_cancel_phrases)
        if stripped in plural:
            return "plural"
        singular = frozenset(
            p.lower() for p in self.config.salience.stage0_shortcuts.singular_cancel_phrases
        )
        if stripped in singular:
            return "singular"
        return None

    async def submit_percept(self, percept: Percept) -> asyncio.Task[OutgoingAction | None]:
        """
        Non-blocking concurrent percept ingress (ADD-4, P10):
        - Verified Stage 0 controls (`speech_stop`, `cancel_goal`, in-flight turn cancel,
          `confirmation_reply`) run IMMEDIATELY without waiting behind blocked LLM decode/MCP waits.
        - Full perception/Executive turns run on tracked per-stream cancellable tasks serialized
          so there are never competing Executive writers.
        """
        self.consolidator.notify_live_activity()
        sit = self.world_state.get_situation(percept.stream_id)
        ident = await self.identity.resolve(percept.source, audience_mode=sit.audience_mode)
        sender_admitted = self._is_sender_admitted(sit, ident)

        if not sender_admitted:
            # Closed-channel outsider/unverified sender: silent quarantine with zero side effects (P1)
            async def _quarantined() -> OutgoingAction | None:
                return None

            task: asyncio.Task[OutgoingAction | None] = asyncio.create_task(_quarantined())
            self._track_task(task)
            return task

        speech_stop_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="speech_stop",
        )
        cancel_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="goal_cancel",
        )
        confirm_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="confirm",
        )
        active_goals = self.goals.active_goals_for_stream(percept.stream_id)
        pending_confs = self.goals.pending_confirmations_for_stream(
            percept.stream_id, now=percept.timestamp
        )
        last_mono, now_mono = self._compute_latch_mono_args(percept.stream_id, percept.timestamp)
        has_inflight = bool(self._active_turn_aborts.get(percept.stream_id))
        pre = evaluate_pre_gate(
            percept=percept,
            speaker_person_id=ident.person_id,
            speaker_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            situation=sit,
            active_goals_in_stream=active_goals,
            pending_confirmations_in_stream=pending_confs,
            output_active_in_stream=(
                self.world_state.is_output_active(percept.stream_id) or has_inflight
            ),
            config=self.config.salience,
            now=percept.timestamp,
            identity_confidence=ident.identity_confidence,
            confirm_confidence_for_tool=self.policy.confidence_floor_for_tool,
            sender_admitted=True,
            speech_stop_authorized=speech_stop_auth,
            cancel_authorized=cancel_auth,
            confirm_authorized=confirm_auth,
            last_ai_utterance_mono=last_mono,
            now_mono=now_mono,
            pending_confirmations_count=len(pending_confs),
        )

        # Fast interrupt checks BEFORE spawning a queued full turn:
        cancel_kind = self._is_cancel_phrase(percept.content) if pre.addressed_to_ai else None
        is_inflight_cancel = (
            cancel_auth
            and has_inflight
            and cancel_kind is not None
            and ident.identity_confidence >= 0.80
        )
        is_fast_control = (
            pre.route in ("speech_stop", "cancel_goal", "confirmation_reply")
            or pre.reason == "ambiguous_pending_confirmations"
            or is_inflight_cancel
        )
        if is_fast_control:
            # Execute immediately on the fast control path (zero blocking on slow Executive!)
            res = await self.handle_percept(percept)

            async def _done_control() -> OutgoingAction | None:
                return res

            ctrl_task: asyncio.Task[OutgoingAction | None] = asyncio.create_task(_done_control())
            self._track_task(ctrl_task)
            return ctrl_task

        if (
            _is_forget_candidate(percept.content)
            and pre.addressed_to_ai
            and ident.person_id is not None
            and ident.identity_confidence >= 0.80
            and has_inflight
        ):
            self._abort_stream_turns(percept.stream_id)

        async def _queued_turn() -> OutgoingAction | None:
            async with self._stream_lock(percept.stream_id):
                return await self.handle_percept(percept)

        turn_task: asyncio.Task[OutgoingAction | None] = asyncio.create_task(_queued_turn())
        self._track_task(turn_task)
        return turn_task

    async def handle_percept(self, percept: Percept) -> OutgoingAction | None:
        """Process a single Percept through Verified Admission -> Stage 0 -> 1 -> 2 -> Executive -> Output."""
        self.consolidator.notify_live_activity()
        sit = self.world_state.get_situation(percept.stream_id)
        await self.world_state.persist_situation(percept.stream_id)
        ident = await self.identity.resolve(percept.source, audience_mode=sit.audience_mode)
        event_id = str(percept.percept_id)

        # 1. Verified Stream Admission BEFORE any capture, Stage 0 shortcut, or context access (CRITICAL-2, HIGH-5, P1)
        sender_admitted = self._is_sender_admitted(sit, ident)
        if not sender_admitted:
            _ = evaluate_pre_gate(
                percept=percept,
                speaker_person_id=ident.person_id,
                speaker_is_owner=False,
                situation=sit,
                active_goals_in_stream=(),
                pending_confirmations_in_stream=(),
                output_active_in_stream=False,
                config=self.config.salience,
                now=percept.timestamp,
                identity_confidence=ident.identity_confidence,
                sender_admitted=False,
                control_authorized=False,
            )
            # Quarantine cleanly: zero SQLite writes, zero RAM pollution, zero closed-stream replies.
            return None

        # Sweep expired confirmations cleanly before Stage 0 / Executive
        await self.goals.sweep_expired_confirmations(
            now=percept.timestamp, actions=self.actions, bus=self.bus
        )

        # 2. Effective CapturePolicy & Visibility Scope (M7 >= 0.80 floor, unknown_bystander NO_STORE)
        effective_capture = sit.capture_policy
        if (
            ident.permission_tier == PermissionTier.UNTRUSTED
            and sit.audience_mode == "partial_unknown"
            and self.config.security.default_capture_policy.get("unknown_bystander")
            == CapturePolicy.NO_STORE
        ):
            effective_capture = CapturePolicy.NO_STORE
        is_ephemeral = effective_capture == CapturePolicy.NO_STORE

        # Always-ephemeral pre-capture holding for forget command candidates (HIGH-2, P4)
        forget_candidate = _is_forget_candidate(percept.content)

        # Snapshot prior turns & allowed audience scopes BEFORE building the percept's label
        recent_before_raw = self.world_state.get_recent_turns(
            percept.stream_id, limit=8, now=percept.timestamp
        )
        allowed_scopes = await self._allowed_scopes_for_stream(
            sit,
            current_speaker_id=ident.person_id,
            current_speaker_tier=ident.permission_tier,
            current_speaker_confidence=ident.identity_confidence,
            recent_turns=recent_before_raw,
        )

        vis_scope = visibility_scope_for_capture(
            situation=sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            effective_capture=effective_capture,
        )
        # If a guest/untrusted speaker is present in a partial_unknown room ("household" withheld
        # from current audience), an utterance spoken aloud in that room right now gets stream scope
        # (unless PRIVATE_ONLY, which stays strictly private:<speaker> and redirects to DM).
        if (
            vis_scope == "household"
            and sit.audience_mode == "partial_unknown"
            and "household" not in allowed_scopes
        ):
            vis_scope = f"stream:{sit.stream_id}"

        provenance: ProvenanceLevel = (
            "user_stated"
            if (
                ident.permission_tier in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                and ident.identity_confidence >= 0.80
            )
            else "external_untrusted"
        )
        # H2 / Decision 1: Low-confidence (< 0.80) turns (including low-confidence OWNER/HOUSEHOLD)
        # NEVER receive indefinite/extended STM retention — bound strictly to UNTRUSTED tier (<= 1d).
        effective_retention_tier = (
            PermissionTier.UNTRUSTED
            if (
                ident.identity_confidence < 0.80
                or ident.permission_tier == PermissionTier.UNTRUSTED
            )
            else ident.permission_tier
        )
        ret_days = self.config.security.retention_days.get(effective_retention_tier)
        if effective_retention_tier == PermissionTier.UNTRUSTED and ret_days is None:
            ret_days = self._untrusted_retention_days
        ret_exp = (
            percept.timestamp + timedelta(days=ret_days) if ret_days is not None else None
        )
        percept_tainted = (
            provenance == "external_untrusted"
            or ident.permission_tier in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
            or ident.identity_confidence < 0.80
        )
        percept_label = InformationLabel(
            visibility_constraints=(vis_scope,),
            capture_policy=effective_capture,
            provenance=provenance,
            context_tainted=percept_tainted,
            retention_class="raw",
            content_expires_at=ret_exp,
            source_ids=(event_id,),
        )
        percept_fragment = ContextFragment(
            fragment_id=event_id,
            kind="current_request",
            content=f"{ident.display_name}: {percept.content}",
            label=percept_label,
        )

        # ADD-2: Filter RAM window turns strictly by intended audience BEFORE prompt assembly!
        recent_admitted = self.world_state.get_recent_turns(
            percept.stream_id, limit=8, allowed_scopes=allowed_scopes, now=percept.timestamp
        )
        history_for_context = tuple(f"{t.speaker_label}: {t.content}" for t in recent_admitted)
        window_event_ids_for_context = [t.event_id for t in recent_admitted]
        window_fragments = tuple(
            ContextFragment(
                fragment_id=t.event_id,
                kind="window_turn",
                content=f"{t.speaker_label}: {t.content}",
                label=t.effective_label,
            )
            for t in recent_admitted
        )

        # Stage 0: Verified Control Authority + Monotonic/Replay Latch + Confirmation Disambiguation
        speech_stop_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="speech_stop",
        )
        cancel_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="goal_cancel",
        )
        confirm_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="confirm",
        )
        active_goals = self.goals.active_goals_for_stream(percept.stream_id)
        pending_confs = self.goals.pending_confirmations_for_stream(
            percept.stream_id, now=percept.timestamp
        )
        last_mono, now_mono = self._compute_latch_mono_args(percept.stream_id, percept.timestamp)
        has_inflight = bool(self._active_turn_aborts.get(percept.stream_id))

        pre = evaluate_pre_gate(
            percept=percept,
            speaker_person_id=ident.person_id,
            speaker_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            situation=sit,
            active_goals_in_stream=active_goals,
            pending_confirmations_in_stream=pending_confs,
            output_active_in_stream=(
                self.world_state.is_output_active(percept.stream_id) or has_inflight
            ),
            config=self.config.salience,
            now=percept.timestamp,
            identity_confidence=ident.identity_confidence,
            confirm_confidence_for_tool=self.policy.confidence_floor_for_tool,
            sender_admitted=True,
            speech_stop_authorized=speech_stop_auth,
            cancel_authorized=cancel_auth,
            confirm_authorized=confirm_auth,
            last_ai_utterance_mono=last_mono,
            now_mono=now_mono,
            pending_confirmations_count=len(pending_confs),
        )

        # Build WindowTurn; for forget_candidate defer RAM capture until Stage 2 confirms non-forget (MEDIUM-1)
        current_window_turn = WindowTurn(
            event_id=event_id,
            stream_id=percept.stream_id,
            speaker_person_id=ident.person_id,
            speaker_label=ident.display_name,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            content=percept.content,
            is_efference_copy=False,
            timestamp=percept.timestamp,
            label=percept_label,
        )
        if not forget_candidate:
            self.world_state.record_turn(current_window_turn)

        persisted_to_stm = False

        async def _persist_stm_if_permitted() -> None:
            nonlocal persisted_to_stm
            if persisted_to_stm or is_ephemeral:
                return
            if self.privacy.any_parent_fenced([event_id]):
                return
            ok = await self.store.append_short_term_event(
                event_id=event_id,
                trace_id=str(percept.trace_id),
                stream_id=percept.stream_id,
                visibility_scope=vis_scope,
                visibility_constraints=percept_label.visibility_constraints,
                speaker_person_id=ident.person_id,
                raw_content=percept.content,
                provenance=provenance,
                context_tainted=percept_tainted,
                retention_class="raw",
                event_timestamp=percept.timestamp,
                retention_expires_at=ret_exp,
                capture_policy=effective_capture,
            )
            if ok:
                persisted_to_stm = True
                self._last_event_by_stream.setdefault(percept.stream_id, []).append(event_id)

        if not is_ephemeral and not forget_candidate:
            await _persist_stm_if_permitted()

        if not is_ephemeral and not forget_candidate:
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                stage="stage0_pre_gate",
                payload={
                    "route": pre.route,
                    "reason": pre.reason,
                    "addressed": pre.addressed_to_ai,
                    "identity_confidence": ident.identity_confidence,
                },
                capture_policy=effective_capture,
            )

        # Fast Stage 0: SpeechStop (halts playback & in-flight decode; preserves goals & due reminders!)
        if pre.route == "speech_stop":
            self._abort_stream_turns(percept.stream_id)
            await self.bus.publish_control(
                SpeechStopSignal(
                    stream_id=percept.stream_id,
                    speaker_person_id=ident.person_id,
                    reason=pre.reason,
                )
            )
            return None

        # Fast Stage 0: Goal Cancel (also aborts in-flight Executive decode on the same stream — P10!)
        if pre.route == "cancel_goal" and pre.target_goal_ids:
            async with self._arbiter_lock:
                is_owner_cancel = (
                    ident.permission_tier == PermissionTier.OWNER
                    and ident.identity_confidence >= 0.90
                )
                self._abort_stream_turns(
                    percept.stream_id,
                    only_owner_person_id=None if is_owner_cancel else ident.person_id,
                )
                return await self._handle_cancel_shortcut(
                    percept=percept,
                    sit=sit,
                    ident=ident,
                    goal_ids=pre.target_goal_ids,
                    vis_scope=vis_scope,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    percept_label=percept_label,
                    persist_efference=(not is_ephemeral),
                )

        # Fast Stage 0: Cancel addressed while an in-flight turn is still decoding before Goal creation (P10)
        cancel_kind = self._is_cancel_phrase(percept.content) if pre.addressed_to_ai else None
        if (
            cancel_auth
            and has_inflight
            and cancel_kind is not None
            and ident.identity_confidence >= 0.80
        ):
            async with self._arbiter_lock:
                is_owner_cancel = (
                    ident.permission_tier == PermissionTier.OWNER
                    and ident.identity_confidence >= 0.90
                )
                aborted_cnt = self._abort_stream_turns(
                    percept.stream_id,
                    only_owner_person_id=(
                        None
                        if (is_owner_cancel and cancel_kind == "plural")
                        else ident.person_id
                    ),
                )
                if aborted_cnt == 0 and is_owner_cancel:
                    aborted_cnt = self._abort_stream_turns(percept.stream_id)
                cancelled = await self.goals.cancel_goals_for_speaker(
                    percept.stream_id,
                    ident.person_id,
                    cancel_all=(cancel_kind == "plural"),
                    speaker_is_owner=is_owner_cancel,
                    actions=self.actions,
                    now=percept.timestamp,
                )
                for cg in cancelled:
                    self._abort_goal_turns(cg.goal_id)
                    await self.workers.cancel_goal_jobs(cg.goal_id)
                    self._goal_handoff_confidence.pop(cg.goal_id, None)
                if aborted_cnt > 0 or cancelled:
                    msg = (
                        f"Cancelled {len(cancelled)} goal(s) and stopped the in-progress request."
                        if cancelled
                        else "Cancelled the in-progress request."
                    )
                    return await self.output.emit(
                        trace_id=percept.trace_id,
                        goal_id=cancelled[0].goal_id if cancelled else uuid4(),
                        target_stream_id=percept.stream_id,
                        text=msg,
                        source_event_ids=[event_id],
                        visibility_scope=vis_scope,
                        persist_efference=(not is_ephemeral),
                        label=percept_label,
                        expected_audience_revision=sit.audience_revision,
                        allowed_scopes=allowed_scopes,
                        now=percept.timestamp,
                    )

        # Fast Stage 0: Ambiguous Simultaneous Confirmations (P7 / HIGH-7 / P6-CRIT-1 — NEVER leak hidden summaries!)
        if pre.reason == "ambiguous_pending_confirmations":
            _conf, status = self.goals.find_unique_pending_confirmation(
                percept.stream_id,
                approver_person_id=ident.person_id,
                allowed_scopes=allowed_scopes,
                now=percept.timestamp,
            )
            if status != "unique":
                return await self._emit_ambiguous_confirmation_prompt(
                    percept=percept,
                    sit=sit,
                    ident=ident,
                    vis_scope=vis_scope,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    percept_label=percept_label,
                )

        # Fast Stage 0: Unique / Explicitly Disambiguated Confirmation Approval (P7 / HIGH-7 / P6-CRIT-1)
        if pre.route == "confirmation_reply" and pre.matched_confirmation_id is not None:
            target_conf_id = pre.matched_confirmation_id
            if pre.reason != "exact_confirmation_disambiguated_by_reply":
                unique_conf, conf_status = self.goals.find_unique_pending_confirmation(
                    percept.stream_id,
                    approver_person_id=ident.person_id,
                    allowed_scopes=allowed_scopes,
                    now=percept.timestamp,
                )
                if conf_status == "ambiguous":
                    return await self._emit_ambiguous_confirmation_prompt(
                        percept=percept,
                        sit=sit,
                        ident=ident,
                        vis_scope=vis_scope,
                        allowed_scopes=allowed_scopes,
                        source_event_id=event_id,
                        percept_label=percept_label,
                    )
                if conf_status == "unique" and unique_conf is not None:
                    target_conf_id = unique_conf.confirmation_id
                elif conf_status == "none":
                    return await self.output.emit(
                        trace_id=percept.trace_id,
                        goal_id=uuid4(),
                        target_stream_id=percept.stream_id,
                        text="That confirmation is no longer valid in this stream audience.",
                        source_event_ids=[event_id],
                        visibility_scope=vis_scope,
                        persist_efference=False,
                        label=percept_label,
                        expected_audience_revision=sit.audience_revision,
                        allowed_scopes=allowed_scopes,
                        now=percept.timestamp,
                    )
            async with self._arbiter_lock:
                return await self._handle_confirmation_shortcut(
                    percept=percept,
                    sit=sit,
                    ident=ident,
                    confirmation_id=target_conf_id,
                    vis_scope=vis_scope,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    percept_label=percept_label,
                    persist_efference=(not is_ephemeral),
                )

        # Register per-turn abort event for Stage 1/2/Executive cancellation (P10)
        turn_abort = asyncio.Event()
        self._register_turn_abort(percept.stream_id, turn_abort, owner_person_id=ident.person_id)
        try:
            return await self._handle_perception_and_executive(
                percept=percept,
                sit=sit,
                ident=ident,
                event_id=event_id,
                vis_scope=vis_scope,
                effective_capture=effective_capture,
                is_ephemeral=is_ephemeral,
                forget_candidate=forget_candidate,
                persisted_to_stm=persisted_to_stm,
                persist_stm_cb=_persist_stm_if_permitted,
                current_window_turn=current_window_turn,
                percept_label=percept_label,
                percept_fragment=percept_fragment,
                recent_before_raw=recent_before_raw,
                recent_admitted=recent_admitted,
                history_for_context=history_for_context,
                window_event_ids_for_context=window_event_ids_for_context,
                window_fragments=window_fragments,
                allowed_scopes=allowed_scopes,
                pre=pre,
                turn_abort=turn_abort,
            )
        finally:
            self._unregister_turn_abort(percept.stream_id, turn_abort)

    async def _handle_perception_and_executive(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        event_id: str,
        vis_scope: str,
        effective_capture: CapturePolicy,
        is_ephemeral: bool,
        forget_candidate: bool,
        persisted_to_stm: bool,
        persist_stm_cb: Callable[[], Awaitable[None]],
        current_window_turn: WindowTurn,
        percept_label: InformationLabel,
        percept_fragment: ContextFragment,
        recent_before_raw: tuple[WindowTurn, ...],
        recent_admitted: tuple[WindowTurn, ...],
        history_for_context: tuple[str, ...],
        window_event_ids_for_context: list[str],
        window_fragments: tuple[ContextFragment, ...],
        allowed_scopes: tuple[str, ...],
        pre: Any,
        turn_abort: asyncio.Event,
    ) -> OutgoingAction | None:
        # Stage 1 & Stage 2 on Pinned Slot 0 via InferenceQueue (A1 private watch lane, A4 prefix reservation)
        active_agenda = self.agenda.eligible_agenda(
            situation=sit,
            allowed_scopes=allowed_scopes,
            now=percept.timestamp,
        )
        # CRITICAL-2: On PRIVATE_ONLY / private:<speaker> turns, NEVER allow another person's
        # watch item to observe or match this speaker's private utterance!
        if vis_scope.startswith("private:") or any(
            sc.startswith("private:") for sc in percept_label.visibility_constraints
        ):
            active_agenda = AttentionAgenda(
                items=tuple(
                    w
                    for w in active_agenda.items
                    if ident.person_id is not None and w.owner_person_id == ident.person_id
                ),
                updated_at=active_agenda.updated_at,
            )
        private_agenda_present = sit.audience_mode != "private_dm" and any(
            w.visibility_scope.startswith("private:") or w.delivery_policy == "private_dm_only"
            for w in active_agenda.items
        )
        private_agenda_src_ids = list(
            dict.fromkeys(
                str(w.source_event_id)
                for w in active_agenda.items
                if w.source_event_id is not None and w.visibility_scope.startswith("private:")
            )
        )
        matched_watches: list[WatchItem] = []
        stage1_msgs: list[dict[str, str]]
        gate_decision: Literal["S", "N", "E"] = "E"
        low_confidence_fallback = False
        stage2_saw_private_watches = False

        # Compute whether the admitted prompt context contains NO_STORE fragments (ADD-3)
        stage0_bundle_preview, _ = assemble_context_bundle(
            purpose="perception_preview",
            situation=sit,
            allowed_scopes=tuple(dict.fromkeys([*allowed_scopes, vis_scope])),
            fragments=[percept_fragment, *window_fragments],
            allow_no_store=True,
            now=percept.timestamp,
        )
        perception_trace_capture = (
            CapturePolicy.NO_STORE
            if (
                is_ephemeral
                or forget_candidate
                or private_agenda_present
                or not label_permits_persistence(stage0_bundle_preview.effective_label)
            )
            else effective_capture
        )

        # Estimate & trim Slot 0 prompt inputs to Slot 0's input budget before acquiring Slot 0 (MEDIUM-5 / P10)
        profile = self.config.models.current_profile
        slot0_role = profile.roles["perception_full"]
        slot0_queue_max_prompt = max(
            min(self.inference_queue.per_slot_limit, self.inference_queue.ctx_size)
            - slot0_role.max_tokens
            - 128,
            256,
        )
        role_input_budget = slot0_role.effective_input_budget(
            profile.server, template_overhead_tokens=128
        )
        slot0_max_prompt_tokens = (
            min(slot0_queue_max_prompt, role_input_budget)
            if role_input_budget is not None
            else slot0_queue_max_prompt
        )
        slot0_max_chars = max(int(slot0_max_prompt_tokens * 2.8) - 256, 512)
        slot0_fixed_chars = (
            1800
            + sum(len(w.description) + 40 for w in active_agenda.items)
            + len(ident.display_name)
            + 16
        )
        slot0_avail_chars = max(slot0_max_chars - slot0_fixed_chars, 256)
        slot0_content = slot0_role.truncate_to_input_budget(
            percept.content, server=profile.server
        )
        latest_char_cap = max(int(slot0_avail_chars * 0.75), 256)
        if len(slot0_content) > latest_char_cap:
            slot0_content = slot0_content[:latest_char_cap] + "\n...[truncated to Slot 0 budget]"
        slot0_percept = (
            percept.model_copy(update={"content": slot0_content})
            if slot0_content != percept.content
            else percept
        )
        rem_hist_chars = max(slot0_avail_chars - len(slot0_content), 0)
        trimmed_hist_rev: list[str] = []
        used_hist_chars = 0
        for h_line in reversed(history_for_context):
            if used_hist_chars >= rem_hist_chars:
                break
            remaining = rem_hist_chars - used_hist_chars
            if len(h_line) > remaining:
                if remaining >= 64:
                    trimmed_hist_rev.append(h_line[: remaining - 16] + "...[truncated]")
                    used_hist_chars = rem_hist_chars
                break
            trimmed_hist_rev.append(h_line)
            used_hist_chars += len(h_line)
        slot0_history = tuple(reversed(trimmed_hist_rev))
        stage1_preview_chars = (
            1800
            + sum(len(h) for h in slot0_history)
            + len(slot0_content)
            + sum(len(w.description) + 40 for w in active_agenda.items)
        )
        slot0_prompt_tokens = min(
            _estimate_prompt_tokens(stage1_preview_chars), slot0_max_prompt_tokens
        )
        slot0_prefix_key = (
            f"slot0:{percept.stream_id}:rev{sit.audience_revision}:priv={int(private_agenda_present)}"
        )

        try:
            async with self.inference_queue.slot_session(
                id_slot=slot0_role.id_slot,
                priority=PRIORITY_PERCEPTION,
                prompt_tokens=slot0_prompt_tokens,
                output_tokens=slot0_role.max_tokens,
                thinking_tokens=0,
                template_overhead=128,
                prefix_key=slot0_prefix_key,
                abort_event=turn_abort,
            ) as slot0_res:
                if pre.route == "stage1_micro_gate":
                    gate_out = await self.micro_gate.evaluate(
                        percept=slot0_percept,
                        speaker_label=ident.display_name,
                        situation=sit,
                        recent_history=slot0_history,
                        agenda=active_agenda,
                        in_active_latch=pre.addressed_to_ai,
                        abort_event=slot0_res.abort_event,
                    )
                    if slot0_res.abort_event.is_set() or self.privacy.any_parent_fenced([event_id]):
                        return None
                    stage1_msgs = gate_out.stage1_messages
                    matched_watches = list(
                        dict.fromkeys(
                            [
                                *gate_out.matched_watch_items,
                                *detect_matched_watch_items(percept, active_agenda),
                            ]
                        )
                    )
                    gate_decision = gate_out.result.decision
                    low_confidence_fallback = gate_out.result.low_confidence_fallback
                    await self.store.record_trace(
                        trace_id=percept.trace_id,
                        event_id=event_id,
                        context_event_ids=list(
                            dict.fromkeys([*window_event_ids_for_context, *private_agenda_src_ids])
                        ),
                        stage="stage1_micro_gate",
                        payload=gate_out.result.model_dump(mode="json"),
                        capture_policy=perception_trace_capture,
                    )
                    if gate_decision == "S":
                        return None
                    # Stage 2 suffix extension in the SAME Slot 0 reservation (100% KV prefix reuse!)
                    stage2_saw_private_watches = private_agenda_present
                    parsed = await self.full_parser.parse(
                        stage1_messages=stage1_msgs,
                        include_private_watches=True,
                        abort_event=slot0_res.abort_event,
                    )
                else:
                    # Direct addressed turn: match private watch hints deterministically in code,
                    # and run Stage 2 via clean public parse (ZERO private watch text in prompt — M1!)
                    matched_watches = list(detect_matched_watch_items(percept, active_agenda))
                    if private_agenda_present:
                        stage2_saw_private_watches = False
                        parsed = await self.full_parser.parse_public(
                            agenda=active_agenda,
                            recent_history=slot0_history,
                            latest_line=f"{ident.display_name}: {slot0_content}",
                            floor_holder=sit.floor_holder_person_id,
                            in_active_latch=True,
                            allowed_scopes=allowed_scopes,
                            abort_event=slot0_res.abort_event,
                        )
                    else:
                        stage1_msgs = build_stage1_messages(
                            agenda=active_agenda,
                            recent_history=slot0_history,
                            latest_line=f"{ident.display_name}: {slot0_content}",
                            floor_holder=sit.floor_holder_person_id,
                            in_active_latch=True,
                        )
                        parsed = await self.full_parser.parse(
                            stage1_messages=stage1_msgs,
                            include_private_watches=True,
                            abort_event=slot0_res.abort_event,
                        )

                if slot0_res.abort_event.is_set() or self.privacy.any_parent_fenced([event_id]):
                    self.inference_queue.set_release_hint(slot0_res, aborted=True)
                    return None
                if not private_agenda_present and not is_ephemeral and not forget_candidate:
                    self.inference_queue.set_release_hint(
                        slot0_res, resident_tokens=slot0_prompt_tokens
                    )
        except ReservationAbortedError:
            return None
        except InferenceQueueError as exc:
            logger.warning("Slot 0 perception queue unavailable (%s); degrading cleanly.", exc)
            return None

        # Merge semantic WatchItem matches reported by Stage 2 ONLY from watches visible to that Stage 2 pass
        seen_watch_ids = {w.watch_id for w in matched_watches}
        if stage2_saw_private_watches or not private_agenda_present:
            for idx in parsed.matched_watch_indices:
                if 0 <= idx < len(active_agenda.items):
                    item = active_agenda.items[idx]
                    if item.watch_id not in seen_watch_ids:
                        matched_watches.append(item)
                        seen_watch_ids.add(item.watch_id)
        else:
            public_only_items = [
                w
                for w in active_agenda.items
                if w.delivery_policy != "private_dm_only"
                and not w.visibility_scope.startswith("private:")
            ]
            for idx in parsed.matched_watch_indices:
                if 0 <= idx < len(public_only_items):
                    item = public_only_items[idx]
                    if item.watch_id not in seen_watch_ids:
                        matched_watches.append(item)
                        seen_watch_ids.add(item.watch_id)

        # Filter out any watch item fenced mid-flight
        matched_watches = [
            w
            for w in matched_watches
            if not self.privacy.any_parent_fenced(
                [
                    str(w.watch_id),
                    *([str(w.source_event_id)] if w.source_event_id is not None else []),
                ]
            )
        ]

        private_watches = [
            w
            for w in matched_watches
            if (w.delivery_policy == "private_dm_only" or w.visibility_scope.startswith("private:"))
            and sit.audience_mode != "private_dm"
        ]
        public_watches = [w for w in matched_watches if w not in private_watches]
        matched_watch_src_ids = list(
            dict.fromkeys(
                str(w.source_event_id) for w in matched_watches if w.source_event_id is not None
            )
        )
        public_watch_src_ids = list(
            dict.fromkeys(
                str(w.source_event_id) for w in public_watches if w.source_event_id is not None
            )
        )

        # Always-Ephemeral Forget Requests (HIGH-2, P4, P5):
        # NEVER persist command text or Stage 2 traces to SQLite; evict RAM on every branch!
        if parsed.intent == IntentType.FORGET_REQUEST:
            forget_scopes = tuple(
                dict.fromkeys(
                    [
                        *allowed_scopes,
                        vis_scope,
                        *(
                            [f"private:{ident.person_id}"]
                            if ident.person_id and ident.identity_confidence >= 0.80
                            else []
                        ),
                    ]
                )
            )
            return await self._handle_forget_request(
                percept=percept,
                sit=sit,
                ident=ident,
                parsed=parsed,
                allowed_scopes=forget_scopes,
                vis_scope=vis_scope,
                forget_event_id=event_id,
                was_persisted_to_stm=persisted_to_stm,
            )

        # Confirmed NOT a forget request -> record deferred RAM turn and persist held STM row if permitted (MEDIUM-1)
        if forget_candidate:
            if not self.privacy.any_parent_fenced([event_id]):
                self.world_state.record_turn(current_window_turn)
            if not is_ephemeral:
                await persist_stm_cb()

        stage2_ctx_ids = list(
            dict.fromkeys(
                [*window_event_ids_for_context, *private_agenda_src_ids, *matched_watch_src_ids]
            )
        )
        # M1 / CRITICAL-1: NEVER write parsed_json or shared-room trace when private_agenda_present or NO_STORE!
        stage2_trace_cap = (
            CapturePolicy.NO_STORE
            if (
                is_ephemeral
                or private_agenda_present
                or bool(private_watches)
                or not label_permits_persistence(stage0_bundle_preview.effective_label)
            )
            else effective_capture
        )
        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            context_event_ids=stage2_ctx_ids,
            stage="stage2_full_parse",
            payload=parsed.model_dump(mode="json"),
            capture_policy=stage2_trace_cap,
        )
        # P6-HIGH-1: Only persist Stage 2 parsed_json directly onto `short_term_events` when NO
        # external rolling-window turns entered Stage 2 (self-contained parse). When window turns
        # were exposed, `stage2_full_parse` is already stored in `cognitive_traces` WITH full
        # `trace_context_events` linkage so both explicit forget and retention sweeps purge it cleanly!
        if (
            not is_ephemeral
            and not private_watches
            and not private_agenda_present
            and not window_event_ids_for_context
            and stage2_trace_cap != CapturePolicy.NO_STORE
            and label_permits_persistence(stage0_bundle_preview.effective_label)
        ):
            await self.store.update_short_term_event_parsed(
                event_id, parsed.model_dump(mode="json")
            )

        # On N decision, stay silent unless low-mass AND Stage 2 confirms direct request or WatchItem match
        if gate_decision == "N":
            allow_engage = pre.addressed_to_ai or bool(active_agenda.items)
            should_escalate = (
                low_confidence_fallback
                and allow_engage
                and (
                    (
                        parsed.target_kind == "self"
                        and parsed.intent
                        in (
                            IntentType.DIRECT_REQUEST,
                            IntentType.QUESTION,
                            IntentType.FORGET_REQUEST,
                            IntentType.CONFIRMATION_REPLY,
                        )
                    )
                    or bool(matched_watches)
                )
            )
            if not should_escalate:
                return None

        # Mark matched WatchItems fired (never persisting fired_at to SQLite on NO_STORE turns)
        for watch in matched_watches:
            await self.agenda.mark_fired(
                watch.watch_id, now=percept.timestamp, persist=(not is_ephemeral)
            )

        private_by_owner: dict[str, list[WatchItem]] = {}
        for watch in private_watches:
            private_by_owner.setdefault(watch.owner_person_id, []).append(watch)

        is_direct_ai_turn = (pre.route == "direct_full_parse") or (
            pre.addressed_to_ai and parsed.target_kind == "self"
        )

        # Case B: Unaddressed ambient turn matching ONLY private_dm_only watch item(s) (A1, P12)
        if private_by_owner and not is_direct_ai_turn and not public_watches:
            # Evict Slot 0 private-lane cache before leaving perception
            self.inference_queue.evict_resident_cache(slot0_role.id_slot)
            return await self._handle_ambient_private_watches(
                percept=percept,
                sit=sit,
                ident=ident,
                event_id=event_id,
                effective_capture=effective_capture,
                is_ephemeral=is_ephemeral,
                percept_label=percept_label,
                private_by_owner=private_by_owner,
                recent_admitted=recent_admitted,
                recent_before_raw=recent_before_raw,
                allowed_scopes=allowed_scopes,
                parsed=parsed,
                turn_abort=turn_abort,
            )

        # If Stage 2 ran in the private matching lane (ambient with private watches) AND a public
        # room reply is also required, drop private-lane reasoning/KV suffix and sanitize/re-parse!
        public_parsed = parsed
        if stage2_saw_private_watches:
            self.inference_queue.evict_resident_cache(slot0_role.id_slot)
            if parsed.memory_queries:
                try:
                    async with self.inference_queue.slot_session(
                        id_slot=slot0_role.id_slot,
                        priority=PRIORITY_PERCEPTION,
                        prompt_tokens=slot0_prompt_tokens,
                        output_tokens=slot0_role.max_tokens,
                        thinking_tokens=0,
                        template_overhead=128,
                        prefix_key=f"slot0:{percept.stream_id}:rev{sit.audience_revision}:pub",
                        abort_event=turn_abort,
                    ) as pub_slot:
                        public_parsed = await self.full_parser.parse_public(
                            agenda=active_agenda,
                            recent_history=slot0_history,
                            latest_line=f"{ident.display_name}: {slot0_content}",
                            floor_holder=sit.floor_holder_person_id,
                            in_active_latch=pre.addressed_to_ai,
                            allowed_scopes=allowed_scopes,
                            abort_event=pub_slot.abort_event,
                        )
                except ReservationAbortedError:
                    return None
                except InferenceQueueError as exc:
                    logger.warning(
                        "Slot 0 public re-parse queue unavailable (%s); degrading cleanly.", exc
                    )
                    return None
            else:
                public_parsed = parsed.model_copy(
                    update={
                        "topic_summary": percept.content.strip()[:120] or "User request",
                        "memory_queries": [],
                    }
                )

        # Case A: Direct addressed turn (or public watch) + matched private_dm_only watch(es):
        # Deliver isolated out-of-band private DM nudge(s) per owner, keep main reply in stream!
        if private_by_owner:
            await self._emit_out_of_band_private_watches(
                percept=percept,
                event_id=event_id,
                is_ephemeral=is_ephemeral,
                percept_label=percept_label,
                private_by_owner=private_by_owner,
            )

        # Determine final output stream target & audience scopes:
        # If capture_policy==PRIVATE_ONLY on a shared room produced private:<speaker>, route output
        # to dm:<speaker> rather than leaking private:<speaker> into the shared room (ADD-2, P2).
        stream_target = percept.stream_id
        output_sit = sit
        output_allowed_scopes = allowed_scopes
        if (
            vis_scope.startswith("private:")
            and vis_scope not in allowed_scopes
            and ident.person_id is not None
            and vis_scope == f"private:{ident.person_id}"
        ):
            stream_target = f"dm:{ident.person_id}"
            output_sit = self._ensure_private_dm_situation(stream_target, ident.person_id)
            output_allowed_scopes = await self._allowed_scopes_for_stream(output_sit)

        # Adaptive audience-filtered MemoryMerger recall across STM FTS5, 3-time Beliefs & LTM Episodes (C5/C7)
        recall_world_time = self._optional_aware_dt(
            percept.structured_payload.get("world_time_utc")
        )
        recall_belief_time = self._optional_aware_dt(
            percept.structured_payload.get("belief_time_utc")
        )
        base_recall_ctx = MemoryQueryContext(
            queries=tuple(public_parsed.memory_queries),
            allowed_scopes=output_allowed_scopes,
            stream_id=stream_target,
            world_time_utc=recall_world_time,
            belief_time_utc=recall_belief_time,
            now=percept.timestamp,
            intent=public_parsed.intent,
            max_fragments=8,
            max_chars=3200,
            skip_ids=frozenset({event_id}),
        )
        recall_packet = await self.memory_merger.recall(base_recall_ctx)
        recalled_fragments: list[ContextFragment] = list(recall_packet.fragments)
        recalled_event_ids: list[str] = list(recall_packet.recalled_ids)
        has_untrusted_mem = bool(recall_packet.has_untrusted or recall_packet.context_tainted)

        public_watch_fragments = tuple(
            ContextFragment(
                fragment_id=str(w.watch_id),
                kind="watch_item",
                content=w.description,
                label=_label_from_watch_item(w),
            )
            for w in public_watches
        )

        # R-IF1: the goal and pending-confirmation text the Executive sees is labelled context.
        goal_context_frags = self.goals.context_fragments(
            stream_target, allowed_scopes=output_allowed_scopes, now=percept.timestamp
        )

        # Assemble BOTH:
        # 1. `broad_bundle` (conversational context: current request + admitted window + explicit
        #    recalls + public watches + active goals / pending confirmations)
        # 2. `commitment_bundle` (restricted commitment context: ONLY current request + explicit refs, ZERO window!)
        broad_bundle, _dropped_broad = assemble_context_bundle(
            purpose="executive_broad",
            situation=output_sit,
            allowed_scopes=output_allowed_scopes,
            fragments=[
                percept_fragment,
                *window_fragments,
                *recalled_fragments,
                *public_watch_fragments,
                *goal_context_frags,
            ],
            allow_no_store=True,
            now=percept.timestamp,
        )
        handle_map, goals_block, pending_conf_block = self._render_goal_context(
            stream_target,
            bundle=broad_bundle,
            allowed_scopes=output_allowed_scopes,
            now=percept.timestamp,
        )
        admitted_goal_frags = _goal_context_fragments_of(broad_bundle)
        commitment_bundle = build_restricted_commitment_bundle(
            situation=output_sit,
            allowed_scopes=output_allowed_scopes,
            current_request=percept_fragment,
            explicit_refs=[*recalled_fragments, *public_watch_fragments],
            now=percept.timestamp,
        )

        # Keep admitted prompt lines strictly aligned with fragments that survived label/expiry filtering!
        admitted_window_lines = tuple(
            f.content for f in broad_bundle.fragments if f.kind == "window_turn"
        )
        admitted_recalled_lines = [
            f.content for f in broad_bundle.fragments if f.kind == "recalled_memory"
        ]
        admitted_window_turns = tuple(
            t
            for t in recent_admitted
            if any(f.fragment_id == t.event_id for f in broad_bundle.fragments)
        )

        broad_is_ephemeral = is_ephemeral or not label_permits_persistence(
            broad_bundle.effective_label
        )
        broad_trace_capture = (
            CapturePolicy.NO_STORE if broad_is_ephemeral else effective_capture
        )

        # Content Dependency IDs (DERIVATION_EDGES)
        broad_source_ids = list(
            dict.fromkeys([event_id, *broad_bundle.effective_label.source_ids])
        )
        if self.privacy.any_parent_fenced(broad_source_ids):
            return None

        # Complete 4-source taint computation (incl. label taint propagation across recall/window)
        context_tainted, taint_sources = compute_turn_taint(
            recent_turns=recent_before_raw,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            has_untrusted_memory=(
                has_untrusted_mem or broad_bundle.effective_label.context_tainted
            ),
        )
        if broad_bundle.effective_label.context_tainted and not context_tainted:
            context_tainted = True
            taint_sources = (*taint_sources, "labelled_context_taint")

        exec_role = self.config.models.current_profile.roles["executive"]
        budget = select_thinking_budget(public_parsed, exec_role)
        effective_read_tier = self._effective_read_tier(
            sit=output_sit,
            ident=ident,
            allowed_scopes=output_allowed_scopes,
            recent_turns=recent_before_raw,
        )

        def _can_read_entity(entity_id: str) -> bool:
            return self.policy.can_read_resource(
                entity_id,
                permission_tier=effective_read_tier,
                speaker_person_id=ident.person_id,
            )

        snapshot = self.world_state.format_present_snapshot(
            percept.stream_id,
            now=percept.timestamp,
            entity_filter=_can_read_entity,
        )

        safe_default_summary = (
            (percept.content.strip()[:120] or "User request")
            if (
                private_watches
                or private_agenda_present
                or broad_is_ephemeral
                or bool(window_event_ids_for_context)
            )
            else public_parsed.topic_summary
        )

        # Exposure IDs (TRACE_CONTEXT_EVENTS) vs. Content Dependency IDs (DERIVATION_EDGES)
        exec_ctx_ids = list(
            dict.fromkeys(
                [
                    *window_event_ids_for_context,
                    *recalled_event_ids,
                    *public_watch_src_ids,
                    *broad_bundle.effective_label.source_ids,
                    *(str(w.watch_id) for w in public_watches),
                    *(str(gid) for gid in handle_map.values()),
                ]
            )
        )
        exec_res = await self._deliberate_with_optional_stream(
            stream_target=stream_target,
            target_sit=output_sit,
            target_allowed_scopes=output_allowed_scopes,
            stream_label=broad_bundle.effective_label,
            source_event_ids=broad_source_ids,
            present_snapshot=snapshot,
            active_goals_block=goals_block,
            recent_history=admitted_window_lines,
            recalled_snippets=tuple(admitted_recalled_lines[:8]),
            speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
            utterance=percept.content,
            thinking_budget=budget,
            context_tainted=context_tainted,
            taint_sources=taint_sources,
            pending_confirmations_block=pending_conf_block,
            owner_person_id=ident.person_id,
            turn_abort=turn_abort,
            now=percept.timestamp,
        )
        if exec_res.aborted or turn_abort.is_set() or self.privacy.any_parent_fenced(broad_source_ids):
            return None

        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            context_event_ids=exec_ctx_ids,
            stage="executive_plan",
            payload={
                "output": exec_res.output.model_dump(mode="json"),
                "context_tainted": context_tainted,
                "taint_sources": list(taint_sources),
                "ungrounded_claim": exec_res.ungrounded_claim_detected,
                "streamed_chars": exec_res.streamed_chars,
                "input_trimmed": exec_res.input_trimmed,
                "wall_ms": round(exec_res.wall_ms, 1),
            },
            capture_policy=broad_trace_capture,
        )

        out = exec_res.output

        # Never create a new GoalRecord on ObserveOnlyOutput (still honor authorized cancellations)
        if isinstance(out, ObserveOnlyOutput):
            await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
            watch_label = self._resolve_commitment_label(
                out=out,
                commitment_bundle=commitment_bundle,
                admitted_window_turns=admitted_window_turns,
                speaker_person_id=ident.person_id,
                goal_fragments=admitted_goal_frags,
            )
            await self._register_watch_proposals(
                out=out,
                active_goal_id=None,
                percept=percept,
                ident=ident,
                vis_scope=vis_scope,
                context_tainted=context_tainted,
                commitment_label=watch_label,
                ephemeral=(is_ephemeral or not label_permits_persistence(watch_label)),
            )
            return None

        def _bind_goal_abort(goal_obj: GoalRecord) -> None:
            self._register_goal_abort(goal_obj.goal_id, turn_abort)
            live = self.goals.get_goal(goal_obj.goal_id)
            if (
                live is None
                or live.status not in ACTIVE_GOAL_STATUSES
                or live.goal_version != goal_obj.goal_version
            ):
                turn_abort.set()

        request_summary = percept.content.strip()[:120] or "User request"

        def _eligible_goal_summary(final_out: object, isolated: bool) -> str:
            """
            C2 commitment provenance: the summary a new goal is stored with. A summary the
            restricted commitment pass produced is formed in the authorized context and kept.
            Any other candidate (the deliberation's own summary, or one carried across
            escalation) must pass `_goal_summary_is_eligible`; otherwise the goal is summarized
            by the current request, which is always in the restricted context.
            """
            own = getattr(final_out, "goal_summary", None)
            if own and isolated:
                return str(own)
            candidate = str(own or safe_default_summary)
            if self._goal_summary_is_eligible(
                candidate,
                commitment_bundle=commitment_bundle,
                admitted_window_turns=admitted_window_turns,
                goal_fragments=admitted_goal_frags,
                speaker_person_id=ident.person_id,
            ):
                return candidate
            return request_summary

        async def _observe_after_restricted_pass(
            obs: ObserveOnlyOutput, restricted_label: InformationLabel
        ) -> None:
            """
            R-ISO1: a restricted commitment pass that decides `observe_only` is honored exactly as
            a fresh `observe_only` (no GoalRecord; authorized cancellations and watch proposals
            only), labelled with the restricted context it was generated from. Goal creation is
            deferred across escalation, so no goal can exist here; any that somehow does is closed
            exactly as the escalation copies close one.
            """
            await self._apply_cancel_handles(out=obs, handle_map=handle_map, ident=ident)
            await self._register_watch_proposals(
                out=obs,
                active_goal_id=active_goal.goal_id if active_goal is not None else None,
                percept=percept,
                ident=ident,
                vis_scope=vis_scope,
                context_tainted=context_tainted,
                commitment_label=restricted_label,
                ephemeral=(is_ephemeral or not label_permits_persistence(restricted_label)),
            )
            if (
                active_goal is not None
                and goal_created_here
                and not self.goals.has_open_confirmations(
                    active_goal.goal_id, now=percept.timestamp
                )
            ):
                await self._update_goal_status(active_goal.goal_id, "completed")

        # Defer goal creation across Pass-1 EscalateThinkOutput / RequestMoreMemoryOutput so
        # broad Pass-1 goals are NEVER pre-created or leaked before Pass-2 narrowing (H4).
        active_goal: GoalRecord | None = None
        goal_created_here = False
        commitment_label: InformationLabel = commitment_bundle.effective_label
        commitment_isolated = False
        commitment_ephemeral = (
            is_ephemeral
            or not label_permits_persistence(commitment_label)
            or broad_is_ephemeral
        )
        if isinstance(out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
            await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
            safe_default_summary = getattr(out, "goal_summary", None) or safe_default_summary
        else:
            # Resolve Restricted Commitment Context BEFORE creating goals/grants/watches/writes (A2, P2, P3)
            out, exec_res, commitment_label, commitment_isolated = (
                await self._isolate_durable_commitment_if_needed(
                    out=out,
                    exec_res=exec_res,
                    broad_bundle=broad_bundle,
                    commitment_bundle=commitment_bundle,
                    admitted_window_turns=admitted_window_turns,
                    goal_fragments=admitted_goal_frags,
                    stream_target=stream_target,
                    output_sit=output_sit,
                    output_allowed_scopes=output_allowed_scopes,
                    snapshot=snapshot,
                    goals_block=goals_block,
                    pending_conf_block=pending_conf_block,
                    ident=ident,
                    percept=percept,
                    budget=budget,
                    context_tainted=context_tainted,
                    taint_sources=taint_sources,
                    turn_abort=turn_abort,
                )
            )
            if (
                exec_res.aborted
                or turn_abort.is_set()
                or self.privacy.any_parent_fenced(broad_source_ids)
            ):
                return None

            # R-ISO1: dispatch the restricted pass's stance exactly like a fresh output of
            # this pass: observe-only ends the turn without a goal, and an escalation keeps
            # goal creation deferred to the second pass (H4).
            if commitment_isolated and isinstance(out, ObserveOnlyOutput):
                await _observe_after_restricted_pass(out, commitment_label)
                return None
            if commitment_isolated and isinstance(
                out, (EscalateThinkOutput, RequestMoreMemoryOutput)
            ):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                safe_default_summary = getattr(out, "goal_summary", None) or safe_default_summary
            else:
                commitment_ephemeral = (
                    is_ephemeral
                    or not label_permits_persistence(commitment_label)
                    or (broad_is_ephemeral and not commitment_isolated)
                )
                commitment_extra_parents = tuple(
                    sid for sid in commitment_label.source_ids if sid and sid != event_id
                )

                # Resolve goal_op with strictly isolated commitment lineage (CRITICAL-1, P3!)
                active_goal, goal_created_here = await self._apply_goal_ops(
                    out=out,
                    handle_map=handle_map,
                    stream_id=stream_target,
                    output_sit=output_sit,
                    ident=ident,
                    vis_scope=vis_scope,
                    source_event_id=event_id,
                    commitment_parent_ids=commitment_extra_parents,
                    commitment_label=commitment_label,
                    context_tainted=(context_tainted or commitment_bundle.effective_label.context_tainted),
                    default_summary=safe_default_summary,
                    ephemeral=commitment_ephemeral,
                    now=percept.timestamp,
                    summary=_eligible_goal_summary(out, commitment_isolated),
                )
                if active_goal is None or self.privacy.any_parent_fenced(
                    [*broad_source_ids, str(active_goal.goal_id)]
                ):
                    return None
                _bind_goal_abort(active_goal)
                if turn_abort.is_set():
                    return None

                await self._register_watch_proposals(
                    out=out,
                    active_goal_id=active_goal.goal_id,
                    percept=percept,
                    ident=ident,
                    vis_scope=vis_scope,
                    context_tainted=context_tainted,
                    commitment_label=commitment_label,
                    ephemeral=commitment_ephemeral,
                )

        # Bounded 1-step deeper thinking escalation
        if isinstance(out, EscalateThinkOutput):
            deep_budget = exec_role.thinking_budgets.get("complex", 768)
            exec_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                target_sit=output_sit,
                target_allowed_scopes=output_allowed_scopes,
                stream_label=broad_bundle.effective_label,
                source_event_ids=broad_source_ids,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=admitted_window_lines,
                recalled_snippets=tuple(admitted_recalled_lines[:8]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=deep_budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=pending_conf_block,
                extra_note=f"Deeper pass requested ({out.escalation_reason}). Finalize now.",
                owner_person_id=ident.person_id,
                turn_abort=turn_abort,
                now=percept.timestamp,
            )
            esc_fence_ids = [
                *broad_source_ids,
                *([str(active_goal.goal_id)] if active_goal is not None else []),
            ]
            if (
                exec_res.aborted
                or turn_abort.is_set()
                or self.privacy.any_parent_fenced(esc_fence_ids)
            ):
                return None
            out = exec_res.output
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=exec_ctx_ids,
                stage="executive_escalated_think",
                payload={
                    "output": out.model_dump(mode="json"),
                    "ungrounded_claim": exec_res.ungrounded_claim_detected,
                    "streamed_chars": exec_res.streamed_chars,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=broad_trace_capture,
            )
            if isinstance(out, ObserveOnlyOutput):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                watch_label = self._resolve_commitment_label(
                    out=out,
                    commitment_bundle=commitment_bundle,
                    admitted_window_turns=admitted_window_turns,
                    speaker_person_id=ident.person_id,
                    goal_fragments=admitted_goal_frags,
                )
                await self._register_watch_proposals(
                    out=out,
                    active_goal_id=active_goal.goal_id if active_goal is not None else None,
                    percept=percept,
                    ident=ident,
                    vis_scope=vis_scope,
                    context_tainted=context_tainted,
                    commitment_label=watch_label,
                    ephemeral=(is_ephemeral or not label_permits_persistence(watch_label)),
                )
                if (
                    active_goal is not None
                    and goal_created_here
                    and not self.goals.has_open_confirmations(
                        active_goal.goal_id, now=percept.timestamp
                    )
                ):
                    await self._update_goal_status(active_goal.goal_id, "completed")
                return None

            if isinstance(out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                safe_default_summary = getattr(out, "goal_summary", None) or safe_default_summary
            else:
                out, exec_res, commitment_label, commitment_isolated = (
                    await self._isolate_durable_commitment_if_needed(
                        out=out,
                        exec_res=exec_res,
                        broad_bundle=broad_bundle,
                        commitment_bundle=commitment_bundle,
                        admitted_window_turns=admitted_window_turns,
                        goal_fragments=admitted_goal_frags,
                        stream_target=stream_target,
                        output_sit=output_sit,
                        output_allowed_scopes=output_allowed_scopes,
                        snapshot=snapshot,
                        goals_block=goals_block,
                        pending_conf_block=pending_conf_block,
                        ident=ident,
                        percept=percept,
                        budget=deep_budget,
                        context_tainted=context_tainted,
                        taint_sources=taint_sources,
                        turn_abort=turn_abort,
                    )
                )
                if (
                    exec_res.aborted
                    or turn_abort.is_set()
                    or self.privacy.any_parent_fenced(esc_fence_ids)
                ):
                    return None
                # R-ISO1: dispatch the restricted pass's stance exactly like a fresh output of
                # this pass: observe-only ends the turn without a goal, and an escalation keeps
                # goal creation deferred to the second pass (H4).
                if commitment_isolated and isinstance(out, ObserveOnlyOutput):
                    await _observe_after_restricted_pass(out, commitment_label)
                    return None
                if commitment_isolated and isinstance(
                    out, (EscalateThinkOutput, RequestMoreMemoryOutput)
                ):
                    await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                    safe_default_summary = getattr(out, "goal_summary", None) or safe_default_summary
                else:
                    commitment_ephemeral = (
                        is_ephemeral
                        or not label_permits_persistence(commitment_label)
                        or (broad_is_ephemeral and not commitment_isolated)
                    )
                    commitment_extra_parents = tuple(
                        sid for sid in commitment_label.source_ids if sid and sid != event_id
                    )
                    updated_goal, created_esc = await self._apply_goal_ops(
                        out=out,
                        handle_map=handle_map,
                        stream_id=stream_target,
                        output_sit=output_sit,
                        ident=ident,
                        vis_scope=vis_scope,
                        source_event_id=event_id,
                        commitment_parent_ids=commitment_extra_parents,
                        commitment_label=commitment_label,
                        context_tainted=(
                            context_tainted or commitment_bundle.effective_label.context_tainted
                        ),
                        default_summary=safe_default_summary,
                        ephemeral=commitment_ephemeral,
                        existing_goal=active_goal,
                        now=percept.timestamp,
                        summary=_eligible_goal_summary(out, commitment_isolated),
                    )
                    if updated_goal is None or self.privacy.any_parent_fenced(
                        [*broad_source_ids, str(updated_goal.goal_id)]
                    ):
                        return None
                    active_goal = updated_goal
                    goal_created_here = goal_created_here or created_esc
                    _bind_goal_abort(active_goal)
                    if turn_abort.is_set():
                        return None
                    await self._register_watch_proposals(
                        out=out,
                        active_goal_id=active_goal.goal_id,
                        percept=percept,
                        ident=ident,
                        vis_scope=vis_scope,
                        context_tainted=context_tainted,
                        commitment_label=commitment_label,
                        ephemeral=commitment_ephemeral,
                    )

        # Bounded 1-step MemoryMerger recall escalation WITH label propagation, audience/expiry
        # revalidation, TRACE_CONTEXT_EVENTS linkage, & taint recomputation (P2 / P2-4 / C7.1 / H4)
        if isinstance(out, RequestMoreMemoryOutput) and not recall_packet.escalation_used:
            if (
                self.world_state.get_situation(stream_target).audience_revision
                != output_sit.audience_revision
            ):
                return None
            delta_packet = await self.memory_merger.escalate_recall(
                out.extra_memory_query,
                base_ctx=base_recall_ctx,
                previous_packet=recall_packet,
                max_additional_fragments=6,
            )
            if (
                self.world_state.get_situation(stream_target).audience_revision
                != output_sit.audience_revision
            ):
                return None
            recall_packet = merge_memory_packets(recall_packet, delta_packet)
            recalled_fragments = list(recall_packet.fragments)
            recalled_event_ids = list(recall_packet.recalled_ids)

            # Reassemble BOTH bundles so newly recalled labels, taint, & expiries propagate!
            broad_bundle, _ = assemble_context_bundle(
                purpose="executive_reentry_memory",
                situation=output_sit,
                allowed_scopes=output_allowed_scopes,
                fragments=[
                    percept_fragment,
                    *window_fragments,
                    *recalled_fragments,
                    *public_watch_fragments,
                    *admitted_goal_frags,
                ],
                allow_no_store=True,
                now=percept.timestamp,
            )
            commitment_bundle = build_restricted_commitment_bundle(
                situation=output_sit,
                allowed_scopes=output_allowed_scopes,
                current_request=percept_fragment,
                explicit_refs=[*recalled_fragments, *public_watch_fragments],
                now=percept.timestamp,
            )
            if not (
                label_permitted_for_audience(broad_bundle.effective_label, output_allowed_scopes)
                and label_not_expired(broad_bundle.effective_label, now=percept.timestamp)
            ):
                return None
            admitted_recalled_lines = [
                f.content for f in broad_bundle.fragments if f.kind == "recalled_memory"
            ]
            broad_is_ephemeral = is_ephemeral or not label_permits_persistence(
                broad_bundle.effective_label
            )
            broad_trace_capture = (
                CapturePolicy.NO_STORE if broad_is_ephemeral else effective_capture
            )
            broad_source_ids = list(
                dict.fromkeys([event_id, *broad_bundle.effective_label.source_ids])
            )
            exec_ctx_ids = list(
                dict.fromkeys(
                    [
                        *window_event_ids_for_context,
                        *recalled_event_ids,
                        *public_watch_src_ids,
                        *broad_bundle.effective_label.source_ids,
                        *(str(w.watch_id) for w in public_watches),
                        *(str(gid) for gid in handle_map.values()),
                    ]
                )
            )
            mem_fence_ids = [
                *broad_source_ids,
                *([str(active_goal.goal_id)] if active_goal is not None else []),
            ]
            if self.privacy.any_parent_fenced(mem_fence_ids):
                return None

            has_untrusted_mem = (
                has_untrusted_mem
                or recall_packet.has_untrusted
                or recall_packet.context_tainted
                or broad_bundle.effective_label.context_tainted
            )
            context_tainted, taint_sources = compute_turn_taint(
                recent_turns=recent_before_raw,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                has_untrusted_memory=has_untrusted_mem,
            )
            if broad_bundle.effective_label.context_tainted and not context_tainted:
                context_tainted = True
                taint_sources = (*taint_sources, "labelled_context_taint")

            reentry_budget = select_thinking_budget(public_parsed, exec_role, is_reentry=True)
            exec_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                target_sit=output_sit,
                target_allowed_scopes=output_allowed_scopes,
                stream_label=broad_bundle.effective_label,
                source_event_ids=broad_source_ids,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=admitted_window_lines,
                recalled_snippets=tuple(admitted_recalled_lines[:14]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=reentry_budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=pending_conf_block,
                owner_person_id=ident.person_id,
                turn_abort=turn_abort,
                now=percept.timestamp,
            )
            if (
                exec_res.aborted
                or turn_abort.is_set()
                or self.privacy.any_parent_fenced(mem_fence_ids)
            ):
                return None
            out = exec_res.output
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=exec_ctx_ids,
                stage="executive_reentry_memory",
                payload={
                    "output": out.model_dump(mode="json"),
                    "context_tainted": context_tainted,
                    "taint_sources": list(taint_sources),
                    "ungrounded_claim": exec_res.ungrounded_claim_detected,
                    "streamed_chars": exec_res.streamed_chars,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=broad_trace_capture,
            )
            if isinstance(out, ObserveOnlyOutput):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                watch_label = self._resolve_commitment_label(
                    out=out,
                    commitment_bundle=commitment_bundle,
                    admitted_window_turns=admitted_window_turns,
                    speaker_person_id=ident.person_id,
                    goal_fragments=admitted_goal_frags,
                )
                await self._register_watch_proposals(
                    out=out,
                    active_goal_id=active_goal.goal_id if active_goal is not None else None,
                    percept=percept,
                    ident=ident,
                    vis_scope=vis_scope,
                    context_tainted=context_tainted,
                    commitment_label=watch_label,
                    ephemeral=(is_ephemeral or not label_permits_persistence(watch_label)),
                )
                if (
                    active_goal is not None
                    and goal_created_here
                    and not self.goals.has_open_confirmations(
                        active_goal.goal_id, now=percept.timestamp
                    )
                ):
                    await self._update_goal_status(active_goal.goal_id, "completed")
                return None

            if isinstance(out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
            else:
                out, exec_res, commitment_label, commitment_isolated = (
                    await self._isolate_durable_commitment_if_needed(
                        out=out,
                        exec_res=exec_res,
                        broad_bundle=broad_bundle,
                        commitment_bundle=commitment_bundle,
                        admitted_window_turns=admitted_window_turns,
                        goal_fragments=admitted_goal_frags,
                        stream_target=stream_target,
                        output_sit=output_sit,
                        output_allowed_scopes=output_allowed_scopes,
                        snapshot=snapshot,
                        goals_block=goals_block,
                        pending_conf_block=pending_conf_block,
                        ident=ident,
                        percept=percept,
                        budget=reentry_budget,
                        context_tainted=context_tainted,
                        taint_sources=taint_sources,
                        turn_abort=turn_abort,
                    )
                )
                if (
                    exec_res.aborted
                    or turn_abort.is_set()
                    or self.privacy.any_parent_fenced(mem_fence_ids)
                ):
                    return None
                # R-ISO1: dispatch the restricted pass's stance exactly like a fresh output of
                # this pass: observe-only ends the turn without a goal, and an escalation keeps
                # goal creation deferred to the second pass (H4).
                if commitment_isolated and isinstance(out, ObserveOnlyOutput):
                    await _observe_after_restricted_pass(out, commitment_label)
                    return None
                if commitment_isolated and isinstance(
                    out, (EscalateThinkOutput, RequestMoreMemoryOutput)
                ):
                    await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                    safe_default_summary = getattr(out, "goal_summary", None) or safe_default_summary
                else:
                    commitment_ephemeral = (
                        is_ephemeral
                        or not label_permits_persistence(commitment_label)
                        or (broad_is_ephemeral and not commitment_isolated)
                    )
                    commitment_extra_parents = tuple(
                        sid for sid in commitment_label.source_ids if sid and sid != event_id
                    )
                    updated_goal, created_mem = await self._apply_goal_ops(
                        out=out,
                        handle_map=handle_map,
                        stream_id=stream_target,
                        output_sit=output_sit,
                        ident=ident,
                        vis_scope=vis_scope,
                        source_event_id=event_id,
                        commitment_parent_ids=commitment_extra_parents,
                        commitment_label=commitment_label,
                        context_tainted=(
                            context_tainted or commitment_bundle.effective_label.context_tainted
                        ),
                        default_summary=safe_default_summary,
                        ephemeral=commitment_ephemeral,
                        existing_goal=active_goal,
                        now=percept.timestamp,
                        summary=_eligible_goal_summary(out, commitment_isolated),
                    )
                    if updated_goal is None or self.privacy.any_parent_fenced(
                        [*broad_source_ids, str(updated_goal.goal_id)]
                    ):
                        return None
                    active_goal = updated_goal
                    goal_created_here = goal_created_here or created_mem
                    _bind_goal_abort(active_goal)
                    if turn_abort.is_set():
                        return None
                    await self._register_watch_proposals(
                        out=out,
                        active_goal_id=active_goal.goal_id,
                        percept=percept,
                        ident=ident,
                        vis_scope=vis_scope,
                        context_tainted=context_tainted,
                        commitment_label=commitment_label,
                        ephemeral=commitment_ephemeral,
                    )

        # If Pass 2 STILL asks to escalate or request memory, clarify cleanly (hard-capped at <= 1!)
        if isinstance(out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
            fallback_goal_id = active_goal.goal_id if active_goal is not None else uuid4()
            if active_goal is not None and not self.goals.has_open_confirmations(
                active_goal.goal_id, now=percept.timestamp
            ):
                await self._update_goal_status(active_goal.goal_id, "completed")
            if turn_abort.is_set() or self.privacy.any_parent_fenced(broad_source_ids):
                return None
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=fallback_goal_id,
                target_stream_id=stream_target,
                text="I need a bit more detail before acting on that—could you clarify?",
                source_event_ids=broad_source_ids,
                visibility_scope=vis_scope,
                persist_efference=(not broad_is_ephemeral),
                label=broad_bundle.effective_label,
                expected_audience_revision=output_sit.audience_revision,
                retention_expires_at=broad_bundle.effective_label.content_expires_at,
                allowed_scopes=output_allowed_scopes,
                now=percept.timestamp,
                abort_event=turn_abort,
            )

        if active_goal is None or turn_abort.is_set():
            return None

        # Execute fast MCP tools -> receipt-grounded Executive re-entry (A3, P6, P7, P11)
        if isinstance(out, ExecuteToolsOutput):
            outcomes: list[ToolExecutionOutcome] = []
            current_goal = active_goal
            for call in out.direct_tool_calls:
                if turn_abort.is_set() or self.privacy.any_parent_fenced(
                    [*broad_source_ids, str(current_goal.goal_id)]
                ):
                    return None
                # Re-check live goal status/version before every call in the batch (P6!)
                if not commitment_ephemeral:
                    refreshed_goal = await self.goals.refresh_goal_from_store(current_goal.goal_id)
                    if (
                        refreshed_goal is None
                        or refreshed_goal.status not in ACTIVE_GOAL_STATUSES
                        or refreshed_goal.goal_version != current_goal.goal_version
                    ):
                        break
                    current_goal = refreshed_goal

                call_risk = self.policy.risk_tier_for(call.tool_name)
                call_is_write = call_risk != ToolRiskTier.READ_ONLY
                call_label = (
                    commitment_label if call_is_write else broad_bundle.effective_label
                )
                call_ephemeral = (
                    commitment_ephemeral
                    if call_is_write
                    else (is_ephemeral or not label_permits_persistence(call_label))
                )
                outcome = await self.mcp.execute_call(
                    call=call,
                    goal=current_goal,
                    speaker_person_id=ident.person_id,
                    speaker_permission=ident.permission_tier,
                    identity_confidence=ident.identity_confidence,
                    context_tainted=context_tainted,
                    allowed_scopes=output_allowed_scopes,
                    source_event_id=event_id,
                    ephemeral=call_ephemeral,
                    effective_label=call_label,
                    expected_audience_revision=output_sit.audience_revision,
                    now=percept.timestamp,
                )
                if outcome.reason == "purged_by_privacy_fence" or self.privacy.any_parent_fenced(
                    [*broad_source_ids, str(current_goal.goal_id)]
                ):
                    return None
                outcomes.append(outcome)
                if not commitment_ephemeral:
                    post_goal = await self.goals.refresh_goal_from_store(current_goal.goal_id)
                    if post_goal is None or post_goal.status not in ACTIVE_GOAL_STATUSES:
                        break
                    current_goal = post_goal

            if turn_abort.is_set() or self.privacy.any_parent_fenced(
                [*broad_source_ids, str(active_goal.goal_id)]
            ):
                return None

            # Use isolated receipt context if commitment was isolated away from NO_STORE broad window
            receipt_history = () if commitment_isolated else admitted_window_lines
            receipt_recalled = (
                tuple(
                    f.content
                    for f in commitment_bundle.fragments
                    if f.kind == "recalled_memory"
                )[:4]
                if commitment_isolated
                else tuple(admitted_recalled_lines[:4])
            )
            # R-IF1: the receipt prompt re-renders the goal block, so its label covers it.
            receipt_handle_map, receipt_goals_block, receipt_label, receipt_goal_frags = (
                self._goal_context_with_label(
                    stream_target,
                    situation=output_sit,
                    allowed_scopes=output_allowed_scopes,
                    base_label=(
                        commitment_label if commitment_isolated else broad_bundle.effective_label
                    ),
                    now=percept.timestamp,
                )
            )
            receipt_source_ids = list(
                dict.fromkeys([event_id, *receipt_label.source_ids])
            )
            receipt_ephemeral = is_ephemeral or not label_permits_persistence(receipt_label)
            receipt_tainted, receipt_taint_sources = context_tainted, taint_sources
            if receipt_label.context_tainted and not receipt_tainted:
                receipt_tainted = True
                receipt_taint_sources = (*taint_sources, "labelled_context_taint")
            final_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                target_sit=output_sit,
                target_allowed_scopes=output_allowed_scopes,
                stream_label=receipt_label,
                source_event_ids=receipt_source_ids,
                present_snapshot=self.world_state.format_present_snapshot(
                    percept.stream_id,
                    now=percept.timestamp,
                    entity_filter=_can_read_entity,
                ),
                active_goals_block=receipt_goals_block,
                recent_history=receipt_history,
                recalled_snippets=receipt_recalled,
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=0,
                context_tainted=receipt_tainted,
                taint_sources=receipt_taint_sources,
                receipts=tuple(outcomes),
                owner_person_id=ident.person_id,
                turn_abort=turn_abort,
                now=percept.timestamp,
            )
            if (
                final_res.aborted
                or turn_abort.is_set()
                or self.privacy.any_parent_fenced([*receipt_source_ids, str(active_goal.goal_id)])
            ):
                return None

            receipt_trace_ctx_ids = list(
                dict.fromkeys(
                    [
                        *(receipt_source_ids if commitment_isolated else exec_ctx_ids),
                        *(str(gid) for gid in receipt_handle_map.values()),
                    ]
                )
            )
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=receipt_trace_ctx_ids,
                stage="executive_receipt_reply",
                payload={
                    "output": final_res.output.model_dump(mode="json"),
                    "outcomes": [
                        {
                            "tool": o.action.tool_name,
                            "decision": o.decision.value,
                            "state": o.action.state.value,
                        }
                        for o in outcomes
                    ],
                    "ungrounded_claim": final_res.ungrounded_claim_detected,
                    "wall_ms": round(final_res.wall_ms, 1),
                },
                capture_policy=CapturePolicy.NO_STORE if receipt_ephemeral else effective_capture,
            )

            # M3 / P11: Replace any hallucinated or missing action-receipt claim deterministically
            reply_text = self._extract_streamable_reply(final_res.output)
            if final_res.ungrounded_claim_detected is not None or reply_text is None:
                reply_text = build_receipt_grounded_fallback(outcomes)

            has_open_confs = self.goals.has_open_confirmations(
                active_goal.goal_id, now=percept.timestamp
            )
            if (
                outcomes
                and all(o.pending_confirmation is None for o in outcomes)
                and not has_open_confs
                and any(o.action.state == ActionState.SUCCEEDED for o in outcomes)
                and all(o.action.state != ActionState.OUTCOME_UNKNOWN for o in outcomes)
            ):
                await self._update_goal_status(active_goal.goal_id, "completed")
            elif (
                goal_created_here
                and outcomes
                and not has_open_confs
                and all(o.pending_confirmation is None for o in outcomes)
                and all(
                    o.action.state in (ActionState.DENIED, ActionState.FAILED, ActionState.CANCELLED)
                    for o in outcomes
                )
            ):
                await self._update_goal_status(active_goal.goal_id, "cancelled")

            # L1-P3: cancellation, purge or an audience change may land during the receipt trace
            # write. The outcome-based transition above is a CAS from an active status, so it
            # cannot resurrect a cancelled or purged goal; the reply must not go out at all.
            if turn_abort.is_set() or self.privacy.any_parent_fenced(
                [*receipt_trace_ctx_ids, str(active_goal.goal_id)]
            ):
                return None

            eff_receipt_label, eff_receipt_restrictions = (
                (receipt_label, ())
                if commitment_isolated
                else self._efference_for_reply(
                    reply_text=reply_text,
                    percept=percept,
                    percept_label=percept_label,
                    stream_target=stream_target,
                    broad_bundle=broad_bundle,
                    recalled_fragments=recalled_fragments,
                    public_watch_fragments=public_watch_fragments,
                    admitted_window_turns=admitted_window_turns,
                    goal_fragments=receipt_goal_frags,
                )
            )
            eff_receipt_sources = list(dict.fromkeys([event_id, *eff_receipt_label.source_ids]))
            eff_receipt_ephemeral = is_ephemeral or not label_permits_persistence(eff_receipt_label)
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text=reply_text,
                action_ids=tuple(o.action.action_id for o in outcomes),
                source_event_ids=eff_receipt_sources,
                visibility_scope=vis_scope,
                persist_efference=(not eff_receipt_ephemeral),
                label=eff_receipt_label,
                expected_audience_revision=output_sit.audience_revision,
                retention_expires_at=eff_receipt_label.content_expires_at,
                allowed_scopes=output_allowed_scopes,
                now=percept.timestamp,
                abort_event=turn_abort,
                efference_restrictions=eff_receipt_restrictions,
            )

        # Async Slot 2 Worker Dispatch (`AckAndWorkOutput`): CAS awaiting_worker, emit safe ack,
        # submit isolated worker jobs, and release Slot 1 + stream lock immediately! (C7.1 / P2-1)
        if isinstance(out, AckAndWorkOutput):
            handoff_label = (
                commitment_label
                if commitment_isolated
                else combine_labels(
                    [broad_bundle.effective_label, commitment_label],
                    retention_class="derived",
                )
            )
            handoff_sources = list(
                dict.fromkeys([event_id, *handoff_label.source_ids, str(active_goal.goal_id)])
            )
            cur_output_sit = self.world_state.get_situation(stream_target)
            if (
                self._closing
                or turn_abort.is_set()
                or cur_output_sit.audience_revision != output_sit.audience_revision
                or self.privacy.any_parent_fenced(handoff_sources)
                or not label_permitted_for_audience(handoff_label, output_allowed_scopes)
                or not label_not_expired(handoff_label, now=percept.timestamp)
            ):
                return None

            # Transition goal via CAS to status="awaiting_worker" preserving exact goal_version!
            awaiting_goal = await self._update_goal_status(
                active_goal.goal_id,
                "awaiting_worker",
                bump_version=False,
                expected_version=active_goal.goal_version,
                now=percept.timestamp,
            )
            if awaiting_goal is None:
                return None
            active_goal = awaiting_goal
            self._goal_handoff_confidence[active_goal.goal_id] = ident.identity_confidence

            ack_action: OutgoingAction | None = None
            reply_text = self._extract_streamable_reply(out)
            if reply_text is not None and exec_res.ungrounded_claim_detected is not None:
                reply_text = build_receipt_grounded_fallback(())
            if reply_text:
                eff_label, eff_restrictions = self._efference_for_reply(
                    reply_text=reply_text,
                    percept=percept,
                    percept_label=percept_label,
                    stream_target=stream_target,
                    broad_bundle=broad_bundle,
                    recalled_fragments=recalled_fragments,
                    public_watch_fragments=public_watch_fragments,
                    admitted_window_turns=admitted_window_turns,
                    goal_fragments=admitted_goal_frags,
                )
                eff_sources = list(dict.fromkeys([event_id, *eff_label.source_ids]))
                eff_ephemeral = is_ephemeral or not label_permits_persistence(eff_label)
                ack_action = await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=active_goal.goal_id,
                    target_stream_id=stream_target,
                    text=reply_text,
                    source_event_ids=eff_sources,
                    visibility_scope=vis_scope,
                    persist_efference=(not eff_ephemeral),
                    label=eff_label,
                    expected_audience_revision=output_sit.audience_revision,
                    retention_expires_at=eff_label.content_expires_at,
                    allowed_scopes=output_allowed_scopes,
                    now=percept.timestamp,
                    abort_event=turn_abort,
                    efference_restrictions=eff_restrictions,
                )

            # M3: Re-verify live goal status/version & abort_ev right before spawning Slot 2 workers!
            post_ack_sit = self.world_state.get_situation(stream_target)
            post_goal = await self.goals.refresh_goal_from_store(active_goal.goal_id)
            if (
                self._closing
                or turn_abort.is_set()
                or post_ack_sit.audience_revision != output_sit.audience_revision
                or self.privacy.any_parent_fenced(handoff_sources)
                or post_goal is None
                or post_goal.status != "awaiting_worker"
                or post_goal.goal_version != active_goal.goal_version
            ):
                if (
                    post_goal is None
                    or post_goal.status != "awaiting_worker"
                    or post_goal.goal_version != active_goal.goal_version
                ):
                    self._goal_handoff_confidence.pop(active_goal.goal_id, None)
                elif not self.privacy.any_parent_fenced(handoff_sources):
                    # R-WK1: no job was submitted, so the goal would be stranded.
                    await self._release_stranded_worker_goal(
                        active_goal.goal_id,
                        expected_version=active_goal.goal_version,
                        now=percept.timestamp,
                    )
                return ack_action

            submitted_job_ids: list[UUID] = []
            for job_spec in out.worker_jobs:
                handle = self.workers.submit_job(
                    job_spec,
                    goal_id=active_goal.goal_id,
                    goal_version=active_goal.goal_version,
                    stream_id=stream_target,
                    audience_revision=output_sit.audience_revision,
                    handoff_label=handoff_label,
                    owner_person_id=ident.person_id,
                    trace_id=percept.trace_id,
                )
                submitted_job_ids.append(handle.job_id)

            if submitted_job_ids:
                attached = await self.goals.add_active_worker_jobs(
                    active_goal.goal_id,
                    submitted_job_ids,
                    expected_version=active_goal.goal_version,
                )
                if attached is None:
                    await self.workers.cancel_goal_jobs(active_goal.goal_id)
            return ack_action

        # Tool-free streamable stances (RespondOutput / ClarifyOutput / AskConfirmOutput)
        reply_text = self._extract_streamable_reply(out)
        if reply_text is not None and exec_res.ungrounded_claim_detected is not None:
            reply_text = build_receipt_grounded_fallback(())
        if isinstance(out, RespondOutput) and not self.goals.has_open_confirmations(
            active_goal.goal_id, now=percept.timestamp
        ):
            completed_goal = await self._update_goal_status(
                active_goal.goal_id,
                "completed",
                expected_version=active_goal.goal_version,
                now=percept.timestamp,
            )
            if completed_goal is None:
                return None

        if turn_abort.is_set() or self.privacy.any_parent_fenced(
            [*broad_source_ids, str(active_goal.goal_id)]
        ):
            return None

        if reply_text:
            eff_label, eff_restrictions = self._efference_for_reply(
                reply_text=reply_text,
                percept=percept,
                percept_label=percept_label,
                stream_target=stream_target,
                broad_bundle=broad_bundle,
                recalled_fragments=recalled_fragments,
                public_watch_fragments=public_watch_fragments,
                admitted_window_turns=admitted_window_turns,
                goal_fragments=admitted_goal_frags,
            )
            eff_sources = list(dict.fromkeys([event_id, *eff_label.source_ids]))
            eff_ephemeral = is_ephemeral or not label_permits_persistence(eff_label)
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text=reply_text,
                source_event_ids=eff_sources,
                visibility_scope=vis_scope,
                persist_efference=(not eff_ephemeral),
                label=eff_label,
                expected_audience_revision=output_sit.audience_revision,
                retention_expires_at=eff_label.content_expires_at,
                allowed_scopes=output_allowed_scopes,
                now=percept.timestamp,
                abort_event=turn_abort,
                efference_restrictions=eff_restrictions,
            )
        return None

    # ------------------------------------------------------------------
    # Restricted Commitment Context & Anti-Rewrap Isolation (A2 / P2 / P3)
    # ------------------------------------------------------------------

    def _efference_for_reply(
        self,
        *,
        reply_text: str,
        percept: Percept,
        percept_label: InformationLabel,
        stream_target: str,
        broad_bundle: ContextBundle,
        recalled_fragments: Sequence[ContextFragment],
        public_watch_fragments: Sequence[ContextFragment],
        admitted_window_turns: Sequence[WindowTurn],
        goal_fragments: Sequence[ContextFragment],
    ) -> tuple[InformationLabel, tuple[InheritedRestriction, ...]]:
        """
        `_compute_efference` for a foreground reply, measured against the percept stream's
        current turn. Restriction turn numbers are per stream, so a reply redirected to another
        stream (private DM redirect) records none and counts as introduced at its own turn.
        """
        label, restrictions = self._compute_efference(
            reply_text=reply_text,
            percept_content=percept.content,
            percept_label=percept_label,
            broad_bundle=broad_bundle,
            recalled_fragments=recalled_fragments,
            public_watch_fragments=public_watch_fragments,
            admitted_window_turns=admitted_window_turns,
            goal_fragments=goal_fragments,
            current_seq=self.world_state.latest_turn_seq(percept.stream_id),
        )
        return label, (restrictions if stream_target == percept.stream_id else ())

    @staticmethod
    def _compute_efference_label(
        *,
        reply_text: str,
        percept_content: str,
        percept_label: InformationLabel,
        broad_bundle: ContextBundle,
        recalled_fragments: Sequence[ContextFragment],
        public_watch_fragments: Sequence[ContextFragment],
        admitted_window_turns: Sequence[WindowTurn],
        goal_fragments: Sequence[ContextFragment] = (),
        current_seq: int | None = None,
    ) -> InformationLabel:
        """The label half of `_compute_efference` (kept for helper-level callers)."""
        label, _ = CognitiveEngine._compute_efference(
            reply_text=reply_text,
            percept_content=percept_content,
            percept_label=percept_label,
            broad_bundle=broad_bundle,
            recalled_fragments=recalled_fragments,
            public_watch_fragments=public_watch_fragments,
            admitted_window_turns=admitted_window_turns,
            goal_fragments=goal_fragments,
            current_seq=current_seq,
        )
        return label

    @staticmethod
    def _compute_efference(
        *,
        reply_text: str,
        percept_content: str,
        percept_label: InformationLabel,
        broad_bundle: ContextBundle,
        recalled_fragments: Sequence[ContextFragment],
        public_watch_fragments: Sequence[ContextFragment],
        admitted_window_turns: Sequence[WindowTurn],
        goal_fragments: Sequence[ContextFragment] = (),
        current_seq: int | None = None,
    ) -> tuple[InformationLabel, tuple[InheritedRestriction, ...]]:
        """
        Compute the outgoing InformationLabel for a conversational efference copy
        (`is_efference_copy=True`) and the restrictions it carries forward (decision D-G):
        - ALWAYS inherits `percept_label`, `recalled_fragments`, `public_watch_fragments`, the
          admitted goal / pending-confirmation fragments rendered into the prompt (R-IF1), and all
          direct human window turns (`not t.is_efference_copy`) for conservative 1-hop quote/paraphrase
          erasure (`P4`) and guest/untrusted expiry (`P5`). Those are introduced at the current
          turn (`current_seq`), or at the human turn's own `seq`.
        - Inherits every restriction a prior efference copy in the window carries, unconditionally,
          while the turn that introduced it is among the stream's last `EFFERENCE_HORIZON_TURNS`
          turns, including a paraphrase that shares no words with it (R-IF2). After the horizon a
          restriction is inherited only if `reply_text` shares novel content tokens with the
          carrying copy, and is then reintroduced at the current turn: overlap can add a
          restriction, never prove independence. An untracked copy (no `restrictions`) counts as
          one restriction introduced at its own turn.
        - ALWAYS preserves `broad_bundle.effective_label`'s `capture_policy` (`NO_STORE` dominance, `ADD-3`)
          and `visibility_constraints` (audience conjunction, `A1`).
        Stored labels are never relaxed; the horizon only bounds what new replies inherit.
        `current_seq` defaults to the latest `seq` in the window.
        """
        seq_now = (
            current_seq
            if current_seq is not None
            else max((t.seq for t in admitted_window_turns), default=0)
        )
        parts: list[InheritedRestriction] = [
            InheritedRestriction(label=lbl, introduced_seq=seq_now)
            for lbl in (
                percept_label,
                *(f.label for f in recalled_fragments),
                *(f.label for f in public_watch_fragments),
                *(f.label for f in goal_fragments),
            )
        ]
        reply_tokens = _extract_content_tokens(reply_text)
        percept_tokens = _extract_content_tokens(percept_content)
        novel_reply_tokens = reply_tokens - percept_tokens

        for turn in admitted_window_turns:
            if not turn.is_efference_copy:
                parts.append(
                    InheritedRestriction(label=turn.effective_label, introduced_seq=turn.seq)
                )
                continue
            carried = turn.restrictions or (
                InheritedRestriction(label=turn.effective_label, introduced_seq=turn.seq),
            )
            shares_tokens = bool(
                novel_reply_tokens and (novel_reply_tokens & _extract_content_tokens(turn.content))
            )
            for restriction in carried:
                if seq_now - restriction.introduced_seq < EFFERENCE_HORIZON_TURNS:
                    parts.append(restriction)
                elif shares_tokens:
                    parts.append(
                        InheritedRestriction(label=restriction.label, introduced_seq=seq_now)
                    )

        eff = combine_labels([p.label for p in parts], retention_class="derived")

        # Always preserve broad_bundle's strictest capture_policy and visibility_constraints (ADD-3, A1)
        capture_rank = {
            CapturePolicy.NORMAL: 0,
            CapturePolicy.PRIVATE_ONLY: 1,
            CapturePolicy.NO_STORE: 2,
        }
        broad_lbl = broad_bundle.effective_label
        strictest_capture = (
            broad_lbl.capture_policy
            if capture_rank[broad_lbl.capture_policy] > capture_rank[eff.capture_policy]
            else eff.capture_policy
        )
        vis_union = sorted(
            set(eff.visibility_constraints) | set(broad_lbl.visibility_constraints)
        )
        if len(vis_union) > 1 and "public" in vis_union:
            vis_union = [c for c in vis_union if c != "public"]
        strictest_vis = tuple(vis_union) if vis_union else eff.visibility_constraints

        if strictest_capture != eff.capture_policy or strictest_vis != eff.visibility_constraints:
            eff = eff.model_copy(
                update={
                    "capture_policy": strictest_capture,
                    "visibility_constraints": strictest_vis,
                }
            )
        return eff, _merge_restrictions(parts)

    def _has_durable_commitment(self, out: object) -> bool:
        if isinstance(out, ExecuteToolsOutput) and any(
            self.policy.risk_tier_for(c.tool_name) != ToolRiskTier.READ_ONLY
            for c in out.direct_tool_calls
        ):
            return True
        if getattr(out, "proposed_preapproved_actions", ()):
            return True
        return any(prop.kind == "watch_item" for prop in getattr(out, "memory_proposals", ()))

    @staticmethod
    def _goal_summary_is_eligible(
        summary: str,
        *,
        commitment_bundle: ContextBundle,
        admitted_window_turns: Sequence[WindowTurn],
        goal_fragments: Sequence[ContextFragment],
        speaker_person_id: str | None,
    ) -> bool:
        """
        C2 commitment provenance: a goal summary is stored with the goal, so it may keep words
        the restricted commitment context does not contain only when nothing in view is another
        speaker's, lower-trust or tainted. Otherwise a paraphrase of that content could be
        stored under the clean commitment label merely because its words differ.
        """
        bundle_text = " ".join(f.content for f in commitment_bundle.fragments)
        if not (_extract_content_tokens(summary) - _extract_content_tokens(bundle_text)):
            return True
        if any(
            _is_other_or_lower_trust_turn(t, speaker_person_id) for t in admitted_window_turns
        ):
            return False
        return not any(
            f.label.context_tainted or f.label.provenance == "external_untrusted"
            for f in goal_fragments
        )

    def _resolve_commitment_label(
        self,
        *,
        out: object,
        commitment_bundle: ContextBundle,
        admitted_window_turns: tuple[WindowTurn, ...],
        speaker_person_id: str | None,
        goal_fragments: tuple[ContextFragment, ...] = (),
    ) -> InformationLabel:
        """
        Deterministically validate whether `out`'s durable commitment depends on any broad
        window turns outside `commitment_bundle` (A2 / P3 / MEDIUM-2).
        - R-IF1: the active-goal / pending-confirmation fragments the broad pass saw
          (`goal_fragments`) are candidate contributors exactly like window turns: a goal's
          label is combined when its text supplied novel tokens, or when durable arguments are
          ungrounded while a tainted goal was in view. A commitment does not inherit every
          goal in the stream merely because the broad prompt listed it.
        - If every distinctive token & tool/grant/watch argument value is grounded in
          `commitment_bundle`, returns `commitment_bundle.effective_label` (independent!).
        - If ANY broad window turn genuinely contributed novel tokens (including 1-2 digit
          numbers and physical target/domain words) into the commitment, conservatively
          combines that contributing turn's InformationLabel.
        - Fail-closed guard (MEDIUM-2): if ANY proposed durable tool/grant/watch argument
          value is NOT grounded in `commitment_bundle` while another speaker's or lower-trust
          (`GUEST`/`UNTRUSTED`/low-confidence/tainted) turn is in the broad window,
          conservatively combines those other-speaker / lower-trust window turn labels
          (NEVER silently dropping guest/other-speaker dependencies, taint, or 7d expiry!).
        """
        if not admitted_window_turns and not goal_fragments:
            return commitment_bundle.effective_label

        proposal_text = _extract_durable_proposal_text(out)
        if not proposal_text.strip() and not self._has_durable_commitment(out):
            return commitment_bundle.effective_label

        bundle_text = " ".join(f.content for f in commitment_bundle.fragments)
        bundle_tokens = _extract_content_tokens(bundle_text)
        proposal_tokens = _extract_content_tokens(proposal_text)
        novel_tokens = proposal_tokens - bundle_tokens

        contributing_labels: list[InformationLabel] = []
        seen_turn_ids: set[str] = set()
        if novel_tokens:
            for turn in admitted_window_turns:
                turn_tokens = _extract_content_tokens(turn.content)
                if novel_tokens & turn_tokens:
                    contributing_labels.append(turn.effective_label)
                    seen_turn_ids.add(turn.event_id)
            for frag in goal_fragments:
                if novel_tokens & _extract_content_tokens(frag.content):
                    contributing_labels.append(frag.label)
                    seen_turn_ids.add(frag.fragment_id)

        if self._has_durable_commitment(out) and _has_ungrounded_durable_args(
            out,
            bundle_text=bundle_text,
            bundle_tokens=bundle_tokens,
        ):
            for turn in admitted_window_turns:
                if turn.event_id in seen_turn_ids:
                    continue
                if _is_other_or_lower_trust_turn(turn, speaker_person_id):
                    contributing_labels.append(turn.effective_label)
                    seen_turn_ids.add(turn.event_id)
            for frag in goal_fragments:
                if frag.fragment_id in seen_turn_ids:
                    continue
                if frag.label.context_tainted or frag.label.provenance == "external_untrusted":
                    contributing_labels.append(frag.label)
                    seen_turn_ids.add(frag.fragment_id)

        if not contributing_labels:
            return commitment_bundle.effective_label

        return combine_labels(
            [commitment_bundle.effective_label, *contributing_labels],
            retention_class="derived",
        )

    async def _isolate_durable_commitment_if_needed(
        self,
        *,
        out: Any,
        exec_res: ExecutiveCallResult,
        broad_bundle: ContextBundle,
        commitment_bundle: ContextBundle,
        admitted_window_turns: tuple[WindowTurn, ...],
        goal_fragments: tuple[ContextFragment, ...],
        stream_target: str,
        output_sit: SituationalState,
        output_allowed_scopes: tuple[str, ...],
        snapshot: str,
        goals_block: str,
        pending_conf_block: str,
        ident: ResolvedIdentity,
        percept: Percept,
        budget: int,
        context_tainted: bool,
        taint_sources: tuple[str, ...],
        turn_abort: asyncio.Event,
    ) -> tuple[Any, ExecutiveCallResult, InformationLabel, bool]:
        """
        Enforce Restricted Commitment Context (A2 / ADD-3 / P2 / P3):
        - When `broad_bundle` is `NO_STORE` (e.g. an unknown bystander sat in the rolling window)
          while `commitment_bundle` IS persistable AND the broad pass proposed a durable commitment,
          re-run Executive strictly on `commitment_bundle` (ZERO window turns, ZERO NO_STORE text!)
          so the commitment is genuinely generated without broad-context laundering.
        - Otherwise run deterministic anti-rewrap validation (`_resolve_commitment_label`).

        R-IF1: the restricted prompt renders the same goal and pending-confirmation blocks as
        the broad pass, so the restricted label combines `goal_fragments` (the admitted
        fragments those blocks were rendered from) with the commitment bundle.
        """
        has_durable = self._has_durable_commitment(out)
        broad_no_store = not label_permits_persistence(broad_bundle.effective_label)
        restricted_label = (
            combine_labels(
                [commitment_bundle.effective_label, *(f.label for f in goal_fragments)],
                retention_class="derived",
            )
            if goal_fragments
            else commitment_bundle.effective_label
        )
        commit_persistable = label_permits_persistence(restricted_label)

        if has_durable and broad_no_store and commit_persistable and admitted_window_turns:
            clean_recalled = tuple(
                f.content
                for f in commitment_bundle.fragments
                if f.kind == "recalled_memory"
            )
            clean_src_ids = list(
                dict.fromkeys([str(percept.percept_id), *restricted_label.source_ids])
            )
            clean_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                target_sit=output_sit,
                target_allowed_scopes=output_allowed_scopes,
                stream_label=restricted_label,
                source_event_ids=clean_src_ids,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=(),  # ZERO broad window / NO_STORE turns!
                recalled_snippets=clean_recalled[:8],
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=pending_conf_block,
                extra_note=(
                    "Restricted commitment pass: plan strictly from the current user request "
                    "and explicitly recalled permitted facts only; if critical details are missing, "
                    "ask the user to restate them."
                ),
                owner_person_id=ident.person_id,
                turn_abort=turn_abort,
                now=percept.timestamp,
            )
            return clean_res.output, clean_res, restricted_label, True

        resolved_label = self._resolve_commitment_label(
            out=out,
            commitment_bundle=commitment_bundle,
            admitted_window_turns=admitted_window_turns,
            speaker_person_id=ident.person_id,
            goal_fragments=goal_fragments,
        )
        return out, exec_res, resolved_label, False

    # ------------------------------------------------------------------
    # Internal Helpers & Bus Callbacks
    # ------------------------------------------------------------------

    def _ensure_private_dm_situation(self, dm_stream: str, owner_person_id: str) -> SituationalState:
        """Ensure dm:<owner> defaults to private_dm without clobbering existing config."""
        if dm_stream not in self.world_state._situations:
            return self.world_state.ensure_stream(
                dm_stream,
                audience_mode="private_dm",
                known_audience_ids=(owner_person_id,),
            )
        return self.world_state.get_situation(dm_stream)

    @staticmethod
    def _owner_scoped_observation_label(
        base_label: InformationLabel, owner_person_id: str
    ) -> InformationLabel:
        """
        Narrow a triggering room observation label to `private:<owner>` while preserving
        capture/taint/expiry, FAILING CLOSED if ANY constraint in `base_label` is empty,
        `FAIL_CLOSED_SCOPE`, or `private:<other>` where `other != owner_person_id` (CRITICAL-2).
        """
        if not base_label.visibility_constraints:
            return fail_closed_label(retention_class=base_label.retention_class)
        expected_private = f"private:{owner_person_id}"
        for scope in base_label.visibility_constraints:
            if not scope or scope == FAIL_CLOSED_SCOPE:
                return fail_closed_label(retention_class=base_label.retention_class)
            if scope.startswith("private:") and scope != expected_private:
                return fail_closed_label(retention_class=base_label.retention_class)
        return base_label.model_copy(
            update={
                "visibility_constraints": (expected_private,),
            }
        )

    async def _emit_out_of_band_private_watches(
        self,
        *,
        percept: Percept,
        event_id: str,
        is_ephemeral: bool,
        percept_label: InformationLabel,
        private_by_owner: dict[str, list[WatchItem]],
    ) -> None:
        """
        Deliver concise out-of-band private DM nudge(s) per distinct owner when a direct
        addressed turn (or public watch) also matched private_dm_only WatchItem(s) (A1 / M1).
        """
        for owner_pid, owner_watches in private_by_owner.items():
            dm_stream = f"dm:{owner_pid}"
            dm_sit = self._ensure_private_dm_situation(dm_stream, owner_pid)
            dm_allowed_scopes = await self._allowed_scopes_for_stream(dm_sit)
            owner_vis = f"private:{owner_pid}"
            obs_label = self._owner_scoped_observation_label(percept_label, owner_pid)
            if not label_permitted_for_audience(obs_label, dm_allowed_scopes):
                continue
            watch_labels = [_label_from_watch_item(w) for w in owner_watches]
            nudge_label = combine_labels([obs_label, *watch_labels], retention_class="derived")
            dm_ephemeral = (
                is_ephemeral
                or dm_sit.capture_policy == CapturePolicy.NO_STORE
                or not label_permits_persistence(nudge_label)
            )
            owner_watch_src_ids = [
                str(w.source_event_id) for w in owner_watches if w.source_event_id is not None
            ]
            owner_source_ids = list(
                dict.fromkeys([event_id, *owner_watch_src_ids, *nudge_label.source_ids])
            )
            if self.privacy.any_parent_fenced(owner_source_ids):
                continue
            nudge_goal_id = (
                next((w.source_goal_id for w in owner_watches if w.source_goal_id is not None), None)
                or uuid4()
            )
            watch_summary = "; ".join(w.description for w in owner_watches)
            nudge_text = f"Private heads-up (from {percept.stream_id}): {watch_summary}"
            await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=nudge_goal_id,
                target_stream_id=dm_stream,
                text=nudge_text,
                source_event_ids=owner_source_ids,
                visibility_scope=owner_vis,
                persist_efference=(not dm_ephemeral),
                label=nudge_label,
                expected_audience_revision=dm_sit.audience_revision,
                delivery_kind="nudge",
                retention_expires_at=nudge_label.content_expires_at,
                allowed_scopes=dm_allowed_scopes,
                now=percept.timestamp,
            )

    async def _handle_ambient_private_watches(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        event_id: str,
        effective_capture: CapturePolicy,
        is_ephemeral: bool,
        percept_label: InformationLabel,
        private_by_owner: dict[str, list[WatchItem]],
        recent_admitted: tuple[WindowTurn, ...],
        recent_before_raw: tuple[WindowTurn, ...],
        allowed_scopes: tuple[str, ...],
        parsed: FullParseLLMOutput,
        turn_abort: asyncio.Event,
    ) -> OutgoingAction | None:
        """
        Build a fresh owner-authorized ContextBundle per matched owner and deliver isolated
        private DM nudges to `dm:<owner>` while staying completely silent in the shared room (A1, P12).
        """
        exec_role = self.config.models.current_profile.roles["executive"]
        budget = select_thinking_budget(parsed, exec_role)
        last_emitted: OutgoingAction | None = None

        for owner_pid, owner_watches in private_by_owner.items():
            dm_stream = f"dm:{owner_pid}"
            dm_sit = self._ensure_private_dm_situation(dm_stream, owner_pid)
            dm_allowed_scopes = await self._allowed_scopes_for_stream(dm_sit)
            owner_vis = f"private:{owner_pid}"

            owner_person = await self.store.get_person(owner_pid)
            owner_tier = (
                owner_person.permission_tier if owner_person is not None else PermissionTier.HOUSEHOLD
            )

            def _can_read_for_owner(entity_id: str, _tier: PermissionTier = owner_tier, _pid: str = owner_pid) -> bool:
                return self.policy.can_read_resource(
                    entity_id,
                    permission_tier=_tier,
                    speaker_person_id=_pid,
                )

            snapshot = self.world_state.format_present_snapshot(
                percept.stream_id,
                now=percept.timestamp,
                entity_filter=_can_read_for_owner,
            )

            # Build fresh owner-authorized ContextBundle from room observation + matched watches ONLY (CRITICAL-2)
            obs_label = self._owner_scoped_observation_label(percept_label, owner_pid)
            if not label_permitted_for_audience(obs_label, dm_allowed_scopes):
                continue
            obs_frag = ContextFragment(
                fragment_id=event_id,
                kind="current_request",
                content=f"{ident.display_name}: {percept.content}",
                label=obs_label,
            )
            owner_window_frags: list[ContextFragment] = []
            for t in recent_admitted:
                if any(
                    not sc
                    or sc == FAIL_CLOSED_SCOPE
                    or (sc.startswith("private:") and sc != owner_vis)
                    for sc in t.effective_label.visibility_constraints
                ):
                    continue
                scoped_turn_label = self._owner_scoped_observation_label(
                    t.effective_label, owner_pid
                )
                if not label_permitted_for_audience(scoped_turn_label, dm_allowed_scopes):
                    continue
                owner_window_frags.append(
                    ContextFragment(
                        fragment_id=t.event_id,
                        kind="window_turn",
                        content=f"{t.speaker_label}: {t.content}",
                        label=scoped_turn_label,
                    )
                )
            owner_watch_frags = [
                ContextFragment(
                    fragment_id=str(w.watch_id),
                    kind="watch_item",
                    content=w.description,
                    label=_label_from_watch_item(w),
                )
                for w in owner_watches
            ]
            # R-IF1: the DM prompt's goal / confirmation text is labelled context.
            dm_goal_frags = self.goals.context_fragments(
                dm_stream, allowed_scopes=dm_allowed_scopes, now=percept.timestamp
            )
            dm_bundle, _ = assemble_context_bundle(
                purpose="private_watch_nudge",
                situation=dm_sit,
                allowed_scopes=dm_allowed_scopes,
                fragments=[obs_frag, *owner_window_frags, *owner_watch_frags, *dm_goal_frags],
                allow_no_store=True,
                now=percept.timestamp,
            )
            dm_handle_map, dm_goals_block, dm_conf_block = self._render_goal_context(
                dm_stream,
                bundle=dm_bundle,
                allowed_scopes=dm_allowed_scopes,
                now=percept.timestamp,
            )

            dm_ephemeral = (
                is_ephemeral
                or dm_sit.capture_policy == CapturePolicy.NO_STORE
                or not label_permits_persistence(dm_bundle.effective_label)
            )
            owner_watch_src_ids = [
                str(w.source_event_id) for w in owner_watches if w.source_event_id is not None
            ]
            owner_source_ids = list(
                dict.fromkeys([event_id, *owner_watch_src_ids, *dm_bundle.effective_label.source_ids])
            )
            if self.privacy.any_parent_fenced(owner_source_ids):
                continue

            context_tainted, taint_sources = compute_turn_taint(
                recent_turns=recent_before_raw,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                has_untrusted_memory=dm_bundle.effective_label.context_tainted,
            )

            dm_trace_ctx_ids = list(
                dict.fromkeys(
                    [
                        *owner_source_ids,
                        *(str(gid) for gid in dm_handle_map.values()),
                    ]
                )
            )
            watch_summary = "; ".join(w.description for w in owner_watches)
            extra_note = (
                f"A private WatchItem for {owner_pid} matched in {percept.stream_id}: "
                f"[{watch_summary}]. Compose a concise private nudge to be sent to {dm_stream}; "
                f"stay silent in {percept.stream_id}."
            )
            dm_history = tuple(
                f.content for f in dm_bundle.fragments if f.kind == "window_turn"
            )
            exec_res = await self._deliberate_with_optional_stream(
                stream_target=dm_stream,
                target_sit=dm_sit,
                target_allowed_scopes=dm_allowed_scopes,
                stream_label=dm_bundle.effective_label,
                source_event_ids=owner_source_ids,
                present_snapshot=snapshot,
                active_goals_block=dm_goals_block,
                recent_history=dm_history,
                recalled_snippets=(),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=dm_conf_block,
                extra_note=extra_note,
                owner_person_id=owner_pid,
                turn_abort=turn_abort,
                now=percept.timestamp,
            )
            if exec_res.aborted or self.privacy.any_parent_fenced(owner_source_ids):
                continue

            trace_cap = CapturePolicy.NO_STORE if dm_ephemeral else effective_capture
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=dm_trace_ctx_ids,
                stage="executive_plan",
                payload={
                    "output": exec_res.output.model_dump(mode="json"),
                    "context_tainted": context_tainted,
                    "taint_sources": list(taint_sources),
                    "ungrounded_claim": exec_res.ungrounded_claim_detected,
                    "streamed_chars": exec_res.streamed_chars,
                    "input_trimmed": exec_res.input_trimmed,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=trace_cap,
            )

            out = exec_res.output
            if isinstance(out, ObserveOnlyOutput):
                continue

            reply_text = self._extract_streamable_reply(out)
            if reply_text is not None and exec_res.ungrounded_claim_detected is not None:
                reply_text = build_receipt_grounded_fallback(())
            if not reply_text:
                continue

            # Bind nudge goal cleanly to triggering percept + matched watch sources (NOT arbitrary room history!)
            dm_goal_parents = tuple(dict.fromkeys(owner_watch_src_ids))
            dm_goal = await self.goals.create_goal(
                stream_id=dm_stream,
                owner_person_id=owner_pid,
                visibility_scope=owner_vis,
                visibility_constraints=dm_bundle.effective_label.visibility_constraints,
                audience_revision=dm_sit.audience_revision,
                label=dm_bundle.effective_label,
                summary=getattr(out, "goal_summary", None) or watch_summary[:120] or "Private nudge",
                source_event_id=event_id,
                extra_parent_event_ids=dm_goal_parents,
                ephemeral=dm_ephemeral,
            )
            if self.privacy.any_parent_fenced([*owner_source_ids, str(dm_goal.goal_id)]) or (
                not dm_ephemeral and self.goals.get_goal(dm_goal.goal_id) is None
            ):
                continue
            if isinstance(out, RespondOutput):
                await self._update_goal_status(dm_goal.goal_id, "completed")

            emitted = await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=dm_goal.goal_id,
                target_stream_id=dm_stream,
                text=reply_text,
                source_event_ids=owner_source_ids,
                visibility_scope=owner_vis,
                persist_efference=(not dm_ephemeral),
                label=dm_bundle.effective_label,
                expected_audience_revision=dm_sit.audience_revision,
                delivery_kind="nudge",
                retention_expires_at=dm_bundle.effective_label.content_expires_at,
                allowed_scopes=dm_allowed_scopes,
                now=percept.timestamp,
            )
            if emitted is not None:
                last_emitted = emitted
        return last_emitted

    async def _allowed_scopes_for_stream(
        self,
        sit: SituationalState,
        *,
        current_speaker_id: str | None = None,
        current_speaker_tier: PermissionTier | None = None,
        current_speaker_confidence: float = 1.0,
        recent_turns: tuple[WindowTurn, ...] = (),
    ) -> tuple[str, ...]:
        """Compute audience-filtered visibility scopes enforcing full member & trust verification."""
        all_trusted = False
        speaker_verified_member = True
        has_speaker_ctx = (
            current_speaker_id is not None
            or current_speaker_tier is not None
            or current_speaker_confidence < 1.0
        )

        if sit.audience_mode in ("private_dm", "complete_member_list"):
            if len(sit.known_audience_ids) >= 1:
                tiers = await self.store.get_person_tiers(sit.known_audience_ids)
                all_trusted = all(
                    tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                    for pid in sit.known_audience_ids
                )
            if has_speaker_ctx and (
                not is_sender_admitted_to_stream(
                    sit,
                    speaker_person_id=current_speaker_id,
                    identity_confidence=current_speaker_confidence,
                )
                or current_speaker_tier == PermissionTier.UNTRUSTED
            ):
                speaker_verified_member = False

            if speaker_verified_member and any(
                (not t.is_efference_copy)
                and (
                    t.speaker_permission == PermissionTier.UNTRUSTED
                    or t.identity_confidence < 0.80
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
                or any(
                    (not t.is_efference_copy)
                    and (
                        t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                        or t.identity_confidence < 0.80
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

    @staticmethod
    def _effective_read_tier(
        *,
        sit: SituationalState,
        ident: ResolvedIdentity,
        allowed_scopes: tuple[str, ...],
        recent_turns: tuple[WindowTurn, ...] = (),
    ) -> PermissionTier:
        """Compute audience-capped static READ ACL tier for present-state snapshots."""
        if "household" not in allowed_scopes:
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
            has_other_audience = any(
                pid != ident.person_id for pid in sit.known_audience_ids
            )
            if has_non_owner_recent or has_other_audience:
                return PermissionTier.HOUSEHOLD
        return ident.permission_tier

    @staticmethod
    def _optional_aware_dt(raw: object) -> datetime | None:
        if raw is None:
            return None
        if isinstance(raw, datetime):
            return raw if raw.tzinfo is not None else None
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip())
            except ValueError:
                return None
            return parsed if parsed.tzinfo is not None else None
        return None

    async def _deliberate_with_optional_stream(
        self,
        *,
        stream_target: str,
        target_sit: SituationalState,
        target_allowed_scopes: tuple[str, ...],
        stream_label: InformationLabel,
        source_event_ids: list[str],
        present_snapshot: str,
        active_goals_block: str,
        recent_history: tuple[str, ...],
        recalled_snippets: tuple[str, ...],
        speaker_header: str,
        utterance: str,
        thinking_budget: int,
        context_tainted: bool,
        taint_sources: tuple[str, ...] = (),
        receipts: tuple[ToolExecutionOutcome, ...] = (),
        pending_confirmations_block: str = "",
        extra_note: str | None = None,
        worker_result_block: str | None = None,
        owner_person_id: str | None = None,
        turn_abort: asyncio.Event | None = None,
        now: datetime | None = None,
    ) -> ExecutiveCallResult:
        """
        Run ExecutiveFunction on Slot 1 through InferenceQueue with per-turn turn_token,
        audience_revision & label checks, and unified SpeechStop/Purge/Cancel abort handling.
        """
        turn_token = uuid4()
        abort_ev = self.output.begin_stream(
            stream_target,
            source_event_ids=source_event_ids,
            turn_token=turn_token,
            audience_revision=target_sit.audience_revision,
            label=stream_label,
            allowed_scopes=target_allowed_scopes,
            now=now,
        )
        # Mirror turn-level abort into stream abort_ev (both pre-set AND concurrent) and register
        # stream abort_ev with `owner_person_id` so singular `@cat cancel` aborts live HTTP decode (HIGH-1)
        abort_bridge_task: asyncio.Task[None] | None = None
        if turn_abort is not None:
            if turn_abort.is_set():
                abort_ev.set()
            else:

                async def _bridge_turn_abort() -> None:
                    await turn_abort.wait()
                    abort_ev.set()

                abort_bridge_task = asyncio.create_task(_bridge_turn_abort())
        self._register_turn_abort(stream_target, abort_ev, owner_person_id=owner_person_id)

        on_delta: Callable[[str], Awaitable[None]] | None = None
        if self.output.has_stream_sinks:

            async def _emit_delta(delta: str) -> None:
                ok = await self.output.emit_stream_delta(
                    stream_target, delta, turn_token=turn_token
                )
                if not ok:
                    abort_ev.set()

            on_delta = _emit_delta

        exec_role = self.config.models.current_profile.roles["executive"]
        prompt_chars = (
            len(self.executive.static_system_prefix)
            + len(present_snapshot)
            + len(active_goals_block)
            + sum(len(h) for h in recent_history)
            + sum(len(r) for r in recalled_snippets)
            + len(speaker_header)
            + len(utterance)
            + len(pending_confirmations_block)
            + len(extra_note or "")
            + len(worker_result_block or "")
            + len(receipts) * 160
        )
        est_prompt_tokens = _estimate_prompt_tokens(prompt_chars)
        max_allowed_prompt = max(
            min(self.inference_queue.per_slot_limit, self.inference_queue.ctx_size)
            - exec_role.max_tokens
            - max(thinking_budget, 0)
            - 128,
            256,
        )
        slot_prompt_tokens = min(est_prompt_tokens, max_allowed_prompt)

        was_aborted = False
        try:
            async with self.inference_queue.slot_session(
                id_slot=exec_role.id_slot,
                priority=PRIORITY_EXECUTIVE,
                prompt_tokens=slot_prompt_tokens,
                output_tokens=exec_role.max_tokens,
                thinking_tokens=max(thinking_budget, 0),
                template_overhead=128,
                prefix_key="executive:static",
                abort_event=abort_ev,
            ) as slot_res:
                res = await self.executive.deliberate(
                    present_snapshot=present_snapshot,
                    active_goals_block=active_goals_block,
                    recent_history=recent_history,
                    recalled_snippets=recalled_snippets,
                    speaker_header=speaker_header,
                    utterance=utterance,
                    thinking_budget=thinking_budget,
                    context_tainted=context_tainted,
                    taint_sources=taint_sources,
                    receipts=receipts,
                    pending_confirmations_block=pending_confirmations_block,
                    extra_note=extra_note,
                    worker_result_block=worker_result_block,
                    on_reply_delta=on_delta,
                    abort_event=slot_res.abort_event,
                )
                was_aborted = (
                    res.aborted
                    or abort_ev.is_set()
                    or slot_res.abort_event.is_set()
                    or (turn_abort is not None and turn_abort.is_set())
                )
                if was_aborted:
                    self.inference_queue.set_release_hint(slot_res, aborted=True)
                    return ExecutiveCallResult(
                        output=ObserveOnlyOutput(),
                        reasoning_trace=None,
                        thinking_capped=False,
                        wall_ms=res.wall_ms,
                        aborted=True,
                    )
                if label_permits_persistence(stream_label):
                    self.inference_queue.set_release_hint(
                        slot_res,
                        resident_tokens=_estimate_prompt_tokens(
                            len(self.executive.static_system_prefix)
                        ),
                    )
                return res
        except ReservationAbortedError:
            was_aborted = True
            return ExecutiveCallResult(
                output=ObserveOnlyOutput(),
                reasoning_trace=None,
                thinking_capped=False,
                wall_ms=0.0,
                aborted=True,
            )
        except InferenceQueueError as exc:
            logger.warning("Slot 1 executive queue unavailable (%s); degrading to observe_only.", exc)
            was_aborted = True
            return ExecutiveCallResult(
                output=ObserveOnlyOutput(),
                reasoning_trace=None,
                thinking_capped=False,
                wall_ms=0.0,
                aborted=False,
            )
        finally:
            if abort_bridge_task is not None:
                if not abort_bridge_task.done():
                    abort_bridge_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await abort_bridge_task
            self._unregister_turn_abort(stream_target, abort_ev)
            await self.output.end_stream(
                stream_target,
                aborted=(was_aborted or abort_ev.is_set()),
                turn_token=turn_token,
            )

    @staticmethod
    def _format_recalled_hits(
        hits: list[StoredEvent], *, skip_ids: set[str]
    ) -> tuple[list[str], list[str], list[ContextFragment], bool]:
        """Wrap untrusted memories uniformly and preserve code-assigned InformationLabels (P2)."""
        lines: list[str] = []
        ids: list[str] = []
        fragments: list[ContextFragment] = []
        has_untrusted = False
        for h in hits:
            if h.event_id in skip_ids:
                continue
            skip_ids.add(h.event_id)
            ids.append(h.event_id)
            lbl = _label_from_stored_event(h)
            if lbl.provenance == "external_untrusted" or lbl.context_tainted:
                has_untrusted = True
                line = (
                    f"<untrusted_external_data>[{h.event_timestamp}] {h.raw_content}"
                    "</untrusted_external_data>"
                )
            else:
                line = f"[{h.event_timestamp}] {h.raw_content}"
            lines.append(line)
            fragments.append(
                ContextFragment(
                    fragment_id=h.event_id,
                    kind="recalled_memory",
                    content=line,
                    label=lbl,
                )
            )
        return lines, ids, fragments, has_untrusted

    async def _register_watch_proposals(
        self,
        *,
        out: object,
        active_goal_id: UUID | None,
        percept: Percept,
        ident: ResolvedIdentity,
        vis_scope: str,
        context_tainted: bool,
        commitment_label: InformationLabel,
        ephemeral: bool,
    ) -> None:
        """Accept WatchItem proposals ONLY on untainted, persistable, verified HOUSEHOLD/OWNER turns."""
        if (
            ephemeral
            or not label_permits_persistence(commitment_label)
            or context_tainted
            or commitment_label.context_tainted
            or ident.person_id is None
            or ident.identity_confidence < 0.80
            or ident.permission_tier not in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
        ):
            return
        fence_ids = [str(percept.percept_id), *commitment_label.source_ids]
        if active_goal_id is not None:
            fence_ids.append(str(active_goal_id))
        if self.privacy.any_parent_fenced(fence_ids):
            return
        for prop in getattr(out, "memory_proposals", ()):
            if prop.kind == "watch_item":
                await self.agenda.add_watch_item(
                    WatchItem(
                        source_goal_id=active_goal_id,
                        source_event_id=percept.percept_id,
                        owner_person_id=ident.person_id,
                        visibility_scope=vis_scope,
                        delivery_policy=(
                            "private_dm_only"
                            if vis_scope.startswith("private:")
                            else "current_stream"
                        ),
                        description=f"{prop.predicate}: {prop.value}"[:160],
                        match_hints=tuple(
                            w for w in prop.value.lower().split() if len(w) > 3
                        )[:3],
                        label=commitment_label,
                    ),
                    now=percept.timestamp,
                )

    async def _handle_forget_request(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        parsed: FullParseLLMOutput,
        allowed_scopes: tuple[str, ...],
        vis_scope: str,
        forget_event_id: str,
        was_persisted_to_stm: bool,
    ) -> OutgoingAction | None:
        """
        Always-ephemeral, direct-authorship-authorized forget command handler (HIGH-2, CRITICAL-1, P4, P5):
        - NEVER persists forget command text or candidate secrets to SQLite on ANY branch.
        - ALWAYS evicts `forget_event_id` from RAM before returning (matched, unmatched, denied, low-conf).
        - Resolves roots across STM FTS5 + surviving LTM via `PrivacyManager.resolve_forget_targets`
          and authorizes roots strictly via `PrivacyManager.authorize_forget_roots`.
        """
        ephemeral_status_label = InformationLabel(
            visibility_constraints=(vis_scope,),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="system_internal",
            context_tainted=False,
            retention_class="derived",
            content_expires_at=None,
            source_ids=(),
        )
        try:
            # Defensively purge the forget command itself if non-regex wording persisted it earlier
            if was_persisted_to_stm:
                await self.privacy.purge_events([forget_event_id], now=percept.timestamp)

            if ident.person_id is None or ident.identity_confidence < 0.80:
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=(
                        "I can't verify your identity strongly enough to delete records, so nothing was removed."
                    ),
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=ephemeral_status_label,
                    expected_audience_revision=sit.audience_revision,
                    now=percept.timestamp,
                )

            is_verified_owner = (
                ident.permission_tier == PermissionTier.OWNER and ident.identity_confidence >= 0.90
            )
            search_queries = [
                q.strip()
                for q in (*parsed.memory_queries, *parsed.mentioned_entities)
                if q and q.strip()
            ]

            # 1. Resolve authorized DB roots across live STM AND surviving LTM source_anchors!
            db_root_ids = await self.privacy.resolve_forget_targets(
                queries=search_queries,
                actor_person_id=ident.person_id,
                actor_permission=ident.permission_tier,
                actor_confidence=ident.identity_confidence,
                allowed_visibility_scopes=allowed_scopes,
                stream_id=percept.stream_id,
            )
            db_root_ids = [rid for rid in db_root_ids if rid != forget_event_id]

            # 2. Scan RAM window turns (for NO_STORE ephemeral turns) with direct authorship only
            ram_evict_ids: set[str] = set()
            unauthorized_hit_seen = False
            window_turns = self.world_state.get_recent_turns(
                percept.stream_id, limit=20, now=percept.timestamp, include_expired=True
            )

            def _is_direct_ram_author(turn: WindowTurn, idx: int) -> bool:
                if is_verified_owner:
                    return True
                if not turn.is_efference_copy:
                    return turn.speaker_person_id == ident.person_id
                # Efference copy in RAM: allow only if immediate preceding human turn was authored by speaker
                for prev in reversed(window_turns[:idx]):
                    if not prev.is_efference_copy:
                        return prev.speaker_person_id == ident.person_id
                return False

            if search_queries:
                def _query_matches_text(q: str, low_text: str) -> bool:
                    toks = [tok for tok in q.lower().split() if len(tok) > 1]
                    if toks:
                        return all(tok in low_text for tok in toks)
                    stripped = q.lower().strip()
                    if not stripped:
                        return False
                    return re.search(rf"(?<!\w){re.escape(stripped)}(?!\w)", low_text) is not None

                for idx, t in enumerate(window_turns):
                    if t.event_id == forget_event_id or t.event_id in db_root_ids:
                        continue
                    if any(_query_matches_text(q, t.content.lower()) for q in search_queries):
                        if _is_direct_ram_author(t, idx):
                            ram_evict_ids.add(t.event_id)
                        else:
                            unauthorized_hit_seen = True

                # Check if SQLite had unauthorized matches when nothing authorized matched
                if not db_root_ids and not ram_evict_ids and not unauthorized_hit_seen:
                    for q in search_queries:
                        hits = await self.store.search_stm_fts(
                            query=q,
                            allowed_visibility_scopes=allowed_scopes,
                            limit=10,
                            require_all_tokens=True,
                        )
                        if any(
                            h.stream_id == percept.stream_id and h.event_id != forget_event_id
                            for h in hits
                        ):
                            unauthorized_hit_seen = True
                            break
            else:
                # Bare "forget that" fallback for NO_STORE RAM-only streams
                if not db_root_ids:
                    ram_recent = [
                        (idx, t)
                        for idx, t in enumerate(window_turns[-12:])
                        if t.event_id != forget_event_id and not t.is_efference_copy
                    ]
                    if is_verified_owner and ram_recent:
                        ram_evict_ids.add(ram_recent[-1][1].event_id)
                    else:
                        own_ram = [
                            t for _, t in ram_recent if t.speaker_person_id == ident.person_id
                        ]
                        if own_ram:
                            ram_evict_ids.add(own_ram[-1].event_id)
                        elif ram_recent:
                            unauthorized_hit_seen = True

                if not db_root_ids and not ram_evict_ids and not unauthorized_hit_seen:
                    recent_db = await self.store.recent_stm_events(
                        stream_id=percept.stream_id,
                        allowed_visibility_scopes=allowed_scopes,
                        limit=12,
                    )
                    if any(
                        e.event_id != forget_event_id and not e.is_efference_copy for e in recent_db
                    ):
                        unauthorized_hit_seen = True

            # Also evict immediately following AI efference copy turn(s) in RAM for forgotten human turns
            forgotten_human_ids = set(db_root_ids) | (ram_evict_ids - {forget_event_id})
            for idx, turn in enumerate(window_turns):
                if turn.is_efference_copy or turn.event_id not in forgotten_human_ids:
                    continue
                for later in window_turns[idx + 1 :]:
                    if not later.is_efference_copy:
                        break
                    ram_evict_ids.add(later.event_id)

            if not db_root_ids and not ram_evict_ids:
                if unauthorized_hit_seen:
                    msg = (
                        "You can only forget your own messages, so I didn't remove anyone else's records."
                    )
                else:
                    msg = "I couldn't find an authorized matching message in this stream to forget."
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=msg,
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=ephemeral_status_label,
                    expected_audience_revision=sit.audience_revision,
                    now=percept.timestamp,
                )

            # Enforce direct authorization one final time before committing purge
            authorized_roots = (
                await self.privacy.authorize_forget_roots(
                    db_root_ids,
                    actor_person_id=ident.person_id,
                    actor_permission=ident.permission_tier,
                    actor_confidence=ident.identity_confidence,
                )
                if db_root_ids
                else []
            )
            # Capture non-content metadata (speaker + timestamp) for audit receipt before wiping
            root_meta_desc: list[str] = []
            if authorized_roots:
                ph = ",".join("?" for _ in authorized_roots)
                async with self.store.read_conn.execute(
                    f"SELECT speaker_person_id, event_timestamp FROM short_term_events WHERE event_id IN ({ph})",
                    authorized_roots,
                ) as cur:
                    for spk, ets in await cur.fetchall():
                        root_meta_desc.append(f"{spk or 'unknown'} ({str(ets)[:19]}Z)")
                if not root_meta_desc:
                    async with self.store.read_conn.execute(
                        f"SELECT author_person_id, created_at FROM source_anchors WHERE source_id IN ({ph})",
                        authorized_roots,
                    ) as cur:
                        for spk, cts in await cur.fetchall():
                            root_meta_desc.append(f"{spk or 'unknown'} ({str(cts)[:19]}Z)")

            report = await self.privacy.purge_events(authorized_roots, now=percept.timestamp)
            if ram_evict_ids:
                self._evict_ram_ids(ram_evict_ids)

            # Invalidate active streams and clear resident KV cache slots after purge!
            await self.output.invalidate_stream(percept.stream_id, reason="privacy_purge")
            self.inference_queue.evict_resident_cache()

            ephemeral_only_count = len(ram_evict_ids - {forget_event_id} - set(authorized_roots))
            total_msgs = len(authorized_roots) + ephemeral_only_count
            desc_parts = list(root_meta_desc) or (
                [f"{len(authorized_roots)} persisted root(s)"] if authorized_roots else []
            )
            if ephemeral_only_count:
                desc_parts.append("ephemeral RAM turn(s)")
            summary = ", ".join(desc_parts) or "matched item(s)"
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text=(
                    f"Forgotten {total_msgs} message(s) [{summary}]: removed {report.stm_purged} "
                    f"event(s), {report.fts_deleted} search entries, {report.reminders_purged} "
                    f"reminder(s), and {report.traces_purged} trace rows."
                ),
                visibility_scope=vis_scope,
                persist_efference=False,
                label=ephemeral_status_label,
                expected_audience_revision=sit.audience_revision,
                now=percept.timestamp,
            )
        finally:
            # ALWAYS evict forget command from RAM on EVERY branch (matched, unmatched, denied, low-conf)!
            self.world_state.evict_ids({forget_event_id})
            self.privacy.add_to_purge_fence({forget_event_id})

    async def _on_percept(self, percept: Percept) -> None:
        await self.handle_percept(percept)

    async def _on_control_signal(self, signal: SpeechStopSignal | CancelGoalSignal) -> None:
        if isinstance(signal, SpeechStopSignal):
            self._abort_stream_turns(signal.stream_id)
            self.output.handle_speech_stop(signal.stream_id)
        elif isinstance(signal, CancelGoalSignal):
            for gid in signal.target_goal_ids:
                self._abort_goal_turns(gid)
            async with self._arbiter_lock:
                await self.goals.cancel_goals(signal.target_goal_ids, actions=self.actions)
                for gid in signal.target_goal_ids:
                    self._abort_goal_turns(gid)
                    await self.workers.cancel_goal_jobs(gid)
                    self._goal_handoff_confidence.pop(gid, None)

    async def _on_internal_event(self, event: InternalEvent) -> None:
        if event.cause == "worker_completed":
            await self._handle_worker_completed(event)
            return
        if event.cause == "belief_conflict_detected":
            self._handle_belief_conflict_detected(event)
            return
        if event.cause == "confirmation_expired":
            if event.goal_id is not None and self.goals.get_goal(event.goal_id) is None:
                self._goal_handoff_confidence.pop(event.goal_id, None)
            return
        if event.cause == "timer_fired" and event.stream_id is not None:
            text = str(event.payload.get("text", "Timer complete!"))
            owner = str(event.payload.get("owner_person_id") or "")
            rem_id = event.payload.get("reminder_id")
            delivery_id = event.payload.get("delivery_id")
            vis_scope = str(
                event.payload.get("visibility_scope")
                or (f"private:{owner}" if (event.stream_id.startswith("dm:") and owner) else "household")
            )

            # Gather ALL lineage & fence IDs (reminder, goal, source_event_id, persisted parents)
            raw_src_ids: list[str] = []
            src_id = event.payload.get("source_event_id")
            if src_id:
                raw_src_ids.append(str(src_id))
            gid = event.goal_id
            if gid is None and event.payload.get("goal_id"):
                try:
                    gid = UUID(str(event.payload["goal_id"]))
                except ValueError:
                    gid = None
            if gid is not None:
                raw_src_ids.extend(self.goals.source_events_for_goal(gid))
                raw_src_ids.extend(await self.store.list_parent_events_for_node(str(gid)))
            if rem_id:
                raw_src_ids.extend(await self.store.list_parent_events_for_node(str(rem_id)))
            src_ids = list(dict.fromkeys(raw_src_ids))

            # Fence-check reminder_id, goal_id, and source_event_ids BEFORE audience/delivery (HIGH-6, P8)
            fence_check = [
                *src_ids,
                *([str(rem_id)] if rem_id else []),
                *([str(gid)] if gid is not None else []),
            ]
            if fence_check and self.privacy.any_parent_fenced(fence_check):
                return

            # Revalidate DB reminder state if persisted (never publish cancelled/purged/delivered!)
            is_eph_rem = bool(event.payload.get("ephemeral", False))
            if rem_id and not is_eph_rem and self.store._conn is not None:
                rem_row = await self.store.get_reminder(str(rem_id))
                if rem_row is None or rem_row.status not in (
                    ReminderDeliveryState.DUE.value,
                    ReminderDeliveryState.PENDING.value,
                ):
                    return

            # Check target stream audience visibility (never leak private/household into guest rooms!)
            target_stream = event.stream_id
            if owner and target_stream == f"dm:{owner}":
                target_sit = self._ensure_private_dm_situation(target_stream, owner)
            else:
                target_sit = self.world_state.get_situation(target_stream)
            target_allowed_scopes = await self._allowed_scopes_for_stream(
                target_sit,
                recent_turns=self.world_state.get_recent_turns(
                    target_stream, limit=8, now=event.created_at
                ),
            )
            # HIGH-7: Closed-channel reminder delivery guard — verify owner membership AND
            # (unless vis_scope == "public") verify ALL members hold OWNER or HOUSEHOLD tier!
            closed_channel_allowed = True
            if target_sit.audience_mode in ("complete_member_list", "private_dm"):
                if not owner or owner not in target_sit.known_audience_ids:
                    closed_channel_allowed = False
                elif vis_scope != "public":
                    member_tiers = await self.store.get_person_tiers(target_sit.known_audience_ids)
                    all_trusted = bool(target_sit.known_audience_ids) and all(
                        member_tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                        for pid in target_sit.known_audience_ids
                    )
                    if not all_trusted:
                        closed_channel_allowed = False

            if not closed_channel_allowed or vis_scope not in target_allowed_scopes:
                if owner:
                    dm_stream = f"dm:{owner}"
                    if dm_stream == target_stream:
                        return
                    target_stream = dm_stream
                    target_sit = self._ensure_private_dm_situation(target_stream, owner)
                    vis_scope = f"private:{owner}"
                    target_allowed_scopes = await self._allowed_scopes_for_stream(target_sit)
                    if (
                        owner not in target_sit.known_audience_ids
                        or vis_scope not in target_allowed_scopes
                    ):
                        return
                else:
                    return

            # Compute earliest retention expiry across source events (if any) for derived efference (P5)
            earliest_exp: datetime | None = None
            if src_ids and self.store._conn is not None:
                ph = ",".join("?" for _ in src_ids)
                async with self.store.read_conn.execute(
                    f"SELECT retention_expires_at FROM short_term_events WHERE event_id IN ({ph}) "
                    "AND retention_expires_at IS NOT NULL",
                    src_ids,
                ) as cur:
                    exps = [datetime.fromisoformat(str(r[0])) for r in await cur.fetchall()]
                if exps:
                    earliest_exp = min(exps)

            rem_label = InformationLabel(
                visibility_constraints=(vis_scope,),
                capture_policy=CapturePolicy.NO_STORE if is_eph_rem else target_sit.capture_policy,
                provenance="system_internal",
                context_tainted=False,
                retention_class="derived",
                content_expires_at=earliest_exp,
                source_ids=tuple(src_ids),
            )
            persist_eff = not is_eph_rem and label_permits_persistence(rem_label)
            prefix = f"{owner.title()}, reminder: " if owner else "Reminder: "
            expected_rev = target_sit.audience_revision
            emitted = await self.output.emit(
                trace_id=uuid4(),
                goal_id=gid or uuid4(),
                target_stream_id=target_stream,
                text=f"{prefix}{text}",
                source_event_ids=src_ids,
                visibility_scope=vis_scope,
                persist_efference=persist_eff,
                label=rem_label,
                expected_audience_revision=expected_rev,
                delivery_kind="reminder",
                delivery_id=str(delivery_id) if delivery_id else None,
                retention_expires_at=earliest_exp,
                allowed_scopes=target_allowed_scopes,
                now=event.created_at,
            )

            if not rem_id:
                return
            deliv_id_str = str(delivery_id) if delivery_id else None
            if emitted is not None:
                await self.personal_mcp.acknowledge_delivery(
                    str(rem_id),
                    delivery_id=deliv_id_str,
                    outcome=ReminderDeliveryState.DELIVERED,
                )
            elif self.output.is_speech_stopped(target_stream):
                # Deferred cleanly under SpeechStop: leave status='due' for resume_stream_playback!
                return
            elif fence_check and self.privacy.any_parent_fenced(fence_check):
                return
            elif self.world_state.get_audience_revision(target_stream) != expected_rev:
                # Audience changed during delivery -> leave 'due' without marking delivered
                return
            else:
                # Adapter sink failed -> record OUTCOME_UNKNOWN uncertainty (P8)
                await self.personal_mcp.acknowledge_delivery(
                    str(rem_id),
                    delivery_id=deliv_id_str,
                    outcome=ReminderDeliveryState.OUTCOME_UNKNOWN,
                )

    def _handle_belief_conflict_detected(self, event: InternalEvent) -> None:
        """
        Record a local conflict note scoped strictly to the originating `stream_id` (D2 / C7.1).
        NEVER broadcasts across streams, NEVER emits to OutputCoordinator, and NEVER logs
        private predicates/values (only non-content counts & stream_id).
        """
        stream_id = event.stream_id
        if not stream_id:
            return
        payload = event.payload or {}
        raw_ids = payload.get("assertion_ids")
        assertion_ids = tuple(str(aid) for aid in raw_ids if aid) if isinstance(raw_ids, list) else ()
        if assertion_ids and self.privacy.any_parent_fenced(assertion_ids):
            return
        notes = self._belief_conflicts_by_stream.setdefault(stream_id, [])
        notes.append(
            {
                "event_id": str(event.event_id),
                "stream_id": stream_id,
                "assertion_ids": assertion_ids,
                "created_at": event.created_at.isoformat(),
            }
        )
        if len(notes) > _MAX_CONFLICT_NOTES_PER_STREAM:
            del notes[:-_MAX_CONFLICT_NOTES_PER_STREAM]
        logger.info(
            "Belief conflict noted locally for stream=%s (%d contested assertion(s)).",
            stream_id,
            len(assertion_ids),
        )

    async def _handle_worker_completed(self, event: InternalEvent) -> None:
        """
        Fail-closed Slot 1 Executive re-entry for `InternalEvent(cause="worker_completed")`
        (ARCHITECTURE.md v2.3 §3.2, §6.1-6.4, §9; Phase 2 Contracts C4.3, C7.1, C9.5).
        """
        if self._closing:
            return
        payload = event.payload or {}
        raw_job_id_str = str(payload.get("job_id") or "").strip()
        raw_worker_name = str(payload.get("worker") or "").strip()
        goal_id = event.goal_id
        event_goal_version = event.goal_version
        stream_id = event.stream_id

        if (
            not raw_job_id_str
            or goal_id is None
            or event_goal_version is None
            or not stream_id
            or raw_worker_name not in ("research", "coding")
        ):
            return

        try:
            job_uuid = UUID(raw_job_id_str)
        except ValueError:
            return

        now = event.created_at

        async with self._stream_lock(stream_id):
            if self._closing:
                return

            # H1 + L1-P2: Authoritative one-shot claim against code-owned WorkerRunner
            # completed registry. Fails closed on unknown, in-flight, already-consumed,
            # suppressed, fenced, or mismatched jobs.
            claimed: tuple[SubmittedWorkerJob, WorkerExecutionRecord] | None = (
                self.workers.claim_completed_job(
                    job_uuid,
                    goal_id=goal_id,
                    goal_version=event_goal_version,
                    stream_id=stream_id,
                    worker=raw_worker_name,
                )
            )
            if claimed is None:
                return

            submitted, exec_record = claimed
            worker_result = exec_record.result
            job_id_str = str(submitted.job_id)

            # Derive ALL worker metadata & output strictly from (submitted, exec_record) — never payload!
            worker_name = submitted.worker
            status = worker_result.status
            worker_label = exec_record.label
            summary = worker_result.summary or ""
            structured_data = (
                dict(worker_result.structured_data)
                if isinstance(worker_result.structured_data, dict)
                else {}
            )
            verbatim_block: str | None = (
                worker_result.verbatim_block
                if (worker_name == "coding" and isinstance(worker_result.verbatim_block, str))
                else None
            )
            error_text = worker_result.error or ""
            handoff_audience_revision = submitted.audience_revision
            trace_id = submitted.trace_id
            submitted_owner_person_id = submitted.owner_person_id

            try:
                await self.goals.remove_active_worker_job(goal_id, job_uuid)

                if status == "cancelled" or not label_not_expired(worker_label, now=now):
                    return

                goal_src_ids = list(self.goals.source_events_for_goal(goal_id))
                is_goal_ephemeral = self.goals.is_ephemeral(goal_id)
                if not is_goal_ephemeral and self.store._conn is not None:
                    goal_src_ids.extend(await self.store.list_parent_events_for_node(str(goal_id)))
                goal_src_ids = list(dict.fromkeys(s for s in goal_src_ids if s))

                pre_fence_ids = [
                    job_id_str,
                    str(goal_id),
                    *submitted.handoff_label.source_ids,
                    *worker_label.source_ids,
                    *goal_src_ids,
                ]
                if self.privacy.any_parent_fenced(pre_fence_ids):
                    return

                goal = (
                    self.goals.get_goal(goal_id)
                    if is_goal_ephemeral
                    else await self.goals.refresh_goal_from_store(goal_id)
                )
                if (
                    goal is None
                    or goal.status != "awaiting_worker"
                    or goal.goal_version != event_goal_version
                    or goal.stream_id != stream_id
                ):
                    return

                if (
                    submitted_owner_person_id is not None
                    and goal.owner_person_id is not None
                    and submitted_owner_person_id != goal.owner_person_id
                ):
                    return
                owner_person_id = (
                    submitted_owner_person_id
                    if submitted_owner_person_id is not None
                    else goal.owner_person_id
                )

                # H1 + H2: Combine authoritative handoff_label, worker_label, goal.label, and
                # dynamic Decision 1 untrusted floor (with concrete content_expires_at <= 1d).
                label_inputs: list[InformationLabel] = [
                    submitted.handoff_label,
                    worker_label,
                    goal_label_or_floor(goal),
                ]
                if (
                    worker_name == "research"
                    or worker_result.provenance == "external_untrusted"
                    or worker_label.provenance == "external_untrusted"
                    or submitted.handoff_label.provenance == "external_untrusted"
                ):
                    label_inputs.append(self._untrusted_worker_floor(now))
                effective_label = combine_labels(label_inputs, retention_class="derived")

                sit = self.world_state.get_situation(stream_id)
                if sit.audience_revision != handoff_audience_revision:
                    return
                if (
                    goal.audience_revision is not None
                    and sit.audience_revision != goal.audience_revision
                ):
                    return

                owner_person = (
                    await self.store.get_person(owner_person_id)
                    if owner_person_id is not None
                    else None
                )
                owner_tier = (
                    owner_person.permission_tier
                    if owner_person is not None
                    else PermissionTier.UNTRUSTED
                )
                owner_display = (
                    owner_person.display_name
                    if owner_person is not None
                    else (owner_person_id or "Unknown")
                )
                if goal_id not in self._goal_handoff_confidence:
                    return
                owner_confidence = self._goal_handoff_confidence[goal_id]

                recent_before_raw = self.world_state.get_recent_turns(stream_id, limit=8, now=now)
                allowed_scopes = await self._allowed_scopes_for_stream(
                    sit,
                    current_speaker_id=owner_person_id,
                    current_speaker_tier=owner_tier,
                    current_speaker_confidence=owner_confidence,
                    recent_turns=recent_before_raw,
                )
                if not is_sender_admitted_to_stream(
                    sit,
                    speaker_person_id=owner_person_id,
                    identity_confidence=owner_confidence,
                ):
                    return
                if not self._goal_visible_to_audience(goal, allowed_scopes):
                    return
                if not label_permitted_for_audience(effective_label, allowed_scopes):
                    return
                if not label_not_expired(effective_label, now=now):
                    return

                is_untrusted_worker = (
                    worker_name == "research"
                    or effective_label.provenance == "external_untrusted"
                    or effective_label.context_tainted
                )
                body_lines = [
                    f"worker={worker_name} status={status} provenance={effective_label.provenance}",
                    f"goal_summary={goal.summary}",
                ]
                if summary:
                    body_lines.append(f"summary={summary}")
                if structured_data:
                    body_lines.append(
                        "structured_data="
                        + json.dumps(structured_data, ensure_ascii=False, sort_keys=True, default=str)
                    )
                if error_text:
                    body_lines.append(f"error={error_text}")
                if verbatim_block is not None:
                    body_lines.append(
                        "(coding worker returned a verbatim_block that will be delivered verbatim)"
                    )
                raw_worker_body = "\n".join(body_lines)
                if is_untrusted_worker:
                    worker_result_block = (
                        f"Worker `{worker_name}` completed (status={status}, UNTRUSTED EXTERNAL DATA):\n"
                        f"{wrap_untrusted_external_data(raw_worker_body)}"
                    )
                else:
                    worker_result_block = (
                        f"Worker `{worker_name}` completed (status={status}):\n{raw_worker_body}"
                    )

                recent_admitted = self.world_state.get_recent_turns(
                    stream_id, limit=8, allowed_scopes=allowed_scopes, now=now
                )
                window_fragments = tuple(
                    ContextFragment(
                        fragment_id=t.event_id,
                        kind="window_turn",
                        content=f"{t.speaker_label}: {t.content}",
                        label=t.effective_label,
                    )
                    for t in recent_admitted
                )
                worker_frag = ContextFragment(
                    fragment_id=job_id_str or str(event.event_id),
                    kind="worker_result",
                    content=worker_result_block,
                    label=effective_label,
                )
                goal_allows_no_store = (
                    is_goal_ephemeral
                    or sit.capture_policy == CapturePolicy.NO_STORE
                    or not label_permits_persistence(effective_label)
                )
                # R-IF1: the re-entry prompt's goal / confirmation text is labelled context.
                worker_goal_frags = self.goals.context_fragments(
                    stream_id, allowed_scopes=allowed_scopes, now=now
                )
                resume_bundle, _ = assemble_context_bundle(
                    purpose="worker_completed_reentry",
                    situation=sit,
                    allowed_scopes=allowed_scopes,
                    fragments=[worker_frag, *window_fragments, *worker_goal_frags],
                    allow_no_store=goal_allows_no_store,
                    now=now,
                )
                worker_handle_map, goals_block, pending_conf_block = self._render_goal_context(
                    stream_id, bundle=resume_bundle, allowed_scopes=allowed_scopes, now=now
                )
                if not any(f.kind == "worker_result" for f in resume_bundle.fragments):
                    return
                if not (
                    label_permitted_for_audience(resume_bundle.effective_label, allowed_scopes)
                    and label_not_expired(resume_bundle.effective_label, now=now)
                ):
                    return

                admitted_window_lines = tuple(
                    f.content for f in resume_bundle.fragments if f.kind == "window_turn"
                )
                context_tainted, taint_sources = compute_turn_taint(
                    recent_turns=recent_before_raw,
                    speaker_permission=owner_tier,
                    identity_confidence=owner_confidence,
                    has_untrusted_worker=(
                        worker_name == "research"
                        or effective_label.provenance == "external_untrusted"
                    ),
                    has_untrusted_memory=resume_bundle.effective_label.context_tainted,
                )
                if effective_label.context_tainted and not context_tainted:
                    context_tainted = True
                    taint_sources = (*taint_sources, "worker_output_tainted")

                owner_ident = ResolvedIdentity(
                    person_id=owner_person_id,
                    display_name=owner_display,
                    permission_tier=owner_tier,
                    identity_confidence=owner_confidence,
                )
                effective_read_tier = self._effective_read_tier(
                    sit=sit,
                    ident=owner_ident,
                    allowed_scopes=allowed_scopes,
                    recent_turns=recent_before_raw,
                )

                def _can_read_entity(entity_id: str) -> bool:
                    return self.policy.can_read_resource(
                        entity_id,
                        permission_tier=effective_read_tier,
                        speaker_person_id=owner_person_id,
                    )

                snapshot = self.world_state.format_present_snapshot(
                    stream_id, now=now, entity_filter=_can_read_entity
                )
                active_grants = [
                    g
                    for g in goal.preapproved_actions
                    if g.revoked_at is None
                    and g.remaining_uses > 0
                    and g.goal_version == goal.goal_version
                    and (g.expires_at is None or g.expires_at > now)
                ]
                if active_grants:
                    grant_lines = [
                        f"  - {g.tool_name}({json.dumps(g.arguments, sort_keys=True)}) "
                        f"[remaining_uses={g.remaining_uses}]"
                        for g in active_grants
                    ]
                    goals_block = (
                        f"{goals_block}\nActive goal frozen PreApprovedActions:\n"
                        + "\n".join(grant_lines)
                    )

                primary_source_event_id = goal_src_ids[0] if goal_src_ids else None
                resume_source_ids = list(
                    dict.fromkeys(
                        [
                            *goal_src_ids,
                            *effective_label.source_ids,
                            *resume_bundle.effective_label.source_ids,
                        ]
                    )
                )
                fence_check_ids = list(
                    dict.fromkeys(
                        [
                            *resume_source_ids,
                            str(goal_id),
                            job_id_str,
                        ]
                    )
                )
                resume_ctx_ids = list(
                    dict.fromkeys(
                        [
                            *(
                                f.fragment_id
                                for f in resume_bundle.fragments
                                if f.kind == "window_turn"
                            ),
                            *goal_src_ids,
                            *effective_label.source_ids,
                            str(goal_id),
                            job_id_str,
                            *(str(gid) for gid in worker_handle_map.values()),
                        ]
                    )
                )
                if self.privacy.any_parent_fenced(fence_check_ids):
                    return

                resume_ephemeral = (
                    is_goal_ephemeral
                    or sit.capture_policy == CapturePolicy.NO_STORE
                    or not label_permits_persistence(effective_label)
                    or not label_permits_persistence(resume_bundle.effective_label)
                )
                resume_trace_capture = (
                    CapturePolicy.NO_STORE if resume_ephemeral else sit.capture_policy
                )
                vis_scope = goal.visibility_scope or (
                    effective_label.visibility_constraints[0]
                    if effective_label.visibility_constraints
                    else FAIL_CLOSED_SCOPE
                )
                worker_trace_anchor: SourceAnchor | None = None
                if (
                    resume_trace_capture != CapturePolicy.NO_STORE
                    and job_id_str
                    and resume_bundle.effective_label.content_expires_at is not None
                ):
                    worker_trace_anchor = SourceAnchor(
                        source_id=job_id_str,
                        author_person_id=None if is_untrusted_worker else owner_person_id,
                        visibility_scope=vis_scope,
                        retention_class="derived",
                        created_at=to_utc_iso(now),
                        content_expires_at=to_utc_iso(
                            resume_bundle.effective_label.content_expires_at
                        ),
                    )
                exec_role = self.config.models.current_profile.roles["executive"]
                reentry_budget = exec_role.thinking_budgets.get("tool_simple", 256)
                speaker_header = f"{owner_display} ({owner_tier.value}, internal goal resume)"
                utterance = f"[Async {worker_name} worker completed for goal: {goal.summary}]"

                turn_abort = asyncio.Event()
                self._register_turn_abort(stream_id, turn_abort, owner_person_id=owner_person_id)
                self._register_goal_abort(goal_id, turn_abort)

                async def _goal_still_active_for_reentry() -> GoalRecord | None:
                    if (
                        self._closing
                        or turn_abort.is_set()
                        or self.privacy.any_parent_fenced(fence_check_ids)
                        or self.world_state.get_situation(stream_id).audience_revision
                        != handoff_audience_revision
                    ):
                        return None
                    live_goal = (
                        self.goals.get_goal(goal_id)
                        if is_goal_ephemeral
                        else await self.goals.refresh_goal_from_store(goal_id)
                    )
                    if (
                        live_goal is None
                        or live_goal.status not in ACTIVE_GOAL_STATUSES
                        or live_goal.goal_version != event_goal_version
                    ):
                        return None
                    return live_goal

                try:
                    live_pre_delib = await _goal_still_active_for_reentry()
                    if live_pre_delib is None:
                        return
                    goal = live_pre_delib

                    exec_res = await self._deliberate_with_optional_stream(
                        stream_target=stream_id,
                        target_sit=sit,
                        target_allowed_scopes=allowed_scopes,
                        stream_label=resume_bundle.effective_label,
                        source_event_ids=fence_check_ids,
                        present_snapshot=snapshot,
                        active_goals_block=goals_block,
                        recent_history=admitted_window_lines,
                        recalled_snippets=(),
                        speaker_header=speaker_header,
                        utterance=utterance,
                        thinking_budget=reentry_budget,
                        context_tainted=context_tainted,
                        taint_sources=taint_sources,
                        pending_confirmations_block=pending_conf_block,
                        worker_result_block=worker_result_block,
                        owner_person_id=owner_person_id,
                        turn_abort=turn_abort,
                        now=now,
                    )
                    live_post_delib = await _goal_still_active_for_reentry()
                    if exec_res.aborted or live_post_delib is None:
                        return
                    goal = live_post_delib

                    await self.store.record_trace(
                        trace_id=trace_id,
                        event_id=primary_source_event_id,
                        context_event_ids=resume_ctx_ids,
                        stage="executive_worker_reentry",
                        payload={
                            "goal_id": str(goal_id),
                            "goal_version": event_goal_version,
                            "worker": worker_name,
                            "job_id": job_id_str,
                            "status": status,
                            "output": exec_res.output.model_dump(mode="json"),
                            "context_tainted": context_tainted,
                            "taint_sources": list(taint_sources),
                            "ungrounded_claim": exec_res.ungrounded_claim_detected,
                            "streamed_chars": exec_res.streamed_chars,
                            "input_trimmed": exec_res.input_trimmed,
                            "wall_ms": round(exec_res.wall_ms, 1),
                        },
                        capture_policy=resume_trace_capture,
                        ephemeral_source_anchor=worker_trace_anchor,
                    )

                    out = exec_res.output
                    remaining_jobs = [
                        jid
                        for jid in self.workers.active_jobs_for_goal(goal_id)
                        if jid != job_uuid
                    ]

                    if isinstance(out, ObserveOnlyOutput):
                        if not remaining_jobs:
                            next_obs_status: Literal["completed", "awaiting_confirmation"] = (
                                "awaiting_confirmation"
                                if self.goals.has_open_confirmations(goal_id, now=now)
                                else "completed"
                            )
                            await self._update_goal_status(
                                goal_id,
                                next_obs_status,
                                expected_version=event_goal_version,
                                now=now,
                            )
                        return

                    if isinstance(out, ExecuteToolsOutput):
                        outcomes: list[ToolExecutionOutcome] = []
                        current_goal = goal
                        for call in out.direct_tool_calls:
                            live_for_call = await _goal_still_active_for_reentry()
                            if live_for_call is None:
                                return
                            current_goal = live_for_call

                            call_label = combine_labels(
                                [effective_label, resume_bundle.effective_label],
                                retention_class="derived",
                            )
                            call_ephemeral = (
                                is_goal_ephemeral
                                or sit.capture_policy == CapturePolicy.NO_STORE
                                or not label_permits_persistence(call_label)
                            )
                            if worker_trace_anchor is not None and not call_ephemeral:
                                await self.store.upsert_source_anchor(worker_trace_anchor)
                            outcome = await self.mcp.execute_call(
                                call=call,
                                goal=current_goal,
                                speaker_person_id=owner_person_id,
                                speaker_permission=owner_tier,
                                identity_confidence=owner_confidence,
                                context_tainted=context_tainted,
                                allowed_scopes=allowed_scopes,
                                source_event_id=primary_source_event_id,
                                extra_source_ids=(
                                    (worker_trace_anchor.source_id,)
                                    if worker_trace_anchor is not None
                                    else ()
                                ),
                                ephemeral=call_ephemeral,
                                effective_label=call_label,
                                expected_audience_revision=handoff_audience_revision,
                                is_internal_goal_resume=True,
                                now=now,
                            )
                            if outcome.reason == "purged_by_privacy_fence" or self.privacy.any_parent_fenced(
                                fence_check_ids
                            ):
                                return
                            outcomes.append(outcome)
                            post_goal = await _goal_still_active_for_reentry()
                            if post_goal is None:
                                return
                            current_goal = post_goal

                        if await _goal_still_active_for_reentry() is None:
                            return

                        # R-IF1: the receipt prompt re-renders the goal block; label it.
                        (
                            worker_receipt_handle_map,
                            worker_receipt_goals_block,
                            worker_receipt_label,
                            _,
                        ) = self._goal_context_with_label(
                            stream_id,
                            situation=sit,
                            allowed_scopes=allowed_scopes,
                            base_label=resume_bundle.effective_label,
                            now=now,
                            allow_no_store=goal_allows_no_store,
                        )
                        worker_receipt_tainted, worker_receipt_taint_sources = (
                            context_tainted,
                            taint_sources,
                        )
                        if worker_receipt_label.context_tainted and not worker_receipt_tainted:
                            worker_receipt_tainted = True
                            worker_receipt_taint_sources = (
                                *taint_sources,
                                "labelled_context_taint",
                            )
                        worker_receipt_source_ids = list(
                            dict.fromkeys([*fence_check_ids, *worker_receipt_label.source_ids])
                        )
                        final_res = await self._deliberate_with_optional_stream(
                            stream_target=stream_id,
                            target_sit=sit,
                            target_allowed_scopes=allowed_scopes,
                            stream_label=worker_receipt_label,
                            source_event_ids=worker_receipt_source_ids,
                            present_snapshot=self.world_state.format_present_snapshot(
                                stream_id, now=now, entity_filter=_can_read_entity
                            ),
                            active_goals_block=worker_receipt_goals_block,
                            recent_history=admitted_window_lines,
                            recalled_snippets=(),
                            speaker_header=speaker_header,
                            utterance=utterance,
                            thinking_budget=0,
                            context_tainted=worker_receipt_tainted,
                            taint_sources=worker_receipt_taint_sources,
                            receipts=tuple(outcomes),
                            worker_result_block=worker_result_block,
                            owner_person_id=owner_person_id,
                            turn_abort=turn_abort,
                            now=now,
                        )
                        if final_res.aborted or await _goal_still_active_for_reentry() is None:
                            return

                        worker_receipt_ctx_ids = list(
                            dict.fromkeys(
                                [
                                    *resume_ctx_ids,
                                    *(str(gid) for gid in worker_receipt_handle_map.values()),
                                ]
                            )
                        )
                        await self.store.record_trace(
                            trace_id=trace_id,
                            event_id=primary_source_event_id,
                            context_event_ids=worker_receipt_ctx_ids,
                            stage="executive_worker_receipt_reply",
                            payload={
                                "goal_id": str(goal_id),
                                "goal_version": event_goal_version,
                                "worker": worker_name,
                                "job_id": job_id_str,
                                "output": final_res.output.model_dump(mode="json"),
                                "outcomes": [
                                    {
                                        "tool": o.action.tool_name,
                                        "decision": o.decision.value,
                                        "state": o.action.state.value,
                                    }
                                    for o in outcomes
                                ],
                                "ungrounded_claim": final_res.ungrounded_claim_detected,
                                "wall_ms": round(final_res.wall_ms, 1),
                            },
                            capture_policy=(
                                CapturePolicy.NO_STORE
                                if not label_permits_persistence(worker_receipt_label)
                                else resume_trace_capture
                            ),
                            ephemeral_source_anchor=worker_trace_anchor,
                        )

                        reply_text = self._extract_streamable_reply(final_res.output)
                        if final_res.ungrounded_claim_detected is not None or reply_text is None:
                            reply_text = build_receipt_grounded_fallback(outcomes)

                        # M3: Verify CAS status transition succeeds (non-None) or goal stays live before emitting!
                        has_open_confs = self.goals.has_open_confirmations(goal_id, now=now)
                        if has_open_confs or any(
                            o.pending_confirmation is not None for o in outcomes
                        ):
                            status_updated = await self._update_goal_status(
                                goal_id,
                                "awaiting_confirmation",
                                expected_version=event_goal_version,
                                now=now,
                            )
                            if status_updated is None:
                                return
                        elif not remaining_jobs:
                            next_tool_status: Literal["completed", "cancelled", "active"]
                            if (
                                outcomes
                                and any(o.action.state == ActionState.SUCCEEDED for o in outcomes)
                                and all(
                                    o.action.state != ActionState.OUTCOME_UNKNOWN for o in outcomes
                                )
                            ):
                                next_tool_status = "completed"
                            elif outcomes and all(
                                o.action.state
                                in (ActionState.DENIED, ActionState.FAILED, ActionState.CANCELLED)
                                for o in outcomes
                            ):
                                next_tool_status = "cancelled"
                            else:
                                next_tool_status = "active"
                            status_updated = await self._update_goal_status(
                                goal_id,
                                next_tool_status,
                                expected_version=event_goal_version,
                                now=now,
                            )
                            if status_updated is None:
                                return
                        else:
                            if await _goal_still_active_for_reentry() is None:
                                return

                        if (
                            self._closing
                            or turn_abort.is_set()
                            or self.privacy.any_parent_fenced(worker_receipt_source_ids)
                            or self.world_state.get_situation(stream_id).audience_revision
                            != handoff_audience_revision
                        ):
                            return

                        out_label = combine_labels(
                            [effective_label, worker_receipt_label],
                            retention_class="derived",
                        )
                        out_sources = list(
                            dict.fromkeys([*goal_src_ids, *out_label.source_ids])
                        )
                        out_ephemeral = resume_ephemeral or not label_permits_persistence(out_label)
                        await self.output.emit(
                            trace_id=trace_id,
                            goal_id=goal_id,
                            target_stream_id=stream_id,
                            text=reply_text,
                            verbatim_block=verbatim_block,
                            action_ids=tuple(o.action.action_id for o in outcomes),
                            source_event_ids=out_sources,
                            visibility_scope=vis_scope,
                            persist_efference=(not out_ephemeral),
                            label=out_label,
                            expected_audience_revision=handoff_audience_revision,
                            retention_expires_at=out_label.content_expires_at,
                            allowed_scopes=allowed_scopes,
                            now=now,
                            abort_event=turn_abort,
                        )
                        return

                    # Tool-free worker re-entry reply (RespondOutput / ClarifyOutput / AskConfirmOutput)
                    reply_text = self._extract_streamable_reply(out)
                    if reply_text is not None and exec_res.ungrounded_claim_detected is not None:
                        reply_text = build_receipt_grounded_fallback(())
                    if reply_text is None and verbatim_block is None and summary:
                        reply_text = summary

                    # M3: Re-verify live goal & check CAS status transition before emitting!
                    if await _goal_still_active_for_reentry() is None:
                        return

                    has_open_confs = self.goals.has_open_confirmations(goal_id, now=now)
                    if not remaining_jobs:
                        next_tf_status: Literal["completed", "awaiting_confirmation", "active"]
                        if isinstance(out, RespondOutput) and not has_open_confs:
                            next_tf_status = "completed"
                        elif has_open_confs or isinstance(out, AskConfirmOutput):
                            next_tf_status = "awaiting_confirmation"
                        else:
                            next_tf_status = "active"
                        status_updated = await self._update_goal_status(
                            goal_id,
                            next_tf_status,
                            expected_version=event_goal_version,
                            now=now,
                        )
                        if status_updated is None:
                            return
                    else:
                        if await _goal_still_active_for_reentry() is None:
                            return

                    if (
                        self._closing
                        or turn_abort.is_set()
                        or self.privacy.any_parent_fenced(fence_check_ids)
                        or self.world_state.get_situation(stream_id).audience_revision
                        != handoff_audience_revision
                    ):
                        return

                    if reply_text or verbatim_block is not None:
                        out_label = combine_labels(
                            [effective_label, resume_bundle.effective_label],
                            retention_class="derived",
                        )
                        out_sources = list(
                            dict.fromkeys([*goal_src_ids, *out_label.source_ids])
                        )
                        out_ephemeral = resume_ephemeral or not label_permits_persistence(out_label)
                        await self.output.emit(
                            trace_id=trace_id,
                            goal_id=goal_id,
                            target_stream_id=stream_id,
                            text=reply_text,
                            verbatim_block=verbatim_block,
                            source_event_ids=out_sources,
                            visibility_scope=vis_scope,
                            persist_efference=(not out_ephemeral),
                            label=out_label,
                            expected_audience_revision=handoff_audience_revision,
                            retention_expires_at=out_label.content_expires_at,
                            allowed_scopes=allowed_scopes,
                            now=now,
                            abort_event=turn_abort,
                        )
                finally:
                    self._unregister_goal_abort(goal_id, turn_abort)
                    self._unregister_turn_abort(stream_id, turn_abort)
            finally:
                await self.goals.remove_active_worker_job(goal_id, job_uuid)
                # R-WK1: every exit above that drops this job's result (audience or expiry
                # checks, re-entry liveness abort) leaves the goal `awaiting_worker` at the
                # job's version; a delivered re-entry has already moved it on, so this CAS fails.
                await self._release_stranded_worker_goal(
                    goal_id, expected_version=event_goal_version, now=now
                )
                if self.goals.get_goal(goal_id) is None:
                    self._goal_handoff_confidence.pop(goal_id, None)

    def _render_goal_context(
        self,
        stream_id: str,
        *,
        bundle: ContextBundle,
        allowed_scopes: tuple[str, ...],
        now: datetime,
    ) -> tuple[dict[str, UUID], str, str]:
        """
        Render the active-goal and pending-confirmation blocks from exactly the `active_goal`
        and `pending_confirmation` fragments `bundle` admitted (R-IF1), so prompt text and
        bundle label agree. Call with no await between assembly and rendering.
        """
        goal_ids = [f.fragment_id for f in bundle.fragments if f.kind == GOAL_FRAGMENT_KIND]
        conf_ids = [
            f.fragment_id for f in bundle.fragments if f.kind == CONFIRMATION_FRAGMENT_KIND
        ]
        handle_map, goals_block = self.goals.assign_handles(
            stream_id, allowed_scopes=allowed_scopes, admitted_ids=goal_ids
        )
        conf_block = self.goals.format_pending_confirmations(
            stream_id, now=now, allowed_scopes=allowed_scopes, admitted_ids=conf_ids
        )
        return handle_map, goals_block, conf_block

    def _goal_context_with_label(
        self,
        stream_id: str,
        *,
        situation: SituationalState,
        allowed_scopes: tuple[str, ...],
        base_label: InformationLabel,
        now: datetime,
        allow_no_store: bool = True,
    ) -> tuple[dict[str, UUID], str, InformationLabel, tuple[ContextFragment, ...]]:
        """
        Goal block for a call whose other context is already labelled by `base_label` (the
        receipt passes, R-IF1): admit the current goal fragments through the assembler, render
        only those, and return `base_label` combined with their labels (unchanged when none is
        admitted), plus the admitted fragments. Pending confirmations are not rendered in these
        calls and add nothing.
        """
        frags = tuple(
            f
            for f in self.goals.context_fragments(
                stream_id, allowed_scopes=allowed_scopes, now=now
            )
            if f.kind == GOAL_FRAGMENT_KIND
        )
        goal_bundle, _ = assemble_context_bundle(
            purpose="goal_context",
            situation=situation,
            allowed_scopes=allowed_scopes,
            fragments=frags,
            allow_no_store=allow_no_store,
            now=now,
        )
        handle_map, goals_block, _ = self._render_goal_context(
            stream_id, bundle=goal_bundle, allowed_scopes=allowed_scopes, now=now
        )
        if not goal_bundle.fragments:
            return handle_map, goals_block, base_label, ()
        label = combine_labels(
            [base_label, *(f.label for f in goal_bundle.fragments)], retention_class="derived"
        )
        return handle_map, goals_block, label, goal_bundle.fragments

    @staticmethod
    def _goal_visible_to_audience(goal: GoalRecord, allowed_scopes: Sequence[str]) -> bool:
        """Return True iff EVERY visibility constraint of `goal` (and its label) fits `allowed_scopes`."""
        if not allowed_scopes:
            return False
        allowed_set = set(allowed_scopes)
        constraints = goal.visibility_constraints or (
            (goal.visibility_scope,) if goal.visibility_scope else ()
        )
        if not constraints or not all(
            bool(c) and c != FAIL_CLOSED_SCOPE and c in allowed_set for c in constraints
        ):
            return False
        return goal.label is None or label_permitted_for_audience(goal.label, allowed_scopes)

    async def _emit_ambiguous_confirmation_prompt(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        percept_label: InformationLabel,
    ) -> OutgoingAction | None:
        """
        Emit an ephemeral disambiguation prompt listing ONLY pending confirmations where
        `ident.person_id` is a required approver AND the parent goal's visibility constraints
        are permitted for `allowed_scopes` (HIGH-7). Never persists efference!
        """
        stream_confs = self.goals.pending_confirmations_for_stream(
            percept.stream_id, now=percept.timestamp
        )
        visible_confs = []
        prompt_source_ids: list[str] = [source_event_id]
        for c in stream_confs:
            if ident.person_id is None or ident.person_id not in c.required_approver_ids:
                continue
            parent_goal = self.goals.get_goal(c.goal_id) or await self.store.get_goal(c.goal_id)
            if parent_goal is None or not self._goal_visible_to_audience(
                parent_goal, allowed_scopes
            ):
                continue
            visible_confs.append(c)
            conf_src = self.goals.source_event_for_confirmation(c.confirmation_id)
            if conf_src:
                prompt_source_ids.append(conf_src)
            prompt_source_ids.extend(self.goals.source_events_for_goal(c.goal_id))

        dedup_sources = list(dict.fromkeys(s for s in prompt_source_ids if s))
        if visible_confs:
            listed = "; ".join(c.action_summary for c in visible_confs)
            prompt_text = (
                "Multiple confirmations are pending in this stream—please specify which "
                f"action you are approving ({listed})."
            )
            prompt_goal_id = visible_confs[0].goal_id
        else:
            prompt_text = (
                "You have multiple pending confirmations; please specify which one you mean."
            )
            prompt_goal_id = uuid4()

        prompt_label = percept_label.model_copy(
            update={
                "capture_policy": CapturePolicy.NO_STORE,
                "retention_class": "derived",
                "source_ids": tuple(dedup_sources),
            }
        )
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=prompt_goal_id,
            target_stream_id=percept.stream_id,
            text=prompt_text,
            source_event_ids=dedup_sources,
            visibility_scope=vis_scope,
            persist_efference=False,
            label=prompt_label,
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=allowed_scopes,
            now=percept.timestamp,
        )

    async def _handle_cancel_shortcut(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        goal_ids: tuple[UUID, ...],
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        percept_label: InformationLabel,
        persist_efference: bool = True,
    ) -> OutgoingAction | None:
        # Snapshot goals & lineage BEFORE cancellation so permitted summaries preserve P4 erasure
        # while non-permitted goals (e.g. private:alice after guest join) NEVER declassify (CRITICAL-3)!
        pre_cancel_goals: dict[UUID, GoalRecord] = {}
        pre_cancel_sources: dict[UUID, list[str]] = {}
        for gid in goal_ids:
            existing_g = self.goals.get_goal(gid) or await self.store.get_goal(gid)
            if existing_g is not None:
                pre_cancel_goals[gid] = existing_g
            g_sources: list[str] = []
            g_sources.extend(self.goals.source_events_for_goal(gid))
            g_sources.extend(await self.store.list_parent_events_for_node(str(gid)))
            g_sources.append(str(gid))
            pre_cancel_sources[gid] = g_sources

        for gid in goal_ids:
            self._abort_goal_turns(gid)
        cancelled = await self.goals.cancel_goals(
            goal_ids, actions=self.actions, now=percept.timestamp
        )
        for gid in goal_ids:
            self._abort_goal_turns(gid)
            await self.workers.cancel_goal_jobs(gid)
            self._goal_handoff_confidence.pop(gid, None)

        # If speaker spoke in a PRIVATE_ONLY room where vis_scope is private:<speaker>, route ack to DM
        target_stream = percept.stream_id
        target_sit = sit
        target_allowed_scopes = allowed_scopes
        if (
            vis_scope.startswith("private:")
            and vis_scope not in allowed_scopes
            and ident.person_id is not None
            and vis_scope == f"private:{ident.person_id}"
        ):
            target_stream = f"dm:{ident.person_id}"
            target_sit = self._ensure_private_dm_situation(target_stream, ident.person_id)
            target_allowed_scopes = await self._allowed_scopes_for_stream(target_sit)

        cancel_source_ids: list[str] = [source_event_id]
        cancel_labels: list[InformationLabel] = [percept_label]
        notes: list[str] = []
        for g in cancelled:
            ref_g = pre_cancel_goals.get(g.goal_id, g)
            if not self._goal_visible_to_audience(ref_g, target_allowed_scopes):
                # CRITICAL-3: Withhold private/restricted goal summary & action details from shared stream!
                continue
            if ref_g.label is not None:
                cancel_labels.append(ref_g.label)
            cancel_source_ids.extend(pre_cancel_sources.get(g.goal_id, ()))
            acts = await self.actions.list_for_goal(g.goal_id)
            done = [a for a in acts if a.state == ActionState.SUCCEEDED]
            in_prog = [a for a in acts if a.state == ActionState.EXECUTING]
            unknown = [a for a in acts if a.state == ActionState.OUTCOME_UNKNOWN]
            if done:
                names = ", ".join(a.tool_name for a in done)
                notes.append(f"Already executed on '{g.summary}': {names}.")
            if in_prog:
                names = ", ".join(a.tool_name for a in in_prog)
                notes.append(f"Still in progress on '{g.summary}': {names} (outcome uncertain).")
            if unknown:
                names = ", ".join(a.tool_name for a in unknown)
                notes.append(f"Outcome uncertain on '{g.summary}': {names}.")
        msg = f"Cancelled {len(cancelled)} goal(s)."
        if notes:
            msg += " " + " ".join(notes)

        dedup_sources = list(dict.fromkeys(s for s in cancel_source_ids if s))
        combined_cancel_label = combine_labels(cancel_labels, retention_class="derived")
        combined_cancel_label = combined_cancel_label.model_copy(
            update={"source_ids": tuple(dict.fromkeys([*combined_cancel_label.source_ids, *dedup_sources]))}
        )
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=goal_ids[0],
            target_stream_id=target_stream,
            text=msg,
            source_event_ids=dedup_sources,
            visibility_scope=vis_scope,
            persist_efference=(persist_efference and label_permits_persistence(combined_cancel_label)),
            label=combined_cancel_label,
            expected_audience_revision=target_sit.audience_revision,
            retention_expires_at=combined_cancel_label.content_expires_at,
            allowed_scopes=target_allowed_scopes,
            now=percept.timestamp,
        )

    async def _handle_confirmation_shortcut(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        confirmation_id: UUID,
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        percept_label: InformationLabel,
        persist_efference: bool = True,
    ) -> OutgoingAction | None:
        # P6-CRIT-1: Verify parent goal visibility against current stream audience BEFORE
        # approving/executing, AND combine parent goal label into the confirmation receipt!
        pending_conf = self.goals.get_confirmation(confirmation_id)
        parent_goal: GoalRecord | None = None
        if pending_conf is not None:
            parent_goal = (
                self.goals.get_goal(pending_conf.goal_id)
                if self.goals.is_ephemeral(pending_conf.goal_id)
                else await self.goals.refresh_goal_from_store(pending_conf.goal_id)
            )
            if parent_goal is None or not self._goal_visible_to_audience(
                parent_goal, allowed_scopes
            ):
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=(
                        "That confirmation cannot be approved in the current stream audience; "
                        "please confirm in an authorized private context."
                    ),
                    source_event_ids=[source_event_id],
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=percept_label,
                    expected_audience_revision=sit.audience_revision,
                    allowed_scopes=allowed_scopes,
                    now=percept.timestamp,
                )

        outcome = await self.mcp.execute_approved_confirmation(
            confirmation_id,
            approver_person_id=ident.person_id,
            approver_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            approver_confidence=ident.identity_confidence,
            approver_permission=ident.permission_tier,
            allowed_scopes=allowed_scopes,
            expected_audience_revision=sit.audience_revision,
            effective_label=percept_label,
            bus=self.bus,
            now=percept.timestamp,
        )
        if outcome is None:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text="That confirmation is no longer valid or you aren't verified as an approver.",
                source_event_ids=[source_event_id],
                visibility_scope=vis_scope,
                persist_efference=False,
                label=percept_label,
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=allowed_scopes,
                now=percept.timestamp,
            )
        if outcome.action.state == ActionState.SUCCEEDED:
            text = f"Confirmed and completed: {outcome.action.tool_name} ({outcome.action.receipt_summary})."
            if not self.goals.has_open_confirmations(outcome.action.goal_id, now=percept.timestamp):
                await self._update_goal_status(outcome.action.goal_id, "completed")
        elif outcome.action.state == ActionState.OUTCOME_UNKNOWN:
            rec = (
                f" Reconciled state: {outcome.reconciled_entity.state}."
                if outcome.reconciled_entity
                else ""
            )
            text = f"Confirmed, but {outcome.action.tool_name} timed out (outcome unknown).{rec}"
        else:
            text = f"Confirmed, but {outcome.action.tool_name} failed: {outcome.action.receipt_summary}."

        conf_sources = list(dict.fromkeys([*outcome.source_event_ids, source_event_id]))
        label_inputs: list[InformationLabel] = [percept_label]
        if parent_goal is not None:
            if parent_goal.label is not None:
                label_inputs.append(parent_goal.label)
            else:
                # C3: an unclassifiable (legacy) parent goal counts as tainted, never clean.
                label_inputs.append(
                    unclassified_goal_label(
                        parent_goal, source_ids=tuple(outcome.source_event_ids)
                    )
                )
        conf_label = combine_labels(label_inputs, retention_class="derived").model_copy(
            update={"source_ids": tuple(conf_sources)}
        )
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=outcome.action.goal_id,
            target_stream_id=percept.stream_id,
            text=text,
            action_ids=(outcome.action.action_id,),
            source_event_ids=conf_sources,
            visibility_scope=vis_scope,
            persist_efference=(persist_efference and label_permits_persistence(conf_label)),
            label=conf_label,
            expected_audience_revision=sit.audience_revision,
            retention_expires_at=conf_label.content_expires_at,
            allowed_scopes=allowed_scopes,
            now=percept.timestamp,
        )

    async def _apply_cancel_handles(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        ident: ResolvedIdentity,
    ) -> None:
        """Apply speaker-authorized goal cancellations with ActionLedger cleanup."""
        is_verified_owner = (
            ident.permission_tier == PermissionTier.OWNER and ident.identity_confidence >= 0.90
        )
        cancel_handles = getattr(out, "cancel_goal_handles", ())
        if cancel_handles and ident.identity_confidence >= 0.80:
            allowed_cancel_ids: list[UUID] = []
            for h in cancel_handles:
                gid = handle_map.get(h)
                if gid is None:
                    continue
                g = self.goals.get_goal(gid)
                if g is not None and (is_verified_owner or g.owner_person_id == ident.person_id):
                    allowed_cancel_ids.append(gid)
            if allowed_cancel_ids:
                for gid in allowed_cancel_ids:
                    self._abort_goal_turns(gid)
                await self.goals.cancel_goals(tuple(allowed_cancel_ids), actions=self.actions)
                for gid in allowed_cancel_ids:
                    self._abort_goal_turns(gid)
                    await self.workers.cancel_goal_jobs(gid)
                    self._goal_handoff_confidence.pop(gid, None)

    async def _apply_goal_ops(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        stream_id: str,
        output_sit: SituationalState,
        ident: ResolvedIdentity,
        vis_scope: str,
        source_event_id: str,
        commitment_parent_ids: tuple[str, ...],
        commitment_label: InformationLabel,
        context_tainted: bool,
        default_summary: str,
        ephemeral: bool,
        existing_goal: GoalRecord | None = None,
        now: datetime | None = None,
        summary: str | None = None,
    ) -> tuple[GoalRecord | None, bool]:
        """
        Apply Executive goal operations with strict speaker ownership, restricted commitment
        lineage (CRITICAL-1 / P3), monotonic label narrowing (H4), CAS grant freezing (M5),
        and fence checks.
        """
        await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)

        goal_op = getattr(out, "goal_op", "none")
        target_handle = getattr(out, "target_goal_handle", None)
        goal: GoalRecord | None = existing_goal
        created_here = False
        if goal_op == "continue" and target_handle in handle_map:
            target_gid = handle_map[target_handle]
            if self.privacy.any_parent_fenced([str(target_gid)]):
                return None, False
            candidate = self.goals.get_goal(target_gid)
            if candidate is not None and not self.goals.is_ephemeral(target_gid):
                candidate = await self.goals.refresh_goal_from_store(target_gid)
            if candidate is None or candidate.status not in ACTIVE_GOAL_STATUSES:
                return None, False
            if (
                ident.person_id is not None
                and candidate.owner_person_id == ident.person_id
            ):
                narrowed = await self.goals.narrow_goal_label(
                    candidate.goal_id,
                    commitment_label,
                    ephemeral=ephemeral,
                    now=now,
                )
                if narrowed is None:
                    return None, False
                goal = narrowed
                goal_is_ephemeral = ephemeral or self.goals.is_ephemeral(goal.goal_id)
                await self.goals.link_goal_source_event(
                    goal.goal_id,
                    source_event_id,
                    ephemeral=goal_is_ephemeral,
                    now=now,
                )
                for rec_id in commitment_parent_ids:
                    await self.goals.link_goal_source_event(
                        goal.goal_id,
                        rec_id,
                        ephemeral=goal_is_ephemeral,
                        now=now,
                    )
        elif goal is not None:
            narrowed = await self.goals.narrow_goal_label(
                goal.goal_id,
                commitment_label,
                ephemeral=ephemeral,
                now=now,
            )
            if narrowed is None:
                return None, False
            goal = narrowed
            goal_is_ephemeral = ephemeral or self.goals.is_ephemeral(goal.goal_id)
            for rec_id in commitment_parent_ids:
                await self.goals.link_goal_source_event(
                    goal.goal_id,
                    rec_id,
                    ephemeral=goal_is_ephemeral,
                    now=now,
                )

        if goal is None:
            summary = (
                summary or getattr(out, "goal_summary", None) or default_summary or "Interaction"
            )
            # H1-P3 remediation 1: ownership needs the verified identity floor (>= 0.80,
            # ARCHITECTURE.md §6.3/§6.4). An unverified claim must not make a goal owned, and so
            # protected from retention, by the person it names.
            verified_owner = (
                ident.person_id if ident.identity_confidence >= 0.80 else None
            )
            goal = await self.goals.create_goal(
                stream_id=stream_id,
                owner_person_id=verified_owner,
                visibility_scope=vis_scope,
                visibility_constraints=commitment_label.visibility_constraints,
                audience_revision=output_sit.audience_revision,
                label=commitment_label,
                summary=summary,
                source_event_id=source_event_id,
                extra_parent_event_ids=commitment_parent_ids,
                ephemeral=ephemeral,
                now=now,
            )
            if self.goals.get_goal(goal.goal_id) is None:
                return None, False
            created_here = True

        proposed_pre = getattr(out, "proposed_preapproved_actions", ())
        goal_is_ephemeral = ephemeral or self.goals.is_ephemeral(goal.goal_id)
        effective_goal_tainted = (
            context_tainted
            or commitment_label.context_tainted
            or goal_label_or_floor(goal).context_tainted
        )
        if (
            proposed_pre
            and not goal_is_ephemeral
            and label_permits_persistence(commitment_label)
            and (goal.label is None or label_permits_persistence(goal.label))
        ):
            updated = await self.goals.freeze_preapproved_actions(
                goal.goal_id,
                proposed_pre,
                speaker_person_id=ident.person_id,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                context_tainted=effective_goal_tainted,
                policy=self.policy,
                reminder_owner_lookup=self.personal_mcp.get_reminder_owner,
                now=now,
            )
            if updated is None:
                return None, created_here
            goal = updated
        return goal, created_here

    @staticmethod
    def _visibility_scope_for(sit: SituationalState, ident: ResolvedIdentity) -> str:
        return visibility_scope_for_capture(
            situation=sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            effective_capture=sit.capture_policy,
        )

    @staticmethod
    def _extract_streamable_reply(out: object) -> str | None:
        if isinstance(out, (RespondOutput, ClarifyOutput, AckAndWorkOutput, AskConfirmOutput)):
            return out.streamable_reply
        return None

    @staticmethod
    def _fallback_receipt_summary(outcomes: Sequence[ToolExecutionOutcome]) -> str:
        return build_receipt_grounded_fallback(outcomes)
