"""
Foreground perception (Phase 2 refactor C9; plan §3.2).

- `admit`: verified stream admission before any capture, Stage 0 shortcut or context access;
  then the effective capture policy, the percept's label and visibility scope, the allowed
  audience scopes, and the audience-filtered rolling window (CRITICAL-2, HIGH-5, P1, ADD-2).
- `capture`: the working-memory turn (deferred for a forget candidate), the STM row when
  permitted, and the Stage 0 trace (MEDIUM-1).
- `run`: foreground phase 1. Stage 1 / Stage 2 on Slot 0, watch matching, the ephemeral forget
  route, Stage 2 traces, the N-gate, the private watch lane and the public re-parse; the turn
  continues to the Executive with a `PerceptionResult`.

Perception never authorizes a write tool. Forget requests go to the forget flow passed in at
construction.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Literal

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import AppConfig
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.memory.consolidator import ConsolidationDaemon
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.perception.full_parser import (
    STAGE2_SUFFIX_INSTRUCTION,
    FullParser,
    build_public_stage2_messages,
    build_stage2_messages,
)
from cat_ai.perception.identity import AUDIO_CHANNEL, IdentityResolver
from cat_ai.perception.micro_gate import (
    MicroGate,
    build_stage1_messages,
    detect_matched_watch_items,
)
from cat_ai.perception.pre_gate import PreGateOutcome, evaluate_pre_gate
from cat_ai.runtime.inference_queue import (
    PRIORITY_PERCEPTION,
    CacheEligibilityIdentity,
    InferenceQueue,
    InferenceQueueError,
    ReservationAbortedError,
    estimate_prompt_tokens,
)
from cat_ai.runtime.private_watch_lane import PrivateWatchLane
from cat_ai.runtime.turn_types import AdmittedPercept, CapturedTurn, PerceptionResult, TurnContext
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextFragment,
    InformationLabel,
    Modality,
    PermissionTier,
    ProvenanceLevel,
)
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.perception import FullParseLLMOutput, IntentType, Percept
from cat_ai.schemas.state import AttentionAgenda, WatchItem
from cat_ai.security.context_assembler import assemble_context_bundle, label_permits_persistence
from cat_ai.security.policy import is_sender_admitted_for_turn, visibility_scope_for_capture
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager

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


def is_forget_candidate(text: str) -> bool:
    """Return True if `text` is a deterministic forget/erase command candidate (HIGH-2)."""
    return bool(text and _FORGET_CANDIDATE_RE.search(text))


class PerceptionTurn:
    """Admission, capture and Stage 1 / Stage 2 perception for the foreground turn."""

    def __init__(
        self,
        *,
        config: AppConfig,
        consolidator: ConsolidationDaemon,
        world_state: WorldStateManager,
        identity: IdentityResolver,
        store: SqliteCognitiveStore,
        goals: GoalManager,
        actions: ActionLedger,
        bus: EventBus,
        privacy: PrivacyManager,
        agenda: AttentionAgendaManager,
        inference_queue: InferenceQueue,
        micro_gate: MicroGate,
        full_parser: FullParser,
        watch_lane: PrivateWatchLane,
        last_event_by_stream: dict[str, list[str]],
        untrusted_retention_days: int,
        allowed_scopes_for_stream: Callable[..., Awaitable[tuple[str, ...]]],
        handle_forget_request: Callable[..., Awaitable[OutgoingAction | None]],
    ) -> None:
        self.config = config
        self.consolidator = consolidator
        self.world_state = world_state
        self.identity = identity
        self.store = store
        self.goals = goals
        self.actions = actions
        self.bus = bus
        self.privacy = privacy
        self.agenda = agenda
        self.inference_queue = inference_queue
        self.micro_gate = micro_gate
        self.full_parser = full_parser
        self._watch_lane = watch_lane
        # Shared with the engine (`forget_last_in_stream` and RAM eviction).
        self._last_event_by_stream = last_event_by_stream
        self._untrusted_retention_days = untrusted_retention_days
        self._allowed_scopes_for_stream = allowed_scopes_for_stream
        self._handle_forget_request = handle_forget_request

    async def admit(self, percept: Percept) -> AdmittedPercept | None:
        """
        Resolve the speaker and admit the sender for this stream; `None` quarantines the
        percept with no capture, RAM change or reply. Otherwise build the percept's capture
        policy, label, fragment and the audience-filtered window.
        """
        self.consolidator.notify_live_activity()
        sit = self.world_state.get_situation(percept.stream_id)
        await self.world_state.persist_situation(percept.stream_id)
        ident = await self.identity.resolve(
            percept.source,
            audience_mode=sit.audience_mode,
            modality=percept.modality,
            percept_id=percept.percept_id,
        )
        event_id = str(percept.percept_id)

        # 1. Verified Stream Admission BEFORE any capture, Stage 0 shortcut, or context access (CRITICAL-2, HIGH-5, P1)
        sender_admitted = is_sender_admitted_for_turn(sit, ident)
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

        # 2. Effective CapturePolicy & Visibility Scope (M7 >= 0.80 floor, unknown_bystander NO_STORE,
        #    A-C1 attribution vs authentication, A-C2 physical room NO_STORE & public-only default)
        is_audio_channel = (
            percept.modality == Modality.AUDIO or percept.source.channel == AUDIO_CHANNEL
        )
        is_physical_audio = is_audio_channel or sit.physical_audience_unverified
        effective_capture = sit.capture_policy
        if (
            is_physical_audio
            and not self.config.audio.room_policy.allow_ambient_persistence
            and self.config.audio.room_policy.default_capture_policy == CapturePolicy.NO_STORE
        ):
            effective_capture = CapturePolicy.NO_STORE
        if (
            ident.permission_tier == PermissionTier.UNTRUSTED
            and sit.audience_mode == "partial_unknown"
            and self.config.security.default_capture_policy.get("unknown_bystander")
            == CapturePolicy.NO_STORE
        ):
            effective_capture = CapturePolicy.NO_STORE
        is_ephemeral = effective_capture == CapturePolicy.NO_STORE

        # Always-ephemeral pre-capture holding for forget command candidates (HIGH-2, P4)
        forget_candidate = is_forget_candidate(percept.content)

        # Snapshot prior turns & allowed audience scopes BEFORE building the percept's label
        recent_before_raw = self.world_state.get_recent_turns(
            percept.stream_id, limit=8, now=percept.timestamp
        )
        allowed_scopes = await self._allowed_scopes_for_stream(
            sit,
            current_speaker_id=ident.person_id,
            current_speaker_tier=ident.permission_tier,
            current_speaker_confidence=ident.identity_confidence,
            current_speaker_identity_basis=ident.identity_basis,
            recent_turns=recent_before_raw,
        )
        # Defense-in-depth (A-C2): audio turns NEVER expose household or private:* scopes even if
        # a caller forgot to flag `physical_audience_unverified=True` on the stream.
        if is_audio_channel and self.config.audio.room_policy.physical_audience_unverified:
            allowed_scopes = tuple(
                s for s in allowed_scopes if s != "household" and not s.startswith("private:")
            ) or (f"stream:{sit.stream_id}", "public")

        vis_scope = visibility_scope_for_capture(
            situation=sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            effective_capture=effective_capture,
            identity_basis=ident.identity_basis,
        )
        if (
            is_audio_channel
            and self.config.audio.room_policy.physical_audience_unverified
            and (vis_scope == "household" or vis_scope.startswith("private:"))
        ):
            vis_scope = f"stream:{sit.stream_id}"
        # If a guest/untrusted speaker is present in a partial_unknown room ("household" withheld
        # from current audience), an utterance spoken aloud in that room right now gets stream scope
        # (unless PRIVATE_ONLY, which stays strictly private:<speaker> and redirects to DM).
        if (
            vis_scope == "household"
            and sit.audience_mode == "partial_unknown"
            and "household" not in allowed_scopes
        ):
            vis_scope = f"stream:{sit.stream_id}"

        is_authenticated_trusted = (
            ident.identity_basis == "authenticated"
            and ident.permission_tier in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
            and ident.identity_confidence >= 0.80
        )
        provenance: ProvenanceLevel = (
            "user_stated" if is_authenticated_trusted else "external_untrusted"
        )
        # H2 / Decision 1 / A-C1: Low-confidence (< 0.80) OR non-authenticated (voice-only) turns
        # NEVER receive indefinite/extended STM retention — bound strictly to UNTRUSTED tier (<= 1d).
        effective_retention_tier = (
            PermissionTier.UNTRUSTED
            if (
                ident.identity_basis != "authenticated"
                or ident.identity_confidence < 0.80
                or ident.permission_tier == PermissionTier.UNTRUSTED
            )
            else ident.permission_tier
        )
        ret_days = self.config.security.retention_days.get(effective_retention_tier)
        if effective_retention_tier == PermissionTier.UNTRUSTED and ret_days is None:
            ret_days = self._untrusted_retention_days
        ret_exp = percept.timestamp + timedelta(days=ret_days) if ret_days is not None else None
        percept_tainted = (
            provenance == "external_untrusted"
            or ident.identity_basis != "authenticated"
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
        return AdmittedPercept(
            percept=percept,
            sit=sit,
            ident=ident,
            event_id=event_id,
            effective_capture=effective_capture,
            is_ephemeral=is_ephemeral,
            forget_candidate=forget_candidate,
            recent_before_raw=recent_before_raw,
            allowed_scopes=allowed_scopes,
            vis_scope=vis_scope,
            provenance=provenance,
            retention_expires_at=ret_exp,
            percept_tainted=percept_tainted,
            percept_label=percept_label,
            percept_fragment=percept_fragment,
            recent_admitted=recent_admitted,
            history_for_context=history_for_context,
            window_event_ids_for_context=window_event_ids_for_context,
            window_fragments=window_fragments,
        )

    async def capture(self, adm: AdmittedPercept, pre: PreGateOutcome) -> CapturedTurn:
        """
        Record the turn in working memory and STM when permitted, and write the Stage 0 trace.
        A forget candidate is held: perception records it once Stage 2 rules out a forget
        request, through the returned `persist_stm` (MEDIUM-1).
        """
        percept, ident, event_id = adm.percept, adm.ident, adm.event_id
        vis_scope, provenance, ret_exp = adm.vis_scope, adm.provenance, adm.retention_expires_at
        percept_tainted, percept_label = adm.percept_tainted, adm.percept_label
        effective_capture, is_ephemeral = adm.effective_capture, adm.is_ephemeral
        forget_candidate = adm.forget_candidate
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
            identity_basis=ident.identity_basis,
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
        return CapturedTurn(
            window_turn=current_window_turn,
            persisted_to_stm=persisted_to_stm,
            persist_stm=_persist_stm_if_permitted,
        )

    async def run(self, ctx: TurnContext) -> PerceptionResult | OutgoingAction | None:
        """
        Foreground phase 1, perception: Stage 1 / Stage 2 on Slot 0, watch matching, the
        ephemeral forget route, Stage 2 traces, the N-gate, private watch lanes and the public
        re-parse. Returns the turn's result when the turn ends here.
        """
        # Stage 1 & Stage 2 on Pinned Slot 0 via InferenceQueue (A1 private watch lane, A4 prefix reservation)
        active_agenda = self.agenda.eligible_agenda(
            situation=ctx.sit,
            allowed_scopes=ctx.allowed_scopes,
            now=ctx.percept.timestamp,
        )
        # CRITICAL-2: On PRIVATE_ONLY / private:<speaker> turns, NEVER allow another person's
        # watch item to observe or match this speaker's private utterance!
        if ctx.vis_scope.startswith("private:") or any(
            sc.startswith("private:") for sc in ctx.percept_label.visibility_constraints
        ):
            active_agenda = AttentionAgenda(
                items=tuple(
                    w
                    for w in active_agenda.items
                    if ctx.ident.person_id is not None and w.owner_person_id == ctx.ident.person_id
                ),
                updated_at=active_agenda.updated_at,
            )
        private_agenda_present = ctx.sit.audience_mode != "private_dm" and any(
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
        # P4I-1: every watch rendered into the Stage 1/2 prompts is context a parse may
        # paraphrase. Traces exposing them are linked to each watch, its request and its goal.
        # A watch is itself linked to every source its label records (P4G-1), so forgetting
        # a recalled fact behind it reaches the trace through the watch.
        agenda_lineage_ids = list(
            dict.fromkeys(
                sid
                for w in active_agenda.items
                for sid in (
                    str(w.watch_id),
                    str(w.source_event_id) if w.source_event_id is not None else "",
                    str(w.source_goal_id) if w.source_goal_id is not None else "",
                )
                if sid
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
            situation=ctx.sit,
            allowed_scopes=tuple(dict.fromkeys([*ctx.allowed_scopes, ctx.vis_scope])),
            fragments=[ctx.percept_fragment, *ctx.window_fragments],
            allow_no_store=True,
            now=ctx.percept.timestamp,
        )
        perception_trace_capture = (
            CapturePolicy.NO_STORE
            if (
                ctx.is_ephemeral
                or ctx.forget_candidate
                or private_agenda_present
                or not label_permits_persistence(stage0_bundle_preview.effective_label)
            )
            else ctx.effective_capture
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
        if self.inference_queue.scheduler_mode == "dynamic_pooled":
            if ctx.pre.route == "stage1_micro_gate":
                # Keep ambient Stage 1 compact inside the verified 2,560-token reserve floor (`P2-C3`).
                compact_cap = max(
                    min(
                        profile.server.scheduler.perception_reserve_tokens
                        if profile.server is not None
                        else 2560,
                        self.inference_queue.per_slot_limit,
                    )
                    - slot0_role.max_tokens
                    - 250,
                    512,
                )
                slot0_max_prompt_tokens = min(slot0_queue_max_prompt, compact_cap)
            else:
                plan_p = self.inference_queue.plan_input_budget(
                    priority=PRIORITY_PERCEPTION,
                    role=slot0_role,
                    template_overhead=128,
                )
                slot0_max_prompt_tokens = min(
                    slot0_queue_max_prompt,
                    max(plan_p.recommended_input_tokens, plan_p.min_input_tokens),
                )
        else:
            slot0_max_prompt_tokens = (
                min(slot0_queue_max_prompt, role_input_budget)
                if role_input_budget is not None
                else slot0_queue_max_prompt
            )
        slot0_client = self.full_parser.client
        in_active_latch_for_slot0 = (
            True if ctx.pre.route != "stage1_micro_gate" else ctx.pre.addressed_to_ai
        )
        base_stage1_empty = build_stage1_messages(
            agenda=active_agenda,
            recent_history=(),
            latest_line=f"{ctx.ident.display_name}: ",
            floor_holder=ctx.sit.floor_holder_person_id,
            in_active_latch=in_active_latch_for_slot0,
        )
        slot0_fixed_chars = (
            sum(len(m["content"]) for m in base_stage1_empty) + len(STAGE2_SUFFIX_INSTRUCTION) + 64
        )

        def _build_slot0_inputs(
            prompt_token_budget: int,
        ) -> tuple[str, Percept, tuple[str, ...], list[dict[str, str]]]:
            max_chars = max(int(prompt_token_budget * 2.8) - 128, 256)
            avail_chars = max(max_chars - slot0_fixed_chars, 96)
            content = slot0_role.truncate_to_input_budget(
                ctx.percept.content, server=profile.server
            )
            latest_cap = max(int(avail_chars * 0.75), 64)
            if len(content) > latest_cap:
                content = content[:latest_cap] + "\n...[truncated to Slot 0 budget]"
            percept_copy = (
                ctx.percept.model_copy(update={"content": content})
                if content != ctx.percept.content
                else ctx.percept
            )
            rem_hist_chars = max(avail_chars - len(content), 0)
            trimmed_hist_rev: list[str] = []
            used_hist_chars = 0
            for h_line in reversed(ctx.history_for_context):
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
            history = tuple(reversed(trimmed_hist_rev))
            # Build worst-case Stage 2 preview messages so KV admission covers BOTH Stage 1 and
            # Stage 2 suffix extension executed inside the same Slot 0 reservation (AUD-03).
            if ctx.pre.route != "stage1_micro_gate" and private_agenda_present:
                preview_msgs = build_public_stage2_messages(
                    agenda=active_agenda,
                    recent_history=history,
                    latest_line=f"{ctx.ident.display_name}: {content}",
                    floor_holder=ctx.sit.floor_holder_person_id,
                    in_active_latch=True,
                    allowed_scopes=ctx.allowed_scopes,
                    include_private_watches=False,
                )
            else:
                s1_preview = build_stage1_messages(
                    agenda=active_agenda,
                    recent_history=history,
                    latest_line=f"{ctx.ident.display_name}: {content}",
                    floor_holder=ctx.sit.floor_holder_person_id,
                    in_active_latch=in_active_latch_for_slot0,
                )
                preview_msgs = build_stage2_messages(s1_preview, include_private_watches=True)
            return content, percept_copy, history, preview_msgs

        async def _count_slot0_tokens(
            msgs: list[dict[str, str]],
            *,
            abort_ev: asyncio.Event | None = None,
        ) -> int | None:
            if slot0_client.is_mock_transport:
                total_chars = sum(len(m["content"]) for m in msgs)
                return estimate_prompt_tokens(total_chars) + len(msgs) * 12
            try:
                exact_toks, _ = await slot0_client.count_rendered_tokens_strict(
                    messages=msgs,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    reasoning_effort=slot0_role.reasoning_effort,
                    abort_event=abort_ev or ctx.turn_abort,
                    timeout_sec=slot0_role.timeout_sec,
                )
                return max(exact_toks, 1)
            except Exception as exc:  # noqa: BLE001 - fail-closed on live tokenization outage
                logger.warning("Slot 0 live tokenization unavailable (%s); degrading cleanly.", exc)
                return None

        slot0_content, slot0_percept, slot0_history, slot0_preview_msgs = _build_slot0_inputs(
            slot0_max_prompt_tokens
        )
        counted_slot0 = await _count_slot0_tokens(slot0_preview_msgs)
        if counted_slot0 is None:
            return None
        if counted_slot0 > slot0_max_prompt_tokens:
            scale = max(slot0_max_prompt_tokens / max(counted_slot0, 1), 0.25)
            shrunk_cap = max(int(slot0_max_prompt_tokens * scale * 0.90), 256)
            slot0_content, slot0_percept, slot0_history, slot0_preview_msgs = _build_slot0_inputs(
                shrunk_cap
            )
            counted_slot0 = await _count_slot0_tokens(slot0_preview_msgs)
            if counted_slot0 is None:
                return None
            if counted_slot0 > slot0_max_prompt_tokens and not slot0_client.is_mock_transport:
                logger.warning(
                    "Slot 0 rendered prompt (%d tokens) exceeds budget (%d); degrading cleanly.",
                    counted_slot0,
                    slot0_max_prompt_tokens,
                )
                return None
        slot0_prompt_tokens = min(max(counted_slot0, 1), slot0_max_prompt_tokens)
        slot0_prefix_key = f"slot0:{ctx.percept.stream_id}:rev{ctx.sit.audience_revision}:priv={int(private_agenda_present)}"
        perception_wipe_kv = (
            private_agenda_present
            or ctx.is_ephemeral
            or ctx.forget_candidate
            or not label_permits_persistence(stage0_bundle_preview.effective_label)
        )
        perception_deps = list(
            dict.fromkeys(
                [
                    ctx.event_id,
                    *ctx.window_event_ids_for_context,
                    *private_agenda_src_ids,
                    *agenda_lineage_ids,
                ]
            )
        )
        perception_stamp = self.inference_queue.stamp_context(
            stream_id=ctx.percept.stream_id,
            audience_revision=ctx.sit.audience_revision,
            capture_policy=perception_trace_capture.value,
            allowed_scopes=ctx.allowed_scopes,
            source_dependency_ids=perception_deps,
            content_expires_at=stage0_bundle_preview.effective_label.content_expires_at,
            assembled_at_utc=ctx.percept.timestamp,
        )
        perception_validator = self.inference_queue.build_context_validator(
            perception_stamp,
            is_fenced=self.privacy.any_parent_fenced,
            current_audience_revision=self.world_state.get_audience_revision,
            now_provider=lambda: ctx.percept.timestamp,
        )
        perception_cache_id = CacheEligibilityIdentity(
            stream_id=ctx.percept.stream_id,
            audience_revision=ctx.sit.audience_revision,
            allowed_scopes=tuple(sorted(set(ctx.allowed_scopes))),
            capture_policy=(
                CapturePolicy.NO_STORE.value if perception_wipe_kv else ctx.effective_capture.value
            ),
            invalidation_epoch=perception_stamp.birth_invalidation_epoch,
        )
        slot0_pinned = slot0_role.effective_pinned_slot(self.inference_queue.scheduler_mode)
        slot0_preferred = slot0_role.effective_preferred_slot
        slot0_fixed_min_tokens = estimate_prompt_tokens(slot0_fixed_chars + 160) + 24
        slot0_min_prompt: int | None = (
            min(max(slot0_role.min_input_tokens, slot0_fixed_min_tokens, 512), slot0_prompt_tokens)
            if self.inference_queue.scheduler_mode == "dynamic_pooled"
            and ctx.pre.route != "stage1_micro_gate"
            else None
        )
        used_perception_slot: int | None = None

        try:
            async with self.inference_queue.slot_session(
                id_slot=slot0_pinned,
                preferred_slot=slot0_preferred,
                priority=PRIORITY_PERCEPTION,
                prompt_tokens=slot0_prompt_tokens,
                min_prompt_tokens=slot0_min_prompt,
                output_tokens=slot0_role.max_tokens,
                thinking_tokens=0,
                template_overhead=128,
                prefix_key=slot0_prefix_key,
                abort_event=ctx.turn_abort,
                wipe_on_release=perception_wipe_kv,
                cache_identity=perception_cache_id,
                context_stamp=perception_stamp,
                validate_context=perception_validator,
                telemetry_persistable=(not perception_wipe_kv),
                requester=f"perception:{ctx.percept.stream_id}",
            ) as slot0_res:
                used_perception_slot = slot0_res.id_slot
                # AUD-03: Honor elastic post-grant prompt ceiling by trimming Stage 1/2 inputs
                # and strictly recounting before activating the reservation!
                if (
                    slot0_res.granted_prompt_tokens > 0
                    and slot0_res.granted_prompt_tokens < slot0_prompt_tokens
                ):
                    target_slot0_cap = slot0_res.granted_prompt_tokens
                    for _attempt in range(2):
                        (
                            slot0_content,
                            slot0_percept,
                            slot0_history,
                            slot0_preview_msgs,
                        ) = _build_slot0_inputs(target_slot0_cap)
                        recount = await _count_slot0_tokens(
                            slot0_preview_msgs, abort_ev=slot0_res.interrupt_event
                        )
                        if recount is None:
                            self.inference_queue.set_release_hint(
                                slot0_res, aborted=False, resident_tokens=0, wipe_on_release=True
                            )
                            return None
                        if recount <= slot0_res.granted_prompt_tokens:
                            slot0_prompt_tokens = recount
                            break
                        scale = max(slot0_res.granted_prompt_tokens / max(recount, 1), 0.25)
                        target_slot0_cap = max(int(target_slot0_cap * scale * 0.90), 256)
                    else:
                        if not slot0_client.is_mock_transport:
                            self.inference_queue.set_release_hint(
                                slot0_res, aborted=False, resident_tokens=0, wipe_on_release=True
                            )
                            return None

                # Checkpoint 3 (`P2-C4`): revalidate context pre-dispatch
                self.inference_queue.mark_reservation_active(slot0_res)

                stage1_occ: int | None = None
                stage2_occ: int | None = None
                stage2_transport_err = False
                if ctx.pre.route == "stage1_micro_gate":
                    gate_out = await self.micro_gate.evaluate(
                        percept=slot0_percept,
                        speaker_label=ctx.ident.display_name,
                        situation=ctx.sit,
                        recent_history=slot0_history,
                        agenda=active_agenda,
                        in_active_latch=ctx.pre.addressed_to_ai,
                        abort_event=slot0_res.abort_event,
                        id_slot=slot0_res.id_slot,
                    )
                    # REA-02: On Stage 1 HTTP/timeout error, force backend idle confirmation + wipe!
                    if gate_out.transport_error:
                        self.inference_queue.set_release_hint(
                            slot0_res, aborted=True, resident_tokens=0, wipe_on_release=True
                        )
                        return None
                    stage1_occ = self.inference_queue.report_completion_occupancy(
                        slot0_res, timings=gate_out.timings
                    )
                    if (
                        slot0_res.abort_event.is_set()
                        or self.privacy.any_parent_fenced([ctx.event_id])
                        or perception_validator() is not None
                    ):
                        self.inference_queue.set_release_hint(
                            slot0_res, aborted=True, resident_tokens=0, wipe_on_release=True
                        )
                        return None
                    stage1_msgs = gate_out.stage1_messages
                    matched_watches = list(
                        dict.fromkeys(
                            [
                                *gate_out.matched_watch_items,
                                *detect_matched_watch_items(ctx.percept, active_agenda),
                            ]
                        )
                    )
                    gate_decision = gate_out.result.decision
                    low_confidence_fallback = gate_out.result.low_confidence_fallback
                    await self.store.record_trace(
                        trace_id=ctx.percept.trace_id,
                        event_id=ctx.event_id,
                        context_event_ids=list(
                            dict.fromkeys(
                                [
                                    *ctx.window_event_ids_for_context,
                                    *private_agenda_src_ids,
                                    *agenda_lineage_ids,
                                ]
                            )
                        ),
                        stage="stage1_micro_gate",
                        payload=gate_out.result.model_dump(mode="json"),
                        capture_policy=perception_trace_capture,
                    )
                    if gate_decision == "S":
                        if not perception_wipe_kv and perception_validator() is None:
                            s1_resident = (
                                min(stage1_occ, slot0_res.reserved_tokens)
                                if stage1_occ is not None and stage1_occ > 0
                                else min(slot0_prompt_tokens + 1, slot0_res.reserved_tokens)
                            )
                            self.inference_queue.set_release_hint(
                                slot0_res,
                                aborted=False,
                                resident_tokens=s1_resident,
                                wipe_on_release=False,
                                cache_identity=perception_cache_id,
                            )
                        else:
                            self.inference_queue.set_release_hint(
                                slot0_res, aborted=False, resident_tokens=0, wipe_on_release=True
                            )
                        return None
                    # Checkpoint 4 (`P2-C4`): revalidate before Stage 2 suffix extension on SAME slot!
                    if perception_validator() is not None:
                        self.inference_queue.set_release_hint(
                            slot0_res, aborted=True, resident_tokens=0, wipe_on_release=True
                        )
                        return None
                    stage2_saw_private_watches = private_agenda_present
                    FullParser.clear_last_timings()
                    parsed = await self.full_parser.parse(
                        stage1_messages=stage1_msgs,
                        include_private_watches=True,
                        abort_event=slot0_res.abort_event,
                        id_slot=slot0_res.id_slot,
                    )
                    stage2_occ = self.inference_queue.report_completion_occupancy(
                        slot0_res, timings=FullParser.consume_last_timings()
                    )
                    stage2_transport_err = FullParser.consume_last_transport_error()
                else:
                    # Direct addressed turn: match private watch hints deterministically in code,
                    # and run Stage 2 via clean public parse (ZERO private watch text in prompt — M1!)
                    matched_watches = list(detect_matched_watch_items(ctx.percept, active_agenda))
                    FullParser.clear_last_timings()
                    if private_agenda_present:
                        stage2_saw_private_watches = False
                        parsed = await self.full_parser.parse_public(
                            agenda=active_agenda,
                            recent_history=slot0_history,
                            latest_line=f"{ctx.ident.display_name}: {slot0_content}",
                            floor_holder=ctx.sit.floor_holder_person_id,
                            in_active_latch=True,
                            allowed_scopes=ctx.allowed_scopes,
                            abort_event=slot0_res.abort_event,
                            id_slot=slot0_res.id_slot,
                        )
                    else:
                        stage1_msgs = build_stage1_messages(
                            agenda=active_agenda,
                            recent_history=slot0_history,
                            latest_line=f"{ctx.ident.display_name}: {slot0_content}",
                            floor_holder=ctx.sit.floor_holder_person_id,
                            in_active_latch=True,
                        )
                        parsed = await self.full_parser.parse(
                            stage1_messages=stage1_msgs,
                            include_private_watches=True,
                            abort_event=slot0_res.abort_event,
                            id_slot=slot0_res.id_slot,
                        )
                    stage2_occ = self.inference_queue.report_completion_occupancy(
                        slot0_res, timings=FullParser.consume_last_timings()
                    )
                    stage2_transport_err = FullParser.consume_last_transport_error()

                if (
                    slot0_res.abort_event.is_set()
                    or self.privacy.any_parent_fenced([ctx.event_id])
                    or perception_validator() is not None
                ):
                    self.inference_queue.set_release_hint(
                        slot0_res, aborted=True, resident_tokens=0, wipe_on_release=True
                    )
                    return None
                if stage2_transport_err:
                    # REA-02: Stage 2 timed out / failed transport; confirm idle + wipe/quarantine
                    # while still allowing fallback parse downstream.
                    self.inference_queue.set_release_hint(
                        slot0_res, aborted=True, resident_tokens=0, wipe_on_release=True
                    )
                elif not perception_wipe_kv:
                    reported_occ = (
                        stage2_occ if (stage2_occ is not None and stage2_occ > 0) else stage1_occ
                    )
                    s2_resident = (
                        min(reported_occ, slot0_res.reserved_tokens)
                        if reported_occ is not None and reported_occ > 0
                        else slot0_res.reserved_tokens
                    )
                    self.inference_queue.set_release_hint(
                        slot0_res,
                        aborted=False,
                        resident_tokens=s2_resident,
                        wipe_on_release=False,
                        cache_identity=perception_cache_id,
                    )
                else:
                    self.inference_queue.set_release_hint(
                        slot0_res, aborted=False, resident_tokens=0, wipe_on_release=True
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

        # Filter out any watch item fenced mid-flight (including goal and label sources)
        matched_watches = [
            w
            for w in matched_watches
            if not self.privacy.any_parent_fenced(
                [
                    str(w.watch_id),
                    *([str(w.source_event_id)] if w.source_event_id is not None else []),
                    *([str(w.source_goal_id)] if w.source_goal_id is not None else []),
                    *(w.label.source_ids if w.label is not None else ()),
                ]
            )
        ]

        private_watches = [
            w
            for w in matched_watches
            if (w.delivery_policy == "private_dm_only" or w.visibility_scope.startswith("private:"))
            and ctx.sit.audience_mode != "private_dm"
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
                        *ctx.allowed_scopes,
                        ctx.vis_scope,
                        *(
                            [f"private:{ctx.ident.person_id}"]
                            if ctx.ident.person_id and ctx.ident.identity_confidence >= 0.80
                            else []
                        ),
                    ]
                )
            )
            return await self._handle_forget_request(
                percept=ctx.percept,
                sit=ctx.sit,
                ident=ctx.ident,
                parsed=parsed,
                allowed_scopes=forget_scopes,
                vis_scope=ctx.vis_scope,
                forget_event_id=ctx.event_id,
                was_persisted_to_stm=ctx.persisted_to_stm,
            )

        # Confirmed NOT a forget request -> record deferred RAM turn and persist held STM row if permitted (MEDIUM-1)
        if ctx.forget_candidate:
            if not self.privacy.any_parent_fenced([ctx.event_id]):
                self.world_state.record_turn(ctx.current_window_turn)
            if not ctx.is_ephemeral:
                await ctx.persist_stm_cb()

        stage2_ctx_ids = list(
            dict.fromkeys(
                [
                    *ctx.window_event_ids_for_context,
                    *private_agenda_src_ids,
                    *matched_watch_src_ids,
                    *agenda_lineage_ids,
                ]
            )
        )
        # M1 / CRITICAL-1: NEVER write parsed_json or shared-room trace when private_agenda_present or NO_STORE!
        stage2_trace_cap = (
            CapturePolicy.NO_STORE
            if (
                ctx.is_ephemeral
                or private_agenda_present
                or bool(private_watches)
                or not label_permits_persistence(stage0_bundle_preview.effective_label)
            )
            else ctx.effective_capture
        )
        await self.store.record_trace(
            trace_id=ctx.percept.trace_id,
            event_id=ctx.event_id,
            context_event_ids=stage2_ctx_ids,
            stage="stage2_full_parse",
            payload=parsed.model_dump(mode="json"),
            capture_policy=stage2_trace_cap,
        )
        # P6-HIGH-1: Only persist Stage 2 parsed_json directly onto `short_term_events` when NO
        # external rolling-window turns entered Stage 2 (self-contained parse). When window turns
        # were exposed, `stage2_full_parse` is already stored in `cognitive_traces` WITH full
        # `trace_context_events` linkage so both explicit forget and retention sweeps purge it cleanly!
        # P4I-1: a rendered watch is context too, so its parse is not self-contained either.
        if (
            not ctx.is_ephemeral
            and not private_watches
            and not private_agenda_present
            and not ctx.window_event_ids_for_context
            and not active_agenda.items
            and stage2_trace_cap != CapturePolicy.NO_STORE
            and label_permits_persistence(stage0_bundle_preview.effective_label)
        ):
            await self.store.update_short_term_event_parsed(
                ctx.event_id, parsed.model_dump(mode="json")
            )

        # On N decision, stay silent unless low-mass AND Stage 2 confirms direct request or WatchItem match
        if gate_decision == "N":
            allow_engage = ctx.pre.addressed_to_ai or bool(active_agenda.items)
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

        # Mark matched public WatchItems fired (never persisting fired_at to SQLite on NO_STORE
        # turns). Private watches are marked fired by PrivateWatchLane only when admitted/delivered.
        for watch in public_watches:
            await self.agenda.mark_fired(
                watch.watch_id, now=ctx.percept.timestamp, persist=(not ctx.is_ephemeral)
            )

        private_by_owner: dict[str, list[WatchItem]] = {}
        for watch in private_watches:
            private_by_owner.setdefault(watch.owner_person_id, []).append(watch)

        is_direct_ai_turn = (ctx.pre.route == "direct_full_parse") or (
            ctx.pre.addressed_to_ai and parsed.target_kind == "self"
        )

        # Case B: Unaddressed ambient turn matching ONLY private_dm_only watch item(s) (A1, P12)
        if private_by_owner and not is_direct_ai_turn and not public_watches:
            # Evict the actual perception slot's private-lane cache before leaving perception
            if used_perception_slot is not None:
                self.inference_queue.evict_resident_cache(used_perception_slot)
            return await self._watch_lane.handle_ambient(
                percept=ctx.percept,
                sit=ctx.sit,
                ident=ctx.ident,
                event_id=ctx.event_id,
                effective_capture=ctx.effective_capture,
                is_ephemeral=ctx.is_ephemeral,
                percept_label=ctx.percept_label,
                private_by_owner=private_by_owner,
                recent_admitted=ctx.recent_admitted,
                recent_before_raw=ctx.recent_before_raw,
                allowed_scopes=ctx.allowed_scopes,
                parsed=parsed,
                turn_abort=ctx.turn_abort,
            )

        # If Stage 2 ran in the private matching lane (ambient with private watches) AND a public
        # room reply is also required, drop private-lane reasoning/KV suffix and sanitize/re-parse!
        public_parsed = parsed
        if stage2_saw_private_watches:
            if used_perception_slot is not None:
                self.inference_queue.evict_resident_cache(used_perception_slot)
            if parsed.memory_queries:
                try:
                    async with self.inference_queue.slot_session(
                        id_slot=slot0_pinned,
                        preferred_slot=slot0_preferred,
                        priority=PRIORITY_PERCEPTION,
                        prompt_tokens=slot0_prompt_tokens,
                        output_tokens=slot0_role.max_tokens,
                        thinking_tokens=0,
                        template_overhead=128,
                        prefix_key=f"slot0:{ctx.percept.stream_id}:rev{ctx.sit.audience_revision}:pub",
                        abort_event=ctx.turn_abort,
                        wipe_on_release=(ctx.is_ephemeral or ctx.forget_candidate),
                        context_stamp=perception_stamp,
                        validate_context=perception_validator,
                        telemetry_persistable=(not ctx.is_ephemeral and not ctx.forget_candidate),
                        requester=f"perception_pub:{ctx.percept.stream_id}",
                    ) as pub_slot:
                        self.inference_queue.mark_reservation_active(pub_slot)
                        FullParser.clear_last_timings()
                        public_parsed = await self.full_parser.parse_public(
                            agenda=active_agenda,
                            recent_history=slot0_history,
                            latest_line=f"{ctx.ident.display_name}: {slot0_content}",
                            floor_holder=ctx.sit.floor_holder_person_id,
                            in_active_latch=ctx.pre.addressed_to_ai,
                            allowed_scopes=ctx.allowed_scopes,
                            abort_event=pub_slot.abort_event,
                            id_slot=pub_slot.id_slot,
                        )
                        # REA-05 / REA-02: report backend occupancy & transport errors on pub_slot
                        pub_timings = FullParser.consume_last_timings()
                        pub_transport_err = FullParser.consume_last_transport_error()
                        self.inference_queue.report_completion_occupancy(
                            pub_slot, timings=pub_timings
                        )
                        if (
                            pub_slot.abort_event.is_set()
                            or self.privacy.any_parent_fenced([ctx.event_id])
                            or perception_validator() is not None
                        ):
                            self.inference_queue.set_release_hint(
                                pub_slot, aborted=True, resident_tokens=0, wipe_on_release=True
                            )
                            return None
                        if pub_transport_err:
                            # REA-02: pub_slot timed out / failed transport; confirm idle +
                            # wipe/quarantine while still allowing fallback public parse downstream.
                            self.inference_queue.set_release_hint(
                                pub_slot, aborted=True, resident_tokens=0, wipe_on_release=True
                            )
                        else:
                            self.inference_queue.set_release_hint(
                                pub_slot, aborted=False, resident_tokens=0, wipe_on_release=True
                            )
                except ReservationAbortedError:
                    return None
                except InferenceQueueError as exc:
                    logger.warning(
                        "Slot 0 public re-parse queue unavailable (%s); degrading cleanly.", exc
                    )
                    return None
            else:
                public_parsed = FullParseLLMOutput(
                    target_kind="self" if ctx.pre.addressed_to_ai else "unknown",
                    target_name=None,
                    intent=(
                        IntentType.DIRECT_REQUEST
                        if ctx.pre.addressed_to_ai
                        else IntentType.QUESTION
                    ),
                    fact_worthiness="none",
                    complexity_hint="trivial",
                    topic_summary=ctx.percept.content.strip()[:120] or "User request",
                    memory_queries=(),
                    mentioned_entities=(),
                    matched_watch_indices=(),
                )

        # Case A: Direct addressed turn (or public watch) + matched private_dm_only watch(es):
        # Deliver isolated out-of-band private DM nudge(s) per owner, keep main reply in stream!
        if private_by_owner:
            await self._watch_lane.emit_out_of_band(
                percept=ctx.percept,
                event_id=ctx.event_id,
                is_ephemeral=ctx.is_ephemeral,
                percept_label=ctx.percept_label,
                private_by_owner=private_by_owner,
                turn_abort=ctx.turn_abort,
            )

        return PerceptionResult(
            private_agenda_present=private_agenda_present,
            private_watches=private_watches,
            public_watches=public_watches,
            public_watch_src_ids=public_watch_src_ids,
            public_parsed=public_parsed,
            agenda_rendered=bool(active_agenda.items),
        )
