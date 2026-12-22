"""
Executive deliberation adapter over `InferenceQueue` (`PriorityResourceAllocator`).

One Executive call for any caller: foreground passes (`PRIORITY_EXECUTIVE = 20`),
continuations/receipts/escalations/commitment isolation (`PRIORITY_EXECUTIVE_CONTINUATION = 18`),
and async worker re-entry / private watch nudges (`PRIORITY_EXECUTIVE_ASYNC = 22`).

Enforces:
- Dynamic soft-affinity slot selection (`id_slot=None`, `preferred_slot`) with multi-step
  2-pass `<think> -> /apply-template -> /completion` pinning on the exact granted `slot_res.id_slot`.
- Strict live full-rendered tokenization (`/apply-template` + `/tokenize`, failing closed on
  `TokenizationUnavailableError` — never admitting live requests on character heuristics) (`P2-H1`).
- Degraded-pool thinking fallback (`complex -> tool_simple -> trivial`) when healthy pool
  capacity temporarily dips below the full 5,632-token `complex` floor (`P2-C3`).
- 5-checkpoint `ContextValidationStamp` and `CacheEligibilityIdentity` verification (`C3`, `P2-C4`).
- Backend completion occupancy verification (`report_completion_occupancy`) (`P2-C2`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from uuid import uuid4

from cat_ai.config import AppConfig
from cat_ai.executive.planner import ExecutiveCallResult, ExecutiveFunction
from cat_ai.mcp.registry import ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    CacheEligibilityIdentity,
    ContextValidationStamp,
    InferenceQueue,
    InferenceQueueError,
    ReservationAbortedError,
    estimate_prompt_tokens,
)
from cat_ai.runtime.llama_client import TokenizationUnavailableError
from cat_ai.runtime.resource_allocator import AllocationPreference, InterruptionCause
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.schemas.common import CapturePolicy, InformationLabel
from cat_ai.schemas.executive import ObserveOnlyOutput
from cat_ai.schemas.state import SituationalState
from cat_ai.security.context_assembler import label_permits_persistence
from cat_ai.state.world_state import WorldStateManager

logger = logging.getLogger(__name__)

# Verified Pass-2 continuation & ChatML template framing allowance (`P2-C3`, `P2-H1`).
_PASS2_CONTINUATION_SUFFIX = "\n[Thinking budget reached.]\n</think>\n\n"
_EXEC_TEMPLATE_OVERHEAD = 160


class ExecutiveDeliberation:
    """Shared Executive deliberation lane over `InferenceQueue` (`PriorityResourceAllocator`)."""

    def __init__(
        self,
        *,
        config: AppConfig,
        executive: ExecutiveFunction,
        inference_queue: InferenceQueue,
        output: OutputCoordinator,
        turns: TurnControl,
        privacy: PrivacyManager | None = None,
        world_state: WorldStateManager | None = None,
    ) -> None:
        self.config = config
        self.executive = executive
        self.inference_queue = inference_queue
        self.output = output
        self._turns = turns
        self._privacy = privacy
        self._world_state = world_state

    async def _count_prompt_tokens_authoritative(
        self,
        messages: list[dict[str, str]],
        *,
        thinking_budget: int,
        abort_event: asyncio.Event | None,
        timeout_sec: float,
    ) -> int:
        """
        Compute authoritative prompt tokens (`P2-H1`).
        Live servers run `POST /apply-template` + `POST /tokenize` strictly (raising
        `TokenizationUnavailableError` on outage); offline `MockTransport` tests run exact
        mock endpoints when stubbed or conservative estimator when unstubbed.
        """
        client = self.executive.client
        if not client.is_mock_transport:
            exec_role = self.config.models.current_profile.roles["executive"]
            suffix = _PASS2_CONTINUATION_SUFFIX if thinking_budget > 0 else ""
            exact_n, _ = await client.count_rendered_tokens_strict(
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=(thinking_budget > 0),
                reasoning_effort=exec_role.reasoning_effort,
                extra_suffix=suffix,
                timeout_sec=min(timeout_sec, 10.0),
                abort_event=abort_event,
                allow_mock_fallback=False,
            )
            return max(exact_n, 1)
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        return max(estimate_prompt_tokens(total_chars), 1)

    async def deliberate(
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
        priority: int = PRIORITY_EXECUTIVE,
        allocation_preference: AllocationPreference = "prefer_elastic",
        context_stamp: ContextValidationStamp | None = None,
        validate_context: Callable[[], InterruptionCause | None] | None = None,
    ) -> ExecutiveCallResult:
        """
        Run ExecutiveFunction through `InferenceQueue` with dynamic affinity slot allocation,
        5-checkpoint context validation, strict live tokenization, and unified abort handling.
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
        abort_bridge_task: asyncio.Task[None] | None = None
        if turn_abort is not None:
            if turn_abort.is_set():
                abort_ev.set()
            else:

                async def _bridge_turn_abort() -> None:
                    await turn_abort.wait()
                    abort_ev.set()

                abort_bridge_task = asyncio.create_task(_bridge_turn_abort())
        self._turns.register_turn_abort(stream_target, abort_ev, owner_person_id=owner_person_id)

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
        effective_thinking = max(int(thinking_budget), 0)
        template_overhead = (
            _EXEC_TEMPLATE_OVERHEAD
            if self.inference_queue.scheduler_mode == "dynamic_pooled"
            else 128
        )

        # Birth-stamp context dependencies BEFORE candidate assembly / queue wait (`P2-C4`)
        stamp = (
            context_stamp
            if context_stamp is not None
            else self.inference_queue.stamp_context(
                stream_id=stream_target,
                audience_revision=target_sit.audience_revision,
                capture_policy=stream_label.capture_policy.value,
                allowed_scopes=target_allowed_scopes,
                source_dependency_ids=source_event_ids,
                content_expires_at=stream_label.content_expires_at,
                assembled_at_utc=now,
            )
        )
        validator = (
            validate_context
            if validate_context is not None
            else self.inference_queue.build_context_validator(
                stamp,
                is_fenced=(self._privacy.any_parent_fenced if self._privacy is not None else None),
                current_audience_revision=(
                    self._world_state.get_audience_revision
                    if self._world_state is not None
                    else None
                ),
                now_provider=(lambda: now) if now is not None else None,
            )
        )

        cache_id = CacheEligibilityIdentity(
            stream_id=stream_target,
            audience_revision=target_sit.audience_revision,
            allowed_scopes=tuple(sorted(set(target_allowed_scopes))),
            capture_policy=stream_label.capture_policy.value,
            invalidation_epoch=stamp.birth_invalidation_epoch,
        )
        wipe_kv = (
            not label_permits_persistence(stream_label)
            or stream_label.capture_policy == CapturePolicy.NO_STORE
        )
        telemetry_persistable = not wipe_kv

        # Compute advisory upper input ceiling and degraded-pool thinking fallback (`P2-C3`).
        if self.inference_queue.scheduler_mode == "dynamic_pooled":
            budget_plan = self.inference_queue.plan_input_budget(
                priority=priority,
                role=exec_role,
                thinking_tokens=effective_thinking,
                template_overhead=template_overhead,
            )
            # If pool degradation drops immediately feasible budget below complex floor, step down
            # thinking cap cleanly (`complex -> tool_simple -> trivial`) rather than failing.
            if (
                budget_plan.degraded
                and effective_thinking > 0
                and budget_plan.max_input_tokens < exec_role.min_input_tokens
            ):
                fallback_steps = [
                    exec_role.thinking_budgets.get("tool_simple", 256),
                    exec_role.thinking_budgets.get("trivial", 0),
                ]
                for step_think in fallback_steps:
                    if step_think < effective_thinking:
                        effective_thinking = max(int(step_think), 0)
                        budget_plan = self.inference_queue.plan_input_budget(
                            priority=priority,
                            role=exec_role,
                            thinking_tokens=effective_thinking,
                            template_overhead=template_overhead,
                        )
                        if budget_plan.max_input_tokens >= exec_role.min_input_tokens:
                            break
            candidate_max_input = budget_plan.max_input_tokens
            min_prompt_floor = min(exec_role.min_input_tokens, candidate_max_input)
        else:
            candidate_max_input = max(
                min(self.inference_queue.per_slot_limit, self.inference_queue.ctx_size)
                - exec_role.max_tokens
                - effective_thinking
                - template_overhead,
                256,
            )
            role_cap = exec_role.effective_input_budget(
                self.config.models.current_profile.server,
                template_overhead_tokens=template_overhead,
            )
            if role_cap is not None:
                candidate_max_input = min(candidate_max_input, role_cap)
            min_prompt_floor = None

        user_content, was_trimmed, kept_rec, kept_hist = (
            self.executive.build_budgeted_user_prompt_with_retention(
                present_snapshot=present_snapshot,
                active_goals_block=active_goals_block,
                recent_history=recent_history,
                recalled_snippets=recalled_snippets,
                speaker_header=speaker_header,
                utterance=utterance,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                receipts=receipts,
                pending_confirmations_block=pending_confirmations_block,
                extra_note=extra_note,
                worker_result_block=worker_result_block,
                thinking_budget=effective_thinking,
                max_input_tokens=(
                    candidate_max_input
                    if self.inference_queue.scheduler_mode == "dynamic_pooled"
                    else None
                ),
            )
        )
        candidate_messages = [
            {"role": "system", "content": self.executive.static_system_prefix},
            {"role": "user", "content": user_content},
        ]

        was_aborted = False
        try:
            # Step 3 (`P2-H1`): Authoritative full-rendered tokenization before acquire.
            try:
                desired_prompt_tokens = await self._count_prompt_tokens_authoritative(
                    candidate_messages,
                    thinking_budget=effective_thinking,
                    abort_event=abort_ev,
                    timeout_sec=exec_role.timeout_sec,
                )
            except TokenizationUnavailableError as exc:
                logger.warning(
                    "Live executive tokenization unavailable (%s); failing closed to observe_only.",
                    exc,
                )
                return ExecutiveCallResult(
                    output=ObserveOnlyOutput(),
                    reasoning_trace=None,
                    thinking_capped=False,
                    wall_ms=0.0,
                    aborted=False,
                )

            if desired_prompt_tokens > candidate_max_input:
                if not self.executive.client.is_mock_transport:
                    # Trim iteratively to satisfy exact live rendered token ceiling.
                    scale = max(candidate_max_input / max(desired_prompt_tokens, 1), 0.25)
                    tight_cap = max(int(candidate_max_input * scale * 0.92), 256)
                    user_content, was_trimmed, kept_rec, kept_hist = (
                        self.executive.build_budgeted_user_prompt_with_retention(
                            present_snapshot=present_snapshot,
                            active_goals_block=active_goals_block,
                            recent_history=recent_history,
                            recalled_snippets=recalled_snippets,
                            speaker_header=speaker_header,
                            utterance=utterance,
                            context_tainted=context_tainted,
                            taint_sources=taint_sources,
                            receipts=receipts,
                            pending_confirmations_block=pending_confirmations_block,
                            extra_note=extra_note,
                            worker_result_block=worker_result_block,
                            thinking_budget=effective_thinking,
                            max_input_tokens=tight_cap,
                        )
                    )
                    candidate_messages = [
                        {"role": "system", "content": self.executive.static_system_prefix},
                        {"role": "user", "content": user_content},
                    ]
                    desired_prompt_tokens = await self._count_prompt_tokens_authoritative(
                        candidate_messages,
                        thinking_budget=effective_thinking,
                        abort_event=abort_ev,
                        timeout_sec=exec_role.timeout_sec,
                    )
                    if desired_prompt_tokens > candidate_max_input:
                        logger.warning(
                            "Executive prompt still exceeds live cap (%d > %d) after trim; failing closed.",
                            desired_prompt_tokens,
                            candidate_max_input,
                        )
                        return ExecutiveCallResult(
                            output=ObserveOnlyOutput(),
                            reasoning_trace=None,
                            thinking_capped=False,
                            wall_ms=0.0,
                            aborted=False,
                        )
                else:
                    desired_prompt_tokens = min(desired_prompt_tokens, candidate_max_input)

            pinned_slot = exec_role.effective_pinned_slot(self.inference_queue.scheduler_mode)
            preferred_slot = exec_role.effective_preferred_slot
            elastic_min_prompt: int | None = None
            if min_prompt_floor is not None:
                elastic_min_prompt = min(min_prompt_floor, desired_prompt_tokens)

            async with self.inference_queue.slot_session(
                id_slot=pinned_slot,
                preferred_slot=preferred_slot,
                priority=priority,
                prompt_tokens=desired_prompt_tokens,
                min_prompt_tokens=elastic_min_prompt,
                output_tokens=exec_role.max_tokens,
                thinking_tokens=effective_thinking,
                template_overhead=template_overhead,
                prefix_key="executive:static",
                abort_event=abort_ev,
                allocation_preference=allocation_preference,
                wipe_on_release=wipe_kv,
                cache_identity=cache_id,
                context_stamp=stamp,
                validate_context=validator,
                telemetry_persistable=telemetry_persistable,
                requester=f"executive:{stream_target}",
            ) as slot_res:
                # Post-grant elastic trimming & re-tokenization (`H1`, `P2-H1`)
                dispatch_messages = candidate_messages
                dispatch_trimmed = was_trimmed
                dispatch_kept_rec = kept_rec
                dispatch_kept_hist = kept_hist

                if (
                    slot_res.granted_prompt_tokens > 0
                    and slot_res.granted_prompt_tokens < desired_prompt_tokens
                ):
                    target_prompt_cap = slot_res.granted_prompt_tokens
                    for _attempt in range(2):
                        user_content, dispatch_trimmed, dispatch_kept_rec, dispatch_kept_hist = (
                            self.executive.build_budgeted_user_prompt_with_retention(
                                present_snapshot=present_snapshot,
                                active_goals_block=active_goals_block,
                                recent_history=recent_history,
                                recalled_snippets=recalled_snippets,
                                speaker_header=speaker_header,
                                utterance=utterance,
                                context_tainted=context_tainted,
                                taint_sources=taint_sources,
                                receipts=receipts,
                                pending_confirmations_block=pending_confirmations_block,
                                extra_note=extra_note,
                                worker_result_block=worker_result_block,
                                thinking_budget=effective_thinking,
                                max_input_tokens=target_prompt_cap,
                            )
                        )
                        dispatch_messages = [
                            {"role": "system", "content": self.executive.static_system_prefix},
                            {"role": "user", "content": user_content},
                        ]
                        recount = await self._count_prompt_tokens_authoritative(
                            dispatch_messages,
                            thinking_budget=effective_thinking,
                            abort_event=slot_res.interrupt_event,
                            timeout_sec=exec_role.timeout_sec,
                        )
                        if recount <= slot_res.granted_prompt_tokens:
                            break
                        if self.executive.client.is_mock_transport:
                            break
                        scale = max(slot_res.granted_prompt_tokens / max(recount, 1), 0.25)
                        target_prompt_cap = max(int(target_prompt_cap * scale * 0.90), 256)
                    else:
                        if not self.executive.client.is_mock_transport:
                            self.inference_queue.set_release_hint(
                                slot_res, aborted=False, resident_tokens=0, wipe_on_release=True
                            )
                            return ExecutiveCallResult(
                                output=ObserveOnlyOutput(),
                                reasoning_trace=None,
                                thinking_capped=False,
                                wall_ms=0.0,
                                aborted=False,
                            )

                # Checkpoint 3 (`P2-C4`): Revalidate context right before HTTP send & mark active
                self.inference_queue.mark_reservation_active(slot_res)

                def _checkpoint4_pass2() -> None:
                    c4 = validator()
                    if c4 is not None:
                        abort_ev.set()
                        if slot_res.lease is not None:
                            slot_res.lease.record_interruption(c4)

                res = await self.executive.deliberate(
                    present_snapshot=present_snapshot,
                    active_goals_block=active_goals_block,
                    recent_history=recent_history,
                    recalled_snippets=recalled_snippets,
                    speaker_header=speaker_header,
                    utterance=utterance,
                    thinking_budget=effective_thinking,
                    context_tainted=context_tainted,
                    taint_sources=taint_sources,
                    receipts=receipts,
                    pending_confirmations_block=pending_confirmations_block,
                    extra_note=extra_note,
                    worker_result_block=worker_result_block,
                    on_reply_delta=on_delta,
                    abort_event=slot_res.abort_event,
                    id_slot=slot_res.id_slot,
                    prebuilt_messages=dispatch_messages,
                    prebuilt_trimmed=dispatch_trimmed,
                    prebuilt_retained_recalled=dispatch_kept_rec,
                    prebuilt_retained_history=dispatch_kept_hist,
                    on_before_pass2=_checkpoint4_pass2,
                )
                post_ctx_cause = validator()
                was_aborted = (
                    res.aborted
                    or abort_ev.is_set()
                    or slot_res.abort_event.is_set()
                    or (turn_abort is not None and turn_abort.is_set())
                    or (post_ctx_cause == InterruptionCause.PRIVACY_INVALIDATION)
                )
                if was_aborted:
                    self.inference_queue.set_release_hint(
                        slot_res, aborted=True, resident_tokens=0, wipe_on_release=True
                    )
                    return ExecutiveCallResult(
                        output=ObserveOnlyOutput(),
                        reasoning_trace=None,
                        thinking_capped=False,
                        wall_ms=res.wall_ms,
                        aborted=True,
                        id_slot=slot_res.id_slot,
                        transport_error=res.transport_error,
                    )

                # REA-02: Transport error / HTTP timeout may leave the backend slot busy; force
                # server-confirmed idle check (`GET /slots`) + wipe / quarantine while preserving
                # the graceful fallback reply to the user!
                if res.transport_error:
                    self.inference_queue.set_release_hint(
                        slot_res, aborted=True, resident_tokens=0, wipe_on_release=True
                    )
                    return res

                actual_occupancy = self.inference_queue.report_completion_occupancy(
                    slot_res, timings=res.timings
                )

                # Checkpoint 5 (`P2-C4`, `AUD-02`): Retain cache ONLY if persistable AND still
                # valid, charging the FULL resident KV occupancy (prompt + cache + generated) so
                # unified KV conservation (`U_total <= C`) never under-reports Executive slots!
                if not wipe_kv and post_ctx_cause is None:
                    resident_tok = (
                        min(actual_occupancy, slot_res.reserved_tokens)
                        if actual_occupancy is not None and actual_occupancy > 0
                        else slot_res.reserved_tokens
                    )
                    self.inference_queue.set_release_hint(
                        slot_res,
                        aborted=False,
                        resident_tokens=resident_tok,
                        wipe_on_release=False,
                        cache_identity=cache_id,
                    )
                else:
                    self.inference_queue.set_release_hint(
                        slot_res,
                        aborted=False,
                        resident_tokens=0,
                        wipe_on_release=True,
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
        except (InferenceQueueError, TokenizationUnavailableError) as exc:
            logger.warning("Executive queue unavailable (%s); degrading to observe_only.", exc)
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
            self._turns.unregister_turn_abort(stream_target, abort_ev)
            await self.output.end_stream(
                stream_target,
                aborted=(was_aborted or abort_ev.is_set()),
                turn_token=turn_token,
            )
