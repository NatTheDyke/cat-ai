"""
Executive deliberation on Slot 1 (Phase 2 refactor C10; plan §3.2).

One Executive call for any caller: the foreground passes, the receipt pass, the private watch
lane and worker re-entry. The call goes through the inference queue with a per-turn token, and
it is checked against the audience revision and label. Optionally the reply streams through the
output coordinator, and speech stop, purge and cancel abort it the same way for every caller.
The Executive's fixed prompt prefixes are unchanged.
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
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    InferenceQueue,
    InferenceQueueError,
    ReservationAbortedError,
    estimate_prompt_tokens,
)
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.schemas.common import InformationLabel
from cat_ai.schemas.executive import ObserveOnlyOutput
from cat_ai.schemas.state import SituationalState
from cat_ai.security.context_assembler import label_permits_persistence

logger = logging.getLogger(__name__)


class ExecutiveDeliberation:
    """The Slot 1 Executive call shared by every deliberating caller."""

    def __init__(
        self,
        *,
        config: AppConfig,
        executive: ExecutiveFunction,
        inference_queue: InferenceQueue,
        output: OutputCoordinator,
        turns: TurnControl,
    ) -> None:
        self.config = config
        self.executive = executive
        self.inference_queue = inference_queue
        self.output = output
        self._turns = turns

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
        est_prompt_tokens = estimate_prompt_tokens(prompt_chars)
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
                        resident_tokens=estimate_prompt_tokens(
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
            self._turns.unregister_turn_abort(stream_target, abort_ev)
            await self.output.end_stream(
                stream_target,
                aborted=(was_aborted or abort_ev.is_set()),
                turn_token=turn_token,
            )
