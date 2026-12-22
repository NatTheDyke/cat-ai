"""
Typed async EventBus (ARCHITECTURE.md v2.2 §2 & §8).

Distinguishes:
- External sensory Percepts (flow through Stage 0-2 Perception)
- Typed InternalEvents (timers, worker completions, overdue goals — rate-limited & routed
  directly to GoalManager/Executive, never dropped by ambient chatter gating)
- Sub-millisecond control signals (SpeechStopSignal, CancelGoalSignal)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from cat_ai.schemas.perception import InternalEvent, Percept

logger = logging.getLogger(__name__)

PerceptHandler = Callable[[Percept], Awaitable[None]]
InternalHandler = Callable[[InternalEvent], Awaitable[None]]
ControlSignal = "SpeechStopSignal | CancelGoalSignal | LocalPlaybackInterruptSignal"
ControlHandler = Callable[
    ["SpeechStopSignal | CancelGoalSignal | LocalPlaybackInterruptSignal"], Awaitable[None]
]

_EXEMPT_INTERNAL_CAUSES: frozenset[str] = frozenset(
    {"worker_completed", "timer_fired", "confirmation_expired"}
)


@dataclass(frozen=True)
class SpeechStopSignal:
    stream_id: str
    speaker_person_id: str | None
    reason: str = "addressed_speech_stop"


@dataclass(frozen=True)
class CancelGoalSignal:
    stream_id: str
    speaker_person_id: str | None
    cancel_scope: Literal["most_recent_owned", "all_owned", "all_stream"]
    target_goal_ids: tuple[UUID, ...]
    reason: str = "addressed_cancel"


@dataclass(frozen=True)
class LocalPlaybackInterruptSignal:
    """
    Scoped physical-route playback interrupt (A-H2 / A-C3).

    Interrupts only the local acoustic playback session/epoch on `stream_id` / `route_id`
    without cancelling unrelated goals, running tool executions, other streams, or marking
    reminders delivered.
    """

    stream_id: str
    route_id: str = "local_room_audio"
    playback_epoch: int | None = None
    reason: str = "vad_barge_in"


class EventBus:
    """In-process typed async pub/sub bus with per-key rate limiting on InternalEvents."""

    def __init__(self, *, internal_min_interval_sec: float = 1.0) -> None:
        self._internal_min_interval_sec = internal_min_interval_sec
        self._last_internal_at: dict[str, float] = {}
        self._percept_handlers: list[PerceptHandler] = []
        self._internal_handlers: list[InternalHandler] = []
        self._control_handlers: list[ControlHandler] = []

    def subscribe_percepts(self, handler: PerceptHandler) -> None:
        self._percept_handlers.append(handler)

    def subscribe_internal(self, handler: InternalHandler) -> None:
        self._internal_handlers.append(handler)

    def subscribe_control(self, handler: ControlHandler) -> None:
        self._control_handlers.append(handler)

    @staticmethod
    async def _invoke_safe[T](
        handler: Callable[[T], Awaitable[None]],
        item: T,
        *,
        channel: str,
    ) -> None:
        try:
            await handler(item)
        except Exception:  # Isolate failing subscribers from peers & bus (M7)
            logger.exception("EventBus %s subscriber %r failed", channel, handler)

    async def publish_percept(self, percept: Percept) -> None:
        if not self._percept_handlers:
            return
        await asyncio.gather(
            *(
                self._invoke_safe(h, percept, channel="percept")
                for h in list(self._percept_handlers)
            )
        )

    async def publish_internal(self, event: InternalEvent) -> bool:
        """
        Dispatch a typed InternalEvent directly to internal handlers.
        Returns False if suppressed by per-key rate limiting.
        """
        if event.cause not in _EXEMPT_INTERNAL_CAUSES and self._internal_min_interval_sec > 0:
            now_mono = time.monotonic()
            last = self._last_internal_at.get(event.rate_limit_key)
            if last is not None and (now_mono - last) < self._internal_min_interval_sec:
                return False
            self._last_internal_at[event.rate_limit_key] = now_mono

        if self._internal_handlers:
            await asyncio.gather(
                *(
                    self._invoke_safe(h, event, channel="internal")
                    for h in list(self._internal_handlers)
                )
            )
        return True

    async def publish_control(
        self, signal: SpeechStopSignal | CancelGoalSignal | LocalPlaybackInterruptSignal
    ) -> None:
        if not self._control_handlers:
            return
        await asyncio.gather(
            *(self._invoke_safe(h, signal, channel="control") for h in list(self._control_handlers))
        )
