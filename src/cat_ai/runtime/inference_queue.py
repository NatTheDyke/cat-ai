"""
Runtime slot-pinned KV admission scheduler for llama-server (ARCHITECTURE.md v2.3 §4.2, P10).

Enforces:
- Explicit per-slot mutual exclusion and multi-step sequence pinning
  (Slot 0 Stage 1 -> Stage 2 suffix reuse, Slot 1 Executive Pass 1 -> Pass 2, Slot 2 Worker/Consolidation)
- Accurate prefix-aware unified KV pool admission (`ctx_size=24576`, `per_slot_limit=16384` in Profile A)
  that neither double-counts cached prefixes nor treats resident cache as free
- Priority-ordered queueing (`PRIORITY_CONTROL < PERCEPTION < EXECUTIVE < WORKER < CONSOLIDATION`)
  with bounded `max_queue_depth` and lower-priority preemption
- Server-confirmed slot release after abort (holding the slot lock & KV budget until `/slots` reports
  idle, recording `client_close_ms` and `server_release_ms` separately, and quarantining timed-out slots)
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from cat_ai.config import ServerLaunchConfig
    from cat_ai.runtime.llama_client import LlamaServerClient

PRIORITY_CONTROL: int = 0
PRIORITY_PERCEPTION: int = 10
PRIORITY_EXECUTIVE: int = 20
PRIORITY_WORKER: int = 30
PRIORITY_CONSOLIDATION: int = 40


def estimate_prompt_tokens(chars: int, *, chars_per_token: float = 2.8) -> int:
    """A conservative prompt-token estimate for a reservation, from a character count."""
    if chars <= 0:
        return 1
    return max(math.ceil(chars / chars_per_token), 1)

SlotReleaseChecker = Callable[[int], Awaitable[bool | tuple[bool, float]]]


class InferenceQueueError(RuntimeError):
    """Base error raised by InferenceQueue admission and slot lifecycle operations."""


class ContextBudgetExceededError(InferenceQueueError):
    """Raised when a single request exceeds per-slot or endpoint KV context limits."""


class QueueFullError(InferenceQueueError):
    """Raised when the waiter queue has reached `max_queue_depth`."""


class SlotQuarantinedError(InferenceQueueError):
    """Raised when attempting to acquire a slot quarantined after unconfirmed server release."""


class ReservationAbortedError(InferenceQueueError):
    """Raised when an acquisition is aborted before being admitted."""


@dataclass(frozen=True)
class SlotReservation:
    """Active exclusive reservation on one endpoint slot."""

    reservation_id: str
    endpoint: str
    id_slot: int
    priority: int
    reserved_tokens: int
    prefix_key: str | None
    abort_event: asyncio.Event
    acquired_at_mono: float


@dataclass(frozen=True)
class ReleaseMetrics:
    """Telemetry returned by `InferenceQueue.release_slot()` separating client vs server release."""

    client_close_ms: float
    server_release_ms: float
    server_confirmed: bool
    quarantined: bool


@dataclass
class _Waiter:
    priority: int
    seq: int
    id_slot: int
    slot_total: int
    prefix_key: str | None
    abort_event: asyncio.Event | None
    preempt_lower_priority: bool
    ready_event: asyncio.Event
    reservation: SlotReservation | None = None
    error: InferenceQueueError | None = None
    previous_resident: tuple[int, str | None, int | None] | None = None


@dataclass
class _ReleaseHint:
    aborted: bool | None = None
    resident_tokens: int | None = None
    client_close_ms: float = 0.0


def compute_slot_tokens(
    *,
    prompt_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    template_overhead: int = 128,
    shared_prefix_tokens: int = 0,
) -> int:
    """
    Compute total KV tokens occupied by a single slot request.

    Never double-counts `shared_prefix_tokens` (already part of `prompt_tokens`), and never
    treats cached prefix tokens as free in the unified KV pool.
    """
    if (
        prompt_tokens < 0
        or output_tokens < 0
        or thinking_tokens < 0
        or template_overhead < 0
        or shared_prefix_tokens < 0
    ):
        raise ValueError("All token counts must be non-negative")
    effective_prompt = max(prompt_tokens, shared_prefix_tokens)
    return effective_prompt + thinking_tokens + output_tokens + template_overhead


class InferenceQueue:
    """
    Endpoint-scoped slot admission scheduler with prefix-aware unified KV accounting
    and server-confirmed abort release.
    """

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        parallel_slots: int = 3,
        ctx_size: int = 24576,
        per_slot_limit: int = 16384,
        max_queue_depth: int = 32,
        server_release_timeout_sec: float = 5.0,
        poll_interval_sec: float = 0.05,
        slot_release_checker: SlotReleaseChecker | None = None,
        client: LlamaServerClient | None = None,
    ) -> None:
        if parallel_slots < 1:
            raise ValueError("parallel_slots must be >= 1")
        if ctx_size <= 0:
            raise ValueError("ctx_size must be > 0")
        if per_slot_limit <= 0:
            raise ValueError("per_slot_limit must be > 0")
        if max_queue_depth < 0:
            raise ValueError("max_queue_depth must be >= 0")
        if server_release_timeout_sec < 0.0:
            raise ValueError("server_release_timeout_sec must be >= 0")

        self.endpoint = endpoint or (
            client.base_url if client is not None else "http://127.0.0.1:8080"
        )
        self.parallel_slots = parallel_slots
        self.ctx_size = ctx_size
        self.per_slot_limit = per_slot_limit
        self.max_queue_depth = max_queue_depth
        self.server_release_timeout_sec = server_release_timeout_sec
        self.poll_interval_sec = max(poll_interval_sec, 0.0)
        self._slot_release_checker = slot_release_checker
        self._client = client

        self._active_reservations: dict[int, SlotReservation] = {}
        self._releasing_ids: set[str] = set()
        self._released_metrics_by_id: dict[str, ReleaseMetrics] = {}
        self._resident_cache_tokens: dict[int, int] = dict.fromkeys(range(parallel_slots), 0)
        self._resident_prefix_keys: dict[int, str | None] = dict.fromkeys(
            range(parallel_slots), None
        )
        self._resident_priorities: dict[int, int] = {}
        self._quarantined_slots: set[int] = set()
        self._quarantined_tokens: dict[int, int] = {}
        self._waiters: list[_Waiter] = []
        self._waiter_seq: int = 0
        self._last_release_metrics: dict[int, ReleaseMetrics] = {}
        self._release_hints: dict[str, _ReleaseHint] = {}

    @classmethod
    def from_server_config(
        cls,
        server: ServerLaunchConfig,
        *,
        max_queue_depth: int = 32,
        server_release_timeout_sec: float = 5.0,
        poll_interval_sec: float = 0.05,
        slot_release_checker: SlotReleaseChecker | None = None,
        client: LlamaServerClient | None = None,
    ) -> InferenceQueue:
        """Construct an InferenceQueue directly from a `ServerLaunchConfig`."""
        per_slot = (
            server.kv_unified_per_slot
            if server.kv_unified and server.kv_unified_per_slot is not None
            else server.ctx_size // max(server.parallel_slots, 1)
        )
        return cls(
            endpoint=server.base_url,
            parallel_slots=server.parallel_slots,
            ctx_size=server.ctx_size,
            per_slot_limit=per_slot,
            max_queue_depth=max_queue_depth,
            server_release_timeout_sec=server_release_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            slot_release_checker=slot_release_checker,
            client=client,
        )

    @property
    def active_reservations(self) -> dict[int, SlotReservation]:
        return dict(self._active_reservations)

    @property
    def resident_cache_tokens(self) -> dict[int, int]:
        return dict(self._resident_cache_tokens)

    @property
    def resident_prefix_keys(self) -> dict[int, str | None]:
        return dict(self._resident_prefix_keys)

    @property
    def quarantined_slots(self) -> frozenset[int]:
        return frozenset(self._quarantined_slots)

    @property
    def queue_depth(self) -> int:
        return len(self._waiters)

    @property
    def last_release_metrics(self) -> dict[int, ReleaseMetrics]:
        return dict(self._last_release_metrics)

    def _validate_slot(self, id_slot: int) -> None:
        if id_slot < 0 or id_slot >= self.parallel_slots:
            raise ValueError(
                f"Invalid id_slot={id_slot}; expected 0 <= id_slot < {self.parallel_slots}"
            )

    def _slot_usage(self, slot_id: int) -> int:
        if slot_id in self._active_reservations:
            return self._active_reservations[slot_id].reserved_tokens
        if slot_id in self._quarantined_slots:
            return self._quarantined_tokens.get(slot_id, 0)
        return self._resident_cache_tokens.get(slot_id, 0)

    def total_reserved_tokens(self) -> int:
        """Total effective KV tokens currently occupied across active, quarantined, and resident slots."""
        return sum(self._slot_usage(s) for s in range(self.parallel_slots))

    def _other_slots_usage(self, id_slot: int) -> int:
        return sum(self._slot_usage(s) for s in range(self.parallel_slots) if s != id_slot)

    def _blocked_by_higher_waiter(
        self,
        *,
        id_slot: int,
        priority: int,
        slot_total: int,
        higher_waiters: list[_Waiter],
    ) -> bool:
        for w in higher_waiters:
            if w.priority > priority:
                continue
            # Never jump ahead of an earlier queued waiter of equal or higher priority on the same slot
            if w.id_slot == id_slot:
                return True
            if w.priority == priority:
                continue
            non_preemptible_other = sum(
                self._slot_usage(s)
                for s in range(self.parallel_slots)
                if s not in (id_slot, w.id_slot)
                and (
                    s in self._quarantined_slots
                    or (
                        s in self._active_reservations
                        and self._active_reservations[s].priority <= w.priority
                    )
                )
            )
            if non_preemptible_other + slot_total + w.slot_total > self.ctx_size:
                return True
        return False

    def _idle_reclaim_candidates(
        self, *, exclude_slot: int, priority: int
    ) -> tuple[list[int], list[int]]:
        """Return (lower_or_equal_priority_idle_slots, higher_priority_idle_slots) sorted for eviction."""
        tier1: list[int] = []
        tier2: list[int] = []
        for s in range(self.parallel_slots):
            if s == exclude_slot:
                continue
            if s in self._active_reservations or s in self._quarantined_slots:
                continue
            if self._resident_cache_tokens.get(s, 0) <= 0:
                continue
            last_prio = self._resident_priorities.get(s, PRIORITY_CONSOLIDATION)
            if last_prio >= priority:
                tier1.append(s)
            else:
                tier2.append(s)

        tier1.sort(
            key=lambda s: (
                -self._resident_priorities.get(s, PRIORITY_CONSOLIDATION),
                -self._resident_cache_tokens.get(s, 0),
                s,
            )
        )
        tier2.sort(
            key=lambda s: (
                -self._resident_priorities.get(s, PRIORITY_CONSOLIDATION),
                -self._resident_cache_tokens.get(s, 0),
                s,
            )
        )
        return tier1, tier2

    def _try_admit_unlocked(
        self,
        *,
        id_slot: int,
        priority: int,
        slot_total: int,
        prefix_key: str | None,
        abort_event: asyncio.Event | None,
        preempt_lower_priority: bool,
        higher_waiters: list[_Waiter],
    ) -> tuple[SlotReservation, tuple[int, str | None, int | None]] | None:
        """
        Attempt to admit a request immediately without waiting.
        Only mutates idle resident caches if admission actually succeeds immediately.
        """
        if id_slot in self._active_reservations or id_slot in self._quarantined_slots:
            return None
        if self._blocked_by_higher_waiter(
            id_slot=id_slot,
            priority=priority,
            slot_total=slot_total,
            higher_waiters=higher_waiters,
        ):
            return None

        other_usage = self._other_slots_usage(id_slot)
        needed = (other_usage + slot_total) - self.ctx_size
        if needed > 0:
            if not preempt_lower_priority:
                return None
            tier1, tier2 = self._idle_reclaim_candidates(exclude_slot=id_slot, priority=priority)
            tier1_sum = sum(self._resident_cache_tokens[s] for s in tier1)
            active_lower_tokens = sum(
                res.reserved_tokens
                for s, res in self._active_reservations.items()
                if s != id_slot and res.priority > priority
            )

            evict_plan: list[int] = []
            if tier1_sum >= needed:
                rem = needed
                for s in tier1:
                    if rem <= 0:
                        break
                    evict_plan.append(s)
                    rem -= self._resident_cache_tokens[s]
            elif active_lower_tokens == 0 and (
                tier1_sum + sum(self._resident_cache_tokens[s] for s in tier2) >= needed
            ):
                rem = needed
                for s in (*tier1, *tier2):
                    if rem <= 0:
                        break
                    evict_plan.append(s)
                    rem -= self._resident_cache_tokens[s]
            else:
                return None

            for s in evict_plan:
                self._resident_cache_tokens[s] = 0
                self._resident_prefix_keys[s] = None
                self._resident_priorities.pop(s, None)

        prev_resident = (
            self._resident_cache_tokens.get(id_slot, 0),
            self._resident_prefix_keys.get(id_slot),
            self._resident_priorities.get(id_slot),
        )
        res = SlotReservation(
            reservation_id=uuid4().hex,
            endpoint=self.endpoint,
            id_slot=id_slot,
            priority=priority,
            reserved_tokens=slot_total,
            prefix_key=prefix_key,
            abort_event=abort_event if abort_event is not None else asyncio.Event(),
            acquired_at_mono=time.monotonic(),
        )
        self._active_reservations[id_slot] = res
        self._resident_cache_tokens[id_slot] = 0
        self._resident_prefix_keys[id_slot] = prefix_key
        self._resident_priorities[id_slot] = priority
        return res, prev_resident

    def _signal_preemption(
        self,
        *,
        id_slot: int,
        priority: int,
        slot_total: int,
    ) -> None:
        """Signal abort_event on strictly lower-priority active slots blocking this request."""
        same_slot_res = self._active_reservations.get(id_slot)
        if same_slot_res is not None and same_slot_res.priority > priority:
            same_slot_res.abort_event.set()

        other_usage = self._other_slots_usage(id_slot)
        needed = (other_usage + slot_total) - self.ctx_size
        if needed <= 0:
            return

        # Account for lower-or-equal idle resident tokens that can be evicted once active work clears
        tier1, _ = self._idle_reclaim_candidates(exclude_slot=id_slot, priority=priority)
        reclaimable_idle = sum(self._resident_cache_tokens[s] for s in tier1)
        effective_need = needed - reclaimable_idle
        if effective_need <= 0:
            return

        active_lower = sorted(
            (
                res
                for s, res in self._active_reservations.items()
                if s != id_slot and res.priority > priority
            ),
            key=lambda r: (-r.priority, -r.reserved_tokens, r.id_slot),
        )
        already_aborting = sum(
            res.reserved_tokens for res in active_lower if res.abort_event.is_set()
        )
        rem = effective_need - already_aborting
        for res in active_lower:
            if rem <= 0:
                break
            if not res.abort_event.is_set():
                res.abort_event.set()
                rem -= res.reserved_tokens

    def _release_unstarted_reservation(
        self,
        reservation: SlotReservation,
        previous_resident: tuple[int, str | None, int | None] | None,
    ) -> None:
        """Undo a reservation awarded to a waiter that aborted/cancelled before resuming."""
        current = self._active_reservations.get(reservation.id_slot)
        if current is None or current.reservation_id != reservation.reservation_id:
            return
        self._active_reservations.pop(reservation.id_slot, None)
        if previous_resident is not None:
            prev_toks, prev_key, prev_prio = previous_resident
            self._resident_cache_tokens[reservation.id_slot] = prev_toks
            self._resident_prefix_keys[reservation.id_slot] = prev_key
            if prev_prio is not None:
                self._resident_priorities[reservation.id_slot] = prev_prio
            else:
                self._resident_priorities.pop(reservation.id_slot, None)
        else:
            self._resident_cache_tokens[reservation.id_slot] = 0
            self._resident_prefix_keys[reservation.id_slot] = None
            self._resident_priorities.pop(reservation.id_slot, None)

    def _fail_quarantined_waiters(self, id_slot: int) -> None:
        """Immediately wake and fail any queued waiters targeting a newly quarantined slot."""
        remaining: list[_Waiter] = []
        for w in self._waiters:
            if w.id_slot == id_slot:
                w.error = SlotQuarantinedError(
                    f"Slot {id_slot} on {self.endpoint} is quarantined after unconfirmed server release"
                )
                w.ready_event.set()
            else:
                remaining.append(w)
        self._waiters = remaining

    def _dispatch_waiters(self) -> None:
        """Award reservations to eligible queued waiters in strict (priority, enqueue_seq) order."""
        if not self._waiters:
            return

        self._waiters.sort(key=lambda w: (w.priority, w.seq))
        still_waiting: list[_Waiter] = []
        for w in self._waiters:
            if w.abort_event is not None and w.abort_event.is_set():
                w.error = ReservationAbortedError(
                    f"Queued reservation for slot {w.id_slot} aborted before admission"
                )
                w.ready_event.set()
                continue
            if w.id_slot in self._quarantined_slots:
                w.error = SlotQuarantinedError(
                    f"Slot {w.id_slot} on {self.endpoint} is quarantined"
                )
                w.ready_event.set()
                continue

            admitted = self._try_admit_unlocked(
                id_slot=w.id_slot,
                priority=w.priority,
                slot_total=w.slot_total,
                prefix_key=w.prefix_key,
                abort_event=w.abort_event,
                preempt_lower_priority=w.preempt_lower_priority,
                higher_waiters=still_waiting,
            )
            if admitted is not None:
                res, prev_resident = admitted
                w.reservation = res
                w.previous_resident = prev_resident
                w.ready_event.set()
            else:
                if w.preempt_lower_priority:
                    self._signal_preemption(
                        id_slot=w.id_slot,
                        priority=w.priority,
                        slot_total=w.slot_total,
                    )
                still_waiting.append(w)
        self._waiters = still_waiting

    async def acquire_slot(
        self,
        *,
        id_slot: int,
        priority: int,
        prompt_tokens: int,
        output_tokens: int,
        thinking_tokens: int = 0,
        template_overhead: int = 128,
        prefix_key: str | None = None,
        shared_prefix_tokens: int = 0,
        abort_event: asyncio.Event | None = None,
        preempt_lower_priority: bool = True,
        timeout_sec: float | None = None,
    ) -> SlotReservation:
        """
        Reserve `id_slot` with prefix-aware unified KV admission and per-slot mutual exclusion.

        Raises:
            ContextBudgetExceededError: if single-slot total exceeds `per_slot_limit` or `ctx_size`.
            SlotQuarantinedError: if `id_slot` is currently quarantined.
            ReservationAbortedError: if `abort_event` is set before or while queued.
            QueueFullError: if waiter queue is at `max_queue_depth`.
            TimeoutError: if `timeout_sec` elapses before admission.
        """
        self._validate_slot(id_slot)
        slot_total = compute_slot_tokens(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            template_overhead=template_overhead,
            shared_prefix_tokens=shared_prefix_tokens,
        )
        if slot_total > self.per_slot_limit or slot_total > self.ctx_size:
            raise ContextBudgetExceededError(
                f"Slot {id_slot} request requires {slot_total} tokens "
                f"(prompt={prompt_tokens}, thinking={thinking_tokens}, output={output_tokens}, "
                f"template={template_overhead}), exceeding limit "
                f"(per_slot_limit={self.per_slot_limit}, ctx_size={self.ctx_size})"
            )
        if id_slot in self._quarantined_slots:
            raise SlotQuarantinedError(
                f"Slot {id_slot} on {self.endpoint} is quarantined after unconfirmed server release"
            )
        if abort_event is not None and abort_event.is_set():
            raise ReservationAbortedError(
                f"Reservation for slot {id_slot} aborted before admission"
            )

        admitted = self._try_admit_unlocked(
            id_slot=id_slot,
            priority=priority,
            slot_total=slot_total,
            prefix_key=prefix_key,
            abort_event=abort_event,
            preempt_lower_priority=preempt_lower_priority,
            higher_waiters=self._waiters,
        )
        if admitted is not None:
            return admitted[0]

        if len(self._waiters) >= self.max_queue_depth:
            raise QueueFullError(
                f"InferenceQueue on {self.endpoint} reached max_queue_depth={self.max_queue_depth}"
            )

        self._waiter_seq += 1
        waiter = _Waiter(
            priority=priority,
            seq=self._waiter_seq,
            id_slot=id_slot,
            slot_total=slot_total,
            prefix_key=prefix_key,
            abort_event=abort_event,
            preempt_lower_priority=preempt_lower_priority,
            ready_event=asyncio.Event(),
        )
        self._waiters.append(waiter)
        self._waiters.sort(key=lambda w: (w.priority, w.seq))

        if preempt_lower_priority:
            self._signal_preemption(
                id_slot=id_slot,
                priority=priority,
                slot_total=slot_total,
            )

        ready_task: asyncio.Task[bool] = asyncio.create_task(waiter.ready_event.wait())
        wait_tasks: set[asyncio.Task[bool]] = {ready_task}
        abort_task: asyncio.Task[bool] | None = None
        if abort_event is not None:
            abort_task = asyncio.create_task(abort_event.wait())
            wait_tasks.add(abort_task)

        try:
            await asyncio.wait(
                wait_tasks,
                timeout=timeout_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            if waiter.reservation is not None:
                self._release_unstarted_reservation(
                    waiter.reservation, waiter.previous_resident
                )
            self._dispatch_waiters()
            raise
        finally:
            for t in wait_tasks:
                if not t.done():
                    t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

        if waiter.error is not None:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            raise waiter.error

        if abort_event is not None and abort_event.is_set():
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            if waiter.reservation is not None:
                self._release_unstarted_reservation(
                    waiter.reservation, waiter.previous_resident
                )
            self._dispatch_waiters()
            raise ReservationAbortedError(
                f"Reservation for slot {id_slot} aborted while queued"
            )

        if waiter.reservation is not None:
            return waiter.reservation

        if waiter in self._waiters:
            self._waiters.remove(waiter)
        self._dispatch_waiters()
        raise TimeoutError(
            f"Timed out waiting for slot {id_slot} on {self.endpoint} after {timeout_sec}s"
        )

    async def _confirm_server_slot_release(
        self, id_slot: int, *, timeout_sec: float | None = None
    ) -> tuple[bool, float]:
        """Confirm server-side idle state via attached `slot_release_checker` or `LlamaServerClient`."""
        effective_timeout = (
            self.server_release_timeout_sec if timeout_sec is None else max(timeout_sec, 0.0)
        )
        t0 = time.perf_counter()
        if self._slot_release_checker is not None:
            try:
                raw = await asyncio.wait_for(
                    self._slot_release_checker(id_slot),
                    timeout=effective_timeout,
                )
            except Exception:  # noqa: BLE001 - fail closed into quarantine on any checker error/timeout
                return False, (time.perf_counter() - t0) * 1000.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(raw, tuple) and len(raw) == 2:
                return bool(raw[0]), float(raw[1])
            return bool(raw), elapsed_ms

        if self._client is not None:
            try:
                return await self._client.wait_slot_released(
                    id_slot,
                    timeout_sec=effective_timeout,
                    poll_interval_sec=self.poll_interval_sec,
                )
            except Exception:  # noqa: BLE001 - fail closed into quarantine on unexpected client error
                return False, (time.perf_counter() - t0) * 1000.0

        return False, 0.0

    def _record_released_metrics(
        self, reservation: SlotReservation, metrics: ReleaseMetrics
    ) -> None:
        self._last_release_metrics[reservation.id_slot] = metrics
        self._released_metrics_by_id[reservation.reservation_id] = metrics
        if len(self._released_metrics_by_id) > 128:
            oldest_key = next(iter(self._released_metrics_by_id))
            self._released_metrics_by_id.pop(oldest_key, None)

    async def release_slot(
        self,
        reservation: SlotReservation,
        *,
        aborted: bool = False,
        resident_tokens: int = 0,
        client_close_ms: float = 0.0,
    ) -> ReleaseMetrics:
        """
        Release an active slot reservation.

        When `aborted=True` and a server release checker or `LlamaServerClient` is attached,
        keeps the slot lock AND KV reservation held until the server confirms release (bounded
        by `server_release_timeout_sec`). If confirmation times out, quarantines the slot and
        retains its conservative KV reservation until cleared or verified idle.
        """
        if reservation.reservation_id in self._released_metrics_by_id:
            return self._released_metrics_by_id[reservation.reservation_id]

        current = self._active_reservations.get(reservation.id_slot)
        if current is None or current.reservation_id != reservation.reservation_id:
            return ReleaseMetrics(
                client_close_ms=max(float(client_close_ms), 0.0),
                server_release_ms=0.0,
                server_confirmed=not aborted,
                quarantined=reservation.id_slot in self._quarantined_slots,
            )

        if reservation.reservation_id in self._releasing_ids:
            return ReleaseMetrics(
                client_close_ms=max(float(client_close_ms), 0.0),
                server_release_ms=0.0,
                server_confirmed=False,
                quarantined=reservation.id_slot in self._quarantined_slots,
            )

        self._releasing_ids.add(reservation.reservation_id)
        self._release_hints.pop(reservation.reservation_id, None)
        clean_client_ms = max(float(client_close_ms), 0.0)
        has_server_checker = (
            self._slot_release_checker is not None or self._client is not None
        )

        server_confirmed = True
        server_release_ms = 0.0
        quarantined = False

        try:
            if aborted:
                if has_server_checker:
                    t_confirm = time.perf_counter()
                    try:
                        server_confirmed, server_release_ms = (
                            await self._confirm_server_slot_release(reservation.id_slot)
                        )
                    except asyncio.CancelledError:
                        # Server release was NOT confirmed before cancellation -> quarantine conservatively!
                        elapsed_ms = (time.perf_counter() - t_confirm) * 1000.0
                        self._active_reservations.pop(reservation.id_slot, None)
                        self._quarantined_slots.add(reservation.id_slot)
                        self._quarantined_tokens[reservation.id_slot] = (
                            reservation.reserved_tokens
                        )
                        self._resident_cache_tokens[reservation.id_slot] = 0
                        self._resident_prefix_keys[reservation.id_slot] = None
                        self._resident_priorities.pop(reservation.id_slot, None)
                        metrics = ReleaseMetrics(
                            client_close_ms=clean_client_ms,
                            server_release_ms=elapsed_ms,
                            server_confirmed=False,
                            quarantined=True,
                        )
                        self._record_released_metrics(reservation, metrics)
                        self._fail_quarantined_waiters(reservation.id_slot)
                        self._dispatch_waiters()
                        raise
                    if not server_confirmed:
                        quarantined = True
                else:
                    server_confirmed = False
                    server_release_ms = 0.0
                    quarantined = False

            self._active_reservations.pop(reservation.id_slot, None)
            if quarantined:
                self._quarantined_slots.add(reservation.id_slot)
                self._quarantined_tokens[reservation.id_slot] = reservation.reserved_tokens
                self._resident_cache_tokens[reservation.id_slot] = 0
                self._resident_prefix_keys[reservation.id_slot] = None
                self._resident_priorities.pop(reservation.id_slot, None)
            else:
                clamped_resident = max(
                    0, min(int(resident_tokens), self.per_slot_limit, self.ctx_size)
                )
                self._resident_cache_tokens[reservation.id_slot] = clamped_resident
                if clamped_resident > 0:
                    self._resident_prefix_keys[reservation.id_slot] = reservation.prefix_key
                    self._resident_priorities[reservation.id_slot] = reservation.priority
                else:
                    self._resident_prefix_keys[reservation.id_slot] = None
                    self._resident_priorities.pop(reservation.id_slot, None)

            metrics = ReleaseMetrics(
                client_close_ms=clean_client_ms,
                server_release_ms=server_release_ms,
                server_confirmed=server_confirmed,
                quarantined=quarantined,
            )
            self._record_released_metrics(reservation, metrics)

            if quarantined:
                self._fail_quarantined_waiters(reservation.id_slot)
            self._dispatch_waiters()
            return metrics
        finally:
            self._releasing_ids.discard(reservation.reservation_id)

    def set_release_hint(
        self,
        reservation: SlotReservation,
        *,
        aborted: bool | None = None,
        resident_tokens: int | None = None,
        client_close_ms: float = 0.0,
    ) -> None:
        """Record optional release metadata to be used automatically when `slot_session()` exits."""
        self._release_hints[reservation.reservation_id] = _ReleaseHint(
            aborted=aborted,
            resident_tokens=resident_tokens,
            client_close_ms=max(float(client_close_ms), 0.0),
        )

    @contextlib.asynccontextmanager
    async def slot_session(
        self,
        *,
        id_slot: int,
        priority: int,
        prompt_tokens: int,
        output_tokens: int,
        thinking_tokens: int = 0,
        template_overhead: int = 128,
        prefix_key: str | None = None,
        shared_prefix_tokens: int = 0,
        abort_event: asyncio.Event | None = None,
        preempt_lower_priority: bool = True,
        timeout_sec: float | None = None,
        resident_tokens_on_release: int = 0,
    ) -> AsyncIterator[SlotReservation]:
        """
        Async context manager pinning `id_slot` across multi-step sequences
        (e.g., Stage 1 -> Stage 2 on Slot 0, or 2-pass thinking-cap Executive on Slot 1).
        """
        reservation = await self.acquire_slot(
            id_slot=id_slot,
            priority=priority,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            template_overhead=template_overhead,
            prefix_key=prefix_key,
            shared_prefix_tokens=shared_prefix_tokens,
            abort_event=abort_event,
            preempt_lower_priority=preempt_lower_priority,
            timeout_sec=timeout_sec,
        )
        exc_occurred = False
        try:
            yield reservation
        except BaseException:
            exc_occurred = True
            raise
        finally:
            hint = self._release_hints.pop(reservation.reservation_id, None)
            if reservation.reservation_id not in self._released_metrics_by_id:
                aborted_flag = (
                    hint.aborted
                    if hint is not None and hint.aborted is not None
                    else (exc_occurred or reservation.abort_event.is_set())
                )
                resident = (
                    0
                    if aborted_flag
                    else (
                        hint.resident_tokens
                        if hint is not None and hint.resident_tokens is not None
                        else resident_tokens_on_release
                    )
                )
                close_ms = hint.client_close_ms if hint is not None else 0.0
                await self.release_slot(
                    reservation,
                    aborted=aborted_flag,
                    resident_tokens=resident,
                    client_close_ms=close_ms,
                )

    def clear_quarantine(self, id_slot: int, *, resident_tokens: int = 0) -> bool:
        """Manually clear quarantine on `id_slot` and dispatch any waiting requests."""
        self._validate_slot(id_slot)
        if id_slot not in self._quarantined_slots:
            return False
        self._quarantined_slots.discard(id_slot)
        self._quarantined_tokens.pop(id_slot, None)
        clamped = max(0, min(int(resident_tokens), self.per_slot_limit, self.ctx_size))
        self._resident_cache_tokens[id_slot] = clamped
        self._resident_prefix_keys[id_slot] = None
        self._resident_priorities.pop(id_slot, None)
        self._dispatch_waiters()
        return True

    async def probe_quarantined_slot(
        self, id_slot: int, *, timeout_sec: float = 0.0
    ) -> bool:
        """Probe the server for idle status on a quarantined slot; clears quarantine if confirmed idle."""
        self._validate_slot(id_slot)
        if id_slot not in self._quarantined_slots:
            return True
        if self._slot_release_checker is None and self._client is None:
            return False
        confirmed, _ = await self._confirm_server_slot_release(
            id_slot, timeout_sec=timeout_sec
        )
        if confirmed:
            self.clear_quarantine(id_slot, resident_tokens=0)
            return True
        return False

    def evict_resident_cache(self, id_slot: int | None = None) -> int:
        """Clear tracked idle resident cache on one slot (or all idle slots) and dispatch waiters."""
        slots = [id_slot] if id_slot is not None else list(range(self.parallel_slots))
        freed = 0
        for s in slots:
            self._validate_slot(s)
            if s in self._active_reservations or s in self._quarantined_slots:
                continue
            freed += self._resident_cache_tokens.get(s, 0)
            self._resident_cache_tokens[s] = 0
            self._resident_prefix_keys[s] = None
            self._resident_priorities.pop(s, None)
        if freed > 0:
            self._dispatch_waiters()
        return freed

    def snapshot_state(self) -> dict[str, Any]:
        """Diagnostic snapshot of active slots, resident/quarantined state, KV budget, and metrics."""
        return {
            "endpoint": self.endpoint,
            "parallel_slots": self.parallel_slots,
            "ctx_size": self.ctx_size,
            "per_slot_limit": self.per_slot_limit,
            "max_queue_depth": self.max_queue_depth,
            "active_slots": {
                slot_id: {
                    "reservation_id": res.reservation_id,
                    "priority": res.priority,
                    "reserved_tokens": res.reserved_tokens,
                    "prefix_key": res.prefix_key,
                    "aborted": res.abort_event.is_set(),
                }
                for slot_id, res in sorted(self._active_reservations.items())
            },
            "resident_cache_tokens": dict(sorted(self._resident_cache_tokens.items())),
            "resident_prefix_keys": dict(sorted(self._resident_prefix_keys.items())),
            "quarantined_slots": sorted(self._quarantined_slots),
            "quarantined_tokens": dict(sorted(self._quarantined_tokens.items())),
            "total_reserved_tokens": self.total_reserved_tokens(),
            "queue_depth": len(self._waiters),
            "last_release_metrics": dict(sorted(self._last_release_metrics.items())),
        }
