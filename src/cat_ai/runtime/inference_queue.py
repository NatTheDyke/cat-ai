"""
LLM context and slot admission adapter over `PriorityResourceAllocator` (ARCHITECTURE.md v2.3 §4.2, P10).

Translates cognitive inference sessions into atomic `(slot, kv_tokens)` requests on
`PriorityResourceAllocator` with zero competing shadow admission state:
- Unified priority tiers (`PRIORITY_CONTROL=0 < PERCEPTION=10 < EXECUTIVE_CONTINUATION=18 <
  EXECUTIVE=20 < EXECUTIVE_ASYNC=22 < WORKER=30 < CONSOLIDATION=40`) normalized into disjoint
  `SchedulingClass` reserves (`PERCEPTION`, `EXECUTIVE`, `WORKER`, `CONSOLIDATION`) (`C2`, `P2-C3`).
- Exclusive backend lifecycle adapter (`_LlamaSlotLifecycleAdapter`) confirming slot idle
  (`GET /slots`), logical KV erasure (`POST /slots/:id?action=erase`), backend lifetime identity,
  and `ambiguous_remote_op` quarantine fencing (`C1`, `P2-C1`, `P2-C2`).
- Birth-stamped `ContextValidationStamp` and `CacheEligibilityIdentity` for 5-checkpoint
  privacy/audience invalidation across queued, reserved, active, cached, and late-releasing states
  (`C3`, `P2-C4`).
- Separated external `abort_event` vs. `preempt_event` / `interrupt_event` with deterministic
  `InterruptionCause` precedence (`H4`).
- Safety-preserving `scheduler_mode` (`"legacy_pinned"` | `"dynamic_pooled"`): both modes execute
  over the same hardened `PriorityResourceAllocator` lifecycle, invalidation, and interruption engine.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from cat_ai.runtime.resource_allocator import (
    AllocationPreference,
    AllocationRequest,
    AllocatorQueueFullError,
    BudgetHint,
    ClassReserve,
    InfeasibleResourceDemandError,
    InterruptionCause,
    LeaseAbortedError,
    LeaseReleaseMetrics,
    NestedLeaseAcquisitionError,
    PoolReconciliationHaltedError,
    PreemptPolicy,
    PriorityResourceAllocator,
    ResourceAllocatorError,
    ResourceLease,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
    UnitQuarantinedError,
)

if TYPE_CHECKING:
    from cat_ai.config import ResourceSchedulerConfig, RoleModelConfig, ServerLaunchConfig
    from cat_ai.runtime.llama_client import LlamaServerClient, LlamaTimings

PRIORITY_CONTROL: int = 0
PRIORITY_PERCEPTION: int = 10
PRIORITY_EXECUTIVE_CONTINUATION: int = 18
PRIORITY_EXECUTIVE: int = 20
PRIORITY_EXECUTIVE_ASYNC: int = 22
PRIORITY_WORKER: int = 30
PRIORITY_CONSOLIDATION: int = 40

SchedulerMode = Literal["legacy_pinned", "dynamic_pooled"]


def scheduling_class_for_priority(priority: int) -> SchedulingClass:
    """Normalize fine-grained numeric priorities into disjoint reserve `SchedulingClass` bands."""
    if priority <= PRIORITY_PERCEPTION:
        return SchedulingClass.PERCEPTION
    if priority <= PRIORITY_EXECUTIVE_ASYNC:
        return SchedulingClass.EXECUTIVE
    if priority <= PRIORITY_WORKER:
        return SchedulingClass.WORKER
    return SchedulingClass.CONSOLIDATION


def default_preempt_policy_for_priority(priority: int) -> PreemptPolicy:
    """Default interruption policy per priority band when caller does not override."""
    if priority <= PRIORITY_EXECUTIVE_ASYNC:
        return "non_preemptible"
    if priority <= PRIORITY_WORKER:
        return "graceful_yield"
    return "hard_abort"


def estimate_prompt_tokens(chars: int, *, chars_per_token: float = 2.8) -> int:
    """Advisory prompt-token estimate from a character count (never a live admission proof)."""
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
    """Raised when an acquisition is aborted or invalidated before being admitted."""

    def __init__(
        self,
        message: str,
        *,
        cause: InterruptionCause = InterruptionCause.USER_CANCEL,
    ) -> None:
        super().__init__(message)
        self.cause = cause


@dataclass(frozen=True)
class CacheEligibilityIdentity:
    """
    Domain-specific KV cache compatibility key (`C3`).

    Two requests may reuse a warm cached slot ONLY when their stream, audience revision,
    allowed visibility scopes, capture policy, and invalidation epoch match exactly AND
    neither request carries `NO_STORE`.
    """

    stream_id: str
    audience_revision: int
    allowed_scopes: tuple[str, ...]
    capture_policy: str
    invalidation_epoch: int

    def compatible_with(self, cached: object) -> bool:
        if not isinstance(cached, CacheEligibilityIdentity):
            return False
        if self.capture_policy == "no_store" or cached.capture_policy == "no_store":
            return False
        return (
            self.stream_id == cached.stream_id
            and self.audience_revision == cached.audience_revision
            and self.allowed_scopes == cached.allowed_scopes
            and self.capture_policy == cached.capture_policy
            and self.invalidation_epoch == cached.invalidation_epoch
        )


@dataclass(frozen=True)
class ContextValidationStamp:
    """
    Birth-stamped dependency snapshot captured at candidate context assembly (`P2-C4`).

    Validated unchanged across all five checkpoints (Enqueue, Grant, Pre-Dispatch,
    Multi-Pass Continuation, and Post-Call Cache Retention). Never refreshed onto
    pre-built candidate prompts.
    """

    assembled_at_utc: datetime
    stream_id: str
    audience_revision: int
    capture_policy: str
    allowed_scopes: tuple[str, ...]
    source_dependency_ids: frozenset[str]
    content_expires_at: datetime | None
    birth_invalidation_epoch: int
    scope_tags: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def create(
        cls,
        *,
        stream_id: str,
        audience_revision: int,
        capture_policy: str,
        allowed_scopes: Collection[str],
        source_dependency_ids: Collection[str],
        content_expires_at: datetime | None,
        birth_invalidation_epoch: int,
        assembled_at_utc: datetime | None = None,
    ) -> ContextValidationStamp:
        src_ids = frozenset(str(s) for s in source_dependency_ids if s)
        tags = {f"stream:{stream_id}"}
        tags.update(f"src:{sid}" for sid in src_ids)
        now_utc = assembled_at_utc if assembled_at_utc is not None else datetime.now(UTC)
        return cls(
            assembled_at_utc=now_utc,
            stream_id=stream_id,
            audience_revision=audience_revision,
            capture_policy=str(capture_policy),
            allowed_scopes=tuple(sorted(set(allowed_scopes))),
            source_dependency_ids=src_ids,
            content_expires_at=content_expires_at,
            birth_invalidation_epoch=birth_invalidation_epoch,
            scope_tags=frozenset(tags),
        )


@dataclass(frozen=True)
class InputBudgetPlan:
    """Advisory upstream recall/prompt token budget snapshot derived from `BudgetHint`."""

    min_input_tokens: int
    recommended_input_tokens: int
    max_input_tokens: int
    immediately_available_input_tokens: int
    available_after_idle_input_tokens: int
    degraded: bool
    backend_epoch: int


@dataclass(frozen=True)
class SlotReservation:
    """Active exclusive reservation on one endpoint slot backed by a `ResourceLease`."""

    reservation_id: str
    endpoint: str
    id_slot: int
    priority: int
    reserved_tokens: int
    prefix_key: str | None
    abort_event: asyncio.Event
    acquired_at_mono: float
    granted_prompt_tokens: int = 0
    charged_tokens: int = 0
    preempt_event: asyncio.Event = field(default_factory=asyncio.Event)
    interrupt_event: asyncio.Event = field(default_factory=asyncio.Event)
    scheduling_class: SchedulingClass = SchedulingClass.EXECUTIVE
    backend_epoch: int = 1
    lease: ResourceLease | None = None

    def interruption_cause(self) -> InterruptionCause | None:
        """Return highest-precedence interruption cause on this reservation, if any."""
        if self.lease is not None:
            return self.lease.interruption_cause()
        if self.abort_event.is_set():
            return InterruptionCause.USER_CANCEL
        if self.preempt_event.is_set():
            return InterruptionCause.SCHEDULER_PREEMPT
        return None


@dataclass(frozen=True)
class ReleaseMetrics:
    """Telemetry returned by `InferenceQueue.release_slot()` separating client vs server release."""

    client_close_ms: float
    server_release_ms: float
    server_confirmed: bool
    quarantined: bool


@dataclass
class _ReleaseHint:
    aborted: bool | None = None
    resident_tokens: int | None = None
    client_close_ms: float = 0.0
    wipe_on_release: bool | None = None
    cache_identity: CacheEligibilityIdentity | None = None
    reported_occupancy: int | None = None
    ambiguous_remote_op: bool = False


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


class _LlamaSlotLifecycleAdapter:
    """
    Exclusive `ResourceLifecycleHooks` adapter for a controlled `llama-server` endpoint
    (`C1`, `P2-C1`, `P2-C2`).
    """

    def __init__(
        self,
        *,
        slot_release_checker: SlotReleaseChecker | None,
        client: LlamaServerClient | None,
        poll_interval_sec: float,
        strict_backend_hooks: bool = False,
        exclusive_ownership: bool = True,
        task_serialization_proven: bool = False,
        backend_epoch_provider: Callable[[], int] | None = None,
    ) -> None:
        self._slot_release_checker = slot_release_checker
        self._client = client
        self._poll_interval_sec = max(poll_interval_sec, 0.0)
        self._strict_backend_hooks = strict_backend_hooks
        self._exclusive_ownership = exclusive_ownership
        self._task_serialization_proven = task_serialization_proven
        self._backend_epoch_provider = backend_epoch_provider
        self._unconfirmed_remote_ops: dict[int, tuple[int, str]] = {}

    @property
    def has_live_client(self) -> bool:
        return self._client is not None and not self._client.is_mock_transport

    @property
    def is_strict(self) -> bool:
        return self._strict_backend_hooks or self.has_live_client

    def clear_for_backend_restart(self) -> None:
        self._unconfirmed_remote_ops.clear()

    async def confirm_unit_released(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        slot_id = int(unit_id)
        effective_timeout = max(timeout_sec, 0.0)
        t0 = time.perf_counter()
        if self._slot_release_checker is not None:
            try:
                raw = await asyncio.wait_for(
                    self._slot_release_checker(slot_id),
                    timeout=effective_timeout if effective_timeout > 0.0 else None,
                )
            except Exception:  # noqa: BLE001 - fail closed into quarantine on checker error/timeout
                return False, (time.perf_counter() - t0) * 1000.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(raw, tuple) and len(raw) == 2:
                return bool(raw[0]), float(raw[1])
            return bool(raw), elapsed_ms

        if self._client is not None:
            try:
                return await self._client.wait_slot_released(
                    slot_id,
                    timeout_sec=effective_timeout,
                    poll_interval_sec=self._poll_interval_sec,
                )
            except Exception:  # noqa: BLE001 - fail closed into quarantine on unexpected client error
                return False, (time.perf_counter() - t0) * 1000.0

        return False, 0.0

    async def evict_cached_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        slot_id = int(unit_id)
        if (
            self._backend_epoch_provider is not None
            and self._backend_epoch_provider() != backend_epoch
        ):
            # AUD-04: Never issue erase_slot on a stale pre-restart backend epoch.
            return True, 0.0
        if self._client is None:
            # No HTTP client attached (checker-only unit test fixture); no remote KV slot to erase.
            return True, 0.0

        t0 = time.perf_counter()
        timeout = max(timeout_sec, 0.05)
        try:
            confirmed, _n_erased, elapsed_ms = await self._client.erase_slot(
                slot_id, timeout_sec=timeout
            )
            if confirmed:
                prev = self._unconfirmed_remote_ops.get(slot_id)
                if prev is not None and prev[0] == backend_epoch:
                    self._unconfirmed_remote_ops.pop(slot_id, None)
                return True, elapsed_ms
            self._unconfirmed_remote_ops[slot_id] = (
                backend_epoch,
                f"erase:{slot_id}:{uuid4().hex}",
            )
            return False, elapsed_ms
        except (AssertionError, json.JSONDecodeError):
            # Legacy unstubbed httpx.MockTransport handlers crash on empty-body POST /slots/:id.
            # NEVER bypassed on live servers or when `strict_backend_hooks=True`.
            if self._client.is_mock_transport and not self.is_strict:
                return True, 0.0
            self._unconfirmed_remote_ops[slot_id] = (
                backend_epoch,
                f"erase:{slot_id}:{uuid4().hex}",
            )
            return False, (time.perf_counter() - t0) * 1000.0
        except Exception:  # noqa: BLE001 - fail closed into quarantine with ambiguous_remote_op
            self._unconfirmed_remote_ops[slot_id] = (
                backend_epoch,
                f"erase:{slot_id}:{uuid4().hex}",
            )
            return False, (time.perf_counter() - t0) * 1000.0

    async def probe_quarantined_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
        ambiguous_remote_op: bool,
    ) -> tuple[bool, bool]:
        slot_id = int(unit_id)
        # P2-C1 fencing: an unconfirmed remote mutating op CANNOT be cleared by an idle poll
        # + second erase alone without exclusive task-queue serialization proof or backend restart!
        if ambiguous_remote_op and (
            not self._exclusive_ownership or not self._task_serialization_proven
        ):
            return False, False
        if self._slot_release_checker is None and self._client is None:
            return False, False
        idle_confirmed, _ = await self.confirm_unit_released(
            slot_id, timeout_sec=timeout_sec, backend_epoch=backend_epoch
        )
        if not idle_confirmed:
            return False, False
        erased_confirmed, _ = await self.evict_cached_unit(
            slot_id, timeout_sec=max(timeout_sec, 0.25), backend_epoch=backend_epoch
        )
        return idle_confirmed, erased_confirmed


class InferenceQueue:
    """
    Endpoint-scoped LLM context & slot scheduler delegating all admission, reserve accounting,
    preemption, quarantine, and lifecycle invariants to `PriorityResourceAllocator`.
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
        allocator: PriorityResourceAllocator | None = None,
        scheduler_mode: SchedulerMode = "legacy_pinned",
        scheduler_config: ResourceSchedulerConfig | None = None,
        proven_inplace_peak_bound: bool | None = None,
        strict_backend_hooks: bool = False,
        backend_identity: str | None = None,
        exclusive_backend_ownership: bool = True,
        task_serialization_proven: bool = False,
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
        self.scheduler_mode: SchedulerMode = scheduler_mode
        self._scheduler_config = scheduler_config
        self._slot_release_checker = slot_release_checker
        self._client = client

        self.backend_id = f"llama:{self.endpoint}"
        self.kv_pool_id = f"llama:{self.endpoint}:kv_tokens"
        self.slot_pool_id = f"llama:{self.endpoint}:slot"

        aging_interval = (
            scheduler_config.aging_interval_sec if scheduler_config is not None else 10.0
        )
        self._allocator: PriorityResourceAllocator = (
            allocator
            if allocator is not None
            else PriorityResourceAllocator(
                max_queue_depth=max_queue_depth,
                aging_interval_sec=aging_interval,
            )
        )
        self._owns_allocator = allocator is None

        has_backend_hooks = slot_release_checker is not None or client is not None
        self._lifecycle_adapter: _LlamaSlotLifecycleAdapter | None = (
            _LlamaSlotLifecycleAdapter(
                slot_release_checker=slot_release_checker,
                client=client,
                poll_interval_sec=self.poll_interval_sec,
                strict_backend_hooks=strict_backend_hooks,
                exclusive_ownership=exclusive_backend_ownership,
                task_serialization_proven=task_serialization_proven,
                backend_epoch_provider=lambda: self._allocator.backend_epoch(self.backend_id),
            )
            if has_backend_hooks
            else None
        )

        # In pure in-memory tests (no backend hooks), warm suffix reuse operates in memory;
        # against a live server, respect explicit proven_inplace_peak_bound (default False until proved).
        effective_inplace_peak = (
            proven_inplace_peak_bound
            if proven_inplace_peak_bound is not None
            else (not has_backend_hooks)
        )
        self.proven_inplace_peak_bound = effective_inplace_peak

        # Register reserves ONLY in dynamic_pooled mode (`legacy_pinned` preserves fixed-slot parity
        # while still executing over the hardened lifecycle, invalidation, and interruption engine).
        kv_reserves, slot_reserves = self._compute_pool_reserves()
        self._allocator.register_scalar_pool(
            ScalarPoolSpec(
                resource_id=self.kv_pool_id,
                capacity=self.ctx_size,
                unit_name="tokens",
                reserves=kv_reserves,
            )
        )
        self._allocator.register_unit_pool(
            UnitPoolSpec(
                resource_id=self.slot_pool_id,
                unit_ids=tuple(range(self.parallel_slots)),
                reserves=slot_reserves,
                coupled_scalar_pool=self.kv_pool_id,
                release_timeout_sec=self.server_release_timeout_sec,
                hooks=self._lifecycle_adapter,
                backend_id=self.backend_id,
                proven_inplace_peak_bound=effective_inplace_peak,
            )
        )
        if backend_identity is not None:
            self._allocator.set_backend_identity(self.backend_id, backend_identity)

        # Thin reservation index keyed by lease_id (no competing capacity or slot-state tracking).
        self._reservations_by_id: dict[str, SlotReservation] = {}
        self._release_hints: dict[str, _ReleaseHint] = {}
        self._released_metrics_by_id: dict[str, ReleaseMetrics] = {}
        self._last_release_metrics: dict[int, ReleaseMetrics] = {}

    def _compute_pool_reserves(
        self,
    ) -> tuple[tuple[ClassReserve, ...], tuple[ClassReserve, ...]]:
        if self.scheduler_mode != "dynamic_pooled":
            return (), ()
        perc_tok = (
            self._scheduler_config.perception_reserve_tokens
            if self._scheduler_config is not None
            else 2560
        )
        exec_tok = (
            self._scheduler_config.executive_reserve_tokens
            if self._scheduler_config is not None
            else 5632
        )
        perc_slots = (
            self._scheduler_config.perception_reserved_slots
            if self._scheduler_config is not None
            else 1
        )
        exec_slots = (
            self._scheduler_config.executive_reserved_slots
            if self._scheduler_config is not None
            else 1
        )

        # Keep reserves feasible if a test initializes a compact custom ctx_size / parallel_slots.
        if perc_tok + exec_tok >= self.ctx_size:
            perc_tok = min(perc_tok, self.ctx_size // 4)
            exec_tok = min(exec_tok, self.ctx_size // 3)
        if self.parallel_slots == 1:
            perc_slots = 0
            exec_slots = 0
        elif self.parallel_slots == 2:
            perc_slots = min(perc_slots, 1)
            exec_slots = 0
        else:
            if perc_slots + exec_slots >= self.parallel_slots:
                exec_slots = max(self.parallel_slots - perc_slots - 1, 0)

        kv_reserves = tuple(
            r
            for r in (
                ClassReserve(SchedulingClass.PERCEPTION, perc_tok),
                ClassReserve(SchedulingClass.EXECUTIVE, exec_tok),
            )
            if r.reserved_units > 0
        )
        slot_reserves = tuple(
            r
            for r in (
                ClassReserve(SchedulingClass.PERCEPTION, perc_slots),
                ClassReserve(SchedulingClass.EXECUTIVE, exec_slots),
            )
            if r.reserved_units > 0
        )
        return kv_reserves, slot_reserves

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
        allocator: PriorityResourceAllocator | None = None,
        strict_backend_hooks: bool = False,
        backend_identity: str | None = None,
        proven_inplace_peak_bound: bool | None = None,
    ) -> InferenceQueue:
        """
        Construct an `InferenceQueue` from `ServerLaunchConfig`.

        Reconciles `H1`: when `kv_unified=True` and `kv_unified_per_slot=None`, uses
        `min(model_max_ctx, ctx_size)` rather than falling back to `ctx_size // parallel_slots`.
        """
        per_slot = server.effective_per_slot_limit()
        is_non_strict_mock = (
            not strict_backend_hooks and client is not None and client.is_mock_transport
        )
        effective_peak_bound = (
            proven_inplace_peak_bound
            if proven_inplace_peak_bound is not None
            else (True if is_non_strict_mock else server.proven_inplace_peak_bound)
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
            allocator=allocator,
            scheduler_mode=server.scheduler_mode,
            scheduler_config=server.scheduler,
            proven_inplace_peak_bound=effective_peak_bound,
            strict_backend_hooks=strict_backend_hooks,
            backend_identity=backend_identity,
        )

    @property
    def allocator(self) -> PriorityResourceAllocator:
        return self._allocator

    @property
    def backend_epoch(self) -> int:
        return self._allocator.backend_epoch(self.backend_id)

    @property
    def active_reservations(self) -> dict[int, SlotReservation]:
        out: dict[int, SlotReservation] = {}
        snap = self._allocator.snapshot_state()["unit_pools"][self.slot_pool_id]["units"]
        for lease_id, lease in self._allocator.active_leases.items():
            if self.slot_pool_id not in lease.assigned_units:
                continue
            slot_id = int(lease.assigned_unit(self.slot_pool_id))
            unit_snap = snap.get(str(slot_id))
            if unit_snap is None or unit_snap.get("lease_id") != lease_id:
                continue
            res = self._reservations_by_id.get(lease_id)
            if res is not None:
                out[slot_id] = res
        return out

    @property
    def resident_cache_tokens(self) -> dict[int, int]:
        snap = self._allocator.snapshot_state()["unit_pools"][self.slot_pool_id]["units"]
        return {
            s: (int(snap[str(s)]["scalar_charge"]) if snap[str(s)]["state"] == "cached" else 0)
            for s in range(self.parallel_slots)
        }

    @property
    def resident_prefix_keys(self) -> dict[int, str | None]:
        snap = self._allocator.snapshot_state()["unit_pools"][self.slot_pool_id]["units"]
        return {
            s: (snap[str(s)]["affinity_key"] if snap[str(s)]["state"] == "cached" else None)
            for s in range(self.parallel_slots)
        }

    @property
    def quarantined_slots(self) -> frozenset[int]:
        snap = self._allocator.snapshot_state()["unit_pools"][self.slot_pool_id]["units"]
        return frozenset(
            s for s in range(self.parallel_slots) if snap[str(s)]["state"] == "quarantined"
        )

    @property
    def queue_depth(self) -> int:
        return self._allocator.queue_depth

    @property
    def last_release_metrics(self) -> dict[int, ReleaseMetrics]:
        return dict(self._last_release_metrics)

    def _validate_slot(self, id_slot: int) -> None:
        if id_slot < 0 or id_slot >= self.parallel_slots:
            raise ValueError(
                f"Invalid id_slot={id_slot}; expected 0 <= id_slot < {self.parallel_slots}"
            )

    def total_reserved_tokens(self) -> int:
        """Total conservative KV tokens charged across active, releasing, evicting, cached, and quarantined slots."""
        return int(
            self._allocator.snapshot_state()["scalar_pools"][self.kv_pool_id]["total_charged"]
        )

    def current_invalidation_epoch(self, scope_tags: Collection[str] = ()) -> int:
        """Read current allocator invalidation epoch for birth-stamping `ContextValidationStamp`."""
        return self._allocator.scope_invalidation_epoch(frozenset(scope_tags))

    def stamp_context(
        self,
        *,
        stream_id: str,
        audience_revision: int,
        capture_policy: str,
        allowed_scopes: Collection[str],
        source_dependency_ids: Collection[str] = (),
        content_expires_at: datetime | None = None,
        assembled_at_utc: datetime | None = None,
    ) -> ContextValidationStamp:
        """Create a birth-stamped `ContextValidationStamp` bound to the current invalidation epoch."""
        src_ids = frozenset(str(s) for s in source_dependency_ids if s)
        tags = frozenset({f"stream:{stream_id}", *(f"src:{sid}" for sid in src_ids)})
        birth_epoch = self._allocator.scope_invalidation_epoch(tags)
        return ContextValidationStamp.create(
            stream_id=stream_id,
            audience_revision=audience_revision,
            capture_policy=capture_policy,
            allowed_scopes=allowed_scopes,
            source_dependency_ids=src_ids,
            content_expires_at=content_expires_at,
            birth_invalidation_epoch=birth_epoch,
            assembled_at_utc=assembled_at_utc,
        )

    def build_context_validator(
        self,
        stamp: ContextValidationStamp,
        *,
        is_fenced: Callable[[Collection[str]], bool] | None = None,
        current_audience_revision: Callable[[str], int] | None = None,
        now_provider: Callable[[], datetime] | None = None,
    ) -> Callable[[], InterruptionCause | None]:
        """Build a synchronous checkpoint validator for `stamp` (`P2-C4` checkpoints 1–5)."""

        def _validate() -> InterruptionCause | None:
            if (
                self._allocator.scope_invalidation_epoch(stamp.scope_tags)
                > stamp.birth_invalidation_epoch
            ):
                return InterruptionCause.PRIVACY_INVALIDATION
            if (
                is_fenced is not None
                and stamp.source_dependency_ids
                and is_fenced(stamp.source_dependency_ids)
            ):
                return InterruptionCause.PRIVACY_INVALIDATION
            if stamp.content_expires_at is not None:
                now_utc = now_provider() if now_provider is not None else datetime.now(UTC)
                if now_utc >= stamp.content_expires_at:
                    return InterruptionCause.PRIVACY_INVALIDATION
            if (
                current_audience_revision is not None
                and current_audience_revision(stamp.stream_id) != stamp.audience_revision
            ):
                return InterruptionCause.AUTH_REVOCATION
            return None

        return _validate

    def plan_input_budget(
        self,
        *,
        priority: int,
        role: RoleModelConfig | None = None,
        min_input_tokens: int | None = None,
        max_input_tokens: int | None = None,
        output_tokens: int | None = None,
        thinking_tokens: int = 0,
        template_overhead: int = 128,
        complexity: str | None = None,
    ) -> InputBudgetPlan:
        """
        Query an advisory non-authoritative input token budget for upstream recall/prompt sizing.
        Always clamped by `per_slot_limit`, `ctx_size`, and explicit bounded role policy limits.
        """
        out_tok = (
            output_tokens
            if output_tokens is not None
            else (role.max_tokens if role is not None else 1024)
        )
        think_tok = (
            thinking_tokens
            if thinking_tokens > 0 or role is None
            else role.reserved_thinking_tokens(complexity)
        )
        overhead = max(out_tok, 0) + max(think_tok, 0) + max(template_overhead, 0)

        role_min = role.min_input_tokens if role is not None else 512
        min_inp = max(min_input_tokens if min_input_tokens is not None else role_min, 128)

        caps: list[int] = [max(min(self.per_slot_limit, self.ctx_size) - overhead, min_inp)]
        if max_input_tokens is not None:
            caps.append(max_input_tokens)
        if role is not None:
            if role.max_input_tokens is not None:
                caps.append(role.max_input_tokens)
            if role.policy_max_input_tokens is not None:
                caps.append(role.policy_max_input_tokens)
        bounded_max_inp = max(min(caps), min_inp)

        sclass = scheduling_class_for_priority(priority)
        hint: BudgetHint = self._allocator.plan_budget(
            self.kv_pool_id,
            scheduling_class=sclass,
            base_priority=priority,
            min_units=min_inp + overhead,
            max_units=bounded_max_inp + overhead,
        )

        def _to_input(total_tok: int) -> int:
            return max(min(total_tok - overhead, bounded_max_inp), 0)

        rec_inp = max(min(_to_input(hint.recommended_units), bounded_max_inp), min_inp)
        return InputBudgetPlan(
            min_input_tokens=min_inp,
            recommended_input_tokens=rec_inp,
            max_input_tokens=bounded_max_inp,
            immediately_available_input_tokens=_to_input(hint.immediately_available),
            available_after_idle_input_tokens=_to_input(hint.available_after_idle_eviction),
            degraded=hint.degraded,
            backend_epoch=hint.backend_epoch,
        )

    def _map_release_metrics(self, lease_metrics: LeaseReleaseMetrics) -> ReleaseMetrics:
        return ReleaseMetrics(
            client_close_ms=lease_metrics.client_close_ms,
            server_release_ms=lease_metrics.backend_confirm_ms,
            server_confirmed=lease_metrics.backend_confirmed,
            quarantined=lease_metrics.quarantined,
        )

    async def acquire_slot(
        self,
        *,
        id_slot: int | None = None,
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
        min_prompt_tokens: int | None = None,
        preferred_slot: int | None = None,
        preempt_policy: PreemptPolicy | None = None,
        allocation_preference: AllocationPreference = "prefer_elastic",
        drain_grace_ms: float | None = None,
        wipe_on_release: bool = False,
        cache_identity: CacheEligibilityIdentity | None = None,
        context_stamp: ContextValidationStamp | None = None,
        validate_context: Callable[[], InterruptionCause | None] | None = None,
        telemetry_persistable: bool = True,
        requester: str | None = None,
        track_task_ownership: bool = False,
        parent_lease_id: str | None = None,
    ) -> SlotReservation:
        """
        Atomically acquire `(slot, kv_tokens)` via `PriorityResourceAllocator`.

        Raises:
            ContextBudgetExceededError: if minimum/single-slot total exceeds limits or feasible reserves.
            SlotQuarantinedError: if pinned slot (or all slots) are quarantined.
            ReservationAbortedError: if aborted or context-invalidated before/while queued.
            QueueFullError: if waiter queue is at `max_queue_depth`.
            NestedLeaseAcquisitionError: if caller task already owns a tracked `slot_session` lease.
            TimeoutError: if `timeout_sec` elapses before admission.
        """
        pinned_slot = id_slot
        if pinned_slot is not None:
            self._validate_slot(pinned_slot)
        elif self.scheduler_mode == "legacy_pinned":
            if preferred_slot is not None:
                self._validate_slot(preferred_slot)
                pinned_slot = preferred_slot
            else:
                raise ValueError("id_slot is required in legacy_pinned scheduler_mode")
        if preferred_slot is not None:
            self._validate_slot(preferred_slot)

        desired_total = compute_slot_tokens(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            template_overhead=template_overhead,
            shared_prefix_tokens=shared_prefix_tokens,
        )
        if min_prompt_tokens is not None:
            if min_prompt_tokens < 0 or min_prompt_tokens > prompt_tokens:
                raise ValueError(
                    f"min_prompt_tokens ({min_prompt_tokens}) must be in [0, {prompt_tokens}]"
                )
            min_total = compute_slot_tokens(
                prompt_tokens=min_prompt_tokens,
                output_tokens=output_tokens,
                thinking_tokens=thinking_tokens,
                template_overhead=template_overhead,
                shared_prefix_tokens=min(shared_prefix_tokens, min_prompt_tokens),
            )
            slot_cap = min(self.per_slot_limit, self.ctx_size)
            if min_total > slot_cap:
                raise ContextBudgetExceededError(
                    f"Minimum slot request requires {min_total} tokens "
                    f"(min_prompt={min_prompt_tokens}, thinking={thinking_tokens}, "
                    f"output={output_tokens}, template={template_overhead}), exceeding limit "
                    f"(per_slot_limit={self.per_slot_limit}, ctx_size={self.ctx_size})"
                )
            desired_total = min(max(desired_total, min_total), slot_cap)
        else:
            min_total = desired_total
            if desired_total > self.per_slot_limit or desired_total > self.ctx_size:
                raise ContextBudgetExceededError(
                    f"Slot {pinned_slot} request requires {desired_total} tokens "
                    f"(prompt={prompt_tokens}, thinking={thinking_tokens}, output={output_tokens}, "
                    f"template={template_overhead}), exceeding limit "
                    f"(per_slot_limit={self.per_slot_limit}, ctx_size={self.ctx_size})"
                )

        resolved_policy = (
            preempt_policy
            if preempt_policy is not None
            else default_preempt_policy_for_priority(priority)
        )
        resolved_grace_ms = (
            drain_grace_ms
            if drain_grace_ms is not None
            else (
                (
                    self._scheduler_config.worker_drain_grace_ms
                    if self._scheduler_config is not None
                    else 250.0
                )
                if self.scheduler_mode == "dynamic_pooled"
                else 0.0
            )
        )
        sclass = scheduling_class_for_priority(priority)

        reuse_pred: Callable[[Any], bool] | None = None
        if cache_identity is not None:
            reuse_pred = cache_identity.compatible_with

        birth_epoch = (
            context_stamp.birth_invalidation_epoch
            if context_stamp is not None
            else self._allocator.scope_invalidation_epoch(frozenset())
        )
        scope_tags = context_stamp.scope_tags if context_stamp is not None else frozenset()
        effective_wipe = wipe_on_release or (
            context_stamp is not None and context_stamp.capture_policy == "no_store"
        )
        effective_persist = telemetry_persistable and not (
            context_stamp is not None and context_stamp.capture_policy == "no_store"
        )

        req = AllocationRequest(
            requester=requester or f"prio:{priority}:slot:{pinned_slot}",
            scheduling_class=sclass,
            base_priority=priority,
            scalar_demands=(
                ScalarDemand(
                    resource_id=self.kv_pool_id,
                    min_units=min_total,
                    desired_units=desired_total,
                ),
            ),
            unit_demands=(
                UnitDemand(
                    resource_id=self.slot_pool_id,
                    count=1,
                    pinned_unit=pinned_slot,
                    preferred_unit=preferred_slot,
                    affinity_key=prefix_key,
                    reuse_eligible=reuse_pred,
                ),
            ),
            preempt_policy=resolved_policy,
            allocation_preference=allocation_preference,
            preempt_lower_priority=preempt_lower_priority,
            drain_grace_ms=resolved_grace_ms,
            abort_event=abort_event,
            timeout_sec=timeout_sec,
            wipe_on_release=effective_wipe,
            birth_invalidation_epoch=birth_epoch,
            scope_tags=scope_tags,
            validate_context=validate_context,
            telemetry_persistable=effective_persist,
            parent_lease_id=parent_lease_id,
            track_task_ownership=track_task_ownership,
        )

        try:
            lease = await self._allocator.acquire(req)
        except InfeasibleResourceDemandError as exc:
            raise ContextBudgetExceededError(str(exc)) from exc
        except UnitQuarantinedError as exc:
            raise SlotQuarantinedError(str(exc)) from exc
        except AllocatorQueueFullError as exc:
            raise QueueFullError(str(exc)) from exc
        except LeaseAbortedError as exc:
            raise ReservationAbortedError(str(exc), cause=exc.cause) from exc
        except PoolReconciliationHaltedError as exc:
            raise InferenceQueueError(str(exc)) from exc
        except NestedLeaseAcquisitionError:
            raise
        except ResourceAllocatorError as exc:
            raise InferenceQueueError(str(exc)) from exc

        assigned_slot = int(lease.assigned_unit(self.slot_pool_id))
        granted_total = lease.granted_scalar(self.kv_pool_id)
        charged_total = lease.charged_scalar(self.kv_pool_id)
        overhead = thinking_tokens + output_tokens + template_overhead
        granted_prompt = max(granted_total - overhead, 0)

        # H4 split: graceful_yield workers keep job-wide abort_event strictly untouched by
        # SCHEDULER_PREEMPT while listening on interrupt_event; legacy/hard_abort callers
        # observing `res.abort_event` continue to wake on both abort and preemption without
        # mutating any external Event passed in.
        exposed_abort = (
            lease.abort_event if resolved_policy == "graceful_yield" else lease.interrupt_event
        )
        res = SlotReservation(
            reservation_id=lease.lease_id,
            endpoint=self.endpoint,
            id_slot=assigned_slot,
            priority=priority,
            reserved_tokens=granted_total,
            prefix_key=prefix_key,
            abort_event=exposed_abort,
            acquired_at_mono=lease.acquired_at_mono,
            granted_prompt_tokens=granted_prompt,
            charged_tokens=charged_total,
            preempt_event=lease.preempt_event,
            interrupt_event=lease.interrupt_event,
            scheduling_class=sclass,
            backend_epoch=lease.backend_epoch,
            lease=lease,
        )
        self._reservations_by_id[lease.lease_id] = res
        return res

    def mark_reservation_active(self, reservation: SlotReservation) -> None:
        """
        Transition a granted reservation `reserved -> active` right before HTTP dispatch (`P2-C4`
        Checkpoint 3), re-running any attached `ContextValidationStamp` validator.
        """
        if reservation.lease is None:
            return
        try:
            reservation.lease.mark_active()
        except LeaseAbortedError as exc:
            raise ReservationAbortedError(str(exc), cause=exc.cause) from exc

    def report_completion_occupancy(
        self,
        reservation: SlotReservation,
        *,
        timings: LlamaTimings | None = None,
        prompt_tokens: int | None = None,
        predicted_tokens: int | None = None,
        shrink_min_floor: int | None = None,
    ) -> int | None:
        """
        Report backend-confirmed token occupancy from `LlamaTimings` (`P2-C2`, `P2-H1`).

        If total reported occupancy (`prompt_n + cache_n + predicted_n`) exceeds
        `reservation.reserved_tokens`, records it on the lease so release halts the pool
        fail-closed instead of folding over-grant usage into normal cache accounting.
        """
        if reservation.lease is None:
            return None
        total_occ: int | None = None
        if timings is not None:
            p_n = timings.prompt_n or 0
            c_n = timings.cache_n or 0
            pred_n = timings.predicted_n or 0
            if (
                timings.prompt_n is not None
                or timings.cache_n is not None
                or timings.predicted_n is not None
            ):
                total_occ = p_n + c_n + pred_n
        elif prompt_tokens is not None or predicted_tokens is not None:
            total_occ = max(prompt_tokens or 0, 0) + max(predicted_tokens or 0, 0)

        if total_occ is not None:
            hint = self._release_hints.setdefault(reservation.reservation_id, _ReleaseHint())
            prev_occ = hint.reported_occupancy or 0
            hint.reported_occupancy = max(prev_occ, total_occ)
            if shrink_min_floor is not None and total_occ <= reservation.reserved_tokens:
                reservation.lease.shrink_scalar(
                    self.kv_pool_id,
                    max(total_occ, shrink_min_floor),
                    min_occupied_floor=shrink_min_floor,
                )
        return total_occ

    async def release_slot(
        self,
        reservation: SlotReservation,
        *,
        aborted: bool = False,
        resident_tokens: int = 0,
        client_close_ms: float = 0.0,
        wipe_on_release: bool | None = None,
        cache_identity: CacheEligibilityIdentity | None = None,
        reported_occupancy: int | None = None,
        ambiguous_remote_op: bool = False,
    ) -> ReleaseMetrics:
        """
        Release an active slot reservation through `PriorityResourceAllocator`.
        Idempotent across duplicate calls; cancellation during backend confirmation
        quarantines the slot conservatively.
        """
        if reservation.reservation_id in self._released_metrics_by_id:
            return self._released_metrics_by_id[reservation.reservation_id]

        lease = reservation.lease
        if lease is None:
            return ReleaseMetrics(
                client_close_ms=max(float(client_close_ms), 0.0),
                server_release_ms=0.0,
                server_confirmed=not aborted,
                quarantined=reservation.id_slot in self.quarantined_slots,
            )

        hint = self._release_hints.pop(reservation.reservation_id, None)
        effective_reported = (
            reported_occupancy
            if reported_occupancy is not None
            else (hint.reported_occupancy if hint is not None else None)
        )
        effective_wipe = (
            wipe_on_release
            if wipe_on_release is not None
            else (
                hint.wipe_on_release
                if hint is not None and hint.wipe_on_release is not None
                else lease.wipe_on_release
            )
        )
        effective_cid = (
            cache_identity
            if cache_identity is not None
            else (hint.cache_identity if hint is not None else None)
        )
        effective_ambiguous = ambiguous_remote_op or (
            hint.ambiguous_remote_op if hint is not None else False
        )
        clamped_resident = (
            0
            if (aborted or effective_wipe)
            else max(0, min(int(resident_tokens), self.per_slot_limit, self.ctx_size))
        )

        lease.set_release_disposition(
            aborted=aborted,
            cached_scalars={self.kv_pool_id: clamped_resident} if clamped_resident > 0 else {},
            affinity_key=reservation.prefix_key if clamped_resident > 0 else None,
            cache_identity=effective_cid if clamped_resident > 0 else None,
            wipe_units=effective_wipe,
            client_close_ms=max(float(client_close_ms), 0.0),
            reported_occupancy=(
                {self.kv_pool_id: effective_reported} if effective_reported is not None else {}
            ),
            ambiguous_remote_op=effective_ambiguous,
        )

        try:
            lease_metrics = await self._allocator.release(lease)
        except asyncio.CancelledError:
            self._reservations_by_id.pop(reservation.reservation_id, None)
            snap_m = self._allocator._unit_pools[self.slot_pool_id].last_release_metrics.get(
                reservation.id_slot
            )
            if snap_m is not None:
                mapped = self._map_release_metrics(snap_m)
                self._record_released_metrics(reservation, mapped)
            raise

        self._reservations_by_id.pop(reservation.reservation_id, None)
        metrics = self._map_release_metrics(lease_metrics)
        self._record_released_metrics(reservation, metrics)
        return metrics

    def _record_released_metrics(
        self, reservation: SlotReservation, metrics: ReleaseMetrics
    ) -> None:
        self._last_release_metrics[reservation.id_slot] = metrics
        self._released_metrics_by_id[reservation.reservation_id] = metrics
        if len(self._released_metrics_by_id) > 128:
            oldest_key = next(iter(self._released_metrics_by_id))
            self._released_metrics_by_id.pop(oldest_key, None)

    def set_release_hint(
        self,
        reservation: SlotReservation,
        *,
        aborted: bool | None = None,
        resident_tokens: int | None = None,
        client_close_ms: float = 0.0,
        wipe_on_release: bool | None = None,
        cache_identity: CacheEligibilityIdentity | None = None,
        reported_occupancy: int | None = None,
        ambiguous_remote_op: bool = False,
    ) -> None:
        """Record optional release metadata to be consumed automatically when `slot_session()` exits."""
        existing = self._release_hints.get(reservation.reservation_id)
        merged_reported = (
            reported_occupancy
            if reported_occupancy is not None
            else (existing.reported_occupancy if existing is not None else None)
        )
        self._release_hints[reservation.reservation_id] = _ReleaseHint(
            aborted=aborted,
            resident_tokens=resident_tokens,
            client_close_ms=max(float(client_close_ms), 0.0),
            wipe_on_release=wipe_on_release,
            cache_identity=cache_identity,
            reported_occupancy=merged_reported,
            ambiguous_remote_op=ambiguous_remote_op
            or (existing.ambiguous_remote_op if existing is not None else False),
        )

    @contextlib.asynccontextmanager
    async def slot_session(
        self,
        *,
        id_slot: int | None = None,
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
        min_prompt_tokens: int | None = None,
        preferred_slot: int | None = None,
        preempt_policy: PreemptPolicy | None = None,
        allocation_preference: AllocationPreference = "prefer_elastic",
        drain_grace_ms: float | None = None,
        wipe_on_release: bool = False,
        cache_identity: CacheEligibilityIdentity | None = None,
        context_stamp: ContextValidationStamp | None = None,
        validate_context: Callable[[], InterruptionCause | None] | None = None,
        telemetry_persistable: bool = True,
        requester: str | None = None,
        track_task_ownership: bool = True,
        parent_lease_id: str | None = None,
    ) -> AsyncIterator[SlotReservation]:
        """
        Async context manager pinning one slot across multi-step sequences
        (e.g., Stage 1 -> Stage 2 or 2-pass thinking-cap Executive).
        Enforces `H5` task anti-nesting (`track_task_ownership=True` by default).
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
            min_prompt_tokens=min_prompt_tokens,
            preferred_slot=preferred_slot,
            preempt_policy=preempt_policy,
            allocation_preference=allocation_preference,
            drain_grace_ms=drain_grace_ms,
            wipe_on_release=wipe_on_release,
            cache_identity=cache_identity,
            context_stamp=context_stamp,
            validate_context=validate_context,
            telemetry_persistable=telemetry_persistable,
            requester=requester,
            track_task_ownership=track_task_ownership,
            parent_lease_id=parent_lease_id,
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
                    else (exc_occurred or reservation.interrupt_event.is_set())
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
                    wipe_on_release=hint.wipe_on_release if hint is not None else None,
                    cache_identity=hint.cache_identity if hint is not None else None,
                    reported_occupancy=hint.reported_occupancy if hint is not None else None,
                    ambiguous_remote_op=hint.ambiguous_remote_op if hint is not None else False,
                )

    def quarantine_slot(
        self,
        id_slot: int,
        *,
        charged_tokens: int = 0,
        ambiguous_remote_op: bool = False,
    ) -> bool:
        """Conservatively quarantine an idle slot via `PriorityResourceAllocator`."""
        self._validate_slot(id_slot)
        clamped = max(0, min(int(charged_tokens), self.per_slot_limit, self.ctx_size))
        return self._allocator.quarantine_unit(
            self.slot_pool_id,
            id_slot,
            charged_scalar=clamped,
            ambiguous_remote_op=ambiguous_remote_op,
        )

    def clear_quarantine(self, id_slot: int, *, resident_tokens: int = 0) -> bool:
        """Manually clear quarantine on `id_slot` and dispatch any waiting requests."""
        self._validate_slot(id_slot)
        clamped = max(0, min(int(resident_tokens), self.per_slot_limit, self.ctx_size))
        return self._allocator.clear_quarantine(self.slot_pool_id, id_slot, cached_scalar=clamped)

    async def probe_quarantined_slot(self, id_slot: int, *, timeout_sec: float = 0.0) -> bool:
        """Probe the backend for idle + erased status on a quarantined slot (`P2-C1` fenced)."""
        self._validate_slot(id_slot)
        return await self._allocator.probe_quarantined_unit(
            self.slot_pool_id, id_slot, timeout_sec=timeout_sec
        )

    def invalidate_scopes(
        self,
        *,
        scope_tags: Collection[str] | None = None,
        cause: InterruptionCause = InterruptionCause.PRIVACY_INVALIDATION,
        signal_active: bool = True,
        cancel_queued: bool = True,
    ) -> list[asyncio.Task[bool]]:
        """
        Synchronously invalidate queued, reserved, active, cached, and late-releasing scopes
        (`C3`, `P2-C4`), advancing the invalidation epoch and starting backend `erase_slot`
        reclamation on matching cached slots.
        """
        tags = frozenset(scope_tags) if scope_tags is not None else None
        return self._allocator.invalidate_scopes(
            scope_tags=tags,
            cause=cause,
            signal_active=signal_active,
            cancel_queued=cancel_queued,
        )

    def evict_resident_cache(
        self,
        id_slot: int | None = None,
        *,
        scope_tags: Collection[str] | None = None,
        cause: InterruptionCause = InterruptionCause.PRIVACY_INVALIDATION,
    ) -> int:
        """
        Invalidate/evict tracked idle resident cache on one slot (or matching/all idle slots).

        Note: when backend hooks are attached, eviction triggers async backend-confirmed
        `POST /slots/:id?action=erase` via `PriorityResourceAllocator` and does NOT credit
        freed capacity until backend confirmation returns (`C1`, `C3`).
        """
        if id_slot is not None:
            self._validate_slot(id_slot)
            snap_u = self._allocator.snapshot_state()["unit_pools"][self.slot_pool_id]["units"][
                str(id_slot)
            ]
            if snap_u["state"] != "cached":
                return 0
            tokens = int(snap_u["scalar_charge"])
            self._allocator._start_eviction(self.slot_pool_id, id_slot)
            self._allocator._dispatch_waiters()
            return tokens

        # Full or scope-filtered invalidation: bump epoch, block late cache retention, and
        # transition matching cached slots into `evicting` (sync-cleared only when hooks is None).
        before_tokens = sum(self.resident_cache_tokens.values())
        self.invalidate_scopes(
            scope_tags=scope_tags,
            cause=cause,
            signal_active=False,
            cancel_queued=False,
        )
        return before_tokens

    async def evict_resident_cache_async(
        self,
        id_slot: int | None = None,
    ) -> int:
        """Await backend-confirmed logical KV erasure (`POST /slots/:id?action=erase`) on idle slots."""
        if id_slot is not None:
            self._validate_slot(id_slot)
        return await self._allocator.evict_idle(self.slot_pool_id, unit_id=id_slot)

    def handle_backend_restart(self, *, new_identity: str | None = None) -> int:
        """
        Reconcile all slots cleanly after a controlled `llama-server` restart (`P2-C1`, §3.3).
        Advances `backend_epoch`, invalidates prior leases/caches, and clears quarantines.
        """
        if self._lifecycle_adapter is not None:
            self._lifecycle_adapter.clear_for_backend_restart()
        self._release_hints.clear()
        return self._allocator.handle_backend_restart(
            backend_id=self.backend_id,
            new_identity=new_identity,
        )

    async def aclose(self) -> None:
        """Cancel queued waiters, grace timers, and owned allocator background tasks cleanly."""
        self._release_hints.clear()
        if self._owns_allocator:
            await self._allocator.aclose()

    def snapshot_state(self) -> dict[str, Any]:
        """Diagnostic snapshot of active slots, resident/quarantined state, KV budget, and metrics."""
        alloc_snap = self._allocator.snapshot_state()
        up_snap = alloc_snap["unit_pools"][self.slot_pool_id]["units"]
        active = self.active_reservations
        quarantined_tokens = {
            s: int(up_snap[str(s)]["scalar_charge"])
            for s in range(self.parallel_slots)
            if up_snap[str(s)]["state"] == "quarantined"
        }
        return {
            "endpoint": self.endpoint,
            "scheduler_mode": self.scheduler_mode,
            "backend_epoch": self.backend_epoch,
            "parallel_slots": self.parallel_slots,
            "ctx_size": self.ctx_size,
            "per_slot_limit": self.per_slot_limit,
            "max_queue_depth": self.max_queue_depth,
            "active_slots": {
                slot_id: {
                    "reservation_id": res.reservation_id,
                    "priority": res.priority,
                    "scheduling_class": res.scheduling_class.name,
                    "reserved_tokens": res.reserved_tokens,
                    "charged_tokens": res.charged_tokens,
                    "prefix_key": res.prefix_key,
                    "aborted": res.abort_event.is_set(),
                    "preempted": res.preempt_event.is_set(),
                }
                for slot_id, res in sorted(active.items())
            },
            "unit_states": {s: up_snap[str(s)]["state"] for s in range(self.parallel_slots)},
            "resident_cache_tokens": dict(sorted(self.resident_cache_tokens.items())),
            "resident_prefix_keys": dict(sorted(self.resident_prefix_keys.items())),
            "quarantined_slots": sorted(self.quarantined_slots),
            "quarantined_tokens": dict(sorted(quarantined_tokens.items())),
            "total_reserved_tokens": self.total_reserved_tokens(),
            "queue_depth": self.queue_depth,
            "halted": self._allocator.is_pool_halted(self.kv_pool_id)
            or self._allocator.is_pool_halted(self.slot_pool_id),
            "last_release_metrics": dict(sorted(self._last_release_metrics.items())),
        }
