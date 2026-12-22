"""
Generic, domain-agnostic, in-process multi-resource allocator (`cat-ai` Step 1).

Implements atomic vector admission over `UnitPoolSpec` and `ScalarPoolSpec` pools with:
- Explicit backend-confirmed asynchronous unit lifecycle (`Available`, `Reserved`, `Active`,
  `Releasing`, `Cached`, `Evicting`, `Quarantined`) and remote-operation fencing (`C1`, `P2-C1`).
- Conservative transition-peak cache replacement accounting and fail-closed over-grant halt (`P2-C2`).
- Disjoint consumption-aware `SchedulingClass` reserves without double-withholding (`C2`, `P2-C3`).
- Opaque authorization/invalidation-epoch cache eligibility and multi-state invalidation (`C3`, `P2-C4`).
- Separated immutable `base_priority` vs. aged `effective_queue_priority` (`H2`), explicit
  `prefer_elastic` vs. `prefer_full` preemption policies (`H3`), typed `InterruptionCause`
  precedence (`H4`), and upfront feasibility + task/lease anti-nesting guards (`H5`).

Pure runtime mechanism: zero imports of `LlamaServerClient`, `RoleModelConfig`,
`InformationLabel`, `SqliteCognitiveStore`, `MCPRegistry`, or `security/*`.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import math
import time
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

ResourceId = str
UnitId = int | str
PreemptPolicy = Literal["non_preemptible", "graceful_yield", "hard_abort"]
AllocationPreference = Literal["prefer_elastic", "prefer_full"]
UnitState = Literal[
    "available",
    "reserved",
    "active",
    "releasing",
    "cached",
    "evicting",
    "quarantined",
]


class SchedulingClass(IntEnum):
    """Disjoint protected reserve classes (lower integer = higher protection)."""

    PERCEPTION = 1
    EXECUTIVE = 2
    WORKER = 3
    CONSOLIDATION = 4


class InterruptionCause(IntEnum):
    """Typed interruption causes ordered by deterministic precedence (lowest wins)."""

    PRIVACY_INVALIDATION = 10
    AUTH_REVOCATION = 20
    USER_CANCEL = 30
    DEADLINE_EXCEEDED = 40
    BACKEND_FAILURE = 50
    SCHEDULER_PREEMPT = 60


class ResourceAllocatorError(RuntimeError):
    """Base exception for generic resource allocator failures."""


class InfeasibleResourceDemandError(ResourceAllocatorError):
    """Raised when a request's minimum demand is invalid or can never fit pool constraints."""


class AllocatorQueueFullError(ResourceAllocatorError):
    """Raised when the waiter queue has reached `max_queue_depth`."""


class UnitQuarantinedError(ResourceAllocatorError):
    """Raised when attempting to pin a unit currently quarantined."""


class LeaseAbortedError(ResourceAllocatorError):
    """Raised when an acquisition is cancelled, invalidated, or aborted prior to grant."""

    def __init__(
        self,
        message: str,
        *,
        cause: InterruptionCause = InterruptionCause.USER_CANCEL,
    ) -> None:
        super().__init__(message)
        self.cause = cause


class NestedLeaseAcquisitionError(ResourceAllocatorError):
    """Raised when a task holding an active lease attempts another blocking acquire."""


class PoolReconciliationHaltedError(ResourceAllocatorError):
    """Raised when an accounting/over-grant violation has halted admissions pending reconciliation."""


@dataclass(frozen=True)
class ClassReserve:
    """Disjoint capacity reserve protecting `scheduling_class` from strictly lower classes."""

    scheduling_class: SchedulingClass
    reserved_units: int

    def __post_init__(self) -> None:
        if self.reserved_units < 0:
            raise ValueError("reserved_units must be >= 0")


@dataclass(frozen=True)
class ScalarPoolSpec:
    """Fungible/elastic scalar resource pool (e.g., KV tokens, future VRAM/RAM/CPU threads)."""

    resource_id: ResourceId
    capacity: int
    unit_name: str = "units"
    reserves: tuple[ClassReserve, ...] = ()

    def __post_init__(self) -> None:
        if not self.resource_id:
            raise ValueError("resource_id must be non-empty")
        if self.capacity <= 0:
            raise ValueError("capacity must be > 0")


@runtime_checkable
class ResourceLifecycleHooks(Protocol):
    """Backend lifecycle confirmation and logical cache invalidation hooks for a unit pool."""

    async def confirm_unit_released(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        """Confirm backend idle state for `unit_id`; return `(confirmed, elapsed_ms)`."""
        ...

    async def evict_cached_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        """Confirm backend logical cache erasure for `unit_id`; return `(confirmed, elapsed_ms)`."""
        ...

    async def probe_quarantined_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
        ambiguous_remote_op: bool,
    ) -> tuple[bool, bool]:
        """
        Reconcile a quarantined unit with the backend.
        Returns `(is_idle_and_fenced, cache_cleared)`. Both must be True to return to `available`.
        """
        ...


@dataclass(frozen=True)
class UnitPoolSpec:
    """Discrete exclusive unit pool (e.g., execution slots) with affinity and lifecycle hooks."""

    resource_id: ResourceId
    unit_ids: tuple[UnitId, ...]
    reserves: tuple[ClassReserve, ...] = ()
    coupled_scalar_pool: ResourceId | None = None
    release_timeout_sec: float = 5.0
    hooks: ResourceLifecycleHooks | None = None
    backend_id: str = "default"
    proven_inplace_peak_bound: bool = False

    def __post_init__(self) -> None:
        if not self.resource_id:
            raise ValueError("resource_id must be non-empty")
        if not self.unit_ids:
            raise ValueError("unit_ids must be non-empty")
        if len(set(self.unit_ids)) != len(self.unit_ids):
            raise ValueError("unit_ids must be unique")
        if self.release_timeout_sec < 0.0:
            raise ValueError("release_timeout_sec must be >= 0")


@dataclass(frozen=True)
class ScalarDemand:
    """Elastic scalar demand `[min_units, desired_units]` on a registered `ScalarPoolSpec`."""

    resource_id: ResourceId
    min_units: int
    desired_units: int

    def __post_init__(self) -> None:
        if self.min_units <= 0:
            raise ValueError("min_units must be > 0")
        if self.desired_units < self.min_units:
            raise ValueError("desired_units must be >= min_units")


@dataclass(frozen=True)
class UnitDemand:
    """Exclusive discrete unit demand on a registered `UnitPoolSpec` (v1: `count == 1`)."""

    resource_id: ResourceId
    count: int = 1
    pinned_unit: UnitId | None = None
    preferred_unit: UnitId | None = None
    affinity_key: str | None = None
    reuse_eligible: Callable[[Any], bool] | None = None

    def __post_init__(self) -> None:
        if self.count != 1:
            raise ValueError("UnitDemand.count must be 1 in v1")


@dataclass(frozen=True)
class AllocationRequest:
    """
    Atomic request for one unit and an elastic amount of its coupled scalar pool, evaluated
    all-or-nothing.

    Exactly one `UnitDemand` and one `ScalarDemand`, on the scalar pool coupled to that unit
    pool (the `InferenceQueue` shape: one slot plus its KV tokens). An allocator may hold several
    such pool pairs, but a request never spans two of them.
    """

    requester: str
    scheduling_class: SchedulingClass
    base_priority: int
    scalar_demands: tuple[ScalarDemand, ...] = ()
    unit_demands: tuple[UnitDemand, ...] = ()
    preempt_policy: PreemptPolicy = "non_preemptible"
    allocation_preference: AllocationPreference = "prefer_elastic"
    preempt_lower_priority: bool = True
    drain_grace_ms: float = 0.0
    abort_event: asyncio.Event | None = None
    timeout_sec: float | None = None
    wipe_on_release: bool = False
    birth_invalidation_epoch: int = 0
    scope_tags: frozenset[str] = frozenset()
    validate_context: Callable[[], InterruptionCause | None] | None = None
    telemetry_persistable: bool = True
    parent_lease_id: str | None = None
    track_task_ownership: bool = True

    def __post_init__(self) -> None:
        if len(self.unit_demands) != 1 or len(self.scalar_demands) != 1:
            raise ValueError(
                "AllocationRequest needs exactly one UnitDemand and one ScalarDemand "
                f"(got {len(self.unit_demands)} and {len(self.scalar_demands)})"
            )


@dataclass(frozen=True)
class BudgetHint:
    """Non-authoritative point-in-time capacity snapshot for upstream prompt/batch sizing."""

    resource_id: ResourceId
    snapshot_seq: int
    backend_epoch: int
    pool_capacity: int
    effective_ceiling: int
    immediately_available: int
    available_after_idle_eviction: int
    available_with_hard_preempt: int
    recommended_units: int
    degraded: bool = False


@dataclass(frozen=True)
class LeaseReleaseMetrics:
    """Backend release and invalidation telemetry separating client close vs. backend confirm."""

    client_close_ms: float
    backend_confirm_ms: float
    backend_confirmed: bool
    quarantined: bool
    evicted_units: int = 0


@dataclass(frozen=True)
class AllocationTelemetryEvent:
    """Privacy-safe, content-free structured resource metric (recorded only if persistable)."""

    timestamp_mono: float
    requester: str
    scheduling_class: int
    base_priority: int
    preference: AllocationPreference
    backend_epoch: int
    requested_min: dict[ResourceId, int]
    requested_desired: dict[ResourceId, int]
    granted_scalars: dict[ResourceId, int]
    assigned_units: dict[ResourceId, UnitId]
    admission_wait_ms: float
    outcome: Literal["granted", "released", "aborted", "preempted", "quarantined", "unknown"]
    interruption_cause: str | None = None


@dataclass
class _ReleaseDisposition:
    aborted: bool | None = None
    cached_scalars: dict[ResourceId, int] = field(default_factory=dict)
    affinity_key: str | None = None
    cache_identity: Any = None
    wipe_units: bool = False
    client_close_ms: float = 0.0
    reported_occupancy: dict[ResourceId, int] = field(default_factory=dict)
    ambiguous_remote_op: bool = False
    remote_op_id: str | None = None


class ResourceLease:
    """Active multi-resource entitlement with separated cancel vs. preemption signals."""

    def __init__(
        self,
        *,
        allocator: PriorityResourceAllocator,
        lease_id: str,
        requester: str,
        scheduling_class: SchedulingClass,
        base_priority: int,
        preempt_policy: PreemptPolicy,
        backend_epoch: int,
        backend_epochs: dict[ResourceId, int] | None = None,
        birth_invalidation_epoch: int,
        scope_tags: frozenset[str],
        granted_scalars: dict[ResourceId, int],
        charged_scalars: dict[ResourceId, int],
        assigned_units: dict[ResourceId, UnitId],
        abort_event: asyncio.Event | None,
        wipe_on_release: bool,
        validate_context: Callable[[], InterruptionCause | None] | None,
        telemetry_persistable: bool,
        owner_task: asyncio.Task[Any] | None,
        acquired_at_mono: float,
    ) -> None:
        self._allocator = allocator
        self.lease_id = lease_id
        self.requester = requester
        self.scheduling_class = scheduling_class
        self.base_priority = base_priority
        self.preempt_policy = preempt_policy
        self.backend_epoch = backend_epoch
        self._backend_epochs: dict[ResourceId, int] = (
            dict(backend_epochs) if backend_epochs is not None else {}
        )
        self.birth_invalidation_epoch = birth_invalidation_epoch
        self.scope_tags = scope_tags
        self._granted_scalars = dict(granted_scalars)
        self._charged_scalars = dict(charged_scalars)
        self._assigned_units = dict(assigned_units)
        self._external_abort_event: asyncio.Event | None = abort_event
        self.abort_event = asyncio.Event()
        self.preempt_event = asyncio.Event()
        self.interrupt_event = asyncio.Event()
        self._internal_abort_set: bool = False
        self.wipe_on_release = wipe_on_release
        self._validate_context = validate_context
        self.telemetry_persistable = telemetry_persistable
        self._owner_task_ref: weakref.ref[asyncio.Task[Any]] | None = (
            weakref.ref(owner_task) if owner_task is not None else None
        )
        self.acquired_at_mono = acquired_at_mono

        self._causes: list[InterruptionCause] = []
        self._cache_invalidated: bool = False
        self._cache_invalidation_cause: InterruptionCause | None = None
        self._inherited_cache_scopes: dict[
            tuple[ResourceId, UnitId], tuple[frozenset[str], int]
        ] = {}
        self._active: bool = False
        self._released: bool = False
        self._releasing: bool = False
        self._disposition = _ReleaseDisposition(wipe_units=wipe_on_release)
        self._bridge_task: asyncio.Task[None] | None = None

        if self._external_abort_event is not None and self._external_abort_event.is_set():
            self.record_interruption(InterruptionCause.USER_CANCEL)
        else:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                self._bridge_task = loop.create_task(self._watch_external_abort())

    async def _watch_external_abort(self) -> None:
        try:
            if self._external_abort_event is not None:
                await self._external_abort_event.wait()
                self.record_interruption(InterruptionCause.USER_CANCEL)
            else:
                await self.abort_event.wait()
                # REA6-02: Only synthesize USER_CANCEL when caller set `lease.abort_event`
                # directly; internal interruptions (BACKEND_FAILURE / DEADLINE_EXCEEDED) set
                # `_internal_abort_set = True` and must NEVER be clobbered to USER_CANCEL!
                if not self._internal_abort_set:
                    self.record_interruption(InterruptionCause.USER_CANCEL)
        except asyncio.CancelledError:
            return

    async def cleanup_bridges(self) -> None:
        """Cancel and await derived abort-bridge task so zero tasks or listeners leak."""
        task = self._bridge_task
        self._bridge_task = None
        if task is not None:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_released(self) -> bool:
        return self._released

    @property
    def cache_invalidated(self) -> bool:
        return self._cache_invalidated

    @property
    def granted_scalars(self) -> dict[ResourceId, int]:
        return dict(self._granted_scalars)

    @property
    def charged_scalars(self) -> dict[ResourceId, int]:
        return dict(self._charged_scalars)

    @property
    def assigned_units(self) -> dict[ResourceId, UnitId]:
        return dict(self._assigned_units)

    def granted_scalar(self, resource_id: ResourceId) -> int:
        return self._granted_scalars[resource_id]

    def charged_scalar(self, resource_id: ResourceId) -> int:
        return self._charged_scalars[resource_id]

    def assigned_unit(self, resource_id: ResourceId) -> UnitId:
        return self._assigned_units[resource_id]

    def backend_epoch_for(self, resource_id: ResourceId) -> int:
        return self._backend_epochs.get(resource_id, self.backend_epoch)

    def record_interruption(self, cause: InterruptionCause) -> None:
        """Record a typed interruption cause and fire the appropriate event(s)."""
        if cause not in self._causes:
            self._causes.append(cause)
        if cause == InterruptionCause.SCHEDULER_PREEMPT:
            self.preempt_event.set()
        else:
            self._internal_abort_set = True
            self.abort_event.set()
        if cause in (
            InterruptionCause.PRIVACY_INVALIDATION,
            InterruptionCause.AUTH_REVOCATION,
            InterruptionCause.BACKEND_FAILURE,
        ):
            self._cache_invalidated = True
            self._cache_invalidation_cause = (
                cause
                if self._cache_invalidation_cause is None
                else min(self._cache_invalidation_cause, cause)
            )
        self.interrupt_event.set()

    def interruption_cause(self) -> InterruptionCause | None:
        """Return the highest-precedence interruption cause (lowest enum value), or None."""
        causes = list(self._causes)
        if (
            self._external_abort_event is not None
            and self._external_abort_event.is_set()
            and InterruptionCause.USER_CANCEL not in causes
        ):
            causes.append(InterruptionCause.USER_CANCEL)
        if (
            self.abort_event.is_set()
            and not self._internal_abort_set
            and not any(c != InterruptionCause.SCHEDULER_PREEMPT for c in causes)
        ):
            causes.append(InterruptionCause.USER_CANCEL)
        if self.preempt_event.is_set() and InterruptionCause.SCHEDULER_PREEMPT not in causes:
            causes.append(InterruptionCause.SCHEDULER_PREEMPT)
        if not causes:
            return None
        return min(causes)

    def mark_active(self) -> None:
        """Transition assigned units from `reserved` to `active` after pre-dispatch validation."""
        self._allocator._mark_lease_active(self)

    def shrink_scalar(
        self,
        resource_id: ResourceId,
        new_units: int,
        *,
        min_occupied_floor: int = 1,
    ) -> None:
        """Monotonically release genuinely unused reserved headroom above `min_occupied_floor`."""
        self._allocator.shrink_lease_scalar(
            self, resource_id, new_units, min_occupied_floor=min_occupied_floor
        )

    def set_release_disposition(
        self,
        *,
        aborted: bool | None = None,
        cached_scalars: dict[ResourceId, int] | None = None,
        affinity_key: str | None = None,
        cache_identity: Any = None,
        wipe_units: bool | None = None,
        client_close_ms: float = 0.0,
        reported_occupancy: dict[ResourceId, int] | None = None,
        ambiguous_remote_op: bool = False,
        remote_op_id: str | None = None,
    ) -> None:
        """Record release disposition consumed when `release()` / `lease()` exits."""
        self._disposition = _ReleaseDisposition(
            aborted=aborted,
            cached_scalars=dict(cached_scalars) if cached_scalars is not None else {},
            affinity_key=affinity_key,
            cache_identity=cache_identity,
            wipe_units=self.wipe_on_release if wipe_units is None else wipe_units,
            client_close_ms=max(float(client_close_ms), 0.0),
            reported_occupancy=dict(reported_occupancy) if reported_occupancy is not None else {},
            ambiguous_remote_op=ambiguous_remote_op,
            remote_op_id=remote_op_id,
        )


@dataclass
class _UnitSlot:
    unit_id: UnitId
    state: UnitState = "available"
    lease_id: str | None = None
    reclaim_id: str | None = None
    owner_class: SchedulingClass | None = None
    base_priority: int | None = None
    affinity_key: str | None = None
    cache_identity: Any = None
    cached_invalidation_epoch: int = 0
    scope_tags: frozenset[str] = frozenset()
    scalar_charge: int = 0
    last_used_mono: float = 0.0
    ambiguous_remote_op: bool = False
    remote_op_id: str | None = None
    backend_epoch: int = 1
    previous_cached_snapshot: tuple[Any, ...] | None = None


@dataclass
class _ScalarPoolState:
    spec: ScalarPoolSpec
    reserves_by_class: dict[SchedulingClass, int]
    # Uncoupled active scalar charges (for scalar pools not bound to a unit pool):
    uncoupled_charges: dict[str, tuple[SchedulingClass, int]] = field(default_factory=dict)


@dataclass
class _UnitPoolState:
    spec: UnitPoolSpec
    reserves_by_class: dict[SchedulingClass, int]
    units: dict[UnitId, _UnitSlot]
    last_release_metrics: dict[UnitId, LeaseReleaseMetrics] = field(default_factory=dict)


@dataclass
class _AllocatorWaiter:
    waiter_id: str
    request: AllocationRequest
    seq: int
    enqueued_at_mono: float
    deadline_mono: float | None
    owner_task: asyncio.Task[Any] | None
    ready_event: asyncio.Event
    invalidation_event: asyncio.Event
    lease: ResourceLease | None = None
    error: ResourceAllocatorError | None = None
    grace_task: asyncio.Task[None] | None = None
    grace_armed_for_victims: frozenset[str] = frozenset()


def _aggregate_reserves(reserves: tuple[ClassReserve, ...]) -> dict[SchedulingClass, int]:
    out: dict[SchedulingClass, int] = {}
    for r in reserves:
        out[r.scheduling_class] = out.get(r.scheduling_class, 0) + r.reserved_units
    return out


class PriorityResourceAllocator:
    """
    In-process atomic multi-resource scheduler over `UnitPoolSpec` and `ScalarPoolSpec`.

    Every accounting transition runs synchronously without awaiting I/O; asynchronous
    backend confirmation and logical cache erasure run outside admission critical sections.
    """

    def __init__(
        self,
        *,
        max_queue_depth: int = 64,
        aging_interval_sec: float = 10.0,
        aging_step: int = 2,
        aging_floor_by_class: dict[SchedulingClass, int] | None = None,
        max_telemetry_events: int = 256,
    ) -> None:
        if max_queue_depth < 0:
            raise ValueError("max_queue_depth must be >= 0")
        if aging_interval_sec <= 0.0:
            raise ValueError("aging_interval_sec must be > 0")
        if aging_step < 0:
            raise ValueError("aging_step must be >= 0")

        self.max_queue_depth = max_queue_depth
        self.aging_interval_sec = aging_interval_sec
        self.aging_step = aging_step
        self._aging_floor_by_class: dict[SchedulingClass, int] = (
            dict(aging_floor_by_class)
            if aging_floor_by_class is not None
            else {
                SchedulingClass.PERCEPTION: 10,
                SchedulingClass.EXECUTIVE: 18,
                SchedulingClass.WORKER: 20,
                SchedulingClass.CONSOLIDATION: 30,
            }
        )

        self._scalar_pools: dict[ResourceId, _ScalarPoolState] = {}
        self._unit_pools: dict[ResourceId, _UnitPoolState] = {}
        self._scalar_to_unit_pool: dict[ResourceId, ResourceId] = {}
        self._active_leases: dict[str, ResourceLease] = {}
        self._released_metrics_by_id: dict[str, LeaseReleaseMetrics] = {}
        # REA11-03: WeakKeyDictionary keyed by live asyncio.Task objects prevents recycled
        # CPython `id(task)` memory addresses from causing false NestedLeaseAcquisitionError!
        self._task_owned_leases: weakref.WeakKeyDictionary[asyncio.Task[Any], set[str]] = (
            weakref.WeakKeyDictionary()
        )
        self._waiters: list[_AllocatorWaiter] = []
        self._waiter_seq: int = 0
        self._snapshot_seq: int = 0

        self._global_invalidation_epoch: int = 0
        self._invalidation_seq: int = 0
        self._scope_invalidation_epochs: dict[str, int] = {}
        self._backend_epochs: dict[str, int] = {"default": 1}
        self._backend_identities: dict[str, str] = {"default": "initial"}
        self._halted_pools: dict[ResourceId, str] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._telemetry: deque[AllocationTelemetryEvent] = deque(maxlen=max_telemetry_events)
        self._closed: bool = False

    # ------------------------------------------------------------------
    # Pool registration & epochs
    # ------------------------------------------------------------------

    @property
    def global_invalidation_epoch(self) -> int:
        return self._global_invalidation_epoch

    @property
    def queue_depth(self) -> int:
        return len(self._waiters)

    @property
    def active_leases(self) -> dict[str, ResourceLease]:
        return dict(self._active_leases)

    @property
    def telemetry_events(self) -> tuple[AllocationTelemetryEvent, ...]:
        return tuple(self._telemetry)

    def backend_epoch(self, backend_id: str = "default") -> int:
        return self._backend_epochs.get(backend_id, 1)

    def backend_identity(self, backend_id: str = "default") -> str:
        return self._backend_identities.get(backend_id, "initial")

    def scope_invalidation_epoch(self, scope_tags: frozenset[str] = frozenset()) -> int:
        """Return max(global epoch, all matching scope tag epochs)."""
        ep = self._global_invalidation_epoch
        for tag in scope_tags:
            tag_ep = self._scope_invalidation_epochs.get(tag, 0)
            ep = max(ep, tag_ep)
        return ep

    def register_scalar_pool(self, spec: ScalarPoolSpec) -> None:
        if spec.resource_id in self._scalar_pools or spec.resource_id in self._unit_pools:
            raise ValueError(f"Resource pool {spec.resource_id!r} already registered")
        reserves = _aggregate_reserves(spec.reserves)
        if sum(reserves.values()) > spec.capacity:
            raise ValueError(
                f"Sum of class reserves ({sum(reserves.values())}) exceeds capacity ({spec.capacity})"
            )
        self._scalar_pools[spec.resource_id] = _ScalarPoolState(
            spec=spec, reserves_by_class=reserves
        )
        self._snapshot_seq += 1

    def register_unit_pool(self, spec: UnitPoolSpec) -> None:
        if spec.resource_id in self._unit_pools or spec.resource_id in self._scalar_pools:
            raise ValueError(f"Resource pool {spec.resource_id!r} already registered")
        reserves = _aggregate_reserves(spec.reserves)
        if sum(reserves.values()) > len(spec.unit_ids):
            raise ValueError(
                f"Sum of unit reserves ({sum(reserves.values())}) exceeds units ({len(spec.unit_ids)})"
            )
        if spec.coupled_scalar_pool is None:
            raise ValueError(f"Unit pool {spec.resource_id!r} needs a coupled_scalar_pool")
        if spec.coupled_scalar_pool is not None:
            if spec.coupled_scalar_pool not in self._scalar_pools:
                raise ValueError(
                    f"Coupled scalar pool {spec.coupled_scalar_pool!r} must be registered first"
                )
            if spec.coupled_scalar_pool in self._scalar_to_unit_pool:
                raise ValueError(
                    f"Scalar pool {spec.coupled_scalar_pool!r} is already coupled to another unit pool"
                )
            self._scalar_to_unit_pool[spec.coupled_scalar_pool] = spec.resource_id

        self._backend_epochs.setdefault(spec.backend_id, 1)
        self._backend_identities.setdefault(spec.backend_id, "initial")
        b_epoch = self._backend_epochs[spec.backend_id]
        units = {uid: _UnitSlot(unit_id=uid, backend_epoch=b_epoch) for uid in spec.unit_ids}
        self._unit_pools[spec.resource_id] = _UnitPoolState(
            spec=spec, reserves_by_class=reserves, units=units
        )
        self._snapshot_seq += 1

    def set_backend_identity(self, backend_id: str, identity: str) -> None:
        """Record the initial or current backend identity for `backend_id`."""
        self._backend_epochs.setdefault(backend_id, 1)
        self._backend_identities[backend_id] = identity

    def has_pool(self, resource_id: ResourceId) -> bool:
        return resource_id in self._scalar_pools or resource_id in self._unit_pools

    def halt_pool(self, resource_id: ResourceId, reason: str) -> None:
        """Fail-closed halt of new admissions on `resource_id` after an accounting violation."""
        self._halted_pools[resource_id] = reason
        self._snapshot_seq += 1
        self._fail_halted_waiters(resource_id)

    def _fail_halted_waiters(self, resource_id: ResourceId) -> None:
        """Cancel grace timers and fail queued waiters targeting halted `resource_id` (`REA4-07`)."""
        if not self._waiters:
            return
        remaining: list[_AllocatorWaiter] = []
        for w in self._waiters:
            if any(sd.resource_id == resource_id for sd in w.request.scalar_demands) or any(
                ud.resource_id == resource_id for ud in w.request.unit_demands
            ):
                self._cancel_waiter_grace(w)
                w.error = PoolReconciliationHaltedError("Pool halted pending reconciliation")
                w.ready_event.set()
            else:
                remaining.append(w)
        self._waiters = remaining

    def clear_pool_halt(self, resource_id: ResourceId) -> bool:
        removed = self._halted_pools.pop(resource_id, None) is not None
        if removed:
            self._snapshot_seq += 1
            self._dispatch_waiters()
        return removed

    def is_pool_halted(self, resource_id: ResourceId) -> bool:
        return resource_id in self._halted_pools

    # ------------------------------------------------------------------
    # Accounting helpers (P2-C2, P2-C3)
    # ------------------------------------------------------------------

    def _current_task(self) -> asyncio.Task[Any] | None:
        try:
            return asyncio.current_task()
        except RuntimeError:
            return None

    def _discard_task_owned_lease(self, lease: ResourceLease) -> None:
        ref = lease._owner_task_ref
        if ref is None:
            return
        task = ref()
        if task is None:
            return
        owned = self._task_owned_leases.get(task)
        if owned is not None:
            owned.discard(lease.lease_id)
            if not owned:
                self._task_owned_leases.pop(task, None)

    def _effective_queue_priority(self, waiter: _AllocatorWaiter, now_mono: float) -> int:
        if self.aging_step <= 0:
            return waiter.request.base_priority
        elapsed = max(0.0, now_mono - waiter.enqueued_at_mono)
        steps = int(elapsed // self.aging_interval_sec)
        floor = self._aging_floor_by_class.get(
            waiter.request.scheduling_class, waiter.request.base_priority
        )
        return max(floor, waiter.request.base_priority - steps * self.aging_step)

    def _scalar_charges(self, pool_id: ResourceId) -> tuple[int, dict[SchedulingClass, int]]:
        """
        Return `(total_charged, protected_class_charges)` for scalar pool `pool_id`.

        Single-charge conservation (`C1`, `P2-C2`): every active/reserved/cached/releasing/
        evicting/quarantined obligation is counted once in `total_charged`.
        `protected_class_charges[c]` credits only healthy `reserved`, `active`, or reusable
        `cached` obligations owned by class `c` — never `quarantined`, `releasing`, or
        `evicting` obligations (`P2-C3`).
        """
        sp = self._scalar_pools[pool_id]
        total = 0
        by_class: dict[SchedulingClass, int] = {}

        coupled_up_id = self._scalar_to_unit_pool.get(pool_id)
        if coupled_up_id is not None:
            up = self._unit_pools[coupled_up_id]
            for slot in up.units.values():
                if slot.state == "available" or slot.scalar_charge <= 0:
                    continue
                total += slot.scalar_charge
                if slot.owner_class is not None and slot.state in ("reserved", "active", "cached"):
                    by_class[slot.owner_class] = (
                        by_class.get(slot.owner_class, 0) + slot.scalar_charge
                    )

        for lease_id, (cls, units) in sp.uncoupled_charges.items():
            total += units
            lease = self._active_leases.get(lease_id)
            if lease is not None and not lease._releasing:
                by_class[cls] = by_class.get(cls, 0) + units
        return total, by_class

    def _unit_charges(self, pool_id: ResourceId) -> tuple[int, dict[SchedulingClass, int]]:
        """
        Return `(total_non_available_units, protected_class_units)` for unit pool `pool_id`.
        `quarantined`, `releasing`, and `evicting` units count in `total` and NOT in
        `protected_class_units` so degraded capacity reduces lower-class availability fail-closed.
        """
        up = self._unit_pools[pool_id]
        total = 0
        by_class: dict[SchedulingClass, int] = {}
        for slot in up.units.values():
            if slot.state == "available":
                continue
            total += 1
            if slot.owner_class is not None and slot.state in ("reserved", "active", "cached"):
                by_class[slot.owner_class] = by_class.get(slot.owner_class, 0) + 1
        return total, by_class

    def _max_feasible_for_class(
        self,
        capacity: int,
        reserves: dict[SchedulingClass, int],
        caller_class: SchedulingClass,
    ) -> int:
        stricter = sum(v for b, v in reserves.items() if b < caller_class)
        return max(capacity - stricter, 0)

    def _check_post_grant_reserves(
        self,
        *,
        capacity: int,
        reserves: dict[SchedulingClass, int],
        total_post: int,
        class_post: dict[SchedulingClass, int],
        caller_class: SchedulingClass,
    ) -> bool:
        """Exact `P2-C3` post-grant reserve formula: U'_total + sum(max(0, R_b - U'_b) for b < c) <= C."""
        withheld = sum(
            max(0, r_b - class_post.get(b, 0)) for b, r_b in reserves.items() if b < caller_class
        )
        return (total_post + withheld) <= capacity

    def _max_grant_scalar_post_state(
        self,
        *,
        pool_id: ResourceId,
        caller_class: SchedulingClass,
        base_total: int,
        base_by_class: dict[SchedulingClass, int],
    ) -> int:
        """
        Compute maximum additional scalar `delta >= 0` admissible for `caller_class` given
        post-replacement baseline `(base_total, base_by_class)` under `P2-C3` reserves.
        """
        sp = self._scalar_pools[pool_id]
        withheld = sum(
            max(0, r_b - base_by_class.get(b, 0))
            for b, r_b in sp.reserves_by_class.items()
            if b < caller_class
        )
        return max(sp.spec.capacity - withheld - base_total, 0)

    def _unit_is_cache_compatible(
        self,
        slot: _UnitSlot,
        demand: UnitDemand,
        req: AllocationRequest,
    ) -> bool:
        if slot.state != "cached":
            return False
        if slot.cached_invalidation_epoch < max(
            self.scope_invalidation_epoch(slot.scope_tags),
            self.scope_invalidation_epoch(req.scope_tags),
        ):
            return False
        if demand.reuse_eligible is not None:
            try:
                if not demand.reuse_eligible(slot.cache_identity):
                    return False
            except Exception:  # noqa: BLE001 - fail-closed reuse check on predicate error
                return False
        return True

    def _score_immediate_unit_candidate(
        self,
        slot: _UnitSlot,
        demand: UnitDemand,
        req: AllocationRequest,
    ) -> tuple[int, int, float, str] | None:
        """
        Score an immediately usable unit (`available` or compatible `cached`).
        Lower tuple wins:
          0: exact `affinity_key` compatible warm hit
          1: namespace `affinity_key` compatible warm hit
          2: `preferred_unit` when `available`
          3: any `available` unit
          4: compatible `cached` `preferred_unit`
          5: other compatible `cached` unit (oldest LRU first)
        """
        if demand.pinned_unit is not None and slot.unit_id != demand.pinned_unit:
            return None
        if slot.state == "available":
            tier = (
                2
                if (demand.preferred_unit is not None and slot.unit_id == demand.preferred_unit)
                else 3
            )
            return (tier, 0, slot.last_used_mono, str(slot.unit_id))
        if slot.state == "cached" and self._unit_is_cache_compatible(slot, demand, req):
            if demand.affinity_key is not None and slot.affinity_key == demand.affinity_key:
                return (0, 0, -slot.last_used_mono, str(slot.unit_id))
            if (
                demand.affinity_key is not None
                and slot.affinity_key is not None
                and ":" in demand.affinity_key
                and slot.affinity_key.split(":", 1)[0] == demand.affinity_key.split(":", 1)[0]
            ):
                return (1, 0, -slot.last_used_mono, str(slot.unit_id))
            tier = (
                4
                if (demand.preferred_unit is not None and slot.unit_id == demand.preferred_unit)
                else 5
            )
            return (tier, -(slot.base_priority or 0), slot.last_used_mono, str(slot.unit_id))
        return None

    # ------------------------------------------------------------------
    # Advisory Budget Planning (non-authoritative snapshot, H1/H5)
    # ------------------------------------------------------------------

    def plan_budget(
        self,
        resource_id: ResourceId,
        *,
        scheduling_class: SchedulingClass,
        base_priority: int,
        min_units: int = 0,
        max_units: int | None = None,
    ) -> BudgetHint:
        """Lock-free O(1) advisory capacity query stamped with `(snapshot_seq, backend_epoch)`."""
        if resource_id not in self._scalar_pools:
            raise InfeasibleResourceDemandError(f"Unknown scalar pool: {resource_id!r}")
        sp = self._scalar_pools[resource_id]
        coupled_up_id = self._scalar_to_unit_pool.get(resource_id)
        backend_id = (
            self._unit_pools[coupled_up_id].spec.backend_id
            if coupled_up_id is not None
            else "default"
        )
        b_epoch = self.backend_epoch(backend_id)

        if resource_id in self._halted_pools:
            return BudgetHint(
                resource_id=resource_id,
                snapshot_seq=self._snapshot_seq,
                backend_epoch=b_epoch,
                pool_capacity=sp.spec.capacity,
                effective_ceiling=0,
                immediately_available=0,
                available_after_idle_eviction=0,
                available_with_hard_preempt=0,
                recommended_units=0,
                degraded=True,
            )

        total, by_class = self._scalar_charges(resource_id)
        eff_ceil = self._max_feasible_for_class(
            sp.spec.capacity, sp.reserves_by_class, scheduling_class
        )
        imm = self._max_grant_scalar_post_state(
            pool_id=resource_id,
            caller_class=scheduling_class,
            base_total=total,
            base_by_class=by_class,
        )

        # Account for reclaimable idle caches & hard-preemptible lower-priority leases
        idle_reclaim_total = total
        idle_reclaim_by_class = dict(by_class)
        degraded = False
        if coupled_up_id is not None:
            up = self._unit_pools[coupled_up_id]
            for slot in up.units.values():
                if slot.state == "quarantined":
                    degraded = True
                elif slot.state == "cached" and slot.scalar_charge > 0:
                    idle_reclaim_total -= slot.scalar_charge
                    if slot.owner_class is not None:
                        idle_reclaim_by_class[slot.owner_class] = max(
                            0, idle_reclaim_by_class.get(slot.owner_class, 0) - slot.scalar_charge
                        )

        after_idle = self._max_grant_scalar_post_state(
            pool_id=resource_id,
            caller_class=scheduling_class,
            base_total=idle_reclaim_total,
            base_by_class=idle_reclaim_by_class,
        )

        hard_total = idle_reclaim_total
        hard_by_class = dict(idle_reclaim_by_class)
        for lease in self._active_leases.values():
            if not self._lease_is_live_holder(lease):
                continue
            if (
                lease.preempt_policy == "hard_abort"
                and lease.base_priority > base_priority
                and resource_id in lease._charged_scalars
            ):
                ch = lease._charged_scalars[resource_id]
                hard_total = max(0, hard_total - ch)
                hard_by_class[lease.scheduling_class] = max(
                    0, hard_by_class.get(lease.scheduling_class, 0) - ch
                )

        with_hard = self._max_grant_scalar_post_state(
            pool_id=resource_id,
            caller_class=scheduling_class,
            base_total=hard_total,
            base_by_class=hard_by_class,
        )

        cap_upper = min(eff_ceil, max_units) if max_units is not None else eff_ceil
        recommended = min(max(with_hard, imm), cap_upper)
        if recommended < min_units:
            recommended = min(min_units, cap_upper)

        return BudgetHint(
            resource_id=resource_id,
            snapshot_seq=self._snapshot_seq,
            backend_epoch=b_epoch,
            pool_capacity=sp.spec.capacity,
            effective_ceiling=eff_ceil,
            immediately_available=min(imm, cap_upper),
            available_after_idle_eviction=min(after_idle, cap_upper),
            available_with_hard_preempt=min(with_hard, cap_upper),
            recommended_units=max(recommended, 0),
            degraded=degraded,
        )

    # ------------------------------------------------------------------
    # Request validation (H5)
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_validate_context(
        validate_context: Callable[[], InterruptionCause | None] | None,
    ) -> InterruptionCause | None:
        """Run `validate_context()`, failing closed to `PRIVACY_INVALIDATION` on exception (REA-03)."""
        if validate_context is None:
            return None
        try:
            return validate_context()
        except Exception:  # noqa: BLE001 - fail-closed on validator error; never wedge slots/queue
            return InterruptionCause.PRIVACY_INVALIDATION

    def _higher_waiter_constraints(
        self,
        req: AllocationRequest,
        higher_waiters: Sequence[_AllocatorWaiter],
        now_mono: float,
        *,
        req_effective_priority: int | None = None,
        caller_preempt_policies: frozenset[PreemptPolicy] = frozenset(),
        caller_can_evict_cached: bool = False,
        include_transient_draining: bool = True,
        exclude_leases: frozenset[str] = frozenset(),
        exclude_cached_units: frozenset[tuple[ResourceId, UnitId]] = frozenset(),
    ) -> tuple[bool, dict[ResourceId, set[UnitId]], dict[ResourceId, int]]:
        """
        Evaluate head-of-line fairness, non-starvation backfill bounds, and higher-waiter
        `pinned_unit` reservations shared by immediate admission AND reclaim/preemption
        (`AUD-06`, `REA-04`, `REA2-03`, `REA2-04`, `REA3-02`, `REA3-03`, `REA4-02`).

        Returns `(allowed_to_proceed, reserved_pinned_units_by_pool, max_backfill_scalars)`.
        """
        req_eff_prio = (
            req.base_priority if req_effective_priority is None else req_effective_priority
        )
        req_unit_ids = {ud.resource_id for ud in req.unit_demands}
        req_scalar_ids = {sd.resource_id for sd in req.scalar_demands}
        relevant_hws = [
            hw
            for hw in higher_waiters
            if self._effective_queue_priority(hw, now_mono) <= req_eff_prio
        ]

        # REA13-03: Compute exact monotone fixed point of immutable pins (starting from all
        # higher/equal-class waiter pins, then propagating lower-class waiter pins whose pool
        # still has its reserve satisfied once immutable-pinned caches/leases are excluded from
        # caller-evictable / caller-preemptible sets).
        immutable_pins: dict[ResourceId, set[UnitId]] = {}
        for hw in relevant_hws:
            if req.scheduling_class >= hw.request.scheduling_class:
                for hud in hw.request.unit_demands:
                    if hud.pinned_unit is not None:
                        immutable_pins.setdefault(hud.resource_id, set()).add(hud.pinned_unit)

        def _lease_preemptible_by_caller(lid: str | None) -> bool:
            if lid is None or not caller_preempt_policies:
                return False
            lv = self._active_leases.get(lid)
            if (
                lv is None
                or not self._lease_is_live_holder(lv)
                or lv.preempt_policy not in caller_preempt_policies
                or lv.base_priority <= req.base_priority
            ):
                return False
            return not any(
                uid_v in immutable_pins.get(up_v, ()) for up_v, uid_v in lv._assigned_units.items()
            )

        def _req_has_unsatisfied_reserve_for_unit_pool(up_id: ResourceId) -> bool:
            """
            Return True iff `req` still has remaining unit or coupled-scalar `ClassReserve`
            (excluding caller-evictable idle caches not locked by `immutable_pins`,
            caller-preemptible leases not locked by `immutable_pins`, and releasing uncoupled
            charges — `REA8-01`, `REA9-01`, `REA9-03`, `REA13-03`).
            """
            up_r = self._unit_pools[up_id]
            imm_u = immutable_pins.get(up_id, ())
            req_res_u = up_r.reserves_by_class.get(req.scheduling_class, 0)
            if req_res_u > 0 and up_id in req_unit_ids:
                req_used_u = 0
                for s_r in up_r.units.values():
                    if s_r.owner_class != req.scheduling_class:
                        continue
                    if s_r.state == "cached":
                        if (caller_can_evict_cached and s_r.unit_id not in imm_u) or (
                            up_id,
                            s_r.unit_id,
                        ) in exclude_cached_units:
                            continue
                        req_used_u += 1
                    elif s_r.state in ("reserved", "active"):
                        if s_r.lease_id is not None and (
                            s_r.lease_id in exclude_leases
                            or _lease_preemptible_by_caller(s_r.lease_id)
                        ):
                            continue
                        req_used_u += 1
                if req_used_u < req_res_u:
                    return True
            csid_r = up_r.spec.coupled_scalar_pool
            if csid_r is not None and csid_r in req_scalar_ids:
                sp_r = self._scalar_pools[csid_r]
                req_res_s = sp_r.reserves_by_class.get(req.scheduling_class, 0)
                if req_res_s > 0:
                    req_used_s = 0
                    for s_r in up_r.units.values():
                        if s_r.owner_class != req.scheduling_class or s_r.scalar_charge <= 0:
                            continue
                        if s_r.state == "cached":
                            if (caller_can_evict_cached and s_r.unit_id not in imm_u) or (
                                up_id,
                                s_r.unit_id,
                            ) in exclude_cached_units:
                                continue
                            req_used_s += s_r.scalar_charge
                        elif s_r.state in ("reserved", "active"):
                            if s_r.lease_id is not None and (
                                s_r.lease_id in exclude_leases
                                or _lease_preemptible_by_caller(s_r.lease_id)
                            ):
                                continue
                            req_used_s += s_r.scalar_charge
                    # REA9-03: Include live non-releasing, non-excluded, non-caller-preemptible
                    # uncoupled scalar charges owned by `req.scheduling_class`.
                    for lid_u, (cls_u, units_u) in sp_r.uncoupled_charges.items():
                        if cls_u != req.scheduling_class or units_u <= 0:
                            continue
                        if lid_u in exclude_leases:
                            continue
                        lv_u = self._active_leases.get(lid_u)
                        if lv_u is None or lv_u._releasing:
                            continue
                        if _lease_preemptible_by_caller(lid_u):
                            continue
                        req_used_s += units_u
                    if req_used_s < req_res_s:
                        return True
            return False

        pin_changed = True
        while pin_changed:
            pin_changed = False
            for hw in relevant_hws:
                if req.scheduling_class >= hw.request.scheduling_class:
                    continue
                for hud in hw.request.unit_demands:
                    if hud.pinned_unit is None:
                        continue
                    if hud.pinned_unit in immutable_pins.get(hud.resource_id, ()):
                        continue
                    if not _req_has_unsatisfied_reserve_for_unit_pool(hud.resource_id):
                        immutable_pins.setdefault(hud.resource_id, set()).add(hud.pinned_unit)
                        pin_changed = True

        reserved_pinned_units: dict[ResourceId, set[UnitId]] = {
            k: set(v) for k, v in immutable_pins.items()
        }
        max_backfill_scalars: dict[ResourceId, int] = {}
        for hw in relevant_hws:
            hw_eff = self._effective_queue_priority(hw, now_mono)

            hw_pinned_by_pool: dict[ResourceId, set[UnitId]] = {}
            for hud in hw.request.unit_demands:
                if hud.pinned_unit is not None:
                    hw_pinned_by_pool.setdefault(hud.resource_id, set()).add(hud.pinned_unit)

            # Strict equal-priority FIFO applies only within the same or lower SchedulingClass;
            # an aged lower-class waiter (`eff == 20`) must NEVER bypass ClassReserve protection
            # against a strictly higher-class caller (`EXECUTIVE`, `prio == 20`) (`REA7-01`).
            same_eff_or_base = req.scheduling_class >= hw.request.scheduling_class and (
                hw_eff == req_eff_prio or hw.request.base_priority == req.base_priority
            )
            for ud in req.unit_demands:
                for hud in hw.request.unit_demands:
                    if ud.resource_id == hud.resource_id:
                        if (
                            ud.pinned_unit is not None
                            and ud.pinned_unit == hud.pinned_unit
                            and ud.pinned_unit in reserved_pinned_units.get(ud.resource_id, ())
                        ):
                            return False, reserved_pinned_units, max_backfill_scalars
                        if same_eff_or_base and (
                            hud.pinned_unit is None or ud.pinned_unit == hud.pinned_unit
                        ):
                            return False, reserved_pinned_units, max_backfill_scalars

            # Strict equal-priority FIFO for unpinned / scalar-only waiters sharing a scalar pool
            if same_eff_or_base and not hw_pinned_by_pool:
                for sd in req.scalar_demands:
                    for hsd in hw.request.scalar_demands:
                        if sd.resource_id == hsd.resource_id:
                            return False, reserved_pinned_units, max_backfill_scalars

            # REA2-04 / REA3-02 / REA3-03 / REA4-02: Non-starvation backfill ceiling — reserve
            # higher waiter's `min_units` + non-preemptible charges (including un-evictable idle
            # caches when `not hw.preempt_lower_priority`) + higher-class reserves withheld against
            # `hw`, excluding only `hw`'s own pinned slot occupant and caller-reclaimed items.
            for sd in req.scalar_demands:
                for hsd in hw.request.scalar_demands:
                    if sd.resource_id != hsd.resource_id:
                        continue
                    sp = self._scalar_pools[sd.resource_id]
                    coupled_up = self._scalar_to_unit_pool.get(sd.resource_id)
                    excl_units = (
                        hw_pinned_by_pool.get(coupled_up, set())
                        if coupled_up is not None
                        else set()
                    )
                    non_preempt, np_by_class = self._non_preemptible_scalar_usage_by_class(
                        sd.resource_id,
                        hw.request.base_priority,
                        exclude_units=excl_units,
                        can_preempt=hw.request.preempt_lower_priority,
                        include_transient_draining=include_transient_draining,
                        caller_priority=req.base_priority,
                        caller_preempt_policies=caller_preempt_policies,
                        caller_can_evict_cached=caller_can_evict_cached,
                        caller_immutable_pins=immutable_pins,
                        exclude_leases=exclude_leases,
                        exclude_cached_units=exclude_cached_units,
                    )
                    all_hw_withheld = sum(
                        max(0, r_b - np_by_class.get(b, 0))
                        for b, r_b in sp.reserves_by_class.items()
                        if b < hw.request.scheduling_class
                    )
                    if req.scheduling_class < hw.request.scheduling_class:
                        rem_req_res = max(
                            0,
                            sp.reserves_by_class.get(req.scheduling_class, 0)
                            - np_by_class.get(req.scheduling_class, 0),
                        )
                        hw_withheld = all_hw_withheld - rem_req_res
                    else:
                        rem_req_res = 0
                        hw_withheld = all_hw_withheld
                    cap_for_hw = sp.spec.capacity - non_preempt - hw_withheld - hsd.min_units
                    # REA7-01: Pure consumption of `req`'s own already-withheld `ClassReserve`
                    # (`P2-C3` / `H2`) causes zero reduction in aged lower-class `hw`'s headroom.
                    if rem_req_res > 0:
                        cap_for_hw = max(rem_req_res, cap_for_hw)
                    if cap_for_hw < sd.min_units:
                        return False, reserved_pinned_units, max_backfill_scalars
                    # REA6-03 / REA7-01 / REA14-02: Evaluate `prefer_full` reachability WITHOUT
                    # optimistic `caller_preempt_policies` (preserving explicit `exclude_leases` so
                    # exact candidate plans that actually preempt a lease still honor `prefer_full`),
                    # avoiding non-monotone pre-check rejections on leases caller will not preempt.
                    if (
                        hw.request.allocation_preference == "prefer_full"
                        and hw.request.preempt_lower_priority
                        and hsd.desired_units > hsd.min_units
                    ):
                        perm_np_hw, np_hw_by_class = self._non_preemptible_scalar_usage_by_class(
                            sd.resource_id,
                            hw.request.base_priority,
                            exclude_units=excl_units,
                            can_preempt=True,
                            hw_preempt_policies=frozenset({"hard_abort"}),
                            include_transient_draining=False,
                            caller_priority=None,
                            caller_preempt_policies=frozenset(),
                            caller_can_evict_cached=False,
                            exclude_leases=exclude_leases,
                            exclude_cached_units=exclude_cached_units,
                        )
                        hw_withheld_hw_all = sum(
                            max(0, r_b - np_hw_by_class.get(b, 0))
                            for b, r_b in sp.reserves_by_class.items()
                            if b < hw.request.scheduling_class
                        )
                        if sp.spec.capacity - perm_np_hw - hw_withheld_hw_all >= hsd.desired_units:
                            if caller_preempt_policies or caller_can_evict_cached:
                                perm_np_full, np_full_by_class = (
                                    self._non_preemptible_scalar_usage_by_class(
                                        sd.resource_id,
                                        hw.request.base_priority,
                                        exclude_units=excl_units,
                                        can_preempt=True,
                                        hw_preempt_policies=frozenset({"hard_abort"}),
                                        include_transient_draining=False,
                                        caller_priority=req.base_priority,
                                        caller_preempt_policies=caller_preempt_policies,
                                        caller_can_evict_cached=caller_can_evict_cached,
                                        caller_immutable_pins=immutable_pins,
                                        exclude_leases=exclude_leases,
                                        exclude_cached_units=exclude_cached_units,
                                    )
                                )
                                hw_withheld_full_all = sum(
                                    max(0, r_b - np_full_by_class.get(b, 0))
                                    for b, r_b in sp.reserves_by_class.items()
                                    if b < hw.request.scheduling_class
                                )
                            else:
                                perm_np_full, np_full_by_class = perm_np_hw, np_hw_by_class
                                hw_withheld_full_all = hw_withheld_hw_all
                            if req.scheduling_class < hw.request.scheduling_class:
                                rem_req_res_full = max(
                                    0,
                                    sp.reserves_by_class.get(req.scheduling_class, 0)
                                    - np_full_by_class.get(req.scheduling_class, 0),
                                )
                                hw_withheld_full = hw_withheld_full_all - rem_req_res_full
                            else:
                                rem_req_res_full = 0
                                hw_withheld_full = hw_withheld_full_all
                            cap_for_hw_full = (
                                sp.spec.capacity
                                - perm_np_full
                                - hw_withheld_full
                                - hsd.desired_units
                            )
                            if rem_req_res_full > 0:
                                cap_for_hw_full = max(rem_req_res_full, cap_for_hw_full)
                            if cap_for_hw_full < sd.min_units:
                                return False, reserved_pinned_units, max_backfill_scalars
                            cap_for_hw = min(cap_for_hw, cap_for_hw_full)
                    prev_cap = max_backfill_scalars.get(sd.resource_id, sp.spec.capacity)
                    max_backfill_scalars[sd.resource_id] = min(prev_cap, cap_for_hw)

            for ud in req.unit_demands:
                for hud in hw.request.unit_demands:
                    if ud.resource_id != hud.resource_id:
                        continue
                    up = self._unit_pools[ud.resource_id]
                    excl_u = hw_pinned_by_pool.get(ud.resource_id, set())
                    non_preempt_u, np_u_by_class = self._non_preemptible_unit_usage_by_class(
                        ud.resource_id,
                        hw.request.base_priority,
                        exclude_units=excl_u,
                        can_preempt=hw.request.preempt_lower_priority,
                        include_transient_draining=include_transient_draining,
                        caller_priority=req.base_priority,
                        caller_preempt_policies=caller_preempt_policies,
                        caller_can_evict_cached=caller_can_evict_cached,
                        caller_immutable_pins=immutable_pins,
                        exclude_leases=exclude_leases,
                        exclude_cached_units=exclude_cached_units,
                    )
                    hw_withheld_u_before = sum(
                        max(0, r_b - np_u_by_class.get(b, 0))
                        for b, r_b in up.reserves_by_class.items()
                        if b < hw.request.scheduling_class
                    )
                    sim_u_by_class = dict(np_u_by_class)
                    sim_u_by_class[req.scheduling_class] = (
                        sim_u_by_class.get(req.scheduling_class, 0) + ud.count
                    )
                    hw_withheld_u = sum(
                        max(0, r_b - sim_u_by_class.get(b, 0))
                        for b, r_b in up.reserves_by_class.items()
                        if b < hw.request.scheduling_class
                    )
                    # REA7-01: Skip rejection when `req` purely consumes its own already-withheld
                    # unit `ClassReserve` (`net_unit_impact == 0`).
                    net_unit_impact = (ud.count + hw_withheld_u) - hw_withheld_u_before
                    if (
                        net_unit_impact > 0
                        and non_preempt_u + ud.count + hud.count + hw_withheld_u > len(up.units)
                    ):
                        return False, reserved_pinned_units, max_backfill_scalars
        return True, reserved_pinned_units, max_backfill_scalars

    def _higher_waiters_for(
        self, waiter: _AllocatorWaiter, now_mono: float
    ) -> list[_AllocatorWaiter]:
        """Return queued waiters strictly ahead of `waiter` in `(effective_priority, seq)` order."""
        target_key = (self._effective_queue_priority(waiter, now_mono), waiter.seq)
        return [
            w
            for w in self._waiters
            if w is not waiter and (self._effective_queue_priority(w, now_mono), w.seq) < target_key
        ]

    def _validate_request(
        self, req: AllocationRequest, owner_task: asyncio.Task[Any] | None
    ) -> None:
        if self._closed:
            raise LeaseAbortedError(
                "ResourceAllocator is closed", cause=InterruptionCause.USER_CANCEL
            )
        if owner_task is not None and self._task_owned_leases.get(owner_task):
            raise NestedLeaseAcquisitionError(
                f"Task {owner_task.get_name()!r} already holds active lease(s) "
                f"{sorted(self._task_owned_leases[owner_task])}; nested blocking acquire forbidden"
            )
        if req.parent_lease_id is not None and req.parent_lease_id in self._active_leases:
            parent_lease = self._active_leases[req.parent_lease_id]
            parent_pools = set(parent_lease._assigned_units.keys()) | set(
                parent_lease._charged_scalars.keys()
            )
            req_pools = {ud.resource_id for ud in req.unit_demands} | {
                sd.resource_id for sd in req.scalar_demands
            }
            overlap = parent_pools & req_pools
            if overlap:
                raise NestedLeaseAcquisitionError(
                    f"Child request {req.requester!r} awaits parent lease {req.parent_lease_id} "
                    f"on overlapping pools {sorted(overlap)}; parent-awaiting-child cycle forbidden"
                )
        pre_causes: list[InterruptionCause] = []
        if req.validate_context is not None:
            ctx_cause = self._safe_validate_context(req.validate_context)
            if ctx_cause is not None:
                pre_causes.append(ctx_cause)
        if req.abort_event is not None and req.abort_event.is_set():
            pre_causes.append(InterruptionCause.USER_CANCEL)
        if pre_causes:
            best_pre = min(pre_causes)
            raise LeaseAbortedError(
                f"Request {req.requester!r} interrupted before admission ({best_pre.name})",
                cause=best_pre,
            )
        coupled = self._scalar_to_unit_pool.get(req.scalar_demands[0].resource_id)
        if coupled is None or coupled != req.unit_demands[0].resource_id:
            raise InfeasibleResourceDemandError(
                f"Scalar demand on {req.scalar_demands[0].resource_id!r} is not the pool coupled "
                f"to unit pool {req.unit_demands[0].resource_id!r}"
            )

        seen_scalars: set[ResourceId] = set()
        for sd in req.scalar_demands:
            if sd.resource_id in seen_scalars:
                raise InfeasibleResourceDemandError(
                    f"Duplicate scalar demand for pool {sd.resource_id!r}"
                )
            seen_scalars.add(sd.resource_id)
            if sd.resource_id not in self._scalar_pools:
                raise InfeasibleResourceDemandError(f"Unknown scalar pool {sd.resource_id!r}")
            if sd.resource_id in self._halted_pools:
                raise PoolReconciliationHaltedError(
                    f"Scalar pool {sd.resource_id!r} halted: {self._halted_pools[sd.resource_id]}"
                )
            sp = self._scalar_pools[sd.resource_id]
            max_feas = self._max_feasible_for_class(
                sp.spec.capacity, sp.reserves_by_class, req.scheduling_class
            )
            if sd.min_units > max_feas:
                raise InfeasibleResourceDemandError(
                    f"Scalar demand min_units={sd.min_units} on {sd.resource_id!r} exceeds "
                    f"max feasible capacity {max_feas} for class {req.scheduling_class.name}"
                )

        seen_units: set[ResourceId] = set()
        for ud in req.unit_demands:
            if ud.resource_id in seen_units:
                raise InfeasibleResourceDemandError(
                    f"Duplicate unit demand for pool {ud.resource_id!r}"
                )
            seen_units.add(ud.resource_id)
            if ud.resource_id not in self._unit_pools:
                raise InfeasibleResourceDemandError(f"Unknown unit pool {ud.resource_id!r}")
            if ud.resource_id in self._halted_pools:
                raise PoolReconciliationHaltedError(
                    f"Unit pool {ud.resource_id!r} halted: {self._halted_pools[ud.resource_id]}"
                )
            up = self._unit_pools[ud.resource_id]
            if ud.pinned_unit is not None and ud.pinned_unit not in up.units:
                raise InfeasibleResourceDemandError(
                    f"Invalid pinned_unit={ud.pinned_unit!r} for pool {ud.resource_id!r}"
                )
            if ud.preferred_unit is not None and ud.preferred_unit not in up.units:
                raise InfeasibleResourceDemandError(
                    f"Invalid preferred_unit={ud.preferred_unit!r} for pool {ud.resource_id!r}"
                )
            max_u = self._max_feasible_for_class(
                len(up.units), up.reserves_by_class, req.scheduling_class
            )
            if ud.count > max_u:
                raise InfeasibleResourceDemandError(
                    f"Unit demand count={ud.count} on {ud.resource_id!r} exceeds "
                    f"max feasible units {max_u} for class {req.scheduling_class.name}"
                )
            if ud.pinned_unit is not None:
                if up.units[ud.pinned_unit].state == "quarantined":
                    raise UnitQuarantinedError(
                        f"Pinned unit {ud.pinned_unit!r} on {ud.resource_id!r} is quarantined"
                    )
            else:
                # Fail fast if ALL units in the pool are quarantined
                if all(u.state == "quarantined" for u in up.units.values()):
                    raise UnitQuarantinedError(
                        f"All units on {ud.resource_id!r} are currently quarantined"
                    )

    # ------------------------------------------------------------------
    # Synchronous Atomic Evaluation & Grant (C1, P2-C2, P2-C3, H3)
    # ------------------------------------------------------------------

    def _evaluate_immediate_plan(
        self,
        req: AllocationRequest,
        *,
        require_desired: bool = False,
        higher_waiters: Sequence[_AllocatorWaiter] = (),
        req_effective_priority: int | None = None,
        now_mono: float | None = None,
    ) -> tuple[dict[ResourceId, UnitId], dict[ResourceId, int], dict[ResourceId, int]] | None:
        """
        Synchronously evaluate whether `req` can be admitted IMMEDIATELY from `available`
        and compatible `cached` units without awaiting async eviction or preemption.

        Returns `(assigned_units, granted_scalars, charged_scalars)` or `None`.
        Never mutates pool state.
        """
        # 1. Head-of-line fairness & bounded backfill guard:
        #    Never take a unit pinned by an earlier/higher waiter, and never consume capacity
        #    that would prevent a higher-priority waiter from running once its victims clear.
        eff_now = time.monotonic() if now_mono is None else now_mono
        req_eff_prio = (
            req.base_priority if req_effective_priority is None else req_effective_priority
        )
        backfill_ok, reserved_pinned_units, max_backfill_scalars = self._higher_waiter_constraints(
            req, higher_waiters, eff_now, req_effective_priority=req_effective_priority
        )
        constraints_satisfied = backfill_ok
        if not constraints_satisfied and (not req.unit_demands or not higher_waiters):
            return None

        # REA8-01 / REA8-02 / REA9-02: Track higher-waiter pinned units (tie-breaker so unpinned
        # higher-class callers prefer non-pinned slots when multiple slots are free) and whether
        # any relevant waiter belongs to a strictly lower SchedulingClass (warm-reuse eligible).
        has_strictly_lower_class_hw = False
        soft_hw_pinned_by_pool: dict[ResourceId, set[UnitId]] = {}
        for hw in higher_waiters:
            if self._effective_queue_priority(hw, eff_now) > req_eff_prio:
                continue
            if req.scheduling_class < hw.request.scheduling_class:
                has_strictly_lower_class_hw = True
            for hud in hw.request.unit_demands:
                if hud.pinned_unit is not None:
                    soft_hw_pinned_by_pool.setdefault(hud.resource_id, set()).add(hud.pinned_unit)

        assigned: dict[ResourceId, UnitId] = {}
        scalar_demands_map = {sd.resource_id: sd for sd in req.scalar_demands}
        granted_scalars: dict[ResourceId, int] = {}
        charged_scalars: dict[ResourceId, int] = {}
        chosen_warm_cached: set[tuple[ResourceId, UnitId]] = set()
        effective_backfill_scalars = dict(max_backfill_scalars)

        # Track per-scalar-pool post-grant deltas from coupled warm unit replacements (P2-C2)
        scalar_total_map: dict[ResourceId, int] = {}
        scalar_class_map: dict[ResourceId, dict[SchedulingClass, int]] = {}
        for sd in req.scalar_demands:
            tot, cls_map = self._scalar_charges(sd.resource_id)
            scalar_total_map[sd.resource_id] = tot
            scalar_class_map[sd.resource_id] = dict(cls_map)

        def _ud_warm_excl_candidates(u_dem: UnitDemand) -> list[_UnitSlot]:
            if not higher_waiters:
                return []
            up_w = self._unit_pools[u_dem.resource_id]
            csid_w = up_w.spec.coupled_scalar_pool
            cands_w: list[_UnitSlot] = []
            for s_w in up_w.units.values():
                if s_w.state != "cached":
                    continue
                if not (u_dem.pinned_unit == s_w.unit_id or has_strictly_lower_class_hw):
                    continue
                if not self._unit_is_cache_compatible(s_w, u_dem, req):
                    continue
                if (
                    csid_w is not None
                    and csid_w in scalar_demands_map
                    and s_w.scalar_charge > 0
                    and not up_w.spec.proven_inplace_peak_bound
                ):
                    continue
                cands_w.append(s_w)
            return cands_w

        # REA9-02 / REA10-04: Evaluate unit demands with pinned warm-exclusion candidates first,
        # then unpinned warm-exclusion pools, then non-warm pools so multi-unit-pool requests
        # unlock `constraints_satisfied` regardless of demand order in `req.unit_demands`.
        warm_pool_ids = {ud.resource_id for ud in req.unit_demands if _ud_warm_excl_candidates(ud)}
        pinned_warm_pool_ids = {
            ud.resource_id
            for ud in req.unit_demands
            if ud.pinned_unit is not None and ud.resource_id in warm_pool_ids
        }
        if not constraints_satisfied and not warm_pool_ids:
            return None
        ordered_uds = sorted(
            req.unit_demands,
            key=lambda u: (
                0
                if u.resource_id in pinned_warm_pool_ids
                else (1 if u.resource_id in warm_pool_ids else 2)
            ),
        )

        # 2. Choose units for every UnitDemand (`REA9-02`, `REA10-04`, `REA11-05`: defer an
        #    unpinned warm-pool demand that cannot satisfy warm bounds yet if another warm-pool
        #    demand in the same pass can still flip `constraints_satisfied = True`).
        pending_uds: list[UnitDemand] = list(ordered_uds)
        while pending_uds:
            deferred_uds: list[UnitDemand] = []
            made_progress = False
            for ud_idx, ud in enumerate(pending_uds):
                up = self._unit_pools[ud.resource_id]
                u_total, u_by_class = self._unit_charges(ud.resource_id)
                coupled_sid = up.spec.coupled_scalar_pool

                # For multi-coupled-pool warm reuse, include warm-cached units from later
                # AND previously deferred demands tentatively ONLY as a fallback during
                # intermediate checks (exact final validation runs post-loop — `REA12-04`).
                later_warm_tentative: set[tuple[ResourceId, UnitId]] = set()
                if not constraints_satisfied:
                    for later_ud in (*pending_uds[ud_idx + 1 :], *deferred_uds):
                        if later_ud.resource_id not in warm_pool_ids:
                            continue
                        if later_ud.pinned_unit is not None:
                            later_warm_tentative.add((later_ud.resource_id, later_ud.pinned_unit))
                        else:
                            l_cands = _ud_warm_excl_candidates(later_ud)
                            if l_cands:
                                l_excl = reserved_pinned_units.get(later_ud.resource_id, set())
                                l_soft = soft_hw_pinned_by_pool.get(later_ud.resource_id, set())
                                l_unpinned = [s for s in l_cands if s.unit_id not in l_excl]
                                pick_pool = l_unpinned if l_unpinned else l_cands
                                up_l = self._unit_pools[later_ud.resource_id]
                                csid_l = up_l.spec.coupled_scalar_pool
                                _, u_cls_l = self._unit_charges(later_ud.resource_id)
                                s_cls_l = (
                                    self._scalar_charges(csid_l)[1] if csid_l is not None else {}
                                )

                                def _warm_headroom_key(
                                    s: _UnitSlot,
                                    _up_l: _UnitPoolState = up_l,
                                    _csid_l: ResourceId | None = csid_l,
                                    _u_cls_l: dict[SchedulingClass, int] = u_cls_l,
                                    _s_cls_l: dict[SchedulingClass, int] = s_cls_l,
                                    _l_soft: set[UnitId] = l_soft,
                                ) -> tuple[int, int, int, int, int]:
                                    # REA13-05 / REA14-04: Prefer own-class (3), then dual-axis /
                                    # lower-class excess (2), then single-axis excess (1), ahead of
                                    # fully reserve-bound caches (0), ranking unit excess explicitly.
                                    if s.owner_class == req.scheduling_class:
                                        own_rank = 3
                                        u_exc = 1
                                        net_s = s.scalar_charge
                                    elif (
                                        s.owner_class is None
                                        or s.owner_class > req.scheduling_class
                                    ):
                                        own_rank = 2
                                        u_exc = 1
                                        net_s = s.scalar_charge
                                    else:
                                        u_res_l = _up_l.reserves_by_class.get(s.owner_class, 0)
                                        u_exc = (
                                            1
                                            if (
                                                u_res_l == 0
                                                or _u_cls_l.get(s.owner_class, 0) > u_res_l
                                            )
                                            else 0
                                        )
                                        net_s = 0
                                        if _csid_l is not None and s.scalar_charge > 0:
                                            s_res_l = self._scalar_pools[
                                                _csid_l
                                            ].reserves_by_class.get(s.owner_class, 0)
                                            s_cur_l = _s_cls_l.get(s.owner_class, 0)
                                            net_s = (
                                                s.scalar_charge
                                                if s_res_l == 0
                                                else max(0, min(s.scalar_charge, s_cur_l - s_res_l))
                                            )
                                        s_exc = 1 if net_s > 0 else 0
                                        if u_exc == 1 and (
                                            s_exc == 1 or _csid_l is None or s.scalar_charge == 0
                                        ):
                                            own_rank = 2
                                        elif u_exc == 1 or s_exc == 1:
                                            own_rank = 1
                                        else:
                                            own_rank = 0
                                    return (
                                        own_rank,
                                        u_exc,
                                        0 if s.unit_id in _l_soft else 1,
                                        net_s,
                                        s.scalar_charge,
                                    )

                                best_l = max(pick_pool, key=_warm_headroom_key)
                                later_warm_tentative.add((later_ud.resource_id, best_l.unit_id))

                pinned_by_higher = reserved_pinned_units.get(ud.resource_id, set())
                soft_pinned = soft_hw_pinned_by_pool.get(ud.resource_id, set())
                ud_warm_only = not constraints_satisfied
                scored: list[tuple[tuple[int, int, int, float, str], _UnitSlot]] = []
                for slot in up.units.values():
                    can_warm_excl = bool(
                        higher_waiters
                        and slot.state == "cached"
                        and (ud.pinned_unit == slot.unit_id or has_strictly_lower_class_hw)
                    )
                    if ud_warm_only and not can_warm_excl:
                        continue
                    if not ud_warm_only and not can_warm_excl and slot.unit_id in pinned_by_higher:
                        continue
                    sc = self._score_immediate_unit_candidate(slot, ud, req)
                    if sc is not None:
                        soft_rank = (
                            1 if (ud.pinned_unit is None and slot.unit_id in soft_pinned) else 0
                        )
                        scored.append(((soft_rank, *sc), slot))
                scored.sort(key=lambda item: item[0])

                chosen: _UnitSlot | None = None
                for _, cand in scored:
                    # Check unit-pool reserve formula post-grant (`P2-C3`):
                    post_u_total = u_total + (1 if cand.state == "available" else 0)
                    post_u_class = dict(u_by_class)
                    if cand.state == "cached" and cand.owner_class is not None:
                        post_u_class[cand.owner_class] = max(
                            0, post_u_class.get(cand.owner_class, 0) - 1
                        )
                    post_u_class[req.scheduling_class] = (
                        post_u_class.get(req.scheduling_class, 0) + 1
                    )
                    if not self._check_post_grant_reserves(
                        capacity=len(up.units),
                        reserves=up.reserves_by_class,
                        total_post=post_u_total,
                        class_post=post_u_class,
                        caller_class=req.scheduling_class,
                    ):
                        continue

                    # REA8-02 / REA9-02: For in-place warm-reuse candidates (pinned unit or strictly
                    # higher-class caller), evaluate higher-waiter constraints excluding `cand` as an
                    # idle cache since replacing `cand` in-place eliminates its idle cached footprint.
                    can_warm_excl = bool(
                        higher_waiters
                        and cand.state == "cached"
                        and (ud.pinned_unit == cand.unit_id or has_strictly_lower_class_hw)
                    )
                    cand_backfill_scalars = effective_backfill_scalars
                    cand_reserved_pinned_new: dict[ResourceId, set[UnitId]] | None = None
                    used_tentative_later_warm = False
                    if can_warm_excl:
                        if (
                            coupled_sid is not None
                            and coupled_sid in scalar_demands_map
                            and cand.scalar_charge > 0
                            and not up.spec.proven_inplace_peak_bound
                        ):
                            continue
                        base_excl = frozenset(chosen_warm_cached | {(ud.resource_id, cand.unit_id)})
                        cand_ok, cand_reserved_pinned, cand_max_backfill = (
                            self._higher_waiter_constraints(
                                req,
                                higher_waiters,
                                eff_now,
                                req_effective_priority=req_effective_priority,
                                exclude_cached_units=base_excl,
                            )
                        )
                        if (
                            not cand_ok
                            or cand.unit_id in cand_reserved_pinned.get(ud.resource_id, ())
                        ) and later_warm_tentative:
                            cand_ok, cand_reserved_pinned, cand_max_backfill = (
                                self._higher_waiter_constraints(
                                    req,
                                    higher_waiters,
                                    eff_now,
                                    req_effective_priority=req_effective_priority,
                                    exclude_cached_units=base_excl | later_warm_tentative,
                                )
                            )
                            used_tentative_later_warm = True
                        if not cand_ok or cand.unit_id in cand_reserved_pinned.get(
                            ud.resource_id, ()
                        ):
                            continue
                        cand_backfill_scalars = cand_max_backfill
                        cand_reserved_pinned_new = cand_reserved_pinned

                    # If this unit pool is coupled to a demanded scalar pool, check `P2-C2` transition bound!
                    if coupled_sid is not None and coupled_sid in scalar_demands_map:
                        sd = scalar_demands_map[coupled_sid]
                        old_cached = cand.scalar_charge if cand.state == "cached" else 0
                        # P2-C2: if reusing a cached unit with old_cached > 0 and backend does NOT
                        # prove in-place peak <= max(old, new), warm reuse is disallowed unless empty!
                        if (
                            cand.state == "cached"
                            and old_cached > 0
                            and not up.spec.proven_inplace_peak_bound
                        ):
                            continue

                        base_tot = scalar_total_map[coupled_sid] - old_cached
                        base_cls = dict(scalar_class_map[coupled_sid])
                        if (
                            cand.state == "cached"
                            and cand.owner_class is not None
                            and old_cached > 0
                        ):
                            base_cls[cand.owner_class] = max(
                                0, base_cls.get(cand.owner_class, 0) - old_cached
                            )
                        avail_for_slot = self._max_grant_scalar_post_state(
                            pool_id=coupled_sid,
                            caller_class=req.scheduling_class,
                            base_total=base_tot,
                            base_by_class=base_cls,
                        )
                        if coupled_sid in cand_backfill_scalars:
                            avail_for_slot = min(avail_for_slot, cand_backfill_scalars[coupled_sid])
                        target = sd.desired_units if require_desired else sd.min_units
                        # P2-C2 transition peak: must fit max(old_cached, granted)!
                        min_peak = max(old_cached, target)
                        if avail_for_slot < min_peak:
                            continue
                        grant_amt = min(sd.desired_units, avail_for_slot)
                        if require_desired and grant_amt < sd.desired_units:
                            continue
                        charge_amt = max(old_cached, grant_amt)
                        if charge_amt > avail_for_slot:
                            continue
                        chosen = cand
                        if can_warm_excl:
                            chosen_warm_cached.add((ud.resource_id, cand.unit_id))
                            effective_backfill_scalars = cand_backfill_scalars
                            if cand_reserved_pinned_new is not None:
                                reserved_pinned_units = cand_reserved_pinned_new
                            if not used_tentative_later_warm:
                                constraints_satisfied = True
                        granted_scalars[coupled_sid] = grant_amt
                        charged_scalars[coupled_sid] = charge_amt
                        scalar_total_map[coupled_sid] = base_tot + charge_amt
                        scalar_class_map[coupled_sid] = base_cls
                        scalar_class_map[coupled_sid][req.scheduling_class] = (
                            scalar_class_map[coupled_sid].get(req.scheduling_class, 0) + charge_amt
                        )
                        break

                    chosen = cand
                    if can_warm_excl:
                        chosen_warm_cached.add((ud.resource_id, cand.unit_id))
                        effective_backfill_scalars = cand_backfill_scalars
                        if cand_reserved_pinned_new is not None:
                            reserved_pinned_units = cand_reserved_pinned_new
                        if not used_tentative_later_warm:
                            constraints_satisfied = True
                    break

                if chosen is None:
                    if ud_warm_only and any(
                        rem_u.resource_id in warm_pool_ids
                        for rem_u in (*pending_uds[ud_idx + 1 :], *deferred_uds)
                    ):
                        deferred_uds.append(ud)
                        continue
                    return None
                assigned[ud.resource_id] = chosen.unit_id
                made_progress = True

            if deferred_uds and not made_progress:
                return None
            pending_uds = deferred_uds

        # 3. Allocate any remaining (uncoupled) ScalarDemands
        for sd in req.scalar_demands:
            if sd.resource_id in granted_scalars:
                continue
            avail = self._max_grant_scalar_post_state(
                pool_id=sd.resource_id,
                caller_class=req.scheduling_class,
                base_total=scalar_total_map[sd.resource_id],
                base_by_class=scalar_class_map[sd.resource_id],
            )
            if sd.resource_id in effective_backfill_scalars:
                avail = min(avail, effective_backfill_scalars[sd.resource_id])
            min_needed = sd.desired_units if require_desired else sd.min_units
            if avail < min_needed:
                return None
            grant_amt = min(sd.desired_units, avail)
            granted_scalars[sd.resource_id] = grant_amt
            charged_scalars[sd.resource_id] = grant_amt
            scalar_total_map[sd.resource_id] += grant_amt
            scalar_class_map[sd.resource_id][req.scheduling_class] = (
                scalar_class_map[sd.resource_id].get(req.scheduling_class, 0) + grant_amt
            )

        # REA9-02: Final exact constraint check against the actual combined `chosen_warm_cached`
        if higher_waiters and (not backfill_ok or chosen_warm_cached):
            final_ok, final_reserved_pinned, final_max_backfill = self._higher_waiter_constraints(
                req,
                higher_waiters,
                eff_now,
                req_effective_priority=req_effective_priority,
                exclude_cached_units=frozenset(chosen_warm_cached),
            )
            if not final_ok:
                return None
            for up_id, uid in assigned.items():
                if uid in final_reserved_pinned.get(up_id, ()):
                    return None
            for sid, ch_amt in charged_scalars.items():
                if sid in final_max_backfill and ch_amt > final_max_backfill[sid]:
                    return None

        return assigned, granted_scalars, charged_scalars

    def _lease_is_live_holder(self, lease: ResourceLease) -> bool:
        """
        Return True iff `lease` is an active/reserved (non-releasing, non-released) lease whose
        assigned units are still attached to it (`P2-C1`, `REA6-01`).
        """
        if lease._released or lease._releasing:
            return False
        for up_id, uid in lease._assigned_units.items():
            slot = self._unit_pools[up_id].units[uid]
            if slot.lease_id != lease.lease_id or slot.state not in ("reserved", "active"):
                return False
        return True

    @staticmethod
    def _lease_is_non_preemptible_for(
        lease: ResourceLease,
        *,
        hw_priority: int,
        hw_can_preempt: bool,
        hw_preempt_policies: frozenset[PreemptPolicy] = frozenset({"hard_abort", "graceful_yield"}),
        caller_priority: int | None,
        caller_preempt_policies: frozenset[PreemptPolicy],
        caller_immutable_pins: dict[ResourceId, set[UnitId]] | None = None,
        exclude_leases: frozenset[str],
    ) -> bool:
        """Return True if `lease` cannot be cleared by `hw` (nor by `caller` in reclaim planning)."""
        if lease.lease_id in exclude_leases:
            return False
        hw_preempts = (
            hw_can_preempt
            and lease.preempt_policy in hw_preempt_policies
            and lease.base_priority > hw_priority
        )
        if hw_preempts:
            return False
        caller_preempts = (
            caller_priority is not None
            and lease.preempt_policy in caller_preempt_policies
            and lease.base_priority > caller_priority
            and not (
                caller_immutable_pins
                and any(
                    uid_v in caller_immutable_pins.get(up_v, ())
                    for up_v, uid_v in lease._assigned_units.items()
                )
            )
        )
        return not caller_preempts

    def _non_preemptible_scalar_usage_by_class(
        self,
        pool_id: ResourceId,
        hw_priority: int,
        *,
        exclude_units: set[UnitId] | None = None,
        can_preempt: bool = True,
        hw_preempt_policies: frozenset[PreemptPolicy] = frozenset({"hard_abort", "graceful_yield"}),
        include_transient_draining: bool = True,
        caller_priority: int | None = None,
        caller_preempt_policies: frozenset[PreemptPolicy] = frozenset(),
        caller_can_evict_cached: bool = False,
        caller_immutable_pins: dict[ResourceId, set[UnitId]] | None = None,
        exclude_leases: frozenset[str] = frozenset(),
        exclude_cached_units: frozenset[tuple[ResourceId, UnitId]] = frozenset(),
    ) -> tuple[int, dict[SchedulingClass, int]]:
        """
        Compute non-preemptible scalar charge total and healthy-only `by_class` map (`P2-C3`,
        `REA3-02`, `REA3-03`, `REA4-02`, `REA6-03`, `REA13-03`). Quarantined/releasing/evicting
        slots contribute to `total` only (zero `by_class` credit). When `not can_preempt`,
        un-evictable idle `cached` slots also count in `total` and `by_class` unless excluded or
        caller-evictable outside `caller_immutable_pins`.
        """
        sp = self._scalar_pools[pool_id]
        total = 0
        by_class: dict[SchedulingClass, int] = {}
        coupled_up_id = self._scalar_to_unit_pool.get(pool_id)
        if coupled_up_id is not None:
            up = self._unit_pools[coupled_up_id]
            imm_c = caller_immutable_pins.get(coupled_up_id, ()) if caller_immutable_pins else ()
            for slot in up.units.values():
                if slot.state == "quarantined":
                    total += slot.scalar_charge
                elif slot.state in ("releasing", "evicting"):
                    if not include_transient_draining:
                        continue
                    if exclude_units and slot.unit_id in exclude_units:
                        continue
                    total += slot.scalar_charge
                elif slot.state == "cached" and not can_preempt:
                    if exclude_units and slot.unit_id in exclude_units:
                        continue
                    if (coupled_up_id, slot.unit_id) in exclude_cached_units:
                        continue
                    if caller_can_evict_cached and slot.unit_id not in imm_c:
                        continue
                    total += slot.scalar_charge
                    if slot.owner_class is not None and slot.scalar_charge > 0:
                        by_class[slot.owner_class] = (
                            by_class.get(slot.owner_class, 0) + slot.scalar_charge
                        )
                elif slot.state in ("reserved", "active") and slot.lease_id is not None:
                    if exclude_units and slot.unit_id in exclude_units:
                        continue
                    lease = self._active_leases.get(slot.lease_id)
                    if lease is not None and self._lease_is_non_preemptible_for(
                        lease,
                        hw_priority=hw_priority,
                        hw_can_preempt=can_preempt,
                        hw_preempt_policies=hw_preempt_policies,
                        caller_priority=caller_priority,
                        caller_preempt_policies=caller_preempt_policies,
                        caller_immutable_pins=caller_immutable_pins,
                        exclude_leases=exclude_leases,
                    ):
                        total += slot.scalar_charge
                        by_class[lease.scheduling_class] = (
                            by_class.get(lease.scheduling_class, 0) + slot.scalar_charge
                        )
        for lease_id, (cls, units) in sp.uncoupled_charges.items():
            lease = self._active_leases.get(lease_id)
            if lease is None:
                continue
            if lease._releasing:
                if not include_transient_draining:
                    continue
                total += units
                continue
            if self._lease_is_non_preemptible_for(
                lease,
                hw_priority=hw_priority,
                hw_can_preempt=can_preempt,
                hw_preempt_policies=hw_preempt_policies,
                caller_priority=caller_priority,
                caller_preempt_policies=caller_preempt_policies,
                caller_immutable_pins=caller_immutable_pins,
                exclude_leases=exclude_leases,
            ):
                total += units
                by_class[cls] = by_class.get(cls, 0) + units
        return total, by_class

    def _non_preemptible_unit_usage_by_class(
        self,
        pool_id: ResourceId,
        hw_priority: int,
        *,
        exclude_units: set[UnitId] | None = None,
        can_preempt: bool = True,
        include_transient_draining: bool = True,
        caller_priority: int | None = None,
        caller_preempt_policies: frozenset[PreemptPolicy] = frozenset(),
        caller_can_evict_cached: bool = False,
        caller_immutable_pins: dict[ResourceId, set[UnitId]] | None = None,
        exclude_leases: frozenset[str] = frozenset(),
        exclude_cached_units: frozenset[tuple[ResourceId, UnitId]] = frozenset(),
    ) -> tuple[int, dict[SchedulingClass, int]]:
        """
        Compute non-preemptible unit charge total and healthy-only `by_class` map (`P2-C3`,
        `REA3-02`, `REA3-03`, `REA4-02`, `REA13-03`, `REA14-01`). Quarantined/releasing/evicting
        slots contribute to `total` only (zero `by_class` credit); releasing/evicting slots are
        skipped when `not include_transient_draining`. When `not can_preempt`, un-evictable
        idle `cached` slots also count in `total` and `by_class` unless excluded or caller-evictable
        outside `caller_immutable_pins`.
        """
        up = self._unit_pools[pool_id]
        imm_u = caller_immutable_pins.get(pool_id, ()) if caller_immutable_pins else ()
        total = 0
        by_class: dict[SchedulingClass, int] = {}
        for slot in up.units.values():
            if slot.state == "quarantined":
                total += 1
            elif slot.state in ("releasing", "evicting"):
                if not include_transient_draining:
                    continue
                if exclude_units and slot.unit_id in exclude_units:
                    continue
                total += 1
            elif slot.state == "cached" and not can_preempt:
                if exclude_units and slot.unit_id in exclude_units:
                    continue
                if (pool_id, slot.unit_id) in exclude_cached_units:
                    continue
                if caller_can_evict_cached and slot.unit_id not in imm_u:
                    continue
                total += 1
                if slot.owner_class is not None:
                    by_class[slot.owner_class] = by_class.get(slot.owner_class, 0) + 1
            elif slot.state in ("reserved", "active") and slot.lease_id is not None:
                if exclude_units and slot.unit_id in exclude_units:
                    continue
                lease = self._active_leases.get(slot.lease_id)
                if lease is not None and self._lease_is_non_preemptible_for(
                    lease,
                    hw_priority=hw_priority,
                    hw_can_preempt=can_preempt,
                    caller_priority=caller_priority,
                    caller_preempt_policies=caller_preempt_policies,
                    caller_immutable_pins=caller_immutable_pins,
                    exclude_leases=exclude_leases,
                ):
                    total += 1
                    by_class[lease.scheduling_class] = by_class.get(lease.scheduling_class, 0) + 1
        return total, by_class

    def _non_preemptible_scalar_usage(self, pool_id: ResourceId, caller_priority: int) -> int:
        return self._non_preemptible_scalar_usage_by_class(pool_id, caller_priority)[0]

    def _non_preemptible_unit_usage(self, pool_id: ResourceId, caller_priority: int) -> int:
        return self._non_preemptible_unit_usage_by_class(pool_id, caller_priority)[0]

    def _can_achieve_target_with_reclaim_or_hard_preempt(
        self,
        req: AllocationRequest,
        *,
        target_desired: bool,
        include_hard_abort: bool,
        include_graceful_yield: bool,
        higher_waiters: Sequence[_AllocatorWaiter] = (),
        req_effective_priority: int | None = None,
        now_mono: float | None = None,
    ) -> tuple[bool, list[tuple[ResourceId, UnitId]], list[ResourceLease]]:
        ok, idle, victims, _ = self._plan_reclaim_or_preempt(
            req,
            target_desired=target_desired,
            include_hard_abort=include_hard_abort,
            include_graceful_yield=include_graceful_yield,
            higher_waiters=higher_waiters,
            req_effective_priority=req_effective_priority,
            now_mono=now_mono,
        )
        return ok, idle, victims

    def _plan_reclaim_or_preempt(
        self,
        req: AllocationRequest,
        *,
        target_desired: bool,
        include_hard_abort: bool,
        include_graceful_yield: bool,
        higher_waiters: Sequence[_AllocatorWaiter] = (),
        req_effective_priority: int | None = None,
        now_mono: float | None = None,
    ) -> tuple[bool, list[tuple[ResourceId, UnitId]], list[ResourceLease], bool]:
        """
        Whole-vector feasibility planner (`H3`, Pass 2 §3.1, `REA-04`, `REA2-02`, `REA2-04`,
        `REA3-03`, `REA3-04`, `REA4-02`, `REA4-03`).

        Checks whether completing in-flight `"evicting"` units, evicting idle `"cached"` units,
        and optionally preempting strictly lower-`base_priority` `hard_abort`/`graceful_yield`
        active leases makes the COMPLETE resource vector feasible for `req` at `desired_units`
        (or `min_units`), honoring higher-priority waiters' `pinned_unit` reservations,
        unit/scalar `ClassReserve`s, and non-starvation backfill guards.

        Returns `(feasible, idle_units_to_evict, active_leases_to_preempt, used_pending_evicting)`.
        """
        eff_now = time.monotonic() if now_mono is None else now_mono
        allowed_policies: set[PreemptPolicy] = set()
        if include_hard_abort:
            allowed_policies.add("hard_abort")
        if include_graceful_yield:
            allowed_policies.add("graceful_yield")
        caller_preempt_pols = (
            frozenset(allowed_policies) if req.preempt_lower_priority else frozenset()
        )
        caller_can_evict_cached = req.preempt_lower_priority
        # REA8-02: A pinned cached unit will either be warm-reused in place or cold-evicted,
        # so exclude it from idle cached usage at pre-check and re-validate accurately post-sim.
        own_pinned_cached: set[tuple[ResourceId, UnitId]] = {
            (ud.resource_id, ud.pinned_unit)
            for ud in req.unit_demands
            if ud.pinned_unit is not None
            and self._unit_pools[ud.resource_id].units[ud.pinned_unit].state == "cached"
        }
        backfill_ok, reserved_pinned_units, max_backfill_scalars = self._higher_waiter_constraints(
            req,
            higher_waiters,
            eff_now,
            req_effective_priority=req_effective_priority,
            caller_preempt_policies=caller_preempt_pols,
            caller_can_evict_cached=caller_can_evict_cached,
            include_transient_draining=False,
            exclude_cached_units=frozenset(own_pinned_cached),
        )
        if not backfill_ok:
            return False, [], [], False

        idle_to_evict: list[tuple[ResourceId, UnitId]] = []
        leases_to_preempt: dict[str, ResourceLease] = {}

        # REA9-01: Track higher-waiter pinned units as a soft tie-breaker so unpinned higher-class
        # callers prefer evicting/preempting non-pinned slots before touching an aged waiter's pin.
        req_eff_for_soft = (
            req.base_priority if req_effective_priority is None else req_effective_priority
        )
        soft_hw_pinned_plan: dict[ResourceId, set[UnitId]] = {}
        for hw in higher_waiters:
            if self._effective_queue_priority(hw, eff_now) > req_eff_for_soft:
                continue
            for hud in hw.request.unit_demands:
                if hud.pinned_unit is not None:
                    soft_hw_pinned_plan.setdefault(hud.resource_id, set()).add(hud.pinned_unit)

        # Snapshot current pool charges
        unit_totals: dict[ResourceId, int] = {}
        unit_classes: dict[ResourceId, dict[SchedulingClass, int]] = {}
        for ud in req.unit_demands:
            t, c = self._unit_charges(ud.resource_id)
            unit_totals[ud.resource_id] = t
            unit_classes[ud.resource_id] = dict(c)

        scalar_totals: dict[ResourceId, int] = {}
        scalar_classes: dict[ResourceId, dict[SchedulingClass, int]] = {}
        for sd in req.scalar_demands:
            t, c = self._scalar_charges(sd.resource_id)
            scalar_totals[sd.resource_id] = t
            scalar_classes[sd.resource_id] = dict(c)

        # REA4-03 / REA6-03: Account for in-flight `"evicting"` and `"releasing"` units on
        # demanded/coupled pools so concurrent `_dispatch_waiters()` passes wait for already-running
        # async evictions/releases instead of prematurely degrading `prefer_full` to elastic,
        # self-evicting warm caches, or spuriously signaling `hard_abort` on active leases!
        # (`evicting`/`releasing` slots hold zero `by_class` credit per `P2-C3`, so completing
        # them purely reduces `unit_totals` and `scalar_totals`.)
        pending_evicting: set[tuple[ResourceId, UnitId]] = set()
        relevant_unit_pools: set[ResourceId] = {ud.resource_id for ud in req.unit_demands}
        for sd in req.scalar_demands:
            cup = self._scalar_to_unit_pool.get(sd.resource_id)
            if cup is not None:
                relevant_unit_pools.add(cup)
        for up_id in relevant_unit_pools:
            up_ev = self._unit_pools[up_id]
            csid_ev = up_ev.spec.coupled_scalar_pool
            for s_ev in up_ev.units.values():
                if s_ev.state in ("evicting", "releasing"):
                    contributes = False
                    if up_id in unit_totals:
                        unit_totals[up_id] = max(0, unit_totals[up_id] - 1)
                        contributes = True
                    if csid_ev is not None and csid_ev in scalar_totals and s_ev.scalar_charge > 0:
                        scalar_totals[csid_ev] = max(0, scalar_totals[csid_ev] - s_ev.scalar_charge)
                        contributes = True
                    if contributes:
                        pending_evicting.add((up_id, s_ev.unit_id))
        # REA7-02: Account for in-flight releasing uncoupled scalar charges too (`H3`, `P2-C3`).
        pending_uncoupled_draining = False
        for sd in req.scalar_demands:
            sp_ev = self._scalar_pools[sd.resource_id]
            for lid_ev, (_, u_ev) in sp_ev.uncoupled_charges.items():
                lease_ev = self._active_leases.get(lid_ev)
                if lease_ev is not None and lease_ev._releasing and u_ev > 0:
                    scalar_totals[sd.resource_id] = max(0, scalar_totals[sd.resource_id] - u_ev)
                    pending_uncoupled_draining = True

        # Snapshot clean post-pending-draining pool charges BEFORE eager Step 1 / Step 2 mutations
        # so `_evaluate_candidate_plan` and clean-baseline reconciliation (`REA13-01..04`) can
        # evaluate and prune complete candidate plans cleanly without baked-in Step 1/2 side effects.
        init_unit_totals: dict[ResourceId, int] = dict(unit_totals)
        init_unit_classes: dict[ResourceId, dict[SchedulingClass, int]] = {
            k: dict(v) for k, v in unit_classes.items()
        }
        init_scalar_totals: dict[ResourceId, int] = dict(scalar_totals)
        init_scalar_classes: dict[ResourceId, dict[SchedulingClass, int]] = {
            k: dict(v) for k, v in scalar_classes.items()
        }
        mandatory_evicts: set[tuple[ResourceId, UnitId]] = set()
        mandatory_victims: dict[str, ResourceLease] = {}

        def _simulate_evict_slot(up_id: ResourceId, slot: _UnitSlot) -> None:
            if (up_id, slot.unit_id) in idle_to_evict:
                return
            idle_to_evict.append((up_id, slot.unit_id))
            up = self._unit_pools[up_id]
            if up_id in unit_totals:
                unit_totals[up_id] = max(0, unit_totals[up_id] - 1)
                if slot.owner_class is not None:
                    unit_classes[up_id][slot.owner_class] = max(
                        0, unit_classes[up_id].get(slot.owner_class, 0) - 1
                    )
            csid = up.spec.coupled_scalar_pool
            if csid is not None and csid in scalar_totals and slot.scalar_charge > 0:
                scalar_totals[csid] = max(0, scalar_totals[csid] - slot.scalar_charge)
                if slot.owner_class is not None:
                    scalar_classes[csid][slot.owner_class] = max(
                        0, scalar_classes[csid].get(slot.owner_class, 0) - slot.scalar_charge
                    )

        def _simulate_preempt_lease(lease: ResourceLease) -> None:
            if lease.lease_id in leases_to_preempt:
                return
            leases_to_preempt[lease.lease_id] = lease
            for up_id in lease._assigned_units:
                if up_id in unit_totals:
                    unit_totals[up_id] = max(0, unit_totals[up_id] - 1)
                    unit_classes[up_id][lease.scheduling_class] = max(
                        0, unit_classes[up_id].get(lease.scheduling_class, 0) - 1
                    )
            for sid, ch in lease._charged_scalars.items():
                if sid in scalar_totals:
                    scalar_totals[sid] = max(0, scalar_totals[sid] - ch)
                    scalar_classes[sid][lease.scheduling_class] = max(
                        0, scalar_classes[sid].get(lease.scheduling_class, 0) - ch
                    )

        def _eligible_active_victims(
            *,
            policy_filter: set[PreemptPolicy],
            on_unit_pool: ResourceId | None = None,
            pinned_unit: UnitId | None = None,
            excluded_units: set[UnitId] | None = None,
            on_scalar_pool: ResourceId | None = None,
            all_excluded_pins: dict[ResourceId, set[UnitId]] | None = None,
            ignore_preempted: frozenset[str] | None = None,
        ) -> list[ResourceLease]:
            pin_guard = reserved_pinned_units if all_excluded_pins is None else all_excluded_pins
            skip_lids = leases_to_preempt if ignore_preempted is None else ignore_preempted
            cands: list[ResourceLease] = []
            for lease in self._active_leases.values():
                if not self._lease_is_live_holder(lease):
                    continue
                if lease.lease_id in skip_lids:
                    continue
                if lease.preempt_policy not in policy_filter:
                    continue
                if lease.base_priority <= req.base_priority:
                    continue
                if any(
                    uid_v in pin_guard.get(up_v, ())
                    for up_v, uid_v in lease._assigned_units.items()
                ):
                    continue
                if on_unit_pool is not None:
                    if on_unit_pool not in lease._assigned_units:
                        continue
                    assigned_uid = lease._assigned_units[on_unit_pool]
                    if pinned_unit is not None and assigned_uid != pinned_unit:
                        continue
                    if excluded_units and assigned_uid in excluded_units:
                        continue
                if on_scalar_pool is not None and on_scalar_pool not in lease._charged_scalars:
                    continue
                cands.append(lease)
            # Evict non-soft-pinned victims first, then lowest priority & largest scalar footprint
            cands.sort(
                key=lambda lv: (
                    1
                    if any(
                        uid_l in soft_hw_pinned_plan.get(up_l, ())
                        for up_l, uid_l in lv._assigned_units.items()
                    )
                    else 0,
                    0 if lv.preempt_policy == "hard_abort" else 1,
                    -lv.base_priority,
                    -sum(lv._charged_scalars.values()),
                    lv.acquired_at_mono,
                )
            )
            return cands

        # Track warm-reused pinned slots per coupled scalar pool (`REA3-04`) and all warm-reused
        # pinned unit slots (including 0-charge cached slots, `REA8-02`)
        warm_reused_pinned: dict[ResourceId, tuple[ResourceId, _UnitSlot]] = {}
        warm_reused_pinned_units: set[tuple[ResourceId, UnitId]] = set()

        # Step 1: Ensure every UnitDemand has an available unit (via idle eviction or preemption)
        for ud in req.unit_demands:
            up = self._unit_pools[ud.resource_id]
            if ud.pinned_unit is not None:
                pslot = up.units[ud.pinned_unit]
                if pslot.state in ("quarantined", "releasing", "evicting"):
                    # Quarantined or in-flight transition: wait/fail without preempting unrelated victims
                    return False, [], [], False
                pinned_warm_reuse = False
                if pslot.state == "cached":
                    # Evict if incompatible or if unproven in-place peak
                    if self._unit_is_cache_compatible(pslot, ud, req) and (
                        up.spec.proven_inplace_peak_bound or pslot.scalar_charge == 0
                    ):
                        pinned_warm_reuse = True
                        warm_reused_pinned_units.add((ud.resource_id, pslot.unit_id))
                        if up.spec.coupled_scalar_pool is not None and pslot.scalar_charge > 0:
                            warm_reused_pinned[up.spec.coupled_scalar_pool] = (
                                ud.resource_id,
                                pslot,
                            )
                    else:
                        mandatory_evicts.add((ud.resource_id, pslot.unit_id))
                        _simulate_evict_slot(ud.resource_id, pslot)
                elif pslot.state in ("reserved", "active") and pslot.lease_id is not None:
                    holder = self._active_leases.get(pslot.lease_id)
                    if (
                        holder is None
                        or not self._lease_is_live_holder(holder)
                        or holder.preempt_policy not in allowed_policies
                        or holder.base_priority <= req.base_priority
                        or any(
                            uid_v in reserved_pinned_units.get(up_v, ())
                            for up_v, uid_v in holder._assigned_units.items()
                        )
                    ):
                        return False, [], [], False
                    mandatory_victims[holder.lease_id] = holder
                    _simulate_preempt_lease(holder)

                # REA2-02: Enforce unit-pool `ClassReserve`s on the pinned-unit path so we
                # never spuriously evict/preempt a pinned unit when reserves still bar admission.
                excluded_other = reserved_pinned_units.get(ud.resource_id, set()) | {ud.pinned_unit}

                def _pinned_reserve_ok(
                    _ud: UnitDemand = ud,
                    _up: _UnitPoolState = up,
                    _pslot: _UnitSlot = pslot,
                    _warm: bool = pinned_warm_reuse,
                ) -> bool:
                    post_c = dict(unit_classes[_ud.resource_id])
                    if _warm:
                        post_tot = unit_totals[_ud.resource_id]
                        if _pslot.owner_class is not None:
                            post_c[_pslot.owner_class] = max(
                                0, post_c.get(_pslot.owner_class, 0) - 1
                            )
                    else:
                        post_tot = unit_totals[_ud.resource_id] + 1
                    post_c[req.scheduling_class] = post_c.get(req.scheduling_class, 0) + 1
                    return self._check_post_grant_reserves(
                        capacity=len(_up.units),
                        reserves=_up.reserves_by_class,
                        total_post=post_tot,
                        class_post=post_c,
                        caller_class=req.scheduling_class,
                    )

                if not _pinned_reserve_ok():
                    soft_u = soft_hw_pinned_plan.get(ud.resource_id, set())
                    other_cached = sorted(
                        (
                            s
                            for s in up.units.values()
                            if s.state == "cached" and s.unit_id not in excluded_other
                        ),
                        key=lambda s: (
                            1 if s.unit_id in soft_u else 0,
                            -(s.base_priority or 999),
                            s.last_used_mono,
                            str(s.unit_id),
                        ),
                    )
                    for cs in other_cached:
                        # Skip higher-class cached slots holding only their own reserve (net 0 headroom)
                        if (
                            cs.owner_class is not None
                            and cs.owner_class < req.scheduling_class
                            and unit_classes[ud.resource_id].get(cs.owner_class, 0)
                            <= up.reserves_by_class.get(cs.owner_class, 0)
                        ):
                            continue
                        _simulate_evict_slot(ud.resource_id, cs)
                        if _pinned_reserve_ok():
                            break
                if not _pinned_reserve_ok() and allowed_policies:
                    for victim in _eligible_active_victims(
                        policy_filter=allowed_policies,
                        on_unit_pool=ud.resource_id,
                        excluded_units=excluded_other,
                    ):
                        _simulate_preempt_lease(victim)
                        if _pinned_reserve_ok():
                            break
                if not _pinned_reserve_ok():
                    return False, [], [], False
            else:
                excluded_u = reserved_pinned_units.get(ud.resource_id, set())

                # Check if an available unit (not pinned by a higher waiter) exists and fits reserve
                def _unit_ok(
                    _ud: UnitDemand = ud,
                    _up: _UnitPoolState = up,
                    _excluded: set[UnitId] = excluded_u,
                ) -> bool:
                    has_free = any(
                        s.unit_id not in _excluded
                        and (
                            s.state == "available"
                            or (_ud.resource_id, s.unit_id) in idle_to_evict
                            or (_ud.resource_id, s.unit_id) in pending_evicting
                        )
                        for s in _up.units.values()
                    ) or any(
                        _ud.resource_id in lv._assigned_units
                        and lv._assigned_units[_ud.resource_id] not in _excluded
                        for lv in leases_to_preempt.values()
                    )
                    if not has_free:
                        return False
                    post_c = dict(unit_classes[_ud.resource_id])
                    post_c[req.scheduling_class] = post_c.get(req.scheduling_class, 0) + 1
                    return self._check_post_grant_reserves(
                        capacity=len(_up.units),
                        reserves=_up.reserves_by_class,
                        total_post=unit_totals[_ud.resource_id] + 1,
                        class_post=post_c,
                        caller_class=req.scheduling_class,
                    )

                if not _unit_ok():
                    # Try evicting idle cached units first (never evict a higher waiter's pinned unit)
                    soft_u = soft_hw_pinned_plan.get(ud.resource_id, set())
                    cached_slots = sorted(
                        (
                            s
                            for s in up.units.values()
                            if s.state == "cached" and s.unit_id not in excluded_u
                        ),
                        key=lambda s: (
                            1 if s.unit_id in soft_u else 0,
                            -(s.base_priority or 999),
                            s.last_used_mono,
                            str(s.unit_id),
                        ),
                    )
                    for cs in cached_slots:
                        # REA3-05: Skip reserve-bound higher-class cached slots unless evicting
                        # them actually supplies a missing free unit while reserves already pass.
                        if (
                            cs.owner_class is not None
                            and cs.owner_class < req.scheduling_class
                            and unit_classes[ud.resource_id].get(cs.owner_class, 0)
                            <= up.reserves_by_class.get(cs.owner_class, 0)
                        ):
                            has_free_already = any(
                                s.unit_id not in excluded_u
                                and (
                                    s.state == "available"
                                    or (ud.resource_id, s.unit_id) in idle_to_evict
                                    or (ud.resource_id, s.unit_id) in pending_evicting
                                )
                                for s in up.units.values()
                            ) or any(
                                ud.resource_id in lv._assigned_units
                                and lv._assigned_units[ud.resource_id] not in excluded_u
                                for lv in leases_to_preempt.values()
                            )
                            post_c_chk = dict(unit_classes[ud.resource_id])
                            post_c_chk[req.scheduling_class] = (
                                post_c_chk.get(req.scheduling_class, 0) + 1
                            )
                            reserve_fails = not self._check_post_grant_reserves(
                                capacity=len(up.units),
                                reserves=up.reserves_by_class,
                                total_post=unit_totals[ud.resource_id] + 1,
                                class_post=post_c_chk,
                                caller_class=req.scheduling_class,
                            )
                            if has_free_already or reserve_fails:
                                continue
                        _simulate_evict_slot(ud.resource_id, cs)
                        if _unit_ok():
                            break
                if not _unit_ok() and allowed_policies:
                    for victim in _eligible_active_victims(
                        policy_filter=allowed_policies,
                        on_unit_pool=ud.resource_id,
                        excluded_units=excluded_u,
                    ):
                        _simulate_preempt_lease(victim)
                        if _unit_ok():
                            break
                if not _unit_ok():
                    return False, [], [], False

        # Step 2: Ensure every ScalarDemand meets target (`desired` or `min`) honoring P2-C2
        # warm-reuse transition peak, scalar ClassReserves, and backfill ceilings (`REA3-04`, `REA3-05`).
        for sd in req.scalar_demands:
            sid = sd.resource_id
            target = sd.desired_units if target_desired else sd.min_units
            backfill_cap = max_backfill_scalars.get(sid)
            if backfill_cap is not None and target > backfill_cap:
                return False, [], [], False
            sp = self._scalar_pools[sid]
            warm_info = warm_reused_pinned.get(sid)
            if warm_info is not None and (warm_info[0], warm_info[1].unit_id) in idle_to_evict:
                warm_info = None

            def _cold_avail(
                _sid: ResourceId = sid,
                _sp: _ScalarPoolState = sp,
                _cap: int | None = backfill_cap,
            ) -> int:
                withheld = sum(
                    max(0, r_b - scalar_classes[_sid].get(b, 0))
                    for b, r_b in _sp.reserves_by_class.items()
                    if b < req.scheduling_class
                )
                av = max(_sp.spec.capacity - withheld - scalar_totals[_sid], 0)
                return min(av, _cap) if _cap is not None else av

            def _warm_state(
                _warm_pslot: _UnitSlot,
                _sid: ResourceId = sid,
                _sp: _ScalarPoolState = sp,
                _cap: int | None = backfill_cap,
            ) -> tuple[int, dict[SchedulingClass, int]]:
                old_c = _warm_pslot.scalar_charge
                base_tot = scalar_totals[_sid] - old_c
                base_cls = dict(scalar_classes[_sid])
                if _warm_pslot.owner_class is not None:
                    base_cls[_warm_pslot.owner_class] = max(
                        0, base_cls.get(_warm_pslot.owner_class, 0) - old_c
                    )
                withheld = sum(
                    max(0, r_b - base_cls.get(b, 0))
                    for b, r_b in _sp.reserves_by_class.items()
                    if b < req.scheduling_class
                )
                av = max(_sp.spec.capacity - withheld - base_tot, 0)
                if _cap is not None:
                    av = min(av, _cap)
                return av, base_cls

            coupled_up_id = self._scalar_to_unit_pool.get(sid)

            def _eligible_other_cached(
                *,
                exclude_uid: UnitId | None,
                _coupled_up_id: ResourceId | None = coupled_up_id,
            ) -> list[_UnitSlot]:
                if _coupled_up_id is None:
                    return []
                up_c = self._unit_pools[_coupled_up_id]
                excl_c = set(reserved_pinned_units.get(_coupled_up_id, set()))
                if exclude_uid is not None:
                    excl_c.add(exclude_uid)
                soft_c = soft_hw_pinned_plan.get(_coupled_up_id, set())
                return sorted(
                    (
                        s
                        for s in up_c.units.values()
                        if s.state == "cached"
                        and s.scalar_charge > 0
                        and (_coupled_up_id, s.unit_id) not in idle_to_evict
                        and s.unit_id not in excl_c
                    ),
                    key=lambda s: (
                        1 if s.unit_id in soft_c else 0,
                        -(s.base_priority or 999),
                        -s.scalar_charge,
                        s.last_used_mono,
                    ),
                )

            def _is_scalar_reserve_bound(
                cs: _UnitSlot,
                cls_map: dict[SchedulingClass, int],
                _sp: _ScalarPoolState = sp,
            ) -> bool:
                return (
                    cs.owner_class is not None
                    and cs.owner_class < req.scheduling_class
                    and cls_map.get(cs.owner_class, 0)
                    <= _sp.reserves_by_class.get(cs.owner_class, 0)
                )

            if warm_info is not None:
                warm_up_id, warm_pslot = warm_info
                old_cached = warm_pslot.scalar_charge
                min_peak = max(old_cached, target)
                warm_av, warm_cls = _warm_state(warm_pslot)

                if warm_av < min_peak:
                    # If warm peak > target and cannot fit backfill_cap (or caller forbids
                    # touching other slots), cold-evict the pinned slot right away so we only
                    # need `target` instead of livelocking on `old_cached`.
                    if old_cached > target and (
                        (backfill_cap is not None and old_cached > backfill_cap)
                        or (not req.preempt_lower_priority)
                    ):
                        _simulate_evict_slot(warm_up_id, warm_pslot)
                        warm_info = None
                    else:
                        # Check whether evicting other non-reserve-bound idle caches can reach
                        # `min_peak` while preserving `warm_pslot`'s warm cache.
                        other_caches = _eligible_other_cached(exclude_uid=warm_pslot.unit_id)
                        if old_cached > target:
                            # Dry-run whether other non-reserve-bound idle caches genuinely reach
                            # `min_peak`; if not, cold-evict `warm_pslot` first so the cold loop
                            # evicts only the minimum caches needed for `target` (`REA3-04`, `REA4-07`).
                            sim_tot = scalar_totals[sid] - old_cached
                            sim_cls = dict(warm_cls)
                            can_preserve_warm = False
                            for cs in other_caches:
                                if _is_scalar_reserve_bound(cs, sim_cls):
                                    continue
                                sim_tot = max(0, sim_tot - cs.scalar_charge)
                                if cs.owner_class is not None:
                                    sim_cls[cs.owner_class] = max(
                                        0, sim_cls.get(cs.owner_class, 0) - cs.scalar_charge
                                    )
                                w_sim = sum(
                                    max(0, r_b - sim_cls.get(b, 0))
                                    for b, r_b in sp.reserves_by_class.items()
                                    if b < req.scheduling_class
                                )
                                av_sim = max(sp.spec.capacity - w_sim - sim_tot, 0)
                                if backfill_cap is not None:
                                    av_sim = min(av_sim, backfill_cap)
                                if av_sim >= min_peak:
                                    can_preserve_warm = True
                                    break
                            if can_preserve_warm:
                                for cs in other_caches:
                                    warm_av, warm_cls = _warm_state(warm_pslot)
                                    if warm_av >= min_peak:
                                        break
                                    if _is_scalar_reserve_bound(cs, warm_cls):
                                        continue
                                    assert coupled_up_id is not None
                                    _simulate_evict_slot(coupled_up_id, cs)
                            else:
                                _simulate_evict_slot(warm_up_id, warm_pslot)
                                warm_info = None
                        else:
                            for cs in other_caches:
                                warm_av, warm_cls = _warm_state(warm_pslot)
                                if warm_av >= min_peak:
                                    break
                                if _is_scalar_reserve_bound(cs, warm_cls):
                                    continue
                                assert coupled_up_id is not None
                                _simulate_evict_slot(coupled_up_id, cs)

                if warm_info is not None:
                    warm_av, _ = _warm_state(warm_pslot)
                    if warm_av < min_peak and allowed_policies:
                        for victim in _eligible_active_victims(
                            policy_filter=allowed_policies, on_scalar_pool=sid
                        ):
                            _simulate_preempt_lease(victim)
                            warm_av, _ = _warm_state(warm_pslot)
                            if warm_av >= min_peak:
                                break
                    warm_av, _ = _warm_state(warm_pslot)
                    if warm_av < min_peak:
                        return False, [], [], False

            if warm_info is None:
                if _cold_avail() < target and coupled_up_id is not None:
                    for cs in _eligible_other_cached(exclude_uid=None):
                        if _cold_avail() >= target:
                            break
                        if _is_scalar_reserve_bound(cs, scalar_classes[sid]):
                            continue
                        _simulate_evict_slot(coupled_up_id, cs)
                if _cold_avail() < target and allowed_policies:
                    for victim in _eligible_active_victims(
                        policy_filter=allowed_policies, on_scalar_pool=sid
                    ):
                        _simulate_preempt_lease(victim)
                        if _cold_avail() >= target:
                            break
                if _cold_avail() < target:
                    return False, [], [], False

        # REA3-03 / REA4-02 / REA8-02 / REA10-01 / REA10-02 / REA13-01..04:
        # Pure complete-plan validator (enforcing mandatory pinned demands, exact zero-optimism
        # `_higher_waiter_constraints`, unit reserves + physical `has_usable` outside post pins,
        # and scalar reserves + `P2-C2` warm peaks + `post_backfill`), clean-baseline band-ordered
        # `k = 0, 1, 2...` solver, and fixed-point whole-plan backward pruning.
        def _evaluate_candidate_plan(
            evicts: frozenset[tuple[ResourceId, UnitId]],
            victims: Sequence[ResourceLease],
        ) -> bool:
            victim_ids = frozenset(lv.lease_id for lv in victims)
            active_warm_units = frozenset(k for k in warm_reused_pinned_units if k not in evicts)
            active_warm_by_sid = {
                sid: info
                for sid, info in warm_reused_pinned.items()
                if (info[0], info[1].unit_id) not in evicts
            }
            for ud_m in req.unit_demands:
                if ud_m.pinned_unit is None:
                    continue
                ps_m = self._unit_pools[ud_m.resource_id].units[ud_m.pinned_unit]
                if ps_m.state == "cached":
                    if (ud_m.resource_id, ps_m.unit_id) not in active_warm_units and (
                        ud_m.resource_id,
                        ps_m.unit_id,
                    ) not in evicts:
                        return False
                elif ps_m.state in ("reserved", "active") and ps_m.lease_id not in victim_ids:
                    return False

            post_reserved_pinned: dict[ResourceId, set[UnitId]] = {}
            post_backfill: dict[ResourceId, int] = {}
            if higher_waiters:
                post_ok, post_reserved_pinned, post_backfill = self._higher_waiter_constraints(
                    req,
                    higher_waiters,
                    eff_now,
                    req_effective_priority=req_effective_priority,
                    caller_preempt_policies=frozenset(),
                    caller_can_evict_cached=False,
                    include_transient_draining=False,
                    exclude_leases=victim_ids,
                    exclude_cached_units=evicts | active_warm_units,
                )
                if not post_ok:
                    return False
                for ev_up, ev_uid in evicts:
                    if ev_uid in post_reserved_pinned.get(ev_up, ()):
                        return False
                for wr_up, wr_uid in active_warm_units:
                    if wr_uid in post_reserved_pinned.get(wr_up, ()):
                        return False
                for lv in victims:
                    for lp_up, lp_uid in lv._assigned_units.items():
                        if lp_uid in post_reserved_pinned.get(lp_up, ()):
                            return False

            # Simulate exact post-(evicts, victims) pool charges from clean `init_*` snapshots
            u_tot = dict(init_unit_totals)
            u_cls = {k: dict(v) for k, v in init_unit_classes.items()}
            s_tot = dict(init_scalar_totals)
            s_cls = {k: dict(v) for k, v in init_scalar_classes.items()}
            for ev_up, ev_uid in evicts:
                up_e = self._unit_pools[ev_up]
                sl_e = up_e.units[ev_uid]
                if ev_up in u_tot:
                    u_tot[ev_up] = max(0, u_tot[ev_up] - 1)
                    if sl_e.owner_class is not None:
                        u_cls[ev_up][sl_e.owner_class] = max(
                            0, u_cls[ev_up].get(sl_e.owner_class, 0) - 1
                        )
                csid_e = up_e.spec.coupled_scalar_pool
                if csid_e is not None and csid_e in s_tot and sl_e.scalar_charge > 0:
                    s_tot[csid_e] = max(0, s_tot[csid_e] - sl_e.scalar_charge)
                    if sl_e.owner_class is not None:
                        s_cls[csid_e][sl_e.owner_class] = max(
                            0, s_cls[csid_e].get(sl_e.owner_class, 0) - sl_e.scalar_charge
                        )
            for lv in victims:
                for up_v in lv._assigned_units:
                    if up_v in u_tot:
                        u_tot[up_v] = max(0, u_tot[up_v] - 1)
                        u_cls[up_v][lv.scheduling_class] = max(
                            0, u_cls[up_v].get(lv.scheduling_class, 0) - 1
                        )
                for sid_v, ch_v in lv._charged_scalars.items():
                    if sid_v in s_tot and ch_v > 0:
                        s_tot[sid_v] = max(0, s_tot[sid_v] - ch_v)
                        s_cls[sid_v][lv.scheduling_class] = max(
                            0, s_cls[sid_v].get(lv.scheduling_class, 0) - ch_v
                        )

            for ud_chk in req.unit_demands:
                up_chk = self._unit_pools[ud_chk.resource_id]
                post_excl = post_reserved_pinned.get(ud_chk.resource_id, ())
                post_c = dict(u_cls[ud_chk.resource_id])
                if ud_chk.pinned_unit is not None:
                    if ud_chk.pinned_unit in post_excl:
                        return False
                    is_warm = (ud_chk.resource_id, ud_chk.pinned_unit) in active_warm_units
                    if is_warm:
                        post_tot = u_tot[ud_chk.resource_id]
                        ps_chk = up_chk.units[ud_chk.pinned_unit]
                        if ps_chk.owner_class is not None:
                            post_c[ps_chk.owner_class] = max(
                                0, post_c.get(ps_chk.owner_class, 0) - 1
                            )
                    else:
                        post_tot = u_tot[ud_chk.resource_id] + 1
                else:
                    has_usable = any(
                        s_chk.unit_id not in post_excl
                        and (
                            s_chk.state == "available"
                            or (ud_chk.resource_id, s_chk.unit_id) in evicts
                            or (ud_chk.resource_id, s_chk.unit_id) in pending_evicting
                        )
                        for s_chk in up_chk.units.values()
                    ) or any(
                        ud_chk.resource_id in lv._assigned_units
                        and lv._assigned_units[ud_chk.resource_id] not in post_excl
                        for lv in victims
                    )
                    if not has_usable:
                        return False
                    post_tot = u_tot[ud_chk.resource_id] + 1
                post_c[req.scheduling_class] = post_c.get(req.scheduling_class, 0) + 1
                if not self._check_post_grant_reserves(
                    capacity=len(up_chk.units),
                    reserves=up_chk.reserves_by_class,
                    total_post=post_tot,
                    class_post=post_c,
                    caller_class=req.scheduling_class,
                ):
                    return False

            for sd_chk in req.scalar_demands:
                sid = sd_chk.resource_id
                target_s = sd_chk.desired_units if target_desired else sd_chk.min_units
                sp_chk = self._scalar_pools[sid]
                w_info = active_warm_by_sid.get(sid)
                if w_info is not None:
                    w_pslot = w_info[1]
                    old_c = w_pslot.scalar_charge
                    eff_need = max(old_c, target_s)
                    base_tot = s_tot[sid] - old_c
                    base_cls = dict(s_cls[sid])
                    if w_pslot.owner_class is not None:
                        base_cls[w_pslot.owner_class] = max(
                            0, base_cls.get(w_pslot.owner_class, 0) - old_c
                        )
                    withheld = sum(
                        max(0, r_b - base_cls.get(b, 0))
                        for b, r_b in sp_chk.reserves_by_class.items()
                        if b < req.scheduling_class
                    )
                    av = max(sp_chk.spec.capacity - withheld - base_tot, 0)
                else:
                    eff_need = target_s
                    withheld = sum(
                        max(0, r_b - s_cls[sid].get(b, 0))
                        for b, r_b in sp_chk.reserves_by_class.items()
                        if b < req.scheduling_class
                    )
                    av = max(sp_chk.spec.capacity - withheld - s_tot[sid], 0)
                if sid in post_backfill:
                    av = min(av, post_backfill[sid])
                if av < eff_need:
                    return False
            return True

        def _victim_band(lv: ResourceLease) -> tuple[int, int, int]:
            return (
                1
                if any(
                    uid_l in soft_hw_pinned_plan.get(up_l, ())
                    for up_l, uid_l in lv._assigned_units.items()
                )
                else 0,
                0 if lv.preempt_policy == "hard_abort" else 1,
                -lv.base_priority,
            )

        def _prune_plan_to_fixed_point(
            evicts_list: list[tuple[ResourceId, UnitId]],
            victims_list: list[ResourceLease],
        ) -> tuple[list[tuple[ResourceId, UnitId]], list[ResourceLease]]:
            ev_cur = list(evicts_list)
            vic_cur = list(victims_list)
            changed = True
            while changed:
                changed = False
                # Drop redundant active victims first (back-to-front: highest-priority /
                # soft-pinned victims pruned first — `H3`, `REA13-02`, `REA13-04`).
                for i in range(len(vic_cur) - 1, -1, -1):
                    pruned_v = vic_cur[:i] + vic_cur[i + 1 :]
                    if _evaluate_candidate_plan(frozenset(ev_cur), pruned_v):
                        vic_cur = pruned_v
                        changed = True
                # Then drop redundant idle cache evictions (back-to-front: cold-warm /
                # reserve-bound / soft-pinned / higher-class caches pruned first).
                for i in range(len(ev_cur) - 1, -1, -1):
                    pruned_e = ev_cur[:i] + ev_cur[i + 1 :]
                    if _evaluate_candidate_plan(frozenset(pruned_e), vic_cur):
                        ev_cur = pruned_e
                        changed = True
            return ev_cur, vic_cur

        req_eff_p = req.base_priority if req_effective_priority is None else req_effective_priority
        has_lower_cls_hw = any(
            self._effective_queue_priority(hw, eff_now) <= req_eff_p
            and req.scheduling_class < hw.request.scheduling_class
            for hw in higher_waiters
        )

        final_evicts: list[tuple[ResourceId, UnitId]] = list(idle_to_evict)
        final_victims: list[ResourceLease] = list(leases_to_preempt.values())

        step_valid = _evaluate_candidate_plan(frozenset(final_evicts), final_victims)

        if not step_valid and not has_lower_cls_hw:
            return False, [], [], False

        if (has_lower_cls_hw and not step_valid) or bool(final_victims):
            # Clean-baseline band-ordered `k = 0, 1, 2...` solver (`REA13-01..04`, `REA14-03`):
            # Evaluate from the clean mandatory baseline `(mandatory_evicts, mandatory_victims)`
            # with per-combo `combo_pins` filtering (eliminating multi-pool soft-pin poisoning
            # and Step-1/2 baked-in priority inversions) and physical-unit escape hatch for
            # reserve-bound higher-class caches.
            demanded_unpinned_unit_pools: set[ResourceId] = {
                ud_u.resource_id for ud_u in req.unit_demands if ud_u.pinned_unit is None
            }
            _, permanent_protected_pins, _ = self._higher_waiter_constraints(
                req,
                higher_waiters,
                eff_now,
                req_effective_priority=req_effective_priority,
                caller_preempt_policies=caller_preempt_pols,
                caller_can_evict_cached=caller_can_evict_cached,
                include_transient_draining=False,
                exclude_leases=frozenset(mandatory_victims.keys()),
                exclude_cached_units=frozenset(mandatory_evicts) | warm_reused_pinned_units,
            )

            # Snapshot clean post-mandatory class charges across all relevant pools
            clean_u_cls: dict[ResourceId, dict[SchedulingClass, int]] = {}
            for up_id in relevant_unit_pools:
                clean_u_cls[up_id] = (
                    dict(init_unit_classes[up_id])
                    if up_id in init_unit_classes
                    else dict(self._unit_charges(up_id)[1])
                )
            clean_s_cls: dict[ResourceId, dict[SchedulingClass, int]] = {}
            for up_id in relevant_unit_pools:
                csid_r = self._unit_pools[up_id].spec.coupled_scalar_pool
                if csid_r is not None and csid_r not in clean_s_cls:
                    clean_s_cls[csid_r] = (
                        dict(init_scalar_classes[csid_r])
                        if csid_r in init_scalar_classes
                        else dict(self._scalar_charges(csid_r)[1])
                    )
            for ev_up, ev_uid in mandatory_evicts:
                up_m = self._unit_pools[ev_up]
                sl_m = up_m.units[ev_uid]
                if sl_m.owner_class is not None:
                    clean_u_cls[ev_up][sl_m.owner_class] = max(
                        0, clean_u_cls[ev_up].get(sl_m.owner_class, 0) - 1
                    )
                    csid_m = up_m.spec.coupled_scalar_pool
                    if csid_m is not None and csid_m in clean_s_cls and sl_m.scalar_charge > 0:
                        clean_s_cls[csid_m][sl_m.owner_class] = max(
                            0, clean_s_cls[csid_m].get(sl_m.owner_class, 0) - sl_m.scalar_charge
                        )
            for lv_m in mandatory_victims.values():
                for up_v in lv_m._assigned_units:
                    if up_v in clean_u_cls:
                        clean_u_cls[up_v][lv_m.scheduling_class] = max(
                            0, clean_u_cls[up_v].get(lv_m.scheduling_class, 0) - 1
                        )
                for sid_v, ch_v in lv_m._charged_scalars.items():
                    if sid_v in clean_s_cls and ch_v > 0:
                        clean_s_cls[sid_v][lv_m.scheduling_class] = max(
                            0, clean_s_cls[sid_v].get(lv_m.scheduling_class, 0) - ch_v
                        )

            def _cache_is_reserve_bound(
                up_id_c: ResourceId,
                cs_c: _UnitSlot,
                u_cls_map: dict[ResourceId, dict[SchedulingClass, int]],
                s_cls_map: dict[ResourceId, dict[SchedulingClass, int]],
            ) -> bool:
                # REA12-01: Reserve-bound ONLY when eviction yields zero net headroom on
                # EVERY constrained axis.
                if cs_c.owner_class is None or cs_c.owner_class >= req.scheduling_class:
                    return False
                up_obj = self._unit_pools[up_id_c]
                u_res = up_obj.reserves_by_class.get(cs_c.owner_class, 0)
                u_has_excess = (u_res == 0) or (u_cls_map[up_id_c].get(cs_c.owner_class, 0) > u_res)
                csid_obj = up_obj.spec.coupled_scalar_pool
                s_has_excess = False
                if csid_obj is not None and csid_obj in s_cls_map and cs_c.scalar_charge > 0:
                    sp_obj = self._scalar_pools[csid_obj]
                    s_res = sp_obj.reserves_by_class.get(cs_c.owner_class, 0)
                    s_has_excess = (s_res == 0) or (
                        s_cls_map[csid_obj].get(cs_c.owner_class, 0) > s_res
                    )
                return not (u_has_excess or s_has_excess)

            # Collect and classify ALL candidate idle caches (`rb_rank`: 0 = non-reserve-bound,
            # 1 = reserve-bound higher-class on a demanded unpinned pool for `REA13-01` physical
            # `has_usable` unit escape hatch).
            raw_caches: list[tuple[ResourceId, _UnitSlot]] = []
            if caller_can_evict_cached:
                for up_id in sorted(relevant_unit_pools):
                    up_c = self._unit_pools[up_id]
                    perm_excl_u = permanent_protected_pins.get(up_id, set())
                    for cs in up_c.units.values():
                        if (
                            cs.state == "cached"
                            and cs.unit_id not in perm_excl_u
                            and (up_id, cs.unit_id) not in mandatory_evicts
                            and (up_id, cs.unit_id) not in warm_reused_pinned_units
                        ):
                            raw_caches.append((up_id, cs))
                raw_caches.sort(
                    key=lambda item: (
                        1 if item[1].unit_id in soft_hw_pinned_plan.get(item[0], ()) else 0,
                        0
                        if item[1].owner_class == req.scheduling_class
                        else (
                            1
                            if (
                                item[1].owner_class is None
                                or item[1].owner_class > req.scheduling_class
                            )
                            else 2
                        ),
                        -item[1].scalar_charge,
                        item[1].last_used_mono,
                        str(item[0]),
                        str(item[1].unit_id),
                    )
                )

            all_candidate_caches: list[tuple[ResourceId, _UnitSlot, int]] = []
            if raw_caches:
                sim_u_c = {k: dict(v) for k, v in clean_u_cls.items()}
                sim_s_c = {k: dict(v) for k, v in clean_s_cls.items()}
                for up_id, cs in raw_caches:
                    if not _cache_is_reserve_bound(up_id, cs, sim_u_c, sim_s_c):
                        all_candidate_caches.append((up_id, cs, 0))
                        if cs.owner_class is not None:
                            sim_u_c[up_id][cs.owner_class] = max(
                                0, sim_u_c[up_id].get(cs.owner_class, 0) - 1
                            )
                            csid_obj = self._unit_pools[up_id].spec.coupled_scalar_pool
                            if (
                                csid_obj is not None
                                and csid_obj in sim_s_c
                                and cs.scalar_charge > 0
                            ):
                                sim_s_c[csid_obj][cs.owner_class] = max(
                                    0,
                                    sim_s_c[csid_obj].get(cs.owner_class, 0) - cs.scalar_charge,
                                )
                    elif up_id in demanded_unpinned_unit_pools:
                        all_candidate_caches.append((up_id, cs, 1))
                # Sort non-reserve-bound ahead of reserve-bound escape hatch (`rb_rank = 1`)
                all_candidate_caches.sort(
                    key=lambda item: (
                        item[2],
                        1 if item[1].unit_id in soft_hw_pinned_plan.get(item[0], ()) else 0,
                        0
                        if item[1].owner_class == req.scheduling_class
                        else (
                            1
                            if (
                                item[1].owner_class is None
                                or item[1].owner_class > req.scheduling_class
                            )
                            else 2
                        ),
                        -item[1].scalar_charge,
                        item[1].last_used_mono,
                        str(item[0]),
                        str(item[1].unit_id),
                    )
                )

            # Optional cold-eviction fallback for warm-reused pinned slots with `old_cached > target`
            scalar_demands_by_id = {sd.resource_id: sd for sd in req.scalar_demands}
            cold_warm_evicts: list[tuple[ResourceId, UnitId]] = []
            for sid_w, (w_up, w_slot) in warm_reused_pinned.items():
                sd_w = scalar_demands_by_id.get(sid_w)
                if sd_w is not None:
                    tgt_w = sd_w.desired_units if target_desired else sd_w.min_units
                    if w_slot.scalar_charge > tgt_w:
                        cold_warm_evicts.append((w_up, w_slot.unit_id))

            all_candidate_victims: list[ResourceLease] = []
            if allowed_policies and req.preempt_lower_priority:
                victim_map: dict[str, ResourceLease] = {}
                mand_vids = frozenset(mandatory_victims.keys())
                for up_id in sorted(relevant_unit_pools):
                    for v in _eligible_active_victims(
                        policy_filter=allowed_policies,
                        on_unit_pool=up_id,
                        all_excluded_pins=permanent_protected_pins,
                        ignore_preempted=mand_vids,
                    ):
                        victim_map.setdefault(v.lease_id, v)
                for sd in req.scalar_demands:
                    for v in _eligible_active_victims(
                        policy_filter=allowed_policies,
                        on_scalar_pool=sd.resource_id,
                        all_excluded_pins=permanent_protected_pins,
                        ignore_preempted=mand_vids,
                    ):
                        victim_map.setdefault(v.lease_id, v)
                all_candidate_victims = sorted(
                    victim_map.values(),
                    key=lambda lv: (
                        *_victim_band(lv),
                        -sum(lv._charged_scalars.values()),
                        lv.acquired_at_mono,
                    ),
                )

            mand_ev_list = list(mandatory_evicts)
            mand_ev_set = frozenset(mandatory_evicts)
            mand_v_list = list(mandatory_victims.values())

            def _combo_cache_tiers(
                combo_victims: Sequence[ResourceLease],
            ) -> tuple[list[tuple[ResourceId, UnitId]] | None, ...]:
                """
                Compute exact non-poisoning cache candidates & fixed 5-slot progressive tiers for
                a fixed victim set `combo_victims` (`REA13-01`, `REA13-02`, `REA14-01`):
                `(unp_non_rb, unp_all, all_non_rb, all_c, cold_warm_tier)` where empty/duplicate
                slots are `None` so tier indices never shift across combos in the same `(k, band)`.
                """
                full_v = (*mand_v_list, *combo_victims)
                _, combo_pins, _ = self._higher_waiter_constraints(
                    req,
                    higher_waiters,
                    eff_now,
                    req_effective_priority=req_effective_priority,
                    caller_preempt_policies=frozenset(),
                    caller_can_evict_cached=caller_can_evict_cached,
                    include_transient_draining=False,
                    exclude_leases=frozenset(lv.lease_id for lv in full_v),
                    exclude_cached_units=mand_ev_set | warm_reused_pinned_units,
                )
                c_elig = [
                    (u_i, c_s, rb)
                    for u_i, c_s, rb in all_candidate_caches
                    if c_s.unit_id not in combo_pins.get(u_i, ())
                ]
                unp_non_rb = [
                    (u_i, c_s.unit_id)
                    for u_i, c_s, rb in c_elig
                    if rb == 0 and c_s.unit_id not in soft_hw_pinned_plan.get(u_i, ())
                ]
                unp_all = [
                    (u_i, c_s.unit_id)
                    for u_i, c_s, _ in c_elig
                    if c_s.unit_id not in soft_hw_pinned_plan.get(u_i, ())
                ]
                all_non_rb = [(u_i, c_s.unit_id) for u_i, c_s, rb in c_elig if rb == 0]
                all_c = [(u_i, c_s.unit_id) for u_i, c_s, _ in c_elig]
                cw_tier = [*all_c, *cold_warm_evicts] if cold_warm_evicts else []
                fixed_slots: list[list[tuple[ResourceId, UnitId]] | None] = []
                seen_tiers: set[frozenset[tuple[ResourceId, UnitId]]] = set()
                for t_cand in (unp_non_rb, unp_all, all_non_rb, all_c, cw_tier):
                    if not t_cand:
                        fixed_slots.append(None)
                        continue
                    t_key = frozenset(t_cand)
                    if t_key in seen_tiers:
                        fixed_slots.append(None)
                    else:
                        seen_tiers.add(t_key)
                        fixed_slots.append(t_cand)
                return tuple(fixed_slots)

            win_evicts: list[tuple[ResourceId, UnitId]] = []
            win_victims: list[ResourceLease] = []
            resolved = False

            # Step k = 0: Mandatory baseline + idle caches ONLY (zero extra active preemptions — `H3`).
            # Evaluate single-cache and multi-cache trials strictly tier-by-tier so unpinned
            # non-reserve-bound caches ALWAYS win ahead of reserve-bound or soft-pinned caches.
            if _evaluate_candidate_plan(mand_ev_set, mand_v_list):
                win_evicts = list(mand_ev_list)
                win_victims = list(mand_v_list)
                resolved = True
            else:
                k0_tiers = _combo_cache_tiers(())
                tested_singles: set[tuple[ResourceId, UnitId]] = set()
                for tier_ev in k0_tiers:
                    if tier_ev is None:
                        continue
                    for c_key in tier_ev:
                        if c_key in tested_singles:
                            continue
                        tested_singles.add(c_key)
                        if _evaluate_candidate_plan(mand_ev_set | {c_key}, mand_v_list):
                            win_evicts = [*mand_ev_list, c_key]
                            win_victims = list(mand_v_list)
                            resolved = True
                            break
                    if resolved:
                        break
                    if _evaluate_candidate_plan(mand_ev_set | frozenset(tier_ev), mand_v_list):
                        win_evicts = [*mand_ev_list, *tier_ev]
                        win_victims = list(mand_v_list)
                        resolved = True
                        break

            # Step k = 1 .. n (`REA12-02`, `REA13-01..04`, `REA14-03`): Strictly order by
            # active-victim count `k`, then by worst-victim priority/policy/soft-pin band; within
            # each `(k, band)` try victims alone before fixed-slot per-combo cache tiers.
            if not resolved and all_candidate_victims:
                n_victims = len(all_candidate_victims)
                for k in range(1, n_victims + 1):
                    if math.comb(n_victims, k) <= 64:
                        combos_by_band: dict[
                            tuple[int, int, int], list[tuple[ResourceLease, ...]]
                        ] = {}
                        for combo in itertools.combinations(all_candidate_victims, k):
                            combos_by_band.setdefault(_victim_band(combo[-1]), []).append(combo)
                        for b_key in sorted(combos_by_band):
                            band_combos = combos_by_band[b_key]
                            for combo in band_combos:
                                full_v = [*mand_v_list, *combo]
                                if _evaluate_candidate_plan(mand_ev_set, full_v):
                                    win_evicts = list(mand_ev_list)
                                    win_victims = full_v
                                    resolved = True
                                    break
                            if resolved:
                                break
                            # Fixed 5-slot progressive cache tiers across the band
                            combo_tier_slots = [
                                (combo, _combo_cache_tiers(combo)) for combo in band_combos
                            ]
                            for t_idx in range(5):
                                for combo, t_slots in combo_tier_slots:
                                    tier_ev = t_slots[t_idx]
                                    if tier_ev is None:
                                        continue
                                    full_v = [*mand_v_list, *combo]
                                    if _evaluate_candidate_plan(
                                        mand_ev_set | frozenset(tier_ev), full_v
                                    ):
                                        win_evicts = [*mand_ev_list, *tier_ev]
                                        win_victims = full_v
                                        resolved = True
                                        break
                                if resolved:
                                    break
                            if resolved:
                                break
                    else:
                        prefix_v = tuple(all_candidate_victims[:k])
                        full_v = [*mand_v_list, *prefix_v]
                        if _evaluate_candidate_plan(mand_ev_set, full_v):
                            win_evicts = list(mand_ev_list)
                            win_victims = full_v
                            resolved = True
                        else:
                            for tier_ev in _combo_cache_tiers(prefix_v):
                                if tier_ev is None:
                                    continue
                                if _evaluate_candidate_plan(
                                    mand_ev_set | frozenset(tier_ev), full_v
                                ):
                                    win_evicts = [*mand_ev_list, *tier_ev]
                                    win_victims = full_v
                                    resolved = True
                                    break
                    if resolved:
                        break

            if not resolved:
                return False, [], [], False

            final_evicts, final_victims = _prune_plan_to_fixed_point(win_evicts, win_victims)
        elif final_evicts or final_victims:
            # Whole-plan fixed-point backward pruning (`REA13-04`): eliminate any redundant
            # Step-1 / Step-2 active victims (`H3`) or idle cache evictions.
            final_victims.sort(
                key=lambda lv: (
                    *_victim_band(lv),
                    -sum(lv._charged_scalars.values()),
                    lv.acquired_at_mono,
                )
            )
            final_evicts.sort(
                key=lambda item: (
                    1 if item[1] in soft_hw_pinned_plan.get(item[0], ()) else 0,
                    0
                    if self._unit_pools[item[0]].units[item[1]].owner_class == req.scheduling_class
                    else (
                        1
                        if (
                            self._unit_pools[item[0]].units[item[1]].owner_class is None
                            or self._unit_pools[item[0]].units[item[1]].owner_class
                            > req.scheduling_class
                        )
                        else 2
                    ),
                    -self._unit_pools[item[0]].units[item[1]].scalar_charge,
                    self._unit_pools[item[0]].units[item[1]].last_used_mono,
                )
            )
            final_evicts, final_victims = _prune_plan_to_fixed_point(final_evicts, final_victims)

        return (
            True,
            final_evicts,
            final_victims,
            bool(pending_evicting) or pending_uncoupled_draining,
        )

    def _commit_grant_sync(
        self,
        req: AllocationRequest,
        *,
        assigned_units: dict[ResourceId, UnitId],
        granted_scalars: dict[ResourceId, int],
        charged_scalars: dict[ResourceId, int],
        owner_task: asyncio.Task[Any] | None,
        wait_ms: float,
    ) -> ResourceLease:
        """Synchronously commit an atomic grant (`Available`/`Cached` -> `Reserved`)."""
        lease_id = uuid4().hex
        now_mono = time.monotonic()

        # Determine primary backend epoch (first demanded unit pool or default) and per-pool map
        b_epoch = self.backend_epoch("default")
        b_epochs: dict[ResourceId, int] = {}
        if req.unit_demands:
            for ud in req.unit_demands:
                up_i = self._unit_pools[ud.resource_id]
                b_epochs[ud.resource_id] = self.backend_epoch(up_i.spec.backend_id)
            b_epoch = b_epochs[req.unit_demands[0].resource_id]

        lease = ResourceLease(
            allocator=self,
            lease_id=lease_id,
            requester=req.requester,
            scheduling_class=req.scheduling_class,
            base_priority=req.base_priority,
            preempt_policy=req.preempt_policy,
            backend_epoch=b_epoch,
            backend_epochs=b_epochs,
            birth_invalidation_epoch=req.birth_invalidation_epoch,
            scope_tags=req.scope_tags,
            granted_scalars=granted_scalars,
            charged_scalars=charged_scalars,
            assigned_units=assigned_units,
            abort_event=req.abort_event,
            wipe_on_release=req.wipe_on_release,
            validate_context=req.validate_context,
            telemetry_persistable=req.telemetry_persistable,
            owner_task=owner_task,
            acquired_at_mono=now_mono,
        )

        # Mutate unit pools & coupled scalar charges atomically
        coupled_scalar_ids: set[ResourceId] = set()
        for up_id, uid in assigned_units.items():
            up = self._unit_pools[up_id]
            slot = up.units[uid]
            # Snapshot prior cached state so verified unused cancellation can restore cleanly,
            # and record inherited prior cache scopes on `lease` for purge/invalidation tracking (`REA4-01`).
            if slot.state == "cached":
                lease._inherited_cache_scopes[(up_id, uid)] = (
                    slot.scope_tags,
                    slot.cached_invalidation_epoch,
                )
                slot.previous_cached_snapshot = (
                    slot.owner_class,
                    slot.base_priority,
                    slot.affinity_key,
                    slot.cache_identity,
                    slot.cached_invalidation_epoch,
                    slot.scope_tags,
                    slot.scalar_charge,
                    slot.last_used_mono,
                )
            else:
                slot.previous_cached_snapshot = None

            slot.state = "reserved"
            slot.lease_id = lease_id
            slot.owner_class = req.scheduling_class
            slot.base_priority = req.base_priority
            slot.scope_tags = req.scope_tags
            slot.backend_epoch = b_epochs.get(up_id, b_epoch)
            slot.last_used_mono = now_mono
            csid = up.spec.coupled_scalar_pool
            if csid is not None and csid in charged_scalars:
                slot.scalar_charge = charged_scalars[csid]
                coupled_scalar_ids.add(csid)

        for sid, ch in charged_scalars.items():
            if sid not in coupled_scalar_ids:
                self._scalar_pools[sid].uncoupled_charges[lease_id] = (req.scheduling_class, ch)

        self._active_leases[lease_id] = lease
        if owner_task is not None and req.track_task_ownership:
            self._task_owned_leases.setdefault(owner_task, set()).add(lease_id)
        self._snapshot_seq += 1

        if req.telemetry_persistable:
            self._telemetry.append(
                AllocationTelemetryEvent(
                    timestamp_mono=now_mono,
                    requester=req.requester,
                    scheduling_class=int(req.scheduling_class),
                    base_priority=req.base_priority,
                    preference=req.allocation_preference,
                    backend_epoch=b_epoch,
                    requested_min={sd.resource_id: sd.min_units for sd in req.scalar_demands},
                    requested_desired={
                        sd.resource_id: sd.desired_units for sd in req.scalar_demands
                    },
                    granted_scalars=dict(granted_scalars),
                    assigned_units=dict(assigned_units),
                    admission_wait_ms=round(wait_ms, 2),
                    outcome="granted",
                )
            )
        return lease

    def _lease_prior_cache_invalidated(self, lease: ResourceLease) -> bool:
        """Return True if any warm-reused slot's prior cached scope tags have been invalidated (`REA4-01`)."""
        for prior_tags, prior_epoch in lease._inherited_cache_scopes.values():
            if self.scope_invalidation_epoch(prior_tags) > prior_epoch:
                return True
        for up_id, uid in lease._assigned_units.items():
            slot = self._unit_pools[up_id].units[uid]
            if slot.lease_id == lease.lease_id and slot.previous_cached_snapshot is not None:
                snap = slot.previous_cached_snapshot
                if self.scope_invalidation_epoch(snap[5]) > snap[4]:
                    return True
        return False

    def _waiter_interruption_cause(self, waiter: _AllocatorWaiter) -> InterruptionCause | None:
        """Evaluate all queued-waiter interruption signals and return highest-precedence `H4` cause."""
        causes: list[InterruptionCause] = []
        if waiter.request.validate_context is not None:
            ctx_cause = self._safe_validate_context(waiter.request.validate_context)
            if ctx_cause is not None:
                causes.append(ctx_cause)
        if waiter.invalidation_event.is_set():
            err_cause = (
                waiter.error.cause
                if isinstance(waiter.error, LeaseAbortedError)
                else InterruptionCause.PRIVACY_INVALIDATION
            )
            causes.append(err_cause)
        if waiter.request.abort_event is not None and waiter.request.abort_event.is_set():
            causes.append(InterruptionCause.USER_CANCEL)
        return min(causes) if causes else None

    def _mark_lease_active(self, lease: ResourceLease) -> None:
        """Transition lease units `reserved -> active`, re-checking `P2-C4` context & warm-cache validity."""
        if lease._released or lease._releasing or lease.lease_id not in self._active_leases:
            raise LeaseAbortedError(
                f"Lease {lease.lease_id} is no longer active",
                cause=lease.interruption_cause() or InterruptionCause.USER_CANCEL,
            )
        causes: list[InterruptionCause] = []
        if lease._validate_context is not None:
            ctx_cause = self._safe_validate_context(lease._validate_context)
            if ctx_cause is not None:
                lease.record_interruption(ctx_cause)
                causes.append(ctx_cause)
        existing_cause = lease.interruption_cause()
        if existing_cause is not None:
            causes.append(existing_cause)
        # REA4-01 / REA5-02: Refuse to dispatch onto a warm-reused slot whose prior cached KV
        # was invalidated, preserving existing typed invalidation causes (`AUTH_REVOCATION`,
        # `BACKEND_FAILURE`) under `H4` precedence instead of clobbering them!
        if self._lease_prior_cache_invalidated(lease) or (
            lease._cache_invalidated and bool(lease._inherited_cache_scopes)
        ):
            lease._cache_invalidated = True
            invalidating = (
                InterruptionCause.PRIVACY_INVALIDATION,
                InterruptionCause.AUTH_REVOCATION,
                InterruptionCause.BACKEND_FAILURE,
            )
            warm_cause = (
                lease._cache_invalidation_cause
                if lease._cache_invalidation_cause is not None
                else (
                    existing_cause
                    if existing_cause in invalidating
                    else InterruptionCause.PRIVACY_INVALIDATION
                )
            )
            lease.record_interruption(warm_cause)
            causes.append(warm_cause)
        if causes:
            best_cause = min(causes)
            raise LeaseAbortedError(
                f"Lease {lease.lease_id} interrupted pre-dispatch ({best_cause.name})",
                cause=best_cause,
            )
        for up_id, uid in lease._assigned_units.items():
            slot = self._unit_pools[up_id].units[uid]
            if slot.lease_id == lease.lease_id and slot.state == "reserved":
                slot.state = "active"
                slot.previous_cached_snapshot = None
        lease._active = True
        self._snapshot_seq += 1

    def shrink_lease_scalar(
        self,
        lease: ResourceLease,
        resource_id: ResourceId,
        new_units: int,
        *,
        min_occupied_floor: int = 1,
    ) -> None:
        """
        Release genuinely unused scalar headroom (`C1`).
        Never shrinks below `min_occupied_floor` (or physical prior cached charge while `"reserved"`,
        `REA4-06`), never increases, and wakes waiters.
        """
        if lease._released or lease._releasing or lease.lease_id not in self._active_leases:
            return
        if resource_id not in lease._charged_scalars:
            return
        cur_charge = lease._charged_scalars[resource_id]
        eff_floor = max(int(min_occupied_floor), 1)
        coupled_up_id = self._scalar_to_unit_pool.get(resource_id)
        if coupled_up_id is not None and coupled_up_id in lease._assigned_units:
            uid = lease._assigned_units[coupled_up_id]
            slot = self._unit_pools[coupled_up_id].units[uid]
            if (
                slot.lease_id == lease.lease_id
                and slot.state == "reserved"
                and slot.previous_cached_snapshot is not None
            ):
                eff_floor = max(eff_floor, int(slot.previous_cached_snapshot[6]))
        clamped = max(int(new_units), eff_floor)
        if clamped >= cur_charge:
            return
        lease._charged_scalars[resource_id] = clamped
        lease._granted_scalars[resource_id] = min(lease._granted_scalars[resource_id], clamped)
        if coupled_up_id is not None and coupled_up_id in lease._assigned_units:
            uid = lease._assigned_units[coupled_up_id]
            slot = self._unit_pools[coupled_up_id].units[uid]
            if slot.lease_id == lease.lease_id:
                slot.scalar_charge = clamped
        else:
            sp = self._scalar_pools[resource_id]
            if lease.lease_id in sp.uncoupled_charges:
                sp.uncoupled_charges[lease.lease_id] = (lease.scheduling_class, clamped)
        self._snapshot_seq += 1
        self._dispatch_waiters()

    def _undo_unstarted_lease_sync(self, lease: ResourceLease) -> None:
        """Restore `reserved` units cleanly if waiter aborted/invalidated before execution."""
        if lease.lease_id not in self._active_leases or lease._active:
            return
        self._active_leases.pop(lease.lease_id, None)
        self._discard_task_owned_lease(lease)
        for up_id, uid in lease._assigned_units.items():
            up = self._unit_pools[up_id]
            slot = up.units[uid]
            if slot.lease_id != lease.lease_id:
                continue
            snap = slot.previous_cached_snapshot
            slot.lease_id = None
            slot.previous_cached_snapshot = None
            epoch_changed = self.backend_epoch(up.spec.backend_id) != lease.backend_epoch_for(up_id)
            if snap is not None and not epoch_changed:
                (
                    slot.owner_class,
                    slot.base_priority,
                    slot.affinity_key,
                    slot.cache_identity,
                    slot.cached_invalidation_epoch,
                    slot.scope_tags,
                    slot.scalar_charge,
                    slot.last_used_mono,
                ) = snap
                slot.state = "cached"
                # AUD-01: Never leave purged/invalidated KV resident after an unstarted rollback!
                if (
                    lease._cache_invalidated
                    or self.scope_invalidation_epoch(slot.scope_tags)
                    > slot.cached_invalidation_epoch
                ):
                    self._start_eviction(up_id, uid)
            else:
                slot.state = "available"
                slot.owner_class = None
                slot.base_priority = None
                slot.affinity_key = None
                slot.cache_identity = None
                slot.scope_tags = frozenset()
                slot.scalar_charge = 0
        for sp in self._scalar_pools.values():
            sp.uncoupled_charges.pop(lease.lease_id, None)
        lease._released = True
        self._snapshot_seq += 1

    # ------------------------------------------------------------------
    # Async Reclaim, Grace Timer & Waiter Dispatch (C1, P2-C1, H2, H3)
    # ------------------------------------------------------------------

    def _track_bg_task(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _start_eviction(self, up_id: ResourceId, uid: UnitId) -> asyncio.Task[bool] | None:
        """Phase A (sync): transition `cached -> evicting` with exclusive `reclaim_id`."""
        up = self._unit_pools[up_id]
        slot = up.units[uid]
        if slot.state != "cached":
            return None
        reclaim_id = uuid4().hex
        b_epoch = self.backend_epoch(up.spec.backend_id)
        slot.state = "evicting"
        slot.reclaim_id = reclaim_id
        slot.backend_epoch = b_epoch
        self._snapshot_seq += 1

        if up.spec.hooks is None:
            # Pure in-memory pool without backend hooks completes immediately
            slot.state = "available"
            slot.reclaim_id = None
            slot.owner_class = None
            slot.base_priority = None
            slot.affinity_key = None
            slot.cache_identity = None
            slot.scope_tags = frozenset()
            slot.scalar_charge = 0
            self._snapshot_seq += 1
            return None

        async def _run_evict() -> bool:
            hooks = up.spec.hooks
            assert hooks is not None
            if self.backend_epoch(up.spec.backend_id) != b_epoch:
                return False
            confirmed = False
            ambiguous = False
            try:
                confirmed, _elapsed = await hooks.evict_cached_unit(
                    uid,
                    timeout_sec=up.spec.release_timeout_sec,
                    backend_epoch=b_epoch,
                )
                if not confirmed:
                    ambiguous = True
            except asyncio.CancelledError:
                ambiguous = True
                # Fail-closed quarantine on cancelled eviction (`C1`, `P2-C1`)
                self._finish_eviction_sync(
                    up_id,
                    uid,
                    reclaim_id=reclaim_id,
                    backend_epoch=b_epoch,
                    confirmed=False,
                    ambiguous_remote_op=True,
                )
                raise
            except Exception:  # noqa: BLE001 - fail-closed quarantine on backend evict error
                confirmed = False
                ambiguous = True
            return self._finish_eviction_sync(
                up_id,
                uid,
                reclaim_id=reclaim_id,
                backend_epoch=b_epoch,
                confirmed=confirmed,
                ambiguous_remote_op=ambiguous,
            )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running event loop: quarantine conservatively if backend hooks exist
            self._finish_eviction_sync(
                up_id,
                uid,
                reclaim_id=reclaim_id,
                backend_epoch=b_epoch,
                confirmed=False,
                ambiguous_remote_op=True,
            )
            return None

        task: asyncio.Task[bool] = loop.create_task(_run_evict())
        self._track_bg_task(task)
        return task

    def _finish_eviction_sync(
        self,
        up_id: ResourceId,
        uid: UnitId,
        *,
        reclaim_id: str,
        backend_epoch: int,
        confirmed: bool,
        ambiguous_remote_op: bool,
    ) -> bool:
        """Phase C (sync): ignore stale callbacks, transition `evicting -> available|quarantined`."""
        up = self._unit_pools[up_id]
        slot = up.units[uid]
        if (
            slot.state != "evicting"
            or slot.reclaim_id != reclaim_id
            or self.backend_epoch(up.spec.backend_id) != backend_epoch
        ):
            return False

        slot.reclaim_id = None
        if confirmed:
            slot.state = "available"
            slot.owner_class = None
            slot.base_priority = None
            slot.affinity_key = None
            slot.cache_identity = None
            slot.scope_tags = frozenset()
            slot.scalar_charge = 0
            slot.ambiguous_remote_op = False
            slot.remote_op_id = None
        else:
            slot.state = "quarantined"
            slot.ambiguous_remote_op = ambiguous_remote_op
            slot.remote_op_id = reclaim_id if ambiguous_remote_op else None
            self._fail_pinned_quarantined_waiters(up_id, uid)
        self._snapshot_seq += 1
        self._dispatch_waiters()
        return confirmed

    def _cancel_waiter_grace(self, waiter: _AllocatorWaiter) -> None:
        t = waiter.grace_task
        waiter.grace_task = None
        waiter.grace_armed_for_victims = frozenset()
        if t is not None and not t.done():
            try:
                cur = asyncio.current_task()
            except RuntimeError:
                cur = None
            if t is not cur:
                t.cancel()

    def _arm_grace_preemption(self, waiter: _AllocatorWaiter, victims: list[ResourceLease]) -> None:
        victim_ids = frozenset(v.lease_id for v in victims)
        if not victim_ids:
            return
        grace_sec = max(waiter.request.drain_grace_ms, 0.0) / 1000.0
        if grace_sec <= 0.0:
            for v in victims:
                v.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
            return
        if waiter.grace_task is not None and not waiter.grace_task.done():
            return
        waiter.grace_armed_for_victims = victim_ids

        async def _grace_fire() -> None:
            try:
                await asyncio.sleep(grace_sec)
            except asyncio.CancelledError:
                return
            if waiter not in self._waiters or waiter.ready_event.is_set():
                return
            grace_now = time.monotonic()
            # Re-check deadline, `H4` interruption causes, and pool halts before signaling victims
            # (`REA3-06`, `REA4-07`, `REA5-02`).
            if waiter.deadline_mono is not None and grace_now >= waiter.deadline_mono:
                waiter.ready_event.set()
                self._waiters.remove(waiter)
                self._dispatch_waiters()
                return
            w_cause = self._waiter_interruption_cause(waiter)
            if w_cause is not None:
                waiter.error = LeaseAbortedError(
                    f"Waiter {waiter.request.requester!r} interrupted during grace wait ({w_cause.name})",
                    cause=w_cause,
                )
                waiter.ready_event.set()
                self._waiters.remove(waiter)
                self._dispatch_waiters()
                return
            if any(
                sd.resource_id in self._halted_pools for sd in waiter.request.scalar_demands
            ) or any(ud.resource_id in self._halted_pools for ud in waiter.request.unit_demands):
                waiter.error = PoolReconciliationHaltedError("Pool halted pending reconciliation")
                waiter.ready_event.set()
                self._waiters.remove(waiter)
                self._dispatch_waiters()
                return
            # Re-verify whole-vector feasibility before signaling victims (`H3`, `REA-04`, `REA2-03`)
            higher_now = self._higher_waiters_for(waiter, grace_now)
            w_eff = self._effective_queue_priority(waiter, grace_now)
            feas, idle_evicts, active_victims, _ = self._plan_reclaim_or_preempt(
                waiter.request,
                target_desired=False,
                include_hard_abort=True,
                include_graceful_yield=True,
                higher_waiters=higher_now,
                req_effective_priority=w_eff,
                now_mono=grace_now,
            )
            if not feas:
                return
            sync_freed = self._start_evictions_sync_aware(idle_evicts)
            for v in active_victims:
                v.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
            if sync_freed:
                self._dispatch_waiters()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            for v in victims:
                v.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
            return
        t = loop.create_task(_grace_fire())
        waiter.grace_task = t
        self._track_bg_task(t)

    def _start_evictions_sync_aware(self, targets: Sequence[tuple[ResourceId, UnitId]]) -> bool:
        """Start evictions for `targets`, returning True iff any completed synchronously (`hooks=None`)."""
        sync_freed = False
        for up_id, uid in targets:
            slot = self._unit_pools[up_id].units[uid]
            was_cached = slot.state == "cached"
            t = self._start_eviction(up_id, uid)
            if was_cached and t is None and slot.state == "available":
                sync_freed = True
        return sync_freed

    def _drive_waiter_reclaim_and_preempt(
        self,
        waiter: _AllocatorWaiter,
        *,
        higher_waiters: Sequence[_AllocatorWaiter] = (),
        now_mono: float | None = None,
    ) -> bool:
        """
        Drive idle cache eviction and/or preemption for queued `waiter`.
        Returns True iff at least one synchronous (`hooks=None`) eviction freed capacity immediately
        (`REA4-03`, `REA4-04`).
        """
        req = waiter.request
        eff_now = time.monotonic() if now_mono is None else now_mono
        w_eff = self._effective_queue_priority(waiter, eff_now)
        if not req.preempt_lower_priority:
            # Never evict OTHER slots or preempt active leases when `preempt_lower_priority=False`.
            # However, if the caller pinned a specific `cached` unit whose own cache must be
            # cold-erased (incompatible identity or unproven in-place peak), evict ONLY that
            # pinned unit when doing so makes the request feasible without touching other units.
            own_cached = [
                (ud.resource_id, ud.pinned_unit)
                for ud in req.unit_demands
                if ud.pinned_unit is not None
                and self._unit_pools[ud.resource_id].units[ud.pinned_unit].state == "cached"
            ]
            if own_cached:
                feas_own, idle_evicts, _, _ = self._plan_reclaim_or_preempt(
                    req,
                    target_desired=False,
                    include_hard_abort=False,
                    include_graceful_yield=False,
                    higher_waiters=higher_waiters,
                    req_effective_priority=w_eff,
                    now_mono=eff_now,
                )
                own_set = set(own_cached)
                if feas_own and idle_evicts and set(idle_evicts).issubset(own_set):
                    return self._start_evictions_sync_aware(idle_evicts)
            return False

        # Case A (`PREFER_FULL`): try idle eviction + hard_abort preemption for `desired_units`
        if req.allocation_preference == "prefer_full":
            feas_full, idle_full, hard_victims, pending_full = self._plan_reclaim_or_preempt(
                req,
                target_desired=True,
                include_hard_abort=True,
                include_graceful_yield=False,
                higher_waiters=higher_waiters,
                req_effective_priority=w_eff,
                now_mono=eff_now,
            )
            if feas_full and (idle_full or hard_victims or pending_full):
                sync_freed = self._start_evictions_sync_aware(idle_full)
                for v in hard_victims:
                    v.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
                return sync_freed

        # Case B (default `PREFER_ELASTIC`, or `PREFER_FULL` fallback): achieve `min_units`
        # B1: idle eviction only (wait if in-flight async evictions already suffice — `REA4-03`!)
        feas_idle, idle_min, _, pending_idle = self._plan_reclaim_or_preempt(
            req,
            target_desired=False,
            include_hard_abort=False,
            include_graceful_yield=False,
            higher_waiters=higher_waiters,
            req_effective_priority=w_eff,
            now_mono=eff_now,
        )
        if feas_idle and (idle_min or pending_idle):
            return self._start_evictions_sync_aware(idle_min)

        # B2: idle eviction + hard_abort victims
        feas_hard, idle_h, hard_min, pending_h = self._plan_reclaim_or_preempt(
            req,
            target_desired=False,
            include_hard_abort=True,
            include_graceful_yield=False,
            higher_waiters=higher_waiters,
            req_effective_priority=w_eff,
            now_mono=eff_now,
        )
        if feas_hard and (idle_h or hard_min or pending_h):
            sync_freed = self._start_evictions_sync_aware(idle_h)
            for v in hard_min:
                v.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
            return sync_freed

        # B3: idle eviction + hard_abort + graceful_yield (after `drain_grace_ms`)
        feas_gy, idle_g, gy_victims, _ = self._plan_reclaim_or_preempt(
            req,
            target_desired=False,
            include_hard_abort=True,
            include_graceful_yield=True,
            higher_waiters=higher_waiters,
            req_effective_priority=w_eff,
            now_mono=eff_now,
        )
        if feas_gy and (idle_g or gy_victims):
            sync_freed = self._start_evictions_sync_aware(idle_g)
            hard_part = [v for v in gy_victims if v.preempt_policy == "hard_abort"]
            grace_part = [v for v in gy_victims if v.preempt_policy == "graceful_yield"]
            for v in hard_part:
                v.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
            if grace_part:
                self._arm_grace_preemption(waiter, grace_part)
            return sync_freed
        return False

    def _fail_pinned_quarantined_waiters(self, up_id: ResourceId, uid: UnitId) -> None:
        remaining: list[_AllocatorWaiter] = []
        for w in self._waiters:
            fail = False
            for ud in w.request.unit_demands:
                if ud.resource_id == up_id:
                    up = self._unit_pools[up_id]
                    if ud.pinned_unit == uid or all(
                        s.state == "quarantined" for s in up.units.values()
                    ):
                        fail = True
                        break
            if fail:
                self._cancel_waiter_grace(w)
                w.error = UnitQuarantinedError(f"Unit {uid!r} on pool {up_id!r} is quarantined")
                w.ready_event.set()
            else:
                remaining.append(w)
        self._waiters = remaining

    def _dispatch_waiters(self) -> None:
        """Synchronously admit eligible waiters in `(effective_queue_priority, seq)` order."""
        if not self._waiters:
            return

        # REA4-04: Bounded pass loop so synchronous (`hooks=None`) evictions triggered during
        # dispatch immediately re-evaluate and admit waiting requests without deadlocking.
        max_passes = sum(len(up.units) for up in self._unit_pools.values()) + 2
        for _ in range(max_passes):
            if not self._waiters:
                break
            now_mono = time.monotonic()
            self._waiters.sort(key=lambda w: (self._effective_queue_priority(w, now_mono), w.seq))
            still_waiting: list[_AllocatorWaiter] = []
            sync_freed_any = False

            for idx, w in enumerate(self._waiters):
                # 1. Check expired deadline, `H4` interruption causes, or pool halt (`P2-C4`, `REA5-02`)
                if w.deadline_mono is not None and now_mono >= w.deadline_mono:
                    self._cancel_waiter_grace(w)
                    w.ready_event.set()
                    continue
                w_cause = self._waiter_interruption_cause(w)
                if w_cause is not None:
                    self._cancel_waiter_grace(w)
                    w.error = LeaseAbortedError(
                        f"Queued request {w.request.requester!r} interrupted ({w_cause.name})",
                        cause=w_cause,
                    )
                    w.ready_event.set()
                    continue
                if any(
                    sd.resource_id in self._halted_pools for sd in w.request.scalar_demands
                ) or any(ud.resource_id in self._halted_pools for ud in w.request.unit_demands):
                    self._cancel_waiter_grace(w)
                    w.error = PoolReconciliationHaltedError("Pool halted pending reconciliation")
                    w.ready_event.set()
                    continue

                # 2. Check if PREFER_FULL wants to wait for pending idle/hard-abort reclaim first
                w_eff = self._effective_queue_priority(w, now_mono)
                plan: (
                    tuple[dict[ResourceId, UnitId], dict[ResourceId, int], dict[ResourceId, int]]
                    | None
                ) = None
                if (
                    w.request.allocation_preference == "prefer_full"
                    and w.request.preempt_lower_priority
                ):
                    plan = self._evaluate_immediate_plan(
                        w.request,
                        require_desired=True,
                        higher_waiters=still_waiting,
                        req_effective_priority=w_eff,
                        now_mono=now_mono,
                    )
                    if plan is None:
                        feas_full, idle_full, hard_v, pending_full = self._plan_reclaim_or_preempt(
                            w.request,
                            target_desired=True,
                            include_hard_abort=True,
                            include_graceful_yield=False,
                            higher_waiters=still_waiting,
                            req_effective_priority=w_eff,
                            now_mono=now_mono,
                        )
                        if feas_full and (idle_full or hard_v or pending_full):
                            if self._drive_waiter_reclaim_and_preempt(
                                w, higher_waiters=still_waiting, now_mono=now_mono
                            ):
                                # REA5-01: Restart immediately from highest-priority waiter so
                                # lower waiters cannot steal capacity just freed synchronously!
                                sync_freed_any = True
                                still_waiting.extend(self._waiters[idx:])
                                break
                            still_waiting.append(w)
                            continue
                if plan is None:
                    plan = self._evaluate_immediate_plan(
                        w.request,
                        require_desired=False,
                        higher_waiters=still_waiting,
                        req_effective_priority=w_eff,
                        now_mono=now_mono,
                    )

                if plan is not None:
                    self._cancel_waiter_grace(w)
                    assigned, granted, charged = plan
                    wait_ms = (now_mono - w.enqueued_at_mono) * 1000.0
                    w.lease = self._commit_grant_sync(
                        w.request,
                        assigned_units=assigned,
                        granted_scalars=granted,
                        charged_scalars=charged,
                        owner_task=w.owner_task,
                        wait_ms=wait_ms,
                    )
                    w.ready_event.set()
                else:
                    if self._drive_waiter_reclaim_and_preempt(
                        w, higher_waiters=still_waiting, now_mono=now_mono
                    ):
                        # REA5-01: Restart immediately from highest-priority waiter so
                        # lower waiters cannot steal capacity just freed synchronously!
                        sync_freed_any = True
                        still_waiting.extend(self._waiters[idx:])
                        break
                    still_waiting.append(w)

            self._waiters = still_waiting
            if not sync_freed_any:
                break

    # ------------------------------------------------------------------
    # Public Acquire, Release & Lease Context Manager
    # ------------------------------------------------------------------

    def _mark_unstarted_lease_if_invalidated(
        self,
        waiter: _AllocatorWaiter,
        *,
        ctx_cause: InterruptionCause | None = None,
    ) -> None:
        """
        Mark `waiter.lease._cache_invalidated = True` whenever any privacy/auth/backend
        invalidation or validator exception applies, without mutating external `abort_event`
        (`REA2-01`, `REA3-01`).
        """
        lease = waiter.lease
        if lease is None:
            return
        invalidating = (
            InterruptionCause.PRIVACY_INVALIDATION,
            InterruptionCause.AUTH_REVOCATION,
            InterruptionCause.BACKEND_FAILURE,
        )
        eff_ctx_cause = (
            ctx_cause
            if ctx_cause is not None
            else self._safe_validate_context(waiter.request.validate_context)
        )
        lease_cause = lease.interruption_cause()
        err_cause = waiter.error.cause if isinstance(waiter.error, LeaseAbortedError) else None
        if (
            waiter.invalidation_event.is_set()
            or eff_ctx_cause in invalidating
            or lease_cause in invalidating
            or any(c in invalidating for c in lease._causes)
            or err_cause in invalidating
            or self._lease_prior_cache_invalidated(lease)
        ):
            lease._cache_invalidated = True

    def _rollback_unstarted_waiter_sync(
        self,
        waiter: _AllocatorWaiter,
        *,
        ctx_cause: InterruptionCause | None = None,
    ) -> None:
        """Atomically cancel grace, unlink waiter, undo any unstarted lease, and dispatch waiters."""
        self._cancel_waiter_grace(waiter)
        if waiter in self._waiters:
            self._waiters.remove(waiter)
        if waiter.lease is not None:
            self._mark_unstarted_lease_if_invalidated(waiter, ctx_cause=ctx_cause)
            self._undo_unstarted_lease_sync(waiter.lease)
        self._dispatch_waiters()

    async def acquire(self, request: AllocationRequest) -> ResourceLease:
        """Atomically acquire all resources in `request`, or raise on infeasible/aborted/timeout."""
        owner_task = self._current_task()
        self._validate_request(request, owner_task)

        t0 = time.monotonic()

        # 1. Fast path: try immediate admission (honoring PREFER_FULL vs PREFER_ELASTIC)
        immediate_plan: (
            tuple[dict[ResourceId, UnitId], dict[ResourceId, int], dict[ResourceId, int]] | None
        ) = None
        must_reclaim_for_full = False
        if request.allocation_preference == "prefer_full" and request.preempt_lower_priority:
            immediate_plan = self._evaluate_immediate_plan(
                request, require_desired=True, higher_waiters=self._waiters, now_mono=t0
            )
            if immediate_plan is None:
                feas_full, idle_full, hard_v, pending_full = self._plan_reclaim_or_preempt(
                    request,
                    target_desired=True,
                    include_hard_abort=True,
                    include_graceful_yield=False,
                    higher_waiters=self._waiters,
                    now_mono=t0,
                )
                if feas_full and (idle_full or hard_v or pending_full):
                    must_reclaim_for_full = True

        if immediate_plan is None and not must_reclaim_for_full:
            immediate_plan = self._evaluate_immediate_plan(
                request, require_desired=False, higher_waiters=self._waiters, now_mono=t0
            )

        if immediate_plan is not None:
            assigned, granted, charged = immediate_plan
            return self._commit_grant_sync(
                request,
                assigned_units=assigned,
                granted_scalars=granted,
                charged_scalars=charged,
                owner_task=owner_task,
                wait_ms=0.0,
            )

        if len(self._waiters) >= self.max_queue_depth:
            raise AllocatorQueueFullError(
                f"PriorityResourceAllocator reached max_queue_depth={self.max_queue_depth}"
            )

        self._waiter_seq += 1
        deadline_mono = t0 + request.timeout_sec if request.timeout_sec is not None else None
        waiter = _AllocatorWaiter(
            waiter_id=uuid4().hex,
            request=request,
            seq=self._waiter_seq,
            enqueued_at_mono=t0,
            deadline_mono=deadline_mono,
            owner_task=owner_task,
            ready_event=asyncio.Event(),
            invalidation_event=asyncio.Event(),
        )
        self._waiters.append(waiter)
        self._waiters.sort(key=lambda w: (self._effective_queue_priority(w, t0), w.seq))

        # Trigger reclaim/preemption outside admission critical section (honoring higher waiters)
        sync_freed = self._drive_waiter_reclaim_and_preempt(
            waiter, higher_waiters=self._higher_waiters_for(waiter, t0), now_mono=t0
        )
        # REA4-03 / REA4-04: Only re-dispatch synchronously when a `hooks=None` eviction completed
        # immediately; for async hooks, wait for `_finish_eviction_sync` so we don't trigger a
        # redundant Pass-2 reclaim while the slot is mid-eviction.
        if sync_freed:
            self._dispatch_waiters()

        if waiter.lease is not None:
            return waiter.lease
        if waiter.error is not None:
            raise waiter.error

        ready_task: asyncio.Task[bool] = asyncio.create_task(waiter.ready_event.wait())
        inv_task: asyncio.Task[bool] = asyncio.create_task(waiter.invalidation_event.wait())
        wait_tasks: set[asyncio.Task[bool]] = {ready_task, inv_task}
        abort_task: asyncio.Task[bool] | None = None
        if request.abort_event is not None:
            abort_task = asyncio.create_task(request.abort_event.wait())
            wait_tasks.add(abort_task)

        cur_task = asyncio.current_task()
        outer_cancelled = False
        try:
            await asyncio.wait(
                wait_tasks,
                timeout=request.timeout_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            self._rollback_unstarted_waiter_sync(waiter)
            for t in wait_tasks:
                if not t.done():
                    t.cancel()
            for t in wait_tasks:
                while not t.done():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await t
            if waiter.lease is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await waiter.lease.cleanup_bridges()
            raise
        else:
            # REA4-05: Drain child wait_tasks WITHOUT swallowing an external CancelledError
            # injected into the outer `acquire()` task during teardown!
            for t in wait_tasks:
                if not t.done():
                    t.cancel()
            for t in wait_tasks:
                while True:
                    try:
                        await t
                        break
                    except asyncio.CancelledError:
                        if cur_task is not None and cur_task.cancelling() > 0:
                            outer_cancelled = True
                            if not t.done():
                                continue
                        break
                    except Exception:  # noqa: BLE001 - wait_tasks only wrap Event.wait()
                        break
            if outer_cancelled:
                self._rollback_unstarted_waiter_sync(waiter)
                if waiter.lease is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        await waiter.lease.cleanup_bridges()
                raise asyncio.CancelledError

        self._cancel_waiter_grace(waiter)
        if waiter in self._waiters:
            self._waiters.remove(waiter)

        if waiter.error is not None and not isinstance(waiter.error, LeaseAbortedError):
            self._rollback_unstarted_waiter_sync(waiter)
            if waiter.lease is not None:
                await waiter.lease.cleanup_bridges()
            raise waiter.error

        # Checkpoint 2 (`P2-C4`, `AUD-01`, `REA-03`, `REA2-01`, `REA3-01`, `REA4-01`, `REA5-02`,
        # `REA6-04`): re-verify all interruption/invalidation sources (merging any `LeaseAbortedError`
        # recorded on `waiter.error`) and select the highest-precedence `H4` cause (`min(causes)`).
        cp2_causes: list[InterruptionCause] = []
        if isinstance(waiter.error, LeaseAbortedError):
            cp2_causes.append(waiter.error.cause)
        ctx_cause = self._safe_validate_context(request.validate_context)
        if ctx_cause is not None:
            cp2_causes.append(ctx_cause)
        lease_cause = waiter.lease.interruption_cause() if waiter.lease is not None else None
        if lease_cause is not None:
            cp2_causes.append(lease_cause)
        lease_invalidated = bool(waiter.lease is not None and waiter.lease._cache_invalidated)
        prior_cache_invalidated = bool(
            waiter.lease is not None and self._lease_prior_cache_invalidated(waiter.lease)
        )
        if waiter.invalidation_event.is_set() and not isinstance(waiter.error, LeaseAbortedError):
            cp2_causes.append(InterruptionCause.PRIVACY_INVALIDATION)
        if lease_invalidated or prior_cache_invalidated:
            inv_cause = (
                waiter.lease._cache_invalidation_cause
                if (waiter.lease is not None and waiter.lease._cache_invalidation_cause is not None)
                else InterruptionCause.PRIVACY_INVALIDATION
            )
            cp2_causes.append(inv_cause)
        if request.abort_event is not None and request.abort_event.is_set():
            cp2_causes.append(InterruptionCause.USER_CANCEL)
        if cp2_causes:
            resolved_cause = min(cp2_causes)
            invalidating = (
                InterruptionCause.PRIVACY_INVALIDATION,
                InterruptionCause.AUTH_REVOCATION,
                InterruptionCause.BACKEND_FAILURE,
            )
            if waiter.lease is not None and any(c in invalidating for c in cp2_causes):
                waiter.lease._cache_invalidated = True
            self._rollback_unstarted_waiter_sync(waiter, ctx_cause=ctx_cause)
            if waiter.lease is not None:
                await waiter.lease.cleanup_bridges()
            raise LeaseAbortedError(
                f"Request {request.requester!r} interrupted while queued ({resolved_cause.name})",
                cause=resolved_cause,
            )

        if waiter.lease is not None:
            return waiter.lease

        self._dispatch_waiters()
        raise TimeoutError(
            f"Timed out waiting for resources for {request.requester!r} after {request.timeout_sec}s"
        )

    async def release(self, lease: ResourceLease) -> LeaseReleaseMetrics:
        """
        Idempotently release `lease` through backend-confirmed lifecycle (`C1`, `P2-C1`, `P2-C2`).
        """
        if lease.lease_id in self._released_metrics_by_id:
            return self._released_metrics_by_id[lease.lease_id]
        if lease.lease_id not in self._active_leases or lease._releasing:
            return LeaseReleaseMetrics(
                client_close_ms=lease._disposition.client_close_ms,
                backend_confirm_ms=0.0,
                backend_confirmed=not bool(lease._disposition.aborted),
                quarantined=False,
            )

        lease._releasing = True
        try:
            # Synchronously capture prior-cache metadata and transition units to `releasing`
            # BEFORE the first `await` (`cleanup_bridges()`), so concurrent dispatch/planning
            # never observes a half-releasing lease with `_releasing=True` and `state=="active"`.
            unit_had_prev_cache: dict[tuple[ResourceId, UnitId], bool] = {}
            unit_prev_cache_invalidated: dict[tuple[ResourceId, UnitId], bool] = {}
            for up_id, uid in lease._assigned_units.items():
                slot = self._unit_pools[up_id].units[uid]
                if slot.lease_id == lease.lease_id:
                    snap = slot.previous_cached_snapshot
                    unit_had_prev_cache[(up_id, uid)] = snap is not None
                    unit_prev_cache_invalidated[(up_id, uid)] = bool(
                        snap is not None and self.scope_invalidation_epoch(snap[5]) > snap[4]
                    )
                    slot.state = "releasing"
            self._snapshot_seq += 1

            try:
                await lease.cleanup_bridges()
            except asyncio.CancelledError:
                self._quarantine_lease_on_cancel(lease, lease._disposition.client_close_ms, 0.0)
                raise

            disp = lease._disposition
            cause = lease.interruption_cause()
            aborted = bool(disp.aborted) if disp.aborted is not None else (cause is not None)
            clean_client_ms = disp.client_close_ms

            # Evaluate over-grant accounting fault (`P2-C2`, `P2-H1`)
            over_grant_fault: list[tuple[ResourceId, int, int]] = []
            for sid, rep_occ in disp.reported_occupancy.items():
                granted = lease._granted_scalars.get(sid)
                if granted is not None and rep_occ > granted:
                    over_grant_fault.append((sid, rep_occ, granted))

            # Determine if cache retention is permitted (`C3`, `P2-C4`, `AUD-04`, `REA-03`, `REA4-01`)
            current_scope_epoch = self.scope_invalidation_epoch(lease.scope_tags)
            context_invalid = self._safe_validate_context(lease._validate_context) is not None
            prior_cache_invalid = self._lease_prior_cache_invalidated(lease)
            can_retain_cache = (
                (not aborted)
                and (not disp.wipe_units)
                and (not lease._cache_invalidated)
                and (not context_invalid)
                and (not prior_cache_invalid)
                and (not over_grant_fault)
                and (current_scope_epoch <= lease.birth_invalidation_epoch)
            )

            all_confirmed = True
            any_quarantined = False
            max_confirm_ms = 0.0
            evicted_count = 0

            # Run backend confirmation & mandatory logical erase OUTSIDE admission lock
            unit_outcomes: dict[tuple[ResourceId, UnitId], tuple[bool, bool, bool, int]] = {}
            for up_id, uid in lease._assigned_units.items():
                up = self._unit_pools[up_id]
                b_epoch = lease.backend_epoch_for(up_id)
                hooks = up.spec.hooks
                csid = up.spec.coupled_scalar_pool
                # REA-01: An unstarted lease on a slot holding prior cached KV never ran on that
                # slot and must NEVER relabel prior (possibly invalidated) backend KV as its own!
                unstarted_over_prev_cache = (not lease._active) and unit_had_prev_cache.get(
                    (up_id, uid), False
                )
                unit_can_retain = (
                    can_retain_cache
                    and (not unstarted_over_prev_cache)
                    and (not unit_prev_cache_invalidated.get((up_id, uid), False))
                )
                requested_cache = (
                    disp.cached_scalars.get(csid, 0)
                    if (csid is not None and unit_can_retain)
                    else 0
                )
                if self.backend_epoch(up.spec.backend_id) != b_epoch:
                    unit_outcomes[(up_id, uid)] = (True, False, False, 0)
                    continue

                idle_confirmed = True
                erased_confirmed = True
                ambiguous = disp.ambiguous_remote_op

                if hooks is not None:
                    # 1. On abort/interruption, confirm backend idle (`C1`)
                    if aborted:
                        t_c = time.perf_counter()
                        try:
                            idle_confirmed, ms = await hooks.confirm_unit_released(
                                uid,
                                timeout_sec=up.spec.release_timeout_sec,
                                backend_epoch=b_epoch,
                            )
                            max_confirm_ms = max(max_confirm_ms, ms)
                        except asyncio.CancelledError:
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_c) * 1000.0
                            )
                            self._quarantine_lease_on_cancel(lease, clean_client_ms, max_confirm_ms)
                            raise
                        except Exception:  # noqa: BLE001 - fail-closed quarantine on release check error
                            idle_confirmed = False
                            ambiguous = True
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_c) * 1000.0
                            )

                    # AUD-04: Re-check backend epoch after awaiting confirm_unit_released so a
                    # stale pre-restart release NEVER fires erase_slot onto a live new-epoch lease!
                    if self.backend_epoch(up.spec.backend_id) != b_epoch:
                        unit_outcomes[(up_id, uid)] = (True, False, False, 0)
                        continue

                    # 2. If not retaining cache (and idle confirmed), require backend-confirmed
                    #    logical erasure BEFORE crediting `Available` (`P2-C2`, `C3`, `AUD-01`)!
                    needs_erase = (
                        lease._active
                        or disp.wipe_units
                        or aborted
                        or bool(over_grant_fault)
                        or lease._cache_invalidated
                        or prior_cache_invalid
                        or (current_scope_epoch > lease.birth_invalidation_epoch)
                        or unit_had_prev_cache.get((up_id, uid), False)
                    )
                    if idle_confirmed and requested_cache <= 0 and needs_erase:
                        t_e = time.perf_counter()
                        try:
                            erased_confirmed, ms_e = await hooks.evict_cached_unit(
                                uid,
                                timeout_sec=up.spec.release_timeout_sec,
                                backend_epoch=b_epoch,
                            )
                            max_confirm_ms = max(max_confirm_ms, ms_e)
                            if erased_confirmed:
                                evicted_count += 1
                            else:
                                ambiguous = True
                        except asyncio.CancelledError:
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_e) * 1000.0
                            )
                            self._quarantine_lease_on_cancel(lease, clean_client_ms, max_confirm_ms)
                            raise
                        except Exception:  # noqa: BLE001 - fail-closed quarantine on erase error
                            erased_confirmed = False
                            ambiguous = True
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_e) * 1000.0
                            )
                else:
                    # Pure in-memory pool without hooks: aborted release reports server_confirmed=False
                    # unless a hook/checker confirmed it (matches existing InferenceQueue contract)
                    if aborted:
                        idle_confirmed = False
                    requested_cache = requested_cache if (not aborted) else 0

                # Re-check backend epoch & invalidation epoch AFTER async backend calls (`P2-C4`, `AUD-04`)
                if self.backend_epoch(up.spec.backend_id) != b_epoch:
                    unit_outcomes[(up_id, uid)] = (True, False, False, 0)
                    continue

                post_scope_epoch = self.scope_invalidation_epoch(lease.scope_tags)
                if requested_cache > 0 and (
                    post_scope_epoch > lease.birth_invalidation_epoch
                    or lease._cache_invalidated
                    or self._lease_prior_cache_invalidated(lease)
                    or self._safe_validate_context(lease._validate_context) is not None
                ):
                    requested_cache = 0
                    if hooks is not None and idle_confirmed:
                        t_e2 = time.perf_counter()
                        try:
                            erased_confirmed, ms_e2 = await hooks.evict_cached_unit(
                                uid,
                                timeout_sec=up.spec.release_timeout_sec,
                                backend_epoch=b_epoch,
                            )
                            max_confirm_ms = max(max_confirm_ms, ms_e2)
                            if erased_confirmed:
                                evicted_count += 1
                            else:
                                ambiguous = True
                        except asyncio.CancelledError:
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_e2) * 1000.0
                            )
                            self._quarantine_lease_on_cancel(lease, clean_client_ms, max_confirm_ms)
                            raise
                        except Exception:  # noqa: BLE001 - fail-closed quarantine on late erase error
                            erased_confirmed = False
                            ambiguous = True
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_e2) * 1000.0
                            )

                ok_for_release = (
                    (idle_confirmed and erased_confirmed) if hooks is not None else True
                )
                unit_outcomes[(up_id, uid)] = (
                    ok_for_release and (not over_grant_fault) and (not disp.ambiguous_remote_op),
                    ambiguous,
                    idle_confirmed and erased_confirmed,
                    requested_cache,
                )
                if (hooks is not None and not (idle_confirmed and erased_confirmed)) or (
                    hooks is None and aborted
                ):
                    all_confirmed = False

            # REA-01 / REA2-06 / REA4-01: Multi-unit late-race sweep — if scope, prior-cache, or
            # context validator invalidation occurred while a later unit awaited backend confirmation
            # or eviction, erase EVERY earlier unit still marked `keep_cache > 0` before committing!
            while any(keep_c > 0 for _, _, _, keep_c in unit_outcomes.values()) and (
                self.scope_invalidation_epoch(lease.scope_tags) > lease.birth_invalidation_epoch
                or lease._cache_invalidated
                or self._lease_prior_cache_invalidated(lease)
                or self._safe_validate_context(lease._validate_context) is not None
            ):
                for (up_id, uid), (ok, ambiguous, confirmed_flag, keep_cache) in list(
                    unit_outcomes.items()
                ):
                    if keep_cache <= 0:
                        continue
                    up = self._unit_pools[up_id]
                    b_epoch = lease.backend_epoch_for(up_id)
                    hooks = up.spec.hooks
                    if self.backend_epoch(up.spec.backend_id) != b_epoch:
                        unit_outcomes[(up_id, uid)] = (True, False, False, 0)
                        continue
                    erased_ok = True
                    late_ambiguous = ambiguous
                    if hooks is not None:
                        t_e3 = time.perf_counter()
                        try:
                            erased_ok, ms_e3 = await hooks.evict_cached_unit(
                                uid,
                                timeout_sec=up.spec.release_timeout_sec,
                                backend_epoch=b_epoch,
                            )
                            max_confirm_ms = max(max_confirm_ms, ms_e3)
                            if erased_ok:
                                evicted_count += 1
                            else:
                                late_ambiguous = True
                        except asyncio.CancelledError:
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_e3) * 1000.0
                            )
                            self._quarantine_lease_on_cancel(lease, clean_client_ms, max_confirm_ms)
                            raise
                        except Exception:  # noqa: BLE001 - fail-closed quarantine on late erase
                            erased_ok = False
                            late_ambiguous = True
                            max_confirm_ms = max(
                                max_confirm_ms, (time.perf_counter() - t_e3) * 1000.0
                            )
                        if self.backend_epoch(up.spec.backend_id) != b_epoch:
                            unit_outcomes[(up_id, uid)] = (True, False, False, 0)
                            continue
                    if not erased_ok:
                        all_confirmed = False
                    unit_outcomes[(up_id, uid)] = (
                        ok and erased_ok,
                        late_ambiguous,
                        confirmed_flag and erased_ok,
                        0,
                    )

            # Apply synchronous final unit transitions
            self._active_leases.pop(lease.lease_id, None)
            self._discard_task_owned_lease(lease)

            for sp in self._scalar_pools.values():
                sp.uncoupled_charges.pop(lease.lease_id, None)

            # Halt pools on over-grant occupancy fault (`P2-C2`, `P2-H1`)
            for sid, rep_occ, granted in over_grant_fault:
                self.halt_pool(
                    sid,
                    f"Backend reported occupancy {rep_occ} exceeded granted lease {granted}",
                )

            now_mono = time.monotonic()
            for (up_id, uid), (ok, ambiguous, confirmed_flag, keep_cache) in unit_outcomes.items():
                up = self._unit_pools[up_id]
                slot = up.units[uid]
                if slot.lease_id != lease.lease_id:
                    continue
                slot.lease_id = None
                slot.previous_cached_snapshot = None
                if not ok:
                    any_quarantined = True
                    slot.state = "quarantined"
                    slot.ambiguous_remote_op = ambiguous
                    slot.remote_op_id = disp.remote_op_id or (lease.lease_id if ambiguous else None)
                    # Retain conservative scalar charge while quarantined
                    self._fail_pinned_quarantined_waiters(up_id, uid)
                elif keep_cache > 0:
                    csid = up.spec.coupled_scalar_pool
                    cap = self._scalar_pools[csid].spec.capacity if csid else keep_cache
                    clamped = max(0, min(int(keep_cache), cap))
                    slot.state = "cached"
                    slot.owner_class = lease.scheduling_class
                    slot.base_priority = lease.base_priority
                    slot.affinity_key = disp.affinity_key
                    slot.cache_identity = disp.cache_identity
                    # REA4-01: Propagate inherited warm-reused scope tags so subsequent purges of
                    # earlier prefix-contributing events still match and evict this slot!
                    inherited_entry = lease._inherited_cache_scopes.get((up_id, uid))
                    if inherited_entry is not None:
                        merged_scope_tags = lease.scope_tags | inherited_entry[0]
                        slot.scope_tags = merged_scope_tags
                        slot.cached_invalidation_epoch = self.scope_invalidation_epoch(
                            merged_scope_tags
                        )
                    else:
                        slot.scope_tags = lease.scope_tags
                        slot.cached_invalidation_epoch = lease.birth_invalidation_epoch
                    slot.scalar_charge = clamped
                    slot.last_used_mono = now_mono
                    slot.ambiguous_remote_op = False
                    slot.remote_op_id = None
                    slot.backend_epoch = self.backend_epoch(up.spec.backend_id)
                else:
                    slot.state = "available"
                    slot.owner_class = None
                    slot.base_priority = None
                    slot.affinity_key = None
                    slot.cache_identity = None
                    slot.scope_tags = frozenset()
                    slot.scalar_charge = 0
                    slot.last_used_mono = now_mono
                    slot.ambiguous_remote_op = False
                    slot.remote_op_id = None
                    slot.backend_epoch = self.backend_epoch(up.spec.backend_id)

                up.last_release_metrics[uid] = LeaseReleaseMetrics(
                    client_close_ms=clean_client_ms,
                    backend_confirm_ms=max_confirm_ms,
                    backend_confirmed=confirmed_flag,
                    quarantined=(not ok),
                    evicted_units=evicted_count,
                )

            metrics = LeaseReleaseMetrics(
                client_close_ms=clean_client_ms,
                backend_confirm_ms=max_confirm_ms,
                backend_confirmed=all_confirmed and not any_quarantined,
                quarantined=any_quarantined,
                evicted_units=evicted_count,
            )
            lease._released = True
            self._record_release_metrics(lease, metrics)
            self._snapshot_seq += 1

            if lease.telemetry_persistable:
                outcome_tag: Literal[
                    "granted", "released", "aborted", "preempted", "quarantined", "unknown"
                ] = (
                    "quarantined"
                    if any_quarantined
                    else (
                        "preempted"
                        if cause == InterruptionCause.SCHEDULER_PREEMPT
                        else ("aborted" if aborted else "released")
                    )
                )
                self._telemetry.append(
                    AllocationTelemetryEvent(
                        timestamp_mono=now_mono,
                        requester=lease.requester,
                        scheduling_class=int(lease.scheduling_class),
                        base_priority=lease.base_priority,
                        preference="prefer_elastic",
                        backend_epoch=lease.backend_epoch,
                        requested_min={},
                        requested_desired={},
                        granted_scalars=dict(lease._granted_scalars),
                        assigned_units=dict(lease._assigned_units),
                        admission_wait_ms=0.0,
                        outcome=outcome_tag,
                        interruption_cause=cause.name if cause is not None else None,
                    )
                )

            self._dispatch_waiters()
            return metrics
        finally:
            lease._releasing = False

    def _quarantine_lease_on_cancel(
        self, lease: ResourceLease, client_close_ms: float, elapsed_ms: float
    ) -> None:
        self._active_leases.pop(lease.lease_id, None)
        self._discard_task_owned_lease(lease)
        for sp in self._scalar_pools.values():
            sp.uncoupled_charges.pop(lease.lease_id, None)
        metrics = LeaseReleaseMetrics(
            client_close_ms=client_close_ms,
            backend_confirm_ms=elapsed_ms,
            backend_confirmed=False,
            quarantined=True,
        )
        for up_id, uid in lease._assigned_units.items():
            up = self._unit_pools[up_id]
            slot = up.units[uid]
            if slot.lease_id == lease.lease_id:
                slot.lease_id = None
                slot.state = "quarantined"
                slot.ambiguous_remote_op = True
                slot.remote_op_id = lease.lease_id
                up.last_release_metrics[uid] = metrics
                self._fail_pinned_quarantined_waiters(up_id, uid)
        lease._released = True
        self._record_release_metrics(lease, metrics)
        self._snapshot_seq += 1
        self._dispatch_waiters()

    def _record_release_metrics(self, lease: ResourceLease, metrics: LeaseReleaseMetrics) -> None:
        self._released_metrics_by_id[lease.lease_id] = metrics
        if len(self._released_metrics_by_id) > 256:
            oldest = next(iter(self._released_metrics_by_id))
            self._released_metrics_by_id.pop(oldest, None)

    @contextlib.asynccontextmanager
    async def lease(self, request: AllocationRequest) -> AsyncIterator[ResourceLease]:
        """Async context manager acquiring an atomic multi-resource lease and guaranteeing release."""
        active_lease = await self.acquire(request)
        exc_occurred = False
        try:
            yield active_lease
        except BaseException:
            exc_occurred = True
            raise
        finally:
            if not active_lease._released:
                if exc_occurred and active_lease._disposition.aborted is None:
                    active_lease._disposition.aborted = True
                await self.release(active_lease)

    # ------------------------------------------------------------------
    # Multi-State Privacy / Auth Invalidation & Backend Restart (C1, C3, P2-C1, P2-C4)
    # ------------------------------------------------------------------

    def invalidate_scopes(
        self,
        *,
        scope_tags: frozenset[str] | None = None,
        cause: InterruptionCause = InterruptionCause.PRIVACY_INVALIDATION,
        signal_active: bool = False,
        cancel_queued: bool = True,
        evict_cached: bool = True,
    ) -> list[asyncio.Task[bool]]:
        """
        Synchronously advance invalidation epoch across matching queued waiters, active leases,
        and cached units (`C3`, `P2-C4`), spawning backend-confirmed logical evictions.

        When `scope_tags is None`, invalidates globally across all scopes.
        Returns spawned async eviction tasks (which callers may optionally await).
        """
        if scope_tags is None:
            self._invalidation_seq += 1
            self._global_invalidation_epoch = self._invalidation_seq
        else:
            if not scope_tags:
                return []
            # Monotonic allocator-wide sequence prevents cross-tag epoch aliasing (`REA4-01`)
            self._invalidation_seq += 1
            next_ep = self._invalidation_seq
            for t in scope_tags:
                self._scope_invalidation_epochs[t] = next_ep

        def _matches(tags: frozenset[str]) -> bool:
            if scope_tags is None:
                return True
            return bool(tags & scope_tags)

        # 1. Synchronously invalidate/cancel matching queued waiters (`P2-C4`)
        if cancel_queued:
            remaining: list[_AllocatorWaiter] = []
            for w in self._waiters:
                if _matches(w.request.scope_tags):
                    self._cancel_waiter_grace(w)
                    w.error = LeaseAbortedError(
                        f"Queued request {w.request.requester!r} invalidated ({cause.name})",
                        cause=cause,
                    )
                    w.invalidation_event.set()
                    w.ready_event.set()
                else:
                    remaining.append(w)
            self._waiters = remaining

        # 2. Mark matching active/reserved leases cache-ineligible (including warm-reused slots
        #    whose inherited prior cache scope tags match — `REA4-01`), and optionally interrupt.
        for lease in list(self._active_leases.values()):
            own_match = _matches(lease.scope_tags)
            prior_match = any(
                _matches(ptags) for ptags, _ in lease._inherited_cache_scopes.values()
            )
            if own_match or prior_match:
                lease._cache_invalidated = True
                lease._cache_invalidation_cause = (
                    cause
                    if lease._cache_invalidation_cause is None
                    else min(lease._cache_invalidation_cause, cause)
                )
                if signal_active:
                    lease.record_interruption(cause)

        # 3. Kick off backend-confirmed eviction on matching `cached` units
        eviction_tasks: list[asyncio.Task[bool]] = []
        if evict_cached:
            for up_id, up in self._unit_pools.items():
                for uid, slot in up.units.items():
                    if slot.state == "cached" and _matches(slot.scope_tags):
                        t = self._start_eviction(up_id, uid)
                        if t is not None:
                            eviction_tasks.append(t)

        self._snapshot_seq += 1
        self._dispatch_waiters()
        return eviction_tasks

    async def evict_idle(
        self,
        resource_id: ResourceId | None = None,
        *,
        unit_id: UnitId | None = None,
    ) -> int:
        """
        Evict idle `cached` units (with backend confirmation when hooks exist).
        Returns total coupled scalar units confirmed freed.
        """
        pool_ids = [resource_id] if resource_id is not None else list(self._unit_pools)
        tasks_and_charges: list[tuple[asyncio.Task[bool] | None, int]] = []
        for pid in pool_ids:
            if pid not in self._unit_pools:
                continue
            up = self._unit_pools[pid]
            uids = [unit_id] if unit_id is not None else list(up.units)
            for uid in uids:
                if uid not in up.units:
                    continue
                slot = up.units[uid]
                if slot.state != "cached":
                    continue
                ch = slot.scalar_charge
                t = self._start_eviction(pid, uid)
                tasks_and_charges.append((t, ch))

        freed = 0
        for t, ch in tasks_and_charges:
            if t is None:
                freed += ch
            else:
                if await t:
                    freed += ch
        self._dispatch_waiters()
        return freed

    def handle_backend_restart(
        self,
        *,
        backend_id: str = "default",
        new_identity: str | None = None,
    ) -> int:
        """
        Advance `backend_epoch` for `backend_id`, fail active/stale leases with `BACKEND_FAILURE`,
        clear stale cached/quarantined units bound to the old process lifetime (`P2-C1`, `C1`),
        and clear halts on that backend's pools.
        """
        next_epoch = self._backend_epochs.get(backend_id, 1) + 1
        self._backend_epochs[backend_id] = next_epoch
        self._backend_identities[backend_id] = new_identity or f"restart-{next_epoch}"

        affected_unit_pools = {
            pid for pid, up in self._unit_pools.items() if up.spec.backend_id == backend_id
        }
        affected_scalar_pools = {
            up.spec.coupled_scalar_pool
            for pid in affected_unit_pools
            if (up := self._unit_pools[pid]).spec.coupled_scalar_pool is not None
        }

        # Interrupt active leases on the restarted backend
        for lease in list(self._active_leases.values()):
            if any(pid in affected_unit_pools for pid in lease._assigned_units):
                lease.record_interruption(InterruptionCause.BACKEND_FAILURE)

        # Reconcile all non-active units (including quarantined with ambiguous_remote_op!)
        for pid in affected_unit_pools:
            up = self._unit_pools[pid]
            self._halted_pools.pop(pid, None)
            for slot in up.units.values():
                if slot.state in ("cached", "evicting", "quarantined", "releasing"):
                    slot.state = "available"
                    slot.lease_id = None
                    slot.reclaim_id = None
                    slot.owner_class = None
                    slot.base_priority = None
                    slot.affinity_key = None
                    slot.cache_identity = None
                    slot.scope_tags = frozenset()
                    slot.scalar_charge = 0
                    slot.ambiguous_remote_op = False
                    slot.remote_op_id = None
                    slot.backend_epoch = next_epoch

        for sid in affected_scalar_pools:
            self._halted_pools.pop(sid, None)

        self._snapshot_seq += 1
        self._dispatch_waiters()
        return next_epoch

    async def probe_quarantined_unit(
        self,
        resource_id: ResourceId,
        unit_id: UnitId,
        *,
        timeout_sec: float = 0.0,
    ) -> bool:
        """
        Reconcile a quarantined unit (`C1`, `P2-C1`).
        Transitions `quarantined -> available` ONLY when backend confirms BOTH idle/fenced
        state AND empty/erased cache disposition.
        """
        up = self._unit_pools[resource_id]
        slot = up.units[unit_id]
        if slot.state != "quarantined":
            return True
        hooks = up.spec.hooks
        if hooks is None:
            return False
        b_epoch = self.backend_epoch(up.spec.backend_id)
        try:
            idle_and_fenced, cache_cleared = await hooks.probe_quarantined_unit(
                unit_id,
                timeout_sec=timeout_sec,
                backend_epoch=b_epoch,
                ambiguous_remote_op=slot.ambiguous_remote_op,
            )
        except Exception:  # noqa: BLE001 - fail-closed quarantine probe on hook error
            return False
        if (
            idle_and_fenced
            and cache_cleared
            and slot.state == "quarantined"
            and self.backend_epoch(up.spec.backend_id) == b_epoch
        ):
            return self.clear_quarantine(resource_id, unit_id, cached_scalar=0)
        return False

    def quarantine_unit(
        self,
        resource_id: ResourceId,
        unit_id: UnitId,
        *,
        charged_scalar: int = 0,
        ambiguous_remote_op: bool = False,
    ) -> bool:
        """Conservatively place an idle unit into `quarantined` state (e.g. fault injection / startup)."""
        up = self._unit_pools[resource_id]
        if unit_id not in up.units:
            raise ValueError(f"Unknown unit_id={unit_id!r} for pool {resource_id!r}")
        slot = up.units[unit_id]
        if slot.state in ("reserved", "active", "releasing"):
            return False
        slot.state = "quarantined"
        slot.owner_class = None
        slot.base_priority = None
        slot.affinity_key = None
        slot.cache_identity = None
        slot.scope_tags = frozenset()
        slot.scalar_charge = max(int(charged_scalar), 0)
        slot.ambiguous_remote_op = ambiguous_remote_op
        self._fail_pinned_quarantined_waiters(resource_id, unit_id)
        self._snapshot_seq += 1
        return True

    def clear_quarantine(
        self,
        resource_id: ResourceId,
        unit_id: UnitId,
        *,
        cached_scalar: int = 0,
    ) -> bool:
        """Manually clear quarantine after reconciliation and wake eligible waiters."""
        up = self._unit_pools[resource_id]
        slot = up.units[unit_id]
        if slot.state != "quarantined":
            return False
        csid = up.spec.coupled_scalar_pool
        cap = self._scalar_pools[csid].spec.capacity if csid else cached_scalar
        clamped = max(0, min(int(cached_scalar), cap))
        slot.ambiguous_remote_op = False
        slot.remote_op_id = None
        slot.reclaim_id = None
        if clamped > 0:
            slot.state = "cached"
            slot.scalar_charge = clamped
            slot.affinity_key = None
            slot.cache_identity = None
            slot.owner_class = None
            slot.base_priority = None
        else:
            slot.state = "available"
            slot.scalar_charge = 0
            slot.owner_class = None
            slot.base_priority = None
            slot.affinity_key = None
            slot.cache_identity = None
            slot.scope_tags = frozenset()
        self._snapshot_seq += 1
        self._dispatch_waiters()
        return True

    async def aclose(self) -> None:
        """Cancel all queued waiters, grace timers, and background reclaims cleanly."""
        self._closed = True
        for w in list(self._waiters):
            self._cancel_waiter_grace(w)
            w.error = LeaseAbortedError(
                "ResourceAllocator shutting down", cause=InterruptionCause.USER_CANCEL
            )
            w.ready_event.set()
        self._waiters.clear()

        for lease in list(self._active_leases.values()):
            lease.record_interruption(InterruptionCause.USER_CANCEL)
            await lease.cleanup_bridges()

        pending_bg = list(self._bg_tasks)
        for t in pending_bg:
            if not t.done():
                t.cancel()
        for t in pending_bg:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self._bg_tasks.clear()

    def snapshot_state(self) -> dict[str, Any]:
        """Diagnostic snapshot of all pools, dispositions, epochs, halts, and queue depth."""
        return {
            "snapshot_seq": self._snapshot_seq,
            "global_invalidation_epoch": self._global_invalidation_epoch,
            "backend_epochs": dict(sorted(self._backend_epochs.items())),
            "backend_identities": dict(sorted(self._backend_identities.items())),
            "halted_pools": dict(sorted(self._halted_pools.items())),
            "queue_depth": len(self._waiters),
            "active_lease_count": len(self._active_leases),
            "scalar_pools": {
                pid: {
                    "capacity": sp.spec.capacity,
                    "unit_name": sp.spec.unit_name,
                    "total_charged": self._scalar_charges(pid)[0],
                    "reserves": {k.name: v for k, v in sp.reserves_by_class.items()},
                }
                for pid, sp in sorted(self._scalar_pools.items())
            },
            "unit_pools": {
                pid: {
                    "unit_count": len(up.units),
                    "reserves": {k.name: v for k, v in up.reserves_by_class.items()},
                    "units": {
                        str(uid): {
                            "state": s.state,
                            "lease_id": s.lease_id,
                            "owner_class": s.owner_class.name if s.owner_class else None,
                            "base_priority": s.base_priority,
                            "affinity_key": s.affinity_key,
                            "scalar_charge": s.scalar_charge,
                            "ambiguous_remote_op": s.ambiguous_remote_op,
                            "backend_epoch": s.backend_epoch,
                        }
                        for uid, s in sorted(up.units.items(), key=lambda kv: str(kv[0]))
                    },
                }
                for pid, up in sorted(self._unit_pools.items())
            },
        }


__all__ = [
    "AllocationPreference",
    "AllocationRequest",
    "AllocationTelemetryEvent",
    "AllocatorQueueFullError",
    "BudgetHint",
    "ClassReserve",
    "InfeasibleResourceDemandError",
    "InterruptionCause",
    "LeaseAbortedError",
    "LeaseReleaseMetrics",
    "NestedLeaseAcquisitionError",
    "PoolReconciliationHaltedError",
    "PreemptPolicy",
    "PriorityResourceAllocator",
    "ResourceAllocatorError",
    "ResourceId",
    "ResourceLease",
    "ResourceLifecycleHooks",
    "ScalarDemand",
    "ScalarPoolSpec",
    "SchedulingClass",
    "UnitDemand",
    "UnitId",
    "UnitPoolSpec",
    "UnitQuarantinedError",
    "UnitState",
]
