"""
Phase 3.3 Milestone A3 — `PriorityResourceAllocator` integration for local audio workloads (`A-H5`).

Design invariants:
- **Zero changes to `PriorityResourceAllocator` core:** Registers dedicated audio
  `(UnitPoolSpec, ScalarPoolSpec)` pair(s) per validated execution device alongside existing LLM
  `(slot, kv_tokens)` pools, keeping every `AllocationRequest` in exact single-pair shape and
  preserving 100% isolation from LLM perception/executive headroom.
- **Separate resident vs. transient accounting:** Static persistent model weights
  (`ResidentModelAllocation`) are tracked independently from transient scratch/compute pool leases
  (`ScalarPoolSpec`), validated against the device's memory envelope so weights are never
  double-charged as KV tokens or transient scratch.
- **Explicit per-process device mapping:** `validate_audio_device_mapping` validates `"cpu"` and
  `"cuda"` device mappings against `CUDA_VISIBLE_DEVICES` (and optional probed host PCI/UUID
  mappings) instead of blindly assuming host GPU index `1`.
- **Native-completion release & bounded single-worker executors:** Every registered audio unit is
  backed by a dedicated `ThreadPoolExecutor(max_workers=1)` (zero unbounded `asyncio.to_thread`
  fan-out, zero `asyncio.Queue`). Because cancelling an `asyncio.Task` waiting on a native call
  does not terminate CTranslate2/ONNX execution, abandoned leases are handed off to a tracked
  release path where `AudioPoolLifecycleHooks.confirm_unit_released` retains the unit and scalar
  charge in `"releasing"` (or `"quarantined"` past `release_timeout_sec`) until the native worker
  thread genuinely exits, while discarding late results by session/playback generation.
- **Priority & reserve protection:** STT runs in `SchedulingClass.PERCEPTION` (`priority=10`),
  TTS in `SchedulingClass.EXECUTIVE` (`priority=18`, strictly below `WORKER` aging floor `20`),
  and speaker verification in `SchedulingClass.WORKER` (`priority=30`), all `non_preemptible`
  with disjoint reserves so speaker verification bursts or timeouts can never starve STT or TTS.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self, TypeVar
from uuid import uuid4

from pydantic import Field, model_validator

from cat_ai.audio.engines import (
    SpeakerMatchResult,
    SpeakerVerifier,
    SttEngine,
    SttTranscript,
    TtsEngine,
)
from cat_ai.audio.enrollment import VoiceTemplate
from cat_ai.audio.types import UtteranceSession
from cat_ai.config import AudioAllocatorConfig, AudioConfig
from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InterruptionCause,
    LeaseAbortedError,
    PriorityResourceAllocator,
    ResourceLease,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
)
from cat_ai.schemas.common import FrozenModel

logger = logging.getLogger(__name__)

T = TypeVar("T")

AudioWorkloadRole = Literal["stt", "speaker_id", "tts", "tts_fallback"]

# Audio priority bands aligned with `PriorityResourceAllocator`'s default aging floors:
# PERCEPTION floor=10, EXECUTIVE floor=18, WORKER floor=20 -> aged speaker_id (WORKER)
# can NEVER outrank interactive TTS (18) or foreground STT (10).
AUDIO_PRIORITY_STT: int = 10
AUDIO_PRIORITY_TTS: int = 18
AUDIO_PRIORITY_SPEAKER_ID: int = 30

_DISABLED_CUDA_TOKENS: frozenset[str] = frozenset({"-1", "nodevfiles", "none"})


class AudioAllocatorError(RuntimeError):
    """Base error raised by the audio resource allocator adapter."""


class AudioDeviceMappingError(AudioAllocatorError):
    """Raised when an audio device mapping is invalid, disabled, ambiguous, or mismatched."""


class StaleAudioJobError(AudioAllocatorError):
    """Raised when an audio job or late native result is discarded due to stale generation."""


# ---------------------------------------------------------------------------
# 1. Explicit Device Mapping & Separate Resident/Transient Schemas (A-H5)
# ---------------------------------------------------------------------------


class AudioDeviceDescriptor(FrozenModel):
    """Validated per-process execution device descriptor for an audio pool."""

    device_type: Literal["cpu", "cuda"]
    device_index: int = Field(default=0, ge=0)
    visible_device_id: str
    stable_device_id: str
    pci_bus_id: str | None = None


def validate_audio_device_mapping(
    device: Literal["cpu", "cuda"],
    device_index: int = 0,
    *,
    env: Mapping[str, str] | None = None,
    require_explicit_cuda_mapping: bool = True,
    expected_visible_id: str | None = None,
    expected_pci_bus_id: str | None = None,
    available_cuda_devices: Sequence[str] | Mapping[str, str] | None = None,
) -> AudioDeviceDescriptor:
    """
    Validate explicit per-process device mapping for an audio workload (A-H5).

    - `"cpu"` requires `device_index == 0` and no PCI bus ID.
    - `"cuda"` validates `device_index` against `CUDA_VISIBLE_DEVICES` (failing closed on empty,
      masked `-1`/`NoDevFiles`/`none`, duplicate entries, or out-of-range indices) and optionally
      pins against `expected_visible_id`, `expected_pci_bus_id`, and probed `available_cuda_devices`.
    """
    if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
        raise AudioDeviceMappingError(
            f"device_index must be a non-negative integer, got {device_index!r}"
        )

    if device == "cpu":
        if device_index != 0:
            raise AudioDeviceMappingError(
                f"CPU audio workloads require device_index=0, got {device_index}"
            )
        if expected_visible_id is not None and expected_visible_id != "cpu:0":
            raise AudioDeviceMappingError(
                f"CPU device visible_id 'cpu:0' does not match expected {expected_visible_id!r}"
            )
        if expected_pci_bus_id is not None:
            raise AudioDeviceMappingError(
                f"CPU device cannot satisfy expected_pci_bus_id={expected_pci_bus_id!r}"
            )
        return AudioDeviceDescriptor(
            device_type="cpu",
            device_index=0,
            visible_device_id="cpu:0",
            stable_device_id="cpu:0",
            pci_bus_id=None,
        )

    if device != "cuda":
        raise AudioDeviceMappingError(f"Unsupported audio device type: {device!r}")

    env_map = os.environ if env is None else env
    raw_cvd = env_map.get("CUDA_VISIBLE_DEVICES")
    visible_id: str

    if raw_cvd is None:
        if require_explicit_cuda_mapping:
            raise AudioDeviceMappingError(
                f"CUDA audio device_index={device_index} requires explicit CUDA_VISIBLE_DEVICES "
                "mapping for this process (fail closed rather than guessing GPU ordering)"
            )
        if not available_cuda_devices:
            raise AudioDeviceMappingError(
                f"CUDA audio device_index={device_index} requires either CUDA_VISIBLE_DEVICES or "
                "explicit available_cuda_devices probe results"
            )
        if isinstance(available_cuda_devices, Mapping):
            # A Mapping probe has no guaranteed physical GPU ordinal order when >1 GPU is present.
            if len(available_cuda_devices) != 1 or device_index != 0:
                raise AudioDeviceMappingError(
                    "Multi-GPU Mapping probe without CUDA_VISIBLE_DEVICES is ambiguous; set "
                    "CUDA_VISIBLE_DEVICES explicitly or provide an ordered device sequence"
                )
            visible_id = str(next(iter(available_cuda_devices.keys())))
        else:
            if device_index >= len(available_cuda_devices):
                raise AudioDeviceMappingError(
                    f"CUDA device_index={device_index} out of range for probed devices "
                    f"({len(available_cuda_devices)} device(s))"
                )
            visible_id = str(available_cuda_devices[device_index])
    else:
        stripped = raw_cvd.strip()
        if not stripped:
            raise AudioDeviceMappingError("CUDA_VISIBLE_DEVICES is empty; CUDA is masked")
        tokens = [tok.strip() for tok in stripped.split(",")]
        if any(not tok for tok in tokens):
            raise AudioDeviceMappingError(
                f"Malformed CUDA_VISIBLE_DEVICES entry with empty token: {raw_cvd!r}"
            )
        for tok in tokens:
            if tok.lower() in _DISABLED_CUDA_TOKENS:
                raise AudioDeviceMappingError(
                    f"CUDA_VISIBLE_DEVICES disables GPU access ({tok!r} in {raw_cvd!r})"
                )
        if len(set(tokens)) != len(tokens):
            raise AudioDeviceMappingError(f"Duplicate entries in CUDA_VISIBLE_DEVICES: {raw_cvd!r}")
        if device_index >= len(tokens):
            raise AudioDeviceMappingError(
                f"CUDA device_index={device_index} out of range for "
                f"CUDA_VISIBLE_DEVICES={raw_cvd!r} ({len(tokens)} visible device(s))"
            )
        visible_id = tokens[device_index]

    pci_bus_id: str | None = None
    if available_cuda_devices is not None:
        if isinstance(available_cuda_devices, Mapping):
            if visible_id not in available_cuda_devices:
                raise AudioDeviceMappingError(
                    f"Visible CUDA device {visible_id!r} not present in probed devices "
                    f"{sorted(available_cuda_devices.keys())}"
                )
            pci_bus_id = str(available_cuda_devices[visible_id])
        else:
            avail_set = {str(item) for item in available_cuda_devices}
            if visible_id not in avail_set:
                raise AudioDeviceMappingError(
                    f"Visible CUDA device {visible_id!r} not present in probed devices "
                    f"{sorted(avail_set)}"
                )

    if expected_visible_id is not None and visible_id != expected_visible_id:
        raise AudioDeviceMappingError(
            f"Resolved CUDA visible_id {visible_id!r} does not match expected "
            f"{expected_visible_id!r}"
        )
    if expected_pci_bus_id is not None and pci_bus_id != expected_pci_bus_id:
        raise AudioDeviceMappingError(
            f"Resolved CUDA PCI bus ID {pci_bus_id!r} does not match expected "
            f"{expected_pci_bus_id!r}"
        )

    stable_suffix = pci_bus_id if pci_bus_id else visible_id
    return AudioDeviceDescriptor(
        device_type="cuda",
        device_index=device_index,
        visible_device_id=visible_id,
        stable_device_id=f"cuda:{stable_suffix}",
        pci_bus_id=pci_bus_id,
    )


class ResidentModelAllocation(FrozenModel):
    """Static persistent model footprint tracked separately from transient allocator leases."""

    role: AudioWorkloadRole
    model_name: str
    device: AudioDeviceDescriptor
    resident_ram_mib: int = Field(default=0, ge=0)
    resident_vram_mib: int = Field(default=0, ge=0)
    loaded: bool = True

    @model_validator(mode="after")
    def _validate_device_memory(self) -> ResidentModelAllocation:
        if self.device.device_type == "cpu" and self.resident_vram_mib > 0:
            raise ValueError("CPU resident model cannot declare non-zero resident_vram_mib")
        return self


class AudioWorkloadDemand(FrozenModel):
    """Transient per-job compute/scratch demand on an audio pool pair."""

    role: AudioWorkloadRole
    scheduling_class: SchedulingClass
    base_priority: int = Field(ge=0)
    min_scalar_units: int = Field(ge=1)
    desired_scalar_units: int = Field(ge=1)
    default_timeout_sec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> AudioWorkloadDemand:
        if self.desired_scalar_units < self.min_scalar_units:
            raise ValueError("desired_scalar_units must be >= min_scalar_units")
        return self


class AudioDevicePoolConfig(FrozenModel):
    """Per-device audio pool configuration registered on `PriorityResourceAllocator`."""

    device: AudioDeviceDescriptor
    total_memory_mib: int = Field(default=4096, gt=0)
    transient_pool_capacity: int = Field(default=1024, gt=0)
    scalar_unit_name: Literal["mib"] = "mib"
    worker_count: int = Field(default=3, ge=1, le=16)
    perception_reserved_units: int = Field(default=1, ge=0)
    executive_reserved_units: int = Field(default=1, ge=0)
    perception_reserved_scalar: int = Field(default=384, ge=0)
    executive_reserved_scalar: int = Field(default=256, ge=0)
    release_timeout_sec: float = Field(default=5.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_pool_config(self) -> AudioDevicePoolConfig:
        if self.transient_pool_capacity > self.total_memory_mib:
            raise ValueError(
                f"transient_pool_capacity ({self.transient_pool_capacity}) exceeds "
                f"total_memory_mib ({self.total_memory_mib})"
            )
        if self.perception_reserved_units + self.executive_reserved_units > self.worker_count:
            raise ValueError("Sum of unit reserves cannot exceed worker_count")
        if (
            self.perception_reserved_scalar + self.executive_reserved_scalar
            > self.transient_pool_capacity
        ):
            raise ValueError("Sum of scalar reserves cannot exceed transient_pool_capacity")
        return self

    def max_feasible_for_class(self, scheduling_class: SchedulingClass) -> tuple[int, int]:
        """Return `(max_units, max_scalar_mib)` available to `scheduling_class` under reserves."""
        withheld_units = 0
        withheld_scalar = 0
        if SchedulingClass.PERCEPTION < scheduling_class:
            withheld_units += self.perception_reserved_units
            withheld_scalar += self.perception_reserved_scalar
        if SchedulingClass.EXECUTIVE < scheduling_class:
            withheld_units += self.executive_reserved_units
            withheld_scalar += self.executive_reserved_scalar
        return (
            max(0, self.worker_count - withheld_units),
            max(0, self.transient_pool_capacity - withheld_scalar),
        )

    @classmethod
    def from_allocator_config(
        cls,
        device: AudioDeviceDescriptor,
        cfg: AudioAllocatorConfig,
    ) -> AudioDevicePoolConfig:
        return cls(
            device=device,
            total_memory_mib=cfg.total_memory_mib,
            transient_pool_capacity=cfg.transient_pool_capacity,
            scalar_unit_name=cfg.scalar_unit_name,
            worker_count=cfg.worker_count,
            perception_reserved_units=cfg.perception_reserved_units,
            executive_reserved_units=cfg.executive_reserved_units,
            perception_reserved_scalar=cfg.perception_reserved_scalar,
            executive_reserved_scalar=cfg.executive_reserved_scalar,
            release_timeout_sec=cfg.release_timeout_sec,
        )


class AudioPoolAccountingSnapshot(FrozenModel):
    """Diagnostic accounting snapshot for one audio device pool."""

    device_id: str
    device_type: Literal["cpu", "cuda"]
    unit_pool_id: str
    scalar_pool_id: str
    total_memory_mib: int
    resident_memory_mib: int
    transient_capacity: int
    transient_charged: int
    free_device_headroom_mib: int
    unit_states: dict[str, str]
    active_native_jobs: int
    pending_abandoned_releases: int
    quarantined_units: tuple[str, ...]
    submitted_jobs: int
    completed_jobs: int
    cancelled_jobs: int
    timed_out_jobs: int
    late_results_discarded: int
    stale_rejected_jobs: int


class AudioAccountingSnapshot(FrozenModel):
    """Global audio accounting snapshot separating static resident footprints from transient pools."""

    resident_models: tuple[ResidentModelAllocation, ...]
    resident_ram_mib_by_device: dict[str, int]
    resident_vram_mib_by_device: dict[str, int]
    total_resident_ram_mib: int
    total_resident_vram_mib: int
    transient_pools: dict[str, AudioPoolAccountingSnapshot]


# ---------------------------------------------------------------------------
# 2. Bounded Per-Unit Native Executor & Lifecycle Hooks (A-H5)
# ---------------------------------------------------------------------------


@dataclass
class _ActiveNativeJob:
    """In-flight native call bound to one exclusive audio unit and its single-worker executor."""

    job_id: str
    unit_id: str
    role: AudioWorkloadRole
    done_event: threading.Event
    abandoned_event: threading.Event
    loop_done_event: asyncio.Event
    started_fn: bool = False
    abandoned: bool = False
    discard_counted: bool = False
    result: Any = None
    error: BaseException | None = None
    cf_future: concurrent.futures.Future[None] | None = field(default=None, repr=False)


class _NativeWorkerUnit:
    """One discrete audio execution unit backed by a dedicated `ThreadPoolExecutor(max_workers=1)`."""

    def __init__(self, unit_id: str) -> None:
        self.unit_id = unit_id
        self._lock = threading.Lock()
        self._current_job: _ActiveNativeJob | None = None
        safe_prefix = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in unit_id)
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"cat-audio-{safe_prefix}",
        )

    def get_current_job(self) -> _ActiveNativeJob | None:
        with self._lock:
            return self._current_job

    def is_idle(self) -> bool:
        with self._lock:
            return self._current_job is None

    def set_current_job(self, job: _ActiveNativeJob) -> None:
        with self._lock:
            if self._current_job is not None and not self._current_job.done_event.is_set():
                raise AudioAllocatorError(
                    f"Unit {self.unit_id!r} still has active native job {self._current_job.job_id!r}"
                )
            self._current_job = job

    def clear_if_same(self, job: _ActiveNativeJob) -> None:
        with self._lock:
            if self._current_job is job:
                self._current_job = None
            job.done_event.set()


class AudioPoolLifecycleHooks:
    """
    `ResourceLifecycleHooks` implementation confirming native worker thread (or tracked async
    task) completion before releasing an audio unit back to `PriorityResourceAllocator` (A-H5).
    """

    def __init__(
        self,
        *,
        units: Mapping[str, _NativeWorkerUnit],
        backend_id: str,
        allocator: PriorityResourceAllocator,
        is_closed: Callable[[], bool],
    ) -> None:
        self._units = units
        self._backend_id = backend_id
        self._allocator = allocator
        self._is_closed = is_closed

    async def confirm_unit_released(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        """Hold unit in `releasing` (retaining scalar charge) until active work genuinely exits."""
        t0 = time.perf_counter()
        if self._allocator.backend_epoch(self._backend_id) != backend_epoch:
            return True, 0.0
        unit = self._units.get(str(unit_id))
        if unit is None:
            return False, 0.0

        job = unit.get_current_job()
        if job is None:
            return True, (time.perf_counter() - t0) * 1000.0
        if job.done_event.is_set():
            return unit.is_idle(), (time.perf_counter() - t0) * 1000.0

        if timeout_sec <= 0.0:
            return False, (time.perf_counter() - t0) * 1000.0

        try:
            await asyncio.wait_for(job.loop_done_event.wait(), timeout=timeout_sec)
        except TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return (job.done_event.is_set() and unit.is_idle()), elapsed_ms

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return (job.done_event.is_set() and unit.is_idle()), elapsed_ms

    async def evict_cached_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        """Audio pools retain no cross-turn cache; verify native worker thread is genuinely idle."""
        return await self.confirm_unit_released(
            unit_id,
            timeout_sec=timeout_sec,
            backend_epoch=backend_epoch,
        )

    async def probe_quarantined_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
        ambiguous_remote_op: bool,
    ) -> tuple[bool, bool]:
        """Reconcile a quarantined audio unit: recover ONLY once its worker has genuinely exited."""
        _ = ambiguous_remote_op
        if self._is_closed():
            return False, False
        if self._allocator.backend_epoch(self._backend_id) != backend_epoch:
            return False, False
        unit = self._units.get(str(unit_id))
        if unit is None:
            return False, False

        job = unit.get_current_job()
        if job is not None and not job.done_event.is_set() and timeout_sec > 0.0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(job.loop_done_event.wait(), timeout=timeout_sec)

        return (True, True) if unit.is_idle() else (False, False)


# ---------------------------------------------------------------------------
# 3. AudioDevicePool — Dedicated Pool Pair + Native Execution Driver
# ---------------------------------------------------------------------------


class AudioDevicePool:
    """
    Manages one `(unit_pool, coupled_scalar_pool)` pair registered on `PriorityResourceAllocator`
    for a single validated execution device, backed by bounded `ThreadPoolExecutor(max_workers=1)`
    instances per unit.
    """

    def __init__(
        self,
        *,
        allocator: PriorityResourceAllocator,
        config: AudioDevicePoolConfig,
        pool_namespace: str = "audio",
    ) -> None:
        self._allocator = allocator
        self._config = config
        self._device = config.device
        self._closed = False

        dev_id = config.device.stable_device_id
        self.backend_id = f"{pool_namespace}:{dev_id}"
        self.scalar_pool_id = f"{pool_namespace}:{dev_id}:transient_{config.scalar_unit_name}"
        self.unit_pool_id = f"{pool_namespace}:{dev_id}:worker"
        self.unit_ids: tuple[str, ...] = tuple(
            f"{pool_namespace}:{dev_id}:w{idx}" for idx in range(config.worker_count)
        )

        self._units: dict[str, _NativeWorkerUnit] = {
            uid: _NativeWorkerUnit(uid) for uid in self.unit_ids
        }
        self._hooks = AudioPoolLifecycleHooks(
            units=self._units,
            backend_id=self.backend_id,
            allocator=self._allocator,
            is_closed=lambda: self._closed,
        )

        scalar_reserves = tuple(
            r
            for r in (
                ClassReserve(SchedulingClass.PERCEPTION, config.perception_reserved_scalar),
                ClassReserve(SchedulingClass.EXECUTIVE, config.executive_reserved_scalar),
            )
            if r.reserved_units > 0
        )
        unit_reserves = tuple(
            r
            for r in (
                ClassReserve(SchedulingClass.PERCEPTION, config.perception_reserved_units),
                ClassReserve(SchedulingClass.EXECUTIVE, config.executive_reserved_units),
            )
            if r.reserved_units > 0
        )

        try:
            self._allocator.register_scalar_pool(
                ScalarPoolSpec(
                    resource_id=self.scalar_pool_id,
                    capacity=config.transient_pool_capacity,
                    unit_name=config.scalar_unit_name,
                    reserves=scalar_reserves,
                )
            )
            self._allocator.register_unit_pool(
                UnitPoolSpec(
                    resource_id=self.unit_pool_id,
                    unit_ids=self.unit_ids,
                    reserves=unit_reserves,
                    coupled_scalar_pool=self.scalar_pool_id,
                    release_timeout_sec=config.release_timeout_sec,
                    hooks=self._hooks,
                    backend_id=self.backend_id,
                    proven_inplace_peak_bound=False,
                )
            )
        except Exception:
            for unit in self._units.values():
                unit.executor.shutdown(wait=False, cancel_futures=True)
            raise

        self._pending_release_tasks: dict[asyncio.Task[Any], ResourceLease] = {}
        self._submitted_jobs: int = 0
        self._completed_jobs: int = 0
        self._cancelled_jobs: int = 0
        self._timed_out_jobs: int = 0
        self._late_results_discarded: int = 0
        self._stale_rejected_jobs: int = 0

    @property
    def config(self) -> AudioDevicePoolConfig:
        return self._config

    @property
    def device(self) -> AudioDeviceDescriptor:
        return self._device

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def submitted_jobs(self) -> int:
        return self._submitted_jobs

    @property
    def completed_jobs(self) -> int:
        return self._completed_jobs

    @property
    def cancelled_jobs(self) -> int:
        return self._cancelled_jobs

    @property
    def timed_out_jobs(self) -> int:
        return self._timed_out_jobs

    @property
    def late_results_discarded(self) -> int:
        return self._late_results_discarded

    @property
    def stale_rejected_jobs(self) -> int:
        return self._stale_rejected_jobs

    @property
    def pending_abandoned_releases(self) -> int:
        return len(self._pending_release_tasks)

    @property
    def active_native_jobs(self) -> int:
        return sum(1 for u in self._units.values() if u.get_current_job() is not None)

    def _build_request(
        self,
        *,
        demand: AudioWorkloadDemand,
        requester: str,
        timeout_sec: float | None,
        abort_event: asyncio.Event | None,
        is_valid: Callable[[], bool] | None,
        scope_tags: frozenset[str],
        telemetry_persistable: bool,
    ) -> AllocationRequest:
        def _validate_context() -> InterruptionCause | None:
            if self._closed:
                return InterruptionCause.USER_CANCEL
            if is_valid is not None:
                try:
                    if not is_valid():
                        return InterruptionCause.PRIVACY_INVALIDATION
                except Exception:  # noqa: BLE001 - fail closed on validator error
                    return InterruptionCause.PRIVACY_INVALIDATION
            return None

        return AllocationRequest(
            requester=requester,
            scheduling_class=demand.scheduling_class,
            base_priority=demand.base_priority,
            scalar_demands=(
                ScalarDemand(
                    resource_id=self.scalar_pool_id,
                    min_units=demand.min_scalar_units,
                    desired_units=demand.desired_scalar_units,
                ),
            ),
            unit_demands=(UnitDemand(resource_id=self.unit_pool_id, count=1),),
            preempt_policy="non_preemptible",
            allocation_preference="prefer_elastic",
            preempt_lower_priority=False,
            abort_event=abort_event,
            timeout_sec=timeout_sec,
            wipe_on_release=True,
            scope_tags=scope_tags,
            validate_context=_validate_context,
            telemetry_persistable=telemetry_persistable,
            # Audio jobs never yield leases to arbitrary user coroutines; disabling task-ownership
            # tracking prevents false NestedLeaseAcquisitionError if a caller task moves on to a
            # new utterance while a timed-out native thread is still draining in the background.
            track_task_ownership=False,
        )

    def _schedule_release(self, lease: ResourceLease) -> asyncio.Task[Any]:
        """Launch a tracked background task to drive `allocator.release(lease)` to completion."""
        loop = asyncio.get_running_loop()

        async def _do_release() -> None:
            try:
                await self._allocator.release(lease)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Audio allocator lease release failed for %s", lease.lease_id)

        task = loop.create_task(_do_release(), name=f"audio-release:{lease.lease_id[:8]}")
        self._pending_release_tasks[task] = lease
        task.add_done_callback(lambda t: self._pending_release_tasks.pop(t, None))
        return task

    @staticmethod
    async def _wait_event_with_abort(
        done_event: asyncio.Event,
        *,
        timeout_sec: float | None,
        abort_event: asyncio.Event | None,
    ) -> Literal["done", "aborted"]:
        """Await `done_event` racing optional `abort_event` and `timeout_sec` with zero leaked tasks."""
        if abort_event is None:
            if timeout_sec is None:
                await done_event.wait()
            else:
                await asyncio.wait_for(done_event.wait(), timeout=max(0.0, timeout_sec))
            return "done"

        if done_event.is_set():
            return "done"
        if abort_event.is_set():
            return "aborted"

        done_task = asyncio.create_task(done_event.wait())
        abort_task = asyncio.create_task(abort_event.wait())
        try:
            finished, _pending = await asyncio.wait(
                (done_task, abort_task),
                timeout=None if timeout_sec is None else max(0.0, timeout_sec),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not finished:
                raise TimeoutError("Audio native execution timed out")
            if done_task in finished or done_event.is_set():
                return "done"
            return "aborted"
        finally:
            for t in (done_task, abort_task):
                if not t.done():
                    t.cancel()
            for t in (done_task, abort_task):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

    def _check_valid(self, is_valid: Callable[[], bool] | None) -> bool:
        if self._closed:
            return False
        if is_valid is None:
            return True
        try:
            return bool(is_valid())
        except Exception:  # noqa: BLE001 - fail closed
            return False

    async def run_native(
        self,
        *,
        demand: AudioWorkloadDemand,
        fn: Callable[[], T],
        requester: str | None = None,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
        is_valid: Callable[[], bool] | None = None,
        scope_tags: frozenset[str] = frozenset(),
        telemetry_persistable: bool = True,
    ) -> T:
        """
        Acquire an exclusive audio unit + transient scalar budget, execute synchronous native `fn`
        on that unit's dedicated `ThreadPoolExecutor(max_workers=1)`, retain the lease until
        genuine native completion on cancel/timeout, and discard late results on stale generation.
        """
        if self._closed:
            raise AudioAllocatorError(f"AudioDevicePool {self.unit_pool_id!r} is closed")

        eff_timeout = demand.default_timeout_sec if timeout_sec is None else float(timeout_sec)
        if eff_timeout <= 0.0:
            raise ValueError("timeout_sec must be > 0")
        deadline_mono = time.monotonic() + eff_timeout
        req_name = requester or f"audio:{demand.role}"

        if not self._check_valid(is_valid):
            self._stale_rejected_jobs += 1
            raise StaleAudioJobError(f"Audio {demand.role} rejected before admission: stale")

        req = self._build_request(
            demand=demand,
            requester=req_name,
            timeout_sec=eff_timeout,
            abort_event=abort_event,
            is_valid=is_valid,
            scope_tags=scope_tags,
            telemetry_persistable=telemetry_persistable,
        )
        try:
            lease = await self._allocator.acquire(req)
        except TimeoutError:
            self._timed_out_jobs += 1
            raise
        except LeaseAbortedError as exc:
            if not self._check_valid(is_valid):
                self._stale_rejected_jobs += 1
                raise StaleAudioJobError(
                    f"Audio {demand.role} aborted while queued: stale generation"
                ) from exc
            self._cancelled_jobs += 1
            raise

        unit_id = str(lease.assigned_unit(self.unit_pool_id))
        unit = self._units[unit_id]
        loop = asyncio.get_running_loop()
        job: _ActiveNativeJob | None = None
        release_started = False

        try:
            # Re-validate deadline and generation BEFORE dispatching native work.
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0.0:
                self._timed_out_jobs += 1
                raise TimeoutError(f"Audio {demand.role} deadline expired before native dispatch")
            if not self._check_valid(is_valid):
                self._stale_rejected_jobs += 1
                raise StaleAudioJobError(f"Audio {demand.role} became stale before native dispatch")

            try:
                lease.mark_active()
            except LeaseAbortedError as exc:
                if not self._check_valid(is_valid):
                    self._stale_rejected_jobs += 1
                    raise StaleAudioJobError(
                        f"Audio {demand.role} invalidated pre-dispatch"
                    ) from exc
                self._cancelled_jobs += 1
                raise

            job = _ActiveNativeJob(
                job_id=uuid4().hex,
                unit_id=unit_id,
                role=demand.role,
                done_event=threading.Event(),
                abandoned_event=threading.Event(),
                loop_done_event=asyncio.Event(),
            )
            unit.set_current_job(job)
            self._submitted_jobs += 1

            def _on_thread_done(finished_job: _ActiveNativeJob = job) -> None:
                if (
                    finished_job.abandoned
                    and finished_job.started_fn
                    and not finished_job.discard_counted
                ):
                    finished_job.discard_counted = True
                    finished_job.result = None
                    finished_job.error = None
                    self._late_results_discarded += 1
                finished_job.loop_done_event.set()

            def _run_on_worker_thread(active_job: _ActiveNativeJob = job) -> None:
                try:
                    if active_job.abandoned_event.is_set():
                        return
                    active_job.started_fn = True
                    active_job.result = fn()
                except BaseException as exc:  # noqa: BLE001 - capture and re-raise on loop thread
                    active_job.error = exc
                finally:
                    unit.clear_if_same(active_job)
                    try:
                        if not loop.is_closed():
                            loop.call_soon_threadsafe(_on_thread_done)
                    except RuntimeError:
                        pass

            try:
                job.cf_future = unit.executor.submit(_run_on_worker_thread)
            except Exception:
                unit.clear_if_same(job)
                job.loop_done_event.set()
                raise

            wait_outcome = await self._wait_event_with_abort(
                job.loop_done_event,
                timeout_sec=remaining,
                abort_event=abort_event,
            )
            if wait_outcome == "aborted":
                raise LeaseAbortedError(
                    f"Audio {demand.role} aborted during native execution",
                    cause=InterruptionCause.USER_CANCEL,
                )

            # Native call finished cleanly before cancel/timeout: release lease before returning!
            lease.set_release_disposition(aborted=False, wipe_units=True)
            release_task = self._schedule_release(lease)
            release_started = True
            await asyncio.shield(release_task)

            if not self._check_valid(is_valid):
                if not job.discard_counted:
                    job.discard_counted = True
                    job.result = None
                    job.error = None
                    self._late_results_discarded += 1
                raise StaleAudioJobError(
                    f"Audio {demand.role} late result discarded: stale session/generation"
                )

            native_err = job.error
            job.error = None
            native_result: T = job.result
            job.result = None

        except BaseException as exc:
            is_timeout = isinstance(exc, TimeoutError)
            is_cancel_or_abort = isinstance(exc, (asyncio.CancelledError, LeaseAbortedError))
            if job is not None and not release_started and (is_timeout or is_cancel_or_abort):
                if is_timeout:
                    self._timed_out_jobs += 1
                else:
                    self._cancelled_jobs += 1
                job.abandoned = True
                job.abandoned_event.set()
                # If the worker thread has not yet started the job, cancel before execution.
                if job.cf_future is not None and job.cf_future.cancel():
                    unit.clear_if_same(job)
                    job.loop_done_event.set()
                elif job.done_event.is_set() and job.started_fn and not job.discard_counted:
                    # Finished right as cancel/timeout arrived: discard late result immediately.
                    job.discard_counted = True
                    job.result = None
                    job.error = None
                    self._late_results_discarded += 1

            if not release_started:
                t_close = time.perf_counter()
                native_still_running = job is not None and not job.done_event.is_set()
                aborted_flag = is_timeout or is_cancel_or_abort or native_still_running
                lease.set_release_disposition(
                    aborted=aborted_flag,
                    wipe_units=True,
                    client_close_ms=(time.perf_counter() - t_close) * 1000.0,
                )
                release_task = self._schedule_release(lease)
                release_started = True
                if not native_still_running and not isinstance(exc, asyncio.CancelledError):
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.shield(release_task)
            raise

        # Re-raise native errors OUTSIDE the lease-abandonment handler so an internal TimeoutError
        # raised by `fn()` never falsely increments `timed_out_jobs` or `late_results_discarded`.
        if native_err is not None:
            raise native_err

        self._completed_jobs += 1
        return native_result

    async def run_async(
        self,
        *,
        demand: AudioWorkloadDemand,
        coro_factory: Callable[[], Awaitable[T]],
        requester: str | None = None,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
        is_valid: Callable[[], bool] | None = None,
        scope_tags: frozenset[str] = frozenset(),
        telemetry_persistable: bool = True,
    ) -> T:
        """
        Allocator-admitted execution wrapper for **cancellation-safe async / mock** audio engines
        sharing the same `PriorityResourceAllocator` pools, priority bands, reserves, and
        generation-staleness gates.

        Tracks `work_task` completion per unit so `confirm_unit_released` holds the unit in
        `"releasing"` (or quarantines past `release_timeout_sec`) until the cancelled coroutine
        actually exits its `finally` blocks. Note: blocking native models MUST expose a sync entry
        point (`transcribe_sync` / `verify_sync` / `synthesize_sentence_sync`) so they execute via
        `run_native` on the bounded `ThreadPoolExecutor(max_workers=1)`—Python's `asyncio.to_thread`
        detaches its wrapper future on task cancellation and cannot report OS thread exit.
        """
        if self._closed:
            raise AudioAllocatorError(f"AudioDevicePool {self.unit_pool_id!r} is closed")

        eff_timeout = demand.default_timeout_sec if timeout_sec is None else float(timeout_sec)
        if eff_timeout <= 0.0:
            raise ValueError("timeout_sec must be > 0")
        deadline_mono = time.monotonic() + eff_timeout
        req_name = requester or f"audio:{demand.role}"

        if not self._check_valid(is_valid):
            self._stale_rejected_jobs += 1
            raise StaleAudioJobError(f"Audio {demand.role} rejected before admission: stale")

        req = self._build_request(
            demand=demand,
            requester=req_name,
            timeout_sec=eff_timeout,
            abort_event=abort_event,
            is_valid=is_valid,
            scope_tags=scope_tags,
            telemetry_persistable=telemetry_persistable,
        )
        try:
            lease = await self._allocator.acquire(req)
        except TimeoutError:
            self._timed_out_jobs += 1
            raise
        except LeaseAbortedError as exc:
            if not self._check_valid(is_valid):
                self._stale_rejected_jobs += 1
                raise StaleAudioJobError(
                    f"Audio {demand.role} aborted while queued: stale generation"
                ) from exc
            self._cancelled_jobs += 1
            raise

        unit_id = str(lease.assigned_unit(self.unit_pool_id))
        unit = self._units[unit_id]
        job: _ActiveNativeJob | None = None
        work_task: asyncio.Task[T] | None = None
        abort_task: asyncio.Task[bool] | None = None
        release_started = False

        try:
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0.0:
                self._timed_out_jobs += 1
                raise TimeoutError(f"Audio {demand.role} deadline expired before execution")
            if not self._check_valid(is_valid):
                self._stale_rejected_jobs += 1
                raise StaleAudioJobError(f"Audio {demand.role} became stale before execution")

            try:
                lease.mark_active()
            except LeaseAbortedError as exc:
                if not self._check_valid(is_valid):
                    self._stale_rejected_jobs += 1
                    raise StaleAudioJobError(
                        f"Audio {demand.role} invalidated pre-dispatch"
                    ) from exc
                self._cancelled_jobs += 1
                raise

            job = _ActiveNativeJob(
                job_id=uuid4().hex,
                unit_id=unit_id,
                role=demand.role,
                done_event=threading.Event(),
                abandoned_event=threading.Event(),
                loop_done_event=asyncio.Event(),
                started_fn=True,
            )
            unit.set_current_job(job)
            self._submitted_jobs += 1

            work_task = asyncio.create_task(coro_factory())

            def _on_async_done(
                done_task: asyncio.Task[T], active_job: _ActiveNativeJob = job
            ) -> None:
                if not done_task.cancelled():
                    with contextlib.suppress(BaseException):
                        _ = done_task.exception()
                if active_job.abandoned and not active_job.discard_counted:
                    active_job.discard_counted = True
                    if not done_task.cancelled():
                        self._late_results_discarded += 1
                unit.clear_if_same(active_job)
                active_job.loop_done_event.set()

            work_task.add_done_callback(_on_async_done)
            abort_task = (
                asyncio.create_task(abort_event.wait()) if abort_event is not None else None
            )

            try:
                tasks: tuple[asyncio.Task[Any], ...] = (
                    (work_task, abort_task) if abort_task is not None else (work_task,)
                )
                finished, _pending = await asyncio.wait(
                    tasks,
                    timeout=max(0.0, remaining),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not finished:
                    self._timed_out_jobs += 1
                    raise TimeoutError(f"Audio {demand.role} timed out after {eff_timeout}s")
                if abort_task is not None and abort_task in finished and work_task not in finished:
                    self._cancelled_jobs += 1
                    raise LeaseAbortedError(
                        f"Audio {demand.role} aborted during execution",
                        cause=InterruptionCause.USER_CANCEL,
                    )
            finally:
                if abort_task is not None:
                    if not abort_task.done():
                        abort_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await abort_task

            # `work_task` completed before timeout/abort: clear unit tracking before releasing.
            unit.clear_if_same(job)
            job.loop_done_event.set()
            async_err: BaseException | None = None
            async_result: Any = None
            if work_task.cancelled():
                raise asyncio.CancelledError()
            async_err = work_task.exception()
            if async_err is None:
                async_result = work_task.result()

            lease.set_release_disposition(aborted=False, wipe_units=True)
            release_task = self._schedule_release(lease)
            release_started = True
            await asyncio.shield(release_task)

            if not self._check_valid(is_valid):
                if not job.discard_counted:
                    job.discard_counted = True
                    self._late_results_discarded += 1
                raise StaleAudioJobError(
                    f"Audio {demand.role} late result discarded: stale session/generation"
                )

        except BaseException as exc:
            is_cancel_or_abort = isinstance(exc, (asyncio.CancelledError, LeaseAbortedError))
            is_timeout = isinstance(exc, TimeoutError)
            if isinstance(exc, asyncio.CancelledError) and not release_started:
                self._cancelled_jobs += 1
            if job is not None and not release_started:
                job.abandoned = True
                job.abandoned_event.set()
                if work_task is not None and not work_task.done():
                    work_task.cancel()
                elif (
                    work_task is not None
                    and work_task.done()
                    and not work_task.cancelled()
                    and not job.discard_counted
                ):
                    job.discard_counted = True
                    self._late_results_discarded += 1
            if not release_started:
                still_running = job is not None and not job.done_event.is_set()
                aborted_flag = is_cancel_or_abort or is_timeout or still_running
                lease.set_release_disposition(aborted=aborted_flag, wipe_units=True)
                release_task = self._schedule_release(lease)
                release_started = True
                if not still_running and not isinstance(exc, asyncio.CancelledError):
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.shield(release_task)
            raise

        if async_err is not None:
            raise async_err

        self._completed_jobs += 1
        return async_result

    async def reconcile_quarantined_units(self, *, timeout_sec: float = 0.0) -> dict[str, bool]:
        """Probe every quarantined unit in this audio pool via `PriorityResourceAllocator`."""
        snap = self._allocator.snapshot_state()["unit_pools"][self.unit_pool_id]["units"]
        results: dict[str, bool] = {}
        for uid in self.unit_ids:
            if snap.get(str(uid), {}).get("state") == "quarantined":
                results[uid] = await self._allocator.probe_quarantined_unit(
                    self.unit_pool_id,
                    uid,
                    timeout_sec=timeout_sec,
                )
        return results

    async def wait_pending_releases(self, *, timeout_sec: float = 5.0) -> bool:
        """Wait up to `timeout_sec` for all background abandoned-lease releases to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while self._pending_release_tasks:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            tasks = list(self._pending_release_tasks)
            _, pending = await asyncio.wait(tasks, timeout=remaining)
            if pending:
                return False
        return True

    def snapshot_accounting(self, *, resident_memory_mib: int = 0) -> AudioPoolAccountingSnapshot:
        """Return live transient pool metrics combined with external static resident footprint."""
        snap = self._allocator.snapshot_state()
        u_snap = snap["unit_pools"][self.unit_pool_id]["units"]
        s_snap = snap["scalar_pools"][self.scalar_pool_id]
        unit_states = {uid: str(u_snap[str(uid)]["state"]) for uid in self.unit_ids}
        quarantined = tuple(uid for uid, st in unit_states.items() if st == "quarantined")
        transient_cap = int(s_snap["capacity"])
        transient_charged = int(s_snap["total_charged"])
        free_headroom = max(
            0, self._config.total_memory_mib - int(resident_memory_mib) - transient_cap
        )
        return AudioPoolAccountingSnapshot(
            device_id=self._device.stable_device_id,
            device_type=self._device.device_type,
            unit_pool_id=self.unit_pool_id,
            scalar_pool_id=self.scalar_pool_id,
            total_memory_mib=self._config.total_memory_mib,
            resident_memory_mib=int(resident_memory_mib),
            transient_capacity=transient_cap,
            transient_charged=transient_charged,
            free_device_headroom_mib=free_headroom,
            unit_states=unit_states,
            active_native_jobs=self.active_native_jobs,
            pending_abandoned_releases=self.pending_abandoned_releases,
            quarantined_units=quarantined,
            submitted_jobs=self._submitted_jobs,
            completed_jobs=self._completed_jobs,
            cancelled_jobs=self._cancelled_jobs,
            timed_out_jobs=self._timed_out_jobs,
            late_results_discarded=self._late_results_discarded,
            stale_rejected_jobs=self._stale_rejected_jobs,
        )

    async def aclose(self, *, drain_timeout_sec: float = 2.0) -> None:
        """
        Drain in-flight native jobs and release tasks, guarantee every scheduled release enters
        `PriorityResourceAllocator.release` before cancellation (zero orphaned `active` leases),
        and shut down per-unit executors cleanly.
        """
        self._closed = True
        deadline = time.monotonic() + max(0.0, float(drain_timeout_sec))

        # 1. Wait briefly for active native/async jobs to finish before cancelling release tasks.
        active_events = [
            job.loop_done_event
            for u in self._units.values()
            if (job := u.get_current_job()) is not None and not job.done_event.is_set()
        ]
        if active_events:
            remaining = max(0.0, deadline - time.monotonic())
            wait_tasks = [asyncio.create_task(ev.wait()) for ev in active_events]
            try:
                if remaining > 0.0:
                    await asyncio.wait(wait_tasks, timeout=remaining)
            finally:
                for t in wait_tasks:
                    if not t.done():
                        t.cancel()
                for t in wait_tasks:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await t

        # 2. Drain pending release tasks cleanly within drain_timeout_sec.
        remaining = max(0.0, deadline - time.monotonic())
        if self._pending_release_tasks and remaining > 0.0:
            await self.wait_pending_releases(timeout_sec=remaining)

        # Ensure every pending release task has entered `allocator.release(lease)` BEFORE cancelling
        # it so `PriorityResourceAllocator` transitions `active -> releasing -> quarantined`
        # instead of leaving an orphaned `active` lease forever (#1).
        for _ in range(16):
            has_unstarted = any(
                (not task.done()) and (not lease.is_released) and (not lease._releasing)
                for task, lease in list(self._pending_release_tasks.items())
            )
            if not has_unstarted:
                break
            await asyncio.sleep(0)

        pending_tasks = list(self._pending_release_tasks)
        for task in pending_tasks:
            if not task.done():
                task.cancel()
        for task in pending_tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._pending_release_tasks.clear()

        # Belt-and-suspenders: reconcile any lease still active on this pool's units.
        for lease in list(self._allocator.active_leases.values()):
            if self.unit_pool_id in lease.assigned_units and not lease.is_released:
                lease.set_release_disposition(aborted=True, wipe_units=True)
                rel_task = asyncio.create_task(self._allocator.release(lease))
                for _ in range(4):
                    if rel_task.done() or lease._releasing or lease.is_released:
                        break
                    await asyncio.sleep(0)
                if not rel_task.done():
                    rel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await rel_task

        # 3. Shut down per-unit ThreadPoolExecutors: join idle ones cleanly, never hang on wedged ones.
        for unit in self._units.values():
            still_running = not unit.is_idle()
            if still_running:
                logger.warning(
                    "Audio unit %s still has an active job during shutdown; "
                    "detaching executor without blocking",
                    unit.unit_id,
                )
            unit.executor.shutdown(wait=not still_running, cancel_futures=True)


# ---------------------------------------------------------------------------
# 4. Allocator-Backed Engine Wrappers (SttEngine, SpeakerVerifier, TtsEngine)
# ---------------------------------------------------------------------------


class AllocatedSttEngine:
    """`SttEngine` wrapper admitting STT jobs via `AudioDevicePool` (`SchedulingClass.PERCEPTION`)."""

    def __init__(
        self,
        inner: SttEngine,
        *,
        pool: AudioDevicePool,
        demand: AudioWorkloadDemand,
        session_validator: Callable[[UtteranceSession], bool] | None = None,
        abort_event_provider: Callable[[UtteranceSession], asyncio.Event | None] | None = None,
    ) -> None:
        self._inner = inner
        self._pool = pool
        self._demand = demand
        self._session_validator = session_validator
        self._abort_event_provider = abort_event_provider

    @property
    def pool(self) -> AudioDevicePool:
        return self._pool

    @property
    def demand(self) -> AudioWorkloadDemand:
        return self._demand

    async def transcribe(
        self,
        session: UtteranceSession,
        *,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> SttTranscript:
        validator = (
            (lambda: bool(self._session_validator(session)))
            if self._session_validator is not None
            else None
        )
        eff_abort = abort_event
        if eff_abort is None and self._abort_event_provider is not None:
            eff_abort = self._abort_event_provider(session)
        scope_tags = frozenset({f"stream:{session.stream_id}", f"utterance:{session.utterance_id}"})

        sync_fn = getattr(self._inner, "transcribe_sync", None)
        if callable(sync_fn):
            return await self._pool.run_native(
                demand=self._demand,
                fn=lambda: sync_fn(session),
                requester="audio:stt",
                timeout_sec=timeout_sec,
                abort_event=eff_abort,
                is_valid=validator,
                scope_tags=scope_tags,
            )
        return await self._pool.run_async(
            demand=self._demand,
            coro_factory=lambda: self._inner.transcribe(session),
            requester="audio:stt",
            timeout_sec=timeout_sec,
            abort_event=eff_abort,
            is_valid=validator,
            scope_tags=scope_tags,
        )


class AllocatedSpeakerVerifier:
    """
    `SpeakerVerifier` wrapper admitting speaker verification via `AudioDevicePool`
    (`SchedulingClass.WORKER`, lower priority than STT/TTS, failing closed to unknown on timeout).
    """

    def __init__(
        self,
        inner: SpeakerVerifier,
        *,
        pool: AudioDevicePool,
        demand: AudioWorkloadDemand,
        session_validator: Callable[[UtteranceSession], bool] | None = None,
        fail_closed_on_timeout: bool = True,
    ) -> None:
        self._inner = inner
        self._pool = pool
        self._demand = demand
        self._session_validator = session_validator
        self._fail_closed_on_timeout = fail_closed_on_timeout

    @property
    def pool(self) -> AudioDevicePool:
        return self._pool

    @property
    def demand(self) -> AudioWorkloadDemand:
        return self._demand

    @property
    def embedding_model(self) -> str:
        return self._inner.embedding_model

    def extract_embedding(self, pcm16: bytes, *, sample_rate_hz: int = 16000) -> tuple[float, ...]:
        return self._inner.extract_embedding(pcm16, sample_rate_hz=sample_rate_hz)

    async def verify(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
        *,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> SpeakerMatchResult:
        validator = (
            (lambda: bool(self._session_validator(session)))
            if self._session_validator is not None
            else None
        )
        scope_tags = frozenset({f"stream:{session.stream_id}", f"utterance:{session.utterance_id}"})
        tpl_tuple = tuple(templates)

        try:
            sync_fn = getattr(self._inner, "verify_sync", None)
            if callable(sync_fn):
                return await self._pool.run_native(
                    demand=self._demand,
                    fn=lambda: sync_fn(session, tpl_tuple),
                    requester="audio:speaker_id",
                    timeout_sec=timeout_sec,
                    abort_event=abort_event,
                    is_valid=validator,
                    scope_tags=scope_tags,
                )
            return await self._pool.run_async(
                demand=self._demand,
                coro_factory=lambda: self._inner.verify(session, tpl_tuple),
                requester="audio:speaker_id",
                timeout_sec=timeout_sec,
                abort_event=abort_event,
                is_valid=validator,
                scope_tags=scope_tags,
            )
        except TimeoutError:
            # Fail closed on both allocator/execution timeout and internal verifier TimeoutError.
            if not self._fail_closed_on_timeout:
                raise
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                discontinuous=session.discontinuous,
                rejected_reason="speaker_id_timeout",
            )
        except StaleAudioJobError:
            if not self._fail_closed_on_timeout:
                raise
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                discontinuous=session.discontinuous,
                rejected_reason="stale_utterance",
            )


class AllocatedTtsEngine:
    """
    `TtsEngine` wrapper admitting finalized-sentence TTS synthesis via `AudioDevicePool`
    (`SchedulingClass.EXECUTIVE`, priority `18` strictly above `WORKER` aging floor).
    """

    def __init__(
        self,
        inner: TtsEngine,
        *,
        pool: AudioDevicePool,
        demand: AudioWorkloadDemand,
        generation_provider: Callable[[], int] | None = None,
        is_valid: Callable[[], bool] | None = None,
        stream_id: str | None = None,
    ) -> None:
        self._inner = inner
        self._pool = pool
        self._demand = demand
        self._generation_provider = generation_provider
        self._is_valid = is_valid
        self._stream_id = stream_id

    @property
    def pool(self) -> AudioDevicePool:
        return self._pool

    @property
    def demand(self) -> AudioWorkloadDemand:
        return self._demand

    @property
    def sample_rate_hz(self) -> int:
        return self._inner.sample_rate_hz

    async def synthesize_sentence(
        self,
        text: str,
        *,
        voice: str,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
        expected_generation: int | None = None,
    ) -> bytes:
        captured_gen: int | None = expected_generation
        if captured_gen is None and self._generation_provider is not None:
            captured_gen = int(self._generation_provider())

        def _validate_gen() -> bool:
            if self._is_valid is not None and not self._is_valid():
                return False
            if self._generation_provider is not None and captured_gen is not None:
                return int(self._generation_provider()) == captured_gen
            return True

        scope_tags = frozenset({f"stream:{self._stream_id}"}) if self._stream_id else frozenset()

        sync_fn = getattr(self._inner, "synthesize_sentence_sync", None)
        if callable(sync_fn):
            return await self._pool.run_native(
                demand=self._demand,
                fn=lambda: sync_fn(text, voice=voice),
                requester=f"audio:{self._demand.role}",
                timeout_sec=timeout_sec,
                abort_event=abort_event,
                is_valid=_validate_gen,
                scope_tags=scope_tags,
            )
        return await self._pool.run_async(
            demand=self._demand,
            coro_factory=lambda: self._inner.synthesize_sentence(text, voice=voice),
            requester=f"audio:{self._demand.role}",
            timeout_sec=timeout_sec,
            abort_event=abort_event,
            is_valid=_validate_gen,
            scope_tags=scope_tags,
        )


# ---------------------------------------------------------------------------
# 5. AudioResourceManager — Multi-Device Registry & Resident Accounting
# ---------------------------------------------------------------------------


class AudioResourceManager:
    """
    Top-level Milestone A3 coordinator attaching dedicated audio pool pairs to an existing
    `PriorityResourceAllocator`, tracking static resident model footprints separately from
    transient leases, and constructing allocator-backed STT / speaker-ID / TTS wrappers.
    """

    def __init__(
        self,
        *,
        allocator: PriorityResourceAllocator,
        pool_configs: Sequence[AudioDevicePoolConfig],
        audio_config: AudioConfig | None = None,
        role_devices: Mapping[AudioWorkloadRole, AudioDeviceDescriptor] | None = None,
        pool_namespace: str = "audio",
    ) -> None:
        if not pool_configs:
            raise ValueError("AudioResourceManager requires at least one AudioDevicePoolConfig")
        self._allocator = allocator
        self._audio_config = audio_config or AudioConfig()
        self._pools: dict[str, AudioDevicePool] = {}
        try:
            for pcfg in pool_configs:
                dev_id = pcfg.device.stable_device_id
                if dev_id in self._pools:
                    raise ValueError(f"Duplicate AudioDevicePoolConfig for device {dev_id!r}")
                self._pools[dev_id] = AudioDevicePool(
                    allocator=allocator,
                    config=pcfg,
                    pool_namespace=pool_namespace,
                )
            self._default_device_id = pool_configs[0].device.stable_device_id
            self._explicit_role_map: bool = role_devices is not None
            self._role_devices: dict[AudioWorkloadRole, str] = {}
            if role_devices is not None:
                for role, desc in role_devices.items():
                    if desc.stable_device_id not in self._pools:
                        raise ValueError(
                            f"Role {role!r} device {desc.stable_device_id!r} has no registered pool"
                        )
                    self._role_devices[role] = desc.stable_device_id
                self._validate_role_feasibility()
        except Exception:
            for pool in self._pools.values():
                for unit in pool._units.values():
                    unit.executor.shutdown(wait=False, cancel_futures=True)
            raise
        self._resident_models: dict[AudioWorkloadRole, ResidentModelAllocation] = {}

    def _validate_role_feasibility(self) -> None:
        """Fail fast at construction if any mapped role is infeasible under its pool's reserves."""
        for role, dev_id in self._role_devices.items():
            pool = self._pools[dev_id]
            demand = self.default_demand_for(role)
            max_units, max_scalar = pool.config.max_feasible_for_class(demand.scheduling_class)
            if max_units < 1:
                raise ValueError(
                    f"Audio role {role!r} ({demand.scheduling_class.name}) has 0 feasible units "
                    f"on pool {dev_id!r} under higher-class reserves "
                    f"(worker_count={pool.config.worker_count}, "
                    f"perception_reserved={pool.config.perception_reserved_units}, "
                    f"executive_reserved={pool.config.executive_reserved_units})"
                )
            if max_scalar < demand.min_scalar_units:
                raise ValueError(
                    f"Audio role {role!r} ({demand.scheduling_class.name}) demand "
                    f"({demand.min_scalar_units} MiB) exceeds feasible scalar headroom "
                    f"({max_scalar} MiB) on pool {dev_id!r} under higher-class reserves"
                )

    @classmethod
    def from_audio_config(
        cls,
        *,
        allocator: PriorityResourceAllocator,
        audio_config: AudioConfig,
        env: Mapping[str, str] | None = None,
        require_explicit_cuda_mapping: bool = True,
        available_cuda_devices: Sequence[str] | Mapping[str, str] | None = None,
        pool_overrides: Mapping[str, AudioDevicePoolConfig] | None = None,
        pool_namespace: str = "audio",
    ) -> AudioResourceManager:
        """
        Validate per-role device mappings from `AudioConfig` and register one audio pool pair per
        distinct execution device on `allocator`.
        """
        role_descs: dict[AudioWorkloadRole, AudioDeviceDescriptor] = {
            "stt": validate_audio_device_mapping(
                audio_config.stt.device,
                audio_config.stt.device_index,
                env=env,
                require_explicit_cuda_mapping=require_explicit_cuda_mapping,
                available_cuda_devices=available_cuda_devices,
            ),
            "tts": validate_audio_device_mapping(
                audio_config.tts.device,
                audio_config.tts.device_index,
                env=env,
                require_explicit_cuda_mapping=require_explicit_cuda_mapping,
                available_cuda_devices=available_cuda_devices,
            ),
            "tts_fallback": validate_audio_device_mapping(
                audio_config.tts.device,
                audio_config.tts.device_index,
                env=env,
                require_explicit_cuda_mapping=require_explicit_cuda_mapping,
                available_cuda_devices=available_cuda_devices,
            ),
        }
        if audio_config.speaker_id.enabled:
            role_descs["speaker_id"] = validate_audio_device_mapping(
                audio_config.speaker_id.device,
                audio_config.speaker_id.device_index,
                env=env,
                require_explicit_cuda_mapping=require_explicit_cuda_mapping,
                available_cuda_devices=available_cuda_devices,
            )

        overrides = dict(pool_overrides or {})
        unique_cfgs: list[AudioDevicePoolConfig] = []
        seen: set[str] = set()
        for desc in role_descs.values():
            if desc.stable_device_id in seen:
                continue
            seen.add(desc.stable_device_id)
            if desc.stable_device_id in overrides:
                unique_cfgs.append(overrides[desc.stable_device_id])
            else:
                unique_cfgs.append(
                    AudioDevicePoolConfig.from_allocator_config(desc, audio_config.allocator)
                )

        return cls(
            allocator=allocator,
            pool_configs=unique_cfgs,
            audio_config=audio_config,
            role_devices=role_descs,
            pool_namespace=pool_namespace,
        )

    @property
    def allocator(self) -> PriorityResourceAllocator:
        return self._allocator

    @property
    def pools(self) -> dict[str, AudioDevicePool]:
        return dict(self._pools)

    def pool_for_device(self, device: AudioDeviceDescriptor | str) -> AudioDevicePool:
        key = device.stable_device_id if isinstance(device, AudioDeviceDescriptor) else str(device)
        if key not in self._pools:
            raise KeyError(f"No audio pool registered for device {key!r}")
        return self._pools[key]

    def pool_for_role(self, role: AudioWorkloadRole) -> AudioDevicePool:
        if self._explicit_role_map:
            if role not in self._role_devices:
                raise KeyError(
                    f"Audio role {role!r} is disabled or not mapped to any registered device pool"
                )
            return self._pools[self._role_devices[role]]
        dev_id = self._role_devices.get(role, self._default_device_id)
        return self._pools[dev_id]

    def _device_resident_memory_mib(
        self, device_id: str, device_type: Literal["cpu", "cuda"]
    ) -> int:
        total = 0
        for alloc in self._resident_models.values():
            if not alloc.loaded or alloc.device.stable_device_id != device_id:
                continue
            total += alloc.resident_vram_mib if device_type == "cuda" else alloc.resident_ram_mib
        return total

    def register_resident_model(self, allocation: ResidentModelAllocation) -> None:
        """
        Record a static resident audio model footprint separately from transient pool leases.

        Enforces `resident_memory + transient_pool_capacity <= total_memory_mib` on the target
        device so resident weights and transient scratch are disjoint, never double-charged.
        Refuses to silently overwrite an active allocation for the same role on a *different*
        device (call `unregister_resident_model(role)` explicitly when migrating devices).
        """
        dev_id = allocation.device.stable_device_id
        if dev_id not in self._pools:
            raise ValueError(f"Cannot register resident model for unregistered device {dev_id!r}")
        pool = self._pools[dev_id]
        prev = self._resident_models.get(allocation.role)
        if prev is not None and prev.device.stable_device_id != dev_id:
            raise ValueError(
                f"Resident role {allocation.role!r} is already registered on device "
                f"{prev.device.stable_device_id!r}; call unregister_resident_model({allocation.role!r}) "
                f"before registering on {dev_id!r}"
            )
        self._resident_models[allocation.role] = allocation
        resident_mib = self._device_resident_memory_mib(dev_id, allocation.device.device_type)
        transient_reserved = pool.config.transient_pool_capacity
        if resident_mib + transient_reserved > pool.config.total_memory_mib:
            # Roll back cleanly on budget overflow.
            if prev is not None:
                self._resident_models[allocation.role] = prev
            else:
                self._resident_models.pop(allocation.role, None)
            raise ValueError(
                f"Resident model {allocation.model_name!r} on {dev_id!r} exceeds device budget: "
                f"resident={resident_mib} MiB + transient_pool={transient_reserved} MiB > "
                f"total_memory_mib={pool.config.total_memory_mib} MiB"
            )

    def unregister_resident_model(self, role: AudioWorkloadRole) -> ResidentModelAllocation | None:
        return self._resident_models.pop(role, None)

    def default_demand_for(self, role: AudioWorkloadRole) -> AudioWorkloadDemand:
        alloc_cfg = self._audio_config.allocator
        if role == "stt":
            return AudioWorkloadDemand(
                role="stt",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=AUDIO_PRIORITY_STT,
                min_scalar_units=alloc_cfg.stt_transient_mib,
                desired_scalar_units=alloc_cfg.stt_transient_mib,
                default_timeout_sec=self._audio_config.stt.timeout_sec,
            )
        if role == "speaker_id":
            return AudioWorkloadDemand(
                role="speaker_id",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=AUDIO_PRIORITY_SPEAKER_ID,
                min_scalar_units=alloc_cfg.speaker_id_transient_mib,
                desired_scalar_units=alloc_cfg.speaker_id_transient_mib,
                default_timeout_sec=self._audio_config.speaker_id.timeout_sec,
            )
        return AudioWorkloadDemand(
            role=role,
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=AUDIO_PRIORITY_TTS,
            min_scalar_units=alloc_cfg.tts_transient_mib,
            desired_scalar_units=alloc_cfg.tts_transient_mib,
            default_timeout_sec=self._audio_config.tts.timeout_sec,
        )

    def wrap_stt(
        self,
        engine: SttEngine,
        *,
        device: AudioDeviceDescriptor | str | None = None,
        demand: AudioWorkloadDemand | None = None,
        session_validator: Callable[[UtteranceSession], bool] | None = None,
        abort_event_provider: Callable[[UtteranceSession], asyncio.Event | None] | None = None,
        require_native_sync: bool = False,
    ) -> AllocatedSttEngine:
        if require_native_sync and not callable(getattr(engine, "transcribe_sync", None)):
            raise TypeError(
                f"STT engine {type(engine).__name__} must implement `transcribe_sync` when "
                "require_native_sync=True"
            )
        pool = self.pool_for_device(device) if device is not None else self.pool_for_role("stt")
        return AllocatedSttEngine(
            engine,
            pool=pool,
            demand=demand or self.default_demand_for("stt"),
            session_validator=session_validator,
            abort_event_provider=abort_event_provider,
        )

    def wrap_speaker_verifier(
        self,
        verifier: SpeakerVerifier,
        *,
        device: AudioDeviceDescriptor | str | None = None,
        demand: AudioWorkloadDemand | None = None,
        session_validator: Callable[[UtteranceSession], bool] | None = None,
        fail_closed_on_timeout: bool = True,
        require_native_sync: bool = False,
    ) -> AllocatedSpeakerVerifier:
        if require_native_sync and not callable(getattr(verifier, "verify_sync", None)):
            raise TypeError(
                f"SpeakerVerifier {type(verifier).__name__} must implement `verify_sync` when "
                "require_native_sync=True"
            )
        pool = (
            self.pool_for_device(device) if device is not None else self.pool_for_role("speaker_id")
        )
        return AllocatedSpeakerVerifier(
            verifier,
            pool=pool,
            demand=demand or self.default_demand_for("speaker_id"),
            session_validator=session_validator,
            fail_closed_on_timeout=fail_closed_on_timeout,
        )

    def wrap_tts(
        self,
        engine: TtsEngine,
        *,
        role: Literal["tts", "tts_fallback"] = "tts",
        device: AudioDeviceDescriptor | str | None = None,
        demand: AudioWorkloadDemand | None = None,
        generation_provider: Callable[[], int] | None = None,
        is_valid: Callable[[], bool] | None = None,
        stream_id: str | None = None,
        require_native_sync: bool = False,
    ) -> AllocatedTtsEngine:
        if require_native_sync and not callable(getattr(engine, "synthesize_sentence_sync", None)):
            raise TypeError(
                f"TtsEngine {type(engine).__name__} must implement `synthesize_sentence_sync` "
                "when require_native_sync=True"
            )
        pool = self.pool_for_device(device) if device is not None else self.pool_for_role(role)
        return AllocatedTtsEngine(
            engine,
            pool=pool,
            demand=demand or self.default_demand_for(role),
            generation_provider=generation_provider,
            is_valid=is_valid,
            stream_id=stream_id or self._audio_config.stream_id,
        )

    async def reconcile_quarantined_units(
        self, *, timeout_sec: float = 0.0
    ) -> dict[str, dict[str, bool]]:
        out: dict[str, dict[str, bool]] = {}
        for dev_id, pool in self._pools.items():
            res = await pool.reconcile_quarantined_units(timeout_sec=timeout_sec)
            if res:
                out[dev_id] = res
        return out

    async def wait_pending_releases(self, *, timeout_sec: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        all_ok = True
        for pool in self._pools.values():
            rem = max(0.0, deadline - time.monotonic())
            if not await pool.wait_pending_releases(timeout_sec=rem):
                all_ok = False
        return all_ok

    def snapshot_accounting(self) -> AudioAccountingSnapshot:
        ram_by_dev: dict[str, int] = {}
        vram_by_dev: dict[str, int] = {}
        for dev_id in self._pools:
            ram_by_dev[dev_id] = 0
            vram_by_dev[dev_id] = 0
        for alloc in self._resident_models.values():
            if not alloc.loaded:
                continue
            dev_id = alloc.device.stable_device_id
            ram_by_dev[dev_id] = ram_by_dev.get(dev_id, 0) + alloc.resident_ram_mib
            vram_by_dev[dev_id] = vram_by_dev.get(dev_id, 0) + alloc.resident_vram_mib

        pool_snaps: dict[str, AudioPoolAccountingSnapshot] = {}
        for dev_id, pool in self._pools.items():
            res_mib = (
                vram_by_dev.get(dev_id, 0)
                if pool.device.device_type == "cuda"
                else ram_by_dev.get(dev_id, 0)
            )
            pool_snaps[dev_id] = pool.snapshot_accounting(resident_memory_mib=res_mib)

        return AudioAccountingSnapshot(
            resident_models=tuple(self._resident_models.values()),
            resident_ram_mib_by_device=ram_by_dev,
            resident_vram_mib_by_device=vram_by_dev,
            total_resident_ram_mib=sum(ram_by_dev.values()),
            total_resident_vram_mib=sum(vram_by_dev.values()),
            transient_pools=pool_snaps,
        )

    async def aclose(self, *, drain_timeout_sec: float = 2.0) -> None:
        for pool in self._pools.values():
            await pool.aclose(drain_timeout_sec=drain_timeout_sec)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
