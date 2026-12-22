"""Typed YAML configuration loader for cat-ai."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import Field, model_validator

from cat_ai.schemas.common import CapturePolicy, FrozenModel, PermissionTier, ToolRiskTier


class ResourceSchedulerConfig(FrozenModel):
    """Dynamic pooled resource allocator reserves, grace windows, and retry bounds."""

    perception_reserve_tokens: int = Field(default=2560, ge=0)
    executive_reserve_tokens: int = Field(default=5632, ge=0)
    perception_reserved_slots: int = Field(default=1, ge=0)
    executive_reserved_slots: int = Field(default=1, ge=0)
    worker_drain_grace_ms: float = Field(default=250.0, ge=0.0)
    aging_interval_sec: float = Field(default=10.0, gt=0.0)
    max_preempt_retries_per_round: int = Field(default=3, ge=0)


class SpeculativeConfig(FrozenModel):
    """Speculative decoding server launch configuration (e.g., DFlash-2 for Muse-Glimmer)."""

    spec_type: str = Field(min_length=1)
    draft_model_path: str | None = None
    draft_n_max: int = Field(default=15, ge=1)
    draft_gpu_layers: int | Literal["auto", "all"] = 999
    draft_sampling: Literal["greedy", "probabilistic"] | None = "probabilistic"
    draft_cache_type_k: str | None = None
    draft_cache_type_v: str | None = None


class RoleModelConfig(FrozenModel):
    base_url: str
    model: str
    id_slot: int | None = Field(default=None, ge=0)
    preferred_slot: int | None = Field(default=None, ge=0)
    pin_slot: bool = False
    enable_thinking: bool = False
    thinking_budget: int | None = None
    thinking_budgets: dict[str, int] = Field(default_factory=dict)
    max_tokens: int = Field(gt=0)
    max_input_tokens: int | None = None
    min_input_tokens: int = Field(default=1024, ge=128)
    policy_max_input_tokens: int | None = Field(default=None, ge=256)
    temperature: float = Field(ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    reasoning_effort: str | None = None
    top_logprobs: int | None = None
    timeout_sec: float = Field(default=30.0, gt=0.0)

    def sampling_extra_params(self) -> dict[str, Any]:
        """Return optional per-role sampling overrides (omitted when unset for Qwen3 compat)."""
        params: dict[str, Any] = {}
        if self.top_k is not None:
            params["top_k"] = self.top_k
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        return params

    @property
    def effective_preferred_slot(self) -> int | None:
        """Soft affinity hint used when dynamic slot scheduling is active."""
        return self.preferred_slot if self.preferred_slot is not None else self.id_slot

    def effective_pinned_slot(
        self, scheduler_mode: Literal["legacy_pinned", "dynamic_pooled"] = "legacy_pinned"
    ) -> int | None:
        """Return a hard-pinned slot only in `legacy_pinned` mode or when `pin_slot=True`."""
        if scheduler_mode == "legacy_pinned" or self.pin_slot:
            return self.id_slot if self.id_slot is not None else self.preferred_slot
        return None

    def reserved_thinking_tokens(self, complexity: str | None = None) -> int:
        """Return thinking token headroom required for this role (0 if non-thinking)."""
        if not self.enable_thinking:
            return 0
        if complexity is not None and complexity in self.thinking_budgets:
            return max(int(self.thinking_budgets[complexity]), 0)
        if self.thinking_budget is not None:
            return max(int(self.thinking_budget), 0)
        if self.thinking_budgets:
            return max((max(int(v), 0) for v in self.thinking_budgets.values()), default=0)
        return 0

    def effective_input_budget(
        self,
        server: ServerLaunchConfig | None = None,
        *,
        complexity: str | None = None,
        template_overhead_tokens: int = 128,
        dynamic_slot_limit: int | None = None,
    ) -> int | None:
        """
        Compute effective input token budget respecting role policy cap, thinking headroom,
        and authoritative per-slot KV limit (`H1`: unified KV with `kv_unified_per_slot=None`
        uses `min(model_max_ctx, ctx_size)`, never `ctx_size // parallel_slots`).
        """
        thinking = self.reserved_thinking_tokens(complexity)
        limits: list[int] = []
        if self.max_input_tokens is not None:
            limits.append(self.max_input_tokens)
        if self.policy_max_input_tokens is not None:
            limits.append(self.policy_max_input_tokens)
        if dynamic_slot_limit is not None:
            limits.append(
                max(dynamic_slot_limit - self.max_tokens - thinking - template_overhead_tokens, 256)
            )
        if server is not None:
            slot_limit = server.effective_per_slot_limit()
            limits.append(
                max(slot_limit - self.max_tokens - thinking - template_overhead_tokens, 256)
            )
        return min(limits) if limits else None

    def max_total_reservation_tokens(
        self,
        server: ServerLaunchConfig | None = None,
        *,
        complexity: str | None = None,
        template_overhead_tokens: int = 128,
    ) -> int:
        """Compute worst-case total slot KV tokens (prompt + thinking + output + template)."""
        inp = self.effective_input_budget(
            server, complexity=complexity, template_overhead_tokens=template_overhead_tokens
        )
        prompt_cap = inp if inp is not None else 2048
        return (
            prompt_cap
            + self.reserved_thinking_tokens(complexity)
            + self.max_tokens
            + template_overhead_tokens
        )

    def truncate_to_input_budget(
        self,
        text: str,
        *,
        server: ServerLaunchConfig | None = None,
        chars_per_token: float = 2.8,
        complexity: str | None = None,
    ) -> str:
        """Conservatively truncate untrusted/worker input text using 2.8 chars/token heuristic (M8)."""
        budget = self.effective_input_budget(server, complexity=complexity)
        if budget is None:
            return text
        max_chars = max(int(budget * chars_per_token), 128)
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n...[truncated to role input token budget]"


class ServerLaunchConfig(FrozenModel):
    base_url: str
    model_path: str | None = None
    gpu_layers: int = Field(default=99, ge=0)
    ctx_size: int = Field(gt=0)
    parallel_slots: int = Field(ge=1)
    kv_unified: bool = True
    kv_unified_per_slot: int | None = None
    model_max_ctx: int = Field(default=40960, gt=0)
    flash_attn: Literal["on", "off", "auto"] = "on"
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    batch_size: int | None = Field(default=None, ge=1)
    ubatch_size: int | None = Field(default=None, ge=1)
    jinja: bool = False
    reasoning_format: str = "deepseek"
    reasoning_effort: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    speculative: SpeculativeConfig | None = None
    slot_save_path: str | None = None
    cache_ram_mib: int | None = Field(default=0, ge=0)
    context_shift: bool = False
    scheduler_mode: Literal["legacy_pinned", "dynamic_pooled"] = "legacy_pinned"
    scheduler: ResourceSchedulerConfig = Field(default_factory=ResourceSchedulerConfig)
    proven_inplace_peak_bound: bool = False

    def effective_per_slot_limit(self) -> int:
        """
        Authoritative per-slot KV limit (`H1`):
        - `kv_unified=True`: `min(model_max_ctx, kv_unified_per_slot or ctx_size, ctx_size)`.
        - `kv_unified=False`: `min(model_max_ctx, ctx_size // max(parallel_slots, 1))`.
        """
        if self.kv_unified:
            raw = (
                self.kv_unified_per_slot if self.kv_unified_per_slot is not None else self.ctx_size
            )
            return max(min(raw, self.ctx_size, self.model_max_ctx), 1)
        return max(min(self.ctx_size // max(self.parallel_slots, 1), self.model_max_ctx), 1)

    def build_command(
        self,
        model_path: Path | str | None = None,
        *,
        alias: str = "qwen3-30b-a3b",
        gpu_layers: int | None = None,
        draft_model_path: Path | str | None = None,
    ) -> list[str]:
        """Build the exact llama-server CLI argv matching this ServerLaunchConfig."""
        effective_model = model_path if model_path is not None else self.model_path
        if effective_model is None:
            raise ValueError("model_path must be provided or configured on ServerLaunchConfig")
        effective_ngl = gpu_layers if gpu_layers is not None else self.gpu_layers
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8080
        cmd = [
            "llama-server",
            "-m",
            str(effective_model),
            "--alias",
            alias,
            "--host",
            host,
            "--port",
            str(port),
            "--gpu-layers",
            str(effective_ngl),
            "--ctx-size",
            str(self.ctx_size),
            "--parallel",
            str(self.parallel_slots),
            "--flash-attn",
            self.flash_attn,
            "--cache-type-k",
            self.cache_type_k,
            "--cache-type-v",
            self.cache_type_v,
            "--reasoning-format",
            self.reasoning_format,
        ]
        if self.kv_unified:
            cmd.append("--kv-unified")
            if self.kv_unified_per_slot is not None:
                cmd.extend(["--kv-unified-per-slot", str(self.kv_unified_per_slot)])
        else:
            cmd.append("--no-kv-unified")
        if self.cache_ram_mib is not None:
            cmd.extend(["--cache-ram", str(self.cache_ram_mib)])
        if not self.context_shift:
            cmd.append("--no-context-shift")
        if self.jinja:
            cmd.append("--jinja")
        if self.batch_size is not None:
            cmd.extend(["--batch-size", str(self.batch_size)])
        if self.ubatch_size is not None:
            cmd.extend(["--ubatch-size", str(self.ubatch_size)])
        if self.reasoning_effort is not None:
            cmd.extend(["--reasoning-effort", self.reasoning_effort])
        if self.temperature is not None:
            cmd.extend(["--temperature", str(self.temperature)])
        if self.top_k is not None:
            cmd.extend(["--top-k", str(self.top_k)])
        if self.top_p is not None:
            cmd.extend(["--top-p", str(self.top_p)])
        if self.presence_penalty is not None:
            cmd.extend(["--presence-penalty", str(self.presence_penalty)])
        if self.speculative is not None:
            eff_draft = (
                draft_model_path
                if draft_model_path is not None
                else self.speculative.draft_model_path
            )
            if eff_draft is not None:
                cmd.extend(["--model-draft", str(eff_draft)])
            cmd.extend(["--spec-type", self.speculative.spec_type])
            cmd.extend(["--spec-draft-n-max", str(self.speculative.draft_n_max)])
            cmd.extend(["--n-gpu-layers-draft", str(self.speculative.draft_gpu_layers)])
            if self.speculative.draft_sampling is not None:
                cmd.extend(["--spec-draft-sampling", self.speculative.draft_sampling])
            if self.speculative.draft_cache_type_k is not None:
                cmd.extend(["--cache-type-k-draft", self.speculative.draft_cache_type_k])
            if self.speculative.draft_cache_type_v is not None:
                cmd.extend(["--cache-type-v-draft", self.speculative.draft_cache_type_v])
        if self.slot_save_path is not None:
            cmd.extend(["--slot-save-path", self.slot_save_path])
        return cmd


class HardwareProfileConfig(FrozenModel):
    description: str
    note: str | None = None
    server: ServerLaunchConfig | None = None
    roles: dict[str, RoleModelConfig]


class EmbeddingConfig(FrozenModel):
    """CPU-only ONNX / mock embedding provider settings (0.00 GiB GPU VRAM)."""

    model_name: str = "BAAI/bge-small-en-v1.5"
    dimensions: int = Field(default=384, ge=1)
    provider: Literal["fastembed", "mock"] = "fastembed"
    cache_dir: str | None = None
    threads: int = Field(default=2, ge=1)


class ConsolidationConfig(FrozenModel):
    """Preemptible Slot 2 micro-batch sleep consolidation settings."""

    enabled: bool = True
    idle_timeout_sec: float = Field(default=30.0, ge=0.0)
    min_batch_size: int = Field(default=5, ge=1)
    max_batch_size: int = Field(default=10, ge=1)
    poll_interval_sec: float = Field(default=5.0, gt=0.0)
    max_retries_per_batch: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _validate_batch_bounds(self) -> ConsolidationConfig:
        if self.max_batch_size < self.min_batch_size:
            raise ValueError(
                f"max_batch_size ({self.max_batch_size}) must be >= "
                f"min_batch_size ({self.min_batch_size})"
            )
        return self


class WorkerSandboxConfig(FrozenModel):
    """Strict isolation and resource caps for research & coding worker toolsets."""

    allow_live_network: bool = False
    research_max_tokens_per_page: int = Field(default=2000, ge=64, le=8000)
    research_max_ingestion_tokens: int = Field(default=12000, ge=256, le=24000)
    research_request_timeout_sec: float = Field(default=10.0, gt=0.0)
    dev_root_dir: str | None = None
    dev_max_file_bytes: int = Field(default=65536, ge=256)
    dev_max_results: int = Field(default=50, ge=1)

    @model_validator(mode="after")
    def _validate_research_bounds(self) -> WorkerSandboxConfig:
        if self.research_max_ingestion_tokens < self.research_max_tokens_per_page:
            raise ValueError(
                f"research_max_ingestion_tokens ({self.research_max_ingestion_tokens}) must be >= "
                f"research_max_tokens_per_page ({self.research_max_tokens_per_page})"
            )
        return self


class McpServerEntryConfig(FrozenModel):
    transport: Literal["builtin", "stdio", "sse"] = "builtin"
    module: str | None = None
    enabled: bool = True
    max_tokens_per_page: int | None = Field(default=None, ge=64)
    max_ingestion_tokens: int | None = Field(default=None, ge=256)
    allow_live_network: bool | None = None
    read_only: bool | None = None
    max_file_bytes: int | None = Field(default=None, ge=256)
    max_results: int | None = Field(default=None, ge=1)


_EXECUTIVE_FORBIDDEN_TOOLSETS: frozenset[str] = frozenset({"web_research", "dev_tools"})
_WORKER_FORBIDDEN_TOOLSETS: frozenset[str] = frozenset({"home", "personal"})


class McpServersConfig(FrozenModel):
    """Scoped MCP server registry enforcing strict Executive vs. Worker toolset isolation."""

    executive_fixed_toolsets: tuple[str, ...] = ("personal", "home")
    worker_toolsets: dict[Literal["research", "coding"], tuple[str, ...]] = Field(
        default_factory=lambda: {"research": ("web_research",), "coding": ("dev_tools",)}
    )
    worker_sandbox: WorkerSandboxConfig = Field(default_factory=WorkerSandboxConfig)
    servers: dict[str, McpServerEntryConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_isolation(self) -> McpServersConfig:
        exec_set = set(self.executive_fixed_toolsets)
        bad_exec = exec_set & _EXECUTIVE_FORBIDDEN_TOOLSETS
        if bad_exec:
            raise ValueError(
                f"Worker toolsets must never be mounted in executive_fixed_toolsets: {sorted(bad_exec)}"
            )
        all_worker_toolsets: set[str] = set()
        for worker_name, toolsets in self.worker_toolsets.items():
            w_set = set(toolsets)
            bad_worker = w_set & _WORKER_FORBIDDEN_TOOLSETS
            if bad_worker:
                raise ValueError(
                    f"Executive fast toolsets must never be mounted on worker '{worker_name}': "
                    f"{sorted(bad_worker)}"
                )
            all_worker_toolsets.update(w_set)
        overlap = exec_set & all_worker_toolsets
        if overlap:
            raise ValueError(
                f"Toolsets cannot appear in both executive_fixed_toolsets and worker_toolsets: "
                f"{sorted(overlap)}"
            )
        return self

    def is_executive_toolset_enabled(self, toolset: str) -> bool:
        """Return True iff `toolset` is mounted for Executive and not disabled under `servers`."""
        if toolset not in self.executive_fixed_toolsets:
            return False
        entry = self.servers.get(toolset)
        return True if entry is None else entry.enabled

    def enabled_executive_toolsets(self) -> frozenset[str]:
        """Return the set of enabled fast Executive toolsets."""
        return frozenset(
            t for t in self.executive_fixed_toolsets if self.is_executive_toolset_enabled(t)
        )


class ModelsConfig(FrozenModel):
    active_profile: str
    profiles: dict[str, HardwareProfileConfig]
    embeddings: EmbeddingConfig | None = None
    consolidation: ConsolidationConfig | None = None

    @property
    def current_profile(self) -> HardwareProfileConfig:
        return self.profiles[self.active_profile]


class Stage0ShortcutsConfig(FrozenModel):
    latch_window_sec: int = Field(default=45, ge=1)
    speech_stop_phrases: tuple[str, ...]
    singular_cancel_phrases: tuple[str, ...]
    plural_cancel_phrases: tuple[str, ...]
    confirmation_allowlist: tuple[str, ...]


class Stage1ThresholdsConfig(FrozenModel):
    engage_min_prob: float = Field(ge=0.0, le=1.0)
    note_min_prob: float = Field(ge=0.0, le=1.0)
    min_candidate_mass: float = Field(default=0.50, ge=0.0, le=1.0)
    proactive_cooldown_sec: int = Field(ge=0)


class Stage1MicroGateConfig(FrozenModel):
    labels: dict[Literal["silent", "note", "engage"], str]
    provisional_thresholds: Stage1ThresholdsConfig
    profile_thresholds: dict[str, Stage1ThresholdsConfig] = Field(default_factory=dict)
    adjacency_window_turns: int = Field(default=8, ge=1)
    max_watch_items: int = Field(default=12, ge=1)

    def thresholds_for_profile(self, profile_name: str | None) -> Stage1ThresholdsConfig:
        """Return calibrated thresholds for `profile_name` when present, else default provisional."""
        if profile_name and profile_name in self.profile_thresholds:
            return self.profile_thresholds[profile_name]
        return self.provisional_thresholds


class AudioVadConfig(FrozenModel):
    """CPU Silero VAD & endpointing settings (A-H1, A-H2)."""

    speech_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    barge_in_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    barge_in_min_speech_ms: int = Field(default=250, ge=32)
    end_of_speech_silence_ms: int = Field(default=650, ge=100)
    pre_roll_ms: int = Field(default=320, ge=0, le=2000)
    max_utterance_sec: float = Field(default=30.0, gt=0.0, le=120.0)
    quiet_period_sec: float = Field(default=20.0, ge=1.0)


class AudioSttConfig(FrozenModel):
    """Local STT engine settings (CPU-first default, optional CUDA in A4+)."""

    engine: Literal["faster_whisper", "mock"] = "faster_whisper"
    model: str = "large-v3-turbo"
    device: Literal["cpu", "cuda"] = "cpu"
    device_index: int = Field(default=0, ge=0)
    compute_type: str = "int8"
    language: str | None = "en"
    timeout_sec: float = Field(default=15.0, gt=0.0)


class AudioSpeakerIdConfig(FrozenModel):
    """Attribution-only local speaker verification settings with hard `< 0.90` ceiling (A-C1)."""

    enabled: bool = True
    device: Literal["cpu", "cuda"] = "cpu"
    device_index: int = Field(default=0, ge=0)
    match_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    min_margin: float = Field(default=0.08, ge=0.0, le=1.0)
    min_audio_ms: int = Field(default=800, ge=100)
    max_confidence_cap: float = Field(default=0.85, gt=0.0, lt=0.90)
    timeout_sec: float = Field(default=5.0, gt=0.0)


class AudioTtsConfig(FrozenModel):
    """Finalized-speech local TTS settings (Kokoro CPU default + Piper fallback)."""

    engine: Literal["kokoro", "piper", "mock"] = "kokoro"
    fallback_engine: Literal["piper", "mock", "none"] = "piper"
    voice: str = "af_heart"
    device: Literal["cpu", "cuda"] = "cpu"
    device_index: int = Field(default=0, ge=0)
    sample_rate_hz: int = Field(default=24000, ge=8000, le=48000)
    max_queued_sentences: int = Field(default=16, ge=1, le=64)
    timeout_sec: float = Field(default=15.0, gt=0.0)


class AudioAecConfig(FrozenModel):
    """Echo control gate (A-H3: fail closed to half-duplex/PTT unless AEC is verified)."""

    mode: Literal["auto", "full_duplex_verified", "half_duplex", "push_to_talk"] = "auto"
    require_verified_aec_for_duplex: bool = True
    min_echo_rejection_db: float = Field(default=12.0, ge=0.0)


class AudioRoomPolicyConfig(FrozenModel):
    """Fail-closed physical room privacy and finalized-speech policy (A-C2, A-C4)."""

    physical_audience_unverified: bool = True
    default_capture_policy: CapturePolicy = CapturePolicy.NO_STORE
    allow_ambient_persistence: bool = False
    finalized_speech_only: bool = True


class AudioAllocatorConfig(FrozenModel):
    """
    Bounded transient audio pool & reserve settings registered on `PriorityResourceAllocator`
    (Phase 3.3 Milestone A3, A-H5).

    Tracks transient scratch/compute capacity strictly separate from static resident model
    footprints so resident weights are never double-charged as KV or transient scratch.
    """

    worker_count: int = Field(default=3, ge=1, le=16)
    total_memory_mib: int = Field(default=4096, gt=0)
    transient_pool_capacity: int = Field(default=1024, gt=0)
    scalar_unit_name: Literal["mib"] = "mib"
    release_timeout_sec: float = Field(default=5.0, gt=0.0)
    perception_reserved_units: int = Field(default=1, ge=0)
    executive_reserved_units: int = Field(default=1, ge=0)
    perception_reserved_scalar: int = Field(default=384, ge=0)
    executive_reserved_scalar: int = Field(default=256, ge=0)
    stt_transient_mib: int = Field(default=256, ge=1)
    speaker_id_transient_mib: int = Field(default=64, ge=1)
    tts_transient_mib: int = Field(default=128, ge=1)

    @model_validator(mode="after")
    def _validate_budget_invariants(self) -> AudioAllocatorConfig:
        if self.transient_pool_capacity > self.total_memory_mib:
            raise ValueError(
                f"transient_pool_capacity ({self.transient_pool_capacity}) cannot exceed "
                f"total_memory_mib ({self.total_memory_mib})"
            )
        if self.perception_reserved_units + self.executive_reserved_units > self.worker_count:
            raise ValueError(
                "perception_reserved_units + executive_reserved_units cannot exceed worker_count"
            )
        if (
            self.perception_reserved_scalar + self.executive_reserved_scalar
            > self.transient_pool_capacity
        ):
            raise ValueError(
                "perception_reserved_scalar + executive_reserved_scalar cannot exceed "
                "transient_pool_capacity"
            )
        for label, demand in (
            ("stt_transient_mib", self.stt_transient_mib),
            ("speaker_id_transient_mib", self.speaker_id_transient_mib),
            ("tts_transient_mib", self.tts_transient_mib),
        ):
            if demand > self.transient_pool_capacity:
                raise ValueError(
                    f"{label} ({demand}) cannot exceed transient_pool_capacity "
                    f"({self.transient_pool_capacity})"
                )
        return self


class AudioConfig(FrozenModel):
    """Local audio pipeline configuration (`config/audio.yaml`, disabled by default)."""

    enabled: bool = False
    stream_id: str = "room:living_room"
    route_id: str = "local_room_audio"
    sample_rate_hz: int = Field(default=16000, ge=8000, le=48000)
    frame_ms: int = Field(default=32, ge=10, le=100)
    vad: AudioVadConfig = Field(default_factory=AudioVadConfig)
    stt: AudioSttConfig = Field(default_factory=AudioSttConfig)
    speaker_id: AudioSpeakerIdConfig = Field(default_factory=AudioSpeakerIdConfig)
    tts: AudioTtsConfig = Field(default_factory=AudioTtsConfig)
    aec: AudioAecConfig = Field(default_factory=AudioAecConfig)
    room_policy: AudioRoomPolicyConfig = Field(default_factory=AudioRoomPolicyConfig)
    allocator: AudioAllocatorConfig = Field(default_factory=AudioAllocatorConfig)

    @model_validator(mode="after")
    def _validate_allocator_role_feasibility(self) -> AudioConfig:
        """Fail fast if enabled roles sharing a pool have zero feasible capacity under reserves."""
        alloc = self.allocator
        # TTS (EXECUTIVE) must fit under PERCEPTION reserves on its device pool.
        if alloc.worker_count - alloc.perception_reserved_units < 1:
            raise ValueError(
                f"TTS (EXECUTIVE) requires at least 1 unit outside perception_reserved_units "
                f"(worker_count={alloc.worker_count}, "
                f"perception_reserved_units={alloc.perception_reserved_units})"
            )
        if (
            alloc.transient_pool_capacity - alloc.perception_reserved_scalar
            < alloc.tts_transient_mib
        ):
            raise ValueError(
                f"TTS demand ({alloc.tts_transient_mib} MiB) exceeds unreserved scalar capacity "
                f"after perception_reserved_scalar ({alloc.perception_reserved_scalar} MiB)"
            )
        # Speaker verification (WORKER) must fit under PERCEPTION + EXECUTIVE reserves when enabled.
        if self.speaker_id.enabled:
            worker_units = (
                alloc.worker_count
                - alloc.perception_reserved_units
                - alloc.executive_reserved_units
            )
            if worker_units < 1:
                raise ValueError(
                    f"Speaker verification (WORKER) requires at least 1 unit outside "
                    f"perception+executive reserves (worker_count={alloc.worker_count}, "
                    f"reserved={alloc.perception_reserved_units + alloc.executive_reserved_units})"
                )
            worker_scalar = (
                alloc.transient_pool_capacity
                - alloc.perception_reserved_scalar
                - alloc.executive_reserved_scalar
            )
            if worker_scalar < alloc.speaker_id_transient_mib:
                raise ValueError(
                    f"Speaker verification demand ({alloc.speaker_id_transient_mib} MiB) exceeds "
                    f"unreserved scalar capacity ({worker_scalar} MiB) after reserves"
                )
        return self


class SalienceConfig(FrozenModel):
    assistant_names: tuple[str, ...]
    spoken_assistant_names: tuple[str, ...] = (
        "hey cat",
        "okay cat",
        "ok cat",
        "cat ai",
        "cat-ai",
    )
    stage0_shortcuts: Stage0ShortcutsConfig
    stage1_micro_gate: Stage1MicroGateConfig


class BootstrapPersonConfig(FrozenModel):
    display_name: str
    permission_tier: PermissionTier
    aliases: tuple[str, ...] = ()


class ConfirmationTimingConfig(FrozenModel):
    default_ttl_sec: int = Field(default=120, ge=10)
    high_risk_ttl_sec: int = Field(default=60, ge=10)


class ResourceAclRule(FrozenModel):
    read: PermissionTier = PermissionTier.GUEST
    write: PermissionTier = PermissionTier.HOUSEHOLD
    owner_scoped: bool = False


class SecurityConfig(FrozenModel):
    default_capture_policy: dict[str, CapturePolicy]
    retention_days: dict[PermissionTier, int | None]
    ltm_retention_days: dict[PermissionTier, int | None] = Field(
        default_factory=lambda: {
            PermissionTier.OWNER: None,
            PermissionTier.HOUSEHOLD: 365,
            PermissionTier.GUEST: 7,
            PermissionTier.UNTRUSTED: 1,
        }
    )
    household_ltm_indefinite_opt_in: bool = False
    safe_stub_tool_allowlist: tuple[str, ...] = (
        "home.set_thermostat",
        "home.toggle_light",
        "home.unlock_door",
        "home.disarm_alarm",
        "personal.create_reminder",
        "personal.delete_reminder",
    )
    safe_stub_verified_resources: tuple[str, ...] = (
        "home.thermostat:living_room",
        "home.thermostat:bedroom",
        "home.thermostat:kitchen",
        "home.light:living_room",
        "home.light:bedroom",
        "home.light:kitchen",
        "home.light:porch",
        "home.lock:front",
        "home.lock:back",
        "home.alarm:main",
    )
    safe_stub_resource_prefixes: tuple[str, ...] = (
        "home.thermostat:",
        "home.light:",
        "home.lock:",
        "home.alarm:",
    )
    confirmation: ConfirmationTimingConfig
    identity_confidence_floors: dict[ToolRiskTier, float]
    tool_risk_tiers: dict[str, ToolRiskTier]
    resource_acls: dict[str, ResourceAclRule] = Field(default_factory=dict)
    bootstrap_persons: dict[str, BootstrapPersonConfig] = Field(default_factory=dict)

    def effective_ltm_retention_days(self, tier: PermissionTier) -> int | None:
        """Return authorized LTM retention days for `tier` (respecting household opt-in; guest/untrusted capped)."""
        if tier == PermissionTier.OWNER:
            return self.ltm_retention_days.get(PermissionTier.OWNER, None)
        if tier == PermissionTier.HOUSEHOLD:
            if self.household_ltm_indefinite_opt_in:
                return None
            return self.ltm_retention_days.get(PermissionTier.HOUSEHOLD, 365)
        # Guest & untrusted NEVER exceed their raw retention cap by default
        raw_cap = self.retention_days.get(tier, 7 if tier == PermissionTier.GUEST else 1)
        ltm_cap = self.ltm_retention_days.get(tier, raw_cap)
        if raw_cap is None:
            return ltm_cap
        if ltm_cap is None:
            return raw_cap
        return min(raw_cap, ltm_cap)


class AppConfig(FrozenModel):
    models: ModelsConfig
    salience: SalienceConfig
    security: SecurityConfig
    mcp_servers: McpServersConfig = Field(default_factory=McpServersConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    consolidation: ConsolidationConfig = Field(default_factory=ConsolidationConfig)
    worker_sandbox: WorkerSandboxConfig = Field(default_factory=WorkerSandboxConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return data


def _load_optional_yaml(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _load_yaml(path)


def load_config(
    config_dir: Path | str = "config",
    *,
    profile_override: str | None = None,
) -> AppConfig:
    """
    Load and validate all YAML configs from `config_dir` (with safe Phase 2 defaults).

    `profile_override` (or the `CAT_AI_PROFILE` env var when unset) selects an alternate profile
    from `models.yaml` and automatically resolves matching `salience.yaml` `profile_thresholds`.
    """
    base = Path(config_dir)
    models_raw = dict(_load_yaml(base / "models.yaml"))
    worker_sandbox_from_models = models_raw.pop("worker_sandbox", None)
    selected_profile = profile_override or os.environ.get("CAT_AI_PROFILE") or None
    if selected_profile is not None:
        profiles_map = models_raw.get("profiles") or {}
        if selected_profile not in profiles_map:
            raise ValueError(
                f"Unknown profile {selected_profile!r}; available profiles: "
                f"{sorted(profiles_map.keys())}"
            )
        models_raw["active_profile"] = selected_profile
    models_cfg = ModelsConfig.model_validate(models_raw)
    salience_cfg = SalienceConfig.model_validate(_load_yaml(base / "salience.yaml"))
    profile_thr = salience_cfg.stage1_micro_gate.thresholds_for_profile(models_cfg.active_profile)
    if profile_thr != salience_cfg.stage1_micro_gate.provisional_thresholds:
        salience_cfg = salience_cfg.model_copy(
            update={
                "stage1_micro_gate": salience_cfg.stage1_micro_gate.model_copy(
                    update={"provisional_thresholds": profile_thr}
                )
            }
        )
    security_cfg = SecurityConfig.model_validate(_load_yaml(base / "security.yaml"))

    mcp_raw = _load_optional_yaml(base / "mcp_servers.yaml")
    mcp_cfg = (
        McpServersConfig.model_validate(mcp_raw) if mcp_raw is not None else McpServersConfig()
    )

    embeddings_raw = _load_optional_yaml(base / "embeddings.yaml")
    if embeddings_raw is not None:
        embeddings_cfg = EmbeddingConfig.model_validate(embeddings_raw)
    elif models_cfg.embeddings is not None:
        embeddings_cfg = models_cfg.embeddings
    else:
        embeddings_cfg = EmbeddingConfig()

    consolidation_raw = _load_optional_yaml(base / "consolidation.yaml")
    if consolidation_raw is not None:
        consolidation_cfg = ConsolidationConfig.model_validate(consolidation_raw)
    elif models_cfg.consolidation is not None:
        consolidation_cfg = models_cfg.consolidation
    else:
        consolidation_cfg = ConsolidationConfig()

    worker_sandbox_raw = _load_optional_yaml(base / "worker_sandbox.yaml")
    if worker_sandbox_raw is not None:
        worker_sandbox_cfg = WorkerSandboxConfig.model_validate(worker_sandbox_raw)
    elif mcp_raw is not None and "worker_sandbox" in mcp_raw:
        worker_sandbox_cfg = mcp_cfg.worker_sandbox
    elif worker_sandbox_from_models is not None:
        worker_sandbox_cfg = WorkerSandboxConfig.model_validate(worker_sandbox_from_models)
    else:
        worker_sandbox_cfg = mcp_cfg.worker_sandbox

    audio_raw = _load_optional_yaml(base / "audio.yaml")
    audio_cfg = AudioConfig.model_validate(audio_raw) if audio_raw is not None else AudioConfig()

    return AppConfig(
        models=models_cfg,
        salience=salience_cfg,
        security=security_cfg,
        mcp_servers=mcp_cfg,
        embeddings=embeddings_cfg,
        consolidation=consolidation_cfg,
        worker_sandbox=worker_sandbox_cfg,
        audio=audio_cfg,
    )
