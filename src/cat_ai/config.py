"""Typed YAML configuration loader for cat-ai."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import Field, model_validator

from cat_ai.schemas.common import CapturePolicy, FrozenModel, PermissionTier, ToolRiskTier


class RoleModelConfig(FrozenModel):
    base_url: str
    model: str
    id_slot: int = Field(ge=0)
    enable_thinking: bool = False
    thinking_budget: int | None = None
    thinking_budgets: dict[str, int] = Field(default_factory=dict)
    max_tokens: int = Field(gt=0)
    max_input_tokens: int | None = None
    temperature: float = Field(ge=0.0, le=2.0)
    top_logprobs: int | None = None
    timeout_sec: float = Field(default=30.0, gt=0.0)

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
    ) -> int | None:
        """Compute effective input token budget respecting role cap, thinking headroom, and slot cap."""
        thinking = self.reserved_thinking_tokens(complexity)
        limits: list[int] = []
        if self.max_input_tokens is not None:
            limits.append(self.max_input_tokens)
        if server is not None:
            slot_limit = (
                server.kv_unified_per_slot
                if server.kv_unified and server.kv_unified_per_slot is not None
                else server.ctx_size // max(server.parallel_slots, 1)
            )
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
    ctx_size: int = Field(gt=0)
    parallel_slots: int = Field(ge=1)
    kv_unified: bool = True
    kv_unified_per_slot: int | None = None
    flash_attn: Literal["on", "off", "auto"] = "on"
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    reasoning_format: str = "deepseek"
    slot_save_path: str | None = None

    def build_command(
        self,
        model_path: Path | str,
        *,
        alias: str = "qwen3-30b-a3b",
        gpu_layers: int = 99,
    ) -> list[str]:
        """Build the exact llama-server CLI argv matching this ServerLaunchConfig."""
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8080
        cmd = [
            "llama-server",
            "-m",
            str(model_path),
            "--alias",
            alias,
            "--host",
            host,
            "--port",
            str(port),
            "--gpu-layers",
            str(gpu_layers),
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
    adjacency_window_turns: int = Field(default=8, ge=1)
    max_watch_items: int = Field(default=12, ge=1)


class SalienceConfig(FrozenModel):
    assistant_names: tuple[str, ...]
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


def load_config(config_dir: Path | str = "config") -> AppConfig:
    """Load and validate all YAML configs from config_dir (with safe Phase 2 defaults)."""
    base = Path(config_dir)
    models_raw = dict(_load_yaml(base / "models.yaml"))
    worker_sandbox_from_models = models_raw.pop("worker_sandbox", None)
    models_cfg = ModelsConfig.model_validate(models_raw)
    salience_cfg = SalienceConfig.model_validate(_load_yaml(base / "salience.yaml"))
    security_cfg = SecurityConfig.model_validate(_load_yaml(base / "security.yaml"))

    mcp_raw = _load_optional_yaml(base / "mcp_servers.yaml")
    mcp_cfg = McpServersConfig.model_validate(mcp_raw) if mcp_raw is not None else McpServersConfig()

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

    return AppConfig(
        models=models_cfg,
        salience=salience_cfg,
        security=security_cfg,
        mcp_servers=mcp_cfg,
        embeddings=embeddings_cfg,
        consolidation=consolidation_cfg,
        worker_sandbox=worker_sandbox_cfg,
    )
