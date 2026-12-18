"""Typed YAML configuration loader for cat-ai."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import Field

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

    def effective_input_budget(self, server: ServerLaunchConfig | None = None) -> int | None:
        """Compute effective input token budget respecting both role cap and server per-slot cap."""
        limits: list[int] = []
        if self.max_input_tokens is not None:
            limits.append(self.max_input_tokens)
        if server is not None:
            slot_limit = (
                server.kv_unified_per_slot
                if server.kv_unified and server.kv_unified_per_slot is not None
                else server.ctx_size // max(server.parallel_slots, 1)
            )
            limits.append(max(slot_limit - self.max_tokens, 256))
        return min(limits) if limits else None

    def truncate_to_input_budget(
        self,
        text: str,
        *,
        server: ServerLaunchConfig | None = None,
        chars_per_token: float = 3.5,
    ) -> str:
        """Conservatively truncate untrusted/worker input text to stay inside max_input_tokens."""
        budget = self.effective_input_budget(server)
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


class ModelsConfig(FrozenModel):
    active_profile: str
    profiles: dict[str, HardwareProfileConfig]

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
    confirmation: ConfirmationTimingConfig
    identity_confidence_floors: dict[ToolRiskTier, float]
    tool_risk_tiers: dict[str, ToolRiskTier]
    resource_acls: dict[str, ResourceAclRule] = Field(default_factory=dict)
    bootstrap_persons: dict[str, BootstrapPersonConfig] = Field(default_factory=dict)


class AppConfig(FrozenModel):
    models: ModelsConfig
    salience: SalienceConfig
    security: SecurityConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return data


def load_config(config_dir: Path | str = "config") -> AppConfig:
    """Load and validate all YAML configs from config_dir."""
    base = Path(config_dir)
    return AppConfig(
        models=ModelsConfig.model_validate(_load_yaml(base / "models.yaml")),
        salience=SalienceConfig.model_validate(_load_yaml(base / "salience.yaml")),
        security=SecurityConfig.model_validate(_load_yaml(base / "security.yaml")),
    )
