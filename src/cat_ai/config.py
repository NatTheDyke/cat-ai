"""Typed YAML configuration loader for cat-ai."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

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


class SecurityConfig(FrozenModel):
    default_capture_policy: dict[str, CapturePolicy]
    retention_days: dict[PermissionTier, int | None]
    confirmation: ConfirmationTimingConfig
    identity_confidence_floors: dict[ToolRiskTier, float]
    tool_risk_tiers: dict[str, ToolRiskTier]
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
