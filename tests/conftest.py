"""Shared pytest fixtures for cat-ai.

`config/mcp_servers.yaml` disables `virtual_home` (`home`) in default runtime
until live Home Assistant MCP is configured. Automated Phase 1/2 security,
policy, confirmation, and reconciliation tests keep `virtual_home` enabled
here without injecting any test hooks into `src/cat_ai/`.

Tests verifying unmodified runtime defaults opt out via
`@pytest.mark.runtime_default_config`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

import cat_ai.config as config_mod

_REPO_MCP_SERVERS_YAML = Path(__file__).resolve().parent.parent / "config" / "mcp_servers.yaml"


@pytest.fixture(autouse=True)
def _enable_virtual_home_in_tests(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "runtime_default_config" in request.keywords:
        return

    orig_load_optional_yaml = config_mod._load_optional_yaml

    def _patched_load_optional_yaml(path: Path) -> dict[str, Any] | None:
        raw = orig_load_optional_yaml(path)
        if raw is None:
            return None
        try:
            is_repo_mcp = path.resolve() == _REPO_MCP_SERVERS_YAML
        except OSError:
            is_repo_mcp = False
        if not is_repo_mcp:
            return raw
        patched = copy.deepcopy(raw)
        exec_toolsets = list(patched.get("executive_fixed_toolsets") or ())
        if "home" not in exec_toolsets:
            exec_toolsets.append("home")
        patched["executive_fixed_toolsets"] = exec_toolsets
        servers = patched.get("servers")
        if isinstance(servers, dict) and isinstance(servers.get("home"), dict):
            servers["home"]["enabled"] = True
        return patched

    monkeypatch.setattr(config_mod, "_load_optional_yaml", _patched_load_optional_yaml)
