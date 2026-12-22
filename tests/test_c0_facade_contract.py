"""
C0 facade contract (docs/phase2_runtime_refactor_plan.md §3.2, C0, C6, §7 "Structural contracts").

Pins the `CognitiveEngine` construction signature, public methods, public component
attributes, shared-instance wiring, and the private members existing tests reach into.
The C5-C11 extraction commits must keep these green. Changing a pinned entry is an API
decision: update this file in the same commit and say so in the commit message.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import httpx
import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient

pytestmark = pytest.mark.asyncio

EXPECTED_INIT_PARAMS: tuple[tuple[str, object], ...] = (
    ("db_path", inspect.Parameter.empty),
    ("config", None),
    ("config_dir", "config"),
    ("llama_client", None),
    ("output_sinks", ()),
    ("stream_sinks", ()),
    ("slot_release_checker", None),
    ("use_monotonic_latch", True),
    ("embedder", None),
    ("memory_merger", None),
    ("research_toolset", None),
    ("coding_toolset", None),
    ("web_research_toolset", None),
    ("dev_tools_toolset", None),
    ("workers", None),
    ("consolidator", None),
    ("enable_background_consolidation", None),
)

# name -> (is_coroutine, parameter names excluding self)
EXPECTED_PUBLIC_METHODS: dict[str, tuple[bool, tuple[str, ...]]] = {
    "start": (True, ()),
    "close": (True, ()),
    "__aenter__": (True, ()),
    "__aexit__": (True, ("_",)),
    "wait_idle": (True, ()),
    "submit_percept": (True, ("percept",)),
    "handle_percept": (True, ("percept",)),
    "configure_stream": (
        False,
        (
            "stream_id",
            "audience_mode",
            "known_audience_ids",
            "capture_policy",
            "physical_audience_unverified",
        ),
    ),
    "update_stream_config": (
        True,
        (
            "stream_id",
            "audience_mode",
            "known_audience_ids",
            "capture_policy",
            "physical_audience_unverified",
        ),
    ),
    "resume_stream_playback": (True, ("stream_id",)),
    "forget_last_in_stream": (True, ("stream_id", "count")),
    "register_output_sink": (False, ("sink",)),
    "register_text_sink": (False, ("sink",)),
    "register_stream_sink": (False, ("sink", "on_end")),
}

# Public component attributes (tests use these ~770 times) -> class name at baseline.
EXPECTED_PUBLIC_ATTRS: dict[str, str] = {
    "actions": "ActionLedger",
    "agenda": "AttentionAgendaManager",
    "bus": "EventBus",
    "client": "LlamaServerClient",
    "coding_toolset": "DevReadonlyToolset",
    "coding_worker": "CodingWorker",
    "config": "AppConfig",
    "consolidator": "ConsolidationDaemon",
    "dev_tools_toolset": "DevReadonlyToolset",
    "embedder": "HashMockEmbedder",
    "executive": "ExecutiveFunction",
    "full_parser": "FullParser",
    "goals": "GoalManager",
    "home_mcp": "VirtualHomeMcpServer",
    "identity": "IdentityResolver",
    "inference_queue": "InferenceQueue",
    "mcp": "MCPRegistry",
    "memory_merger": "MemoryMerger",
    "micro_gate": "MicroGate",
    "output": "OutputCoordinator",
    "personal_mcp": "PersonalMcpServer",
    "policy": "SecurityPolicyEngine",
    "privacy": "PrivacyManager",
    "research_toolset": "ReadabilityFetchToolset",
    "research_worker": "ResearchWorker",
    "store": "SqliteCognitiveStore",
    "web_research_toolset": "ReadabilityFetchToolset",
    "workers": "WorkerRunner",
    "world_state": "WorldStateManager",
}

# Private members that existing tests call, patch or inspect directly. Plan §3.2 allows
# keeping these as compatibility delegates; remove one only together with its callers.
COMPAT_PRIVATE_METHODS: tuple[str, ...] = (
    "_allowed_scopes_for_stream",  # test_phase1_audit_fixes / _pass2 / _pass3
    "_resolve_commitment_label",  # test_phase1_v23_acceptance, test_phase1_v23_pass5_fixes
    "_handle_ambient_private_watches",  # test_phase1_v23_pass5_fixes
    "_owner_scoped_observation_label",  # patched on the class in test_phase1_v23_pass5_fixes
    "_compute_efference_label",  # test_c0_known_defects (R-IF2), called on the class
)
COMPAT_PRIVATE_ATTRS: tuple[str, ...] = (
    "_belief_conflicts_by_stream",  # test_phase2_acceptance
    "_goal_handoff_confidence",  # test_phase2_acceptance
)


def _mock_client() -> LlamaServerClient:
    return LlamaServerClient(
        base_url="http://mock-c0-facade.local",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={})),
    )


async def test_c0_init_signature_is_unchanged() -> None:
    params = list(inspect.signature(CognitiveEngine.__init__).parameters.values())
    assert params[0].name == "self"
    rest = params[1:]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in rest)
    assert tuple((p.name, p.default) for p in rest) == EXPECTED_INIT_PARAMS


async def test_c0_public_methods_are_unchanged() -> None:
    public = {
        name
        for name in dir(CognitiveEngine)
        if (not name.startswith("_") or name in ("__aenter__", "__aexit__"))
        and callable(getattr(CognitiveEngine, name))
    }
    assert public == set(EXPECTED_PUBLIC_METHODS)
    for name, (is_coro, param_names) in EXPECTED_PUBLIC_METHODS.items():
        fn = getattr(CognitiveEngine, name)
        assert inspect.iscoroutinefunction(fn) is is_coro, name
        names = tuple(p for p in inspect.signature(fn).parameters if p != "self")
        assert names == param_names, name


async def test_c0_public_attributes_and_shared_wiring(tmp_path: Path) -> None:
    engine = CognitiveEngine(
        db_path=tmp_path / "facade.db", config_dir="config", llama_client=_mock_client()
    )
    public_attrs = {k: type(v).__name__ for k, v in vars(engine).items() if not k.startswith("_")}
    assert public_attrs == EXPECTED_PUBLIC_ATTRS

    # Exactly one instance of each shared service, wired into every consumer.
    store = engine.store
    for consumer in (
        engine.output,
        engine.mcp,
        engine.privacy,
        engine.goals,
        engine.memory_merger,
        engine.world_state,
        engine.consolidator,
    ):
        assert consumer._store is store, type(consumer).__name__
    assert engine.mcp._policy is engine.policy
    assert engine.mcp._goals is engine.goals
    assert engine.mcp._actions is engine.actions
    assert engine.mcp._world_state is engine.world_state
    assert engine.output._world_state is engine.world_state
    assert engine.output._privacy is engine.privacy
    assert engine.consolidator._privacy is engine.privacy
    assert engine.consolidator._client is engine.client
    assert engine.consolidator._inference_queue is engine.inference_queue
    assert engine.consolidator._embedder is engine.embedder
    assert engine.consolidator._bus is engine.bus
    assert engine.memory_merger._embedder is engine.embedder
    assert engine.workers._bus is engine.bus
    assert engine.workers._inference_queue is engine.inference_queue
    assert engine.executive._client is engine.client
    assert engine.executive._mcp is engine.mcp

    # Toolset aliases are the same objects, not copies.
    assert engine.research_toolset is engine.web_research_toolset
    assert engine.coding_toolset is engine.dev_tools_toolset

    # The engine subscribes exactly once per bus lane (no duplicate handlers after wiring).
    assert len(engine.bus._percept_handlers) == 1
    assert len(engine.bus._internal_handlers) == 1
    assert len(engine.bus._control_handlers) == 1


async def test_c0_compat_private_members_exist(tmp_path: Path) -> None:
    for name in COMPAT_PRIVATE_METHODS:
        assert callable(getattr(CognitiveEngine, name, None)), name
    engine = CognitiveEngine(
        db_path=tmp_path / "facade_priv.db", config_dir="config", llama_client=_mock_client()
    )
    for name in COMPAT_PRIVATE_ATTRS:
        assert isinstance(getattr(engine, name, None), dict), name
