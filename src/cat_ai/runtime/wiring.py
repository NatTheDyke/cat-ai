"""
Engine composition (refactor C6, moved verbatim from `CognitiveEngine.__init__`).

`build_engine_components` constructs and connects every service the engine exposes, from the
configuration and the caller's explicit dependencies, in the original construction order. It
does not start anything, does not subscribe to the bus and holds no reference to the engine:
the engine passes the few callbacks the services need (RAM eviction, goal resync and the live
client/queue the mock-aware slot checker reads) as plain callables.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import AppConfig, RoleModelConfig, load_config
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.executive.planner import ExecutiveFunction
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.mcp.builtin_servers.readability_fetch import ReadabilityFetchToolset
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry
from cat_ai.memory.consolidator import ConsolidationDaemon
from cat_ai.memory.merger import MemoryMerger
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator, OutputSink, StreamDeltaSink
from cat_ai.perception.full_parser import FullParser
from cat_ai.perception.identity import IdentityResolver
from cat_ai.perception.micro_gate import MicroGate
from cat_ai.runtime.embeddings import (
    EmbeddingProvider,
    HashMockEmbedder,
    create_embedding_provider,
)
from cat_ai.runtime.inference_queue import InferenceQueue, SlotReleaseChecker
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.runtime.resource_allocator import PriorityResourceAllocator
from cat_ai.security.context_assembler import resolve_untrusted_retention_days
from cat_ai.security.policy import SecurityPolicyEngine
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WorldStateManager
from cat_ai.workers import CodingWorker, ResearchWorker, WorkerRunner, WorkerToolset


@dataclass(frozen=True)
class EngineComponents:
    """The engine's services, each constructed once and shared by every consumer."""

    config: AppConfig
    client: LlamaServerClient
    owns_client: bool
    resource_allocator: PriorityResourceAllocator
    inference_queue: InferenceQueue
    store: SqliteCognitiveStore
    bus: EventBus
    world_state: WorldStateManager
    agenda: AttentionAgendaManager
    identity: IdentityResolver
    policy: SecurityPolicyEngine
    goals: GoalManager
    actions: ActionLedger
    privacy: PrivacyManager
    output: OutputCoordinator
    personal_mcp: PersonalMcpServer
    home_mcp: VirtualHomeMcpServer
    mcp: MCPRegistry
    micro_gate: MicroGate
    full_parser: FullParser
    executive: ExecutiveFunction
    embedder: EmbeddingProvider
    owns_embedder: bool
    memory_merger: MemoryMerger
    # The research/coding toolsets are also exposed under their web_research/dev_tools aliases.
    research_toolset: WorkerToolset
    coding_toolset: WorkerToolset
    untrusted_retention_days: int
    # None when the caller injected its own `WorkerRunner`.
    research_worker: ResearchWorker | None
    coding_worker: CodingWorker | None
    workers: WorkerRunner
    enable_background_consolidation: bool
    consolidator: ConsolidationDaemon


def resolve_slot2_role(
    roles: dict[str, RoleModelConfig],
    role_name: str,
) -> RoleModelConfig:
    """Resolve a configured Slot 2 role, or derive a safe Slot 2 fallback from `executive`."""
    configured = roles.get(role_name)
    if configured is not None:
        return configured
    exec_role = roles["executive"]
    return exec_role.model_copy(
        update={
            "id_slot": 2,
            "thinking_budget": 512 if role_name != "consolidator" else 384,
            "thinking_budgets": {},
            "max_tokens": 2048 if role_name == "worker_coding" else 1024,
            "max_input_tokens": (
                10000
                if role_name == "worker_research"
                else (9500 if role_name == "worker_coding" else 6000)
            ),
        }
    )


def make_mock_aware_slot_checker(
    current_client: Callable[[], LlamaServerClient],
    current_queue: Callable[[], InferenceQueue],
) -> SlotReleaseChecker:
    """
    Use real `wait_slot_released` when a MockTransport implements `/slots` (e.g., P10 tests),
    while cleanly bypassing unstubbed legacy test mocks whose handler crashes before returning
    a response on `GET /slots`.

    The client and queue are read at each use, as the engine's attributes were before C6
    (tests swap `engine.client` after construction).
    """

    async def _check(id_slot: int) -> tuple[bool, float]:
        t0 = time.perf_counter()
        try:
            resp = await current_client()._client.get("/slots")
        except (AssertionError, json.JSONDecodeError):
            return True, 0.0
        except (httpx.HTTPError, TimeoutError, ValueError, OSError):
            return await current_client().wait_slot_released(
                id_slot,
                timeout_sec=current_queue().server_release_timeout_sec,
                poll_interval_sec=current_queue().poll_interval_sec,
            )
        try:
            resp.raise_for_status()
            raw = resp.json()
            slots = raw if isinstance(raw, list) else [raw]
        except (httpx.HTTPError, ValueError):
            return await current_client().wait_slot_released(
                id_slot,
                timeout_sec=current_queue().server_release_timeout_sec,
                poll_interval_sec=current_queue().poll_interval_sec,
            )
        for s in slots:
            if (
                isinstance(s, dict)
                and not isinstance(s.get("id"), bool)
                and s.get("id") == id_slot
                and not bool(s.get("is_processing", False))
                and int(s.get("state", 0) or 0) == 0
            ):
                return True, (time.perf_counter() - t0) * 1000.0
        return await current_client().wait_slot_released(
            id_slot,
            timeout_sec=current_queue().server_release_timeout_sec,
            poll_interval_sec=current_queue().poll_interval_sec,
        )

    return _check


def build_engine_components(
    *,
    db_path: Path | str,
    config: AppConfig | None,
    config_dir: Path | str,
    llama_client: LlamaServerClient | None,
    output_sinks: tuple[OutputSink, ...],
    stream_sinks: tuple[StreamDeltaSink, ...],
    slot_release_checker: SlotReleaseChecker | None,
    embedder: EmbeddingProvider | None,
    memory_merger: MemoryMerger | None,
    research_toolset: WorkerToolset | None,
    coding_toolset: WorkerToolset | None,
    web_research_toolset: WorkerToolset | None,
    dev_tools_toolset: WorkerToolset | None,
    workers: WorkerRunner | None,
    consolidator: ConsolidationDaemon | None,
    enable_background_consolidation: bool | None,
    on_ram_evict: Callable[[set[str]], None],
    on_retention_ram_evict: Callable[[set[str]], None],
    on_retention_goals_changed: Callable[[set[str]], Awaitable[None]],
    current_client: Callable[[], LlamaServerClient],
    current_queue: Callable[[], InferenceQueue],
) -> EngineComponents:
    """Construct the engine's services in the original order (see `CognitiveEngine.__init__`)."""
    app_config = config or load_config(config_dir)
    profile = app_config.models.current_profile
    base_url = profile.roles["executive"].base_url
    owns_client = llama_client is None
    client = llama_client or LlamaServerClient(base_url=base_url)

    transport = getattr(getattr(client, "_client", None), "_transport", None)
    is_mock_transport = isinstance(transport, httpx.MockTransport)

    effective_checker = slot_release_checker
    if effective_checker is None and llama_client is not None and is_mock_transport:
        effective_checker = make_mock_aware_slot_checker(current_client, current_queue)

    aging_interval = (
        profile.server.scheduler.aging_interval_sec if profile.server is not None else 10.0
    )
    resource_allocator = PriorityResourceAllocator(
        max_queue_depth=32,
        aging_interval_sec=aging_interval,
    )
    if profile.server is not None:
        inference_queue = InferenceQueue.from_server_config(
            profile.server,
            slot_release_checker=effective_checker,
            client=client,
            allocator=resource_allocator,
        )
    else:
        inference_queue = InferenceQueue(
            slot_release_checker=effective_checker,
            client=client,
            allocator=resource_allocator,
        )

    store = SqliteCognitiveStore(db_path)
    bus = EventBus()
    world_state = WorldStateManager(store)
    agenda = AttentionAgendaManager(
        store, max_items=app_config.salience.stage1_micro_gate.max_watch_items
    )
    identity = IdentityResolver(store, audio_speaker_cfg=app_config.audio.speaker_id)
    policy = SecurityPolicyEngine(app_config.security)
    goals = GoalManager(store)
    actions = ActionLedger(store)
    privacy = PrivacyManager(
        store,
        security_cfg=app_config.security,
        on_ram_evict=on_ram_evict,
        on_retention_ram_evict=on_retention_ram_evict,
        on_retention_goals_changed=on_retention_goals_changed,
    )
    output = OutputCoordinator(
        store=store,
        world_state=world_state,
        privacy=privacy,
    )
    for s in output_sinks:
        output.register_sink(s)
    for ss in stream_sinks:
        output.register_stream_sink(ss)

    personal_mcp = PersonalMcpServer(
        bus,
        store=store,
        can_deliver=lambda: (
            output.has_output_sinks or output.has_text_sinks or output.has_audio_sinks
        ),
    )
    home_mcp = VirtualHomeMcpServer()
    mcp = MCPRegistry(
        store=store,
        policy=policy,
        goals=goals,
        actions=actions,
        world_state=world_state,
        personal_server=personal_mcp,
        home_server=home_mcp,
        enabled_toolsets=app_config.mcp_servers.enabled_executive_toolsets(),
    )

    micro_gate = MicroGate(
        client=client,
        role_config=profile.roles["perception_micro"],
        salience_config=app_config.salience,
    )
    full_parser = FullParser(
        client=client,
        role_config=profile.roles["perception_full"],
    )
    executive = ExecutiveFunction(
        client=client,
        role_config=profile.roles["executive"],
        mcp_registry=mcp,
        server_config=profile.server,
    )

    # Phase 2: CPU Embeddings, Adaptive MemoryMerger, Isolated Slot 2 Workers & ConsolidationDaemon
    resolved_embedder: EmbeddingProvider
    if embedder is not None:
        resolved_embedder = embedder
        owns_embedder = False
    elif is_mock_transport:
        resolved_embedder = HashMockEmbedder(dimensions=app_config.embeddings.dimensions)
        owns_embedder = True
    else:
        resolved_embedder = create_embedding_provider(app_config.embeddings)
        owns_embedder = True

    resolved_merger: MemoryMerger = (
        memory_merger
        if memory_merger is not None
        else MemoryMerger(store=store, embedder=resolved_embedder)
    )

    if (
        research_toolset is not None
        and web_research_toolset is not None
        and research_toolset is not web_research_toolset
    ):
        raise ValueError("Pass only one of research_toolset or web_research_toolset.")
    resolved_research_toolset: WorkerToolset = (
        research_toolset
        if research_toolset is not None
        else (
            web_research_toolset
            if web_research_toolset is not None
            else ReadabilityFetchToolset(sandbox_config=app_config.worker_sandbox)
        )
    )
    if (
        coding_toolset is not None
        and dev_tools_toolset is not None
        and coding_toolset is not dev_tools_toolset
    ):
        raise ValueError("Pass only one of coding_toolset or dev_tools_toolset.")
    resolved_coding_toolset: WorkerToolset = (
        coding_toolset
        if coding_toolset is not None
        else (
            dev_tools_toolset
            if dev_tools_toolset is not None
            else DevReadonlyToolset(sandbox_config=app_config.worker_sandbox)
        )
    )

    research_role = resolve_slot2_role(profile.roles, "worker_research")
    coding_role = resolve_slot2_role(profile.roles, "worker_coding")
    consolidator_role = resolve_slot2_role(profile.roles, "consolidator")
    untrusted_retention_days = resolve_untrusted_retention_days(app_config.security)

    research_worker: ResearchWorker | None
    coding_worker: CodingWorker | None
    if workers is not None:
        research_worker = None
        coding_worker = None
        resolved_workers: WorkerRunner = workers
    else:
        research_worker = ResearchWorker(
            client=client,
            role_config=research_role,
            toolset=resolved_research_toolset,
            server_config=profile.server,
            max_tokens_per_page=app_config.worker_sandbox.research_max_tokens_per_page,
            max_ingestion_tokens=app_config.worker_sandbox.research_max_ingestion_tokens,
            untrusted_retention_days=untrusted_retention_days,
        )
        coding_worker = CodingWorker(
            client=client,
            role_config=coding_role,
            toolset=resolved_coding_toolset,
            server_config=profile.server,
            untrusted_retention_days=untrusted_retention_days,
        )
        resolved_workers = WorkerRunner(
            bus=bus,
            inference_queue=inference_queue,
            research_worker=research_worker,
            coding_worker=coding_worker,
            is_fenced=privacy.any_parent_fenced,
        )

    if enable_background_consolidation is not None:
        background_consolidation = bool(enable_background_consolidation)
    elif is_mock_transport:
        background_consolidation = False
    else:
        background_consolidation = bool(app_config.consolidation.enabled)

    consolidator_cfg = (
        app_config.consolidation.model_copy(update={"enabled": True})
        if (background_consolidation and not app_config.consolidation.enabled)
        else app_config.consolidation
    )
    resolved_consolidator: ConsolidationDaemon = (
        consolidator
        if consolidator is not None
        else ConsolidationDaemon(
            store=store,
            privacy=privacy,
            client=client,
            inference_queue=inference_queue,
            role_config=consolidator_role,
            consolidation_config=consolidator_cfg,
            security_config=app_config.security,
            embedder=resolved_embedder,
            bus=bus,
            server_config=profile.server,
        )
    )

    return EngineComponents(
        config=app_config,
        client=client,
        owns_client=owns_client,
        resource_allocator=resource_allocator,
        inference_queue=inference_queue,
        store=store,
        bus=bus,
        world_state=world_state,
        agenda=agenda,
        identity=identity,
        policy=policy,
        goals=goals,
        actions=actions,
        privacy=privacy,
        output=output,
        personal_mcp=personal_mcp,
        home_mcp=home_mcp,
        mcp=mcp,
        micro_gate=micro_gate,
        full_parser=full_parser,
        executive=executive,
        embedder=resolved_embedder,
        owns_embedder=owns_embedder,
        memory_merger=resolved_merger,
        research_toolset=resolved_research_toolset,
        coding_toolset=resolved_coding_toolset,
        untrusted_retention_days=untrusted_retention_days,
        research_worker=research_worker,
        coding_worker=coding_worker,
        workers=resolved_workers,
        enable_background_consolidation=background_consolidation,
        consolidator=resolved_consolidator,
    )


__all__ = [
    "EngineComponents",
    "build_engine_components",
    "make_mock_aware_slot_checker",
    "resolve_slot2_role",
]
