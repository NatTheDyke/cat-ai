# `cat-ai` API & SDK Reference

Reference for the `cat-ai` (`v0.1.0`) Python runtime SDK, policy-gated Executive MCP tools, isolated Slot 2 Worker MCP toolsets, and CLI entry points.

---

## 1. Authentication & Initialization

`cat-ai` runs in-process without external HTTP bearer tokens. Caller authentication and authorization are enforced deterministically per `Percept` and per tool call:

- **Speaker Identity, Voice Attribution & Stream Admission:** Callers attach a `SourceHint(channel, external_id, display_name, biometric_ref, confidence)` to each `Percept`. `IdentityResolver` resolves `external_id` / aliases against `config/security.yaml` (`PermissionTier`: `owner`, `household`, `guest`, `untrusted`) and stamps `identity_basis: Literal["authenticated", "voice_attribution", "unverified"]`. Closed streams (`audience_mode` in `{"private_dm", "complete_member_list"}`) require `identity_confidence >= 0.80`, `identity_basis == "authenticated"`, and `person_id in known_audience_ids`; unadmitted turns are silently quarantined with zero writes. On `channel="local_audio"` (or `Modality.AUDIO`), raw `biometric_ref` strings are never trusted directly—only a one-shot process-local `AudioIngressVerifier` token bound to `(percept_id, utterance_id, adapter_session_id)` produces `identity_basis="voice_attribution"` (hard-capped at `0.85`, denied all durable writes, confirmations, goal cancels, and private/household recall). Physical audio rooms set `physical_audience_unverified=True` and `CapturePolicy.NO_STORE`, restricting output to `public` scopes.
- **Tool Authorization:** `MCPRegistry` evaluates `identity_confidence_floors` (`read_only: 0.50`, `low_impact_write: 0.75`, `medium_impact_write: 0.80`, `high_risk_write: 0.90`), `identity_basis == "authenticated"` for writes/confirmations, static glob `resource_acls` on Python-derived `target_resource` values, taint status, and one-shot `PreApprovedAction` grants inside an atomic `BEGIN IMMEDIATE` SQLite transaction.
- **Inference Server & Environment Variables:**
  - Local `llama-server` endpoint defaults to `http://127.0.0.1:8080` (`config/models.yaml`, no HTTP auth headers required on loopback; pass an `httpx.MockTransport`-backed `LlamaServerClient` for offline tests).
  - `CAT_AI_PROFILE` *(optional env var)*: Overrides `models.yaml`'s `active_profile` (e.g., `profile_a_4090_glimmer`) when `--profile` / `profile_override` is not passed explicitly, and automatically applies matching `salience.yaml` `profile_thresholds`.
  - `CUDA_VISIBLE_DEVICES` *(required for CUDA audio workloads)*: Validated fail-closed by `validate_audio_device_mapping()` in `src/cat_ai/audio/allocator.py` whenever an audio role targets `device="cuda"`.
  - `TZ` *(optional env var)*: IANA timezone name (e.g., `America/Los_Angeles`) read by `detect_local_timezone()` in `src/cat_ai/mcp/builtin_servers/personal.py` for wall-clock reminder parsing; falls back to `/etc/localtime` or system local timezone.

```python
import asyncio
from pathlib import Path
from cat_ai.config import load_config
from cat_ai.main import build_engine
from cat_ai.schemas.common import Modality, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint


async def main() -> None:
    cfg = load_config(Path("config"))
    engine = build_engine(
        db_path=Path("data/cat_ai.db"),
        config=cfg,
        enable_background_consolidation=False,
    )

    async def on_output(action: OutgoingAction) -> None:
        print(f"[{action.target_stream_id}] {action.text}")

    async with engine:
        engine.register_output_sink(on_output)
        await engine.update_stream_config(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        task = await engine.submit_percept(
            Percept(
                timestamp=utc_now(),
                stream_id="dm:alice",
                modality=Modality.TEXT,
                source=SourceHint(
                    channel="sdk",
                    external_id="alice",
                    display_name="Alice",
                    confidence=0.98,
                ),
                content="@cat what reminders do I have?",
                signals=AttentionSignals(direct_mention=True, is_private_channel=True),
            )
        )
        await task


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 2. Endpoint / Method Index

| Symbol / Tool / CLI | Surface | Purpose | Auth / Policy Requirement |
| :--- | :--- | :--- | :--- |
| `load_config` | Python (`cat_ai.config`) | Load and validate YAML configs into frozen `AppConfig`. | Local filesystem read (`config/`). |
| `build_engine` | Python (`cat_ai.main`) | Construct a wired `CognitiveEngine` without starting I/O. | Trusted host process. |
| `run_runtime` | Python (`cat_ai.main`) | Start `CognitiveEngine`, bind `SIGINT`/`SIGTERM`, and close on exit. | Trusted host process. |
| `CognitiveEngine` (`start` / `close` / `wait_idle`) | Python (`cat_ai.runtime.engine`) | Open/close SQLite v8, bootstrap RBAC, recover state, and drain tasks. | Trusted host process. |
| `CognitiveEngine.submit_percept` | Python (`cat_ai.runtime.engine`) | Non-blocking concurrent ingress routing Stage 0 interrupts ahead of stream locks. | Verified stream admission (`>= 0.80` + authenticated on closed streams). |
| `CognitiveEngine.handle_percept` | Python (`cat_ai.runtime.engine`) | Execute one full admission -> perception -> Executive -> output turn. | Verified stream admission + per-stage `InformationLabel` checks. |
| `CognitiveEngine.configure_stream` / `update_stream_config` | Python (`cat_ai.runtime.engine`) | Configure stream audience/capture/`physical_audience_unverified` policy and bump `audience_revision`. | Trusted host / adapter admin. |
| `CognitiveEngine.register_output_sink` / `register_text_sink` / `register_stream_sink` | Python (`cat_ai.runtime.engine`) | Attach output action, SpeechStop-eligible text, and SSE delta callbacks. | Trusted host / adapter admin; sinks gated by `DeliveryAuthorization`. |
| `OutputCoordinator` audio hooks (`register_audio_sink`, `invalidate_playback_epoch`, `revalidate_playback_ticket`, `acknowledge_playback`) | Python (`cat_ai.output.coordinator`) | Mint/revalidate revocable `PlaybackTicket`s, bump `playback_epoch`, and record per-session `PlaybackAck`s (`P8`). | Trusted audio sink; finalized validated outputs only (`A-C3`/`A-C4`). |
| `AudioIngressVerifier` | Python (`cat_ai.perception.identity`) | Register/revoke local audio sessions and mint/consume one-shot `AudioSpeakerAttestation` tokens (`A-C1`). | Process-local registered adapter session only. |
| `RealtimeAudioSeam` / `AudioRoomAdapter` / `AudioOutputSink` | Python (`cat_ai.audio`) | Four-plane SPSC capture/playback seam, VAD/AEC gate, parallel STT+attribution room adapter, and finalized-only TTS sink. | Unconditional `physical_audience_unverified=True`, `NO_STORE`, verified-AEC duplex gate. |
| `VoiceTemplateStore` | Python (`cat_ai.audio.enrollment`) | Owner-only (`0o600`) SQLite normalized voiceprint template store (zero raw PCM). | `OWNER` actor verified against `SqliteCognitiveStore`. |
| `AudioResourceManager` / `validate_audio_device_mapping` / `Allocated*` | Python (`cat_ai.audio.allocator`) | Register audio `(worker, transient_mib)` pool pairs on `PriorityResourceAllocator` with bounded single-worker native executors and separate resident accounting. | Explicit CPU/`CUDA_VISIBLE_DEVICES` mapping; role-feasibility validated upfront. |
| `CognitiveEngine.resume_stream_playback` | Python (`cat_ai.runtime.engine`) | Clear `SpeechStop` on a stream and flush deferred `due` reminders. | Trusted host / adapter admin. |
| `CognitiveEngine.forget_last_in_stream` | Python (`cat_ai.runtime.engine`) | Atomically purge the most recent `count` non-efference events in a stream. | Trusted host / adapter admin (bypasses speaker root filter). |
| `AttentionAgendaManager.add_watch_item` | Python (`cat_ai.state.attention_agenda`) | Register a priority-ranked `WatchItem` (`<= 12` cap) steering Stage 1. | Explicit `InformationLabel` required to avoid unclassified taint. |
| `MemoryMerger.recall` / `escalate_recall` | Python (`cat_ai.memory.merger`) | Bi-temporal lexical + 384-dim vector RRF recall and 1-step escalation. | Audience `allowed_scopes`, purge fence, and `label_not_expired` filter. |
| `ConsolidationDaemon.run_once` | Python (`cat_ai.memory.consolidator`) | Run preemptible Slot 2 trust-partitioned STM -> LTM consolidation batches. | Partitioned by stream, visibility, `CapturePolicy`, and trust bucket. |
| `PrivacyManager.purge_events` / `sweep_expired_retention` | Python (`cat_ai.memory.privacy`) | Fixed-point cascading erasure (`BEGIN IMMEDIATE` + WAL truncate) and TTL sweep. | Direct-authorship / `owner` root check (`authorize_forget_roots`) or host call. |
| `PriorityResourceAllocator` | Python (`cat_ai.runtime.resource_allocator`) | Domain-agnostic multi-pool allocator (`UnitPoolSpec`, `ScalarPoolSpec`, `ClassReserve`, `ResourceLifecycleHooks`). | Single-charge conservation, `SchedulingClass` reserves, anti-nesting, `CapturePolicy`-honoring telemetry. |
| `InferenceQueue.slot_session` / `plan_input_budget` | Python (`cat_ai.runtime.inference_queue`) | Dynamic soft-affinity (or `legacy_pinned`) LLM slot/KV reservation and advisory budget planning over `PriorityResourceAllocator`. | Priority arbitration (`0`..`40`), 5-checkpoint `ContextValidationStamp`, `POST /slots/:id?action=erase` + `/slots` verification. |
| `LlamaServerClient.chat_complete` / `chat_complete_with_thinking_cap` / `erase_slot` / `count_rendered_tokens_strict` | Python (`cat_ai.runtime.llama_client`) | Execute single-pass or 2-pass thinking-capped `llama-server` calls, confirmed slot erasure, and strict live rendered tokenization. | Local `llama-server` HTTP access; strict live tokenization fails closed (`TokenizationUnavailableError`). |
| `MCPRegistry.execute_call` | Python (`cat_ai.mcp.registry`) | Policy-verify, claim (`BEGIN IMMEDIATE`), and dispatch a fast Executive tool. | 3-question policy + durable side-effect gate + CAS grant claim. |
| `personal.create_reminder` | Fast MCP (`personal`) | Persist and schedule an audience-scoped reminder. | `low_impact_write` (`conf >= 0.75`), `household`+ (`owner_scoped=True`). |
| `personal.list_reminders` | Fast MCP (`personal`) | List caller-visible active reminders. | `read_only` (`conf >= 0.50`), `household`+ (`owner_scoped=True`) + `allowed_scopes`. |
| `personal.delete_reminder` | Fast MCP (`personal`) | Cancel and remove an existing reminder by ID. | `low_impact_write` (`conf >= 0.75`), `household`+ (`owner_scoped=True`). |
| `home.get_thermostat` / `home.get_lights` | Fast MCP (`home`) | Read simulated thermostat or light state and update `ObservedEntityState`. | `read_only` (`conf >= 0.50`); `bedroom` thermostat requires `household`+, others `guest`+. |
| `home.toggle_light` | Fast MCP (`home`) | Toggle room light power and brightness. | `low_impact_write` (`conf >= 0.75`), `household`+ write ACL. |
| `home.set_thermostat` | Fast MCP (`home`) | Set room thermostat target temperature (`target_f`). | `medium_impact_write` (`conf >= 0.80`); `bedroom` requires `owner`, others `household`+. |
| `home.unlock_door` / `home.disarm_alarm` | Fast MCP (`home`) | Unlock `front`/`back` door or disarm `main` alarm. | `high_risk_write` (`conf >= 0.90`), `owner` only, **always** `CONFIRM_REQUIRED` (60s TTL). |
| `web_research.fetch_page` / `web_research.search_fixtures` | Worker MCP (`web_research`, Slot 2) | SSRF-guarded readability page fetch or offline fixture search. | Quarantined to `ResearchWorker`; outputs tagged `external_untrusted` + `context_tainted=True`. |
| `dev_tools.list_files` / `dev_tools.read_file` / `dev_tools.search_code` | Worker MCP (`dev_tools`, Slot 2) | Read-only workspace-jailed file listing, bounded read, and `google-re2` search. | Quarantined to `CodingWorker`; requires `dev_root_dir` configured. |
| `python -m cat_ai.main` / `cat-ai-sim` / `cat-ai-eval` / `cat-ai-probes` / `cat-ai-voice-enroll` | CLI | Headless daemon, multi-speaker simulator, eval replay harness, GPU probes, and admin voiceprint enrollment/revocation. | Local shell / GPU host access (`--db` OWNER verification required for enrollment/revocation). |

---

## 3. Detailed Reference

### 3.1 Configuration & Runtime Bootstrap (`cat_ai.config`, `cat_ai.main`)

#### `load_config`

```python
def load_config(
    config_dir: Path | str = "config",
    *,
    profile_override: str | None = None,
) -> AppConfig
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `config_dir` | `Path \| str` | No | `"config"` | Directory containing `models.yaml`, `salience.yaml`, `security.yaml`, and optional `mcp_servers.yaml`, `embeddings.yaml`, `consolidation.yaml`, `worker_sandbox.yaml`, `audio.yaml`. |
| `profile_override` | `str \| None` | No | `None` | Explicit profile name from `models.yaml` (e.g., `"profile_a_4090_glimmer"`). Falls back to `CAT_AI_PROFILE` env var, then `models.yaml`'s `active_profile`. Automatically resolves matching `salience.stage1_micro_gate.profile_thresholds`. |

- **Returns:** Frozen `AppConfig` containing validated `models` (including `SpeculativeConfig` and `ServerLaunchConfig.build_command()`), `salience`, `security`, `mcp_servers`, `embeddings`, `consolidation`, `worker_sandbox`, and `audio` (`AudioConfig`, including `AudioAllocatorConfig` feasibility checks and hard `< 0.90` `speaker_id.max_confidence_cap`) sub-models.
- **Exceptions:** `FileNotFoundError` (missing required YAML), `TypeError` (non-mapping YAML root), `pydantic.ValidationError` / `ValueError` (unknown profile name, schema violation, or cross-mounted Executive/Worker toolsets).

```python
from cat_ai.config import load_config

cfg = load_config("config", profile_override="profile_a_4090_glimmer")
cmd = cfg.models.current_profile.server.build_command(alias="muse-glimmer-30b")
```

---

#### `build_engine` & `run_runtime`

```python
def build_engine(
    *,
    db_path: Path | str = Path("data/cat_ai.db"),
    config: AppConfig | None = None,
    config_dir: Path | str = Path("config"),
    profile: str | None = None,
    llama_client: LlamaServerClient | None = None,
    embedder: EmbeddingProvider | None = None,
    research_toolset: WorkerToolset | None = None,
    coding_toolset: WorkerToolset | None = None,
    enable_background_consolidation: bool | None = None,
    output_sinks: tuple[OutputSink, ...] = (),
    stream_sinks: tuple[StreamDeltaSink, ...] = (),
) -> CognitiveEngine

async def run_runtime(
    *,
    db_path: Path | str = Path("data/cat_ai.db"),
    config: AppConfig | None = None,
    config_dir: Path | str = Path("config"),
    profile: str | None = None,
    llama_client: LlamaServerClient | None = None,
    embedder: EmbeddingProvider | None = None,
    research_toolset: WorkerToolset | None = None,
    coding_toolset: WorkerToolset | None = None,
    enable_background_consolidation: bool | None = None,
    output_sinks: tuple[OutputSink, ...] = (),
    stream_sinks: tuple[StreamDeltaSink, ...] = (),
    stop_event: asyncio.Event | None = None,
    on_ready: Callable[[CognitiveEngine], Awaitable[None] | None] | None = None,
    install_signal_handlers: bool = True,
) -> None
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `db_path` | `Path \| str` | No | `Path("data/cat_ai.db")` | Filesystem SQLite database path (parent directories created automatically; avoid `":memory:"` because `SqliteCognitiveStore` opens separate WAL write and `query_only` read connections). |
| `config` | `AppConfig \| None` | No | `None` | Pre-loaded `AppConfig`; loads from `config_dir` when `None`. |
| `config_dir` | `Path \| str` | No | `Path("config")` | Configuration directory used when `config` is `None`. |
| `profile` | `str \| None` | No | `None` | Optional profile override forwarded to `load_config(config_dir, profile_override=profile)` when `config` is `None`. |
| `llama_client` | `LlamaServerClient \| None` | No | `None` | Custom or `httpx.MockTransport`-backed inference client. |
| `embedder` | `EmbeddingProvider \| None` | No | `None` | Custom embedding provider; defaults to `HashMockEmbedder` under `MockTransport` or CPU `FastEmbedProvider` otherwise. |
| `research_toolset` | `WorkerToolset \| None` | No | `None` | Override `ReadabilityFetchToolset` for `ResearchWorker`. |
| `coding_toolset` | `WorkerToolset \| None` | No | `None` | Override `DevReadonlyToolset` for `CodingWorker`. |
| `enable_background_consolidation` | `bool \| None` | No | `None` | Force-enable/disable `ConsolidationDaemon` (`None` disables under `MockTransport`, otherwise follows `config.consolidation.enabled`). |
| `output_sinks` | `tuple[OutputSink, ...]` | No | `()` | Async `OutgoingAction` delivery callbacks registered at construction. |
| `stream_sinks` | `tuple[StreamDeltaSink, ...]` | No | `()` | Async `(stream_id, delta_text)` streaming callbacks registered at construction. |
| `stop_event` | `asyncio.Event \| None` | No | `None` | (`run_runtime` only) External event that triggers clean shutdown when set. |
| `on_ready` | `Callable[[CognitiveEngine], Awaitable[None] \| None] \| None` | No | `None` | (`run_runtime` only) Hook invoked immediately after `await engine.start()`. |
| `install_signal_handlers` | `bool` | No | `True` | (`run_runtime` only) Install `SIGINT`/`SIGTERM` handlers on the running event loop. |

- **Returns:** `build_engine` returns an unstarted `CognitiveEngine`; `run_runtime` returns `None` after `await engine.close()` completes.
- **Exceptions:** `pydantic.ValidationError`, `ValueError`, `aiosqlite.Error` (during `start()` in `run_runtime`).

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from cat_ai.main import run_runtime

stop = asyncio.Event()
with TemporaryDirectory() as tmp:
    asyncio.run(
        run_runtime(
            db_path=Path(tmp) / "runtime.db",
            enable_background_consolidation=False,
            stop_event=stop,
            on_ready=lambda _eng: stop.set(),
            install_signal_handlers=False,
        )
    )
```

---

### 3.2 `CognitiveEngine` Facade (`cat_ai.runtime.engine`)

#### `CognitiveEngine.__init__`, `start`, `close` & `wait_idle`

```python
class CognitiveEngine:
    def __init__(
        self,
        *,
        db_path: Path | str,
        config: AppConfig | None = None,
        config_dir: Path | str = "config",
        llama_client: LlamaServerClient | None = None,
        output_sinks: tuple[OutputSink, ...] = (),
        stream_sinks: tuple[StreamDeltaSink, ...] = (),
        slot_release_checker: SlotReleaseChecker | None = None,
        use_monotonic_latch: bool = True,
        embedder: EmbeddingProvider | None = None,
        memory_merger: MemoryMerger | None = None,
        research_toolset: WorkerToolset | None = None,
        coding_toolset: WorkerToolset | None = None,
        web_research_toolset: WorkerToolset | None = None,
        dev_tools_toolset: WorkerToolset | None = None,
        workers: WorkerRunner | None = None,
        consolidator: ConsolidationDaemon | None = None,
        enable_background_consolidation: bool | None = None,
    ) -> None

    async def start(self) -> None
    async def close(self) -> None
    async def wait_idle(self) -> None
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `db_path` | `Path \| str` | Yes | — | Filesystem path to the SQLite WAL store (dual write + `query_only` read connections require a file path rather than `":memory:"`). |
| `slot_release_checker` | `SlotReleaseChecker \| None` | No | `None` | Custom `async (id_slot: int) -> tuple[bool, float]` slot-idle verifier for `InferenceQueue`. |
| `use_monotonic_latch` | `bool` | No | `True` | Track multi-speaker conversational latch with `time.monotonic()` (`False` uses event timestamps in replay tests). |
| `memory_merger` | `MemoryMerger \| None` | No | `None` | Custom `MemoryMerger` override. |
| `web_research_toolset` / `dev_tools_toolset` | `WorkerToolset \| None` | No | `None` | Aliases for `research_toolset` / `coding_toolset` (passing both with distinct objects raises `ValueError`). |
| `workers` / `consolidator` | `WorkerRunner \| None` / `ConsolidationDaemon \| None` | No | `None` | Optional injected worker runner or consolidation daemon. |
| *(other params)* | — | No | — | Identical to `build_engine` (§3.1). |

- **Returns:** `None`. Also supports `async with CognitiveEngine(...) as engine:` (`__aenter__` calls `start()`, `__aexit__` calls `close()`).
- **Exceptions:** `ValueError` (conflicting toolset kwargs or invalid worker toolset), `sqlite3.Error` / `aiosqlite.Error` (database open/migration failure).

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import httpx
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient

mock_client = LlamaServerClient(
    base_url="http://mock.local",
    transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={})),
)
with TemporaryDirectory() as tmp:
    async with CognitiveEngine(
        db_path=Path(tmp) / "engine.db",
        llama_client=mock_client,
    ) as engine:
        await engine.wait_idle()
```

---

#### `CognitiveEngine.submit_percept` & `handle_percept`

```python
async def submit_percept(self, percept: Percept) -> asyncio.Task[OutgoingAction | None]
async def handle_percept(self, percept: Percept) -> OutgoingAction | None
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `percept` | `Percept` | Yes | — | Frozen sensory envelope (`timestamp: AwareDatetime`, `stream_id: str`, `modality: Modality`, `source: SourceHint`, `content: str`, `structured_payload: dict[str, Any]`, `signals: AttentionSignals`). |

- **Returns:**
  - `submit_percept`: Tracked `asyncio.Task[OutgoingAction | None]`. Verified Stage 0 fast controls (`speech_stop`, `cancel_goal`, unique exact `confirmation_reply`) run immediately without waiting behind `stream_lock(stream_id)`, while normal turns serialize per stream.
  - `handle_percept`: `OutgoingAction` when a reply/acknowledgment/prompt is emitted, or `None` when quarantined, silenced (`S`/`N`), `observe_only`, or aborted.
- **Exceptions:** `pydantic.ValidationError` (if constructing `Percept` with naive `timestamp` or invalid `confidence`), `httpx.HTTPError` (unhandled upstream `llama-server` failure on Executive pass; Slot 0 queue errors degrade cleanly to `None`, and failed turns settle created goals via `settle_goal_after_failed_turn` before re-raising).

```python
from cat_ai.schemas.common import Modality, utc_now
from cat_ai.schemas.perception import Percept, SourceHint

percept = Percept(
    timestamp=utc_now(),
    stream_id="room:living_room",
    modality=Modality.TEXT,
    source=SourceHint(channel="cli", external_id="alice", display_name="Alice", confidence=0.95),
    content="@cat quiet",
)
task = await engine.submit_percept(percept)
outcome = await task
```

---

#### `CognitiveEngine.configure_stream` & `update_stream_config`

```python
def configure_stream(
    self,
    stream_id: str,
    *,
    audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
    known_audience_ids: tuple[str, ...] | None = None,
    capture_policy: CapturePolicy | None = None,
    physical_audience_unverified: bool | None = None,
) -> SituationalState

async def update_stream_config(
    self,
    stream_id: str,
    *,
    audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
    known_audience_ids: tuple[str, ...] | None = None,
    capture_policy: CapturePolicy | None = None,
    physical_audience_unverified: bool | None = None,
) -> SituationalState
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `stream_id` | `str` | Yes | — | Logical stream identifier (e.g., `"room:living_room"`, `"dm:alice"`). |
| `audience_mode` | `Literal["private_dm", "complete_member_list", "partial_unknown"] \| None` | No | `None` | Stream membership model; changing it increments `audience_revision`. |
| `known_audience_ids` | `tuple[str, ...] \| None` | No | `None` | Verified member `person_id`s present on the stream. |
| `capture_policy` | `CapturePolicy \| None` | No | `None` | `CapturePolicy.NORMAL`, `PRIVATE_ONLY`, or `NO_STORE`. |
| `physical_audience_unverified` | `bool \| None` | No | `None` | When `True` (enforced on v1 physical audio rooms, SQLite v8), withholds `"household"` and `private:*` before prompt assembly regardless of recognized speaker; toggling it increments `audience_revision`. |

- **Returns:** Updated frozen `SituationalState`. Whenever `audience_revision` increments on an existing stream, in-flight turns on `stream_id` are aborted, active streams are invalidated, incompatible RAM turns are evicted, and resident KV caches are cleared. `update_stream_config` additionally awaits stream invalidation and SQLite checkpointing.
- **Exceptions:** `aiosqlite.Error` (if SQLite persistence fails in `update_stream_config`).

```python
from cat_ai.schemas.common import CapturePolicy

sit = await engine.update_stream_config(
    "room:living_room",
    audience_mode="complete_member_list",
    known_audience_ids=("alice", "bob"),
    capture_policy=CapturePolicy.NORMAL,
)
```

---

#### `CognitiveEngine.register_output_sink`, `register_text_sink`, `register_stream_sink`, `resume_stream_playback` & `forget_last_in_stream`

```python
def register_output_sink(self, sink: OutputSink) -> None
def register_text_sink(self, sink: OutputSink) -> None
def register_stream_sink(
    self,
    sink: StreamDeltaSink,
    *,
    on_end: StreamEndSink | None = None,
) -> None
async def resume_stream_playback(self, stream_id: str) -> int
async def forget_last_in_stream(self, stream_id: str, count: int = 1) -> PurgeReport
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `sink` (`register_output_sink` / `register_text_sink`) | `Callable[[OutgoingAction], Awaitable[None]]` | Yes | — | Final `OutgoingAction` handler (`register_text_sink` marks a non-audio sink eligible to receive due reminders even while `SpeechStop` is active). |
| `sink` (`register_stream_sink`) | `Callable[[str, str], Awaitable[None]]` | Yes | — | Incremental `(target_stream_id, delta_text)` callback invoked on tool-free stances. |
| `on_end` | `Callable[[str, bool], Awaitable[None]] \| None` | No | `None` | Optional `(target_stream_id, was_aborted)` stream-completion callback. |
| `stream_id` | `str` | Yes | — | Target stream identifier for `resume_stream_playback` or `forget_last_in_stream`. |
| `count` | `int` | No | `1` | Number of most-recent non-efference events to purge in `forget_last_in_stream`. |

- **Returns:**
  - `register_*`: `None` (registering an output/text sink immediately flushes any overdue reminders awaiting a sink).
  - `resume_stream_playback`: `int` count of deferred `due` reminders delivered upon clearing `SpeechStop`.
  - `forget_last_in_stream`: `PurgeReport` summarizing purged SQLite rows, redacted action stubs, tombstoned traces, and `wal_truncated` status.
- **Exceptions:** `aiosqlite.Error` (on database write/checkpoint failure).

```python
async def on_delta(sid: str, delta: str) -> None:
    print(delta, end="")


async def on_end(sid: str, aborted: bool) -> None:
    if aborted:
        print(" [aborted]")


engine.register_stream_sink(on_delta, on_end=on_end)
delivered = await engine.resume_stream_playback("room:living_room")
report = await engine.forget_last_in_stream("room:living_room", count=1)
```

---

### 3.3 State, Hybrid Memory, Consolidation & Privacy (`cat_ai.state`, `cat_ai.memory`)

#### `AttentionAgendaManager.add_watch_item`

```python
async def add_watch_item(
    self,
    item: WatchItem,
    *,
    now: datetime | None = None,
) -> WatchItem | None
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `item` | `WatchItem` | Yes | — | Frozen watch commitment (`owner_person_id`, `visibility_scope`, `delivery_policy`, `description`, `match_hints`, `priority`, `on_match`, `cooldown_sec`, `expires_at`, `label`). |
| `now` | `datetime \| None` | No | `None` | Reference timezone-aware UTC timestamp (`utc_now()` when `None`). |

- **Returns:** Persisted `WatchItem`, or `None` if fenced, `CapturePolicy.NO_STORE`-blocked, or lower priority than all `12` currently active items (`high` items are never evicted by `normal`/`low` items).
- **Exceptions:** `ValueError` (naive datetime).

```python
from cat_ai.schemas.common import CapturePolicy, InformationLabel
from cat_ai.schemas.state import WatchItem

watch = await engine.agenda.add_watch_item(
    WatchItem(
        owner_person_id="alice",
        visibility_scope="private:alice",
        delivery_policy="private_dm_only",
        description="Alert Alice if plans conflict with Wednesday paper deadline",
        match_hints=("wednesday", "paper"),
        priority="high",
        label=InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            retention_class="derived",
        ),
    )
)
```

---

#### `MemoryMerger.recall` & `escalate_recall`

```python
async def recall(self, ctx: MemoryQueryContext) -> MergedMemoryPacket

async def escalate_recall(
    self,
    extra_memory_query: str,
    *,
    base_ctx: MemoryQueryContext,
    previous_packet: MergedMemoryPacket | None = None,
    max_additional_fragments: int = 6,
) -> MergedMemoryPacket
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ctx` / `base_ctx` | `MemoryQueryContext` | Yes | — | Query specification (`queries`, `allowed_scopes`, `stream_id`, `world_time_utc`, `belief_time_utc`, `now`, `intent`, `profile_override`, `max_fragments=8`, `max_chars=3200`, `skip_ids`). |
| `extra_memory_query` | `str` | Yes | — | Follow-up query requested by `RequestMoreMemoryOutput`. |
| `previous_packet` | `MergedMemoryPacket \| None` | No | `None` | First-pass packet; if `previous_packet.escalation_used` is `True`, escalation is capped and returns `previous_packet` unchanged. |
| `max_additional_fragments` | `int` | No | `6` | Maximum new fragments merged during the single escalation step. |

- **Returns:** `MergedMemoryPacket` (`fragments: tuple[ContextFragment, ...]`, `profile`, `stm_count`, `belief_count`, `episode_count`, `has_untrusted`, `context_tainted`, `escalation_used`, `recalled_ids`). Untrusted or tainted hits are automatically wrapped in `<untrusted_external_data>...</untrusted_external_data>`.
- **Exceptions:** `ValueError` (if `now`, `world_time_utc`, or `belief_time_utc` is naive).

```python
from cat_ai.memory.merger import MemoryQueryContext

packet = await engine.memory_merger.recall(
    MemoryQueryContext(
        queries=("living room thermostat preference",),
        allowed_scopes=("public", "household", "private:alice"),
        stream_id="dm:alice",
    )
)
```

---

#### `ConsolidationDaemon.run_once`

```python
async def run_once(
    self,
    *,
    now: datetime | None = None,
    force: bool = False,
    max_batches: int = 1,
    abort_event: asyncio.Event | None = None,
) -> ConsolidationReport
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `now` | `datetime \| None` | No | `None` | Timezone-aware UTC reference time (`utc_now()` if `None`). |
| `force` | `bool` | No | `False` | Bypass `enabled`, `idle_timeout_sec`, and `min_batch_size` (`5`), consolidating batches of `1..max_batch_size` (`10`). |
| `max_batches` | `int` | No | `1` | Maximum trust-partitioned micro-batches to attempt in this call. |
| `abort_event` | `asyncio.Event \| None` | No | `None` | Preemption handle; setting it aborts Slot 2 SSE decoding with zero partial writes. |

- **Returns:** `ConsolidationReport` (`batches_attempted`, `batches_committed`, `batches_aborted`, `events_consolidated`, `beliefs_written`, `beliefs_superseded`, `beliefs_contested`, `episodes_written`, `conflicts_emitted`, `skipped_no_store`, `aborted_by_preemption`, `fenced_aborted`).
- **Exceptions:** `ValueError` (if `now` is a naive datetime).

```python
report = await engine.consolidator.run_once(force=True, max_batches=5)
```

---

#### `PrivacyManager.purge_events` & `sweep_expired_retention`

```python
async def purge_events(
    self,
    event_ids: Sequence[str],
    *,
    preserve_safety_stubs: bool = True,
    now: datetime | None = None,
) -> PurgeReport

async def sweep_expired_retention(
    self,
    *,
    now: datetime | None = None,
) -> PurgeReport
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `event_ids` | `Sequence[str]` | Yes | — | Root `event_id`s (or `source_anchor` / `goal_id`s) to erase transitively across `derivation_edges`. |
| `preserve_safety_stubs` | `bool` | No | `True` | Retain redacted audit stubs for already-executed actions matching `safe_stub_tool_allowlist` and `safe_stub_verified_resources`. |
| `now` | `datetime \| None` | No | `None` | Timezone-aware UTC timestamp used for tombstones, WAL truncation, and retention cutoffs. |

- **Returns:** `PurgeReport` detailing counts across STM, FTS5, `sqlite-vec` vectors, goals, actions, safety stubs, confirmations, watches, reminders, beliefs, episodes, tombstoned traces, anchors, edges, and `wal_truncated`.
- **Exceptions:** `ValueError` (naive `now`), `aiosqlite.Error` (transaction failure; provisional `_FenceClaim` entries roll back automatically).

```python
sweep_report = await engine.privacy.sweep_expired_retention()
purge_report = await engine.privacy.purge_events(["00000000-0000-0000-0000-000000000001"])
```

---

### 3.4 Generic Resource Allocator, Inference Queue & `llama-server` Client (`cat_ai.runtime`)

#### `PriorityResourceAllocator` (`cat_ai.runtime.resource_allocator`)

In-process async allocator beneath `InferenceQueue`. It manages **one shape only**: a unit pool of
slots (`UnitPoolSpec`) coupled to one scalar pool of KV tokens (`ScalarPoolSpec`), and every request
asks for exactly one slot plus an elastic amount of that slot's coupled KV. Other shapes are
rejected (see *Request shape* below). It enforces single-charge conservation across the
`available`, `reserved`, `active`, `cached`, `evicting`, `releasing` and `quarantined` unit
states, disjoint `SchedulingClass` reserves on both pools, transition-peak replacement
(`max(old, new)` unless cold-erased or `proven_inplace_peak_bound`), `ambiguous_remote_op`
quarantine fencing, same-task / parent-child anti-nesting (`NestedLeaseAcquisitionError`), and
`telemetry_persistable=False` (no durable telemetry rows).

```python
class PriorityResourceAllocator:
    def __init__(
        self,
        *,
        max_queue_depth: int = 64,
        aging_interval_sec: float = 10.0,
        aging_step: int = 2,
        aging_floor_by_class: dict[SchedulingClass, int] | None = None,
        max_telemetry_events: int = 256,
    ) -> None

    # Setup (register the scalar pool first; the unit pool must name it as coupled_scalar_pool)
    def register_scalar_pool(self, spec: ScalarPoolSpec) -> None
    def register_unit_pool(self, spec: UnitPoolSpec) -> None
    def set_backend_identity(self, backend_id: str, identity: str) -> None

    # Leases
    async def acquire(self, request: AllocationRequest) -> ResourceLease
    def lease(self, request: AllocationRequest) -> AsyncContextManager[ResourceLease]
    async def release(self, lease: ResourceLease) -> LeaseReleaseMetrics
    def shrink_lease_scalar(
        self, lease: ResourceLease, resource_id: ResourceId, new_units: int,
        *, min_occupied_floor: int = 1,
    ) -> None
    def plan_budget(
        self, resource_id: ResourceId, *, scheduling_class: SchedulingClass, base_priority: int,
        min_units: int = 0, max_units: int | None = None,
    ) -> BudgetHint

    # Caches, invalidation, failure handling
    async def evict_idle(
        self, resource_id: ResourceId | None = None, *, unit_id: UnitId | None = None
    ) -> int
    def invalidate_scopes(
        self, *, scope_tags: frozenset[str] | None = None,
        cause: InterruptionCause = InterruptionCause.PRIVACY_INVALIDATION,
        signal_active: bool = False, cancel_queued: bool = True, evict_cached: bool = True,
    ) -> list[asyncio.Task[bool]]
    def handle_backend_restart(
        self, *, backend_id: str = "default", new_identity: str | None = None
    ) -> int
    def quarantine_unit(
        self, resource_id: ResourceId, unit_id: UnitId, *, charged_scalar: int = 0,
        ambiguous_remote_op: bool = False,
    ) -> bool
    def clear_quarantine(
        self, resource_id: ResourceId, unit_id: UnitId, *, cached_scalar: int = 0
    ) -> bool
    async def probe_quarantined_unit(
        self, resource_id: ResourceId, unit_id: UnitId, *, timeout_sec: float = 0.0
    ) -> bool
    def halt_pool(self, resource_id: ResourceId, reason: str) -> None
    def clear_pool_halt(self, resource_id: ResourceId) -> bool
    def is_pool_halted(self, resource_id: ResourceId) -> bool

    # Introspection and shutdown
    def has_pool(self, resource_id: ResourceId) -> bool
    def backend_epoch(self, backend_id: str = "default") -> int
    def backend_identity(self, backend_id: str = "default") -> str
    def scope_invalidation_epoch(self, scope_tags: frozenset[str] = frozenset()) -> int
    def snapshot_state(self) -> dict[str, Any]
    async def aclose(self) -> None
```

- **Request shape:** `AllocationRequest` raises `ValueError` unless it carries exactly one
  `UnitDemand` and one `ScalarDemand`. `register_unit_pool` raises `ValueError` for a unit pool
  without `coupled_scalar_pool`. `acquire` raises `InfeasibleResourceDemandError` when the scalar
  demand does not name the unit pool's coupled scalar pool, when either pool is unknown, or when
  `pinned_unit` is not in the pool. `UnitDemand(count=...)` must be 1.
- **Pool specs:** `ScalarPoolSpec(resource_id, capacity, unit_name="units", reserves=())`;
  `UnitPoolSpec(resource_id, unit_ids, reserves=(), coupled_scalar_pool=None,
  release_timeout_sec=5.0, hooks=None, backend_id="default", proven_inplace_peak_bound=False)`;
  `ClassReserve(scheduling_class, reserved_units)`.
- **Request:** `AllocationRequest(requester, scheduling_class, base_priority, scalar_demands,
  unit_demands, preempt_policy="non_preemptible", allocation_preference="prefer_elastic",
  preempt_lower_priority=True, drain_grace_ms=0.0, abort_event=None, timeout_sec=None,
  wipe_on_release=False, birth_invalidation_epoch=0, scope_tags=frozenset(),
  validate_context=None, telemetry_persistable=True, parent_lease_id=None,
  track_task_ownership=True)`. `ScalarDemand(resource_id, min_units, desired_units)`;
  `UnitDemand(resource_id, count=1, pinned_unit=None, preferred_unit=None, affinity_key=None,
  reuse_eligible=None)`. `preempt_policy` is how this lease may be preempted
  (`"non_preemptible" | "graceful_yield" | "hard_abort"`); `preempt_lower_priority=False` callers
  never preempt and evict nothing but their own pinned cache. `allocation_preference="prefer_full"`
  waits for `desired_units` when it is reachable instead of degrading to `min_units`.
- **Lease:** `ResourceLease` exposes `lease_id`, `abort_event`, `preempt_event`,
  `interrupt_event`, `granted_scalar(s)`, `charged_scalar(s)`, `assigned_unit(s)`,
  `backend_epoch_for`, `interruption_cause`, `mark_active()`, `shrink_scalar(...)` and
  `set_release_disposition(*, aborted, cached_scalars, affinity_key, cache_identity, wipe_units,
  client_close_ms, reported_occupancy, ambiguous_remote_op, remote_op_id)`, which tells
  `release()` whether to cache, erase or quarantine the slot.
- **Hooks:** `ResourceLifecycleHooks` (a `Protocol`) has `confirm_unit_released` and
  `evict_cached_unit`, both `(unit_id, *, timeout_sec, backend_epoch) -> (confirmed, elapsed_ms)`,
  and `probe_quarantined_unit(unit_id, *, timeout_sec, backend_epoch, ambiguous_remote_op) ->
  (is_idle_and_fenced, cache_cleared)`; both must be True to return the slot to `available`.
- **Key value types:** `SchedulingClass` (`PERCEPTION`, `EXECUTIVE`, `WORKER`, `CONSOLIDATION`),
  `InterruptionCause` (`PRIVACY_INVALIDATION`, `AUTH_REVOCATION`, `USER_CANCEL`,
  `DEADLINE_EXCEEDED`, `BACKEND_FAILURE`, `SCHEDULER_PREEMPT`), `UnitState`, `PreemptPolicy`,
  `AllocationPreference`, `LeaseReleaseMetrics`, `BudgetHint`, `AllocationTelemetryEvent`.
  Errors: `ResourceAllocatorError` and its subclasses `AllocatorQueueFullError`,
  `InfeasibleResourceDemandError`, `LeaseAbortedError`, `NestedLeaseAcquisitionError`,
  `PoolReconciliationHaltedError`, `UnitQuarantinedError`.
- **Truthful conditional guarantees:** Reserve guarantees are conditional on healthy,
  unquarantined pool capacity. Reclaiming capacity from `cached` / `evicting` / `releasing` slots
  takes time and is distinct from immediately free capacity. Anti-nesting covers direct same-task
  re-entrancy and parent-awaiting-child lease cycles, not arbitrary external lock cycles.
- **Tests:** `tests/test_resource_allocator_prod_oracle.py` replays 600 seeded production-shape
  scenarios against a brute-force enumeration of every plan; `tests/test_resource_allocator_oracle.py`
  holds the single-pool reconciliation and pinned-safety oracles.

---

#### `InferenceQueue.slot_session` & Dynamic Budgeting (`cat_ai.runtime.inference_queue`)

`InferenceQueue` is a thin LLM adapter delegating 100% of admission, reserve isolation, preemption, quarantine, and lifecycle state to `PriorityResourceAllocator` (zero shadow admission state). Supports `scheduler_mode: "dynamic_pooled"` (default soft-affinity pooled unified KV) and `"legacy_pinned"` (safety-preserving fixed-slot rollback running over the exact same hardened lifecycle, invalidation, and interruption engine).

```python
@asynccontextmanager
async def slot_session(
    self,
    *,
    id_slot: int | None = None,
    preferred_slot: int | None = None,
    priority: int,
    prompt_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    template_overhead: int = 128,
    min_prompt_tokens: int | None = None,
    max_prompt_tokens: int | None = None,
    prefix_key: str | None = None,
    shared_prefix_tokens: int = 0,
    cache_identity: CacheEligibilityIdentity | None = None,
    context_stamp: ContextValidationStamp | None = None,
    validate_context: Callable[[], InterruptionCause | None] | None = None,
    preempt_policy: Literal["non_preemptible", "graceful_yield", "hard_abort"] = "non_preemptible",
    preemption_preference: Literal["prefer_elastic", "prefer_full"] = "prefer_elastic",
    drain_grace_ms: int = 0,
    abort_event: asyncio.Event | None = None,
    preempt_lower_priority: bool = True,
    timeout_sec: float | None = None,
    resident_tokens_on_release: int = 0,
    wipe_on_release: bool = False,
    telemetry_persistable: bool = True,
    parent_lease_id: str | None = None,
    track_task_ownership: bool = True,
) -> AsyncIterator[SlotReservation]

def plan_input_budget(
    self,
    *,
    priority: int,
    role: RoleModelConfig,
    thinking_tokens: int = 0,
    template_overhead: int = 128,
) -> InputBudgetPlan
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `id_slot` / `preferred_slot` | `int \| None` | No | `None` / `None` | Explicit pin (`id_slot`, required in `legacy_pinned`) or soft cache-affinity hint (`preferred_slot` in `dynamic_pooled`, automatically failing over if busy/quarantined). |
| `priority` | `int` | Yes | — | Lower number wins: `PRIORITY_CONTROL=0`, `PRIORITY_PERCEPTION=10`, `PRIORITY_EXECUTIVE_CONTINUATION=18`, `PRIORITY_EXECUTIVE=20`, `PRIORITY_EXECUTIVE_ASYNC=22` (all three mapped to unified `SchedulingClass.EXECUTIVE`), `PRIORITY_WORKER=30`, `PRIORITY_CONSOLIDATION=40`. |
| `prompt_tokens` / `min_prompt_tokens` / `max_prompt_tokens` | `int` / `int \| None` | Yes / No | — / `None` | Desired prompt budget and optional elastic `[min, max]` bounds for unified-KV scaling (`plan_input_budget` returns advisory `recommended_input_tokens`, `max_input_tokens`, `degraded`). |
| `output_tokens` / `thinking_tokens` / `template_overhead` | `int` | Yes / No | — / `0` / `128` | Non-negative generation, `<think>` cap, and chat-template overhead tokens. |
| `cache_identity` / `prefix_key` | `CacheEligibilityIdentity \| None` / `str \| None` | No | `None` / `None` | Security/scope cache identity (`stream_id`, `audience_revision`, `allowed_scopes`, `capture_policy`, `invalidation_epoch`) and prefix hash for safe warm slot reuse. |
| `context_stamp` / `validate_context` | `ContextValidationStamp \| None` / `Callable` | No | `None` / `None` | Immutable birth-epoch stamp and 5-checkpoint invalidation predicate checked across pre-enqueue, queued, grant, pre-dispatch/Pass 2, and release. |
| `preempt_policy` / `preemption_preference` | `Literal[...]` | No | `"non_preemptible"` / `"prefer_elastic"` | Holder yield contract (`graceful_yield` for workers, `hard_abort` for consolidation) and waiter strategy (`prefer_elastic` avoids preempting when `>= min` fits; `prefer_full` preempts `hard_abort` victims when whole-vector feasible). |
| `wipe_on_release` / `telemetry_persistable` | `bool` | No | `False` / `True` | Forces confirmed `POST /slots/:id?action=erase` on release (always set for `NO_STORE`/workers/consolidator); suppresses durable allocation telemetry when `False`. |
| `abort_event` / `timeout_sec` | `asyncio.Event \| None` / `float \| None` | No | `None` / `None` | External abort signal bridged cleanly into `SlotReservation` and optional acquisition timeout. |

- **Returns:** Async context manager yielding `SlotReservation` (`reservation_id`, `endpoint`, `id_slot`, `priority`, `reserved_tokens`, `granted_prompt_tokens`, `prefix_key`, `abort_event`, `preempt_event`, `interrupt_event`, `interruption_cause`, `acquired_at_mono`, `backend_epoch`). Call `mark_reservation_active(res)` before HTTP dispatch and `report_completion_occupancy(res, actual_tokens)` after responses (if `actual_tokens > granted`, admission halts fail-closed until reconciled). Additional lifecycle controls: `invalidate_scopes(...)`, `quarantine_slot(id_slot)`, `clear_quarantine(id_slot)`, `evict_resident_cache_async(...)`, `handle_backend_restart(...)`, and `aclose()`.
- **Exceptions:** `ValueError`, `ContextBudgetExceededError`, `SlotQuarantinedError`, `NestedLeaseAcquisitionError`, `QueueFullError`, `ReservationAbortedError`, `TimeoutError`.

```python
from cat_ai.runtime.inference_queue import PRIORITY_PERCEPTION, InferenceQueue

queue = InferenceQueue(
    parallel_slots=3,
    ctx_size=24576,
    per_slot_limit=24576,
    scheduler_mode="dynamic_pooled",
)
async with queue.slot_session(
    preferred_slot=0,
    priority=PRIORITY_PERCEPTION,
    prompt_tokens=512,
    output_tokens=1,
) as res:
    assert res.id_slot in (0, 1, 2)
```

---

#### `LlamaServerClient.chat_complete`, `chat_complete_with_thinking_cap`, `erase_slot` & `count_rendered_tokens_strict`

```python
async def chat_complete(
    self,
    *,
    messages: list[dict[str, Any]],
    model: str = "qwen3-30b-a3b",
    id_slot: int | None = None,
    max_tokens: int = 256,
    temperature: float = 0.2,
    enable_thinking: bool | None = None,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    response_format: dict[str, Any] | None = None,
    grammar: str | None = None,
    reasoning_budget: int | None = None,
    reasoning_effort: str | None = None,
    cache_prompt: bool = True,
    abort_event: asyncio.Event | None = None,
    timeout_sec: float | None = None,
    extra_params: dict[str, Any] | None = None,
) -> CompletionResult

async def chat_complete_with_thinking_cap(
    self,
    *,
    messages: list[dict[str, Any]],
    thinking_cap_tokens: int,
    model: str = "qwen3-30b-a3b",
    id_slot: int | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.3,
    response_format: dict[str, Any] | None = None,
    grammar: str | None = None,
    reasoning_effort: str | None = None,
    abort_event: asyncio.Event | None = None,
    timeout_sec: float | None = None,
    on_content_delta: Callable[[str], Awaitable[None]] | None = None,
    on_before_pass2: Callable[[], None] | None = None,
    extra_params: dict[str, Any] | None = None,
) -> CompletionResult

async def erase_slot(
    self,
    id_slot: int,
    *,
    timeout_sec: float | None = None,
) -> tuple[bool, int, float]

async def count_rendered_tokens_strict(
    self,
    *,
    messages: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    extra_suffix: str = "",
    timeout_sec: float | None = None,
    abort_event: asyncio.Event | None = None,
    allow_mock_fallback: bool = False,
) -> tuple[int, bool]
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `messages` | `list[dict[str, Any]]` | Yes | — | OpenAI-compatible `[{"role": ..., "content": ...}]` message array. |
| `thinking_cap_tokens` | `int` | Yes *(2-pass)* | — | Maximum Pass 1 reasoning tokens (`<= 0` runs a single non-thinking pass; `> 0` runs Pass 1 reasoning + Pass 2 `/apply-template` + `/completion` using native `<think>...</think>\n\n` on Qwen3 or sanitized `to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` on Muse Spark Open). |
| `model` | `str` | No | `"qwen3-30b-a3b"` | Model alias configured on `llama-server`. |
| `id_slot` | `int \| None` | No | `None` | Assigned `llama-server` KV slot (`slot_res.id_slot` from `InferenceQueue.slot_session`). |
| `max_tokens` | `int` | No | `256` / `1024` | Answer generation token cap. |
| `temperature` | `float` | No | `0.2` / `0.3` | Sampling temperature (`1.0` for Stage 1 calibrated pre-sampling logprobs). |
| `logprobs` / `top_logprobs` | `bool` / `int \| None` | No | `False` / `None` | (`chat_complete` only) Request first-token pre-sampling top logprobs. On Muse Spark Open (`template_family="auto"` auto-detected once per live client or `"muse_spark"`), `enable_thinking=False` uses `/v1/chat/completions` with `continue_final_message="content"` + `add_generation_prompt=False` so token 1 lands directly on `S`/`N`/`E` or JSON schema while preserving `message_spans` SWA checkpointing. |
| `response_format` / `grammar` | `dict[str, Any] \| None` / `str \| None` | No | `None` | JSON Schema (`{"type": "json_schema", ...}`) or raw GBNF grammar enforced during answer generation. |
| `reasoning_effort` | `str \| None` | No | `None` | Optional template reasoning-effort kwarg (e.g., `"low"`, `"medium"`, `"high"` for Muse-Glimmer). |
| `extra_params` | `dict[str, Any] \| None` | No | `None` | Optional role-level sampling overrides (e.g., `top_k`, `top_p`, `presence_penalty` from `RoleModelConfig.sampling_extra_params()`). |
| `abort_event` | `asyncio.Event \| None` | No | `None` | Setting this aborts in-flight HTTP / SSE requests immediately (`CompletionResult.aborted == True`). |
| `timeout_sec` | `float \| None` | No | `None` | Per-call timeout overriding `default_timeout` (`60.0s`). |
| `on_content_delta` | `Callable[[str], Awaitable[None]] \| None` | No | `None` | (`chat_complete_with_thinking_cap` only) Callback receiving raw Pass 2 JSON chunks for `SafeReplyStreamer`. |
| `on_before_pass2` | `Callable[[], None] \| None` | No | `None` | (`chat_complete_with_thinking_cap` only) Inter-pass Checkpoint 4 synchronous validation hook before `/apply-template` / `/completion`. |

- **Returns:**
  - `chat_complete` / `chat_complete_with_thinking_cap`: `CompletionResult` (`content`, `reasoning_content`, `finish_reason`, `id_slot`, `timings`, `first_token_top_logprobs`, `raw_usage`, `aborted`).
  - `erase_slot`: Returns `(confirmed: bool, n_erased: int, elapsed_ms: float)`. Issues `POST /slots/{id_slot}?action=erase`; when `llama-server` explicitly returns HTTP `501` because `--slot-save-path` is intentionally disabled (RAM-only KV invariant), falls back to a serialized RAM-only wipe (`POST /completion` with `prompt="."`, `n_predict=0`, `id_slot=id_slot`, `cache_prompt=False`). Any non-`501` error, wipe failure, timeout, or transport failure fails closed returning `(False, 0, elapsed_ms)` (causing the allocator to quarantine the slot conservatively).
  - `count_rendered_tokens_strict`: Exact rendered token count via `/apply-template` + `/tokenize` (`add_special=True, parse_special=True`); under offline `httpx.MockTransport` without `/apply-template` or `/tokenize`, uses deterministic `SyntheticMockTokenizer`, whereas live servers **fail closed** by raising `TokenizationUnavailableError`.
- **Exceptions:** `TokenizationUnavailableError` (live `/apply-template` or `/tokenize` failure), `httpx.HTTPStatusError` (non-2xx `llama-server` response), `httpx.RequestError` / `httpx.TimeoutException`.

```python
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.executive import executive_output_json_schema, parse_executive_output_json

async with LlamaServerClient("http://127.0.0.1:8080") as client:
    res = await client.chat_complete_with_thinking_cap(
        messages=[{"role": "user", "content": "Say hello to Alice."}],
        thinking_cap_tokens=256,
        id_slot=1,
        response_format={"type": "json_object", "schema": executive_output_json_schema()},
    )
    parsed = parse_executive_output_json(res.content)
```

---

### 3.5 Built-In Fast Executive MCP Tools (`MCPRegistry.execute_call`, `personal`, `home`)

All fast Executive tools are invoked through `MCPRegistry.execute_call` (`src/cat_ai/mcp/registry.py`), which enforces `enabled_toolsets` (driven by `McpServersConfig.enabled_executive_toolsets()`; `home` / `virtual_home` is disabled in default `config/mcp_servers.yaml` and fails closed with `PolicyDecision.DENY` / `"toolset_disabled"`, while remaining enabled in pytest via `tests/conftest.py`), canonicalizes arguments, derives `target_resource` in Python, enforces the 3-question security gate, and claims write actions atomically via `SqliteCognitiveStore.claim_action_for_execution`.

#### `MCPRegistry.execute_call`

```python
async def execute_call(
    self,
    *,
    call: DirectToolCallSpec,
    goal: GoalRecord,
    speaker_person_id: str | None,
    speaker_permission: PermissionTier,
    identity_confidence: float,
    context_tainted: bool,
    allowed_scopes: tuple[str, ...] | None = None,
    source_event_id: str | None = None,
    extra_source_ids: Sequence[str] = (),
    ephemeral: bool = False,
    effective_label: InformationLabel | None = None,
    expected_audience_revision: int | None = None,
    is_internal_goal_resume: bool = False,
    now: datetime | None = None,
) -> ToolExecutionOutcome
```

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `call` | `DirectToolCallSpec` | Yes | — | Frozen tool spec (`toolset: Literal["home", "personal"]`, `tool_name: str`, `arguments: dict[str, Any]`). Any LLM-supplied `target_resource` is overwritten by `derive_target_resource(...)`. |
| `goal` | `GoalRecord` | Yes | — | Active versioned goal owning the action (`goal_id`, `goal_version`, `stream_id`). |
| `speaker_person_id` / `speaker_permission` / `identity_confidence` | `str \| None` / `PermissionTier` / `float` | Yes | — | Caller identity re-verified against live SQLite RBAC tiers and `identity_confidence_floors`. |
| `context_tainted` | `bool` | Yes | — | Whether untrusted worker output, tainted memory, guest speech, or low-confidence input tainted the turn. |
| `allowed_scopes` | `tuple[str, ...] \| None` | No | `None` | Audience visibility scopes (recomputed fail-closed from stream situation when `None`). |
| `source_event_id` / `extra_source_ids` | `str \| None` / `Sequence[str]` | No | `None` / `()` | Lineage parent IDs checked against purge fences and recorded in `derivation_edges`. |
| `ephemeral` | `bool` | No | `False` | When `True` (or `effective_label.capture_policy == NO_STORE`), the durable side-effect gate blocks all write tools (`PolicyDecision.DENY`). |
| `effective_label` | `InformationLabel \| None` | No | `None` | Context label inherited by stored tool outputs (e.g., created reminders or pending confirmations). |
| `expected_audience_revision` | `int \| None` | No | `None` | Stream `audience_revision` snapshot that must remain unchanged at claim time. |
| `is_internal_goal_resume` | `bool` | No | `False` | Marks worker/timer re-entry using the goal owner's hand-off authority. |
| `now` | `datetime \| None` | No | `None` | Reference UTC timestamp. |

- **Returns:** `ToolExecutionOutcome` (`action: ActionRecord`, `decision: PolicyDecision`, `reason: str`, `result_payload: dict[str, Any] | None`, `pending_confirmation: PendingConfirmation | None`, `reconciled_entity: ObservedEntityState | None`, `source_event_ids: tuple[str, ...]`, `result_label: InformationLabel | None`).
- **Exceptions:** Policy denials, purge fences, CAS mismatches, and MCP timeouts do **not** raise out of `execute_call`; they transition `ActionRecord.state` to `DENIED`, `CANCELLED`, `FAILED`, or `OUTCOME_UNKNOWN` (triggering read-back reconciliation when `reconciliation_hint` is configured) and return a structured `ToolExecutionOutcome`.

```python
from cat_ai.schemas.common import PermissionTier
from cat_ai.schemas.executive import DirectToolCallSpec

goal = await engine.goals.create_goal(
    stream_id="dm:alice",
    owner_person_id="alice",
    visibility_scope="private:alice",
    summary="Check living room temperature",
)
outcome = await engine.mcp.execute_call(
    call=DirectToolCallSpec(
        toolset="home",
        tool_name="home.get_thermostat",
        arguments={"room": "living_room"},
    ),
    goal=goal,
    speaker_person_id="alice",
    speaker_permission=PermissionTier.OWNER,
    identity_confidence=0.95,
    context_tainted=False,
)
```

---

#### `personal` Toolset (`personal.create_reminder`, `personal.list_reminders`, `personal.delete_reminder`)

- **`personal.create_reminder`** (`low_impact_write`, confidence `>= 0.75`, ACL `personal.reminder:*` `household`+ `owner_scoped=True`)

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `text` | `str` | Yes | `""` | Reminder message body. |
| `at` | `str \| None` | No | `None` | Bounded (`<= 128` chars) ISO-8601 timestamp, $O(n)$ relative duration (`"in 15 minutes"`, `"1h30m"`), or wall-clock time (`"6pm"`, `"tomorrow at 9am"`). |
| `delay_sec` | `float \| None` | No | `None` | Optional finite numeric delay (`0 <= delay_sec <= 3.1536e9`, booleans rejected) overriding `at`. |

  - **Response Schema (`result_payload`):** `{"ok": True, "reminder_id": "rem_...", "delivery_id": "<uuid>", "text": str, "due_at": str, "scheduled": bool, "owner": str, "visibility_scope": str}`.
  - **Errors:** `{"ok": False, "reason": "purged_by_privacy_fence"}` if fenced mid-creation; `PolicyDecision.DENY` on `NO_STORE` turns or insufficient tier/confidence; `PolicyDecision.CONFIRM_REQUIRED` if `context_tainted=True` without a matching `PreApprovedAction` grant.

- **`personal.list_reminders`** (`read_only`, confidence `>= 0.50`, ACL `household`+ `owner_scoped=True`)
  - **Arguments:** `{}` (no arguments).
  - **Response Schema (`result_payload`):** `{"ok": True, "reminders": [{"reminder_id": str, "text": str, "due_at": str, "visibility_scope": str}, ...]}`. Legacy unlabelled reminders substitute `WITHHELD_REMINDER_TEXT`, and `ToolExecutionOutcome.result_label` folds the combined `InformationLabel` of all returned reminders.
  - **Errors:** `PolicyDecision.DENY` if caller confidence `< 0.50` or tier `< household`.

- **`personal.delete_reminder`** (`low_impact_write`, confidence `>= 0.75`, ACL `household`+ `owner_scoped=True`)

| Name | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `reminder_id` | `str` | Yes | — | Target `rem_...` identifier to cancel. |

  - **Response Schema (`result_payload`):** `{"ok": True, "deleted_id": str}` or `{"ok": False, "deleted_id": None, "reason": "not_found" | "permission_denied: ..."}`.
  - **Errors:** Cross-owner deletion by non-`owner` callers is blocked at `derive_target_resource` (`PolicyDecision.DENY`) and inside `PersonalMcpServer.invoke`.

```python
create_out = await engine.mcp.execute_call(
    call=DirectToolCallSpec(
        toolset="personal",
        tool_name="personal.create_reminder",
        arguments={"text": "Drip outdoor faucets", "at": "in 30 minutes"},
    ),
    goal=goal,
    speaker_person_id="alice",
    speaker_permission=PermissionTier.OWNER,
    identity_confidence=0.95,
    context_tainted=False,
)
```

---

#### `home` Toolset (`home.get_thermostat`, `home.set_thermostat`, `home.get_lights`, `home.toggle_light`, `home.unlock_door`, `home.disarm_alarm`)

| Tool Name | Arguments (`Name: Type = Default`) | Risk Tier & ACL | Response Schema (`result_payload`) | Errors / Policy Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `home.get_thermostat` | `room: str = "living_room"` (`"living_room"` \| `"bedroom"`) | `read_only` (`>= 0.50`); `bedroom` read=`household`, others=`guest` | `{"ok": True, "room": str, "temp_f": int, "target_f": int, "mode": str}` | `KeyError` -> `ActionState.FAILED` on unknown room; `DENY` if guest reads `bedroom`. |
| `home.set_thermostat` | `room: str = "living_room"`, `target_f: int` *(required)* | `medium_impact_write` (`>= 0.80`); `bedroom` write=`owner`, others=`household` | `{"ok": True, "room": str, "temp_f": int, "target_f": int, "mode": str}` | `TimeoutError` -> `OUTCOME_UNKNOWN` + `read_back:home.get_thermostat` reconciliation; `CONFIRM_REQUIRED` when tainted without grant. |
| `home.get_lights` | `room: str \| None = None` (`"living_room"` \| `"kitchen"` \| `"porch"` or `None` for all) | `read_only` (`>= 0.50`), read=`guest` | Single room: `{"ok": True, "room": str, "on": bool, "brightness_pct": int}`; all: `{"ok": True, "lights": dict}` | `KeyError` -> `ActionState.FAILED` on unknown room. |
| `home.toggle_light` | `room: str = "living_room"`, `on: bool = True`, `brightness_pct: int \| None` *(optional)* | `low_impact_write` (`>= 0.75`), write=`household` | `{"ok": True, "room": str, "on": bool, "brightness_pct": int}` | `TimeoutError` -> `OUTCOME_UNKNOWN` + `read_back:home.get_lights` reconciliation. |
| `home.unlock_door` | `door: str = "front"` (`"front"` \| `"back"`) | `high_risk_write` (`>= 0.90`), write=`owner` | `{"ok": True, "door": str, "locked": False}` | **Always** returns `PolicyDecision.CONFIRM_REQUIRED` (`PendingConfirmation`, 60s TTL) until approved by `owner`. |
| `home.disarm_alarm` | `{}` (no arguments) | `high_risk_write` (`>= 0.90`), write=`owner` | `{"ok": True, "armed": False}` | **Always** returns `PolicyDecision.CONFIRM_REQUIRED` (`PendingConfirmation`, 60s TTL) until approved by `owner`. |

```python
set_out = await engine.mcp.execute_call(
    call=DirectToolCallSpec(
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"room": "living_room", "target_f": 70},
    ),
    goal=goal,
    speaker_person_id="alice",
    speaker_permission=PermissionTier.OWNER,
    identity_confidence=0.95,
    context_tainted=False,
)
```

---

### 3.6 Quarantined Slot 2 Worker MCP Tools (`web_research`, `dev_tools`)

Worker toolsets implement `WorkerToolset.invoke(tool_name: str, arguments: dict[str, Any], *, job_id: str | None = None) -> dict[str, Any]` and must never be mounted on the Executive.

#### `ReadabilityFetchToolset` (`web_research.fetch_page`, `web_research.search_fixtures`)

```python
async def invoke(
    self,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    job_id: str | None = None,
) -> dict[str, Any]
```

| Tool Name | Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `web_research.fetch_page` | `url` | `str` | Yes | — | Public `http`/`https` URL (`<= 4096` chars) validated against SSRF rules before fixture lookup or pinned-IP fetch. |
| `web_research.search_fixtures` | `query` | `str` | Yes | — | Keyword query matched against registered offline fixtures (`register_fixture(url, content)`). |
| `web_research.search_fixtures` | `limit` | `int` | No | `5` | Maximum matching fixtures returned (`1..20`). |
| *(method kwarg)* | `job_id` | `str \| None` | No | `None` | Job key tracking cumulative `research_max_ingestion_tokens` (`12,000` default). |

- **Response Schema:**
  - `fetch_page`: `{"ok": True, "url": str, "title": str, "content": str, "source": "fixture" | "live", "truncated": bool, "tokens_estimated": int, "tokens_used": int, "tokens_remaining": int, "max_tokens_per_page": int, "max_ingestion_tokens": int, "provenance": "external_untrusted", "context_tainted": True}`.
  - `search_fixtures`: `{"ok": True, "query": str, "results": [{"url": str, "title": str, "snippet": str, "score": float}, ...], "truncated": bool, "tokens_estimated": int, "tokens_used": int, "tokens_remaining": int, "max_ingestion_tokens": int, "provenance": "external_untrusted", "context_tainted": True}`.
- **Error Codes / Exceptions:** Unknown `tool_name` raises `ValueError`. All runtime failures return `{"ok": False, "error": <code>, "provenance": "external_untrusted", "context_tainted": True}` where `<code>` includes `invalid_url:*`, `ssrf_blocked:*` (blocks `localhost`, `.local`, `.internal`, RFC1918, loopback, link-local, CGNAT, NAT64, Teredo, 6to4, non-canonical IPs, and redirect hops to private DNS), `live_network_disabled` (default `allow_live_network=False`), `ingestion_budget_exceeded`, `unsupported_content_type:*`, or `http_error:*`.

```python
from cat_ai.mcp.builtin_servers.readability_fetch import ReadabilityFetchToolset

toolset = ReadabilityFetchToolset(
    fixtures={"https://weather.example/tonight": "<html><title>Forecast</title><p>Low 27F.</p></html>"}
)
page = await toolset.invoke(
    "web_research.fetch_page",
    {"url": "https://weather.example/tonight"},
    job_id="job-1",
)
```

---

#### `DevReadonlyToolset` (`dev_tools.list_files`, `dev_tools.read_file`, `dev_tools.search_code`)

```python
async def invoke(
    self,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    job_id: str | None = None,
) -> dict[str, Any]
```

| Tool Name | Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dev_tools.list_files` | `path` / `glob` / `limit` | `str` / `str \| None` / `int \| None` | No | `"."` / `None` / `dev_max_results` (`50`) | List regular files inside jailed `dev_root_dir`, skipping symlinks, `.git`, `.venv`, `__pycache__`, `node_modules`, and restricted secrets (`.env*`, `*.db*`, `*.sqlite*`, `*.pem`, `*.key`). |
| `dev_tools.read_file` | `path` | `str` | Yes | — | Relative UTF-8 text file path inside `dev_root_dir`. |
| `dev_tools.read_file` | `start_line` / `end_line` | `int` / `int \| None` | No | `1` / `None` | 1-based inclusive line bounds (`<= 400` lines and `<= dev_max_file_bytes` (`65,536` B) per call). |
| `dev_tools.search_code` | `pattern` | `str` | Yes | — | Substring or linear-time `google-re2` regex (`<= 256` chars; 8 MiB RE2 program cap; 2.0s shared walk+scan deadline). |
| `dev_tools.search_code` | `path` / `literal` / `limit` | `str` / `bool` / `int \| None` | No | `"."` / `True` / `dev_max_results` (`50`) | Relative target directory/file, literal vs. RE2 regex toggle, and match cap. |

- **Response Schema:**
  - `list_files`: `{"ok": True, "root": str, "files": list[str], "truncated": bool, "read_only": True}`
  - `read_file`: `{"ok": True, "path": str, "content": str, "start_line": int, "end_line": int, "total_lines": int, "truncated": bool, "read_only": True}`
  - `search_code`: `{"ok": True, "pattern": str, "matches": [{"path": str, "line": int, "text": str}, ...], "truncated": bool, "read_only": True}`
- **Error Codes / Exceptions:** Unknown `tool_name` raises `ValueError`. Sandbox rejections return `{"ok": False, "error": <code>, "read_only": True}` with `<code>` in `{"dev_root_dir_not_configured", "path_outside_workspace_root", "restricted_path_blocked", "ignored_directory_blocked", "binary_file_not_supported", "invalid_path", "invalid_line_range", "invalid_pattern", "pattern_too_long", "invalid_regex:..."}`.

```python
from cat_ai.config import WorkerSandboxConfig
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset

dev = DevReadonlyToolset(sandbox_config=WorkerSandboxConfig(dev_root_dir="src/cat_ai"))
hits = await dev.invoke(
    "dev_tools.search_code",
    {"pattern": r"class\s+CognitiveEngine", "literal": False, "limit": 5},
)
```

---

### 3.7 Local Audio Pipeline, Revocable Playback & Audio Allocator (`cat_ai.audio`, `cat_ai.output`, `cat_ai.perception`)

#### `OutputCoordinator` Acoustic Playback Lifecycle & `AudioIngressVerifier`

```python
# cat_ai.output.coordinator.OutputCoordinator
def register_audio_sink(self, sink: AudioPlaybackSink) -> None
def unregister_audio_sink(self, sink: AudioPlaybackSink) -> None
def register_playback_epoch_listener(self, listener: PlaybackEpochListener) -> None
def unregister_playback_epoch_listener(self, listener: PlaybackEpochListener) -> None
def current_playback_epoch(self, stream_id: str) -> int
def invalidate_playback_epoch(
    self,
    stream_id: str,
    *,
    reason: str = "playback_invalidated",
    target_epoch: int | None = None,
) -> int
def revalidate_playback_ticket(self, ticket: PlaybackTicket) -> str | None
def acknowledge_playback(self, ack: PlaybackAck) -> bool

# cat_ai.perception.identity.AudioIngressVerifier
def register_session(self, adapter_session_id: str) -> str
def revoke_session(self, adapter_session_id: str) -> int
def revoke_voiceprint(self, voiceprint_id: str) -> int
def issue_attestation(self, attestation: AudioSpeakerAttestation) -> str
def consume_attestation(self, token: str | None, *, percept_id: UUID | None) -> AudioSpeakerAttestation | None
```

| Symbol / Type | Purpose & Contract |
| :--- | :--- |
| `AudioPlaybackSink` | `Callable[[OutgoingAction, PlaybackTicket], Awaitable[PlaybackAck]]` receiving finalized, schema-validated, receipt-grounded outputs only (`A-C4`). |
| `PlaybackTicket` | Frozen per-delivery envelope `(playback_id, turn_token, delivery_id, target_stream_id, playback_epoch, audience_revision, label, source_ids, expires_at, authorization)`. Re-validated before synthesis, PCM enqueue, and playback commitment (`A-C3`). |
| `PlaybackAck` | Frozen terminal outcome `(playback_id, target_stream_id, delivery_id, playback_epoch, status: "completed" \| "interrupted" \| "failed", delivered_text, reason)`. Reminders stay `DUE` until `"completed"` after final device emission (`P8`). |
| `AudioIngressVerifier` | Process-local one-shot registry exposed at `engine.identity.audio_ingress`. Any unverified `channel="local_audio"` `Percept` fails closed to `UNTRUSTED` / `identity_basis="unverified"`; attested matches cap at `VOICEPRINT_MAX_CONFIDENCE = 0.85` with `identity_basis="voice_attribution"`. |

---

#### `RealtimeAudioSeam`, `AudioRoomAdapter`, `AudioOutputSink` & `VoiceTemplateStore`

```python
from cat_ai.audio import (
    AudioOutputSink,
    AudioRoomAdapter,
    RealtimeAudioSeam,
    VoiceTemplateStore,
)
```

| Class | Key Methods & Invariants |
| :--- | :--- |
| `RealtimeAudioSeam` | `start(run_consumer_loop=True)`, `stop()`, `set_listening_mode(mode)`, `mute()`, `unmute()`, `on_device_reset(reason=...)`, `record_aec_probe(result)`, `drain_utterances()`, `next_utterance(timeout=...)`. Owns preallocated SPSC capture & epoch-gated playback rings (`Zero asyncio.Queue`), CPU VAD/barge-in emitting `LocalPlaybackInterruptSignal`, and AEC verification failing closed to half-duplex/PTT. |
| `AudioRoomAdapter` | `start(run_consumer_loop=True, run_utterance_loop=True)`, `stop()`, `process_utterance(session)`, `is_utterance_stale(session)`, `mute()` / `unmute()` / `on_device_reset()`. Enforces `physical_audience_unverified=True` & `CapturePolicy.NO_STORE` on startup; runs parallel STT + attribution on immutable `UtteranceSession`s, drops silence artifacts, rate-limits unaddressed ambient speech, and preserves `captured_at_wall`. |
| `AudioOutputSink` | `start()`, `stop()`, `poll_playback_events()`, `async __call__(action, ticket) -> PlaybackAck`. Splits finalized text via `split_sentences()`, runs primary + optional fallback TTS with post-synthesis ticket revalidation, resamples to device rate, and awaits exact `PlaybackCompletionEvent` per `playback_id`. |
| `VoiceTemplateStore` | `open()`, `close()`, `enroll(person_id, embedding, *, enrolled_by, embedding_model="spectral-v1", cognitive_store=..., allow_unverified_actor=False)`, `revoke(*, revoked_by, voiceprint_id=None, person_id=None, cognitive_store=..., audio_ingress=None)`, `list_active_templates(...)`, `list_metadata(include_revoked=False)`. Enforces `0o600` file perms, `PRAGMA secure_delete=ON`, case-insensitive `voiceprint_id`, `OWNER` checks, WAL truncation on revoke, and zero raw PCM storage. |

---

#### `AudioResourceManager`, `validate_audio_device_mapping` & Allocator-Backed Engine Wrappers (`cat_ai.audio.allocator`)

```python
def validate_audio_device_mapping(
    device: Literal["cpu", "cuda"],
    device_index: int = 0,
    *,
    env: Mapping[str, str] | None = None,
    require_explicit_cuda_mapping: bool = True,
    expected_visible_id: str | None = None,
    expected_pci_bus_id: str | None = None,
    available_cuda_devices: Sequence[str] | Mapping[str, str] | None = None,
) -> AudioDeviceDescriptor

class AudioResourceManager:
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
    ) -> AudioResourceManager

    def register_resident_model(self, allocation: ResidentModelAllocation) -> None
    def unregister_resident_model(self, role: AudioWorkloadRole) -> ResidentModelAllocation | None
    def wrap_stt(self, engine: SttEngine, *, ..., require_native_sync: bool = False) -> AllocatedSttEngine
    def wrap_speaker_verifier(self, verifier: SpeakerVerifier, *, ..., fail_closed_on_timeout: bool = True, require_native_sync: bool = False) -> AllocatedSpeakerVerifier
    def wrap_tts(self, engine: TtsEngine, *, role: Literal["tts", "tts_fallback"] = "tts", ..., require_native_sync: bool = False) -> AllocatedTtsEngine
    async def reconcile_quarantined_units(self, *, timeout_sec: float = 0.0) -> dict[str, dict[str, bool]]
    async def wait_pending_releases(self, *, timeout_sec: float = 5.0) -> bool
    def snapshot_accounting(self) -> AudioAccountingSnapshot
    async def aclose(self, *, drain_timeout_sec: float = 2.0) -> None
```

| Parameter / Concept | Type | Description |
| :--- | :--- | :--- |
| `allocator` | `PriorityResourceAllocator` | Shared allocator (e.g., `engine.inference_queue.allocator`). Registers one isolated `(audio:<dev>:worker, audio:<dev>:transient_mib)` pair per distinct device with zero impact on LLM `(slot, kv_tokens)` pools. |
| Priority & Reserves | `PERCEPTION` (`10`) / `EXECUTIVE` (`18`) / `WORKER` (`30`) | All `non_preemptible` with disjoint reserves (`default: 3 workers, 1 PERCEPTION + 1 EXECUTIVE`) so speaker-ID (`WORKER`, aging floor `20`) can never starve STT or TTS. |
| Native-Completion Hooks | `AudioPoolLifecycleHooks` | Each unit owns one `ThreadPoolExecutor(max_workers=1)`. On task cancellation or timeout, the caller exits promptly while the unit stays `"releasing"` (or `"quarantined"` past `release_timeout_sec`) with its scalar charge intact until the native thread exits, discarding late results (`StaleAudioJobError`). |
| `ResidentModelAllocation` | `FrozenModel` | Tracks static resident RAM/VRAM separately from transient pool leases, enforcing `resident + transient_pool_capacity <= total_memory_mib` and rejecting cross-device overwrites without explicit `unregister_resident_model()`. |

- **Exceptions:** `AudioDeviceMappingError` (invalid/masked/unmapped/ambiguous CPU or CUDA device), `StaleAudioJobError` (job or late native output discarded due to stale session/listening/device/playback generation), `ValueError` (infeasible role reserves or resident budget overflow), `KeyError` (`pool_for_role` called for a disabled/unmapped role), `TypeError` (`require_native_sync=True` passed an async-only engine lacking `transcribe_sync` / `verify_sync` / `synthesize_sentence_sync`).

```python
from cat_ai.audio import (
    AudioResourceManager,
    ResidentModelAllocation,
    SpectralSpeakerVerifier,
    validate_audio_device_mapping,
)
from cat_ai.config import load_config
from cat_ai.runtime.resource_allocator import PriorityResourceAllocator

cfg = load_config("config")
allocator = PriorityResourceAllocator(max_queue_depth=32)
async with AudioResourceManager.from_audio_config(
    allocator=allocator,
    audio_config=cfg.audio,
) as audio_mgr:
    cpu = validate_audio_device_mapping("cpu", 0)
    audio_mgr.register_resident_model(
        ResidentModelAllocation(
            role="speaker_id",
            model_name="spectral-v1",
            device=cpu,
            resident_ram_mib=32,
        )
    )
    verifier = audio_mgr.wrap_speaker_verifier(
        SpectralSpeakerVerifier(cfg.audio.speaker_id),
        require_native_sync=True,
    )
    acct = audio_mgr.snapshot_accounting()
```

---

### 3.8 CLI Reference

#### `python -m cat_ai.main` & `cat-ai-sim`

```bash
.venv/bin/python -m cat_ai.main [--db PATH] [--config-dir DIR] [--profile NAME] [--no-consolidation] [--sim] [--log-level {DEBUG,INFO,WARNING,ERROR}]
.venv/bin/cat-ai-sim [--db PATH] [--config-dir DIR] [--profile NAME]
```

| Flag | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--db` | `Path` | No | `data/cat_ai.db` (`data/cat_ai_sim.db` in `cat-ai-sim`) | SQLite database path. |
| `--config-dir` | `Path` | No | `config` | YAML configuration directory. |
| `--profile` | `str \| None` | No | `None` (`CAT_AI_PROFILE` / `active_profile`) | Model profile override from `config/models.yaml` (e.g., `profile_a_4090_glimmer`). |
| `--no-consolidation` | `flag` | No | `False` | (`cat_ai.main` only) Disable background idle Slot 2 consolidation loop. |
| `--sim` | `flag` | No | `False` | (`cat_ai.main` only) Launch interactive multi-speaker simulator (`/dm`, `/room`, `/capture`, `/watch`, `/sleep`, `/forget`, `/resume`, `/state`, `/goals`, `/quit`). |
| `--log-level` | `str` | No | `INFO` | (`cat_ai.main` only) `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |

- **Output / Exit Codes:** Runs until `SIGINT`/`SIGTERM` (or `/quit` / EOF in simulator), closes SQLite and worker tasks cleanly, and exits `0` (`2` on invalid CLI flags).

```bash
.venv/bin/python -m cat_ai.main --sim --profile profile_a_4090_glimmer --db data/review_sim.db --config-dir config
```

---

#### `cat-ai-eval`

```bash
.venv/bin/cat-ai-eval [--runner {mock,micro_gate,baseline,both}] [--split {calibration,test}] [--mode {closed_loop,teacher_forced}] [--dataset-dir DIR] [--config-dir DIR] [--profile NAME] [--base-url URL] [--model NAME] [--show-errors] [--allow-test-error-inspection] [--json-out PATH]
```

| Flag | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--runner` | `str` | No | `mock` | `mock` (offline heuristic), `micro_gate` (Stage 0+1), `baseline` (single-MoE), or `both`. |
| `--split` | `str` | No | `test` | Dataset split under `--dataset-dir` (`calibration` or `test`). |
| `--mode` | `str` | No | `closed_loop` | `closed_loop` (predicted `E` mutates latch/history) or `teacher_forced`. |
| `--dataset-dir` / `--config-dir` | `Path` | No | `tests/eval_conversations` / `config` | Evaluation JSONL root and config directory. |
| `--profile` | `str \| None` | No | `None` | Model profile override (resolves default `--base-url`, `--model`, and `salience.yaml` `profile_thresholds`). |
| `--base-url` / `--model` | `str \| None` | No | From active profile | Live `llama-server` URL and model alias (used when `--runner != mock`). |
| `--show-errors` | `flag` | No | `False` | Print per-turn false-interrupt / missed-engage table. |
| `--allow-test-error-inspection` | `flag` | No | `False` | Required guard to allow `--show-errors` or JSON `error_records` export on `--split test`. |
| `--json-out` | `Path \| None` | No | `None` | Optional path to write serialized `list[EvalReport]` JSON. |

- **Output / Errors:** Prints Rich summary table with `fp_per_100_ambient`, `fn_rate` Wilson 95% CIs, latency percentiles, and Cohen's kappa. Raises `SystemExit` (non-zero) if `--show-errors` is combined with `--split test` without `--allow-test-error-inspection`.

```bash
.venv/bin/cat-ai-eval --runner mock --split calibration --mode closed_loop --show-errors
```

---

#### `cat-ai-probes`

```bash
.venv/bin/cat-ai-probes [--config-dir DIR] [--profile NAME] [--base-url URL] [--model NAME] [--probe {all,vram,logprobs,prefix,thinking,contention,kv_pool,slot2_contention,dynamic_context} ...] [--contention-samples INT] [--json-out PATH]
```

| Flag | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--config-dir` | `Path` | No | `config` | YAML config directory (resolves default `--base-url` and `--model`). |
| `--profile` | `str \| None` | No | `None` | Model profile override from `config/models.yaml` (e.g., `profile_a_4090_glimmer`). |
| `--base-url` / `--model` | `str \| None` | No | From active profile | Override `llama-server` endpoint URL or model alias. |
| `--probe` | `list[str]` | No | `["all"]` | One or more probes: `all`, `vram`, `logprobs`, `prefix`, `thinking`, `contention`, `kv_pool`, `slot2_contention`, `dynamic_context`. |
| `--contention-samples` | `int` | No | `50` | Sample count for `contention`, `slot2_contention`, and `dynamic_context` latency distributions. |
| `--json-out` | `Path \| None` | No | `None` | Write full JSON probe telemetry report to disk. |

- **Output / Errors:** Prints Rich probe summary table and optional JSON report. Exits `1` (`SystemExit(1)`) if `llama-server` is unreachable or probe assertions fail, printing the exact `llama-server` launch command from `ServerLaunchConfig.build_command(...)`. Use `tools/live_gate.sh [OUT_DIR] [PROFILE]` (with optional `PROBES=...` and `RUN_CALIBRATION_EVAL=1`) for trap-guarded live GPU verification (requires zero running `llama-server` processes and `< 3,000 MiB` baseline desktop VRAM).

```bash
.venv/bin/cat-ai-probes --probe vram logprobs slot2_contention dynamic_context --json-out data/probes.json
```

---

#### `cat-ai-voice-enroll`

```bash
.venv/bin/cat-ai-voice-enroll enroll --db PATH --person-id ID --enrolled-by OWNER_ID --wav PATH [--templates-db PATH]
.venv/bin/cat-ai-voice-enroll list [--templates-db PATH] [--all]
.venv/bin/cat-ai-voice-enroll revoke --db PATH --revoked-by OWNER_ID [--voiceprint-id ID | --person-id ID] [--templates-db PATH]
```

| Subcommand & Flag | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--templates-db` | `Path` | No | `data/voice_templates.db` | Owner-only (`0o600`) SQLite voiceprint template database (never persists raw WAV/PCM). |
| `enroll --db` | `Path` | Yes | — | `cat-ai` SQLite DB used to verify `--enrolled-by` holds `PermissionTier.OWNER` and bind `local_audio` identity. |
| `enroll --person-id` / `--enrolled-by` | `str` | Yes | — | Target speaker `person_id` and authorizing `OWNER` `person_id`. |
| `enroll --wav` | `Path` | Yes | — | 16-bit mono/stereo PCM WAV (`>= 800 ms` voiced speech); resampled in RAM and discarded immediately after embedding extraction. |
| `list --all` | `flag` | No | `False` | Include revoked template rows in redacted JSON metadata output (embedding vectors are never printed). |
| `revoke --db` / `--revoked-by` | `Path` / `str` | Yes | — | `cat-ai` SQLite DB and authorizing `OWNER` `person_id`; deletes `local_audio` bindings, wipes template blobs under `secure_delete=ON`, and runs `PRAGMA wal_checkpoint(TRUNCATE)`. |
| `revoke --voiceprint-id` / `--person-id` | `str \| None` | No | `None` | Restrict revocation to one `voiceprint_id` or all templates for one `person_id` (omit both to revoke all). |

- **Output / Exit Codes:** Prints structured JSON status (`status`, `voiceprint_id`, `raw_audio_persisted: false` on enroll; metadata list on `list`; `revoked_count` on `revoke`) and exits `0` (`2` on permission error, invalid WAV/duration, or CLI error).

```bash
.venv/bin/cat-ai-voice-enroll enroll --db data/cat_ai.db --person-id alice --enrolled-by alice --wav sample.wav
.venv/bin/cat-ai-voice-enroll list --templates-db data/voice_templates.db
```
