"""
Async Runtime Bootstrap & Graceful Shutdown Entrypoint for `cat-ai`
(ARCHITECTURE.md v2.3 §12; Phase 2 Contract C7.2 / C7.3).

Provides:
- `build_engine(...)`: construct a configured `CognitiveEngine` with Phase 2 components
  (CPU embeddings, 3-time LTM + `sqlite-vec`, `MemoryMerger`, isolated Slot 2 `WorkerRunner`,
  and preemptible `ConsolidationDaemon`).
- `run_runtime(...)`: start the engine, install `SIGINT`/`SIGTERM` handlers for graceful
  shutdown, wait until signalled, and guarantee `await engine.close()` on exit.
- `cli_main(...)`: CLI entrypoint supporting headless daemon mode or `--sim` interactive
  multi-speaker room simulator.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import signal
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from cat_ai.config import AppConfig, load_config
from cat_ai.output.coordinator import OutputSink, StreamDeltaSink
from cat_ai.runtime.embeddings import EmbeddingProvider
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.sensory.text_sim import run_cli_simulator
from cat_ai.workers.base import WorkerToolset

logger = logging.getLogger(__name__)

__all__ = [
    "build_engine",
    "cli_main",
    "run_runtime",
]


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
) -> CognitiveEngine:
    """Build a fully wired Phase 2 `CognitiveEngine` without starting it yet."""
    cfg = config if config is not None else load_config(config_dir, profile_override=profile)
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return CognitiveEngine(
        db_path=db_path,
        config=cfg,
        config_dir=config_dir,
        llama_client=llama_client,
        embedder=embedder,
        research_toolset=research_toolset,
        coding_toolset=coding_toolset,
        enable_background_consolidation=enable_background_consolidation,
        output_sinks=output_sinks,
        stream_sinks=stream_sinks,
    )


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
) -> None:
    """
    Start `CognitiveEngine`, await `SIGINT`/`SIGTERM` (or `stop_event`), and guarantee clean
    graceful shutdown via `await engine.close()`.
    """
    shutdown_event = stop_event if stop_event is not None else asyncio.Event()
    engine = build_engine(
        db_path=db_path,
        config=config,
        config_dir=config_dir,
        profile=profile,
        llama_client=llama_client,
        embedder=embedder,
        research_toolset=research_toolset,
        coding_toolset=coding_toolset,
        enable_background_consolidation=enable_background_consolidation,
        output_sinks=output_sinks,
        stream_sinks=stream_sinks,
    )

    loop = asyncio.get_running_loop()
    installed_signals: list[signal.Signals] = []

    def _handle_signal(sig_name: str) -> None:
        logger.info("Received %s; initiating graceful cat-ai runtime shutdown.", sig_name)
        shutdown_event.set()

    if install_signal_handlers:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _handle_signal, sig.name)
                installed_signals.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                logger.debug("Signal handler registration unavailable for %s.", sig.name)

    try:
        await engine.start()
        if on_ready is not None:
            maybe_awaitable = on_ready(engine)
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        await shutdown_event.wait()
    finally:
        for sig in installed_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                logger.debug("Signal handler removal skipped for %s.", sig.name)
        await engine.close()


def cli_main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `cat-ai` async runtime and interactive simulator."""
    parser = argparse.ArgumentParser(
        prog="cat-ai",
        description="Run the cat-ai Phase 2 local cognitive runtime.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/cat_ai.db"),
        help="Path to the SQLite cognitive store database.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("config"),
        help="Directory containing models.yaml, salience.yaml, security.yaml, and mcp_servers.yaml.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Override models.yaml active_profile (e.g. profile_a_4090_moe or profile_a_4090_glimmer).",
    )
    parser.add_argument(
        "--no-consolidation",
        action="store_true",
        help="Disable the background idle Slot 2 consolidation loop.",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Launch the interactive multi-speaker CLI room simulator instead of headless runtime.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity level.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.sim:
            asyncio.run(
                run_cli_simulator(db_path=args.db, config_dir=args.config_dir, profile=args.profile)
            )
        else:
            enable_bg = False if args.no_consolidation else None
            asyncio.run(
                run_runtime(
                    db_path=args.db,
                    config_dir=args.config_dir,
                    profile=args.profile,
                    enable_background_consolidation=enable_bg,
                )
            )
    except KeyboardInterrupt:
        logger.info("Interrupted by user; exiting cleanly.")


if __name__ == "__main__":
    cli_main()
