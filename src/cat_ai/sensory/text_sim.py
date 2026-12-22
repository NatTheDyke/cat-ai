"""
Interactive Multi-Speaker Ambient Room & Private DM CLI Simulator (cat-ai-sim).

Concurrent v2.3 input loop (ADD-4 / P10):
- Percepts are dispatched via `engine.submit_percept(percept)` instead of blocking
  the CLI prompt behind slow Executive decode or MCP calls, so typing `@cat quiet`,
  `@cat cancel`, `@cat yes`, or `/forget` while the Executive is decoding immediately
  invokes the fast Stage 0 control / interrupt lane.

Commands:
  alice: <message>          Speak as Alice in the current room
  bob: <message>            Speak as Bob in the current room
  charlie: <message>        Speak as Charlie (guest) in the current room
  /dm <speaker>: <message>  Send a private 1-on-1 DM (audience_mode=private_dm)
  /room <name>              Switch active room stream (default: room:living_room)
  /capture <mode>           Set stream CapturePolicy (normal | private_only | no_store)
  /watch <owner> <h1,h2> | <desc>  Register a WatchItem in AttentionAgenda
  /sleep                    Trigger forced Slot 2 consolidation across pending STM events
  /forget [N]               Atomically purge last N events + derived state in current stream
  /resume                   Clear SpeechStop playback suppression & deliver due reminders
  /state                    Show WorldState present snapshot & active WatchItems
  /goals                    Show active goals & pending confirmations
  /quit                     Shut down cleanly
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from rich.console import Console

from cat_ai.config import load_config
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import CapturePolicy, InformationLabel, Modality, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import WatchItem

LineReader = Callable[[str], Awaitable[str]]


async def _default_read_line(prompt: str) -> str:
    return await asyncio.to_thread(input, prompt)


async def run_cli_simulator(
    *,
    db_path: Path,
    config_dir: Path,
    profile: str | None = None,
    read_line: LineReader | None = None,
    llama_client: LlamaServerClient | None = None,
    console: Console | None = None,
) -> None:
    console = console or Console()
    line_reader = read_line or _default_read_line
    current_stream = "room:living_room"

    stream_open: dict[str, bool] = {}
    stream_buf: dict[str, list[str]] = {}
    dispatched_tasks: set[asyncio.Task[OutgoingAction | None]] = set()

    async def _print_delta(stream_id: str, delta: str) -> None:
        if not stream_open.get(stream_id):
            console.print(f"[bold magenta]cat-ai -> {stream_id}[/bold magenta]: ", end="")
            stream_open[stream_id] = True
            stream_buf[stream_id] = []
        stream_buf.setdefault(stream_id, []).append(delta)
        console.print(delta, end="", highlight=False)

    async def _on_stream_end(stream_id: str, aborted: bool) -> None:
        if aborted and stream_open.pop(stream_id, False):
            stream_buf.pop(stream_id, None)
            console.print(" [yellow][stopped][/yellow]")

    async def _print_output(action: OutgoingAction) -> None:
        if stream_open.pop(action.target_stream_id, False):
            streamed_text = "".join(stream_buf.pop(action.target_stream_id, []))
            console.print("")  # Finish streamed line
            if action.text and action.text != streamed_text:
                console.print(
                    f"[bold yellow]cat-ai correction -> {action.target_stream_id}[/bold yellow]: "
                    f"{action.text}"
                )
        else:
            stream_buf.pop(action.target_stream_id, None)
            tag = f"[bold magenta]cat-ai -> {action.target_stream_id}[/bold magenta]"
            if action.text:
                console.print(f"{tag}: {action.text}")
            elif action.verbatim_block:
                console.print(f"{tag}:")
        if action.verbatim_block:
            console.print(action.verbatim_block, markup=False, highlight=False)

    def _on_task_done(task: asyncio.Task[OutgoingAction | None]) -> None:
        dispatched_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            console.print(f"[bold red]cat-ai turn error:[/bold red] {exc}")

    exited_via_eof = False
    loaded_cfg = load_config(config_dir, profile_override=profile) if profile else None
    async with CognitiveEngine(
        db_path=db_path,
        config=loaded_cfg,
        config_dir=config_dir,
        llama_client=llama_client,
    ) as engine:
        engine.register_stream_sink(_print_delta, on_end=_on_stream_end)
        engine.register_output_sink(_print_output)
        engine.configure_stream(current_stream, audience_mode="partial_unknown")
        engine.configure_stream(
            "dm:alice", audience_mode="private_dm", known_audience_ids=("alice",)
        )

        console.print("[bold cyan]cat-ai Phase 2 Multi-Speaker Room Simulator (v2.3)[/bold cyan]")
        console.print(
            "Format: `alice: hello` | `/dm alice: secret` | `/watch alice wed,drinks | Paper due Wed` "
            "| `/sleep` | `/forget` | `/resume` | `/state` | `/goals` | `/quit`"
        )

        while True:
            try:
                raw = await line_reader(f"[{current_stream}] > ")
            except (EOFError, KeyboardInterrupt):
                exited_via_eof = True
                break
            line = raw.strip()
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line.startswith("/room "):
                name = line.split(maxsplit=1)[1].strip()
                current_stream = name if ":" in name else f"room:{name}"
                await engine.update_stream_config(current_stream, audience_mode="partial_unknown")
                console.print(f"Switched to {current_stream}")
                continue
            if line.startswith("/capture "):
                mode = CapturePolicy(line.split(maxsplit=1)[1].strip())
                await engine.update_stream_config(current_stream, capture_policy=mode)
                console.print(f"Set {current_stream} capture_policy={mode.value}")
                continue
            if line == "/resume":
                delivered = await engine.resume_stream_playback(current_stream)
                console.print(f"Resumed playback on {current_stream} (delivered {delivered} due reminder(s))")
                continue
            if line == "/state":
                console.print(engine.world_state.format_present_snapshot(current_stream))
                ag = engine.agenda.active_agenda()
                console.print(f"Active WatchItems ({len(ag.items)}):")
                for w in ag.items:
                    console.print(f"  - [{w.visibility_scope} / {w.delivery_policy}] {w.description}")
                continue
            if line == "/goals":
                _, block = engine.goals.assign_handles(current_stream)
                console.print(f"Active goals:\n{block}")
                confs = engine.goals.pending_confirmations_for_stream(current_stream)
                console.print(f"Pending confirmations: {len(confs)}")
                for c in confs:
                    console.print(
                        f"  - {c.action_summary} (approvers={c.required_approver_ids}, reason={c.reason})"
                    )
                continue
            if line == "/sleep" or line.startswith("/sleep "):
                parts = line.split()
                max_batches = 20
                if len(parts) > 1:
                    try:
                        max_batches = max(int(parts[1]), 1)
                    except ValueError:
                        console.print("[yellow]Usage: /sleep [max_batches][/yellow]")
                        continue
                rep = await engine.consolidator.run_once(force=True, max_batches=max_batches)
                console.print(
                    f"Consolidation complete: batches={rep.batches_committed}/{rep.batches_attempted}, "
                    f"events={rep.events_consolidated}, beliefs={rep.beliefs_written} "
                    f"(superseded={rep.beliefs_superseded}, contested={rep.beliefs_contested}), "
                    f"episodes={rep.episodes_written}, conflicts={rep.conflicts_emitted}"
                )
                continue
            if line.startswith("/forget"):
                parts = line.split()
                n = int(parts[1]) if len(parts) > 1 else 1
                rep = await engine.forget_last_in_stream(current_stream, count=n)
                console.print(f"Purged: {rep}")
                continue
            if line.startswith("/watch ") and "|" in line:
                head, desc = line[7:].split("|", maxsplit=1)
                head_parts = head.strip().split()
                owner = head_parts[0].lower()
                hints = (
                    tuple(h.strip() for h in head_parts[1].split(",") if h.strip())
                    if len(head_parts) > 1
                    else ()
                )
                item = WatchItem(
                    owner_person_id=owner,
                    visibility_scope=f"private:{owner}",
                    delivery_policy="private_dm_only",
                    description=desc.strip()[:160],
                    match_hints=hints,
                    priority="high",
                    # The console operator states this watch for its owner: an explicit label,
                    # since an unlabelled watch counts as unclassified (tainted).
                    label=InformationLabel(
                        visibility_constraints=(f"private:{owner}",),
                        capture_policy=CapturePolicy.PRIVATE_ONLY,
                        provenance="user_stated",
                        context_tainted=False,
                        retention_class="derived",
                        content_expires_at=None,
                        source_ids=(),
                    ),
                )
                await engine.agenda.add_watch_item(item)
                console.print(f"Added private WatchItem for {owner}: {item.description}")
                continue

            stream_id = current_stream
            is_dm = False
            if line.startswith("/dm "):
                is_dm = True
                line = line[4:].strip()

            if ":" not in line:
                console.print("[yellow]Prefix messages with speaker, e.g. `alice: hello`[/yellow]")
                continue

            speaker_raw, text = line.split(":", maxsplit=1)
            speaker = speaker_raw.strip().lower()
            text = text.strip()
            if is_dm:
                stream_id = f"dm:{speaker}"
                await engine.update_stream_config(
                    stream_id, audience_mode="private_dm", known_audience_ids=(speaker,)
                )

            percept = Percept(
                timestamp=utc_now(),
                stream_id=stream_id,
                modality=Modality.TEXT,
                source=SourceHint(
                    channel="cli_sim", external_id=speaker, display_name=speaker.title()
                ),
                content=text,
                signals=AttentionSignals(is_private_channel=is_dm),
            )
            # Non-blocking dispatch: immediately return to prompt so interrupts execute mid-decode!
            task = await engine.submit_percept(percept)
            dispatched_tasks.add(task)
            task.add_done_callback(_on_task_done)

        if exited_via_eof:
            await engine.wait_idle()
        else:
            for task in list(dispatched_tasks):
                if not task.done():
                    task.cancel()
            if dispatched_tasks:
                await asyncio.gather(*dispatched_tasks, return_exceptions=True)


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run cat-ai Phase 2 CLI room simulator.")
    parser.add_argument("--db", type=Path, default=Path("data/cat_ai_sim.db"))
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    asyncio.run(
        run_cli_simulator(db_path=args.db, config_dir=args.config_dir, profile=args.profile)
    )


if __name__ == "__main__":
    cli_main()
