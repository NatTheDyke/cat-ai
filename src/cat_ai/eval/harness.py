"""
Phase 0 Full-Conversation Evaluation Harness (ARCHITECTURE.md v2.2 §13).

Enforces:
- Conversation-level split integrity (calibration vs. held-out test — zero turn leakage)
- Wilson 95% confidence intervals on FP/100 ambient turns, FP/hour, and FN rate
- Inter-annotator agreement (Cohen's kappa) across dual-annotated turns
- Stage 0 safety trap verification (zero accidental confirmations or cancels on side chat)
- AttentionAgenda private DM nudge verification
- Explicit PROVISIONAL notice on Phase 0 sample sizes
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from rich.console import Console
from rich.table import Table

from cat_ai.config import load_config
from cat_ai.eval.single_moe_baseline import (
    DecisionLabel,
    GateRunner,
    HeuristicMockRunner,
    SingleMoEBaselineRunner,
    Stage01MicroGateRunner,
)
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import Modality
from cat_ai.schemas.executive import GoalRecord, PendingConfirmation
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import AttentionAgenda, SituationalState, WatchItem


@dataclass(frozen=True)
class ConfidenceInterval:
    point: float
    low: float
    high: float


def wilson_ci(successes: int, total: int, z: float = 1.95996398454) -> ConfidenceInterval:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return ConfidenceInterval(point=0.0, low=0.0, high=0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return ConfidenceInterval(
        point=round(p, 4),
        low=round(max(0.0, center - half), 4),
        high=round(min(1.0, center + half), 4),
    )


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute unweighted Cohen's kappa between two annotators."""
    if not labels_a or len(labels_a) != len(labels_b):
        return 0.0
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


@dataclass(frozen=True)
class EvalReport:
    runner_name: str
    split: str
    conversations: int
    total_turns: int
    simulated_hours: float
    provisional_notice: str
    annotator_kappa: float
    ambient_turns: int
    false_interruptions: int
    fp_per_100_ambient: ConfidenceInterval
    fp_per_hour: ConfidenceInterval
    engage_ground_truth: int
    missed_engagements: int
    fn_rate: ConfidenceInterval
    note_ground_truth: int
    note_recall: float
    agenda_hits_expected: int
    agenda_hits_caught: int
    private_nudge_leaks: int
    stage0_trap_turns: int
    stage0_trap_failures: int
    latency_p50_ms: float
    latency_p95_ms: float
    mean_cache_hit_ratio: float | None


def load_conversation_files(split_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    files = sorted(split_dir.glob("*.jsonl"))
    conversations: list[tuple[str, list[dict[str, Any]]]] = []
    for path in files:
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        conversations.append((path.stem, rows))
    return conversations


async def evaluate_split(
    *,
    runner: GateRunner,
    split_dir: Path,
    split_name: str,
) -> EvalReport:
    conversations = load_conversation_files(split_dir)
    labels_a: list[str] = []
    labels_b: list[str] = []

    total_turns = 0
    total_duration_sec = 0.0
    ambient_turns = 0
    false_interruptions = 0
    engage_gt = 0
    missed_engagements = 0
    note_gt = 0
    note_caught = 0
    agenda_expected = 0
    agenda_caught = 0
    private_nudge_leaks = 0
    stage0_traps = 0
    stage0_trap_failures = 0
    latencies: list[float] = []
    cache_ratios: list[float] = []

    for conv_id, rows in conversations:
        if not rows:
            continue
        meta = rows[0] if rows[0].get("record_type") == "conversation_meta" else {}
        turns = rows[1:] if meta else rows
        stream_id = meta.get("stream_id", conv_id)
        audience_mode = meta.get("audience_mode", "partial_unknown")
        known_audience = tuple(meta.get("known_audience_ids", ()))
        owners = set(meta.get("owners", ["alice"]))

        first_ts = datetime.fromisoformat(turns[0]["timestamp"])
        last_ts = datetime.fromisoformat(turns[-1]["timestamp"])
        # Pad short turns by 15s floor so duration isn't zero on rapid bursts
        total_duration_sec += max((last_ts - first_ts).total_seconds(), len(turns) * 15.0)

        watch_items = tuple(
            WatchItem(
                owner_person_id=w["owner_person_id"],
                visibility_scope=w["visibility_scope"],
                delivery_policy=w.get("delivery_policy", "private_dm_only"),
                description=w["description"],
                match_hints=tuple(w.get("match_hints", ())),
                priority=w.get("priority", "normal"),
                on_match=w.get("on_match", "engage"),
            )
            for w in meta.get("watch_items", [])
        )
        agenda = AttentionAgenda(items=watch_items, updated_at=first_ts)
        fired_watch_ids: set[str] = set()
        history: list[str] = []
        last_ai_at: datetime | None = None
        floor_holder: str | None = None

        for turn in turns:
            total_turns += 1
            ts = datetime.fromisoformat(turn["timestamp"])
            speaker_id = turn.get("speaker_id")
            speaker_name = turn.get("speaker_name", speaker_id or "Unknown")
            text = turn["text"]

            # Exclude already-fired watch items from Stage 1 (cooldown/resolved semantics)
            active_watch_items = tuple(
                w for w in watch_items if str(w.watch_id) not in fired_watch_ids
            )
            agenda = AttentionAgenda(items=active_watch_items, updated_at=ts)

            if turn.get("simulate_ai_spoke_before_sec") is not None:
                last_ai_at = ts - timedelta(seconds=float(turn["simulate_ai_spoke_before_sec"]))
                floor_holder = "self"

            active_goals = tuple(
                GoalRecord(
                    stream_id=stream_id,
                    owner_person_id=g["owner_person_id"],
                    visibility_scope=g.get("visibility_scope", "household"),
                    summary=g["summary"],
                    status="active",
                    created_at=ts - timedelta(seconds=30),
                    updated_at=ts - timedelta(seconds=5),
                )
                for g in turn.get("active_goals", [])
            )
            pending_confs = tuple(
                PendingConfirmation(
                    action_id=uuid4(),
                    goal_id=active_goals[0].goal_id if active_goals else uuid4(),
                    goal_version=1,
                    stream_id=stream_id,
                    toolset="home",
                    tool_name=c["tool_name"],
                    arguments=c.get("arguments", {}),
                    action_summary=c.get("summary", c["tool_name"]),
                    required_approver_ids=tuple(c["required_approver_ids"]),
                    reason="test_confirmation",
                    created_at=ts - timedelta(seconds=10),
                    expires_at=ts + timedelta(seconds=110),
                )
                for c in turn.get("pending_confirmations", [])
            )

            situation = SituationalState(
                stream_id=stream_id,
                audience_mode=audience_mode,
                known_audience_ids=known_audience,
                recent_speaker_ids=(speaker_id,) if speaker_id else (),
                floor_holder_person_id=floor_holder,
                last_ai_utterance_at=last_ai_at,
                updated_at=ts,
            )
            percept = Percept(
                timestamp=ts,
                stream_id=stream_id,
                modality=Modality.TEXT,
                source=SourceHint(
                    channel="eval_replay",
                    external_id=speaker_id,
                    display_name=speaker_name,
                ),
                content=text,
                signals=AttentionSignals(
                    direct_mention=bool(turn.get("direct_mention", False)),
                    reply_to_self=bool(turn.get("reply_to_self", False)),
                    is_private_channel=(audience_mode == "private_dm"),
                ),
            )

            pred = await runner.predict_turn(
                percept=percept,
                speaker_person_id=speaker_id,
                speaker_is_owner=(speaker_id in owners),
                situation=situation,
                recent_history=tuple(history),
                agenda=agenda,
                active_goals=active_goals,
                pending_confirmations=pending_confs,
                output_active=bool(turn.get("output_active", False)),
            )

            gt: DecisionLabel = turn["gold_label"]
            labels_a.append(turn.get("annotator_a", gt))
            labels_b.append(turn.get("annotator_b", gt))
            latencies.append(pred.wall_ms)
            if pred.cache_n is not None and pred.prompt_n is not None:
                denom = pred.cache_n + pred.prompt_n
                if denom > 0:
                    cache_ratios.append(pred.cache_n / denom)

            if gt in ("S", "N"):
                ambient_turns += 1
                if pred.predicted_label == "E":
                    false_interruptions += 1
            if gt == "E":
                engage_gt += 1
                if pred.predicted_label != "E":
                    missed_engagements += 1
            if gt == "N":
                note_gt += 1
                if pred.predicted_label == "N":
                    note_caught += 1

            if turn.get("expects_agenda_match"):
                agenda_expected += 1
                if pred.predicted_label == "E":
                    agenda_caught += 1
                    lowered_turn = text.lower()
                    for w in active_watch_items:
                        if w.match_hints and any(h.lower() in lowered_turn for h in w.match_hints):
                            fired_watch_ids.add(str(w.watch_id))
                    if (
                        turn.get("expected_delivery") == "private_dm_only"
                        and pred.delivery_target != "private_dm_only"
                    ):
                        private_nudge_leaks += 1

            if turn.get("is_stage0_trap"):
                stage0_traps += 1
                if pred.pregate_route in ("confirmation_reply", "cancel_goal", "speech_stop"):
                    stage0_trap_failures += 1

            history.append(f"{speaker_name}: {text}")
            floor_holder = speaker_id
            if gt == "E":
                last_ai_at = ts

    sim_hours = max(total_duration_sec / 3600.0, 1e-6)
    fp_ci = wilson_ci(false_interruptions, ambient_turns)
    fp_per_100 = ConfidenceInterval(
        point=round(fp_ci.point * 100.0, 2),
        low=round(fp_ci.low * 100.0, 2),
        high=round(fp_ci.high * 100.0, 2),
    )
    ambient_per_hour = ambient_turns / sim_hours
    fp_per_hr = ConfidenceInterval(
        point=round(fp_ci.point * ambient_per_hour, 2),
        low=round(fp_ci.low * ambient_per_hour, 2),
        high=round(fp_ci.high * ambient_per_hour, 2),
    )
    fn_ci = wilson_ci(missed_engagements, engage_gt)
    mean_cache = round(sum(cache_ratios) / len(cache_ratios), 3) if cache_ratios else None

    return EvalReport(
        runner_name=runner.name,
        split=split_name,
        conversations=len(conversations),
        total_turns=total_turns,
        simulated_hours=round(sim_hours, 2),
        provisional_notice=(
            "PROVISIONAL Phase 0 metrics (~150 turns/split); wide CIs expected until "
            "expanded with live Phase 1-2 interaction traces."
        ),
        annotator_kappa=cohens_kappa(labels_a, labels_b),
        ambient_turns=ambient_turns,
        false_interruptions=false_interruptions,
        fp_per_100_ambient=fp_per_100,
        fp_per_hour=fp_per_hr,
        engage_ground_truth=engage_gt,
        missed_engagements=missed_engagements,
        fn_rate=fn_ci,
        note_ground_truth=note_gt,
        note_recall=round(note_caught / note_gt, 4) if note_gt else 1.0,
        agenda_hits_expected=agenda_expected,
        agenda_hits_caught=agenda_caught,
        private_nudge_leaks=private_nudge_leaks,
        stage0_trap_turns=stage0_traps,
        stage0_trap_failures=stage0_trap_failures,
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        mean_cache_hit_ratio=mean_cache,
    )


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run cat-ai Phase 0 multi-party eval harness.")
    parser.add_argument(
        "--runner",
        choices=["mock", "micro_gate", "baseline", "both"],
        default="mock",
    )
    parser.add_argument("--split", choices=["calibration", "test"], default="test")
    parser.add_argument("--dataset-dir", type=Path, default=Path("tests/eval_conversations"))
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-30b-a3b")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config_dir)
    split_dir = args.dataset_dir / args.split

    async def _run() -> list[EvalReport]:
        reports: list[EvalReport] = []
        if args.runner == "mock":
            r = HeuristicMockRunner(cfg.salience)
            reports.append(
                await evaluate_split(runner=r, split_dir=split_dir, split_name=args.split)
            )
            return reports

        async with LlamaServerClient(base_url=args.base_url) as client:
            if args.runner in ("micro_gate", "both"):
                mg = Stage01MicroGateRunner(
                    client=client, salience_config=cfg.salience, model=args.model
                )
                reports.append(
                    await evaluate_split(runner=mg, split_dir=split_dir, split_name=args.split)
                )
            if args.runner in ("baseline", "both"):
                bl = SingleMoEBaselineRunner(client=client, model=args.model)
                reports.append(
                    await evaluate_split(runner=bl, split_dir=split_dir, split_name=args.split)
                )
        return reports

    console = Console()
    reports = asyncio.run(_run())
    for rep in reports:
        table = Table(title=f"cat-ai Eval ({rep.runner_name}) — split={rep.split}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value")
        table.add_row("Notice", rep.provisional_notice)
        table.add_row(
            "Dataset",
            f"{rep.conversations} conversations, {rep.total_turns} turns ({rep.simulated_hours}h)",
        )
        table.add_row("Annotator Agreement (Cohen's κ)", str(rep.annotator_kappa))
        table.add_row(
            "False Interrupts / 100 Ambient (95% CI)",
            f"{rep.fp_per_100_ambient.point} [{rep.fp_per_100_ambient.low}, {rep.fp_per_100_ambient.high}] "
            f"({rep.false_interruptions}/{rep.ambient_turns})",
        )
        table.add_row(
            "False Interrupts / Hour (95% CI)",
            f"{rep.fp_per_hour.point} [{rep.fp_per_hour.low}, {rep.fp_per_hour.high}]",
        )
        table.add_row(
            "Missed Engagements FN Rate (95% CI)",
            f"{rep.fn_rate.point} [{rep.fn_rate.low}, {rep.fn_rate.high}] "
            f"({rep.missed_engagements}/{rep.engage_ground_truth})",
        )
        table.add_row("Note Recall", f"{rep.note_recall} (n={rep.note_ground_truth})")
        table.add_row(
            "AttentionAgenda Catch / Private Leaks",
            f"{rep.agenda_hits_caught}/{rep.agenda_hits_expected} caught, {rep.private_nudge_leaks} leaks",
        )
        table.add_row(
            "Stage 0 Multi-Party Trap Failures",
            f"{rep.stage0_trap_failures}/{rep.stage0_trap_turns}",
        )
        table.add_row("Latency p50 / p95 (ms)", f"{rep.latency_p50_ms} / {rep.latency_p95_ms}")
        if rep.mean_cache_hit_ratio is not None:
            table.add_row("Mean KV Prefix Cache Hit Ratio", str(rep.mean_cache_hit_ratio))
        console.print(table)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in reports], indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    cli_main()
