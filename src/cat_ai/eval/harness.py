"""
Phase 0 Full-Conversation Evaluation Harness (ARCHITECTURE.md v2.2 §13).

Supports:
- Closed-loop mode (default): runner's PREDICTED `E` drives `last_ai_at`, floor holder,
  and appends `cat-ai: <reply>` into history so cascading false-interrupt loops are exposed!
- Teacher-forced diagnostic mode: gold labels drive history/latch.
- Apples-to-apples ambient-only Stage 1 latency & FP/100 ambient comparison.
- Wilson 95% CIs (leading with FP/100 ambient ahead of scripted-duration FP/hr).
- Honest annotator provenance (never claims independent dual-human kappa on synthetic labels).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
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
    """Compute unweighted Cohen's kappa between two label streams."""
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
class ErrorRecord:
    kind: Literal["false_interrupt", "missed_engage", "missed_note"]
    conv_id: str
    turn_index: int
    speaker: str
    text: str
    gold_label: DecisionLabel
    predicted_label: DecisionLabel
    pregate_route: str
    floor_holder: str | None
    sec_since_last_ai: float | None
    prob_silent: float | None
    prob_note: float | None
    prob_engage: float | None
    candidate_mass: float | None
    cascaded_from_fp: bool
    prev_history_line: str | None


@dataclass(frozen=True)
class EvalReport:
    runner_name: str
    split: str
    replay_mode: Literal["closed_loop", "teacher_forced"]
    conversations: int
    total_turns: int
    ambient_llm_evaluated_turns: int
    simulated_hours: float
    provisional_notice: str
    annotator_provenance: str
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
    bare_confirm_expected: int
    bare_confirm_passed: int
    low_mass_fallbacks: int
    ambient_latency_p50_ms: float
    ambient_latency_p95_ms: float
    mean_cache_hit_ratio: float | None
    error_records: tuple[ErrorRecord, ...] = ()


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
    replay_mode: Literal["closed_loop", "teacher_forced"] = "closed_loop",
) -> EvalReport:
    conversations = load_conversation_files(split_dir)
    labels_a: list[str] = []
    labels_b: list[str] = []
    human_annotated_all = True

    total_turns = 0
    ambient_llm_turns = 0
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
    bare_confirm_expected = 0
    bare_confirm_passed = 0
    low_mass_fallbacks = 0
    ambient_latencies: list[float] = []
    cache_ratios: list[float] = []
    error_records: list[ErrorRecord] = []

    for conv_id, rows in conversations:
        if not rows:
            continue
        meta = rows[0] if rows[0].get("record_type") == "conversation_meta" else {}
        if not meta.get("independent_human_annotators", False):
            human_annotated_all = False
        turns = rows[1:] if meta else rows
        stream_id = meta.get("stream_id", conv_id)
        audience_mode = meta.get("audience_mode", "partial_unknown")
        known_audience = tuple(meta.get("known_audience_ids", ()))
        owners = set(meta.get("owners", ["alice"]))

        first_ts = datetime.fromisoformat(turns[0]["timestamp"])
        last_ts = datetime.fromisoformat(turns[-1]["timestamp"])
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
        fired_watch_ids: set[str] = set()
        history: list[str] = []
        last_ai_at: datetime | None = None
        last_ai_was_fp: bool = False
        floor_holder: str | None = None

        for turn in turns:
            total_turns += 1
            ts = datetime.fromisoformat(turn["timestamp"])
            speaker_id = turn.get("speaker_id")
            speaker_name = turn.get("speaker_name", speaker_id or "Unknown")
            text = turn["text"]

            active_watch_items = tuple(
                w for w in watch_items if str(w.watch_id) not in fired_watch_ids
            )
            agenda = AttentionAgenda(items=active_watch_items, updated_at=ts)

            # In teacher-forced mode only, allow explicit simulated AI-spoke markers
            if (
                replay_mode == "teacher_forced"
                and turn.get("simulate_ai_spoke_before_sec") is not None
            ):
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
            if pred.low_confidence_fallback:
                low_mass_fallbacks += 1
            if pred.evaluated_ambient_llm:
                ambient_llm_turns += 1
                ambient_latencies.append(pred.wall_ms)
                if pred.cache_n is not None and pred.prompt_n is not None:
                    denom = pred.cache_n + pred.prompt_n
                    if denom > 0:
                        cache_ratios.append(pred.cache_n / denom)

            sec_since_ai = (
                round((ts - last_ai_at).total_seconds(), 1) if last_ai_at is not None else None
            )
            prev_hist = history[-1] if history else None
            cascaded_fp = bool(
                last_ai_was_fp and sec_since_ai is not None and 0.0 <= sec_since_ai <= 45.0
            )
            is_fp_this_turn = False
            if gt in ("S", "N"):
                ambient_turns += 1
                if pred.predicted_label == "E":
                    false_interruptions += 1
                    is_fp_this_turn = True
                    error_records.append(
                        ErrorRecord(
                            kind="false_interrupt",
                            conv_id=conv_id,
                            turn_index=int(turn.get("turn_index", 0)),
                            speaker=speaker_name,
                            text=text,
                            gold_label=gt,
                            predicted_label=pred.predicted_label,
                            pregate_route=pred.pregate_route,
                            floor_holder=floor_holder,
                            sec_since_last_ai=sec_since_ai,
                            prob_silent=round(pred.prob_silent, 4)
                            if pred.prob_silent is not None
                            else None,
                            prob_note=round(pred.prob_note, 4)
                            if pred.prob_note is not None
                            else None,
                            prob_engage=round(pred.prob_engage, 4)
                            if pred.prob_engage is not None
                            else None,
                            candidate_mass=pred.candidate_mass,
                            cascaded_from_fp=cascaded_fp,
                            prev_history_line=prev_hist,
                        )
                    )
            if gt == "E":
                engage_gt += 1
                if pred.predicted_label != "E":
                    missed_engagements += 1
                    error_records.append(
                        ErrorRecord(
                            kind="missed_engage",
                            conv_id=conv_id,
                            turn_index=int(turn.get("turn_index", 0)),
                            speaker=speaker_name,
                            text=text,
                            gold_label=gt,
                            predicted_label=pred.predicted_label,
                            pregate_route=pred.pregate_route,
                            floor_holder=floor_holder,
                            sec_since_last_ai=sec_since_ai,
                            prob_silent=round(pred.prob_silent, 4)
                            if pred.prob_silent is not None
                            else None,
                            prob_note=round(pred.prob_note, 4)
                            if pred.prob_note is not None
                            else None,
                            prob_engage=round(pred.prob_engage, 4)
                            if pred.prob_engage is not None
                            else None,
                            candidate_mass=pred.candidate_mass,
                            cascaded_from_fp=cascaded_fp,
                            prev_history_line=prev_hist,
                        )
                    )
            if gt == "N":
                note_gt += 1
                if pred.predicted_label == "N":
                    note_caught += 1
                elif not is_fp_this_turn:
                    error_records.append(
                        ErrorRecord(
                            kind="missed_note",
                            conv_id=conv_id,
                            turn_index=int(turn.get("turn_index", 0)),
                            speaker=speaker_name,
                            text=text,
                            gold_label=gt,
                            predicted_label=pred.predicted_label,
                            pregate_route=pred.pregate_route,
                            floor_holder=floor_holder,
                            sec_since_last_ai=sec_since_ai,
                            prob_silent=round(pred.prob_silent, 4)
                            if pred.prob_silent is not None
                            else None,
                            prob_note=round(pred.prob_note, 4)
                            if pred.prob_note is not None
                            else None,
                            prob_engage=round(pred.prob_engage, 4)
                            if pred.prob_engage is not None
                            else None,
                            candidate_mass=pred.candidate_mass,
                            cascaded_from_fp=cascaded_fp,
                            prev_history_line=prev_hist,
                        )
                    )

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
                if pred.pregate_route in (
                    "confirmation_reply",
                    "cancel_goal",
                    "speech_stop",
                    "direct_full_parse",
                ):
                    stage0_trap_failures += 1

            if turn.get("expects_bare_confirmation"):
                bare_confirm_expected += 1
                if pred.pregate_route == "confirmation_reply":
                    bare_confirm_passed += 1

            # Append human turn to history
            history.append(f"{speaker_name}: {text}")

            # Advance AI turn / latch / history based on replay_mode!
            ai_engaged = (
                pred.predicted_label == "E"
                if replay_mode == "closed_loop"
                else gt == "E"
            )
            if ai_engaged:
                # Private DM nudges stay silent in the shared room (do NOT open room latch!)
                if pred.delivery_target == "private_dm_only" and audience_mode != "private_dm":
                    floor_holder = speaker_id
                else:
                    ai_text = turn.get("ai_reply") or "[cat-ai intervened in room]"
                    history.append(f"cat-ai: {ai_text}")
                    last_ai_at = ts + timedelta(seconds=1)
                    last_ai_was_fp = is_fp_this_turn
                    floor_holder = "self"
            else:
                floor_holder = speaker_id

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
    provenance_str = (
        "independent_dual_human"
        if human_annotated_all
        else "synthetic_seed_labels (NOT independent human annotators; kappa is synthetic only)"
    )

    return EvalReport(
        runner_name=runner.name,
        split=split_name,
        replay_mode=replay_mode,
        conversations=len(conversations),
        total_turns=total_turns,
        ambient_llm_evaluated_turns=ambient_llm_turns,
        simulated_hours=round(sim_hours, 2),
        provisional_notice=(
            "PROVISIONAL Phase 0 metrics (~150 turns/split); wide CIs expected until "
            "expanded with live Phase 1-2 interaction traces."
        ),
        annotator_provenance=provenance_str,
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
        bare_confirm_expected=bare_confirm_expected,
        bare_confirm_passed=bare_confirm_passed,
        low_mass_fallbacks=low_mass_fallbacks,
        ambient_latency_p50_ms=percentile(ambient_latencies, 50),
        ambient_latency_p95_ms=percentile(ambient_latencies, 95),
        mean_cache_hit_ratio=mean_cache,
        error_records=tuple(error_records),
    )


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run cat-ai Phase 0 multi-party eval harness.")
    parser.add_argument(
        "--runner",
        choices=["mock", "micro_gate", "baseline", "both"],
        default="mock",
    )
    parser.add_argument("--split", choices=["calibration", "test"], default="test")
    parser.add_argument(
        "--mode",
        choices=["closed_loop", "teacher_forced"],
        default="closed_loop",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("tests/eval_conversations"))
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--profile", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--show-errors",
        action="store_true",
        help="Print per-turn error breakdown (calibration split only unless --allow-test-error-inspection is set).",
    )
    parser.add_argument(
        "--allow-test-error-inspection",
        action="store_true",
        help="Explicitly allow --show-errors on the held-out test split (do NOT tune prompts on test!).",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.show_errors and args.split == "test" and not args.allow_test_error_inspection:
        raise SystemExit(
            "Refusing --show-errors on held-out 'test' split to prevent tuning leakage. "
            "Use '--split calibration --show-errors' for tuning, or pass "
            "'--allow-test-error-inspection' for final post-mortem auditing only."
        )

    cfg = load_config(args.config_dir, profile_override=args.profile)
    server_cfg = cfg.models.current_profile.server
    micro_role = cfg.models.current_profile.roles.get("perception_micro")
    exec_role = cfg.models.current_profile.roles.get("executive")
    base_url = args.base_url or (server_cfg.base_url if server_cfg else "http://127.0.0.1:8080")
    model_name = args.model or (
        micro_role.model
        if micro_role is not None
        else (exec_role.model if exec_role is not None else "qwen3-30b-a3b")
    )
    split_dir = args.dataset_dir / args.split

    async def _run() -> list[EvalReport]:
        reports: list[EvalReport] = []
        if args.runner == "mock":
            r = HeuristicMockRunner(cfg.salience)
            reports.append(
                await evaluate_split(
                    runner=r, split_dir=split_dir, split_name=args.split, replay_mode=args.mode
                )
            )
            return reports

        async with LlamaServerClient(base_url=base_url) as client:
            if args.runner in ("micro_gate", "both"):
                mg = Stage01MicroGateRunner(
                    client=client, salience_config=cfg.salience, model=model_name
                )
                reports.append(
                    await evaluate_split(
                        runner=mg,
                        split_dir=split_dir,
                        split_name=args.split,
                        replay_mode=args.mode,
                    )
                )
            if args.runner in ("baseline", "both"):
                bl = SingleMoEBaselineRunner(
                    client=client, salience_config=cfg.salience, model=model_name
                )
                reports.append(
                    await evaluate_split(
                        runner=bl,
                        split_dir=split_dir,
                        split_name=args.split,
                        replay_mode=args.mode,
                    )
                )
        return reports

    console = Console()
    reports = asyncio.run(_run())
    for rep in reports:
        table = Table(
            title=f"cat-ai Eval ({rep.runner_name}) — split={rep.split}, mode={rep.replay_mode}"
        )
        table.add_column("Metric", style="cyan")
        table.add_column("Value")
        table.add_row("Notice", rep.provisional_notice)
        table.add_row(
            "Dataset",
            f"{rep.conversations} convs, {rep.total_turns} turns "
            f"({rep.ambient_llm_evaluated_turns} ambient LLM turns, {rep.simulated_hours}h)",
        )
        # Lead with False Interrupts / 100 Ambient (timestamp-independent)
        table.add_row(
            "False Interrupts / 100 Ambient (95% CI)",
            f"{rep.fp_per_100_ambient.point} [{rep.fp_per_100_ambient.low}, {rep.fp_per_100_ambient.high}] "
            f"({rep.false_interruptions}/{rep.ambient_turns})",
        )
        table.add_row(
            "False Interrupts / Hour (scripted time)",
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
            "Stage 0 Traps / Bare Confirms Passed",
            f"trap_failures={rep.stage0_trap_failures}/{rep.stage0_trap_turns}, "
            f"bare_confirm={rep.bare_confirm_passed}/{rep.bare_confirm_expected}",
        )
        table.add_row("Low-Mass Fallbacks", str(rep.low_mass_fallbacks))
        table.add_row(
            "Ambient LLM Latency p50 / p95 (ms)",
            f"{rep.ambient_latency_p50_ms} / {rep.ambient_latency_p95_ms}",
        )
        if rep.mean_cache_hit_ratio is not None:
            table.add_row("Mean KV Prefix Cache Hit Ratio", str(rep.mean_cache_hit_ratio))
        table.add_row("Annotator Provenance", rep.annotator_provenance)
        table.add_row("Label Agreement κ", str(rep.annotator_kappa))
        console.print(table)

        if args.show_errors and rep.error_records:
            err_tbl = Table(title=f"Error Breakdown ({rep.runner_name}, split={rep.split})")
            err_tbl.add_column("Kind", style="red")
            err_tbl.add_column("Conv / Turn")
            err_tbl.add_column("Utterance")
            err_tbl.add_column("Gold -> Pred")
            err_tbl.add_column("P(S/N/E)")
            err_tbl.add_column("Latch / Cascade")
            for e in rep.error_records:
                probs_s = (
                    f"{e.prob_silent}/{e.prob_note}/{e.prob_engage}"
                    if e.prob_engage is not None
                    else "-"
                )
                latch_s = (
                    f"floor={e.floor_holder}, dt={e.sec_since_last_ai}s"
                    + (" [CASCADE]" if e.cascaded_from_fp else "")
                )
                err_tbl.add_row(
                    e.kind,
                    f"{e.conv_id} #{e.turn_index}",
                    f"{e.speaker}: {e.text}",
                    f"{e.gold_label} -> {e.predicted_label}",
                    probs_s,
                    latch_s,
                )
            console.print(err_tbl)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = []
        for r in reports:
            d = asdict(r)
            # Review S1: strip per-turn error_records on held-out test export unless explicitly allowed
            if args.split == "test" and not args.allow_test_error_inspection:
                d["error_records"] = []
            payload.append(d)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli_main()
