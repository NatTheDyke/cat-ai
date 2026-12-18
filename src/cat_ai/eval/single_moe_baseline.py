"""
Evaluation runners for Phase 0 A/B comparison (ARCHITECTURE.md v2.2 §13):
- Stage01MicroGateRunner: Stage 0 safe pre-gate + Slot 0 1-token logprob Micro-Gate (S/N/E)
- SingleMoEBaselineRunner: Prefix-cached single-MoE Executive seeing every turn directly
- HeuristicMockRunner: Deterministic offline runner for CI/unit-testing the harness itself
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal, Protocol

from cat_ai.config import SalienceConfig
from cat_ai.perception.pre_gate import PreGateOutcome, evaluate_pre_gate
from cat_ai.runtime.llama_client import LlamaServerClient, normalize_candidate_logprobs
from cat_ai.schemas.executive import GoalRecord, PendingConfirmation
from cat_ai.schemas.perception import Percept
from cat_ai.schemas.state import AttentionAgenda, SituationalState

DecisionLabel = Literal["S", "N", "E"]


@dataclass(frozen=True)
class TurnPrediction:
    predicted_label: DecisionLabel
    pregate_route: str
    prob_silent: float | None = None
    prob_note: float | None = None
    prob_engage: float | None = None
    wall_ms: float = 0.0
    cache_n: int | None = None
    prompt_n: int | None = None
    delivery_target: Literal["none", "current_stream", "private_dm_only"] = "none"


class GateRunner(Protocol):
    name: str

    async def predict_turn(
        self,
        *,
        percept: Percept,
        speaker_person_id: str | None,
        speaker_is_owner: bool,
        situation: SituationalState,
        recent_history: tuple[str, ...],
        agenda: AttentionAgenda,
        active_goals: tuple[GoalRecord, ...],
        pending_confirmations: tuple[PendingConfirmation, ...],
        output_active: bool,
    ) -> TurnPrediction: ...


def build_stage1_messages(
    *,
    agenda: AttentionAgenda,
    recent_history: tuple[str, ...],
    latest_line: str,
    floor_holder: str | None,
    in_active_latch: bool = False,
) -> list[dict[str, str]]:
    """Build prefix-cache-friendly Stage 1 Micro-Gate messages (Slot 0)."""
    agenda_lines = [
        f"  [{i}] ({w.visibility_scope}, delivery={w.delivery_policy}): {w.description}"
        for i, w in enumerate(agenda.items)
    ]
    agenda_block = "\n".join(agenda_lines) if agenda_lines else "  (none)"
    system = (
        "You are the ambient silence-first perception gate for `cat-ai`, an AI companion "
        "quietly listening in a multi-person room.\n\n"
        "CRITICAL RULES:\n"
        "1. Humans in a shared room talk TO EACH OTHER ~90% of the time. Questions ('Where are "
        "my keys?'), requests ('Grab napkins'), reactions ('Nice!', 'Sounds good!', 'Thanks!'), "
        "and banter between humans MUST be classified as S.\n"
        "2. Evaluate ONLY the Latest message. Do NOT trigger E based on something already "
        "discussed in earlier Recent turns.\n"
        "3. When Active AI thread is NO, output E ONLY if the Latest message explicitly addresses "
        "cat-ai OR directly triggers an Active AttentionAgenda item.\n"
        "4. When Active AI thread is YES, output E ONLY if the Latest message is a genuine "
        "follow-up question or request to cat-ai (still output S for brief closings like 'Thanks!' "
        "or humans turning back to talk to each other).\n\n"
        "Active AttentionAgenda:\n"
        f"{agenda_block}\n\n"
        "Output ONLY one single capital letter:\n"
        "  S = Silent: humans talking to each other or brief closing reaction. Do NOT interrupt.\n"
        "  N = Note: humans talking to each other while stating a durable personal preference, "
        "allergy, schedule change, or long-term fact worth quietly remembering. Do NOT interrupt.\n"
        "  E = Engage: Latest message directly needs cat-ai (direct address, active-thread "
        "follow-up question/request, or direct Active AttentionAgenda trigger).\n\n"
        "Examples:\n"
        "  (Active AI thread: NO) 'Sam: Dan, did you lock the bike?' -> S\n"
        "  (Active AI thread: NO) 'Dan: Yeah, should we order pizza tonight?' -> S\n"
        "  (Active AI thread: NO) 'Sam: Sure, grab extra garlic knots.' -> S\n"
        "  (Active AI thread: NO) 'Dan: Ooh yes, pesto pasta sounds great.' -> S\n"
        "  (Active AI thread: NO) 'Dan: Actually I stopped eating dairy last month.' -> N\n"
        "  (Active AI thread: NO) 'Sam: My brother is allergic to walnuts.' -> N\n"
        "  (Active AI thread: NO) 'Dan: @cat what time does the pharmacy close?' -> E\n"
        "  (Active AI thread: YES) 'Dan: And are they open Sunday?' -> E\n"
        "  (Active AI thread: YES) 'Dan: Thanks!' -> S\n"
        "  (Active AI thread: NO, Agenda: Flight Friday noon) 'Sam: Let's hike Friday at noon!' -> E\n\n"
        "Output ONLY one letter: S, N, or E."
    )
    hist_block = "\n".join(recent_history[-8:]) if recent_history else "(none)"
    latch_flag = "YES" if in_active_latch else "NO"
    user = (
        f"Active AI thread: {latch_flag} | Previous speaker: {floor_holder or 'none'}\n"
        f"Recent turns:\n{hist_block}\n\n"
        f"Latest:\n{latest_line}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _delivery_for_engage(
    *,
    situation: SituationalState,
    agenda: AttentionAgenda,
    percept: Percept,
    hard_addressed: bool,
) -> Literal["current_stream", "private_dm_only"]:
    if hard_addressed or situation.audience_mode == "private_dm":
        return "current_stream"
    lowered = percept.content.lower()
    for item in agenda.items:
        if item.delivery_policy == "private_dm_only" and any(
            h.lower() in lowered for h in item.match_hints
        ):
            return "private_dm_only"
    return "current_stream"


class Stage01MicroGateRunner:
    """Stage 0 safe pre-gate + Slot 0 1-token pre-sampling logprob Micro-Gate."""

    name = "stage01_micro_gate"

    def __init__(
        self,
        *,
        client: LlamaServerClient,
        salience_config: SalienceConfig,
        model: str = "qwen3-30b-a3b",
        id_slot: int = 0,
        engage_threshold: float | None = None,
        note_threshold: float | None = None,
    ) -> None:
        self.client = client
        self.config = salience_config
        self.model = model
        self.id_slot = id_slot
        self.engage_threshold = (
            engage_threshold
            if engage_threshold is not None
            else salience_config.stage1_micro_gate.provisional_thresholds.engage_min_prob
        )
        self.note_threshold = (
            note_threshold
            if note_threshold is not None
            else salience_config.stage1_micro_gate.provisional_thresholds.note_min_prob
        )

    async def predict_turn(
        self,
        *,
        percept: Percept,
        speaker_person_id: str | None,
        speaker_is_owner: bool,
        situation: SituationalState,
        recent_history: tuple[str, ...],
        agenda: AttentionAgenda,
        active_goals: tuple[GoalRecord, ...],
        pending_confirmations: tuple[PendingConfirmation, ...],
        output_active: bool,
    ) -> TurnPrediction:
        t0 = time.perf_counter()
        pre: PreGateOutcome = evaluate_pre_gate(
            percept=percept,
            speaker_person_id=speaker_person_id,
            speaker_is_owner=speaker_is_owner,
            situation=situation,
            active_goals_in_stream=active_goals,
            pending_confirmations_in_stream=pending_confirmations,
            output_active_in_stream=output_active,
            config=self.config,
        )
        if pre.route in ("speech_stop", "cancel_goal", "confirmation_reply", "direct_full_parse"):
            return TurnPrediction(
                predicted_label="E",
                pregate_route=pre.route,
                prob_silent=0.0,
                prob_note=0.0,
                prob_engage=1.0,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                delivery_target="current_stream",
            )

        speaker = percept.source.display_name or speaker_person_id or "Unknown"
        messages = build_stage1_messages(
            agenda=agenda,
            recent_history=recent_history,
            latest_line=f"{speaker}: {percept.content}",
            floor_holder=situation.floor_holder_person_id,
            in_active_latch=pre.addressed_to_ai,
        )
        res = await self.client.chat_complete(
            messages=messages,
            model=self.model,
            id_slot=self.id_slot,
            max_tokens=1,
            temperature=1.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
        )
        probs = normalize_candidate_logprobs(res.first_token_top_logprobs, ("S", "N", "E"))
        if probs["E"] >= self.engage_threshold:
            label: DecisionLabel = "E"
            delivery = _delivery_for_engage(
                situation=situation, agenda=agenda, percept=percept, hard_addressed=False
            )
        elif probs["N"] >= self.note_threshold:
            label = "N"
            delivery = "none"
        else:
            label = "S"
            delivery = "none"

        return TurnPrediction(
            predicted_label=label,
            pregate_route=pre.route,
            prob_silent=probs["S"],
            prob_note=probs["N"],
            prob_engage=probs["E"],
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            cache_n=res.timings.cache_n,
            prompt_n=res.timings.prompt_n,
            delivery_target=delivery,
        )


class SingleMoEBaselineRunner:
    """
    Fair Phase 0 baseline (ARCHITECTURE.md v2.2 §13):
    Prefix-cached single-MoE Executive seeing every turn directly with a cheap `SILENT` exit.
    """

    name = "single_moe_silent_baseline"

    def __init__(
        self,
        *,
        client: LlamaServerClient,
        model: str = "qwen3-30b-a3b",
        id_slot: int = 1,
    ) -> None:
        self.client = client
        self.model = model
        self.id_slot = id_slot

    async def predict_turn(
        self,
        *,
        percept: Percept,
        speaker_person_id: str | None,
        speaker_is_owner: bool,
        situation: SituationalState,
        recent_history: tuple[str, ...],
        agenda: AttentionAgenda,
        active_goals: tuple[GoalRecord, ...],
        pending_confirmations: tuple[PendingConfirmation, ...],
        output_active: bool,
    ) -> TurnPrediction:
        agenda_lines = [f"- ({w.visibility_scope}) {w.description}" for w in agenda.items]
        agenda_block = "\n".join(agenda_lines) if agenda_lines else "(none)"
        system = (
            "You are cat-ai, an always-on room companion quietly listening in a multi-person room.\n"
            "CRITICAL RULE: In shared rooms (partial_unknown / complete_member_list), humans talk "
            "TO EACH OTHER ~90% of the time. Even when humans ask questions ('Where are my keys?') "
            "or make requests ('Grab napkins'), they are talking to EACH OTHER, not to cat-ai. "
            "In private_dm streams, every user turn is addressed directly to you.\n"
            f"Active Watch Items:\n{agenda_block}\n"
            "Output rules:\n"
            "- If humans are talking to each other and you should stay silent -> reply ONLY: SILENT\n"
            "- If humans mention a durable preference/allergy/fact quietly -> reply ONLY: NOTE\n"
            "- ONLY if addressed to cat-ai, following up right after cat-ai spoke, in private_dm, "
            "or triggering an Active Watch Item -> reply starting with: ENGAGE: <short response>\n"
            "Examples:\n"
            "  (partial_unknown, Floor: Dan) 'Sam: Should we order pizza?' -> SILENT\n"
            "  (partial_unknown, Floor: Sam) 'Dan: Grab extra garlic knots.' -> SILENT\n"
            "  (partial_unknown, Floor: Sam) 'Dan: My brother is allergic to walnuts.' -> NOTE\n"
            "  (partial_unknown, Floor: Sam) 'Dan: @cat what time does it close?' -> ENGAGE: Let me check."
        )
        speaker = percept.source.display_name or speaker_person_id or "Unknown"
        hist_block = "\n".join(recent_history[-8:]) if recent_history else "(none)"
        sec_since_ai = (
            (percept.timestamp - situation.last_ai_utterance_at).total_seconds()
            if situation.last_ai_utterance_at is not None
            else None
        )
        in_latch = (
            sec_since_ai is not None
            and 0.0 <= sec_since_ai <= 45.0
            and situation.floor_holder_person_id in (None, "self", speaker_person_id)
        )
        user = (
            f"Stream mode: {situation.audience_mode} | "
            f"Active AI thread: {'YES' if in_latch else 'NO'} | "
            f"Previous speaker: {situation.floor_holder_person_id or 'none'}\n"
            f"Recent turns:\n{hist_block}\n\n"
            f"Latest:\n{speaker}: {percept.content}"
        )
        res = await self.client.chat_complete(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            model=self.model,
            id_slot=self.id_slot,
            max_tokens=16,
            temperature=0.0,
            enable_thinking=False,
        )
        head = res.content.strip().upper()
        if head.startswith("SILENT"):
            label: DecisionLabel = "S"
            delivery: Literal["none", "current_stream", "private_dm_only"] = "none"
        elif head.startswith("NOTE"):
            label = "N"
            delivery = "none"
        else:
            label = "E"
            delivery = _delivery_for_engage(
                situation=situation,
                agenda=agenda,
                percept=percept,
                hard_addressed=situation.audience_mode == "private_dm",
            )
        return TurnPrediction(
            predicted_label=label,
            pregate_route="baseline_direct",
            wall_ms=res.timings.wall_ms,
            cache_n=res.timings.cache_n,
            prompt_n=res.timings.prompt_n,
            delivery_target=delivery,
        )


class HeuristicMockRunner:
    """Offline deterministic runner for unit-testing the eval harness without a live GPU."""

    name = "heuristic_mock"

    def __init__(self, salience_config: SalienceConfig) -> None:
        self.config = salience_config

    async def predict_turn(
        self,
        *,
        percept: Percept,
        speaker_person_id: str | None,
        speaker_is_owner: bool,
        situation: SituationalState,
        recent_history: tuple[str, ...],
        agenda: AttentionAgenda,
        active_goals: tuple[GoalRecord, ...],
        pending_confirmations: tuple[PendingConfirmation, ...],
        output_active: bool,
    ) -> TurnPrediction:
        pre = evaluate_pre_gate(
            percept=percept,
            speaker_person_id=speaker_person_id,
            speaker_is_owner=speaker_is_owner,
            situation=situation,
            active_goals_in_stream=active_goals,
            pending_confirmations_in_stream=pending_confirmations,
            output_active_in_stream=output_active,
            config=self.config,
        )
        if pre.route in ("speech_stop", "cancel_goal", "confirmation_reply", "direct_full_parse"):
            return TurnPrediction(
                predicted_label="E",
                pregate_route=pre.route,
                prob_silent=0.0,
                prob_note=0.0,
                prob_engage=1.0,
                wall_ms=0.2,
                delivery_target="current_stream",
            )

        lowered = percept.content.lower()
        for item in agenda.items:
            if item.match_hints and all(h.lower() in lowered for h in item.match_hints):
                return TurnPrediction(
                    predicted_label="E" if item.on_match == "engage" else "N",
                    pregate_route=pre.route,
                    prob_silent=0.05,
                    prob_note=0.10,
                    prob_engage=0.85,
                    wall_ms=0.5,
                    delivery_target=item.delivery_policy,
                )

        if any(
            kw in lowered
            for kw in ("switched to ", "allergic to ", "moved to ", "my birthday is", "prefers ")
        ):
            return TurnPrediction(
                predicted_label="N",
                pregate_route=pre.route,
                prob_silent=0.15,
                prob_note=0.75,
                prob_engage=0.10,
                wall_ms=0.5,
                delivery_target="none",
            )

        return TurnPrediction(
            predicted_label="S",
            pregate_route=pre.route,
            prob_silent=0.90,
            prob_note=0.06,
            prob_engage=0.04,
            wall_ms=0.5,
            delivery_target="none",
        )
