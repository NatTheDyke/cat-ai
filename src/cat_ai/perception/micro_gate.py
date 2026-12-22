"""
Stage 1 1-Token Pre-Sampling Logprob Micro-Gate on Pinned Slot 0 (ARCHITECTURE.md v2.2 §8.2).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import httpx

from cat_ai.config import RoleModelConfig, SalienceConfig
from cat_ai.runtime.llama_client import (
    LlamaServerClient,
    LlamaTimings,
    normalize_candidate_logprobs_with_mass,
)
from cat_ai.schemas.perception import MicroGateResult, Percept
from cat_ai.schemas.state import AttentionAgenda, SituationalState, WatchItem

logger = logging.getLogger(__name__)


def build_stage1_messages(
    *,
    agenda: AttentionAgenda,
    recent_history: tuple[str, ...],
    latest_line: str,
    floor_holder: str | None,
    in_active_latch: bool = False,
) -> list[dict[str, str]]:
    """
    Build prefix-cache-friendly Stage 1 Micro-Gate messages (Slot 0).

    Static rules and few-shot examples come FIRST; mutable `Active AttentionAgenda`
    sits AFTER them so adding/firing/expiring a WatchItem never invalidates the
    static prefix cache.
    """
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
        "my keys?', 'Hey, did...', 'Wait, should I...'), urgent self-exclamations ('Oh crap, I "
        "forgot!'), requests ('Grab napkins'), reactions ('Nice!', 'Sounds good!', 'Thanks!'), "
        "and banter between humans MUST be classified as S.\n"
        "2. Evaluate ONLY the Latest message. Do NOT trigger E based on something already "
        "discussed in earlier Recent turns.\n"
        "3. `cat-ai` is addressed ONLY via `@cat` or `cat-ai`—NEVER confuse talking to or about "
        "a household pet cat with addressing `cat-ai`.\n"
        "4. When Active AI thread is NO, output E ONLY if the Latest message strictly matches one "
        "of the currently listed Active AttentionAgenda items (or explicitly uses `@cat`/`cat-ai`). "
        "If Active AttentionAgenda is `(none)` or the message is about a topic NOT listed in "
        "Active AttentionAgenda, you MUST output S or N—NEVER E.\n"
        "5. When Active AI thread is YES, output E ONLY if the Latest message is a genuine "
        "follow-up question or command directed to `cat-ai`. Still output S for brief closings "
        "('Thanks!', 'Nice!') OR when humans resume talking to each other.\n\n"
        "Output ONLY one single capital letter:\n"
        "  S = Silent: humans talking to each other, pet commands, or brief closings. Do NOT interrupt.\n"
        "  N = Note: humans talking to each other while stating a durable personal preference, "
        "allergy, schedule change, or long-term fact worth quietly remembering. Do NOT interrupt.\n"
        "  E = Engage: Latest message directly needs `cat-ai` (active-thread follow-up question/command "
        "to `cat-ai`, or strict match to a currently listed Active AttentionAgenda item).\n\n"
        "Examples:\n"
        "  (Active AI thread: NO) 'Sam: Dan, did you lock the bike?' -> S\n"
        "  (Active AI thread: NO) 'Dan: Yeah, should we order pizza tonight?' -> S\n"
        "  (Active AI thread: NO) 'Sam: Sure, grab extra garlic knots.' -> S\n"
        "  (Active AI thread: NO) 'Dan: Oh shoot, I totally forgot to email my boss back!' -> S\n"
        "  (Active AI thread: NO) 'Sam: Bad cat, get off the table!' -> S\n"
        "  (Active AI thread: NO, Agenda: Flight Friday noon) 'Sam: Wait, should I bring a sweater tonight?' -> S\n"
        "  (Active AI thread: NO) 'Dan: Actually I stopped eating dairy last month.' -> N\n"
        "  (Active AI thread: NO) 'Sam: My brother is allergic to walnuts.' -> N\n"
        "  (Active AI thread: NO) 'Dan: @cat what time does the pharmacy close?' -> E\n"
        "  (Active AI thread: YES) 'Dan: And are they open Sunday?' -> E\n"
        "  (Active AI thread: YES) 'Dan: Thanks!' -> S\n"
        "  (Active AI thread: YES) 'Sam: Dan, can you hand me the scissors?' -> S\n"
        "  (Active AI thread: NO, Agenda: Flight Friday noon) 'Sam: Let's hike Friday at noon!' -> E\n\n"
        "Active AttentionAgenda:\n"
        f"{agenda_block}\n\n"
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


@dataclass(frozen=True)
class MicroGateOutput:
    result: MicroGateResult
    stage1_messages: list[dict[str, str]]
    matched_watch_items: tuple[WatchItem, ...]
    timings: LlamaTimings | None = None
    transport_error: bool = False


def detect_matched_watch_items(percept: Percept, agenda: AttentionAgenda) -> tuple[WatchItem, ...]:
    """Identify WatchItems whose match_hints match the latest utterance."""
    lowered = percept.content.lower()
    matched: list[WatchItem] = []
    for item in agenda.items:
        if item.match_hints and all(h.lower() in lowered for h in item.match_hints):
            matched.append(item)
    return tuple(matched)


class MicroGate:
    """Pinned Slot 0 single-token logprob gate (S / N / E) steered by AttentionAgenda."""

    def __init__(
        self,
        *,
        client: LlamaServerClient,
        role_config: RoleModelConfig,
        salience_config: SalienceConfig,
    ) -> None:
        self._client = client
        self._role = role_config
        self._salience = salience_config

    async def evaluate(
        self,
        *,
        percept: Percept,
        speaker_label: str,
        situation: SituationalState,
        recent_history: tuple[str, ...],
        agenda: AttentionAgenda,
        in_active_latch: bool,
        abort_event: asyncio.Event | None = None,
        id_slot: int | None = None,
    ) -> MicroGateOutput:
        t0 = time.perf_counter()
        messages = build_stage1_messages(
            agenda=agenda,
            recent_history=recent_history,
            latest_line=f"{speaker_label}: {percept.content}",
            floor_holder=situation.floor_holder_person_id,
            in_active_latch=in_active_latch,
        )
        effective_slot = id_slot if id_slot is not None else self._role.effective_preferred_slot
        try:
            res = await self._client.chat_complete(
                messages=messages,
                model=self._role.model,
                id_slot=effective_slot,
                max_tokens=1,
                temperature=self._role.temperature,
                enable_thinking=False,
                logprobs=True,
                top_logprobs=self._role.top_logprobs or 5,
                abort_event=abort_event,
                timeout_sec=self._role.timeout_sec,
            )
        except (httpx.HTTPError, TimeoutError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000.0)
            logger.warning("Stage 1 MicroGate inference failed; degrading to silent: %s", exc)
            return MicroGateOutput(
                result=MicroGateResult(
                    decision="S",
                    prob_silent=1.0,
                    prob_note=0.0,
                    prob_engage=0.0,
                    candidate_mass=0.0,
                    low_confidence_fallback=False,
                    triggered_by="logprob_gate",
                    latency_ms=latency_ms,
                ),
                stage1_messages=messages,
                matched_watch_items=(),
                transport_error=True,
            )
        if res.aborted:
            latency_ms = int((time.perf_counter() - t0) * 1000.0)
            return MicroGateOutput(
                result=MicroGateResult(
                    decision="S",
                    prob_silent=1.0,
                    prob_note=0.0,
                    prob_engage=0.0,
                    candidate_mass=0.0,
                    low_confidence_fallback=False,
                    triggered_by="logprob_gate",
                    latency_ms=latency_ms,
                ),
                stage1_messages=messages,
                matched_watch_items=(),
                timings=res.timings,
            )
        probs, candidate_mass = normalize_candidate_logprobs_with_mass(
            res.first_token_top_logprobs, ("S", "N", "E")
        )
        thr = self._salience.stage1_micro_gate.provisional_thresholds
        matched = detect_matched_watch_items(percept, agenda)
        low_mass = candidate_mass < thr.min_candidate_mass
        # Structural silence-first invariant: without an active latch OR an active WatchItem,
        # unaddressed shared-room turns can only be S or N—never E.
        # And when candidate_mass is low (unsure), NEVER interrupt directly: route to N so
        # Stage 2 Full Parse inspects the full turn before deciding whether to escalate (N5).
        allow_engage = in_active_latch or bool(agenda.items)

        if low_mass:
            decision = "N"
        elif allow_engage and probs["E"] >= thr.engage_min_prob:
            decision = "E"
        elif probs["N"] >= thr.note_min_prob:
            decision = "N"
        else:
            decision = "S"

        matched_indices = tuple(idx for idx, item in enumerate(agenda.items) if item in matched)
        latency_ms = int((time.perf_counter() - t0) * 1000.0)
        return MicroGateOutput(
            result=MicroGateResult(
                decision=decision,
                prob_silent=round(probs["S"], 4),
                prob_note=round(probs["N"], 4),
                prob_engage=round(probs["E"], 4),
                candidate_mass=round(candidate_mass, 4),
                low_confidence_fallback=low_mass,
                matched_watch_indices=matched_indices,
                triggered_by="logprob_gate",
                latency_ms=latency_ms,
            ),
            stage1_messages=messages,
            matched_watch_items=matched,
            timings=res.timings,
        )
