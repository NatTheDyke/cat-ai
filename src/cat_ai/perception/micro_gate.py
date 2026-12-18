"""
Stage 1 1-Token Pre-Sampling Logprob Micro-Gate on Pinned Slot 0 (ARCHITECTURE.md v2.2 §8.2).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from cat_ai.config import RoleModelConfig, SalienceConfig
from cat_ai.eval.single_moe_baseline import build_stage1_messages
from cat_ai.runtime.llama_client import (
    LlamaServerClient,
    normalize_candidate_logprobs_with_mass,
)
from cat_ai.schemas.perception import MicroGateResult, Percept
from cat_ai.schemas.state import AttentionAgenda, SituationalState, WatchItem


@dataclass(frozen=True)
class MicroGateOutput:
    result: MicroGateResult
    stage1_messages: list[dict[str, str]]
    matched_watch_items: tuple[WatchItem, ...]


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
    ) -> MicroGateOutput:
        t0 = time.perf_counter()
        messages = build_stage1_messages(
            agenda=agenda,
            recent_history=recent_history,
            latest_line=f"{speaker_label}: {percept.content}",
            floor_holder=situation.floor_holder_person_id,
            in_active_latch=in_active_latch,
        )
        res = await self._client.chat_complete(
            messages=messages,
            model=self._role.model,
            id_slot=self._role.id_slot,
            max_tokens=1,
            temperature=self._role.temperature,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=self._role.top_logprobs or 5,
            timeout_sec=self._role.timeout_sec,
        )
        probs, candidate_mass = normalize_candidate_logprobs_with_mass(
            res.first_token_top_logprobs, ("S", "N", "E")
        )
        thr = self._salience.stage1_micro_gate.provisional_thresholds
        matched = detect_matched_watch_items(percept, agenda)
        low_mass = candidate_mass < thr.min_candidate_mass
        # Structural silence-first invariant: Stage 0 already caught explicit mentions, replies,
        # and private DMs. Without an active AI thread OR at least one active WatchItem, an
        # unaddressed shared-room turn can only be S (silent) or N (quiet note)—never E!
        allow_engage = in_active_latch or bool(agenda.items)

        if allow_engage and (low_mass or probs["E"] >= thr.engage_min_prob):
            decision = "E"
        elif low_mass or probs["N"] >= thr.note_min_prob:
            decision = "N"
        else:
            decision = "S"

        matched_indices = tuple(
            idx for idx, item in enumerate(agenda.items) if item in matched
        )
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
        )
