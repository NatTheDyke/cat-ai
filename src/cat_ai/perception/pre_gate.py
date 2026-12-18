"""
Stage 0 Deterministic Code Pre-Gate (ARCHITECTURE.md v2.2 §8.1).

Sub-millisecond routing with strict multi-party safety invariants:
- Speech-stop, goal-cancel, and confirmation shortcuts ONLY fire when the utterance is
  addressed to the AI (@mention, reply-to-AI, private_dm, or active speaker latch) AND
  a matching active output / goal / PendingConfirmation exists in that exact stream_id.
- Confirmations match ONLY a narrow exact-phrase allowlist from a required_approver_id
  within the confirmation TTL; longer/ambiguous utterances fall through.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

from cat_ai.config import SalienceConfig
from cat_ai.schemas.executive import GoalRecord, PendingConfirmation
from cat_ai.schemas.perception import Percept
from cat_ai.schemas.state import SituationalState

_PUNCT_EDGE_RE = re.compile(r"^[\s.,!?;:\"'`~-]+|[\s.,!?;:\"'`~-]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PreGateOutcome:
    route: Literal[
        "speech_stop",
        "cancel_goal",
        "confirmation_reply",
        "direct_full_parse",
        "stage1_micro_gate",
    ]
    addressed_to_ai: bool
    reason: str
    cancel_scope: Literal["most_recent_owned", "all_owned", "all_stream"] | None = None
    target_goal_ids: tuple[UUID, ...] = ()
    matched_confirmation_id: UUID | None = None


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = _MULTI_SPACE_RE.sub(" ", lowered)
    return _PUNCT_EDGE_RE.sub("", lowered)


def _strip_leading_mention(normalized: str, assistant_names: tuple[str, ...]) -> tuple[str, bool]:
    """Strip a leading assistant mention like '@cat, never mind' -> ('never mind', True)."""
    for name in sorted(assistant_names, key=len, reverse=True):
        nl = name.lower()
        for prefix in (f"@{nl.lstrip('@')}", nl):
            if normalized == prefix:
                return "", True
            if normalized.startswith(prefix):
                rest = normalized[len(prefix) :]
                if rest and rest[0] in (" ", ",", ":", "-", "!"):
                    return _PUNCT_EDGE_RE.sub("", rest.strip()), True
    return normalized, False


def _mentions_assistant(text: str, assistant_names: tuple[str, ...]) -> bool:
    """
    Detect explicit assistant mentions (`@cat`, `cat-ai`, etc.).
    Avoids false triggers on common nouns like 'cat food' or 'Cat, stop that!'.
    """
    lowered = text.lower().strip()
    for name in assistant_names:
        nl = name.lower()
        escaped = re.escape(nl)
        if re.search(rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])", lowered):
            return True
    return False


def evaluate_pre_gate(
    *,
    percept: Percept,
    speaker_person_id: str | None,
    speaker_is_owner: bool,
    situation: SituationalState,
    active_goals_in_stream: tuple[GoalRecord, ...],
    pending_confirmations_in_stream: tuple[PendingConfirmation, ...],
    output_active_in_stream: bool,
    config: SalienceConfig,
    now: datetime | None = None,
    identity_confidence: float = 1.0,
    confirm_confidence_for_tool: Callable[[str], float] | None = None,
    min_cancel_confidence: float = 0.80,
) -> PreGateOutcome:
    """Evaluate Stage 0 deterministic rules without invoking any LLM."""
    ts = now or percept.timestamp
    norm = _normalize_text(percept.content)
    stripped, leading_mention = _strip_leading_mention(norm, config.assistant_names)
    text_mention = leading_mention or _mentions_assistant(percept.content, config.assistant_names)

    # Active latch: AI spoke in this stream within latch_window_sec and this speaker was in thread
    in_latch = False
    if situation.last_ai_utterance_at is not None:
        elapsed = (ts - situation.last_ai_utterance_at).total_seconds()
        if 0.0 <= elapsed <= config.stage0_shortcuts.latch_window_sec and (
            speaker_person_id is not None
            and situation.floor_holder_person_id in ("self", speaker_person_id)
        ):
            in_latch = True

    hard_addressed = (
        percept.signals.direct_mention
        or percept.signals.reply_to_self
        or percept.signals.is_private_channel
        or situation.audience_mode == "private_dm"
        or text_mention
    )
    addressed_to_ai = hard_addressed or in_latch

    # Multi-party safety invariant: shortcuts NEVER trigger unless addressed to AI.
    if addressed_to_ai:
        # 1. Exact-phrase confirmation check against unexpired PendingConfirmations in THIS stream
        # Review CRITICAL-1: enforce tool risk-tier identity_confidence floor so display-name spoofs
        # NEVER bypass confirmation checks!
        if pending_confirmations_in_stream and speaker_person_id is not None:
            allowlist = frozenset(p.lower() for p in config.stage0_shortcuts.confirmation_allowlist)
            if stripped in allowlist:
                valid_confs = [
                    c
                    for c in pending_confirmations_in_stream
                    if c.stream_id == percept.stream_id
                    and c.expires_at >= ts
                    and speaker_person_id in c.required_approver_ids
                    and identity_confidence
                    >= (
                        confirm_confidence_for_tool(c.tool_name)
                        if confirm_confidence_for_tool is not None
                        else 0.75
                    )
                ]
                if valid_confs:
                    latest_conf = max(valid_confs, key=lambda c: c.created_at)
                    return PreGateOutcome(
                        route="confirmation_reply",
                        addressed_to_ai=True,
                        reason="exact_confirmation_from_authorized_approver",
                        matched_confirmation_id=latest_conf.confirmation_id,
                    )

        # 2. Goal-cancel check (requires active goal in THIS stream + verified identity_confidence)
        stream_active_goals = [
            g
            for g in active_goals_in_stream
            if g.stream_id == percept.stream_id
            and g.status in ("active", "awaiting_worker", "awaiting_confirmation")
        ]
        if stream_active_goals and identity_confidence >= min_cancel_confidence:
            plural_phrases = frozenset(
                p.lower() for p in config.stage0_shortcuts.plural_cancel_phrases
            )
            singular_phrases = frozenset(
                p.lower() for p in config.stage0_shortcuts.singular_cancel_phrases
            )
            if stripped in plural_phrases:
                # Owner cross-user cancel_all requires >= 0.90 identity confidence (CRITICAL-1)
                if speaker_is_owner and identity_confidence >= 0.90:
                    targets = tuple(g.goal_id for g in stream_active_goals)
                    scope: Literal["most_recent_owned", "all_owned", "all_stream"] = "all_stream"
                else:
                    owned = [g for g in stream_active_goals if g.owner_person_id == speaker_person_id]
                    targets = tuple(g.goal_id for g in owned)
                    scope = "all_owned"
                if targets:
                    return PreGateOutcome(
                        route="cancel_goal",
                        addressed_to_ai=True,
                        reason="addressed_plural_cancel",
                        cancel_scope=scope,
                        target_goal_ids=targets,
                    )

            if stripped in singular_phrases:
                owned = [g for g in stream_active_goals if g.owner_person_id == speaker_person_id]
                if owned:
                    latest = max(owned, key=lambda g: g.updated_at)
                    return PreGateOutcome(
                        route="cancel_goal",
                        addressed_to_ai=True,
                        reason="addressed_singular_cancel_most_recent_owned",
                        cancel_scope="most_recent_owned",
                        target_goal_ids=(latest.goal_id,),
                    )

        # 3. Speech-stop check (halts output playback only; goals remain active)
        if output_active_in_stream:
            stop_phrases = frozenset(p.lower() for p in config.stage0_shortcuts.speech_stop_phrases)
            if stripped in stop_phrases:
                return PreGateOutcome(
                    route="speech_stop",
                    addressed_to_ai=True,
                    reason="addressed_speech_stop",
                )

    # 4. Hard direct address bypasses Stage 1 Micro-Gate -> Stage 2 Full Parse
    if hard_addressed:
        return PreGateOutcome(
            route="direct_full_parse",
            addressed_to_ai=True,
            reason="hard_direct_address",
        )

    # 5. Ambient / latch turn -> Stage 1 1-token logprob Micro-Gate
    return PreGateOutcome(
        route="stage1_micro_gate",
        addressed_to_ai=in_latch,
        reason="ambient_latch_check" if in_latch else "ambient_turn",
    )
