"""
Stage 0 Deterministic Code Pre-Gate (ARCHITECTURE.md v2.3 §6.4, §8.1).

Sub-millisecond routing with strict multi-party safety invariants:
- Verified stream admission (`sender_admitted`) and per-control authorization run BEFORE
  any shortcut or latch evaluation (HIGH-5, P1).
- Speech-stop, goal-cancel, and confirmation shortcuts ONLY fire when the sender is
  admitted and authorized, the utterance is addressed to the AI (@mention, reply-to-AI,
  admitted private_dm, or active speaker latch) AND a matching active output / goal /
  uniquely targeted PendingConfirmation exists in that exact stream_id.
- Active latch uses a monotonic local clock in live mode (M10 / P12) and bounded
  clock-skew tolerance (`-max_clock_skew_sec <= delta <= latch_window_sec`) in replay mode.
- Confirmations match ONLY a narrow exact-phrase allowlist from a required_approver_id
  within the confirmation TTL; ambiguous simultaneous confirmations fall through for
  explicit disambiguation unless uniquely bound by `reply_to_message_id` (P7).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

from cat_ai.config import SalienceConfig
from cat_ai.schemas.common import Modality
from cat_ai.schemas.executive import GoalRecord, PendingConfirmation
from cat_ai.schemas.perception import Percept
from cat_ai.schemas.state import SituationalState

_PUNCT_EDGE_RE = re.compile(r"^[\s.,!?;:\"'`~-]+|[\s.,!?;:\"'`~-]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_AUDIO_GREETING_COMMA_RE = re.compile(r"^(hey|okay|ok)\s*,\s*")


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


def _normalize_text(text: str, *, modality: Modality = Modality.TEXT) -> str:
    lowered = text.lower().strip()
    lowered = _MULTI_SPACE_RE.sub(" ", lowered)
    normalized = _PUNCT_EDGE_RE.sub("", lowered)
    if modality == Modality.AUDIO:
        # Whisper frequently transcribes "Hey, Cat, quiet" with a comma after the greeting.
        normalized = _AUDIO_GREETING_COMMA_RE.sub(r"\1 ", normalized)
    return normalized


def _effective_assistant_names(salience: SalienceConfig, modality: Modality) -> tuple[str, ...]:
    """Return assistant wake names for `modality` (spoken wake phrases apply to AUDIO only; A-H4)."""
    if modality == Modality.AUDIO:
        return tuple(dict.fromkeys((*salience.assistant_names, *salience.spoken_assistant_names)))
    return salience.assistant_names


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


def _mentions_assistant(
    text: str, assistant_names: tuple[str, ...], *, modality: Modality = Modality.TEXT
) -> bool:
    """
    Detect explicit assistant mentions (`@cat`, `cat-ai`, and spoken wake phrases on AUDIO).
    Avoids false triggers on common nouns like 'cat food' or 'Cat, stop that!'.
    """
    lowered = text.lower().strip()
    if modality == Modality.AUDIO:
        lowered = _MULTI_SPACE_RE.sub(" ", lowered)
        lowered = _AUDIO_GREETING_COMMA_RE.sub(r"\1 ", lowered)
    for name in assistant_names:
        nl = name.lower()
        escaped = re.escape(nl)
        if re.search(rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])", lowered):
            return True
    return False


def cancel_phrase_kind(
    text: str,
    salience: SalienceConfig,
    *,
    modality: Modality = Modality.TEXT,
) -> Literal["plural", "singular"] | None:
    """
    Whether `text`, without a leading assistant mention, is one of the configured Stage 0
    cancel phrases: `plural` (cancel everything) or `singular`.
    """
    names = _effective_assistant_names(salience, modality)
    norm = _normalize_text(text, modality=modality)
    stripped, _ = _strip_leading_mention(norm, names)
    plural = frozenset(p.lower() for p in salience.stage0_shortcuts.plural_cancel_phrases)
    if stripped in plural:
        return "plural"
    singular = frozenset(p.lower() for p in salience.stage0_shortcuts.singular_cancel_phrases)
    if stripped in singular:
        return "singular"
    return None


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
    sender_admitted: bool = True,
    control_authorized: bool = True,
    speech_stop_authorized: bool | None = None,
    cancel_authorized: bool | None = None,
    confirm_authorized: bool | None = None,
    last_ai_utterance_mono: float | None = None,
    now_mono: float | None = None,
    max_clock_skew_sec: float = 2.0,
    pending_confirmations_count: int = 0,
) -> PreGateOutcome:
    """Evaluate Stage 0 deterministic rules without invoking any LLM."""
    # HIGH-5 / P1: Unadmitted senders NEVER trigger shortcuts, latch, or direct stream access.
    if not sender_admitted:
        return PreGateOutcome(
            route="stage1_micro_gate",
            addressed_to_ai=False,
            reason="sender_not_admitted",
        )

    can_speech_stop = (
        control_authorized if speech_stop_authorized is None else speech_stop_authorized
    )
    can_cancel = control_authorized if cancel_authorized is None else cancel_authorized
    can_confirm = control_authorized if confirm_authorized is None else confirm_authorized

    ts = now or percept.timestamp
    names = _effective_assistant_names(config, percept.modality)
    norm = _normalize_text(percept.content, modality=percept.modality)
    stripped, leading_mention = _strip_leading_mention(norm, names)
    text_mention = leading_mention or _mentions_assistant(
        percept.content, names, modality=percept.modality
    )

    # Active latch (M10 / P12):
    # - Live mode (monotonic timestamps available): immune to wall-clock NTP jumps.
    # - Replay / event-time mode: allow bounded negative clock skew [-max_clock_skew_sec, latch_window_sec].
    in_latch = False
    floor_eligible = speaker_person_id is not None and situation.floor_holder_person_id in (
        "self",
        speaker_person_id,
    )
    if floor_eligible:
        latch_window = config.stage0_shortcuts.latch_window_sec
        if last_ai_utterance_mono is not None and now_mono is not None:
            delta_mono = now_mono - last_ai_utterance_mono
            if 0.0 <= delta_mono <= latch_window:
                in_latch = True
        elif situation.last_ai_utterance_at is not None:
            delta_event = (ts - situation.last_ai_utterance_at).total_seconds()
            skew = max(float(max_clock_skew_sec), 0.0)
            if -skew <= delta_event <= latch_window:
                in_latch = True

    hard_addressed = (
        percept.signals.direct_mention
        or percept.signals.reply_to_self
        or percept.signals.is_private_channel
        or situation.audience_mode == "private_dm"
        or text_mention
    )
    addressed_to_ai = hard_addressed or in_latch

    ambiguous_confirmation = False

    # Multi-party safety invariant: shortcuts NEVER trigger unless addressed to AI.
    if addressed_to_ai:
        # 1. Exact-phrase confirmation check against unexpired PendingConfirmations in THIS stream
        # Review CRITICAL-1: enforce tool risk-tier identity_confidence floor so display-name spoofs
        # NEVER bypass confirmation checks!
        if can_confirm and pending_confirmations_in_stream and speaker_person_id is not None:
            allowlist = frozenset(p.lower() for p in config.stage0_shortcuts.confirmation_allowlist)
            if stripped in allowlist:
                unexpired_in_stream = [
                    c
                    for c in pending_confirmations_in_stream
                    if c.stream_id == percept.stream_id and c.expires_at >= ts
                ]
                valid_confs = [
                    c
                    for c in unexpired_in_stream
                    if speaker_person_id in c.required_approver_ids
                    and identity_confidence
                    >= (
                        confirm_confidence_for_tool(c.tool_name)
                        if confirm_confidence_for_tool is not None
                        else 0.75
                    )
                ]
                if valid_confs:
                    reply_id = percept.signals.reply_to_message_id
                    disambiguated = (
                        [
                            c
                            for c in valid_confs
                            if reply_id
                            in (str(c.confirmation_id), str(c.action_id), str(c.goal_id))
                        ]
                        if reply_id
                        else []
                    )
                    effective_pending_count = max(
                        pending_confirmations_count,
                        len(unexpired_in_stream),
                        len(valid_confs),
                    )
                    if len(disambiguated) == 1:
                        return PreGateOutcome(
                            route="confirmation_reply",
                            addressed_to_ai=True,
                            reason="exact_confirmation_disambiguated_by_reply",
                            matched_confirmation_id=disambiguated[0].confirmation_id,
                        )
                    if effective_pending_count <= 1 and len(valid_confs) == 1:
                        return PreGateOutcome(
                            route="confirmation_reply",
                            addressed_to_ai=True,
                            reason="exact_confirmation_from_authorized_approver",
                            matched_confirmation_id=valid_confs[0].confirmation_id,
                        )
                    # P7: Ambiguous simultaneous confirmations fall through for explicit disambiguation.
                    ambiguous_confirmation = True

        # 2. Goal-cancel check (requires active goal in THIS stream + verified identity_confidence)
        stream_active_goals = [
            g
            for g in active_goals_in_stream
            if g.stream_id == percept.stream_id
            and g.status in ("active", "awaiting_worker", "awaiting_confirmation")
        ]
        if can_cancel and stream_active_goals and identity_confidence >= min_cancel_confidence:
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
                    owned = [
                        g for g in stream_active_goals if g.owner_person_id == speaker_person_id
                    ]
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

        # 3. Speech-stop check (halts output playback only; goals & due reminders remain active)
        if can_speech_stop and output_active_in_stream:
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
            reason=(
                "ambiguous_pending_confirmations"
                if ambiguous_confirmation
                else "hard_direct_address"
            ),
        )

    # 5. Ambient / latch turn -> Stage 1 1-token logprob Micro-Gate
    return PreGateOutcome(
        route="stage1_micro_gate",
        addressed_to_ai=in_latch,
        reason=(
            "ambiguous_pending_confirmations"
            if ambiguous_confirmation
            else ("ambient_latch_check" if in_latch else "ambient_turn")
        ),
    )
