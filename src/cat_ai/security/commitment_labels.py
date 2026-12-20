"""
Commitment provenance policy (refactor C5, moved verbatim from `runtime/engine.py`).

Deterministic, pure checks deciding which context a durable commitment (tool call, preapproved
grant, watch proposal or goal summary) depends on: distinctive content-token extraction, argument
grounding against the restricted commitment context, and the resulting commitment label
(A2 / P3 / MEDIUM-2, C2 R-IF1). Token overlap can add a dependency; it never proves independence
beyond what these rules state.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from cat_ai.schemas.common import ContextBundle, ContextFragment, InformationLabel, PermissionTier
from cat_ai.schemas.executive import ExecuteToolsOutput
from cat_ai.security.context_assembler import combine_labels

if TYPE_CHECKING:
    from cat_ai.state.world_state import WindowTurn

_TOKEN_EXTRACT_RE = re.compile(r"[a-z0-9][a-z0-9_'-]{2,}", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"\b(\d+(?:\.\d+)?)(?:°?[fc])?\b", re.IGNORECASE)
_WORD_BIGRAM_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_TIME_EXPR_RE = re.compile(
    r"(?:\b(?:soon|later|tonight|tomorrow|today|morning|afternoon|evening|noon|midnight|"
    r"sec(?:ond)?s?|min(?:ute)?s?|hrs?|hours?|days?|weeks?|am|pm|half\s+an\s+hour|quarter)\b|"
    r"\bin\s+\d+|\bat\s+\d+)",
    re.IGNORECASE,
)
_STOPWORD_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "are",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "can",
        "you",
        "your",
        "our",
        "their",
        "about",
        "please",
        "remind",
        "reminder",
        "set",
        "use",
        "turn",
        "home",
        "personal",
        "true",
        "false",
        "none",
        "text",
        "delay_sec",
        "target_f",
        "watch",
        "alert",
        "track",
        "goal",
        "user",
        "request",
        "unspecified",
        "cat",
        "cat-ai",
        "hey",
        "just",
        "now",
        "today",
        "tomorrow",
        "minutes",
        "minute",
        "hours",
        "hour",
        "seconds",
        "second",
        "sounds",
        "good",
        "great",
        "sure",
        "okay",
        "thanks",
        "thank",
        "sorry",
        "noted",
        "done",
        "hello",
        "check",
        "ready",
        "small",
        "talk",
        "number",
        "thing",
        "right",
        "there",
        "here",
        "help",
        "happy",
        "certainly",
        "welcome",
        "still",
    }
)


def extract_content_tokens(text: str) -> set[str]:
    """
    Extract distinctive content tokens for dependency checks (MEDIUM-2):
    - Word/identifier tokens (len >= 3, excluding boilerplate stopwords, keeping physical targets)
    - ALL numeric tokens (including 1-2 digit numbers like 85, 72, 6)
    - Underscore/space normalization (`living_room` <-> `living`, `room`, `living_room`)
    """
    out: set[str] = set()
    low = text.lower()
    for num_match in _NUM_TOKEN_RE.finditer(low):
        out.add(num_match.group(1))
    for match in _TOKEN_EXTRACT_RE.finditer(low):
        tok = match.group(0).strip("'\"")
        if len(tok) < 3:
            continue
        if "_" in tok:
            if tok not in _STOPWORD_TOKENS:
                out.add(tok)
            for part in tok.split("_"):
                part = part.strip("'\"")
                if not part:
                    continue
                if part.isdigit() or (len(part) >= 3 and part not in _STOPWORD_TOKENS):
                    out.add(part)
        elif tok not in _STOPWORD_TOKENS:
            out.add(tok)
    words = _WORD_BIGRAM_RE.findall(low)
    for w1, w2 in itertools.pairwise(words):
        if (
            len(w1) >= 3
            and len(w2) >= 3
            and w1 not in _STOPWORD_TOKENS
            and w2 not in _STOPWORD_TOKENS
        ):
            compound = f"{w1}_{w2}"
            if compound not in _STOPWORD_TOKENS:
                out.add(compound)
    return out


def flatten_argument_values(value: object) -> list[str]:
    """Flatten tool/grant argument values (excluding dict schema keys and None; preserving bools)."""
    if value is None:
        return []
    if isinstance(value, bool):
        return ["on" if value else "off"]
    if isinstance(value, dict):
        out: list[str] = []
        for v in value.values():
            out.extend(flatten_argument_values(v))
        return out
    if isinstance(value, (list, tuple, set)):
        out = []
        for v in value:
            out.extend(flatten_argument_values(v))
        return out
    return [str(value)]


def extract_durable_proposal_text(out: object) -> str:
    """Flatten durable commitment values (tool arg values, grant values, watches, goal summary)."""
    parts: list[str] = []
    if isinstance(out, ExecuteToolsOutput):
        for call in out.direct_tool_calls:
            parts.extend(flatten_argument_values(call.arguments))
    for grant_spec in getattr(out, "proposed_preapproved_actions", ()):
        parts.extend(flatten_argument_values(grant_spec.arguments))
    for prop in getattr(out, "memory_proposals", ()):
        if prop.kind == "watch_item":
            parts.append(f"{prop.predicate} {prop.value}")
    goal_summary = getattr(out, "goal_summary", None)
    if goal_summary:
        parts.append(str(goal_summary))
    return " ".join(parts)


def has_ungrounded_durable_args(
    out: object,
    *,
    bundle_text: str,
    bundle_tokens: set[str],
) -> bool:
    """
    Return True iff ANY proposed durable commitment tool/grant argument value (string or number!)
    or watch item value is NOT grounded in `commitment_bundle` (MEDIUM-2).
    """
    bundle_low = bundle_text.lower()
    has_time_expr = bool(_TIME_EXPR_RE.search(bundle_low))

    def _value_grounded(arg_key: str, val: object) -> bool:
        if val is None:
            return True
        if isinstance(val, bool):
            # P6-MED-2: Ground boolean polarity (e.g. home.toggle_light on=False vs on=True)
            # so guest-supplied polarity ("turn it off") cannot be dropped as independent!
            if arg_key == "on":
                pat = (
                    r"\b(on|enable|turn\s+on|switch\s+on|brighten|light\s+up)\b"
                    if val
                    else r"\b(off|shut|kill|disable|turn\s+off|switch\s+off|out)\b"
                )
                return re.search(pat, bundle_low) is not None
            pat = (
                r"\b(true|yes|on|enable|enabled)\b"
                if val
                else r"\b(false|no|off|disable|disabled)\b"
            )
            return re.search(pat, bundle_low) is not None
        if isinstance(val, dict):
            return all(_value_grounded(str(k), v) for k, v in val.items())
        if isinstance(val, (list, tuple, set)):
            return all(_value_grounded(arg_key, v) for v in val)
        if arg_key == "delay_sec":
            if has_time_expr:
                return True
            num_toks = extract_content_tokens(str(val))
            return bool(num_toks) and num_toks <= bundle_tokens
        raw_s = str(val).strip()
        if not raw_s:
            return True
        val_tokens = extract_content_tokens(raw_s)
        if val_tokens:
            return val_tokens <= bundle_tokens
        # Short literal value (e.g. "on", "ok", single char) -> require word match in request text
        return re.search(rf"(?<!\w){re.escape(raw_s.lower())}(?!\w)", bundle_low) is not None

    tool_calls = list(out.direct_tool_calls) if isinstance(out, ExecuteToolsOutput) else []
    grant_calls = list(getattr(out, "proposed_preapproved_actions", ()))
    for spec in (*tool_calls, *grant_calls):
        args = getattr(spec, "arguments", {}) or {}
        if args:
            for k, v in args.items():
                if not _value_grounded(str(k), v):
                    return True
        else:
            # Zero-argument durable call (e.g. home.disarm_alarm): require action/target token in request
            tool_name = str(getattr(spec, "tool_name", ""))
            action_part = tool_name.split(".", 1)[-1]
            action_tokens = extract_content_tokens(action_part)
            if action_tokens and not (action_tokens & bundle_tokens):
                return True

    for prop in getattr(out, "memory_proposals", ()):
        if prop.kind == "watch_item":
            val_tokens = extract_content_tokens(str(prop.value))
            if val_tokens and not (val_tokens <= bundle_tokens):
                return True
    return False


def is_other_or_lower_trust_turn(turn: WindowTurn, speaker_person_id: str | None) -> bool:
    """
    A window turn whose content the current speaker cannot vouch for (MEDIUM-2): another
    speaker's, a guest's or untrusted speaker's, an unverified (< 0.80) or tainted human turn,
    or a tainted efference copy.
    """
    if turn.is_efference_copy:
        return turn.effective_label.context_tainted
    return (
        turn.speaker_person_id != speaker_person_id
        or turn.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
        or turn.identity_confidence < 0.80
        or turn.effective_label.context_tainted
    )


def label_narrows(base: InformationLabel, other: InformationLabel) -> bool:
    """
    P4E-1: whether combining `other` into `base` would make `base` more restrictive: a
    visibility constraint it does not already carry, a stricter capture policy or taint.
    Content the current speaker said or saw can still be narrower
    than the commitment context (a private recall quoted back to them), so who spoke is not
    enough to decide whether an ungrounded proposal may depend on it.

    Expiry and trusted provenance are not compared: a trusted turn's expiry is its raw
    retention window, and the assistant's own clean replies are `self_output`, so every
    earlier turn would count. Untrusted content is tainted, so it (and its binding expiry,
    Decision 1) is folded in already.
    """
    combined = combine_labels([base, other], retention_class=base.retention_class)
    return (
        set(combined.visibility_constraints) != set(base.visibility_constraints)
        or combined.capture_policy != base.capture_policy
        or combined.context_tainted != base.context_tainted
    )


_UNTRUSTED_PROVENANCE: frozenset[str] = frozenset({"external_untrusted", "inferred"})


def reminder_storage_label(label: InformationLabel | None) -> InformationLabel | None:
    """
    P4E-2: the label a reminder keeps for as long as it exists. When the content is trusted
    (untainted, from neither untrusted nor inferred provenance), it drops its expiry: that
    expiry is the raw-retention window of the request it came from (90 days for a household
    member), not a limit on the commitment, which lasts until it is delivered or cancelled.
    Untrusted or tainted content keeps its binding expiry (Decision 1). Everything else is
    unchanged: visibility, capture policy, provenance, taint and lineage.
    """
    if (
        label is None
        or label.content_expires_at is None
        or label.context_tainted
        or label.provenance in _UNTRUSTED_PROVENANCE
    ):
        return label
    return label.model_copy(update={"content_expires_at": None})


def goal_summary_is_eligible(
    summary: str,
    *,
    commitment_bundle: ContextBundle,
    admitted_window_turns: Sequence[WindowTurn],
    goal_fragments: Sequence[ContextFragment],
    speaker_person_id: str | None,
) -> bool:
    """
    C2 commitment provenance: a goal summary is stored with the goal, so it may keep words
    the restricted commitment context does not contain only when nothing in view is another
    speaker's, lower-trust or tainted. Otherwise a paraphrase of that content could be
    stored under the clean commitment label merely because its words differ.
    """
    bundle_text = " ".join(f.content for f in commitment_bundle.fragments)
    if not (extract_content_tokens(summary) - extract_content_tokens(bundle_text)):
        return True
    base = commitment_bundle.effective_label
    if any(
        is_other_or_lower_trust_turn(t, speaker_person_id)
        or label_narrows(base, t.effective_label)
        for t in admitted_window_turns
    ):
        return False
    return not any(
        f.label.context_tainted
        or f.label.provenance == "external_untrusted"
        or label_narrows(base, f.label)
        for f in goal_fragments
    )


def resolve_commitment_label(
    *,
    out: object,
    commitment_bundle: ContextBundle,
    admitted_window_turns: tuple[WindowTurn, ...],
    speaker_person_id: str | None,
    goal_fragments: tuple[ContextFragment, ...] = (),
    has_durable_commitment: bool,
) -> InformationLabel:
    """
    Deterministically validate whether `out`'s durable commitment depends on any broad
    window turns outside `commitment_bundle` (A2 / P3 / MEDIUM-2).
    - R-IF1: the active-goal / pending-confirmation fragments the broad pass saw
      (`goal_fragments`) are candidate contributors exactly like window turns: a goal's
      label is combined when its text supplied novel tokens, or when durable arguments are
      ungrounded while a tainted goal was in view. A commitment does not inherit every
      goal in the stream merely because the broad prompt listed it.
    - If every distinctive token & tool/grant/watch argument value is grounded in
      `commitment_bundle`, returns `commitment_bundle.effective_label` (independent!).
    - If ANY broad window turn genuinely contributed novel tokens (including 1-2 digit
      numbers and physical target/domain words) into the commitment, conservatively
      combines that contributing turn's InformationLabel.
    - Fail-closed guard (MEDIUM-2): if ANY proposed durable tool/grant/watch argument
      value is NOT grounded in `commitment_bundle` while another speaker's or lower-trust
      (`GUEST`/`UNTRUSTED`/low-confidence/tainted) turn is in the broad window,
      conservatively combines those other-speaker / lower-trust window turn labels
      (NEVER silently dropping guest/other-speaker dependencies, taint, or 7d expiry!).
    """
    if not admitted_window_turns and not goal_fragments:
        return commitment_bundle.effective_label

    proposal_text = extract_durable_proposal_text(out)
    if not proposal_text.strip() and not has_durable_commitment:
        return commitment_bundle.effective_label

    bundle_text = " ".join(f.content for f in commitment_bundle.fragments)
    bundle_tokens = extract_content_tokens(bundle_text)
    proposal_tokens = extract_content_tokens(proposal_text)
    novel_tokens = proposal_tokens - bundle_tokens

    contributing_labels: list[InformationLabel] = []
    seen_turn_ids: set[str] = set()
    if novel_tokens:
        for turn in admitted_window_turns:
            turn_tokens = extract_content_tokens(turn.content)
            if novel_tokens & turn_tokens:
                contributing_labels.append(turn.effective_label)
                seen_turn_ids.add(turn.event_id)
        for frag in goal_fragments:
            if novel_tokens & extract_content_tokens(frag.content):
                contributing_labels.append(frag.label)
                seen_turn_ids.add(frag.fragment_id)

    if has_durable_commitment and has_ungrounded_durable_args(
        out,
        bundle_text=bundle_text,
        bundle_tokens=bundle_tokens,
    ):
        # P4E-1: besides other-speaker and lower-trust turns, anything in view whose label is
        # narrower than the commitment context (a private or expiring recall quoted back to
        # the speaker) may be what an ungrounded paraphrase came from.
        base = commitment_bundle.effective_label
        for turn in admitted_window_turns:
            if turn.event_id in seen_turn_ids:
                continue
            if is_other_or_lower_trust_turn(turn, speaker_person_id) or label_narrows(
                base, turn.effective_label
            ):
                contributing_labels.append(turn.effective_label)
                seen_turn_ids.add(turn.event_id)
        for frag in goal_fragments:
            if frag.fragment_id in seen_turn_ids:
                continue
            if (
                frag.label.context_tainted
                or frag.label.provenance == "external_untrusted"
                or label_narrows(base, frag.label)
            ):
                contributing_labels.append(frag.label)
                seen_turn_ids.add(frag.fragment_id)

    if not contributing_labels:
        return commitment_bundle.effective_label

    return combine_labels(
        [commitment_bundle.effective_label, *contributing_labels],
        retention_class="derived",
    )


__all__ = [
    "extract_content_tokens",
    "extract_durable_proposal_text",
    "flatten_argument_values",
    "goal_summary_is_eligible",
    "has_ungrounded_durable_args",
    "is_other_or_lower_trust_turn",
    "resolve_commitment_label",
]
