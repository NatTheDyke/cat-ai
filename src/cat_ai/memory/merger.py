"""
Adaptive Audience-Filtered `MemoryMerger` & Bounded 1-Step Escalation
(ARCHITECTURE.md v2.3 §6.1, §6.3, §7.1–7.3; Phase 2 Contract C5).

Retrieves and merges context across all three durable memory stores:
1. Raw exact STM (`short_term_events_fts`, explicitly excluding expired rows).
2. 3-time bi-temporal `BELIEF_ASSERTIONS` (lexical/subject + `sqlite-vec` hybrid RRF).
3. `LTM_EPISODES` (FTS5 + `sqlite-vec` hybrid RRF).

Security & Information-Flow Invariants:
- Fail-closed on empty/invalid `allowed_scopes`, empty queries, or non-positive budgets.
- Preserves full multi-scope `visibility_constraints` (never downgrading to a single
  `visibility_scope`), `capture_policy`, `provenance`, `context_tainted`, `retention_class`,
  `content_expires_at`, and `source_ids` on every emitted `ContextFragment`.
- Revalidates every candidate hit against `label_permitted_for_audience`, `label_not_expired`,
  `label_permits_persistence`, `not store.is_fenced(...)`, and 3-time bi-temporal bounds.
- Wraps any `external_untrusted` or `context_tainted` fragment inside
  `<untrusted_external_data>...</untrusted_external_data>` with embedded closing tags
  neutralized.
- Surfaces `contested` beliefs prominently with `[CONTESTED]`.
- Hard-caps `escalate_recall(...)` to at most one escalation step per turn.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from cat_ai.memory.sqlite_store import (
    SqliteCognitiveStore,
    StoredBeliefAssertion,
    StoredEvent,
    StoredLtmEpisode,
)
from cat_ai.runtime.embeddings import EmbeddingProvider
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextFragment,
    InformationLabel,
    ProvenanceLevel,
    RetentionClass,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.perception import IntentType
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    combine_labels,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)

QueryProfile = Literal["exact_quote", "factual_temporal", "balanced"]

RRF_K: int = 60

_VALID_PROFILES: frozenset[str] = frozenset({"exact_quote", "factual_temporal", "balanced"})
_VALID_PROVENANCES: frozenset[str] = frozenset(
    {
        "user_verified",
        "user_stated",
        "system_internal",
        "external_untrusted",
        "inferred",
        "self_output",
    }
)
_VALID_RETENTION_CLASSES: frozenset[str] = frozenset({"raw", "derived", "approved_ltm"})

_STORE_KEYS: tuple[str, str, str] = ("stm", "belief", "episode")
_PROFILE_WEIGHTS: dict[QueryProfile, dict[str, float]] = {
    "exact_quote": {"stm": 0.60, "belief": 0.20, "episode": 0.20},
    "factual_temporal": {"stm": 0.20, "belief": 0.45, "episode": 0.35},
    "balanced": {"stm": 0.35, "belief": 0.35, "episode": 0.30},
}
_PROFILE_PRIORITY: dict[QueryProfile, tuple[str, str, str]] = {
    "exact_quote": ("stm", "belief", "episode"),
    "factual_temporal": ("belief", "episode", "stm"),
    "balanced": ("stm", "belief", "episode"),
}

_UNTRUSTED_OPEN_TAG = "<untrusted_external_data>"
_UNTRUSTED_CLOSE_TAG = "</untrusted_external_data>"
_UNTRUSTED_CLOSE_RE = re.compile(r"</\s*untrusted_external_data\s*>", re.IGNORECASE)
_EPOCH_EXPIRED = datetime(1970, 1, 1, tzinfo=UTC)

_EXACT_QUOTE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'"[^"\n]{2,}"'),
    re.compile(
        r"\b(?:exact(?:ly)?|verbatim|word\s+for\s+word|quote|quoted|quoting|"
        r"exact\s+words|exact\s+phrase|phrasing|wording|literal(?:ly)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+did\s+(?:i|you|we|they|he|she|[a-z0-9_'-]+)\s+"
        r"(?:just\s+)?(?:say|mention|ask|tell|write|type|send|reply)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:just\s+said|just\s+now|a\s+minute\s+ago|earlier\s+today|"
        r"last\s+message|previous\s+message|last\s+turn|recent\s+message|"
        r"confirmation\s+code|tracking\s+number|error\s+message|stack\s+trace)\b",
        re.IGNORECASE,
    ),
)

_FACTUAL_TEMPORAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:when\s+did|where\s+did|used\s+to|back\s+in|as\s+of|at\s+that\s+time|"
        r"previously|formerly|histor(?:y|ical)|timeline|moved\s+to|lived\s+in|"
        r"before\s+(?:19|20)\d{2}|after\s+(?:19|20)\d{2}|in\s+(?:19|20)\d{2}|"
        r"in\s+(?:january|february|march|april|may|june|july|august|september|"
        r"october|november|december)|last\s+(?:year|month|week|summer|winter|spring|fall|autumn))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:prefer(?:s|red|ence|ences)?|favorite|favourite|allergic|allerg(?:y|ies)|"
        r"diet(?:ary)?|likes?\s+to|dislikes?|hates?|loves?|works?\s+at|lives?\s+in|"
        r"birthday|anniversary|address|pronouns?|beliefs?|facts?\s+about|"
        r"remember\s+(?:that|about|where|when|who|what)|know\s+about)\b",
        re.IGNORECASE,
    ),
)

__all__ = [
    "RRF_K",
    "MemoryMerger",
    "MemoryQueryContext",
    "MergedMemoryPacket",
    "QueryProfile",
    "allocate_store_quotas",
    "classify_query_profile",
    "label_from_belief_assertion",
    "label_from_ltm_episode",
    "label_from_stored_event",
    "merge_memory_packets",
    "sanitize_untrusted_text",
    "wrap_untrusted_memory",
]


@dataclass(frozen=True)
class MemoryQueryContext:
    """Parameters governing a single audience-filtered adaptive memory recall pass."""

    queries: tuple[str, ...]
    allowed_scopes: tuple[str, ...]
    stream_id: str | None = None
    world_time_utc: datetime | None = None
    belief_time_utc: datetime | None = None
    now: datetime | None = None
    intent: IntentType | None = None
    profile_override: QueryProfile | None = None
    max_fragments: int = 8
    max_chars: int = 3200
    skip_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class MergedMemoryPacket:
    """Merged, audience-verified, labelled memory fragments returned to the Executive."""

    fragments: tuple[ContextFragment, ...]
    profile: QueryProfile
    stm_count: int
    belief_count: int
    episode_count: int
    has_untrusted: bool
    context_tainted: bool
    escalation_used: bool = False
    seen_ids: frozenset[str] = frozenset()

    @property
    def recalled_ids(self) -> tuple[str, ...]:
        """Ordered fragment IDs (event_id / assertion_id / episode_summary_id) for trace logging."""
        return tuple(frag.fragment_id for frag in self.fragments)

    @property
    def effective_label(self) -> InformationLabel | None:
        """Monotonic combined InformationLabel across all admitted fragments, or None if empty."""
        if not self.fragments:
            return None
        return combine_labels([frag.label for frag in self.fragments], retention_class="derived")


@dataclass(frozen=True)
class _Candidate:
    store_kind: Literal["stm", "belief", "episode"]
    score: float
    body: str
    is_untrusted: bool
    fragment: ContextFragment


def _is_valid_scope(scope: object) -> bool:
    if not isinstance(scope, str):
        return False
    s = scope.strip()
    if not s or s == FAIL_CLOSED_SCOPE:
        return False
    if s in ("public", "household"):
        return True
    if s.startswith("private:"):
        return bool(s[len("private:") :].strip())
    if s.startswith("stream:"):
        return bool(s[len("stream:") :].strip())
    return False


def _validate_allowed_scopes(allowed_scopes: Sequence[str]) -> tuple[str, ...] | None:
    """Validate allowed_scopes fail-closed: reject empty, sentinel, or malformed scopes."""
    if not allowed_scopes or isinstance(allowed_scopes, (str, bytes, bytearray)):
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in allowed_scopes:
        if not _is_valid_scope(raw):
            return None
        scope = raw.strip()
        if scope not in seen:
            seen.add(scope)
            cleaned.append(scope)
    return tuple(cleaned) if cleaned else None


def _parse_aware_utc_opt(value: str | datetime | None) -> tuple[bool, datetime | None]:
    """Parse an optional ISO/datetime timestamp fail-closed; returns (ok, aware_dt | None)."""
    if value is None:
        return True, None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return False, None
        return True, value.astimezone(UTC)
    if not isinstance(value, str) or not value.strip():
        return False, None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False, None
    if parsed.tzinfo is None:
        return False, None
    return True, parsed.astimezone(UTC)


def _extract_visibility_constraints(
    visibility_constraints: Sequence[str],
    visibility_scope: str | None,
) -> tuple[str, ...]:
    """
    Preserve the record's full multi-scope `visibility_constraints` conjunction fail-closed.
    Never downgrades a multi-constraint record to its single `visibility_scope`.
    """
    if isinstance(visibility_scope, str) and visibility_scope.strip() == FAIL_CLOSED_SCOPE:
        return (FAIL_CLOSED_SCOPE,)

    raw_items: Sequence[str]
    if visibility_constraints:
        raw_items = visibility_constraints
    elif isinstance(visibility_scope, str) and visibility_scope.strip():
        raw_items = (visibility_scope.strip(),)
    else:
        return (FAIL_CLOSED_SCOPE,)

    cleaned: list[str] = []
    for item in raw_items:
        if not _is_valid_scope(item):
            return (FAIL_CLOSED_SCOPE,)
        cleaned.append(item.strip())

    unique = sorted(set(cleaned))
    if len(unique) > 1 and "public" in unique:
        unique = [c for c in unique if c != "public"]
    return tuple(unique) if unique else (FAIL_CLOSED_SCOPE,)


def _normalize_capture_policy(raw: object) -> CapturePolicy:
    if isinstance(raw, CapturePolicy):
        return raw
    if isinstance(raw, str):
        try:
            return CapturePolicy(raw)
        except ValueError:
            return CapturePolicy.NO_STORE
    return CapturePolicy.NO_STORE


def _normalize_provenance(raw: object) -> ProvenanceLevel:
    if isinstance(raw, str) and raw in _VALID_PROVENANCES:
        return raw  # type: ignore[return-value]
    return "external_untrusted"


def _normalize_retention_class(raw: object, default: RetentionClass) -> RetentionClass:
    if isinstance(raw, str) and raw in _VALID_RETENTION_CLASSES:
        return raw  # type: ignore[return-value]
    return default


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize embedded closing tags so untrusted content cannot break out of delimiters."""
    return _UNTRUSTED_CLOSE_RE.sub(r"<\/untrusted_external_data>", text)


def wrap_untrusted_memory(text: str) -> str:
    """Wrap untrusted or tainted memory content inside `<untrusted_external_data>...</untrusted_external_data>`."""
    return f"{_UNTRUSTED_OPEN_TAG}{sanitize_untrusted_text(text)}{_UNTRUSTED_CLOSE_TAG}"


def label_from_stored_event(event: StoredEvent) -> InformationLabel:
    """Reconstruct a full fail-closed `InformationLabel` from a persisted `StoredEvent`."""
    constraints = _extract_visibility_constraints(
        event.visibility_constraints, event.visibility_scope
    )
    cap_policy = _normalize_capture_policy(event.capture_policy)
    provenance = _normalize_provenance(event.provenance)
    tainted = bool(event.context_tainted or provenance == "external_untrusted")
    retention_class = _normalize_retention_class(event.retention_class, "raw")
    exp_ok, exp_dt = _parse_aware_utc_opt(event.retention_expires_at)
    if not exp_ok:
        exp_dt = _EPOCH_EXPIRED
    return InformationLabel(
        visibility_constraints=constraints,
        capture_policy=cap_policy,
        provenance=provenance,
        context_tainted=tainted,
        retention_class=retention_class,
        content_expires_at=exp_dt,
        source_ids=(event.event_id,),
    )


def label_from_belief_assertion(belief: StoredBeliefAssertion) -> InformationLabel:
    """Reconstruct a full fail-closed `InformationLabel` from a persisted `StoredBeliefAssertion`."""
    constraints = _extract_visibility_constraints(
        belief.visibility_constraints, belief.visibility_scope
    )
    cap_policy = _normalize_capture_policy(belief.capture_policy)
    provenance = _normalize_provenance(belief.provenance)
    tainted = bool(belief.context_tainted or provenance == "external_untrusted")
    retention_class = _normalize_retention_class(belief.retention_class, "approved_ltm")
    exp_ok, exp_dt = _parse_aware_utc_opt(belief.content_expires_at)
    if not exp_ok:
        exp_dt = _EPOCH_EXPIRED
    return InformationLabel(
        visibility_constraints=constraints,
        capture_policy=cap_policy,
        provenance=provenance,
        context_tainted=tainted,
        retention_class=retention_class,
        content_expires_at=exp_dt,
        source_ids=(belief.assertion_id,),
    )


def label_from_ltm_episode(episode: StoredLtmEpisode) -> InformationLabel:
    """Reconstruct a full fail-closed `InformationLabel` from a persisted `StoredLtmEpisode`."""
    constraints = _extract_visibility_constraints(
        episode.visibility_constraints, episode.visibility_scope
    )
    cap_policy = _normalize_capture_policy(episode.capture_policy)
    provenance = _normalize_provenance(episode.provenance)
    tainted = bool(episode.context_tainted or provenance == "external_untrusted")
    retention_class = _normalize_retention_class(episode.retention_class, "approved_ltm")
    exp_ok, exp_dt = _parse_aware_utc_opt(episode.content_expires_at)
    if not exp_ok:
        exp_dt = _EPOCH_EXPIRED
    return InformationLabel(
        visibility_constraints=constraints,
        capture_policy=cap_policy,
        provenance=provenance,
        context_tainted=tainted,
        retention_class=retention_class,
        content_expires_at=exp_dt,
        source_ids=(episode.episode_summary_id,),
    )


def classify_query_profile(ctx: MemoryQueryContext) -> QueryProfile:
    """
    Classify retrieval query/intent into an adaptive budget profile:
    - `"exact_quote"`: favors raw STM FTS5 (~60% STM, ~20% beliefs, ~20% episodes).
    - `"factual_temporal"`: favors 3-time beliefs + episodes (~45% beliefs, ~35% episodes, ~20% STM).
    - `"balanced"`: even hybrid (~35% STM, ~35% beliefs, ~30% episodes).
    """
    if ctx.profile_override is not None:
        if ctx.profile_override not in _VALID_PROFILES:
            raise ValueError(f"Unsupported QueryProfile override: {ctx.profile_override!r}")
        return ctx.profile_override

    if ctx.world_time_utc is not None or ctx.belief_time_utc is not None:
        return "factual_temporal"

    joined = " ".join(q.strip() for q in ctx.queries if isinstance(q, str) and q.strip())
    if not joined:
        if ctx.intent in (IntentType.STATEMENT_OF_FACT, IntentType.CORRECTION):
            return "factual_temporal"
        return "balanced"

    exact_score = sum(1 for pat in _EXACT_QUOTE_PATTERNS if pat.search(joined))
    factual_score = sum(1 for pat in _FACTUAL_TEMPORAL_PATTERNS if pat.search(joined))

    if exact_score > factual_score:
        return "exact_quote"
    if factual_score > exact_score:
        return "factual_temporal"
    if exact_score == 0 and ctx.intent in (IntentType.STATEMENT_OF_FACT, IntentType.CORRECTION):
        return "factual_temporal"
    return "balanced"


def allocate_store_quotas(max_fragments: int, profile: QueryProfile) -> dict[str, int]:
    """Apportion `max_fragments` across `(stm, belief, episode)` via Largest Remainder Method."""
    if max_fragments <= 0:
        return {"stm": 0, "belief": 0, "episode": 0}
    weights = _PROFILE_WEIGHTS[profile]
    priority = _PROFILE_PRIORITY[profile]
    exact = {k: max_fragments * weights[k] for k in _STORE_KEYS}
    quotas = {k: int(exact[k]) for k in _STORE_KEYS}
    remaining = max_fragments - sum(quotas.values())
    if remaining > 0:
        order = sorted(
            _STORE_KEYS,
            key=lambda k: (round(exact[k] - quotas[k], 9), -priority.index(k)),
            reverse=True,
        )
        for key in order[:remaining]:
            quotas[key] += 1
    return quotas


def _infer_fragment_store_kind(content: str) -> Literal["stm", "belief", "episode"]:
    inner = content.removeprefix(_UNTRUSTED_OPEN_TAG)
    if inner.startswith("[BELIEF]"):
        return "belief"
    if inner.startswith("[EPISODE"):
        return "episode"
    return "stm"


def merge_memory_packets(
    base: MergedMemoryPacket,
    delta: MergedMemoryPacket,
) -> MergedMemoryPacket:
    """Merge an initial packet and an escalated delta packet monotonically without duplicates."""
    seen_frag_ids: set[str] = set()
    merged: list[ContextFragment] = []
    for frag in (*base.fragments, *delta.fragments):
        if frag.fragment_id in seen_frag_ids:
            continue
        seen_frag_ids.add(frag.fragment_id)
        merged.append(frag)

    base_ids = {f.fragment_id for f in base.fragments}
    delta_ids = {f.fragment_id for f in delta.fragments}
    if not (base_ids & delta_ids):
        stm_count = base.stm_count + delta.stm_count
        belief_count = base.belief_count + delta.belief_count
        episode_count = base.episode_count + delta.episode_count
    else:
        stm_count = 0
        belief_count = 0
        episode_count = 0
        for frag in merged:
            kind = _infer_fragment_store_kind(frag.content)
            if kind == "stm":
                stm_count += 1
            elif kind == "belief":
                belief_count += 1
            else:
                episode_count += 1

    has_untrusted = (
        base.has_untrusted
        or delta.has_untrusted
        or any(
            f.label.provenance == "external_untrusted" or f.label.context_tainted for f in merged
        )
    )
    context_tainted = (
        base.context_tainted
        or delta.context_tainted
        or any(
            f.label.context_tainted or f.label.provenance == "external_untrusted" for f in merged
        )
    )
    return MergedMemoryPacket(
        fragments=tuple(merged),
        profile=base.profile,
        stm_count=stm_count,
        belief_count=belief_count,
        episode_count=episode_count,
        has_untrusted=has_untrusted,
        context_tainted=context_tainted,
        escalation_used=base.escalation_used or delta.escalation_used,
        seen_ids=base.seen_ids | delta.seen_ids | frozenset(seen_frag_ids),
    )


def _format_stm_body(event: StoredEvent) -> str:
    raw = event.raw_content.strip()
    speaker = (event.speaker_person_id or "").strip()
    if speaker and not raw.lower().startswith(f"{speaker.lower()}:"):
        return f"[STM {event.event_timestamp}] {speaker}: {raw}"
    return f"[STM {event.event_timestamp}] {raw}"


def _format_belief_body(belief: StoredBeliefAssertion) -> str:
    if belief.valid_until is not None:
        time_info = f"valid={belief.valid_from}..{belief.valid_until}"
    else:
        time_info = f"valid_from={belief.valid_from}"
    if belief.valid_time_precision and belief.valid_time_precision != "exact":
        time_info = f"{time_info} ({belief.valid_time_precision})"

    if belief.assertion_status == "contested":
        prefix = "[BELIEF][CONTESTED]"
    elif belief.assertion_status in ("superseded", "retracted"):
        prefix = f"[BELIEF][HISTORICAL:{belief.assertion_status.upper()}]"
    else:
        prefix = "[BELIEF]"
    return (
        f"{prefix} {belief.subject_key} | {belief.predicate}: {belief.object_value} "
        f"(conf={belief.confidence:.2f}, {time_info})"
    )


def _format_episode_body(episode: StoredLtmEpisode) -> str:
    summary = episode.summary_text.strip()
    participants = ",".join(p.strip() for p in episode.participant_ids if p and p.strip())
    if participants:
        return (
            f"[EPISODE {episode.episode_start}..{episode.episode_end} | {participants}] {summary}"
        )
    return f"[EPISODE {episode.episode_start}..{episode.episode_end}] {summary}"


def _truncate_candidate_to_chars(candidate: _Candidate, max_chars: int) -> _Candidate | None:
    """Truncate a single oversized candidate safely while keeping untrusted wrappers balanced."""
    if max_chars <= 0:
        return None
    if len(candidate.fragment.content) <= max_chars:
        return candidate

    if candidate.is_untrusted:
        wrapper_len = len(_UNTRUSTED_OPEN_TAG) + len(_UNTRUSTED_CLOSE_TAG)
        avail = max_chars - wrapper_len
        if avail < 8:
            return None
        sanitized = sanitize_untrusted_text(candidate.body)
        if len(sanitized) > avail:
            trimmed = sanitized[: avail - 3].rstrip() + "..."
            trimmed = sanitize_untrusted_text(trimmed)
            if len(trimmed) > avail:
                trimmed = trimmed[:avail]
        else:
            trimmed = sanitized
        new_content = f"{_UNTRUSTED_OPEN_TAG}{trimmed}{_UNTRUSTED_CLOSE_TAG}"
    else:
        if max_chars < 4:
            return None
        trimmed = candidate.body[: max_chars - 3].rstrip() + "..."
        new_content = trimmed[:max_chars]

    if len(new_content) > max_chars:
        return None
    return _Candidate(
        store_kind=candidate.store_kind,
        score=candidate.score,
        body=candidate.body,
        is_untrusted=candidate.is_untrusted,
        fragment=candidate.fragment.model_copy(update={"content": new_content}),
    )


def _belief_matches_bitemporal_window(
    belief: StoredBeliefAssertion,
    *,
    world_time_utc: datetime,
    belief_time_utc: datetime,
) -> bool:
    """Fail-closed Python revalidation of 3-time bi-temporal predicates (§7.1)."""
    vf_ok, vf_dt = _parse_aware_utc_opt(belief.valid_from)
    vu_ok, vu_dt = _parse_aware_utc_opt(belief.valid_until)
    rec_ok, rec_dt = _parse_aware_utc_opt(belief.recorded_at)
    inv_ok, inv_dt = _parse_aware_utc_opt(belief.invalidated_at)
    if not (vf_ok and vu_ok and rec_ok and inv_ok) or vf_dt is None or rec_dt is None:
        return False
    if vf_dt > world_time_utc:
        return False
    if vu_dt is not None and vu_dt <= world_time_utc:
        return False
    if rec_dt > belief_time_utc:
        return False
    return inv_dt is None or inv_dt > belief_time_utc


def _empty_packet(
    *,
    profile: QueryProfile,
    escalation_used: bool = False,
    seen_ids: frozenset[str] = frozenset(),
) -> MergedMemoryPacket:
    return MergedMemoryPacket(
        fragments=(),
        profile=profile,
        stm_count=0,
        belief_count=0,
        episode_count=0,
        has_untrusted=False,
        context_tainted=False,
        escalation_used=escalation_used,
        seen_ids=seen_ids,
    )


class MemoryMerger:
    """
    Adaptive audience-filtered retriever merging exact STM FTS5, 3-time bi-temporal
    `BELIEF_ASSERTIONS` (lexical + vector RRF), and `LTM_EPISODES` (FTS5 + vector RRF).
    """

    def __init__(
        self,
        *,
        store: SqliteCognitiveStore,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder

    async def recall(self, ctx: MemoryQueryContext) -> MergedMemoryPacket:
        """Execute an adaptive, fail-closed, audience-filtered recall pass across all 3 stores."""
        return await self._execute_recall(
            ctx,
            escalation_used=False,
            prior_seen_ids=frozenset(),
        )

    async def escalate_recall(
        self,
        extra_memory_query: str,
        *,
        base_ctx: MemoryQueryContext,
        previous_packet: MergedMemoryPacket | None = None,
        max_additional_fragments: int = 6,
    ) -> MergedMemoryPacket:
        """
        Execute at most ONE bounded recall escalation step per turn (C5 Invariant 5).

        If `previous_packet` already has `escalation_used=True`, immediately returns an
        empty delta packet with `escalation_used=True` without querying the store or embedder.
        """
        if previous_packet is not None and previous_packet.escalation_used:
            return _empty_packet(
                profile=previous_packet.profile,
                escalation_used=True,
                seen_ids=previous_packet.seen_ids,
            )

        prior_seen = previous_packet.seen_ids if previous_packet is not None else frozenset()
        extra_clean = extra_memory_query.strip() if isinstance(extra_memory_query, str) else ""

        # Validate timestamps fail-closed even when short-circuiting on blank query/scopes.
        self._validate_context_timestamps(base_ctx)

        if not extra_clean or max_additional_fragments <= 0 or base_ctx.max_chars <= 0:
            profile = (
                previous_packet.profile
                if previous_packet is not None
                else classify_query_profile(base_ctx)
            )
            return _empty_packet(
                profile=profile,
                escalation_used=True,
                seen_ids=prior_seen,
            )

        dedup_ids = frozenset(base_ctx.skip_ids) | prior_seen
        escalated_ctx = MemoryQueryContext(
            queries=(extra_clean,),
            allowed_scopes=base_ctx.allowed_scopes,
            stream_id=base_ctx.stream_id,
            world_time_utc=base_ctx.world_time_utc,
            belief_time_utc=base_ctx.belief_time_utc,
            now=base_ctx.now,
            intent=base_ctx.intent,
            profile_override=base_ctx.profile_override,
            max_fragments=max_additional_fragments,
            max_chars=base_ctx.max_chars,
            skip_ids=dedup_ids,
        )
        return await self._execute_recall(
            escalated_ctx,
            escalation_used=True,
            prior_seen_ids=prior_seen,
        )

    @staticmethod
    def _validate_context_timestamps(
        ctx: MemoryQueryContext,
    ) -> tuple[datetime, datetime, datetime]:
        effective_now = ctx.now if ctx.now is not None else utc_now()
        to_utc_iso(effective_now)
        if ctx.world_time_utc is not None:
            to_utc_iso(ctx.world_time_utc)
        if ctx.belief_time_utc is not None:
            to_utc_iso(ctx.belief_time_utc)
        wt = (ctx.world_time_utc or effective_now).astimezone(UTC)
        bt = (ctx.belief_time_utc or effective_now).astimezone(UTC)
        return effective_now.astimezone(UTC), wt, bt

    async def _execute_recall(
        self,
        ctx: MemoryQueryContext,
        *,
        escalation_used: bool,
        prior_seen_ids: frozenset[str],
    ) -> MergedMemoryPacket:
        effective_now, world_dt, belief_dt = self._validate_context_timestamps(ctx)
        profile = classify_query_profile(ctx)

        # 1. Fail-closed validation gate BEFORE touching SQLite or embedder.
        allowed_scopes = _validate_allowed_scopes(ctx.allowed_scopes)
        clean_queries = tuple(
            dict.fromkeys(
                q.strip() for q in ctx.queries if isinstance(q, str) and q.strip()
            )
        )
        if (
            allowed_scopes is None
            or not clean_queries
            or ctx.max_fragments <= 0
            or ctx.max_chars <= 0
        ):
            return _empty_packet(
                profile=profile,
                escalation_used=escalation_used,
                seen_ids=prior_seen_ids,
            )

        skip_ids = frozenset(str(sid) for sid in ctx.skip_ids if sid)
        fetch_limit = min(max(ctx.max_fragments * 2, 12) + len(skip_ids), 256)

        # Compute query embeddings once per unique query when an embedder is configured.
        query_embeddings: dict[str, tuple[float, ...]] = {}
        if self._embedder is not None:
            for q in clean_queries:
                query_embeddings[q] = await self._embedder.embed_query(q)

        # 2. Retrieve & RRF-fuse candidates from each of the 3 stores.
        stm_candidates = await self._retrieve_stm_candidates(
            queries=clean_queries,
            allowed_scopes=allowed_scopes,
            stream_id=ctx.stream_id,
            effective_now=effective_now,
            skip_ids=skip_ids,
            fetch_limit=fetch_limit,
        )
        belief_candidates = await self._retrieve_belief_candidates(
            queries=clean_queries,
            query_embeddings=query_embeddings,
            allowed_scopes=allowed_scopes,
            world_time_utc=ctx.world_time_utc,
            belief_time_utc=ctx.belief_time_utc,
            world_dt=world_dt,
            belief_dt=belief_dt,
            effective_now=effective_now,
            skip_ids=skip_ids,
            fetch_limit=fetch_limit,
        )
        episode_candidates = await self._retrieve_episode_candidates(
            queries=clean_queries,
            query_embeddings=query_embeddings,
            allowed_scopes=allowed_scopes,
            stream_id=ctx.stream_id,
            effective_now=effective_now,
            skip_ids=skip_ids,
            fetch_limit=fetch_limit,
        )

        # 3. Adaptive quota fill + D'Hondt unused-slot redistribution + char budget enforcement.
        admitted = self._select_admitted_candidates(
            candidates_by_store={
                "stm": stm_candidates,
                "belief": belief_candidates,
                "episode": episode_candidates,
            },
            profile=profile,
            max_fragments=ctx.max_fragments,
            max_chars=ctx.max_chars,
        )

        # 4. Assemble final packet with exact store counts, taint flags, and seen_ids.
        fragments = tuple(c.fragment for c in admitted)
        stm_count = sum(1 for c in admitted if c.store_kind == "stm")
        belief_count = sum(1 for c in admitted if c.store_kind == "belief")
        episode_count = sum(1 for c in admitted if c.store_kind == "episode")
        has_untrusted = any(
            c.is_untrusted
            or c.fragment.label.provenance == "external_untrusted"
            or c.fragment.label.context_tainted
            for c in admitted
        )
        context_tainted = any(
            c.fragment.label.context_tainted
            or c.fragment.label.provenance == "external_untrusted"
            for c in admitted
        )
        new_seen = frozenset(frag.fragment_id for frag in fragments)
        return MergedMemoryPacket(
            fragments=fragments,
            profile=profile,
            stm_count=stm_count,
            belief_count=belief_count,
            episode_count=episode_count,
            has_untrusted=has_untrusted,
            context_tainted=context_tainted,
            escalation_used=escalation_used,
            seen_ids=prior_seen_ids | new_seen,
        )

    async def _retrieve_stm_candidates(
        self,
        *,
        queries: tuple[str, ...],
        allowed_scopes: tuple[str, ...],
        stream_id: str | None,
        effective_now: datetime,
        skip_ids: frozenset[str],
        fetch_limit: int,
    ) -> list[_Candidate]:
        rrf_scores: dict[str, float] = {}
        events_by_id: dict[str, StoredEvent] = {}

        for q in queries:
            hits = await self._store.search_stm_fts(
                query=q,
                allowed_visibility_scopes=allowed_scopes,
                limit=fetch_limit,
                now=effective_now,
                include_expired=False,
            )
            for rank, ev in enumerate(hits, start=1):
                if ev.event_id in skip_ids:
                    continue
                rrf_scores[ev.event_id] = rrf_scores.get(ev.event_id, 0.0) + (
                    1.0 / (RRF_K + rank)
                )
                events_by_id.setdefault(ev.event_id, ev)

        validated: list[tuple[float, int, str, str, _Candidate]] = []
        for eid, ev in events_by_id.items():
            fence_ids = [eid, ev.goal_id] if ev.goal_id else [eid]
            if self._store.is_fenced(fence_ids):
                continue
            label = label_from_stored_event(ev)
            if not (
                label_permitted_for_audience(label, allowed_scopes)
                and label_not_expired(label, now=effective_now)
                and label_permits_persistence(label)
            ):
                continue
            body = _format_stm_body(ev)
            is_untrusted = label.provenance == "external_untrusted" or label.context_tainted
            content = wrap_untrusted_memory(body) if is_untrusted else body
            frag = ContextFragment(
                fragment_id=eid,
                kind="recalled_memory",
                content=content,
                label=label,
            )
            score = rrf_scores[eid]
            same_stream = 1 if (stream_id is not None and ev.stream_id == stream_id) else 0
            cand = _Candidate(
                store_kind="stm",
                score=score,
                body=body,
                is_untrusted=is_untrusted,
                fragment=frag,
            )
            validated.append((score, same_stream, ev.event_timestamp, eid, cand))

        validated.sort(key=lambda item: item[3])
        validated.sort(key=lambda item: item[2], reverse=True)
        validated.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[4] for item in validated]

    async def _retrieve_belief_candidates(
        self,
        *,
        queries: tuple[str, ...],
        query_embeddings: dict[str, tuple[float, ...]],
        allowed_scopes: tuple[str, ...],
        world_time_utc: datetime | None,
        belief_time_utc: datetime | None,
        world_dt: datetime,
        belief_dt: datetime,
        effective_now: datetime,
        skip_ids: frozenset[str],
        fetch_limit: int,
    ) -> list[_Candidate]:
        rrf_scores: dict[str, float] = {}
        beliefs_by_id: dict[str, StoredBeliefAssertion] = {}

        for q in queries:
            lexical_hits = await self._store.query_belief_assertions(
                world_time_utc=world_time_utc,
                belief_time_utc=belief_time_utc,
                allowed_visibility_scopes=allowed_scopes,
                now=effective_now,
                text_query=q,
                include_contested=True,
                include_expired=False,
                limit=fetch_limit,
            )
            for rank, belief in enumerate(lexical_hits, start=1):
                if belief.assertion_id in skip_ids:
                    continue
                rrf_scores[belief.assertion_id] = rrf_scores.get(belief.assertion_id, 0.0) + (
                    1.0 / (RRF_K + rank)
                )
                beliefs_by_id.setdefault(belief.assertion_id, belief)

            q_emb = query_embeddings.get(q)
            if q_emb is not None:
                vec_hits = await self._store.search_belief_assertions_vec(
                    query_embedding=q_emb,
                    allowed_visibility_scopes=allowed_scopes,
                    world_time_utc=world_time_utc,
                    belief_time_utc=belief_time_utc,
                    now=effective_now,
                    include_contested=True,
                    include_expired=False,
                    limit=fetch_limit,
                )
                vec_rank = 0
                for hit in vec_hits:
                    if hit.score <= 0.0:
                        continue
                    aid = hit.belief.assertion_id
                    if aid in skip_ids:
                        continue
                    vec_rank += 1
                    rrf_scores[aid] = rrf_scores.get(aid, 0.0) + (1.0 / (RRF_K + vec_rank))
                    beliefs_by_id.setdefault(aid, hit.belief)

        validated: list[tuple[float, float, str, str, _Candidate]] = []
        for aid, belief in beliefs_by_id.items():
            if self._store.is_fenced([aid]):
                continue
            if not _belief_matches_bitemporal_window(
                belief, world_time_utc=world_dt, belief_time_utc=belief_dt
            ):
                continue
            label = label_from_belief_assertion(belief)
            if not (
                label_permitted_for_audience(label, allowed_scopes)
                and label_not_expired(label, now=effective_now)
                and label_permits_persistence(label)
            ):
                continue
            body = _format_belief_body(belief)
            is_untrusted = label.provenance == "external_untrusted" or label.context_tainted
            content = wrap_untrusted_memory(body) if is_untrusted else body
            frag = ContextFragment(
                fragment_id=aid,
                kind="recalled_memory",
                content=content,
                label=label,
            )
            score = rrf_scores[aid]
            cand = _Candidate(
                store_kind="belief",
                score=score,
                body=body,
                is_untrusted=is_untrusted,
                fragment=frag,
            )
            validated.append((score, belief.confidence, belief.recorded_at, aid, cand))

        validated.sort(key=lambda item: item[3])
        validated.sort(key=lambda item: item[2], reverse=True)
        validated.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[4] for item in validated]

    async def _retrieve_episode_candidates(
        self,
        *,
        queries: tuple[str, ...],
        query_embeddings: dict[str, tuple[float, ...]],
        allowed_scopes: tuple[str, ...],
        stream_id: str | None,
        effective_now: datetime,
        skip_ids: frozenset[str],
        fetch_limit: int,
    ) -> list[_Candidate]:
        rrf_scores: dict[str, float] = {}
        episodes_by_id: dict[str, StoredLtmEpisode] = {}

        for q in queries:
            fts_hits = await self._store.search_ltm_episodes_fts(
                query=q,
                allowed_visibility_scopes=allowed_scopes,
                now=effective_now,
                include_expired=False,
                limit=fetch_limit,
            )
            for rank, hit in enumerate(fts_hits, start=1):
                ep_id = hit.episode.episode_summary_id
                if ep_id in skip_ids:
                    continue
                rrf_scores[ep_id] = rrf_scores.get(ep_id, 0.0) + (1.0 / (RRF_K + rank))
                episodes_by_id.setdefault(ep_id, hit.episode)

            q_emb = query_embeddings.get(q)
            if q_emb is not None:
                vec_hits = await self._store.search_ltm_episodes_vec(
                    query_embedding=q_emb,
                    allowed_visibility_scopes=allowed_scopes,
                    now=effective_now,
                    include_expired=False,
                    limit=fetch_limit,
                )
                vec_rank = 0
                for hit in vec_hits:
                    if hit.score <= 0.0:
                        continue
                    ep_id = hit.episode.episode_summary_id
                    if ep_id in skip_ids:
                        continue
                    vec_rank += 1
                    rrf_scores[ep_id] = rrf_scores.get(ep_id, 0.0) + (1.0 / (RRF_K + vec_rank))
                    episodes_by_id.setdefault(ep_id, hit.episode)

        validated: list[tuple[float, int, float, str, str, _Candidate]] = []
        for ep_id, ep in episodes_by_id.items():
            if self._store.is_fenced([ep_id]):
                continue
            label = label_from_ltm_episode(ep)
            if not (
                label_permitted_for_audience(label, allowed_scopes)
                and label_not_expired(label, now=effective_now)
                and label_permits_persistence(label)
            ):
                continue
            body = _format_episode_body(ep)
            is_untrusted = label.provenance == "external_untrusted" or label.context_tainted
            content = wrap_untrusted_memory(body) if is_untrusted else body
            frag = ContextFragment(
                fragment_id=ep_id,
                kind="recalled_memory",
                content=content,
                label=label,
            )
            score = rrf_scores[ep_id]
            same_stream = 1 if (stream_id is not None and ep.stream_id == stream_id) else 0
            cand = _Candidate(
                store_kind="episode",
                score=score,
                body=body,
                is_untrusted=is_untrusted,
                fragment=frag,
            )
            validated.append((score, same_stream, ep.importance_score, ep.episode_end, ep_id, cand))

        validated.sort(key=lambda item: item[4])
        validated.sort(key=lambda item: item[3], reverse=True)
        validated.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[5] for item in validated]

    @staticmethod
    def _select_admitted_candidates(
        *,
        candidates_by_store: dict[str, list[_Candidate]],
        profile: QueryProfile,
        max_fragments: int,
        max_chars: int,
    ) -> list[_Candidate]:
        quotas = allocate_store_quotas(max_fragments, profile)
        weights = _PROFILE_WEIGHTS[profile]
        priority = _PROFILE_PRIORITY[profile]

        pools: dict[str, list[_Candidate]] = {
            k: list(candidates_by_store.get(k, ())) for k in _STORE_KEYS
        }
        selected: list[_Candidate] = []
        selected_ids: set[str] = set()
        selected_counts: dict[str, int] = {"stm": 0, "belief": 0, "episode": 0}
        used_chars = 0

        def _pop_next_fitting(store_key: str) -> _Candidate | None:
            pool = pools[store_key]
            remaining_chars = max_chars - used_chars
            idx = 0
            while idx < len(pool):
                cand = pool[idx]
                fid = cand.fragment.fragment_id
                if fid in selected_ids:
                    pool.pop(idx)
                    continue
                if len(cand.fragment.content) <= remaining_chars:
                    return pool.pop(idx)
                if not selected:
                    truncated = _truncate_candidate_to_chars(cand, max_chars)
                    if truncated is not None:
                        pool.pop(idx)
                        return truncated
                idx += 1
            return None

        # Round 1: Fill per-store adaptive quotas in profile priority order.
        for store_key in priority:
            target = quotas[store_key]
            while selected_counts[store_key] < target and len(selected) < max_fragments:
                picked = _pop_next_fitting(store_key)
                if picked is None:
                    break
                selected.append(picked)
                selected_ids.add(picked.fragment.fragment_id)
                selected_counts[store_key] += 1
                used_chars += len(picked.fragment.content)

        # Round 2: Redistribute unused slots proportionally (D'Hondt) across non-empty stores.
        while len(selected) < max_fragments:
            eligible_keys: list[str] = []
            remaining_chars = max_chars - used_chars
            for store_key in priority:
                has_fit = any(
                    c.fragment.fragment_id not in selected_ids
                    and (
                        len(c.fragment.content) <= remaining_chars
                        or (not selected and _truncate_candidate_to_chars(c, max_chars) is not None)
                    )
                    for c in pools[store_key]
                )
                if has_fit:
                    eligible_keys.append(store_key)
            if not eligible_keys:
                break
            best_store = max(
                eligible_keys,
                key=lambda k: (weights[k] / (selected_counts[k] + 1), -priority.index(k)),
            )
            picked = _pop_next_fitting(best_store)
            if picked is None:
                break
            selected.append(picked)
            selected_ids.add(picked.fragment.fragment_id)
            selected_counts[best_store] += 1
            used_chars += len(picked.fragment.content)

        selected.sort(
            key=lambda c: (priority.index(c.store_kind), -c.score, c.fragment.fragment_id)
        )
        return selected
