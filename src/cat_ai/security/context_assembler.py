"""
Runtime InformationLabel algebra, ContextBundle assembly, and output admission guards
(ARCHITECTURE.md v2.3 §6.1, §7.3).

Every content-bearing fragment entering a prompt, RAM window, storage sink, or output
carries a code-assigned `InformationLabel`. Missing or unclassifiable labels fail closed.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    ProvenanceLevel,
    RetentionClass,
    utc_now,
)
from cat_ai.schemas.executive import GoalRecord
from cat_ai.schemas.state import SituationalState, WatchItem

if TYPE_CHECKING:
    from cat_ai.config import SecurityConfig
    from cat_ai.memory.sqlite_store import StoredEvent

FAIL_CLOSED_SCOPE = "private:__none__"

PROVENANCE_RANK: dict[ProvenanceLevel, int] = {
    "external_untrusted": 0,
    "inferred": 1,
    "self_output": 2,
    "user_stated": 3,
    "system_internal": 4,
    "user_verified": 5,
}

CAPTURE_POLICY_RANK: dict[CapturePolicy, int] = {
    CapturePolicy.NORMAL: 0,
    CapturePolicy.PRIVATE_ONLY: 1,
    CapturePolicy.NO_STORE: 2,
}

# Broad window / unrestricted efference fragment kinds forbidden in restricted commitment contexts.
_DISALLOWED_COMMITMENT_REF_KINDS: frozenset[str] = frozenset(
    {
        "window_turn",
        "window_history",
        "efference_copy",
        "raw_window",
        "unrestricted_window",
    }
)

_VALID_PROVENANCES: frozenset[str] = frozenset(
    {
        "user_verified",
        "user_stated",
        "self_output",
        "system_internal",
        "inferred",
        "external_untrusted",
    }
)


def fail_closed_label(*, retention_class: RetentionClass = "derived") -> InformationLabel:
    """Return a fail-closed InformationLabel blocking all audiences and persistence."""
    return InformationLabel(
        visibility_constraints=(FAIL_CLOSED_SCOPE,),
        capture_policy=CapturePolicy.NO_STORE,
        provenance="inferred",
        context_tainted=True,
        retention_class=retention_class,
        content_expires_at=None,
        source_ids=(),
    )


def combine_labels(
    labels: Sequence[InformationLabel],
    *,
    retention_class: RetentionClass = "derived",
) -> InformationLabel:
    """
    Combine InformationLabels under the v2.3 information-flow algebra (§6.1):
    - Empty input -> fail-closed label (`private:__none__`, `NO_STORE`, `inferred`, tainted).
    - `visibility_constraints`: deduplicated sorted conjunction (drop `"public"` when any
      stricter constraint is present; empty/blank constraints fail closed).
    - `capture_policy`: most restrictive (`NO_STORE` > `PRIVATE_ONLY` > `NORMAL`).
    - `provenance`: least trusted across all inputs.
    - `context_tainted`: OR across inputs (and True if any input is `external_untrusted`).
    - `content_expires_at`: earliest non-None deadline across all inputs (`None` only if all `None`).
    - `source_ids`: deduplicated tuple preserving first-seen order across all inputs.
    """
    if not labels:
        return fail_closed_label(retention_class=retention_class)

    stricter_scopes: set[str] = set()
    saw_public = False
    for lbl in labels:
        if not lbl.visibility_constraints:
            stricter_scopes.add(FAIL_CLOSED_SCOPE)
            continue
        for scope in lbl.visibility_constraints:
            if not scope:
                stricter_scopes.add(FAIL_CLOSED_SCOPE)
            elif scope == "public":
                saw_public = True
            else:
                stricter_scopes.add(scope)

    if stricter_scopes:
        visibility_constraints = tuple(sorted(stricter_scopes))
    elif saw_public:
        visibility_constraints = ("public",)
    else:
        visibility_constraints = (FAIL_CLOSED_SCOPE,)

    capture_policy = max(
        (lbl.capture_policy for lbl in labels),
        key=lambda p: CAPTURE_POLICY_RANK[p],
    )
    provenance = min(
        (lbl.provenance for lbl in labels),
        key=lambda p: PROVENANCE_RANK.get(p, 0),
    )
    context_tainted = any(
        lbl.context_tainted or lbl.provenance == "external_untrusted" for lbl in labels
    )

    expiries = [lbl.content_expires_at for lbl in labels if lbl.content_expires_at is not None]
    content_expires_at = min(expiries) if expiries else None

    seen_sources: dict[str, None] = {}
    for lbl in labels:
        for sid in lbl.source_ids:
            if sid:
                seen_sources.setdefault(sid, None)

    return InformationLabel(
        visibility_constraints=visibility_constraints,
        capture_policy=capture_policy,
        provenance=provenance,
        context_tainted=context_tainted,
        retention_class=retention_class,
        content_expires_at=content_expires_at,
        source_ids=tuple(seen_sources.keys()),
    )


def label_permitted_for_audience(
    label: InformationLabel | None,
    allowed_scopes: Sequence[str],
) -> bool:
    """
    Return True iff `label` is present, has non-empty visibility constraints, and EVERY
    visibility constraint is permitted by `allowed_scopes` (fail-closed on None/empty).
    """
    if label is None or not label.visibility_constraints or not allowed_scopes:
        return False
    allowed_set = set(allowed_scopes)
    return all(
        bool(scope) and scope != FAIL_CLOSED_SCOPE and scope in allowed_set
        for scope in label.visibility_constraints
    )


def label_permits_persistence(label: InformationLabel | None) -> bool:
    """Return True iff `label` is present and its capture_policy is not `NO_STORE`."""
    if label is None:
        return False
    return label.capture_policy != CapturePolicy.NO_STORE


def label_not_expired(
    label: InformationLabel | None,
    *,
    now: datetime | None = None,
) -> bool:
    """Return True iff `label` is present and not past `content_expires_at` (fail-closed on None)."""
    if label is None:
        return False
    if label.content_expires_at is None:
        return True
    ts = now or utc_now()
    return label.content_expires_at > ts


def _empty_bundle_label(
    situation: SituationalState,
    allowed_scopes: Sequence[str],
) -> InformationLabel:
    """Clean label for an empty admitted ContextBundle bound to `situation.capture_policy`."""
    clean_scopes = [s for s in allowed_scopes if s and s != FAIL_CLOSED_SCOPE]
    if not clean_scopes:
        return fail_closed_label(retention_class="derived")
    vis: tuple[str, ...] = (
        ("public",) if "public" in clean_scopes else tuple(sorted(set(clean_scopes)))
    )
    return InformationLabel(
        visibility_constraints=vis,
        capture_policy=situation.capture_policy,
        provenance="system_internal",
        context_tainted=False,
        retention_class="derived",
        content_expires_at=None,
        source_ids=(),
    )


def _apply_stream_capture_floor(
    label: InformationLabel,
    stream_capture_policy: CapturePolicy,
) -> InformationLabel:
    """Ensure stream-level stricter CapturePolicy (`NO_STORE`/`PRIVATE_ONLY`) dominates derived labels."""
    if CAPTURE_POLICY_RANK[stream_capture_policy] > CAPTURE_POLICY_RANK[label.capture_policy]:
        return label.model_copy(update={"capture_policy": stream_capture_policy})
    return label


def assemble_context_bundle(
    *,
    purpose: str,
    situation: SituationalState,
    allowed_scopes: Sequence[str],
    fragments: Sequence[ContextFragment],
    allow_no_store: bool = True,
    now: datetime | None = None,
) -> tuple[ContextBundle, tuple[ContextFragment, ...]]:
    """
    Filter `fragments` through audience visibility, expiry, and optional persistence checks,
    returning `(bundle, dropped_fragments)`.
    """
    ts = now or utc_now()
    admitted: list[ContextFragment] = []
    dropped: list[ContextFragment] = []

    for frag in fragments:
        if (
            label_permitted_for_audience(frag.label, allowed_scopes)
            and label_not_expired(frag.label, now=ts)
            and (allow_no_store or label_permits_persistence(frag.label))
        ):
            admitted.append(frag)
        else:
            dropped.append(frag)

    if admitted:
        effective = combine_labels([f.label for f in admitted], retention_class="derived")
        effective = _apply_stream_capture_floor(effective, situation.capture_policy)
    else:
        effective = _empty_bundle_label(situation, allowed_scopes)

    bundle = ContextBundle(
        purpose=purpose,
        target_stream_id=situation.stream_id,
        audience_revision=situation.audience_revision,
        fragments=tuple(admitted),
        effective_label=effective,
    )
    return bundle, tuple(dropped)


def build_restricted_commitment_bundle(
    *,
    situation: SituationalState,
    allowed_scopes: Sequence[str],
    current_request: ContextFragment,
    explicit_refs: Sequence[ContextFragment] = (),
    now: datetime | None = None,
) -> ContextBundle:
    """
    Build a restricted commitment ContextBundle containing ONLY `current_request` plus
    explicitly referenced, audience-permitted, unexpired fragments — NEVER raw broad window
    turns or unrestricted efference copies (§7.3).
    """
    ts = now or utc_now()

    if not (
        label_permitted_for_audience(current_request.label, allowed_scopes)
        and label_not_expired(current_request.label, now=ts)
    ):
        return ContextBundle(
            purpose="restricted_commitment",
            target_stream_id=situation.stream_id,
            audience_revision=situation.audience_revision,
            fragments=(),
            effective_label=fail_closed_label(retention_class="derived"),
        )

    admitted: list[ContextFragment] = [current_request]
    for ref in explicit_refs:
        if ref.kind in _DISALLOWED_COMMITMENT_REF_KINDS:
            continue
        if label_permitted_for_audience(ref.label, allowed_scopes) and label_not_expired(
            ref.label, now=ts
        ):
            admitted.append(ref)

    effective = combine_labels([f.label for f in admitted], retention_class="derived")
    effective = _apply_stream_capture_floor(effective, situation.capture_policy)
    return ContextBundle(
        purpose="restricted_commitment",
        target_stream_id=situation.stream_id,
        audience_revision=situation.audience_revision,
        fragments=tuple(admitted),
        effective_label=effective,
    )


def validate_output_admission(
    *,
    bundle_or_label: ContextBundle | InformationLabel | None,
    situation: SituationalState,
    allowed_scopes: Sequence[str],
    expected_audience_revision: int | None = None,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """
    Revalidate output admission against stream identity, `audience_revision`, audience
    visibility conjunction, and content expiry before streaming or adapter delivery (§6.1).
    """
    if bundle_or_label is None:
        return False, "missing_label"

    ts = now or utc_now()

    if isinstance(bundle_or_label, ContextBundle):
        if bundle_or_label.target_stream_id != situation.stream_id:
            return (
                False,
                f"stream_mismatch:{bundle_or_label.target_stream_id}!={situation.stream_id}",
            )
        if bundle_or_label.audience_revision != situation.audience_revision:
            return (
                False,
                f"stale_audience_revision:{bundle_or_label.audience_revision}!={situation.audience_revision}",
            )
        if (
            expected_audience_revision is not None
            and expected_audience_revision != situation.audience_revision
        ):
            return (
                False,
                f"stale_audience_revision:{expected_audience_revision}!={situation.audience_revision}",
            )
        label = bundle_or_label.effective_label
        for frag in bundle_or_label.fragments:
            if not label_permitted_for_audience(frag.label, allowed_scopes):
                return False, f"fragment_audience_violation:{frag.fragment_id}"
            if not label_not_expired(frag.label, now=ts):
                return False, f"fragment_expired:{frag.fragment_id}"
    else:
        if (
            expected_audience_revision is not None
            and expected_audience_revision != situation.audience_revision
        ):
            return (
                False,
                f"stale_audience_revision:{expected_audience_revision}!={situation.audience_revision}",
            )
        label = bundle_or_label

    if not label_permitted_for_audience(label, allowed_scopes):
        return False, "audience_visibility_violation"
    if not label_not_expired(label, now=ts):
        return False, "content_expired"
    return True, "admitted"


# ---------------------------------------------------------------------------
# Label constructors and audience checks moved from `runtime/engine.py` (refactor C5).
# ---------------------------------------------------------------------------


def resolve_untrusted_retention_days(security_cfg: SecurityConfig) -> int:
    """Resolve bounded Decision 1 untrusted retention days in [1, 7] (C9.5 / H2)."""
    raw_days = security_cfg.retention_days.get(PermissionTier.UNTRUSTED)
    ltm_days = security_cfg.effective_ltm_retention_days(PermissionTier.UNTRUSTED)
    candidates = [
        int(d)
        for d in (raw_days, ltm_days)
        if d is not None and not isinstance(d, bool) and int(d) >= 1
    ]
    days = min(candidates) if candidates else 1
    return max(1, min(days, 7))


def untrusted_worker_floor(now: datetime, untrusted_days: int = 1) -> InformationLabel:
    """Dynamic untrusted worker floor stamping concrete Decision 1 expiry (C9.5 / H2)."""
    days = max(1, min(int(untrusted_days), 7))
    return InformationLabel(
        visibility_constraints=("public",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=now + timedelta(days=days),
        source_ids=(),
    )


def label_from_stored_event(event: StoredEvent) -> InformationLabel:
    """Reconstruct a code-assigned InformationLabel from a persisted StoredEvent (P2, P5)."""
    constraints = event.visibility_constraints or (
        (event.visibility_scope,) if event.visibility_scope else (FAIL_CLOSED_SCOPE,)
    )
    exp = (
        datetime.fromisoformat(event.retention_expires_at)
        if event.retention_expires_at
        else None
    )
    prov: ProvenanceLevel = (
        event.provenance  # type: ignore[assignment]
        if event.provenance in _VALID_PROVENANCES
        else "external_untrusted"
    )
    return InformationLabel(
        visibility_constraints=constraints,
        capture_policy=event.capture_policy,
        provenance=prov,
        context_tainted=bool(event.context_tainted or prov == "external_untrusted"),
        retention_class=event.retention_class,
        content_expires_at=exp,
        source_ids=(event.event_id,),
    )


def label_from_watch_item(watch: WatchItem) -> InformationLabel:
    """
    Extract or synthesize a conservative InformationLabel for a WatchItem (P2).

    Every watch the runtime creates records its label. An unlabelled one (a legacy row) is
    unclassifiable, so its stand-in counts as tainted and inferred (I-01; as for a goal, C3).
    """
    if watch.label is not None:
        return watch.label
    src_ids = tuple(
        s
        for s in (
            str(watch.source_event_id) if watch.source_event_id is not None else "",
            str(watch.source_goal_id) if watch.source_goal_id is not None else "",
        )
        if s
    )
    vis = (watch.visibility_scope,) if watch.visibility_scope else (FAIL_CLOSED_SCOPE,)
    return InformationLabel(
        visibility_constraints=vis,
        capture_policy=(
            CapturePolicy.PRIVATE_ONLY
            if watch.visibility_scope.startswith("private:")
            else CapturePolicy.NORMAL
        ),
        provenance="inferred",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=watch.expires_at,
        source_ids=src_ids,
    )


def owner_scoped_observation_label(
    base_label: InformationLabel, owner_person_id: str
) -> InformationLabel:
    """
    Narrow a triggering room observation label to `private:<owner>` while preserving
    capture/taint/expiry, FAILING CLOSED if ANY constraint in `base_label` is empty,
    `FAIL_CLOSED_SCOPE`, or `private:<other>` where `other != owner_person_id` (CRITICAL-2).
    """
    if not base_label.visibility_constraints:
        return fail_closed_label(retention_class=base_label.retention_class)
    expected_private = f"private:{owner_person_id}"
    for scope in base_label.visibility_constraints:
        if not scope or scope == FAIL_CLOSED_SCOPE:
            return fail_closed_label(retention_class=base_label.retention_class)
        if scope.startswith("private:") and scope != expected_private:
            return fail_closed_label(retention_class=base_label.retention_class)
    return base_label.model_copy(
        update={
            "visibility_constraints": (expected_private,),
        }
    )


def goal_visible_to_audience(goal: GoalRecord, allowed_scopes: Sequence[str]) -> bool:
    """Return True iff EVERY visibility constraint of `goal` (and its label) fits `allowed_scopes`."""
    if not allowed_scopes:
        return False
    allowed_set = set(allowed_scopes)
    constraints = goal.visibility_constraints or (
        (goal.visibility_scope,) if goal.visibility_scope else ()
    )
    if not constraints or not all(
        bool(c) and c != FAIL_CLOSED_SCOPE and c in allowed_set for c in constraints
    ):
        return False
    return goal.label is None or label_permitted_for_audience(goal.label, allowed_scopes)
