"""
Efference-copy label policy (refactor C5, moved verbatim from `runtime/engine.py`).

Computes the label of a conversational reply and the restrictions it carries forward under
decision D-G (R-IF2): unconditional inheritance within `EFFERENCE_HORIZON_TURNS`, lexical
carry-over after it, never relaxing a stored label.
"""

from __future__ import annotations

from collections.abc import Sequence

from cat_ai.schemas.common import CapturePolicy, ContextBundle, ContextFragment, InformationLabel
from cat_ai.security.commitment_labels import extract_content_tokens
from cat_ai.security.context_assembler import combine_labels
from cat_ai.state.world_state import InheritedRestriction, WindowTurn

# D-G (R-IF2): a reply inherits a prior reply's restrictions unconditionally while the turn
# that introduced them is among the stream's last EFFERENCE_HORIZON_TURNS turns.
EFFERENCE_HORIZON_TURNS = 8


def merge_restrictions(
    parts: Sequence[InheritedRestriction],
) -> tuple[InheritedRestriction, ...]:
    """Combine restrictions sharing an introducing turn, so a reply carries at most one per turn."""
    by_seq: dict[int, list[InformationLabel]] = {}
    for part in parts:
        by_seq.setdefault(part.introduced_seq, []).append(part.label)
    return tuple(
        InheritedRestriction(
            label=labels[0]
            if len(labels) == 1
            else combine_labels(labels, retention_class="derived"),
            introduced_seq=seq,
        )
        for seq, labels in sorted(by_seq.items())
    )


def compute_efference(
    *,
    reply_text: str,
    percept_content: str,
    percept_label: InformationLabel,
    broad_bundle: ContextBundle,
    recalled_fragments: Sequence[ContextFragment],
    public_watch_fragments: Sequence[ContextFragment],
    admitted_window_turns: Sequence[WindowTurn],
    goal_fragments: Sequence[ContextFragment] = (),
    current_seq: int | None = None,
    result_labels: Sequence[InformationLabel] = (),
) -> tuple[InformationLabel, tuple[InheritedRestriction, ...]]:
    """
    Compute the outgoing InformationLabel for a conversational efference copy
    (`is_efference_copy=True`) and the restrictions it carries forward (decision D-G):
    - ALWAYS inherits `percept_label`, `recalled_fragments`, `public_watch_fragments`, the
      admitted goal / pending-confirmation fragments rendered into the prompt (R-IF1), and all
      direct human window turns (`not t.is_efference_copy`) for conservative 1-hop quote/paraphrase
      erasure (`P4`) and guest/untrusted expiry (`P5`), and the labels of stored content the
      receipt prompt rendered from tool results (`result_labels`, P4-1). Those are introduced
      at the current turn (`current_seq`), or at the human turn's own `seq`.
    - Inherits every restriction a prior efference copy in the window carries, unconditionally,
      while the turn that introduced it is among the stream's last `EFFERENCE_HORIZON_TURNS`
      turns, including a paraphrase that shares no words with it (R-IF2). After the horizon a
      restriction is inherited only if `reply_text` shares novel content tokens with the
      carrying copy, and is then reintroduced at the current turn: overlap can add a
      restriction, never prove independence. An untracked copy (no `restrictions`) counts as
      one restriction introduced at its own turn.
    - ALWAYS preserves `broad_bundle.effective_label`'s `capture_policy` (`NO_STORE` dominance, `ADD-3`)
      and `visibility_constraints` (audience conjunction, `A1`).
    Stored labels are never relaxed; the horizon only bounds what new replies inherit.
    `current_seq` defaults to the latest `seq` in the window.
    """
    seq_now = (
        current_seq
        if current_seq is not None
        else max((t.seq for t in admitted_window_turns), default=0)
    )
    parts: list[InheritedRestriction] = [
        InheritedRestriction(label=lbl, introduced_seq=seq_now)
        for lbl in (
            percept_label,
            *(f.label for f in recalled_fragments),
            *(f.label for f in public_watch_fragments),
            *(f.label for f in goal_fragments),
            *result_labels,
        )
    ]
    reply_tokens = extract_content_tokens(reply_text)
    percept_tokens = extract_content_tokens(percept_content)
    novel_reply_tokens = reply_tokens - percept_tokens

    for turn in admitted_window_turns:
        if not turn.is_efference_copy:
            parts.append(
                InheritedRestriction(label=turn.effective_label, introduced_seq=turn.seq)
            )
            continue
        carried = turn.restrictions or (
            InheritedRestriction(label=turn.effective_label, introduced_seq=turn.seq),
        )
        shares_tokens = bool(
            novel_reply_tokens and (novel_reply_tokens & extract_content_tokens(turn.content))
        )
        for restriction in carried:
            if seq_now - restriction.introduced_seq < EFFERENCE_HORIZON_TURNS:
                parts.append(restriction)
            elif shares_tokens:
                parts.append(
                    InheritedRestriction(label=restriction.label, introduced_seq=seq_now)
                )

    eff = combine_labels([p.label for p in parts], retention_class="derived")

    # Always preserve broad_bundle's strictest capture_policy and visibility_constraints (ADD-3, A1)
    capture_rank = {
        CapturePolicy.NORMAL: 0,
        CapturePolicy.PRIVATE_ONLY: 1,
        CapturePolicy.NO_STORE: 2,
    }
    broad_lbl = broad_bundle.effective_label
    strictest_capture = (
        broad_lbl.capture_policy
        if capture_rank[broad_lbl.capture_policy] > capture_rank[eff.capture_policy]
        else eff.capture_policy
    )
    vis_union = sorted(
        set(eff.visibility_constraints) | set(broad_lbl.visibility_constraints)
    )
    if len(vis_union) > 1 and "public" in vis_union:
        vis_union = [c for c in vis_union if c != "public"]
    strictest_vis = tuple(vis_union) if vis_union else eff.visibility_constraints

    if strictest_capture != eff.capture_policy or strictest_vis != eff.visibility_constraints:
        eff = eff.model_copy(
            update={
                "capture_policy": strictest_capture,
                "visibility_constraints": strictest_vis,
            }
        )
    return eff, merge_restrictions(parts)


def compute_efference_label(
    *,
    reply_text: str,
    percept_content: str,
    percept_label: InformationLabel,
    broad_bundle: ContextBundle,
    recalled_fragments: Sequence[ContextFragment],
    public_watch_fragments: Sequence[ContextFragment],
    admitted_window_turns: Sequence[WindowTurn],
    goal_fragments: Sequence[ContextFragment] = (),
    current_seq: int | None = None,
) -> InformationLabel:
    """The label half of `compute_efference`."""
    label, _ = compute_efference(
        reply_text=reply_text,
        percept_content=percept_content,
        percept_label=percept_label,
        broad_bundle=broad_bundle,
        recalled_fragments=recalled_fragments,
        public_watch_fragments=public_watch_fragments,
        admitted_window_turns=admitted_window_turns,
        goal_fragments=goal_fragments,
        current_seq=current_seq,
    )
    return label


__all__ = [
    "EFFERENCE_HORIZON_TURNS",
    "compute_efference",
    "compute_efference_label",
    "merge_restrictions",
]
