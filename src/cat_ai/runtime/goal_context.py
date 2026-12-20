"""
Goal context for Executive prompts (Phase 2 refactor C10; R-IF1).

A prompt's goal and pending-confirmation text is labelled context: these helpers render it from
exactly the `active_goal` / `pending_confirmation` fragments the context assembler admitted, so
the prompt text and the bundle label agree. Goal state stays with `GoalManager`.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from cat_ai.executive.goals import CONFIRMATION_FRAGMENT_KIND, GOAL_FRAGMENT_KIND, GoalManager
from cat_ai.schemas.common import ContextBundle, ContextFragment, InformationLabel
from cat_ai.schemas.state import SituationalState
from cat_ai.security.context_assembler import assemble_context_bundle, combine_labels


def goal_context_fragments_of(bundle: ContextBundle) -> tuple[ContextFragment, ...]:
    """The admitted `active_goal` / `pending_confirmation` fragments of `bundle` (R-IF1)."""
    return tuple(
        f
        for f in bundle.fragments
        if f.kind in (GOAL_FRAGMENT_KIND, CONFIRMATION_FRAGMENT_KIND)
    )


class GoalContextRenderer:
    """Render goal and confirmation blocks for one stream from admitted fragments."""

    def __init__(self, *, goals: GoalManager) -> None:
        self.goals = goals

    def render_goal_context(
        self,
        stream_id: str,
        *,
        bundle: ContextBundle,
        allowed_scopes: tuple[str, ...],
        now: datetime,
    ) -> tuple[dict[str, UUID], str, str]:
        """
        Render the active-goal and pending-confirmation blocks from exactly the `active_goal`
        and `pending_confirmation` fragments `bundle` admitted (R-IF1), so prompt text and
        bundle label agree. Call with no await between assembly and rendering.
        """
        goal_ids = [f.fragment_id for f in bundle.fragments if f.kind == GOAL_FRAGMENT_KIND]
        conf_ids = [
            f.fragment_id for f in bundle.fragments if f.kind == CONFIRMATION_FRAGMENT_KIND
        ]
        handle_map, goals_block = self.goals.assign_handles(
            stream_id, allowed_scopes=allowed_scopes, admitted_ids=goal_ids
        )
        conf_block = self.goals.format_pending_confirmations(
            stream_id, now=now, allowed_scopes=allowed_scopes, admitted_ids=conf_ids
        )
        return handle_map, goals_block, conf_block

    def goal_context_with_label(
        self,
        stream_id: str,
        *,
        situation: SituationalState,
        allowed_scopes: tuple[str, ...],
        base_label: InformationLabel,
        now: datetime,
        allow_no_store: bool = True,
    ) -> tuple[dict[str, UUID], str, InformationLabel, tuple[ContextFragment, ...]]:
        """
        Goal block for a call whose other context is already labelled by `base_label` (the
        receipt passes, R-IF1): admit the current goal fragments through the assembler, render
        only those, and return `base_label` combined with their labels (unchanged when none is
        admitted), plus the admitted fragments. Pending confirmations are not rendered in these
        calls and add nothing.
        """
        frags = tuple(
            f
            for f in self.goals.context_fragments(
                stream_id, allowed_scopes=allowed_scopes, now=now
            )
            if f.kind == GOAL_FRAGMENT_KIND
        )
        goal_bundle, _ = assemble_context_bundle(
            purpose="goal_context",
            situation=situation,
            allowed_scopes=allowed_scopes,
            fragments=frags,
            allow_no_store=allow_no_store,
            now=now,
        )
        handle_map, goals_block, _ = self.render_goal_context(
            stream_id, bundle=goal_bundle, allowed_scopes=allowed_scopes, now=now
        )
        if not goal_bundle.fragments:
            return handle_map, goals_block, base_label, ()
        label = combine_labels(
            [base_label, *(f.label for f in goal_bundle.fragments)], retention_class="derived"
        )
        return handle_map, goals_block, label, goal_bundle.fragments
