"""
Pure classification of a finished tool batch (Phase 2 refactor C8).

The foreground turn and worker re-entry classify a batch the same way and apply their own
goal policy to the result (inventory §8.6, decision 4): the foreground cancels on an
all-unsuccessful batch only for a goal created this turn, and re-entry always does.

Both receipt paths also fold the labels of stored content the batch returned into their
prompt and reply labels the same way (`fold_result_labels`, P4-1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from cat_ai.mcp.registry import ToolExecutionOutcome
from cat_ai.schemas.common import ActionState, InformationLabel
from cat_ai.security.context_assembler import combine_labels

ToolBatchVerdict = Literal["pending_confirmation", "succeeded", "all_unsuccessful", "inconclusive"]

_UNSUCCESSFUL = (ActionState.DENIED, ActionState.FAILED, ActionState.CANCELLED)


def classify_tool_batch(outcomes: Sequence[ToolExecutionOutcome]) -> ToolBatchVerdict:
    """
    - `pending_confirmation`: some call opened a confirmation.
    - `succeeded`: otherwise, some call succeeded and none is of unknown outcome.
    - `all_unsuccessful`: otherwise, every call was denied, failed or cancelled.
    - `inconclusive`: anything else, including an empty batch.
    """
    if any(o.pending_confirmation is not None for o in outcomes):
        return "pending_confirmation"
    if not outcomes:
        return "inconclusive"
    if any(o.action.state == ActionState.SUCCEEDED for o in outcomes) and all(
        o.action.state != ActionState.OUTCOME_UNKNOWN for o in outcomes
    ):
        return "succeeded"
    if all(o.action.state in _UNSUCCESSFUL for o in outcomes):
        return "all_unsuccessful"
    return "inconclusive"


def fold_result_labels(
    label: InformationLabel, outcomes: Sequence[ToolExecutionOutcome]
) -> InformationLabel:
    """
    P4-1 (I-01): `label` combined with the label of every stored-content result in `outcomes`
    (a listed reminder's text). Receipt prompts render those results, so their label must
    cover them; `label` is returned unchanged when no outcome carries one.
    """
    result_labels = [o.result_label for o in outcomes if o.result_label is not None]
    if not result_labels:
        return label
    return combine_labels([label, *result_labels], retention_class=label.retention_class)
