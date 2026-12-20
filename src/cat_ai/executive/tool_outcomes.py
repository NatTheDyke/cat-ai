"""
Pure classification of a finished tool batch (Phase 2 refactor C8).

The foreground turn and worker re-entry classify a batch the same way and apply their own
goal policy to the result (inventory §8.6, decision 4): the foreground cancels on an
all-unsuccessful batch only for a goal created this turn, and re-entry always does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from cat_ai.mcp.registry import ToolExecutionOutcome
from cat_ai.schemas.common import ActionState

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
