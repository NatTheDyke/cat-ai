"""
Stage 2 Suffix-Extended Full Context Parser on Pinned Slot 0 (ARCHITECTURE.md v2.2 §8.2).

Extends Stage 1's exact messages as a strict suffix so llama-server reuses ~100% of
Slot 0's cached KV prefix, then selects the Executive's pre-generation thinking budget.
"""

from __future__ import annotations

import logging

import httpx
from pydantic import ValidationError

from cat_ai.config import RoleModelConfig
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.perception import FullParseLLMOutput, IntentType

logger = logging.getLogger(__name__)

STAGE2_SUFFIX_INSTRUCTION = (
    "\n\nNow extract structured context for the Latest message ONLY. "
    "Output ONLY valid JSON matching the FullParseLLMOutput schema:\n"
    "- target_kind: self | person | group | ambient | unknown\n"
    "- intent: direct_request | question | casual_chat | side_conversation | "
    "statement_of_fact | confirmation_reply | correction | forget_request | "
    "cancel_interrupt | noise\n"
    "- fact_worthiness: none | low | high\n"
    "- complexity_hint: trivial (simple greeting/fact) | tool_simple (1-2 fast home/reminder tools) "
    "| complex (multi-step reasoning, research, or coding)\n"
    "- topic_summary: <= 200 chars\n"
    "- memory_queries: up to 3 concise search queries if prior context helps\n"
    "- mentioned_entities: up to 6 named people/devices/places\n"
    "- matched_watch_indices: list of Active AttentionAgenda indices [0..N] triggered by Latest (empty if none)"
)


def select_thinking_budget(
    parse: FullParseLLMOutput | None,
    exec_role: RoleModelConfig,
    *,
    is_reentry: bool = False,
) -> int:
    """Choose pre-generation Executive thinking budget BEFORE <think> begins (§4.3)."""
    if is_reentry:
        return exec_role.thinking_budgets.get("tool_simple", 256)
    if parse is None:
        return exec_role.thinking_budgets.get("trivial", 0)
    if parse.intent in (IntentType.CASUAL_CHAT, IntentType.CANCEL_INTERRUPT, IntentType.NOISE):
        return exec_role.thinking_budgets.get("trivial", 0)
    return exec_role.thinking_budgets.get(parse.complexity_hint, 256)


class FullParser:
    """Suffix-extended Stage 2 structured parser running on Slot 0."""

    def __init__(self, *, client: LlamaServerClient, role_config: RoleModelConfig) -> None:
        self._client = client
        self._role = role_config

    @staticmethod
    def _fallback_parse(summary: str) -> FullParseLLMOutput:
        return FullParseLLMOutput(
            target_kind="unknown",
            intent=IntentType.QUESTION,
            fact_worthiness="low",
            complexity_hint="trivial",
            topic_summary=summary,
        )

    async def parse(self, *, stage1_messages: list[dict[str, str]]) -> FullParseLLMOutput:
        """Append Stage 2 extraction instructions as a strict suffix to reuse Slot 0 KV."""
        extended = [dict(m) for m in stage1_messages]
        extended[-1] = {
            "role": extended[-1]["role"],
            "content": extended[-1]["content"] + STAGE2_SUFFIX_INSTRUCTION,
        }
        try:
            res = await self._client.chat_complete(
                messages=extended,
                model=self._role.model,
                id_slot=self._role.id_slot,
                max_tokens=self._role.max_tokens,
                temperature=self._role.temperature,
                enable_thinking=False,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "full_parse",
                        "strict": True,
                        "schema": FullParseLLMOutput.model_json_schema(),
                    },
                },
                timeout_sec=self._role.timeout_sec,
            )
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning("Stage 2 FullParser inference failed; using fallback parse: %s", exc)
            return self._fallback_parse("Fallback parse after Stage 2 inference error")
        try:
            return FullParseLLMOutput.model_validate_json(res.content)
        except ValidationError:
            # Safe degradation rather than crashing the event loop
            return self._fallback_parse("Fallback parse after malformed Stage 2 JSON")
