"""
Stage 2 Suffix-Extended Full Context Parser on Pinned Slot 0 (ARCHITECTURE.md v2.3 §6.4, §8.2).

- Same-context fast path: extends Stage 1's exact messages as a strict suffix so
  llama-server reuses ~100% of Slot 0's cached KV prefix.
- Private WatchItem lane isolation (M1 / A1): provides `filter_public_agenda`,
  `build_public_stage2_messages`, `include_private_watches=False`, and `parse_public` so
  whenever Stage 1 ran in an isolated private watch lane and a public reply is also
  required, Stage 2 runs a clean public parse with ZERO private watch hints or
  private-lane reasoning.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from contextvars import ContextVar

import httpx
from pydantic import ValidationError

from cat_ai.config import RoleModelConfig
from cat_ai.perception.micro_gate import build_stage1_messages
from cat_ai.runtime.llama_client import LlamaServerClient, LlamaTimings
from cat_ai.schemas.perception import FullParseLLMOutput, IntentType
from cat_ai.schemas.state import AttentionAgenda
from cat_ai.security.context_assembler import label_permitted_for_audience

logger = logging.getLogger(__name__)

# Per-task concurrency-safe channels for reporting Stage 2 `LlamaTimings` and transport errors
# back to `PerceptionTurn` without changing `FullParser.parse` / `parse_public` signatures.
_LAST_PARSE_TIMINGS: ContextVar[LlamaTimings | None] = ContextVar(
    "full_parser_last_timings", default=None
)
_LAST_PARSE_TRANSPORT_ERROR: ContextVar[bool] = ContextVar(
    "full_parser_last_transport_error", default=False
)

_AGENDA_HEADER = "Active AttentionAgenda:\n"
_AGENDA_FOOTER = "\n\nOutput ONLY one letter:"
_AGENDA_IDX_RE = re.compile(r"^(\s*)\[\d+\](.*)$")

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


def filter_public_agenda(
    agenda: AttentionAgenda,
    *,
    allowed_scopes: Sequence[str] | None = None,
) -> AttentionAgenda:
    """Return an AttentionAgenda excluding all private / private_dm_only WatchItems (M1 / A1)."""
    public_items = []
    for item in agenda.items:
        if item.delivery_policy == "private_dm_only":
            continue
        if item.visibility_scope.startswith("private:"):
            continue
        if item.label is not None:
            if any(scope.startswith("private:") for scope in item.label.visibility_constraints):
                continue
            if allowed_scopes is not None and not label_permitted_for_audience(
                item.label, allowed_scopes
            ):
                continue
        elif allowed_scopes is not None and item.visibility_scope not in allowed_scopes:
            continue
        public_items.append(item)
    return AttentionAgenda(items=tuple(public_items), updated_at=agenda.updated_at)


def strip_private_watches_from_messages(
    stage1_messages: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """
    Remove private WatchItem entries and any assistant/private-lane reasoning messages
    from Stage 1 messages before running a public Stage 2 parse (M1 / A1).
    """
    cleaned: list[dict[str, str]] = []
    for msg in stage1_messages:
        role = msg.get("role", "")
        if role == "assistant":
            continue
        content = msg.get("content", "")
        if role == "system" and _AGENDA_HEADER in content:
            prefix, rest = content.split(_AGENDA_HEADER, 1)
            if _AGENDA_FOOTER in rest:
                agenda_body, suffix = rest.split(_AGENDA_FOOTER, 1)
                tail = _AGENDA_FOOTER + suffix
            else:
                agenda_body, tail = rest, ""
            kept_lines: list[str] = []
            for line in agenda_body.splitlines():
                stripped_line = line.strip()
                if not stripped_line or stripped_line == "(none)":
                    continue
                if "delivery=private_dm_only" in line or "(private:" in line:
                    continue
                m = _AGENDA_IDX_RE.match(line)
                if m is not None:
                    kept_lines.append(f"{m.group(1)}[{len(kept_lines)}]{m.group(2)}")
                else:
                    kept_lines.append(line)
            new_agenda = "\n".join(kept_lines) if kept_lines else "  (none)"
            content = f"{prefix}{_AGENDA_HEADER}{new_agenda}{tail}"
        cleaned.append({"role": role, "content": content})
    return cleaned


def build_stage2_messages(
    stage1_messages: Sequence[dict[str, str]],
    *,
    include_private_watches: bool = True,
) -> list[dict[str, str]]:
    """Append Stage 2 extraction instructions to Stage 1 messages (optionally stripping private watches)."""
    base = (
        [dict(m) for m in stage1_messages]
        if include_private_watches
        else strip_private_watches_from_messages(stage1_messages)
    )
    if not base:
        raise ValueError("stage1_messages must contain at least one message.")
    base[-1] = {
        "role": base[-1]["role"],
        "content": base[-1]["content"] + STAGE2_SUFFIX_INSTRUCTION,
    }
    return base


def build_public_stage2_messages(
    *,
    agenda: AttentionAgenda,
    recent_history: tuple[str, ...],
    latest_line: str,
    floor_holder: str | None,
    in_active_latch: bool = False,
    allowed_scopes: Sequence[str] | None = None,
    include_private_watches: bool = False,
) -> list[dict[str, str]]:
    """
    Build a fresh clean Stage 2 prompt with ZERO private watch hints or private-lane reasoning
    (M1 / A1), preserving Slot 0 static prefix structure up through `Active AttentionAgenda:`.
    """
    effective_agenda = (
        agenda
        if include_private_watches
        else filter_public_agenda(agenda, allowed_scopes=allowed_scopes)
    )
    stage1_msgs = build_stage1_messages(
        agenda=effective_agenda,
        recent_history=recent_history,
        latest_line=latest_line,
        floor_holder=floor_holder,
        in_active_latch=in_active_latch,
    )
    return build_stage2_messages(stage1_msgs, include_private_watches=True)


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

    @property
    def client(self) -> LlamaServerClient:
        """Public accessor for the underlying `LlamaServerClient` (used for live token counting)."""
        return self._client

    @staticmethod
    def clear_last_timings() -> None:
        """Clear the current task's recorded Stage 2 timings and error flag before a parse call."""
        _LAST_PARSE_TIMINGS.set(None)
        _LAST_PARSE_TRANSPORT_ERROR.set(False)

    @staticmethod
    def consume_last_timings() -> LlamaTimings | None:
        """Read and clear the current task's most recent Stage 2 `LlamaTimings`."""
        timings = _LAST_PARSE_TIMINGS.get()
        _LAST_PARSE_TIMINGS.set(None)
        return timings

    @staticmethod
    def consume_last_transport_error() -> bool:
        """Read and clear whether the most recent Stage 2 parse hit an HTTP/timeout error."""
        had_err = _LAST_PARSE_TRANSPORT_ERROR.get()
        _LAST_PARSE_TRANSPORT_ERROR.set(False)
        return had_err

    @staticmethod
    def _fallback_parse(summary: str) -> FullParseLLMOutput:
        return FullParseLLMOutput(
            target_kind="unknown",
            intent=IntentType.QUESTION,
            fact_worthiness="low",
            complexity_hint="trivial",
            topic_summary=summary,
        )

    async def _execute_parse(
        self,
        messages: list[dict[str, str]],
        *,
        abort_event: asyncio.Event | None = None,
        id_slot: int | None = None,
    ) -> FullParseLLMOutput:
        effective_slot = id_slot if id_slot is not None else self._role.effective_preferred_slot
        sampling_extra = self._role.sampling_extra_params() or None
        try:
            res = await self._client.chat_complete(
                messages=messages,
                model=self._role.model,
                id_slot=effective_slot,
                max_tokens=self._role.max_tokens,
                temperature=self._role.temperature,
                enable_thinking=False,
                reasoning_effort=self._role.reasoning_effort,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "full_parse",
                        "strict": True,
                        "schema": FullParseLLMOutput.model_json_schema(),
                    },
                },
                abort_event=abort_event,
                timeout_sec=self._role.timeout_sec,
                extra_params=sampling_extra,
            )
        except (httpx.HTTPError, TimeoutError) as exc:
            _LAST_PARSE_TIMINGS.set(None)
            _LAST_PARSE_TRANSPORT_ERROR.set(True)
            logger.warning("Stage 2 FullParser inference failed; using fallback parse: %s", exc)
            return self._fallback_parse("Fallback parse after Stage 2 inference error")
        _LAST_PARSE_TIMINGS.set(res.timings)
        _LAST_PARSE_TRANSPORT_ERROR.set(False)
        if res.aborted:
            return self._fallback_parse("Fallback parse after Stage 2 abort")
        try:
            return FullParseLLMOutput.model_validate_json(res.content)
        except ValidationError:
            # Safe degradation rather than crashing the event loop
            return self._fallback_parse("Fallback parse after malformed Stage 2 JSON")

    async def parse(
        self,
        *,
        stage1_messages: list[dict[str, str]],
        include_private_watches: bool = True,
        abort_event: asyncio.Event | None = None,
        id_slot: int | None = None,
    ) -> FullParseLLMOutput:
        """
        Append Stage 2 extraction instructions to `stage1_messages`.
        When `include_private_watches=False`, strips private WatchItem entries and any
        assistant reasoning before running Stage 2 (M1 / A1).
        """
        extended = build_stage2_messages(
            stage1_messages,
            include_private_watches=include_private_watches,
        )
        return await self._execute_parse(extended, abort_event=abort_event, id_slot=id_slot)

    async def parse_public(
        self,
        *,
        agenda: AttentionAgenda,
        recent_history: tuple[str, ...],
        latest_line: str,
        floor_holder: str | None,
        in_active_latch: bool = False,
        allowed_scopes: Sequence[str] | None = None,
        abort_event: asyncio.Event | None = None,
        id_slot: int | None = None,
    ) -> FullParseLLMOutput:
        """Run a fresh clean public Stage 2 parse with ZERO private watch hints (M1 / A1)."""
        messages = build_public_stage2_messages(
            agenda=agenda,
            recent_history=recent_history,
            latest_line=latest_line,
            floor_holder=floor_holder,
            in_active_latch=in_active_latch,
            allowed_scopes=allowed_scopes,
            include_private_watches=False,
        )
        return await self._execute_parse(messages, abort_event=abort_event, id_slot=id_slot)
