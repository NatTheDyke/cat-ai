"""
Isolated async worker base, protocols, and Slot 2 WorkerRunner
(ARCHITECTURE.md v2.3 §4.2, §6.1, §6.3, §9; Phase 2 Contract C4).

Hard Isolation Invariant:
- Zero imports or references to `PersonalMcpServer`, `VirtualHomeMcpServer`,
  `MCPRegistry`, `personal`, `virtual_home`, or `SqliteCognitiveStore`.
- Neither `WorkerRunner` nor any worker accepts `home` or `personal` toolsets.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID, uuid4

import httpx
from pydantic import Field, ValidationError

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import RoleModelConfig, ServerLaunchConfig
from cat_ai.runtime.inference_queue import (
    PRIORITY_WORKER,
    InferenceQueue,
    InferenceQueueError,
    ReservationAbortedError,
)
from cat_ai.runtime.llama_client import LlamaServerClient, TokenizationUnavailableError
from cat_ai.runtime.resource_allocator import InterruptionCause
from cat_ai.schemas.common import (
    CapturePolicy,
    FrozenModel,
    InformationLabel,
    utc_now,
)
from cat_ai.schemas.executive import WorkerJobSpec, WorkerResult
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.context_assembler import FAIL_CLOSED_SCOPE, combine_labels

logger = logging.getLogger(__name__)

# Conservative token heuristic matching config.py / planner.py / engine.py (Review M8).
_CHARS_PER_TOKEN: float = 2.8
_TEMPLATE_OVERHEAD_TOKENS: int = 128

FORBIDDEN_WORKER_TOOLSETS: frozenset[str] = frozenset({"home", "personal"})
ALLOWED_WORKER_TOOLSETS: dict[str, frozenset[str]] = {
    "research": frozenset({"web_research"}),
    "coding": frozenset({"dev_tools"}),
}

_UNTRUSTED_CLOSE_TAG = "</untrusted_external_data>"
_UNTRUSTED_OPEN_TAG = "<untrusted_external_data>"
_UNTRUSTED_CLOSE_RE = re.compile(r"</\s*untrusted_external_data\s*>", re.IGNORECASE)
_MAX_REPORTED_DROPS: int = 1024


@runtime_checkable
class WorkerToolset(Protocol):
    """Structural protocol shared by sandboxed worker MCP toolsets (Contract C3.1 & C4.1)."""

    @property
    def toolset_name(self) -> str: ...

    def tool_specs(self) -> list[dict[str, Any]]: ...

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> dict[str, Any]: ...


class WorkerToolRequest(FrozenModel):
    """Single LLM-proposed sandbox tool call (no UUIDs or security fields)."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ResearchWorkerLLMOutput(FrozenModel):
    """Structured LLM output for ResearchWorker (no provenance/taint fields)."""

    action: Literal["call_tools", "finish"]
    tool_calls: tuple[WorkerToolRequest, ...] = Field(default=(), max_length=4)
    summary: str = ""
    structured_data: dict[str, Any] = Field(default_factory=dict)


class CodingWorkerLLMOutput(FrozenModel):
    """Structured LLM output for CodingWorker with verbatim code/diff channel."""

    action: Literal["call_tools", "finish"]
    tool_calls: tuple[WorkerToolRequest, ...] = Field(default=(), max_length=4)
    summary: str = ""
    structured_data: dict[str, Any] = Field(default_factory=dict)
    verbatim_block: str | None = None


@dataclass(frozen=True)
class SubmittedWorkerJob:
    """Authoritative code-owned registration record created strictly in `WorkerRunner.submit_job`."""

    job_id: UUID
    goal_id: UUID
    goal_version: int
    worker: Literal["research", "coding"]
    stream_id: str
    audience_revision: int
    handoff_label: InformationLabel
    owner_person_id: str | None
    trace_id: UUID


@dataclass(frozen=True)
class WorkerExecutionRecord:
    """Completed execution record resolved by `WorkerJobHandle.task`."""

    result: WorkerResult
    label: InformationLabel
    stream_id: str
    audience_revision: int
    owner_person_id: str | None
    trace_id: UUID


@dataclass
class WorkerJobHandle:
    """Handle for an active or completed async worker job."""

    job_id: UUID
    goal_id: UUID
    goal_version: int
    worker: Literal["research", "coding"]
    stream_id: str
    audience_revision: int
    handoff_label: InformationLabel
    owner_person_id: str | None
    trace_id: UUID
    abort_event: asyncio.Event
    task: asyncio.Task[WorkerExecutionRecord]


def estimate_tokens(text: str, *, chars_per_token: float = _CHARS_PER_TOKEN) -> int:
    """Conservative token estimator matching `config.py` and `engine.py` (2.8 chars/token)."""
    if not text:
        return 0
    cpt = chars_per_token if chars_per_token > 0.0 else _CHARS_PER_TOKEN
    return max(math.ceil(len(text) / cpt), 1)


def validate_handoff_label(handoff_label: InformationLabel | None) -> InformationLabel:
    """
    Fail-closed validation of `InformationLabel` entering a worker handoff (§6.1).
    Rejects missing/non-label values, empty/blank constraints, and `FAIL_CLOSED_SCOPE`.
    """
    if handoff_label is None or not isinstance(handoff_label, InformationLabel):
        raise ValueError(
            "Worker handoff requires a valid InformationLabel (missing/invalid label rejected)."
        )
    if not handoff_label.visibility_constraints:
        raise ValueError(
            "Worker handoff InformationLabel must declare non-empty visibility_constraints."
        )
    for scope in handoff_label.visibility_constraints:
        if not isinstance(scope, str) or not scope.strip() or scope == FAIL_CLOSED_SCOPE:
            raise ValueError(
                f"Worker handoff InformationLabel contains forbidden/invalid scope: {scope!r}"
            )
    return handoff_label


def validate_worker_toolset(
    worker_name: str,
    toolset: WorkerToolset,
) -> tuple[tuple[dict[str, Any], ...], frozenset[str]]:
    """
    Strictly validate worker toolset isolation:
    - `worker_name` must be in `ALLOWED_WORKER_TOOLSETS`.
    - `toolset` must implement `WorkerToolset`.
    - `toolset.toolset_name` must NEVER be in `FORBIDDEN_WORKER_TOOLSETS` (`home`, `personal`)
      and MUST be in `ALLOWED_WORKER_TOOLSETS[worker_name]`.
    - Zero declared tool specs may reference `home`/`personal`, cross-worker prefixes,
      or non-read-only tools (`read_only=False`).
    """
    allowed_set = ALLOWED_WORKER_TOOLSETS.get(worker_name)
    if allowed_set is None:
        raise ValueError(
            f"Unsupported worker_name={worker_name!r}; expected one of "
            f"{sorted(ALLOWED_WORKER_TOOLSETS)}"
        )
    if not isinstance(toolset, WorkerToolset):
        raise TypeError(
            f"Worker '{worker_name}' requires a WorkerToolset implementation, "
            f"got {type(toolset).__name__}"
        )

    t_name = str(toolset.toolset_name).strip()
    if t_name in FORBIDDEN_WORKER_TOOLSETS:
        raise ValueError(
            f"Forbidden executive toolset {t_name!r} cannot be mounted on worker '{worker_name}'"
        )
    if t_name not in allowed_set:
        raise ValueError(
            f"Toolset {t_name!r} is not permitted for worker '{worker_name}'; "
            f"expected one of {sorted(allowed_set)}"
        )

    raw_specs = toolset.tool_specs()
    if not isinstance(raw_specs, list):
        raise TypeError(f"Toolset {t_name!r}.tool_specs() must return a list of dicts")

    frozen_specs: list[dict[str, Any]] = []
    allowed_names: set[str] = set()
    for spec in raw_specs:
        if not isinstance(spec, dict):
            raise TypeError(f"Invalid tool spec in toolset {t_name!r}: expected dict")
        spec_toolset = spec.get("toolset")
        if spec_toolset is not None:
            spec_ts_str = str(spec_toolset).strip()
            if spec_ts_str in FORBIDDEN_WORKER_TOOLSETS or spec_ts_str not in allowed_set:
                raise ValueError(
                    f"Tool spec declares forbidden/mismatched toolset {spec_ts_str!r} "
                    f"for worker '{worker_name}'"
                )
        raw_tool_name = spec.get("tool_name")
        if not isinstance(raw_tool_name, str) or not raw_tool_name.strip():
            raise ValueError(f"Tool spec in toolset {t_name!r} missing valid 'tool_name'")
        tool_name = raw_tool_name.strip()
        low = tool_name.lower()
        for forbidden in FORBIDDEN_WORKER_TOOLSETS:
            if low == forbidden or low.startswith(f"{forbidden}."):
                raise ValueError(
                    f"Forbidden tool {tool_name!r} cannot be exposed to worker '{worker_name}'"
                )
        if "." in tool_name:
            prefix = tool_name.split(".", 1)[0]
            if prefix not in allowed_set:
                raise ValueError(
                    f"Tool {tool_name!r} has prefix {prefix!r} outside allowed toolsets "
                    f"{sorted(allowed_set)} for worker '{worker_name}'"
                )
        if spec.get("read_only") is False:
            raise ValueError(
                f"Worker '{worker_name}' forbids mutating tool {tool_name!r} (read_only=False)"
            )
        frozen_specs.append(dict(spec))
        allowed_names.add(tool_name)

    return tuple(frozen_specs), frozenset(allowed_names)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize embedded closing tags so untrusted content cannot break out of delimiters."""
    return _UNTRUSTED_CLOSE_RE.sub("<\\/untrusted_external_data>", text)


def wrap_untrusted_external_data(text: str) -> str:
    """Wrap external data inside `<untrusted_external_data>...</untrusted_external_data>`."""
    return f"{_UNTRUSTED_OPEN_TAG}\n{sanitize_untrusted_text(text)}\n{_UNTRUSTED_CLOSE_TAG}"


def _balance_untrusted_tags(text: str) -> str:
    """Ensure any truncated prompt still closes open `<untrusted_external_data>` blocks."""
    opens = text.count(_UNTRUSTED_OPEN_TAG)
    closes = text.count(_UNTRUSTED_CLOSE_TAG)
    if opens > closes:
        return text + ("\n" + _UNTRUSTED_CLOSE_TAG) * (opens - closes)
    return text


def _truncate_preserving_untrusted_tag(text: str, max_chars: int, suffix: str) -> str:
    """Truncate `text` to `<= max_chars` while closing any open untrusted tag."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    has_untrusted = _UNTRUSTED_OPEN_TAG in text
    close_reserve = (len(_UNTRUSTED_CLOSE_TAG) + 1) if has_untrusted else 0
    keep = max(max_chars - len(suffix) - close_reserve, 0)
    truncated = text[:keep]
    if keep > 0 or len(suffix) + close_reserve <= max_chars:
        truncated = truncated + suffix
    if has_untrusted:
        truncated = _balance_untrusted_tags(truncated)
    if len(truncated) > max_chars:
        # Final fallback if budget was extraordinarily tiny.
        truncated = truncated[:max_chars]
    return truncated


async def _invoke_tool_abortable(
    toolset: WorkerToolset,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    job_id: str,
    abort_event: asyncio.Event,
) -> tuple[bool, dict[str, Any] | None]:
    """
    Invoke `toolset.invoke(...)` while racing against `abort_event` (zero leaked child tasks).
    Returns `(aborted, result_dict)`.
    """
    if abort_event.is_set():
        return True, None

    invoke_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(
        toolset.invoke(tool_name, arguments, job_id=job_id)
    )
    abort_task: asyncio.Task[bool] = asyncio.create_task(abort_event.wait())
    try:
        done, _ = await asyncio.wait(
            {invoke_task, abort_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if abort_task in done:
            if not invoke_task.done():
                invoke_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await invoke_task
            return True, None
        result = invoke_task.result()
        if abort_event.is_set():
            return True, None
        return False, result
    except BaseException:
        if not invoke_task.done():
            invoke_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await invoke_task
        raise
    finally:
        if not abort_task.done():
            abort_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await abort_task


class BaseWorker:
    """
    Isolated sandboxed worker executing bounded LLM + read-only tool loops on Slot 2
    via `InferenceQueue` (`PRIORITY_WORKER = 30`).
    """

    def __init__(
        self,
        *,
        worker_name: Literal["research", "coding"],
        client: LlamaServerClient,
        role_config: RoleModelConfig,
        toolset: WorkerToolset,
        output_model: type[ResearchWorkerLLMOutput | CodingWorkerLLMOutput],
        schema_name: str,
        server_config: ServerLaunchConfig | None = None,
        max_tool_rounds: int = 3,
    ) -> None:
        if max_tool_rounds < 0:
            raise ValueError(f"max_tool_rounds must be >= 0, got {max_tool_rounds}")
        frozen_specs, allowed_tool_names = validate_worker_toolset(worker_name, toolset)
        self._worker_name: Literal["research", "coding"] = worker_name
        self._client = client
        self._role = role_config
        self._toolset = toolset
        self._output_model = output_model
        self._schema_name = schema_name
        self._output_schema = output_model.model_json_schema()
        self._server = server_config
        self._max_tool_rounds = max_tool_rounds
        self._tool_specs: tuple[dict[str, Any], ...] = frozen_specs
        self._allowed_tool_names: frozenset[str] = allowed_tool_names
        self._system_prompt = self._build_system_prompt()

    @property
    def worker_name(self) -> Literal["research", "coding"]:
        return self._worker_name

    @property
    def toolset(self) -> WorkerToolset:
        return self._toolset

    @property
    def role_config(self) -> RoleModelConfig:
        return self._role

    @property
    def allowed_tool_names(self) -> frozenset[str]:
        return self._allowed_tool_names

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def _format_tool_specs_block(self) -> str:
        lines = [f"AVAILABLE READ-ONLY TOOLS ({self._toolset.toolset_name}):"]
        for spec in self._tool_specs:
            name = spec.get("tool_name", "")
            desc = spec.get("description", "")
            args = spec.get("args", {})
            args_str = (
                ", ".join(f"{k}: {v}" for k, v in args.items()) if isinstance(args, dict) else ""
            )
            lines.append(f"- {name}({args_str}): {desc}")
        return "\n".join(lines)

    def _build_system_prompt(self) -> str:
        raise NotImplementedError

    def derive_output_label(
        self,
        handoff_label: InformationLabel,
        *,
        saw_untrusted_tool_data: bool = False,
    ) -> InformationLabel:
        """Compute code-enforced output `InformationLabel` for this worker."""
        raise NotImplementedError

    def _new_job_state(self) -> Any:
        return None

    def _can_invoke_tool(self, job_state: Any) -> tuple[bool, str | None]:
        return True, None

    def _format_tool_observation(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        job_state: Any,
    ) -> tuple[str, bool]:
        """
        Format a single tool observation for prompt insertion.
        Returns `(formatted_text, result_was_untrusted)`.
        """
        payload_json = json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
        untrusted = bool(
            result.get("context_tainted") is True
            or result.get("provenance") == "external_untrusted"
        )
        header = f"Tool `{tool_name}` args={json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)}"
        if untrusted:
            return f"{header}\n{wrap_untrusted_external_data(payload_json)}", True
        return f"{header}\n{payload_json}", False

    def _format_rejected_tool_observation(
        self,
        *,
        tool_name: str,
        error: str,
    ) -> str:
        payload = {"ok": False, "tool_name": tool_name, "error": error}
        return f"Tool `{tool_name}` rejected\n{json.dumps(payload, sort_keys=True)}"

    async def _on_job_finally(self, job_id: UUID) -> None:
        return None

    def _extract_verbatim_block(
        self, parsed: ResearchWorkerLLMOutput | CodingWorkerLLMOutput | None
    ) -> str | None:
        if isinstance(parsed, CodingWorkerLLMOutput):
            return parsed.verbatim_block
        return None

    def _admitted_prompt_token_budget(self, inference_queue: InferenceQueue) -> int:
        """
        Compute admitted prompt token cap respecting:
        1. Dynamic pooled headroom (`plan_input_budget`) when `scheduler_mode == "dynamic_pooled"`,
        2. `role_config.effective_input_budget(server_config)` minus thinking headroom in
           `legacy_pinned` mode (`<= 10,000` research / `<= 9,500` coding in Profile A), AND
        3. `inference_queue` per-slot / unified KV limits so `ContextBudgetExceededError`
           never occurs from oversized tool output.
        """
        thinking = self._role.reserved_thinking_tokens()
        queue_cap = min(inference_queue.per_slot_limit, inference_queue.ctx_size)
        queue_max_prompt = max(
            queue_cap - self._role.max_tokens - thinking - _TEMPLATE_OVERHEAD_TOKENS,
            1,
        )
        if inference_queue.scheduler_mode == "dynamic_pooled":
            plan = inference_queue.plan_input_budget(
                priority=PRIORITY_WORKER,
                role=self._role,
                thinking_tokens=thinking,
                template_overhead=_TEMPLATE_OVERHEAD_TOKENS,
            )
            return min(max(plan.recommended_input_tokens, plan.min_input_tokens), queue_max_prompt)
        role_budget = self._role.effective_input_budget(
            self._server, template_overhead_tokens=_TEMPLATE_OVERHEAD_TOKENS
        )
        if role_budget is None:
            return queue_max_prompt
        # Reserve thinking headroom within role_budget (matching planner.py M8 discipline).
        role_after_thinking = max(role_budget - thinking, min(256, role_budget))
        return min(role_after_thinking, role_budget, queue_max_prompt)

    def _build_budgeted_prompt(
        self,
        *,
        phrased_context: str,
        observations: Sequence[str],
        tool_rounds_used: int,
        admitted_prompt_tokens: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Build `[system, user]` messages trimmed strictly to the Profile A admitted slot input
        budget (`chars_per_token=2.8`) via `RoleModelConfig.truncate_to_input_budget(...)`
        and return `(messages, reserved_prompt_tokens)`.
        """
        # Enforce RoleModelConfig.truncate_to_input_budget directly on task context first.
        cur_context = self._role.truncate_to_input_budget(
            phrased_context,
            server=self._server,
            chars_per_token=_CHARS_PER_TOKEN,
        )
        obs_list = list(observations)
        final_round = tool_rounds_used >= self._max_tool_rounds
        round_footer = (
            "=== ROUND STATUS ===\n"
            f"Tool rounds used: {tool_rounds_used}/{self._max_tool_rounds}. "
            + (
                "Tool budget exhausted — you MUST emit action='finish' now."
                if final_round
                else "You may emit action='call_tools' or action='finish'."
            )
        )

        def _render(ctx_text: str, obs_items: list[str]) -> str:
            parts = [f"=== TASK CONTEXT ===\n{ctx_text}"]
            if obs_items:
                parts.append("=== TOOL OBSERVATIONS ===\n" + "\n\n".join(obs_items))
            parts.append(round_footer)
            return "\n\n".join(parts)

        total_max_chars = max(int(admitted_prompt_tokens * _CHARS_PER_TOKEN), 128)
        user_max_chars = max(total_max_chars - len(self._system_prompt) - 64, 128)

        rendered = _render(cur_context, obs_list)
        if len(rendered) > user_max_chars:
            # First run role-level budget truncation guardrail if text exceeds role budget.
            # Then trim observations cleanly before touching task context.
            obs_budget_total = max(
                user_max_chars
                - len(f"=== TASK CONTEXT ===\n{cur_context}")
                - len(round_footer)
                - 80,
                0,
            )
            if obs_list and obs_budget_total <= 0:
                # Task context itself consumes the whole budget; trim task context so recent obs fit.
                keep_ctx = max(user_max_chars // 2, 128)
                cur_context = _truncate_preserving_untrusted_tag(
                    cur_context,
                    keep_ctx,
                    "\n...[context truncated to role input token budget]",
                )
                obs_budget_total = max(
                    user_max_chars
                    - len(f"=== TASK CONTEXT ===\n{cur_context}")
                    - len(round_footer)
                    - 80,
                    128,
                )

            if obs_list:
                # Cap individual observations evenly while preserving most recent tool outputs.
                per_obs_cap = max(obs_budget_total // len(obs_list), 200)
                obs_list = [
                    _truncate_preserving_untrusted_tag(
                        o,
                        per_obs_cap,
                        "\n...[tool observation truncated to slot input budget]",
                    )
                    for o in obs_list
                ]
                rendered = _render(cur_context, obs_list)

                # Drop oldest observations if still over budget (keeping at least the latest).
                while len(rendered) > user_max_chars and len(obs_list) > 1:
                    obs_list.pop(0)
                    rendered = _render(cur_context, obs_list)

                if len(rendered) > user_max_chars and obs_list:
                    overhead = len(rendered) - len(obs_list[0])
                    keep_obs = max(user_max_chars - overhead, 64)
                    obs_list[0] = _truncate_preserving_untrusted_tag(
                        obs_list[0],
                        keep_obs,
                        "\n...[tool observation truncated to slot input budget]",
                    )
                    rendered = _render(cur_context, obs_list)

            if len(rendered) > user_max_chars:
                overhead = len(rendered) - len(cur_context)
                keep_ctx = max(user_max_chars - overhead, 64)
                cur_context = _truncate_preserving_untrusted_tag(
                    cur_context,
                    keep_ctx,
                    "\n...[context truncated to role input token budget]",
                )
                rendered = _render(cur_context, obs_list)

            if len(rendered) > user_max_chars:
                rendered = _truncate_preserving_untrusted_tag(
                    rendered,
                    user_max_chars,
                    "\n...[truncated to role input token budget]",
                )

        # Enforce role-level truncate_to_input_budget invariant when a tighter explicit cap applies.
        role_budget = self._role.effective_input_budget(
            self._server, template_overhead_tokens=_TEMPLATE_OVERHEAD_TOKENS
        )
        effective_budget = (
            min(role_budget, admitted_prompt_tokens)
            if role_budget is not None
            else admitted_prompt_tokens
        )
        role_max_chars = int(effective_budget * _CHARS_PER_TOKEN)
        if len(self._system_prompt) + len(rendered) > role_max_chars:
            allow_user = max(role_max_chars - len(self._system_prompt), 64)
            rendered = _truncate_preserving_untrusted_tag(
                rendered,
                allow_user,
                "\n...[truncated to role input token budget]",
            )

        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": rendered},
        ]
        est_tokens = estimate_tokens(self._system_prompt + rendered)
        reserved_prompt_tokens = min(max(est_tokens, 1), admitted_prompt_tokens)
        return messages, reserved_prompt_tokens

    def _parse_llm_output(
        self, raw_content: str
    ) -> ResearchWorkerLLMOutput | CodingWorkerLLMOutput:
        """
        Parse structured worker LLM output.
        If an adversarial/malformed LLM injects extra top-level security fields (e.g. forged
        `provenance` or `context_tainted`), discard unknown keys and validate strictly against
        declared schema fields so forged fields can NEVER take effect.
        """
        try:
            return self._output_model.model_validate_json(raw_content)
        except ValidationError:
            parsed_raw = json.loads(raw_content)
            if not isinstance(parsed_raw, dict):
                raise
            allowed_keys = set(self._output_model.model_fields.keys())
            extra_keys = set(parsed_raw.keys()) - allowed_keys
            if not extra_keys:
                raise
            filtered = {k: v for k, v in parsed_raw.items() if k in allowed_keys}
            return self._output_model.model_validate(filtered)

    async def run(
        self,
        *,
        job_id: UUID,
        job_spec: WorkerJobSpec,
        goal_id: UUID,
        goal_version: int,
        handoff_label: InformationLabel,
        inference_queue: InferenceQueue,
        abort_event: asyncio.Event,
        is_fenced: Callable[[Collection[str]], bool] | None = None,
        stream_id: str | None = None,
        audience_revision: int | None = None,
        max_preempt_retries_per_round: int = 3,
    ) -> tuple[WorkerResult, InformationLabel]:
        """
        Execute one isolated worker job with cooperative abort, timeout, dynamic slot
        acquisition, and typed interruption precedence (`H4`):
        - Retries an interrupted LLM round ONLY on `InterruptionCause.SCHEDULER_PREEMPT`
          (up to `max_preempt_retries_per_round`, within deadline, preserving prior tool
          observations with zero tool replay).
        - Higher-precedence causes (`PRIVACY_INVALIDATION`, `AUTH_REVOCATION`, `USER_CANCEL`,
          `DEADLINE_EXCEEDED`, `BACKEND_FAILURE`) terminate immediately without retry.
        """
        if job_spec.worker != self._worker_name:
            raise ValueError(
                f"Worker '{self._worker_name}' cannot run job_spec.worker={job_spec.worker!r}"
            )
        if goal_version < 1:
            raise ValueError(f"goal_version must be >= 1, got {goal_version}")
        validated_label = validate_handoff_label(handoff_label)

        t0 = time.perf_counter()
        timeout_sec = max(job_spec.timeout_ms / 1000.0, 0.001)
        deadline_mono = time.monotonic() + timeout_sec
        loop = asyncio.get_running_loop()

        timed_out = False

        def _on_timeout() -> None:
            nonlocal timed_out
            if not abort_event.is_set():
                timed_out = True
                abort_event.set()

        timeout_handle = loop.call_later(timeout_sec, _on_timeout)
        job_state = self._new_job_state()
        saw_untrusted_tool = False
        observations: list[str] = []
        last_parsed: ResearchWorkerLLMOutput | CodingWorkerLLMOutput | None = None
        tool_rounds_used = 0
        preempt_retries_this_round = 0

        fence_deps = frozenset({str(job_id), str(goal_id), *validated_label.source_ids})
        context_stamp = inference_queue.stamp_context(
            stream_id=stream_id or f"worker:{job_id}",
            audience_revision=audience_revision or 1,
            capture_policy=validated_label.capture_policy.value,
            allowed_scopes=validated_label.visibility_constraints,
            source_dependency_ids=fence_deps,
            content_expires_at=validated_label.content_expires_at,
        )
        validate_context = inference_queue.build_context_validator(
            context_stamp,
            is_fenced=is_fenced,
        )

        def _build_result(
            *,
            status: Literal["ok", "partial", "failed", "cancelled"],
            summary: str,
            structured_data: dict[str, Any] | None = None,
            verbatim_block: str | None = None,
            error: str | None = None,
        ) -> tuple[WorkerResult, InformationLabel]:
            out_label = self.derive_output_label(
                validated_label,
                saw_untrusted_tool_data=saw_untrusted_tool,
            )
            elapsed_ms = max(int((time.perf_counter() - t0) * 1000.0), 0)
            res = WorkerResult(
                job_id=job_id,
                goal_id=goal_id,
                goal_version=goal_version,
                worker=self._worker_name,
                status=status,
                provenance=out_label.provenance,
                summary=summary,
                structured_data=dict(structured_data) if structured_data else {},
                verbatim_block=verbatim_block,
                latency_ms=elapsed_ms,
                error=error,
            )
            return res, out_label

        try:
            if abort_event.is_set() or validate_context() is not None:
                return _build_result(
                    status="failed" if timed_out else "cancelled",
                    summary=(
                        "Worker timed out before starting."
                        if timed_out
                        else "Worker job cancelled before starting."
                    ),
                    error="worker_timeout" if timed_out else "aborted",
                )

            thinking_tokens = self._role.reserved_thinking_tokens()
            pass2_overhead_suffix = (
                "\n[Thinking budget reached.]\n</think>\n\n" if thinking_tokens > 0 else ""
            )

            while True:
                remaining_sec = deadline_mono - time.monotonic()
                if remaining_sec <= 0.0:
                    timed_out = True
                    abort_event.set()
                ctx_cause = validate_context()
                if abort_event.is_set() or ctx_cause is not None:
                    return _build_result(
                        status="failed" if timed_out else "cancelled",
                        summary=(
                            "Worker timed out before completion."
                            if timed_out
                            else "Worker job aborted."
                        ),
                        structured_data=(
                            dict(last_parsed.structured_data) if last_parsed is not None else {}
                        ),
                        verbatim_block=self._extract_verbatim_block(last_parsed),
                        error="worker_timeout" if timed_out else "aborted",
                    )

                admitted_prompt_tokens = self._admitted_prompt_token_budget(inference_queue)
                messages, est_prompt_tokens = self._build_budgeted_prompt(
                    phrased_context=job_spec.phrased_context,
                    observations=observations,
                    tool_rounds_used=tool_rounds_used,
                    admitted_prompt_tokens=admitted_prompt_tokens,
                )
                round_timeout = max(min(self._role.timeout_sec, remaining_sec), 0.001)

                # Live strict rendered tokenization (`P2-H1`): live servers fail closed on error;
                # offline MockTransport tests use `/apply-template` + `/tokenize` when stubbed or
                # `SyntheticMockTokenizer` for unstubbed legacy mocks.
                if not self._client.is_mock_transport:
                    try:
                        exact_tokens, _ = await self._client.count_rendered_tokens_strict(
                            messages=messages,
                            add_generation_prompt=True,
                            enable_thinking=(thinking_tokens > 0),
                            reasoning_effort=self._role.reasoning_effort,
                            extra_suffix=pass2_overhead_suffix,
                            timeout_sec=min(round_timeout, 10.0),
                            abort_event=abort_event,
                            allow_mock_fallback=False,
                        )
                    except TokenizationUnavailableError as exc:
                        logger.warning(
                            "Worker '%s' job %s live tokenization unavailable: %s",
                            self._worker_name,
                            job_id,
                            exc,
                        )
                        return _build_result(
                            status="failed",
                            summary="Worker could not verify prompt token budget.",
                            error=f"tokenization_unavailable: {exc}",
                        )
                    desired_prompt_tokens = max(exact_tokens, 1)
                else:
                    desired_prompt_tokens = est_prompt_tokens

                # If rendered tokens exceed admitted cap, trim and re-verify once before acquire.
                if desired_prompt_tokens > admitted_prompt_tokens:
                    shrink_ratio = max(admitted_prompt_tokens / max(desired_prompt_tokens, 1), 0.25)
                    tighter_budget = max(int(admitted_prompt_tokens * shrink_ratio * 0.92), 128)
                    messages, est_prompt_tokens = self._build_budgeted_prompt(
                        phrased_context=job_spec.phrased_context,
                        observations=observations,
                        tool_rounds_used=tool_rounds_used,
                        admitted_prompt_tokens=tighter_budget,
                    )
                    if not self._client.is_mock_transport:
                        try:
                            exact_tokens, _ = await self._client.count_rendered_tokens_strict(
                                messages=messages,
                                add_generation_prompt=True,
                                enable_thinking=(thinking_tokens > 0),
                                reasoning_effort=self._role.reasoning_effort,
                                extra_suffix=pass2_overhead_suffix,
                                timeout_sec=min(round_timeout, 10.0),
                                abort_event=abort_event,
                                allow_mock_fallback=False,
                            )
                        except TokenizationUnavailableError as exc:
                            return _build_result(
                                status="failed",
                                summary="Worker could not verify trimmed prompt token budget.",
                                error=f"tokenization_unavailable: {exc}",
                            )
                        if exact_tokens > admitted_prompt_tokens:
                            return _build_result(
                                status="failed",
                                summary="Worker prompt exceeded admitted token budget after trim.",
                                error="context_budget_exceeded",
                            )
                        desired_prompt_tokens = max(exact_tokens, 1)
                    else:
                        desired_prompt_tokens = min(est_prompt_tokens, admitted_prompt_tokens)

                pinned_slot = self._role.effective_pinned_slot(inference_queue.scheduler_mode)
                preferred_slot = self._role.effective_preferred_slot
                min_prompt_arg: int | None = None
                if inference_queue.scheduler_mode == "dynamic_pooled":
                    min_prompt_arg = min(
                        max(self._role.min_input_tokens, 256), desired_prompt_tokens
                    )

                retry_round = False
                completion = None
                try:
                    async with inference_queue.slot_session(
                        id_slot=pinned_slot,
                        preferred_slot=preferred_slot,
                        priority=PRIORITY_WORKER,
                        prompt_tokens=desired_prompt_tokens,
                        min_prompt_tokens=min_prompt_arg,
                        output_tokens=self._role.max_tokens,
                        thinking_tokens=thinking_tokens,
                        template_overhead=_TEMPLATE_OVERHEAD_TOKENS,
                        prefix_key=f"worker:{self._worker_name}",
                        abort_event=abort_event,
                        preempt_lower_priority=True,
                        preempt_policy="graceful_yield",
                        timeout_sec=round_timeout,
                        wipe_on_release=True,
                        context_stamp=context_stamp,
                        validate_context=validate_context,
                        telemetry_persistable=(
                            validated_label.capture_policy != CapturePolicy.NO_STORE
                        ),
                        requester=f"worker:{self._worker_name}:{job_id.hex[:8]}",
                    ) as slot_res:
                        # Elastic post-grant trim if granted prompt budget < desired (`H1`)
                        if (
                            slot_res.granted_prompt_tokens > 0
                            and slot_res.granted_prompt_tokens < desired_prompt_tokens
                        ):
                            messages, _ = self._build_budgeted_prompt(
                                phrased_context=job_spec.phrased_context,
                                observations=observations,
                                tool_rounds_used=tool_rounds_used,
                                admitted_prompt_tokens=slot_res.granted_prompt_tokens,
                            )
                            if not self._client.is_mock_transport:
                                exact_trimmed, _ = await self._client.count_rendered_tokens_strict(
                                    messages=messages,
                                    add_generation_prompt=True,
                                    enable_thinking=(thinking_tokens > 0),
                                    reasoning_effort=self._role.reasoning_effort,
                                    extra_suffix=pass2_overhead_suffix,
                                    timeout_sec=min(round_timeout, 10.0),
                                    abort_event=slot_res.interrupt_event,
                                    allow_mock_fallback=False,
                                )
                                if exact_trimmed > slot_res.granted_prompt_tokens:
                                    inference_queue.set_release_hint(
                                        slot_res, aborted=False, resident_tokens=0
                                    )
                                    return _build_result(
                                        status="failed",
                                        summary="Worker prompt exceeded granted token budget.",
                                        error="context_budget_exceeded",
                                    )

                        # Checkpoint 3: Pre-dispatch context revalidation & active transition (`P2-C4`)
                        inference_queue.mark_reservation_active(slot_res)

                        def _checkpoint4_pass2() -> None:
                            c4 = validate_context()
                            if c4 is not None and slot_res.lease is not None:
                                slot_res.lease.record_interruption(c4)

                        t_call = time.perf_counter()
                        try:
                            completion = await self._client.chat_complete_with_thinking_cap(
                                messages=messages,
                                thinking_cap_tokens=thinking_tokens,
                                model=self._role.model,
                                id_slot=slot_res.id_slot,
                                max_tokens=self._role.max_tokens,
                                temperature=self._role.temperature,
                                reasoning_effort=self._role.reasoning_effort,
                                response_format={
                                    "type": "json_schema",
                                    "json_schema": {
                                        "name": self._schema_name,
                                        "strict": True,
                                        "schema": self._output_schema,
                                    },
                                },
                                abort_event=slot_res.interrupt_event,
                                timeout_sec=round_timeout,
                                on_before_pass2=_checkpoint4_pass2,
                                extra_params=self._role.sampling_extra_params() or None,
                            )
                        except (httpx.HTTPError, TimeoutError) as exc:
                            close_ms = (time.perf_counter() - t_call) * 1000.0
                            inference_queue.set_release_hint(
                                slot_res,
                                aborted=True,
                                resident_tokens=0,
                                client_close_ms=close_ms,
                                wipe_on_release=True,
                            )
                            cause = slot_res.interruption_cause()
                            if (
                                cause == InterruptionCause.SCHEDULER_PREEMPT
                                and not abort_event.is_set()
                                and not timed_out
                                and validate_context() is None
                                and preempt_retries_this_round < max_preempt_retries_per_round
                                and (deadline_mono - time.monotonic()) > 0.05
                            ):
                                retry_round = True
                            elif abort_event.is_set() or slot_res.interrupt_event.is_set():
                                return _build_result(
                                    status="failed" if timed_out else "cancelled",
                                    summary=(
                                        "Worker timed out during inference."
                                        if timed_out
                                        else "Worker aborted during inference."
                                    ),
                                    error="worker_timeout" if timed_out else "aborted",
                                )
                            else:
                                is_timeout = isinstance(exc, (TimeoutError, httpx.TimeoutException))
                                logger.warning(
                                    "Worker '%s' job %s inference error: %s",
                                    self._worker_name,
                                    job_id,
                                    exc,
                                )
                                return _build_result(
                                    status="failed",
                                    summary="Worker inference request failed.",
                                    error=(
                                        "worker_timeout"
                                        if is_timeout
                                        else f"{type(exc).__name__}: {exc}"
                                    ),
                                )

                        if not retry_round and completion is not None:
                            was_interrupted = (
                                completion.aborted
                                or abort_event.is_set()
                                or slot_res.interrupt_event.is_set()
                            )
                            if was_interrupted:
                                close_ms = (time.perf_counter() - t_call) * 1000.0
                                inference_queue.set_release_hint(
                                    slot_res,
                                    aborted=True,
                                    resident_tokens=0,
                                    client_close_ms=close_ms,
                                    wipe_on_release=True,
                                )
                                cause = slot_res.interruption_cause()
                                if (
                                    cause == InterruptionCause.SCHEDULER_PREEMPT
                                    and not abort_event.is_set()
                                    and not timed_out
                                    and validate_context() is None
                                    and preempt_retries_this_round < max_preempt_retries_per_round
                                    and (deadline_mono - time.monotonic()) > 0.05
                                ):
                                    retry_round = True
                                else:
                                    return _build_result(
                                        status="failed" if timed_out else "cancelled",
                                        summary=(
                                            "Worker timed out during inference."
                                            if timed_out
                                            else "Worker aborted during inference."
                                        ),
                                        structured_data=(
                                            dict(last_parsed.structured_data)
                                            if last_parsed is not None
                                            else {}
                                        ),
                                        verbatim_block=self._extract_verbatim_block(last_parsed),
                                        error="worker_timeout" if timed_out else "aborted",
                                    )
                            else:
                                inference_queue.report_completion_occupancy(
                                    slot_res, timings=completion.timings
                                )
                                # Release slot without pinning worker cache across unrelated jobs/NO_STORE.
                                inference_queue.set_release_hint(
                                    slot_res,
                                    aborted=False,
                                    resident_tokens=0,
                                    wipe_on_release=True,
                                )
                except ReservationAbortedError:
                    return _build_result(
                        status="failed" if timed_out else "cancelled",
                        summary=(
                            "Worker timed out waiting for Slot 2."
                            if timed_out
                            else "Worker aborted while waiting for Slot 2."
                        ),
                        error="worker_timeout" if timed_out else "aborted",
                    )
                except TimeoutError:
                    return _build_result(
                        status="failed",
                        summary="Worker timed out waiting for Slot 2.",
                        error="worker_timeout",
                    )
                except (InferenceQueueError, TokenizationUnavailableError) as exc:
                    logger.warning(
                        "Worker '%s' job %s slot admission failed: %s",
                        self._worker_name,
                        job_id,
                        exc,
                    )
                    return _build_result(
                        status="failed",
                        summary="Worker failed to acquire Slot 2.",
                        error=f"{type(exc).__name__}: {exc}",
                    )

                if retry_round:
                    preempt_retries_this_round += 1
                    continue
                assert completion is not None
                preempt_retries_this_round = 0

                try:
                    parsed = self._parse_llm_output(completion.content)
                except (ValidationError, ValueError) as exc:
                    logger.warning(
                        "Worker '%s' job %s returned invalid structured JSON: %s",
                        self._worker_name,
                        job_id,
                        exc,
                    )
                    return _build_result(
                        status="failed",
                        summary="Worker produced invalid structured output.",
                        error=f"invalid_worker_llm_output: {exc}",
                    )

                last_parsed = parsed

                if parsed.action == "finish":
                    return _build_result(
                        status="ok",
                        summary=parsed.summary,
                        structured_data=dict(parsed.structured_data),
                        verbatim_block=self._extract_verbatim_block(parsed),
                        error=None,
                    )

                # action == "call_tools"
                if tool_rounds_used >= self._max_tool_rounds:
                    return _build_result(
                        status="partial",
                        summary=parsed.summary or "Worker reached maximum tool rounds.",
                        structured_data=dict(parsed.structured_data),
                        verbatim_block=self._extract_verbatim_block(parsed),
                        error="max_tool_rounds_exceeded",
                    )

                if not parsed.tool_calls:
                    if parsed.summary:
                        return _build_result(
                            status="ok",
                            summary=parsed.summary,
                            structured_data=dict(parsed.structured_data),
                            verbatim_block=self._extract_verbatim_block(parsed),
                            error=None,
                        )
                    return _build_result(
                        status="partial",
                        summary="Worker requested tool execution with no tool calls.",
                        structured_data=dict(parsed.structured_data),
                        verbatim_block=self._extract_verbatim_block(parsed),
                        error="empty_tool_calls",
                    )

                tool_rounds_used += 1
                for req in parsed.tool_calls:
                    if abort_event.is_set():
                        return _build_result(
                            status="failed" if timed_out else "cancelled",
                            summary=(
                                "Worker timed out during tool execution."
                                if timed_out
                                else "Worker aborted during tool execution."
                            ),
                            structured_data=dict(parsed.structured_data),
                            verbatim_block=self._extract_verbatim_block(parsed),
                            error="worker_timeout" if timed_out else "aborted",
                        )

                    req_name = req.tool_name.strip()
                    low_name = req_name.lower()
                    is_forbidden = any(
                        low_name == f or low_name.startswith(f"{f}.")
                        for f in FORBIDDEN_WORKER_TOOLSETS
                    )
                    if is_forbidden or req_name not in self._allowed_tool_names:
                        observations.append(
                            self._format_rejected_tool_observation(
                                tool_name=req_name,
                                error=f"tool_not_allowed:{req_name}",
                            )
                        )
                        continue

                    can_call, budget_error = self._can_invoke_tool(job_state)
                    if not can_call:
                        observations.append(
                            self._format_rejected_tool_observation(
                                tool_name=req_name,
                                error=budget_error or "tool_budget_exceeded",
                            )
                        )
                        continue

                    try:
                        aborted_tool, raw_result = await _invoke_tool_abortable(
                            self._toolset,
                            req_name,
                            dict(req.arguments),
                            job_id=str(job_id),
                            abort_event=abort_event,
                        )
                    except Exception as exc:  # noqa: BLE001 - surface tool failure cleanly to worker
                        logger.warning(
                            "Worker '%s' job %s tool %r raised %s: %s",
                            self._worker_name,
                            job_id,
                            req_name,
                            type(exc).__name__,
                            exc,
                        )
                        observations.append(
                            self._format_rejected_tool_observation(
                                tool_name=req_name,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        )
                        continue

                    if aborted_tool or raw_result is None:
                        return _build_result(
                            status="failed" if timed_out else "cancelled",
                            summary=(
                                "Worker timed out during tool execution."
                                if timed_out
                                else "Worker aborted during tool execution."
                            ),
                            structured_data=dict(parsed.structured_data),
                            verbatim_block=self._extract_verbatim_block(parsed),
                            error="worker_timeout" if timed_out else "aborted",
                        )

                    obs_text, obs_untrusted = self._format_tool_observation(
                        tool_name=req_name,
                        arguments=dict(req.arguments),
                        result=raw_result,
                        job_state=job_state,
                    )
                    if obs_untrusted:
                        saw_untrusted_tool = True
                    observations.append(obs_text)
        finally:
            timeout_handle.cancel()
            await self._on_job_finally(job_id)


class WorkerRunner:
    """
    Async Slot 2 worker lifecycle manager emitting typed `InternalEvent(cause="worker_completed")`
    on `EventBus` while enforcing strict toolset isolation, `InformationLabel` propagation,
    purge-fence suppression, and server-confirmed slot release on cancellation/shutdown.
    """

    def __init__(
        self,
        *,
        bus: EventBus,
        inference_queue: InferenceQueue,
        research_worker: BaseWorker | None = None,
        coding_worker: BaseWorker | None = None,
        is_fenced: Callable[[Sequence[str]], bool] | None = None,
    ) -> None:
        if research_worker is not None:
            if research_worker.worker_name != "research":
                raise ValueError(
                    f"research_worker must have worker_name='research', "
                    f"got {research_worker.worker_name!r}"
                )
            validate_worker_toolset("research", research_worker.toolset)
        if coding_worker is not None:
            if coding_worker.worker_name != "coding":
                raise ValueError(
                    f"coding_worker must have worker_name='coding', "
                    f"got {coding_worker.worker_name!r}"
                )
            validate_worker_toolset("coding", coding_worker.toolset)

        self._bus = bus
        self._inference_queue = inference_queue
        self._workers: dict[Literal["research", "coding"], BaseWorker] = {}
        if research_worker is not None:
            self._workers["research"] = research_worker
        if coding_worker is not None:
            self._workers["coding"] = coding_worker
        self._is_fenced = is_fenced

        self._active_handles: dict[UUID, WorkerJobHandle] = {}
        self._running_tasks: dict[UUID, asyncio.Task[WorkerExecutionRecord]] = {}
        self._suppressed_job_ids: set[UUID] = set()
        self._submitted_jobs: dict[UUID, SubmittedWorkerJob] = {}
        self._completed_records: dict[UUID, WorkerExecutionRecord] = {}
        self._consumed_job_ids: set[UUID] = set()
        self._closed: bool = False
        self._drop_listener: Callable[[SubmittedWorkerJob], None] | None = None
        self._reported_drops: OrderedDict[UUID, None] = OrderedDict()

    def set_drop_listener(self, listener: Callable[[SubmittedWorkerJob], None] | None) -> None:
        """
        P4-2 / R-WK1: register the callback told about every submitted job whose completion the
        runner drops instead of delivering (suppressed, cancelled, fenced, or evicted before its
        claim), so the owner of the job's goal can release it. Called at most once per job, and
        never after `close()`: the next start releases every reloaded `awaiting_worker` goal.
        """
        self._drop_listener = listener

    def _report_dropped(self, job: SubmittedWorkerJob | None) -> None:
        if job is None or self._closed or self._drop_listener is None:
            return
        if job.job_id in self._reported_drops:
            return
        self._reported_drops[job.job_id] = None
        while len(self._reported_drops) > _MAX_REPORTED_DROPS:
            self._reported_drops.popitem(last=False)
        try:
            self._drop_listener(job)
        except Exception:
            logger.exception("WorkerRunner drop listener failed for job %s", job.job_id)

    def _evict_unclaimed(self, job_id: UUID) -> None:
        """Evict a job's registrations; report it dropped unless it is still running (the
        running job reports itself when its suppressed completion is not published)."""
        submitted = self._submitted_jobs.pop(job_id, None)
        self._completed_records.pop(job_id, None)
        handle = self._active_handles.get(job_id)
        if handle is None or handle.task.done():
            self._report_dropped(submitted)

    def _check_fenced(self, ids: Sequence[str]) -> bool:
        if self._is_fenced is None:
            return False
        clean_ids = [i for i in ids if i]
        if not clean_ids:
            return False
        try:
            return bool(self._is_fenced(clean_ids))
        except Exception:
            logger.exception("WorkerRunner is_fenced callback failed; failing closed as fenced")
            return True

    def submit_job(
        self,
        job_spec: WorkerJobSpec,
        *,
        goal_id: UUID,
        goal_version: int,
        stream_id: str,
        audience_revision: int,
        handoff_label: InformationLabel,
        owner_person_id: str | None = None,
        trace_id: UUID | None = None,
    ) -> WorkerJobHandle:
        """Validate handoff contract and schedule an isolated async worker job on Slot 2."""
        if self._closed:
            raise RuntimeError("WorkerRunner is closed and cannot accept new jobs.")
        worker = self._workers.get(job_spec.worker)
        if worker is None:
            raise ValueError(f"No worker registered for worker={job_spec.worker!r}")
        if goal_version < 1:
            raise ValueError(f"goal_version must be >= 1, got {goal_version}")
        if audience_revision < 1:
            raise ValueError(f"audience_revision must be >= 1, got {audience_revision}")
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise ValueError("stream_id must be a non-empty string")

        validated_label = validate_handoff_label(handoff_label)
        # Re-validate worker toolset isolation fail-closed before every submission.
        validate_worker_toolset(worker.worker_name, worker.toolset)

        job_id = uuid4()
        resolved_trace_id = trace_id if trace_id is not None else uuid4()
        abort_event = asyncio.Event()

        async def _execute_job() -> WorkerExecutionRecord:
            t_start = time.perf_counter()
            try:
                pre_fence_ids = [str(job_id), str(goal_id), *validated_label.source_ids]
                if job_id in self._suppressed_job_ids or self._check_fenced(pre_fence_ids):
                    self._suppressed_job_ids.add(job_id)
                    abort_event.set()
                    out_label = worker.derive_output_label(validated_label)
                    result = WorkerResult(
                        job_id=job_id,
                        goal_id=goal_id,
                        goal_version=goal_version,
                        worker=job_spec.worker,
                        status="cancelled",
                        provenance=out_label.provenance,
                        summary="Worker job cancelled or fenced before execution.",
                        structured_data={},
                        verbatim_block=None,
                        latency_ms=max(int((time.perf_counter() - t_start) * 1000.0), 0),
                        error="cancelled_or_fenced",
                    )
                else:
                    try:
                        result, out_label = await worker.run(
                            job_id=job_id,
                            job_spec=job_spec,
                            goal_id=goal_id,
                            goal_version=goal_version,
                            handoff_label=validated_label,
                            inference_queue=self._inference_queue,
                            abort_event=abort_event,
                            is_fenced=self._check_fenced,
                            stream_id=stream_id,
                            audience_revision=audience_revision,
                        )
                    except asyncio.CancelledError:
                        self._suppressed_job_ids.add(job_id)
                        self._submitted_jobs.pop(job_id, None)
                        self._completed_records.pop(job_id, None)
                        abort_event.set()
                        raise
                    except Exception as exc:
                        logger.exception(
                            "Unhandled error in worker '%s' job %s",
                            job_spec.worker,
                            job_id,
                        )
                        out_label = worker.derive_output_label(validated_label)
                        result = WorkerResult(
                            job_id=job_id,
                            goal_id=goal_id,
                            goal_version=goal_version,
                            worker=job_spec.worker,
                            status="failed",
                            provenance=out_label.provenance,
                            summary="Worker failed with an internal error.",
                            structured_data={},
                            verbatim_block=None,
                            latency_ms=max(int((time.perf_counter() - t_start) * 1000.0), 0),
                            error=f"{type(exc).__name__}: {exc}",
                        )

                # Enforce monotonic label algebra at runner boundary as final defense-in-depth.
                out_label = combine_labels([validated_label, out_label], retention_class="derived")
                if job_spec.worker == "research":
                    raw_days = getattr(worker, "untrusted_retention_days", 1)
                    untrusted_days = (
                        raw_days
                        if (
                            not isinstance(raw_days, bool)
                            and isinstance(raw_days, int)
                            and 1 <= raw_days <= 7
                        )
                        else 1
                    )
                    untrusted_floor = InformationLabel(
                        visibility_constraints=("public",),
                        capture_policy=CapturePolicy.NORMAL,
                        provenance="external_untrusted",
                        context_tainted=True,
                        retention_class="derived",
                        content_expires_at=utc_now() + timedelta(days=untrusted_days),
                        source_ids=(),
                    )
                    out_label = combine_labels(
                        [out_label, untrusted_floor], retention_class="derived"
                    )
                    if result.provenance != "external_untrusted":
                        result = result.model_copy(update={"provenance": "external_untrusted"})

                record = WorkerExecutionRecord(
                    result=result,
                    label=out_label,
                    stream_id=stream_id,
                    audience_revision=audience_revision,
                    owner_person_id=owner_person_id,
                    trace_id=resolved_trace_id,
                )

                # Check explicit cancel/fence suppression right before publishing.
                self._active_handles.pop(job_id, None)
                fence_ids = [str(job_id), str(goal_id), *out_label.source_ids]
                should_publish = (
                    not self._closed
                    and job_id not in self._suppressed_job_ids
                    and job_id in self._submitted_jobs
                    and not self._check_fenced(fence_ids)
                )
                if should_publish:
                    self._completed_records[job_id] = record
                    event = InternalEvent(
                        cause="worker_completed",
                        goal_id=goal_id,
                        goal_version=goal_version,
                        stream_id=stream_id,
                        priority="high",
                        rate_limit_key=f"worker:{job_id}",
                        payload={
                            "job_id": str(result.job_id),
                            "worker": result.worker,
                            "status": result.status,
                            "provenance": result.provenance,
                            "context_tainted": out_label.context_tainted,
                            "summary": result.summary,
                            "structured_data": dict(result.structured_data),
                            "verbatim_block": result.verbatim_block,
                            "latency_ms": result.latency_ms,
                            "error": result.error,
                            "label": out_label.model_dump(mode="json"),
                            "audience_revision": audience_revision,
                            "owner_person_id": owner_person_id,
                            "trace_id": str(resolved_trace_id),
                        },
                        created_at=utc_now(),
                    )
                    await self._bus.publish_internal(event)
                else:
                    self._submitted_jobs.pop(job_id, None)
                    self._completed_records.pop(job_id, None)
                    self._report_dropped(submitted)

                return record
            finally:
                self._active_handles.pop(job_id, None)
                self._running_tasks.pop(job_id, None)
                self._suppressed_job_ids.discard(job_id)

        submitted = SubmittedWorkerJob(
            job_id=job_id,
            goal_id=goal_id,
            goal_version=goal_version,
            worker=job_spec.worker,
            stream_id=stream_id,
            audience_revision=audience_revision,
            handoff_label=validated_label,
            owner_person_id=owner_person_id,
            trace_id=resolved_trace_id,
        )
        task: asyncio.Task[WorkerExecutionRecord] = asyncio.create_task(
            _execute_job(),
            name=f"worker-{job_spec.worker}-{job_id.hex[:8]}",
        )
        handle = WorkerJobHandle(
            job_id=job_id,
            goal_id=goal_id,
            goal_version=goal_version,
            worker=job_spec.worker,
            stream_id=stream_id,
            audience_revision=audience_revision,
            handoff_label=validated_label,
            owner_person_id=owner_person_id,
            trace_id=resolved_trace_id,
            abort_event=abort_event,
            task=task,
        )
        self._submitted_jobs[job_id] = submitted
        self._active_handles[job_id] = handle
        self._running_tasks[job_id] = task
        return handle

    def claim_completed_job(
        self,
        job_id: UUID,
        *,
        goal_id: UUID,
        goal_version: int,
        stream_id: str,
        worker: str | None = None,
    ) -> tuple[SubmittedWorkerJob, WorkerExecutionRecord] | None:
        """
        Atomically claim and consume an authoritative completed `(SubmittedWorkerJob,
        WorkerExecutionRecord)` pair produced by `WorkerRunner` (Contract C10.2 / L1-P2).

        Returns `(submitted, record)` strictly after worker completion (`job_id not in
        _active_handles` and present in both `_submitted_jobs` and `_completed_records`) on exact
        binding match, popping both registries and adding `job_id` to `_consumed_job_ids`.

        Fails closed (`None`) without consuming/evicting legitimate entries if closed, invalid
        argument types, already consumed/suppressed, still in-flight, missing records, or
        mismatched on any binding field. If the matched job is privacy-fenced (including
        `record.label.source_ids`), evicts both registries and returns `None`.
        """
        if self._closed:
            return None
        if not isinstance(job_id, UUID) or not isinstance(goal_id, UUID):
            return None
        if isinstance(goal_version, bool) or not isinstance(goal_version, int) or goal_version < 1:
            return None
        if not isinstance(stream_id, str) or not stream_id.strip():
            return None
        if worker is not None and not isinstance(worker, str):
            return None
        if job_id in self._consumed_job_ids or job_id in self._suppressed_job_ids:
            return None
        if job_id in self._active_handles:
            return None

        submitted = self._submitted_jobs.get(job_id)
        record = self._completed_records.get(job_id)
        if submitted is None or record is None:
            return None
        if (
            submitted.goal_id != goal_id
            or submitted.goal_version != goal_version
            or submitted.stream_id != stream_id
        ):
            return None
        if worker is not None and submitted.worker != worker:
            return None
        if (
            record.result.job_id != submitted.job_id
            or record.result.goal_id != submitted.goal_id
            or record.result.goal_version != submitted.goal_version
            or record.result.worker != submitted.worker
            or record.stream_id != submitted.stream_id
        ):
            return None

        fence_ids = [
            str(submitted.job_id),
            str(submitted.goal_id),
            *submitted.handoff_label.source_ids,
            *record.label.source_ids,
        ]
        if self._check_fenced(fence_ids):
            self._evict_unclaimed(job_id)
            return None

        claimed_submitted = self._submitted_jobs.pop(job_id, None)
        claimed_record = self._completed_records.pop(job_id, None)
        if claimed_submitted is None or claimed_record is None:
            return None
        self._consumed_job_ids.add(job_id)
        return claimed_submitted, claimed_record

    def claim_submitted_job(
        self,
        job_id: UUID,
        *,
        goal_id: UUID,
        goal_version: int,
        stream_id: str,
        worker: str | None = None,
    ) -> SubmittedWorkerJob | None:
        """
        Atomically claim and consume an authoritative `SubmittedWorkerJob` created via
        `submit_job(...)` after worker completion (Contracts C9.2 & C10.2).

        Delegates to `claim_completed_job(...)` and returns `pair[0]` on exact match, or `None`
        fail-closed if closed, unknown, still in-flight, already consumed, suppressed/fenced, or
        mismatched on any binding field.
        """
        pair = self.claim_completed_job(
            job_id,
            goal_id=goal_id,
            goal_version=goal_version,
            stream_id=stream_id,
            worker=worker,
        )
        return pair[0] if pair is not None else None

    async def cancel_job(self, job_id: UUID, *, await_release: bool = True) -> bool:
        """
        Cooperatively cancel one active job via `abort_event` so `InferenceQueue` awaits
        server-confirmed Slot 2 release without quarantining the slot.
        Suppresses `worker_completed` emission and evicts the job from `_submitted_jobs`
        and `_completed_records`.
        """
        self._evict_unclaimed(job_id)
        handle = self._active_handles.get(job_id)
        if handle is None or handle.task.done():
            return False
        self._suppressed_job_ids.add(job_id)
        handle.abort_event.set()
        if await_release:
            try:
                await handle.task
            except asyncio.CancelledError:
                pass
        return True

    async def cancel_goal_jobs(self, goal_id: UUID, *, await_release: bool = True) -> int:
        """
        Cooperatively cancel all active jobs belonging to `goal_id`, suppressing their
        `worker_completed` events, evicting all `_submitted_jobs` and `_completed_records`
        for `goal_id`, and optionally awaiting server-confirmed Slot 2 release.
        """
        for jid, sub in list(self._submitted_jobs.items()):
            if sub.goal_id == goal_id:
                self._evict_unclaimed(jid)
        for jid, rec in list(self._completed_records.items()):
            if rec.result.goal_id == goal_id:
                self._completed_records.pop(jid, None)
        targets = [
            handle
            for handle in list(self._active_handles.values())
            if handle.goal_id == goal_id and not handle.task.done()
        ]
        if not targets:
            return 0
        for handle in targets:
            self._suppressed_job_ids.add(handle.job_id)
            self._submitted_jobs.pop(handle.job_id, None)
            self._completed_records.pop(handle.job_id, None)
            handle.abort_event.set()
        if await_release:
            results = await asyncio.gather(*(h.task for h in targets), return_exceptions=True)
            for item in results:
                if isinstance(item, BaseException) and not isinstance(item, asyncio.CancelledError):
                    raise item
        return len(targets)

    def signal_fenced_jobs(self, fenced_ids: Collection[str]) -> int:
        """
        Immediately signal abort, suppress `worker_completed`, and evict `_submitted_jobs`
        and `_completed_records` for any jobs whose `job_id`, `goal_id`,
        `handoff_label.source_ids`, or `record.label.source_ids` intersect `fenced_ids`.
        """
        fenced_set = {fid for fid in fenced_ids if fid}
        if not fenced_set:
            return 0
        for jid, sub in list(self._submitted_jobs.items()):
            rec = self._completed_records.get(jid)
            sub_candidates = {
                str(sub.job_id),
                str(sub.goal_id),
                *sub.handoff_label.source_ids,
            }
            if rec is not None:
                sub_candidates.update(rec.label.source_ids)
            if sub_candidates & fenced_set:
                self._evict_unclaimed(jid)
        for jid, rec in list(self._completed_records.items()):
            rec_candidates = {
                str(rec.result.job_id),
                str(rec.result.goal_id),
                *rec.label.source_ids,
            }
            if rec_candidates & fenced_set:
                self._evict_unclaimed(jid)
        signalled = 0
        for handle in list(self._active_handles.values()):
            if handle.task.done():
                continue
            candidates = {
                str(handle.job_id),
                str(handle.goal_id),
                *handle.handoff_label.source_ids,
            }
            if candidates & fenced_set:
                already_suppressed = (
                    handle.job_id in self._suppressed_job_ids and handle.abort_event.is_set()
                )
                self._suppressed_job_ids.add(handle.job_id)
                self._submitted_jobs.pop(handle.job_id, None)
                self._completed_records.pop(handle.job_id, None)
                handle.abort_event.set()
                if not already_suppressed:
                    signalled += 1
        return signalled

    def active_job_ids(self, *, goal_id: UUID | None = None) -> tuple[UUID, ...]:
        """Return active job UUIDs (optionally filtered to one `goal_id`)."""
        return tuple(
            handle.job_id
            for handle in self._active_handles.values()
            if not handle.task.done() and (goal_id is None or handle.goal_id == goal_id)
        )

    def active_jobs_for_goal(self, goal_id: UUID) -> tuple[UUID, ...]:
        """Return active job UUIDs belonging to `goal_id`."""
        return self.active_job_ids(goal_id=goal_id)

    async def wait_idle(self) -> None:
        """Wait until all currently running (and transitively spawned) worker tasks complete."""
        while self._running_tasks:
            tasks = list(self._running_tasks.values())
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for item in results:
                if isinstance(item, BaseException) and not isinstance(item, asyncio.CancelledError):
                    raise item

    async def close(self) -> None:
        """Cooperatively abort all active worker jobs, evict submitted/completed jobs, and await Slot 2 release."""
        self._closed = True
        self._submitted_jobs.clear()
        self._completed_records.clear()
        self._reported_drops.clear()
        handles = list(self._active_handles.values())
        for handle in handles:
            self._suppressed_job_ids.add(handle.job_id)
            handle.abort_event.set()
        await self.wait_idle()
        self._submitted_jobs.clear()
        self._completed_records.clear()
        self._reported_drops.clear()
