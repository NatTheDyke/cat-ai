"""
Isolated async CodingWorker (ARCHITECTURE.md v2.3 §4.2, §6.3, §7.2, §9; Phase 2 Contracts C4 & C10.2).

Security & Fidelity Invariants:
- Mounted ONLY with a read-only `dev_tools` `WorkerToolset` (never `home`, `personal`,
  or `web_research`).
- Preserves `WorkerResult.verbatim_block` character-for-character verbatim from
  `CodingWorkerLLMOutput.verbatim_block` (zero stripping, paraphrasing, or truncation).
- Propagates handoff `InformationLabel` via `combine_labels([handoff_label], retention_class="derived")`
  without laundering taint or relaxing `visibility_constraints`, `capture_policy`,
  `content_expires_at`, or `source_ids`.
- When untrusted tool data is observed (`saw_untrusted_tool_data=True`), dynamically stamps
  `provenance="external_untrusted"`, `context_tainted=True`, and a bounded Decision 1 untrusted
  retention ceiling (`content_expires_at = (now or utc_now()) + timedelta(days=untrusted_retention_days)`)
  while preserving tighter `handoff_label.content_expires_at`.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from cat_ai.config import RoleModelConfig, ServerLaunchConfig
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.security.context_assembler import combine_labels
from cat_ai.workers.base import (
    BaseWorker,
    CodingWorkerLLMOutput,
    WorkerToolset,
)


def _validate_untrusted_retention_days(untrusted_retention_days: int) -> int:
    if (
        isinstance(untrusted_retention_days, bool)
        or not isinstance(untrusted_retention_days, int)
        or not (1 <= untrusted_retention_days <= 7)
    ):
        raise ValueError(
            f"untrusted_retention_days must be an int in [1, 7], got {untrusted_retention_days!r}"
        )
    return untrusted_retention_days


def _build_untrusted_tool_floor(
    *,
    now: datetime | None = None,
    untrusted_retention_days: int = 1,
) -> InformationLabel:
    """Build dynamic untrusted tool label floor with bounded Decision 1 expiry (C10.2)."""
    days = _validate_untrusted_retention_days(untrusted_retention_days)
    if now is None:
        ts = utc_now()
    else:
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        ts = now.astimezone(UTC)
    return InformationLabel(
        visibility_constraints=("public",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=ts + timedelta(days=days),
        source_ids=(),
    )


class CodingWorker(BaseWorker):
    """Quarantined read-only coding/technical worker on Slot 2 with verbatim code channel."""

    def __init__(
        self,
        *,
        client: LlamaServerClient,
        role_config: RoleModelConfig,
        toolset: WorkerToolset,
        server_config: ServerLaunchConfig | None = None,
        max_tool_rounds: int = 3,
        untrusted_retention_days: int = 1,
    ) -> None:
        self._untrusted_retention_days = _validate_untrusted_retention_days(
            untrusted_retention_days
        )
        super().__init__(
            worker_name="coding",
            client=client,
            role_config=role_config,
            toolset=toolset,
            output_model=CodingWorkerLLMOutput,
            schema_name="coding_worker_output",
            server_config=server_config,
            max_tool_rounds=max_tool_rounds,
        )

    @property
    def untrusted_retention_days(self) -> int:
        return self._untrusted_retention_days

    def _build_system_prompt(self) -> str:
        tool_block = self._format_tool_specs_block()
        return (
            "You are an isolated, read-only technical and coding worker for `cat-ai`.\n"
            "STRICT RULES:\n"
            "1. Output ONLY valid JSON matching CodingWorkerLLMOutput "
            "(action='call_tools' or 'finish', tool_calls, summary, structured_data, verbatim_block).\n"
            "2. You have ZERO access to home devices, personal reminders, private memory, "
            "or filesystem writes/shell execution.\n"
            "3. Place exact code snippets, diffs, commands, or stack traces in `verbatim_block` "
            "so they are forwarded character-for-character verbatim without paraphrasing.\n"
            "4. Keep `summary` concise and strictly grounded in read-only files you inspected.\n\n"
            f"{tool_block}"
        )

    def derive_output_label(
        self,
        handoff_label: InformationLabel,
        *,
        saw_untrusted_tool_data: bool = False,
        now: datetime | None = None,
    ) -> InformationLabel:
        """
        Propagate `handoff_label` monotonically via `combine_labels` (C4.2 & C10.2).
        Never launders taint or relaxes visibility, capture_policy, expiry, or source_ids.
        When `saw_untrusted_tool_data=True`, stamps dynamic Decision 1 untrusted expiry
        (`(now or utc_now()) + timedelta(days=untrusted_retention_days)`).
        """
        if now is not None and (now.tzinfo is None or now.utcoffset() is None):
            raise ValueError("now must be a timezone-aware datetime")
        labels = [handoff_label]
        if saw_untrusted_tool_data:
            labels.append(
                _build_untrusted_tool_floor(
                    now=now,
                    untrusted_retention_days=self._untrusted_retention_days,
                )
            )
        return combine_labels(labels, retention_class="derived")
