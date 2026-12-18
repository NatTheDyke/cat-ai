"""
Incremental stream-safe JSON extractor for ExecutiveLLMOutput (ARCHITECTURE.md v2.2 §5.3 & §9).

Guarantees that NOT A SINGLE CHARACTER of `streamable_reply` is emitted until `stance`
has been completely parsed and verified to be a tool-free streamable stance.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

STREAMABLE_STANCES: frozenset[str] = frozenset(
    {"respond", "clarify", "ack_and_work", "ask_confirm"}
)

_STANCE_RE = re.compile(r'"stance"\s*:\s*"([^"]+)"')
_REPLY_KEY_RE = re.compile(r'"streamable_reply"\s*:\s*')


class SafeReplyStreamer:
    """
    Feed raw JSON text chunks as SSE deltas arrive from llama-server.
    Yields decoded text deltas for `streamable_reply` ONLY when `stance` is streamable.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._stance: str | None = None
        self._blocked = False
        self._reply_started = False
        self._reply_finished = False
        self._scan_pos = 0
        self._escape_pending = False
        self._unicode_buf: str | None = None
        self._pending_high_surrogate: int | None = None

    @property
    def stance(self) -> str | None:
        return self._stance

    @property
    def blocked(self) -> bool:
        return self._blocked

    @property
    def finished(self) -> bool:
        return self._reply_finished

    def feed(self, chunk: str) -> str:
        """Accept a new raw JSON chunk and return any safe newly-decoded reply text."""
        if not chunk:
            return ""
        self._buf += chunk
        if self._blocked or self._reply_finished:
            return ""

        # Step 1: Resolve `stance` completely before allowing any emission.
        if self._stance is None:
            match = _STANCE_RE.search(self._buf)
            if match is None:
                return ""
            self._stance = match.group(1)
            if self._stance not in STREAMABLE_STANCES:
                self._blocked = True
                return ""

        # Step 2: Locate `"streamable_reply": ` and verify it begins a string (not null).
        if not self._reply_started:
            key_match = _REPLY_KEY_RE.search(self._buf)
            if key_match is None:
                return ""
            val_pos = key_match.end()
            if val_pos >= len(self._buf):
                return ""
            first_char = self._buf[val_pos]
            if first_char == "n":  # null
                self._reply_finished = True
                return ""
            if first_char != '"':
                return ""
            self._reply_started = True
            self._scan_pos = val_pos + 1

        # Step 3: Incrementally decode JSON string escapes (including UTF-16 surrogate pairs).
        out: list[str] = []
        n = len(self._buf)
        i = self._scan_pos
        while i < n:
            ch = self._buf[i]
            i += 1
            if self._unicode_buf is not None:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    raw_hex = self._unicode_buf
                    self._unicode_buf = None
                    try:
                        code = int(raw_hex, 16)
                    except ValueError:
                        if self._pending_high_surrogate is not None:
                            out.append("\ufffd")
                            self._pending_high_surrogate = None
                        out.append("\ufffd")
                        continue
                    if self._pending_high_surrogate is not None:
                        if 0xDC00 <= code <= 0xDFFF:
                            cp = (
                                0x10000
                                + ((self._pending_high_surrogate - 0xD800) << 10)
                                + (code - 0xDC00)
                            )
                            out.append(chr(cp))
                            self._pending_high_surrogate = None
                        else:
                            # Unpaired high surrogate followed by non-low -> replacement char
                            out.append("\ufffd")
                            self._pending_high_surrogate = None
                            if 0xD800 <= code <= 0xDBFF:
                                self._pending_high_surrogate = code
                            else:
                                out.append(chr(code))
                    elif 0xD800 <= code <= 0xDBFF:
                        self._pending_high_surrogate = code
                    elif 0xDC00 <= code <= 0xDFFF:
                        out.append("\ufffd")
                    else:
                        out.append(chr(code))
                continue

            if self._escape_pending:
                self._escape_pending = False
                if ch == "u":
                    self._unicode_buf = ""
                    continue
                if self._pending_high_surrogate is not None:
                    out.append("\ufffd")
                    self._pending_high_surrogate = None
                if ch == "n":
                    out.append("\n")
                elif ch == "r":
                    out.append("\r")
                elif ch == "t":
                    out.append("\t")
                elif ch in ('"', "\\", "/"):
                    out.append(ch)
                elif ch == "b":
                    out.append("\b")
                elif ch == "f":
                    out.append("\f")
                else:
                    out.append(ch)
                continue

            if ch == "\\":
                self._escape_pending = True
            elif ch == '"':
                if self._pending_high_surrogate is not None:
                    out.append("\ufffd")
                    self._pending_high_surrogate = None
                self._reply_finished = True
                break
            else:
                if self._pending_high_surrogate is not None:
                    out.append("\ufffd")
                    self._pending_high_surrogate = None
                out.append(ch)

        self._scan_pos = i
        return "".join(out)

    @classmethod
    def collect_chunks(cls, chunks: Iterable[str]) -> tuple[str | None, str]:
        """Convenience helper for tests: feed an iterable of chunks and return (stance, text)."""
        streamer = cls()
        emitted = [streamer.feed(c) for c in chunks]
        return streamer.stance, "".join(emitted)
