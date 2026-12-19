"""
Isolated `web_research` worker sandbox MCP toolset (ARCHITECTURE.md v2.3 §6.3, §9, §12).

Strictly quarantined for the async `research` worker (`id_slot=2`):
- Zero imports or references to `personal`, `virtual_home`, `MCPRegistry`, or `SqliteCognitiveStore`.
- Offline fixture-backed registry enabled by default (`allow_live_network=False`).
- Pure-stdlib HTML readability stripping (`html.parser`) removing scripts, styles, noscript,
  comments, and markup while normalizing whitespace cleanly.
- Defense-in-depth SSRF validation (scheme, userinfo, control chars, forbidden hostnames,
  IPv4/IPv6/mapped/NAT64/6to4/Teredo/CGNAT/non-canonical IP literals, DNS validation on every
  manual redirect hop, and bounded <= 2 MiB download).
- Hard conservative token budgets (`2.8 chars/token`): per-page cap (`<= 2,000` default) and
  cumulative per-job ingestion cap (`<= 12,000` default).
- Every tool response is unconditionally tagged `provenance="external_untrusted"` and
  `context_tainted=True`.
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import re
import socket
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx
from httpcore._backends.auto import AutoBackend

from cat_ai.config import WorkerSandboxConfig

CHARS_PER_TOKEN: float = 2.8
MAX_RESPONSE_BYTES: int = 2 * 1024 * 1024
MAX_REDIRECT_HOPS: int = 5
MAX_URL_LENGTH: int = 4096
MAX_TITLE_CHARS: int = 256
MAX_SEARCH_LIMIT: int = 20
_SNIPPET_MAX_CHARS: int = 400

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})

_FORBIDDEN_EXACT_HOSTS: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
        "0.0.0.0",
        "broadcasthost",
    }
)

_FORBIDDEN_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".localhost.localdomain",
    ".local",
    ".internal",
    ".home.arpa",
)

_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_NET = ipaddress.IPv6Network("64:ff9b:1::/48")
_IPV4_TRANSLATED_NET = ipaddress.IPv6Network("::ffff:0:0:0/96")

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HORIZ_WS_RE = re.compile(r"[ \t\r\f\v]+")
_HEX_PART_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")
_DEC_OR_OCT_PART_RE = re.compile(r"^[0-9]+$")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

_SKIP_HTML_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "iframe",
        "object",
        "embed",
        "canvas",
    }
)

_BLOCK_HTML_TAGS: frozenset[str] = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
)

_ALLOWED_TEXT_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/xhtml+xml",
        "application/xml",
        "application/json",
    }
)

_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})


def estimate_tokens(text: str, *, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    """Conservatively estimate token count using `chars_per_token` (default 2.8)."""
    if isinstance(chars_per_token, bool) or not isinstance(chars_per_token, (int, float)):
        raise TypeError("chars_per_token must be a positive finite number")
    if not math.isfinite(chars_per_token) or chars_per_token <= 0.0:
        raise ValueError("chars_per_token must be a positive finite number")
    if not text:
        return 0
    exact_ratio = Decimal(len(text)) / Decimal(str(float(chars_per_token)))
    return max(1, math.ceil(exact_ratio))


def _truncate_to_token_budget(
    text: str,
    max_tokens: int,
    *,
    chars_per_token: float = CHARS_PER_TOKEN,
    snap_word_boundary: bool = True,
) -> tuple[str, bool]:
    """Truncate text so `estimate_tokens(result) <= max_tokens` holds unconditionally."""
    if max_tokens <= 0:
        return "", bool(text)
    if estimate_tokens(text, chars_per_token=chars_per_token) <= max_tokens:
        return text, False
    max_chars = math.floor(Decimal(max_tokens) * Decimal(str(float(chars_per_token))))
    while (
        max_chars > 0
        and estimate_tokens("x" * max_chars, chars_per_token=chars_per_token) > max_tokens
    ):
        max_chars -= 1
    if max_chars <= 0:
        return "", True
    if max_chars <= 3:
        return text[:max_chars], True
    slice_limit = max_chars - 3
    prefix = text[:slice_limit]
    if snap_word_boundary and slice_limit >= 64:
        # Snap cleanly to a nearby word boundary (at most 24 chars back)
        cut = prefix.rfind(" ")
        if cut >= slice_limit - 24:
            prefix = prefix[:cut]
    return prefix.rstrip() + "...", True


class _ReadabilityHTMLParser(HTMLParser):
    """Pure-stdlib HTML-to-readable-text extractor stripping executable/style/comment noise."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth: int = 0
        self._skip_stack: list[str] = []
        self._in_title: bool = False
        self._title_parts: list[str] = []
        self._body_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS:
            self._skip_depth += 1
            self._skip_stack.append(lower)
            return
        if self._skip_depth > 0:
            return
        if lower == "title":
            self._in_title = True
            return
        if lower in _BLOCK_HTML_TAGS:
            self._body_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if self._skip_depth > 0:
            return
        if lower in _BLOCK_HTML_TAGS:
            self._body_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS and self._skip_depth > 0:
            # Unwind to matching open skip tag if present
            if lower in self._skip_stack:
                while self._skip_stack:
                    popped = self._skip_stack.pop()
                    self._skip_depth -= 1
                    if popped == lower:
                        break
            return
        if self._skip_depth > 0:
            return
        if lower == "title":
            self._in_title = False
            return
        if lower in _BLOCK_HTML_TAGS:
            self._body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not data:
            return
        if self._in_title:
            self._title_parts.append(data)
        else:
            self._body_parts.append(data)

    def handle_comment(self, data: str) -> None:
        # Intentionally drop all HTML comments
        return

    def handle_decl(self, decl: str) -> None:
        # Drop DOCTYPE / SGML declarations
        return

    def handle_pi(self, data: str) -> None:
        # Drop XML/HTML processing instructions
        return

    @property
    def title(self) -> str:
        raw = "".join(self._title_parts)
        return _normalize_inline_ws(raw)[:MAX_TITLE_CHARS]

    @property
    def text(self) -> str:
        return _normalize_multiline_text("".join(self._body_parts))


def _normalize_inline_ws(text: str) -> str:
    return _HORIZ_WS_RE.sub(" ", text.replace("\n", " ")).strip()


def _normalize_multiline_text(text: str) -> str:
    lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        cleaned = _HORIZ_WS_RE.sub(" ", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def _strip_content_type_params(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def extract_readable_text(
    raw_content: str,
    *,
    content_type: str = "text/html",
) -> tuple[str, str]:
    """
    Extract `(title, plain_text)` from HTML or plain text using pure stdlib `html.parser`.

    Strips `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, `<iframe>`, HTML comments,
    and markup tags while normalizing whitespace cleanly.
    """
    if not raw_content:
        return "", ""
    mime = _strip_content_type_params(content_type or "text/html")
    if mime in ("text/plain", "application/json", "text/markdown"):
        return "", _normalize_multiline_text(raw_content)

    parser = _ReadabilityHTMLParser()
    parser.feed(raw_content)
    parser.close()
    return parser.title, parser.text


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> tuple[bool, str]:
    """Return `(True, 'ok')` iff `ip` is strictly globally routable and not SSRF-sensitive."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            ok, reason = _is_public_ip(ip.sixtofour)
            if not ok:
                return False, reason
            return False, "sixtofour_ip_blocked"
        if ip.teredo is not None:
            return False, "teredo_ip_blocked"
        if ip in _NAT64_WELL_KNOWN_NET:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            ok, reason = _is_public_ip(embedded_v4)
            if not ok:
                return False, reason
            return False, "nat64_ip_blocked"
        if ip in _NAT64_LOCAL_NET:
            return False, "nat64_local_ip_blocked"
        if ip in _IPV4_TRANSLATED_NET:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            ok, reason = _is_public_ip(embedded_v4)
            if not ok:
                return False, reason
            return False, "ipv4_translated_ip_blocked"
        if ip.is_loopback:
            return False, "loopback_ip_blocked"
        if ip.is_unspecified:
            return False, "unspecified_ip_blocked"
        if ip.is_link_local:
            return False, "link_local_ip_blocked"
        if ip.is_private:
            return False, "private_ip_blocked"
        if ip.is_multicast:
            return False, "multicast_ip_blocked"
        if ip.is_reserved:
            return False, "reserved_ip_blocked"
        if not ip.is_global:
            return False, "non_global_ip_blocked"
        return True, "ok"

    # IPv4Address checks
    if ip.is_loopback:
        return False, "loopback_ip_blocked"
    if ip.is_unspecified:
        return False, "unspecified_ip_blocked"
    if ip.is_link_local:
        return False, "link_local_ip_blocked"
    if ip in _CGNAT_NET:
        return False, "cgnat_ip_blocked"
    if ip.is_private:
        return False, "private_ip_blocked"
    if ip.is_multicast:
        return False, "multicast_ip_blocked"
    if ip.is_reserved:
        return False, "reserved_ip_blocked"
    if not ip.is_global:
        return False, "non_global_ip_blocked"
    return True, "ok"


def _looks_like_non_canonical_ipv4(host: str) -> bool:
    """
    Detect numeric/hex/octal/shortened BSD `inet_aton`-style IPv4 encodings
    (e.g. `2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`, `127.0.1`, `0x7f.0.0.1`).
    """
    if not host or ":" in host:
        return False
    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return False
    if any(not part for part in parts):
        return False
    all_numeric = True
    for part in parts:
        if _HEX_PART_RE.match(part) or _DEC_OR_OCT_PART_RE.match(part):
            continue
        all_numeric = False
        break
    return all_numeric


def _extract_normalized_host(url: str) -> tuple[str | None, int | None, str]:
    """Validate URL syntax/scheme/userinfo/control chars and return `(ascii_host, port, reason)`."""
    if not isinstance(url, str):
        return None, None, "invalid_url_type"
    if not url or len(url) > MAX_URL_LENGTH:
        return None, None, "invalid_url_length"
    if url != url.strip():
        return None, None, "control_or_whitespace_in_url"
    for ch in url:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or ch in (" ", "\t", "\r", "\n"):
            return None, None, "control_or_whitespace_in_url"

    try:
        parsed = urlsplit(url)
    except ValueError:
        return None, None, "malformed_url"

    if parsed.scheme not in _ALLOWED_SCHEMES:
        return None, None, "disallowed_scheme"

    if "\\" in parsed.netloc:
        return None, None, "backslash_in_authority"

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None, None, "userinfo_not_allowed"

    try:
        port = parsed.port
    except ValueError:
        return None, None, "invalid_port"
    if port is not None and not (1 <= port <= 65535):
        return None, None, "invalid_port"

    raw_host = parsed.hostname
    if not raw_host:
        return None, None, "missing_host"

    if "%" in raw_host:
        return None, None, "zone_id_not_allowed"

    # Normalize IDNA/fullwidth homoglyphs (e.g. 'ｌｏｃａｌｈｏｓｔ', '127。0。0。1')
    if ":" in raw_host:
        if not raw_host.isascii():
            return None, None, "invalid_hostname"
        ascii_host = raw_host.lower()
    else:
        try:
            ascii_host = raw_host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            return None, None, "invalid_hostname"

    # Reject empty labels (leading dot or consecutive dots)
    trimmed_host = ascii_host.rstrip(".")
    if not trimmed_host or trimmed_host.startswith(".") or ".." in trimmed_host:
        return None, None, "invalid_hostname"

    if any(c in trimmed_host for c in ("/", "\\", "?", "#", "@", "%", " ")):
        return None, None, "invalid_hostname"

    return trimmed_host, port, "ok"


def validate_public_url(url: str) -> tuple[bool, str]:
    """
    Synchronous SSRF & URL safety validator.

    Allows ONLY public `http`/`https` URLs without embedded credentials, control chars,
    forbidden local/internal hostnames, non-canonical numeric/hex/octal IPv4 encodings,
    or non-globally-routable IPv4/IPv6 literals.
    """
    host, _port, reason = _extract_normalized_host(url)
    if host is None:
        return False, reason

    if host in _FORBIDDEN_EXACT_HOSTS or host.endswith(_FORBIDDEN_HOST_SUFFIXES):
        return False, "forbidden_hostname"

    # Canonical IPv4 / IPv6 literal check first
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        return _is_public_ip(ip_obj)

    # A host containing ':' that failed IPv6 parsing (e.g. '[::ffff:0177.0.0.1]') is never valid
    if ":" in host:
        return False, "invalid_ipv6_literal"

    # Reject obfuscated numeric/hex/octal/shortened IPv4 encodings unconditionally
    if _looks_like_non_canonical_ipv4(host):
        return False, "non_canonical_ip_literal_blocked"

    # Reject single-label non-FQDN internal hostnames (e.g. 'intranet', 'redis')
    if "." not in host:
        return False, "single_label_hostname_blocked"

    # Enforce RFC 1123 hostname label syntax & reject all-numeric TLDs
    if len(host) > 253:
        return False, "invalid_hostname"
    labels = host.split(".")
    if any(not _DNS_LABEL_RE.match(label) for label in labels):
        return False, "invalid_hostname"
    if labels[-1].isdigit():
        return False, "numeric_tld_blocked"

    return True, "ok"


async def resolve_and_validate_public_url(
    url: str,
    *,
    dns_resolver: Callable[[str], Awaitable[list[str]]] | None = None,
) -> tuple[bool, str, tuple[str, ...]]:
    """
    Full async SSRF validation combining `validate_public_url` with DNS resolution
    verification across EVERY returned A/AAAA address, returning the validated public
    IP addresses for pinned-socket connection (zero DNS-rebinding TOCTOU).
    """
    ok, reason = validate_public_url(url)
    if not ok:
        return False, reason, ()

    host, port, _ = _extract_normalized_host(url)
    assert host is not None

    # Canonical IP literals were already validated by validate_public_url
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        ip_ok, ip_reason = _is_public_ip(ip_obj)
        if not ip_ok:
            return False, ip_reason, ()
        return True, "ok", (ip_obj.compressed,)

    try:
        if dns_resolver is not None:
            resolved_ips = list(await dns_resolver(host))
        else:
            loop = asyncio.get_running_loop()
            infos = await loop.getaddrinfo(
                host,
                port or (443 if url.lower().startswith("https://") else 80),
                type=socket.SOCK_STREAM,
            )
            resolved_ips = list(dict.fromkeys(str(info[4][0]) for info in infos))
    except (OSError, TimeoutError):
        return False, "dns_resolution_failed", ()

    if not resolved_ips:
        return False, "dns_no_records", ()

    validated_ips: list[str] = []
    seen: set[str] = set()
    for ip_str in resolved_ips:
        if not isinstance(ip_str, str) or "%" in ip_str:
            return False, "dns_invalid_ip", ()
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, "dns_invalid_ip", ()
        ip_ok, ip_reason = _is_public_ip(resolved_ip)
        if not ip_ok:
            return False, f"dns_{ip_reason}", ()
        canonical = resolved_ip.compressed
        if canonical not in seen:
            seen.add(canonical)
            validated_ips.append(canonical)

    if not validated_ips:
        return False, "dns_no_records", ()

    return True, "ok", tuple(validated_ips)


async def validate_public_url_with_dns(
    url: str,
    *,
    dns_resolver: Callable[[str], Awaitable[list[str]]] | None = None,
) -> tuple[bool, str]:
    """
    Full async SSRF validation combining `validate_public_url` with DNS resolution
    verification across EVERY returned A/AAAA address.
    """
    ok, reason, _ips = await resolve_and_validate_public_url(
        url,
        dns_resolver=dns_resolver,
    )
    return ok, reason


class _PinnedIPNetworkBackend(httpcore.AsyncNetworkBackend):
    """
    Fail-closed `httpcore.AsyncNetworkBackend` that connects TCP strictly to pre-validated
    public IP addresses while preserving the original `Host` header, TLS SNI, and TLS
    certificate hostname verification with zero second DNS lookup.
    """

    def __init__(
        self,
        pinned_hosts: Mapping[str, Sequence[str] | str] | None = None,
        *,
        inner_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self._inner: httpcore.AsyncNetworkBackend = (
            inner_backend if inner_backend is not None else AutoBackend()
        )
        self._pinned_hosts: dict[str, tuple[str, ...]] = {}
        if pinned_hosts:
            self.set_pins(pinned_hosts)

    @staticmethod
    def _normalize_host_key(host: str) -> str:
        cleaned = host.strip().lower()
        if cleaned.startswith("[") and cleaned.endswith("]"):
            cleaned = cleaned[1:-1]
        if ":" in cleaned:
            try:
                return ipaddress.ip_address(cleaned).compressed
            except ValueError:
                return cleaned
        try:
            cleaned = cleaned.encode("idna").decode("ascii").lower()
        except UnicodeError:
            pass
        return cleaned.rstrip(".")

    def pin_host(self, host: str, ips: Sequence[str] | str) -> None:
        key = self._normalize_host_key(host)
        ip_tuple = (ips,) if isinstance(ips, str) else tuple(ips)
        self._pinned_hosts[key] = ip_tuple

    def set_pins(self, pinned_hosts: Mapping[str, Sequence[str] | str]) -> None:
        self._pinned_hosts.clear()
        for host, ips in pinned_hosts.items():
            self.pin_host(host, ips)

    def clear_pins(self) -> None:
        self._pinned_hosts.clear()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        key = self._normalize_host_key(host)
        candidate_ips = self._pinned_hosts.get(key)
        if not candidate_ips:
            raise httpcore.ConnectError(
                f"SSRF fail-closed: unpinned host {host!r} cannot open TCP connection"
            )

        validated_ips: list[str] = []
        for raw_ip in candidate_ips:
            if not isinstance(raw_ip, str) or "%" in raw_ip:
                raise httpcore.ConnectError(
                    f"SSRF fail-closed: invalid pinned IP {raw_ip!r} for {host!r}"
                )
            try:
                ip_obj = ipaddress.ip_address(raw_ip)
            except ValueError as exc:
                raise httpcore.ConnectError(
                    f"SSRF fail-closed: malformed pinned IP {raw_ip!r} for {host!r}"
                ) from exc
            ip_ok, ip_reason = _is_public_ip(ip_obj)
            if not ip_ok:
                raise httpcore.ConnectError(
                    f"SSRF fail-closed: non-public pinned IP {raw_ip!r} ({ip_reason}) for {host!r}"
                )
            validated_ips.append(ip_obj.compressed)

        last_exc: Exception | None = None
        for target_ip in validated_ips:
            try:
                return await self._inner.connect_tcp(
                    host=target_ip,
                    port=port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout, OSError) as exc:
                last_exc = exc
                continue

        if last_exc is not None:
            if isinstance(last_exc, (httpcore.ConnectError, httpcore.ConnectTimeout)):
                raise last_exc
            raise httpcore.ConnectError(str(last_exc)) from last_exc
        raise httpcore.ConnectError(
            f"SSRF fail-closed: no connectable pinned public IPs for {host!r}"
        )

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        del path, timeout, socket_options
        raise httpcore.ConnectError("SSRF fail-closed: unix domain sockets are disabled")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _PinnedIPAsyncTransport(httpx.AsyncHTTPTransport):
    """`httpx.AsyncHTTPTransport` backed by a pinned-IP `httpcore.AsyncConnectionPool`."""

    def __init__(self, *, pinned_backend: _PinnedIPNetworkBackend) -> None:
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(verify=True, trust_env=False),
            network_backend=pinned_backend,
            max_keepalive_connections=0,
        )


@dataclass(frozen=True)
class _FixturePage:
    url: str
    title: str
    plain_text: str
    content_type: str


def _is_supported_content_type(content_type: str) -> bool:
    mime = _strip_content_type_params(content_type)
    if not mime:
        return True
    if mime.startswith("text/"):
        return True
    return mime in _ALLOWED_TEXT_CONTENT_TYPES


class ReadabilityFetchToolset:
    """
    Isolated `web_research` sandbox toolset for the async `research` worker (`id_slot=2`).

    Matches the structural `WorkerToolset` protocol (`toolset_name`, `tool_specs()`, `invoke(...)`).
    """

    toolset = "web_research"

    def __init__(
        self,
        *,
        sandbox_config: WorkerSandboxConfig | None = None,
        fixtures: dict[str, str | dict[str, Any]] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        dns_resolver: Callable[[str], Awaitable[list[str]]] | None = None,
    ) -> None:
        self._config = sandbox_config or WorkerSandboxConfig()
        self._http_transport = http_transport
        self._dns_resolver = dns_resolver
        self._fixtures: dict[str, _FixturePage] = {}
        self._job_tokens_used: dict[str, int] = {}

        if fixtures:
            for url, entry in fixtures.items():
                if isinstance(entry, str):
                    self.register_fixture(url, entry)
                elif isinstance(entry, dict):
                    raw_content = entry.get("content", entry.get("html", entry.get("text", "")))
                    title = entry.get("title")
                    content_type = str(entry.get("content_type", "text/html"))
                    self.register_fixture(
                        url,
                        str(raw_content),
                        title=str(title) if title is not None else None,
                        content_type=content_type,
                    )
                else:
                    raise TypeError(
                        f"Fixture entry for {url!r} must be str or dict, got {type(entry).__name__}"
                    )

    @property
    def toolset_name(self) -> str:
        return self.toolset

    def register_fixture(
        self,
        url: str,
        content: str,
        *,
        title: str | None = None,
        content_type: str = "text/html",
    ) -> None:
        """Register an offline fixture page for deterministic testing & offline research."""
        key = url.strip()
        extracted_title, plain_text = extract_readable_text(content, content_type=content_type)
        final_title = (
            _normalize_inline_ws(title)[:MAX_TITLE_CHARS]
            if title is not None
            else extracted_title
        )
        self._fixtures[key] = _FixturePage(
            url=key,
            title=final_title,
            plain_text=plain_text,
            content_type=content_type,
        )

    def clear_fixtures(self) -> None:
        """Remove all registered offline fixtures."""
        self._fixtures.clear()

    def reset_job_budget(self, job_id: str) -> None:
        """Clear cumulative ingestion token accounting for `job_id`."""
        self._job_tokens_used.pop(job_id, None)

    def job_tokens_consumed(self, job_id: str | None = None) -> int:
        """Return cumulative ingestion tokens consumed so far for `job_id`."""
        return self._job_tokens_used.get(self._budget_key(job_id), 0)

    @staticmethod
    def _budget_key(job_id: str | None) -> str:
        return job_id if job_id else "__default__"

    @staticmethod
    def _tag_untrusted(payload: dict[str, Any]) -> dict[str, Any]:
        tagged = dict(payload)
        tagged["provenance"] = "external_untrusted"
        tagged["context_tainted"] = True
        return tagged

    def tool_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "toolset": self.toolset,
                "tool_name": "web_research.fetch_page",
                "description": (
                    "Fetch and readability-strip a public web page with strict SSRF checks, "
                    "per-page token caps, and cumulative job ingestion budgets."
                ),
                "args": {
                    "url": "Public http(s) URL to fetch",
                },
                "read_only": True,
            },
            {
                "toolset": self.toolset,
                "tool_name": "web_research.search_fixtures",
                "description": (
                    "Search registered offline web research fixtures by keyword overlap "
                    "under cumulative job ingestion budgets."
                ),
                "args": {
                    "query": "Keywords to search across registered offline fixtures",
                    "limit": "Optional integer max results (default 5, max 20)",
                },
                "read_only": True,
            },
        ]

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        if tool_name == "web_research.fetch_page":
            return await self._fetch_page(arguments, job_id=job_id)
        if tool_name == "web_research.search_fixtures":
            return self._search_fixtures(arguments, job_id=job_id)
        raise ValueError(f"Unknown web_research tool: {tool_name}")

    async def _fetch_page(
        self,
        arguments: dict[str, Any],
        *,
        job_id: str | None,
    ) -> dict[str, Any]:
        raw_url = arguments.get("url")
        if not isinstance(raw_url, str) or not raw_url:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "invalid_url:missing_or_non_string",
                    "url": "",
                }
            )

        # SSRF validation ALWAYS runs BEFORE fixture lookup or live network calls
        url_ok, url_reason = validate_public_url(raw_url)
        if not url_ok:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": f"ssrf_blocked:{url_reason}",
                    "url": raw_url,
                }
            )

        budget_key = self._budget_key(job_id)
        used = self._job_tokens_used.get(budget_key, 0)
        remaining = self._config.research_max_ingestion_tokens - used
        if remaining <= 0:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "ingestion_budget_exceeded",
                    "url": raw_url,
                    "tokens_used": used,
                    "tokens_remaining": 0,
                    "max_ingestion_tokens": self._config.research_max_ingestion_tokens,
                }
            )

        # 1. Fixture lookup (offline-first)
        fixture = self._fixtures.get(raw_url)
        if fixture is not None:
            return self._finalize_page_result(
                url=fixture.url,
                title=fixture.title,
                plain_text=fixture.plain_text,
                source="fixture",
                budget_key=budget_key,
                download_truncated=False,
            )

        # 2. Fail closed when live network is disabled
        if not self._config.allow_live_network:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "live_network_disabled",
                    "url": raw_url,
                    "tokens_used": used,
                    "tokens_remaining": remaining,
                }
            )

        # 3. Guarded live fetch with DNS recheck on every manual redirect hop
        return await self._fetch_live_page(raw_url, budget_key=budget_key)

    async def _fetch_live_page(
        self,
        initial_url: str,
        *,
        budget_key: str,
    ) -> dict[str, Any]:
        current_url = initial_url
        headers = {
            "User-Agent": "cat-ai-research-sandbox/1.0",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
        }
        timeout = httpx.Timeout(self._config.research_request_timeout_sec)

        pinned_backend: _PinnedIPNetworkBackend | None = None
        if self._http_transport is None:
            pinned_backend = _PinnedIPNetworkBackend()
            transport: httpx.AsyncBaseTransport = _PinnedIPAsyncTransport(
                pinned_backend=pinned_backend,
            )
        else:
            transport = self._http_transport

        async with httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            max_redirects=0,
            timeout=timeout,
            trust_env=False,
        ) as client:
            for hop in range(MAX_REDIRECT_HOPS + 1):
                ok, reason, pinned_ips = await resolve_and_validate_public_url(
                    current_url,
                    dns_resolver=self._dns_resolver,
                )
                if not ok or not pinned_ips:
                    return self._tag_untrusted(
                        {
                            "ok": False,
                            "error": f"ssrf_blocked:{reason}",
                            "url": current_url,
                        }
                    )

                host, _port, host_reason = _extract_normalized_host(current_url)
                if host is None:
                    return self._tag_untrusted(
                        {
                            "ok": False,
                            "error": f"ssrf_blocked:{host_reason}",
                            "url": current_url,
                        }
                    )

                if pinned_backend is not None:
                    pinned_backend.set_pins({host: pinned_ips})

                try:
                    async with client.stream(
                        "GET",
                        current_url,
                        headers=headers,
                        extensions={"pinned_ip": pinned_ips[0]},
                    ) as resp:
                        if resp.status_code in _REDIRECT_STATUS_CODES:
                            location = resp.headers.get("location")
                            if not location:
                                return self._tag_untrusted(
                                    {
                                        "ok": False,
                                        "error": "redirect_missing_location",
                                        "url": current_url,
                                    }
                                )
                            if hop >= MAX_REDIRECT_HOPS:
                                return self._tag_untrusted(
                                    {
                                        "ok": False,
                                        "error": "too_many_redirects",
                                        "url": current_url,
                                    }
                                )
                            current_url = urljoin(current_url, location.strip())
                            continue

                        if not (200 <= resp.status_code < 300):
                            return self._tag_untrusted(
                                {
                                    "ok": False,
                                    "error": f"http_status_{resp.status_code}",
                                    "status_code": resp.status_code,
                                    "url": current_url,
                                }
                            )

                        content_type = resp.headers.get("content-type", "text/html")
                        if not _is_supported_content_type(content_type):
                            return self._tag_untrusted(
                                {
                                    "ok": False,
                                    "error": "unsupported_content_type",
                                    "content_type": _strip_content_type_params(content_type),
                                    "url": current_url,
                                }
                            )

                        buf = bytearray()
                        download_truncated = False
                        async for chunk in resp.aiter_bytes():
                            if not chunk:
                                continue
                            remaining_bytes = MAX_RESPONSE_BYTES - len(buf)
                            if len(chunk) > remaining_bytes:
                                buf.extend(chunk[:remaining_bytes])
                                download_truncated = True
                                break
                            buf.extend(chunk)

                        if b"\x00" in buf:
                            return self._tag_untrusted(
                                {
                                    "ok": False,
                                    "error": "binary_response_rejected",
                                    "url": current_url,
                                }
                            )

                        encoding = resp.encoding or "utf-8"
                        try:
                            raw_text = bytes(buf).decode(encoding, errors="replace")
                        except LookupError:
                            raw_text = bytes(buf).decode("utf-8", errors="replace")

                        title, plain_text = extract_readable_text(
                            raw_text,
                            content_type=content_type,
                        )
                        return self._finalize_page_result(
                            url=current_url,
                            title=title,
                            plain_text=plain_text,
                            source="live",
                            budget_key=budget_key,
                            download_truncated=download_truncated,
                        )
                except httpx.TimeoutException:
                    return self._tag_untrusted(
                        {
                            "ok": False,
                            "error": "request_timeout",
                            "url": current_url,
                        }
                    )
                except httpx.HTTPError as exc:
                    return self._tag_untrusted(
                        {
                            "ok": False,
                            "error": f"http_error:{type(exc).__name__}",
                            "url": current_url,
                        }
                    )
                finally:
                    if pinned_backend is not None:
                        pinned_backend.clear_pins()

        return self._tag_untrusted(
            {
                "ok": False,
                "error": "too_many_redirects",
                "url": current_url,
            }
        )

    def _finalize_page_result(
        self,
        *,
        url: str,
        title: str,
        plain_text: str,
        source: str,
        budget_key: str,
        download_truncated: bool,
    ) -> dict[str, Any]:
        used = self._job_tokens_used.get(budget_key, 0)
        remaining = self._config.research_max_ingestion_tokens - used
        if remaining <= 0:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "ingestion_budget_exceeded",
                    "url": url,
                    "tokens_used": used,
                    "tokens_remaining": 0,
                    "max_ingestion_tokens": self._config.research_max_ingestion_tokens,
                }
            )

        effective_cap = min(self._config.research_max_tokens_per_page, remaining)
        hitting_job_ceiling = remaining <= self._config.research_max_tokens_per_page
        raw_title = title[:MAX_TITLE_CHARS]
        capped_title, title_truncated = _truncate_to_token_budget(
            raw_title,
            effective_cap,
            snap_word_boundary=not hitting_job_ceiling,
        )
        title_tokens = estimate_tokens(capped_title)
        body_cap = max(0, effective_cap - title_tokens)
        capped_text, budget_truncated = _truncate_to_token_budget(
            plain_text,
            body_cap,
            snap_word_boundary=not hitting_job_ceiling,
        )
        consumed = title_tokens + estimate_tokens(capped_text)
        new_used = used + consumed
        self._job_tokens_used[budget_key] = new_used
        new_remaining = max(0, self._config.research_max_ingestion_tokens - new_used)

        return self._tag_untrusted(
            {
                "ok": True,
                "url": url,
                "title": capped_title,
                "content": capped_text,
                "source": source,
                "truncated": bool(title_truncated or budget_truncated or download_truncated),
                "tokens_estimated": consumed,
                "tokens_used": new_used,
                "tokens_remaining": new_remaining,
                "max_tokens_per_page": self._config.research_max_tokens_per_page,
                "max_ingestion_tokens": self._config.research_max_ingestion_tokens,
            }
        )

    def _search_fixtures(
        self,
        arguments: dict[str, Any],
        *,
        job_id: str | None,
    ) -> dict[str, Any]:
        raw_query = arguments.get("query", "")
        if not isinstance(raw_query, str):
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "invalid_query",
                    "results": [],
                }
            )
        query = raw_query.strip()

        raw_limit = arguments.get("limit", 5)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit <= 0:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "invalid_limit",
                    "results": [],
                }
            )
        effective_limit = min(raw_limit, MAX_SEARCH_LIMIT)

        budget_key = self._budget_key(job_id)
        used = self._job_tokens_used.get(budget_key, 0)
        remaining = self._config.research_max_ingestion_tokens - used
        if remaining <= 0:
            return self._tag_untrusted(
                {
                    "ok": False,
                    "error": "ingestion_budget_exceeded",
                    "query": query,
                    "results": [],
                    "tokens_used": used,
                    "tokens_remaining": 0,
                    "max_ingestion_tokens": self._config.research_max_ingestion_tokens,
                }
            )

        query_tokens = _WORD_TOKEN_RE.findall(query.lower())
        if not query_tokens:
            return self._tag_untrusted(
                {
                    "ok": True,
                    "query": query,
                    "results": [],
                    "truncated": False,
                    "tokens_estimated": 0,
                    "tokens_used": used,
                    "tokens_remaining": remaining,
                }
            )

        q_set = set(query_tokens)
        scored: list[tuple[float, _FixturePage]] = []
        for page in self._fixtures.values():
            # Never expose fixtures registered under blocked/SSRF URLs
            url_ok, _ = validate_public_url(page.url)
            if not url_ok:
                continue
            title_tokens = set(_WORD_TOKEN_RE.findall(page.title.lower()))
            body_tokens = set(_WORD_TOKEN_RE.findall(page.plain_text.lower()))
            url_tokens = set(_WORD_TOKEN_RE.findall(page.url.lower()))
            score = (
                2.5 * len(q_set & title_tokens)
                + 1.0 * len(q_set & body_tokens)
                + 0.5 * len(q_set & url_tokens)
            )
            if score > 0.0:
                scored.append((score, page))

        scored.sort(key=lambda pair: (-pair[0], pair[1].url))

        results: list[dict[str, Any]] = []
        truncated = len(scored) > effective_limit
        consumed_total = 0
        budget_left = remaining

        for score, page in scored[:effective_limit]:
            if budget_left <= 0:
                truncated = True
                break
            capped_title, title_cut = _truncate_to_token_budget(page.title, budget_left)
            title_tokens = estimate_tokens(capped_title)
            if title_tokens > budget_left:
                truncated = True
                break
            remaining_for_snippet = budget_left - title_tokens
            raw_snippet = _build_snippet(page.plain_text, query_tokens, max_chars=_SNIPPET_MAX_CHARS)
            snippet_cap = min(self._config.research_max_tokens_per_page, remaining_for_snippet)
            capped_snippet, snippet_cut = _truncate_to_token_budget(raw_snippet, snippet_cap)
            if title_cut or snippet_cut:
                truncated = True
            entry_tokens = title_tokens + estimate_tokens(capped_snippet)
            if entry_tokens > budget_left:
                truncated = True
                break
            consumed_total += entry_tokens
            budget_left -= entry_tokens
            results.append(
                {
                    "url": page.url,
                    "title": capped_title,
                    "snippet": capped_snippet,
                    "score": round(score, 3),
                }
            )

        new_used = used + consumed_total
        self._job_tokens_used[budget_key] = new_used
        new_remaining = max(0, self._config.research_max_ingestion_tokens - new_used)

        return self._tag_untrusted(
            {
                "ok": True,
                "query": query,
                "results": results,
                "truncated": truncated,
                "tokens_estimated": consumed_total,
                "tokens_used": new_used,
                "tokens_remaining": new_remaining,
                "max_ingestion_tokens": self._config.research_max_ingestion_tokens,
            }
        )


def _build_snippet(text: str, query_tokens: list[str], *, max_chars: int) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    lower = text.lower()
    best_pos = -1
    for tok in query_tokens:
        idx = lower.find(tok)
        if idx != -1 and (best_pos == -1 or idx < best_pos):
            best_pos = idx
    if best_pos == -1 or best_pos < max_chars // 2:
        return text[: max_chars - 3].rstrip() + "..."
    start = max(0, best_pos - max_chars // 3)
    end = min(len(text), start + max_chars - 6)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


__all__ = [
    "CHARS_PER_TOKEN",
    "MAX_REDIRECT_HOPS",
    "MAX_RESPONSE_BYTES",
    "ReadabilityFetchToolset",
    "estimate_tokens",
    "extract_readable_text",
    "resolve_and_validate_public_url",
    "validate_public_url",
    "validate_public_url_with_dns",
]
