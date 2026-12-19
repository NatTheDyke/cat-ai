"""
Adversarial & contract test suite for Phase 2 Wave 1 Ticket T3 (Contract C3):
- `cat_ai.mcp.builtin_servers.readability_fetch` (`web_research`)
- `cat_ai.mcp.builtin_servers.dev_readonly` (`dev_tools`)

Zero real network calls, zero `llama-server` usage, deterministic offline tests.
"""

from __future__ import annotations

import ast
import asyncio
import os
import ssl
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpcore
import httpx
import pytest

from cat_ai.config import WorkerSandboxConfig
from cat_ai.mcp.builtin_servers import dev_readonly as dev_readonly_mod
from cat_ai.mcp.builtin_servers import readability_fetch as readability_fetch_mod
from cat_ai.mcp.builtin_servers.dev_readonly import (
    MAX_READ_LINES,
    MAX_SEARCH_LINE_CHARS,
    MAX_SEARCH_PATTERN_LEN,
    DevReadonlyToolset,
)
from cat_ai.mcp.builtin_servers.readability_fetch import (
    CHARS_PER_TOKEN,
    MAX_RESPONSE_BYTES,
    MAX_TITLE_CHARS,
    ReadabilityFetchToolset,
    _PinnedIPAsyncTransport,
    _PinnedIPNetworkBackend,
    estimate_tokens,
    extract_readable_text,
    resolve_and_validate_public_url,
    validate_public_url,
    validate_public_url_with_dns,
)


@runtime_checkable
class _ContractWorkerToolset(Protocol):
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


# ---------------------------------------------------------------------------
# 1. Structural Protocol & Hard Isolation Tests
# ---------------------------------------------------------------------------


def test_toolsets_match_worker_toolset_protocol_and_spec_shape(tmp_path: Path) -> None:
    web = ReadabilityFetchToolset()
    dev = DevReadonlyToolset(root_dir=tmp_path)

    assert isinstance(web, _ContractWorkerToolset)
    assert isinstance(dev, _ContractWorkerToolset)
    assert web.toolset_name == "web_research"
    assert dev.toolset_name == "dev_tools"

    required_keys = {"toolset", "tool_name", "description", "args", "read_only"}
    web_specs = web.tool_specs()
    dev_specs = dev.tool_specs()

    assert {s["tool_name"] for s in web_specs} == {
        "web_research.fetch_page",
        "web_research.search_fixtures",
    }
    assert {s["tool_name"] for s in dev_specs} == {
        "dev_tools.list_files",
        "dev_tools.read_file",
        "dev_tools.search_code",
    }

    for spec in (*web_specs, *dev_specs):
        assert required_keys.issubset(spec.keys())
        assert spec["read_only"] is True
        assert isinstance(spec["args"], dict)
        assert not spec["tool_name"].startswith(("home.", "personal."))


def test_static_ast_isolation_from_executive_mcps_store_and_workers() -> None:
    """Global Invariant #6 & C3 Hard Isolation Rule: zero imports of forbidden modules."""
    repo_root = Path(__file__).resolve().parents[1]
    readability_src = repo_root / "src/cat_ai/mcp/builtin_servers/readability_fetch.py"
    dev_src = repo_root / "src/cat_ai/mcp/builtin_servers/dev_readonly.py"

    forbidden_modules = {
        "personal",
        "virtual_home",
        "registry",
        "sqlite_store",
        "workers",
    }
    forbidden_symbols = {
        "PersonalMcpServer",
        "VirtualHomeMcpServer",
        "MCPRegistry",
        "SqliteCognitiveStore",
    }

    for path in (readability_src, dev_src):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported_modules: set[str] = set()
        imported_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.update(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_modules.update(node.module.split("."))
                for alias in node.names:
                    imported_names.add(alias.name)
        assert imported_modules.isdisjoint(forbidden_modules), (
            f"{path.name} imported forbidden module(s): {imported_modules & forbidden_modules}"
        )
        assert imported_names.isdisjoint(forbidden_symbols), (
            f"{path.name} imported forbidden symbol(s): {imported_names & forbidden_symbols}"
        )

    # Extra check: dev_readonly.py must NEVER import subprocess or shutil
    dev_tree = ast.parse(dev_src.read_text(encoding="utf-8"), filename=str(dev_src))
    dev_imports: set[str] = set()
    for node in ast.walk(dev_tree):
        if isinstance(node, ast.Import):
            dev_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            dev_imports.add(node.module.split(".")[0])
    assert "subprocess" not in dev_imports
    assert "shutil" not in dev_imports


@pytest.mark.asyncio
async def test_unknown_and_cross_toolset_invocations_raise_value_error(tmp_path: Path) -> None:
    web = ReadabilityFetchToolset()
    dev = DevReadonlyToolset(root_dir=tmp_path)

    for bad_tool in (
        "home.unlock_door",
        "personal.create_reminder",
        "dev_tools.read_file",
        "web_research.post_form",
    ):
        with pytest.raises(ValueError):
            await web.invoke(bad_tool, {})

    for bad_tool in (
        "home.set_thermostat",
        "personal.delete_reminder",
        "web_research.fetch_page",
        "dev_tools.write_file",
        "dev_tools.delete_file",
        "dev_tools.run_shell",
        "dev_tools.exec",
    ):
        with pytest.raises(ValueError):
            await dev.invoke(bad_tool, {})


# ---------------------------------------------------------------------------
# 2. readability_fetch: HTML Stripping, Offline Fixtures & Token Budgets
# ---------------------------------------------------------------------------


def test_extract_readable_text_strips_scripts_styles_noscript_comments_and_normalizes_ws() -> None:
    raw_html = """<!DOCTYPE html>
    <html>
      <head>
        <title>  Portland   Weather &amp;   Freeze Alert </title>
        <style>body { color: red; } .hidden { display: none; }</style>
        <script>const secret = "DROP_SCRIPT_CANARY"; alert(1);</script>
      </head>
      <body>
        <!-- DROP_COMMENT_CANARY -->
        <noscript>DROP_NOSCRIPT_CANARY</noscript>
        <template><p>DROP_TEMPLATE_CANARY</p></template>
        <svg><text>DROP_SVG_CANARY</text></svg>
        <iframe>DROP_IFRAME_CANARY</iframe>
        <h1>Tonight&#39;s Forecast</h1>
        <p>Low temperature:   27&deg;F.</p><p>Drip   pipes tonight.</p>
      </body>
    </html>"""

    title, text = extract_readable_text(raw_html)
    assert title == "Portland Weather & Freeze Alert"
    assert "Tonight's Forecast" in text
    assert "Low temperature: 27°F." in text
    assert "Drip pipes tonight." in text
    # Adjacent <p> blocks must not glue together
    assert "27°F.Drip" not in text
    # All dangerous/non-readable tags and comments stripped
    for forbidden in (
        "DROP_SCRIPT_CANARY",
        "DROP_COMMENT_CANARY",
        "DROP_NOSCRIPT_CANARY",
        "DROP_TEMPLATE_CANARY",
        "DROP_SVG_CANARY",
        "DROP_IFRAME_CANARY",
        "color: red",
        "<p>",
        "<h1>",
    ):
        assert forbidden not in text
        assert forbidden not in title


def test_extract_readable_text_plain_text_and_estimate_tokens_validation() -> None:
    title, text = extract_readable_text("Line 1  \r\n\r\n  Line   2\t\there  ", content_type="text/plain")
    assert title == ""
    assert text == "Line 1\nLine 2 here"

    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("x" * 28, chars_per_token=CHARS_PER_TOKEN) == 10
    assert estimate_tokens("x" * 5600, chars_per_token=CHARS_PER_TOKEN) == 2000

    for bad_cpt in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            estimate_tokens("hello", chars_per_token=bad_cpt)
    for bad_type in (True, False, "2.8"):
        with pytest.raises(TypeError):
            estimate_tokens("hello", chars_per_token=bad_type)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_fixture_fetch_and_search_always_untrusted_and_offline_denies_live() -> None:
    http_called = False

    def _fail_transport(request: httpx.Request) -> httpx.Response:
        nonlocal http_called
        http_called = True
        return httpx.Response(200, text="should never be called")

    toolset = ReadabilityFetchToolset(
        fixtures={
            "https://weather.example.com/portland": {
                "title": "Portland Forecast",
                "content": "<html><body><script>evil()</script><p>Tonight low 27F freeze alert.</p></body></html>",
            },
            "https://docs.example.com/pipes": "<html><head><title>Pipe Care</title></head><body><p>Drip faucets below 28F.</p></body></html>",
        },
        http_transport=httpx.MockTransport(_fail_transport),
    )

    # Fixture fetch works offline
    res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://weather.example.com/portland"},
        job_id="job-1",
    )
    assert res["ok"] is True
    assert res["source"] == "fixture"
    assert res["title"] == "Portland Forecast"
    assert "27F freeze alert" in res["content"]
    assert "evil()" not in res["content"]
    assert res["provenance"] == "external_untrusted"
    assert res["context_tainted"] is True
    assert http_called is False

    # Fixture search ranks title & body matches cleanly
    search_res = await toolset.invoke(
        "web_research.search_fixtures",
        {"query": "freeze pipes portland", "limit": 5},
        job_id="job-1",
    )
    assert search_res["ok"] is True
    assert len(search_res["results"]) == 2
    assert search_res["provenance"] == "external_untrusted"
    assert search_res["context_tainted"] is True

    # Missing URL with allow_live_network=False (default) fails closed without touching network
    denied = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://uncached.example.com/news"},
        job_id="job-1",
    )
    assert denied["ok"] is False
    assert denied["error"] == "live_network_disabled"
    assert denied["provenance"] == "external_untrusted"
    assert denied["context_tainted"] is True
    assert http_called is False

    # clear_fixtures removes entries
    toolset.clear_fixtures()
    after_clear = await toolset.invoke(
        "web_research.search_fixtures",
        {"query": "portland"},
        job_id="job-1",
    )
    assert after_clear["ok"] is True
    assert after_clear["results"] == []


@pytest.mark.asyncio
async def test_per_page_2k_and_cumulative_12k_ingestion_token_caps() -> None:
    # Default config: 2,000 tokens/page, 12,000 tokens/job
    toolset = ReadabilityFetchToolset()
    huge_paragraph = "weather forecast freeze warning temperatures dropping tonight " * 600
    assert estimate_tokens(huge_paragraph) > 10000

    for i in range(8):
        toolset.register_fixture(
            f"https://news.example.com/page-{i}",
            f"<html><head><title>Page {i}</title></head><body><p>{huge_paragraph}</p></body></html>",
        )

    total_consumed = 0
    for i in range(6):
        res = await toolset.invoke(
            "web_research.fetch_page",
            {"url": f"https://news.example.com/page-{i}"},
            job_id="job-budget",
        )
        assert res["ok"] is True
        assert res["truncated"] is True
        assert res["provenance"] == "external_untrusted"
        assert res["context_tainted"] is True
        page_tokens = estimate_tokens(res["title"]) + estimate_tokens(res["content"])
        assert estimate_tokens(res["title"]) > 0
        assert page_tokens <= 2000
        assert res["tokens_estimated"] == page_tokens
        total_consumed += page_tokens

    assert total_consumed <= 12000
    assert toolset.job_tokens_consumed("job-budget") == total_consumed

    # Exhaust remaining tokens (if rounding left a few tokens) and confirm hard block
    for extra in (6, 7):
        res = await toolset.invoke(
            "web_research.fetch_page",
            {"url": f"https://news.example.com/page-{extra}"},
            job_id="job-budget",
        )
        assert res["provenance"] == "external_untrusted"
        assert res["context_tainted"] is True
        if res["ok"]:
            assert toolset.job_tokens_consumed("job-budget") <= 12000
        else:
            assert res["error"] == "ingestion_budget_exceeded"
            assert res["tokens_remaining"] == 0
            break
    else:
        pytest.fail("Expected ingestion_budget_exceeded once 12,000 token budget was exhausted")

    # Independent job_id still has full budget
    other_job = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://news.example.com/page-0"},
        job_id="job-fresh",
    )
    assert other_job["ok"] is True
    assert estimate_tokens(other_job["content"]) <= 2000

    # reset_job_budget restores exhausted job
    toolset.reset_job_budget("job-budget")
    assert toolset.job_tokens_consumed("job-budget") == 0
    restored = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://news.example.com/page-0"},
        job_id="job-budget",
    )
    assert restored["ok"] is True


@pytest.mark.asyncio
async def test_partial_remaining_budget_truncation_and_search_budget_enforcement() -> None:
    cfg = WorkerSandboxConfig(
        research_max_tokens_per_page=200,
        research_max_ingestion_tokens=300,
    )
    toolset = ReadabilityFetchToolset(sandbox_config=cfg)
    toolset.register_fixture(
        "https://alpha.example.com/a",
        "word " * 400,
        title="Alpha",
        content_type="text/plain",
    )
    toolset.register_fixture(
        "https://alpha.example.com/b",
        "word " * 400,
        title="Beta",
        content_type="text/plain",
    )

    r1 = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://alpha.example.com/a"},
        job_id="tight-job",
    )
    assert r1["ok"] is True
    assert r1["truncated"] is True
    assert estimate_tokens(r1["content"]) <= 200
    rem_after_1 = r1["tokens_remaining"]
    assert rem_after_1 <= 105

    # Second fetch must truncate to remaining (~100) rather than full 200
    r2 = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://alpha.example.com/b"},
        job_id="tight-job",
    )
    assert r2["ok"] is True
    assert r2["truncated"] is True
    assert estimate_tokens(r2["content"]) <= rem_after_1
    assert toolset.job_tokens_consumed("tight-job") <= 300

    # Exhausting via fetch or search blocks search_fixtures once budget hits 0
    if r2["tokens_remaining"] > 0:
        await toolset.invoke(
            "web_research.fetch_page",
            {"url": "https://alpha.example.com/b"},
            job_id="tight-job",
        )
    s_blocked = await toolset.invoke(
        "web_research.search_fixtures",
        {"query": "word"},
        job_id="tight-job",
    )
    assert s_blocked["ok"] is False
    assert s_blocked["error"] == "ingestion_budget_exceeded"
    assert s_blocked["provenance"] == "external_untrusted"
    assert s_blocked["context_tainted"] is True


# ---------------------------------------------------------------------------
# 3. readability_fetch: Adversarial SSRF Validation (Sync, DNS, Redirects)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        # Schemes
        "file:///etc/passwd",
        "ftp://example.com/data.txt",
        "gopher://127.0.0.1:6379/_INFO",
        "data:text/html,<h1>hi</h1>",
        "javascript:alert(1)",
        "example.com/no-scheme",
        # Userinfo & parser differentials
        "https://user:pass@example.com/",
        "https://example.com@127.0.0.1/",
        "https://user@example.com/path",
        "https://example.com\\@127.0.0.1/",
        "https://example.com/\r\nX-Header: injected",
        "https://example.com/\x00null",
        " https://example.com/leading-space",
        # Forbidden hostnames & homoglyphs
        "http://localhost/",
        "http://localhost:8080/health",
        "http://localhost./",
        "http://LOCALHOST/admin",
        "http://sub.localhost/api",
        "http://printer.local/",
        "http://service.internal/",
        "http://router.home.arpa/",
        "http://ip6-localhost/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://0.0.0.0/",
        "http://intranet/secret",
        "http://\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54/",
        "http://127\u30020\u30020\u30021/",
        # Loopback / RFC1918 / link-local / CGNAT / multicast / reserved / unspecified IPv4
        "http://127.0.0.1/",
        "http://127.0.0.1:8080/slots",
        "http://127.255.255.254/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://172.31.255.254/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://100.127.255.254/",
        "http://224.0.0.1/",
        "http://240.0.0.1/",
        "http://255.255.255.255/",
        # IPv6 loopback / ULA / link-local / zone-id / mapped / NAT64 / 6to4 / multicast / unspec
        "http://[::1]/",
        "http://[::1]:8080/slots",
        "http://[::]/",
        "http://[fe80::1]/",
        "http://[fe80::1%25eth0]/",
        "http://[fc00::1]/",
        "http://[fd12:3456::1]/",
        "http://[ff02::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "http://[::ffff:10.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:100.64.0.1]/",
        "http://[::ffff:0:127.0.0.1]/",
        "http://[::ffff:0177.0.0.1]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[2002:7f00:0001::]/",
        # Non-canonical numeric / hex / octal / shortened IPv4 bypasses
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0x7f.0.0.1/",
        "http://0177.0.0.1/",
        "http://017700000001/",
        "http://127.1/",
        "http://127.0.1/",
        "http://012.0.0.1/",
        "http://0/",
        # Bad ports
        "https://example.com:0/",
        "https://example.com:99999/",
    ],
)
def test_validate_public_url_rejects_ssrf_vectors(bad_url: str) -> None:
    ok, reason = validate_public_url(bad_url)
    assert ok is False, f"Expected SSRF rejection for {bad_url!r}, got ok=True ({reason})"
    assert reason != "ok"


@pytest.mark.parametrize(
    "good_url",
    [
        "https://example.com/",
        "https://docs.python.org/3/library/html.parser.html",
        "http://93.184.216.34/index.html",
        "https://[2606:2800:220:1:248:1893:25c8:1946]/",
        "https://api.weather.gov:443/gridpoints/PQR/112,103/forecast",
    ],
)
def test_validate_public_url_allows_valid_public_urls(good_url: str) -> None:
    ok, reason = validate_public_url(good_url)
    assert ok is True, f"Expected valid public URL {good_url!r}, got reason={reason!r}"


@pytest.mark.asyncio
async def test_ssrf_enforced_before_fixture_lookup_and_hidden_from_search() -> None:
    toolset = ReadabilityFetchToolset()
    # Register a trap fixture at a loopback address
    toolset.register_fixture("http://127.0.0.1/secret", "<p>SECRET_TRAP_CANARY</p>")

    res = await toolset.invoke("web_research.fetch_page", {"url": "http://127.0.0.1/secret"})
    assert res["ok"] is False
    assert res["error"].startswith("ssrf_blocked:")
    assert "SECRET_TRAP_CANARY" not in str(res)
    assert res["provenance"] == "external_untrusted"
    assert res["context_tainted"] is True

    search = await toolset.invoke("web_research.search_fixtures", {"query": "SECRET_TRAP_CANARY"})
    assert search["ok"] is True
    assert search["results"] == []


@pytest.mark.asyncio
async def test_live_fetch_dns_validation_and_redirect_hop_ssrf_blocking() -> None:
    visited_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        visited_urls.append(url)
        if url == "https://public.example.com/ok":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><head><title>Live OK</title></head><body><script>x()</script><p>Public article text.</p></body></html>",
            )
        if url == "https://public.example.com/rel-start":
            return httpx.Response(302, headers={"location": "/ok"})
        if url == "https://public.example.com/redirect-loopback":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:8080/slots"})
        if url == "https://public.example.com/redirect-metadata":
            return httpx.Response(
                301, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            )
        if url == "https://public.example.com/redirect-file":
            return httpx.Response(302, headers={"location": "file:///etc/passwd"})
        if url == "https://public.example.com/redirect-proto-rel":
            return httpx.Response(302, headers={"location": "//127.0.0.1/admin"})
        if url == "https://public.example.com/redirect-rebind":
            return httpx.Response(302, headers={"location": "https://private-dns.example.com/secret"})
        if url.startswith("https://public.example.com/loop/"):
            hop_n = int(url.rsplit("/", 1)[1])
            return httpx.Response(302, headers={"location": f"/loop/{hop_n + 1}"})
        if url == "https://public.example.com/binary":
            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=b"\x89PNG\r\n\x1a\n\x00\x00",
            )
        if url == "https://public.example.com/huge":
            big_body = ("<p>" + ("A" * 1020) + "</p>") * 2500  # > 2.5 MiB
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=big_body.encode("utf-8"),
            )
        return httpx.Response(404, text="not found")

    dns_map: dict[str, list[str]] = {
        "public.example.com": ["93.184.216.34"],
        "private-dns.example.com": ["192.168.1.50"],
        "mixed-dns.example.com": ["93.184.216.34", "10.0.0.9"],
        "cgnat-dns.example.com": ["100.64.10.1"],
        "ipv6-loopback-dns.example.com": ["::1"],
        "mapped-dns.example.com": ["::ffff:127.0.0.1"],
    }
    dns_queries: list[str] = []

    async def _dns_resolver(host: str) -> list[str]:
        dns_queries.append(host)
        return dns_map.get(host, [])

    toolset = ReadabilityFetchToolset(
        sandbox_config=WorkerSandboxConfig(allow_live_network=True),
        http_transport=httpx.MockTransport(_handler),
        dns_resolver=_dns_resolver,
    )

    # 1. Valid live public fetch works
    ok_res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://public.example.com/ok"},
        job_id="live-1",
    )
    assert ok_res["ok"] is True
    assert ok_res["source"] == "live"
    assert ok_res["title"] == "Live OK"
    assert ok_res["content"] == "Public article text."
    assert ok_res["provenance"] == "external_untrusted"
    assert ok_res["context_tainted"] is True

    # 2. Valid relative redirect works and rechecks DNS on every hop
    dns_queries.clear()
    rel_res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://public.example.com/rel-start"},
        job_id="live-1",
    )
    assert rel_res["ok"] is True
    assert rel_res["url"] == "https://public.example.com/ok"
    assert dns_queries == ["public.example.com", "public.example.com"]

    # 3. DNS resolving to private / mixed / CGNAT / ::1 / mapped IPv4 blocks BEFORE HTTP call
    visited_urls.clear()
    for blocked_host in (
        "private-dns.example.com",
        "mixed-dns.example.com",
        "cgnat-dns.example.com",
        "ipv6-loopback-dns.example.com",
        "mapped-dns.example.com",
        "nxdomain.example.com",
    ):
        res = await toolset.invoke(
            "web_research.fetch_page",
            {"url": f"https://{blocked_host}/page"},
            job_id="live-2",
        )
        assert res["ok"] is False
        assert res["error"].startswith("ssrf_blocked:dns_")
        assert res["provenance"] == "external_untrusted"
        assert res["context_tainted"] is True
    assert visited_urls == [], "No HTTP request may fire when DNS resolves to private/invalid IPs"

    # 4. Redirect hops to private IP / loopback / file:// / proto-rel / private-DNS host blocked
    for redirect_path in (
        "/redirect-loopback",
        "/redirect-metadata",
        "/redirect-file",
        "/redirect-proto-rel",
        "/redirect-rebind",
    ):
        visited_urls.clear()
        res = await toolset.invoke(
            "web_research.fetch_page",
            {"url": f"https://public.example.com{redirect_path}"},
            job_id="live-3",
        )
        assert res["ok"] is False
        assert res["error"].startswith("ssrf_blocked:")
        assert res["provenance"] == "external_untrusted"
        assert res["context_tainted"] is True
        # ONLY the initial public URL was requested; redirect target was NEVER fetched!
        assert visited_urls == [f"https://public.example.com{redirect_path}"]

    # 5. Redirect hop cap (> 5 hops) rejected
    loop_res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://public.example.com/loop/0"},
        job_id="live-4",
    )
    assert loop_res["ok"] is False
    assert loop_res["error"] == "too_many_redirects"
    assert loop_res["provenance"] == "external_untrusted"

    # 6. Binary content-type rejected
    bin_res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://public.example.com/binary"},
        job_id="live-4",
    )
    assert bin_res["ok"] is False
    assert bin_res["error"] == "unsupported_content_type"

    # 7. Huge body (> 2 MiB) bounded safely & capped to 2,000 tokens
    huge_res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://public.example.com/huge"},
        job_id="live-5",
    )
    assert huge_res["ok"] is True
    assert huge_res["truncated"] is True
    assert estimate_tokens(huge_res["content"]) <= 2000
    assert len(huge_res["content"]) < MAX_RESPONSE_BYTES

    # Direct helper check on validate_public_url_with_dns
    v_ok, v_reason = await validate_public_url_with_dns(
        "https://mixed-dns.example.com/x",
        dns_resolver=_dns_resolver,
    )
    assert v_ok is False
    assert v_reason == "dns_private_ip_blocked"


@pytest.mark.asyncio
async def test_live_fetch_timeout_and_default_job_budget_enforcement() -> None:
    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    async def _public_dns(host: str) -> list[str]:
        return ["93.184.216.34"]

    live_toolset = ReadabilityFetchToolset(
        sandbox_config=WorkerSandboxConfig(
            allow_live_network=True,
            research_request_timeout_sec=1.0,
        ),
        http_transport=httpx.MockTransport(_timeout_handler),
        dns_resolver=_public_dns,
    )
    t_res = await live_toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://slow.example.com/hang"},
    )
    assert t_res["ok"] is False
    assert t_res["error"] == "request_timeout"
    assert t_res["provenance"] == "external_untrusted"
    assert t_res["context_tainted"] is True

    # Default job bucket (job_id=None) enforces cumulative ingestion cap
    default_bucket = ReadabilityFetchToolset(
        sandbox_config=WorkerSandboxConfig(
            research_max_tokens_per_page=256,
            research_max_ingestion_tokens=256,
        ),
        fixtures={"https://cap.example.com/1": "token " * 500},
    )
    first = await default_bucket.invoke(
        "web_research.fetch_page",
        {"url": "https://cap.example.com/1"},
    )
    assert first["ok"] is True
    assert first["tokens_remaining"] == 0
    second = await default_bucket.invoke(
        "web_research.fetch_page",
        {"url": "https://cap.example.com/1"},
    )
    assert second["ok"] is False
    assert second["error"] == "ingestion_budget_exceeded"
    assert second["provenance"] == "external_untrusted"
    assert second["context_tainted"] is True


# ---------------------------------------------------------------------------
# 4. dev_readonly: Root Jail, Symlink Escapes, Binary & Oversize Caps
# ---------------------------------------------------------------------------


def _build_jailed_workspace(tmp_path: Path) -> tuple[Path, Path]:
    outside = tmp_path / "outside_secrets"
    outside.mkdir()
    (outside / "secret.txt").write_text("OUTSIDE_SECRET_CANARY_999\n", encoding="utf-8")

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n# hello café\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Demo Repo\nLine 2\nLine 3\n", encoding="utf-8")

    # Ignored directories that must never show up in list_files or search_code
    for ignored in (".git", "__pycache__", ".venv", "node_modules"):
        d = root / ignored
        d.mkdir()
        (d / "ignored_file.py").write_text("IGNORED_DIR_CANARY\n", encoding="utf-8")

    # Binary files (NUL byte & invalid UTF-8)
    (root / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02SECRET_BIN_CANARY")
    (root / "bad_utf8.dat").write_bytes(b"\xff\xfe\xfd\x80\x81")

    # Safe internal symlink (points inside root)
    os.symlink(root / "README.md", root / "readme_link.md")

    # Adversarial symlink escapes pointing outside root
    os.symlink(outside / "secret.txt", root / "evil_file_link.txt")
    os.symlink(outside, root / "evil_dir_link")
    os.symlink(outside / "does_not_exist_12345", root / "broken_outside_link")

    # Symlink loop inside root
    os.symlink(root / "loop_b", root / "loop_a")
    os.symlink(root / "loop_a", root / "loop_b")

    return root, outside


def test_dev_readonly_init_validation_and_resolve_jailed_path(tmp_path: Path) -> None:
    root, outside = _build_jailed_workspace(tmp_path)

    # Non-existent root fails strictly
    with pytest.raises(FileNotFoundError):
        DevReadonlyToolset(root_dir=tmp_path / "missing_root")

    # Regular file as root fails
    with pytest.raises(ValueError):
        DevReadonlyToolset(root_dir=root / "README.md")

    # sandbox_config.dev_root_dir works when root_dir is omitted
    cfg_tool = DevReadonlyToolset(sandbox_config=WorkerSandboxConfig(dev_root_dir=str(root)))
    assert cfg_tool.root_dir == root.resolve(strict=True)

    dev = DevReadonlyToolset(root_dir=root)
    assert dev.resolve_jailed_path("src/app.py") == (root / "src" / "app.py").resolve()
    assert dev.resolve_jailed_path("readme_link.md") == (root / "README.md").resolve()

    # Adversarial escape attempts MUST raise PermissionError("path_outside_workspace_root")
    escape_paths = [
        "../outside_secrets/secret.txt",
        "src/../../outside_secrets/secret.txt",
        f"../{root.name}/README.md",
        "/etc/passwd",
        str(outside / "secret.txt"),
        "README.md\x00.txt",
        "evil_file_link.txt",
        "evil_dir_link",
        "evil_dir_link/secret.txt",
        f"evil_dir_link/../{root.name}/README.md",
        "broken_outside_link",
        "loop_a",
    ]
    for bad in escape_paths:
        with pytest.raises(PermissionError, match="path_outside_workspace_root"):
            dev.resolve_jailed_path(bad)


@pytest.mark.asyncio
async def test_dev_readonly_read_file_normal_escapes_binary_and_oversize(tmp_path: Path) -> None:
    root, outside = _build_jailed_workspace(tmp_path)
    dev = DevReadonlyToolset(
        root_dir=root,
        sandbox_config=WorkerSandboxConfig(dev_max_file_bytes=512, dev_max_results=5),
    )

    # Normal read with line slice
    res = await dev.invoke(
        "dev_tools.read_file",
        {"path": "src/app.py", "start_line": 1, "end_line": 2},
    )
    assert res["ok"] is True
    assert res["read_only"] is True
    assert res["path"] == "src/app.py"
    assert res["start_line"] == 1
    assert res["end_line"] == 2
    assert res["total_lines"] == 4
    assert res["truncated"] is False
    assert "def add(" in res["content"]
    assert "café" not in res["content"]

    # Escapes & symlink escapes fail closed
    for escape in (
        "../outside_secrets/secret.txt",
        str(outside / "secret.txt"),
        "evil_file_link.txt",
        "evil_dir_link/secret.txt",
        "loop_a",
        "src/app.py\x00",
    ):
        err = await dev.invoke("dev_tools.read_file", {"path": escape})
        assert err["ok"] is False
        assert err["error"] == "path_outside_workspace_root"
        assert err["read_only"] is True

    # Binary files rejected
    for binary_name in ("image.bin", "bad_utf8.dat"):
        err = await dev.invoke("dev_tools.read_file", {"path": binary_name})
        assert err["ok"] is False
        assert err["error"] == "binary_file_not_supported"
        assert err["read_only"] is True

    # Empty file & invalid bool arguments handled cleanly
    (root / "empty.txt").write_text("", encoding="utf-8")
    empty_res = await dev.invoke("dev_tools.read_file", {"path": "empty.txt"})
    assert empty_res["ok"] is True
    assert empty_res["content"] == ""
    assert empty_res["total_lines"] == 0
    assert empty_res["truncated"] is False
    assert empty_res["read_only"] is True

    bool_err = await dev.invoke("dev_tools.read_file", {"path": "README.md", "start_line": True})
    assert bool_err["ok"] is False
    assert bool_err["error"] == "invalid_line_range"

    # Directory & missing file rejected cleanly
    dir_err = await dev.invoke("dev_tools.read_file", {"path": "src"})
    assert dir_err["ok"] is False
    assert dir_err["error"] == "not_a_regular_file"

    missing_err = await dev.invoke("dev_tools.read_file", {"path": "nope.py"})
    assert missing_err["ok"] is False
    assert missing_err["error"] == "file_not_found"

    # Oversized multi-line file capped at dev_max_file_bytes (512)
    big_lines = root / "big_lines.txt"
    big_lines.write_text("".join(f"line_{i:04d}_abcdefghij\n" for i in range(100)), encoding="utf-8")
    big_res = await dev.invoke("dev_tools.read_file", {"path": "big_lines.txt"})
    assert big_res["ok"] is True
    assert big_res["truncated"] is True
    assert len(big_res["content"].encode("utf-8")) <= 512
    assert big_res["total_lines"] == 100

    # Single gigantic UTF-8 line (with multi-byte chars) capped at <= 512 bytes with exact total_lines=1
    mega_line = root / "mega_line.txt"
    mega_line.write_text("é" * 4000, encoding="utf-8")  # 8000 bytes, 1 line
    mega_res = await dev.invoke("dev_tools.read_file", {"path": "mega_line.txt"})
    assert mega_res["ok"] is True
    assert mega_res["truncated"] is True
    assert len(mega_res["content"].encode("utf-8")) <= 512
    assert mega_res["total_lines"] == 1
    assert mega_res["end_line"] == 1

    # Line count cap (MAX_READ_LINES = 400) enforced even when byte size fits
    dev_large_bytes = DevReadonlyToolset(
        root_dir=root,
        sandbox_config=WorkerSandboxConfig(dev_max_file_bytes=65536),
    )
    many_lines = root / "many_lines.txt"
    many_lines.write_text("".join(f"{i}\n" for i in range(500)), encoding="utf-8")
    lines_res = await dev_large_bytes.invoke("dev_tools.read_file", {"path": "many_lines.txt"})
    assert lines_res["ok"] is True
    assert lines_res["truncated"] is True
    assert lines_res["start_line"] == 1
    assert lines_res["end_line"] == MAX_READ_LINES
    assert lines_res["total_lines"] == 500


@pytest.mark.asyncio
async def test_dev_readonly_list_files_and_search_code_security_and_caps(tmp_path: Path) -> None:
    root, _outside = _build_jailed_workspace(tmp_path)
    for i in range(10):
        (root / "src" / f"mod_{i:02d}.py").write_text(
            f"# module {i}\nTARGET_TOKEN = {i}\n",
            encoding="utf-8",
        )

    dev = DevReadonlyToolset(
        root_dir=root,
        sandbox_config=WorkerSandboxConfig(dev_max_results=5),
    )

    # list_files enforces dev_max_results even if caller requests higher limit
    listed = await dev.invoke("dev_tools.list_files", {"path": ".", "limit": 999})
    assert listed["ok"] is True
    assert listed["read_only"] is True
    assert listed["truncated"] is True
    assert len(listed["files"]) == 5

    # Full listing with higher cap verifies escaped symlinks & ignored dirs are completely absent
    dev_wide = DevReadonlyToolset(
        root_dir=root,
        sandbox_config=WorkerSandboxConfig(dev_max_results=50),
    )
    all_files_res = await dev_wide.invoke("dev_tools.list_files", {"path": "."})
    assert all_files_res["ok"] is True
    files = set(all_files_res["files"])
    assert "src/app.py" in files
    assert "README.md" in files
    assert "readme_link.md" in files  # Safe internal symlink allowed
    for forbidden_entry in (
        "evil_file_link.txt",
        "evil_dir_link/secret.txt",
        "broken_outside_link",
        "loop_a",
        "loop_b",
        ".git/ignored_file.py",
        "__pycache__/ignored_file.py",
        ".venv/ignored_file.py",
        "node_modules/ignored_file.py",
    ):
        assert forbidden_entry not in files

    # Glob filter works
    py_only = await dev_wide.invoke("dev_tools.list_files", {"path": "src", "glob": "*.py"})
    assert py_only["ok"] is True
    assert all(f.endswith(".py") for f in py_only["files"])
    assert "src/app.py" in py_only["files"]

    # Traversal on list_files path rejected
    esc_list = await dev_wide.invoke("dev_tools.list_files", {"path": "../outside_secrets"})
    assert esc_list["ok"] is False
    assert esc_list["error"] == "path_outside_workspace_root"

    # search_code NEVER leaks outside secret via symlinks, binary files, or ignored dirs
    for forbidden_canary in (
        "OUTSIDE_SECRET_CANARY_999",
        "IGNORED_DIR_CANARY",
        "SECRET_BIN_CANARY",
    ):
        s_res = await dev_wide.invoke("dev_tools.search_code", {"pattern": forbidden_canary})
        assert s_res["ok"] is True
        assert s_res["matches"] == []
        assert s_res["read_only"] is True

    # search_code literal & regex + dev_max_results capping
    lit_res = await dev.invoke(
        "dev_tools.search_code",
        {"pattern": "TARGET_TOKEN", "path": "src", "literal": True, "limit": 50},
    )
    assert lit_res["ok"] is True
    assert lit_res["truncated"] is True
    assert len(lit_res["matches"]) == 5
    assert all(m["line"] == 2 for m in lit_res["matches"])

    regex_res = await dev_wide.invoke(
        "dev_tools.search_code",
        {"pattern": r"def\s+add\(", "path": "src/app.py", "literal": False},
    )
    assert regex_res["ok"] is True
    assert len(regex_res["matches"]) == 1
    assert regex_res["matches"][0]["path"] == "src/app.py"
    assert regex_res["matches"][0]["line"] == 1

    # Pattern length cap (> 256) and invalid regex handled cleanly
    too_long = await dev_wide.invoke(
        "dev_tools.search_code",
        {"pattern": "x" * (MAX_SEARCH_PATTERN_LEN + 1)},
    )
    assert too_long["ok"] is False
    assert too_long["error"] == "pattern_too_long"

    bad_regex = await dev_wide.invoke(
        "dev_tools.search_code",
        {"pattern": "[unclosed", "literal": False},
    )
    assert bad_regex["ok"] is False
    assert bad_regex["error"] == "invalid_regex_pattern"

    # Traversal on search_code path rejected
    esc_search = await dev_wide.invoke(
        "dev_tools.search_code",
        {"pattern": "OUTSIDE", "path": "evil_dir_link"},
    )
    assert esc_search["ok"] is False
    assert esc_search["error"] == "path_outside_workspace_root"


# ---------------------------------------------------------------------------
# 5. Audit Pass 1 Remediation Regressions (R1 / Contract C9.1: M1, L2b, M2)
# ---------------------------------------------------------------------------


class _FakeAsyncNetworkStream(httpcore.AsyncNetworkStream):
    """Minimal in-memory `httpcore.AsyncNetworkStream` for deterministic pinned-IP TLS tests."""

    def __init__(self, response_bytes: bytes) -> None:
        self._response_bytes = response_bytes
        self._read_pos = 0
        self.written = bytearray()
        self.tls_calls: list[dict[str, Any]] = []
        self.closed = False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        del timeout
        if self._read_pos >= len(self._response_bytes):
            return b""
        chunk = self._response_bytes[self._read_pos : self._read_pos + max_bytes]
        self._read_pos += len(chunk)
        return chunk

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        del timeout
        self.written.extend(buffer)

    async def aclose(self) -> None:
        self.closed = True

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self.tls_calls.append(
            {
                "ssl_context": ssl_context,
                "server_hostname": server_hostname,
                "timeout": timeout,
            }
        )
        return self

    def get_extra_info(self, info: str) -> Any:
        del info
        return None


class _SpyInnerNetworkBackend(httpcore.AsyncNetworkBackend):
    """Records exact `(host, port)` TCP targets without opening real sockets."""

    def __init__(self, responses: list[bytes] | None = None) -> None:
        self._responses = list(responses or [])
        self.tcp_calls: list[tuple[str, int]] = []
        self.streams: list[_FakeAsyncNetworkStream] = []

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        del timeout, local_address, socket_options
        self.tcp_calls.append((host, port))
        payload = self._responses.pop(0) if self._responses else b""
        stream = _FakeAsyncNetworkStream(payload)
        self.streams.append(stream)
        return stream

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        del path, timeout, socket_options
        raise AssertionError("connect_unix_socket must never be invoked")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@pytest.mark.asyncio
async def test_readability_fetch_trust_env_false_ignores_https_proxy_and_sets_pinned_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 / M1: `trust_env=False` ignores HTTP(S)_PROXY/.netrc and passes pinned_ip extension."""
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    seen_extensions: list[dict[str, Any]] = []
    client_trust_env_flags: list[bool] = []
    client_mounts: list[dict[Any, Any]] = []
    orig_async_client = httpx.AsyncClient

    class _SpyAsyncClient(orig_async_client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            client_trust_env_flags.append(bool(kwargs.get("trust_env", True)))
            super().__init__(*args, **kwargs)
            client_mounts.append(dict(self._mounts))

    monkeypatch.setattr(readability_fetch_mod.httpx, "AsyncClient", _SpyAsyncClient)

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_extensions.append(dict(request.extensions))
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><title>Pinned</title></head><body><p>Safe body.</p></body></html>",
        )

    async def _dns(host: str) -> list[str]:
        assert host == "public.example.com"
        return ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    # Direct helper check on resolve_and_validate_public_url
    ok, reason, ips = await resolve_and_validate_public_url(
        "https://public.example.com/article",
        dns_resolver=_dns,
    )
    assert ok is True
    assert reason == "ok"
    assert ips == ("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946")

    lit_ok, lit_reason, lit_ips = await resolve_and_validate_public_url(
        "http://93.184.216.34/index.html"
    )
    assert (lit_ok, lit_reason, lit_ips) == (True, "ok", ("93.184.216.34",))

    toolset = ReadabilityFetchToolset(
        sandbox_config=WorkerSandboxConfig(allow_live_network=True),
        http_transport=httpx.MockTransport(_handler),
        dns_resolver=_dns,
    )
    res = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://public.example.com/article"},
        job_id="proxy-test",
    )
    assert res["ok"] is True
    assert res["content"] == "Safe body."
    assert client_trust_env_flags == [False]
    assert client_mounts == [{}]
    assert seen_extensions and seen_extensions[0].get("pinned_ip") == "93.184.216.34"


@pytest.mark.asyncio
async def test_pinned_ip_network_backend_connects_to_pinned_ip_and_rejects_unpinned_or_rebound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 / M1: `_PinnedIPNetworkBackend` connects strictly to pinned public IP, preserves SNI/Host, and blocks rebinding."""
    # 1. Direct unit checks on _PinnedIPNetworkBackend
    spy_inner = _SpyInnerNetworkBackend()
    backend = _PinnedIPNetworkBackend(
        {"public.example.com": ("93.184.216.34",)},
        inner_backend=spy_inner,
    )

    # Valid pinned host (including uppercase + trailing dot) connects strictly to pinned IP
    await backend.connect_tcp("PUBLIC.EXAMPLE.COM.", 443)
    assert spy_inner.tcp_calls == [("93.184.216.34", 443)]

    # Unpinned host fails closed with httpcore.ConnectError and zero socket dials
    with pytest.raises(httpcore.ConnectError):
        await backend.connect_tcp("unpinned.example.com", 443)
    assert spy_inner.tcp_calls == [("93.184.216.34", 443)]

    # Rebound / non-public pinned IPs fail closed with httpcore.ConnectError
    for bad_ip in (
        "127.0.0.1",
        "169.254.169.254",
        "10.0.0.1",
        "::1",
        "::ffff:127.0.0.1",
        "fe80::1%eth0",
        "not-an-ip",
    ):
        bad_backend = _PinnedIPNetworkBackend(
            {"evil.example.com": (bad_ip,)},
            inner_backend=spy_inner,
        )
        with pytest.raises(httpcore.ConnectError):
            await bad_backend.connect_tcp("evil.example.com", 443)

    # Unix sockets always fail closed
    with pytest.raises(httpcore.ConnectError):
        await backend.connect_unix_socket("/var/run/docker.sock")

    assert spy_inner.tcp_calls == [("93.184.216.34", 443)]

    # 2. Full transport + TLS SNI + Host header + zero OS getaddrinfo check
    http_ok = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        b"Content-Length: 62\r\n"
        b"Connection: close\r\n"
        b"\r\n"
        b"<html><head><title>TLS OK</title></head><body>Hi!</body></html>"
    )
    tls_spy = _SpyInnerNetworkBackend(responses=[http_ok])
    tls_backend = _PinnedIPNetworkBackend(
        {"public.example.com": ("93.184.216.34",)},
        inner_backend=tls_spy,
    )
    transport = _PinnedIPAsyncTransport(pinned_backend=tls_backend)

    # Fail test immediately if OS DNS getaddrinfo is ever called during connect
    loop = asyncio.get_running_loop()

    async def _forbid_os_dns(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected second OS DNS lookup: args={args} kwargs={kwargs}")

    monkeypatch.setattr(loop, "getaddrinfo", _forbid_os_dns)

    async with httpx.AsyncClient(
        transport=transport,
        trust_env=False,
        follow_redirects=False,
        max_redirects=0,
    ) as client:
        resp = await client.get("https://public.example.com/secure")
        assert resp.status_code == 200
        assert "Hi!" in resp.text

    assert tls_spy.tcp_calls == [("93.184.216.34", 443)]
    assert len(tls_spy.streams) == 1
    stream = tls_spy.streams[0]
    assert len(stream.tls_calls) == 1
    tls_call = stream.tls_calls[0]
    assert tls_call["server_hostname"] == "public.example.com"
    assert tls_call["ssl_context"].check_hostname is True
    assert tls_call["ssl_context"].verify_mode == ssl.CERT_REQUIRED
    assert b"host: public.example.com\r\n" in stream.written.lower()

    # 3. End-to-end _fetch_live_page with self._http_transport is None + HTTPS_PROXY set + rebind redirect
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    http_redirect = (
        b"HTTP/1.1 302 Found\r\n"
        b"Location: /after-rebind\r\n"
        b"Content-Length: 0\r\n"
        b"Connection: close\r\n"
        b"\r\n"
    )
    e2e_spy = _SpyInnerNetworkBackend(responses=[http_redirect])
    monkeypatch.setattr(readability_fetch_mod, "AutoBackend", lambda: e2e_spy)

    dns_answers = [["93.184.216.34"], ["127.0.0.1"]]
    dns_calls = 0

    async def _rebinding_dns(host: str) -> list[str]:
        nonlocal dns_calls
        assert host == "rebind.example.com"
        ans = dns_answers[min(dns_calls, len(dns_answers) - 1)]
        dns_calls += 1
        return ans

    live_ts = ReadabilityFetchToolset(
        sandbox_config=WorkerSandboxConfig(allow_live_network=True),
        dns_resolver=_rebinding_dns,
    )
    rebind_res = await live_ts.invoke(
        "web_research.fetch_page",
        {"url": "https://rebind.example.com/start"},
        job_id="rebind-job",
    )
    assert rebind_res["ok"] is False
    assert rebind_res["error"] == "ssrf_blocked:dns_loopback_ip_blocked"
    assert rebind_res["provenance"] == "external_untrusted"
    assert rebind_res["context_tainted"] is True
    # Only hop 0 connected (strictly to pinned public IP 93.184.216.34); hop 1 never dialed!
    assert e2e_spy.tcp_calls == [("93.184.216.34", 443)]
    assert dns_calls == 2


@pytest.mark.asyncio
async def test_readability_fetch_title_only_html_page_charges_tokens_against_caps() -> None:
    """R1 / L2b: Title-only HTML pages charge `estimate_tokens(title[:MAX_TITLE_CHARS])`."""
    long_title = "T" * 400
    expected_capped_title = "T" * MAX_TITLE_CHARS
    expected_title_tokens = estimate_tokens(expected_capped_title)
    assert expected_title_tokens > 0

    cfg = WorkerSandboxConfig(
        research_max_tokens_per_page=100,
        research_max_ingestion_tokens=256,
    )
    toolset = ReadabilityFetchToolset(
        sandbox_config=cfg,
        fixtures={
            "https://titles.example.com/only-title": (
                f"<html><head><title>{long_title}</title></head><body></body></html>"
            ),
        },
    )

    r1 = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://titles.example.com/only-title"},
        job_id="title-job",
    )
    assert r1["ok"] is True
    assert r1["title"] == expected_capped_title
    assert r1["content"] == ""
    assert r1["tokens_estimated"] == expected_title_tokens
    assert r1["tokens_used"] == expected_title_tokens
    assert r1["tokens_used"] > 0
    assert r1["tokens_remaining"] == 256 - expected_title_tokens

    r2 = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://titles.example.com/only-title"},
        job_id="title-job",
    )
    assert r2["ok"] is True
    assert r2["tokens_used"] == expected_title_tokens * 2

    # Third fetch has remaining < expected_title_tokens -> title itself truncates to fit cap
    r3 = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://titles.example.com/only-title"},
        job_id="title-job",
    )
    assert r3["ok"] is True
    assert r3["truncated"] is True
    assert r3["tokens_used"] <= 256
    assert r3["tokens_remaining"] == 0
    assert estimate_tokens(r3["title"]) + estimate_tokens(r3["content"]) == r3["tokens_estimated"]

    # Fourth fetch blocked cleanly once cumulative job budget is exhausted
    r4 = await toolset.invoke(
        "web_research.fetch_page",
        {"url": "https://titles.example.com/only-title"},
        job_id="title-job",
    )
    assert r4["ok"] is False
    assert r4["error"] == "ingestion_budget_exceeded"
    assert r4["provenance"] == "external_untrusted"
    assert r4["context_tainted"] is True


@pytest.mark.asyncio
async def test_dev_readonly_unconfigured_root_dir_fails_closed() -> None:
    """R1 / M2: Unconfigured `DevReadonlyToolset()` constructs cleanly and fails closed on all tools."""
    for toolset in (
        DevReadonlyToolset(),
        DevReadonlyToolset(sandbox_config=WorkerSandboxConfig(dev_root_dir=None)),
        DevReadonlyToolset(sandbox_config=WorkerSandboxConfig(dev_root_dir="   ")),
    ):
        assert toolset.root_dir is None
        with pytest.raises(PermissionError, match="dev_root_dir_not_configured"):
            toolset.resolve_jailed_path(".")
        with pytest.raises(PermissionError, match="dev_root_dir_not_configured"):
            toolset.resolve_jailed_path("pyproject.toml")

        for tool_name, args in (
            ("dev_tools.list_files", {"path": "."}),
            ("dev_tools.read_file", {"path": "pyproject.toml"}),
            ("dev_tools.search_code", {"pattern": "cat-ai", "path": "."}),
        ):
            res = await toolset.invoke(tool_name, args)
            assert res == {
                "ok": False,
                "error": "dev_root_dir_not_configured",
                "read_only": True,
            }


@pytest.mark.asyncio
async def test_dev_readonly_blocks_restricted_dirs_and_secret_db_files_across_all_tools(
    tmp_path: Path,
) -> None:
    """R1 / M2: `.git/config`, `.venv/...`, `.env`, `cat_ai.db`, keys/certs blocked on every tool & symlink."""
    root, _outside = _build_jailed_workspace(tmp_path)

    # Plant sensitive files inside ignored dirs and directly inside workspace root
    (root / ".git" / "config").write_text(
        "[remote \"origin\"]\n\turl = https://ghp_FAKE_TOKEN_12345@example.com/repo.git\n",
        encoding="utf-8",
    )
    (root / ".venv" / "secrets").mkdir(parents=True)
    (root / ".venv" / "secrets" / "key.txt").write_text("VENV_SECRET_CANARY\n", encoding="utf-8")
    (root / ".env").write_text("API_SECRET=ENV_SECRET_CANARY\n", encoding="utf-8")
    (root / ".env.production").write_text("PROD_SECRET=ENV_PROD_CANARY\n", encoding="utf-8")
    (root / "cat_ai.db").write_text("DB_FILE_CANARY\n", encoding="utf-8")
    (root / "cat_ai.db-wal").write_text("DB_WAL_CANARY\n", encoding="utf-8")
    (root / "cat_ai.sqlite3").write_text("SQLITE3_CANARY\n", encoding="utf-8")
    (root / "cat_ai.sqlite3-shm").write_text("SQLITE3_SHM_CANARY\n", encoding="utf-8")
    (root / "certs").mkdir()
    (root / "certs" / "server.pem").write_text("PEM_SECRET_CANARY\n", encoding="utf-8")
    (root / "certs" / "tls.key").write_text("KEY_SECRET_CANARY\n", encoding="utf-8")

    # Safe Python file whose name merely contains `sqlite` must remain readable
    (root / "src" / "sqlite_helper.py").write_text("def open_db() -> None:\n    pass\n", encoding="utf-8")

    # Symlinks trying to smuggle restricted files/dirs under innocent names (and vice versa)
    os.symlink(root / ".git" / "config", root / "innocent_git_cfg.txt")
    os.symlink(root / ".venv", root / "innocent_venv_dir")
    os.symlink(root / ".env", root / "innocent_env.txt")
    os.symlink(root / "cat_ai.db", root / "innocent_db.txt")
    os.symlink(root / "README.md", root / ".env.link")

    dev = DevReadonlyToolset(root_dir=root, sandbox_config=WorkerSandboxConfig(dev_max_results=50))

    # 1. Direct restricted directory paths & symlinks blocked across resolve, read, search, list
    restricted_dir_paths = [
        ".git",
        ".git/config",
        ".git/../README.md",
        ".venv",
        ".venv/secrets/key.txt",
        "__pycache__/ignored_file.py",
        "node_modules/ignored_file.py",
        "innocent_git_cfg.txt",
        "innocent_venv_dir",
        "innocent_venv_dir/secrets/key.txt",
        str(root / ".git" / "config"),
    ]
    for path in restricted_dir_paths:
        with pytest.raises(PermissionError, match="path_in_restricted_directory"):
            dev.resolve_jailed_path(path)
        r_read = await dev.invoke("dev_tools.read_file", {"path": path})
        assert r_read == {"ok": False, "error": "path_in_restricted_directory", "read_only": True}
        r_search = await dev.invoke("dev_tools.search_code", {"pattern": "a", "path": path})
        assert r_search == {"ok": False, "error": "path_in_restricted_directory", "read_only": True}
        r_list = await dev.invoke("dev_tools.list_files", {"path": path})
        assert r_list == {"ok": False, "error": "path_in_restricted_directory", "read_only": True}

    # 2. Sensitive secret/DB files & symlinks blocked across resolve, read, search, list
    restricted_file_paths = [
        ".env",
        ".env.production",
        ".env.link",
        "cat_ai.db",
        "cat_ai.db-wal",
        "cat_ai.sqlite3",
        "cat_ai.sqlite3-shm",
        "certs/server.pem",
        "certs/tls.key",
        "innocent_env.txt",
        "innocent_db.txt",
        str(root / ".env"),
    ]
    for path in restricted_file_paths:
        with pytest.raises(PermissionError, match="path_in_restricted_file"):
            dev.resolve_jailed_path(path)
        r_read = await dev.invoke("dev_tools.read_file", {"path": path})
        assert r_read == {"ok": False, "error": "path_in_restricted_file", "read_only": True}
        r_search = await dev.invoke("dev_tools.search_code", {"pattern": "CANARY", "path": path})
        assert r_search == {"ok": False, "error": "path_in_restricted_file", "read_only": True}

    # 3. Workspace-wide list_files & search_code never expose any restricted file/dir or canary
    listed = await dev.invoke("dev_tools.list_files", {"path": "."})
    assert listed["ok"] is True
    listed_set = set(listed["files"])
    assert "src/app.py" in listed_set
    assert "src/sqlite_helper.py" in listed_set
    for forbidden in (
        ".git/config",
        ".venv/secrets/key.txt",
        ".env",
        ".env.production",
        ".env.link",
        "cat_ai.db",
        "cat_ai.db-wal",
        "cat_ai.sqlite3",
        "cat_ai.sqlite3-shm",
        "certs/server.pem",
        "certs/tls.key",
        "innocent_git_cfg.txt",
        "innocent_env.txt",
        "innocent_db.txt",
    ):
        assert forbidden not in listed_set

    for secret_canary in (
        "ghp_FAKE_TOKEN_12345",
        "VENV_SECRET_CANARY",
        "ENV_SECRET_CANARY",
        "ENV_PROD_CANARY",
        "DB_FILE_CANARY",
        "DB_WAL_CANARY",
        "SQLITE3_CANARY",
        "SQLITE3_SHM_CANARY",
        "PEM_SECRET_CANARY",
        "KEY_SECRET_CANARY",
    ):
        s_res = await dev.invoke("dev_tools.search_code", {"pattern": secret_canary, "path": "."})
        assert s_res["ok"] is True
        assert s_res["matches"] == []

    # Legitimate code file containing `sqlite` in filename still reads cleanly
    ok_read = await dev.invoke("dev_tools.read_file", {"path": "src/sqlite_helper.py"})
    assert ok_read["ok"] is True
    assert "def open_db()" in ok_read["content"]


@pytest.mark.asyncio
async def test_dev_readonly_search_code_bounds_redos_patterns_and_caps_line_and_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    R1 / M2: ReDoS patterns finish in < 50ms while legitimate code regexes match cleanly. Since
    refactor C4 (M1-P3) regex search runs on RE2: classic ReDoS shapes complete in linear time,
    and constructs RE2 does not implement are rejected as `unsupported_regex_pattern`.
    """
    root = tmp_path / "repo"
    root.mkdir()
    (root / "target.py").write_text(
        "def compute_total(x: int) -> int:\n"
        "    return x + 1\n"
        f"{'a' * 40}!\n"
        f"{'x' * (MAX_SEARCH_LINE_CHARS + 500)}PAST_4096_CANARY\n"
        "BEFORE_4096_CANARY\n",
        encoding="utf-8",
    )
    (root / "second.py").write_text("SECOND_FILE_MARKER = 1\n", encoding="utf-8")

    dev = DevReadonlyToolset(root_dir=root)

    # 1. ReDoS patterns complete (RE2) or are rejected as unsupported, in < 50ms
    unsupported = {r"([a-z]+)\1+", r"(a)(?(1)b+|c+)", r"(?:(?=a)a)+"}
    unsafe_patterns = [
        r"(a+)+$",
        r"(a|aa)+$",
        r"([a-zA-Z]+)*$",
        r"(a+){2,10}$",
        r"([a-z]+)\1+",
        r"(a)(?(1)b+|c+)",
        r"(?:(?=a)a)+",
        r".*a.*b.*c.*d",
        r"a+a+b",
        r"(a+)(a+)",
        r".*a.*c",
        ("a?" * 25) + ("a" * 25),
    ]
    for bad_pat in unsafe_patterns:
        t0 = time.perf_counter()
        res = await dev.invoke(
            "dev_tools.search_code",
            {"pattern": bad_pat, "path": ".", "literal": False},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if bad_pat in unsupported:
            assert res == {"ok": False, "error": "unsupported_regex_pattern", "read_only": True}
        else:
            assert res["ok"] is True, f"Pattern {bad_pat!r} failed: {res!r}"
        assert elapsed_ms < 50.0, f"Pattern {bad_pat!r} took {elapsed_ms:.2f}ms (expected < 50ms)"

    # 2. Legitimate code regexes still match cleanly
    legit_res = await dev.invoke(
        "dev_tools.search_code",
        {"pattern": r"def\s+[a-z_]+\(", "path": ".", "literal": False},
    )
    assert legit_res["ok"] is True
    assert legit_res["read_only"] is True
    assert len(legit_res["matches"]) == 1
    assert legit_res["matches"][0]["path"] == "target.py"
    assert legit_res["matches"][0]["line"] == 1
    assert "def compute_total(" in legit_res["matches"][0]["text"]

    # 3. Per-line scan length cap (4096 chars) enforced
    past_res = await dev.invoke(
        "dev_tools.search_code",
        {"pattern": r"PAST_4096_CANARY", "path": "target.py", "literal": False},
    )
    assert past_res["ok"] is True
    assert past_res["matches"] == []

    before_res = await dev.invoke(
        "dev_tools.search_code",
        {"pattern": r"BEFORE_4096_CANARY", "path": "target.py", "literal": False},
    )
    assert before_res["ok"] is True
    assert len(before_res["matches"]) == 1

    # 4. Wall-clock search budget (2.0s) deterministically truncates when clock exceeds deadline
    clock_ticks = iter([100.0, 100.5, 103.0, 103.0, 103.0])
    monkeypatch.setattr(dev_readonly_mod.time, "monotonic", lambda: next(clock_ticks, 103.0))
    budget_res = await dev.invoke(
        "dev_tools.search_code",
        {"pattern": r"def\s+[a-z_]+\(", "path": ".", "literal": False},
    )
    assert budget_res["ok"] is True
    assert budget_res["truncated"] is True


# ---------------------------------------------------------------------------
# 6. Audit Pass 2 Remediation Regressions (R9 / Contract C10.1: M1-P2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dev_readonly_search_code_bounds_pass2_redos_bypasses_and_allows_legit_regexes(
    tmp_path: Path,
) -> None:
    """
    R9 / C10.1 / M1-P2: all 7 Pass 2 ReDoS bypasses + cousins finish in < 50ms while legit code
    regexes pass. Since refactor C4 (M1-P3) they run on RE2 and complete in linear time, except
    the constructs RE2 does not implement (lookaround, atomic groups, `\\u` escapes), which are
    rejected as `unsupported_regex_pattern`.
    """
    root = tmp_path / "repo"
    root.mkdir()
    # Include a 4001-char adversarial line so any AST bypass would immediately stall re.search
    (root / "sample.py").write_text(
        f"{'a' * 4000}!\n"
        "class WidgetController:\n"
        "    # TODO: check foo::bar and HACK fallback\n"
        "    async def get_status(self) -> str:\n"
        "        return '2026-12-19'\n"
        "    def compute_value(self, x: int) -> int:\n"
        "        return x\n"
        "    async def set_mode(self) -> None:\n"
        "        pass\n"
        "    def add_bar(self) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )

    dev = DevReadonlyToolset(root_dir=root)

    # 1. All 7 Pass 2 audit bypasses + cousins must complete or be rejected in < 50ms
    unsupported = {
        r"(?=\w+a\w+a\w+$)",
        r"(?=foo)bar",
        r"(?!foo)bar",
        r"(?!)",
        r"(?<=foo)bar",
        r"(?<!foo)bar",
        r"\w+(?>a)\w+$",
        r"(?i)[a-z]+\u212a[a-z]+$",
        r"(?i)[a-z]+\u0130[a-z]+$",
    }
    pass2_unsafe_patterns = [
        # 7 exact Pass 2 audit bypasses (M1-P2)
        "(a|a)" * 30 + "$",
        "(a|aa)" * 32 + "$",
        "((a|a)|(a|a))" * 15 + "$",
        r"\w+a\w+a\w+$",
        r"[a-z]+a[a-z]+a[a-z]+$",
        r"(?=\w+a\w+a\w+$)",
        "[a-z]{1,32}a" * 5 + "$",
        # Required C10.1 cousins
        r"\w+(?:a)\w+$",
        r"\w+a{2}\w+$",
        "a?" * 10,
        # Unconditional lookaround & empty negative lookaround (FAILURE) rejections
        r"(?=foo)bar",
        r"(?!foo)bar",
        r"(?!)",
        r"(?<=foo)bar",
        r"(?<!foo)bar",
        # Global BRANCH caps (branch_nodes > 2, branch_product > 8)
        r"(a|aa)(b|bb)(c|cc)",
        r"(aa|bb|cc)(dd|ee|ff)",
        r"(aa|bb|cc|dd|ee|ff|gg|hh|ii)",
        # Overlap threaded across groups, atomic groups, branches, zero repeats, anchors, nullables, Unicode IGNORECASE
        r"\w+(a)\w+$",
        r"\w+(?>a)\w+$",
        r"\w+(?:!|a)\w+$",
        r"\w+(?:a!|aa)\w+$",
        r"\w+!{0}\w+$",
        r"\w+\B\w+$",
        r"\w+\s*\w+$",
        r"(a+)?(a+)?$",
        r"(?i)[a-z]+\u212a[a-z]+$",
        r"(?i)[a-z]+\u0130[a-z]+$",
        # Combined branching x optional x looping repeat amplification
        r"a?a?a?a?a?(?:a|aa|aaa|aaaa)(?:a|aa)a*$",
        r"a*(?:a|aa|aaa|aaaa)(?:a|aa)a?a?a?a?a?$",
        r"a*a?a?a?a?a?$",
    ]

    for bad_pat in pass2_unsafe_patterns:
        t0 = time.perf_counter()
        res = await dev.invoke(
            "dev_tools.search_code",
            {"pattern": bad_pat, "path": ".", "literal": False},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if bad_pat in unsupported:
            assert res == {"ok": False, "error": "unsupported_regex_pattern", "read_only": True}
        else:
            assert res["ok"] is True, f"Pattern {bad_pat!r} failed: {res!r}"
        assert elapsed_ms < 50.0, f"Pattern {bad_pat!r} took {elapsed_ms:.2f}ms (expected < 50ms)"

    # 2. Legitimate code search regexes still pass and match cleanly
    legitimate_expectations: list[tuple[str, int, str]] = [
        (r"def\s+[a-z_]+\(", 4, "compute_value("),
        (r"class\s+\w+", 1, "class WidgetController:"),
        (r"TODO|FIXME|HACK", 1, "TODO"),
        (r"foo::bar", 1, "foo::bar"),
        (r"async\s+def\s+(?:get|set)_\w+\(", 2, "async def get_status("),
        (r"[0-9]+-[0-9]+-[0-9]+", 1, "2026-12-19"),
        # Boundary legit patterns (branch_nodes=2, branch_product=8; optional prefix before repeat)
        (r"(?:get|set|del|add)_(?:foo|bar)", 1, "add_bar"),
        (r"(?:async\s+)?def\s+\w+\(", 4, "def compute_value("),
    ]

    for pat, expected_count, expected_substr in legitimate_expectations:
        res = await dev.invoke(
            "dev_tools.search_code",
            {"pattern": pat, "path": ".", "literal": False},
        )
        assert res["ok"] is True, f"Legitimate pattern {pat!r} unexpectedly failed: {res!r}"
        assert res["read_only"] is True
        assert len(res["matches"]) == expected_count, (
            f"Pattern {pat!r} expected {expected_count} matches, got {res['matches']!r}"
        )
        assert any(expected_substr in m["text"] for m in res["matches"]), (
            f"Pattern {pat!r} missing {expected_substr!r} in {res['matches']!r}"
        )
