"""Unit tests for LlamaServerClient (MockTransport) and SafeReplyStreamer."""

from __future__ import annotations

import asyncio
import json

import httpx

from cat_ai.runtime.json_streamer import SafeReplyStreamer
from cat_ai.runtime.llama_client import (
    LlamaServerClient,
    TokenLogprob,
    normalize_candidate_logprobs,
)


def test_safe_reply_streamer_streams_only_tool_free_stances() -> None:
    # Tool-free streamable stance: emits incrementally across split escapes & unicode
    chunks = [
        '{"stan',
        'ce": "respond", "streamable_rep',
        'ly": "Hello \\"Alice\\"\\nTemp: 27\\u00b0F!',
        '", "goal_op": "none"}',
    ]
    stance, text = SafeReplyStreamer.collect_chunks(chunks)
    assert stance == "respond"
    assert text == 'Hello "Alice"\nTemp: 27°F!'

    # Tool-executing stance: MUST block every single character even if model tries to leak text
    blocked_chunks = [
        '{"stance": "execute_tools", ',
        '"streamable_reply": "I already set the thermostat to 70!", ',
        '"direct_tool_calls": []}',
    ]
    streamer = SafeReplyStreamer()
    emitted = "".join(streamer.feed(c) for c in blocked_chunks)
    assert streamer.stance == "execute_tools"
    assert streamer.blocked is True
    assert emitted == ""

    # Null reply emits empty cleanly
    stance_obs, text_obs = SafeReplyStreamer.collect_chunks(
        ['{"stance": "ack_and_work", "streamable_reply": null}']
    )
    assert stance_obs == "ack_and_work"
    assert text_obs == ""


def test_normalize_candidate_logprobs() -> None:
    lps = (
        TokenLogprob(token="S", logprob=-0.1),
        TokenLogprob(token="N", logprob=-2.5),
        TokenLogprob(token="E", logprob=-3.0),
        TokenLogprob(token="X", logprob=-4.0),
    )
    probs = normalize_candidate_logprobs(lps, ("S", "N", "E"))
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert probs["S"] > 0.85
    assert probs["N"] > probs["E"]


async def test_llama_client_id_slot_logprobs_and_thinking_cap_fallback() -> None:
    seen_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "n_ctx": 16384, "is_processing": False}])
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [42]})

        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)

        # Streaming thinking request (triggers client cap abort at 3 chunks)
        if body.get("stream"):
            sse_lines = []
            for i in range(6):
                chunk = {
                    "choices": [
                        {"delta": {"reasoning_content": f"step{i} "}, "finish_reason": None}
                    ]
                }
                sse_lines.append(f"data: {json.dumps(chunk)}\n\n")
            sse_lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )

        # Non-streaming continuation or micro-gate
        if body.get("continue_final_message"):
            return httpx.Response(
                200,
                json={
                    "id_slot": body["id_slot"],
                    "choices": [
                        {
                            "message": {"content": '{"stance":"respond","streamable_reply":"408"}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "timings": {"cache_n": 120, "prompt_n": 10, "predicted_n": 12},
                },
            )

        return httpx.Response(
            200,
            json={
                "id_slot": body["id_slot"],
                "choices": [
                    {
                        "message": {"content": "S"},
                        "finish_reason": "length",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "S",
                                    "logprob": -0.05,
                                    "top_logprobs": [
                                        {"token": "S", "logprob": -0.05},
                                        {"token": "N", "logprob": -3.1},
                                        {"token": "E", "logprob": -4.2},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "timings": {"cache_n": 80, "prompt_n": 15, "predicted_n": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    async with LlamaServerClient(base_url="http://mock", transport=transport) as client:
        assert (await client.health())["status"] == "ok"
        assert len(await client.tokenize("S")) == 1

        # 1. Explicit id_slot=0 + logprobs
        gate = await client.chat_complete(
            messages=[{"role": "user", "content": "hi"}],
            id_slot=0,
            max_tokens=1,
            temperature=1.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
        )
        assert gate.id_slot == 0
        assert gate.timings.cache_n == 80
        assert seen_requests[0]["id_slot"] == 0
        assert seen_requests[0]["chat_template_kwargs"] == {"enable_thinking": False}

        # 2. Client 3-step thinking cap triggers at 3 chunks and continues on SAME id_slot=1
        capped = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "What is 17*24?"}],
            thinking_cap_tokens=3,
            id_slot=1,
            max_tokens=100,
        )
        assert capped.thinking_capped is True
        assert capped.id_slot == 1
        assert '"408"' in capped.content
        assert seen_requests[-1]["id_slot"] == 1
        assert seen_requests[-1]["continue_final_message"] is True
        assert "</think>" in seen_requests[-1]["messages"][-1]["content"]

        # 3. Abort event stops SSE stream cleanly
        abort = asyncio.Event()
        abort.set()
        deltas = [
            d
            async for d in client.chat_stream(
                messages=[{"role": "user", "content": "essay"}],
                id_slot=2,
                abort_event=abort,
            )
        ]
        assert deltas == []
