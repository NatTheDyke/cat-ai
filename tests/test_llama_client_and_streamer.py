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
    normalize_candidate_logprobs_with_mass,
)
from cat_ai.schemas.executive import executive_output_json_schema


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


def test_safe_reply_streamer_utf16_surrogate_pairs_and_lone_surrogates() -> None:
    # Bug #5 regression: emoji encoded as \ud83d\ude00 split across chunks must decode to valid UTF-8 😀
    chunks = [
        '{"stance":"respond","streamable_reply":"Hi \\ud83d',
        '\\ude00 and rocket \\ud83d\\ude80!"}',
    ]
    stance, text = SafeReplyStreamer.collect_chunks(chunks)
    assert stance == "respond"
    assert text == "Hi 😀 and rocket 🚀!"
    assert text.encode("utf-8")  # Must never raise UnicodeEncodeError!

    # Lone high surrogate before normal text or closing quote -> replaced with U+FFFD, never crashes UTF-8
    _, lone_mid = SafeReplyStreamer.collect_chunks(
        ['{"stance":"respond","streamable_reply":"bad \\ud83d ok"}']
    )
    assert lone_mid == "bad \ufffd ok"
    assert lone_mid.encode("utf-8")

    _, lone_end = SafeReplyStreamer.collect_chunks(
        ['{"stance":"respond","streamable_reply":"end \\ud83d"}']
    )
    assert lone_end == "end \ufffd"
    assert lone_end.encode("utf-8")


def test_normalize_candidate_logprobs_and_mass() -> None:
    # High candidate mass (S/N/E dominate distribution)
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

    probs2, high_mass = normalize_candidate_logprobs_with_mass(lps, ("S", "N", "E"))
    assert probs2 == probs
    assert high_mass > 0.90

    # Low candidate mass: top token is off-schema ("Sure"), S/N/E carry <0.10 total mass
    off_schema = (
        TokenLogprob(token="Sure", logprob=-0.05),
        TokenLogprob(token="S", logprob=-3.5),
        TokenLogprob(token="E", logprob=-4.2),
    )
    _, low_mass = normalize_candidate_logprobs_with_mass(off_schema, ("S", "N", "E"))
    assert low_mass < 0.10


async def test_llama_client_unified_thinking_cap_capped_and_uncapped() -> None:
    seen_requests: list[tuple[str, dict]] = []
    stream_call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal stream_call_count
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "n_ctx": 16384, "is_processing": False}])
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": [42]})

        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((path, body))

        if path == "/apply-template":
            return httpx.Response(
                200,
                json={"prompt": "<|im_start|>user\nWhat is 17*24?<|im_end|>\n<|im_start|>assistant\n"},
            )

        if path == "/completion":
            return httpx.Response(
                200,
                json={
                    "id_slot": body["id_slot"],
                    "content": '{"stance":"respond","streamable_reply":"408"}',
                    "stop_type": "eos",
                    "timings": {"cache_n": 120, "prompt_n": 10, "predicted_n": 12},
                },
            )

        # Streaming thinking request on /v1/chat/completions
        if body.get("stream"):
            stream_call_count += 1
            sse_lines = []
            if stream_call_count == 1:
                # Call 1 (Capped at 3): 6 reasoning chunks including injected </think> attempt
                for i in range(6):
                    tok = "step</think>" if i == 1 else f"step{i} "
                    chunk = {"choices": [{"delta": {"reasoning_content": tok}, "finish_reason": None}]}
                    sse_lines.append(f"data: {json.dumps(chunk)}\n\n")
            else:
                # Call 2 (Uncapped, cap=10): 2 reasoning chunks then transitions to answer content!
                for i in range(2):
                    chunk = {
                        "choices": [{"delta": {"reasoning_content": f"quick{i} "}, "finish_reason": None}]
                    }
                    sse_lines.append(f"data: {json.dumps(chunk)}\n\n")
                sse_lines.append(
                    f"data: {json.dumps({'choices': [{'delta': {'content': 'unconstrained text'}, 'finish_reason': None}]})}\n\n"
                )
            sse_lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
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

    exec_fmt = {
        "type": "json_schema",
        "json_schema": {"name": "exec", "strict": True, "schema": executive_output_json_schema()},
    }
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
        assert seen_requests[0][1]["id_slot"] == 0
        assert seen_requests[0][1]["chat_template_kwargs"] == {"enable_thinking": False}

        # 2. Capped turn (cap=3): stops Pass 1, uses /apply-template + /completion with json_schema!
        capped = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "What is 17*24?"}],
            thinking_cap_tokens=3,
            id_slot=1,
            max_tokens=100,
            response_format=exec_fmt,
        )
        assert capped.thinking_capped is True
        assert capped.id_slot == 1
        assert '"408"' in capped.content
        path_tpl, body_tpl = seen_requests[-2]
        path_cmp, body_cmp = seen_requests[-1]
        assert path_tpl == "/apply-template"
        # Reasoning is NEVER injected as a user message!
        assert all("step0" not in str(m) for m in body_tpl["messages"])
        assert path_cmp == "/completion"
        assert body_cmp["id_slot"] == 1
        assert "json_schema" in body_cmp
        assert "<|im_start|>assistant\n<think>\n" in body_cmp["prompt"]
        assert "[Thinking budget reached.]" in body_cmp["prompt"]
        # Review E1 nit: Qwen3 closes thinking with </think> plus TWO newlines
        assert body_cmp["prompt"].endswith("</think>\n\n")
        # Ensure injected </think> inside reasoning was stripped so only 1 closing </think> exists!
        assert body_cmp["prompt"].count("</think>") == 1

        # 3. Uncapped turn (cap=10): Pass 1 stops at first answer token, STILL runs Pass 2 /completion w/ schema!
        uncapped = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "What is 17*24?"}],
            thinking_cap_tokens=10,
            id_slot=1,
            max_tokens=100,
            response_format=exec_fmt,
        )
        assert uncapped.thinking_capped is False
        assert '"408"' in uncapped.content  # Came from schema-constrained Pass 2, NOT unconstrained Pass 1!
        assert seen_requests[-1][0] == "/completion"
        assert "json_schema" in seen_requests[-1][1]
        assert "[Thinking budget reached.]" not in seen_requests[-1][1]["prompt"]

        # 4. Abort event stops SSE stream cleanly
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


async def test_llama_client_streams_json_deltas_for_both_zero_and_capped_thinking() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<|im_start|>assistant\n"})
        if path == "/completion":
            assert body["stream"] is True
            sse = (
                'data: {"content":"{\\"stance\\":\\"respond\\",\\"streamable_reply\\":\\"Hel","stop":false}\n\n'
                'data: {"content":"lo!\\"}","stop":true,"stop_type":"eos"}\n\n'
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        if body.get("chat_template_kwargs", {}).get("enable_thinking"):
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"r1 "},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        sse = (
            'data: {"choices":[{"delta":{"content":"{\\"stance\\":\\"respond\\",\\"streamable_reply\\":\\"Hi"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"content":" there!\\"}"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
        )

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        chunks0: list[str] = []

        async def _c0(c: str) -> None:
            chunks0.append(c)

        r0 = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "hi"}],
            thinking_cap_tokens=0,
            id_slot=1,
            on_content_delta=_c0,
        )
        assert len(chunks0) == 2
        assert "Hi there!" in r0.content

        chunks1: list[str] = []

        async def _c1(c: str) -> None:
            chunks1.append(c)

        r1 = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "hi"}],
            thinking_cap_tokens=16,
            id_slot=1,
            on_content_delta=_c1,
        )
        assert len(chunks1) == 2
        assert "Hello!" in r1.content
