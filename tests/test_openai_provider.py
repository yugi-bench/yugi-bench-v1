"""OpenAI / vLLM provider: request shape, window-bound output, streaming,
overflow and identity classification.

Every test runs against a local stub of ``/chat/completions`` so the
paths that decide a published number — what a ``length`` finish means,
when a 400 is a capability result rather than a harness failure, that a
different served model is never scored as the requested one — are
exercised on demand rather than discovered mid-sweep.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("openai")

from providers.openai import (  # noqa: E402
    ModelSubstituted,
    OpenAIToolProvider,
    VLLMToolProvider,
    _to_openai_messages,
    collect_stream,
    is_context_overflow_message,
)

MODEL = "Qwen/Qwen3.8-27B"

TOOLS = [
    {
        "name": "select_idlecmd",
        "description": "Choose an idle-phase command.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "index": {"type": "integer"}},
            "required": ["command"],
        },
    }
]


def _completion(
    model: str = MODEL,
    with_tool_call: bool = True,
    finish: str | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    reasoning: str = "thinking about it",
) -> dict:
    msg: dict = {"role": "assistant", "content": "", "reasoning_content": reasoning}
    if with_tool_call:
        msg["tool_calls"] = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "select_idlecmd",
                    "arguments": json.dumps({"command": "summon", "index": 1}),
                },
            }
        ]
    return {
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "model": model,
        "system_fingerprint": "vllm-0.23.0-tp2-test",
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": finish or ("tool_calls" if with_tool_call else "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": 15},
        },
    }


def _overflow_400(prompt_tokens: int = 262145) -> dict:
    # LiteLLM wrapping vLLM, verbatim shape observed 2026-09-03.
    inner = (
        "This model's maximum context length is 262144 tokens. However, you "
        f"requested 0 output tokens and your prompt contains at least {prompt_tokens} "
        "input tokens, for a total of at least 262145 tokens."
    )
    return {
        "error": {
            "message": "litellm.ContextWindowExceededError: litellm.BadRequestError: "
            "ContextWindowExceededError: Hosted_vllmException - "
            + json.dumps({"error": {"message": inner, "type": "BadRequestError", "code": 400}}),
            "type": None,
            "param": None,
            "code": "400",
        }
    }


def _sse(chunks: list[dict]) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def _stream_script(model: str = MODEL, finish: str = "tool_calls") -> str:
    base = {"id": "chatcmpl-s", "object": "chat.completion.chunk", "model": model}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {**base, "choices": [{"index": 0, "delta": {"reasoning_content": "We "}}]},
        {**base, "choices": [{"index": 0, "delta": {"reasoning_content": "summon."}}]},
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_s1",
                                "type": "function",
                                "function": {"name": "select_idlecmd", "arguments": ""},
                            }
                        ]
                    },
                }
            ],
        },
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"arguments": '{"command": "sum'}}]
                    },
                }
            ],
        },
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"arguments": 'mon", "index": 2}'}}]
                    },
                }
            ],
        },
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        {
            **base,
            "choices": [],
            "usage": {
                "prompt_tokens": 336,
                "completion_tokens": 121,
                "total_tokens": 457,
                "completion_tokens_details": {"reasoning_tokens": 78},
            },
        },
    ]
    return _sse(chunks)


class _Stub:
    """A scripted endpoint.  ``script`` is a list of (status, body) pairs
    consumed one per request; the last entry repeats once exhausted.  A
    ``str`` body is sent verbatim as an SSE stream."""

    def __init__(self, script):
        self.script = list(script)
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self._i = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append(json.loads(self.rfile.read(n) or b"{}"))
                outer.headers.append({k.lower(): v for k, v in self.headers.items()})
                status, body = outer.script[min(outer._i, len(outer.script) - 1)]
                outer._i += 1
                self.send_response(status)
                if isinstance(body, str):
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    payload = body
                else:
                    self.send_header("Content-Type", "application/json")
                    payload = json.dumps(body)
                self.send_header("x-stub", "1")
                self.send_header("x-litellm-model-id", "deadbeef")
                self.end_headers()
                self.wfile.write(payload.encode())

        self._srv = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_port}"
        self._t = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._t.start()

    def close(self):
        self._srv.shutdown()
        self._srv.server_close()


@pytest.fixture
def stub():
    made: list[_Stub] = []

    def _make(script):
        s = _Stub(script)
        made.append(s)
        return s

    yield _make
    for s in made:
        s.close()


def _provider(url: str, **kw) -> VLLMToolProvider:
    kw.setdefault("max_tokens", None)
    kw.setdefault("temperature", 1.0)
    return VLLMToolProvider(model=MODEL, api_key="test-fake-key", base_url=url, **kw)


def _respond(p, tools=TOOLS):
    return p.respond("sys", [{"role": "user", "content": "go"}], tools)


# ------------------------------------------------------------- request ------


def test_window_bound_request_omits_max_tokens_seed_and_top_p(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _completion())])
    p = _provider(s.url, reasoning_effort="xhigh", extra_body={"top_k": 20})
    turn = _respond(p)
    req = s.requests[0]
    assert "max_tokens" not in req
    assert "seed" not in req
    assert "top_p" not in req
    assert req["reasoning_effort"] == "xhigh"
    assert req["top_k"] == 20
    assert req["temperature"] == 1.0
    assert req["tools"][0]["function"]["name"] == "select_idlecmd"
    assert "stream" not in req
    assert turn.tool_calls[0].arguments == {"command": "summon", "index": 1}
    assert turn.stop_reason == "tool_calls"
    assert turn.usage["reasoning_tokens"] == 15
    assert "max_tokens_sent" not in turn.usage
    assert turn.response_headers["x-stub"] == "1"
    assert turn.response_headers["x-litellm-model-id"] == "deadbeef"
    assert turn.provider_data["reasoning_content"] == "thinking about it"
    served = turn.provider_data["served"]
    assert served["system_fingerprint"] == "vllm-0.23.0-tp2-test"
    assert served["finish_reason"] == "tool_calls"
    assert served["max_tokens_sent"] is None and served["streamed"] is False
    assert turn.raw_dict["max_tokens_sent"] is None


def test_capped_request_sends_cap_seed_top_p_and_records_cap(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _completion())])
    p = _provider(s.url, max_tokens=65536, seed=7, top_p=0.95)
    turn = _respond(p)
    req = s.requests[0]
    assert req["max_tokens"] == 65536
    assert req["seed"] == 7
    assert req["top_p"] == 0.95
    assert turn.usage["max_tokens_sent"] == 65536


def test_empty_tool_list_is_omitted_and_effort_off_is_omitted(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _completion(with_tool_call=False))])
    p = _provider(s.url, reasoning_effort="off")
    turn = p.complete("hello", system="sys")
    req = s.requests[0]
    assert "tools" not in req
    assert "reasoning_effort" not in req
    assert turn.tool_calls == [] and turn.stop_reason == "stop"


def test_max_tokens_zero_means_window_bound():
    p = _provider("http://127.0.0.1:9", max_tokens=0)
    assert p.max_tokens is None
    assert p.provider_config_for_log()["max_tokens"] is None


# ----------------------------------------------------------- roundtrip ------


def test_reasoning_roundtrip_reattaches_reasoning_content_and_can_be_off():
    msgs = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "text": "",
            "tool_calls": [{"id": "c1", "name": "select_idlecmd", "arguments": {"index": 1}}],
            "provider_data": {"reasoning_content": "chain"},
        },
        {"role": "tool", "tool_call_id": "c1", "content": "{}", "is_error": False},
    ]
    on = _to_openai_messages("sys", msgs, reasoning_roundtrip=True)
    assert on[0] == {"role": "system", "content": "sys"}
    assert on[2]["reasoning_content"] == "chain"
    assert on[2]["tool_calls"][0]["function"]["arguments"] == json.dumps({"index": 1})
    assert on[3]["role"] == "tool"
    off = _to_openai_messages("sys", msgs, reasoning_roundtrip=False)
    assert "reasoning_content" not in off[2]


# ------------------------------------------------------------ overflow ------


def test_context_overflow_400_becomes_a_turn_not_an_exception(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(400, _overflow_400())])
    p = _provider(s.url)
    turn = _respond(p)
    assert turn.stop_reason == "context_overflow"
    assert turn.tool_calls == []
    assert "maximum context length" in turn.raw_dict["context_exhausted"]
    assert "maximum context length" in turn.provider_data["served"]["error"]
    assert len(s.requests) == 1


def test_other_400s_still_raise(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(400, {"error": {"message": "Unexpected reasoning effort high.", "code": 400}})])
    p = _provider(s.url, reasoning_effort="high")
    with pytest.raises(Exception) as ei:
        _respond(p)
    assert "reasoning effort" in str(ei.value)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("This model's maximum context length is 262144 tokens.", True),
        ("litellm.ContextWindowExceededError: ...", True),
        ("Unexpected reasoning effort high.", False),
        ("max_tokens=9000000 cannot be greater than max_model_len", False),
    ],
)
def test_overflow_message_classifier(text, expected):
    assert is_context_overflow_message(text) is expected


def test_length_is_context_overflow_when_window_bound(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub(
        [
            (
                200,
                _completion(
                    with_tool_call=False,
                    finish="length",
                    prompt_tokens=250000,
                    completion_tokens=12144,
                ),
            )
        ]
    )
    turn = _respond(_provider(s.url))
    assert turn.stop_reason == "context_overflow"


def test_length_is_output_cap_when_capped_below_the_window(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub(
        [
            (
                200,
                _completion(
                    with_tool_call=False,
                    finish="length",
                    prompt_tokens=1000,
                    completion_tokens=4096,
                ),
            )
        ]
    )
    turn = _respond(_provider(s.url, max_tokens=4096, context_limit=262144))
    assert turn.stop_reason == "length"


def test_length_under_a_cap_that_still_hit_the_window_is_overflow(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub(
        [
            (
                200,
                _completion(
                    with_tool_call=False,
                    finish="length",
                    prompt_tokens=200000,
                    completion_tokens=62144,
                ),
            )
        ]
    )
    turn = _respond(_provider(s.url, max_tokens=65536, context_limit=262144))
    assert turn.stop_reason == "context_overflow"


# ------------------------------------------------------------ identity ------


def test_model_substitution_is_fatal(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _completion(model="openai/gpt-oss-120b"))])
    with pytest.raises(ModelSubstituted):
        _respond(_provider(s.url))


def test_routing_suffix_and_case_are_the_same_model(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _completion(model="qwen/qwen3.8-27b:free"))])
    assert _respond(_provider(s.url)).stop_reason == "tool_calls"


# ----------------------------------------------------------- streaming ------


def test_streaming_reassembles_reasoning_tool_call_usage_and_headers(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _stream_script())])
    p = _provider(s.url, stream=True, reasoning_effort="xhigh")
    turn = _respond(p)
    req = s.requests[0]
    assert req["stream"] is True and req["stream_options"] == {"include_usage": True}
    assert turn.stop_reason == "tool_calls"
    assert turn.tool_calls[0].id == "call_s1"
    assert turn.tool_calls[0].arguments == {"command": "summon", "index": 2}
    assert turn.provider_data["reasoning_content"] == "We summon."
    assert turn.provider_data["served"]["streamed"] is True
    assert turn.usage["prompt_tokens"] == 336
    assert turn.usage["completion_tokens"] == 121
    assert turn.usage["reasoning_tokens"] == 78
    assert turn.response_headers["x-stub"] == "1"
    assert turn.raw_dict["streamed"] is True and turn.raw_dict["stream_chunks"] == 8
    assert turn.raw_dict["choices"][0]["message"]["reasoning_content"] == "We summon."


def test_streaming_length_without_cap_is_context_overflow(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _stream_script(finish="length"))])
    turn = _respond(_provider(s.url, stream=True))
    assert turn.stop_reason == "context_overflow"


def test_streaming_model_substitution_is_fatal(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _stream_script(model="other/model"))])
    with pytest.raises(ModelSubstituted):
        _respond(_provider(s.url, stream=True))


def test_collect_stream_merges_multiple_tool_calls_by_index():
    base = {"id": "x", "model": MODEL}
    chunks = [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 1, "id": "b", "function": {"name": "two", "arguments": "{}"}}
                        ]
                    },
                }
            ],
        },
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "a",
                                "function": {"name": "one", "arguments": '{"k"'},
                            }
                        ]
                    },
                }
            ],
        },
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]},
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    out = collect_stream(chunks)
    calls = out["choices"][0]["message"]["tool_calls"]
    assert [c["id"] for c in calls] == ["a", "b"]
    assert calls[0]["function"]["arguments"] == '{"k": 1}'
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["usage"] is None


# ------------------------------------------------------------ config -------


def test_config_for_log_records_every_knob():
    p = OpenAIToolProvider(
        model="gpt-test",
        api_key="k",
        base_url="http://127.0.0.1:9/v1",
        max_tokens=0,
        temperature=1.0,
        top_p=0.95,
        reasoning_effort="xhigh",
        reasoning_roundtrip=False,
        seed=None,
        context_limit=262144,
        stream=True,
        extra_body={"top_k": 20},
    )
    cfg = p.provider_config_for_log()
    assert cfg["max_tokens"] is None
    assert cfg["context_limit"] == 262144
    assert cfg["reasoning_effort"] == "xhigh"
    assert cfg["reasoning_roundtrip"] is False
    assert cfg["stream"] is True
    assert cfg["extra_body"] == {"top_k": 20}
    assert cfg["top_p"] == 0.95
    assert cfg["seed"] is None


# ------------------------------------------------------------- budget ------


def test_estimate_uses_the_servers_count_plus_the_uncounted_tail():
    from providers.openai import estimate_prompt_tokens

    msgs = [
        {"role": "user", "content": "x" * 3500},
        {
            "role": "assistant",
            "text": "",
            "tool_calls": [],
            "provider_data": {
                "served": {"usage": {"prompt_tokens": 20000, "completion_tokens": 500}}
            },
        },
        {"role": "tool", "tool_call_id": "c1", "content": "y" * 700, "is_error": False},
    ]
    est = estimate_prompt_tokens("s" * 35, msgs)
    # 20500 counted by the server + ~700 chars of tail (json-encoded, so a
    # little over 200 tokens at 3.5 chars/token); nothing before the
    # counted turn is re-estimated.
    assert 20500 < est < 20800
    # First turn: no served count, everything estimated by characters.
    first = estimate_prompt_tokens("s" * 35, msgs[:1])
    assert 1000 < first < 1100


def test_budget_admits_one_always_and_blocks_the_rest_until_release():
    import threading
    import time as _t

    from providers.openai import ContextBudget

    b = ContextBudget(100_000, generation_reserve=10_000)
    held1 = b.acquire(150_000)  # larger than the budget, nothing in flight: admitted
    assert held1 == 160_000 and b.in_use() == 160_000
    got = []

    def second():
        got.append(b.acquire(5_000))

    t = threading.Thread(target=second)
    t.start()
    _t.sleep(0.2)
    assert got == [] and b.waits == 1  # blocked behind the oversize holder
    b.release(held1)
    t.join(2)
    assert got == [15_000] and b.in_use() == 15_000
    b.release(15_000)
    assert b.in_use() == 0


def test_served_block_carries_usage_and_budget_accounting(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(200, _completion(prompt_tokens=17438, completion_tokens=1371))])
    p = _provider(s.url, context_budget=240_000, generation_reserve=16_384)
    turn = _respond(p)
    served = turn.provider_data["served"]
    assert served["usage"] == {"prompt_tokens": 17438, "completion_tokens": 1371}
    assert served["budget"]["held_tokens"] == served["budget"]["estimated_prompt_tokens"] + 16_384
    assert served["budget"]["admission_wait_seconds"] < 1
    assert p.budget.in_use() == 0  # released after the call
    cfg = p.provider_config_for_log()
    assert cfg["context_budget"] == 240_000 and cfg["generation_reserve"] == 16_384


def test_budget_is_released_when_the_call_raises(stub, monkeypatch):
    monkeypatch.setenv("REQUEST_MAX_RETRIES", "0")
    s = stub([(500, {"error": {"message": "boom"}})])
    import openai

    p = _provider(s.url, context_budget=240_000)
    with pytest.raises(openai.APIStatusError):
        _respond(p)
    assert p.budget.in_use() == 0
