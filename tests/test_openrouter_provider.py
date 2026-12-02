"""OpenRouter provider: wire format, budget, pacing and failure taxonomy.

Every test runs against a local stub of OpenRouter's ``/chat/completions``
rather than the live API, so the suite spends no allowance and the failure
paths that only appear under load (429 storms, model substitution,
mid-stream SSE) can be exercised on demand instead of waited for.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from providers.openrouter import (
    MIN_USEFUL_OUTPUT,
    DailyBudgetExhausted,
    ModelSubstituted,
    OpenRouterError,
    OpenRouterToolProvider,
    _merge_sse,
    _norm_model,
    _to_openrouter_messages,
    classify_http,
)

MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

# The live catalogue entry for the model under test, captured 2026-08-03.
# Injected rather than fetched so the suite is offline and the clamping
# assertions are pinned to real published numbers.
META = {
    "id": MODEL,
    "context_length": 1000000,
    "top_provider": {"context_length": 1000000, "max_completion_tokens": 65536},
    "supported_parameters": [
        "include_reasoning",
        "max_tokens",
        "reasoning",
        "reasoning_effort",
        "seed",
        "temperature",
        "tool_choice",
        "tools",
        "top_p",
    ],
}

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
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> dict:
    msg: dict = {"role": "assistant", "content": "", "reasoning": "thinking about it"}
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
        "id": "gen-abc",
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class _Stub:
    """A scripted OpenRouter.  ``script`` is a list of (status, body) pairs
    consumed one per request; the last entry repeats once exhausted."""

    def __init__(self, script):
        self.script = list(script)
        self.requests: list[dict] = []
        self._i = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence the default stderr spam
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append(json.loads(self.rfile.read(n) or b"{}"))
                status, body = outer.script[min(outer._i, len(outer.script) - 1)]
                outer._i += 1
                payload = body if isinstance(body, str) else json.dumps(body)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("x-stub", "1")
                self.end_headers()
                self.wfile.write(payload.encode())

            def do_GET(self):
                # /generation?id=... — the provenance record.
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "data": {
                                "provider_name": "Nvidia",
                                "native_tokens_completion": 20,
                                "native_tokens_reasoning": 15,
                                "total_cost": 0,
                            }
                        }
                    ).encode()
                )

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


def _provider(stub_url: str, tmp_path: Path, **kw) -> OpenRouterToolProvider:
    kw.setdefault("daily_cap", 1000)
    kw.setdefault("rpm", 0)  # pacing off — tested separately, and it costs wall-clock
    kw.setdefault("backoff_base", 0.0)
    kw.setdefault("capture_generation_meta", False)
    kw.setdefault("budget_file", tmp_path / "budget.json")
    return OpenRouterToolProvider(
        model=MODEL,
        api_key="test-fake-key",
        base_url=stub_url,
        model_meta=META,
        **kw,
    )


# --------------------------------------------------------------- units ------


def test_norm_model_ignores_routing_suffixes():
    assert _norm_model("x/y:free") == _norm_model("x/y")
    assert _norm_model("x/y:nitro") == _norm_model("x/y")
    assert _norm_model("x/y") != _norm_model("x/z")


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (400, "This model's maximum context length is 1000 tokens", "context_overflow"),
        (429, "rate limit exceeded", "rate_limited"),
        (200, "ResourceExhausted: Worker local total request limit reached", "rate_limited"),
        (404, "No endpoints found matching your data policy", "no_endpoint"),
        (401, "Unauthorized", "auth_error"),
        (402, "Insufficient credits", "quota_hit"),
        (500, "upstream boom", "api_error"),
        (0, "ConnectionResetError", "transport_error"),
    ],
)
def test_classify_http(status, body, expected):
    assert classify_http(status, body) == expected


def test_upstream_no_credits_charged_is_not_an_account_problem():
    # "(No credits charged.)" rides along in provider failures; matching it
    # as a quota problem would stop a sweep that has money.
    assert classify_http(502, "Provider returned error (No credits charged.)") == "api_error"


def test_message_translation_roundtrips_reasoning_and_tools():
    msgs = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "text": "",
            "tool_calls": [{"id": "c1", "name": "select_idlecmd", "arguments": {"index": 1}}],
            "provider_data": {"reasoning": "chain", "reasoning_details": [{"type": "t"}]},
        },
        {"role": "tool", "tool_call_id": "c1", "content": "{}", "is_error": False},
    ]
    out = _to_openrouter_messages("sys", msgs, reasoning_roundtrip=True)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["tool_calls"][0]["function"]["arguments"] == json.dumps({"index": 1})
    # reasoning_details preferred over plaintext when both are present:
    # it survives models whose chains are encrypted or summarised.
    assert out[2]["reasoning_details"] == [{"type": "t"}]
    assert "reasoning" not in out[2]
    assert out[3]["role"] == "tool"

    off = _to_openrouter_messages("sys", msgs, reasoning_roundtrip=False)
    assert "reasoning_details" not in off[2] and "reasoning" not in off[2]


def test_merge_sse_reassembles_streamed_tool_call():
    chunks = [
        {"id": "g", "model": MODEL, "choices": [{"delta": {"reasoning": "th"}}]},
        {
            "id": "g",
            "model": MODEL,
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "select_idlecmd", "arguments": '{"in'},
                            }
                        ]
                    }
                }
            ],
        },
        {
            "id": "g",
            "model": MODEL,
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'dex":1}'}}]},
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    merged = _merge_sse(body)
    assert merged is not None
    msg = merged["choices"][0]["message"]
    assert msg["reasoning"] == "th"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"index": 1}
    assert merged["choices"][0]["finish_reason"] == "tool_calls"
    assert _merge_sse('{"not": "sse"}') is None


# ------------------------------------------------------- request shape ------


def test_payload_declares_only_supported_parameters(stub, tmp_path):
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, temperature=1.0, seed=7, reasoning_effort="max")
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    req = s.requests[0]
    assert req["temperature"] == 1.0
    assert req["seed"] == 7
    assert req["reasoning"] == {"effort": "max", "exclude": False}
    assert req["include_reasoning"] is True
    # Declared by neither the model nor us — must not appear.
    assert "top_k" not in req and "frequency_penalty" not in req


def test_undeclared_parameters_are_dropped(stub, tmp_path):
    meta = dict(META, supported_parameters=["max_tokens", "tools"])
    s = stub([(200, _completion())])
    p = OpenRouterToolProvider(
        model=MODEL,
        api_key="k",
        base_url=s.url,
        model_meta=meta,
        budget_file=tmp_path / "b.json",
        daily_cap=1000,
        rpm=0,
        capture_generation_meta=False,
        temperature=1.0,
        seed=7,
        reasoning_effort="max",
    )
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    req = s.requests[0]
    for k in ("temperature", "seed", "reasoning", "include_reasoning"):
        assert k not in req


def test_max_tokens_clamped_to_published_ceiling(stub, tmp_path):
    s = stub([(200, _completion())])
    # The runner's default is 128000, above this model's 65536 ceiling.
    p = _provider(s.url, tmp_path, max_tokens=128000)
    assert p.max_tokens == 65536
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert s.requests[0]["max_tokens"] == 65536


def test_max_tokens_yields_to_a_long_prompt(stub, tmp_path):
    s = stub([(200, _completion()), (200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=40000)
    # A prompt that overruns the window no longer gets a floored request:
    # a cap that small is truncated by construction and comes back looking
    # like a voluntary stop. It is reported as the wall it is.
    # The estimate says the window is saturated. That claim is now
    # VERIFIED rather than acted on: the request goes out at full strength
    # and the provider decides. See the 2026-08-13 phantom incident.
    p.respond("sys", [{"role": "user", "content": "x" * 200000}], TOOLS)
    assert len(s.requests) == 1, "a saturated estimate must be verified, not assumed"
    assert s.requests[0]["max_tokens"] == 65536, "verify at full strength, never floored"
    # Same provider, shorter prompt: the budget is recomputed per call, not
    # fixed at construction, because an episode's prompt grows every turn.
    p.respond("sys", [{"role": "user", "content": "short"}], TOOLS)
    assert 30000 < s.requests[1]["max_tokens"] < 40000


def test_max_tokens_survives_a_realistic_long_conversation(stub, tmp_path):
    """Regression: real puzzle payload at ~443k prompt tokens.

    Found 2026-08-03 on 3 of 8 terminals: the earlier 2.4 chars/token
    divisor read a real 443k-token prompt as ~1.06M and clamped max_tokens
    to the 1024 floor, so the model had no room for reasoning + a tool
    call and every affected turn returned model_stopped_without_tool_call.
    This test approximates that payload shape (1.9M chars of realistic
    JSON overhead against a 1M window) and pins the fix: max_tokens must
    stay near the endpoint's 65536 output cap, not collapse to the floor.
    """
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    # 1.9M chars ~= 543k tokens at 3.5 chars/token: leaves 455k of headroom
    # in a 1M window, so max_tokens should stay at the 65536 cap.
    p.respond(
        "sys",
        [{"role": "user", "content": "a" * 1_900_000}],
        TOOLS,
    )
    assert s.requests[0]["max_tokens"] == 65536


def test_a_saturated_window_is_verified_not_assumed(stub, tmp_path):
    """A locally-estimated saturated window must be checked with the provider.

    The previous contract reported the wall from the estimate alone and
    sent nothing. That is correct only while the estimate is correct. On
    2026-08-13 it was not: 12 puzzles in run 1 were terminated as
    `context_overflow` at 25-33% of a 1,000,000-token window with NO API
    call made, because the measured chars/token ratio had collapsed to
    ~2.4 against a true ~6.4 and inflated est_prompt ~2.7x.

    Flooring is still forbidden -- that was DEFECT #3. The request goes out
    at FULL strength, so either the provider rejects it (a genuine
    context_overflow) or it succeeds (the estimate was simply wrong).
    """
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    # Payload must exceed the fallback ratio (6.0) applied to the window
    # minus MIN_USEFUL_OUTPUT: chars/6.0 + 2048 > 1_000_000 - 8_192, so
    # chars > 5_938_560. A 7M-char payload cleanly saturates.
    turn = p.respond("sys", [{"role": "user", "content": "b" * 7_000_000}], TOOLS)
    assert len(s.requests) == 1, "the estimate must be verified against the provider"
    assert s.requests[0]["max_tokens"] == 65536
    assert turn.stop_reason == "tool_calls", "the provider said it fits, so it fits"


def test_data_collection_denied_by_default_and_liftable(stub, tmp_path):
    s = stub([(200, _completion()), (200, _completion())])
    p = _provider(s.url, tmp_path)
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert s.requests[0]["provider"]["data_collection"] == "deny"

    p2 = _provider(s.url, tmp_path, allow_data_collection=True)
    p2.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert "data_collection" not in (s.requests[1].get("provider") or {})


def test_provider_pinning_disables_fallbacks(stub, tmp_path):
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, provider_only=["Nvidia"])
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert s.requests[0]["provider"] == {
        "data_collection": "deny",
        "only": ["Nvidia"],
        "allow_fallbacks": False,
    }


# ------------------------------------------------------------ response ------


def test_tool_call_and_reasoning_are_extracted(stub, tmp_path):
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert [tc.name for tc in turn.tool_calls] == ["select_idlecmd"]
    assert turn.tool_calls[0].arguments == {"command": "summon", "index": 1}
    assert turn.stop_reason == "tool_calls"
    assert turn.usage["input_tokens"] == 100 and turn.usage["output_tokens"] == 20
    # The chain is evidence: it must reach the log even when it is not
    # being re-sent.
    assert turn.provider_data["reasoning"] == "thinking about it"


def test_generation_record_attributes_the_serving_endpoint(stub, tmp_path):
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, capture_generation_meta=True)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    # Without per-call attribution, one endpoint degrading mid-sweep reads
    # as the model getting worse.
    assert turn.usage["openrouter_provider"] == "Nvidia"
    assert turn.usage["native_reasoning_tokens"] == 15


def test_sse_answer_to_a_non_streaming_request_is_parsed(stub, tmp_path):
    body = f"data: {json.dumps(_completion())}\n\ndata: [DONE]\n\n"
    s = stub([(200, body)])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert [tc.name for tc in turn.tool_calls] == ["select_idlecmd"]


def test_call_log_records_provenance(stub, tmp_path):
    s = stub([(200, _completion())])
    log = tmp_path / "calls.jsonl"
    p = _provider(s.url, tmp_path, call_log_path=log, capture_generation_meta=True)
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    rec = json.loads(log.read_text().strip())
    assert rec["provider"] == "Nvidia"
    assert rec["model"] == MODEL
    assert rec["daily_cap"] == 1000


# ------------------------------------------------------------ failures ------


def test_model_substitution_aborts(stub, tmp_path):
    s = stub([(200, _completion(model="nvidia/nemotron-3-super-120b-a12b"))])
    p = _provider(s.url, tmp_path)
    with pytest.raises(ModelSubstituted):
        p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)


def test_routing_suffix_is_not_a_substitution(stub, tmp_path):
    s = stub([(200, _completion(model="nvidia/nemotron-3-ultra-550b-a55b"))])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert turn.tool_calls  # same weights, different routing label


def test_rate_limit_is_retried_and_refunds_the_allowance(stub, tmp_path):
    s = stub([(429, {"error": {"code": 429, "message": "rate limit"}}), (200, _completion())])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert turn.tool_calls
    assert len(s.requests) == 2
    # Two requests were sent but only one measured anything, so the day's
    # allowance should show one spent, not two.
    assert p._budget.spent() == 1


def test_context_overflow_is_returned_as_a_turn_not_retried(stub, tmp_path):
    s = stub([(400, {"error": {"code": 400, "message": "maximum context length exceeded"}})])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    # A retry would measure the same wall, and Episode needs to see the
    # stop reason to terminate the puzzle on it.
    assert turn.stop_reason == "context_overflow"
    assert turn.tool_calls == []
    assert len(s.requests) == 1
    assert p._budget.spent() == 0


def test_persistent_system_error_raises_after_the_retry_budget(stub, tmp_path):
    s = stub([(500, {"error": {"code": 500, "message": "upstream boom"}})])
    p = _provider(s.url, tmp_path, max_retries=2)
    with pytest.raises(OpenRouterError):
        p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert len(s.requests) == 3
    assert p._budget.spent() == 0


def test_daily_cap_exhaustion_raises_without_calling(stub, tmp_path):
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, daily_cap=1)
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert p.budget_remaining() == 0
    with pytest.raises(DailyBudgetExhausted):
        p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert len(s.requests) == 1  # the second attempt never left the process


def test_budget_is_shared_across_provider_instances(stub, tmp_path):
    # The allowance is account-wide, so two runs against one key draw on
    # one pool — the counter has to live outside the run.
    s = stub([(200, _completion()), (200, _completion())])
    shared = tmp_path / "shared-budget.json"
    a = _provider(s.url, tmp_path, daily_cap=2, budget_file=shared)
    b = _provider(s.url, tmp_path, daily_cap=2, budget_file=shared)
    a.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    b.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert a.budget_remaining() == 0 and b.budget_remaining() == 0
    with pytest.raises(DailyBudgetExhausted):
        a.respond("sys", [{"role": "user", "content": "go"}], TOOLS)


# -------------------------------------------------------------- wiring ------


def test_factory_dispatch_and_effort_alias(stub, tmp_path):
    from providers import get_provider

    s = stub([(200, _completion())])
    p = get_provider(
        "openrouter",
        model=MODEL,
        api_key="k",
        base_url=s.url,
        model_meta=META,
        budget_file=str(tmp_path / "b.json"),
        daily_cap=1000,
        effort="max",  # the harness-wide name, aliased onto reasoning_effort
    )
    assert p.name == "openrouter"
    assert p.reasoning_effort == "max"

    off = get_provider(
        "or",
        model=MODEL,
        api_key="k",
        base_url=s.url,
        model_meta=META,
        budget_file=str(tmp_path / "b2.json"),
        daily_cap=1000,
        effort="off",
    )
    assert off.reasoning_effort is None


def test_config_for_log_captures_what_a_replayer_needs(tmp_path):
    p = OpenRouterToolProvider(
        model=MODEL,
        api_key="k",
        base_url="http://127.0.0.1:1",
        model_meta=META,
        budget_file=tmp_path / "b.json",
        daily_cap=1000,
        max_tokens=128000,
    )
    cfg = p.provider_config_for_log()
    assert cfg["name"] == "openrouter"
    assert cfg["model"] == MODEL
    assert cfg["requested_max_tokens"] == 128000 and cfg["max_tokens"] == 65536
    assert cfg["allow_data_collection"] is False
    assert cfg["context_limit"] == 1000000
    json.dumps(cfg)  # the config log is JSON; every field must survive it


# ---------------------------------------------------- duplicate-launch guard --


def _runner_module():
    """Import api-eval/runner.py by path — the dir name isn't a package."""
    import importlib.util
    from pathlib import Path as P

    root = P(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("_runner", root / "api-eval" / "runner.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # engine deps absent on non-setup checkouts
        pytest.skip(f"runner.py not importable here ({e})")
    return mod


def test_sweep_lock_refuses_a_second_live_runner(tmp_path):
    # Two runners over one results dir re-run the same in-flight puzzles
    # and pay twice for one measurement.
    r = _runner_module()
    fh = r._acquire_sweep_lock(tmp_path)
    assert fh is not None
    assert r._acquire_sweep_lock(tmp_path) is None
    assert r._acquire_sweep_lock(tmp_path, force=True) is not None


def test_sweep_lock_takes_over_a_dead_holder(tmp_path):
    # A kill -9 or reboot mid-sweep must not need manual intervention the
    # next morning — the daily resume is an ordinary fresh launch.
    import json as _j
    import os

    r = _runner_module()
    dead = 999_999  # no such pid
    (tmp_path / ".sweep.lock").write_text(
        _j.dumps({"pid": dead, "host": os.uname().nodename, "started_at": "x"})
    )
    assert r._acquire_sweep_lock(tmp_path) is not None


def test_sweep_lock_records_who_holds_it(tmp_path):
    import json as _j
    import os

    r = _runner_module()
    r._acquire_sweep_lock(tmp_path)
    held = _j.loads((tmp_path / ".sweep.lock").read_text())
    assert held["pid"] == os.getpid()
    assert held["host"] == os.uname().nodename


def test_every_cli_provider_choice_is_dispatchable(tmp_path):
    """`--provider X` must construct, for every X argparse accepts.

    There are TWO dispatch tables — `providers.get_provider` and the
    runner's own `build_provider` — and a provider can be wired into one,
    the CLI choices, and the tests, while the path the runner actually
    takes still raises `unknown interactive-mode tool provider`.  That is
    exactly how openrouter shipped broken in 22e4cb3: the factory was
    covered, the CLI parse was covered, and the live path was not.
    Assert the three agree rather than any one of them in isolation.
    """
    import argparse
    import inspect

    r = _runner_module()
    src = inspect.getsource(r.main)
    choices = None
    for line in src.splitlines():
        if "choices=[" in line and "anthropic" in line:
            choices = eval(line.split("choices=", 1)[1].rstrip(", ").rstrip(","))  # noqa: S307
            break
    assert choices, "could not locate the --provider choices list"
    assert "openrouter" in choices

    for name in choices:
        if name == "claude-cli":
            continue  # needs the CLI binary on PATH; covered separately
        kw = {"api_key": "test-fake-key"}
        if name in ("openrouter", "or"):
            kw |= {"model_meta": META, "budget_file": tmp_path / f"{name}.json", "daily_cap": 1000}
        try:
            p = r.build_provider(name, model="test-model", **kw)
        except ImportError:
            pytest.skip(f"SDK for {name} not installed")
        except ValueError as e:
            raise AssertionError(
                f"--provider {name} is accepted by argparse but build_provider rejects it: {e}"
            ) from e
        assert p.model == "test-model"
    assert isinstance(argparse.ArgumentParser(), argparse.ArgumentParser)


# ------------------------------------------------- aborted generations ------


def _aborted(reasoning_tokens=56611):
    """A 200 carrying a FAILED generation: OpenRouter's shape for an upstream
    mid-generation abort.  Observed live at 1,800s / 56,611 reasoning tokens
    with no content and no tool call."""
    return {
        "id": "gen-abort",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "", "reasoning": "x" * 50},
                "finish_reason": "error",
            }
        ],
        "usage": {"prompt_tokens": 30363, "completion_tokens": reasoning_tokens},
    }


def test_aborted_generation_is_retried_not_returned_as_a_turn(stub, tmp_path):
    # Handing this back as a turn makes Episode terminate the puzzle
    # `model_stopped_without_tool_call` — an infrastructure failure filed as
    # a capability result. That is the error the two-outcome split exists to
    # prevent, and it corrupted 2 puzzles of the live sweep before the fix.
    s = stub([(200, _aborted()), (200, _completion())])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert [tc.name for tc in turn.tool_calls] == ["select_idlecmd"]
    assert len(s.requests) == 2  # the abort was retried, not accepted


def test_aborted_generation_is_not_refunded(stub, tmp_path):
    # It burned real provider compute and the account was charged for it.
    # Refunding would leave the daily counter reading high — the same
    # optimism that makes a second budget file dangerous.
    s = stub([(200, _aborted()), (200, _completion())])
    p = _provider(s.url, tmp_path)
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert p._budget.spent() == 2


def test_a_genuine_stop_is_still_a_measurement(stub, tmp_path):
    # The model declining to act IS the result on this benchmark. Retrying
    # it would be as wrong as accepting an abort.
    stopped = _completion(with_tool_call=False)
    stopped["choices"][0]["finish_reason"] = "stop"
    s = stub([(200, stopped)])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert turn.tool_calls == []
    assert turn.stop_reason == "stop"
    assert len(s.requests) == 1


def test_output_cap_is_still_a_measurement(stub, tmp_path):
    # `length` means the model spent its whole output budget: a fact about
    # the model, not about us.
    capped = _completion(with_tool_call=False)
    capped["choices"][0]["finish_reason"] = "length"
    s = stub([(200, capped)])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert turn.stop_reason == "length"
    assert len(s.requests) == 1


def test_persistent_aborts_raise_rather_than_fabricate_a_stop(stub, tmp_path):
    # If the endpoint keeps aborting, the honest outcome is a system error —
    # the runner then leaves no terminal outcome and the puzzle is re-queued.
    s = stub([(200, _aborted())])
    p = _provider(s.url, tmp_path, max_retries=2)
    with pytest.raises(OpenRouterError):
        p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert len(s.requests) == 3


def test_retried_aborts_are_still_countable(stub, tmp_path):
    """A failure you cannot count is a failure you cannot report.

    Retried classes never reach `_to_turn`, so fixing aborts by retrying
    them would otherwise erase them from the record entirely — the sweep
    would burn its allowance silently and present as a flat terminal count
    with no recorded cause.
    """
    log = tmp_path / "calls.jsonl"
    s = stub([(200, _aborted()), (429, {"error": {"code": 429}}), (200, _completion())])
    p = _provider(s.url, tmp_path, call_log_path=log)
    p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)

    recs = [json.loads(x) for x in log.read_text().splitlines()]
    failed = [r for r in recs if r.get("event") == "failed_attempt"]
    assert [r["class"] for r in failed] == ["generation_aborted", "rate_limited"]
    assert [r["outcome"] for r in failed] == ["retried", "retried"]
    # The abort cost allowance; the 429 did not. That difference is the
    # whole reason the two are not refunded alike.
    assert [r["budget_charged"] for r in failed] == [True, False]
    # The successful turn is still recorded, so the log holds both.
    assert any(r.get("finish_reason") == "tool_calls" for r in recs)


# ------------------------------------------- prompt-size estimate calibration --


def test_chars_per_token_is_measured_not_guessed(stub, tmp_path):
    """The estimate must come from the provider's own token count.

    A hardcoded chars/token ratio ported from a plain-prompt harness read
    ~2.9x too high against JSON-serialised messages, collapsing `room` and
    clamping the model to 1024 output tokens at 396k prompt tokens in a 1M
    window. It then spent them reasoning, emitted no tool call, and the
    episode was scored `model_stopped_without_tool_call` — our truncation
    recorded as the model giving up, on 3 of the first 8 live terminals.
    """
    s = stub([(200, _completion()), (200, _completion())])
    p = _provider(s.url, tmp_path)
    assert p._chars_per_token is None
    p.respond("sys", [{"role": "user", "content": "x" * 3000}], TOOLS)
    # _completion() reports prompt_tokens=100, so the ratio is measured
    # from real sent-chars over real counted-tokens.
    assert p._chars_per_token is not None
    assert p._chars_per_token > 10  # >3000 chars against 100 tokens


def test_measured_ratio_stops_the_spurious_clamp(stub, tmp_path):
    # A payload big enough to clamp under the fallback ratio must widen
    # back to the full budget once the measured ratio replaces the guess.
    # With fallback 6.0 and context_limit 200k, chars > ~794k tokens'
    # worth of estimate is needed to clamp — use 900k chars.
    s = stub([(200, _completion()), (200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=200000)
    big = "y" * 900000
    p.respond("sys", [{"role": "user", "content": big}], TOOLS)
    first = s.requests[0]["max_tokens"]
    p.respond("sys", [{"role": "user", "content": big}], TOOLS)
    second = s.requests[1]["max_tokens"]
    assert second > first, f"measured ratio did not widen the budget: {first} -> {second}"


def test_no_request_is_sent_that_is_truncated_by_construction(stub, tmp_path):
    # Below MIN_USEFUL_OUTPUT the reasoning channel alone eats the budget,
    # so the turn cannot emit a tool call and comes back looking like a
    # voluntary stop. Report the wall instead of manufacturing a fake stop.
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=5000)
    # This invariant SURVIVES the 2026-08-13 change -- it is now upheld by
    # sending at full strength rather than by sending nothing. What must
    # never happen is a request whose max_tokens is so small that the
    # reasoning channel eats it, because that comes back looking like a
    # voluntary stop (DEFECT #3).
    p.respond("sys", [{"role": "user", "content": "z" * 200000}], TOOLS)
    for r in s.requests:
        assert r["max_tokens"] >= MIN_USEFUL_OUTPUT, "truncated by construction"


def test_max_tokens_sent_is_recorded_for_post_hoc_audit(stub, tmp_path):
    # Without this, a `length` finish cannot be told apart from our own
    # clamp when the trace is read back.
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path)
    turn = p.respond("sys", [{"role": "user", "content": "go"}], TOOLS)
    assert turn.usage["max_tokens_sent"] == s.requests[0]["max_tokens"]


def test_one_conversation_cannot_poison_anothers_prompt_estimate(stub, tmp_path):
    """The runner shares ONE provider across 8 concurrent puzzles.

    An earlier version cached the last call's absolute prompt_tokens on the
    instance and estimated from it. Puzzle A's ~500k anchor then applied to
    puzzle B's much smaller payload: the delta clamped to 0 and B inherited
    A's estimate, manufacturing context_overflow terminations at 39% and
    52% of the window on 2026-08-04. base.py warns about exactly this --
    "no shared mutable state on the provider, so concurrent callers from a
    thread pool stay independent".

    A ratio may be shared; an absolute token count may not.
    """
    s = stub([(200, _completion())] * 4)
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    huge = [{"role": "user", "content": "x" * 2_000_000}]
    small = [{"role": "user", "content": "y" * 500}]

    p.respond("sys", huge, TOOLS)
    p.respond("sys", small, TOOLS)
    assert s.requests[1]["max_tokens"] == 65536, (
        "a small conversation inherited a large one's prompt estimate"
    )
    p.respond("sys", small, TOOLS)
    assert s.requests[2]["max_tokens"] == 65536


def test_shared_provider_is_safe_under_concurrent_conversations(stub, tmp_path):
    # The real deployment shape: one provider, many threads, interleaved
    # conversations of wildly different sizes.
    import threading as _th

    s = stub([(200, _completion())] * 60)
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    errors = []

    def work(n):
        try:
            for _ in range(5):
                p.respond("sys", [{"role": "user", "content": "z" * n}], TOOLS)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [_th.Thread(target=work, args=(n,)) for n in (500, 800_000, 2000, 1_200_000)]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    assert not errors, f"concurrent conversations raised: {errors}"


def test_ratio_keeps_the_maximum_observation_across_calls(stub, tmp_path):
    """Small payloads measure a low chars/token ratio because JSON schema
    dominates; long payloads measure high because content dominates.
    Applying a short-payload ratio to a long-payload estimate manufactures
    phantom context-overflow terminations, so once we've observed the
    higher ratio we keep it. This test enforces MAX-tracking.
    """
    s = stub([(200, _completion()), (200, _completion()), (200, _completion())])
    p = _provider(s.url, tmp_path)
    # First: big payload, high measured ratio (~900 chars/token from the
    # 90k-char payload against the stub's fixed prompt_tokens=100).
    p.respond("sys", [{"role": "user", "content": "y" * 90000}], TOOLS)
    high = p._chars_per_token
    assert high is not None
    # Second: smaller payload, would measure lower ratio. MAX-keeping keeps
    # the earlier high observation.
    p.respond("sys", [{"role": "user", "content": "y" * 1000}], TOOLS)
    assert p._chars_per_token == high, (
        f"ratio regressed to a smaller-payload measurement: {high} -> {p._chars_per_token}"
    )
    # Third: larger observation replaces the anchor as expected.
    p.respond("sys", [{"role": "user", "content": "y" * 900000}], TOOLS)
    assert p._chars_per_token > high, "ratio failed to grow on a larger measurement"


def test_short_payload_does_not_manufacture_phantom_overflow_on_long_payload(stub, tmp_path):
    """The live failure (2026-08-04 day-2 wake): a short-payload call
    measured ratio ~3, then a deep resumed puzzle inherited that ratio,
    the anchored estimate inflated by 2-3x, room collapsed below the
    min-useful floor, and the runner raised ContextExhausted before making
    any API call. Puzzle 0b69a515 lost 63 turns of progress this way.
    """
    # Two responses: first prompt_tokens=100 (tiny), then a huge payload.
    s = stub(
        [
            (200, _completion(prompt_tokens=100)),
            (200, _completion(prompt_tokens=400000)),
        ]
    )
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    # First call: small payload measures whatever ratio the stub produces.
    p.respond("sys", [{"role": "user", "content": "x" * 3000}], TOOLS)
    # Second call: massive payload representing a resumed deep puzzle.
    # With MAX-keeping (and the raised 6.0 fallback) the anchored estimate
    # stays sane; without them it inflates and refuses the call.
    turn = p.respond("sys", [{"role": "user", "content": "y" * 3_000_000}], TOOLS)
    assert turn.stop_reason != "context_overflow", (
        "phantom context_overflow fired on a resumed long payload"
    )
    assert len(s.requests) == 2, f"second call did not reach the wire: {s.requests}"


def test_fallback_ratio_is_calibrated_to_json_heavy_payloads(stub, tmp_path):
    """The cold-start ratio (no measurements yet) must not manufacture a
    phantom on the very first call after a fresh process starts. This
    fires on day-2 wake when 8 workers pick up 8 resumed puzzles
    simultaneously and no worker has measured the ratio yet.
    """
    # No prior calls: ratio is None, falls back. Send a large payload
    # right away as the first call.
    s = stub([(200, _completion(prompt_tokens=300000))])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    # 1.5M chars — at fallback 3.0 this reads as 500k tokens and leaves
    # 500k of room (fine). But payloads of 3M chars would inflate to 1M
    # est_prompt and trip the guard. With fallback 6.0 the estimate stays
    # well under the ceiling on a payload this size.
    turn = p.respond("sys", [{"role": "user", "content": "z" * 1_500_000}], TOOLS)
    assert turn.stop_reason != "context_overflow", (
        "cold-start fallback still manufactures phantoms on a first call"
    )
    assert len(s.requests) == 1, "first call did not reach the wire"


def test_a_collapsed_ratio_cannot_manufacture_a_context_overflow(stub, tmp_path):
    """The 2026-08-13 run-1 phantom, as a test.

    A chars/token ratio measured far too low inflates est_prompt and makes
    a modest prompt look like it fills the window. Under the old contract
    that ended the episode as `context_overflow` with no API call, which
    cost 12 of run 1's 216 results.
    """
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    p._chars_per_token = 2.4  # the collapsed ratio actually observed
    turn = p.respond("sys", [{"role": "user", "content": "c" * 2_400_000}], TOOLS)
    assert len(s.requests) == 1, "a bad divisor must not end an episode"
    assert turn.stop_reason != "context_overflow"


def test_the_ratio_is_measured_over_the_payload_the_provider_billed(stub, tmp_path):
    """chars/token must be measured over messages AND tools.

    `prompt_tokens` covers the tool schemas as well as the messages.
    Dividing message-only chars by that count understates chars/token --
    badly early in an episode, when the messages are short and the schemas
    are a large fixed overhead. That understatement is what collapsed the
    ratio and produced the phantoms.
    """
    s = stub([(200, _completion())])
    p = _provider(s.url, tmp_path, max_tokens=65536, context_limit=1_000_000)
    p.respond("sys", [{"role": "user", "content": "hello"}], TOOLS)
    sent = s.requests[0]
    assert sent.get("tools"), "the fixture must actually carry tools"
    msgs_only = len(json.dumps(sent["messages"]))
    both = len(json.dumps({"messages": sent["messages"], "tools": sent["tools"]}))
    assert both > msgs_only
    pt = _completion()["usage"]["prompt_tokens"]
    assert p._chars_per_token == both / pt, "ratio must reflect the billed payload"
