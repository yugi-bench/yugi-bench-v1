"""OpenAI chat-completions tool-calling provider (+ vLLM alias).

Self-contained implementation of ``ToolCallingProvider`` for any
endpoint that speaks OpenAI's chat-completions API with the ``tools``
parameter — including the official OpenAI API, vLLM, TGI, SGLang,
LM Studio, LiteLLM proxies, and others.

Provider-specific concerns encapsulated here:

- Tool definitions translated from the canonical
  ``{name, description, input_schema}`` form to OpenAI's
  ``{type: "function", function: {...}}`` wrapper.
- Tool-call arguments are JSON STRINGS in OpenAI's wire format (not
  dicts); we parse them back into dicts on the way in.
- Assistant messages with ``tool_calls`` use OpenAI's specific shape
  (``content: null`` accepted when ``tool_calls`` are present).
- Tool result messages use ``role: "tool"`` with ``tool_call_id``.
- ``reasoning_content`` (vLLM ``--reasoning-parser``, DeepSeek-style
  thinking models) is captured on every turn and, by default, sent
  back on later turns so the model keeps its own chain of thought
  (Qwen3.x calls this *preserved thinking*; DeepSeek requires it).
- **Window-bound output.** With ``max_tokens=None`` the request omits
  the parameter and the server fills whatever remains of the context
  window.  A ``length`` finish under that regime means the window is
  full, so it is reported as ``stop_reason="context_overflow"``, the
  same class an endpoint-rejected over-long prompt lands in.  With a
  cap set, ``length`` stays ``length`` (an output cap) unless the
  known ``context_limit`` was reached anyway.
- **Streaming.** Optional SSE streaming, reassembled into the same
  ``ModelTurn``.  Needed behind proxies that cut a silent connection
  after a fixed time (Cloudflare's 100 s origin timeout): a
  reasoning turn of several minutes only survives if bytes flow.
- Per-call model-identity check: a response naming a different base
  model than the one requested raises ``ModelSubstituted`` rather
  than being scored as the requested model.

No prompt-caching is implemented here — OpenAI's caching is automatic
and server-side based on prefix hashing, so there's no client-side
opt-in to handle.

This file imports the ``openai`` SDK lazily inside ``__init__`` so the
package itself can be imported in environments where the SDK isn't
installed.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .base import (
    Message,
    ModelTurn,
    ToolCall,
    ToolCallingProvider,
    ToolSchema,
)

# Endpoint-reported overflow of the context window.  Matched on the
# error body because the status is a plain 400 and only the text says
# why.  Covers vLLM ("This model's maximum context length is N tokens"),
# LiteLLM's ContextWindowExceededError wrapper, and OpenAI's own wording.
_CONTEXT_OVERFLOW_RE = re.compile(
    r"context.{0,20}length|maximum context|contextwindowexceeded"
    r"|too many tokens|prompt is too long|input too large|exceeds.{0,30}context",
    re.IGNORECASE,
)


class ModelSubstituted(RuntimeError):
    """Fatal: the endpoint answered with a different model than requested."""


# Conservative chars-per-token for text the server has not yet counted
# (tool results, the first turn).  English prose and JSON on Qwen/GPT
# tokenizers run 3.5-4.5; erring low over-reserves, which only costs
# parallelism, never correctness.
_CHARS_PER_TOKEN = 3.5


def estimate_prompt_tokens(system: str, messages: list[Message]) -> int:
    """Tokens the next request will occupy, from the server's own counts.

    The last assistant turn's ``provider_data["served"]["usage"]`` carries
    the exact prompt+completion size of the conversation up to that turn
    (the server counted it); only what came after — tool results, the
    next observation — is estimated by character count.  With no served
    count yet (the first turn) the whole prompt is estimated.
    """
    last_counted = 0
    tail_start = 0
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        u = ((m.get("provider_data") or {}).get("served") or {}).get("usage") or {}
        if u.get("prompt_tokens"):
            last_counted = int(u["prompt_tokens"]) + int(u.get("completion_tokens") or 0)
            tail_start = i + 1
    if tail_start == 0:
        chars = len(system or "") + sum(len(json.dumps(m, default=str)) for m in messages)
        return int(chars / _CHARS_PER_TOKEN)
    tail_chars = sum(len(json.dumps(m, default=str)) for m in messages[tail_start:])
    return last_counted + int(tail_chars / _CHARS_PER_TOKEN)


class ContextBudget:
    """Admission control over the total context held live at the server.

    A vLLM deployment holds a fixed number of KV tokens.  Concurrent
    episodes whose contexts together exceed it evict each other's cached
    prefixes, so every turn re-prefills its whole conversation and queues
    behind the others' prefills — and a proxy that cuts a silent
    connection turns that queueing into failed calls.  Bounding the sum
    of in-flight context (prompt estimate + a generation reserve) below
    the cache keeps one request's prefill from queueing behind another's.

    It does NOT by itself keep prefixes resident: an episode's cached
    prefix has to survive the *other* episodes' turns between its own,
    so residency depends on the sum of every active episode's context,
    not only the in-flight ones.  Measured 2026-09-03 on a ~200k-token
    cache: four active episodes at ~150k each re-prefilled on nearly every
    turn despite the budget.  Set ``--concurrency`` so the active contexts
    fit the cache as well; the budget then guards the tail, where a single
    episode outgrows it.

    One request is always admitted when nothing is in flight, so an
    episode larger than the budget still runs — alone.
    """

    def __init__(self, budget_tokens: int, generation_reserve: int = 16384):
        import threading

        self.budget = int(budget_tokens)
        self.reserve = int(generation_reserve)
        self._in_use = 0
        self._holders = 0
        self._cv = threading.Condition()
        self.waits = 0  # requests that had to wait, for the run log

    def acquire(self, prompt_tokens: int) -> int:
        need = int(prompt_tokens) + self.reserve
        with self._cv:
            if self._holders and self._in_use + need > self.budget:
                self.waits += 1
                while self._holders and self._in_use + need > self.budget:
                    self._cv.wait()
            self._in_use += need
            self._holders += 1
            return need

    def release(self, held: int) -> None:
        with self._cv:
            self._in_use -= held
            self._holders -= 1
            self._cv.notify_all()

    def in_use(self) -> int:
        with self._cv:
            return self._in_use


def _norm_model(name: str) -> str:
    """Base model identity: case-folded, routing suffix (``:free``) dropped."""
    return (name or "").split(":", 1)[0].strip().lower()


def is_context_overflow_message(text: str) -> bool:
    return bool(_CONTEXT_OVERFLOW_RE.search(text or ""))


# ---------------------------------------------------------------------------
# Translation helpers (OpenAI-specific wire format)
# ---------------------------------------------------------------------------


def _to_openai_tools(tools: list[ToolSchema]) -> list[dict[str, Any]]:
    """Wrap canonical ``{name, description, input_schema}`` tool defs
    in OpenAI's ``{type: "function", function: {...}}`` envelope."""
    out: list[dict[str, Any]] = []
    for t in tools:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return out


def _to_openai_messages(
    system: str,
    messages: list[Message],
    reasoning_roundtrip: bool = True,
) -> list[dict[str, Any]]:
    """Translate the LCD message list into OpenAI chat-completion shape.

    OpenAI expects: optional system message up front; user/assistant
    with strings (assistants may add ``tool_calls`` at the top level
    with JSON-STRING arguments); tool outputs as ``role=tool`` with
    ``tool_call_id``.

    With ``reasoning_roundtrip`` the ``reasoning_content`` captured on an
    earlier turn (opaque ``provider_data``) is re-attached to that
    assistant message, so a thinking model sees its own chain again.
    Off, the chain is still captured in the log; it just is not re-sent.
    """
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role = m["role"]
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
            continue
        if role == "assistant":
            msg: dict[str, Any] = {"role": "assistant"}
            text = m.get("text", "") or None
            msg["content"] = text  # OpenAI accepts null when tool_calls is set
            tcs = []
            for tc in m.get("tool_calls", []) or []:
                tcs.append(
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments", {})),
                        },
                    }
                )
            if tcs:
                msg["tool_calls"] = tcs
            if reasoning_roundtrip:
                pdata = m.get("provider_data") or {}
                rc = pdata.get("reasoning_content")
                if rc:
                    msg["reasoning_content"] = rc
            out.append(msg)
            continue
        if role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m["tool_call_id"],
                    "content": m["content"],
                }
            )
            continue
    return out


def _headers_dict(headers: Any) -> dict[str, str]:
    try:
        return {str(k).lower(): str(v) for k, v in dict(headers).items()}
    except Exception:  # noqa: BLE001
        return {}


def _extract_response_headers(resp: Any) -> dict[str, str]:
    """Best-effort header capture from an OpenAI response object."""
    for attr in ("response", "_response", "http_response", "raw_response"):
        obj = getattr(resp, attr, None)
        if obj is None:
            continue
        headers = getattr(obj, "headers", None)
        if headers is None:
            continue
        got = _headers_dict(headers)
        if got:
            return got
    return {}


def _safe_model_dump(resp: Any) -> dict[str, Any]:
    """JSON-serializable dump of an OpenAI / OpenAI-compat response.

    The SDK exposes pydantic ``model_dump(mode='json')``; falls back
    to best-effort dict conversion if the SDK version doesn't have
    that method.  Empty dict on any serialization failure (debug log
    is forensic, never load-bearing).
    """
    try:
        return resp.model_dump(mode="json")
    except Exception:  # noqa: BLE001
        try:
            return {k: v for k, v in vars(resp).items() if not k.startswith("_")}
        except Exception:  # noqa: BLE001
            return {}


def _extract_usage(usage_obj: Any) -> dict[str, Any]:
    """Pull usage fields from an OpenAI response Usage object (or dict)."""
    if usage_obj is None:
        return {}
    get = (
        usage_obj.get
        if isinstance(usage_obj, dict)
        else (lambda k, d=None: getattr(usage_obj, k, d))
    )
    out: dict[str, Any] = {}
    for attr in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_tokens",
        "reasoning_tokens",
    ):
        v = get(attr)
        if v is not None:
            out[attr] = v
    # Nested breakdowns: reasoning share of the completion, cached share
    # of the prompt.  Both are the numbers a reader of the log wants.
    details = get("completion_tokens_details")
    if details is not None:
        dget = (
            details.get if isinstance(details, dict) else (lambda k, d=None: getattr(details, k, d))
        )
        rt = dget("reasoning_tokens")
        if rt is not None:
            out["reasoning_tokens"] = rt
    pdetails = get("prompt_tokens_details")
    if pdetails is not None:
        pget = (
            pdetails.get
            if isinstance(pdetails, dict)
            else (lambda k, d=None: getattr(pdetails, k, d))
        )
        ct = pget("cached_tokens")
        if ct is not None:
            out["cached_tokens"] = ct
    # Map to canonical input/output names too for cross-provider parity.
    if "prompt_tokens" in out:
        out["input_tokens"] = out["prompt_tokens"]
    if "completion_tokens" in out:
        out["output_tokens"] = out["completion_tokens"]
    if "cached_tokens" in out:
        out["cache_read_input_tokens"] = out["cached_tokens"]
    return out


def _parse_tool_calls(raw_calls: list[dict[str, Any]]) -> list[ToolCall]:
    """OpenAI wire tool calls (JSON-string arguments) -> LCD ``ToolCall``s."""
    out: list[ToolCall] = []
    for tc in raw_calls or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        out.append(
            ToolCall(
                id=tc.get("id") or f"call_{len(out)}",
                name=fn.get("name") or "",
                arguments=args if isinstance(args, dict) else {},
            )
        )
    return out


def collect_stream(chunks: Any) -> dict[str, Any]:
    """Reassemble a chat-completion SSE stream into one completion dict.

    Accepts the SDK's ``ChatCompletionChunk`` objects or plain dicts of
    the same shape.  Content and ``reasoning_content`` deltas are
    concatenated; tool-call deltas are merged by ``index`` with their
    argument fragments joined in order; the last non-null
    ``finish_reason`` wins; ``usage`` is taken from whichever chunk
    carries it (the final one under ``stream_options.include_usage``).
    """
    content: list[str] = []
    reasoning: list[str] = []
    tools: dict[int, dict[str, Any]] = {}
    finish = ""
    usage: Any = None
    base: dict[str, Any] = {}
    n = 0
    for ch in chunks:
        n += 1
        d = ch if isinstance(ch, dict) else _safe_model_dump(ch)
        if not base:
            base = {k: v for k, v in d.items() if k not in ("choices", "usage", "object")}
        if d.get("usage"):
            usage = d["usage"]
        for choice in d.get("choices") or []:
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            rc = delta.get("reasoning_content")
            if rc is None:
                rc = delta.get("reasoning")
            if rc:
                reasoning.append(rc)
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0) or 0
                slot = tools.setdefault(
                    idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content) or None,
        "reasoning_content": "".join(reasoning) or None,
        "tool_calls": [tools[i] for i in sorted(tools)] or None,
    }
    out = dict(base)
    out["object"] = "chat.completion"
    out["choices"] = [{"index": 0, "finish_reason": finish, "message": message}]
    out["usage"] = usage
    out["streamed"] = True
    out["stream_chunks"] = n
    return out


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------


class OpenAIToolProvider(ToolCallingProvider):
    """OpenAI chat-completions tool-calling provider.

    Constructor parameters:

    - ``model``: model identifier (e.g. ``"gpt-4o"``, ``"gpt-5"``).
    - ``api_key``: API key, or read from ``OPENAI_API_KEY``.
    - ``base_url``: optional override for OpenAI-compatible endpoints
      (vLLM, TGI, LM Studio, LiteLLM).  Default hits ``api.openai.com``.
    - ``max_tokens``: per-turn output cap.  ``None`` (or ``<= 0``) omits
      the parameter: the server fills the remaining context window and
      a ``length`` finish is reported as ``context_overflow``.
    - ``temperature``, ``top_p``: sampling.  ``None`` omits ``top_p``.
    - ``reasoning_effort``: sent verbatim when set (``xhigh``/``high``/
      ``medium``/``low`` — whatever the endpoint declares).
    - ``reasoning_roundtrip``: re-send captured ``reasoning_content`` on
      later turns (default on; the chain is logged either way).
    - ``seed``: sent only when set.  A fixed seed makes repeated sweeps
      replay each other from identical prompts, so there is no default.
    - ``context_limit``: the served window, when known.  Used only to
      classify a capped ``length`` finish that still hit the window.
    - ``stream``: SSE streaming, reassembled into one turn.
    - ``extra_body``: endpoint-specific request fields merged into the
      JSON body (``top_k``, ``chat_template_kwargs``, ...).
    - ``parallel_tool_calls``: ``None`` = endpoint default; ``False``
      forces one call per turn.  Also read from ``PARALLEL_TOOL_CALLS``.
    """

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = 4096,
        temperature: float = 0.0,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_roundtrip: bool = True,
        seed: int | None = None,
        context_limit: int | None = None,
        stream: bool = False,
        extra_body: dict[str, Any] | None = None,
        top_p: float | None = None,
        context_budget: int | None = None,
        generation_reserve: int = 16384,
    ):
        import os

        try:
            import openai
        except ImportError as e:
            raise RuntimeError("pip install openai") from e
        key = api_key or os.environ.get("OPENAI_API_KEY") or "sk-dummy"
        # parallel_tool_calls: None = endpoint default; False = force one
        # tool_call per turn (avoids the cascade-failure pattern thinking
        # models exhibit when batching). vLLM with the hermes parser honours
        # this; not all endpoints do.
        if parallel_tool_calls is None:
            env = os.environ.get("PARALLEL_TOOL_CALLS")
            if env is not None:
                parallel_tool_calls = env.lower() not in ("0", "false", "no")
        self._parallel_tool_calls = parallel_tool_calls
        # max_retries=5 (SDK default is 2): each request to a reasoning model
        # can take 15-30 min, so a transient blip during a long thinking
        # window must not cost a whole attempt. The SDK retries on
        # 408/409/429/5xx + ConnectionError + APITimeoutError.
        # Timeout + retries are critical for thinking models on hard puzzles.
        # Default openai SDK timeout is 600s; for Qwen3-Thinking with
        # max-tokens=131072 a single turn can legitimately take 30-90 min
        # of generation. Allow override via env vars.
        self.request_timeout = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "14400"))  # 4h
        self.max_retries = int(os.environ.get("REQUEST_MAX_RETRIES", "2"))
        client_kwargs: dict[str, Any] = {
            "api_key": key,
            "max_retries": self.max_retries,
            "timeout": self.request_timeout,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = openai.OpenAI(**client_kwargs)
        self._openai = openai
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens if (max_tokens or 0) > 0 else None
        self.temperature = temperature
        self.top_p = top_p
        self.reasoning_effort = (
            reasoning_effort if reasoning_effort and reasoning_effort.lower() != "off" else None
        )
        self.reasoning_roundtrip = bool(reasoning_roundtrip)
        self.seed = seed
        self.context_limit = context_limit
        self.stream = bool(stream)
        self.extra_body = dict(extra_body or {})
        self.budget = (
            ContextBudget(context_budget, generation_reserve)
            if context_budget and context_budget > 0
            else None
        )

    def provider_config_for_log(self) -> dict[str, Any]:
        return {
            "context_budget": self.budget.budget if self.budget else None,
            "generation_reserve": self.budget.reserve if self.budget else None,
            "name": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "max_tokens": self.max_tokens,  # None = window-bound (server fills the remaining context)
            "context_limit": self.context_limit,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "extra_body": self.extra_body,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_roundtrip": self.reasoning_roundtrip,
            "seed": self.seed,
            "parallel_tool_calls": self._parallel_tool_calls,
            "stream": self.stream,
            "request_timeout_seconds": self.request_timeout,
            "sdk_max_retries": self.max_retries,
        }

    # --- request construction -----------------------------------------

    def _create_kwargs(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> dict[str, Any]:
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": _to_openai_messages(system, messages, self.reasoning_roundtrip),
            "temperature": self.temperature,
        }
        if tools:
            create_kwargs["tools"] = _to_openai_tools(tools)
        if self.max_tokens is not None:
            create_kwargs["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            create_kwargs["top_p"] = self.top_p
        if self.seed is not None:
            create_kwargs["seed"] = self.seed
        if self.reasoning_effort:
            create_kwargs["reasoning_effort"] = self.reasoning_effort
        if self._parallel_tool_calls is not None:
            create_kwargs["parallel_tool_calls"] = self._parallel_tool_calls
        if self.stream:
            create_kwargs["stream"] = True
            create_kwargs["stream_options"] = {"include_usage": True}
        if self.extra_body:
            create_kwargs["extra_body"] = dict(self.extra_body)
        return create_kwargs

    def _overflow_turn(self, message: str, wallclock: float) -> ModelTurn:
        # A real capability limit, so hand it back as a turn rather than
        # raising: an exception would pass Episode's retries, the runner
        # would record no terminal outcome, and the pre-flight would
        # re-queue the puzzle every pass to rediscover the same wall.
        return ModelTurn(
            text="",
            tool_calls=[],
            stop_reason="context_overflow",
            usage={},
            wallclock_seconds=wallclock,
            raw_dict={"context_exhausted": message, "max_tokens_sent": self.max_tokens},
            provider_data={
                "served": {
                    "finish_reason": "context_overflow",
                    "max_tokens_sent": self.max_tokens,
                    "error": message[:600],
                }
            },
        )

    def _stop_reason(self, finish_reason: str, usage: dict[str, Any]) -> str:
        """``length`` means the window is full when the request set no cap,
        or when the known window was reached despite one."""
        if finish_reason != "length":
            return finish_reason or ""
        if self.max_tokens is None:
            return "context_overflow"
        if self.context_limit:
            total = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
            if total >= self.context_limit - 1:
                return "context_overflow"
        return "length"

    def _check_identity(self, served: str | None) -> None:
        if served and _norm_model(served) != _norm_model(self.model):
            raise ModelSubstituted(f"requested {self.model!r} but the endpoint served {served!r}")

    # --- the call --------------------------------------------------------

    def respond(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> ModelTurn:
        create_kwargs = self._create_kwargs(system, messages, tools)
        t_start = time.time()
        held = 0
        est = None
        if self.budget is not None:
            est = estimate_prompt_tokens(system, messages)
            held = self.budget.acquire(est)
        t_admitted = time.time()
        try:
            try:
                raw = self._client.chat.completions.with_raw_response.create(**create_kwargs)
            except self._openai.BadRequestError as e:
                msg = str(e)
                body = getattr(e, "body", None)
                if body:
                    msg = f"{msg} {json.dumps(body, default=str)}"
                if is_context_overflow_message(msg):
                    return self._overflow_turn(msg, time.time() - t_start)
                raise
            headers = _headers_dict(getattr(raw, "headers", {}) or {})
            parsed = raw.parse()

            if self.stream:
                completion = collect_stream(parsed)
            else:
                completion = _safe_model_dump(parsed)
        finally:
            if self.budget is not None:
                self.budget.release(held)
        wallclock = time.time() - t_start

        self._check_identity(completion.get("model"))
        choice = (completion.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        # vLLM with --reasoning-parser populates reasoning_content for
        # thinking models.  Capturing it is REQUIRED for paper-grade
        # forensics: without it the assistant turn shows tool_calls only,
        # losing the entire chain-of-thought.
        reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = _parse_tool_calls(msg.get("tool_calls") or [])
        usage = _extract_usage(completion.get("usage"))
        # Carry what we actually asked for, so an `output_cap` can be told
        # apart from the window when the trace is read later.
        if self.max_tokens is not None:
            usage["max_tokens_sent"] = self.max_tokens
        finish_reason = choice.get("finish_reason") or ""
        completion["finish_reason_raw"] = finish_reason
        completion["max_tokens_sent"] = self.max_tokens
        # provider_data is the one field Episode persists per turn AND
        # round-trips; the translator only reads reasoning_content back, so
        # the serving provenance beside it is inert on the wire and lands
        # in the trace (interactive mode never persists raw_dict).
        served: dict[str, Any] = {
            "model": completion.get("model"),
            "system_fingerprint": completion.get("system_fingerprint"),
            "finish_reason": finish_reason,
            "max_tokens_sent": self.max_tokens,
            "streamed": self.stream,
            # The server's own count of this conversation, read back by
            # estimate_prompt_tokens on the next turn.
            "usage": {k: usage[k] for k in ("prompt_tokens", "completion_tokens") if k in usage},
        }
        if self.budget is not None:
            served["budget"] = {
                "estimated_prompt_tokens": est,
                "held_tokens": held,
                "admission_wait_seconds": round(t_admitted - t_start, 3),
            }
        provider_data: dict[str, Any] = {"served": served}
        # Carry reasoning_content forward so the JSONL log preserves the
        # model's chain-of-thought; whether it is re-sent is decided by
        # reasoning_roundtrip in the message translator.
        if reasoning_content:
            provider_data["reasoning_content"] = reasoning_content
        return ModelTurn(
            text=text,
            tool_calls=tool_calls,
            stop_reason=self._stop_reason(finish_reason, usage),
            raw=None if self.stream else parsed,
            raw_dict=completion,
            usage=usage,
            wallclock_seconds=wallclock,
            response_headers=headers,
            provider_data=provider_data,
        )


# ---------------------------------------------------------------------------
# vLLM alias
# ---------------------------------------------------------------------------


class VLLMToolProvider(OpenAIToolProvider):
    """Thin alias for a vLLM server speaking OpenAI-compat tool-use.

    Same as ``OpenAIToolProvider`` but defaults the base URL to
    ``http://localhost:8000/v1`` and the API key to ``"vllm"``.  vLLM
    must be launched with ``--enable-auto-tool-choice`` and an
    appropriate ``--tool-call-parser`` (e.g. ``hermes`` / ``qwen3_xml``
    for Qwen, ``llama3_json`` for Llama 3.x).  All other constructor
    parameters pass through unchanged.
    """

    name = "vllm"

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.1-8B-Instruct",
        api_key: str = "vllm",
        base_url: str = "http://localhost:8000/v1",
        max_tokens: int | None = 4096,
        temperature: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
