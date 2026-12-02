"""OpenRouter tool-calling provider — one API surface, many open-weight models.

Self-contained implementation of ``ToolCallingProvider`` against
OpenRouter's ``/chat/completions``.  OpenRouter fronts a large model
catalogue behind an OpenAI-compatible wire format, including free
endpoints, which is what makes broad open-weight coverage affordable
here.

Transport is stdlib ``urllib`` rather than the ``openai`` SDK.  That is
deliberate: this provider owns its own classified retry loop, and the
SDK's internal retry would fire underneath it on exactly the statuses
the classifier needs to see.  Raw status codes and bodies are also
required to tell a capability limit from a transport failure.

============================================================================
WHAT THIS PROVIDER ADDS OVER A PLAIN OPENAI-COMPATIBLE BACKEND
============================================================================

**Model identity is verified per call.**  OpenRouter routes a slug to
whichever upstream endpoint is available and echoes back the model
actually served.  A different base slug raises ``ModelSubstituted``
rather than write turns under the wrong label.  Routing suffixes
(``:free``, ``:nitro``, ...) are the same weights and compare equal.

**A shared daily free-tier budget.**  The free allowance is per ACCOUNT
per UTC day (1000 requests with >=$10 of credit ever purchased, 50
without; 20 requests/minute either way — measured from OpenRouter's
published limits, and re-readable at runtime via ``/auth/key``).  It is
not per model, per run, or per process, so the counter lives in one
file keyed by UTC date and every call checks it.  Slots are
reserve-then-commit: a request that turned out to be a system error
hands its slot back, because a call that measured nothing should not
cost the day's allowance.

When the day's allowance is gone, ``respond()`` raises
``DailyBudgetExhausted``.  Episode's retry gives up and the runner
records the puzzle as an exception WITHOUT writing a terminal outcome
record, so the pre-flight re-queues it and Episode replays the trace
and resumes mid-episode next day at zero API cost.  A multi-day sweep
therefore needs no special handling — it is the ordinary resume path.

**Requests are paced, not merely retried.**  Exceeding the per-minute
ceiling returns 429s that measure nothing and burn the daily allowance
on retries.  A token bucket over a sliding window is cheaper than
backoff.

**Data collection is denied by default.**  ``provider.data_collection:
"deny"`` makes OpenRouter refuse to route rather than route to an
endpoint that trains on submitted prompts.  Benchmark contamination is
the thing this dataset exists to measure, so training on its puzzles is
a first-order harm and not a billing detail.  Pass
``allow_data_collection=True`` to lift it — a deliberate per-run choice,
recorded in the per-puzzle config log.

**Only declared parameters are sent.**  The catalogue's
``supported_parameters`` for the requested slug is the authority.
Sending a parameter a model does not declare is not harmless: some
endpoints reject the whole request, and a silently-ignored one makes
the run's recorded configuration a fiction.

**The output cap comes from the endpoint, not from us.**  ``max_tokens``
is clamped to the model's published ceiling and further reduced so the
prompt and the output budget fit in the context window together.  A
truncation is then a fact about the model.  Note the inverse trap: a
cap sized from the model-level aggregate can exceed a specific pinned
endpoint's, so pass ``provider_only`` and ``context_limit`` together
when pinning.

**Per-call provenance is captured, not inferred.**  OpenRouter's
generation record says which upstream provider served the request, the
native token counts including reasoning, latency and cost.  None of it
is reconstructible afterwards.  It lands in ``ModelTurn.usage`` and, if
``call_log_path`` is set, one JSON line per call.

============================================================================
REASONING ROUND-TRIP
============================================================================

Reasoning models return their chain in ``message.reasoning`` (plain
text) and/or ``message.reasoning_details`` (structured, possibly
encrypted or summarised).  OpenRouter's guidance is to pass it back
alongside tool results to preserve reasoning continuity across a
tool-calling conversation, which is what ``reasoning_roundtrip=True``
(the default) does — it matches the DeepSeek reference run on this
benchmark, where the round-trip is mandatory.

It is a knob because it is also the dominant term in context growth on
a long episode: every turn's chain is re-sent on every subsequent turn.
Set ``reasoning_roundtrip=False`` if a model's chains are large enough
to walk the conversation into its context window.  The chain is
captured into ``provider_data`` for the log either way, so turning the
round-trip off loses continuity but never loses evidence.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .base import (
    Message,
    ModelTurn,
    ToolCall,
    ToolCallingProvider,
    ToolSchema,
)
from .openai import _to_openai_tools

DEFAULT_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")

# X-Title is OpenRouter's optional attribution header.  It names what is
# making the calls and nothing about who.  There is deliberately no
# HTTP-Referer: OpenRouter stores the header in every generation record,
# so sending a URL that does not resolve asserts a false provenance to a
# third party.  Do not add one without a real URL to send.
DEFAULT_TITLE = "yugi-bench evaluation harness"

# Published free-tier ceilings.  Both are re-checkable at runtime from
# /auth/key; these are the defaults used when that read is unavailable.
FREE_RPM = 20
FREE_RPD_WITH_CREDITS = 1000
FREE_RPD_NO_CREDITS = 50

# Below this an output budget cannot hold a reasoning chain AND a tool
# call, so the turn is truncated by construction and comes back looking
# like the model chose to stop.
MIN_USEFUL_OUTPUT = 8192


class ModelSubstituted(RuntimeError):
    """Fatal: OpenRouter served a different model than the one requested."""


class DailyBudgetExhausted(RuntimeError):
    """The account's free-tier allowance is spent for this UTC day.

    Not an error in the run's own terms — the sweep resumes tomorrow.
    """


class ContextExhausted(RuntimeError):
    """The prompt leaves no usable output budget in the model's window.

    A capability result, not a harness failure — reported rather than
    papered over with a request that cannot succeed.
    """


class OpenRouterError(RuntimeError):
    """A system-side failure that survived the retry budget."""


def _norm_model(slug: str) -> str:
    """Compare model identity ignoring OpenRouter's routing suffixes.

    A request for ``x/y:free`` legitimately comes back as ``x/y`` or
    ``x/y:free`` depending on the endpoint that served it; both are the
    same weights.  A different base slug is not.
    """
    return re.sub(r":(free|nitro|floor|beta|extended|online)$", "", (slug or "").strip())


# ---------------------------------------------------------------------------
# Account-wide daily budget + pacing
# ---------------------------------------------------------------------------


class _DailyBudget:
    """Free-tier request counter, shared across runs, models and processes.

    State is a JSON file keyed by UTC date.  The file lock is process-local,
    so concurrent PROCESSES can race; the counter is a guard rail against
    overspending an allowance, not a distributed ledger, and the read-modify-
    write window is microseconds against a 20/minute pace.
    """

    def __init__(self, path: Path, cap: int | None):
        self.path = Path(path)
        self.cap = cap
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _today() -> str:
        return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    def _write(self, d: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True))
        tmp.replace(self.path)

    def spent(self) -> int:
        return int(self._read().get(self._today(), 0))

    def remaining(self) -> int | None:
        return None if self.cap is None else max(0, self.cap - self.spent())

    def reserve(self) -> int:
        if self.cap is None:
            return -1
        with self._lock:
            d = self._read()
            day = self._today()
            n = int(d.get(day, 0))
            if n >= self.cap:
                raise DailyBudgetExhausted(
                    f"free-tier daily cap reached: {n}/{self.cap} requests on {day} (UTC). "
                    f"The allowance is account-wide and shared with every other run. "
                    f"The sweep resumes when the counter rolls over."
                )
            d[day] = n + 1
            self._write(d)
            return n + 1

    def refund(self) -> None:
        if self.cap is None:
            return
        with self._lock:
            d = self._read()
            day = self._today()
            if int(d.get(day, 0)) > 0:
                d[day] = int(d[day]) - 1
                self._write(d)


class _RateLimiter:
    """Token bucket over a sliding window: at most ``rpm`` starts per minute."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self._lock = threading.Lock()
        self._starts: list[float] = []

    def acquire(self) -> None:
        if self.rpm <= 0:
            return
        while True:
            with self._lock:
                now = time.time()
                self._starts = [t for t in self._starts if now - t < 60.0]
                if len(self._starts) < self.rpm:
                    self._starts.append(now)
                    return
                sleep_for = 60.0 - (now - self._starts[0]) + 0.05
            time.sleep(max(sleep_for, 0.05))


# ---------------------------------------------------------------------------
# Wire helpers
# ---------------------------------------------------------------------------


def _to_openrouter_messages(
    system: str,
    messages: list[Message],
    reasoning_roundtrip: bool = True,
) -> list[dict[str, Any]]:
    """Translate the LCD message list into OpenRouter chat-completion shape.

    Same wire format as OpenAI, plus the reasoning carry-forward.
    ``reasoning_details`` is preferred when present because it survives
    models whose chains are encrypted or summarised; ``reasoning`` is the
    plaintext fallback.
    """
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
            continue
        if role == "assistant":
            msg: dict[str, Any] = {"role": "assistant"}
            msg["content"] = m.get("text", "") or None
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
                details = pdata.get("reasoning_details")
                if details:
                    msg["reasoning_details"] = details
                elif pdata.get("reasoning"):
                    msg["reasoning"] = pdata["reasoning"]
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


def _merge_sse(body: str) -> dict | None:
    """Reassemble a server-sent-event stream into one completion object.

    A non-streaming request can still be answered with an SSE stream, in
    which case the body is a sequence of ``data: {...}`` chunks carrying
    deltas rather than one object.  Losing those is not random: it hits
    the LONGEST generations, which are the hardest puzzles, so dropping
    them would bias the sample toward easy ones.

    Returns None if the body is not an SSE stream.
    """
    if "data:" not in body:
        return None
    content: list[str] = []
    reasoning: list[str] = []
    details: list[dict] = []
    finish = ""
    base: dict | None = None
    usage: dict | None = None
    # tool-call deltas arrive indexed, with arguments streamed as fragments
    tools: dict[int, dict[str, Any]] = {}
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            d = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if base is None:
            base = {k: v for k, v in d.items() if k not in ("choices", "usage")}
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            delta = ch.get("delta") or ch.get("message") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning"):
                reasoning.append(delta["reasoning"])
            if delta.get("reasoning_details"):
                details.extend(delta["reasoning_details"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tools.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    if base is None:
        return None
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        msg["reasoning"] = "".join(reasoning)
    if details:
        msg["reasoning_details"] = details
    if tools:
        msg["tool_calls"] = [tools[i] for i in sorted(tools)]
    out = dict(base)
    out["choices"] = [{"index": 0, "message": msg, "finish_reason": finish}]
    if usage:
        out["usage"] = usage
    return out


def _is_aborted_generation(parsed: dict) -> bool:
    """True when a 200 response carries a FAILED generation rather than a
    finished one.

    OpenRouter reports an upstream mid-generation abort as
    ``finish_reason: "error"`` inside an otherwise well-formed completion.
    The response still has a `choices` array and still reports the tokens
    that were burned, so nothing at the HTTP layer distinguishes it — and
    with no content and no tool call, it is byte-identical in shape to the
    model choosing not to act.

    That equivalence is the danger: handed on as a turn, it terminates the
    puzzle as `model_stopped_without_tool_call`, filing an infrastructure
    failure as a capability result.  Retry it instead; a real stop reports
    ``"stop"`` and a real output-cap reports ``"length"``, both of which
    are measurements and must survive.
    """
    for ch in parsed.get("choices") or []:
        if (ch or {}).get("finish_reason") in _ABORT_FINISH_REASONS:
            return True
    return False


def classify_http(status: int, body: str) -> str:
    """Map a non-200 (or suspect 200) onto the outcome taxonomy.

    Model-side reasons are read from the body FIRST, so an endpoint that
    reports a context overflow inside a 400 is recorded as the capability
    result it is, while a bare transport failure stays a system error.
    """
    low = (body or "").lower()
    if re.search(
        r"context.{0,20}length|maximum context|too many tokens"
        r"|prompt is too long|input too large|exceeds.{0,30}context",
        low,
    ):
        return "context_overflow"
    # An upstream provider's own capacity error can arrive inside an HTTP
    # 200 body (observed: NVIDIA "ResourceExhausted: Worker local total
    # request limit reached" wrapped in a 200 with an embedded 502).
    # Naming it saturation rather than a generic api_error is what tells a
    # full pool apart from something being broken.
    if re.search(
        r"resourceexhausted|resource exhausted|request limit reached"
        r"|capacity|overloaded|no capacity|server is busy",
        low,
    ):
        return "rate_limited"
    if "no endpoints found" in low or "no allowed providers" in low:
        return "no_endpoint"
    if status == 429 or "rate limit" in low or "too many requests" in low:
        return "rate_limited"
    if status in (401, 403) or re.search(r"\bunauthorized\b|invalid api key|no auth", low):
        return "auth_error"
    # "(No credits charged.)" rides along in upstream provider failures and
    # is the opposite of an account problem, so match account cases only.
    if status == 402 or re.search(
        r"insufficient (credit|balance|fund)|add (more )?credits|negative balance", low
    ):
        return "quota_hit"
    if status == 0:
        return "transport_error"
    if status >= 400:
        return "api_error"
    return "ok"


# Classes the model itself produced.  A retry measures the same limit, so
# these are surfaced to Episode as a turn rather than retried.
_CAPABILITY = {"context_overflow"}
# Classes that measured nothing.  Retried, and the budget slot refunded
# because the request was rejected before it cost the account anything.
_NON_MEASUREMENT = {"rate_limited", "api_error", "transport_error", "no_endpoint"}
# Measured nothing, but the request DID reach the provider and burn real
# compute, so the account was charged a slot for it.  Retried like a
# non-measurement, NOT refunded — refunding would make the daily counter
# read high, which is the same optimism that made a separate budget file
# dangerous.
_ABORTED = {"generation_aborted"}

# OpenRouter finish reasons that mean the generation FAILED rather than
# ended.  Everything else ("stop", "length", "tool_calls", "content_filter")
# is the model reaching a limit of its own and is a real measurement.
_ABORT_FINISH_REASONS = {"error"}


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class OpenRouterToolProvider(ToolCallingProvider):
    """OpenRouter tool-calling provider.

    Constructor parameters:

    - ``model``: OpenRouter slug, e.g.
      ``"nvidia/nemotron-3-ultra-550b-a55b:free"``.  The ``:free`` suffix
      selects the free endpoint and is what draws on the daily allowance.
    - ``api_key``: falls back to ``OPENROUTER_API_KEY``, then the file at
      ``OPENROUTER_KEY_FILE``, then ``~/.config/openrouter/api_key``.
    - ``base_url``: default ``https://openrouter.ai/api/v1``.  Override to
      exercise the pipeline against a local stand-in without spending the
      allowance.
    - ``max_tokens``: requested per-turn output cap.  Clamped down to the
      catalogue's ceiling for this model, and further reduced so prompt +
      output fit the context window.  Never raised.
    - ``temperature``: sampling temperature; sent only if declared.
    - ``reasoning_effort``: sent as ``reasoning.effort`` to models that
      declare reasoning support.  ``None``/``"off"`` omits it.
    - ``seed``: sent only if declared.  ``None`` omits it.
    - ``reasoning_roundtrip``: re-send each assistant turn's chain on
      subsequent calls (default True).  See the module docstring.
    - ``allow_data_collection``: lift the default
      ``provider.data_collection: "deny"`` (default False).
    - ``provider_only``: pin routing to these upstream provider names.
      Pass ``context_limit`` alongside it — the catalogue's model-level
      window can exceed a pinned endpoint's.
    - ``context_limit``: override the context window used to size
      ``max_tokens``.  Defaults to the catalogue value.
    - ``daily_cap``: free-tier requests per UTC day.  ``None`` disables
      the counter (correct for paid slugs).  Default: read from the
      account at startup, else 1000.
    - ``budget_file``: where the shared counter lives.  Default
      ``~/.cache/yugi-bench/openrouter-budget.json``.
      **Do not point a second run at a different file while a sweep is
      live on the same API key.**  The allowance is enforced per ACCOUNT;
      the file is only our view of it.  Two files against one account is
      two half-blind counters, and the live sweep's one silently reads
      high — it believes it has requests the other run already spent.
      Observed, not hypothetical: a 3-request resume test run against a
      separate budget file had to be reconciled into the sweep's counter
      by hand.  Share the file, or reconcile afterwards.
    - ``rpm``: request pacing ceiling.  Default 20 (the free-tier limit).
    - ``max_retries`` / ``backoff_base`` / ``backoff_cap``: retry policy
      for non-measurements only.
    - ``per_call_timeout``: socket timeout in seconds.  Must stay far
      above any real generation — a cap that fires is OUR limit, and the
      turn is lost rather than measured.  Default 4 h.
    - ``call_log_path``: append one JSON line of provenance per call.
    - ``capture_generation_meta``: fetch OpenRouter's generation record
      after each call (default True).  Costs one extra unbilled GET.
    - ``model_meta``: supply the catalogue entry instead of fetching it.
      Construction is otherwise a network operation — deliberately, so a
      typo'd slug fails before the sweep starts rather than 404ing its way
      through the allowance — and this is the escape hatch for tests and
      for stand-in endpoints that publish no catalogue.
    """

    name = "openrouter"

    def __init__(
        self,
        model: str = "nvidia/nemotron-3-ultra-550b-a55b:free",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 65536,
        temperature: float | None = None,
        reasoning_effort: str | None = "high",
        seed: int | None = None,
        reasoning_roundtrip: bool = True,
        allow_data_collection: bool = False,
        provider_only: list[str] | None = None,
        context_limit: int | None = None,
        daily_cap: int | None = -1,
        budget_file: str | Path | None = None,
        rpm: int = FREE_RPM,
        max_retries: int = 6,
        backoff_base: float = 4.0,
        backoff_cap: float = 300.0,
        per_call_timeout: int = 14400,
        call_log_path: str | Path | None = None,
        capture_generation_meta: bool = True,
        title: str = DEFAULT_TITLE,
        model_meta: dict | None = None,
    ):
        self.model = model
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._chat_url = f"{self.base_url}/chat/completions"
        self._api_key = self._resolve_key(api_key)
        self.requested_max_tokens = int(max_tokens) if max_tokens else 0
        self.temperature = temperature
        self.reasoning_effort = (
            reasoning_effort if reasoning_effort and reasoning_effort.lower() != "off" else None
        )
        self.seed = seed
        self.reasoning_roundtrip = reasoning_roundtrip
        self.allow_data_collection = allow_data_collection
        self.provider_only = list(provider_only) if provider_only else None
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.per_call_timeout = per_call_timeout
        self.capture_generation_meta = capture_generation_meta
        self.title = title
        self._is_free = model.endswith(":free")

        # What the model actually declares, read once at construction.  A
        # failed fetch leaves `supported` empty, which sends the minimal
        # request rather than guessing — an omitted parameter degrades the
        # run, a rejected one ends it.
        meta = model_meta if model_meta is not None else (self._fetch_model_meta(model) or {})
        top = meta.get("top_provider") or {}
        self.supported: set[str] = set(meta.get("supported_parameters") or [])
        self.context_limit = int(
            context_limit or top.get("context_length") or meta.get("context_length") or 0
        )
        ceiling = top.get("max_completion_tokens") or 0
        self.output_ceiling = int(ceiling) if ceiling else 0
        # Clamp DOWN to the published ceiling; never up.  The runner's
        # default (128k) exceeds several open-weight models' output caps,
        # and sending a max_tokens above the ceiling is a hard 400 on some
        # endpoints and silently ignored on others.
        if self.output_ceiling and self.requested_max_tokens:
            self.max_tokens = min(self.requested_max_tokens, self.output_ceiling)
        else:
            self.max_tokens = self.requested_max_tokens or self.output_ceiling

        # Daily allowance.  -1 (the default) means "work it out": free
        # slugs read the account's credit status, paid slugs go uncounted.
        if daily_cap == -1:
            daily_cap = self._infer_daily_cap() if self._is_free else None
        self._budget = _DailyBudget(
            Path(budget_file)
            if budget_file
            else Path.home() / ".cache" / "yugi-bench" / "openrouter-budget.json",
            daily_cap,
        )
        self._limiter = _RateLimiter(rpm)
        # Anchor for the prompt-size estimate: the last call's ACTUAL
        # prompt_tokens together with the payload size that produced it.
        # Only the delta since then has to be estimated, which keeps the
        # error proportional to one turn's growth rather than to the whole
        # conversation.
        # A RATIO is legitimately global -- same tokeniser, same message
        # shape -- so sharing it across the concurrent puzzles that share
        # this provider is safe.  An absolute token ANCHOR is not: it
        # belongs to one conversation, and the runner hands a single
        # provider to a thread pool.  base.py is explicit about this --
        # "no shared mutable state on the provider, so concurrent callers
        # from a thread pool stay independent".
        self._chars_per_token: float | None = None
        self._ratio_lock = threading.Lock()
        self._call_log_path = Path(call_log_path) if call_log_path else None
        self._log_lock = threading.Lock()

    # --- setup helpers -------------------------------------------------

    @staticmethod
    def _resolve_key(api_key: str | None) -> str:
        if api_key:
            return api_key.strip()
        env = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if env:
            return env
        for cand in (
            os.environ.get("OPENROUTER_KEY_FILE"),
            Path.home() / ".config" / "openrouter" / "api_key",
        ):
            if not cand:
                continue
            p = Path(cand)
            if p.is_file():
                key = p.read_text().strip()
                if key:
                    return key
        raise RuntimeError(
            "no OpenRouter API key: set OPENROUTER_API_KEY, point OPENROUTER_KEY_FILE at a "
            "file, or write the key to ~/.config/openrouter/api_key"
        )

    def _get_json(self, path: str, authed: bool = True, timeout: int = 60) -> Any:
        headers = {"Accept": "application/json"}
        if authed:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(f"{self.base_url}{path}", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def _fetch_model_meta(self, model: str) -> dict | None:
        """Live catalogue entry, or None.  Also confirms the slug exists
        before a sweep starts burning the allowance on 404s."""
        try:
            cat = self._get_json("/models", authed=False)
        except Exception:  # noqa: BLE001
            return None
        for m in cat.get("data", []):
            if m.get("id") == model:
                return m
        return None

    def _infer_daily_cap(self) -> int:
        """What the ACCOUNT is allowed, rather than what we assumed.

        The free-tier daily allowance turns on whether >=$10 of credit was
        ever purchased, which is not knowable from this side.  ``/auth/key``
        reports it as ``is_free_tier``.
        """
        try:
            data = self._get_json("/auth/key").get("data") or {}
        except Exception:  # noqa: BLE001
            return FREE_RPD_WITH_CREDITS
        return FREE_RPD_NO_CREDITS if data.get("is_free_tier") else FREE_RPD_WITH_CREDITS

    # --- hooks ---------------------------------------------------------

    def configure_logging(self, log_dir: Any) -> None:
        if self._call_log_path is None and log_dir:
            self._call_log_path = Path(log_dir) / "openrouter-calls.jsonl"

    def provider_config_for_log(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "max_tokens": self.max_tokens,
            "requested_max_tokens": self.requested_max_tokens,
            "output_ceiling": self.output_ceiling,
            "context_limit": self.context_limit,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "seed": self.seed,
            "reasoning_roundtrip": self.reasoning_roundtrip,
            "allow_data_collection": self.allow_data_collection,
            "provider_only": self.provider_only,
            "supported_parameters": sorted(self.supported),
            "daily_cap": self._budget.cap,
            "daily_spent_at_config_time": self._budget.spent(),
            "rpm": self._limiter.rpm,
        }

    def budget_remaining(self) -> int | None:
        """Free-tier requests left today, or None when uncounted."""
        return self._budget.remaining()

    # --- request construction -----------------------------------------

    def _build_payload(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> dict[str, Any]:
        """Assemble the request from what THIS model actually declares."""
        or_msgs = _to_openrouter_messages(system, messages, self.reasoning_roundtrip)
        payload: dict[str, Any] = {"model": self.model, "messages": or_msgs}
        if tools:
            payload["tools"] = _to_openai_tools(tools)

        if self.max_tokens:
            want = self.max_tokens
            if self.context_limit:
                # The output ceiling shares the context window with the
                # prompt: the request is rejected unless both fit.  In an
                # interactive episode the prompt grows every turn, so this
                # is recomputed per call rather than fixed at construction.
                #
                # Divisor 3.5 chars/token is calibrated against observed
                # calls: the earlier 2.4 divisor over-estimated prompt by
                # 2.4-3x because message content is JSON-heavy (escapes,
                # keys, nested tool schemas, long assistant reasoning
                # stored verbatim), so a 443k-token prompt read as ~1.06M
                # and clamped max_tokens to the floor.  3.5 is close to
                # the actual GPT-tokenizer average on this payload shape;
                # a 2048-token margin covers growth from the new user
                # message. If the estimate is too aggressive the 400 lands
                # as context_overflow (classify_http), which is handled
                # as a real capability datapoint, not silent corruption.
                # Chars-per-token is MEASURED, not guessed.  Every response
                # reports the prompt_tokens the provider actually counted,
                # so after one call the ratio for this exact payload shape
                # is known and the estimate stops being a constant someone
                # tuned for a different harness.
                #
                # Why this matters: the original 2.4 was ported from a
                # plain-prompt harness.  Here the payload is JSON-serialised
                # messages with escaping, structure and round-tripped
                # reasoning, where the real ratio is ~6.9 — so est_prompt
                # came out ~2.9x too high, `room` collapsed, and the model
                # was handed 1024 tokens to answer in.  It then spent them
                # on reasoning, emitted no tool call, and the episode was
                # scored `model_stopped_without_tool_call`: our truncation
                # recorded as the model giving up, on 3 of the first 8
                # terminals.  Tuning the constant to 3.5 only moves the
                # threshold — clamping resumes past ~480k prompt tokens,
                # which is exactly the hard tail.
                # Cold-start fallback calibrated to observed long-payload
                # data (~6.4 chars/token measured on nemotron-3-ultra
                # deep conversations). The prior 3.0 default was ported
                # from a plain-prompt harness and doubles est_prompt on
                # JSON-heavy payloads, tripping the min-useful guard on
                # the very first call of a fresh provider instance —
                # exactly what happens after the daily rollover when 8
                # workers pick up 8 resumed puzzles simultaneously and
                # nobody has a measurement yet.
                # Derived from THIS payload only, so nothing leaks between
                # the concurrent puzzles sharing this provider. The anchored
                # variant carried one conversation's token count into
                # another's estimate: puzzle A's ~500k anchor was applied to
                # puzzle B's much smaller payload, the delta clamped to 0,
                # and B inherited A's estimate -- manufacturing overflows at
                # 39% and 52% of the window on 2026-08-04.
                ratio = self._chars_per_token or 6.0
                est_prompt = int(len(json.dumps(or_msgs)) / ratio) + 2048
                room = self.context_limit - est_prompt
                if room < want:
                    want = room
            if want < MIN_USEFUL_OUTPUT:
                # DO NOT end the episode on a local ESTIMATE.
                #
                # This used to raise ContextExhausted, which Episode
                # recorded as a terminal `context_overflow`. On 2026-08-13
                # that produced 12 false terminals in run 1 -- puzzles
                # killed at 25-33% of a 1,000,000-token window, with NO
                # API call made, while a genuine overflow in the same
                # two-hour window sat at 86-99%. An estimate is a guess;
                # a guess must not be allowed to decide a measurement.
                #
                # The provider is the authority on whether a prompt fits,
                # so ask it -- but ask at FULL strength, never floored.
                #
                # Flooring is what the old contract rightly forbade: a
                # request carrying a tiny max_tokens is truncated by
                # construction, the reasoning channel eats the budget, no
                # tool call is emitted, and Episode scores our own limit as
                # the model giving up (DEFECT #3, 3 of the first 8
                # terminals). Sending the full ask cannot do that:
                #   - prompt genuinely does not fit beside max_tokens ->
                #     a real 400, classified as a GENUINE context_overflow;
                #   - prompt does fit (the estimate was wrong) -> a normal,
                #     full-quality turn and no phantom.
                # Either way the answer comes from the provider rather than
                # from a divisor.
                want = self.max_tokens
            payload["max_tokens"] = want
        if self.temperature is not None and "temperature" in self.supported:
            payload["temperature"] = self.temperature
        if self.seed is not None and "seed" in self.supported:
            payload["seed"] = self.seed
        if self.reasoning_effort and (
            "reasoning" in self.supported or "reasoning_effort" in self.supported
        ):
            # `exclude: False` keeps the chain in the response so it is
            # captured as evidence rather than discarded.
            payload["reasoning"] = {"effort": self.reasoning_effort, "exclude": False}
        if "include_reasoning" in self.supported:
            payload["include_reasoning"] = True

        prov: dict[str, Any] = {}
        if not self.allow_data_collection:
            prov["data_collection"] = "deny"
        if self.provider_only:
            prov["only"] = list(self.provider_only)
            prov["allow_fallbacks"] = False
        if prov:
            payload["provider"] = prov
        return payload

    def _post(self, payload: dict) -> tuple[int, str, dict[str, str]]:
        """POST and return (status, body, headers).  Never raises on HTTP error."""
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self._chat_url,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "X-Title": self.title,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.per_call_timeout) as r:
                hdrs = {str(k).lower(): str(v) for k, v in dict(r.headers).items()}
                return r.status, r.read().decode("utf-8", "replace"), hdrs
        except urllib.error.HTTPError as e:
            hdrs = {str(k).lower(): str(v) for k, v in dict(e.headers or {}).items()}
            return e.code, e.read().decode("utf-8", "replace"), hdrs

    def _fetch_generation(self, gen_id: str, tries: int = 6) -> dict | None:
        """Authoritative per-call metadata from OpenRouter's generation record.

        The completion says what the model produced; this says what happened
        to produce it — which upstream endpoint served it, native token
        counts including reasoning, latency, the provider's own finish
        reason, cost.  The record is written asynchronously and 404s for a
        while after the completion returns, hence the patient retry.
        """
        for i in range(tries):
            try:
                return self._get_json(f"/generation?id={gen_id}").get("data")
            except urllib.error.HTTPError as e:
                if e.code != 404 or i == tries - 1:
                    return None
                time.sleep(1.0 + i)
            except Exception:  # noqa: BLE001
                return None
        return None

    # --- the one required method ---------------------------------------

    def respond(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> ModelTurn:
        t_start = time.time()
        try:
            payload = self._build_payload(system, messages, tools)
        except ContextExhausted as e:
            # A real capability limit, so hand it back as a turn the way an
            # endpoint-reported overflow is handled. Raising instead would
            # propagate past Episode's retries, the runner would record an
            # exception with no terminal outcome, and the pre-flight would
            # re-queue the puzzle every pass forever — spending allowance to
            # rediscover the same wall.
            return ModelTurn(
                text="",
                tool_calls=[],
                stop_reason="context_overflow",
                usage={},
                wallclock_seconds=time.time() - t_start,
                raw_dict={"context_exhausted": str(e)},
            )
        last_status, last_body, last_class = 0, "", "api_error"

        for attempt in range(self.max_retries + 1):
            # Reserve BEFORE pacing so an exhausted day fails immediately
            # rather than after a minute of waiting for a slot it cannot use.
            self._budget.reserve()
            self._limiter.acquire()
            try:
                status, body, headers = self._post(payload)
            except Exception as e:  # noqa: BLE001  transport, DNS, socket timeout
                status, body, headers = 0, f"{type(e).__name__}: {e}", {}

            parsed: dict | None = None
            if status == 200:
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    # Some endpoints answer a non-streaming request with an
                    # SSE stream anyway.
                    parsed = _merge_sse(body)
            # An error object can ride inside a 200.
            cls = "ok"
            if parsed is not None and not parsed.get("choices"):
                err = parsed.get("error") or {}
                cls = classify_http(int(err.get("code") or 502), json.dumps(parsed))
            elif parsed is None:
                cls = classify_http(status, body) if status != 200 else "api_error"
            elif _is_aborted_generation(parsed):
                # A 200 whose finish_reason is `error`: the upstream cut the
                # generation mid-stream.  Observed on this account at 1,800 s
                # and 56,611 reasoning tokens with no content and no tool
                # call — a provider failure that is INDISTINGUISHABLE, by
                # shape, from the model declining to act.  Returning it as a
                # turn makes Episode terminate the puzzle
                # `model_stopped_without_tool_call`, i.e. records an
                # infrastructure failure as a capability result, which is
                # exactly what the two-outcome-class split exists to prevent.
                cls = "generation_aborted"

            if parsed is not None and cls == "ok":
                self._verify_identity(parsed)
                return self._to_turn(parsed, payload, headers, time.time() - t_start, attempt)

            last_status, last_body, last_class = status, body, cls
            # Record every non-`ok` attempt.  Retried classes never reach
            # `_to_turn`, so without this the fix for aborted generations
            # would make them INVISIBLE: the sweep would burn its allowance
            # on silent retries and present as a flat terminal count with no
            # recorded cause.  A failure you cannot count is a failure you
            # cannot report.
            self._log_failed_attempt(cls, status, parsed, attempt)

            if cls in _CAPABILITY:
                # The model's own limit.  Hand it back as a turn so Episode
                # terminates the puzzle on it instead of retrying a wall.
                self._budget.refund()
                return ModelTurn(
                    text="",
                    tool_calls=[],
                    stop_reason=cls,
                    usage={},
                    wallclock_seconds=time.time() - t_start,
                    response_headers=headers,
                    raw_dict={"openrouter_error": last_body[:4000], "http_status": status},
                )

            # Measured nothing.  Hand the slot back only when the request
            # never cost the account anything — an aborted generation burned
            # real provider compute and was counted, so refunding it would
            # leave the daily counter reading high.
            if cls not in _ABORTED:
                self._budget.refund()
            if cls not in (_NON_MEASUREMENT | _ABORTED) or attempt == self.max_retries:
                break
            back = min(self.backoff_cap, (2**attempt) * self.backoff_base)
            back += random.uniform(0, back * 0.25)  # jitter desynchronises workers
            time.sleep(back)

        raise OpenRouterError(
            f"{last_class} after {self.max_retries + 1} attempts "
            f"(http={last_status}): {last_body[:500]}"
        )

    def _verify_identity(self, parsed: dict) -> None:
        served = parsed.get("model") or ""
        if served and _norm_model(served) != _norm_model(self.model):
            raise ModelSubstituted(
                f"requested {self.model!r} but OpenRouter served {served!r}. "
                f"Aborting rather than record turns under the wrong model."
            )

    def _to_turn(
        self,
        parsed: dict,
        payload: dict,
        headers: dict[str, str],
        wallclock: float,
        attempt: int,
    ) -> ModelTurn:
        choice = (parsed.get("choices") or [{}])[0]
        msg = choice.get("message") or {}

        text = msg.get("content")
        if isinstance(text, list):  # some endpoints chunk content
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        text = text or ""

        reasoning = msg.get("reasoning") or ""
        if isinstance(reasoning, list):
            reasoning = "".join(p.get("text", "") for p in reasoning if isinstance(p, dict))
        details = msg.get("reasoning_details") or []

        tool_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(
                ToolCall(
                    id=tc.get("id") or "",
                    name=fn.get("name") or "",
                    arguments=args if isinstance(args, dict) else {},
                )
            )

        usage = dict(parsed.get("usage") or {})
        # Learn the ratio: we know exactly how many chars we sent and how
        # many tokens the provider counted. Keep the LARGEST observed
        # ratio: a short payload measures a low chars/token because tool
        # schemas dominate the JSON (low content-to-structure ratio); a
        # long conversation measures a high chars/token because reasoning
        # and observations dominate (high content-to-structure ratio).
        # Applying the short-payload ratio to a long-payload estimate
        # inflates prompt-tokens by 2-3x, collapses `room` below the
        # min-useful floor, and manufactures phantom context-overflow
        # terminations on deep resumed puzzles. The provider is shared
        # across concurrent puzzles, so a short-payload measurement from
        # one worker can contaminate a long-payload estimate on another.
        # Keeping MAX means once we've observed real long-payload ratio,
        # we never fall back to a wrong low value. The bounded downside
        # is over-sending max_tokens when the payload actually shrinks,
        # which the provider clamps silently or rejects with a real 400
        # (classifying correctly as context_overflow).
        pt = usage.get("prompt_tokens")
        if pt:
            # Measure against the WHOLE payload, not just messages.
            # `prompt_tokens` is what the provider billed, and that counts
            # the tool schemas too. Dividing message-only chars by a
            # messages+tools token count understates chars/token, badly so
            # early in an episode when the messages are short and the tool
            # schemas are a large fixed overhead. That understatement is
            # what inflates est_prompt and trips the floor above.
            sent = len(
                json.dumps(
                    {k: payload.get(k) for k in ("messages", "tools") if payload.get(k) is not None}
                )
            )
            new_ratio = sent / max(pt, 1)
            with self._ratio_lock:
                if self._chars_per_token is None or new_ratio > self._chars_per_token:
                    self._chars_per_token = new_ratio
        # Carry what we actually asked for, so an `output_cap` can be
        # told apart from our own clamp when the trace is read later.
        if payload.get("max_tokens"):
            usage["max_tokens_sent"] = payload["max_tokens"]
        # Canonical aliases for cross-provider parity in the per-puzzle log.
        if "prompt_tokens" in usage:
            usage["input_tokens"] = usage["prompt_tokens"]
        if "completion_tokens" in usage:
            usage["output_tokens"] = usage["completion_tokens"]
        cached = ((usage.get("prompt_tokens_details") or {}) or {}).get("cached_tokens")
        if cached is not None:
            usage["cache_read_input_tokens"] = cached

        gen_id = parsed.get("id") or ""
        gen = self._fetch_generation(gen_id) if (self.capture_generation_meta and gen_id) else None
        if gen:
            # Provider attribution is the difference between "the model got
            # worse" and "one endpoint degraded mid-sweep".
            for src, dst in (
                ("provider_name", "openrouter_provider"),
                ("native_tokens_prompt", "native_input_tokens"),
                ("native_tokens_completion", "native_output_tokens"),
                ("native_tokens_reasoning", "native_reasoning_tokens"),
                ("generation_time", "generation_ms"),
                ("total_cost", "cost_usd"),
                ("finish_reason", "provider_finish_reason"),
            ):
                if gen.get(src) is not None:
                    usage[dst] = gen[src]

        turn = ModelTurn(
            text=text,
            tool_calls=tool_calls,
            stop_reason=choice.get("finish_reason") or "",
            usage=usage,
            wallclock_seconds=wallclock,
            response_headers=headers,
            raw_dict=parsed,
            provider_data=(
                {k: v for k, v in (("reasoning", reasoning), ("reasoning_details", details)) if v}
            ),
        )
        self._write_call_log(turn, payload, gen_id, gen, attempt)
        return turn

    def _log_failed_attempt(
        self,
        cls: str,
        status: int,
        parsed: dict | None,
        attempt: int,
    ) -> None:
        """One line per attempt that did not yield a turn.

        `outcome: "retried"` vs `"returned"` is the field to count when
        asking whether a sweep is losing time to the provider: a retried
        attempt spent wall-clock and, for an abort, real allowance, but
        produced no measurement.
        """
        if self._call_log_path is None:
            return
        usage = dict((parsed or {}).get("usage") or {})
        rec = {
            "ts": dt.datetime.now(dt.UTC).isoformat(),
            "model": self.model,
            "event": "failed_attempt",
            "class": cls,
            "http_status": status,
            "attempt": attempt,
            "outcome": "returned" if cls in _CAPABILITY else "retried",
            "budget_charged": cls in _ABORTED,
            "generation_id": (parsed or {}).get("id"),
            "usage": {
                k: usage.get(k) for k in ("prompt_tokens", "completion_tokens") if usage.get(k)
            },
            "daily_spent": self._budget.spent(),
        }
        try:
            with self._log_lock:
                self._call_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._call_log_path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    def _write_call_log(
        self,
        turn: ModelTurn,
        payload: dict,
        gen_id: str,
        gen: dict | None,
        attempt: int,
    ) -> None:
        if self._call_log_path is None:
            return
        rec = {
            "ts": dt.datetime.now(dt.UTC).isoformat(),
            "model": self.model,
            "generation_id": gen_id,
            "provider": (gen or {}).get("provider_name"),
            "attempt": attempt,
            "finish_reason": turn.stop_reason,
            "tool_calls": [tc.name for tc in turn.tool_calls],
            "usage": turn.usage,
            "wallclock_seconds": round(turn.wallclock_seconds, 3),
            "max_tokens_sent": payload.get("max_tokens"),
            "reasoning_chars": len(turn.provider_data.get("reasoning") or ""),
            "daily_spent": self._budget.spent(),
            "daily_cap": self._budget.cap,
        }
        try:
            with self._log_lock:
                self._call_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._call_log_path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass  # forensic side log; never load-bearing
