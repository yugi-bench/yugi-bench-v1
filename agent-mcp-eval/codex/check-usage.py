#!/usr/bin/env python3
"""Diagnose the codex quota probe end to end.

run-batch REFUSES to start a sweep it cannot quota-gate, and the probe
that gates it returns None for every failure alike — missing auth file,
unexpected auth shape, expired token, moved endpoint, changed response.
That one-bit answer is fine for the gate and useless for fixing it, so
this walks the same path and reports each step:

  1. which auth file was found, and where the access token sits in it
  2. what each candidate endpoint actually returns (status, content-type,
     body) — the paths codex itself builds, not just the one we use
  3. the rate-limit block, pretty-printed
  4. what run-batch's normaliser makes of it, and whether that is enough
     to gate on

    python3 agent-mcp-eval/codex/check-usage.py

Prints no secrets: tokens are reported by location, length and a short
fingerprint, never by value.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_lib"))
from run_batch_core import (  # noqa: E402
    CODEX_USAGE_URL,
    _usage_is_gating_capable,
    normalise_codex_usage,
)

# Where a token might live.  Our probe reads tokens.access_token; the rest are
# here so a shape change reports as "found it at X" rather than "no token".
TOKEN_PATHS = [
    ("tokens", "access_token"),
    ("tokens", "id_token"),
    ("access_token",),
    ("OPENAI_API_KEY",),
    ("openai_api_key",),
]
ACCOUNT_PATHS = [
    ("tokens", "account_id"),
    ("account_id",),
]

# The path we use, plus the two codex-rs/backend-client builds for its
# CodexApi and ChatGptApi path styles.
CANDIDATE_URLS = [
    CODEX_USAGE_URL,
    "https://chatgpt.com/backend-api/api/codex/usage",
    "https://chatgpt.com/backend-api/wham/usage",
]


def _dig(d: object, path: tuple[str, ...]) -> object:
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _fingerprint(tok: str) -> str:
    return f"len={len(tok)} starts={tok[:6]}… ends=…{tok[-4:]}"


def _redact(text: str, token: str, account: str | None) -> str:
    """Strip credentials from anything we echo.

    Error bodies quote the credential they rejected — OpenAI's 401 masks
    it, but that is their choice, not a guarantee, and this output is
    meant to be pasted to someone else.  Redact the token, its masked
    head/tail form, and the account id."""
    for secret in (token, token[:8], token[-6:], account):
        if secret and len(secret) >= 6:
            text = text.replace(secret, "<REDACTED>")
    return text


def _auth_file() -> Path:
    # codex honours CODEX_HOME; our probe assumes ~/.codex, so report when
    # they disagree — that alone would make the probe read the wrong file.
    home = os.environ.get("CODEX_HOME")
    return (Path(home) if home else Path.home() / ".codex") / "auth.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--auth",
        default=None,
        help="auth.json to use (default: $CODEX_HOME/auth.json or ~/.codex/auth.json)",
    )
    ap.add_argument(
        "--url",
        action="append",
        default=None,
        help="Endpoint to try (repeatable). Default: the three known paths.",
    )
    ap.add_argument(
        "--show-body-chars",
        type=int,
        default=600,
        help="How much of a non-JSON body to print (default 600).",
    )
    args = ap.parse_args(argv)

    print("=" * 72)
    print("1. AUTH")
    print("=" * 72)
    if os.environ.get("CODEX_HOME"):
        print(f"  CODEX_HOME is set to {os.environ['CODEX_HOME']!r}")
        print("  NOTE: run-batch's probe reads ~/.codex/auth.json regardless, so if")
        print("        your real login lives under CODEX_HOME the probe misses it.")
    path = Path(args.auth).expanduser() if args.auth else _auth_file()
    print(f"  auth file: {path}")
    if not path.exists():
        print("  MISSING -> the probe returns None and the sweep refuses to start.")
        print("  Fix: `codex login` on this machine, or pass --auth if it lives elsewhere.")
        return 1
    try:
        auth = json.loads(path.read_text())
    except Exception as e:
        print(f"  UNREADABLE: {type(e).__name__}: {e}")
        return 1
    print(f"  top-level keys: {sorted(auth) if isinstance(auth, dict) else type(auth).__name__}")
    if isinstance(auth.get("tokens"), dict):
        print(f"  tokens keys:    {sorted(auth['tokens'])}")

    token = account = None
    for p in TOKEN_PATHS:
        v = _dig(auth, p)
        if isinstance(v, str) and v:
            where = ".".join(p)
            mark = (
                "  <- what the probe reads"
                if p == ("tokens", "access_token")
                else "  <- PROBE DOES NOT READ THIS"
            )
            print(f"  token at {where}: {_fingerprint(v)}{mark}")
            if token is None:
                token = v
    if token is None:
        print("  NO TOKEN FOUND at any known location -> probe returns None.")
        return 1
    for p in ACCOUNT_PATHS:
        v = _dig(auth, p)
        if isinstance(v, str) and v:
            account = v
            print(f"  account id at {'.'.join(p)}: present ({_fingerprint(v)})")
            break
    if account is None:
        print("  no account id found (sent empty; usually fine)")

    print()
    print("=" * 72)
    print("2. ENDPOINTS")
    print("=" * 72)
    payload = None
    for url in args.url or CANDIDATE_URLS:
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "chatgpt-account-id": account or "",
                "Accept": "application/json",
                "User-Agent": "yugi-bench-check-usage/0.1",
            },
        )
        tag = "  (the one run-batch uses)" if url == CODEX_USAGE_URL else ""
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                status, ctype, body = r.status, r.headers.get("Content-Type", "?"), r.read()
        except urllib.error.HTTPError as e:
            body = e.read()
            print(
                f"  {url}{tag}\n    HTTP {e.code} {e.reason}  content-type={e.headers.get('Content-Type', '?')}"
            )
            if e.code == 401:
                print("    -> token rejected. Re-run `codex login`; OAuth tokens expire.")
            elif e.code == 404:
                print("    -> path gone. Try another candidate below.")
            snippet = body[: args.show_body_chars].decode("utf-8", "replace").strip()
            if snippet:
                print(f"    body: {_redact(snippet, token, account)}")
            continue
        except Exception as e:
            print(f"  {url}{tag}\n    FAILED: {type(e).__name__}: {e}")
            continue

        print(f"  {url}{tag}\n    HTTP {status}  content-type={ctype}  bytes={len(body)}")
        if not body.strip():
            print("    EMPTY BODY -> this is what produces 'Expecting value: line 1 column 1'.")
            continue
        try:
            data = json.loads(body)
        except Exception:
            print("    NOT JSON -> also produces 'Expecting value: line 1 column 1'.")
            raw = body[: args.show_body_chars].decode("utf-8", "replace").strip()
            print(f"    body: {_redact(raw, token, account)}")
            continue
        print("    JSON OK")
        if payload is None:
            payload, payload_url = data, url

    if payload is None:
        print("\n  No endpoint returned JSON. The sweep cannot be quota-gated as-is;")
        print("  --no-preflight would run it ungated (reactive 429 detection only).")
        return 1

    print()
    print("=" * 72)
    print(f"3. RATE-LIMIT BLOCK  (from {payload_url})")
    print("=" * 72)
    print(
        f"  response keys: {sorted(payload) if isinstance(payload, dict) else type(payload).__name__}"
    )
    rl = payload.get("rate_limit") if isinstance(payload, dict) else None
    if rl is None:
        print("  NO 'rate_limit' KEY — the shape has moved. Full response follows;")
        print("  send it back and the normaliser can be matched to it.")
        print(json.dumps(payload, indent=2)[:4000])
        return 1
    print(json.dumps(rl, indent=2))
    for slot in ("primary_window", "secondary_window"):
        win = rl.get(slot)
        if not win:
            print(f"  {slot}: absent/null")
            continue
        secs = win.get("limit_window_seconds")
        dur = (
            f"{secs / 3600:g}h"
            if isinstance(secs, (int, float)) and secs
            else "duration not declared"
        )
        print(f"  {slot}: {dur}, used {win.get('used_percent')}%")

    print()
    print("=" * 72)
    print("4. WHAT run-batch MAKES OF IT")
    print("=" * 72)
    usage = normalise_codex_usage(payload)
    print(json.dumps(usage, indent=2))
    gating = _usage_is_gating_capable(usage)
    print(f"\n  gating-capable: {gating}")
    if not gating:
        print("  -> run-batch would HARD-ERROR at startup rather than run ungated.")
        return 1
    for key, flag, label in (
        ("five_hour", "--five-hour-stop-pct", "short"),
        ("seven_day", "--seven-day-stop-pct", "weekly"),
    ):
        win = (usage or {}).get(key)
        if win:
            print(f"  {label} window present -> gated by {flag} at {win['utilization']}% used")
        else:
            print(f"  {label} window absent  -> {flag} gates nothing this run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
