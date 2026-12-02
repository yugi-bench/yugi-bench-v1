"""Shared run-batch implementation for codex/run-batch.py and claude/run-batch.py.

Each per-agent entry point is a thin import + ``main(agent_name)`` call.
Workspaces are filtered to the named agent by reading
``metadata.json``'s ``agent`` field.

**Idempotent + mixed-mode safe** — re-running after some manual
sessions produces the same final state as running the script alone.
The "done" detector is the presence of an ``outcome`` event in
``results/<puzzle_id>.jsonl``, agent-agnostic and identical across
manual paste and auto-driven exec sessions.

**Rate-limit aware**.  Two layers of protection so an unattended batch
doesn't burn through every pending workspace as failures while the
agent's OAuth window is capped:

1. **Pre-flight probe** before each session.  Hits the agent's own
   usage endpoint (``chatgpt.com/backend-api/codex/usage`` for codex,
   ``api.anthropic.com/api/oauth/usage`` for claude).  If either the
   5-hour or 7-day window utilization is above its stop-threshold,
   pauses until the window resets (capped by
   ``--rate-limit-pause-seconds``).
2. **Post-flight pattern detection**.  Scans the launcher's combined
   output for known rate-limit error strings (rate-limit, 429, quota
   exceeded, etc.).  On a match, pauses and retries the SAME workspace.
   After ``--max-rate-limit-retries`` consecutive matches without a
   successful session in between, exits loud (likely the 7-day cap is
   hit and human attention is warranted).

**Concurrency** (``--concurrency N``) runs N sessions in parallel via
a thread pool.  Each session still gets its own per-puzzle MCP
container (``--rm`` cleans up on exit).  Pre-flight pauses apply
globally — when one worker observes a rate-limit hit, all workers
sleep until the window resets.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_stamp import RunStampConflict, ensure_stamp  # noqa: E402

DEFAULT_RUNS_ROOT = os.environ.get("YUGI_RUNS_ROOT") or str(Path.home() / "yugi-bench-runs")

ANTHROPIC_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
# codex accepts an unrecognised model_reasoning_effort silently, so the set of
# valid values has to live here to be enforceable.  "max" is valid for the
# gpt-5.6 family (verified 2026-08-11: the session banner reports it back).
# The codex CLI is part of the measurement instrument and it self-updates.
# The pinned version lives in a file next to the lockdown it was verified
# against, so moving the pin is a deliberate, reviewable edit rather than
# something that happens to a machine overnight.
CODEX_PINNED_VERSION_FILE = Path(__file__).resolve().parent.parent / "codex" / "PINNED_VERSION"


def image_server_matches_repo(repo_root: Path) -> tuple[bool, str]:
    """Is the container image running the same server.py as this checkout?

    The MCP server is BAKED INTO the image, so an image built from an older
    commit keeps running that older code no matter what the repo says.  On
    2026-08-13 that cost days: nano's image predated the switch to
    `_is_genuine_terminal`, so its classifier still read

        if event.get("type") == "outcome": return "complete"

    and refused to re-run any puzzle that had ANY prior outcome -- including
    the non-terminal `agent_disconnected` that run-batch was deliberately
    retrying.  Host and container disagreed about what "done" means, the
    container exited, no MCP tools were registered, and the agent failed at
    zero tool calls.  Every retry reproduced it exactly.

    Returns (ok, detail).  Never raises: a broken check must not stop a sweep.
    """
    local = repo_root / "agent-mcp-eval" / "server.py"
    if not local.exists():
        return True, "repo server.py not found; skipped"
    want = hashlib.sha256(local.read_bytes()).hexdigest()
    docker = os.environ.get("DOCKER", "docker")
    image = os.environ.get("YUGI_IMAGE_TAG", "yugi-bench-env:latest")
    try:
        out = subprocess.run(
            [
                docker,
                "run",
                "--rm",
                "--entrypoint",
                "sh",
                image,
                "-c",
                "sha256sum /app/agent-mcp-eval/server.py",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except Exception as e:
        return True, f"image probe failed ({type(e).__name__}); skipped"
    if out.returncode != 0:
        return True, "image probe returned non-zero; skipped"
    got = (out.stdout or "").split()
    if not got:
        return True, "image probe returned nothing; skipped"
    if got[0] == want:
        return True, f"image server.py matches repo ({want[:12]})"
    return False, (
        f"image server.py is {got[0][:12]} but this checkout is {want[:12]}.\n"
        f"  The MCP server is baked into the image, so the container is running\n"
        f"  DIFFERENT code from this repo.  Rebuild it:\n"
        f"      DOCKER={docker} ./agent-mcp-eval/build-image.sh"
    )


def codex_cli_version() -> str | None:
    try:
        out = subprocess.run(["codex", "--version"], capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    text = (out.stdout or out.stderr).strip()
    m = re.search(r"(\d+\.\d+\.\d+)", text)
    return m.group(1) if m else None


CODEX_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
# `claude --help`: --effort <level> (low, medium, high, xhigh, max).  No
# "minimal" on this side.
CLAUDE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20"
# Resolve the credential the same way the CLI does: CLAUDE_CONFIG_DIR wins,
# otherwise ~/.claude.  Hard-coding ~/.claude was a latent defect with a silent
# failure mode: point the config dir at a different account and the sweep BILLS
# that account while the preflight gate reads the DEFAULT account's quota, so it
# gates on numbers belonging to a different subscription and runs flat out until
# it takes hard 429s.  Surfaced 2026-09-14, when the default config dir moved to another account
# and a sweep needed to keep running on the personal account in parallel.
ANTHROPIC_CREDS_PATH = (
    Path(os.environ["CLAUDE_CONFIG_DIR"])
    if os.environ.get("CLAUDE_CONFIG_DIR")
    else Path.home() / ".claude"
) / ".credentials.json"

# Codex CLI's undocumented usage endpoint (same one the codex TUI itself
# polls for in-CLI display, and same one the wakamex/codex-cli-usage PyPI
# package wraps).  Shape is normalise_codex_usage's docstring.
#
# Which windows come back is the backend's choice and has changed: OpenAI
# removed the rolling 5-hour limit in July 2026, and a live probe on
# 2026-07-27 returned the surviving WEEKLY window in the PRIMARY slot with
# secondary null.  Reading slots positionally would have gated that weekly
# window against the 5-hour threshold, so normalise_codex_usage classifies on
# each window's declared duration instead.
#
# Path status, live-verified 2026-07-27 (run codex/check-usage.py to recheck):
#   /backend-api/codex/usage      200  <- this one
#   /backend-api/wham/usage       200  (alias; byte-identical response)
#   /backend-api/api/codex/usage  404  ({"detail":"Not Found"})
# The last is what codex-rs/backend-client builds for its CodexApi path style,
# which expects a different base_url; wham/usage is its ChatGptApi style.
CODEX_USAGE_URL = "https://chatgpt.com/backend-api/codex/usage"
CODEX_AUTH_PATH = Path.home() / ".codex" / "auth.json"

# Usage-gating robustness knobs.  Preflight gating is REQUIRED by default
# (see main()); these control how hard we try to read the quota windows
# before erroring at startup, and how many consecutive mid-run probe
# failures we tolerate before pausing rather than running ungated.
_USAGE_PROBE_STARTUP_RETRIES = int(os.environ.get("YUGI_USAGE_PROBE_RETRIES", "3"))
_USAGE_PROBE_RETRY_SLEEP = float(os.environ.get("YUGI_USAGE_PROBE_RETRY_SLEEP", "5"))
_USAGE_PROBE_MIDRUN_TOLERANCE = int(os.environ.get("YUGI_USAGE_PROBE_MIDRUN_TOLERANCE", "2"))

RATE_LIMIT_PATTERNS = [
    r"rate[\s_-]?limit",
    r"too many requests",
    r"quota[\s_-]?exceeded",
    r"\b429\b",
    r"5[\s-]?h(?:our)?\s*(?:window|cap|limit|quota)",
    r"7[\s-]?d(?:ay)?\s*(?:window|cap|limit|quota)",
    r"usage[\s_-]?limit",
    r"insufficient[\s_-]?quota",
    r"please try again later",
    r"you have been rate-limited",
]
RATE_LIMIT_RE = re.compile("|".join(RATE_LIMIT_PATTERNS), re.IGNORECASE)

# Stream-json events claude emits as INFORMATIONAL metadata that contain
# the literal substring "rate_limit" / "rateLimit" but do not indicate
# an actual rate-limit failure (status="allowed", overageStatus="ok",
# etc.).  These would falsely match the regex above; we parse them as
# JSON instead and only treat them as rate-limit hits when their fields
# show actual denial / overage.
_RATE_LIMIT_EVENT_TYPES = {"rate_limit_event"}
_RATE_LIMIT_DENY_STATUS = {"denied", "rejected", "exceeded", "blocked"}

# Keys whose VALUES carry human-readable failure text.  Only these are
# followed when scanning an unrecognised event: the false positive this whole
# design exists to avoid came from matching structural field NAMES (claude's
# `rate_limit_info`), so never regex a whole event line.
_MESSAGE_KEYS = ("message", "error", "detail", "result", "reason")


def _event_message_text(event: dict) -> str:
    """Human-readable message text carried by an event, at any nesting depth
    reachable through _MESSAGE_KEYS.  Codex nests one level
    (``{"type":"turn.failed","error":{"message":...}}``); claude keeps it flat."""
    found: list[str] = []

    def walk(value: object, depth: int = 0) -> None:
        if depth > 4:
            return
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            for key, sub in value.items():
                if key in _MESSAGE_KEYS:
                    walk(sub, depth + 1)

    walk(event)
    return " ".join(found)


def _is_failure_event(event: dict) -> bool:
    """True for an event that reports a failure, in any CLI's vocabulary."""
    kind = str(event.get("type", "")).lower()
    return "error" in kind or "fail" in kind or event.get("is_error") is True or "error" in event


def _to_text(x) -> str:
    """Coerce stdout/stderr to str regardless of source.  Handles the
    Python-stdlib quirk where ``subprocess.TimeoutExpired.stdout`` is
    the raw byte buffer even when the parent ``subprocess.run`` was
    called with ``text=True`` (the text-mode decode only happens on
    successful completion, not on the timeout-error exception path).
    """
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    return x


# Which outcome events mean a puzzle is GENUINELY finished (so it must NOT be
# re-run) vs merely interrupted (which MUST re-run).  Genuine terminal =
#   - real engine game_over (win or loss): game_over == True; OR
#   - agent genuinely exhausting its move budget: termination
#     "tool_budget_exhausted"; OR
#   - a terminal failure we deliberately recorded (record_terminal_outcome,
#     e.g. context_exhausted / prompt_too_large): recorded_by == "run-batch".
# Everything else — notably "agent_disconnected" (session aborted / killed /
# crashed before a real ending) and provider/parse/server/timeout errors — is
# an INTERRUPTION, not a result, so it re-runs on the next pass.  (Matches
# aggregate-results.py, which scores only game_over and treats
# agent_disconnected / etc. as "engine did not complete".)
_GENUINE_TERMINAL_TERMINATIONS = frozenset({"game_over", "tool_budget_exhausted"})


def _is_genuine_terminal(event: object) -> bool:
    """True iff an outcome event marks the puzzle as ACTUALLY FINISHED.

    Finished means the model got to play and reached a conclusion — it won, it
    lost, it conceded, or it spent its budget.  All of those are benchmark
    RESULTS, and re-running one is not error recovery, it is re-running a
    finished experiment.

    Not finished means the model never got to play at all: no MCP server, no
    API access, a container that would not start.  Those are infrastructure
    failures and they SHOULD be retried.

    `agent_disconnected` spans both, which is what made it dangerous.  The
    engine writes it whenever the agent's stdio closes without a game_over —
    equally for "the model gave up after 465 moves" and "the container never
    started".  The discriminator is whether the model ever reached the engine:
    tool_calls_used > 0 means it played, so the outcome is a result.

    Keep this function byte-identical to its copy (server.py <-> run_batch_core);
    a test enforces it.  The two disagreeing is not hypothetical: a stale image
    once classified ANY outcome as complete while run-batch classified the same
    event as retryable, and the puzzle deadlocked — the container refusing to
    overwrite a file the host kept asking it to rewrite.
    """
    if not isinstance(event, dict) or event.get("type") != "outcome":
        return False
    if event.get("game_over") is True:
        return True
    if event.get("recorded_by") == "run-batch":
        return True
    if event.get("termination") in _GENUINE_TERMINAL_TERMINATIONS:
        return True
    if event.get("termination") == "agent_disconnected":
        return (event.get("tool_calls_used") or 0) > 0
    return False


@dataclass
class WorkspaceState:
    workspace: Path
    metadata: dict
    puzzle_id: str
    agent: str
    jsonl: Path
    launcher: Path

    @property
    def has_outcome(self) -> bool:
        # Check both the (preferred) durable results-tree path AND the
        # legacy per-workspace results/ path.  discover_workspaces picks
        # one at discovery-time as state.jsonl based on which exists then;
        # but a launcher may write to either depending on its vintage, so
        # re-check both at outcome-check time to stay back-compat with
        # legacy timestamped workspaces + the new agent-keyed layout
        # simultaneously.
        candidates = [self.jsonl]
        legacy = self.workspace / "results" / f"{self.puzzle_id}.jsonl"
        if legacy != self.jsonl:
            candidates.append(legacy)
        for p in candidates:
            if not p.exists():
                continue
            try:
                with open(p) as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            # "Done" = a GENUINE terminal (win/loss or genuine
                            # failure), NOT an interrupted/aborted attempt that
                            # merely wrote an agent_disconnected/error outcome.
                            if _is_genuine_terminal(json.loads(line)):
                                return True
                        except Exception:
                            continue
            except Exception:
                continue
        return False


def _dataset_paths(repo_root: Path) -> tuple[Path, Path]:
    """The dataset and verified-subset files to enumerate puzzles from: the full build setup.sh writes into data/ if
    present, else the selection the repository ships in data/selection/ (instance ids and complexity ratings, all
    that ordering and picking read)."""
    data = repo_root / "data"
    dataset = data / "yugioh_bench.jsonl"
    verified = data / "yugioh_bench_verified.jsonl"
    if not dataset.exists():
        dataset = data / "selection" / "yugioh_bench.jsonl"
    if not verified.exists():
        verified = data / "selection" / "yugioh_bench_verified.jsonl"
    return dataset, verified


def _load_puzzle_priority_map(repo_root: Path) -> dict[str, tuple[int, int, str]]:
    """Build a map: puzzle_id -> (verified_tier, complexity, puzzle_id)
    for use as a sort key.  verified_tier = 0 if the puzzle is in the
    Konami-gold verified subset (data/yugioh_bench_verified.jsonl),
    else 1.  complexity is the leading int of the "N/10" metadata
    field, defaulting to 99 when missing.  Tie-break on the puzzle
    id (which is the content hash, so stable across rebuilds).

    Used by discover_workspaces to order processing: verified easy
    first, then non-verified easy, hardest last in each tier.  Falls
    back gracefully (empty map) if the dataset isn't reachable —
    discover_workspaces then sorts by puzzle_id alone.
    """
    out: dict[str, tuple[int, int, str]] = {}
    dataset, verified = _dataset_paths(repo_root)
    if not dataset.exists():
        return out

    verified_ids: set[str] = set()
    if verified.exists():
        try:
            for line in open(verified):
                line = line.strip()
                if not line:
                    continue
                verified_ids.add(json.loads(line)["instance_id"])
        except Exception:
            pass

    try:
        for line in open(dataset):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            pid = d.get("instance_id")
            if not pid:
                continue
            raw = (d.get("metadata") or {}).get("complexity", "")
            try:
                cx = int(str(raw).split("/")[0])
            except Exception:
                cx = 99
            tier = 0 if pid in verified_ids else 1
            out[pid] = (tier, cx, pid)
    except Exception:
        return {}
    return out


def discover_workspaces(
    runs_root: Path, agent: str, results_root: Path | None = None
) -> list[WorkspaceState]:
    """Walk the stable hierarchical layout:

      <runs_root>/<agent>/<puzzle_id>/
        metadata.json
        .codex/      (codex)  OR  .claude/  (claude)
        .mcp.json    (claude only)
        run-<agent>-exec.sh

      <results_root>/<agent>/<puzzle_id>.jsonl   (durable per-puzzle log)

    Workspaces are SCRATCH (recreatable by prep-session.sh on demand);
    results are the durable record. Skip-sentinel = ``has_outcome`` on
    the results jsonl, NOT on workspace contents.

    Legacy timestamped workspaces (``<runs_root>/<puzzle_id>-<ts>``,
    ``<runs_root>/<puzzle_id>-<ts>-codex``) are auto-discovered too for
    backwards compatibility, so old archive replays still work.
    """
    out: list[WorkspaceState] = []
    if not runs_root.is_dir():
        return out
    # Repo root is two levels up from agent-mcp-eval/_lib/run_batch_core.py.
    repo_root = Path(__file__).resolve().parent.parent.parent
    prio = _load_puzzle_priority_map(repo_root)
    if results_root is None:
        # Default: parallel tree under ~/yugi-bench-results/ so workspaces stay
        # scratch and results are independent. Backward-compat fallback: if no
        # results dir exists but workspaces do, fall back to in-workspace.
        results_root = Path.home() / "yugi-bench-results"

    # Stable hierarchical layout: <runs_root>/<agent>/<puzzle_id>/
    agent_root = runs_root / agent
    candidates: list[Path] = []
    if agent_root.is_dir():
        candidates.extend(
            p for p in agent_root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
    # Legacy flat layout: <runs_root>/<puzzle_id>-<ts>{-codex}? — agent inferred from
    # metadata.json's agent field, results inside workspace.
    candidates.extend(p for p in runs_root.iterdir() if p.is_dir() and p.name != agent)

    for ws in candidates:
        meta_path = ws / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        ws_agent = meta.get("agent")
        if ws_agent != agent:
            continue
        pid = meta.get("puzzle_id")
        if not pid:
            continue
        # New layout: results separate under <results_root>/<agent>/<puzzle_id>.jsonl.
        # Legacy layout: results inside workspace.
        new_jsonl = results_root / agent / f"{pid}.jsonl"
        legacy_jsonl = ws / "results" / f"{pid}.jsonl"
        jsonl = (
            new_jsonl
            if new_jsonl.exists()
            else (legacy_jsonl if legacy_jsonl.exists() else new_jsonl)
        )
        launcher = ws / f"run-{agent}-exec.sh"
        out.append(
            WorkspaceState(
                workspace=ws,
                metadata=meta,
                puzzle_id=pid,
                agent=agent,
                jsonl=jsonl,
                launcher=launcher,
            )
        )

    # Sort: verified-tier (0=verified first, 1=rest), complexity ascending,
    # puzzle_id (= content hash, stable tie-break), then workspace dir name
    # so multiple workspaces for the same puzzle keep deterministic order.
    out.sort(
        key=lambda w: (
            prio.get(w.puzzle_id, (2, 99, w.puzzle_id)),  # unknown puzzles last
            w.workspace.name,
        )
    )
    return out


def _agent_scripts_dir(agent: str) -> Path:
    """Return the per-agent scripts dir (claude/ or codex/) — sibling of _lib/."""
    return Path(__file__).resolve().parent.parent / agent


def prep_workspace_on_demand(
    agent: str,
    puzzle_id: str,
    prep_script: Path,
    runs_root: Path,
) -> Path:
    """Idempotently prep ONE workspace via the agent's prep-session.sh.
    Used by the --prep-on-demand path so the batch driver is a true one-
    command flow — no separate prep-batch.sh step needed.

    prep-session.sh is itself idempotent (skips on workspace presence
    unless --overwrite), so this wrapper just runs it in a subprocess
    with clean error reporting and returns the deterministic workspace
    path (<runs_root>/<agent>/<puzzle_id>/)."""
    proc = subprocess.run(
        ["bash", str(prep_script), puzzle_id],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(
            f"prep-session failed for {puzzle_id} (exit={proc.returncode}):\n{tail[-800:]}"
        )
    workspace = runs_root / agent / puzzle_id
    if not workspace.is_dir():
        raise RuntimeError(f"prep-session reported success but workspace missing: {workspace}")
    return workspace


def discover_from_dataset(
    repo_root: Path,
    agent: str,
    results_root: Path,
    runs_root: Path,
    strategy: str,
    count: int,
) -> list[WorkspaceState]:
    """Enumerate WorkspaceStates from the dataset's puzzle list (the
    --prep-on-demand path) instead of walking runs_root for already-
    prepared dirs (the historical path).

    Returns WorkspaceStates whose ``workspace`` and ``launcher`` paths
    may not yet exist on disk — _process_workspace_inner lazily preps
    each via prep_workspace_on_demand before running it.  Done puzzles
    (outcome event already in jsonl) get filtered out by the existing
    pending/done split BEFORE any prep call, so we don't waste effort
    prepping workspaces that will be skipped.

    Puzzle selection (strategy, count) is delegated to pick_puzzles.py —
    same module prep-batch.sh uses, so the strategies match exactly:
    easy / random / all / verified-easy / verified / list:ID,ID,...
    Order is preserved from pick_puzzles' output."""
    pick = Path(__file__).resolve().parent / "pick_puzzles.py"
    dataset, verified = _dataset_paths(repo_root)
    if not dataset.is_file():
        raise RuntimeError(f"dataset missing at {dataset}")
    if not pick.is_file():
        raise RuntimeError(f"pick_puzzles.py missing at {pick}")
    proc = subprocess.run(
        ["python3", str(pick), strategy, str(count), str(dataset), str(verified), str(repo_root)],
        capture_output=True,
        text=True,
        check=True,
    )
    puzzle_ids = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    out: list[WorkspaceState] = []
    for pid in puzzle_ids:
        out.append(
            WorkspaceState(
                workspace=runs_root / agent / pid,
                metadata={"agent": agent, "puzzle_id": pid},
                puzzle_id=pid,
                agent=agent,
                jsonl=results_root / agent / f"{pid}.jsonl",
                launcher=runs_root / agent / pid / f"run-{agent}-exec.sh",
            )
        )
    return out


def setup_shared_dir(agent: str, runs_root: Path) -> Path | None:
    """One-time pre-creation of a shared <runs_root>/<agent>/.<agent>/ dir
    before the worker pool spawns.

    Only CLAUDE uses a shared agent-config dir: each workspace's ``.claude``
    symlinks to it and a single ``settings.json`` lives there.  CODEX writes a
    full per-workspace ``.codex/config.toml`` (lockdown + that puzzle's
    ``mcp_servers``) with its own per-workspace auth.json symlink, so it has no
    shared dir — return early (nothing to pre-create).
    """
    if agent != "claude":
        return None
    shared = runs_root / agent / f".{agent}"
    shared.mkdir(parents=True, exist_ok=True)
    return shared


# ---------------------------------------------------------------------------
# Usage-probe helpers — agent-specific endpoints, normalised output shape
# ---------------------------------------------------------------------------


def _parse_iso8601_to_dt(s: str) -> dt.datetime | None:
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return dt.datetime.fromisoformat(s).astimezone(dt.UTC)
    except Exception:
        return None


def _read_anthropic_oauth_token() -> str | None:
    if not ANTHROPIC_CREDS_PATH.exists():
        return None
    try:
        data = json.loads(ANTHROPIC_CREDS_PATH.read_text())
    except Exception:
        return None
    for path in [
        ("claudeAiOauth", "accessToken"),
        ("claude_ai_oauth", "access_token"),
        ("oauth", "access_token"),
    ]:
        cur: object = data
        ok = True
        for k in path:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and isinstance(cur, str) and cur:
            return cur
    return None


def fetch_anthropic_usage() -> dict | None:
    """Probe Anthropic's /api/oauth/usage. Returns parsed dict normalised
    to {'five_hour': {utilization, resets_at}, 'seven_day': {...}} or None."""
    token = _read_anthropic_oauth_token()
    if not token:
        return None
    req = urllib.request.Request(
        ANTHROPIC_USAGE_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "anthropic-beta": ANTHROPIC_OAUTH_BETA,
            "User-Agent": "yugi-bench-run-batch/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except Exception:
        return None


def fetch_codex_usage() -> dict | None:
    """Probe codex CLI's usage endpoint.  Returns the same normalised
    shape as fetch_anthropic_usage so usage_preflight_pause_seconds()
    can treat both agents identically."""
    if not CODEX_AUTH_PATH.exists():
        return None
    try:
        auth = json.loads(CODEX_AUTH_PATH.read_text())
    except Exception:
        return None
    tokens = auth.get("tokens") or {}
    access_token = tokens.get("access_token")
    if not access_token:
        return None
    account_id = tokens.get("account_id") or ""

    req = urllib.request.Request(
        CODEX_USAGE_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "chatgpt-account-id": account_id,
            "Accept": "application/json",
            "User-Agent": "yugi-bench-run-batch/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
    except Exception:
        return None

    return normalise_codex_usage(data)


# A window is classified by the duration it declares, never by which slot it
# arrived in.  Anything up to a day is the short rolling window; longer is the
# weekly one.  The boundary is generous on purpose — it only has to separate
# "hours" from "a week".
_SHORT_WINDOW_MAX_SECONDS = 24 * 3600


def normalise_codex_usage(data: dict) -> dict | None:
    """Normalise the codex usage payload into the same shape
    fetch_anthropic_usage returns, so the gating code treats both agents
    identically.

    Wire shape (codex-backend OpenAPI ``RateLimitStatusDetails`` /
    ``RateLimitWindowSnapshot``)::

        {"rate_limit": {"allowed": bool, "limit_reached": bool,
                        "primary_window":   {...} | null,   # may be absent
                        "secondary_window": {...} | null}}  # may be absent

    each window being ``{used_percent, limit_window_seconds,
    reset_after_seconds, reset_at}``.

    **Slots do not imply durations.**  It is tempting to read primary as
    the 5-hour window and secondary as the 7-day one, which is what the
    two happened to be — but the schema marks both windows
    double-optional (absent OR null), the CLI's own fixtures pair
    arbitrary durations with either slot, and one fixture carries a
    primary window and no secondary at all.  When OpenAI dropped the
    5-hour window in July 2026, a positional reading would have gated
    whatever survived against whichever threshold its slot mapped to.
    So classify on ``limit_window_seconds`` and fall back to slot order
    only when a window omits it (older backends).
    """
    rl = data.get("rate_limit") or {}

    def _epoch_to_iso(epoch: object) -> str:
        try:
            ep = float(epoch)
            return dt.datetime.fromtimestamp(ep, dt.UTC).isoformat()
        except Exception:
            return ""

    def _entry(win: dict) -> dict:
        out = {
            "utilization": win.get("used_percent"),
            "resets_at": _epoch_to_iso(win.get("reset_at", 0)),
        }
        # reset_after_seconds is a relative countdown, so it is immune to
        # clock skew between this host and the backend; prefer it when the
        # payload offers it and keep resets_at for display.
        after = win.get("reset_after_seconds")
        if isinstance(after, (int, float)):
            out["resets_in_seconds"] = float(after)
        secs = win.get("limit_window_seconds")
        if isinstance(secs, (int, float)):
            out["window_seconds"] = float(secs)
        return out

    out: dict = {}
    unclassified: list[dict] = []
    for slot in ("primary_window", "secondary_window"):
        win = rl.get(slot) or {}
        if not win:
            continue
        secs = win.get("limit_window_seconds")
        if isinstance(secs, (int, float)) and secs > 0:
            key = "five_hour" if secs <= _SHORT_WINDOW_MAX_SECONDS else "seven_day"
            # Two windows of the same class would be a shape we don't model;
            # keep the first and let the second fall through to the slot
            # fallback rather than silently overwriting a real reading.
            if key not in out:
                out[key] = _entry(win)
                continue
        unclassified.append(win)

    # Legacy fallback: fill whichever standard slots are still free, in the
    # historical primary=short, secondary=long order.
    for win in unclassified:
        for key in ("five_hour", "seven_day"):
            if key not in out:
                out[key] = _entry(win)
                break

    return out or None


def fetch_usage(agent: str) -> dict | None:
    if agent == "claude":
        return fetch_anthropic_usage()
    if agent == "codex":
        return fetch_codex_usage()
    return None


def _usage_is_gating_capable(usage: dict | None) -> bool:
    """True iff usage carries at least one window with a numeric utilization we
    can actually gate on.  A None result OR a dict with no numeric utilizations
    (e.g. the endpoint returned an unexpected shape) is NOT gating-capable — we
    treat it as a probe failure so we never run believing we're gated when we
    aren't."""
    if not usage:
        return False
    for key in ("five_hour", "seven_day"):
        if isinstance((usage.get(key) or {}).get("utilization"), (int, float)):
            return True
    return False


def _usage_endpoint(agent: str) -> str:
    return CODEX_USAGE_URL if agent == "codex" else ANTHROPIC_USAGE_URL


# The weekly window is exactly what its name says; the usage payload carries a
# reset time but no window length, so the duration is a constant here.
SEVEN_DAY_WINDOW_SECONDS = 7 * 24 * 3600


def _window_remaining_seconds(win: dict, now_utc: dt.datetime) -> float | None:
    """Seconds until this window resets, preferring the relative countdown.

    Relative first because it cannot be thrown off by clock skew between this
    host and the backend -- the same reasoning the pause logic below uses.
    """
    after = win.get("resets_in_seconds")
    if isinstance(after, (int, float)):
        return float(after)
    resets_at = _parse_iso8601_to_dt(win.get("resets_at", "") or "")
    if resets_at is None:
        return None
    return (resets_at - now_utc).total_seconds()


def seven_day_ramp_stop_pct(
    win: dict,
    ramp_start: float,
    ramp_end: float,
    now_utc: dt.datetime,
) -> float:
    """Weekly stop threshold, scaled linearly across the weekly window.

    Unused weekly quota is simply lost at the reset, so a flat cap is the wrong
    shape: it is too permissive on day one, when spending the budget early
    starves everything else that shares it, and too strict on the last day,
    when the alternative to spending is throwing it away.  Ramping from
    `ramp_start` at the top of the window to `ramp_end` at the bottom keeps a
    deep reserve early and releases it as the deadline to use it approaches.

    Falls back to `ramp_start` -- the conservative end -- when the reset time
    is unreadable, since guessing the permissive end on missing data is how a
    budget gets spent by accident.
    """
    remaining = _window_remaining_seconds(win, now_utc)
    if remaining is None:
        return ramp_start
    remaining = max(0.0, min(float(SEVEN_DAY_WINDOW_SECONDS), remaining))
    elapsed_fraction = 1.0 - remaining / SEVEN_DAY_WINDOW_SECONDS
    return ramp_start + (ramp_end - ramp_start) * elapsed_fraction


# No sweep launches new work once the weekly window is this full, whatever
# the configured gate or ramp says (2026-08-18).  The ramp exists
# because unused weekly quota is lost at the reset, but it was reaching for
# the last few percent of a window shared with interactive work -- and a sweep
# is the one consumer that can afford to wait for the reset.  Applied to the
# weekly window only: the 5h window refills every five hours, so spending it
# to the top costs nothing beyond the next few hours.
SEVEN_DAY_HARD_CEILING_PCT = 95.0


def usage_preflight_pause_seconds(
    usage: dict,
    five_hour_stop_used_pct: float,
    seven_day_stop_used_pct: float,
    cap_pause_seconds: int,
    seven_day_ramp: tuple[float, float] | None = None,
) -> tuple[float, str] | None:
    """If either window has crossed its stop threshold, return
    (pause_seconds, reason).  Otherwise return None.

    ``seven_day_ramp`` replaces the flat weekly threshold with a linear ramp
    across the weekly window; see seven_day_ramp_stop_pct.  Either way the
    weekly threshold is clamped to SEVEN_DAY_HARD_CEILING_PCT.
    """
    now_utc = dt.datetime.now(dt.UTC)
    for key, stop_pct in (
        ("five_hour", five_hour_stop_used_pct),
        ("seven_day", seven_day_stop_used_pct),
    ):
        win = usage.get(key) or {}
        if key == "seven_day":
            if seven_day_ramp is not None:
                stop_pct = seven_day_ramp_stop_pct(win, *seven_day_ramp, now_utc)
            stop_pct = min(stop_pct, SEVEN_DAY_HARD_CEILING_PCT)
        util = win.get("utilization")
        if util is None:
            continue
        try:
            util = float(util)
        except (TypeError, ValueError):
            continue
        if util < stop_pct:
            continue
        # Relative countdown first — it can't be thrown off by clock skew
        # between this host and the backend.
        after = win.get("resets_in_seconds")
        if isinstance(after, (int, float)):
            pause = min(max(60.0, float(after)), cap_pause_seconds)
            return (
                pause,
                f"{key} util={util:.1f}% (>={stop_pct}%); "
                f"resets in {float(after):.0f}s, sleeping {pause:.0f}s",
            )
        resets_at = _parse_iso8601_to_dt(win.get("resets_at", "") or "")
        if resets_at is None:
            return (
                float(cap_pause_seconds),
                f"{key} util={util:.1f}% (>={stop_pct}%); "
                f"no resets_at, sleeping {cap_pause_seconds}s",
            )
        until_reset = (resets_at - now_utc).total_seconds()
        until_reset = max(60.0, until_reset)
        pause = min(until_reset, cap_pause_seconds)
        return (
            pause,
            f"{key} util={util:.1f}% (>={stop_pct}%); "
            f"resets_at={resets_at:%H:%M:%S UTC}, sleeping {pause:.0f}s",
        )
    return None


# Rust tracing lines look like "<ISO-8601> <LEVEL> <target>: ...".  They are
# DIAGNOSTICS, not the CLI reporting a rate limit, and since RUST_LOG was
# turned up on 2026-08-13 they include the routine app-server telemetry event
# `account/rateLimits/updated` -- emitted on every healthy session.  Left in
# scope it matched the quota regex and reported EVERY run as rate-limited.
_TRACING_LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z?\s+(TRACE|DEBUG|INFO|WARN|ERROR)\s+\S+:"
)


def _strip_tracing_lines(text):
    """Drop Rust tracing lines, preserving the caller's str/bytes type.

    The detector accepts bytes (a launcher's raw captured output), so decoding
    to str here would change the contract for every downstream stage.
    """
    if isinstance(text, bytes):
        return b"\n".join(
            ln
            for ln in text.splitlines()
            if not _TRACING_LINE_RE.match(ln.strip().decode("utf-8", "replace"))
        )
    return "\n".join(
        ln for ln in (text or "").splitlines() if not _TRACING_LINE_RE.match(ln.strip())
    )


def detect_rate_limit(stdout: str, stderr: str) -> bool:
    """Detect actual rate-limit / quota indicators in launcher output.

    Two-stage check, designed to avoid false positives on claude's
    stream-json informational events:

    1. **Structural pass over stdout**: parse each JSON line.  When we
       see a ``rate_limit_event``, check its ``status`` /
       ``overageStatus`` fields explicitly — only flag when the values
       indicate actual denial.  When we see the final ``result`` event
       with ``is_error=true``, check whether the ``result`` text
       mentions rate-limiting.  When we see any other FAILURE-shaped
       event, regex its message values.  Remaining JSON-event lines are
       informational and skipped.

       That last branch is load-bearing: stage 2 strips every JSON line,
       so an error event stage 1 doesn't classify is discarded entirely
       rather than falling through to the regex.  Codex reports quota
       exhaustion exactly that way, and without this branch a sweep
       against an exhausted weekly window detects nothing and burns
       every remaining puzzle as a 1-3s zero-call failure.

    2. **Regex fallback over non-JSON text + stderr**: catches
       human-readable rate-limit messages that don't go through a
       structured event (e.g. CLI exit-text "you've hit your limit").
       JSON event lines are stripped first so their informational
       fields can't false-match.

    Empirically: claude emits
    ``{"type":"rate_limit_event","rate_limit_info":{"status":"allowed",
    "rateLimitType":"five_hour",...}}`` on every session as metadata —
    a naive regex over the raw stream matches the field names
    ``rate_limit`` / ``rateLimit`` and triggers global pauses + retries
    on every successful run, hence the structured-pass-first design.
    """
    # Diagnostics are not evidence of denial -- see _TRACING_LINE_RE above.
    stdout = _strip_tracing_lines(stdout)
    stderr = _strip_tracing_lines(stderr)
    stdout = _to_text(stdout)
    stderr = _to_text(stderr)
    # Stage 1: structured pass on stdout JSON lines
    json_lines: set[int] = set()  # indices of lines that parsed as JSON
    for i, line in enumerate(stdout.splitlines()):
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except Exception:
            continue
        json_lines.add(i)
        t = ev.get("type")
        if t in _RATE_LIMIT_EVENT_TYPES:
            info = ev.get("rate_limit_info") or {}
            status = str(info.get("status", "")).lower()
            if status in _RATE_LIMIT_DENY_STATUS:
                return True
            # Note: do NOT trigger on `overageStatus` — that field describes
            # the user's overage policy ("rejected" = overage disabled by
            # org), not whether THIS request was denied.  When the org has
            # overage disabled, every rate_limit_event carries
            # overageStatus="rejected" even when status="allowed".  Only
            # the top-level `status` reflects the request outcome.
        elif t == "result" and ev.get("is_error"):
            result_text = (ev.get("result") or "").lower()
            if RATE_LIMIT_RE.search(result_text):
                return True
        elif _is_failure_event(ev):
            # Any other CLI's error-shaped event.  These used to fall through
            # to stage 2 -- which strips EVERY json line, not just the ones
            # stage 1 understood -- so the message was discarded and a real
            # quota stop read as "no rate limit".  That is how a codex sweep
            # burned ~50 puzzles as 1-3s zero-call failures against an
            # exhausted weekly window instead of pausing:
            #   {"type":"error","message":"You've hit your usage limit. ..."}
            #   {"type":"turn.failed","error":{"message":"You've hit ..."}}
            # Scan only the message VALUES, so field names still can't match.
            if RATE_LIMIT_RE.search(_event_message_text(ev).lower()):
                return True
    # Stage 2: regex fallback on the non-JSON portion + stderr
    cleaned_lines = [line for i, line in enumerate(stdout.splitlines()) if i not in json_lines]
    cleaned = "\n".join(cleaned_lines) + "\n" + stderr
    return bool(RATE_LIMIT_RE.search(cleaned))


# Specific failure-mode patterns, evaluated in order.  Distinct from
# detect_rate_limit (boolean used by retry logic) — classify_failure is
# strictly diagnostic, called only on the non-rate-limited fail branch to
# label the FAILED print line so an operator can tell at a glance whether
# the run died on quota, prompt-size, server 5xx, auth, or something else.
_QUOTA_HIT_RE = re.compile(r"hit your (?:session )?limit", re.IGNORECASE)
_PROMPT_TOO_LARGE_RE = re.compile(
    r"prompt is too long|input_too_large|Input exceeds the maximum length"
    r"|piped stdin input exceeds",
    re.IGNORECASE,
)
_SERVER_5XX_RE = re.compile(
    r'"api_error_status"\s*:\s*5\d\d'
    r"|\b5\d\d\s+(?:Internal|Bad|Service|Gateway)",
    re.IGNORECASE,
)
_AUTH_ERR_RE = re.compile(
    r"\bnot logged in\b|please run /login|\bunauthorized\b"
    r"|invalid[\s_-]?token|\b401\b",
    re.IGNORECASE,
)
# The MCP server never came up, so no game tools were ever registered and the
# model had nothing to play with.  Two layers show it: the container runtime
# failing to create the container, and the agent CLI failing its MCP
# handshake.  Either way the session says nothing about the model — without
# this the log reads as a model that declined to act.
_MCP_UNAVAILABLE_RE = re.compile(
    r"handshaking with MCP server failed"
    r"|MCP server initialization failed before tool registration"
    r"|MCP startup failed"
    r"|libpod/containers/create"
    r"|ContentLength=\d+ with Body length 0",
    re.IGNORECASE,
)


def classify_failure(stdout: str, stderr: str) -> str:
    """Finer-grained categorization of a failed (non-ok, non-rate-limited)
    launcher result, for diagnostic output only — NOT used by retry logic.

    Returns one of:
      "quota_hit"        subscription window cap ("hit your limit · resets HH:MM")
      "prompt_too_large" CLI stdin gate or API context window
      "server_error"     HTTP 5xx wrapped by the model API (transient)
      "auth_error"       token unreadable / expired / not logged in
      "mcp_unavailable"  MCP server never registered its tools — host-side
                         fault (container create raced, handshake closed),
                         not a model result
      "rate_limited"     fallback for late-arriving patterns detect_rate_limit
                         didn't structurally catch (kept for symmetry)
      "other"            none of the above — inspect manually

    The retry path stays gated by detect_rate_limit's structured pass.  This
    runs on the FAILED branch only, so the rate_limited fallback is a
    belt-and-braces case (detect_rate_limit already said False).
    """
    # Same strip detect_rate_limit does, for the same reason: with RUST_LOG on,
    # codex traces `account/rateLimits/updated` telemetry on every healthy
    # session, and a raw regex reads that as denial.  Without this, every
    # traced failure — whatever actually killed it — comes back "rate_limited".
    stdout = _strip_tracing_lines(_to_text(stdout))
    stderr = _strip_tracing_lines(_to_text(stderr))
    haystack = stdout + "\n" + stderr
    if _QUOTA_HIT_RE.search(haystack):
        return "quota_hit"
    if _PROMPT_TOO_LARGE_RE.search(haystack):
        return "prompt_too_large"
    if _SERVER_5XX_RE.search(haystack):
        return "server_error"
    if _AUTH_ERR_RE.search(haystack):
        return "auth_error"
    if _MCP_UNAVAILABLE_RE.search(haystack):
        return "mcp_unavailable"
    if RATE_LIMIT_RE.search(haystack):
        return "rate_limited"
    return "other"


# Failure kinds that are TERMINAL — re-running yields the same result, so we
# record a synthetic terminal outcome (below) and skip them on relaunch.
# ``prompt_too_large`` = the agent exhausted its context window (typically via
# repeated restarts/attempts); that exhaustion IS the benchmark result, not an
# infra blip.  Transient kinds (server_error, rate_limited, quota_hit,
# auth_error, other) are deliberately excluded — those we WANT to re-attempt.
TERMINAL_FAILURE_KINDS = frozenset({"prompt_too_large"})

# Deterministic compaction indicator, from the RUST_LOG trace rather than the
# model narrating its own compaction in prose -- which is how it went unseen
# for weeks: gpt-5.5 runs 2 and 3 were compacted on 38 and 53 puzzles with no
# structured event anywhere in the stream.  codex POSTs to
# `responses/compact` and the http client logs the request and its status.
#
# Compaction is NORMAL OPERATION, exactly as in the gpt-5.5 runs, so this is
# deliberately NOT wired into classify_failure or the retry logic: a session
# that compacts and then fails for some unrelated reason must keep its real
# failure kind.  This exists for the post-hoc scorer, which will re-read
# finished trees and count compacted puzzles as failures for the strict arm.
COMPACTION_RE = re.compile(
    r'api\.path="responses/compact"|responses/compact\b|'
    r"Error running remote compact task",
    re.I,
)


def record_terminal_outcome(jsonl_path: Path, kind: str, summary: str) -> bool:
    """Append a synthetic terminal ``outcome`` event to the canonical JSONL.

    Logs a terminal (non-retryable) failure as a first-class benchmark result
    and makes ``WorkspaceState.has_outcome`` True, so a relaunch SKIPS the
    puzzle instead of re-grinding it (a context-exhaustion puzzle can burn
    1.5-2.5h only to re-fail identically).  The event is tagged
    ``recorded_by="run-batch"`` (vs the engine's own game_over outcomes) and
    carries ``game_over=false`` + ``winner=null`` so analysis can score it as
    a distinct category rather than a win/loss.  Best-effort: a write failure
    must not crash the worker (we just lose the skip-on-relaunch optimisation).
    Returns True on success.
    """
    event = {
        "type": "outcome",
        "termination": "context_exhausted" if kind == "prompt_too_large" else kind,
        "game_over": False,
        "winner": None,
        "win_reason": None,
        "recorded_by": "run-batch",
        "failure_kind": kind,
        "summary": summary,
    }
    try:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, "a") as fh:
            fh.write(json.dumps(event) + "\n")
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Token-usage extraction from launcher output
# ---------------------------------------------------------------------------
# The exec launchers invoke the agent CLIs with structured output:
#   - claude: --print --output-format stream-json --verbose
#   - codex:  --json
# Both produce newline-delimited JSON events on stdout.  The final
# "result"-shaped event carries cumulative input/output token counts.
# Best-effort parser: walks all JSON lines, tracks the latest seen
# input/output-token values across known field paths/aliases.  Returns
# None when no parseable usage is found (e.g. agent CLI didn't emit
# JSON, the run errored before any usage event, or the schema changed
# beyond what this parser knows about).  Non-regressive: callers print
# the run line without tokens when this returns None.


def _find_usage_dict(obj) -> dict | None:
    """Locate a dict that looks like an LLM usage record inside an event."""
    if not isinstance(obj, dict):
        return None
    direct = obj.get("usage")
    if isinstance(direct, dict):
        return direct
    for key in ("message", "response", "result", "data"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            nested = sub.get("usage")
            if isinstance(nested, dict):
                return nested
    return None


def _coalesce_input_tokens(u: dict) -> int | None:
    """Sum the input-side fields of a usage dict, accounting for the
    Anthropic-style cache_{creation,read}_input_tokens splits."""
    base_keys = ("input_tokens", "prompt_tokens", "in_tokens", "input")
    cache_keys = ("cache_creation_input_tokens", "cache_read_input_tokens")
    base: int | None = None
    for k in base_keys:
        v = u.get(k)
        if isinstance(v, (int, float)):
            base = int(v)
            break
    if base is None:
        return None
    extra = sum(int(u[k]) for k in cache_keys if isinstance(u.get(k), (int, float)))
    return base + extra


def _coalesce_output_tokens(u: dict) -> int | None:
    for k in ("output_tokens", "completion_tokens", "out_tokens", "output"):
        v = u.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    return None


def extract_usage_from_log(stdout: str) -> dict | None:
    """Best-effort token-usage extraction from a launcher's JSONL stdout.

    Walks every line that parses as a JSON object, finds usage-shaped
    sub-dicts, and tracks the latest seen input/output counts.  Both
    agent CLIs emit a final "result"-shaped event with cumulative
    totals, so latest-wins gives the right answer.  Returns
    ``{"in", "out", "total"}`` or ``None`` if nothing parseable found.
    """
    stdout = _to_text(stdout)
    last_in: int | None = None
    last_out: int | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except Exception:
            continue
        usage = _find_usage_dict(event)
        if usage is None:
            continue
        i = _coalesce_input_tokens(usage)
        if i is not None:
            last_in = i
        o = _coalesce_output_tokens(usage)
        if o is not None:
            last_out = o
    if last_in is None and last_out is None:
        return None
    i = last_in if last_in is not None else 0
    o = last_out if last_out is not None else 0
    return {"in": i, "out": o, "total": i + o}


# ---------------------------------------------------------------------------
# Run-batch: shared state + worker
# ---------------------------------------------------------------------------


@dataclass
class BatchState:
    """Shared-across-workers coordination for concurrent run-batch."""

    agent: str
    args: argparse.Namespace
    pause_until: float = 0.0  # epoch seconds; workers sleep past this
    rate_limit_streak: int = 0
    probe_fail_streak: int = 0  # consecutive mid-run usage-probe failures
    success: int = 0
    fail: int = 0
    lock: threading.Lock | None = None

    def __post_init__(self):
        self.lock = threading.Lock()

    def maybe_global_pause(self) -> None:
        """Block until any active global pause clears AND usage is actually
        back under threshold.

        Sleeps until ``pause_until``; then RE-PROBES usage and, if still over
        a stop threshold, re-pauses and keeps looping — so no work is launched
        until quota has genuinely freed.  This closes the "trickle" failure
        mode: a quota pause is capped at ``--rate-limit-pause-seconds`` (1h),
        but a long-window cap (the 7-day reserve) doesn't reset for many
        hours.  Without the re-probe the capped sleep would expire while the
        7-day cap was still exhausted, letting ONE puzzle run per cycle and
        slowly burning the reserve back down toward 0 — exactly the
        "loop → realise out of quota → stop → partially loop again" churn we
        want to avoid.  The re-probe only fires on cycles where we actually
        waited, so the common (un-paused) path stays a single early return
        with no extra HTTP call."""
        waited = False
        while True:
            now = time.time()
            with self.lock:
                wait = self.pause_until - now
            if wait > 0:
                time.sleep(min(wait, 30))  # 30s ticks for Ctrl-C responsiveness
                waited = True
                continue
            # pause_until reached.
            if not waited:
                return  # never paused this call — nothing to confirm
            # We slept on a pause; confirm quota actually freed before
            # letting the caller launch work.  If preflight is disabled or
            # usage is unreadable, fall through (best-effort).
            if self.args.no_preflight:
                return
            usage = fetch_usage(self.agent)
            if not _usage_is_gating_capable(usage):
                # Gating is required (no_preflight returned above) but the probe
                # is still down — re-pause instead of proceeding ungated.  Safe
                # by design: better to stall the sweep than burn quota uncapped.
                self.request_global_pause(
                    self.args.rate_limit_pause_seconds,
                    "usage probe still unavailable — staying paused (gating required)",
                )
                continue
            result = usage_preflight_pause_seconds(
                usage,
                self.args.five_hour_stop_pct,
                self.args.seven_day_stop_pct,
                self.args.rate_limit_pause_seconds,
                getattr(self.args, "seven_day_ramp_parsed", None),
            )
            if result is None:
                return  # under threshold — quota freed, proceed
            # Still over: re-pause (re-logs the window + reset time) and loop.
            # No puzzle runs in between — this is the trickle fix.
            pause_s, reason = result
            self.request_global_pause(pause_s, reason)

    def request_global_pause(self, seconds: float, reason: str) -> None:
        with self.lock:
            new_until = time.time() + seconds
            if new_until > self.pause_until:
                self.pause_until = new_until
                print(
                    f"[{self.agent}/run-batch] global pause ({seconds:.0f}s): {reason}",
                    flush=True,
                )

    def preflight(self) -> None:
        """Probe usage; if over threshold, request a global pause.  If the probe
        is unavailable while gating is required, do NOT silently proceed
        ungated — count consecutive failures and pause loudly past a small
        tolerance (a single transient blip is absorbed; a sustained outage
        stalls the sweep rather than burning quota uncapped)."""
        if self.args.no_preflight:
            return
        usage = fetch_usage(self.agent)
        if not _usage_is_gating_capable(usage):
            with self.lock:
                self.probe_fail_streak += 1
                streak = self.probe_fail_streak
            if streak >= _USAGE_PROBE_MIDRUN_TOLERANCE:
                self.request_global_pause(
                    self.args.rate_limit_pause_seconds,
                    f"usage probe unavailable {streak}x in a row — pausing rather "
                    f"than run ungated (fix auth/network to resume; Ctrl-C to abort)",
                )
            return
        with self.lock:
            self.probe_fail_streak = 0
        result = usage_preflight_pause_seconds(
            usage,
            self.args.five_hour_stop_pct,
            self.args.seven_day_stop_pct,
            self.args.rate_limit_pause_seconds,
            getattr(self.args, "seven_day_ramp_parsed", None),
        )
        if result is not None:
            pause_s, reason = result
            self.request_global_pause(pause_s, reason)


# Drain flag — set by the signal handler, polled by the dispatch loops
# to stop submitting new work while letting in-flight work finish.
_drain_requested: bool = False


def is_drain_requested() -> bool:
    """Return True after the signal handler has been triggered."""
    return _drain_requested


def install_signal_handler() -> None:
    """Install SIGINT/SIGTERM handlers that flip the drain flag.

    First signal: graceful drain — in-flight workers finish, queued
    futures get cancelled (via Future.cancel(), which only affects
    futures that haven't started running), no new sequential work
    starts.  Re-invoke to resume; completed workspaces are skipped
    automatically via the outcome-event check.

    Second signal: immediate exit (sys.exit(130)) — the user really
    wants out, take no more care of in-flight launchers.
    """
    seen = {"count": 0}

    def handler(signum, frame):  # noqa: ARG001
        global _drain_requested
        seen["count"] += 1
        if seen["count"] == 1:
            _drain_requested = True
            print(
                "\n[run-batch] interrupted — draining: in-flight "
                "workspaces will finish, queued workspaces will be "
                "cancelled.  Re-invoke to resume; completed workspaces "
                "are skipped automatically.  Send signal again to "
                "force-exit immediately.",
                file=sys.stderr,
            )
        else:
            print(
                "\n[run-batch] second signal — force-exit.",
                file=sys.stderr,
            )
            sys.exit(130)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def _archive_stale_partial_log(jsonl_path: Path) -> None:
    """Host-side pre-archive of a partial/corrupt results log before a (re-)run.

    The container's own non-destructive guard (server.py `_handle_existing_log`)
    archives an existing partial log with ``os.rename``, which FAILS on some
    podman bind-mount volumes (macOS virtiofs: rename can return EXDEV / EPERM
    even within one directory).  On that failure the container ABORTS before it
    starts its MCP server, so codex reports "connection closed: initialize
    response" and the puzzle never progresses — an infinite non-terminal re-run
    loop for every workspace that carries a crashed partial log (its jsonl has
    no genuine terminal, so has_outcome keeps it pending and run-batch relaunches
    it forever).

    Doing it here sidesteps the container limitation: the host results dir is a
    plain (Mutagen-synced) local fs where rename works, and clearing the big log
    before launch also avoids re-parsing it inside the memory-capped container.
    The caller MUST only invoke this for a log with NO genuine terminal outcome
    (a pending workspace, by construction) so a real result is never archived
    away.  Best-effort: any failure leaves the log in place (worst case the
    container tries its own archive and the puzzle simply stays pending — no
    genuine result is ever lost)."""
    if not jsonl_path.is_file():
        return
    ts = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    backup = jsonl_path.with_name(f"{jsonl_path.stem}.partial-{ts}.jsonl")
    try:
        jsonl_path.rename(backup)
    except OSError:
        # A local-fs rename shouldn't fail; if it does, drop the partial (it
        # holds no genuine result) so the container still starts fresh.
        try:
            jsonl_path.unlink()
        except OSError:
            pass


# Minimum spacing between launcher spawns.
#
# Every launcher starts the MCP server as a container, so N workers starting
# together fire N container-creates at the runtime's API at once.  That is
# precisely what a cold start does: the pool submits every workspace up front,
# so `--concurrency N` means N simultaneous creates in the first second.
#
# On macOS the podman client talks to a Linux VM over an HTTP socket, and that
# burst races it:
#
#   Error: Post "http://d/v6.1.0/libpod/containers/create":
#          http: ContentLength=1763 with Body length 0
#
# The create is lost, the MCP stdio server never comes up, the agent CLI's
# handshake closes, no game tools are registered, and the model correctly
# reports it cannot play — burning a session on a host fault it had no part
# in.  gpt-5.6-luna run 2 (2026-08-16) lost all four cold-start sessions this
# way inside two seconds; the four that replaced them happened to start
# seconds apart and every one of them ran fine.  Run 1 survived the same host
# only by being restarted 14 times.
#
# Spacing the spawns serialises the burst.  It costs at most
# spacing × (concurrency - 1) once, and only at cold start: once sessions are
# running they finish minutes apart and the gate never blocks.  Native Linux
# podman doesn't have the race, but the delay is too small there to be worth
# a host-conditional.
LAUNCH_SPACING_SECONDS = float(os.environ.get("YUGI_LAUNCH_SPACING_SECONDS", "8"))
_LAUNCH_GATE = threading.Lock()
_LAST_LAUNCH_AT = 0.0


def _await_launch_slot() -> None:
    """Block until LAUNCH_SPACING_SECONDS have passed since the previous
    launcher spawn.  Held across the sleep so waiters queue rather than all
    wake at once."""
    global _LAST_LAUNCH_AT
    if LAUNCH_SPACING_SECONDS <= 0:
        return
    with _LAUNCH_GATE:
        wait = _LAST_LAUNCH_AT + LAUNCH_SPACING_SECONDS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST_LAUNCH_AT = time.monotonic()


def run_one(state: WorkspaceState, timeout_s: int) -> tuple[bool, bool, str, str, str, dict | None]:
    """Run one workspace's launcher.  Returns:
    (succeeded, rate_limited, summary, stdout, stderr, usage).

    ``timeout_s`` of 0 (or <0) means no subprocess timeout — the only
    intended restriction on the agent's runtime is its context window
    and the user's subscription quota (gated separately via the pre-
    flight usage probe). The historic 3600s default capped legitimate
    long-running puzzles; the new default is 0.

    Never raises — any exception (timeout, missing launcher, OS-level
    subprocess failure, etc.) is folded into a (False, False, ...)
    result so the surrounding worker can record the failure and move
    on to the next workspace instead of aborting the batch.
    """
    eff_timeout: float | None = None if (timeout_s is None or timeout_s <= 0) else float(timeout_s)
    # Suppress macOS Python's "MallocStackLogging: can't turn off..." stderr
    # spam from short-lived python helpers some agent CLIs spawn internally.
    env = os.environ.copy()
    for k in ("MallocStackLogging", "MallocStackLoggingNoCompact", "MallocStackLoggingDirectory"):
        env.pop(k, None)
    _await_launch_slot()
    try:
        proc = subprocess.run(
            [str(state.launcher)],
            cwd=str(state.workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
        )
    except subprocess.TimeoutExpired as e:
        # Python stdlib quirk: TimeoutExpired's `stdout` / `stderr`
        # are the raw byte buffers captured before the timeout fired,
        # NOT the decoded text — the text-mode decode only happens on
        # successful completion of subprocess.run.  Coerce to str so
        # downstream parsers (detect_rate_limit, extract_usage_from_log)
        # don't blow up with `<bytes>.startswith(<str>)`.
        so = _to_text(e.stdout)
        se = _to_text(e.stderr)
        # The runner inside the launcher may have written a valid
        # outcome event (e.g. game_over) BEFORE the launcher itself got
        # SIGKILL'd at the wallclock deadline.  Re-check the workspace
        # jsonl after the timeout — if outcome present, count it as
        # success despite the timeout (the puzzle did finish; the agent
        # CLI just hadn't tidied up by the deadline).
        usage = extract_usage_from_log(so)
        if state.has_outcome:
            return (
                True,
                False,
                f"timeout after {timeout_s}s, outcome event present",
                so,
                se,
                usage,
            )
        return (
            False,
            False,
            f"timeout after {timeout_s}s",
            so,
            se,
            usage,
        )
    except (FileNotFoundError, PermissionError, NotADirectoryError) as e:
        return (
            False,
            False,
            f"launcher unrunnable: {type(e).__name__}: {e}",
            "",
            "",
            None,
        )
    except Exception as e:
        # Defensive catch-all so a single broken workspace can't kill
        # the whole batch.  We log type+message; full traceback would
        # be noise across N concurrent workers and is reproducible by
        # running the launcher manually.
        return (
            False,
            False,
            f"launcher error: {type(e).__name__}: {e}",
            "",
            "",
            None,
        )
    rate_limited = detect_rate_limit(proc.stdout or "", proc.stderr or "")
    usage = extract_usage_from_log(proc.stdout or "")
    if rate_limited:
        return (
            False,
            True,
            f"rate-limited (exit={proc.returncode})",
            proc.stdout,
            proc.stderr,
            usage,
        )
    if state.has_outcome:
        return (
            True,
            False,
            f"exit={proc.returncode}, outcome event present",
            proc.stdout,
            proc.stderr,
            usage,
        )
    return (
        False,
        False,
        f"exit={proc.returncode}, no outcome event",
        proc.stdout,
        proc.stderr,
        usage,
    )


def process_workspace(idx: int, total: int, w: WorkspaceState, batch: BatchState) -> None:
    """Worker entry point — runs ONE workspace with rate-limit-aware
    retry semantics.  Updates batch.success / batch.fail.

    Never raises — top-level try/except wraps the loop so a malformed
    workspace, an unexpected exception in run_one, or a transient
    error during preflight/pause coordination only fails THIS worker,
    not the whole batch.  Other workers continue uninterrupted.
    """
    try:
        _process_workspace_inner(idx, total, w, batch)
    except Exception as e:
        with batch.lock:
            batch.fail += 1
        print(
            f"  [{idx}/{total}] {w.puzzle_id} FAILED "
            f"(worker exception: {type(e).__name__}: {e}); "
            f"see {w.workspace}/{batch.agent}-exec.log if it exists",
            flush=True,
        )


def _process_workspace_inner(idx: int, total: int, w: WorkspaceState, batch: BatchState) -> None:
    # --prep-on-demand: workspace may not exist yet (discover_from_dataset
    # constructs WorkspaceStates from the dataset, not from runs_root); prep
    # here before running.  Only PENDING workspaces reach this worker (done
    # ones are filtered out via has_outcome on the durable jsonl BEFORE the
    # pool), so we ALWAYS (re-)invoke prep for them instead of gating on
    # launcher-presence: prep-session.sh is validity-aware idempotent — a fast
    # no-op when the workspace is already valid, but it regenerates one whose
    # config is broken.  Gating on `not launcher.is_file()` alone let a
    # workspace prepped by the old `codex exec -c` override code — no
    # [mcp_servers.yugi-bench] block in config.toml, so codex starts 0 tool
    # calls → agent_disconnected → never a terminal outcome → re-run forever —
    # survive re-runs unhealed.  Always consulting prep self-heals it.  (claude
    # prep-session.sh keeps its launcher-presence skip, so this is a fast no-op
    # there.)
    if getattr(batch.args, "prep_on_demand", False):
        prep_script = _agent_scripts_dir(batch.agent) / "prep-session.sh"
        try:
            prep_workspace_on_demand(
                batch.agent,
                w.puzzle_id,
                prep_script,
                Path(batch.args.runs_root).expanduser().resolve(),
            )
        except Exception as e:
            with batch.lock:
                batch.fail += 1
            print(
                f"  [{idx}/{total}] {w.puzzle_id} PREP FAILED ({type(e).__name__}: {e})",
                flush=True,
            )
            return

    attempt = 0
    while True:
        attempt += 1
        # Honour any global pause set by other workers.
        batch.maybe_global_pause()
        # Probe before launching (cheap; 1 HTTP call).
        batch.preflight()
        batch.maybe_global_pause()

        print(
            f"[{idx}/{total}] {w.puzzle_id} attempt={attempt} ...",
            flush=True,
        )
        # Clear any partial/corrupt leftover results log HOST-SIDE so the
        # container starts "fresh" and never hits its own rename-based archive,
        # which aborts on macOS podman bind-mounts (→ MCP never starts →
        # "connection closed: initialize response").  Guard on has_outcome
        # (re-read live from the jsonl) so a genuine terminal is never touched.
        if not w.has_outcome:
            _archive_stale_partial_log(w.jsonl)
        t0 = time.time()
        ok, rate_limited, summary, _stdout, _stderr, usage = run_one(
            w, batch.args.per_session_timeout_seconds
        )
        elapsed = time.time() - t0

        # Mirror the agent CLI's stdout/stderr into the durable results tree
        # so audit-system.py + post-hoc forensics don't depend on workspaces
        # surviving cleanup (per the design intent in discover_workspaces:
        # workspaces are SCRATCH, results are the durable record).  Lands
        # at <results_root>/<agent>/<puzzle_id>.exec.log, alongside the
        # MCP server's <puzzle_id>.jsonl which is already there via bind
        # mount.  Truncate-on-write mirrors the launcher's `tee
        # claude-exec.log` semantic so the durable copy always reflects the
        # LATEST attempt — identical to what's in the workspace.  Atomic
        # rename so a concurrent audit reader never sees a torn write.
        # Best-effort — a mirror failure (disk full, share unmounted) MUST
        # NOT kill the worker; we just lose the durable copy for THIS run.
        try:
            results_log = w.jsonl.with_suffix(".exec.log")
            results_log.parent.mkdir(parents=True, exist_ok=True)
            payload = _to_text(_stdout)
            se = _to_text(_stderr)
            if se:
                payload += "\n--- stderr ---\n" + se
            tmp = results_log.with_name(f".{results_log.name}.tmp.{os.getpid()}")
            tmp.write_text(payload)
            tmp.replace(results_log)
        except Exception:
            pass

        usage_suffix = (
            f", in={usage['in']} out={usage['out']} tot={usage['total']}" if usage else ""
        )

        if rate_limited:
            with batch.lock:
                batch.rate_limit_streak += 1
                streak = batch.rate_limit_streak
            if streak >= batch.args.max_rate_limit_retries:
                print(
                    f"[{batch.agent}/run-batch] {streak} consecutive rate-limit "
                    f"hits across workers — likely the 7-day cap.  Bailing; "
                    f"re-invoke later to resume.",
                    flush=True,
                )
                # Set a long pause so other workers don't hammer.
                batch.request_global_pause(
                    batch.args.rate_limit_pause_seconds,
                    "max-rate-limit-retries reached",
                )
                with batch.lock:
                    batch.fail += 1
                return
            batch.request_global_pause(
                batch.args.rate_limit_pause_seconds,
                f"workspace {w.puzzle_id} rate-limited (streak={streak}/"
                f"{batch.args.max_rate_limit_retries})",
            )
            print(
                f"  [{idx}/{total}] {w.puzzle_id} rate-limited "
                f"({elapsed:.0f}s); retrying after pause",
                flush=True,
            )
            continue  # retry SAME workspace

        # Either succeeded or failed cleanly — reset the streak.
        with batch.lock:
            batch.rate_limit_streak = 0
            if ok:
                batch.success += 1
            else:
                batch.fail += 1
        if ok:
            print(
                f"  [{idx}/{total}] {w.puzzle_id} DONE ({elapsed:.0f}s, {summary}{usage_suffix})",
                flush=True,
            )
        else:
            kind = classify_failure(_stdout, _stderr)
            terminal = ""
            if kind in TERMINAL_FAILURE_KINDS and record_terminal_outcome(w.jsonl, kind, summary):
                terminal = ", logged terminal (skipped on relaunch)"
            print(
                f"  [{idx}/{total}] {w.puzzle_id} FAILED "
                f"({elapsed:.0f}s, kind={kind}{terminal}, {summary}{usage_suffix}); see "
                f"{w.workspace}/{batch.agent}-exec.log",
                flush=True,
            )
        return


def main(agent: str, argv: list[str] | None = None) -> int:
    """Entry point.  ``agent`` is one of {"codex", "claude"}."""
    # Agent-aware quota stop-thresholds.  claude is far more quota-heavy
    # per puzzle than codex (one session re-sends the full omniscient
    # state each turn, so a single puzzle can burn several % of the 5h
    # cap; 11M input tokens observed on a 63-tool-call win).  The
    # preflight gate is only checked *between* puzzles, so claude needs a
    # bigger headroom buffer to absorb a heavy single-puzzle overshoot
    # without tipping into a hard 429 mid-session, plus room for the
    # always-on background process that shares the same subscription budget.
    # Lowering claude's 5h gate costs ~zero coverage on a multi-day
    # sweep (total coverage is 7d-bound; the 5h window resets every 5h),
    # and the lower 7d gate reserves weekly headroom for the principal's
    # return.  codex keeps the original 80%/95% defaults.
    default_5h_stop = 60.0 if agent == "claude" else 80.0
    default_7d_stop = 85.0 if agent == "claude" else 95.0
    ap = argparse.ArgumentParser(
        prog=f"{agent}/run-batch",
        description=(
            f"Sequentially or concurrently run every pending {agent} "
            f"workspace under ~/yugi-bench-runs/.  Idempotent + "
            f"mixed-mode safe + rate-limit aware."
        ),
    )
    ap.add_argument(
        "--runs-root",
        default=DEFAULT_RUNS_ROOT,
        help=f"Workspace root (default: {DEFAULT_RUNS_ROOT})",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Max concurrent sessions (default 1 = sequential).  Each "
            "session spawns its own MCP container; memory + CPU "
            "scale linearly.  Quota burns N× faster too."
        ),
    )
    ap.add_argument(
        "--per-session-timeout-seconds",
        type=int,
        default=0,
        help=(
            "Wallclock cap per session before SIGKILL. 0 (default) = no "
            "timeout — only restrictions on agent runtime are context "
            "window and subscription quota (the latter gated by the "
            "pre-flight usage probe). Historic 3600s cap was killing "
            "legitimately long puzzles."
        ),
    )
    ap.add_argument(
        "--results-root",
        default=str(Path.home() / "yugi-bench-results"),
        help=(
            "Where per-puzzle result JSONLs land (one tree per agent: "
            "<results-root>/<agent>/<puzzle_id>.jsonl). Separate from "
            "--runs-root which holds scratch workspaces. Default: "
            "~/yugi-bench-results/. Legacy in-workspace results are "
            "still discovered for backwards compatibility."
        ),
    )
    ap.add_argument(
        "--rate-limit-pause-seconds",
        type=int,
        default=3600,
        help=(
            "Cap on pause duration (default 3600s = 1h).  Used both "
            "for the pre-flight 'sleep until reset' (capped) and for "
            "the post-flight 429-detected pause."
        ),
    )
    ap.add_argument(
        "--max-rate-limit-retries",
        type=int,
        default=5,
        help=(
            "Bail if rate-limit fires this many times in a row across "
            "all workers without a successful session in between.  "
            "Default 5 = ~5h of waiting before giving up."
        ),
    )
    ap.add_argument(
        "--five-hour-stop-pct",
        type=float,
        default=default_5h_stop,
        help=(
            "Pause-and-wait when 5-hour utilization crosses this "
            f"(default {default_5h_stop:.0f}%% for {agent}; "
            "claude=60 / codex=80 — claude burns the cap far faster)."
        ),
    )
    ap.add_argument(
        "--seven-day-stop-pct",
        type=float,
        default=default_7d_stop,
        help=(
            "Pause-and-wait when 7-day utilization crosses this "
            f"(default {default_7d_stop:.0f}%% for {agent}; "
            "claude=85 / codex=95 — leaves weekly headroom on long sweeps)."
        ),
    )
    ap.add_argument(
        "--seven-day-ramp",
        type=str,
        default=None,
        metavar="START:END",
        help=(
            "Replace the flat --seven-day-stop-pct with a threshold that scales "
            "linearly across the weekly window, e.g. '50:100' = pause at 50%% "
            "utilisation at the top of the week rising to 100%% at the reset.  "
            "Unused weekly quota is lost at the reset, so a flat cap is too "
            "permissive early (spending the budget on day one starves everything "
            "sharing it) and too strict late (the alternative to spending is "
            "throwing it away)."
        ),
    )
    ap.add_argument(
        "--no-preflight",
        action="store_true",
        help=("Skip the pre-flight usage probe; rely only on post-flight 429 detection."),
    )
    ap.add_argument(
        "--prep-on-demand",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enumerate puzzles from the dataset and prep each workspace on "
            "demand as the worker reaches it (idempotent via prep-session.sh) "
            "— a true one-command flow, no separate prep-batch.sh step needed.  "
            "ON BY DEFAULT; pass --no-prep-on-demand to walk the pre-prepared "
            "runs_root tree instead (the historical behaviour; useful when "
            "the dataset jsonls aren't on disk or you've already prepped a "
            "custom subset via prep-batch.sh)."
        ),
    )
    ap.add_argument(
        "--strategy",
        default="all",
        help=(
            "Puzzle-selection strategy (forwarded to _lib/pick_puzzles.py — "
            "same set prep-batch.sh accepts: easy / random / all / "
            "verified-easy / verified / list:ID,ID,... / list@FILE).  Default 'all' = "
            "every puzzle in the dataset.  Only used under --prep-on-demand "
            "(the default); ignored when --no-prep-on-demand."
        ),
    )
    ap.add_argument(
        "--count",
        type=int,
        default=999,
        help=(
            "Max puzzles to select via --strategy (ignored when strategy=all; "
            "default 999 ~ unlimited).  Only used under --prep-on-demand."
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Discover and print workspaces without running anything.  "
            "Also probes + reports current usage if available."
        ),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Cap the number of workspaces to process this invocation "
            "(applied AFTER --offset / --only / --puzzle-ids).  "
            "Idempotent skipping of already-done workspaces still "
            "applies, so re-invoking continues from where the previous "
            "limit stopped."
        ),
    )
    ap.add_argument(
        "--offset",
        type=int,
        default=0,
        help=(
            "Skip the first N pending workspaces before processing "
            "(applied AFTER --only / --puzzle-ids, BEFORE --limit)."
        ),
    )
    ap.add_argument(
        "--only",
        type=str,
        default=None,
        help=(
            "Only process workspaces for this single puzzle_id.  "
            "Matches via metadata.json's puzzle_id field, so "
            "timestamped workspace dir suffixes don't interfere."
        ),
    )
    ap.add_argument(
        "--puzzle-ids",
        type=str,
        default=None,
        help=("Comma-separated list of puzzle_ids to process.  Like --only but for multiple ids."),
    )
    ap.add_argument(
        "--run-label",
        type=str,
        default=os.environ.get("YUGI_RUN_LABEL", ""),
        help=(
            "Name this sweep (e.g. 'run2').  Stamps the results tree with "
            "_RUN.json and REFUSES to run if that tree belongs to a different "
            "run — the guard that keeps repeat sweeps independent, so a pass@k "
            "over them isn't silently pass@1 counted twice.  Resuming the same "
            "label into the same tree is allowed (that's an interrupted sweep "
            "continuing).  Empty (default) = historical behaviour, stamp "
            "recorded for provenance but not enforced.  Env: YUGI_RUN_LABEL."
        ),
    )
    ap.add_argument(
        "--claude-model",
        type=str,
        default=None,
        help=(
            "Claude model to pin (claude agent only), e.g. 'claude-opus-4-8[1m]'.  "
            "The [1m] suffix is load-bearing: the bare name is the 200k variant, "
            "which moves the prompt_too_large frontier.  Exported as CLAUDE_MODEL.  "
            "REQUIRED — no default, because an unpinned launcher once tracked the "
            "account default across a model change mid-sweep."
        ),
    )
    ap.add_argument(
        "--claude-effort",
        type=str,
        default=None,
        help=(
            "Reasoning effort to pin (claude agent only): low|medium|high|xhigh|max.  "
            "Exported as CLAUDE_EFFORT.  REQUIRED — no default."
        ),
    )
    ap.add_argument(
        "--codex-reasoning-effort",
        type=str,
        default=None,
        help=(
            "Reasoning effort to pin (codex agent only): minimal|low|medium|high|"
            "xhigh|max ('max' is valid for the gpt-5.6 family).  Exported as "
            "CODEX_REASONING_EFFORT so prep-session.sh pins it into config.toml and "
            "exec-launcher.sh asserts it.  REQUIRED — there is no default, because a "
            "sweep whose effort was inherited cannot be compared with one whose was "
            "not.  Falls back to the CODEX_REASONING_EFFORT env var."
        ),
    )
    ap.add_argument(
        "--codex-model",
        type=str,
        default=None,
        help=(
            "Codex model to pin (codex agent only), e.g. gpt-5.4.  Exported as "
            "CODEX_MODEL so prep-session.sh + exec-launcher.sh pin + assert it.  "
            "More robust than an env-var prefix, which can be silently lost when a "
            "multi-line paste splits.  Falls back to the CODEX_MODEL env var; codex "
            "runs fail fast if neither is set."
        ),
    )
    args = ap.parse_args(argv)

    # Codex model: --codex-model wins and is exported so the prep-session.sh
    # subprocess + the exec launcher both inherit it.  Fail fast here — before any
    # prep — if the codex model isn't set either way (an env-var prefix on the
    # command can be lost to a split multi-line paste; that surfaced as a per-
    # puzzle PREP FAILED instead of one clear up-front error).
    #
    # Reasoning effort travels with the model and is required on the same
    # terms: the same model at max and at low are different systems, so a run
    # that inherited its effort cannot be compared with one that did not.
    # Neither has a default (2026-08-11) — missing is an error, and it
    # is raised here, once, rather than as 216 identical per-puzzle PREP
    # FAILEDs.
    if agent == "codex":
        if args.codex_model:
            os.environ["CODEX_MODEL"] = args.codex_model
        if args.codex_reasoning_effort:
            os.environ["CODEX_REASONING_EFFORT"] = args.codex_reasoning_effort
        missing = [
            flag
            for flag, env in (
                ("--codex-model", "CODEX_MODEL"),
                ("--codex-reasoning-effort", "CODEX_REASONING_EFFORT"),
            )
            if not os.environ.get(env)
        ]
        if missing and not args.dry_run:
            print(
                f"[codex/run-batch] ERROR: missing required args: {', '.join(missing)}.\n"
                "  Both are pinned into config.toml/metadata.json and re-asserted by the\n"
                "  exec launcher, so codex's own defaults are never silently used.\n"
                "  e.g. --codex-model gpt-5.6-luna --codex-reasoning-effort max",
                file=sys.stderr,
            )
            return 2
        # Refuse to run on an unpinned CLI.  0.147.0 routes every MCP tool call
        # through the code-mode host and fails closed when that host is
        # disabled, so a silent auto-update does not degrade the sweep -- it
        # stops it dead, after burning quota on attempts that record nothing.
        pinned = None
        if CODEX_PINNED_VERSION_FILE.exists():
            pinned = CODEX_PINNED_VERSION_FILE.read_text().strip()
        actual = codex_cli_version()
        if pinned and actual and actual != pinned and not args.dry_run:
            print(
                f"[codex/run-batch] ERROR: codex {actual} is installed but this "
                f"harness is pinned to {pinned}.\n"
                f"  Install the pinned version, or change the pin deliberately in\n"
                f"  {CODEX_PINNED_VERSION_FILE} and re-verify the lockdown with\n"
                f"  agent-mcp-eval/codex/check-feature-lockdown.py --check",
                file=sys.stderr,
            )
            return 2

        effort = os.environ.get("CODEX_REASONING_EFFORT")
        if effort and effort not in CODEX_REASONING_EFFORTS:
            # codex itself accepts an unknown value without complaint, so this
            # check is the only thing standing between a typo and a sweep that
            # silently ran at whatever the server fell back to.
            print(
                f"[codex/run-batch] ERROR: unknown reasoning effort {effort!r}.\n"
                f"  One of: {', '.join(sorted(CODEX_REASONING_EFFORTS))}",
                file=sys.stderr,
            )
            return 2

    if agent == "claude":
        if args.claude_model:
            os.environ["CLAUDE_MODEL"] = args.claude_model
        if args.claude_effort:
            os.environ["CLAUDE_EFFORT"] = args.claude_effort
        missing = [
            flag
            for flag, env in (
                ("--claude-model", "CLAUDE_MODEL"),
                ("--claude-effort", "CLAUDE_EFFORT"),
            )
            if not os.environ.get(env)
        ]
        if missing and not args.dry_run:
            print(
                f"[claude/run-batch] ERROR: missing required args: {', '.join(missing)}.\n"
                "  Both are pinned into the workspace and asserted by the exec launcher,\n"
                "  so the account default is never silently used.\n"
                "  e.g. --claude-model 'claude-opus-4-8[1m]' --claude-effort xhigh",
                file=sys.stderr,
            )
            return 2
        effort = os.environ.get("CLAUDE_EFFORT")
        if effort and effort not in CLAUDE_EFFORTS:
            print(
                f"[claude/run-batch] ERROR: unknown reasoning effort {effort!r}.\n"
                f"  One of: {', '.join(sorted(CLAUDE_EFFORTS))}",
                file=sys.stderr,
            )
            return 2

    seven_day_ramp = None
    if args.seven_day_ramp:
        try:
            lo, hi = (float(x) for x in args.seven_day_ramp.split(":", 1))
        except ValueError:
            print(
                f"[{agent}/run-batch] ERROR: --seven-day-ramp must be START:END, "
                f"e.g. 50:100 (got {args.seven_day_ramp!r})",
                file=sys.stderr,
            )
            return 2
        if not (0 <= lo <= 100 and 0 <= hi <= 100) or lo > hi:
            print(
                f"[{agent}/run-batch] ERROR: --seven-day-ramp {args.seven_day_ramp!r} "
                "must be two percentages in 0..100 with START <= END.",
                file=sys.stderr,
            )
            return 2
        seven_day_ramp = (lo, hi)
    args.seven_day_ramp_parsed = seven_day_ramp

    # One container start per sweep, not per puzzle.
    if not args.dry_run:
        ok, detail = image_server_matches_repo(Path(__file__).resolve().parent.parent.parent)
        if not ok:
            print(f"[{agent}/run-batch] ERROR: stale container image.\n  {detail}", file=sys.stderr)
            return 2
        print(f"[{agent}/run-batch] {detail}")

    install_signal_handler()
    runs_root = Path(args.runs_root).expanduser().resolve()
    results_root = Path(args.results_root).expanduser().resolve()
    # Export the resolved roots so prep-session.sh (spawned as a subprocess by
    # prep_workspace_on_demand) writes workspaces to EXACTLY the same paths
    # run-batch discovers from.  Without this, a --runs-root/--results-root flag
    # that doesn't match the YUGI_*_ROOT env would make prep write where
    # run-batch isn't looking → spurious "workspace missing" prep failures.
    os.environ["YUGI_RUNS_ROOT"] = str(runs_root)
    os.environ["YUGI_RESULTS_ROOT"] = str(results_root)

    # Reconcile this invocation against whatever run already owns the results
    # tree, BEFORE prepping or running anything.  Under --run-label this is the
    # independence guard for repeat sweeps (pass@k); unlabelled it just records
    # provenance.  See _lib/run_stamp.py for the four cases.
    if not args.dry_run:
        try:
            stamp = ensure_stamp(
                results_root / agent,
                agent=agent,
                run_label=args.run_label,
                model=os.environ.get("CODEX_MODEL" if agent == "codex" else "CLAUDE_MODEL"),
                strategy=args.strategy if args.prep_on_demand else None,
            )
        except RunStampConflict as e:
            print(f"[{agent}/run-batch] ERROR: {e}", file=sys.stderr)
            return 2
        if args.run_label:
            print(
                f"[{agent}/run-batch] run-label={args.run_label!r} "
                f"(started {stamp.get('started_at')}, code {(stamp.get('code_commit') or '?')[:8]}"
                f"{'+dirty' if stamp.get('code_dirty') else ''}) -> {results_root / agent}"
            )

    # One-time shared-dir setup BEFORE workers spawn. Pre-creates the
    # auth.json symlink (codex) so per-workspace prep-session.sh
    # invocations don't race on it under --concurrency.
    if not args.dry_run:
        setup_shared_dir(agent, runs_root)

    if args.prep_on_demand:
        repo_root = Path(__file__).resolve().parent.parent.parent
        try:
            workspaces = discover_from_dataset(
                repo_root,
                agent,
                results_root,
                runs_root,
                args.strategy,
                args.count,
            )
        except Exception as e:
            print(
                f"[{agent}/run-batch] --prep-on-demand discovery failed: {e}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[{agent}/run-batch] --prep-on-demand: {len(workspaces)} puzzles "
            f"enumerated from dataset (strategy={args.strategy}, count={args.count})"
        )
    else:
        workspaces = discover_workspaces(runs_root, agent, results_root=results_root)
    if not workspaces:
        print(
            f"[{agent}/run-batch] no {agent} workspaces found under {runs_root}",
            file=sys.stderr,
        )
        return 1

    pending = [w for w in workspaces if not w.has_outcome]
    done = [w for w in workspaces if w.has_outcome]
    print(
        f"[{agent}/run-batch] {len(workspaces)} {agent} workspaces total; "
        f"{len(done)} done, {len(pending)} pending."
    )

    # Preflight usage gating is REQUIRED by default.  Without a readable 5h/7d
    # window we cannot enforce the stop thresholds, and an ungated sweep would
    # silently burn the whole quota with only reactive 429 detection.  So probe
    # (retrying a few times for a transient auth/network blip) and HARD-ERROR if
    # it stays unavailable.  The ONLY way to run ungated is to ask for it
    # explicitly with --no-preflight.
    usage = fetch_usage(agent)
    if not _usage_is_gating_capable(usage) and not args.no_preflight and not args.dry_run:
        for attempt in range(1, _USAGE_PROBE_STARTUP_RETRIES + 1):
            print(
                f"[{agent}/run-batch] usage probe failed "
                f"(attempt {attempt}/{_USAGE_PROBE_STARTUP_RETRIES}); "
                f"retrying in {_USAGE_PROBE_RETRY_SLEEP:.0f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(_USAGE_PROBE_RETRY_SLEEP)
            usage = fetch_usage(agent)
            if _usage_is_gating_capable(usage):
                break
    if not _usage_is_gating_capable(usage) and not args.no_preflight and not args.dry_run:
        print(
            f"[{agent}/run-batch] ERROR: usage probe unavailable — cannot read "
            f"the 5h/7d quota windows, so --five-hour-stop-pct / "
            f"--seven-day-stop-pct CANNOT be enforced.\n"
            f"  Refusing to run: an ungated sweep would burn quota with only "
            f"reactive 429 detection.\n"
            f"  Fix auth so {_usage_endpoint(agent)} is reachable "
            f"(codex: `codex login`; claude: valid ~/.claude/.credentials.json),\n"
            f"  or pass --no-preflight to deliberately run WITHOUT a proactive "
            f"quota cap.",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if _usage_is_gating_capable(usage):
        # Report only the windows the provider actually returned, and say so
        # when one is absent: a window that isn't there isn't gating anything,
        # and printing "5h=?" next to its threshold reads as a probe glitch
        # rather than the provider having retired that limit.
        parts = []
        for key, label, stop in (
            ("five_hour", "short", args.five_hour_stop_pct),
            ("seven_day", "weekly", args.seven_day_stop_pct),
        ):
            win = usage.get(key) or {}
            util = win.get("utilization")
            if not isinstance(util, (int, float)):
                continue
            secs = win.get("window_seconds")
            dur = f"{secs / 3600:g}h" if isinstance(secs, (int, float)) and secs else label
            # Report the threshold actually in force.  Under a ramp the weekly
            # value moves through the week, and a banner quoting the flat
            # setting would be stating a gate the runner is not using -- as
            # would one quoting the raw ramp once the ceiling starts clamping
            # it, which is when the difference matters most.
            if key == "seven_day":
                if seven_day_ramp is not None:
                    lo, hi = seven_day_ramp
                    raw = seven_day_ramp_stop_pct(win, lo, hi, dt.datetime.now(dt.UTC))
                    eff = min(raw, SEVEN_DAY_HARD_CEILING_PCT)
                    stop = f"{eff:.1f} ramp {lo:g}->{hi:g}"
                    if eff < raw:
                        stop += " capped"
                else:
                    stop = min(float(stop), SEVEN_DAY_HARD_CEILING_PCT)
            parts.append(f"{dur}={util:.1f}% (stop>={stop}%)")
        absent = [
            lbl
            for k, lbl in (("five_hour", "short"), ("seven_day", "weekly"))
            if not isinstance((usage.get(k) or {}).get("utilization"), (int, float))
        ]
        tail = f"; no {'/'.join(absent)} window returned — not gated on it" if absent else ""
        print(f"[{agent}/run-batch] usage: {'  '.join(parts)}{tail}")
    elif args.no_preflight:
        print(
            f"[{agent}/run-batch] --no-preflight: NO proactive quota gate; "
            f"relying on reactive 429 detection only — this CAN burn quota."
        )
    elif args.dry_run:
        print(
            f"[{agent}/run-batch] (dry-run) usage probe unavailable; a real run "
            f"would ERROR here unless --no-preflight was passed."
        )

    # Apply --only / --puzzle-ids / --offset / --limit BEFORE both the dry-run
    # preview and concurrency dispatch.  These used to run AFTER the preview,
    # so `--limit 2 --dry-run` listed all 216 puzzles — a preview of something
    # other than what the same command would do, which is the one thing a dry
    # run must never be.  Done workspaces stay reported in the totals
    # regardless.
    n_pending_unfiltered = len(pending)
    if args.only or args.puzzle_ids:
        targets = set()
        if args.only:
            targets.add(args.only)
        if args.puzzle_ids:
            targets.update(s.strip() for s in args.puzzle_ids.split(",") if s.strip())
        pending = [w for w in pending if w.puzzle_id in targets]
    if args.offset > 0:
        pending = pending[args.offset :]
    if args.limit is not None and args.limit >= 0:
        pending = pending[: args.limit]
    deferred = n_pending_unfiltered - len(pending)
    if deferred:
        print(
            f"[{agent}/run-batch] selecting {len(pending)} of {n_pending_unfiltered} "
            f"pending this invocation ({deferred} deferred; re-run to continue)."
        )

    if args.dry_run:
        for w in pending:
            if w.launcher.exists():
                tag = "ready"
            elif args.prep_on_demand:
                tag = "will-prep"
            else:
                tag = "no-launcher"
            print(f"  pending [{tag}]: {w.workspace.name}")
        for w in done:
            print(f"  done             : {w.workspace.name}")
        return 0

    if not pending:
        print(f"[{agent}/run-batch] nothing to do.")
        return 0

    if args.prep_on_demand:
        # In on-demand mode, un-prepped workspaces ARE runnable — the worker
        # lazy-preps them before invoking the launcher.
        runnable = pending
        no_launcher: list[WorkspaceState] = []
    else:
        runnable = [w for w in pending if w.launcher.exists()]
        no_launcher = [w for w in pending if not w.launcher.exists()]
    if no_launcher:
        print(
            f"[{agent}/run-batch] {len(no_launcher)} pending workspaces "
            f"have no exec launcher; require manual sessions."
        )
        for w in no_launcher[:5]:
            print(f"  manual-only: {w.workspace.name}")

    batch = BatchState(agent=agent, args=args)
    t_start = time.time()
    concurrency = max(1, args.concurrency)

    if concurrency == 1:
        for i, w in enumerate(runnable, 1):
            if is_drain_requested():
                print(
                    f"[{agent}/run-batch] drain: stopping after "
                    f"{i - 1} of {len(runnable)} workspaces "
                    f"(Ctrl-C requested cancellation of remaining work)",
                    flush=True,
                )
                break
            # process_workspace has its own try/except wrapper, but
            # belt-and-braces here so a single bad workspace can't
            # kill the whole sequential loop either.
            try:
                process_workspace(i, len(runnable), w, batch)
            except Exception as e:
                with batch.lock:
                    batch.fail += 1
                print(
                    f"  [{i}/{len(runnable)}] {w.puzzle_id} FAILED "
                    f"(worker exception escaped: {type(e).__name__}: {e})",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(process_workspace, i, len(runnable), w, batch)
                for i, w in enumerate(runnable, 1)
            ]
            already_cancelled = False
            cancelled_count = 0
            for f in as_completed(futures):
                # On first drain detection, cancel every queued future.
                # Future.cancel() only succeeds for futures that haven't
                # started running — in-flight ones complete naturally.
                # Futures that get cancelled resolve with CancelledError
                # which we catch + count silently.
                if is_drain_requested() and not already_cancelled:
                    cancelled_count = sum(1 for fut in futures if fut.cancel())
                    if cancelled_count > 0:
                        print(
                            f"[{agent}/run-batch] drain: cancelled "
                            f"{cancelled_count} queued workspace(s); "
                            f"in-flight will finish",
                            flush=True,
                        )
                    already_cancelled = True
                # process_workspace's own try/except should make this
                # never raise.  Belt-and-braces: if some unexpected
                # path inside an executor task DOES escape, log it
                # and keep iterating over the other futures instead
                # of letting the exception kill in-flight workers.
                try:
                    f.result()
                except CancelledError:
                    pass  # drained future, already counted
                except Exception as e:
                    with batch.lock:
                        batch.fail += 1
                    print(
                        f"[{agent}/run-batch] worker exception escaped "
                        f"({type(e).__name__}: {e}); other workers continue",
                        flush=True,
                    )

    total = time.time() - t_start
    print(
        f"\n[{agent}/run-batch] DONE. success={batch.success} "
        f"fail={batch.fail} manual-only={len(no_launcher)} "
        f"concurrency={concurrency} total={total:.0f}s ({total / 60:.1f}min)"
    )
    print(
        "[{}/run-batch] aggregate with: {}".format(
            agent,
            Path(__file__).resolve().parent.parent / "aggregate-results.py",
        )
    )
    return 0 if batch.fail == 0 else 1
