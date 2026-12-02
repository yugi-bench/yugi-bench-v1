#!/usr/bin/env bash
# Auto-driven (codex exec) equivalent of the manual `codex` + type-"start"
# flow.  All restrictions come from .codex/config.toml (CODEX_HOME-loaded)
# and AGENTS.md (cwd-discovered).  The MCP container writes the canonical
# results/<id>.jsonl regardless of agent driver.  This launcher's combined
# output is teed to codex-exec.log for post-mortem.
#
# `codex exec` defaults --sandbox to read-only at the CLI level, which
# overrides config.toml's sandbox_mode = "workspace-write" and prevents
# the MCP container's docker subprocess from completing its handshake
# (interactive `codex` honours the config value, exec does not).  We
# pin --sandbox workspace-write explicitly so the launcher matches the
# manual flow.  Approval policy (never) IS honoured from config; we
# don't pass --full-auto because that's a paired sandbox+approval
# override we don't want propagating opaquely.
#
# Copied into each codex workspace by agent-mcp-eval/codex/prep-session.sh
# and invoked as run-codex-exec.sh.
set -euo pipefail
cd "$(dirname "$0")"
export CODEX_HOME="$PWD/.codex"

# Suppress macOS Python's "MallocStackLogging: can't turn off..." stderr
# spam from short-lived python helpers codex's Node host spawns
# internally. Harmless warning otherwise; just noise in the log.
unset MallocStackLogging MallocStackLoggingNoCompact MallocStackLoggingDirectory

if [ ! -e "$CODEX_HOME/auth.json" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "[run-codex-exec] WARNING: no auth detected" >&2
fi

# Inject the doctrine file directly into the user prompt instead of
# relying on AGENTS.md cwd auto-discovery.  Empirically (2026-05-07)
# the auto-driven --json path doesn't surface the registered MCP
# tool list to the model the way the TUI does, and the model probes
# for MCP *resources* (which yugi-bench doesn't expose), gets back an
# empty list, and incorrectly concludes the yugi-bench tools aren't
# available.  Pasting AGENTS.md into the user message guarantees the
# model sees the "call get_briefing first" doctrine + the tool surface
# regardless of how codex exec assembles its system prompt.
PROMPT="$(cat AGENTS.md)

Begin the puzzle now by calling the get_briefing tool."

# The yugi-bench MCP server is defined in $CODEX_HOME/config.toml (written
# per-workspace by prep-session.sh: the lockdown + the [mcp_servers.yugi-bench]
# block).  codex auto-starts + handshakes it at session init — we do NOT inject
# it via `-c` overrides, which parse fine but don't reliably start the server
# (handshake closes with 0 tool calls; that was the 2026-05-29 regression).

# Model-identity assertion (AAAI-2027 316d3e1).  The per-workspace config.toml pins
# `model = "<model>"` (substituted by prep-session.sh from $CODEX_MODEL).
# Re-confirm at run time that it matches $CODEX_MODEL, so a stale/hand-edited
# config or a wrong env can't silently run — and therefore mislabel — a
# different model than the results will be attributed to.  Fail loud over
# mislabel.
: "${CODEX_MODEL:?CODEX_MODEL must be set at run time (e.g. CODEX_MODEL=gpt-5.5); it pins + verifies the codex model}"
CFG_MODEL=$(grep -E '^model = ' "$CODEX_HOME/config.toml" 2>/dev/null | head -1 | sed 's/^model = "\(.*\)"$/\1/')
if [ -z "$CFG_MODEL" ]; then
    echo "[run-codex-exec] ERROR: no 'model =' line in $CODEX_HOME/config.toml — workspace prep stale?" >&2
    echo "    re-run codex/prep-session.sh <puzzle_id> --overwrite" >&2
    exit 2
fi
if [ "$CFG_MODEL" != "$CODEX_MODEL" ]; then
    echo "[run-codex-exec] ERROR: config.toml model='$CFG_MODEL' but CODEX_MODEL='$CODEX_MODEL' — refusing to run (results would be mislabelled)." >&2
    echo "    Re-prep with the intended model: CODEX_MODEL='$CODEX_MODEL' codex/prep-session.sh <puzzle_id> --overwrite" >&2
    exit 2
fi

# Same assertion for reasoning effort.  It is as much a part of the system's
# identity as the model — the same model at max and at low are different
# systems — so a stale workspace pinning a different effort must fail rather
# than quietly produce results attributed to this one.
: "${CODEX_REASONING_EFFORT:?CODEX_REASONING_EFFORT must be set at run time (e.g. CODEX_REASONING_EFFORT=max); it pins + verifies the reasoning effort}"
CFG_EFFORT=$(grep -E '^model_reasoning_effort = ' "$CODEX_HOME/config.toml" 2>/dev/null | head -1 | sed 's/^model_reasoning_effort = "\(.*\)"$/\1/')
if [ -z "$CFG_EFFORT" ]; then
    echo "[run-codex-exec] ERROR: no 'model_reasoning_effort =' line in $CODEX_HOME/config.toml — workspace prep stale?" >&2
    echo "    re-run codex/prep-session.sh <puzzle_id> --overwrite" >&2
    exit 2
fi
if [ "$CFG_EFFORT" != "$CODEX_REASONING_EFFORT" ]; then
    echo "[run-codex-exec] ERROR: config.toml model_reasoning_effort='$CFG_EFFORT' but CODEX_REASONING_EFFORT='$CODEX_REASONING_EFFORT' — refusing to run (results would be mislabelled)." >&2
    echo "    Re-prep with the intended effort: CODEX_REASONING_EFFORT='$CODEX_REASONING_EFFORT' codex/prep-session.sh <puzzle_id> --overwrite" >&2
    exit 2
fi

# --- MAXIMUM DEBUGGING (2026-08-13) ---------------------------------------
# The 272k context cap and the silent compactions both sat in these traces for
# weeks without being visible, because the only failure evidence was the model
# NARRATING what had happened to it.  The Rust tracing layer is what surfaces
# the mechanism: the `ERROR codex_core::tools::router` and
# `codex_api::endpoint` lines already in every log come from it, so raising the
# level exposes the request path, the MCP handshake and any compaction.
#
# Scoped, not blanket `trace`: external crates (hyper, rustls, tokio) at trace
# would bury the codex lines and inflate the log enormously on a 500-tool-call
# session.  Override with CODEX_RUST_LOG for a wider or narrower net.
#
# stderr is already folded into codex-exec.log by the 2>&1 below, so everything
# lands in the same artefact as the JSON event stream.
# Targets chosen from what actually emits (verified 2026-08-13): session_loop
# carries the line that matters -- `context_window=... auto_compact_token_limit=
# ... mcp_server_count=...` at session start, which is how we now prove the
# window a run really used instead of trusting the config file.
export RUST_LOG="${CODEX_RUST_LOG:-warn,codex=trace,codex_core=trace,codex_api=trace,codex_exec=trace,session_loop=trace,app_server=trace,codex_app_server=trace,model_client=trace,codex_otel=info,mcp=debug}"
export RUST_BACKTRACE="${RUST_BACKTRACE:-1}"
echo "[run-codex-exec] RUST_LOG=$RUST_LOG" >&2

# Snapshot what the model can actually SEE before the run: the resolved prompt
# input list.  Cheap, runs once, and it is the only pre-flight view of the
# context we get.  Non-fatal -- a debug aid must never fail a sweep.
codex debug prompt-input > prompt-input.json 2>prompt-input.err || \
    echo "[run-codex-exec] note: prompt-input snapshot unavailable" >&2

codex exec \
    --cd "$PWD" \
    --skip-git-repo-check \
    --sandbox workspace-write \
    --ephemeral \
    --json \
    "$PROMPT" 2>&1 | tee codex-exec.log
exit "${PIPESTATUS[0]}"
