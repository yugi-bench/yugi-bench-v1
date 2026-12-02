#!/usr/bin/env bash
# Prepare one isolated workspace for a single codex puzzle session.
# Cd into the workspace, then either:
#   - launch `codex` manually (with CODEX_HOME=$PWD/.codex), say "start"
#   - run ./run-codex-exec.sh for the same flow, fully scripted
#
# Each workspace contains:
#   - AGENTS.md — codex auto-discovers this from cwd; the agent's
#     instructions for this puzzle live here.
#   - .codex/config.toml — lockdown template (../codex/restrictions.toml.
#     template) merged with per-puzzle dynamic blocks (mcp_servers,
#     project trust, per-tool approval entries).  See the template's
#     header comment for the lockdown rationale + how to relax it.
#   - .codex/auth.json — symlink into ~/.codex/auth.json so OAuth login
#     is shared across workspaces.
#   - results/ — bind-mounted into the container; per-puzzle JSONL log
#     lands there automatically.
#   - metadata.json — kept for aggregate-results.py.
#   - run-codex-exec.sh — copied from ../codex/exec-launcher.sh.
#
# Multiple workspaces in different terminals run fully in parallel —
# each session has its own cwd, no shared state.
#
# Authentication (ChatGPT OAuth — preferred):
#   Run `codex login` once globally on the host.  That writes
#   ~/.codex/auth.json.  This prep script symlinks that file into
#   $WORKSPACE/.codex/auth.json.  Each workspace shares the global
#   OAuth credential — no per-session re-login.
#
# Authentication (OPENAI_API_KEY fallback):
#   If you don't want OAuth, set OPENAI_API_KEY in your shell instead.
#   Codex picks it up from the env when no auth.json is present.
#
# Usage:
#   ./prep-session.sh <puzzle_id> [opts]
#
# Options:
#   --max-tool-calls N          tool-call budget per session  (default 500)
#   --no-auto-opponent          skip opponent-side auto-decisions
#                               (default: --auto-opponent ON)
#   --image TAG                 container image tag           (default yugi-bench-env:latest)
#   --runs-root DIR             where to put workspaces       (default ~/yugi-bench-runs)
#   --results-root DIR          where per-puzzle JSONL lands  (default ~/yugi-bench-results)
#   --overwrite                 force regenerate even if workspace exists
#                               (default: idempotent — skip if run-codex-exec.sh present)
#   --memory SIZE               container memory cap          (default 1g)
#   --cpus N                    container CPU cap             (default 1.0)
#   --docker BIN                container runtime             (default $DOCKER env or 'docker')
#   --restrictions-template F   override the lockdown template path
#                               (default: agent-mcp-eval/codex/restrictions.toml.template)
set -euo pipefail

if [ $# -lt 1 ]; then
    sed -n '1,/^set -euo pipefail/p' "$0" | sed -e '$d' -e 's/^# \?//'
    exit 2
fi

PUZZLE_ID="$1"
shift

MAX_TOOL_CALLS=500
AUTO_OPPONENT=1
IMAGE_TAG="yugi-bench-env:latest"
RUNS_ROOT="${YUGI_RUNS_ROOT:-$HOME/yugi-bench-runs}"
RESULTS_ROOT="${YUGI_RESULTS_ROOT:-$HOME/yugi-bench-results}"
OVERWRITE="${OVERWRITE:-0}"
MEMORY="1g"
CPUS="1.0"
DOCKER_BIN="${DOCKER:-docker}"
RESTRICTIONS_TEMPLATE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --max-tool-calls)         MAX_TOOL_CALLS="$2"; shift 2 ;;
        --no-auto-opponent)       AUTO_OPPONENT=0; shift ;;
        --auto-opponent)          AUTO_OPPONENT=1; shift ;;
        --image)                  IMAGE_TAG="$2"; shift 2 ;;
        --runs-root)              RUNS_ROOT="$2"; shift 2 ;;
        --results-root)           RESULTS_ROOT="$2"; shift 2 ;;
        --overwrite)              OVERWRITE=1; shift ;;
        --memory)                 MEMORY="$2"; shift 2 ;;
        --cpus)                   CPUS="$2"; shift 2 ;;
        --docker)                 DOCKER_BIN="$2"; shift 2 ;;
        --restrictions-template)  RESTRICTIONS_TEMPLATE="$2"; shift 2 ;;
        *)                        echo "[prep-codex] unknown flag: $1" >&2; exit 2 ;;
    esac
done

# Resolve repo root (this script lives at agent-mcp-eval/codex/prep-session.sh)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# The built dataset (setup.sh) if present, else the shipped selection: validating the id needs only the ids.
DATASET="$REPO_ROOT/data/yugioh_bench.jsonl"
[ -f "$DATASET" ] || DATASET="$REPO_ROOT/data/selection/yugioh_bench.jsonl"
EXEC_LAUNCHER="$SCRIPT_DIR/exec-launcher.sh"
if [ -z "$RESTRICTIONS_TEMPLATE" ]; then
    RESTRICTIONS_TEMPLATE="$SCRIPT_DIR/restrictions.toml.template"
fi

# --- Validate puzzle id is in the dataset ---
if [ ! -f "$DATASET" ]; then
    echo "[prep-codex] ERROR: dataset missing at $DATASET" >&2
    exit 1
fi
if ! grep -q "\"instance_id\": \"$PUZZLE_ID\"" "$DATASET"; then
    echo "[prep-codex] ERROR: puzzle '$PUZZLE_ID' not found in $DATASET" >&2
    grep -o '"instance_id": "[^"]*"' "$DATASET" | head -5 >&2
    exit 1
fi

# --- Restrictions template + exec launcher presence ---
if [ ! -r "$RESTRICTIONS_TEMPLATE" ]; then
    echo "[prep-codex] ERROR: restrictions template not readable: $RESTRICTIONS_TEMPLATE" >&2
    exit 1
fi
if [ ! -r "$EXEC_LAUNCHER" ]; then
    echo "[prep-codex] ERROR: exec launcher missing: $EXEC_LAUNCHER" >&2
    exit 1
fi

# --- Image presence check ---
if ! "$DOCKER_BIN" image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
    cat >&2 <<EOF
[prep-codex] ERROR: image '$IMAGE_TAG' not found.

Build it first:
    $REPO_ROOT/agent-mcp-eval/build-image.sh
EOF
    exit 1
fi

# --- Auth detection: prefer OAuth (~/.codex/auth.json), fall back to env var ---
GLOBAL_AUTH="$HOME/.codex/auth.json"
HAS_OAUTH=0
[ -f "$GLOBAL_AUTH" ] && HAS_OAUTH=1
HAS_API_KEY=0
[ -n "${OPENAI_API_KEY:-}" ] && HAS_API_KEY=1

if [ "$HAS_OAUTH" -eq 0 ] && [ "$HAS_API_KEY" -eq 0 ]; then
    cat >&2 <<EOF
[prep-codex] WARNING: no auth detected.

Codex CLI needs either:
  - ChatGPT OAuth (recommended): run \`codex login\` once globally.
    That writes ~/.codex/auth.json which this script will symlink
    into each workspace's .codex/.
  - OPENAI_API_KEY env var: export it in your shell before launching.

Workspace will be prepared anyway; resolve auth before launching.
EOF
fi

# --- Codex binary check ---
if ! command -v codex >/dev/null 2>&1; then
    cat >&2 <<EOF
[prep-codex] WARNING: 'codex' binary not on PATH.

Install with:    npm i -g @openai/codex     # or:    brew install codex
EOF
fi

# --- CODEX_MODEL required (model-identity discipline; AAAI-2027 316d3e1) ---
# The lockdown template pins `model = "__CODEX_MODEL__"`, substituted below from
# this env var.  Require it explicitly + loudly rather than letting codex's
# built-in default silently decide which model runs — the AAAI-2027 sweep was
# corrupted exactly that way (one default ran under labels claiming other
# models).  Pinning here means every codex result carries a provable model
# identity (config.toml model line + metadata.json model field), and
# exec-launcher.sh re-asserts the match at run time.
if [ -z "${CODEX_MODEL:-}" ]; then
    echo "[prep-codex] ERROR: missing required arg — CODEX_MODEL env var is not set." >&2
    echo "[prep-codex]        It pins the codex model in config.toml + metadata.json;" >&2
    echo "[prep-codex]        codex's built-in default must never be relied on." >&2
    echo "[prep-codex]        e.g. CODEX_MODEL=gpt-5.6-luna" >&2
    exit 1
fi

# --- CODEX_REASONING_EFFORT required, on the same footing as the model ---
# Effort is part of the system under measurement: gpt-5.5 at xhigh and the same
# model at low are different systems, and a result that does not record which
# one ran cannot be compared with anything.  No default, by decision
# of 2026-08-11 — missing means fail, not fall back.
#
# We validate the VALUE too, because codex does not: a config carrying
# `model_reasoning_effort = "bogus_effort"` starts a session that cheerfully
# reports `reasoning effort: bogus_effort`, so a typo would silently run at
# whatever the server falls back to and the trace would look fine.
CODEX_EFFORTS="minimal low medium high xhigh max"
if [ -z "${CODEX_REASONING_EFFORT:-}" ]; then
    echo "[prep-codex] ERROR: missing required arg — CODEX_REASONING_EFFORT env var is not set." >&2
    echo "[prep-codex]        It pins model_reasoning_effort in config.toml." >&2
    echo "[prep-codex]        One of: $CODEX_EFFORTS" >&2
    echo "[prep-codex]        e.g. CODEX_REASONING_EFFORT=max   (gpt-5.6 family)" >&2
    exit 1
fi
case " $CODEX_EFFORTS " in
    *" $CODEX_REASONING_EFFORT "*) ;;
    *)
        echo "[prep-codex] ERROR: CODEX_REASONING_EFFORT='$CODEX_REASONING_EFFORT' is not a known effort." >&2
        echo "[prep-codex]        One of: $CODEX_EFFORTS" >&2
        echo "[prep-codex]        codex would ACCEPT this value silently; we will not." >&2
        exit 1 ;;
esac

# Reasoning summaries: observability, not identity, so this one has a default.
# "detailed" is deliberately not the CLI default ("none") -- see the template.
CODEX_REASONING_SUMMARY="${CODEX_REASONING_SUMMARY:-detailed}"
case "$CODEX_REASONING_SUMMARY" in
    none|concise|detailed|auto) ;;
    *) echo "[prep-codex] ERROR: CODEX_REASONING_SUMMARY='$CODEX_REASONING_SUMMARY' unknown (none|concise|detailed|auto)." >&2; exit 1 ;;
esac

# --- Prepare workspace ---
# Stable hierarchical path (no timestamp). Re-prep is idempotent: skips
# unless --overwrite is passed. Results land separately under
# $RESULTS_ROOT/codex/ so workspaces stay scratch and the durable record
# is independent of workspace lifetime.
WORKSPACE="$RUNS_ROOT/codex/${PUZZLE_ID}"
RESULTS_DIR="$RESULTS_ROOT/codex"
mkdir -p "$WORKSPACE" "$RESULTS_DIR"

# --- Idempotency guard (validity-aware) ---
# Skip ONLY when the workspace is VALIDLY prepared: launcher present, and its
# config.toml carries this puzzle's [mcp_servers.yugi-bench] block AND a pinned
# model matching $CODEX_MODEL.  Skipping on launcher-presence alone let a
# workspace prepped by the old `codex exec -c` override code (no MCP block in
# config.toml) survive re-runs: codex starts, hands off 0 tool calls, exits
# agent_disconnected — a NON-terminal outcome, so run-batch re-runs it forever
# without ever healing it.  Regenerating such a workspace here restores a
# working MCP config WITHOUT needing --overwrite; --overwrite still forces
# regeneration even when the workspace is already valid.  (CODEX_MODEL is
# guaranteed set by the required-env check above.)
# Fingerprint of everything that determines the lockdown: the template itself
# plus the two pinned identity values.  Stamped into config.toml and compared
# below, so a template change SELF-HEALS across the whole sweep instead of
# needing --overwrite.  Without this the guard was blind to template drift:
# on 2026-08-11 nano ran the pre-deny-by-default lockdown for a full day after
# the template changed, because its workspaces still had a matching model and
# MCP block and were therefore skipped as "valid".
LOCKDOWN_SHA=$(cat "$RESTRICTIONS_TEMPLATE" <(printf '%s\n%s\n%s\n' \
    "$CODEX_MODEL" "$CODEX_REASONING_EFFORT" "$CODEX_REASONING_SUMMARY") \
    | sha256sum | cut -d' ' -f1)

WS_CFG="$WORKSPACE/.codex/config.toml"
WS_VALID=0
if [ -f "$WORKSPACE/run-codex-exec.sh" ] && [ -f "$WS_CFG" ] \
   && grep -q '^\[mcp_servers.yugi-bench\]' "$WS_CFG"; then
    WS_CFG_MODEL=$(grep -E '^model = ' "$WS_CFG" 2>/dev/null | head -1 | sed 's/^model = "\(.*\)"$/\1/')
    WS_LOCKDOWN=$(grep -E '^# lockdown-sha256: ' "$WS_CFG" 2>/dev/null | head -1 | awk '{print $3}')
    if [ "$WS_CFG_MODEL" = "$CODEX_MODEL" ] && [ "$WS_LOCKDOWN" = "$LOCKDOWN_SHA" ]; then
        WS_VALID=1
    elif [ "$WS_CFG_MODEL" = "$CODEX_MODEL" ] && [ -n "$WS_LOCKDOWN" ]; then
        echo "[prep-codex] lockdown changed since this workspace was prepared — regenerating"
    fi
fi
if [ "$WS_VALID" -eq 1 ] && [ "$OVERWRITE" != "1" ]; then
    echo "[prep-codex] $WORKSPACE"
    echo "  skip (already validly prepared: [mcp_servers.yugi-bench] + model=$CODEX_MODEL present); pass --overwrite (or env OVERWRITE=1) to regenerate"
    exit 0
fi
if [ -f "$WORKSPACE/run-codex-exec.sh" ] && [ "$WS_VALID" -ne 1 ]; then
    echo "[prep-codex] $WORKSPACE"
    echo "  re-preparing: existing workspace is stale (missing [mcp_servers.yugi-bench] block, model drift, or lockdown drift) — regenerating"
fi

# Per-workspace .codex/ — a REAL dir holding this puzzle's config.toml
# (lockdown + the puzzle-pinned [mcp_servers.yugi-bench] block) plus an
# auth.json symlink to the global OAuth credential.  It is NOT a shared
# symlink: codex only auto-starts MCP servers DEFINED IN config.toml —
# injecting them via `codex exec -c` overrides parses fine but the handshake
# never completes ("connection closed: initialize response", 0 tool calls).
# That -c rewrite (the 2026-05-29 hardening) is what broke the sweep; writing
# mcp_servers into the per-workspace config.toml restores the pre-hardening
# behaviour.  Per-puzzle because the container's --puzzle arg varies;
# concurrency-safe because each workspace owns its own .codex.
rm -rf "$WORKSPACE/.codex"
mkdir -p "$WORKSPACE/.codex"
if [ "$HAS_OAUTH" -eq 1 ]; then
    ln -sf "$GLOBAL_AUTH" "$WORKSPACE/.codex/auth.json" 2>/dev/null || true
    echo "[prep-codex] .codex: per-workspace (config.toml + auth.json symlink -> $GLOBAL_AUTH)"
fi

# --- Write the per-workspace config.toml = lockdown + this puzzle's MCP block ---
python3 - "$WORKSPACE" "$DOCKER_BIN" "$IMAGE_TAG" "$PUZZLE_ID" \
        "$MAX_TOOL_CALLS" "$AUTO_OPPONENT" "$MEMORY" "$CPUS" \
        "$RESTRICTIONS_TEMPLATE" "$RESULTS_DIR" "$CODEX_MODEL" \
        "$CODEX_REASONING_EFFORT" "$LOCKDOWN_SHA" \
        "$CODEX_REASONING_SUMMARY" <<'PYEOF'
import json
import os
import sys
from pathlib import Path

(workspace, docker_bin, image_tag, puzzle_id,
 max_tool_calls, auto_opp, memory, cpus,
 restrictions_template, results_dir, codex_model,
 codex_effort, lockdown_sha, codex_summary) = sys.argv[1:]

# ─── config.toml = static lockdown (from template) + this puzzle's MCP block ───
# The lockdown (sandbox/model/reasoning, [features], [tools], [memories], ...)
# comes from the template; __WORKSPACE__/results and __CODEX_MODEL__ are
# substituted.  The [mcp_servers.yugi-bench] block is appended below, IN
# config.toml, so codex auto-starts the server at session init — NOT via
# `codex exec -c` overrides, which parse fine but never complete the handshake
# (0 tool calls; the 2026-05-29 regression).  Written per-workspace because the
# container's --puzzle arg is puzzle-specific.
template = ("# lockdown-sha256: " + lockdown_sha + "\n"
            + Path(restrictions_template).read_text())
template = template.replace('"__WORKSPACE__/results"', f'"{results_dir}"')
# Pin the model: substitute the __CODEX_MODEL__ sentinel with $CODEX_MODEL.
# Assert it was present first — a template that lost the sentinel would
# silently leave the model unpinned (the AAAI-2027 failure mode), so fail loud.
if '"__CODEX_MODEL__"' not in template:
    sys.exit('[prep-codex] restrictions template missing the model = "__CODEX_MODEL__" '
             "sentinel — model would be left unpinned; aborting")
template = template.replace('"__CODEX_MODEL__"', f'"{codex_model}"')
# Same discipline for reasoning effort: a template that lost the sentinel would
# leave the effort unpinned, and codex's own default would silently decide part
# of the system identity.
if '"__CODEX_REASONING_EFFORT__"' not in template:
    sys.exit('[prep-codex] restrictions template missing the '
             'model_reasoning_effort = "__CODEX_REASONING_EFFORT__" sentinel — '
             'effort would be left unpinned; aborting')
template = template.replace('"__CODEX_REASONING_EFFORT__"', f'"{codex_effort}"')
template = template.replace('"__CODEX_REASONING_SUMMARY__"', f'"{codex_summary}"')

# ─── The per-puzzle [mcp_servers.yugi-bench] block (appended to config.toml) ───
# Pins yugi-bench's MCP server to THIS puzzle's container invocation.  Defined
# in config.toml (not via `codex exec -c`) so codex auto-starts + handshakes it
# at session init.  default_tools_approval_mode="approve" covers every entry in
# enabled_tools, so no per-tool blocks are needed.
docker_args = ["run", "-i", "--rm", "--network", "none"]
# Rootless podman maps container uid 1000 to a host subuid by default,
# making the bind-mounted results dir unwritable.  We therefore remap -- but
# NOT with a bare `--userns=keep-id`.
#
# keep-id maps the host caller to the SAME uid inside the container, so it only
# lines up with the image's `USER ygo` (uid 1000, set in the Dockerfile since
# the initial release) when the host user HAPPENS to be uid 1000.  That is true
# on the sandbox VM and false on the Mac, where `orion` is uid 501 -- and there
# podman refuses the container outright:
#
#   Error: preparing container ... for attach: container uses ID mappings
#   ([]specs.LinuxIDMapping{ContainerID:0x1f5, HostID:0x0, Size:0x1}),
#   but doesn't map UID 1000
#
# which surfaces as MCP startup failure, dynamic_tool_count=0, an agent with no
# game tools, and a puzzle that ends agent_disconnected at ZERO tool calls.
# Pinning the target uid makes the mapping explicit and host-independent:
# the host caller becomes uid 1000 (= ygo) inside, so the image's user exists
# AND bind-mounted results stay owned by the host caller.
if "podman" in os.path.basename(docker_bin):
    docker_args.append("--userns=keep-id:uid=1000,gid=1000")
docker_args += [
    "--memory", memory,
    "--cpus", cpus,
    "-v", f"{results_dir}:/work/results",
    image_tag,
    "--puzzle", puzzle_id,
    "--max-tool-calls", str(max_tool_calls),
]
if auto_opp == "1":
    docker_args.append("--auto-opponent")

# Canonical yugi-bench tool surface — every tool exposed by the
# container in default mode (engine.tools.TOOLS filtered through
# agent-mcp-eval.server._container_tool_set: drops inspect_card; adds
# get_briefing). 25 entries.
yugi_bench_tools = [
    "get_briefing",
    "get_state", "pending_decision", "get_glossary",
    "restart",
    "select_battlecmd", "select_idlecmd", "select_effectyn",
    "select_yesno", "select_option", "select_card",
    "select_card_codes", "select_unselect_card", "select_chain",
    "select_place", "select_position", "select_tribute",
    "select_counter", "select_sum", "sort_card",
    "announce_race", "announce_attribute", "announce_card",
    "announce_number", "rock_paper_scissors",
]

# Render the MCP block as TOML and append it to the lockdown.  json.dumps
# yields valid TOML for our value kinds (double-quoted strings, string arrays,
# bare ints); the values are simple, so no TOML/JSON divergence applies.
mcp_block = "\n".join([
    "",
    "# ─── Per-puzzle yugi-bench MCP server — in config.toml so codex auto-starts it ───",
    "[mcp_servers.yugi-bench]",
    f"command = {json.dumps(docker_bin)}",
    f"args = {json.dumps(docker_args)}",
    "startup_timeout_sec = 120",
    'default_tools_approval_mode = "approve"',
    f"enabled_tools = {json.dumps(yugi_bench_tools)}",
    "",
])

out = Path(workspace) / ".codex" / "config.toml"
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(f".config.toml.tmp.{os.getpid()}")
tmp.write_text(template + mcp_block)
tmp.replace(out)
PYEOF

# --- Write metadata (kept for aggregate-results.py) ---
TS_PREP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat > "$WORKSPACE/metadata.json" <<EOF
{
  "puzzle_id": "$PUZZLE_ID",
  "started_at": "$TS_PREP",
  "agent": "codex",
  "model": "$CODEX_MODEL",
  "reasoning_effort": "$CODEX_REASONING_EFFORT",
  "reasoning_summary": "$CODEX_REASONING_SUMMARY",
  "max_tool_calls": $MAX_TOOL_CALLS,
  "auto_opponent": $([ "$AUTO_OPPONENT" -eq 1 ] && echo true || echo false),
  "image": "$IMAGE_TAG",
  "memory": "$MEMORY",
  "cpus": "$CPUS"
}
EOF

# --- Write AGENTS.md (codex auto-discovers this from cwd) ---
cat > "$WORKSPACE/AGENTS.md" <<'AGENTS_EOF'
# Yu-Gi-Oh puzzle

You're playing a single Yu-Gi-Oh puzzle through the `yugi-bench` MCP
server. The puzzle is winnable on this turn — ending your turn without
winning is an automatic loss.

When the user says "start", call `get_briefing` first. It returns the
puzzle's rules, the complete game state, the full card glossary, the
action grammar, and your initial pending decision.

Then play through using the engine response tools listed in the
briefing's grammar (`select_idlecmd`, `select_card`, `select_chain`,
`announce_race`, `select_battlecmd`, and the rest). Each tool call
returns the new game state.

Inspection tools (`get_state`, `pending_decision`, `get_glossary`)
don't consume the action budget; `restart` resets to puzzle initial
conditions.

The puzzle terminates with a `game_over` event from the engine — when
a tool result includes `_outcome`, you're done.
AGENTS_EOF

# --- Copy run-codex-exec.sh from the canonical exec launcher ---
cp "$EXEC_LAUNCHER" "$WORKSPACE/run-codex-exec.sh"
chmod +x "$WORKSPACE/run-codex-exec.sh"

# --- Print next steps ---
cat <<EOF
[prep-codex] workspace prepared: $WORKSPACE

Next (manual):
  cd '$WORKSPACE'
  CODEX_HOME=\$PWD/.codex codex   # launches the codex TUI
                                 # type 'start' and let the agent play

Next (automated, equivalent flow):
  bash '$WORKSPACE/run-codex-exec.sh'             # one workspace
  $REPO_ROOT/agent-mcp-eval/codex/run-batch.py    # all pending workspaces

Auth: $([ "$HAS_OAUTH" -eq 1 ] && echo "OAuth (~/.codex/auth.json) symlinked into workspace." \
       || ([ "$HAS_API_KEY" -eq 1 ] && echo "OPENAI_API_KEY in env will be used." \
           || echo "NO AUTH DETECTED — run \`codex login\` globally before launching."))

When the agent reaches game_over (or you decide to stop):
  - Close the codex session.
  - The container exits cleanly.
  - $RESULTS_DIR/${PUZZLE_ID}.jsonl is the per-puzzle log
    (separate from this workspace; workspace is scratch).

Aggregate after all sessions:
  $REPO_ROOT/agent-mcp-eval/aggregate-results.py
EOF
