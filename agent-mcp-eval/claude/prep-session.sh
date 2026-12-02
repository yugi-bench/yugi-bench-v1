#!/usr/bin/env bash
# Prepare one isolated workspace for a single claude puzzle session.
# Cd into the workspace, then either:
#   - launch `claude --strict-mcp-config --mcp-config ./.mcp.json` manually
#   - run ./run-claude-exec.sh for the same flow, fully scripted
#     (note: claude --print + MCP has known historical issues — see
#     ../claude/exec-launcher.sh's header)
#
# Each workspace contains:
#   - CLAUDE.md — Claude Code auto-discovers this from cwd; the agent's
#     instructions for this puzzle live here.
#   - .mcp.json — MCP server pinned to THIS puzzle via
#     `docker run … --puzzle <id> --network none`.  Auto-discovered
#     from cwd; combined with `--strict-mcp-config --mcp-config
#     ./.mcp.json` to lock out global ~/.claude.json mcpServers.
#   - .claude/settings.json — isolation flags (web search/fetch denied,
#     auto-memory off, defaultMode bypassPermissions) so the agent
#     can't leak signal via search and tool prompts are skipped.
#   - results/ — bind-mounted into the container; per-puzzle JSONL log
#     lands there automatically.
#   - metadata.json — kept for aggregate-results.py.
#   - run-claude-exec.sh — copied from ../claude/exec-launcher.sh.
#
# Multiple workspaces in different terminals run fully in parallel.
#
# Usage:
#   ./prep-session.sh <puzzle_id> [opts]
#
# Options:
#   --max-tool-calls N          tool-call budget per session  (default 500)
#   --no-auto-opponent          skip opponent-side auto-decisions
#                               (default: --auto-opponent ON, friendlier
#                               for live agents; OFF matches the
#                               original API-driven sweep config)
#   --image TAG                 container image tag           (default yugi-bench-env:latest)
#   --runs-root DIR             where to put workspaces       (default ~/yugi-bench-runs)
#   --results-root DIR          where per-puzzle JSONL lands  (default ~/yugi-bench-results)
#   --overwrite                 force regenerate even if workspace exists
#                               (default: idempotent — skip if run-claude-exec.sh present)
#   --memory SIZE               container memory cap          (default 1g)
#   --cpus N                    container CPU cap             (default 1.0)
#   --docker BIN                container runtime             (default $DOCKER env or 'docker')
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

while [ $# -gt 0 ]; do
    case "$1" in
        --max-tool-calls)   MAX_TOOL_CALLS="$2"; shift 2 ;;
        --no-auto-opponent) AUTO_OPPONENT=0; shift ;;
        --auto-opponent)    AUTO_OPPONENT=1; shift ;;
        --image)            IMAGE_TAG="$2"; shift 2 ;;
        --runs-root)        RUNS_ROOT="$2"; shift 2 ;;
        --results-root)     RESULTS_ROOT="$2"; shift 2 ;;
        --overwrite)        OVERWRITE=1; shift ;;
        --memory)           MEMORY="$2"; shift 2 ;;
        --cpus)             CPUS="$2"; shift 2 ;;
        --docker)           DOCKER_BIN="$2"; shift 2 ;;
        *)                  echo "[prep] unknown flag: $1" >&2; exit 2 ;;
    esac
done

# Resolve repo root (this script lives at agent-mcp-eval/claude/prep-session.sh)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# The built dataset (setup.sh) if present, else the shipped selection: validating the id needs only the ids.
DATASET="$REPO_ROOT/data/yugioh_bench.jsonl"
[ -f "$DATASET" ] || DATASET="$REPO_ROOT/data/selection/yugioh_bench.jsonl"
EXEC_LAUNCHER="$SCRIPT_DIR/exec-launcher.sh"

# --- Validate puzzle id is in the dataset ---
if [ ! -f "$DATASET" ]; then
    echo "[prep] ERROR: dataset missing at $DATASET" >&2
    exit 1
fi
if ! grep -q "\"instance_id\": \"$PUZZLE_ID\"" "$DATASET"; then
    echo "[prep] ERROR: puzzle '$PUZZLE_ID' not found in $DATASET" >&2
    echo "[prep] First few available IDs:" >&2
    grep -o '"instance_id": "[^"]*"' "$DATASET" | head -5 >&2
    exit 1
fi

# --- Exec launcher presence ---
if [ ! -r "$EXEC_LAUNCHER" ]; then
    echo "[prep] ERROR: exec launcher missing: $EXEC_LAUNCHER" >&2
    exit 1
fi

# --- Image presence check ---
if ! "$DOCKER_BIN" image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
    cat >&2 <<EOF
[prep] ERROR: image '$IMAGE_TAG' not found.

Build it first:
    $REPO_ROOT/agent-mcp-eval/build-image.sh
EOF
    exit 1
fi

# --- CLAUDE_MODEL + CLAUDE_EFFORT required (no defaults; 2026-08-11) ---
# Both are part of the system under measurement.  The claude sweep was corrupted
# once already by an unpinned model (2026-06-16: the harness rode the account
# default, which silently moved opus-4-7 -> opus-4-8 mid-sweep), and effort is
# the same class of hazard.  Require them loudly instead of baking a default
# into the launcher.
CLAUDE_EFFORTS="low medium high xhigh max"
if [ -z "${CLAUDE_MODEL:-}" ]; then
    echo "[prep] ERROR: missing required arg — CLAUDE_MODEL env var is not set." >&2
    echo "[prep]        It pins --model in the launcher + metadata.json." >&2
    echo "[prep]        The [1m] suffix is load-bearing: bare claude-opus-4-8 is" >&2
    echo "[prep]        the 200k variant, which moves the prompt_too_large frontier." >&2
    echo "[prep]        e.g. CLAUDE_MODEL='claude-opus-4-8[1m]'" >&2
    exit 1
fi
if [ -z "${CLAUDE_EFFORT:-}" ]; then
    echo "[prep] ERROR: missing required arg — CLAUDE_EFFORT env var is not set." >&2
    echo "[prep]        It pins effortLevel in settings.json and --effort at launch." >&2
    echo "[prep]        One of: $CLAUDE_EFFORTS" >&2
    echo "[prep]        e.g. CLAUDE_EFFORT=xhigh" >&2
    exit 1
fi
case " $CLAUDE_EFFORTS " in
    *" $CLAUDE_EFFORT "*) ;;
    *)
        echo "[prep] ERROR: CLAUDE_EFFORT='$CLAUDE_EFFORT' is not a known effort." >&2
        echo "[prep]        One of: $CLAUDE_EFFORTS" >&2
        exit 1 ;;
esac

# --- Prepare workspace ---
# Stable hierarchical path (no timestamp). Re-prep is idempotent: skips
# unless --overwrite is passed. Results land separately under
# $RESULTS_ROOT/claude/ so workspaces stay scratch and the durable
# record is independent of workspace lifetime.
WORKSPACE="$RUNS_ROOT/claude/${PUZZLE_ID}"
RESULTS_DIR="$RESULTS_ROOT/claude"
SHARED_CFG="$RUNS_ROOT/claude/.claude"
mkdir -p "$WORKSPACE" "$RESULTS_DIR" "$SHARED_CFG"

# --- Idempotency guard ---
if [ -f "$WORKSPACE/run-claude-exec.sh" ] && [ "$OVERWRITE" != "1" ]; then
    echo "[prep] $WORKSPACE"
    echo "  skip (already prepared); pass --overwrite (or env OVERWRITE=1) to regenerate"
    exit 0
fi

# Per-workspace .claude is a symlink into the shared SHARED_CFG dir.
# Claude Code looks up settings.json via project-dir lookup; the
# symlink keeps the cwd-relative path stable while the actual file
# lives once in the shared dir (written atomically below, so changes
# to the lockdown propagate via a single re-write).
rm -rf "$WORKSPACE/.claude"
ln -sfn "$SHARED_CFG" "$WORKSPACE/.claude"

# --- Write .mcp.json (per-workspace, dynamic) + shared .claude/settings.json ---
# Note: we use python3 to emit valid JSON rather than bash heredoc string
# splicing — quoting is hard to get right by hand and the failure mode
# is "Claude Code silently ignores the config".
python3 - "$WORKSPACE" "$DOCKER_BIN" "$IMAGE_TAG" "$PUZZLE_ID" \
        "$MAX_TOOL_CALLS" "$AUTO_OPPONENT" "$MEMORY" "$CPUS" \
        "$RESULTS_DIR" "$SHARED_CFG" <<'PYEOF'
import json
import os
import sys
from pathlib import Path

(workspace, docker_bin, image_tag, puzzle_id,
 max_tool_calls, auto_opp, memory, cpus,
 results_dir, shared_cfg) = sys.argv[1:]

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
# Docker Desktop on macOS handles uid mapping its own way and needs no flag.
if "podman" in os.path.basename(docker_bin):
    docker_args.append("--userns=keep-id:uid=1000,gid=1000")
docker_args += [
    "--memory", memory,
    "--cpus", cpus,
    # Results land in the shared results dir; multiple concurrent
    # puzzle containers all bind the SAME dir but write distinct
    # <puzzle_id>.jsonl filenames — no per-puzzle conflict.
    "-v", f"{results_dir}:/work/results",
    image_tag,
    "--puzzle", puzzle_id,
    "--max-tool-calls", str(max_tool_calls),
]
if auto_opp == "1":
    docker_args.append("--auto-opponent")

mcp_config = {
    "mcpServers": {
        "yugi-bench": {
            "command": docker_bin,
            "args": docker_args,
        }
    }
}
# Atomic write — multiple concurrent preps for different puzzles
# write different .mcp.json files (in different workspace dirs) so
# there's no cross-contention, but use tmp+rename anyway for
# crash-safety against signal kills mid-write.
mcp_out = Path(f"{workspace}/.mcp.json")
mcp_tmp = mcp_out.with_name(f".mcp.json.tmp.{os.getpid()}")
mcp_tmp.write_text(json.dumps(mcp_config, indent=2) + "\n")
mcp_tmp.replace(mcp_out)

# --- Write .claude/settings.json — Claude-side parity with the codex
# restrictions.toml.template lockdown.  Verified against the docs at
# code.claude.com/docs/en/{settings,permissions,permission-modes,env-vars,
# cli-reference} as of 2026-05-07.  See claude/README.md "The lockdown
# profile" for the full parity matrix and the cheap-to-relax knobs.
#
# Top-level shape:
#   - permissions.defaultMode = "dontAsk" — auto-DENY every tool call
#     that isn't explicitly pre-approved.  This is the right semantic
#     for "lock the agent to MCP tools only"; bypassPermissions skips
#     the permission layer entirely (deny rules are silently ignored).
#   - permissions.allow = ["mcp__yugi-bench__*", "ToolSearch"] — yugi-
#     bench MCP tools and ToolSearch (Claude meta-tool needed for
#     schema lookup in --print mode) execute; every other Claude
#     builtin auto-denies under dontAsk.  ToolSearch was added after a
#     2026-05-07 smoke run showed the agent needed it to recover from
#     MCP-tool input-validation errors (string vs int).
#   - permissions.deny enumerates the dangerous builtins explicitly
#     (Bash, Read, Write, Edit, Glob, Grep, Task/Agent, WebFetch/
#     WebSearch, TodoWrite, etc.) so deny-precedence kicks in over the
#     "read-only Bash + cwd reads" carve-out where possible.  The
#     carve-out is built-in and unconfigurable; the deny block is
#     defence-in-depth, not a complete seal.
#   - effortLevel = $CLAUDE_EFFORT — REQUIRED, no default
#     (2026-08-11), parity with codex's model_reasoning_effort.  `claude
#     --help` documents low|medium|high|xhigh|max, so "max" IS available
#     (an older note here said otherwise).  exec-launcher.sh passes
#     --effort explicitly and asserts it matches this file.
#   - autoMemoryEnabled = false — no CWD-keyed memory injection.
#   - disableAllHooks = true — user-side PreToolUse/PostToolUse hooks
#     don't fire (parity with codex's [features].codex_hooks = false).
#   - enableAllProjectMcpServers = false — defence-in-depth; the
#     --strict-mcp-config CLI flag already enforces this, but the
#     setting hardens against accidental flag drop.
#   - includeCoAuthoredBy = false — no "Generated with Claude" trailer
#     if the agent ever commits.
#
# env block — parity with codex's config + a few Claude-only knobs:
#   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = bundle that sets
#     DISABLE_AUTOUPDATER, DISABLE_FEEDBACK_COMMAND, DISABLE_TELEMETRY,
#     and DISABLE_ERROR_REPORTING.  Parity with codex
#     analytics.enabled/feedback.enabled/check_for_update_on_startup.
#   CLAUDE_CODE_SKIP_PROMPT_HISTORY = no transcript writes to
#     ~/.claude/projects/<hash>/<id>.jsonl (parity with codex
#     --ephemeral + history.persistence = "none").
#   CLAUDE_CODE_DISABLE_AUTO_MEMORY = belt-and-braces over the setting.
#   CLAUDE_CODE_DISABLE_ATTACHMENTS = no image attach (parity with
#     codex [tools].view_image = false).
#   CLAUDE_CODE_DISABLE_BACKGROUND_TASKS = parity with codex feature
#     toggles for prevent_idle_sleep / shell_snapshot / etc.
#   CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS = don't inject git context
#     into the system prompt; the puzzle workspace isn't a git repo.
#   CLAUDE_CODE_DISABLE_1M_CONTEXT = don't request the 1M extended
#     context (we cap at 256K below; matches codex setup).
#   CLAUDE_CODE_DISABLE_FAST_MODE = parity with codex fast_mode = false.
#   CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING = no automatic file undo
#     state; the agent shouldn't be writing files anyway under dontAsk.
#   DISABLE_COMPACT + CLAUDE_CODE_MAX_CONTEXT_TOKENS = auto-compact
#     OFF, context window pinned to 256K.  Per docs, DISABLE_COMPACT
#     only takes effect when MAX_CONTEXT_TOKENS is also set.  Parity
#     with codex model_auto_compact_token_limit + model_context_window.
settings = {
    "autoMemoryEnabled": False,
    "effortLevel": os.environ["CLAUDE_EFFORT"],
    "disableAllHooks": True,
    "enableAllProjectMcpServers": False,
    "includeCoAuthoredBy": False,
    "permissions": {
        # dontAsk auto-denies anything not in `allow`, but the Claude
        # Code "read-only Bash + cwd reads" carve-out is built-in and
        # unconfigurable.  Per the permissions docs, deny rules are
        # evaluated FIRST (deny -> ask -> allow), so an explicit deny
        # SHOULD override the carve-out for these tool names.  Empirical
        # verification: smoke runs have seen the agent successfully
        # invoke `Bash` despite the dontAsk + allow shape below — the
        # deny block adds defence-in-depth even if Claude
        # Code's read-only Bash carve-out wins on `echo`-style calls.
        # ToolSearch is a Claude meta-tool used for schema lookup;
        # without it the agent in --print mode can't recover from
        # MCP-tool input-validation errors (observed empirically).
        "defaultMode": "dontAsk",
        "allow": ["mcp__yugi-bench__*", "ToolSearch"],
        "deny": [
            "Bash", "BashOutput", "KillShell",
            "Read", "Write", "Edit", "MultiEdit", "NotebookEdit",
            "Glob", "Grep",
            "Task", "Agent",
            "WebFetch", "WebSearch",
            "TodoWrite",
            "PowerShell",
        ],
    },
    "env": {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
        "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1",
        # NOT setting CLAUDE_CODE_DISABLE_1M_CONTEXT — that env var would
        # force sonnet into the 200K standard window, but the V4 baseline
        # (api-eval/runner.py) imposes no explicit context cap, so V4
        # ran with its native 1M window available (peak input observed
        # ~130K).  For fair model-vs-model comparison, claude needs the
        # same headroom.  Empirically: ~80% of easy verified puzzles
        # overflowed at 200K because the per-turn game-state JSON ×
        # number-of-turns exceeded sonnet standard.
        "CLAUDE_CODE_DISABLE_FAST_MODE": "1",
        "CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING": "1",
        # Disable CLAUDE.md auto-discovery from cwd-up-to-root.  Without
        # this, a spawned `claude --print` from
        # ~/yugi-bench-runs/<ws>/ on a host that has a CLAUDE.md at ~
        # (e.g. an unrelated agent-doctrine file in the user's home)
        # walks the parent chain and injects that doctrine into the
        # agent's system prompt — even though the lockdown's
        # --tools=ToolSearch denies Read so the *files* the doctrine
        # references can't be loaded, the prose itself ends up in
        # context.  The launcher already pastes the workspace's
        # per-puzzle CLAUDE.md into the user prompt explicitly
        # (run-claude-exec.sh:PROMPT=$(cat CLAUDE.md)), so disabling
        # auto-discovery loses no useful behaviour.
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
        "DISABLE_COMPACT": "1",
        # 1M to match sonnet 4.6's extended context window (now that
        # CLAUDE_CODE_DISABLE_1M_CONTEXT is no longer forcing 200K).
        # DISABLE_COMPACT only takes effect when MAX_CONTEXT_TOKENS is
        # set, so we have to set this — and matching the V4 baseline's
        # implicit 1M lets puzzles use the same per-call ceiling on
        # both sides.  Codex caps at 256K because that's gpt-5.5's
        # actual native window in codex-cli; this is parity to the
        # MODEL's actual capacity, not numeric parity with the codex
        # value.
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "1000000",
    },
}

# --- Bake auth into the workspace so it's self-contained for batch runs ---
# Parallel to codex's symlinking of ~/.codex/auth.json into the workspace's
# .codex/auth.json under CODEX_HOME.  Claude's case is platform-asymmetric:
#
# - On macOS, credentials live in the Keychain (per Anthropic's auth docs:
#   https://code.claude.com/docs/en/authentication).  The Keychain isn't a
#   file and can't be symlinked, AND the spawned `claude --print` subprocess
#   sometimes can't reach the Keychain in non-interactive contexts
#   (observed: "Not logged in" despite an interactive `claude` working).
# - On Linux/Windows, credentials are in ~/.claude/.credentials.json.  Could
#   be symlinked, but only if the launcher also sets CLAUDE_CONFIG_DIR to
#   redirect lookup — we don't currently, so a symlink alone wouldn't help.
#
# Universal fix: CLAUDE_CODE_OAUTH_TOKEN env var.  It sits at #5 in the
# auth-precedence chain (above #6 Keychain/file), works on every platform,
# and survives subprocess context.  User generates a long-lived token with
# `claude setup-token` (one-time).  We bake it into the workspace's
# settings.json env so the workspace is self-contained — no need to re-export
# the env var in every shell that runs the launcher.
oauth = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
if oauth:
    settings["env"]["CLAUDE_CODE_OAUTH_TOKEN"] = oauth

# settings.json lives in the SHARED dir and is rewritten on every prep
# (atomic via tmp+rename so concurrent preps can't see a partial state).
# The per-workspace .claude symlink (created earlier) means cwd-relative
# settings discovery still finds it. Single source of truth: edit
# prep-session.sh, re-run prep on one workspace, all workspaces pick up.
settings_out = Path(f"{shared_cfg}/settings.json")
settings_tmp = settings_out.with_name(f".settings.json.tmp.{os.getpid()}")
settings_tmp.write_text(json.dumps(settings, indent=2) + "\n")
settings_tmp.replace(settings_out)

# Auth-detection note — print to stdout so the prep script's output makes
# the auth path obvious, same pattern as the codex prep.
if oauth:
    print(f"  auth: CLAUDE_CODE_OAUTH_TOKEN baked into settings.json env (self-contained)")
elif os.path.exists(os.path.expanduser("~/.claude/.credentials.json")):
    print(f"  auth: relying on ~/.claude/.credentials.json (Linux/Windows default)")
else:
    print(f"  auth: WARNING no obvious auth path detected.")
    print(f"        - macOS (Keychain auth doesn't survive subprocess): run `claude setup-token`")
    print(f"          to generate a 1-year OAuth token, then `export CLAUDE_CODE_OAUTH_TOKEN=<token>`")
    print(f"          in your shell rc and re-run prep.  See claude/README.md.")
    print(f"        - Linux/Windows: run `claude` to login (creates ~/.claude/.credentials.json),")
    print(f"          then re-run prep.")
PYEOF

# --- Write metadata ---
TS_PREP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat > "$WORKSPACE/metadata.json" <<EOF
{
  "puzzle_id": "$PUZZLE_ID",
  "started_at": "$TS_PREP",
  "agent": "claude",
  "max_tool_calls": $MAX_TOOL_CALLS,
  "auto_opponent": $([ "$AUTO_OPPONENT" -eq 1 ] && echo true || echo false),
  "image": "$IMAGE_TAG",
  "memory": "$MEMORY",
  "cpus": "$CPUS"
}
EOF

# --- Write CLAUDE.md (Claude Code auto-discovers this from cwd) ---
cat > "$WORKSPACE/CLAUDE.md" <<'CLAUDE_EOF'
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

## Tool input typing — pass numbers, not strings

The MCP tool schemas use JSON Schema `integer`. Pass real integers
(`0`, `1`, `42`), not strings (`"0"`, `"1"`). Same for `null`: use
literal JSON `null`, not `"null"`. The engine returns
`Input validation error: '<value>' is not of type 'integer'` when
this is wrong; if you see that, re-emit the call with the correct
JSON type rather than retrying with the same shape.
CLAUDE_EOF

# --- Copy run-claude-exec.sh from the canonical exec launcher ---
cp "$EXEC_LAUNCHER" "$WORKSPACE/run-claude-exec.sh"
chmod +x "$WORKSPACE/run-claude-exec.sh"

# --- Print next steps ---
cat <<EOF
[prep] workspace prepared: $WORKSPACE

Next (manual):
  cd '$WORKSPACE'
  claude --strict-mcp-config --mcp-config ./.mcp.json
                            # launches Claude Code locked to this puzzle's
                            # MCP server only; CLAUDE.md is auto-discovered
                            # from cwd; .claude/settings.json applies the
                            # web-search/memory disables.
                            # type 'start' and let the agent play.

Next (automated, best-effort):
  bash '$WORKSPACE/run-claude-exec.sh'            # one workspace
  $REPO_ROOT/agent-mcp-eval/claude/run-batch.py   # all pending workspaces
                            # NOTE: claude --print historically misbehaved
                            # with MCP; verify on a single workspace before
                            # scaling up.

After the agent reaches game_over (or you decide to stop):
  - Close the Claude Code session (Ctrl-C, /exit, or Ctrl-D twice).
  - The container exits cleanly.
  - $RESULTS_DIR/${PUZZLE_ID}.jsonl is the per-puzzle log
    (separate from this workspace; workspace is scratch).

Aggregate after all sessions:
  $REPO_ROOT/agent-mcp-eval/aggregate-results.py
EOF
