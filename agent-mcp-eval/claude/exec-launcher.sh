#!/usr/bin/env bash
# Auto-driven (claude --print) equivalent of the manual `claude` flow.
# Restrictions come from .claude/settings.json (auto-loaded from cwd by
# Claude Code) and CLAUDE.md (auto-discovered from cwd).  The MCP
# container writes canonical results/<id>.jsonl regardless of driver.
# Combined output is teed to claude-exec.log for post-mortem.
#
# CAVEAT: claude --print historically misbehaved with MCP servers per
# the 2026-05-04 finding.  The current lockdown profile
# (permissions.defaultMode = dontAsk, allow = ["mcp__yugi-bench__*",
# "ToolSearch"], full deny list of dangerous builtins, and
# --strict-mcp-config below) closes the approval-channel cancellation
# that caused the original failure.  Verified working end-to-end on
# 2026-05-07 against gpt-style claude opus-4-7 on a complexity-1
# puzzle; the agent connects cleanly, calls get_briefing, and plays
# through.  ToolSearch must be in the allow list because the agent
# uses it to look up MCP tool schemas when input-validation errors
# fire — without it, the agent can't recover.
#
# Copied into each claude workspace by agent-mcp-eval/claude/prep-session.sh
# and invoked as run-claude-exec.sh.
set -euo pipefail
cd "$(dirname "$0")"

# Suppress macOS Python's "MallocStackLogging: can't turn off..." stderr
# spam from short-lived python helpers some agent host runtimes spawn
# internally. Harmless warning otherwise; just noise in the log.
unset MallocStackLogging MallocStackLoggingNoCompact MallocStackLoggingDirectory

# Inject the doctrine file directly into the user prompt instead of
# relying on CLAUDE.md cwd auto-discovery.  Same rationale as the
# codex sibling launcher (2026-05-07): the --print path is less
# reliable than the interactive flow at surfacing MCP tool lists +
# CLAUDE.md doctrine, so we paste the doctrine into the user message
# to guarantee the model sees "call get_briefing first".
PROMPT="$(cat CLAUDE.md)

Begin the puzzle now by calling the get_briefing tool."

# --tools "ToolSearch" strips every Claude builtin (Bash, Read, Edit,
# Glob, Grep, Task, WebFetch/WebSearch, TodoWrite, …) from the agent's
# tool surface entirely.  MCP tools always pass through.  This is
# stronger than permissions.deny because the agent literally never
# sees the builtins exist — no read-only Bash carve-out, no
# cat-the-solution-file path.  ToolSearch is kept because empirical
# 2026-05-07 smoke showed the agent needs it for MCP-schema lookup
# when input-validation errors fire.
## NOTE: --tools is a VARIADIC flag (declared `--tools <tools...>` in
## --help) and consumes every following positional arg as a value.
## We use the equals form `--tools=ToolSearch` (single token) so the
## "$PROMPT" trailing positional is safely interpreted as the prompt
## argument rather than as another tool name.  Without the equals form
## the launcher errors out with "Input must be provided either through
## stdin or as a prompt argument when using --print".
# Pin the model + context variant explicitly so the run does not inherit
# (and silently track) the account's default model.  This is not theoretical:
# on 2026-06-16 the unpinned launcher rode the account default, which had moved
# opus-4-7 -> opus-4-8 mid-sweep, and 85 puzzles had to be reconciled.  The
# [1m] suffix is load-bearing — bare claude-opus-4-8 is the 200k variant, which
# moves the prompt_too_large frontier and so changes the measurement.
#
# REQUIRED, no defaults (2026-08-11).  Effort is pinned on the same
# terms as the model: same model at max and at low are different systems.
: "${CLAUDE_MODEL:?CLAUDE_MODEL must be set at run time (e.g. CLAUDE_MODEL='claude-opus-4-8[1m]'); it pins the model this run is attributed to}"
: "${CLAUDE_EFFORT:?CLAUDE_EFFORT must be set at run time (low|medium|high|xhigh|max); it pins the reasoning effort this run is attributed to}"

# Assert the workspace agrees, so a stale prep cannot run under this run's
# label at a different effort (mirrors the codex launcher's model assertion).
CFG_EFFORT=$(python3 -c 'import json,sys; print(json.load(open(".claude/settings.json")).get("effortLevel",""))' 2>/dev/null)
if [ "$CFG_EFFORT" != "$CLAUDE_EFFORT" ]; then
    echo "[run-claude-exec] ERROR: settings.json effortLevel='$CFG_EFFORT' but CLAUDE_EFFORT='$CLAUDE_EFFORT' — refusing to run (results would be mislabelled)." >&2
    echo "    Re-prep with the intended effort: CLAUDE_EFFORT='$CLAUDE_EFFORT' claude/prep-session.sh <puzzle_id> --overwrite" >&2
    exit 2
fi

# The CLI build is part of the system under test, not host detail: the agent
# scaffold (tool surface, system prompt, context handling) ships in the binary,
# so two builds are two systems the same way two efforts are.  Left unpinned it
# tracks whatever is installed, which is not hypothetical -- the 2026-06/07
# claude sweep ran across FOURTEEN builds (2.1.152 - 2.1.211, modal 2.1.178 at
# only 22% of episodes) because auto-update was live, and the codex sweeps hit
# the same problem.  CLAUDE_BIN defaults to PATH `claude` so the public
# quickstart is unaffected; CLAUDE_CLI_VERSION is the opt-in assertion, and a
# sweep that means to pin a build should set both.
CLAUDE_BIN="${CLAUDE_BIN:-claude}"
if [ -n "${CLAUDE_CLI_VERSION:-}" ]; then
    GOT_VERSION=$("$CLAUDE_BIN" --version 2>/dev/null | awk '{print $1}')
    if [ "$GOT_VERSION" != "$CLAUDE_CLI_VERSION" ]; then
        echo "[run-claude-exec] ERROR: CLAUDE_BIN='$CLAUDE_BIN' reports version '$GOT_VERSION' but CLAUDE_CLI_VERSION='$CLAUDE_CLI_VERSION' — refusing to run (results would be mislabelled)." >&2
        exit 2
    fi
fi

"$CLAUDE_BIN" --strict-mcp-config --mcp-config ./.mcp.json \
    --model "$CLAUDE_MODEL" \
    --effort "$CLAUDE_EFFORT" \
    --disable-slash-commands \
    --print --output-format stream-json --verbose \
    --permission-mode dontAsk \
    --tools=ToolSearch \
    "$PROMPT" 2>&1 | tee claude-exec.log
exit "${PIPESTATUS[0]}"
