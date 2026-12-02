#!/usr/bin/env bash
# Yugi-bench one-shot quickstart: setup the host harness + build the
# MCP container image + tell the user what to run next.
#
# Composes the two existing scripts so a user with just podman (or
# docker) installed can go from `git clone` to a runnable benchmark in
# one command.  Each step is idempotent; safe to re-run.
#
# Usage:
#   ./quickstart.sh                            # full host setup + image build
#   ./quickstart.sh --no-image                 # host setup only (skip image)
#   ./quickstart.sh --no-host                  # image only (skip setup.sh)
#   ./quickstart.sh --tag yugi-bench-env:dev   # custom image tag
#   ./quickstart.sh --help
#
# Env-var overrides:
#   DOCKER     — container runtime (default: auto-detect podman > docker)
#   IMAGE_TAG  — image tag, same as --tag (default: yugi-bench-env:latest)
#   FORCE      — pass --force through to setup.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
NO_HOST=0
NO_IMAGE=0
IMAGE_TAG="${IMAGE_TAG:-yugi-bench-env:latest}"
DOCKER="${DOCKER:-}"
FORCE="${FORCE:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --no-host)   NO_HOST=1; shift ;;
        --no-image)  NO_IMAGE=1; shift ;;
        --tag)       IMAGE_TAG="$2"; shift 2 ;;
        --docker)    DOCKER="$2"; shift 2 ;;
        --force)     FORCE=1; shift ;;
        --help|-h)
            sed -n '1,/^set -euo pipefail/p' "$0" | sed -e '$d' -e 's/^# \?//'
            exit 0
            ;;
        *) echo "[quickstart] unknown flag: $1 (try --help)" >&2; exit 2 ;;
    esac
done

log() { printf '[quickstart] %s\n' "$*"; }

# Pick a container runtime if the caller didn't.  Podman first because
# it's rootless-by-default and matches CI's expectations under the
# DOCKER=podman drop-in (build-image.sh treats them interchangeably).
if [ -z "$DOCKER" ]; then
    if command -v podman >/dev/null 2>&1; then DOCKER=podman
    elif command -v docker >/dev/null 2>&1; then DOCKER=docker
    elif [ "$NO_IMAGE" -eq 0 ]; then
        cat >&2 <<EOF
[quickstart] ERROR: neither podman nor docker is on PATH.

Install one before running --no-image-less invocations:
  - macOS:   brew install podman    (or Docker Desktop)
  - Ubuntu:  sudo apt install podman
  - Fedora:  sudo dnf install podman

Or skip the image build:   ./quickstart.sh --no-image
EOF
        exit 1
    fi
fi

# ─── Stage 1: host harness ──────────────────────────────────────────────
if [ "$NO_HOST" -eq 1 ]; then
    log "skipping host setup (--no-host)"
else
    log "stage 1: host harness via setup.sh"
    SETUP_ARGS=()
    [ -n "$FORCE" ] && SETUP_ARGS+=(--force)
    bash "$REPO_ROOT/setup.sh" "${SETUP_ARGS[@]+"${SETUP_ARGS[@]}"}"
fi

# ─── Stage 2: MCP container ────────────────────────────────────────────
if [ "$NO_IMAGE" -eq 1 ]; then
    log "skipping container image build (--no-image)"
else
    log "stage 2: MCP container via build-image.sh (DOCKER=$DOCKER)"
    DOCKER="$DOCKER" bash "$REPO_ROOT/agent-mcp-eval/build-image.sh" "$IMAGE_TAG"
fi

# ─── Done — print what to run next ──────────────────────────────────────
cat <<EOF

[quickstart] DONE.

Activate the .venv before running benchmark commands:
  source .venv/bin/activate

Then pick a flow:

  # Auto-driven codex sweep (3 easy verified puzzles, exits on outcome):
  python agent-mcp-eval/codex/run-batch.py --strategy verified-easy --count 3

  # Same for claude:
  python agent-mcp-eval/claude/run-batch.py --strategy verified-easy --count 3

  # Direct API runner (no MCP container needed; vLLM / OpenAI / Anthropic / DeepSeek):
  export DEEPSEEK_API_KEY=...
  python api-eval/runner.py --provider deepseek --model deepseek-v4-pro --offset 0 --limit 5

  # Audit a sweep's harness correctness after a run:
  python agent-mcp-eval/audit-system.py --agent codex   # or --agent claude

EOF
