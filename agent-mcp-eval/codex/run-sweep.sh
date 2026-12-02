#!/usr/bin/env bash
# One-command yugi-bench codex sweep — same shape as the AAAI-2027 frontier
# flow: runs on YOUR machine with LOCAL scratch workspaces + results, then
# COPIES the results into the shared folder (so they sync back, exactly like
# the AAAI sweep did via ingest_into_results -> shared results-root).
#
# Run it from the share copy of this folder on your machine:
#   cd <your-share>/yugi-bench-v1/agent-mcp-eval/codex
#   CODEX_MODEL=gpt-5.6-luna CODEX_REASONING_EFFORT=max bash run-sweep.sh
#   bash run-sweep.sh --limit 1       # smoke ONE puzzle first
#
# Idempotent + resumable: re-run after any stop/crash/quota-pause; puzzles that
# already have an outcome are skipped.
#
# REPEAT SWEEPS (pass@k).  A second sample of the same benchmark must not
# resume into the first one's results — the skip-if-outcome rule above would
# silently give you the first run's answers back.  So name each sweep:
#
#   bash run-sweep.sh --run-label run2
#
# which moves BOTH roots and the share destination under that label
# (~/yugi-bench-runs-run2, ~/yugi-bench-results-run2,
# <share>/yugi-codex-results/codex-<model>-run2) and stamps the results tree
# with _RUN.json.  Re-running the same label resumes that sweep; pointing a
# label at a tree that belongs to another run is a hard error, not a merge.
# Score across sweeps with ../pass-at-k.py.
#
# Prereqs on your machine: codex CLI + `codex login`; a container runtime
# (docker or podman) on PATH; and the yugi-bench-env:latest image (built via
# agent-mcp-eval/build-image.sh).  [The MCP game server runs in that container —
# this is the one piece AAAI's pure-inference sweep did not need.]
#
# Conservative-by-default vs AAAI, because each yugi puzzle is a long multi-turn
# MCP session (the full game state is re-sent every turn) — far heavier per
# instance than AAAI's one-shot prompts:
#   CODEX_MODEL              model, pinned + asserted end-to-end  (REQUIRED)
#   CODEX_REASONING_EFFORT   effort, pinned + asserted end-to-end (REQUIRED;
#                            minimal|low|medium|high|xhigh|max — max is valid
#                            for the gpt-5.6 family)
#   YUGI_CODEX_CONCURRENCY   parallel sessions                    (default 2)
#   YUGI_CODEX_5H_STOP       pause when 5h usage crosses %        (default 60)
#   YUGI_CODEX_7D_STOP       pause when 7d usage crosses %        (default 80)
#
# NOTE (July 2026): OpenAI removed the rolling 5-hour limit, so a codex usage
# probe may now return the weekly window alone and YUGI_CODEX_5H_STOP gates
# nothing.  That leaves the weekly threshold as the ONLY brake — the sweep will
# run flat out until it, where the 5h gate used to spread the load across the
# day.  run-batch reports which windows the provider actually returned.
#   DOCKER                   container runtime                    (default docker)
#   YUGI_RUNS_ROOT           local scratch workspaces             (default ~/yugi-bench-runs)
#   YUGI_RESULTS_ROOT        local results (written during run)   (default ~/yugi-bench-results)
#   YUGI_SHARE_RESULTS       share dest results are copied to     (default <share>/yugi-codex-results/codex-<model>)
#   YUGI_SHARE_SYNC_SECONDS  incremental copy cadence; 0=off      (default 60)
#   YUGI_RUN_LABEL           name this sweep; suffixes all three  (default none)
# Any trailing args pass through to run-batch.py and override the baked flags.
set -uo pipefail
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../.. && pwd)"          # the yugi-bench-v1 root (inside the share)

# --run-label is consumed here (it renames the roots) AND forwarded to
# run-batch.py (which enforces it against the results tree's _RUN.json).
# --concurrency is intercepted purely so the banner below reports the value
# that will actually be used: everything else falls through to run-batch, where
# a trailing flag wins over the baked one, and a banner quoting the env default
# while the sweep runs at something else is a lie you'd stare at for days.
RUN_LABEL="${YUGI_RUN_LABEL:-}"
CONCURRENCY_OVERRIDE=""
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --run-label)     RUN_LABEL="$2"; shift 2 ;;
        --run-label=*)   RUN_LABEL="${1#*=}"; shift ;;
        --concurrency)   CONCURRENCY_OVERRIDE="$2"; shift 2 ;;
        --concurrency=*) CONCURRENCY_OVERRIDE="${1#*=}"; shift ;;
        *)               ARGS+=("$1"); shift ;;
    esac
done
case "$RUN_LABEL" in
    *[!A-Za-z0-9._-]*)
        echo "[run-sweep] ERROR: --run-label '$RUN_LABEL' must be [A-Za-z0-9._-] only (it becomes a directory name)." >&2
        exit 2 ;;
esac
SUFFIX="${RUN_LABEL:+-$RUN_LABEL}"

# No defaults for model or effort (2026-08-11): both are part of the
# system under measurement, so an unset one must fail rather than silently
# decide what gets attributed to the results.
if [ -z "${CODEX_MODEL:-}" ] || [ -z "${CODEX_REASONING_EFFORT:-}" ]; then
    echo "[run-sweep] ERROR: missing required args." >&2
    [ -z "${CODEX_MODEL:-}" ] && echo "  CODEX_MODEL is not set            e.g. CODEX_MODEL=gpt-5.6-luna" >&2
    [ -z "${CODEX_REASONING_EFFORT:-}" ] && echo "  CODEX_REASONING_EFFORT is not set e.g. CODEX_REASONING_EFFORT=max" >&2
    echo "" >&2
    echo "  Both are pinned into every workspace config.toml and re-asserted at" >&2
    echo "  run time.  There is deliberately no default: a sweep whose model or" >&2
    echo "  effort was inherited cannot be compared with anything." >&2
    echo "" >&2
    echo "  CODEX_MODEL=gpt-5.6-luna CODEX_REASONING_EFFORT=max bash run-sweep.sh" >&2
    exit 2
fi
export CODEX_MODEL CODEX_REASONING_EFFORT
export CODEX_REASONING_SUMMARY="${CODEX_REASONING_SUMMARY:-detailed}"
CONCURRENCY="${CONCURRENCY_OVERRIDE:-${YUGI_CODEX_CONCURRENCY:-2}}"
FIVE_HOUR_STOP="${YUGI_CODEX_5H_STOP:-60}"
SEVEN_DAY_STOP="${YUGI_CODEX_7D_STOP:-80}"
export DOCKER="${DOCKER:-docker}"

# LOCAL scratch + results (fast; no Mutagen contention while the sweep writes).
# Workspaces hold the .codex (config.toml lockdown + auth.json symlink to your
# ~/.codex/auth.json) — same as AAAI's local runs-root.  Under a --run-label
# every path gains the label suffix, so sweep N never sees sweep N-1's tree.
RUNS_ROOT="${YUGI_RUNS_ROOT:-$HOME/yugi-bench-runs$SUFFIX}"
RESULTS_ROOT="${YUGI_RESULTS_ROOT:-$HOME/yugi-bench-results$SUFFIX}"
export YUGI_RUNS_ROOT="$RUNS_ROOT" YUGI_RESULTS_ROOT="$RESULTS_ROOT"
LOCAL_RESULTS="$RESULTS_ROOT/codex"

# SHARE destination — where results are COPIED ("copies the results over").
# Default: a model-named dir one level up from the repo, i.e. in the share but
# not cluttering the release tree.  Override with YUGI_SHARE_RESULTS.
SHARE_RESULTS="${YUGI_SHARE_RESULTS:-$REPO_ROOT/../yugi-codex-results/codex-$CODEX_MODEL$SUFFIX}"

copy_results() {
    [ -d "$LOCAL_RESULTS" ] || return 0
    mkdir -p "$SHARE_RESULTS" 2>/dev/null || true
    # --no-perms/owner/group + --omit-dir-times: the Mac<->Linux Mutagen share
    # remaps ownership and denies chmod/utime (EPERM), so don't preserve them
    # (this is why AAAI used shutil.copyfile, not shutil.copy).
    rsync -r --size-only --no-perms --no-owner --no-group --omit-dir-times \
        "$LOCAL_RESULTS/" "$SHARE_RESULTS/" 2>/dev/null \
        || cp -R "$LOCAL_RESULTS/." "$SHARE_RESULTS/" 2>/dev/null || true
}

SYNC_PID=""
cleanup() { [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null; copy_results; echo "[run-sweep] results copied -> $SHARE_RESULTS"; }
trap cleanup EXIT

echo "[run-sweep] model=$CODEX_MODEL effort=$CODEX_REASONING_EFFORT summary=$CODEX_REASONING_SUMMARY concurrency=$CONCURRENCY gates 5h<${FIVE_HOUR_STOP}% 7d<${SEVEN_DAY_STOP}% docker=$DOCKER"
echo "[run-sweep] run-label: ${RUN_LABEL:-<none>}"
echo "[run-sweep] workspaces:   $RUNS_ROOT"
echo "[run-sweep] local results: $LOCAL_RESULTS"
echo "[run-sweep] share copy ->  $SHARE_RESULTS"

# Optional incremental copy so progress is visible in the share mid-sweep.
SYNC_EVERY="${YUGI_SHARE_SYNC_SECONDS:-60}"
if [ "$SYNC_EVERY" -gt 0 ] 2>/dev/null; then
    ( while sleep "$SYNC_EVERY"; do copy_results; done ) & SYNC_PID=$!
fi

python3 ./run-batch.py \
    --strategy all \
    --codex-model "$CODEX_MODEL" \
    --concurrency "$CONCURRENCY" \
    --runs-root "$RUNS_ROOT" \
    --results-root "$RESULTS_ROOT" \
    --run-label "$RUN_LABEL" \
    --five-hour-stop-pct "$FIVE_HOUR_STOP" \
    --seven-day-stop-pct "$SEVEN_DAY_STOP" \
    ${ARGS[@]+"${ARGS[@]}"}
RC=$?
exit $RC
