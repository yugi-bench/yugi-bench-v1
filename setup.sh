#!/usr/bin/env bash
# Yugi-bench one-step setup.
#
# Clones pinned upstream sources into ./vendor/, patches and builds libocgcore,
# installs Python deps via uv (or pip), and verifies the harness
# end-to-end via engine.replay against the shipped solutions/ —
# zero API calls, zero spend.
#
# All steps are idempotent. Safe to re-run.
#
# Usage:
#   ./setup.sh                          # install + verify
#   ./setup.sh --skip-pip               # skip Python dep install
#   ./setup.sh --no-verify              # skip the post-install replay
#   ./setup.sh --force                  # re-clone + rebuild even if present
#   ./setup.sh --help
#
# Env-var overrides (rarely needed):
#   OCGCORE_REF / BABEL_REF / SCRIPTS_REF / PUZZLES_REF — pin a different commit
#   OCGCORE_REPO / BABEL_REPO / SCRIPTS_REPO / PUZZLES_REPO — point at a fork
#   JOBS — parallel build jobs (default: nproc)
#   PYTHON — python interpreter (default: python3)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
VENDOR="$REPO_ROOT/vendor"

# Pinned upstream commits captured 2026-05-03 against current master.
# Bump these intentionally; do not silently follow upstream master, or
# replay results stop being reproducible.
OCGCORE_REPO="${OCGCORE_REPO:-https://github.com/edo9300/ygopro-core.git}"
OCGCORE_REF="${OCGCORE_REF:-a7992f4563a4cf992369f0e5b7efb8dd4a0b1c4a}"
BABEL_REPO="${BABEL_REPO:-https://github.com/ProjectIgnis/BabelCDB.git}"
BABEL_REF="${BABEL_REF:-554dc41016dd02a74848df5fe54bda3567c86e78}"
SCRIPTS_REPO="${SCRIPTS_REPO:-https://github.com/ProjectIgnis/CardScripts.git}"
SCRIPTS_REF="${SCRIPTS_REF:-2d9697a56387c1b3dabd4780eea5aaf0bcbc39af}"
PUZZLES_REPO="${PUZZLES_REPO:-https://github.com/ProjectIgnis/Puzzles.git}"
PUZZLES_REF="${PUZZLES_REF:-1177a180dd237da7f9703c846d533c2116ca1439}"

JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
PYTHON="${PYTHON:-python3}"

SKIP_PIP=0
NO_VERIFY=0
FORCE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-pip) SKIP_PIP=1 ;;
        --no-verify) NO_VERIFY=1 ;;
        --force) FORCE=1 ;;
        --help|-h) sed -n '1,/^set -euo pipefail/p' "$0" \
                       | sed -e '$d' -e 's/^# \?//'; exit 0 ;;
        *) echo "unknown flag: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

log()  { printf '[setup] %s\n' "$*"; }
die()  { printf '[setup] ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing required tool: $1${2:+ ($2)}"; }

# The ref a present component is at: a git checkout's HEAD, or the stamp setup.sh writes beside a copied one.
present_ref() {  # $1 dir
    if [ -d "$1/.git" ]; then
        git -C "$1" rev-parse HEAD 2>/dev/null
    elif [ -f "$1/.yugi-bench-ref" ]; then
        cat "$1/.yugi-bench-ref"
    fi
}
# A component that is already present must be at its pinned ref, or the build would silently use another one;
# --force fetches the pinned ref instead.
check_ref() {  # $1 name, $2 dir, $3 pinned ref
    got="$(present_ref "$2")"
    if [ -z "$got" ]; then
        log "WARNING: cannot tell which $1 ref $2 holds (no git checkout, no stamp); --force fetches ${3:0:8}"
    elif [ "$got" != "$3" ]; then
        die "$1 in $2 is at ${got:0:12}, not the pinned ${3:0:12}; re-run with --force to fetch the pinned ref"
    fi
}

# --- 1. Tool check (the compiler and premake5 only when the engine is built, below) ---
log "checking required tools..."
need git
need "$PYTHON" "Python 3.11 or newer"

DYLIB_SUFFIX="libocgcore.so"
[ "$(uname -s)" = "Darwin" ] && DYLIB_SUFFIX="libocgcore.dylib"

# --- 2. ygopro-core: clone (recursively, for the lua submodule), patch, build ---
OCGCORE_DIR="$VENDOR/ygopro-core"
DYLIB_OUT="$OCGCORE_DIR/bin/release/$DYLIB_SUFFIX"
# patches/ygopro-core/ holds fixes that make the engine behave the same whatever the C++ toolchain (each patch says
# why). A build records the set it was made with, and one made without the current set is rebuilt.
OCGCORE_PATCHES=("$REPO_ROOT"/patches/ygopro-core/*.patch)
PATCH_ID="$(cat "${OCGCORE_PATCHES[@]}" | git hash-object --stdin)"
PATCH_STAMP="$OCGCORE_DIR/bin/release/.yugi-bench-patches"

if [ -f "$DYLIB_OUT" ] && [ "$FORCE" -eq 0 ] && [ "$(cat "$PATCH_STAMP" 2>/dev/null)" = "$PATCH_ID" ]; then
    check_ref ygopro-core "$OCGCORE_DIR" "$OCGCORE_REF"
    log "ocgcore already built: $DYLIB_OUT (skip; --force to rebuild)"
else
    if [ -f "$DYLIB_OUT" ] && [ "$FORCE" -eq 0 ]; then
        log "ocgcore was built without the current patches/ygopro-core/ set; rebuilding"
    fi
    need g++       "C++17 compiler — Debian/Ubuntu: 'apt install build-essential' / Fedora: 'dnf install gcc-c++' / macOS: 'xcode-select --install'"
    need make
    need premake5  "premake5 — Debian: 'apt install premake4' isn't enough, install premake5 from https://premake.github.io/ or your package manager"
    mkdir -p "$VENDOR" "$OCGCORE_DIR"
    if [ -d "$OCGCORE_DIR/.git" ] && [ "$(present_ref "$OCGCORE_DIR")" != "$OCGCORE_REF" ]; then
        log "moving ygopro-core to ${OCGCORE_REF:0:8}..."
        # The patches are the only edits setup.sh makes to the engine source; undo them so the checkout can move.
        # Any other local edit stops the checkout, loudly.
        for p in "${OCGCORE_PATCHES[@]}"; do
            if git -C "$OCGCORE_DIR" apply --reverse --check "$p" 2>/dev/null; then
                git -C "$OCGCORE_DIR" apply --reverse "$p"
            fi
        done
        ( cd "$OCGCORE_DIR" \
            && git -c core.filemode=false fetch --depth 1 --quiet origin "$OCGCORE_REF" \
            && git -c core.filemode=false checkout --quiet FETCH_HEAD \
            && git -c core.filemode=false submodule update --init --recursive --depth 1 --quiet )
    elif [ ! -d "$OCGCORE_DIR/.git" ]; then
        log "fetching ygopro-core @ ${OCGCORE_REF:0:8} (shallow, by SHA)..."
        ( cd "$OCGCORE_DIR" \
            && git -c core.filemode=false init --quiet \
            && git -c core.filemode=false remote add origin "$OCGCORE_REPO" \
            && git -c core.filemode=false fetch --depth 1 --quiet origin "$OCGCORE_REF" \
            && git -c core.filemode=false checkout --quiet FETCH_HEAD \
            && git -c core.filemode=false submodule update --init --recursive --depth 1 --quiet )
    else
        log "ygopro-core already populated"
    fi

    for p in "${OCGCORE_PATCHES[@]}"; do
        if git -C "$OCGCORE_DIR" apply --reverse --check "$p" 2>/dev/null; then
            log "patch already applied: $(basename "$p")"
        else
            log "applying $(basename "$p")..."
            git -C "$OCGCORE_DIR" apply "$p" || die "$(basename "$p") does not apply to ygopro-core ${OCGCORE_REF:0:8}"
        fi
    done

    log "generating build files (premake5 gmake2)..."
    ( cd "$OCGCORE_DIR" && premake5 gmake2 >/dev/null )
    log "building ocgcoreshared (config=release, jobs=$JOBS)..."
    make -C "$OCGCORE_DIR/build" ocgcoreshared config=release -j"$JOBS"
    [ -f "$DYLIB_OUT" ] || die "build finished but $DYLIB_OUT is missing"
    printf '%s\n' "$PATCH_ID" > "$PATCH_STAMP"
fi

# --- 3. BabelCDB: copy the .cdb files we use into vendor/distribution/expansions/ ---
DB_DIR="$VENDOR/distribution/expansions"
if [ -f "$DB_DIR/cards.cdb" ] && [ "$FORCE" -eq 0 ]; then
    check_ref BabelCDB "$DB_DIR" "$BABEL_REF"
    log "card DB already in place (skip)"
else
    log "fetching BabelCDB @ ${BABEL_REF:0:8} (shallow, by SHA)..."
    tmp="$(mktemp -d)"
    # shellcheck disable=SC2064
    trap "rm -rf '$tmp'" EXIT
    ( cd "$tmp" \
        && git -c core.filemode=false init --quiet \
        && git -c core.filemode=false remote add origin "$BABEL_REPO" \
        && git -c core.filemode=false fetch --depth 1 --quiet origin "$BABEL_REF" \
        && git -c core.filemode=false checkout --quiet FETCH_HEAD )
    mkdir -p "$DB_DIR"
    cp "$tmp/cards.cdb" "$DB_DIR/"
    for opt in cards-rush.cdb cards-skills.cdb cards-skills-unofficial.cdb \
               cards-unofficial.cdb cards-unofficial-new.cdb \
               goat-entries.cdb; do
        [ -f "$tmp/$opt" ] && cp "$tmp/$opt" "$DB_DIR/" || true
    done
    printf '%s\n' "$BABEL_REF" > "$DB_DIR/.yugi-bench-ref"
    log "  installed $(ls "$DB_DIR" | wc -l) .cdb files"
fi

# --- 4. CardScripts: clone directly as distribution/script ---
SCRIPT_DIR="$VENDOR/distribution/script"
if [ -d "$SCRIPT_DIR/.git" ] && [ "$FORCE" -eq 0 ]; then
    check_ref CardScripts "$SCRIPT_DIR" "$SCRIPTS_REF"
    log "scripts already in place (skip; --force to refresh)"
else
    [ -e "$SCRIPT_DIR" ] && rm -rf "$SCRIPT_DIR"
    log "fetching CardScripts @ ${SCRIPTS_REF:0:8} (shallow, by SHA)..."
    mkdir -p "$SCRIPT_DIR"
    ( cd "$SCRIPT_DIR" \
        && git -c core.filemode=false init --quiet \
        && git -c core.filemode=false remote add origin "$SCRIPTS_REPO" \
        && git -c core.filemode=false fetch --depth 1 --quiet origin "$SCRIPTS_REF" \
        && git -c core.filemode=false checkout --quiet FETCH_HEAD )
fi

# --- 5. Puzzles: clone ProjectIgnis/Puzzles as the upstream source the
#        full benchmark builds from (build_benchmark.py defaults to
#        --puzzle-root vendor/puzzles).
PUZZLES_DIR="$VENDOR/puzzles"
if [ -d "$PUZZLES_DIR/.git" ] && [ "$FORCE" -eq 0 ]; then
    check_ref Puzzles "$PUZZLES_DIR" "$PUZZLES_REF"
    log "puzzles already in place (skip; --force to refresh)"
else
    [ -e "$PUZZLES_DIR" ] && rm -rf "$PUZZLES_DIR"
    log "fetching Puzzles @ ${PUZZLES_REF:0:8} (shallow, by SHA)..."
    mkdir -p "$PUZZLES_DIR"
    ( cd "$PUZZLES_DIR" \
        && git -c core.filemode=false init --quiet \
        && git -c core.filemode=false remote add origin "$PUZZLES_REPO" \
        && git -c core.filemode=false fetch --depth 1 --quiet origin "$PUZZLES_REF" \
        && git -c core.filemode=false checkout --quiet FETCH_HEAD )
fi

# --- 6. Python deps (uv if available, else pip) — installed into a venv ---
# A venv keeps deps isolated from the system Python and side-steps the
# cross-platform pain of PEP-668 "externally-managed" guards on recent
# Debian/Ubuntu (`pip install` without --break-system-packages refuses;
# `uv pip install` without --system refuses).  Both `uv` and `python -m venv`
# fall through to the same .venv path so the post-install steps + the
# runtime entry points all bind to the venv's Python uniformly.
VENV="$REPO_ROOT/.venv"
if [ "$SKIP_PIP" -eq 1 ]; then
    log "skipping Python deps (--skip-pip)"
else
    if command -v uv >/dev/null 2>&1; then
        if [ ! -f "$VENV/bin/python" ] || [ "$FORCE" -eq 1 ]; then
            log "creating .venv via uv..."
            uv venv --quiet "$VENV"
        fi
        log "installing Python deps via uv into .venv..."
        VIRTUAL_ENV="$VENV" uv pip install --quiet -r "$REPO_ROOT/requirements.txt"
    else
        log "uv not found, falling back to python -m venv + pip (consider installing uv: https://docs.astral.sh/uv/)..."
        if [ ! -f "$VENV/bin/python" ] || [ "$FORCE" -eq 1 ]; then
            "$PYTHON" -m venv "$VENV"
        fi
        "$VENV/bin/python" -m pip install --quiet --upgrade pip
        "$VENV/bin/python" -m pip install --quiet -r "$REPO_ROOT/requirements.txt"
    fi
    # Subsequent setup.sh steps + the user-facing entry points should bind
    # to the venv's Python so the deps just installed are actually visible.
    PYTHON="$VENV/bin/python"
fi

# --- 7. Build the lean dataset locally from upstream Puzzles ---
# Nothing Konami-derived ships from this repo.  build_benchmark.py
# walks vendor/puzzles/ (ProjectIgnis/Puzzles upstream cloned in step 5)
# and produces the full 216-puzzle data/yugioh_bench.jsonl.  --lean
# omits card_details + the rendered prompt; those Konami-derived bulk
# text fields are joined back locally in step 8 from the user's
# BabelCDB clone in vendor/distribution/expansions.
LEAN_JSONL="$REPO_ROOT/data/yugioh_bench.jsonl"
VERIFIED_JSONL="$REPO_ROOT/data/yugioh_bench_verified.jsonl"
mkdir -p "$REPO_ROOT/data"
# The repo ships only the selection, data/selection/ (instance_id and
# complexity rating per row, no Konami-owned content), so the prep/batch
# harness works on a fresh checkout.  The engine replay path and the runner
# need the FULL row shape (lua_setup, card_ids, game_state, gold_solution,
# ...), built here into data/, which git ignores.  A checkout from before the
# selection moved may still hold the stripped form at data/yugioh_bench.jsonl:
# detect it by sampling the first row for `lua_setup`, and rebuild.
NEED_REBUILD=0
if [ ! -f "$LEAN_JSONL" ]; then
    NEED_REBUILD=1
elif [ "$FORCE" -eq 1 ]; then
    NEED_REBUILD=1
elif ! "$PYTHON" -c "import json,sys; d=json.loads(open(sys.argv[1]).readline()); sys.exit(0 if 'lua_setup' in d else 1)" "$LEAN_JSONL" 2>/dev/null; then
    log "existing lean dataset is the stripped selection-only form (no lua_setup); rebuilding"
    NEED_REBUILD=1
fi
if [ "$NEED_REBUILD" -eq 1 ]; then
    log "building lean dataset from vendor/puzzles ($LEAN_JSONL)..."
    OW=""
    [ -f "$LEAN_JSONL" ] && OW="--overwrite"
    "$PYTHON" "$REPO_ROOT/src/dataset/build_benchmark.py" --lean $OW
else
    log "lean dataset already present: $LEAN_JSONL (skip; --force to regenerate)"
fi
if [ ! -f "$VERIFIED_JSONL" ] || [ "$LEAN_JSONL" -nt "$VERIFIED_JSONL" ] || [ "$FORCE" -eq 1 ]; then
    log "building verified subset ($VERIFIED_JSONL)..."
    "$PYTHON" "$REPO_ROOT/src/dataset/build_verified_subset.py"
else
    log "verified subset already present: $VERIFIED_JSONL (skip; --force to regenerate)"
fi
# The build must reproduce the shipped selection exactly: the same puzzles, in
# the same order, each script byte for byte (script_sha256), with the same
# complexity ratings, and the same verified subset.  A different upstream (a
# pin moved, a vendor tree from another checkout, a script edited in place)
# shows here rather than as a different benchmark.
log "checking the build against the shipped selection (data/selection/)..."
"$PYTHON" - "$LEAN_JSONL" "$REPO_ROOT/data/selection/yugioh_bench.jsonl" \
    "$VERIFIED_JSONL" "$REPO_ROOT/data/selection/yugioh_bench_verified.jsonl" <<'PY' \
    || die "the built dataset does not match data/selection/ (see above); is vendor/ at the pinned refs?"
import json, sys

TOP = ("instance_id", "script_sha256")

def rows(path, fields):
    out = []
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            out.append(tuple(d.get(f) if f in TOP else (d.get("metadata") or {}).get(f) for f in fields))
    return out

ok = True
for built, shipped, fields in ((sys.argv[1], sys.argv[2], ("instance_id", "script_sha256", "complexity")),
                               (sys.argv[3], sys.argv[4], ("instance_id",))):
    a, b = rows(built, fields), rows(shipped, fields)
    if a != b:
        ok = False
        missing = sorted(set(x[0] for x in b) - set(x[0] for x in a))
        extra = sorted(set(x[0] for x in a) - set(x[0] for x in b))
        changed = sorted(x[0] for x, y in zip(a, b) if x[0] == y[0] and x != y)
        print(f"  {built}: {len(a)} rows against {len(b)} shipped; missing {missing[:5]}, extra {extra[:5]}, "
              f"changed {changed[:5]}", file=sys.stderr)
sys.exit(0 if ok else 1)
PY

# --- 8. Reconstitute the Konami-derived bulk text fields ---
# src/dataset/enrich.py joins card_details + the rendered prompt back
# in from the user's local BabelCDB clone (vendor/distribution/expansions).
# The runner prefers data/yugioh_bench.enriched.jsonl when it exists.
ENRICHED_JSONL="$REPO_ROOT/data/yugioh_bench.enriched.jsonl"
if [ -f "$LEAN_JSONL" ]; then
    if [ ! -f "$ENRICHED_JSONL" ] || [ "$LEAN_JSONL" -nt "$ENRICHED_JSONL" ] || [ "$FORCE" -eq 1 ]; then
        log "enriching dataset from local BabelCDB ($LEAN_JSONL -> $ENRICHED_JSONL)..."
        "$PYTHON" "$REPO_ROOT/src/dataset/enrich.py" \
            --input "$LEAN_JSONL" --output "$ENRICHED_JSONL"
    else
        log "enriched dataset already present: $ENRICHED_JSONL (skip; --force to regenerate)"
    fi
else
    log "no lean dataset at $LEAN_JSONL; skip enrichment"
fi

# --- 9. Verify via offline replay (no API key needed) ---
if [ "$NO_VERIFY" -eq 1 ]; then
    log "skipping verification (--no-verify)"
else
    log "verifying harness end-to-end via engine.replay (replay, no API)..."
    cd "$REPO_ROOT"
    if ! "$PYTHON" src/engine/replay.py \
            --solutions solutions \
            --only yugioh_puzzle_42ffb7a8 ; then
        die "verification failed — engine wiring problem.  Re-run with --no-verify to skip and investigate manually."
    fi
fi

log "DONE"
cat <<EOF

vendor/ artifacts:
  $DYLIB_OUT
  $DB_DIR/cards.cdb
  $SCRIPT_DIR/
  $PUZZLES_DIR/

data/ artifacts (gitignored, locally built):
  $LEAN_JSONL
  $VERIFIED_JSONL
  $ENRICHED_JSONL

Next:
  export DEEPSEEK_API_KEY=...   (or ANTHROPIC_API_KEY / OPENAI_API_KEY)
  python api-eval/runner.py --provider deepseek --model deepseek-v4-pro --offset 0 --limit 5

EOF
