# Codex CLI variant

Use the OpenAI Codex CLI as if it were the API — same one-shot puzzle-
play behaviour as the API-driven runner under api-eval/, but billed
against your ChatGPT Pro/Plus OAuth window instead of API tokens.

## Files in this directory

- **`prep-session.sh`** — generates one isolated workspace under
  `~/yugi-bench-runs/codex/<puzzle_id>/` (stable hierarchical path; no
  timestamp; idempotent skip unless `--overwrite`). Writes the SHARED
  lockdown `config.toml` once into `~/yugi-bench-runs/codex/.codex/` and
  generates a per-workspace `mcp-config.sh` carrying the per-puzzle MCP
  `-c` overrides. Per-puzzle results land separately under
  `~/yugi-bench-results/codex/<puzzle_id>.jsonl`. Invoked by the
  top-level `./agent-mcp-eval/codex/prep-batch.sh`.
- **`exec-launcher.sh`** — copied into each workspace as
  `run-codex-exec.sh`. Sources the workspace's `mcp-config.sh` to pick
  up the per-puzzle `-c` overrides, then `codex exec --cd <ws>
  --skip-git-repo-check --sandbox workspace-write --ephemeral --json
  "${MCP_CFG_ARGS[@]}" "<prompt>"`.
- **`restrictions.toml.template`** — the static lockdown profile,
  written verbatim (with the `__WORKSPACE__/results` substitution) into
  the SHARED `.codex/config.toml`. Mcp-server entries deliberately
  absent — those come per-invocation from each workspace's
  `mcp-config.sh`. **User-editable** — flip toggles here to relax the
  lockdown across all subsequent workspaces in this sweep.

## Workspace layout

Parallel to claude's `.claude → shared` pattern: every per-puzzle
workspace's `.codex/` is a symlink to the SHARED config dir, so the
lockdown lives in exactly one file across the whole sweep. The
per-puzzle MCP server (which has to vary by `--puzzle <id>` in its
docker args) layers on top via codex `-c` overrides that
`run-codex-exec.sh` reads from a small per-workspace `mcp-config.sh`.

```
~/yugi-bench-runs/codex/
├── .codex/                              (SHARED agent-config dir)
│   ├── config.toml                      (the static lockdown — written
│   │                                     once per sweep; identical
│   │                                     across all puzzles; atomic
│   │                                     write-rename so concurrent
│   │                                     preps can't see partial state)
│   └── auth.json                        (symlink → ~/.codex/auth.json;
│                                         pre-created by run-batch's
│                                         setup_shared_dir before
│                                         workers spawn — avoids the ln
│                                         race under --concurrency)
└── <puzzle_id>/                          (workspace — scratch)
    ├── AGENTS.md                         (codex auto-discovers from cwd)
    ├── .codex → ../.codex                 (SYMLINK to shared dir above)
    ├── mcp-config.sh                     (per-puzzle MCP -c overrides;
                                            sourced by run-codex-exec.sh —
                                            defines MCP_CFG_ARGS array)
    ├── metadata.json                     (puzzle_id, image, flags,
                                            agent="codex")
    └── run-codex-exec.sh                 (auto-driven launcher)

~/yugi-bench-results/codex/<puzzle_id>.jsonl  (durable canonical log;
                                                bind-mounted into the
                                                MCP container as
                                                /work/results/<id>.jsonl;
                                                multiple concurrent
                                                puzzle containers write
                                                distinct filenames into
                                                the same dir — no
                                                conflict)
```

## Two equivalent flows

Both produce an `outcome` event in `results/<id>.jsonl`. Use whichever
fits your situation; mix-and-match is safe (see top-level README on
idempotency).

**Manual paste flow:**

```bash
cd ~/yugi-bench-runs/codex/<puzzle_id>/
. ./mcp-config.sh                                # sources MCP_CFG_ARGS
CODEX_HOME=$PWD/.codex codex "${MCP_CFG_ARGS[@]}" # opens TUI with the
                                                  # per-puzzle MCP server
                                                  # pinned via -c overrides
# type: start
# (close session when _outcome lands)
```

`.codex` is a symlink to the shared `~/yugi-bench-runs/codex/.codex/`
dir (where `config.toml` + `auth.json` live), so `CODEX_HOME=$PWD/.codex`
resolves correctly via the symlink. The `-c` overrides from
`mcp-config.sh` layer the puzzle-pinned MCP server on top.

**Auto-driven flow (single workspace):**

```bash
bash ~/yugi-bench-runs/codex/<puzzle_id>/run-codex-exec.sh
```

**Auto-driven flow (whole queue):**

```bash
./agent-mcp-eval/codex/run-batch.py
```

**One-command sweep (`run-sweep.sh`)** wraps that with the conservative
quota gates and copies results into the shared folder as they land:

```bash
bash agent-mcp-eval/codex/run-sweep.sh                    # gpt-5.5, full 216
bash agent-mcp-eval/codex/run-sweep.sh --limit 1          # smoke one puzzle
bash agent-mcp-eval/codex/run-sweep.sh --run-label run2   # a second sample
```

`--run-label` puts the workspaces, the results tree and the share
destination under that label and stamps the results tree, so repeat
sweeps stay independent samples rather than one resumed sweep. See the
pass@k section of the parent README.

## Authentication

`run-batch` refuses to start a sweep it cannot quota-gate, and its probe
collapses every failure into one silent `None` — missing auth file,
unexpected auth shape, expired token, moved endpoint, changed response
shape. When it won't start, or you just want to see what the provider is
currently reporting:

```bash
python3 agent-mcp-eval/codex/check-usage.py
```

It walks the same path and names the failing step, prints the rate-limit
block verbatim, and shows which windows will actually gate this run.
Credentials are redacted, so the output is safe to paste.

### ChatGPT OAuth (preferred — same as Claude Pro/Max billing model)

```bash
codex login                          # browser-based OAuth, one-time
```

Writes `~/.codex/auth.json`. Each workspace's `.codex/auth.json` is a
symlink to that global file, so all workspaces share one login. Token
refresh during a benchmark batch: codex refreshes via in-place writes
most of the time (follows the symlink and updates the global). If a
refresh happens via temp+rename instead, that one workspace ends up
with its own divergent auth.json — still works for the rest of the
token's lifetime.

### OPENAI_API_KEY fallback

```bash
export OPENAI_API_KEY="sk-..."
```

Skip `codex login` and codex picks up the env var as the auth source.
Caveat: if a stale `auth.json` got symlinked from a prior run, it
shadows the env var per
[openai/codex#3286](https://github.com/openai/codex/issues/3286).
Delete the workspace's `.codex/auth.json` if you switch from OAuth
to key-based mid-batch.

## The lockdown profile

`restrictions.toml.template` enforces "codex behaves like an API call,
not an agent" — disabling everything codex ships with except the
yugi-bench MCP tool surface. Specifically:

- **Top-level scalars**: `sandbox_mode = "workspace-write"`,
  `default_permissions = "cwd-only"`, `approval_policy = "never"`,
  `model_reasoning_effort = "xhigh"`, `web_search = "disabled"`,
  `model_auto_compact_token_limit = 999999999` (effectively disable
  auto-compaction so game-state turns aren't summarised mid-puzzle),
  `analytics.enabled = false`, `feedback.enabled = false`,
  `check_for_update_on_startup = false`, `disable_paste_burst = true`,
  `history.persistence = "none"`.
- **`[sandbox_workspace_write]`**: `network_access = false`, only the
  workspace's `results/` directory writable.
- **`[permissions.cwd-only]`**: filesystem read-only on cwd, network
  off (extra layer beyond the sandbox).
- **`[features]`**: 12 toggles all `false` (`apps`, `codex_hooks`,
  `fast_mode`, `memories`, `multi_agent`, `personality`,
  `prevent_idle_sleep`, `shell_snapshot`, `shell_tool`,
  `skill_mcp_dependency_install`, `undo`, `unified_exec`).
- **`[tools]`**: `view_image = false`, `web_search = false`.
- **`[apps._default]`**: all 3 toggles `false`.
- **`[memories]`**: `use_memories / generate_memories = false`.

Plus, layered on top per-invocation via codex's `-c key=json-value`
flag (precedence: CLI overrides > profile > project > user > defaults),
sourced from each workspace's `mcp-config.sh`:

- **`mcp_servers.yugi-bench.command = "docker"`** + **`.args = [...]`**
  — the pinned per-puzzle `docker run` invocation, including
  `--puzzle <id>` and the `-v <results-dir>:/work/results` bind-mount.
- **`mcp_servers.yugi-bench.startup_timeout_sec = 120`**.
- **`mcp_servers.yugi-bench.default_tools_approval_mode = "approve"`** —
  applies to every entry in `enabled_tools` automatically, so no
  per-tool override blocks are needed.
- **`mcp_servers.yugi-bench.enabled_tools = [...25 names...]`**.

The old per-puzzle `[projects."<workspace>"] trust_level = "trusted"`
block is gone — `codex exec --skip-git-repo-check` (in
`exec-launcher.sh`) bypasses the trust prompt entirely, so the project
entry was redundant defence-in-depth. Likewise the 25 explicit
`[mcp_servers.yugi-bench.tools.X] approval_mode = "approve"` blocks
were belt-and-braces with `default_tools_approval_mode`; dropping them
shrinks per-workspace state to a single five-line `mcp-config.sh`.

## Relaxing the lockdown

Edit `restrictions.toml.template`. Big-impact knobs:

| Toggle | Effect when relaxed | Benchmark risk |
|---|---|---|
| top-level `web_search = "disabled"` → `"cached"` / `"live"` | agent can search the web | **HIGH** — agent could google the puzzle's solution. Dominant signal-leakage path. |
| `[features] shell_tool = false` → `true` | agent gets host shell | **HIGH** — full read of your filesystem incl. `solutions/` and any local card-database notes |
| `[features] unified_exec = false` → `true` | same as above (PTY exec) | **HIGH** |
| `[tools] view_image = false` → `true` | agent can attach screenshots | low — minor unless you paste game-board images |
| `[memories] use_memories = false` → `true` | agent reuses memory across sessions | medium — earlier puzzles' state can leak into later puzzles' context |
| `approval_policy = "never"` → `"on-request"` | agent prompts for approvals | nuisance — breaks unattended runs |
| `sandbox_mode = "workspace-write"` → `"danger-full-access"` | sandbox off | high — agent can read/write anywhere |

For a different lockdown profile per batch, point the prep at an
alternate template:

```bash
./agent-mcp-eval/codex/prep-session.sh <id> \
    --restrictions-template /path/to/your-template.toml
```

## Auto-driven flow internals

`exec-launcher.sh` (which gets copied into each workspace as
`run-codex-exec.sh`) sources the per-workspace `mcp-config.sh` for the
per-puzzle MCP `-c` overrides, then runs:

```bash
. ./mcp-config.sh                  # populates MCP_CFG_ARGS=(-c ... -c ...)
codex exec \
    --cd "$PWD" \
    --skip-git-repo-check \
    --sandbox workspace-write \
    --ephemeral \
    --json \
    "${MCP_CFG_ARGS[@]}" \
    "$PROMPT"
```

- `--cd "$PWD"` anchors cwd so AGENTS.md auto-discovery resolves.
- `--skip-git-repo-check` bypasses the workspace trust prompt
  (workspaces aren't git repos) — supersedes the old
  `[projects."<workspace>"]` trust block, which is why that block isn't
  in `config.toml` any more.
- `--sandbox workspace-write` — exec's CLI default is `read-only`, which
  overrides `config.toml`'s `sandbox_mode = "workspace-write"`, so we
  pin it on the command line. Approval policy (`never`) is honoured from
  config; we don't pass `--full-auto` because that's a paired
  sandbox+approval override we don't want propagating opaquely.
- `--ephemeral` — codex doesn't persist session rollout files (the
  canonical record is `results/<id>.jsonl` from the MCP container).
- `"${MCP_CFG_ARGS[@]}"` — the five `-c` flags from `mcp-config.sh`
  carrying the per-puzzle `mcp_servers.yugi-bench.*` block. CLI
  overrides sit at the top of codex's precedence chain (above profile,
  project, user, and built-in defaults), so they unambiguously win over
  anything in the shared `config.toml`.
- `"$PROMPT"` — the AGENTS.md doctrine + the `Begin the puzzle now by
  calling the get_briefing tool.` trigger.

Combined stdout/stderr is teed to `<workspace>/codex-exec.log` and
mirrored to the durable results tree at
`<results-root>/codex/<puzzle_id>.exec.log` by `run-batch.py` so the
audit script + post-hoc forensics don't depend on workspaces surviving
cleanup.

## Verified key references

All keys verified against the latest official docs as of May 2026:

- [Codex Configuration Reference](https://developers.openai.com/codex/config-reference)
- [Codex CLI command line options](https://developers.openai.com/codex/cli/reference)
- [Codex CLI: Non-interactive mode](https://developers.openai.com/codex/noninteractive)
- [Codex CLI: AGENTS.md guide](https://developers.openai.com/codex/guides/agents-md)
- [Codex CLI: Agent approvals & security](https://developers.openai.com/codex/agent-approvals-security)
- [Codex schema (main branch)](https://github.com/openai/codex/blob/main/codex-rs/core/config.schema.json)
