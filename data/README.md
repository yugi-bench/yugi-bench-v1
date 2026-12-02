# `data/` — the selection, and the locally built dataset

## What the repository ships: `data/selection/`

Two JSONL files with the puzzle-selection metadata that
`agent-mcp-eval/_lib/pick_puzzles.py` (through `prep-batch.sh` and
`run-batch.py --prep-on-demand`) needs to order, filter and group puzzles
for batch runs on a fresh checkout. They deliberately contain **no
Konami-owned content**: no card names, card text, game state, scripts,
gold solutions, system prompts or puzzle prose, only stable instance ids,
the SHA-256 of each puzzle's script as pinned, and a `"N/10"` complexity
rating per row.

`selection/yugioh_bench.jsonl` (216 rows, the full benchmark)

```json
{"instance_id": "<str>", "script_sha256": "<64 hex>", "metadata": {"complexity": "N/10"}}
```

The instance id hashes the script's path in the Puzzles bundle, so it
names the file, not its content; `script_sha256` pins the content.

`selection/yugioh_bench_verified.jsonl` (133 rows, the Konami-gold verified subset)

```json
{"instance_id": "<str>"}
```

The verified subset is the rows whose `metadata.has_gold_solution` is
`true`: the puzzles with a Konami-shipped gold solution we can
replay-verify.

## What `setup.sh` builds: `data/*.jsonl`

`setup.sh` builds the full rows (Lua setup, card ids, game state, gold
solutions, card details and the rendered prompt) from the pinned upstream
sources into `data/yugioh_bench.jsonl`, `data/yugioh_bench_verified.jsonl`
and `data/yugioh_bench.enriched.jsonl`. Git ignores all three. It then
checks that the build reproduces the selection: the same puzzles in the
same order, each script byte for byte, the same ratings and the same
verified subset, and stops if not. The runner, the replay and the MCP server read the built files; the
puzzle pickers read them when present and the selection otherwise.

A checkout from before the selection moved here has the stripped files
at `data/yugioh_bench*.jsonl`, tracked, and possibly overwritten by an
earlier `setup.sh`. Before pulling, run `git checkout -- data/` (the
built files are regenerated afterwards by `./setup.sh`).

## Inside the container

The MCP server's image builds its own copy of the dataset in a build
stage (`agent-mcp-eval/Dockerfile`) and loads every puzzle from it, keyed
on `--puzzle <instance_id>`; it reads nothing from this directory.
