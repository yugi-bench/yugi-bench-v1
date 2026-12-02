#!/usr/bin/env python3
"""Score pass@k across repeated sweeps of the benchmark.

One sweep gives one sample per puzzle, so the headline win rate it
produces is pass@1 measured once.  Point this at N sweeps of the same
model and it reports what repetition buys: the spread of pass@1 across
sweeps, and how much of the benchmark falls to at least one of k
attempts.

    ./agent-mcp-eval/pass-at-k.py \\
        --tree ~/yugi-bench-results/codex \\
        --tree ~/yugi-bench-results-run2/codex

A "tree" is a directory of per-puzzle ``<puzzle_id>.jsonl`` logs — the
durable record a sweep writes under ``<results-root>/<agent>/``.  The
api-eval surface writes the same shape under ``runs/<run-name>/``, so
api and MCP-agent sweeps of one model can be mixed if that is what you
sampled.

Two statistics, reported separately because they answer different
questions and have different coverage requirements:

  union@n     of the n sweeps supplied, the fraction of puzzles won by
              AT LEAST ONE.  Exact, always defined, and unaffected by
              which puzzles a later sweep chose to re-attempt: a puzzle
              already won in sweep 1 is in the union whatever sweep 2
              does with it.  That last property is what makes the cheap
              route valid — to measure pass@2 you only need a second
              attempt at the puzzles sweep 1 did NOT win (see
              --emit-todo), not a second full sweep.

  pass@k      the unbiased estimator of Chen et al. 2021 (Codex,
              arXiv 2107.03374 §2.1), 1 - C(n-c, k)/C(n, k), averaged
              over puzzles.  Needs n >= k INDEPENDENT samples of every
              puzzle it covers, so it is reported only over the puzzles
              that have them, with that coverage stated.  A partial
              re-sweep therefore yields union@2 over the whole benchmark
              but pass@2 over only the re-attempted part.

At n = k with full coverage the two coincide, which is the case worth
quoting in a paper.

A puzzle counts as WON on the same criterion as every published number
for this benchmark: the engine's own outcome record reaching a real
game_over in the player's favour (``game_over == true, winner == 0``).
Losses, context exhaustion, budget exhaustion and harness failures are
all not-won; the breakdown is reported so an infra-heavy sweep is
visible rather than silently deflating the estimate.  As a check on that
record the trace is independently re-derived from its engine events
where api-eval/aggregate.py is importable.  That re-derivation can
disagree in two quite different ways and they are reported separately: a
CONTRADICTION (the event stream witnesses the duel ending and disagrees
about who won) is worth attention; an UNWITNESSED win (the engine
recorded a terminal the trace never shows, because the transition that
finished the duel resolved after the last logged interaction) is not a
scoring question — the engine's state is the authority on the result.

Denominator is the benchmark, not what a sweep happened to cover: every
puzzle in ``data/yugioh_bench.jsonl`` is in it, and puzzles missing from
a tree are reported as missing samples.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Per-puzzle log name, plus the aborted-attempt variants the harness parks
# alongside it (``<id>.partial-<ts>.jsonl`` / ``.corrupt-<ts>``).  Only the
# canonical name is a sample; the variants are superseded débris.
LOG_RE = re.compile(r"^(yugioh_puzzle_[0-9a-f]+)(\.(?:partial|corrupt)-[0-9T]+)?\.jsonl$")


@dataclass
class Attempt:
    """One sweep's sample of one puzzle."""

    puzzle_id: str
    won: bool
    termination: str | None
    game_over: bool | None
    winner: int | None
    derived_status: str | None = None  # independent re-derivation, when available


@dataclass
class Tree:
    path: Path
    label: str
    attempts: dict[str, Attempt] = field(default_factory=dict)
    stamp: dict | None = None
    no_outcome: list[str] = field(default_factory=list)  # interrupted, not a sample
    off_dataset: list[str] = field(default_factory=list)


def _last_outcome(path: Path) -> dict | None:
    outcome = None
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue  # truncated tail on a killed run
                if d.get("type") == "outcome":
                    outcome = d
    except Exception:
        return None
    return outcome


def load_tree(path: Path, canon: set[str], label: str | None = None) -> Tree:
    if not path.is_dir():
        raise SystemExit(f"[pass-at-k] not a directory: {path}")
    stamp_path = path / "_RUN.json"
    stamp = None
    if stamp_path.is_file():
        try:
            stamp = json.loads(stamp_path.read_text())
        except Exception:
            stamp = None
    if label is None:
        label = (stamp or {}).get("run_label") or path.parent.name or path.name
    tree = Tree(path=path, label=label, stamp=stamp)

    for f in sorted(path.glob("*.jsonl")):
        m = LOG_RE.match(f.name)
        if not m:
            continue
        if m.group(2):
            continue  # aborted partial: superseded by the canonical log
        pid = m.group(1)
        if pid not in canon:
            tree.off_dataset.append(pid)
            continue
        outcome = _last_outcome(f)
        if outcome is None:
            # Started but never terminated — not a sample.  Counting it as
            # not-won would deflate the estimate with a harness artefact.
            tree.no_outcome.append(pid)
            continue
        tree.attempts[pid] = Attempt(
            puzzle_id=pid,
            won=bool(outcome.get("game_over")) and outcome.get("winner") == 0,
            termination=outcome.get("termination"),
            game_over=outcome.get("game_over"),
            winner=outcome.get("winner"),
        )
    return tree


# api-eval/aggregate.py statuses that mean "the event stream witnessed the
# duel actually ending".  The rest (stopped / crashed / exhausted /
# no_outcome) mean it ran out of trace before any terminal signal.
_WITNESSED_TERMINAL = frozenset({"win", "loss"})


def cross_check(tree: Tree, dataset: Path) -> dict[str, list[str]]:
    """Re-derive each attempt from its engine events and compare against the
    recorded outcome.

    Uses api-eval/aggregate.py, which reconstructs status from MSG_WIN
    events rather than trusting the outcome row.  Its taxonomy is the api
    surface's, so only the win/not-win axis is compared.  Two very
    different things fall out, and collapsing them into one "disagreement"
    count cries wolf:

      contradiction  the event stream witnessed the duel ending, and
                     disagrees about who won.  This is the case
                     aggregate.py's don't-trust-the-outcome-row design
                     exists to catch, and it is always worth attention.

      unwitnessed    the engine recorded a terminal the event stream never
                     shows.  The trace ends a decision short of the end —
                     the agent's last action left the engine on a pending
                     prompt, and the transition that finished the duel was
                     resolved after the last logged interaction.  The
                     engine's own state is the authority on the result, so
                     these ARE wins; what is missing is the witness, not
                     the win.

    Returns both lists keyed by kind ({} when aggregate.py can't be
    imported — the check stays optional rather than a hard dependency of
    scoring)."""
    empty: dict[str, list[str]] = {"contradiction": [], "unwitnessed": []}
    try:
        sys.path.insert(0, str(REPO_ROOT / "api-eval"))
        sys.path.insert(0, str(REPO_ROOT / "src"))
        import aggregate as agg
    except Exception:
        return empty
    try:
        md = agg.load_dataset_metadata(dataset)
        outcomes = agg.collect_outcomes([tree.path], md)
    except Exception:
        return empty
    out: dict[str, list[str]] = {"contradiction": [], "unwitnessed": []}
    for o in outcomes:
        a = tree.attempts.get(o.instance_id)
        if a is None:
            continue
        a.derived_status = o.status
        if (o.status == "win") == a.won:
            continue
        kind = "contradiction" if o.status in _WITNESSED_TERMINAL else "unwitnessed"
        out[kind].append(o.instance_id)
    return {k: sorted(v) for k, v in out.items()}


def _pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one puzzle with c wins in n samples (Chen et
    al. 2021 §2.1): the probability that a random k-subset of the n
    samples contains at least one win."""
    if k > n:
        raise ValueError(f"pass@{k} needs n >= {k} samples, got {n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def build_report(trees: list[Tree], canon: set[str], k_max: int | None) -> dict:
    canon_sorted = sorted(canon)
    n_trees = len(trees)

    per_puzzle = {}
    for pid in canon_sorted:
        samples = [t.attempts[pid] for t in trees if pid in t.attempts]
        per_puzzle[pid] = {
            "n": len(samples),
            "c": sum(1 for a in samples if a.won),
            "by_tree": {
                t.label: (
                    "win"
                    if pid in t.attempts and t.attempts[pid].won
                    else ("not-won" if pid in t.attempts else "-")
                )
                for t in trees
            },
        }

    # --- per-sweep pass@1 -------------------------------------------------
    per_tree = []
    for t in trees:
        wins = sum(1 for a in t.attempts.values() if a.won)
        per_tree.append(
            {
                "label": t.label,
                "path": str(t.path),
                "n_attempted": len(t.attempts),
                "wins": wins,
                "pass_at_1": wins / len(canon) if canon else 0.0,
                "pass_at_1_over_attempted": wins / len(t.attempts) if t.attempts else 0.0,
                "terminations": dict(Counter(a.termination for a in t.attempts.values())),
                "missing": len(canon) - len(t.attempts),
                "no_outcome": sorted(t.no_outcome),
                "off_dataset": sorted(set(t.off_dataset)),
                "stamp": t.stamp,
            }
        )

    full = [r for r in per_tree if r["missing"] == 0]
    p1 = [r["pass_at_1"] for r in full]

    # --- union@n ----------------------------------------------------------
    union_ids = sorted(pid for pid, v in per_puzzle.items() if v["c"] > 0)
    never_sampled = sorted(pid for pid, v in per_puzzle.items() if v["n"] == 0)

    # --- unbiased pass@k --------------------------------------------------
    max_k = k_max or max((v["n"] for v in per_puzzle.values()), default=0)
    pass_k = []
    for k in range(1, max_k + 1):
        eligible = [v for v in per_puzzle.values() if v["n"] >= k]
        if not eligible:
            continue
        vals = [_pass_at_k(v["n"], v["c"], k) for v in eligible]
        pass_k.append(
            {
                "k": k,
                "estimate": sum(vals) / len(eligible),
                "n_puzzles_covered": len(eligible),
                "coverage_complete": len(eligible) == len(canon),
            }
        )

    sampled_ns = {v["n"] for v in per_puzzle.values() if v["n"] > 0}

    return {
        "n_benchmark": len(canon),
        "n_sweeps": n_trees,
        "uneven_sampling": len(sampled_ns) > 1,
        "per_sweep": per_tree,
        "pass_at_1_mean": statistics.mean(p1) if p1 else None,
        "pass_at_1_sd": statistics.stdev(p1) if len(p1) > 1 else None,
        "pass_at_1_full_coverage_sweeps": len(full),
        "union": {
            "k": n_trees,
            "wins": len(union_ids),
            "rate": len(union_ids) / len(canon) if canon else 0.0,
            "ids": union_ids,
        },
        "pass_at_k": pass_k,
        "never_sampled": never_sampled,
        "not_won_by_any": sorted(
            pid for pid, v in per_puzzle.items() if v["c"] == 0 and v["n"] > 0
        ),
        "per_puzzle": per_puzzle,
    }


def _flip_table(report: dict, trees: list[Tree]) -> list[str]:
    """Two-sweep agreement table — where the extra sample actually moved."""
    if len(trees) != 2:
        return []
    a, b = trees[0].label, trees[1].label
    cells: Counter = Counter()
    for v in report["per_puzzle"].values():
        cells[(v["by_tree"][a], v["by_tree"][b])] += 1
    rows = [
        "",
        f"agreement ({a} x {b})",
        f"  {'both won':22s} {cells[('win', 'win')]:4d}",
        f"  {'only ' + a:22s} {cells[('win', 'not-won')]:4d}",
        f"  {'only ' + b:22s} {cells[('not-won', 'win')]:4d}",
        f"  {'neither':22s} {cells[('not-won', 'not-won')]:4d}",
    ]
    unsampled = sum(n for (x, y), n in cells.items() if "-" in (x, y))
    if unsampled:
        rows.append(f"  {'not sampled by both':22s} {unsampled:4d}")
        rows.append(
            f"    (of which {cells[('win', '-')]} already won by {a} — union@2 is "
            f"exact regardless, pass@2 is not defined over them)"
        )
    return rows


def render_text(report: dict, trees: list[Tree], disagreements: dict[str, list[str]]) -> str:
    n_bench = report["n_benchmark"]
    out: list[str] = [
        f"yugi-bench pass@k  ({report['n_sweeps']} sweep(s), benchmark n={n_bench})",
        "",
        f"  {'sweep':22s} {'attempted':>9s} {'wins':>6s} {'pass@1':>8s}",
        f"  {'-' * 22} {'-' * 9} {'-' * 6} {'-' * 8}",
    ]
    for r in report["per_sweep"]:
        flag = "" if r["missing"] == 0 else f"  (!{r['missing']} missing)"
        out.append(
            f"  {r['label'][:22]:22s} {r['n_attempted']:9d} {r['wins']:6d} "
            f"{r['pass_at_1'] * 100:7.1f}%{flag}"
        )
    if report["pass_at_1_mean"] is not None:
        sd = report["pass_at_1_sd"]
        n_full = report["pass_at_1_full_coverage_sweeps"]
        sd_s = f", sd {sd * 100:.1f} pp" if sd else ""
        out.append(
            f"\n  pass@1 mean {report['pass_at_1_mean'] * 100:.1f}% "
            f"(over the {n_full} sweep(s) covering the whole benchmark{sd_s})"
        )

    u = report["union"]
    out += [
        "",
        f"  union@{u['k']}      {u['wins']}/{n_bench} = {u['rate'] * 100:.1f}%"
        "   (won by at least one sweep; exact)",
    ]
    for pk in report["pass_at_k"]:
        cov = (
            "full benchmark"
            if pk["coverage_complete"]
            else f"only {pk['n_puzzles_covered']}/{n_bench} puzzles have >={pk['k']} samples"
        )
        out.append(f"  pass@{pk['k']} pooled  {pk['estimate'] * 100:.1f}%   ({cov})")
    if report["uneven_sampling"]:
        out.append(
            "    (pooled = the per-puzzle unbiased estimator averaged over covered "
            "puzzles.  Samples per puzzle are UNEVEN here, so pooled pass@1 weights\n"
            "     puzzles differently from a single sweep's pass@1 — the two are not "
            "the same quantity and should not be quoted against each other.)"
        )

    out += _flip_table(report, trees)

    if report["never_sampled"]:
        out += [
            "",
            f"  !! {len(report['never_sampled'])} puzzle(s) sampled by NO sweep — "
            f"they count as not-won in every rate above",
        ]
    for r in report["per_sweep"]:
        if r["no_outcome"]:
            out.append(
                f"  !! {r['label']}: {len(r['no_outcome'])} log(s) with no outcome event "
                f"(interrupted; excluded as samples, still counted in the denominator)"
            )
    for label, kinds in disagreements.items():
        for pid in kinds.get("contradiction", []):
            out.append(
                f"  !! {label}: {pid} — the event stream witnesses the duel ending and "
                f"disagrees with the recorded outcome about who won"
            )
        unwit = kinds.get("unwitnessed", [])
        if unwit:
            out.append(
                f"  note {label}: {len(unwit)} engine-recorded win(s) the event stream "
                f"never witnesses (trace ends a decision short of the terminal): "
                f"{', '.join(unwit)}"
            )

    out += ["", "  termination breakdown"]
    for r in report["per_sweep"]:
        terms = ", ".join(f"{k}={v}" for k, v in sorted(r["terminations"].items()))
        out.append(f"    {r['label'][:22]:22s} {terms}")
    return "\n".join(out) + "\n"


def render_md(report: dict, trees: list[Tree]) -> str:
    n = report["n_benchmark"]
    lines = [
        "# yugi-bench pass@k",
        "",
        f"Benchmark n = {n}; sweeps = {report['n_sweeps']}.",
        "",
        "| sweep | attempted | wins | pass@1 |",
        "|---|---:|---:|---:|",
    ]
    for r in report["per_sweep"]:
        lines.append(
            f"| `{r['label']}` | {r['n_attempted']} | {r['wins']} | {r['pass_at_1'] * 100:.1f}% |"
        )
    u = report["union"]
    lines += [
        "",
        f"- **union@{u['k']} = {u['wins']}/{n} = {u['rate'] * 100:.1f}%** "
        "(won by at least one sweep; exact)",
    ]
    if report["pass_at_1_mean"] is not None:
        sd = report["pass_at_1_sd"]
        lines.append(
            f"- pass@1 mean = {report['pass_at_1_mean'] * 100:.1f}% over the "
            f"{report['pass_at_1_full_coverage_sweeps']} complete sweep(s)"
            + (f" (sd {sd * 100:.1f} pp)" if sd else "")
        )
    for pk in report["pass_at_k"]:
        cov = (
            "full benchmark"
            if pk["coverage_complete"]
            else f"{pk['n_puzzles_covered']}/{n} puzzles"
        )
        lines.append(f"- pass@{pk['k']} pooled = {pk['estimate'] * 100:.1f}% ({cov})")
    if report["uneven_sampling"]:
        lines.append(
            "- Samples per puzzle are uneven, so the pooled estimator weights puzzles "
            "differently from a single sweep's pass@1."
        )
    lines += [
        "",
        "## Per puzzle",
        "",
        "| puzzle | n | wins | " + " | ".join(t.label for t in trees) + " |",
    ]
    lines.append("|---|---:|---:|" + "---|" * len(trees))
    for pid in sorted(report["per_puzzle"]):
        v = report["per_puzzle"][pid]
        cells = " | ".join(v["by_tree"][t.label] for t in trees)
        lines.append(f"| `{pid}` | {v['n']} | {v['c']} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pass-at-k",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example — score two sweeps and write the ids a third would have to "
            "cover to move the number:\n"
            "  ./agent-mcp-eval/pass-at-k.py \\\n"
            "      --tree ~/yugi-bench-results/codex \\\n"
            "      --tree ~/yugi-bench-results-run2/codex \\\n"
            "      --emit-todo ~/run3-todo.txt --md ~/passatk.md"
        ),
    )
    ap.add_argument(
        "--tree",
        action="append",
        required=True,
        metavar="PATH",
        help=(
            "A sweep's results directory (of <puzzle_id>.jsonl logs), e.g. "
            "~/yugi-bench-results-run2/codex.  Repeat once per sweep."
        ),
    )
    ap.add_argument(
        "--label",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "Display name per --tree, in the same order.  Defaults to the "
            "tree's _RUN.json run_label, else its parent directory name."
        ),
    )
    ap.add_argument(
        "--dataset",
        default=str(
            REPO_ROOT / "data" / "yugioh_bench.jsonl"
            if (REPO_ROOT / "data" / "yugioh_bench.jsonl").exists()
            else REPO_ROOT / "data" / "selection" / "yugioh_bench.jsonl"
        ),
        help="Benchmark jsonl defining the denominator (default: data/yugioh_bench.jsonl).",
    )
    ap.add_argument(
        "--k",
        type=int,
        default=None,
        help="Highest k to report (default: the most samples any puzzle has).",
    )
    ap.add_argument(
        "--emit-todo",
        metavar="PATH",
        default=None,
        help=(
            "Write the puzzle ids NOT won by any supplied sweep, as a list@ file "
            "for run-sweep.sh --strategy.  These are the only puzzles a further "
            "sweep can change union@k on, so re-attempting just these measures "
            "the next union exactly at a fraction of the cost."
        ),
    )
    ap.add_argument("--json", metavar="PATH", default=None, help="Write the full report as JSON.")
    ap.add_argument("--md", metavar="PATH", default=None, help="Write a Markdown report.")
    ap.add_argument(
        "--no-cross-check",
        action="store_true",
        help="Skip re-deriving each attempt from its engine events.",
    )
    args = ap.parse_args(argv)

    dataset = Path(args.dataset).expanduser()
    if not dataset.is_file():
        print(f"[pass-at-k] dataset not found: {dataset}", file=sys.stderr)
        return 2
    canon = {json.loads(ln)["instance_id"] for ln in dataset.open() if ln.strip()}

    labels = args.label or []
    if labels and len(labels) != len(args.tree):
        print(
            f"[pass-at-k] {len(labels)} --label(s) for {len(args.tree)} --tree(s)",
            file=sys.stderr,
        )
        return 2

    trees: list[Tree] = []
    for i, t in enumerate(args.tree):
        trees.append(
            load_tree(Path(t).expanduser().resolve(), canon, labels[i] if labels else None)
        )
    seen: Counter = Counter(t.label for t in trees)
    for t in trees:
        if seen[t.label] > 1:  # keep every column addressable
            t.label = f"{t.label}#{trees.index(t) + 1}"

    disagreements: dict[str, dict[str, list[str]]] = {}
    if not args.no_cross_check:
        for t in trees:
            disagreements[t.label] = cross_check(t, dataset)

    report = build_report(trees, canon, args.k)
    report["disagreements"] = disagreements
    print(render_text(report, trees, disagreements), end="")

    if args.emit_todo:
        todo = Path(args.emit_todo).expanduser()
        ids = report["not_won_by_any"] + report["never_sampled"]
        todo.write_text(
            "# Puzzles not won by any sweep supplied to pass-at-k.py.\n"
            "# A further sweep can only change union@k on these, so:\n"
            "#   bash agent-mcp-eval/codex/run-sweep.sh --run-label <next> \\\n"
            f"#       --strategy list@{todo}\n"
            f"# {len(ids)} id(s).\n" + "\n".join(sorted(ids)) + "\n"
        )
        print(f"  wrote {todo} ({len(ids)} ids)")
    if args.json:
        p = Path(args.json).expanduser()
        p.write_text(json.dumps(report, indent=2, default=str))
        print(f"  wrote {p}")
    if args.md:
        p = Path(args.md).expanduser()
        p.write_text(render_md(report, trees))
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
