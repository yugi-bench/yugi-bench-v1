"""Unit tests for repeat-sweep scoring and the guards around it.

Covers pass-at-k.py (the estimator, the union statistic, and the
partial-coverage property the cheap re-sweep route depends on),
_lib/run_stamp.py (the independence guard), and the two harness changes
that support them: list@FILE puzzle selection and aggregate-results.py
finding logs in the current results-tree layout.

Pure-Python; no libocgcore and no container needed.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP = REPO_ROOT / "agent-mcp-eval"

sys.path.insert(0, str(MCP / "_lib"))
import run_stamp  # noqa: E402


def _load(name: str, path: Path):
    """Import a hyphenated script (not a legal module name) by path.

    Registered in sys.modules before execution because @dataclass resolves
    its annotations through the module entry."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pak = _load("pass_at_k", MCP / "pass-at-k.py")


# ---------------------------------------------------------------------------
# Fixtures — synthetic sweeps
# ---------------------------------------------------------------------------
def _write_log(tree: Path, pid: str, won: bool) -> None:
    tree.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = [{"type": "config", "perspective": 0, "max_tool_calls": 500}]
    if won:
        rows.append(
            {
                "type": "tool_result",
                "content": json.dumps(
                    {"events": [{"msg_type": 5, "msg_name": "MSG_WIN", "winner": 0}]}
                ),
            }
        )
        rows.append({"type": "outcome", "termination": "game_over", "game_over": True, "winner": 0})
    else:
        rows.append(
            {
                "type": "outcome",
                "termination": "out_of_context",
                "game_over": False,
                "winner": None,
                "recorded_by": "run-batch",
            }
        )
    (tree / f"{pid}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


@pytest.fixture
def bench(tmp_path: Path) -> tuple[Path, list[str]]:
    """A four-puzzle benchmark jsonl."""
    ids = [f"yugioh_puzzle_{i:08x}" for i in range(1, 5)]
    ds = tmp_path / "bench.jsonl"
    ds.write_text(
        "\n".join(
            json.dumps(
                {"instance_id": i, "metadata": {"source": "Duel Links", "complexity": "1/10"}}
            )
            for i in ids
        )
        + "\n"
    )
    return ds, ids


# ---------------------------------------------------------------------------
# The estimator
# ---------------------------------------------------------------------------
def test_pass_at_k_estimator_known_values():
    # No wins in n samples -> zero for any k.
    assert pak._pass_at_k(2, 0, 1) == 0.0
    assert pak._pass_at_k(2, 0, 2) == 0.0
    # All wins -> one.
    assert pak._pass_at_k(2, 2, 1) == 1.0
    # One win in two samples: a single draw hits it half the time, two draws
    # always do.
    assert pak._pass_at_k(2, 1, 1) == pytest.approx(0.5)
    assert pak._pass_at_k(2, 1, 2) == 1.0
    # 1 - C(n-c, k)/C(n, k) at n=5, c=2, k=2  ->  1 - C(3,2)/C(5,2) = 1 - 3/10.
    assert pak._pass_at_k(5, 2, 2) == pytest.approx(0.7)


def test_pass_at_k_requires_enough_samples():
    with pytest.raises(ValueError):
        pak._pass_at_k(1, 1, 2)


# ---------------------------------------------------------------------------
# union@n and coverage
# ---------------------------------------------------------------------------
def test_two_full_sweeps(tmp_path: Path, bench):
    ds, ids = bench
    canon = set(ids)
    a, b = tmp_path / "a", tmp_path / "b"
    # sweep 1 wins p1, p2; sweep 2 wins p2, p3.
    for pid in ids:
        _write_log(a, pid, pid in (ids[0], ids[1]))
        _write_log(b, pid, pid in (ids[1], ids[2]))
    trees = [pak.load_tree(a, canon, "a"), pak.load_tree(b, canon, "b")]
    rep = pak.build_report(trees, canon, None)

    assert rep["per_sweep"][0]["wins"] == 2
    assert rep["per_sweep"][1]["wins"] == 2
    assert rep["pass_at_1_mean"] == pytest.approx(0.5)
    # Union is p1, p2, p3 = 3 of 4.
    assert rep["union"]["wins"] == 3
    assert rep["union"]["rate"] == pytest.approx(0.75)
    # With n == k and every puzzle sampled twice, pass@2 == union@2.
    pk2 = next(p for p in rep["pass_at_k"] if p["k"] == 2)
    assert pk2["coverage_complete"] is True
    assert pk2["estimate"] == pytest.approx(0.75)
    assert rep["uneven_sampling"] is False
    assert rep["not_won_by_any"] == [ids[3]]


def test_union_is_identical_when_second_sweep_covers_only_the_losses(tmp_path: Path, bench):
    """The property the cheap route rests on.

    A puzzle already won in sweep 1 is in the union whatever sweep 2 does
    with it, so re-attempting only sweep 1's losses yields exactly the
    same union@2 as a full second sweep — at a fraction of the cost.
    """
    ds, ids = bench
    canon = set(ids)
    full_a, full_b = tmp_path / "fa", tmp_path / "fb"
    part_a, part_b = tmp_path / "pa", tmp_path / "pb"

    won_1 = {ids[0], ids[1]}
    won_2 = {ids[1], ids[2]}  # re-wins p2, newly wins p3
    for pid in ids:
        _write_log(full_a, pid, pid in won_1)
        _write_log(full_b, pid, pid in won_2)
        _write_log(part_a, pid, pid in won_1)
        if pid not in won_1:  # only the losses get a second attempt
            _write_log(part_b, pid, pid in won_2)

    full = pak.build_report(
        [pak.load_tree(full_a, canon, "a"), pak.load_tree(full_b, canon, "b")], canon, None
    )
    part = pak.build_report(
        [pak.load_tree(part_a, canon, "a"), pak.load_tree(part_b, canon, "b")], canon, None
    )

    assert part["union"]["wins"] == full["union"]["wins"] == 3
    assert part["union"]["ids"] == full["union"]["ids"]
    # But the partial route cannot support the unbiased pass@2 over the
    # whole benchmark, and must say so rather than imply full coverage.
    pk2 = next(p for p in part["pass_at_k"] if p["k"] == 2)
    assert pk2["coverage_complete"] is False
    assert pk2["n_puzzles_covered"] == 2
    assert part["uneven_sampling"] is True
    # Only complete sweeps contribute to the pass@1 mean.
    assert part["pass_at_1_full_coverage_sweeps"] == 1


def test_missing_and_interrupted_logs_are_not_counted_as_losses(tmp_path: Path, bench):
    ds, ids = bench
    canon = set(ids)
    t = tmp_path / "t"
    _write_log(t, ids[0], True)
    # Started but never terminated: not a sample.
    t.mkdir(parents=True, exist_ok=True)
    (t / f"{ids[1]}.jsonl").write_text(
        json.dumps({"type": "config", "perspective": 0, "max_tool_calls": 500}) + "\n"
    )
    # An aborted partial alongside a real log must not double-count.
    (t / f"{ids[0]}.partial-20260701T101010.jsonl").write_text(
        json.dumps({"type": "outcome", "termination": "agent_disconnected", "game_over": False})
        + "\n"
    )
    tree = pak.load_tree(t, canon, "t")
    assert set(tree.attempts) == {ids[0]}
    assert tree.no_outcome == [ids[1]]

    rep = pak.build_report([tree], canon, None)
    # Denominator stays the benchmark, and the unsampled puzzles are named.
    assert rep["per_sweep"][0]["n_attempted"] == 1
    assert rep["per_sweep"][0]["pass_at_1"] == pytest.approx(0.25)
    assert set(rep["never_sampled"]) == {ids[1], ids[2], ids[3]}


def test_off_dataset_logs_are_excluded(tmp_path: Path, bench):
    """A tree may hold logs for puzzles the benchmark no longer contains
    (e9042861, the excised Puzzle Creator utility, is the real case)."""
    ds, ids = bench
    canon = set(ids)
    t = tmp_path / "t"
    for pid in ids:
        _write_log(t, pid, True)
    _write_log(t, "yugioh_puzzle_deadbeef", True)
    tree = pak.load_tree(t, canon, "t")
    assert tree.off_dataset == ["yugioh_puzzle_deadbeef"]
    rep = pak.build_report([tree], canon, None)
    assert rep["union"]["wins"] == 4  # not 5


def test_cross_check_reports_an_unwitnessed_win_as_such(tmp_path: Path, bench):
    """A win the engine recorded but the event stream never witnessed.

    Real case: `yugioh_puzzle_071229bd`, won by both MCP agents (claude by
    lp_zero, gpt-5.5 by deck_out) with no MSG_WIN anywhere in either
    trace, because the agent's last action left the engine on a pending
    prompt and the terminal resolved after the last logged interaction.
    The engine's state is the authority, so it is a win — this must not
    be reported as a contradiction.
    """
    ds, ids = bench
    canon = set(ids)
    t = tmp_path / "t"
    t.mkdir()
    (t / f"{ids[0]}.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"type": "config", "perspective": 0, "max_tool_calls": 500},
                {"type": "model_turn", "tool_calls": [{"name": "select_chain", "arguments": {}}]},
                {"type": "tool_result", "content": json.dumps({"events": []})},
                {
                    "type": "outcome",
                    "termination": "game_over",
                    "game_over": True,
                    "winner": 0,
                    "win_reason_raw": 2,
                },
            ]
        )
        + "\n"
    )
    tree = pak.load_tree(t, canon, "t")
    assert tree.attempts[ids[0]].won is True  # scoring is unchanged
    checked = pak.cross_check(tree, ds)
    assert checked["unwitnessed"] == [ids[0]]
    assert checked["contradiction"] == []


def test_cross_check_flags_a_real_contradiction(tmp_path: Path, bench):
    """The event stream witnesses the end and names the other winner —
    the case aggregate.py's don't-trust-the-outcome-row design exists for."""
    ds, ids = bench
    canon = set(ids)
    t = tmp_path / "t"
    t.mkdir()
    (t / f"{ids[0]}.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"type": "config", "perspective": 0, "max_tool_calls": 500},
                {"type": "model_turn", "tool_calls": [{"name": "select_chain", "arguments": {}}]},
                {
                    "type": "tool_result",
                    "content": json.dumps(
                        {"events": [{"msg_type": 5, "msg_name": "MSG_WIN", "winner": 1}]}
                    ),
                },
                {"type": "outcome", "termination": "game_over", "game_over": True, "winner": 0},
            ]
        )
        + "\n"
    )
    tree = pak.load_tree(t, canon, "t")
    checked = pak.cross_check(tree, ds)
    assert checked["contradiction"] == [ids[0]]
    assert checked["unwitnessed"] == []


def test_emit_todo_round_trips_into_pick_puzzles(tmp_path: Path, bench):
    """--emit-todo must produce a file the sweep can actually consume."""
    ds, ids = bench
    t = tmp_path / "t"
    for pid in ids:
        _write_log(t, pid, pid == ids[0])
    todo = tmp_path / "todo.txt"
    rc = pak.main(
        [
            "--tree",
            str(t),
            "--label",
            "run1",
            "--dataset",
            str(ds),
            "--no-cross-check",
            "--emit-todo",
            str(todo),
        ]
    )
    assert rc == 0
    proc = subprocess.run(
        [
            sys.executable,
            str(MCP / "_lib" / "pick_puzzles.py"),
            f"list@{todo}",
            "0",
            str(ds),
            str(tmp_path / "missing-verified.jsonl"),
            str(REPO_ROOT),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert sorted(proc.stdout.split()) == sorted(ids[1:])


# ---------------------------------------------------------------------------
# list@FILE selection
# ---------------------------------------------------------------------------
def _pick(strategy: str, ds: Path, tmp_path: Path):
    return subprocess.run(
        [
            sys.executable,
            str(MCP / "_lib" / "pick_puzzles.py"),
            strategy,
            "0",
            str(ds),
            str(tmp_path / "no-verified.jsonl"),
            str(REPO_ROOT),
        ],
        capture_output=True,
        text=True,
    )


def test_list_file_accepts_comments_and_both_separators(tmp_path: Path, bench):
    ds, ids = bench
    f = tmp_path / "ids.txt"
    f.write_text(f"# a comment\n\n{ids[0]}\n{ids[1]},{ids[2]}   # trailing\n")
    proc = _pick(f"list@{f}", ds, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ids[:3]


def test_list_file_rejects_unknown_id_and_missing_file(tmp_path: Path, bench):
    ds, ids = bench
    f = tmp_path / "bad.txt"
    f.write_text("yugioh_puzzle_notreal\n")
    assert _pick(f"list@{f}", ds, tmp_path).returncode == 1
    assert _pick(f"list@{tmp_path / 'nope.txt'}", ds, tmp_path).returncode == 1
    assert _pick(f"list@{tmp_path / 'empty.txt'}", ds, tmp_path).returncode == 1


def test_inline_list_still_works(tmp_path: Path, bench):
    ds, ids = bench
    proc = _pick(f"list:{ids[0]},{ids[1]}", ds, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ids[:2]


# ---------------------------------------------------------------------------
# The independence guard
# ---------------------------------------------------------------------------
def test_stamp_written_then_resume_allowed(tmp_path: Path):
    d = tmp_path / "results" / "codex"
    s = run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.5")
    assert s["run_label"] == "run2"
    assert s["model"] == "gpt-5.5"
    assert (d / run_stamp.STAMP_NAME).is_file()
    again = run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.5")
    assert again["started_at"] == s["started_at"]  # same run continuing
    assert len(again["resumed_at"]) >= 1


def test_stamp_blocks_a_different_label(tmp_path: Path):
    d = tmp_path / "results" / "codex"
    run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.5")
    with pytest.raises(run_stamp.RunStampConflict):
        run_stamp.ensure_stamp(d, "codex", "run3", "gpt-5.5")


def test_stamp_blocks_a_model_swap(tmp_path: Path):
    d = tmp_path / "results" / "codex"
    run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.5")
    with pytest.raises(run_stamp.RunStampConflict):
        run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.4")


def test_stamp_blocks_labelling_an_unstamped_tree_that_holds_outcomes(tmp_path: Path):
    d = tmp_path / "results" / "codex"
    d.mkdir(parents=True)
    (d / "yugioh_puzzle_00000001.jsonl").write_text(
        json.dumps({"type": "outcome", "game_over": True, "winner": 0}) + "\n"
    )
    with pytest.raises(run_stamp.RunStampConflict):
        run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.5")
    # Unlabelled invocations keep the historical behaviour: never blocked.
    assert run_stamp.ensure_stamp(d, "codex", "", "gpt-5.5")["run_label"] == ""


def test_stamp_allows_an_empty_unstamped_tree(tmp_path: Path):
    d = tmp_path / "results" / "codex"
    d.mkdir(parents=True)
    (d / "yugioh_puzzle_00000001.jsonl").write_text(
        json.dumps({"type": "config", "perspective": 0}) + "\n"
    )
    assert run_stamp.tree_has_outcomes(d) is False
    assert run_stamp.ensure_stamp(d, "codex", "run2", "gpt-5.5")["run_label"] == "run2"


# ---------------------------------------------------------------------------
# aggregate-results.py across both layouts
# ---------------------------------------------------------------------------
agg_results = _load("aggregate_results", MCP / "aggregate-results.py")


def test_aggregate_finds_logs_in_the_results_tree(tmp_path: Path):
    """The current layout keeps workspaces scratch and logs in the results
    tree; not following that made finished puzzles read as no_jsonl and
    land in the regenerate list."""
    ws = tmp_path / "runs" / "codex" / "yugioh_puzzle_00000001"
    ws.mkdir(parents=True)
    (ws / "metadata.json").write_text(
        json.dumps({"puzzle_id": "yugioh_puzzle_00000001", "agent": "codex"})
    )
    res = tmp_path / "results" / "codex"
    res.mkdir(parents=True)
    (res / "yugioh_puzzle_00000001.jsonl").write_text(
        json.dumps({"type": "outcome", "termination": "game_over", "game_over": True, "winner": 0})
        + "\n"
    )
    out = agg_results._aggregate(tmp_path / "runs", tmp_path / "results", None)
    assert len(out) == 1
    assert out[0].status == "win"


def test_aggregate_still_reads_legacy_in_workspace_results(tmp_path: Path):
    ws = tmp_path / "runs" / "yugioh_puzzle_00000002-20260501T000000"
    (ws / "results").mkdir(parents=True)
    (ws / "metadata.json").write_text(
        json.dumps({"puzzle_id": "yugioh_puzzle_00000002", "agent": "claude"})
    )
    (ws / "results" / "yugioh_puzzle_00000002.jsonl").write_text(
        json.dumps({"type": "outcome", "termination": "game_over", "game_over": True, "winner": 1})
        + "\n"
    )
    out = agg_results._aggregate(tmp_path / "runs", tmp_path / "nonexistent", None)
    assert len(out) == 1
    assert out[0].status == "loss"
