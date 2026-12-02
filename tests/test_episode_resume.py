"""Episode resume: a relaunched episode continues from exactly the state its trace records, or refuses.

A scripted provider plays a shipped solution one call per turn, with one batched turn whose middle call fails, so the
live loop skips the call after it. The trace is cut after four snapshots, past the skipped call and its re-sent
copy, and resumed: the replay must pass every recorded snapshot (the skipped call is not executed), and the resumed
episode must still win. A trace with a
tampered snapshot, or a tampered error status, must raise ResumeError. The engine-backed tests need the engine and a
dataset with ``lua_setup`` (``setup.sh``, or ``YUGI_DATASET``), and are skipped otherwise. The parity test needs
neither.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path

import pytest

from engine import trace_check

REPO = Path(__file__).resolve().parent.parent


def test_the_verifier_keeps_an_identical_copy_of_the_comparison():
    spec = importlib.util.spec_from_file_location(
        "verify_traces", REPO / "tools" / "verify_traces.py"
    )
    vt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vt)
    for name in ("_signed", "normalise", "first_difference"):
        assert inspect.getsource(getattr(vt, name)) == inspect.getsource(
            getattr(trace_check, name)
        ), name


def _engine_ready() -> bool:
    try:
        from engine.core import CARD_SCRIPT_DIR, DB_DIR, DYLIB_PATH, SCRIPT_DIR
    except Exception:  # noqa: BLE001
        return False
    return all(Path(p).exists() for p in (DYLIB_PATH, DB_DIR, SCRIPT_DIR, CARD_SCRIPT_DIR))


def _dataset() -> dict[str, dict]:
    path = Path(os.environ.get("YUGI_DATASET", REPO / "data" / "yugioh_bench.jsonl"))
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("lua_setup"):
                    rows[d["instance_id"]] = d
    return rows


engine = pytest.mark.skipif(
    not _engine_ready() or not _dataset(),
    reason="needs the engine (setup.sh, or YGO_* paths) and a dataset with lua_setup",
)


class _Scripted:
    """A provider that plays pre-written turns, ignoring what it is shown."""

    name = "scripted"
    model = "scripted"

    def __init__(self, turns):
        self.turns = list(turns)

    def respond(self, system, messages, tools):
        from providers import ModelTurn, ToolCall

        if not self.turns:
            return ModelTurn(text="done")
        calls = self.turns.pop(0)
        return ModelTurn(
            tool_calls=[
                ToolCall(
                    id=f"c{len(self.turns)}_{i}", name=a["tool"], arguments=a.get("args") or {}
                )
                for i, a in enumerate(calls)
            ]
        )

    def provider_config_for_log(self):
        return {"name": self.name, "model": self.model}


def _episode(row, provider, log_path, resume_from=None):
    from engine.core import CARD_SCRIPT_DIR, DB_DIR, DYLIB_PATH, SCRIPT_DIR, CardDB, OCGEngine
    from engine.episode import Episode

    db = CardDB(Path(DB_DIR))
    eng = OCGEngine(Path(DYLIB_PATH), db, Path(SCRIPT_DIR), Path(CARD_SCRIPT_DIR))
    return eng, Episode(
        engine=eng,
        provider=provider,
        lua_setup=row["lua_setup"],
        instance=row,
        card_db=db,
        max_tool_calls=500,
        log_path=log_path,
        resume_from=resume_from,
    )


def _turns(actions):
    """One call per turn, except that the second and third actions share a turn with a failing call between them, so
    the live loop skips the third and the next turn sends it again."""
    bad = {"tool": "select_option", "args": {"index": 99}}
    return [[actions[0]], [actions[1], bad, actions[2]], *([a] for a in actions[2:])]


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    rows = _dataset()
    for sol in sorted((REPO / "solutions").glob("yugioh_puzzle_*.json")):
        actions = json.loads(sol.read_text())
        if sol.stem in rows and len(actions) >= 6 and all(a["tool"] != "restart" for a in actions):
            trace = tmp_path_factory.mktemp("resume") / f"{sol.stem}.jsonl"
            eng, ep = _episode(rows[sol.stem], _Scripted(_turns(actions)), trace)
            try:
                out = ep.run()
            finally:
                eng.destroy()
            if out.get("game_over") and out.get("winner") == 0:
                return rows[sol.stem], actions, trace
    pytest.skip("no shipped solution of six or more calls wins through the scripted loop")


def _cut(trace: Path, snapshots: int, dest: Path) -> Path:
    keep, seen = [], 0
    for line in trace.read_text().splitlines():
        keep.append(line)
        if json.loads(line).get("type") == "state_snapshot":
            seen += 1
            if seen == snapshots:
                break
    dest.write_text("\n".join(keep) + "\n")
    return dest


@engine
def test_the_batch_skips_and_the_full_run_wins(solved):
    _, _, trace = solved
    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(r.get("skipped_after_batch_error") for r in recs)
    assert recs[-1]["type"] == "outcome" and recs[-1]["winner"] == 0


@engine
def test_resume_replays_faithfully_and_wins(solved, tmp_path):
    row, actions, trace = solved
    cut = _cut(trace, 4, tmp_path / trace.name)
    # executed so far: actions[0], actions[1], the failing call, then actions[2] in its own turn after being skipped
    remaining = [[a] for a in actions[3:]]
    eng, ep = _episode(row, _Scripted(remaining), cut, resume_from=cut)
    try:
        out = ep.run()
    finally:
        eng.destroy()
    recs = [json.loads(line) for line in cut.read_text().splitlines()]
    resume = next(r for r in recs if r["type"] == "resume")
    assert resume["snapshots_checked"] == 4 and resume["replayed_calls"] == 4
    assert out["game_over"] and out["winner"] == 0


@engine
def test_resume_refuses_a_state_the_replay_does_not_reach(solved, tmp_path):
    from engine.episode import ResumeError

    row, _, trace = solved
    cut = _cut(trace, 3, tmp_path / trace.name)
    recs = [json.loads(line) for line in cut.read_text().splitlines()]
    snap = next(i for i, r in enumerate(recs) if r["type"] == "state_snapshot")
    recs[snap]["state"]["opponent"]["lp"] = 12345
    cut.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    eng, ep = _episode(row, _Scripted([]), None, resume_from=cut)
    try:
        with pytest.raises(ResumeError, match=f"record {snap}"):
            ep.run()
    finally:
        eng.destroy()


@engine
def test_resume_refuses_a_call_that_fails_differently(solved, tmp_path):
    from engine.episode import ResumeError

    row, _, trace = solved
    cut = _cut(trace, 3, tmp_path / trace.name)
    recs = [json.loads(line) for line in cut.read_text().splitlines()]
    first = next(
        i for i, r in enumerate(recs) if r["type"] == "tool_result" and not r.get("is_error")
    )
    recs[first]["is_error"] = True
    cut.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    eng, ep = _episode(row, _Scripted([]), None, resume_from=cut)
    try:
        with pytest.raises(ResumeError, match=f"record {first}"):
            ep.run()
    finally:
        eng.destroy()
