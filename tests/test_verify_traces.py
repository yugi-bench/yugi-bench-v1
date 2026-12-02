"""Tests for tools/verify_traces.py, the trace-replay verifier.

The comparison helpers are tested without the engine. The engine-backed tests write a synthetic API trace from a
shipped solution (every executed call, a snapshot after each, the outcome) and check that it passes, and that a
tampered snapshot or outcome is caught. They need the engine and a built dataset with ``lua_setup``
(``setup.sh``), or ``YUGI_DATASET`` pointing at one, and are skipped otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("verify_traces", REPO / "tools" / "verify_traces.py")
vt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vt)


def test_normalise_reads_engine_facts():
    state = {
        "you": {
            "lp": 4000,
            "hand": [{"code": 1}],
            "monster_zone": [
                {"zone_index": 2, "code": 7, "position": "atk"},
                {"zone_index": 3, "empty": True},
            ],
        },
        "opponent": {"lp": (1 << 32) - 100},
        "phase": "main1",
        "turn": 1,
        "decision": {"msg_type": 11, "player": 0},
    }
    n = vt.normalise(state)
    assert n["you"]["lp"] == 4000 and n["you"]["hand"] == [1]
    assert n["you"]["monster_zone"] == [(2, 7, "atk")]
    assert n["opponent"]["lp"] == -100  # unsigned 32-bit life points read as signed
    assert n["decision"] == (11, 0)


def test_first_difference_names_the_path():
    a = {"you": {"lp": 4000, "hand": [1, 2]}}
    assert vt.first_difference(a, json.loads(json.dumps(a))) is None
    assert "you.lp" in vt.first_difference(a, {"you": {"lp": 3000, "hand": [1, 2]}})
    assert "you.hand" in vt.first_difference(a, {"you": {"lp": 4000, "hand": [1]}})


def _engine_ready() -> bool:
    try:
        from engine.core import CARD_SCRIPT_DIR, DB_DIR, DYLIB_PATH, SCRIPT_DIR
    except Exception:  # noqa: BLE001
        return False
    return all(Path(p).exists() for p in (DYLIB_PATH, DB_DIR, SCRIPT_DIR, CARD_SCRIPT_DIR))


def _dataset() -> dict[str, str]:
    path = Path(os.environ.get("YUGI_DATASET", REPO / "data" / "yugioh_bench.jsonl"))
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("lua_setup"):
                    rows[d["instance_id"]] = d["lua_setup"]
    return rows


engine = pytest.mark.skipif(
    not _engine_ready() or not _dataset(),
    reason="needs the engine (setup.sh, or YGO_* paths) and a dataset with lua_setup",
)


def _synthetic_trace(path: Path, lua: str, actions: list[dict]) -> bool:
    """Play a shipped solution through a fresh harness and write it as an API trace. False if it does not win."""
    from engine import core, harness, state, tools

    card_db = core.CardDB(Path(core.DB_DIR))
    eng = core.OCGEngine(
        Path(core.DYLIB_PATH), card_db, Path(core.SCRIPT_DIR), Path(core.CARD_SCRIPT_DIR)
    )
    h = harness.Harness(eng)
    h.start(lua)
    recs = [{"type": "config", "provider": {"name": "synthetic"}}]
    try:
        for a in actions:
            getattr(h, tools.TOOL_TO_HARNESS_METHOD[a["tool"]])(
                **tools.coerce_args(a["tool"], a.get("args") or {})
            )
            recs.append(
                {
                    "type": "tool_result",
                    "name": a["tool"],
                    "arguments": a.get("args") or {},
                    "is_error": False,
                }
            )
            recs.append(
                {
                    "type": "state_snapshot",
                    "after_tool": a["tool"],
                    "state": state.build_state(h, card_db, perspective=0, include_decision=True),
                }
            )
            if h.state.game_over:
                break
        won = h.state.game_over and h.state.winner == 0
        recs.append(
            {
                "type": "outcome",
                "game_over": h.state.game_over,
                "winner": h.state.winner,
                "lp": list(h.state.lp),
                "turn_count": h.state.turn_count,
            }
        )
    except Exception:  # noqa: BLE001
        return False
    finally:
        try:
            eng.destroy()
        except Exception:  # noqa: BLE001
            pass
    path.write_text("\n".join(json.dumps(r, default=str) for r in recs) + "\n")
    return bool(won)


@pytest.fixture(scope="module")
def one_solution():
    rows = _dataset()
    for sol in sorted((REPO / "solutions").glob("yugioh_puzzle_*.json"))[:20]:
        iid = sol.stem
        if iid in rows:
            return iid, rows[iid], json.loads(sol.read_text())
    pytest.skip("no shipped solution matches the dataset")


@engine
def test_synthetic_trace_passes_and_tampering_is_caught(tmp_path, one_solution):
    iid, lua, actions = one_solution
    trace = tmp_path / f"{iid}.jsonl"
    assert _synthetic_trace(trace, lua, actions), (
        "the shipped solution should win on a fresh harness"
    )
    rp = vt.Replayer(REPO)

    ok = rp.verify(trace, lua, auto_opponent=False)
    assert ok["verdict"] == "pass", ok
    assert ok["recorded_win"] and ok["replayed_win"]

    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    snap = next(i for i, r in enumerate(recs) if r["type"] == "state_snapshot")
    recs[snap]["state"]["opponent"]["lp"] = 12345  # a snapshot the replay cannot reach
    bad = tmp_path / f"{iid}.snap.jsonl"
    bad.write_text("\n".join(json.dumps(r, default=str) for r in recs) + "\n")
    v = rp.verify(bad, lua, auto_opponent=False)
    assert (
        v["verdict"] == "outcome_agrees_with_divergence"
        and v["first_divergence"]["what"] == "snapshot"
    )

    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    recs[-1]["winner"] = 1  # an outcome the replay does not reach
    bad2 = tmp_path / f"{iid}.outcome.jsonl"
    bad2.write_text("\n".join(json.dumps(r, default=str) for r in recs) + "\n")
    assert rp.verify(bad2, lua, auto_opponent=False)["verdict"] == "outcome_differs"
