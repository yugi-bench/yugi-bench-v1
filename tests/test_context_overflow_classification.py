"""Context overflow must not be counted as the model choosing to stop."""

import json
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(__ROOT := _Path(__file__).resolve().parent.parent / "api-eval"))
import aggregate as agg


def _agg():
    return agg


def _trace(tmp_path, stop_reason):
    tmp_path = __import__("pathlib").Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    """A trace ending in a turn with no tool_calls — the shape a voluntary
    stop and a context overflow SHARE. Only stop_reason distinguishes them."""
    rows = [
        {"type": "config", "perspective": 0, "max_tool_calls": 500},
        {"type": "observation", "content": "{}"},
        {
            "type": "model_turn",
            "tool_calls": [{"id": "a", "name": "select_idlecmd", "arguments": {}}],
            "stop_reason": "tool_calls",
        },
        {"type": "tool_result", "tool_use_id": "a", "content": "{}"},
        {"type": "model_turn", "tool_calls": [], "stop_reason": stop_reason},
        {
            "type": "outcome",
            "termination": "model_stopped_without_tool_call",
            "winner": None,
            "tool_calls_used": 1,
        },
    ]
    p = tmp_path / "yugioh_puzzle_test.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def test_voluntary_stop_is_still_stopped(tmp_path):
    m = _agg()
    d = m.derive_from_trace(_trace(tmp_path, "end_turn"))
    assert d["status"] == "stopped"
    assert d["recorded_status"] == "stopped"


def test_context_overflow_is_not_counted_as_stopped(tmp_path):
    # Episode writes model_stopped_without_tool_call for both, so without
    # the stop_reason refinement this inflates the model_stopped figure.
    m = _agg()
    d = m.derive_from_trace(_trace(tmp_path, "context_overflow"))
    assert d["status"] == "context_overflow"
    # Both paths must agree or --strict reports a false mismatch on every
    # context-overflow puzzle.
    assert d["recorded_status"] == "context_overflow"


def test_other_engines_are_unaffected(tmp_path):
    # Providers that never set this stop_reason must classify exactly as
    # before, so existing engines' published numbers do not move.
    m = _agg()
    for sr in ("", None, "stop", "tool_calls"):
        rows = json.loads("[]")
        p = _trace(tmp_path, sr)
        assert m.derive_from_trace(p)["status"] == "stopped", sr
        assert rows == []


def test_output_cap_is_not_counted_as_stopped(tmp_path):
    # The model burned its whole per-turn output budget and was truncated
    # before it could emit a tool call. A real limit of the model, so not
    # retried — but an output cap, not a decision to stop.
    m = _agg()
    d = m.derive_from_trace(_trace(tmp_path, "length"))
    assert d["status"] == "output_cap"
    assert d["recorded_status"] == "output_cap"


def test_output_cap_and_context_overflow_are_distinct(tmp_path):
    # Different failures: one is the PROMPT exceeding the window (the model
    # never ran), the other is the COMPLETION exceeding its cap (it ran and
    # did not finish). Collapsing them would hide which limit was hit.
    m = _agg()
    a = m.derive_from_trace(_trace(tmp_path / "a", "length"))
    b = m.derive_from_trace(_trace(tmp_path / "b", "context_overflow"))
    assert a["status"] != b["status"]
    assert {a["status"], b["status"]} == {"output_cap", "context_overflow"}
