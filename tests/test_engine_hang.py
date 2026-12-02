"""An engine whose process() timed out is never used again.

OCG_DuelProcess runs on a daemon thread so that a hung Lua script surfaces as TimeoutError; the call keeps running on
that thread, so any later call on the same duel would race the core, and freeing the duel would pull it from under
the thread. These tests drive OCGEngine with a stand-in for the native library; no engine build is needed.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from engine.core import OCGEngine


def _engine(process_seconds: float) -> OCGEngine:
    eng = object.__new__(OCGEngine)  # skip __init__, which loads the native library
    eng.lib = MagicMock()
    eng.lib.OCG_DuelProcess.side_effect = lambda duel: time.sleep(process_seconds) or 0
    eng.duel = object()
    eng._log_messages = []
    eng._script_errors = []
    eng._hung = False
    return eng


def test_a_prompt_process_returns():
    eng = _engine(0.0)
    assert eng.process(timeout=1.0) == 0
    assert not eng._hung


def test_a_timeout_marks_the_engine_hung_and_every_call_refuses():
    eng = _engine(0.5)
    with pytest.raises(TimeoutError):
        eng.process(timeout=0.05)
    assert eng._hung
    for call in (
        lambda: eng.process(),
        lambda: eng.get_message(),
        lambda: eng.set_response_int(0),
        lambda: eng.query_count(0, 0x02),
        lambda: eng.query_field_raw(),
        lambda: eng.create_duel(),
    ):
        with pytest.raises(RuntimeError, match="hung"):
            call()


def test_destroy_does_not_free_a_hung_duel():
    eng = _engine(0.5)
    with pytest.raises(TimeoutError):
        eng.process(timeout=0.05)
    eng.destroy()
    eng.lib.OCG_DestroyDuel.assert_not_called()
    assert eng.duel is None
