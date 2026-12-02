"""Unit tests for agent-mcp-eval/_lib/run_batch_core.py.

Pure-Python — mocks subprocess and HTTP, doesn't actually run codex /
claude / docker.  Covers:

  - WorkspaceState.has_outcome detection (the agent-agnostic
    "is-this-puzzle-done" signal that powers idempotency)
  - discover_workspaces filtering by agent
  - detect_rate_limit pattern matching
  - usage_preflight_pause_seconds across input shapes
  - run_one wraps subprocess.run + classifies result
  - End-to-end main() with mocked subprocess + workspaces:
    * skips done workspaces
    * runs pending workspaces
    * concurrency dispatches to ThreadPoolExecutor
    * rate-limit retry semantics
"""

from __future__ import annotations

import datetime as dt
import json
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Make agent-mcp-eval/_lib importable.  The dir is hyphenated so
# Python can't import it as a package; we sys.path-insert the _lib/
# directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "agent-mcp-eval" / "_lib"))

import run_batch_core as rbc  # noqa: E402

# ---------------------------------------------------------------------------
# Workspace fixtures
# ---------------------------------------------------------------------------


def _make_workspace(
    runs_root: Path,
    puzzle_id: str,
    agent: str,
    *,
    with_outcome: bool = False,
    with_partial: bool = False,
    with_launcher: bool = True,
) -> Path:
    """Build a synthetic workspace under runs_root that looks like one
    that prep-session.sh would have made."""
    suffix = "-codex" if agent == "codex" else ""
    ws = runs_root / f"{puzzle_id}-2026-01-01T00-00-00{suffix}"
    ws.mkdir(parents=True)
    (ws / "results").mkdir()
    (ws / "metadata.json").write_text(
        json.dumps(
            {
                "puzzle_id": puzzle_id,
                "agent": agent,
                "started_at": "2026-01-01T00-00-00",
            }
        )
    )
    if with_outcome:
        (ws / "results" / f"{puzzle_id}.jsonl").write_text(
            '{"type":"config"}\n'
            '{"type":"start"}\n'
            '{"type":"outcome","termination":"game_over","winner":0}\n'
        )
    elif with_partial:
        (ws / "results" / f"{puzzle_id}.jsonl").write_text('{"type":"config"}\n{"type":"start"}\n')
    if with_launcher:
        launcher = ws / f"run-{agent}-exec.sh"
        launcher.write_text("#!/bin/sh\nexit 0\n")
        launcher.chmod(0o755)
    return ws


# ---------------------------------------------------------------------------
# WorkspaceState.has_outcome
# ---------------------------------------------------------------------------


def test_has_outcome_true_when_outcome_event_present(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_aaa", "codex", with_outcome=True)
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_aaa"},
        puzzle_id="yugioh_puzzle_aaa",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_aaa.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    assert state.has_outcome


def test_has_outcome_false_when_partial(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_bbb", "codex", with_partial=True)
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_bbb"},
        puzzle_id="yugioh_puzzle_bbb",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_bbb.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    assert not state.has_outcome


def test_has_outcome_false_when_jsonl_missing(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_ccc", "codex")
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_ccc"},
        puzzle_id="yugioh_puzzle_ccc",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_ccc.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    assert not state.has_outcome


def test_has_outcome_tolerates_garbage_lines(tmp_path):
    """A corrupt line in the JSONL shouldn't break detection if a valid
    outcome event appears later."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_ddd", "codex")
    (ws / "results" / "yugioh_puzzle_ddd.jsonl").write_text(
        '{"type":"config"}\nnot-json-garbage\n{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
    )
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_ddd"},
        puzzle_id="yugioh_puzzle_ddd",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_ddd.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    assert state.has_outcome


# ---------------------------------------------------------------------------
# record_terminal_outcome — context-exhaustion logged as a terminal result
# ---------------------------------------------------------------------------


def test_record_terminal_outcome_makes_has_outcome_true(tmp_path):
    """A ptl failure logged via record_terminal_outcome becomes a terminal
    result: has_outcome flips True (so a relaunch skips it), and the synthetic
    event is tagged + distinguishable from an engine game_over outcome."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_ptl", "claude", with_partial=True)
    jsonl = ws / "results" / "yugioh_puzzle_ptl.jsonl"
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_ptl"},
        puzzle_id="yugioh_puzzle_ptl",
        agent="claude",
        jsonl=jsonl,
        launcher=ws / "run-claude-exec.sh",
    )
    assert state.has_outcome is False  # partial play, no real outcome

    assert rbc.record_terminal_outcome(jsonl, "prompt_too_large", "ctx") is True
    assert state.has_outcome is True  # now skipped on relaunch

    term = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()][-1]
    assert term["type"] == "outcome"
    assert term["termination"] == "context_exhausted"
    assert term["recorded_by"] == "run-batch"  # distinguishable from engine outcomes
    assert term["game_over"] is False
    assert term["winner"] is None
    assert term["failure_kind"] == "prompt_too_large"


def test_terminal_failure_kinds_excludes_transient():
    """Only context-exhaustion is terminal; transient/infra kinds stay
    re-runnable (we want to retry those)."""
    assert "prompt_too_large" in rbc.TERMINAL_FAILURE_KINDS
    for transient in ("server_error", "rate_limited", "quota_hit", "auth_error", "other"):
        assert transient not in rbc.TERMINAL_FAILURE_KINDS


# ---------------------------------------------------------------------------
# discover_workspaces filtering
# ---------------------------------------------------------------------------


def test_discover_workspaces_filters_by_agent(tmp_path):
    _make_workspace(tmp_path, "yugioh_puzzle_x1", "codex")
    _make_workspace(tmp_path, "yugioh_puzzle_x2", "codex", with_outcome=True)
    _make_workspace(tmp_path, "yugioh_puzzle_y1", "claude")
    _make_workspace(tmp_path, "yugioh_puzzle_y2", "claude", with_outcome=True)

    codex_states = rbc.discover_workspaces(tmp_path, "codex")
    assert len(codex_states) == 2
    assert all(s.agent == "codex" for s in codex_states)
    assert {s.puzzle_id for s in codex_states} == {"yugioh_puzzle_x1", "yugioh_puzzle_x2"}

    claude_states = rbc.discover_workspaces(tmp_path, "claude")
    assert len(claude_states) == 2
    assert all(s.agent == "claude" for s in claude_states)


def test_discover_workspaces_skips_dirs_without_metadata(tmp_path):
    _make_workspace(tmp_path, "yugioh_puzzle_x1", "codex")
    (tmp_path / "stray-dir").mkdir()  # no metadata.json
    states = rbc.discover_workspaces(tmp_path, "codex")
    assert len(states) == 1


def test_discover_workspaces_handles_missing_runs_root(tmp_path):
    states = rbc.discover_workspaces(tmp_path / "does-not-exist", "codex")
    assert states == []


def test_discover_workspaces_sorts_verified_first_then_complexity(tmp_path):
    """Run order: verified puzzles first (easiest -> hardest), then non-
    verified (easiest -> hardest), tie-break by puzzle id (= content
    hash).  Picks four real puzzle ids from the dataset that span both
    tiers, prep workspaces in reverse-dataset order, and verify the
    sort puts them in priority order."""
    import json

    dataset_path, verified_path = rbc._dataset_paths(_REPO_ROOT)
    if not dataset_path.exists():
        pytest.skip("dataset missing — sort relies on dataset metadata")

    verified_ids = set()
    if verified_path.exists():
        for line in open(verified_path):
            line = line.strip()
            if line:
                verified_ids.add(json.loads(line)["instance_id"])

    # Pick the easiest verified + easiest non-verified for reliable
    # cross-tier ordering verification.  These are stable across
    # rebuilds (puzzle_id is the content hash).
    pid_v_easy = "yugioh_puzzle_2a4cb9f1"  # verified, complexity 1
    pid_n_easy = "yugioh_puzzle_13b4a7a8"  # non-verified, complexity 1
    pid_v_hard = "yugioh_puzzle_1dd1df41"  # verified, complexity 10 (hardest verified)
    assert pid_v_easy in verified_ids
    assert pid_n_easy not in verified_ids
    assert pid_v_hard in verified_ids

    # Prep workspaces in REVERSE priority order so we can detect
    # whether discover_workspaces actually re-sorts them.
    _make_workspace(tmp_path, pid_n_easy, "codex")
    _make_workspace(tmp_path, pid_v_hard, "codex")
    _make_workspace(tmp_path, pid_v_easy, "codex")

    states = rbc.discover_workspaces(tmp_path, "codex")
    ids_in_order = [s.puzzle_id for s in states]
    # Verified easy -> verified hard -> non-verified easy.
    assert ids_in_order == [pid_v_easy, pid_v_hard, pid_n_easy], (
        f"Expected verified-first by complexity ascending, got {ids_in_order}"
    )


# ---------------------------------------------------------------------------
# detect_rate_limit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("rate limit exceeded", True),
        ("Rate Limit", True),
        ("HTTP 429 Too Many Requests", True),
        ("Quota exceeded for org", True),
        ("you have been rate-limited", True),
        ("5h window cap reached", True),
        ("7-day window quota", True),
        ("usage limit hit", True),
        ("please try again later", True),
        ("normal completion", False),
        ("connection refused", False),
        ("session ended cleanly with outcome event", False),
    ],
)
def test_detect_rate_limit(text: str, expected: bool):
    assert rbc.detect_rate_limit(text, "") == expected
    # Same patterns in stderr should also fire.
    assert rbc.detect_rate_limit("", text) == expected


# ---------------------------------------------------------------------------
# usage_preflight_pause_seconds
# ---------------------------------------------------------------------------


def test_preflight_below_threshold_returns_none():
    usage = {
        "five_hour": {"utilization": 50.0, "resets_at": "2099-01-01T00:00:00+00:00"},
        "seven_day": {"utilization": 30.0, "resets_at": "2099-01-01T00:00:00+00:00"},
    }
    assert rbc.usage_preflight_pause_seconds(usage, 80, 95, 3600) is None


def test_preflight_5h_over_threshold_pauses():
    usage = {
        "five_hour": {"utilization": 90.0, "resets_at": "2099-01-01T00:00:00+00:00"},
        "seven_day": {"utilization": 30.0, "resets_at": "2099-01-01T00:00:00+00:00"},
    }
    result = rbc.usage_preflight_pause_seconds(usage, 80, 95, 3600)
    assert result is not None
    pause, reason = result
    assert pause > 0
    assert "five_hour" in reason and "90.0" in reason


def test_preflight_7d_over_threshold_pauses():
    usage = {
        "five_hour": {"utilization": 50.0, "resets_at": "2099-01-01T00:00:00+00:00"},
        "seven_day": {"utilization": 99.0, "resets_at": "2099-01-01T00:00:00+00:00"},
    }
    result = rbc.usage_preflight_pause_seconds(usage, 80, 95, 3600)
    assert result is not None
    pause, reason = result
    assert pause > 0
    assert "seven_day" in reason and "99.0" in reason


def test_preflight_pause_capped_by_max():
    """Reset is far in the future; pause should be capped by cap_pause_seconds."""
    usage = {
        "five_hour": {"utilization": 100.0, "resets_at": "2099-01-01T00:00:00+00:00"},
    }
    result = rbc.usage_preflight_pause_seconds(usage, 80, 95, 60)
    assert result is not None
    pause, _ = result
    assert pause == 60.0


def test_preflight_missing_utilization_skipped():
    usage = {"five_hour": {"resets_at": "2099-01-01T00:00:00+00:00"}}
    assert rbc.usage_preflight_pause_seconds(usage, 80, 95, 3600) is None


# ---------------------------------------------------------------------------
# maybe_global_pause — trickle fix
# ---------------------------------------------------------------------------


def _pause_args(**over):
    base = {
        "no_preflight": False,
        "rate_limit_pause_seconds": 3600,
        "five_hour_stop_pct": 80,
        "seven_day_stop_pct": 95,
    }
    base.update(over)
    return type("Args", (), base)()


def test_maybe_global_pause_reprobes_until_quota_frees(monkeypatch):
    """Trickle fix: when a capped quota pause expires while a long-window cap
    is still exhausted, maybe_global_pause re-probes and KEEPS pausing until
    usage is genuinely back under threshold — it must NOT return (and let a
    puzzle run) after one capped sleep."""
    batch = rbc.BatchState(agent="claude", args=_pause_args())

    # Fake clock: sleeps advance time deterministically (no real waiting).
    clock = {"t": 1000.0}
    monkeypatch.setattr("time.time", lambda: clock["t"])
    monkeypatch.setattr("time.sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    far = "2099-01-01T00:00:00+00:00"
    over = {
        "seven_day": {"utilization": 99.0, "resets_at": far},
        "five_hour": {"utilization": 10.0, "resets_at": far},
    }
    under = {
        "seven_day": {"utilization": 50.0, "resets_at": far},
        "five_hour": {"utilization": 10.0, "resets_at": far},
    }
    seq = [over, over, under]  # still-exhausted twice, then freed
    n = {"i": 0}

    def fake_fetch(_agent):
        r = seq[min(n["i"], len(seq) - 1)]
        n["i"] += 1
        return r

    monkeypatch.setattr(rbc, "fetch_usage", fake_fetch)

    batch.request_global_pause(3600, "seed")  # ensures it sleeps at least once
    batch.maybe_global_pause()

    # Re-probed on each wake (over, over, under) before returning — i.e. it
    # did NOT trickle a puzzle through after the first sleep.
    assert n["i"] == 3


def test_maybe_global_pause_no_active_pause_is_noop(monkeypatch):
    """Common path: with no pause pending, maybe_global_pause returns at once
    and never probes usage (adds zero HTTP calls in normal operation)."""
    batch = rbc.BatchState(agent="claude", args=_pause_args())
    probed = {"n": 0}

    def fake_fetch(_agent):
        probed["n"] += 1
        return {}

    monkeypatch.setattr(rbc, "fetch_usage", fake_fetch)
    batch.maybe_global_pause()  # pause_until defaults to 0 (past)
    assert probed["n"] == 0


def test_maybe_global_pause_respects_no_preflight(monkeypatch):
    """With --no-preflight, a slept-out pause is not re-probed — it just
    clears (best-effort; user opted out of usage probing)."""
    batch = rbc.BatchState(agent="claude", args=_pause_args(no_preflight=True))
    clock = {"t": 1000.0}
    monkeypatch.setattr("time.time", lambda: clock["t"])
    monkeypatch.setattr("time.sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    probed = {"n": 0}

    def fake_fetch(_agent):
        probed["n"] += 1
        return {}

    monkeypatch.setattr(rbc, "fetch_usage", fake_fetch)
    batch.request_global_pause(3600, "seed")
    batch.maybe_global_pause()
    assert probed["n"] == 0  # never probed under --no-preflight


# ---------------------------------------------------------------------------
# extract_usage_from_log — token-count parsing across both agents
# ---------------------------------------------------------------------------


def test_extract_usage_claude_stream_json_result_event():
    """Claude --print --output-format=stream-json --verbose emits one
    JSON object per line.  The final 'result'-shaped event carries
    cumulative usage (input_tokens + cache_*_input_tokens summed)."""
    stdout = "\n".join(
        [
            '{"type":"system","subtype":"init","model":"claude-opus-4-7"}',
            '{"type":"assistant","message":{"role":"assistant","usage":{"input_tokens":50,"output_tokens":120,"cache_creation_input_tokens":2000,"cache_read_input_tokens":0}}}',
            '{"type":"user","message":{"role":"user"}}',
            '{"type":"assistant","message":{"role":"assistant","usage":{"input_tokens":30,"output_tokens":60,"cache_creation_input_tokens":0,"cache_read_input_tokens":2120}}}',
            '{"type":"result","usage":{"input_tokens":80,"output_tokens":180,"cache_creation_input_tokens":2000,"cache_read_input_tokens":2120}}',
        ]
    )
    u = rbc.extract_usage_from_log(stdout)
    assert u == {"in": 80 + 2000 + 2120, "out": 180, "total": 80 + 2000 + 2120 + 180}


def test_extract_usage_codex_json_prompt_completion():
    """Codex --json: schema undocumented, but 'prompt_tokens' /
    'completion_tokens' is the OpenAI-API convention.  Track latest."""
    stdout = "\n".join(
        [
            '{"type":"started","model":"gpt-5.5"}',
            '{"type":"agent_message","usage":{"prompt_tokens":1000,"completion_tokens":500}}',
            '{"type":"task_complete","usage":{"prompt_tokens":3500,"completion_tokens":1800}}',
        ]
    )
    u = rbc.extract_usage_from_log(stdout)
    assert u == {"in": 3500, "out": 1800, "total": 5300}


def test_extract_usage_returns_none_when_no_json():
    """Non-JSON output (e.g. fallback text-mode launcher) yields None
    so callers print without tokens — no regression."""
    stdout = "OpenAI Codex v0.128.0\n--------\nuser\nstart\ncodex\n...output text\n"
    assert rbc.extract_usage_from_log(stdout) is None


def test_extract_usage_returns_none_when_json_lacks_usage():
    """Parseable JSON without any usage-shaped sub-dict → None."""
    stdout = '{"type":"started"}\n{"type":"completed","exit_code":0}\n'
    assert rbc.extract_usage_from_log(stdout) is None


def test_extract_usage_handles_partial_input_only():
    """Some events report only one side; helper fills missing with 0."""
    stdout = '{"type":"r","usage":{"input_tokens":42}}\n'
    u = rbc.extract_usage_from_log(stdout)
    assert u == {"in": 42, "out": 0, "total": 42}


def test_extract_usage_skips_corrupt_lines():
    """A non-JSON line in the middle of valid events doesn't kill
    parsing; the helper recovers and uses the latest valid event."""
    stdout = "\n".join(
        [
            '{"type":"a","usage":{"input_tokens":10,"output_tokens":5}}',
            "this is not json",
            '{"type":"b","usage":{"input_tokens":20,"output_tokens":15}}',
        ]
    )
    u = rbc.extract_usage_from_log(stdout)
    assert u == {"in": 20, "out": 15, "total": 35}


# ---------------------------------------------------------------------------
# run_one wrapping subprocess.run
# ---------------------------------------------------------------------------


def test_run_one_success_when_outcome_present(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_z1", "codex", with_outcome=True)
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_z1"},
        puzzle_id="yugioh_puzzle_z1",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_z1.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is True
    assert rate_limited is False
    assert "outcome event present" in summary


def test_run_one_rate_limited_pattern(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_z2", "codex")  # no outcome
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_z2"},
        puzzle_id="yugioh_puzzle_z2",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_z2.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr="HTTP 429 rate limit",
        )
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is False
    assert rate_limited is True
    assert "rate-limited" in summary


def test_run_one_failure_no_outcome(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_z3", "codex")  # no outcome
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_z3"},
        puzzle_id="yugioh_puzzle_z3",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_z3.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=2, stdout="", stderr="some other error")
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is False
    assert rate_limited is False
    assert "no outcome event" in summary


# ---------------------------------------------------------------------------
# Resilience: a single bad workspace must not kill the batch
# ---------------------------------------------------------------------------


def test_detect_rate_limit_skips_informational_stream_json_event():
    """claude --print --output-format=stream-json emits
    {"type":"rate_limit_event","rate_limit_info":{"status":"allowed",...}}
    on every session as informational metadata.  The literal substrings
    `rate_limit` / `rateLimit` would match the regex.  Empirically
    (2026-05-07 batch 2), this caused 0816c364 to spin in a 15-attempt
    retry loop because every retry's informational rate-limit-event
    falsely matched.  Pin: status="allowed" must NOT be flagged."""
    stdout = "\n".join(
        [
            '{"type":"system","subtype":"init"}',
            '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1778138400,"rateLimitType":"five_hour","overageStatus":"ok"}}',
            '{"type":"assistant","message":{"content":[{"type":"text","text":"playing puzzle"}]}}',
            '{"type":"result","subtype":"success","is_error":false,"result":"WIN"}',
        ]
    )
    assert rbc.detect_rate_limit(stdout, "") is False


def test_detect_rate_limit_flags_actual_denial():
    """When rate_limit_event has status='denied' that's a real rate-limit
    signal — must flag.  `overageStatus` is intentionally NOT consulted
    (see the next test for why)."""
    stdout_denied = '{"type":"rate_limit_event","rate_limit_info":{"status":"denied"}}'
    assert rbc.detect_rate_limit(stdout_denied, "") is True
    stdout_exceeded = '{"type":"rate_limit_event","rate_limit_info":{"status":"exceeded"}}'
    assert rbc.detect_rate_limit(stdout_exceeded, "") is True


def test_detect_rate_limit_does_not_flag_overage_disabled_org():
    """When the user's org has overage disabled, every rate_limit_event
    carries `overageStatus:"rejected"` along with `overageDisabledReason:
    "org_level_disabled"` — even when the request itself succeeded
    (`status:"allowed"`).  Empirically (2026-05-07 batch 3): this misled
    an earlier version of detect_rate_limit into firing a 1hr global
    pause on workspace 2a4cb9f1, even though that workspace had just
    WON.  Pin: status="allowed" with overageStatus="rejected" must NOT
    flag.  Only the top-level `status` field reflects the request
    outcome."""
    stdout = '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1778138400,"rateLimitType":"five_hour","overageStatus":"rejected","overageDisabledReason":"org_level_disabled","isUsingOverage":false}}'
    assert rbc.detect_rate_limit(stdout, "") is False


def test_detect_rate_limit_flags_human_readable_text_in_stderr():
    """CLI exit messages like 'You've hit your limit · resets 7am' should
    fire on the stderr regex fallback even when no JSON is present."""
    assert rbc.detect_rate_limit("", "Error: 429 Too Many Requests") is True
    assert rbc.detect_rate_limit("", "rate-limited; please try again later") is True
    assert rbc.detect_rate_limit("", "5h window quota exceeded") is True


def test_detect_rate_limit_flags_result_event_with_error_text():
    """The final result event when is_error=true and the result text
    mentions rate-limiting (e.g. terminal_reason='blocking_limit'
    happens when context fills, but a real rate-limit error would
    surface as is_error=true with text mentioning 429 / quota / etc.)."""
    stdout = '{"type":"result","subtype":"success","is_error":true,"result":"429 Too Many Requests · please try again later"}'
    assert rbc.detect_rate_limit(stdout, "") is True


def test_detect_rate_limit_does_not_flag_agent_text_mentioning_rate():
    """Agent's own thinking/text content might say 'damage rate' or
    'attack rate' — these aren't in JSON event lines that get parsed
    structurally, but if they ARE inside an assistant.text content,
    the JSON-line detector skips that LINE entirely so the regex
    doesn't see it.  Validate."""
    stdout = "\n".join(
        [
            '{"type":"assistant","message":{"content":[{"type":"text","text":"I will increase the damage rate this turn"}]}}',
            '{"type":"result","subtype":"success","is_error":false,"result":"WIN"}',
        ]
    )
    # The line is JSON, so the structural pass skips it (it's not a
    # rate_limit_event), and the regex fallback strips the JSON line.
    assert rbc.detect_rate_limit(stdout, "") is False


def test_install_signal_handler_sets_drain_flag(monkeypatch):
    """SIGINT/SIGTERM flips the drain flag; second signal forces exit.
    Use monkeypatch to avoid actually interrupting pytest."""
    rbc._drain_requested = False  # reset module-global
    rbc.install_signal_handler()
    # Simulate first signal — should set drain
    handler = signal.getsignal(signal.SIGINT)
    assert callable(handler)
    handler(signal.SIGINT, None)
    assert rbc.is_drain_requested() is True
    # Reset for next test
    rbc._drain_requested = False


def test_run_one_timeout_decodes_bytes_and_does_not_raise(tmp_path):
    """Python stdlib quirk: subprocess.TimeoutExpired's .stdout / .stderr
    are raw byte buffers even when subprocess.run was called with
    text=True (the text-mode decode only fires on successful completion,
    not on the timeout-error path).  Empirically (2026-05-07 batch 4):
    `<bytes>.startswith("{")` inside extract_usage_from_log raised
    `TypeError: startswith first arg must be bytes or a tuple of bytes,
    not str` and got caught as a generic worker exception, marking 3
    workspaces FAILED even though one had a valid game_over outcome.
    Pin: TimeoutExpired with bytes stdout/stderr must round-trip cleanly."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_zt", "codex")
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_zt"},
        puzzle_id="yugioh_puzzle_zt",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_zt.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    bytes_stdout = (
        b'{"type":"system","subtype":"init"}\n'
        b'{"type":"assistant","message":{"content":[{"type":"text","text":"thinking"}]}}\n'
    )
    bytes_stderr = b"some warning\n"
    timeout_exc = subprocess.TimeoutExpired(
        cmd="run-codex-exec.sh",
        timeout=60,
        output=bytes_stdout,
        stderr=bytes_stderr,
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.side_effect = timeout_exc
        ok, rate_limited, summary, so, se, _ = rbc.run_one(state, 60)
    assert ok is False
    assert rate_limited is False
    assert "timeout after 60s" in summary
    assert isinstance(so, str) and "thinking" in so
    assert isinstance(se, str) and "warning" in se


def test_run_one_timeout_with_outcome_counts_as_success(tmp_path):
    """When subprocess hits the wallclock timeout BUT the runner inside
    the launcher already wrote a game_over outcome event before being
    killed, the workspace's puzzle did finish — count as success.
    Empirically (2026-05-07 batch 4): 42ffb7a8 reached game_over (loss)
    before the launcher's claude --print process timed out at 1800s,
    but run-batch flagged it as a worker-exception failure instead of
    DONE-with-loss.  Pin: state.has_outcome must be re-checked on the
    timeout path."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_zo", "codex", with_outcome=True)
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_zo"},
        puzzle_id="yugioh_puzzle_zo",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_zo.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    timeout_exc = subprocess.TimeoutExpired(
        cmd="run-codex-exec.sh",
        timeout=60,
        output=b"partial stdout before kill\n",
        stderr=b"",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.side_effect = timeout_exc
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is True
    assert rate_limited is False
    assert "outcome event present" in summary
    assert "timeout" in summary  # still note the timeout in the summary


def test_to_text_helper():
    """_to_text coerces None / bytes / str → str cleanly."""
    assert rbc._to_text(None) == ""
    assert rbc._to_text("") == ""
    assert rbc._to_text("already a string") == "already a string"
    assert rbc._to_text(b"") == ""
    assert rbc._to_text(b"hello \xe4\xb8\x96\xe7\x95\x8c") == "hello 世界"
    # Invalid utf-8 must not raise — fall back to replacement char.
    assert "�" in rbc._to_text(b"\xff\xfe\xfd")


def test_extract_usage_accepts_bytes_input():
    """Belt-and-braces: extract_usage_from_log decodes bytes stdout."""
    bytes_stdout = b'{"type":"result","usage":{"input_tokens":42,"output_tokens":7}}\n'
    out = rbc.extract_usage_from_log(bytes_stdout)
    assert out == {"in": 42, "out": 7, "total": 49}


def test_detect_rate_limit_accepts_bytes_input():
    """Belt-and-braces: detect_rate_limit decodes bytes stdout/stderr."""
    bytes_stdout = b'{"type":"rate_limit_event","rate_limit_info":{"status":"denied"}}'
    assert rbc.detect_rate_limit(bytes_stdout, b"") is True


def test_run_one_handles_missing_launcher(tmp_path):
    """FileNotFoundError on subprocess.run (e.g. workspace deleted
    between discovery and launch, or launcher script removed) gets
    folded into a (False, False, ...) result instead of raising."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_zm", "codex")
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_zm"},
        puzzle_id="yugioh_puzzle_zm",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_zm.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.side_effect = FileNotFoundError(
            2, "No such file or directory", "run-codex-exec.sh"
        )
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is False
    assert rate_limited is False
    assert "launcher unrunnable" in summary
    assert "FileNotFoundError" in summary


def test_run_one_handles_permission_error(tmp_path):
    ws = _make_workspace(tmp_path, "yugioh_puzzle_zp", "codex")
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_zp"},
        puzzle_id="yugioh_puzzle_zp",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_zp.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.side_effect = PermissionError(13, "Permission denied")
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is False
    assert rate_limited is False
    assert "launcher unrunnable" in summary
    assert "PermissionError" in summary


def test_run_one_handles_unexpected_exception(tmp_path):
    """A wholly-unexpected exception class also gets caught and folded
    into a failed result via the defensive Exception handler."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_zu", "codex")
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_zu"},
        puzzle_id="yugioh_puzzle_zu",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_zu.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    with patch("run_batch_core.subprocess.run") as mock_run:
        mock_run.side_effect = RuntimeError("disk gnomes ate the launcher")
        ok, rate_limited, summary, _, _, _ = rbc.run_one(state, 60)
    assert ok is False
    assert rate_limited is False
    assert "launcher error" in summary
    assert "RuntimeError" in summary


def test_process_workspace_never_raises(tmp_path, capsys):
    """An exception thrown anywhere inside the worker (outside run_one)
    must still be caught by process_workspace's outer try/except so the
    surrounding batch loop sees a normal return.  Failure is counted."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_zw", "codex")
    state = rbc.WorkspaceState(
        workspace=ws,
        metadata={"puzzle_id": "yugioh_puzzle_zw"},
        puzzle_id="yugioh_puzzle_zw",
        agent="codex",
        jsonl=ws / "results" / "yugioh_puzzle_zw.jsonl",
        launcher=ws / "run-codex-exec.sh",
    )
    args = type(
        "Args",
        (),
        {
            "no_preflight": True,
            "per_session_timeout_seconds": 60,
            "rate_limit_pause_seconds": 3600,
            "max_rate_limit_retries": 5,
            "five_hour_stop_pct": 80,
            "seven_day_stop_pct": 95,
        },
    )()
    batch = rbc.BatchState(agent="codex", args=args)
    # Force run_one to raise (bypasses its own catch-all).
    with patch("run_batch_core.run_one", side_effect=ValueError("kaboom")):
        rbc.process_workspace(1, 1, state, batch)  # must NOT raise
    assert batch.fail == 1
    assert batch.success == 0
    out = capsys.readouterr().out
    assert "FAILED" in out
    assert "ValueError" in out


def test_main_continues_after_single_workspace_exception(tmp_path):
    """End-to-end: when one workspace explodes, the other workspaces
    in the batch still run.  This is the user-visible promise."""
    _make_workspace(tmp_path, "yugioh_puzzle_h1", "codex")
    _make_workspace(tmp_path, "yugioh_puzzle_h2", "codex")  # this one explodes
    _make_workspace(tmp_path, "yugioh_puzzle_h3", "codex", with_outcome=True)

    call_log = []

    def side_effect(*args, **kwargs):
        # subprocess.run is called with [launcher_path] as args[0].
        launcher = args[0][0] if args and args[0] else ""
        call_log.append(launcher)
        if "yugioh_puzzle_h2" in launcher:
            raise FileNotFoundError(2, "missing", launcher)
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect)
    # rc is incidental (h1 fails its outcome check via mocked subprocess,
    # h2 fails via FileNotFoundError, so main returns 1 — both are
    # legitimate fail outcomes).  The promise we're validating is that
    # BOTH workspaces' launchers got attempted, i.e. h2's exception
    # didn't kill h1.
    assert rc in (0, 1)
    h1_called = any("yugioh_puzzle_h1" in c for c in call_log)
    h2_called = any("yugioh_puzzle_h2" in c for c in call_log)
    assert h1_called, f"h1 launcher never invoked; call_log={call_log}"
    assert h2_called, f"h2 launcher never invoked; call_log={call_log}"
    # h3 has an outcome already so it gets skipped (not launched).
    h3_called = any("yugioh_puzzle_h3" in c for c in call_log)
    assert not h3_called, "completed workspace should be skipped"


# ---------------------------------------------------------------------------
# main() — end-to-end with mocked subprocess
# ---------------------------------------------------------------------------


def _run_main_with_mocks(agent, runs_root, mock_run_side_effect, *extra_args):
    """Drive main() against a synthetic runs_root.  Mocks subprocess.run
    so we don't actually execute the launchers; mocks the HTTP probe so
    we don't hit network.  Pins --no-prep-on-demand so these tests exercise
    the historical runs_root-walking discovery path (the synthetic fake
    workspaces these tests build are what we're validating).  Without it,
    main() would default to the new --prep-on-demand path which enumerates
    from data/yugioh_bench.jsonl and ignores the fake workspaces under
    tmp_path entirely."""
    argv = ["--runs-root", str(runs_root), "--no-preflight", "--no-prep-on-demand"] + list(
        extra_args
    )
    if agent == "codex" and "--codex-model" not in extra_args:
        # Model identity is fail-fast-required for codex runs (2026-06-20), and
        # reasoning effort on the same terms since 2026-08-11.
        argv += ["--codex-model", "gpt-5.5", "--codex-reasoning-effort", "xhigh"]
    if agent == "claude" and "--claude-model" not in extra_args:
        argv += ["--claude-model", "claude-opus-4-8[1m]", "--claude-effort", "xhigh"]
    with (
        patch("run_batch_core.subprocess.run") as mock_run,
        patch("run_batch_core.fetch_usage", return_value=None),
        # Stub the environment probe like fetch_usage: it is not an agent
        # session, and these tests count sessions launched.  Returning the pin
        # keeps the version gate satisfied without shelling out.
        # Environment probes, not agent sessions -- these tests count sessions.
        patch("run_batch_core.image_server_matches_repo", return_value=(True, "stubbed")),
        patch(
            "run_batch_core.codex_cli_version",
            return_value=rbc.CODEX_PINNED_VERSION_FILE.read_text().strip()
            if rbc.CODEX_PINNED_VERSION_FILE.exists()
            else None,
        ),
    ):
        mock_run.side_effect = mock_run_side_effect
        rc = rbc.main(agent, argv)
    return rc, mock_run


def test_main_skips_done_workspaces(tmp_path, capsys):
    _make_workspace(tmp_path, "yugioh_puzzle_d1", "codex", with_outcome=True)
    _make_workspace(tmp_path, "yugioh_puzzle_d2", "codex", with_outcome=True)

    def side_effect(*args, **kwargs):
        # Should never be called — both workspaces already done.
        raise AssertionError("subprocess.run should not be called for done workspaces")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect)
    assert rc == 0
    assert mock_run.call_count == 0
    out = capsys.readouterr().out
    assert "2 done, 0 pending" in out


def test_main_runs_pending_workspaces(tmp_path, capsys):
    pending_ws = _make_workspace(tmp_path, "yugioh_puzzle_p1", "codex")
    _make_workspace(tmp_path, "yugioh_puzzle_p2", "codex", with_outcome=True)

    def side_effect(*args, **kwargs):
        # When the launcher is "run", create the outcome event so
        # has_outcome flips True post-run.
        (pending_ws / "results" / "yugioh_puzzle_p1.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect)
    assert rc == 0
    assert mock_run.call_count == 1
    out = capsys.readouterr().out
    assert "1 done, 1 pending" in out
    assert "yugioh_puzzle_p1 DONE" in out


def test_main_idempotent_re_invocation(tmp_path, capsys):
    """Running the script twice should produce the same final state.
    Second invocation must skip the now-completed workspace."""
    ws = _make_workspace(tmp_path, "yugioh_puzzle_i1", "codex")

    def first_run_side_effect(*args, **kwargs):
        (ws / "results" / "yugioh_puzzle_i1.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, first_run_side_effect)
    assert rc == 0
    assert mock_run.call_count == 1

    # Second invocation: outcome event is now present so workspace is done
    def second_run_side_effect(*args, **kwargs):
        raise AssertionError("subprocess.run should not be called on re-invocation")

    rc2, mock_run2 = _run_main_with_mocks("codex", tmp_path, second_run_side_effect)
    assert rc2 == 0
    assert mock_run2.call_count == 0
    out = capsys.readouterr().out
    assert "nothing to do" in out


def test_main_dry_run_does_not_invoke_subprocess(tmp_path, capsys):
    _make_workspace(tmp_path, "yugioh_puzzle_dr1", "codex")

    def side_effect(*args, **kwargs):
        raise AssertionError("subprocess.run should not be called in --dry-run")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect, "--dry-run")
    assert rc == 0
    assert mock_run.call_count == 0
    out = capsys.readouterr().out
    assert "pending [ready]" in out


def test_main_concurrency_threadpool(tmp_path, capsys):
    """When --concurrency > 1, all workspaces should still be processed
    and the count of subprocess.run calls should match."""
    workspaces = []
    for i in range(4):
        ws = _make_workspace(tmp_path, f"yugioh_puzzle_c{i}", "codex")
        workspaces.append(ws)

    call_count = [0]

    def side_effect(argv, **kwargs):
        # Find which workspace this call is for via the launcher path
        call_count[0] += 1
        for ws in workspaces:
            if str(ws / "run-codex-exec.sh") == argv[0]:
                (ws / "results" / f"{ws.name.split('-2026')[0]}.jsonl").write_text(
                    '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
                )
                break
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect, "--concurrency", "2")
    assert rc == 0
    assert call_count[0] == 4
    # All four should now be done
    for ws in workspaces:
        jsonl = list((ws / "results").glob("*.jsonl"))
        assert len(jsonl) == 1
        text = jsonl[0].read_text()
        assert '"outcome"' in text


def test_main_no_workspaces_returns_1(tmp_path, capsys):
    """No workspaces under runs_root → exit code 1 + stderr message."""
    rc, _ = _run_main_with_mocks("codex", tmp_path, lambda *a, **kw: None)
    assert rc == 1
    err = capsys.readouterr().err
    assert "no codex workspaces found" in err


# ---------------------------------------------------------------------------
# Filter flags: --limit, --offset, --only, --puzzle-ids
# ---------------------------------------------------------------------------


def _make_pending_codex(tmp_path: Path, n: int) -> list[Path]:
    """Build N pending codex workspaces, returns the workspace dirs."""
    return [_make_workspace(tmp_path, f"yugioh_puzzle_f{i:02d}", "codex") for i in range(n)]


def _ran_puzzle_ids(mock_run) -> list[str]:
    """Pull the puzzle_id (from launcher path's parent dir name) for each
    subprocess.run call mock_run received."""
    out = []
    for call in mock_run.call_args_list:
        argv = call.args[0]
        # argv[0] is path/to/<workspace>/run-codex-exec.sh
        ws = Path(argv[0]).parent
        # workspace name format: yugioh_puzzle_<id>-<ts>-codex
        # extract puzzle id (everything before the timestamp split)
        name = ws.name
        # Split by "-2026" (timestamp prefix) and take the part before
        pid = name.split("-2026")[0]
        out.append(pid)
    return out


def test_limit_caps_processed_count(tmp_path):
    _make_pending_codex(tmp_path, 5)

    def side_effect(argv, **kwargs):
        ws = Path(argv[0]).parent
        # Mark this workspace done by writing an outcome event
        pid = ws.name.split("-2026")[0]
        (ws / "results" / f"{pid}.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect, "--limit", "2")
    assert rc == 0
    assert mock_run.call_count == 2


def test_offset_skips_first_n(tmp_path):
    _make_pending_codex(tmp_path, 5)

    def side_effect(argv, **kwargs):
        ws = Path(argv[0]).parent
        pid = ws.name.split("-2026")[0]
        (ws / "results" / f"{pid}.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect, "--offset", "3")
    assert rc == 0
    # Skipped 3 of 5 → processed 2
    assert mock_run.call_count == 2
    ran = _ran_puzzle_ids(mock_run)
    # Workspaces are sorted alphabetically (ws f00..f04); offset=3 means
    # f03 + f04 get processed.
    assert set(ran) == {"yugioh_puzzle_f03", "yugioh_puzzle_f04"}


def test_offset_plus_limit(tmp_path):
    _make_pending_codex(tmp_path, 5)

    def side_effect(argv, **kwargs):
        ws = Path(argv[0]).parent
        pid = ws.name.split("-2026")[0]
        (ws / "results" / f"{pid}.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks(
        "codex", tmp_path, side_effect, "--offset", "1", "--limit", "2"
    )
    assert rc == 0
    assert mock_run.call_count == 2
    ran = _ran_puzzle_ids(mock_run)
    assert set(ran) == {"yugioh_puzzle_f01", "yugioh_puzzle_f02"}


def test_only_single_puzzle_id(tmp_path):
    _make_pending_codex(tmp_path, 5)

    def side_effect(argv, **kwargs):
        ws = Path(argv[0]).parent
        pid = ws.name.split("-2026")[0]
        (ws / "results" / f"{pid}.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks(
        "codex", tmp_path, side_effect, "--only", "yugioh_puzzle_f02"
    )
    assert rc == 0
    assert mock_run.call_count == 1
    assert _ran_puzzle_ids(mock_run) == ["yugioh_puzzle_f02"]


def test_puzzle_ids_comma_separated(tmp_path):
    _make_pending_codex(tmp_path, 5)

    def side_effect(argv, **kwargs):
        ws = Path(argv[0]).parent
        pid = ws.name.split("-2026")[0]
        (ws / "results" / f"{pid}.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks(
        "codex",
        tmp_path,
        side_effect,
        "--puzzle-ids",
        "yugioh_puzzle_f00,yugioh_puzzle_f04",
    )
    assert rc == 0
    assert mock_run.call_count == 2
    assert set(_ran_puzzle_ids(mock_run)) == {"yugioh_puzzle_f00", "yugioh_puzzle_f04"}


def test_only_with_offset_and_limit_and_concurrency(tmp_path):
    """Filter combinations compose with concurrency dispatch."""
    _make_pending_codex(tmp_path, 6)

    def side_effect(argv, **kwargs):
        ws = Path(argv[0]).parent
        pid = ws.name.split("-2026")[0]
        (ws / "results" / f"{pid}.jsonl").write_text(
            '{"type":"outcome","termination":"game_over","game_over":true,"winner":0}\n'
        )
        return MagicMock(returncode=0, stdout="", stderr="")

    rc, mock_run = _run_main_with_mocks(
        "codex",
        tmp_path,
        side_effect,
        "--puzzle-ids",
        "yugioh_puzzle_f00,yugioh_puzzle_f02,yugioh_puzzle_f04",
        "--offset",
        "1",
        "--limit",
        "1",
        "--concurrency",
        "2",
    )
    # 3 ids selected → offset 1 → 2 left → limit 1 → 1 processed
    assert rc == 0
    assert mock_run.call_count == 1
    # f02 (the middle one of the 3 selected, after dropping f00)
    assert _ran_puzzle_ids(mock_run) == ["yugioh_puzzle_f02"]


def test_limit_zero_is_a_noop(tmp_path):
    _make_pending_codex(tmp_path, 3)

    def side_effect(argv, **kwargs):
        raise AssertionError("limit=0 should run nothing")

    rc, mock_run = _run_main_with_mocks("codex", tmp_path, side_effect, "--limit", "0")
    assert rc == 0
    assert mock_run.call_count == 0


# ---------------------------------------------------------------------------
# normalise_codex_usage — window classification
#
# Wire shape per codex-backend's OpenAPI models (RateLimitStatusDetails /
# RateLimitWindowSnapshot): both windows are double-optional (absent OR null)
# and each declares its own limit_window_seconds.  Slot position carries no
# duration guarantee, so classification must key off the declared duration.
# ---------------------------------------------------------------------------
_FIVE_H = 5 * 3600
_SEVEN_D = 7 * 24 * 3600


def _window(used_percent, seconds, reset_at=1893456000, reset_after=None):
    w = {
        "used_percent": used_percent,
        "limit_window_seconds": seconds,
        "reset_at": reset_at,
    }
    if reset_after is not None:
        w["reset_after_seconds"] = reset_after
    return w


def test_codex_usage_classic_two_window_payload():
    """The historical shape: 5h in primary, 7d in secondary."""
    out = rbc.normalise_codex_usage(
        {
            "rate_limit": {
                "allowed": True,
                "limit_reached": False,
                "primary_window": _window(42, _FIVE_H),
                "secondary_window": _window(5, _SEVEN_D),
            }
        }
    )
    assert out["five_hour"]["utilization"] == 42
    assert out["seven_day"]["utilization"] == 5
    assert out["five_hour"]["window_seconds"] == float(_FIVE_H)


def test_codex_usage_weekly_only_in_primary_slot():
    """OpenAI removed the rolling 5-hour limit in July 2026.  If the surviving
    weekly window arrives in the PRIMARY slot, a positional reading would gate
    it against the 5-hour threshold — the bug this classification prevents."""
    out = rbc.normalise_codex_usage(
        {
            "rate_limit": {
                "allowed": True,
                "limit_reached": False,
                "primary_window": _window(63, _SEVEN_D),
            }
        }
    )
    assert "five_hour" not in out
    assert out["seven_day"]["utilization"] == 63
    # 63% weekly must not trip a 60% short-window threshold...
    assert rbc.usage_preflight_pause_seconds(out, 60, 80, 3600) is None
    # ...but must trip its own.
    assert rbc.usage_preflight_pause_seconds(out, 60, 50, 3600) is not None


def test_codex_usage_weekly_only_in_secondary_slot():
    """The same payload with the weekly window left in its historical slot."""
    out = rbc.normalise_codex_usage(
        {"rate_limit": {"allowed": True, "secondary_window": _window(63, _SEVEN_D)}}
    )
    assert "five_hour" not in out
    assert out["seven_day"]["utilization"] == 63


def test_codex_usage_explicit_nulls_and_empty():
    """Both windows are double-optional: null is as valid as absent."""
    assert (
        rbc.normalise_codex_usage(
            {"rate_limit": {"primary_window": None, "secondary_window": None}}
        )
        is None
    )
    assert rbc.normalise_codex_usage({}) is None
    assert rbc.normalise_codex_usage({"rate_limit": {}}) is None


def test_codex_usage_falls_back_to_slot_order_without_durations():
    """Older backends omit limit_window_seconds; keep the historical reading."""
    out = rbc.normalise_codex_usage(
        {
            "rate_limit": {
                "primary_window": {"used_percent": 10, "reset_at": 1893456000},
                "secondary_window": {"used_percent": 20, "reset_at": 1893456000},
            }
        }
    )
    assert out["five_hour"]["utilization"] == 10
    assert out["seven_day"]["utilization"] == 20


def test_codex_usage_prefers_relative_reset_countdown():
    """reset_after_seconds is immune to host-vs-backend clock skew."""
    out = rbc.normalise_codex_usage(
        {"rate_limit": {"primary_window": _window(99, _FIVE_H, reset_after=1234)}}
    )
    assert out["five_hour"]["resets_in_seconds"] == 1234.0
    result = rbc.usage_preflight_pause_seconds(out, 80, 95, 3600)
    assert result is not None
    pause, reason = result
    assert pause == 1234.0
    assert "resets in 1234s" in reason


def test_weekly_only_payload_is_still_gating_capable():
    """A single-window response must not read as a probe failure — that would
    hard-error the sweep at startup under the required preflight gate."""
    out = rbc.normalise_codex_usage({"rate_limit": {"primary_window": _window(63, _SEVEN_D)}})
    assert rbc._usage_is_gating_capable(out) is True


def test_codex_usage_live_shape_2026_07_27():
    """The real post-removal payload, captured from the live endpoint.

    OpenAI put the surviving WEEKLY window in the PRIMARY slot and set
    secondary to null.  Under the old positional read this exact response
    would have been labelled five_hour and gated against
    --five-hour-stop-pct: at run-sweep's defaults the sweep would pause
    whenever weekly usage crossed 60%, and the 80% weekly threshold it was
    actually configured with would never have applied.
    """
    payload = {
        "rate_limit": {
            "allowed": True,
            "limit_reached": False,
            "primary_window": {
                "used_percent": 3,
                "limit_window_seconds": 604800,
                "reset_after_seconds": 545321,
                "reset_at": 1785637330,
            },
            "secondary_window": None,
        }
    }
    out = rbc.normalise_codex_usage(payload)
    assert out == {
        "seven_day": {
            "utilization": 3,
            "resets_at": "2026-08-02T02:22:10+00:00",
            "resets_in_seconds": 545321.0,
            "window_seconds": 604800.0,
        }
    }
    assert rbc._usage_is_gating_capable(out) is True
    # 3% weekly: nothing trips, and crucially the short-window threshold is
    # not applied to it.
    assert rbc.usage_preflight_pause_seconds(out, 60, 80, 3600) is None


# ---------------------------------------------------------------------------
# --dry-run must preview the set that would actually run
# ---------------------------------------------------------------------------
def _fake_workspace(runs_root, agent, pid):
    ws = runs_root / agent / pid
    ws.mkdir(parents=True)
    (ws / "metadata.json").write_text(json.dumps({"puzzle_id": pid, "agent": agent}))
    (ws / f"run-{agent}-exec.sh").write_text("#!/bin/sh\n")
    return ws


def _dry_run(capsys, tmp_path, *extra):
    runs = tmp_path / "runs"
    for i in range(5):
        _fake_workspace(runs, "codex", f"yugioh_puzzle_{i:08x}")
    rc = rbc.main(
        "codex",
        [
            "--dry-run",
            "--no-prep-on-demand",
            "--runs-root",
            str(runs),
            "--results-root",
            str(tmp_path / "results"),
            *extra,
        ],
    )
    assert rc == 0
    out = capsys.readouterr().out
    return [ln.split(":")[-1].strip() for ln in out.splitlines() if "pending [" in ln], out


def test_dry_run_lists_everything_by_default(tmp_path, capsys):
    listed, _ = _dry_run(capsys, tmp_path)
    assert len(listed) == 5


def test_dry_run_honours_limit(tmp_path, capsys):
    """`--limit 2 --dry-run` previewed all 216 puzzles: the filters ran after
    the preview printed.  A dry run that disagrees with the real run is worse
    than no dry run."""
    listed, out = _dry_run(capsys, tmp_path, "--limit", "2")
    assert len(listed) == 2
    assert "selecting 2 of 5 pending" in out
    assert "3 deferred" in out


def test_dry_run_honours_offset_and_limit_together(tmp_path, capsys):
    listed, _ = _dry_run(capsys, tmp_path, "--offset", "1", "--limit", "2")
    assert listed == ["yugioh_puzzle_00000001", "yugioh_puzzle_00000002"]


def test_dry_run_honours_only(tmp_path, capsys):
    listed, _ = _dry_run(capsys, tmp_path, "--only", "yugioh_puzzle_00000003")
    assert listed == ["yugioh_puzzle_00000003"]


def test_dry_run_honours_puzzle_ids(tmp_path, capsys):
    listed, _ = _dry_run(
        capsys, tmp_path, "--puzzle-ids", "yugioh_puzzle_00000000,yugioh_puzzle_00000004"
    )
    assert listed == ["yugioh_puzzle_00000000", "yugioh_puzzle_00000004"]


# ---------------------------------------------------------------------------
# detect_rate_limit across CLI vocabularies
#
# Stage 2 strips every JSON line, so any error event stage 1 fails to classify
# is discarded rather than reaching the regex.  Codex reports quota exhaustion
# as exactly such an event, which is how a sweep against an exhausted weekly
# window burned ~50 puzzles as 1-3s zero-call failures instead of pausing.
# ---------------------------------------------------------------------------
CODEX_QUOTA_LOG = (
    '{"type":"thread.started","thread_id":"019fa649"}\n'
    '{"type":"item.completed","item":{"id":"item_0","type":"error","message":'
    '"`[features].codex_hooks` is deprecated. Use `[features].hooks` instead."}}\n'
    '{"type":"turn.started"}\n'
    '{"type":"error","message":"You\'ve hit your usage limit. Visit '
    "https://chatgpt.com/codex/settings/usage to purchase more credits or try "
    'again at Aug 2nd, 2026 12:22 PM."}\n'
    '{"type":"turn.failed","error":{"message":"You\'ve hit your usage limit. '
    "Visit https://chatgpt.com/codex/settings/usage to purchase more credits or "
    'try again at Aug 2nd, 2026 12:22 PM."}}\n'
)


def test_detects_codex_quota_exhaustion():
    assert rbc.detect_rate_limit(CODEX_QUOTA_LOG, "") is True


def test_detects_codex_quota_from_the_nested_turn_failed_alone():
    """The flat {"type":"error"} line and the nested {"error":{"message":}} one
    must each be sufficient — a truncated log may carry only one."""
    flat = '{"type":"error","message":"You\'ve hit your usage limit."}\n'
    nested = '{"type":"turn.failed","error":{"message":"You\'ve hit your usage limit."}}\n'
    assert rbc.detect_rate_limit(flat, "") is True
    assert rbc.detect_rate_limit(nested, "") is True


def test_codex_non_quota_error_is_not_a_rate_limit():
    """A deprecation warning is error-shaped but says nothing about quota."""
    log = (
        '{"type":"thread.started"}\n'
        '{"type":"error","message":"`[features].codex_hooks` is deprecated."}\n'
        '{"type":"turn.failed","error":{"message":"tool call failed: bad argument"}}\n'
    )
    assert rbc.detect_rate_limit(log, "") is False


def test_claude_informational_rate_limit_event_still_does_not_false_positive():
    """The regression the structured pass exists to prevent: claude emits this
    on every healthy session, and matching the FIELD NAME triggered global
    pauses on successful runs."""
    log = (
        '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed",'
        '"rateLimitType":"five_hour","overageStatus":"rejected"}}\n'
        '{"type":"result","is_error":false,"result":"done"}\n'
    )
    assert rbc.detect_rate_limit(log, "") is False


def test_claude_denied_rate_limit_event_still_detected():
    log = (
        '{"type":"rate_limit_event","rate_limit_info":{"status":"denied",'
        '"rateLimitType":"seven_day"}}\n'
    )
    assert rbc.detect_rate_limit(log, "") is True


def test_claude_error_result_still_detected():
    log = '{"type":"result","is_error":true,"result":"You have hit your usage limit"}\n'
    assert rbc.detect_rate_limit(log, "") is True


def test_plain_text_and_stderr_paths_unaffected():
    assert rbc.detect_rate_limit("some output\n429 Too Many Requests\n", "") is True
    assert rbc.detect_rate_limit("", "quota exceeded") is True
    assert rbc.detect_rate_limit("all good\n", "") is False


def test_message_extraction_ignores_structural_field_names():
    """_event_message_text follows message-ish KEYS only, so an event whose
    field names contain 'rate_limit' cannot match on the name alone."""
    ev = {"type": "custom", "rate_limit_info": {"status": "allowed"}, "message": "fine"}
    assert "rate_limit" not in rbc._event_message_text(ev)
    assert rbc._event_message_text(ev) == "fine"


# ---------------------------------------------------------------------------
# Weekly gate as a linear ramp (2026-08-11)
# ---------------------------------------------------------------------------
# Unused weekly quota is lost at the reset, so a flat cap is the wrong shape:
# too permissive on day one, too strict on the last day.
def _wk(util, remaining_hours):
    return {"seven_day": {"utilization": util, "resets_in_seconds": remaining_hours * 3600}}


def test_ramp_is_conservative_at_the_top_of_the_week():
    win = {"resets_in_seconds": rbc.SEVEN_DAY_WINDOW_SECONDS}
    now = dt.datetime.now(dt.UTC)
    assert rbc.seven_day_ramp_stop_pct(win, 50, 100, now) == pytest.approx(50.0)


def test_ramp_reaches_the_ceiling_at_the_reset():
    now = dt.datetime.now(dt.UTC)
    assert rbc.seven_day_ramp_stop_pct({"resets_in_seconds": 0}, 50, 100, now) == pytest.approx(
        100.0
    )


def test_ramp_is_linear_in_elapsed_time():
    now = dt.datetime.now(dt.UTC)
    half = rbc.SEVEN_DAY_WINDOW_SECONDS / 2
    assert rbc.seven_day_ramp_stop_pct({"resets_in_seconds": half}, 50, 100, now) == pytest.approx(
        75.0
    )
    quarter_left = rbc.SEVEN_DAY_WINDOW_SECONDS / 4
    assert rbc.seven_day_ramp_stop_pct(
        {"resets_in_seconds": quarter_left}, 50, 100, now
    ) == pytest.approx(87.5)


def test_ramp_falls_back_to_the_conservative_end_without_a_reset_time():
    """Guessing the permissive end on missing data spends the budget by accident."""
    now = dt.datetime.now(dt.UTC)
    assert rbc.seven_day_ramp_stop_pct({}, 50, 100, now) == pytest.approx(50.0)


def test_ramp_gates_early_week_usage_that_a_flat_80_would_allow():
    # 60% used with the whole week ahead: fine under a flat 80, paused under the ramp.
    usage = _wk(60.0, rbc.SEVEN_DAY_WINDOW_SECONDS / 3600)
    assert rbc.usage_preflight_pause_seconds(usage, 100, 80, 3600) is None
    ramped = rbc.usage_preflight_pause_seconds(usage, 100, 80, 3600, (50.0, 100.0))
    assert ramped is not None and "seven_day" in ramped[1]


def test_ramp_releases_late_week_usage_that_a_flat_80_would_block():
    # 90% used with 3h left: blocked by a flat 80, allowed by the ramp, because
    # the alternative to spending it is throwing it away at the reset.
    usage = _wk(90.0, 3)
    assert rbc.usage_preflight_pause_seconds(usage, 100, 80, 3600) is not None
    assert rbc.usage_preflight_pause_seconds(usage, 100, 80, 3600, (50.0, 100.0)) is None


# ---------------------------------------------------------------------------
# ...but never past the hard weekly ceiling (2026-08-18)
# ---------------------------------------------------------------------------
# The ramp reaches for the last of the weekly window, and that window is shared
# with interactive work.  A sweep is the one consumer that can wait for the
# reset, so it yields the top of the window rather than racing for it.
def test_the_ceiling_stops_a_ramp_that_would_otherwise_reach_100():
    # 1h left: the raw ramp would allow ~99.7%, the ceiling holds it to 95.
    usage = _wk(96.0, 1)
    assert (
        rbc.seven_day_ramp_stop_pct(usage["seven_day"], 50, 100, dt.datetime.now(dt.UTC))
        > rbc.SEVEN_DAY_HARD_CEILING_PCT
    )
    result = rbc.usage_preflight_pause_seconds(usage, 100, 80, 3600, (50.0, 100.0))
    assert result is not None and "seven_day" in result[1]


def test_the_ceiling_also_clamps_a_flat_gate_set_above_it():
    """The rule is about weekly utilisation, not about which gate produced it."""
    usage = _wk(96.0, 1)
    assert rbc.usage_preflight_pause_seconds(usage, 100, 100, 3600) is not None


def test_below_the_ceiling_the_ramp_still_governs():
    """The ceiling is a cap, not a replacement -- it must not gate work the
    ramp would have allowed."""
    usage = _wk(90.0, 3)
    assert rbc.usage_preflight_pause_seconds(usage, 100, 80, 3600, (50.0, 100.0)) is None


def test_the_weekly_ceiling_does_not_touch_the_five_hour_window():
    """The 5h window refills every five hours, so spending it to the top costs
    only the next few hours -- the ceiling is weekly-only."""
    far = "2099-01-01T00:00:00+00:00"
    usage = {
        "five_hour": {"utilization": 99.0, "resets_at": far},
        "seven_day": {"utilization": 10.0, "resets_at": far},
    }
    assert rbc.usage_preflight_pause_seconds(usage, 100, 100, 3600) is None


def test_ramp_never_makes_the_five_hour_window_more_permissive():
    """The ramp is weekly-only; the 5h gate keeps its measured-safe value."""
    usage = {
        "five_hour": {"utilization": 70.0, "resets_in_seconds": 900},
        "seven_day": {"utilization": 10.0, "resets_in_seconds": 3600},
    }
    result = rbc.usage_preflight_pause_seconds(usage, 60, 80, 3600, (50.0, 100.0))
    assert result is not None and "five_hour" in result[1]


# ---------------------------------------------------------------------------
# Rate-limit detection must ignore Rust tracing (2026-08-13)
# ---------------------------------------------------------------------------
# RUST_LOG was turned up so the harness would be observable.  It also put the
# routine app-server telemetry event `account/rateLimits/updated` into every
# log, and the quota regex matched it -- reporting a healthy session as
# rate-limited and stopping a sweep for no reason.
_TELEMETRY = (
    "2026-08-13T04:23:42.745477Z TRACE codex_app_server::outgoing_message: "
    "app-server event: account/rateLimits/updated targeted_connections=1"
)


def test_routine_ratelimit_telemetry_is_not_a_rate_limit():
    assert rbc.detect_rate_limit(_TELEMETRY, "") is False
    assert rbc.detect_rate_limit("", _TELEMETRY) is False


def test_tracing_lines_at_every_level_are_ignored():
    for level in ("TRACE", "DEBUG", "INFO", "WARN", "ERROR"):
        line = f"2026-08-13T04:23:42.745477Z {level} some_crate::mod: rate limit exceeded 429"
        assert rbc.detect_rate_limit(line, "") is False, f"{level} tracing line matched"


def test_a_real_quota_error_is_still_detected():
    """The fix must not blind the detector to the thing it exists for."""
    assert (
        rbc.detect_rate_limit(
            '{"type":"error","message":"You have hit your usage limit. Try again at Aug 2nd, 2026"}',
            "",
        )
        is True
    )


# ---------------------------------------------------------------------------
# Compaction is NORMAL operation, not a failure (2026-08-14)
# ---------------------------------------------------------------------------
# It behaves as it did in the gpt-5.5 runs, which compacted on 38 and 53
# puzzles and carried on to ordinary outcomes.  An earlier version of this
# file asserted the opposite -- that a compaction attempt was terminal -- which
# would have mislabelled any unrelated later failure in a compacted session as
# context exhaustion, and those are common once compaction works.
_COMPACT_TRACE = (
    "2026-08-13T16:56:06Z TRACE endpoint_session.execute_with"
    '{http.method=POST api.path="responses/compact"}: codex_otel.trace_safe: '
    "http.response.status_code=200"
)


def test_compaction_is_not_a_failure_kind():
    assert "context_compaction" not in rbc.TERMINAL_FAILURE_KINDS
    assert rbc.classify_failure(_COMPACT_TRACE, "") != "context_compaction"


@pytest.mark.parametrize(
    "underlying",
    [
        '{"error":{"message":"You have hit your limit, resets 14:00"}}',
        "HTTP 502 Bad Gateway",
        "not logged in",
    ],
    ids=["quota", "server", "auth"],
)
def test_compaction_does_not_change_a_session_failure_kind(underlying):
    """The whole point: compaction must not mask why a session actually died.

    Asserted as an invariant rather than against a fixed expected value, so it
    keeps holding if the classifier's buckets are ever renamed.
    """
    without = rbc.classify_failure(underlying, "")
    with_compaction = rbc.classify_failure(_COMPACT_TRACE + "\n" + underlying, "")
    assert with_compaction == without, (
        f"compaction changed the verdict: {without} -> {with_compaction}"
    )


def test_the_compaction_detector_survives_for_the_post_hoc_scorer():
    """Detection is still needed to score the strict arm; only the retry
    coupling is gone."""
    assert rbc.COMPACTION_RE.search(_COMPACT_TRACE)
    assert not rbc.COMPACTION_RE.search('{"type":"item.completed"}')


# ---------------------------------------------------------------------------
# An MCP server that never starts is a HOST fault, not a model result
# ---------------------------------------------------------------------------
# gpt-5.6-luna run 2 (2026-08-16) lost its entire cold-start batch this way.
# Four container-creates fired inside two seconds; macOS podman (client ->
# Linux VM over an HTTP socket) dropped the request bodies; the MCP stdio
# servers never came up; no game tools were registered; and the model --
# correctly -- reported it could not play.  Read naively that is four models
# declining to act.  All three strings below are verbatim from those logs.
_PODMAN_CREATE_RACE = (
    "MCP server stderr (podman): Error: Post "
    '"http://d/v6.1.0/libpod/containers/create": '
    "http: ContentLength=1763 with Body length 0"
)
_MCP_HANDSHAKE_FAIL = (
    "failed to initialize MCP client during shutdown: MCP startup failed: "
    "handshaking with MCP server failed: connection closed: initialize response"
)
_MCP_NO_TOOLS = (
    "Cannot issue direct get_briefing: MCP server initialization failed before tool registration."
)


@pytest.mark.parametrize(
    "log",
    [_PODMAN_CREATE_RACE, _MCP_HANDSHAKE_FAIL, _MCP_NO_TOOLS],
    ids=["container-create-race", "handshake-closed", "tools-never-registered"],
)
def test_mcp_never_started_is_its_own_failure_kind(log):
    assert rbc.classify_failure(log, "") == "mcp_unavailable"


def test_mcp_unavailable_is_retryable_not_terminal():
    """The session reveals nothing about the model, so it must be re-attempted
    rather than recorded as that puzzle's result."""
    assert "mcp_unavailable" not in rbc.TERMINAL_FAILURE_KINDS


# codex emits this on every healthy session once RUST_LOG tracing is on.  It
# is telemetry about the quota, not a denial -- the same distinction
# detect_rate_limit already drew, which classify_failure did not, so every
# traced failure came back "rate_limited" whatever had actually killed it.
_RATE_LIMIT_TELEMETRY = (
    "2026-08-16T15:47:38.405686Z TRACE codex_app_server::outgoing_message: "
    "app-server event: account/rateLimits/updated targeted_connections=1"
)


def test_quota_telemetry_is_not_a_rate_limit_verdict():
    assert rbc.classify_failure(_RATE_LIMIT_TELEMETRY, "") != "rate_limited"


def test_quota_telemetry_does_not_mask_the_real_failure_kind():
    assert (
        rbc.classify_failure(_RATE_LIMIT_TELEMETRY + "\n" + _MCP_HANDSHAKE_FAIL, "")
        == "mcp_unavailable"
    )
    assert rbc.classify_failure(_RATE_LIMIT_TELEMETRY + "\nnot logged in", "") == "auth_error"


def test_a_real_quota_message_still_classifies_as_a_quota_hit():
    """The strip must not blind the classifier to the thing it exists for."""
    assert rbc.classify_failure("You have hit your limit · resets 14:00", "") == "quota_hit"


# ---------------------------------------------------------------------------
# Launcher spawns are spaced so the container-create burst can't race
# ---------------------------------------------------------------------------
def test_launch_slots_are_spaced(monkeypatch):
    import threading
    import time

    monkeypatch.setattr(rbc, "LAUNCH_SPACING_SECONDS", 0.2)
    monkeypatch.setattr(rbc, "_LAST_LAUNCH_AT", 0.0)

    t0 = time.monotonic()
    offsets: list[float] = []
    lock = threading.Lock()

    def worker() -> None:
        rbc._await_launch_slot()
        with lock:
            offsets.append(time.monotonic() - t0)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    offsets.sort()
    assert len(offsets) == 4
    # strict=False is required, not incidental: the two sequences differ in
    # length by one by construction, so strict=True would raise here.
    for earlier, later in zip(offsets, offsets[1:], strict=False):
        assert later - earlier >= 0.19, f"spawns only {later - earlier:.3f}s apart"


def test_launch_spacing_can_be_disabled(monkeypatch):
    """Zero spacing must be a genuine no-op, not a zero-length sleep loop --
    it's the escape hatch for hosts that don't have the race."""
    import time

    monkeypatch.setattr(rbc, "LAUNCH_SPACING_SECONDS", 0.0)
    monkeypatch.setattr(rbc, "_LAST_LAUNCH_AT", time.monotonic())
    t0 = time.monotonic()
    rbc._await_launch_slot()
    assert time.monotonic() - t0 < 0.05
