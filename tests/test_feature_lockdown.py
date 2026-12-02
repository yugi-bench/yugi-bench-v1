"""The codex feature lockdown must stay deny-by-default across CLI upgrades.

This is a regression test for the 2026-08-10 audit, which found six
capabilities running enabled (browser_use, browser_use_external, computer_use,
code_mode_host, plugins, image_generation, remote_compaction_v2) because they
shipped after the hand-written blocklist was authored. The config parsed
cleanly the whole time, so nothing failed and nobody looked.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

CODEX_DIR = Path(__file__).resolve().parent.parent / "agent-mcp-eval" / "codex"
TEMPLATE = CODEX_DIR / "restrictions.toml.template"
CHECKER = CODEX_DIR / "check-feature-lockdown.py"

# Capabilities that would be a benchmark-validity breach if ever re-enabled:
# a solution-lookup path, a host shell, or context rewritten mid-solve.
MUST_BE_OFF = [
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "in_app_browser",
    "computer_use",
    "shell_tool",
    "unified_exec",
    "code_mode",
    "code_mode_host",
    "plugins",
    "remote_plugin",
    "hooks",
    "multi_agent",
    "apps",
    # Multi-agent play on a single-agent benchmark.  collaboration_modes is
    # `removed`-stage yet still ENABLED by default, and on 2026-08-12 a luna
    # puzzle used it to spawn_agent a helper and hand it the game state -- a
    # surface no other engine in the results table had.
    "collaboration_modes",
    "multi_agent_v2",
    "enable_fanout",
]


def _features_section() -> dict[str, bool]:
    body, inside = {}, False
    for line in TEMPLATE.read_text().splitlines():
        s = line.strip()
        if s.startswith("["):
            inside = s == "[features]"
            continue
        if not inside or not s or s.startswith("#"):
            continue
        m = re.match(r"^([a-z0-9_]+)\s*=\s*(true|false)$", s)
        if m:
            body[m.group(1)] = m.group(2) == "true"
    return body


def test_template_has_a_features_section():
    assert _features_section(), "no [features] flags parsed from the template"


@pytest.mark.parametrize("flag", MUST_BE_OFF)
def test_capability_flag_is_disabled(flag):
    """Each named capability is explicitly false -- absent is NOT good enough.

    An unset flag inherits the CLI default, and every one of these defaults to
    true, which is exactly how the original rot happened.
    """
    feats = _features_section()
    assert flag in feats, f"{flag} is not set at all; it would inherit the CLI default (true)"
    assert feats[flag] is False, f"{flag} is set true"


def test_only_allowlisted_flags_are_enabled():
    """Deny-by-default, with an explicit and reasoned allowlist.

    remote_compaction_v2 is on because disabling it does not measure
    "no compaction" -- it breaks the run (see the template). The strict score
    is recovered post hoc from the same results.
    """
    allowed = {"remote_compaction_v2"}
    enabled = {k for k, v in _features_section().items() if v}
    assert enabled <= allowed, f"non-allowlisted flags enabled: {sorted(enabled - allowed)}"


def test_the_allowlist_stays_small():
    """A growing allowlist is deny-by-default rotting back into a blocklist."""
    enabled = {k for k, v in _features_section().items() if v}
    assert len(enabled) <= 2, f"allowlist has grown to {sorted(enabled)}"


def test_sandbox_is_not_silently_downgraded():
    """`default_permissions` must stay absent.

    Setting it alongside sandbox_mode is documented as unsupported, and in
    practice it wins -- which is what pinned every codex sweep to date at
    `sandbox: read-only` with writable_roots never applied.
    """
    for line in TEMPLATE.read_text().splitlines():
        assert not line.strip().startswith("default_permissions"), (
            "default_permissions is back; it overrides sandbox_mode and "
            "downgrades the sandbox to read-only"
        )


@pytest.mark.skipif(shutil.which("codex") is None, reason="codex CLI not installed")
def test_lockdown_matches_installed_cli():
    """Fails when the CLI ships a flag the template does not set."""
    out = subprocess.run(
        ["python3", str(CHECKER), "--check"], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, f"lockdown drift:\n{out.stdout}\n{out.stderr}"


# --- Mandatory model + effort (2026-08-11) ---------------------------------
# Nothing in the harness may fall back to a default for either: both are part
# of the system under measurement, and the claude sweep was already corrupted
# once by an unpinned model silently tracking the account default across a
# version change mid-sweep (2026-06-16).

RUN_SWEEP = CODEX_DIR / "run-sweep.sh"
CODEX_PREP = CODEX_DIR / "prep-session.sh"
CLAUDE_DIR = CODEX_DIR.parent / "claude"


def test_codex_template_pins_effort_via_sentinel():
    txt = TEMPLATE.read_text()
    assert 'model_reasoning_effort = "__CODEX_REASONING_EFFORT__"' in txt
    assert 'model_reasoning_effort = "xhigh"' not in txt, "hardcoded effort is back"


def test_no_hardcoded_model_defaults():
    # `${CODEX_MODEL:-}` (bare, for an emptiness test) is fine; what must never
    # come back is a VALUE default like `${CODEX_MODEL:-gpt-5.5}`.
    sweep = RUN_SWEEP.read_text()
    for var in ("CODEX_MODEL", "CODEX_REASONING_EFFORT"):
        assert not re.search(rf"\$\{{{var}:-[^}}\s]", sweep), f"run-sweep has a {var} default again"
    launcher = (CLAUDE_DIR / "exec-launcher.sh").read_text()
    assert '--model "claude-opus-4-8[1m]"' not in launcher, "claude model is hardcoded again"
    assert '--model "$CLAUDE_MODEL"' in launcher


def test_prep_scripts_require_model_and_effort():
    codex = CODEX_PREP.read_text()
    assert 'if [ -z "${CODEX_MODEL:-}" ]' in codex
    assert 'if [ -z "${CODEX_REASONING_EFFORT:-}" ]' in codex
    claude = (CLAUDE_DIR / "prep-session.sh").read_text()
    assert 'if [ -z "${CLAUDE_MODEL:-}" ]' in claude
    assert 'if [ -z "${CLAUDE_EFFORT:-}" ]' in claude


def test_effort_values_are_validated_because_codex_will_not():
    """codex accepts an unknown effort silently, so we must not."""
    import sys as _sys

    _sys.path.insert(0, str(CODEX_DIR.parent / "_lib"))
    from run_batch_core import CLAUDE_EFFORTS, CODEX_REASONING_EFFORTS

    assert "max" in CODEX_REASONING_EFFORTS, "max is valid for the gpt-5.6 family"
    assert "max" in CLAUDE_EFFORTS, "`claude --help` lists max"
    assert "minimal" not in CLAUDE_EFFORTS, "claude has no minimal tier"
    for bad in ("maximum", "ultra", "XHIGH", ""):
        assert bad not in CODEX_REASONING_EFFORTS and bad not in CLAUDE_EFFORTS


# --- Version pin + lockdown-drift self-healing (2026-08-11) ----------------
# codex 0.147.0 routes every MCP tool call through the code-mode host and fails
# closed when that host is disabled, so an unnoticed auto-update does not
# degrade a sweep -- it stops it dead.  And the workspace guard used to check
# only model + MCP block, so a changed lockdown was silently skipped: nano ran
# the pre-deny-by-default template for a full day after it changed.

PINNED_FILE = CODEX_DIR / "PINNED_VERSION"


def test_pinned_version_file_exists_and_is_a_version():
    assert PINNED_FILE.exists(), "the codex version pin must be recorded in-tree"
    assert re.fullmatch(r"\d+\.\d+\.\d+", PINNED_FILE.read_text().strip())


def test_prep_stamps_and_checks_a_lockdown_fingerprint():
    """--overwrite must not be required to pick up a changed lockdown."""
    prep = CODEX_PREP.read_text()
    assert "LOCKDOWN_SHA=" in prep, "no lockdown fingerprint is computed"
    assert "lockdown-sha256" in prep, "the fingerprint is never stamped into config.toml"
    assert "WS_LOCKDOWN" in prep and '"$WS_LOCKDOWN" = "$LOCKDOWN_SHA"' in prep, (
        "the idempotency guard does not compare the fingerprint, so template "
        "drift would be skipped as 'already valid'"
    )


def test_fingerprint_covers_model_and_effort_not_just_the_template():
    prep = CODEX_PREP.read_text()
    lines = prep.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("LOCKDOWN_SHA="))
    # the assignment is line-continued; take it to the closing sha256sum
    block = "\n".join(lines[i : i + 4])
    for var in ("$CODEX_MODEL", "$CODEX_REASONING_EFFORT"):
        assert var in block, (
            f"{var} must be in the lockdown fingerprint, or changing it would "
            "reuse a workspace pinned to the old value"
        )


@pytest.mark.skipif(shutil.which("codex") is None, reason="codex CLI not installed")
def test_installed_codex_matches_the_pin():
    import sys as _sys

    _sys.path.insert(0, str(CODEX_DIR.parent / "_lib"))
    from run_batch_core import codex_cli_version

    assert codex_cli_version() == PINNED_FILE.read_text().strip(), (
        "installed codex differs from the pin; sweeps will refuse to start"
    )


# --- Stale container image (2026-08-13) -----------------------------------
# The MCP server is baked into the image, so an image built from an older
# commit runs older code regardless of the repo.  nano's image predated the
# switch to _is_genuine_terminal and still classified ANY outcome event as
# "complete", refusing to re-run puzzles run-batch was deliberately retrying.


def test_image_guard_exists_and_is_called_once_per_sweep():
    import sys as _sys

    _sys.path.insert(0, str(CODEX_DIR.parent / "_lib"))
    import run_batch_core as rbc

    assert hasattr(rbc, "image_server_matches_repo")
    src = (CODEX_DIR.parent / "_lib" / "run_batch_core.py").read_text()
    assert "image_server_matches_repo(" in src.split("def image_server_matches_repo")[1], (
        "the guard is defined but never called"
    )


def test_image_guard_never_raises_on_a_broken_probe(tmp_path, monkeypatch):
    """A guard that can stop a sweep on its own failure is worse than none."""
    import sys as _sys

    _sys.path.insert(0, str(CODEX_DIR.parent / "_lib"))
    import run_batch_core as rbc

    monkeypatch.setenv("DOCKER", "definitely-not-a-real-binary")
    ok, detail = rbc.image_server_matches_repo(CODEX_DIR.parent.parent)
    assert ok is True and "skipped" in detail


def test_image_guard_skips_cleanly_when_repo_server_missing(tmp_path):
    import sys as _sys

    _sys.path.insert(0, str(CODEX_DIR.parent / "_lib"))
    import run_batch_core as rbc

    ok, detail = rbc.image_server_matches_repo(tmp_path)
    assert ok is True and "skipped" in detail


# --- Container uid mapping (2026-08-14) -------------------------------------
# A bare `--userns=keep-id` maps the host caller to the SAME uid inside the
# container, so it only lines up with the image's `USER ygo` (uid 1000) when
# the host user happens to be uid 1000.  True on the sandbox VM, false on the
# Mac (orion is 501) -- where podman refuses the container, MCP never starts,
# and the puzzle ends agent_disconnected at zero tool calls.
CLAUDE_PREP = CODEX_DIR.parent / "claude" / "prep-session.sh"


@pytest.mark.parametrize("prep", [CODEX_PREP, CLAUDE_PREP], ids=["codex", "claude"])
def test_userns_pins_the_target_uid(prep):
    src = prep.read_text()
    assert "--userns=keep-id:uid=1000,gid=1000" in src, (
        "userns mapping must pin the target uid; a bare keep-id silently "
        "assumes the host user is uid 1000"
    )
    assert '"--userns=keep-id"' not in src, "bare keep-id has come back"


# --- "Done" vs "failed" (2026-08-14) ---------------------------------------
# DONE = the model played and reached a conclusion (won, lost, conceded, spent
# its budget).  FAILED = it never got to play (no MCP server, no API access, a
# container that would not start) and a retry is worth something.
#
# `agent_disconnected` spans both, which is what made it dangerous: the engine
# writes it whenever stdio closes without a game_over, equally for "gave up
# after 465 moves" and "container never started".  Treating the whole class as
# retryable put finished experiments into an unbounded retry loop -- and
# rewarded the badly-behaved agent, since one that blindly kept calling hit
# tool_budget_exhausted (terminal) while one that stopped politely at the same
# 500-call limit got agent_disconnected (retried forever).
SERVER_PY = CODEX_DIR.parent / "server.py"
RBC_PY = CODEX_DIR.parent / "_lib" / "run_batch_core.py"


def _terminal_rule_source(path):
    m = re.search(
        r"_GENUINE_TERMINAL_TERMINATIONS = frozenset.*?\n    return False",
        path.read_text(),
        re.S,
    )
    assert m, f"terminal rule not found in {path.name}"
    return m.group(0)


def test_both_copies_of_the_terminal_rule_are_byte_identical():
    """The host and the container must agree on what 'done' means.

    They once did not: a stale image called ANY outcome complete while
    run-batch called the same event retryable, so the container refused to
    overwrite a file the host kept asking it to rewrite, and the puzzle
    deadlocked at zero tool calls.
    """
    assert _terminal_rule_source(SERVER_PY) == _terminal_rule_source(RBC_PY)


@pytest.mark.parametrize(
    ("calls", "expected", "why"),
    [
        (465, True, "gave up mid-puzzle: a result"),
        (500, True, "stopped politely at the budget: a result"),
        (1, True, "barely played, but did reach the engine"),
        (0, False, "never reached the engine: infrastructure"),
        (None, False, "unknown: treat conservatively as retryable"),
    ],
)
def test_agent_disconnected_is_split_by_whether_the_model_reached_the_engine(calls, expected, why):
    import sys as _sys

    _sys.path.insert(0, str(RBC_PY.parent))
    from run_batch_core import _is_genuine_terminal

    ev = {"type": "outcome", "termination": "agent_disconnected"}
    if calls is not None:
        ev["tool_calls_used"] = calls
    assert _is_genuine_terminal(ev) is expected, why


def test_the_same_budget_condition_lands_the_same_way_either_route():
    """The bug in one line: identical 500-call outcomes classified differently."""
    import sys as _sys

    _sys.path.insert(0, str(RBC_PY.parent))
    from run_batch_core import _is_genuine_terminal

    engine_noticed = {
        "type": "outcome",
        "termination": "tool_budget_exhausted",
        "tool_calls_used": 500,
    }
    agent_noticed = {
        "type": "outcome",
        "termination": "agent_disconnected",
        "tool_calls_used": 500,
    }
    assert _is_genuine_terminal(engine_noticed) == _is_genuine_terminal(agent_noticed)
