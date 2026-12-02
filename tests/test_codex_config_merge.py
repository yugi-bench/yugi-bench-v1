"""End-to-end test for agent-mcp-eval/codex/prep-session.sh.

Validates the per-workspace config contract (the 2026-06 design, which
reverted the earlier shared-symlink + ``codex exec -c`` overrides — codex
only reliably auto-starts MCP servers DEFINED IN config.toml):

  - Per-workspace ``.codex/`` is a REAL directory (not a symlink) holding
    this puzzle's ``config.toml``: the lockdown template with the model
    pinned from ``$CODEX_MODEL`` plus an appended
    ``[mcp_servers.yugi-bench]`` block (container command, puzzle-pinned
    args, canonical 25-tool surface).
  - ``CODEX_MODEL`` is REQUIRED; prep fails fast without it.
  - Idempotency is validity-aware: a validly-prepared workspace is
    skipped, a model-drifted or MCP-less config is regenerated in place
    (the 2026-07-01 self-heal), and ``--overwrite`` / ``OVERWRITE=1``
    forces regeneration.
  - ``metadata.json`` records the pinned model.

No docker / podman / engine needed.  Pure-bash + tomllib + a stub docker.
Skipped if the codex/ subfolder is missing (e.g. running an older
checkout).
"""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path

import pytest

try:
    import tomllib  # py 3.11+
except ImportError:
    pytest.skip("tomllib (py 3.11+) required", allow_module_level=True)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_PREP = _REPO_ROOT / "agent-mcp-eval" / "codex" / "prep-session.sh"
_DATASET = _REPO_ROOT / "data" / "yugioh_bench.jsonl"
if not _DATASET.exists():  # the shipped selection, as prep-session.sh falls back to it
    _DATASET = _REPO_ROOT / "data" / "selection" / "yugioh_bench.jsonl"

_MODEL = "gpt-5.5"

# Canonical yugi-bench MCP tool surface — engine.tools.TOOLS filtered by
# agent-mcp-eval.server._container_tool_set (drops inspect_card; adds
# get_briefing).  25 entries; kept in sync with prep-session.sh.
EXPECTED_TOOLS = {
    "get_briefing",
    "get_state",
    "pending_decision",
    "get_glossary",
    "restart",
    "select_battlecmd",
    "select_idlecmd",
    "select_effectyn",
    "select_yesno",
    "select_option",
    "select_card",
    "select_card_codes",
    "select_unselect_card",
    "select_chain",
    "select_place",
    "select_position",
    "select_tribute",
    "select_counter",
    "select_sum",
    "sort_card",
    "announce_race",
    "announce_attribute",
    "announce_card",
    "announce_number",
    "rock_paper_scissors",
}


def _stub_docker(tmp_path: Path) -> Path:
    """Tiny stub that mimics docker enough for the prep script's
    `docker image inspect` check (returns 0 for any args)."""
    stub = tmp_path / "fake-docker"
    stub.write_text(
        textwrap.dedent("""\
        #!/usr/bin/env bash
        # Stub docker for tests.  Any subcommand exits 0; no output.
        exit 0
    """)
    )
    stub.chmod(0o755)
    return stub


def _first_puzzle_id() -> str:
    with open(_DATASET) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            return json.loads(line)["instance_id"]
    raise RuntimeError("no puzzles in dataset")


def _run_prep(
    puzzle: str,
    runs_root: Path,
    results_root: Path,
    stub: Path,
    *,
    model: str | None = _MODEL,
    overwrite: bool = False,
):
    env = os.environ.copy()
    env["DOCKER"] = str(stub)
    env["YUGI_RUNS_ROOT"] = str(runs_root)
    env["YUGI_RESULTS_ROOT"] = str(results_root)
    env.pop("CODEX_MODEL", None)
    env.pop("OVERWRITE", None)
    # Required since 2026-08-11 on the same footing as the model.  These tests
    # exercise MODEL discipline, so effort is held fixed and valid throughout.
    env["CODEX_REASONING_EFFORT"] = "xhigh"
    if model is not None:
        env["CODEX_MODEL"] = model
    if overwrite:
        env["OVERWRITE"] = "1"
    return subprocess.run(
        ["bash", str(_PREP), puzzle],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


@pytest.fixture(scope="module")
def _prep_context(tmp_path_factory):
    """Run prep once per module; return (workspace, runs_root, results_root, stub, puzzle)."""
    if not _PREP.exists():
        pytest.skip(f"prep-session.sh missing at {_PREP}")
    if not _DATASET.exists():
        pytest.skip(f"dataset missing at {_DATASET}")

    runs_root = tmp_path_factory.mktemp("yugi-codex-runs")
    results_root = tmp_path_factory.mktemp("yugi-codex-results")
    stub = _stub_docker(tmp_path_factory.mktemp("stub"))
    puzzle = _first_puzzle_id()

    proc = _run_prep(puzzle, runs_root, results_root, stub)
    assert proc.returncode == 0, (
        f"prep-session.sh failed: rc={proc.returncode}\n"
        f"stdout: {proc.stdout[:500]}\n"
        f"stderr: {proc.stderr[:500]}"
    )

    workspace = runs_root / "codex" / puzzle
    assert workspace.is_dir(), f"workspace not created at {workspace}"
    return workspace, runs_root, results_root, stub, puzzle


@pytest.fixture(scope="module")
def workspace(_prep_context):
    return _prep_context[0]


@pytest.fixture(scope="module")
def puzzle_id(_prep_context):
    return _prep_context[4]


@pytest.fixture(scope="module")
def config_doc(workspace) -> dict:
    config_path = workspace / ".codex" / "config.toml"
    assert config_path.exists(), f"per-workspace config.toml not at {config_path}"
    return tomllib.load(open(config_path, "rb"))


# ---------------------------------------------------------------------------
# CODEX_MODEL discipline
# ---------------------------------------------------------------------------


def test_prep_fails_fast_without_codex_model(tmp_path):
    if not _PREP.exists() or not _DATASET.exists():
        pytest.skip("prep or dataset missing")
    stub = _stub_docker(tmp_path)
    proc = _run_prep(_first_puzzle_id(), tmp_path / "runs", tmp_path / "results", stub, model=None)
    assert proc.returncode != 0
    assert "CODEX_MODEL" in proc.stderr


def test_model_pinned_in_config(config_doc):
    assert config_doc.get("model") == _MODEL


def test_model_recorded_in_metadata(workspace):
    meta = json.loads((workspace / "metadata.json").read_text())
    assert meta.get("model") == _MODEL
    assert meta.get("agent") == "codex"


# ---------------------------------------------------------------------------
# Workspace layout — per-workspace REAL .codex dir with the MCP block
# ---------------------------------------------------------------------------


def test_workspace_codex_is_real_dir(workspace):
    """codex only auto-starts MCP servers DEFINED IN config.toml, so each
    workspace carries its own real .codex/ dir (the old shared-symlink +
    `-c`-override design broke the MCP handshake and was reverted)."""
    codex_dir = workspace / ".codex"
    assert codex_dir.is_dir()
    assert not codex_dir.is_symlink()
    assert (codex_dir / "config.toml").is_file()
    assert not (codex_dir / "config.toml").is_symlink()


def test_mcp_block_present_and_puzzle_pinned(config_doc, puzzle_id):
    servers = config_doc.get("mcp_servers", {})
    assert "yugi-bench" in servers, "config.toml lacks [mcp_servers.yugi-bench]"
    blk = servers["yugi-bench"]
    assert blk.get("command"), "MCP block lacks a command"
    args = blk.get("args", [])
    assert "--puzzle" in args and puzzle_id in args, f"MCP args not pinned to {puzzle_id}: {args}"
    # MCP container must be air-gapped.
    assert "--network" in args and "none" in args
    assert blk.get("startup_timeout_sec") == 120
    assert blk.get("default_tools_approval_mode") == "approve"


def test_mcp_enabled_tools_canonical_surface(config_doc):
    blk = config_doc["mcp_servers"]["yugi-bench"]
    assert set(blk.get("enabled_tools", [])) == EXPECTED_TOOLS


def test_launcher_present(workspace):
    launcher = workspace / "run-codex-exec.sh"
    assert launcher.is_file()
    assert launcher.stat().st_mode & 0o100


# ---------------------------------------------------------------------------
# Lockdown template survives the merge
# ---------------------------------------------------------------------------


def test_lockdown_scalars_present(config_doc):
    assert config_doc.get("approval_policy") == "never"
    assert config_doc.get("model_reasoning_effort") == "xhigh"
    # Compaction disabled: the model's NATIVE window is the binding limit.
    assert config_doc.get("model_auto_compact_token_limit") == 999999999
    # Deliberately NOT pinned — codex must use the model's native window
    # (the manual 256000 pin was removed 2026-06-20).
    # NOT pinned: the 1M window luna is documented with is API-only and the CLI
    # cannot honour it, so pinning was tried and reverted (2026-08-13).  The
    # real ceiling here is the CLI's 272000.
    assert "model_context_window" not in config_doc
    # Long MCP get_state / get_briefing responses must not be truncated.
    assert "tool_output_token_limit" not in config_doc


# One allowlisted exception (2026-08-13): remote_compaction_v2.  Disabling it
# does not measure "no compaction", it breaks the run -- the model still fills
# the context, codex still POSTs to responses/compact, that 404s, and the
# puzzle never terminates.  Enabled, the sweep gives the upper bound and the
# strict score is recovered post hoc from the same results.
_ALLOWED_ENABLED = {"remote_compaction_v2"}


def test_feature_toggles_all_false_except_the_allowlist(config_doc):
    features = config_doc.get("features", {})
    assert features, "lockdown [features] block missing"
    offenders = {k: v for k, v in features.items() if v is not False and k not in _ALLOWED_ENABLED}
    assert not offenders, f"non-false feature toggle(s) outside the allowlist: {offenders}"


def test_the_allowlisted_flag_is_actually_set_in_the_rendered_config(config_doc):
    """Absent would silently inherit the CLI default; we want it explicitly on."""
    assert config_doc.get("features", {}).get("remote_compaction_v2") is True


def test_no_placeholders_and_no_projects(config_doc, workspace):
    # Placeholders must be substituted in every EFFECTIVE line (comments in
    # the template legitimately mention the placeholder names).
    raw = (workspace / ".codex" / "config.toml").read_text()
    effective = "\n".join(ln for ln in raw.splitlines() if not ln.lstrip().startswith("#"))
    assert "__WORKSPACE__" not in effective
    assert "__CODEX_MODEL__" not in effective
    # Per-workspace configs must not accumulate cross-puzzle state.
    assert "projects" not in config_doc


# ---------------------------------------------------------------------------
# Validity-aware idempotency (the 2026-07-01 self-heal)
# ---------------------------------------------------------------------------


def test_reprep_valid_workspace_skips(_prep_context):
    workspace, runs_root, results_root, stub, puzzle = _prep_context
    cfg = workspace / ".codex" / "config.toml"
    before = cfg.read_text()
    proc = _run_prep(puzzle, runs_root, results_root, stub)
    assert proc.returncode == 0
    assert "skip (already validly prepared" in proc.stdout
    assert cfg.read_text() == before


def test_reprep_regenerates_on_model_drift(_prep_context):
    workspace, runs_root, results_root, stub, puzzle = _prep_context
    cfg = workspace / ".codex" / "config.toml"
    drifted = cfg.read_text().replace(f'model = "{_MODEL}"', 'model = "gpt-5.4"')
    cfg.write_text(drifted)
    proc = _run_prep(puzzle, runs_root, results_root, stub)
    assert proc.returncode == 0
    assert "re-preparing" in proc.stdout
    doc = tomllib.load(open(cfg, "rb"))
    assert doc.get("model") == _MODEL


def test_reprep_regenerates_when_mcp_block_missing(_prep_context):
    workspace, runs_root, results_root, stub, puzzle = _prep_context
    cfg = workspace / ".codex" / "config.toml"
    stripped = cfg.read_text().split("[mcp_servers.yugi-bench]")[0]
    cfg.write_text(stripped)
    proc = _run_prep(puzzle, runs_root, results_root, stub)
    assert proc.returncode == 0
    assert "re-preparing" in proc.stdout
    doc = tomllib.load(open(cfg, "rb"))
    assert "yugi-bench" in doc.get("mcp_servers", {})


def test_overwrite_forces_regeneration(_prep_context):
    workspace, runs_root, results_root, stub, puzzle = _prep_context
    proc = _run_prep(puzzle, runs_root, results_root, stub, overwrite=True)
    assert proc.returncode == 0
    assert "skip (already validly prepared" not in proc.stdout
