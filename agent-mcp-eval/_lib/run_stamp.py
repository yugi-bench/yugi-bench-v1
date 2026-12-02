"""Run-identity stamp for a results tree — what keeps repeat sweeps independent.

A pass@k number is only meaningful when each sweep is an INDEPENDENT
sample.  The harness's skip-if-outcome-exists idempotency — the very
thing that makes one sweep resumable across quota pauses and crashes —
is also what would silently make sweep 2 inherit sweep 1's outcomes and
report pass@1 twice.  Nothing in the results tree distinguished the two
cases, so the failure was quiet.

Each results tree now carries ``_RUN.json`` naming the run it belongs
to, and every labelled invocation reconciles against it:

  no stamp, no outcomes           -> write stamp, proceed (fresh run)
  stamp agrees (label + model)    -> proceed (legitimate resume)
  stamp disagrees                 -> RunStampConflict
  outcomes present, no stamp      -> RunStampConflict (foreign tree)

Unlabelled invocations (``run_label=""``) keep the historical
behaviour exactly: the stamp is written for provenance but never
enforced, so existing single-sweep flows are untouched.

The stamp also carries the code commit the sweep ran under, so a result
tree is attributable without reference to anything outside itself.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

STAMP_NAME = "_RUN.json"


class RunStampConflict(RuntimeError):
    """The results tree belongs to a different run than the one asked for."""


def _agent_cli_version(agent: str) -> str | None:
    """Version string of the agent CLI that will actually run the sweep.

    Best-effort and never fatal: a missing CLI must not stop a run whose
    workers may live on another host.  Returns None rather than guessing.
    """
    binary = {"codex": "codex", "claude": "claude"}.get(agent)
    if not binary:
        return None
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return (out.stdout or out.stderr).strip().splitlines()[0][:200] or None


def _git_commit(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def _git_dirty(repo_root: Path) -> bool | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    return bool(proc.stdout.strip()) if proc.returncode == 0 else None


def tree_has_outcomes(results_dir: Path) -> bool:
    """True if any per-puzzle log in this tree already carries an outcome
    event.  Deliberately cheap and permissive: any ``outcome`` line at
    all counts, including interrupted ones, because the question here is
    "has anything been run into this tree", not "is it finished"."""
    if not results_dir.is_dir():
        return False
    for p in sorted(results_dir.glob("*.jsonl")):
        try:
            with open(p) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        if json.loads(line).get("type") == "outcome":
                            return True
                    except Exception:
                        continue
        except Exception:
            continue
    return False


def read_stamp(results_dir: Path) -> dict | None:
    path = results_dir / STAMP_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def ensure_stamp(
    results_dir: Path,
    agent: str,
    run_label: str,
    model: str | None,
    repo_root: Path | None = None,
    strategy: str | None = None,
) -> dict:
    """Reconcile ``results_dir`` against the run it is supposed to hold.

    Returns the stamp (existing or newly written).  Raises
    ``RunStampConflict`` when a labelled run would land in a tree that
    belongs to something else — the case that would silently corrupt a
    pass@k estimate.
    """
    existing = read_stamp(results_dir)
    label = run_label or ""

    if existing is not None:
        if label:
            prior_label = existing.get("run_label") or ""
            if prior_label != label:
                raise RunStampConflict(
                    f"results tree {results_dir} belongs to run "
                    f"'{prior_label or '<unlabelled>'}' but this invocation is "
                    f"labelled '{label}'.\n"
                    f"  Resuming into it would mix two runs' attempts and make any "
                    f"pass@k over them wrong.\n"
                    f"  Use a results root that is empty for '{label}', or re-run "
                    f"with --run-label '{prior_label}' to genuinely resume that run."
                )
            prior_model = existing.get("model")
            if model and prior_model and prior_model != model:
                raise RunStampConflict(
                    f"results tree {results_dir} was produced with model "
                    f"'{prior_model}' but this invocation pins '{model}'.\n"
                    f"  Refusing to mix models in one run tree — the results "
                    f"would be mislabelled."
                )
        # Record that the run was resumed; keep the original identity.
        existing.setdefault("resumed_at", [])
        if isinstance(existing["resumed_at"], list):
            existing["resumed_at"].append(datetime.now(UTC).isoformat())
            existing["resumed_at"] = existing["resumed_at"][-20:]
        _write(results_dir, existing)
        return existing

    if label and tree_has_outcomes(results_dir):
        raise RunStampConflict(
            f"results tree {results_dir} already holds outcomes but carries no "
            f"{STAMP_NAME}, so it cannot be attributed to run '{label}'.\n"
            f"  It predates run-labelling or belongs to another sweep; resuming "
            f"into it would inherit its attempts.\n"
            f"  Point --results-root at a fresh directory for '{label}', or move "
            f"the existing tree aside first."
        )

    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent.parent
    stamp = {
        "run_label": label,
        "agent": agent,
        "model": model,
        "strategy": strategy,
        "started_at": datetime.now(UTC).isoformat(),
        "code_commit": _git_commit(repo_root),
        "code_dirty": _git_dirty(repo_root),
        # The agent CLI is as much a part of the measurement instrument as the
        # model or this repo, and it self-updates.  Without this, two sweeps of
        # "the same" model on CLI versions with different feature-flag defaults
        # are indistinguishable in the record -- which is exactly the question
        # that could not be answered about the gpt-5.5 sweeps on 2026-08-10.
        "agent_cli_version": _agent_cli_version(agent),
        "host": platform.node(),
        "user": os.environ.get("USER") or os.environ.get("LOGNAME"),
        "resumed_at": [],
    }
    _write(results_dir, stamp)
    return stamp


def _write(results_dir: Path, stamp: dict) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / STAMP_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamp, indent=2) + "\n")
    tmp.replace(path)
