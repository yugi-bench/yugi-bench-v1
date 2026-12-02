"""The shipped selection (data/selection/) and the dataset setup.sh builds from it.

The repository ships puzzle ids, the SHA-256 of each puzzle's script and complexity ratings only; everything
Konami-derived is built locally into data/, which git ignores. These tests keep it that way: the selection files carry
no other field, the built files are not tracked, and a local build, when present, reproduces the selection exactly.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SELECTION = REPO / "data" / "selection" / "yugioh_bench.jsonl"
SELECTION_VERIFIED = REPO / "data" / "selection" / "yugioh_bench_verified.jsonl"
BUILT = REPO / "data" / "yugioh_bench.jsonl"
BUILT_VERIFIED = REPO / "data" / "yugioh_bench_verified.jsonl"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_selection_carries_ids_hashes_and_ratings_only():
    rows = _rows(SELECTION)
    assert len(rows) == 216
    for r in rows:
        assert set(r) == {"instance_id", "script_sha256", "metadata"}, r
        assert set(r["metadata"]) == {"complexity"}, r
        assert r["instance_id"].startswith("yugioh_puzzle_")
        assert len(r["script_sha256"]) == 64 and int(r["script_sha256"], 16) >= 0
    assert len({r["instance_id"] for r in rows}) == 216


def test_verified_selection_is_a_subset_of_ids():
    ids = {r["instance_id"] for r in _rows(SELECTION)}
    rows = _rows(SELECTION_VERIFIED)
    assert len(rows) == 133
    for r in rows:
        assert set(r) == {"instance_id"}, r
        assert r["instance_id"] in ids


def test_built_files_are_not_tracked():
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "ls-files", "data/"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert "data/yugioh_bench.jsonl" not in out
    assert "data/yugioh_bench_verified.jsonl" not in out
    assert "data/yugioh_bench.enriched.jsonl" not in out


@pytest.mark.skipif(
    not BUILT.exists() or not BUILT_VERIFIED.exists(), reason="no local build (setup.sh)"
)
def test_local_build_reproduces_the_selection():
    built = [
        (r["instance_id"], r.get("script_sha256"), (r.get("metadata") or {}).get("complexity"))
        for r in _rows(BUILT)
    ]
    shipped = [
        (r["instance_id"], r["script_sha256"], r["metadata"]["complexity"])
        for r in _rows(SELECTION)
    ]
    assert built == shipped
    assert [r["instance_id"] for r in _rows(BUILT_VERIFIED)] == [
        r["instance_id"] for r in _rows(SELECTION_VERIFIED)
    ]
