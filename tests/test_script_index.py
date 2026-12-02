"""The card-script index: one place per name, found in a fixed order, and ambiguous names refused.

The engine's script reader looks a requested script up below the script directory's subfolders (official/,
unofficial/, goat/ and so on). Two different files with one name would load whichever the file system listed first;
the index reads the folders in name order and marks such a name ambiguous, which the reader refuses. No engine is
needed for these tests.
"""

from __future__ import annotations

from pathlib import Path

from engine.core import _script_index


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def test_each_name_is_found_once(tmp_path):
    root = _tree(tmp_path / "s1", {"official/c1.lua": "a", "goat/c2.lua": "b", "utility.lua": "u"})
    index, ambiguous = _script_index(root)
    assert index["c1.lua"] == root / "official" / "c1.lua"
    assert index["c2.lua"] == root / "goat" / "c2.lua"
    assert "utility.lua" not in index  # top-level files are read directly, before the index
    assert ambiguous == {}


def test_identical_copies_are_not_ambiguous(tmp_path):
    root = _tree(tmp_path / "s2", {"official/c3.lua": "same", "unofficial/c3.lua": "same"})
    index, ambiguous = _script_index(root)
    assert index["c3.lua"] == root / "official" / "c3.lua"  # folders in name order
    assert ambiguous == {}


def test_different_copies_are_ambiguous(tmp_path):
    root = _tree(tmp_path / "s3", {"official/c4.lua": "one", "unofficial/c4.lua": "two"})
    _, ambiguous = _script_index(root)
    assert ambiguous == {"c4.lua": ["official/c4.lua", "unofficial/c4.lua"]}


def test_hidden_folders_are_skipped(tmp_path):
    root = _tree(tmp_path / "s4", {".git/c5.lua": "x", "official/c5.lua": "y"})
    index, ambiguous = _script_index(root)
    assert index["c5.lua"] == root / "official" / "c5.lua" and ambiguous == {}
