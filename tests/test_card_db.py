"""CardDB's rules for several databases: duplicates must agree, unreadable files fail, scales need their columns.

Each test writes small SQLite databases in BabelCDB's schema (``datas`` and ``texts``) and loads them; no engine
is needed.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from engine.core import CardDB, CardDBConflict

DATAS = (
    "CREATE TABLE datas (id INTEGER PRIMARY KEY, ot INTEGER, alias INTEGER, setcode INTEGER, type INTEGER, "
    "atk INTEGER, def INTEGER, level INTEGER, race INTEGER, attribute INTEGER, category INTEGER)"
)
TEXTS = (
    "CREATE TABLE texts (id INTEGER PRIMARY KEY, name TEXT, desc TEXT, "
    + ", ".join(f"str{i} TEXT" for i in range(1, 17))
    + ")"
)


def _db(
    path: Path, cards: list[tuple], texts: list[tuple] | None = None, schema: str = DATAS
) -> Path:
    conn = sqlite3.connect(path)
    conn.execute(schema)
    conn.execute(TEXTS)
    for c in cards:
        conn.execute(f"INSERT INTO datas VALUES ({','.join('?' * len(c))})", c)
    for t in texts if texts is not None else [(c[0], f"Card {c[0]}", "Text.") for c in cards]:
        conn.execute("INSERT INTO texts (id, name, desc) VALUES (?, ?, ?)", t)
    conn.commit()
    conn.close()
    return path


#               id    ot alias setcode type atk   def   level race attr cat
CARD = (89631139, 3, 0, 0xDD, 0x11, 3000, 2500, 8, 0x2000, 0x10, 0)


def test_one_database_loads(tmp_path):
    _db(tmp_path / "cards.cdb", [CARD])
    db = CardDB(tmp_path)
    c = db.get(89631139)
    assert c["attack"] == 3000 and c["name"] == "Card 89631139" and "lscale" not in c
    assert db.get_setcodes(89631139) == [0xDD]


def test_identical_duplicate_is_accepted(tmp_path):
    _db(tmp_path / "a.cdb", [CARD])
    _db(tmp_path / "b.cdb", [CARD])
    assert CardDB(tmp_path).get(89631139)["defense"] == 2500


def test_conflicting_duplicate_raises(tmp_path):
    _db(tmp_path / "a.cdb", [CARD])
    _db(tmp_path / "b.cdb", [CARD[:5] + (2900,) + CARD[6:]])
    with pytest.raises(CardDBConflict, match="89631139"):
        CardDB(tmp_path)


def test_conflicting_text_only_row_raises(tmp_path):
    _db(tmp_path / "a.cdb", [CARD])
    _db(tmp_path / "b.cdb", [], texts=[(89631139, "Another name", "Text.")])
    with pytest.raises(CardDBConflict, match="text of card 89631139"):
        CardDB(tmp_path)


def test_unreadable_database_raises(tmp_path):
    (tmp_path / "broken.cdb").write_bytes(b"not a database")
    with pytest.raises(RuntimeError, match="broken.cdb"):
        CardDB(tmp_path)


def test_scales_come_from_their_columns_only(tmp_path):
    schema = DATAS[:-1] + ", lscale INTEGER, rscale INTEGER)"
    _db(tmp_path / "scaled.cdb", [CARD + (4, 4)], schema=schema)
    c = CardDB(tmp_path).get(89631139)
    assert (c["lscale"], c["rscale"]) == (4, 4)
