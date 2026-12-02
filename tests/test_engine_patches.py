"""The engine patches in patches/ygopro-core/, which setup.sh applies before building.

Card.SetFlagEffectLabel must write the first flag effect of a code, the one Card.GetFlagEffectLabel reports first,
whatever the standard library: a multimap's find() may return any of several equal keys, and an engine built against
a recent libc++ wrote another (puzzle f57844ca's shipped line then fails). The engine-backed tests need the engine
(setup.sh, or the YGO_* paths) and are skipped otherwise.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PATCHES = sorted((REPO / "patches" / "ygopro-core").glob("*.patch"))
VENDOR_CORE = REPO / "vendor" / "ygopro-core"

# A card holding three flag effects of one code, the first label set and read back.
THREE_FLAGS = """
Debug.SetAIName("flag label")
Debug.ReloadFieldBegin(DUEL_ATTACK_FIRST_TURN+DUEL_SIMPLE_AI)
Debug.SetPlayerInfo(0,8000,0,0)
Debug.SetPlayerInfo(1,8000,0,0)
local c=Debug.AddCard(89631139,0,0,LOCATION_HAND,0,POS_FACEDOWN)
Debug.AddCard(89631139,1,1,LOCATION_HAND,0,POS_FACEDOWN)
Debug.ReloadFieldEnd()
c:RegisterFlagEffect(77,0,0,1)
c:RegisterFlagEffect(77,0,0,1)
c:RegisterFlagEffect(77,0,0,1)
c:SetFlagEffectLabel(77,33)
Debug.Message("first flag label "..c:GetFlagEffectLabel(77))
aux.BeginPuzzle()
"""


def test_every_patch_says_why():
    assert PATCHES, "patches/ygopro-core/ is empty"
    for p in PATCHES:
        text = p.read_text()
        assert "diff --git" in text, f"{p.name} holds no diff"
        assert not text.startswith("diff --git"), f"{p.name} has no preamble saying why"


def _engine_ready() -> bool:
    try:
        from engine.core import CARD_SCRIPT_DIR, DB_DIR, DYLIB_PATH, SCRIPT_DIR
    except Exception:  # noqa: BLE001
        return False
    return all(Path(p).exists() for p in (DYLIB_PATH, DB_DIR, SCRIPT_DIR, CARD_SCRIPT_DIR))


@pytest.mark.skipif(not _engine_ready(), reason="needs the engine (setup.sh, or YGO_* paths)")
def test_set_flag_effect_label_writes_the_first_of_several():
    from engine.core import CARD_SCRIPT_DIR, DB_DIR, DYLIB_PATH, SCRIPT_DIR, CardDB, OCGEngine
    from engine.harness import Harness

    eng = OCGEngine(DYLIB_PATH, CardDB(DB_DIR), SCRIPT_DIR, CARD_SCRIPT_DIR)
    try:
        Harness(eng).start(THREE_FLAGS)
        assert "first flag label 33" in eng._log_messages, eng._log_messages
    finally:
        eng.destroy()


@pytest.mark.skipif(
    not (VENDOR_CORE / ".git").exists(), reason="no engine source in vendor/ (setup.sh)"
)
def test_the_vendored_engine_is_built_with_every_patch():
    for p in PATCHES:
        r = subprocess.run(
            ["git", "-C", str(VENDOR_CORE), "apply", "--reverse", "--check", str(p)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"{p.name} is not applied in vendor/ygopro-core: {r.stderr}"
    stamp = VENDOR_CORE / "bin" / "release" / ".yugi-bench-patches"
    patch_set = (
        subprocess.run(
            ["git", "hash-object", "--stdin"],
            input=b"".join(p.read_bytes() for p in PATCHES),
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    assert stamp.exists() and stamp.read_text().strip() == patch_set, (
        "the engine build predates the patch set"
    )
