"""Engine-level comparison of a recorded observation with a replayed one.

A trace records, after each executed call, the observation the agent's loop rendered (``engine.state.build_state``).
Replaying the trace's actions on a fresh engine must reach the same engine facts at each of those points: life points,
counts, each zone's card codes and positions, the hand, graveyard, banished and extra-deck codes, phase, turn, the
pending decision's type and player, game over and winner. ``normalise`` extracts those facts and ``first_difference``
names the first path where two of them differ.

``Episode`` uses them to resume a trace faithfully; ``tools/verify_traces.py`` keeps its own copy so it can replay with
another checkout's engine code, and a test holds the two copies identical.
"""

from __future__ import annotations


def _signed(v):
    if isinstance(v, int) and v >= (1 << 31):
        return v - (1 << 32)
    return v


def normalise(state: dict) -> dict:
    """Engine-level facts of one rendered observation (``engine.state.build_state`` output)."""
    out: dict = {}
    for side in ("you", "opponent"):
        s = state.get(side) or {}
        o = {
            "lp": _signed(s.get("lp")),
            "deck_count": s.get("deck_count"),
            "hand_count": s.get("hand_count"),
            "grave_count": s.get("grave_count"),
            "banished_count": s.get("banished_count"),
            "extra_deck_count": s.get("extra_deck_count"),
        }
        for zk in ("monster_zone", "spell_trap_zone", "pendulum_zone"):
            o[zk] = [
                (z.get("zone_index"), z.get("code"), z.get("position"))
                for z in (s.get(zk) or [])
                if isinstance(z, dict) and not z.get("empty")
            ]
        fz = s.get("field_zone")
        o["field_zone"] = (fz.get("code"), fz.get("position")) if isinstance(fz, dict) else None
        for lk in ("hand", "graveyard", "banished", "extra_deck"):
            o[lk] = [c.get("code") for c in (s.get(lk) or []) if isinstance(c, dict)]
        out[side] = o
    for k in ("phase", "turn", "turn_player", "game_over", "winner"):
        out[k] = state.get(k)
    d = state.get("decision") or {}
    out["decision"] = (d.get("msg_type"), d.get("player")) if d else None
    return out


def first_difference(a, b, path="") -> str | None:
    if type(a) is not type(b) and not (
        isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
    ):
        return f"{path}: {a!r} != {b!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            d = first_difference(a.get(k), b.get(k), f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)} ({list(a)!r} vs {list(b)!r})"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"
