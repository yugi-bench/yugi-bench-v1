#!/usr/bin/env python3
"""Non-LLM exhaustive search baseline over engine action sequences.

The point of this baseline is to establish what a puzzle yields to search
alone, with no reading of card text. It expands the same legal-move view the
evaluated systems are shown, so a win it finds is a win reachable by trying
the offered choices rather than by understanding them.

Method. Priority-first search over action prefixes. A node is a prefix; to
expand it the prefix is replayed through a fresh engine, the pending decision
is rendered with the same `build_decision` the observation stream uses, and
one successor is pushed per legal answer. Two opponent policies share a single
frontier, so a win found under either counts for the puzzle. Visited states
are deduplicated on (policy, sha1(state snapshot || pending), depth).

Budgets are per puzzle: a node budget counted in replays, a wallclock cap, and
an address-space cap per worker. Exhausting the node budget is not a proof
that no win exists; it is the search giving up.

Usage:
    python api-eval/search_baseline.py --dataset data/yugioh_bench.jsonl \\
        --out results/search-baseline --workers 12 \\
        --node-budget 30000 --time-budget 600
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from engine.core import (  # noqa: E402
    CARD_SCRIPT_DIR,
    DB_DIR,
    DYLIB_PATH,
    LOCATION_MZONE,
    LOCATION_SZONE,
    SCRIPT_DIR,
    CardDB,
    OCGEngine,
)
from engine.harness import Harness  # noqa: E402
from engine.state import build_decision  # noqa: E402

PERSPECTIVE = 0

# Expansion order. Actions that change the board come before actions that
# advance the phase, and declining a chain comes before taking one, so the
# search spends its budget on lines that do something before it spends it on
# passing. The order is a heuristic; it changes which wins are found first
# within a budget, not which exist.
PRIO_ACT = 0  # activate, summon, special summon, set, attack
PRIO_OTHER = 1  # position changes, selections, placements
PRIO_PHASE = 2  # to_battle_phase, to_main2
PRIO_END = 3  # to_end_phase
PRIO_CHAIN_PASS = 0
PRIO_CHAIN_TAKE = 1

# Selections over card sets are combinatorial. The cap bounds how many subsets
# of one size are offered at a single decision; it is recorded in the result so
# a run states the width it searched.
SUBSET_CAP = 24

# The frontier is the only structure that grows without bound, so it is capped
# and the worker also watches its own resident size. Darwin does not reliably
# enforce RLIMIT_AS, so the address-space cap is a backstop rather than the
# guard.
FRONTIER_CAP = 200_000
RSS_CHECK_EVERY = 256

# The observation view renders zone names; the responder takes the engine's
# constant. Pendulum zones are addressed as spell zones with sequence 6 or 7.
_LOCATION_CODE = {
    "monster_zone": LOCATION_MZONE,
    "spell_zone": LOCATION_SZONE,
    "pendulum_zone": LOCATION_SZONE,
}


def _combos(n: int, lo: int, hi: int, cap: int) -> list[list[int]]:
    """Index subsets of size lo..hi over n items, capped per size."""
    out: list[list[int]] = []
    lo = max(0, lo)
    hi = min(hi if hi > 0 else lo, n)
    for size in range(max(lo, 1), hi + 1):
        taken = 0
        for c in combinations(range(n), size):
            out.append(list(c))
            taken += 1
            if taken >= cap:
                break
    return out


def enumerate_actions(view: dict) -> list[tuple[int, str, dict]]:
    """(priority, responder, kwargs) for every legal answer to a decision."""
    r = view.get("responder")
    acts: list[tuple[int, str, dict]] = []

    if r == "select_idlecmd":
        for ch in view.get("choices", []):
            cmd = ch.get("command")
            if cmd == "shuffle_hand":
                continue  # no board effect; pure budget burn
            if cmd in ("summon", "spsummon", "activate", "set_monster", "set_spell"):
                pr = PRIO_ACT
            elif cmd == "to_battle_phase":
                pr = PRIO_PHASE
            elif cmd == "to_end_phase":
                pr = PRIO_END
            else:
                pr = PRIO_OTHER
            acts.append((pr, r, {"command": cmd, "index": ch.get("index", 0)}))

    elif r == "select_battlecmd":
        for ch in view.get("choices", []):
            cmd = ch.get("command")
            if cmd in ("attack", "activate"):
                pr = PRIO_ACT
            elif cmd == "to_main2":
                pr = PRIO_PHASE
            elif cmd == "to_end_phase":
                pr = PRIO_END
            else:
                pr = PRIO_OTHER
            acts.append((pr, r, {"command": cmd, "index": ch.get("index", 0)}))

    elif r == "select_chain":
        if not view.get("forced"):
            acts.append((PRIO_CHAIN_PASS, r, {"index": None}))
        for i in range(len(view.get("cards", []))):
            acts.append((PRIO_CHAIN_TAKE, r, {"index": i}))

    elif r in ("select_effectyn", "select_yesno"):
        acts.append((PRIO_ACT, r, {"accept": True}))
        acts.append((PRIO_OTHER, r, {"accept": False}))

    elif r == "select_option":
        for i in range(len(view.get("options", []))):
            acts.append((PRIO_OTHER, r, {"index": i}))

    elif r in ("select_card", "select_tribute"):
        cards = view.get("cards", [])
        for idx in _combos(len(cards), view.get("min", 1), view.get("max", 1), SUBSET_CAP):
            acts.append((PRIO_OTHER, r, {"indices": idx}))
        if view.get("cancelable"):
            acts.append((PRIO_END, r, {"indices": [], "cancel": True}))

    elif r == "select_unselect_card":
        n_sel = len(view.get("selectable_cards", []))
        for i in range(n_sel):
            acts.append((PRIO_OTHER, r, {"index": i}))
        if view.get("finishable"):
            acts.append((PRIO_PHASE, r, {"index": None}))

    elif r == "select_position":
        for pos in view.get("allowed_positions", []):
            acts.append((PRIO_OTHER, r, {"position": pos}))

    elif r == "select_place":
        # The rendered view names locations for a reader; the responder wants
        # the engine's integer constant and a (player, location, sequence)
        # triple.
        for pl in view.get("places", []):
            loc = _LOCATION_CODE.get(pl.get("location"))
            if loc is None:
                continue
            acts.append((PRIO_OTHER, r, {"places": [(pl["player"], loc, pl["sequence"])]}))

    elif r == "select_sum":
        mand = len(view.get("mandatory_cards", []))
        opt = view.get("optional_cards", [])
        for idx in _combos(len(opt), 1, len(opt), SUBSET_CAP):
            acts.append((PRIO_OTHER, r, {"indices": list(range(mand)) + [mand + i for i in idx]}))

    elif r == "select_counter":
        cards = view.get("cards", [])
        need = view.get("total_needed", 0)
        if cards:
            # Take the requirement from the first card that can carry it, then
            # from each single card in turn.
            for i in range(len(cards)):
                counts = [0] * len(cards)
                counts[i] = need
                acts.append((PRIO_OTHER, r, {"counts": counts}))

    elif r == "sort_card":
        acts.append((PRIO_OTHER, r, {"ordering": None}))

    elif r == "announce_race":
        mask = view.get("available_mask", 0)
        for b in range(24):
            if mask & (1 << b):
                acts.append((PRIO_OTHER, r, {"races_mask": 1 << b}))

    elif r == "announce_attribute":
        mask = view.get("available_mask", 0)
        for b in range(8):
            if mask & (1 << b):
                acts.append((PRIO_OTHER, r, {"attribs_mask": 1 << b}))

    elif r == "announce_number":
        for i in range(len(view.get("numbers", []))):
            acts.append((PRIO_OTHER, r, {"index": i}))

    elif r == "rock_paper_scissors":
        acts.append((PRIO_OTHER, r, {"hand": 1}))

    return acts


def _auto_opponent(harness: Harness, policy: str) -> None:
    """Answer opponent-side decisions until it is our turn to choose.

    ``passive`` declines every optional chain and takes the smallest legal
    answer. ``turtle`` takes a chain whenever one is offered, which is the
    stronger of the two for the opponent.
    """
    guard = 0
    while True:
        p = harness.pending
        if p is None or harness.state.game_over:
            return
        if p.player == PERSPECTIVE:
            return
        guard += 1
        if guard > 400:
            return
        view = build_decision(p, harness.engine.card_db)
        r = view.get("responder")
        try:
            if r == "select_chain":
                take = None
                if policy == "turtle" and view.get("cards"):
                    take = 0
                if view.get("forced") and view.get("cards"):
                    take = 0
                harness.respond_select_chain(index=take)
            else:
                acts = enumerate_actions(view)
                if not acts:
                    return
                acts.sort(key=lambda a: a[0])
                _, resp, kwargs = acts[0]
                getattr(harness, "respond_" + resp)(**kwargs)
        except Exception:
            return


def _replay(engine: OCGEngine, lua: str, prefix: list[tuple[str, dict]], policy: str):
    """Build a fresh harness and apply a prefix. Returns the harness or None."""
    harness = Harness(engine)
    harness.start(lua)
    if harness.state.game_over:
        return harness
    _auto_opponent(harness, policy)
    for resp, kwargs in prefix:
        if harness.state.game_over or harness.pending is None:
            return harness
        try:
            getattr(harness, "respond_" + resp)(**kwargs)
        except Exception:
            return None
        _auto_opponent(harness, policy)
    return harness


def _fingerprint(harness: Harness) -> str:
    """sha1 over the engine snapshot concatenated with the pending decision."""
    try:
        snap = harness.engine.get_snapshot()
    except Exception:
        s = harness.state
        snap = {"lp": list(s.lp), "turn": s.turn_count, "phase": s.phase}
    p = harness.pending
    pend = "" if p is None else f"{p.msg_name}:{p.player}"
    return hashlib.sha1(
        (json.dumps(snap, sort_keys=True, default=str) + "||" + pend).encode()
    ).hexdigest()


def _rss_bytes() -> int:
    """Resident size of this worker. ru_maxrss is bytes on Darwin, KiB on Linux."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def search_one(task: tuple) -> dict:
    (iid, lua, dylib, db_dir, script_dir, card_script_dir, node_budget, time_budget, mem_gb) = task
    if mem_gb:
        try:
            lim = int(mem_gb * (1 << 30))
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except Exception:
            pass

    card_db = CardDB(Path(db_dir))
    t0 = time.time()
    nodes = 0
    best = {
        "instance_id": iid,
        "won": False,
        "depth": None,
        "policy": None,
        "nodes": 0,
        "seconds": 0.0,
        "status": "node_budget",
        "plan": None,
        "subset_cap": SUBSET_CAP,
    }

    # (priority, depth, counter) ordering: cheaper, board-changing lines first.
    frontier: list[tuple] = []
    counter = 0
    for policy in ("passive", "turtle"):
        heapq.heappush(frontier, ((0, 0, counter), policy, []))
        counter += 1
    seen: set[tuple] = set()

    rss_cap_bytes = int(mem_gb * (1 << 30)) if mem_gb else 0
    engine = None
    try:
        while frontier:
            if nodes >= node_budget:
                best["status"] = "node_budget"
                break
            if time.time() - t0 > time_budget:
                best["status"] = "timeout"
                break
            if rss_cap_bytes and nodes % RSS_CHECK_EVERY == 0 and _rss_bytes() > rss_cap_bytes:
                best["status"] = "memory"
                break
            _, policy, prefix = heapq.heappop(frontier)

            if engine is not None:
                engine.destroy()
            engine = OCGEngine(
                dylib_path=Path(dylib),
                card_db=card_db,
                script_dir=Path(script_dir),
                card_script_dir=Path(card_script_dir),
            )
            nodes += 1
            harness = _replay(engine, lua, prefix, policy)
            if harness is None:
                continue
            if harness.state.game_over:
                if harness.state.winner == PERSPECTIVE:
                    best.update(
                        won=True,
                        depth=len(prefix),
                        policy=policy,
                        status="win",
                        plan=[{"tool": r, "args": k} for r, k in prefix],
                    )
                    break
                continue
            p = harness.pending
            if p is None:
                continue
            fp = (policy, _fingerprint(harness), len(prefix))
            if fp in seen:
                continue
            seen.add(fp)

            view = build_decision(p, harness.engine.card_db)
            if len(frontier) < FRONTIER_CAP:
                for pr, resp, kwargs in enumerate_actions(view):
                    heapq.heappush(
                        frontier,
                        ((len(prefix) + 1, pr, counter), policy, prefix + [(resp, kwargs)]),
                    )
                    counter += 1
        else:
            best["status"] = "exhausted"
    except MemoryError:
        best["status"] = "memory"
    except Exception as e:  # noqa: BLE001
        best["status"] = f"error:{type(e).__name__}"
    finally:
        if engine is not None:
            try:
                engine.destroy()
            except Exception:
                pass

    best["nodes"] = nodes
    best["seconds"] = round(time.time() - t0, 2)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--node-budget", type=int, default=30000)
    ap.add_argument("--time-budget", type=float, default=600.0)
    ap.add_argument("--mem-gb", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--dylib", default=str(DYLIB_PATH))
    ap.add_argument("--db-dir", default=str(DB_DIR))
    ap.add_argument("--script-dir", default=str(SCRIPT_DIR))
    ap.add_argument("--card-script-dir", default=str(CARD_SCRIPT_DIR))
    a = ap.parse_args(argv)

    rows = [json.loads(line) for line in open(a.dataset)]
    if a.only:
        keep = set(a.only.split(","))
        rows = [
            r
            for r in rows
            if r["instance_id"] in keep or r["instance_id"].replace("yugioh_puzzle_", "") in keep
        ]
    if a.limit:
        rows = rows[: a.limit]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            r["instance_id"],
            r["lua_setup"],
            a.dylib,
            a.db_dir,
            a.script_dir,
            a.card_script_dir,
            a.node_budget,
            a.time_budget,
            a.mem_gb,
        )
        for r in rows
    ]
    print(
        f"search baseline: {len(tasks)} puzzles, {a.workers} workers, "
        f"{a.node_budget} nodes / {a.time_budget:.0f}s per puzzle",
        flush=True,
    )

    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(search_one, t): t[0] for t in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            results.append(res)
            (out / f"{res['instance_id']}.json").write_text(json.dumps(res, indent=1))
            if res["won"] or i % 10 == 0:
                detail = f"WIN d={res['depth']} {res['policy']}" if res["won"] else res["status"]
                print(
                    f"[{i}/{len(tasks)}] {res['instance_id']} {detail}"
                    f" nodes={res['nodes']} {res['seconds']}s",
                    flush=True,
                )

    wins = [r for r in results if r["won"]]
    summary = {
        "n": len(results),
        "wins": len(wins),
        "win_ids": sorted(r["instance_id"] for r in wins),
        "depths": sorted(r["depth"] for r in wins),
        "by_policy": {p: sum(1 for r in wins if r["policy"] == p) for p in ("passive", "turtle")},
        "status_counts": {
            s: sum(1 for r in results if r["status"] == s)
            for s in sorted({r["status"] for r in results})
        },
        "node_budget": a.node_budget,
        "time_budget": a.time_budget,
        "subset_cap": SUBSET_CAP,
        "wallclock_seconds": round(time.time() - t0, 1),
        "workers": a.workers,
    }
    (out / "_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
