"""Replay recorded yugi-bench episode traces on the engine and check them.

A trace (one ``<instance_id>.jsonl`` written by ``api-eval/runner.py`` through ``engine.episode.Episode``, or by
``agent-mcp-eval/server.py``) records every engine action an episode took. This tool re-applies, in file order,
exactly the actions the live loop executed:

* every ``tool_result`` the loop dispatched (results marked ``skipped_after_batch_error`` were never executed, and
  budget-exhausted placeholders are never logged);
* ``auto_chain_decline`` records (the API loop: between the calls of a batched turn; the MCP server: before an
  incoming call);
* ``harness_recovery_advance`` records (the API loop's recovery);
* ``terminal_chain_drain`` (the MCP server drains optional chain windows after the agent disconnects);
* with ``--auto-opponent``, on MCP traces, the server's unlogged passive-opponent drain after each successful call
  and each automatic decline, as the agentic launchers ran it.

After each ``state_snapshot`` it compares engine-level facts of the replayed state with the recorded one: life
points, counts, each zone's card codes and positions, the hand, graveyard, banished and extra-deck codes, phase,
turn, the pending decision's type and player, game over and winner. At the end it compares the ``outcome``, and
throughout, each executed call's error status. A trace passes when every snapshot, every error status and the
outcome agree; otherwise the first divergence is reported with its record index.

The engine and its data come from the environment, as for every other entry point (``YGO_DYLIB``, ``YGO_DB_DIR``,
``YGO_SCRIPT_DIR``, ``YGO_CARD_SCRIPT_DIR``; see ``src/engine/core.py``). To replay a trace in the configuration it
was recorded in, point them at the same data: the agentic image of the v1 sweeps loaded only ``cards.cdb``, so its
traces replay with ``YGO_DB_DIR`` set to a directory holding that file alone.

Usage::

    python tools/verify_traces.py --dataset data/yugioh_bench.jsonl --out out/verify/<sweep> \
        [--auto-opponent] [--workers 4] results/<sweep>/yugioh_puzzle_*.jsonl

``--dataset`` is a built dataset (``setup.sh``) whose records carry ``lua_setup``. One ``<trace-name>.json`` verdict
per trace goes into ``--out`` (skipped if present, so re-runs are idempotent), and a summary is printed. Verdicts:
``pass``; ``outcome_agrees_with_divergence``; ``outcome_differs``; ``no_outcome`` (the trace has no outcome record);
``no_instance`` (the puzzle is not in the dataset); ``crash``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path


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


class Replayer:
    def __init__(self, repo: Path):
        sys.path.insert(0, str(repo / "src"))
        from engine import core, harness, replay, state, tools  # noqa: PLC0415

        self.core, self.harness_mod, self.replay, self.state, self.tools = (
            core,
            harness,
            replay,
            state,
            tools,
        )
        self.card_db = core.CardDB(Path(core.DB_DIR))

    def _new_harness(self):
        c = self.core
        eng = c.OCGEngine(
            Path(c.DYLIB_PATH), self.card_db, Path(c.SCRIPT_DIR), Path(c.CARD_SCRIPT_DIR)
        )
        return self.harness_mod.Harness(eng)

    def _observe(self, h) -> dict:
        return normalise(
            self.state.build_state(h, self.card_db, perspective=0, include_decision=True)
        )

    def _execute(self, h, name: str, args: dict, lua: str):
        """Run one recorded call. Returns (harness, is_error, kind)."""
        tools = self.tools
        if name == "restart":
            try:
                h.engine.destroy()
            except Exception:  # noqa: BLE001
                pass
            h = self._new_harness()
            h.start(lua)
            return h, False, "meta"
        if name in tools.TOOL_TO_HARNESS_METHOD:
            try:
                getattr(h, tools.TOOL_TO_HARNESS_METHOD[name])(
                    **tools.coerce_args(name, args or {})
                )
                return h, False, "response"
            except Exception:  # noqa: BLE001  (the live loops turned every exception into an error result)
                return h, True, "response"
        return h, None, "inspection"

    def verify(self, trace: Path, lua: str, auto_opponent: bool) -> dict:
        recs = []
        with trace.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
        if not recs or recs[0].get("type") != "config":
            return {"verdict": "unreadable", "detail": "first record is not config"}
        surface = "mcp" if (recs[0].get("provider") or {}).get("name") == "mcp-stdio" else "api"
        opp = auto_opponent and surface == "mcp"
        h = self._new_harness()
        h.start(lua)
        if opp and not h.state.game_over:
            self.replay._auto_advance_opponent(h, 0)
        n = {
            "snapshots": 0,
            "calls": 0,
            "auto_declines": 0,
            "recoveries": 0,
            "resumes": 0,
            "error_mismatches": 0,
        }
        first_div = None
        outcome_check = None
        for i, r in enumerate(recs[1:], start=1):
            t = r.get("type")
            try:
                if t == "tool_result":
                    if r.get("skipped_after_batch_error"):
                        continue
                    n["calls"] += 1
                    h, err, kind = self._execute(h, r.get("name"), r.get("arguments") or {}, lua)
                    if kind == "response" and err is not None and bool(r.get("is_error")) != err:
                        n["error_mismatches"] += 1
                        if first_div is None:
                            first_div = {
                                "record": i,
                                "what": "error status",
                                "recorded": bool(r.get("is_error")),
                                "replayed": err,
                                "tool": r.get("name"),
                                "args": r.get("arguments"),
                            }
                    if opp and not err and not h.state.game_over:
                        self.replay._auto_advance_opponent(h, 0)
                elif t == "auto_chain_decline":
                    n["auto_declines"] += 1
                    h.respond_select_chain(index=None)
                    if opp and not h.state.game_over:
                        self.replay._auto_advance_opponent(h, 0)
                elif t == "harness_recovery_advance":
                    n["recoveries"] += 1
                    h.advance()
                elif t == "terminal_chain_drain":
                    while (
                        not h.state.game_over
                        and h.pending is not None
                        and h.pending.msg_name == "MSG_SELECT_CHAIN"
                        and not getattr(h.pending.parsed, "forced", False)
                    ):
                        h.respond_select_chain(index=None)
                        if opp and not h.state.game_over:
                            self.replay._auto_advance_opponent(h, 0)
                elif t == "resume":
                    n["resumes"] += 1
                elif t == "state_snapshot" and isinstance(r.get("state"), dict):
                    n["snapshots"] += 1
                    if first_div is None and h.engine.duel:
                        d = first_difference(self._observe(h), normalise(r["state"]))
                        if d:
                            first_div = {
                                "record": i,
                                "what": "snapshot",
                                "after_tool": r.get("after_tool"),
                                "diff": d,
                                "resumes_before": n["resumes"],
                            }
                elif t == "outcome":
                    rec_lp = [_signed(x) for x in (r.get("lp") or [])]
                    got = {
                        "game_over": h.state.game_over,
                        "winner": h.state.winner,
                        "lp": [_signed(x) for x in h.state.lp],
                        "turn_count": h.state.turn_count,
                    }
                    want = {
                        "game_over": r.get("game_over"),
                        "winner": r.get("winner"),
                        "lp": rec_lp,
                        "turn_count": r.get("turn_count"),
                    }
                    outcome_check = {
                        "recorded": want,
                        "replayed": got,
                        "agree": got["game_over"] == want["game_over"]
                        and got["winner"] == want["winner"],
                        "termination": r.get("termination"),
                    }
            except Exception as e:  # noqa: BLE001
                if first_div is None:
                    first_div = {
                        "record": i,
                        "what": "replay exception",
                        "type": t,
                        "error": f"{type(e).__name__}: {e}",
                        "tb": traceback.format_exc(limit=2),
                    }
                break
        try:
            h.engine.destroy()
        except Exception:  # noqa: BLE001
            pass
        recorded_win = bool(
            outcome_check
            and outcome_check["recorded"]["game_over"]
            and outcome_check["recorded"]["winner"] == 0
        )
        replayed_win = bool(
            outcome_check
            and outcome_check["replayed"]["game_over"]
            and outcome_check["replayed"]["winner"] == 0
        )
        if outcome_check is None:
            verdict = "no_outcome"
        elif first_div is None and outcome_check["agree"]:
            verdict = "pass"
        elif outcome_check["agree"]:
            verdict = "outcome_agrees_with_divergence"
        else:
            verdict = "outcome_differs"
        return {
            "verdict": verdict,
            "surface": surface,
            "counts": n,
            "first_divergence": first_div,
            "outcome": outcome_check,
            "recorded_win": recorded_win,
            "replayed_win": replayed_win,
        }


def _worker(args_tuple):
    repo, dataset_rows, out_dir, auto_opponent, traces = args_tuple
    rp = Replayer(Path(repo))
    done = 0
    for tp in traces:
        tp = Path(tp)
        out = Path(out_dir) / (tp.stem + ".json")
        if out.exists():
            continue
        iid = tp.stem.split(".")[0]
        lua = dataset_rows.get(iid)
        t0 = time.time()
        if lua is None:
            res = {"verdict": "no_instance", "instance_id": iid}
        else:
            try:
                res = rp.verify(tp, lua, auto_opponent)
            except Exception as e:  # noqa: BLE001
                res = {
                    "verdict": "crash",
                    "error": f"{type(e).__name__}: {e}",
                    "tb": traceback.format_exc(limit=3),
                }
        res.update({"trace": str(tp), "instance_id": iid, "seconds": round(time.time() - t0, 2)})
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=str, indent=1))
        tmp.rename(out)
        done += 1
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="the checkout whose src/ is replayed (default: this one)",
    )
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--auto-opponent",
        action="store_true",
        help="MCP traces were run with the server's passive opponent (agentic launchers' default)",
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("traces", nargs="+", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    with a.dataset.open() as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                rows[d["instance_id"]] = d["lua_setup"]
    traces = [
        str(t)
        for t in a.traces
        if t.suffix == ".jsonl" and ".partial-" not in t.name and ".corrupt-" not in t.name
    ]
    chunks = [traces[i :: a.workers] for i in range(a.workers)]
    jobs = [(str(a.repo), rows, str(a.out), a.auto_opponent, c) for c in chunks if c]
    if a.workers == 1:
        for j in jobs:
            _worker(j)
    else:
        import multiprocessing as mp  # noqa: PLC0415

        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            pool.map(_worker, jobs)
    import collections  # noqa: PLC0415

    verdicts = collections.Counter()
    wins = collections.Counter()
    for p in sorted(a.out.glob("*.json")):
        r = json.loads(p.read_text())
        verdicts[r.get("verdict")] += 1
        wins[(r.get("recorded_win"), r.get("replayed_win"))] += 1
    print(
        json.dumps(
            {
                "out": str(a.out),
                "verdicts": dict(verdicts),
                "wins (recorded, replayed)": {str(k): v for k, v in wins.items()},
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
