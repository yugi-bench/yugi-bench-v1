#!/usr/bin/env python3
"""System-level audit of yugi-bench-v1 agent-mcp-eval sweeps.

Re-derives, per workspace, the on-disk run state + lockdown integrity
independent of any run-batch summary.  This is the SYSTEM view (did the
harness run each puzzle correctly + inside the lockdown), NOT the LLM-
performance view (aggregate-results.py covers solved/lost/draw analysis).

Surfaces:
  - missing workspaces / launchers / exec logs;
  - outcome-event presence (the run-batch skip-sentinel);
  - **lockdown breaches**: tool_use blocks whose name isn't in the allowed
    set for this agent (claude: ``mcp__yugi-bench__*`` + ``ToolSearch``;
    codex: ``mcp__yugi-bench__*`` only — the codex [features] block
    disables shell_tool / unified_exec / apps so no native tool surface
    should be invokable);
  - tracebacks in the exec log (launcher crashed);
  - empty exec logs (launcher ran but produced no JSON — typically auth
    failure or sandbox rejection);
  - init-event drift (unexpected model name, unusual tool advertising).

Usage:
    audit-system.py --agent claude
    audit-system.py --agent codex --csv /tmp/audit-codex.csv
    audit-system.py --agent claude --runs-root ~/yugi-bench-runs \\
                                   --results-root ~/yugi-bench-results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

# Allowed tool names per agent (anything else in tool_use blocks = breach).
ALLOWED_TOOL_PREFIXES = {
    "claude": ("mcp__yugi-bench__",),
    "codex": ("mcp__yugi-bench__",),
}
ALLOWED_TOOL_NAMES = {
    "claude": {"ToolSearch"},
    "codex": set(),
}


def allowed_tool(agent: str, name: str) -> bool:
    if name in ALLOWED_TOOL_NAMES[agent]:
        return True
    return any(name.startswith(p) for p in ALLOWED_TOOL_PREFIXES[agent])


def parse_exec_log(path: Path) -> dict:
    """Walk the workspace's exec log (tee output from exec-launcher.sh)
    and extract structured signals: init event, tool_use names, result
    event, traceback markers."""
    f: dict = {
        "size": 0,
        "n_lines": 0,
        "n_json": 0,
        "init_model": None,
        "init_tools": None,
        "tool_use_names": [],
        "result_is_error": None,
        "result_subtype": None,
        "result_api_error_status": None,
        "has_traceback": False,
    }
    if not path.is_file():
        return f
    f["size"] = path.stat().st_size
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return f
    if "Traceback (most recent call last)" in txt:
        f["has_traceback"] = True
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        f["n_lines"] += 1
        if not s.startswith("{"):
            continue
        try:
            o = json.loads(s)
        except Exception:
            continue
        f["n_json"] += 1
        t = o.get("type")
        if t == "system" and o.get("subtype") == "init":
            f["init_model"] = o.get("model")
            f["init_tools"] = o.get("tools") or []
        elif t == "assistant":
            msg = o.get("message") or {}
            for b in msg.get("content") or []:
                if isinstance(b, dict) and b.get("type") in (
                    "tool_use",
                    "server_tool_use",
                    "mcp_tool_use",
                ):
                    name = b.get("name")
                    if name:
                        f["tool_use_names"].append(name)
        elif t in ("tool_use", "server_tool_use", "mcp_tool_use"):
            name = o.get("name")
            if name:
                f["tool_use_names"].append(name)
        elif t == "result":
            f["result_is_error"] = o.get("is_error")
            f["result_subtype"] = o.get("subtype")
            f["result_api_error_status"] = o.get("api_error_status")
    return f


def get_outcome(jsonl: Path) -> dict | None:
    """Return the outcome event dict from the per-puzzle results jsonl,
    or None if absent (puzzle didn't terminate inside this attempt)."""
    if not jsonl.is_file():
        return None
    try:
        for ln in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except Exception:
                continue
            if o.get("type") == "outcome":
                return o
    except Exception:
        return None
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--agent", required=True, choices=["claude", "codex"])
    ap.add_argument("--runs-root", type=Path, default=Path.home() / "yugi-bench-runs")
    ap.add_argument("--results-root", type=Path, default=Path.home() / "yugi-bench-results")
    ap.add_argument(
        "--csv", type=Path, default=None, help="optional: dump per-workspace table here"
    )
    args = ap.parse_args()

    agent_dir = args.runs_root / args.agent
    if not agent_dir.is_dir():
        print(f"[audit] no {args.agent} workspaces under {agent_dir}", file=sys.stderr)
        return 1
    workspaces = sorted(p for p in agent_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not workspaces:
        print(f"[audit] no {args.agent} workspaces under {agent_dir}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    anomalies: list[tuple[str, str]] = []
    breach_examples: list[str] = []

    for ws in workspaces:
        pid = ws.name
        meta_path = ws / "metadata.json"
        launcher = ws / f"run-{args.agent}-exec.sh"
        # Prefer the durable exec-log copy (mirrored by run_batch_core into
        # the results tree alongside the JSONL); fall back to the workspace
        # copy for back-compat with runs predating the mirror.
        log_path_durable = args.results_root / args.agent / f"{pid}.exec.log"
        log_path_workspace = ws / f"{args.agent}-exec.log"
        log_path = log_path_durable if log_path_durable.is_file() else log_path_workspace
        jsonl = args.results_root / args.agent / f"{pid}.jsonl"

        row: dict = {
            "puzzle_id": pid,
            "has_metadata": meta_path.is_file(),
            "has_launcher": launcher.is_file(),
            "has_exec_log": log_path.is_file(),
            "exec_log_source": (
                "durable"
                if log_path_durable.is_file()
                else "workspace"
                if log_path_workspace.is_file()
                else "missing"
            ),
            "has_results_jsonl": jsonl.is_file(),
        }

        outcome = get_outcome(jsonl)
        row["outcome_present"] = outcome is not None
        # Stable digest (sorted keys) so the audit doesn't depend on knowing
        # the exact outcome-event schema; the full event is preserved in jsonl.
        row["outcome_keys"] = ",".join(sorted(outcome.keys())) if outcome else ""

        parsed = parse_exec_log(log_path)
        row["exec_log_size"] = parsed["size"]
        row["exec_log_lines"] = parsed["n_lines"]
        row["exec_log_json_lines"] = parsed["n_json"]
        row["init_model"] = parsed["init_model"]
        row["init_tools_count"] = len(parsed["init_tools"] or [])
        row["tool_use_count"] = len(parsed["tool_use_names"])
        row["result_is_error"] = parsed["result_is_error"]
        row["result_subtype"] = parsed["result_subtype"]
        row["result_api_error_status"] = parsed["result_api_error_status"]
        row["has_traceback"] = parsed["has_traceback"]

        # Lockdown breach: any tool_use name outside the allowed set.
        breach_names = [n for n in parsed["tool_use_names"] if not allowed_tool(args.agent, n)]
        row["lockdown_breaches"] = len(breach_names)
        if breach_names:
            sample = sorted(set(breach_names))[:5]
            anomalies.append(
                (
                    pid,
                    f"LOCKDOWN BREACH: tool_use names {sample}"
                    f"{' (+more)' if len(set(breach_names)) > 5 else ''}",
                )
            )
            breach_examples.append(f"{pid}: {sample}")

        # Derive a high-level status.
        if not row["has_metadata"]:
            status = "no_workspace"
        elif not row["has_launcher"]:
            status = "no_launcher"
        elif not row["has_exec_log"] and not row["has_results_jsonl"]:
            status = "never_run"
        elif row["outcome_present"]:
            status = "outcome"
        elif row["has_exec_log"]:
            if parsed["has_traceback"]:
                status = "traceback"
            elif (
                parsed["result_api_error_status"]
                and 500 <= int(parsed["result_api_error_status"]) < 600
            ):
                status = "server_error_5xx"
            elif parsed["result_is_error"]:
                status = "result_is_error"
            elif parsed["n_json"] == 0:
                status = "exec_log_no_json"
            else:
                status = "no_outcome"
        else:
            status = "exec_log_missing"
        row["status"] = status

        if status in ("no_workspace", "no_launcher", "exec_log_missing", "exec_log_no_json"):
            anomalies.append((pid, status))
        if parsed["has_traceback"]:
            anomalies.append((pid, "traceback in exec log"))
        rows.append(row)

    # ---------------------------------------------------------------- aggregate
    n = len(rows)
    print(f"agent={args.agent}  workspaces={n}")
    print(f"runs-root    = {args.runs_root}")
    print(f"results-root = {args.results_root}")
    print()

    status_counts = Counter(r["status"] for r in rows)
    print("=== status breakdown ===")
    for s, c in status_counts.most_common():
        print(f"  {c:>5}  {s}")
    print()

    print("=== integrity ===")
    print(f"  metadata.json     : {sum(r['has_metadata'] for r in rows):>4}/{n}")
    print(f"  launcher script   : {sum(r['has_launcher'] for r in rows):>4}/{n}")
    print(f"  exec log present  : {sum(r['has_exec_log'] for r in rows):>4}/{n}")
    print(f"  results jsonl     : {sum(r['has_results_jsonl'] for r in rows):>4}/{n}")
    print(
        f"  outcome event     : {sum(r['outcome_present'] for r in rows):>4}/{n}"
        f"  (the run-batch skip-sentinel)"
    )
    print(f"  lockdown breaches : {sum(r['lockdown_breaches'] > 0 for r in rows):>4}/{n}")
    print(f"  tracebacks        : {sum(r['has_traceback'] for r in rows):>4}/{n}")
    print()

    init_models = Counter(r["init_model"] for r in rows if r["init_model"])
    if init_models:
        print("=== init models seen ===")
        for m, c in init_models.most_common():
            print(f"  {c:>5}  {m}")
        print()

    if breach_examples:
        print("=== lockdown breach examples ===")
        for x in breach_examples[:10]:
            print(f"  {x}")
        if len(breach_examples) > 10:
            print(f"  ... and {len(breach_examples) - 10} more")
        print()

    print(f"=== anomalies: {len(anomalies)} ===")
    for pid, msg in anomalies[:80]:
        print(f"  [{pid}] {msg}")
    if len(anomalies) > 80:
        print(f"  ... and {len(anomalies) - 80} more")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
        print(f"\nper-workspace table -> {args.csv}")

    return 0 if not anomalies else 1


if __name__ == "__main__":
    sys.exit(main())
