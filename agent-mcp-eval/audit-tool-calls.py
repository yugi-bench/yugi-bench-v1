#!/usr/bin/env python3
"""Audit agent-MCP exec logs for tool calls outside the sanctioned surface.

Why exec logs and not the results JSONLs: the results tree records ENGINE
events, written by the MCP server. A call the agent made to some other tool --
a shell, a browser, a web search -- never reaches the engine and so leaves no
trace there at all. The exec log is the agent-side stream and the only place
such a call is visible.

Method is enumerate-then-classify, not grep-for-known-bad: every distinct
item/event type and every tool name in the corpus is counted, and anything
outside the sanctioned set is reported. A capability we failed to imagine
still shows up as an unrecognised type.

    python3 audit_tool_calls.py <dir-or-file> [...]         # codex + claude
    python3 audit_tool_calls.py --json <dir> > report.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# The 25 tools prep-session.sh puts in enabled_tools, i.e. the whole game
# surface. Anything else from the yugi-bench server is equally a finding.
SANCTIONED_MCP = {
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

# Codex item types that are narration/bookkeeping rather than a tool the agent
# invoked. Everything not listed here and not mcp_tool_call is reported.
CODEX_BENIGN_ITEMS = {
    "agent_message",
    "reasoning",
    "error",
    "todo_list",
}
# Item types that are outright benchmark breaches rather than merely unexpected,
# called out by name so a reader of the report does not have to recognise them.
CODEX_BREACH_ITEMS = {
    "collab_tool_call": "multi-agent collaboration (spawn_agent/send_input)",
    "command_execution": "shell command execution",
    "web_search_call": "web search",
    "file_change": "filesystem write",
}
# Claude: the launcher passes --tools=ToolSearch, so builtins are stripped
# entirely; ToolSearch is kept deliberately for MCP schema lookup.
CLAUDE_SANCTIONED_TOOLS = {"ToolSearch"}


def _payload_text(result: object) -> str:
    """Flatten an MCP result to the text it actually handed the agent."""
    if result is None:
        return ""
    if isinstance(result, dict):
        parts = []
        for block in result.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        if parts:
            return "".join(parts)
    return json.dumps(result)


def _is_empty_payload(text: str) -> bool:
    """True when a served call disclosed nothing.

    Empty enumerations are the case that matters here: every non-sanctioned
    call in the codex corpus was a resource probe against a server that
    registers no resources at all, so it returned `{"resources":[]}` and told
    the agent nothing.  Parse rather than string-match, so a NON-empty
    enumeration is never waved through.
    """
    text = (text or "").strip()
    if not text:
        return True
    try:
        obj = json.loads(text)
    except Exception:
        return False
    if isinstance(obj, dict):
        return all(
            (isinstance(v, (list, dict, str)) and len(v) == 0) or v is None for v in obj.values()
        )
    return isinstance(obj, list) and not obj


def audit_codex(path: Path, acc: dict) -> None:
    for raw in path.read_text(errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except Exception:
            acc["unparsed_lines"][path.name] += 1
            continue
        if not isinstance(ev, dict):
            continue
        item = ev.get("item")
        if not isinstance(item, dict):
            continue
        itype = item.get("type") or "<none>"
        acc["item_types"][itype] += 1
        if itype == "mcp_tool_call":
            if item.get("status") == "in_progress":
                continue  # the paired item.completed carries the verdict
            server = item.get("server") or "<none>"
            tool = item.get("tool") or "<none>"
            acc["mcp_calls"][(server, tool)] += 1
            sanctioned = server == "yugi-bench" and tool in SANCTIONED_MCP
            if sanctioned:
                acc["ok"][path.name] += 1
            else:
                acc["violations"][("mcp", server, tool)].add(path.name)
                acc["rejected"][path.name] += 1
                acc["rejected_names"][f"{server}/{tool}"] += 1
                # Attempted / refused / served is not enough: an enumeration
                # call that succeeds against a server exposing nothing returns
                # an empty list, which is a completed call that discloses
                # nothing.  Judge the payload, not the status code.
                if item.get("error"):
                    acc["outcome"]["refused"] += 1
                else:
                    payload = _payload_text(item.get("result"))
                    if _is_empty_payload(payload):
                        acc["outcome"]["served_empty"] += 1
                        acc["empty_payloads"][payload[:120]] += 1
                    else:
                        acc["outcome"]["served_with_content"] += 1
                        acc["served_calls"][(path.name, f"{server}/{tool}")] += 1
        elif itype in CODEX_BREACH_ITEMS:
            acc["violations"][("BREACH-ITEM", f"{itype} = {CODEX_BREACH_ITEMS[itype]}", "")].add(
                path.name
            )
            acc["breach_items"][itype] += 1
        elif itype not in CODEX_BENIGN_ITEMS:
            # Non-MCP item that is not pure narration: candidate tool use.
            acc["violations"][("item", itype, "")].add(path.name)


def audit_claude(path: Path, acc: dict) -> None:
    pending: dict[str, str] = {}
    for raw in path.read_text(errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except Exception:
            acc["unparsed_lines"][path.name] += 1
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "assistant":
            for block in ev.get("message", {}).get("content", []) or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name") or "<none>"
                acc["item_types"]["tool_use"] += 1
                pending[block.get("id")] = name
                if name.startswith("mcp__yugi-bench__"):
                    bare = name[len("mcp__yugi-bench__") :]
                    acc["mcp_calls"][("yugi-bench", bare)] += 1
                    acc["ok"][path.name] += 1
                    if bare not in SANCTIONED_MCP:
                        acc["violations"][("mcp", "yugi-bench", bare)].add(path.name)
                elif name in CLAUDE_SANCTIONED_TOOLS:
                    acc["mcp_calls"][("<builtin>", name)] += 1
                    acc["ok"][path.name] += 1
                else:
                    acc["violations"][("tool", name, "")].add(path.name)
                    acc["rejected"][path.name] += 1
                    acc["rejected_names"][name] += 1
        elif ev.get("type") == "user":
            # Whether a non-sanctioned call was REFUSED or SERVED is the whole
            # question: an attempt proves nothing, a success is a breach.
            for block in ev.get("message", {}).get("content", []) or []:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                name = pending.pop(block.get("tool_use_id"), None)
                if name is None:
                    continue
                sanctioned = name.startswith("mcp__yugi-bench__") or name in CLAUDE_SANCTIONED_TOOLS
                if not sanctioned:
                    if block.get("is_error"):
                        acc["outcome"]["refused"] += 1
                    else:
                        payload = _payload_text(block.get("content"))
                        if _is_empty_payload(payload):
                            acc["outcome"]["served_empty"] += 1
                            acc["empty_payloads"][payload[:120]] += 1
                        else:
                            acc["outcome"]["served_with_content"] += 1
                            acc["served_calls"][(path.name, name)] += 1


def _looks_like_codex(path: Path) -> bool:
    """Which agent wrote this log?

    Deliberately NOT a peek at the first few KB: once RUST_LOG was turned up,
    codex logs OPEN with tracing lines, so a head-only probe stopped finding
    the JSON markers and silently routed every codex log to the claude parser.
    Scan the whole file for whichever agent's marker appears first, and treat a
    file with neither as codex only if it carries codex tracing.
    """
    text = path.read_text(errors="replace")
    for marker, is_codex in (
        ('"thread.started"', True),
        ('"item.completed"', True),
        ('"type":"assistant"', False),
        ('"type": "assistant"', False),
    ):
        if marker in text:
            return is_codex
    return "codex_core::" in text or "codex_otel" in text


def new_acc() -> dict:
    return {
        "item_types": Counter(),
        "mcp_calls": Counter(),
        "violations": defaultdict(set),
        "unparsed_lines": Counter(),
        "ok": Counter(),
        "rejected": Counter(),
        "rejected_names": Counter(),
        "served_calls": Counter(),
        "empty_payloads": Counter(),
        "breach_items": Counter(),
        "outcome": Counter(),
        "files": 0,
    }


def collect(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    out = []
    for pat in ("*.exec.log", "codex-exec.log", "claude-exec.log"):
        out.extend(target.rglob(pat))
    return sorted(set(out))


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    as_json = "--json" in sys.argv
    acc = new_acc()

    for target in args:
        for f in collect(Path(target)):
            acc["files"] += 1
            if _looks_like_codex(f):
                audit_codex(f, acc)
            else:
                audit_claude(f, acc)

    report = {
        "files_audited": acc["files"],
        "item_types": dict(acc["item_types"]),
        "tool_calls": {f"{s}/{t}": n for (s, t), n in acc["mcp_calls"].most_common()},
        "violations": {
            f"{kind}:{a}{('/' + b) if b else ''}": sorted(files)
            for (kind, a, b), files in acc["violations"].items()
        },
        "unparsed_lines": dict(acc["unparsed_lines"]),
    }
    if as_json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"files audited: {report['files_audited']}")
    print("\nitem/event types seen:")
    for k, v in sorted(acc["item_types"].items(), key=lambda kv: -kv[1]):
        print(f"  {v:>8}  {k}")
    print("\ntool calls:")
    for k, v in acc["mcp_calls"].most_common():
        print(f"  {v:>8}  {k[0]}/{k[1]}")
    # A puzzle where most actions hard-error is not being measured on the
    # puzzle -- it is stuck in a naming loop the harness never corrects.  These
    # outcomes stay valid (a refused call reaches no engine and burns no tool
    # budget) but their trajectories are degraded, so surface them.
    burn = [
        (f, acc["rejected"][f], acc["ok"][f] + acc["rejected"][f])
        for f in acc["rejected"]
        if acc["rejected"][f] >= 20
        and acc["rejected"][f] / max(1, acc["ok"][f] + acc["rejected"][f]) >= 0.20
    ]
    if burn:
        print("\nDEGRADED TRAJECTORIES (>=20 refused calls and >=20% of actions):")
        for f, r, t in sorted(burn, key=lambda x: -x[1]):
            print(f"  {f}: {r}/{t} refused ({100 * r / t:.1f}%)")

    if acc["outcome"]:
        print(f"\nnon-sanctioned call outcomes: {dict(acc['outcome'])}")
    for payload, n in acc["empty_payloads"].most_common(5):
        print(f"  served-but-empty payload x{n}: {payload}")
    if acc["breach_items"]:
        print("\n*** BREACH — capability items outside the MCP surface: ***")
        for k, n in acc["breach_items"].most_common():
            print(f"  {k} ({CODEX_BREACH_ITEMS[k]}): {n}")
    if acc["served_calls"] or acc["breach_items"]:
        print("\n*** BREACH — non-sanctioned calls served WITH CONTENT: ***")
        for (fname, tool), n in acc["served_calls"].most_common():
            print(f"  {fname}: {tool} x{n}")
        return 2

    if report["violations"]:
        print(f"\n*** ATTEMPTED but not served: {len(report['violations'])} distinct ***")
        for k, files in report["violations"].items():
            print(
                f"  {k}  in {len(files)} file(s): {', '.join(files[:5])}"
                + (" ..." if len(files) > 5 else "")
            )
        return 1
    print("\nno unsanctioned tool calls found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
