#!/usr/bin/env python3
"""Keep the codex feature lockdown deny-by-default as the CLI moves under it.

The lockdown used to be a hand-written blocklist, and on 2026-08-10 an audit
found six capabilities running ENABLED -- browser_use, browser_use_external,
computer_use, code_mode_host, plugins, image_generation, remote_compaction_v2 --
purely because they shipped after the block was written. A blocklist rots on
every upstream release; nobody notices, because the config still parses.

So the template now carries every live (non-removed, non-deprecated) flag set to
false, generated from the CLI's own registry, and this script stops it rotting:

    --check      exit 1 if any flag is missing from the template, or if any
                 capability-bearing flag survives enabled.  Run after upgrades
                 and in CI.
    --generate   print a regenerated [features] block for the current CLI.

`removed` and `deprecated` flags are deliberately not set. Both already
default to false, and setting them makes codex emit a deprecation `error` item
into EVERY trace -- observed 2026-08-11, three per session
(use_legacy_landlock, web_search_cached, web_search_request), which is noise in
the primary artefact for no security gain. --check verifies their effective
state separately, so one flipping on is still caught.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("restrictions.toml.template")
# Stages we do not write into the template: both already default to false, and
# setting them emits a deprecation error item into every trace.
SKIP_STAGES = frozenset({"removed", "deprecated"})

# The allowlist. Deny-by-default means this stays as close to empty as
# possible, and every entry carries the reason it earned a place.
ALLOWED_ENABLED = {
    "remote_compaction_v2": (
        "Disabling it does not give a clean no-compaction measurement, it gives "
        "a broken one: the model still fills the context, codex still POSTs to "
        "responses/compact, that 404s, and the puzzle never terminates (15 luna "
        "puzzles looped on exactly that). Enabled, the sweep measures the upper "
        "bound; the strict score is recovered post hoc from the same results."
    ),
}


def registry() -> list[tuple[str, str, bool]]:
    """(name, stage, effective_state) for every flag the CLI knows."""
    out = subprocess.run(["codex", "features", "list"], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        sys.exit(f"[lockdown] `codex features list` failed: {out.stderr.strip()[:300]}")
    flags = []
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1] in ("true", "false"):
            flags.append((parts[0], " ".join(parts[1:-1]), parts[-1] == "true"))
    if not flags:
        sys.exit("[lockdown] parsed no flags — has `codex features list` changed format?")
    return flags


def template_flags() -> dict[str, bool]:
    """Flags the template actually sets, from its [features] section only."""
    body, inside = {}, False
    for line in TEMPLATE.read_text().splitlines():
        s = line.strip()
        if s.startswith("["):
            inside = s == "[features]"
            continue
        if not inside or not s or s.startswith("#"):
            continue
        m = re.match(r"^([a-z0-9_]+)\s*=\s*(true|false)$", s)
        if m:
            body[m.group(1)] = m.group(2) == "true"
    return body


def _should_set(name: str, stage: str, enabled: bool) -> bool:
    """Set every flag that is capability-bearing OR currently on.

    Live stages are always set.  `removed` is normally skipped -- the code path
    is gone -- EXCEPT when the flag is still effectively enabled, because
    "removed but on" means the capability is reachable.  That is not
    hypothetical: `collaboration_modes` is removed-stage and enabled, and on
    2026-08-12 a luna puzzle used it to `spawn_agent` a helper and hand it the
    game state.  `deprecated` stays excluded either way, since setting one puts
    a deprecation error item into every trace.
    """
    if stage == "deprecated":
        return False
    if stage == "removed":
        return enabled
    return True


def generate() -> str:
    live = sorted(n for n, stage, enabled in registry() if _should_set(n, stage, enabled))
    return "[features]\n" + "".join(f"{n} = false\n" for n in live)


def check() -> int:
    reg = registry()
    tmpl = template_flags()
    problems = []

    live = {n: stage for n, stage, en in reg if _should_set(n, stage, en)}
    missing = sorted(set(live) - set(tmpl))
    if missing:
        problems.append(
            "flags the CLI knows but the template does not set (NEW CAPABILITY — "
            "regenerate with --generate):\n    " + ", ".join(missing)
        )

    enabled_in_template = sorted(n for n, v in tmpl.items() if v and n not in ALLOWED_ENABLED)
    if enabled_in_template:
        problems.append(
            "template sets flags to true that are not on the allowlist:\n    "
            + ", ".join(enabled_in_template)
        )

    # A deprecated flag that is effectively ON is the case nothing else would
    # catch: it is absent from the template by design, and it is not "new", so
    # neither of the checks above sees it. Catch it by state, not by name.
    # (A flag returning from `removed` to a live stage is caught as `missing`.)
    hot = sorted(n for n, stage, on in reg if stage == "deprecated" and on)
    if hot:
        problems.append(
            "deprecated-stage flags are ENABLED and unset by the template "
            "(pin them explicitly or upgrade):\n    " + ", ".join(hot)
        )

    stale = sorted(set(tmpl) - {n for n, _, _ in reg})
    if stale:
        problems.append(
            "template sets flags the CLI no longer knows (dropped silently, "
            "harmless but misleading):\n    " + ", ".join(stale)
        )

    if problems:
        print("[lockdown] FAIL")
        for p in problems:
            print("  - " + p)
        return 1

    allowed = sorted(n for n, v in tmpl.items() if v)
    print(
        f"[lockdown] OK — {len(live)} live flags; "
        f"{len(reg) - len(live)} removed/deprecated correctly left unset; "
        f"allowlisted-enabled: {', '.join(allowed) if allowed else '(none)'}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--generate", action="store_true")
    args = ap.parse_args()
    if args.generate:
        print(generate(), end="")
        return 0
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
