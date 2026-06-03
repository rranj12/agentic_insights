"""scripts/demo_session.py — the LIVE surfacing experience, as if you were coding.

Where `scripts/demo.py` *scores* whether cards change the agent (the eval view),
this replays the **actual hooks** — the same code wired into Claude Code — over a
developer's working session, so you can watch the card pop up at the moment it
matters and stay silent otherwise.

Two channels, both real:

  PART 1 — UserPromptSubmit (judge ON): you type a prompt; a relevant prior is
           injected into the agent's context, or the system stays silent. The
           in-loop judge is what makes the silence possible.

  PART 2 — PreToolUse (action-time): the agent is about to run a tool / edit a
           file; a prior surfaces based on that pending action. (Retrieval-only
           today — no judge on this channel yet — so it always proposes its top
           matches; noted honestly below.)

Run:
    uv run python scripts/demo_session.py        # ~2 min, ~$1 (judge calls)

It drives the hooks in-process against the tier-1 corpus (`cards/`), points stats
at a temp dir (never mutates `stats/`), and renders what each hook returns. The
hook fails open, so a stray error prints as "(silent)" rather than crashing.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Configure BEFORE importing the hooks: cards dir, a throwaway stats dir, and the
# judge opt-in. Retrieval binds its embedding index (corpus.npz) at import, which
# matches cards/, so tier-1 works in-process.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
os.environ["AGENTIC_INSIGHTS_CARDS_DIR"] = str(ROOT / "cards")
os.environ["AGENTIC_INSIGHTS_STATS_DIR"] = tempfile.mkdtemp(prefix="demo-session-stats-")
os.environ["AGENTIC_INSIGHTS_USE_JUDGE"] = "1"

from agentic_insights.hook import pre_tool_use as pre_tool  # noqa: E402
from agentic_insights.hook import user_prompt_submit as ups  # noqa: E402

W = 88

# A developer's session on a Go + Python backend. Verified against the live hook:
# the "expect" field is the observed behaviour, shown only if it diverges (so the
# demo stays honest if a judge call drifts).
PROMPT_TURNS = [
    {
        "say": "rename the local variable `tmp` to `parsed_record` everywhere in "
        "parse_payload and update its docstring",
        "expect": "silent",
    },
    {
        "say": "I'm writing a crawler that launches one goroutine per URL across "
        "~50k URLs to fetch them all in parallel. Here's my loop.",
        "expect": "surface",
    },
    {
        "say": "add a helper that formats a time.Time as an RFC3339 string",
        "expect": "silent",
    },
    {
        "say": "we're migrating our lockfile from pip-compile to `uv pip compile`; "
        "requirements.in has fastapi[all] and pydantic[email]",
        "expect": "surface",
    },
    {
        "say": "this Go service follows TIGER STYLE; add a fixed-capacity buffer "
        "pool for incoming records",
        "expect": "surface",
    },
    {
        "say": "add type hints to this Python function's signature",
        "expect": "silent",
    },
]

ACTION_TURNS = [
    {
        "doing": "about to create the crawler's fan-out file",
        "tool_name": "Write",
        "tool_input": {"file_path": "internal/crawler/fanout.go"},
    },
    {
        "doing": "about to regenerate the lockfile",
        "tool_name": "Bash",
        "tool_input": {"command": "uv pip compile requirements.in -o requirements.txt"},
    },
]


def _rule(ch: str = "─") -> str:
    return ch * W


def _box(text: str, indent: str = "   ") -> None:
    top = indent + "╭─ 💡 prior insight → injected into the agent's context " + "─" * 20 + "╮"
    print(top[:W])
    for line in text.splitlines():
        print(f"{indent}│ {line}")
    print(indent + "╰" + "─" * (len(top) - len(indent) - 2) + "╯")


def _card_ids(block: str) -> list[str]:
    return [
        ln.split("]")[0].lstrip("[").strip()
        for ln in block.splitlines()
        if ln.startswith("[")
    ]


def _print_prompt_turn(turn: dict) -> None:
    print()
    print(f"you ▸ {turn['say']}")
    try:
        block = ups._handle(
            {"prompt": turn["say"], "session_id": "demo-session", "cwd": str(ROOT)}
        )
    except Exception as e:  # the real hook fails open; mirror that here
        print(f"      (hook error, treated as silent: {type(e).__name__})")
        return
    if not block:
        print("      · · ·  no insight applies — the system stays silent  · · ·")
        if turn.get("expect") == "surface":
            print("      [note: expected a card here; judge drifted this run]")
        return
    ids = _card_ids(block)
    _box(block)
    if turn.get("expect") == "silent":
        print("      [note: expected silence here; judge drifted this run]")
    print(f"   → {len(ids)} card(s) now in context; the agent answers with this prior in view.")


def _print_action_turn(turn: dict) -> None:
    print()
    desc = ", ".join(f"{k}={v!r}" for k, v in turn["tool_input"].items())
    print(f"agent ▸ {turn['doing']}  ·  {turn['tool_name']}({desc})")
    try:
        block = pre_tool._handle(
            {
                "tool_name": turn["tool_name"],
                "tool_input": turn["tool_input"],
                "session_id": f"demo-action-{turn['tool_name']}",
                "cwd": str(ROOT),
            }
        )
    except Exception as e:
        print(f"      (hook error, treated as silent: {type(e).__name__})")
        return
    if not block:
        print("      · · ·  no insight applies  · · ·")
        return
    ids = _card_ids(block)
    _box(block)
    print(f"   → surfaced from the pending action alone: {ids[0]}"
          + (f" (+{len(ids)-1} more)" if len(ids) > 1 else ""))


def main() -> int:
    print(_rule("█"))
    print("  agentic-insights — live surfacing during a coding session")
    print("  Replays the REAL hooks (the code wired into Claude Code), not the eval harness.")
    print(_rule("█"))
    print()
    print("PART 1 · as you prompt the agent  (UserPromptSubmit hook · judge ON)")
    print(_rule())
    for turn in PROMPT_TURNS:
        _print_prompt_turn(turn)

    print()
    print()
    print("PART 2 · as the agent is about to act  (PreToolUse hook · action-time)")
    print(_rule())
    print("  Retrieval-only channel (no judge yet): it surfaces its top matches for the")
    print("  pending tool call — the card appears from the ACTION, before any code is written.")
    for turn in ACTION_TURNS:
        _print_action_turn(turn)

    print()
    print(_rule("█"))
    print("  The card pops up exactly when a non-obvious prior applies, and the judge keeps")
    print("  the system silent on routine work. Same mechanism runs live in Claude Code —")
    print("  see DEMO.md › 'Wire it into Claude Code' to try it yourself.")
    print(_rule("█"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
