"""UserPromptSubmit hook entrypoint.

Reads JSON from stdin, runs keyword retrieval against the project's card corpus,
formats top-k cards, writes a JSON output with `hookSpecificOutput.additionalContext`.
"""

from __future__ import annotations

import sys
from typing import Any

from agentic_insights.hook._common import load_corpus, run_safely, stats_dir
from agentic_insights.hook.formatter import format_cards
from agentic_insights.hook.session_state import load_state
from agentic_insights.logging import log_event
from agentic_insights.retrieval import retrieve
from agentic_insights.stats import record_surfacing

HOOK_EVENT = "UserPromptSubmit"
TOP_K = 3


def _handle(payload: dict[str, Any]) -> str:
    prompt = (payload.get("prompt") or "").strip()
    session_id = payload.get("session_id") or ""
    if not prompt:
        return ""

    cards = load_corpus(payload)
    if not cards:
        return ""

    surfaced = retrieve(prompt, cards, k=TOP_K)
    if not surfaced:
        log_event(
            "surfaced",
            {"event": HOOK_EVENT, "session_id": session_id, "count": 0, "candidates": len(cards)},
        )
        return ""

    state = load_state(session_id) if session_id else None
    if state is not None:
        state.last_surfaced_ids = [c.id for c in surfaced]
        # Reset signature so the next PreToolUse always re-evaluates against
        # the agent's first action under this new user turn.
        state.last_signature = ""
        state.save()

    _emit_stats(surfaced, session_id, payload)

    log_event(
        "surfaced",
        {
            "event": HOOK_EVENT,
            "session_id": session_id,
            "count": len(surfaced),
            "ids": [c.id for c in surfaced],
            "candidates": len(cards),
        },
    )
    return format_cards(surfaced)


def _emit_stats(surfaced, session_id: str, payload: dict[str, Any]) -> None:
    """Best-effort write of one SurfacingEvent per card. Hook must not fail
    on a stats write error."""
    root = stats_dir(payload)
    for card in surfaced:
        try:
            record_surfacing(card.id, session_id, HOOK_EVENT, root=root)
        except Exception as e:
            log_event(
                "stats_error",
                {"event": HOOK_EVENT, "card_id": card.id, "error": str(e)},
            )


def main() -> int:
    return run_safely(HOOK_EVENT, _handle)


if __name__ == "__main__":
    sys.exit(main())
