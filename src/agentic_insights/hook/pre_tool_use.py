"""PreToolUse hook entrypoint.

Re-runs retrieval only when the trigger signature has shifted since the last
retrieval. Avoids retraining the agent to ignore the channel via constant
low-signal surfacing.

Signature today is (tool_category, file_extension). This is intentionally
coarse for day-1 — week-2 eval will tell us whether finer triggers (e.g.
hashing the query content, or per-file basename) yield better
precision-at-surfaced. See roadmap.md "Triggering Policy Ablations".
"""

from __future__ import annotations

import sys
from typing import Any

from agentic_insights.hook._common import load_corpus, run_safely, stats_dir
from agentic_insights.hook.formatter import format_cards
from agentic_insights.hook.session_state import compute_signature, load_state
from agentic_insights.logging import log_event
from agentic_insights.retrieval import retrieve
from agentic_insights.stats import record_surfacing

HOOK_EVENT = "PreToolUse"
TOP_K = 3
RECENT_TOOL_HISTORY = 10


def _query_text(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Build the retrieval query from the tool's intent.

    Combines tool name with the most informative input field per tool category.
    """
    if not isinstance(tool_input, dict):
        return tool_name
    parts: list[str] = [tool_name]
    for key in ("command", "file_path", "pattern", "query", "url", "notebook_path"):
        v = tool_input.get(key)
        if isinstance(v, str) and v:
            parts.append(v)
    return " ".join(parts)


def _handle(payload: dict[str, Any]) -> str:
    session_id = payload.get("session_id") or ""
    tool_name = payload.get("tool_name") or ""
    tool_input = payload.get("tool_input") or {}
    if not tool_name:
        return ""

    state = load_state(session_id) if session_id else None
    recent = state.recent_tools if state else []
    signature = compute_signature(tool_name, tool_input, recent)

    if state is not None:
        # recent_tools is maintained for the future judge prompt (it'll want
        # to see what the agent has been doing lately); it does not feed the
        # current signature.
        state.recent_tools = (state.recent_tools + [tool_name])[-RECENT_TOOL_HISTORY:]
        if signature == state.last_signature:
            log_event(
                "skipped",
                {
                    "event": HOOK_EVENT,
                    "session_id": session_id,
                    "reason": "signature_unchanged",
                    "signature": signature,
                },
            )
            state.save()
            return ""

    cards = load_corpus(payload)
    if not cards:
        if state is not None:
            state.last_signature = signature
            state.save()
        return ""

    query = _query_text(tool_name, tool_input)
    surfaced = retrieve(query, cards, k=TOP_K)

    if state is not None:
        state.last_signature = signature
        state.last_surfaced_ids = [c.id for c in surfaced]
        state.save()

    log_event(
        "surfaced",
        {
            "event": HOOK_EVENT,
            "session_id": session_id,
            "tool_name": tool_name,
            "signature": signature,
            "count": len(surfaced),
            "ids": [c.id for c in surfaced],
            "candidates": len(cards),
        },
    )

    root = stats_dir(payload)
    for card in surfaced:
        try:
            record_surfacing(card.id, session_id, HOOK_EVENT, root=root)
        except Exception as e:
            log_event(
                "stats_error",
                {"event": HOOK_EVENT, "card_id": card.id, "error": str(e)},
            )

    return format_cards(surfaced) if surfaced else ""


def main() -> int:
    return run_safely(HOOK_EVENT, _handle)


if __name__ == "__main__":
    sys.exit(main())
