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
from agentic_insights.judge import counterfactual
from agentic_insights.logging import log_event
from agentic_insights.retrieval import retrieve
from agentic_insights.schema import Card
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

    candidates = retrieve(prompt, cards, k=TOP_K)
    surfaced: list[Card] = _maybe_filter_with_judge(prompt, candidates, session_id)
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


def _maybe_filter_with_judge(
    prompt: str, candidates: list[Card], session_id: str
) -> list[Card]:
    """Apply the counterfactual judge if enabled; otherwise pass-through.

    Judge errors on individual cards fail open (card kept). A complete judge
    failure (e.g. missing OPENROUTER_API_KEY) also falls back to the unfiltered
    candidate list — the hook must not break the user's session.
    """
    if not counterfactual.is_enabled() or not candidates:
        return list(candidates)
    try:
        results = counterfactual.filter_candidates(
            prompt, candidates, threshold=counterfactual.threshold()
        )
    except Exception as e:
        log_event(
            "judge_error",
            {"event": HOOK_EVENT, "session_id": session_id, "error": str(e)},
        )
        return list(candidates)
    log_event(
        "judge_decisions",
        {
            "event": HOOK_EVENT,
            "session_id": session_id,
            "candidates": [c.id for c in candidates],
            "kept": [(c.id, round(r.score, 3)) for c, r in results],
        },
    )
    return [c for c, _ in results]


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
