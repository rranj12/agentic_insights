"""Format Cards into the text block injected into Claude's context."""

from __future__ import annotations

from collections.abc import Iterable

from agentic_insights.schema import Card

_HEADER = (
    "<prior-insights source=\"agentic-insights\">\n"
    "Curated priors that may apply to this task. "
    "Each card includes a claim, why, and (if applicable) an anti-pattern. "
    "Use them as hints, not rules — verify against the current code before acting.\n"
)
_FOOTER = "</prior-insights>"


def format_card(card: Card) -> str:
    lines = [
        f"[{card.id}] (source: {card.source_repo})",
        f"  When: {card.trigger_context}",
        f"  Claim: {card.claim}",
    ]
    if card.evidence_summary:
        lines.append(f"  Why: {card.evidence_summary}")
    if card.anti_pattern:
        lines.append(f"  Avoid: {card.anti_pattern}")
    if card.evidence_pointer:
        lines.append(f"  Source: {card.evidence_pointer}")
    return "\n".join(lines)


def format_cards(cards: Iterable[Card]) -> str:
    cards = list(cards)
    if not cards:
        return ""
    body = "\n\n".join(format_card(c) for c in cards)
    return f"{_HEADER}\n{body}\n{_FOOTER}"
