"""Day-1 keyword retrieval stub. Replaced by embedding.py on day 5."""

from __future__ import annotations

import re
from collections.abc import Iterable

from agentic_insights.schema import Card


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


def top_k(query: str, cards: Iterable[Card], k: int = 3) -> list[Card]:
    q = _tokens(query)
    scored = [
        (len(q & _tokens(f"{c.trigger_context} {c.claim} {c.anti_pattern or ''}")), c)
        for c in cards
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for score, c in scored[:k] if score > 0]
