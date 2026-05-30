"""Retrieval backend selection.

Default behavior:
  - If an embedding index exists at the configured path AND OPENAI_API_KEY is
    set, use embedding retrieval (top-K via cosine similarity).
  - Otherwise fall back to keyword retrieval (token-set overlap).

Backend choice logged via the project logger so it's debuggable at eval time.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

from agentic_insights.logging import log_event
from agentic_insights.retrieval.embedding import _DEFAULT_INDEX_PATH
from agentic_insights.schema import Card


def retrieve(query: str, cards: Iterable[Card], k: int = 3) -> list[Card]:
    """Top-K retrieval over the card set. Picks the best available backend."""
    cards = list(cards)
    if not cards:
        return []

    if _can_use_embedding():
        try:
            from agentic_insights.retrieval.embedding import top_k as embedding_top_k

            results = embedding_top_k(query, cards, k=k)
            log_event(
                "retrieval", {"backend": "embedding", "k": k, "returned": len(results)}
            )
            return results
        except Exception as e:
            log_event("retrieval_error", {"backend": "embedding", "error": str(e)})

    from agentic_insights.retrieval.keyword import top_k as keyword_top_k

    results = keyword_top_k(query, cards, k=k)
    log_event("retrieval", {"backend": "keyword", "k": k, "returned": len(results)})
    return results


def _can_use_embedding() -> bool:
    if not os.environ.get("OPENAI_API_KEY"):
        return False
    return _DEFAULT_INDEX_PATH.exists()
