"""Embedding-based coarse retrieval.

Loads a pre-built index (numpy archive of card vectors + ids) from disk,
embeds the query at hook time, returns top-K cards by cosine similarity.

Build the index with `scripts/build_embeddings.py` after corpus changes.

Hook-time path:
  1. Load index from disk (cached after first load via lru_cache)
  2. Embed query (OpenAI API call, ~50-200ms)
  3. Cosine similarity over corpus, top-K argsort, return Cards

If the index is missing or OPENAI_API_KEY is unset, this module raises and
the retrieval __init__ falls back to keyword retrieval.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from agentic_insights.schema import Card

_DEFAULT_INDEX_PATH = Path(
    os.environ.get("AGENTIC_INSIGHTS_EMBED_INDEX", "embeddings/corpus.npz")
)
_DEFAULT_MODEL = os.environ.get("AGENTIC_INSIGHTS_EMBED_MODEL", "text-embedding-3-small")


def embedding_text(card: Card) -> str:
    """Concatenate the card fields used for retrieval matching.

    Order matters less than content; we lean on the embedding model to handle
    that. trigger_context first (most retrieval-relevant), then claim,
    evidence_summary, anti_pattern.
    """
    parts = [card.trigger_context, card.claim, card.evidence_summary, card.anti_pattern]
    return "\n".join(p for p in parts if p)


@functools.lru_cache(maxsize=4)
def _load_index_cached(path_str: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """LRU-cached so repeated hook fires in the same process don't re-read disk.
    Each hook invocation is a fresh process, so this only helps within a single
    call's lifetime if we ever batch multiple retrievals."""
    path = Path(path_str)
    if not path.exists():
        return np.zeros((0, 0), dtype=np.float32), ()
    data = np.load(path, allow_pickle=False)
    vectors = data["vectors"].astype(np.float32)
    card_ids = tuple(str(x) for x in data["card_ids"])
    return vectors, card_ids


def load_index(path: Path | None = None) -> tuple[np.ndarray, list[str]]:
    """Returns (vectors NxD, card_ids list). Empty if no index exists."""
    p = (path or _DEFAULT_INDEX_PATH).resolve()
    vectors, card_ids = _load_index_cached(str(p))
    return vectors, list(card_ids)


def embed_query(text: str, *, model: str | None = None, client=None) -> np.ndarray:
    """Embed a single query string. Imports openai lazily so import-time cost
    is paid only when this code path actually runs."""
    import openai

    client = client or openai.OpenAI()
    resp = client.embeddings.create(model=model or _DEFAULT_MODEL, input=text)
    return np.asarray(resp.data[0].embedding, dtype=np.float32)


def top_k(
    query: str,
    cards: Iterable[Card],
    k: int = 20,
    *,
    index_path: Path | None = None,
    model: str | None = None,
) -> list[Card]:
    """Embedding-based top-K retrieval over the provided card set.

    The index on disk may contain cards no longer in the corpus (stale build);
    we filter to the intersection with the live cards.
    """
    card_list = list(cards)
    if not card_list:
        return []

    vectors, card_ids = load_index(index_path)
    if vectors.size == 0:
        raise RuntimeError(
            f"Embedding index missing at {index_path or _DEFAULT_INDEX_PATH}. "
            f"Run `uv run python scripts/build_embeddings.py` after a corpus change."
        )

    q = embed_query(query, model=model)
    # Cosine similarity. Index vectors are normalized at build time, but be
    # defensive and renormalize here too in case an older index lacks it.
    v_norm = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    q_norm = q / (np.linalg.norm(q) + 1e-9)
    sims = v_norm @ q_norm

    live_by_id = {c.id: c for c in card_list}
    order = np.argsort(-sims)
    results: list[Card] = []
    for i in order:
        cid = card_ids[i]
        if cid in live_by_id:
            results.append(live_by_id[cid])
            if len(results) >= k:
                break
    return results
