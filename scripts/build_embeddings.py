#!/usr/bin/env python3
"""Build the embedding index for the active corpus.

Reads cards/, embeds each card via OpenAI's embeddings API, writes a numpy
archive (vectors + card_ids) to embeddings/corpus.npz. Re-run this after
promoting new cards into cards/ so the hook's retrieval stays in sync.

Usage:
  uv run python scripts/build_embeddings.py
  uv run python scripts/build_embeddings.py --cards-dir cards --output embeddings/corpus.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from agentic_insights.retrieval.embedding import (
    _DEFAULT_INDEX_PATH,
    _DEFAULT_MODEL,
    embedding_text,
)
from agentic_insights.schema import load_cards

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def main() -> int:
    p = argparse.ArgumentParser(description="Build embedding index for active corpus.")
    p.add_argument("--cards-dir", default="cards")
    p.add_argument("--output", default=str(_DEFAULT_INDEX_PATH))
    p.add_argument("--model", default=_DEFAULT_MODEL)
    p.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="cards per OpenAI embed call",
    )
    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Add it to .env at the project root "
            "(distinct from OPENROUTER_API_KEY — OpenRouter doesn't expose embeddings)."
        )

    cards_dir = Path(args.cards_dir)
    cards = load_cards(cards_dir)
    if not cards:
        raise SystemExit(f"No cards found in {cards_dir}")
    print(f"Embedding {len(cards)} cards from {cards_dir} with model {args.model}...")

    import openai

    client = openai.OpenAI()

    texts = [embedding_text(c) for c in cards]
    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), args.batch_size):
        batch = texts[i : i + args.batch_size]
        resp = client.embeddings.create(model=args.model, input=batch)
        all_vectors.extend(d.embedding for d in resp.data)
        print(f"  batched {i + len(batch)}/{len(texts)}", file=sys.stderr)

    vectors = np.asarray(all_vectors, dtype=np.float32)
    # Normalize once at build time so cosine sim reduces to a dot product later.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / (norms + 1e-9)

    card_ids = np.array([c.id for c in cards])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, vectors=vectors, card_ids=card_ids)

    print(f"\nBuilt index:")
    print(f"  output: {out_path}")
    print(f"  shape:  {vectors.shape}  ({vectors.nbytes / 1024:.1f} KB)")
    print(f"  model:  {args.model}")
    print(f"  cards:  {len(card_ids)} unique ids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
