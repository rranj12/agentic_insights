#!/usr/bin/env python3
"""Verify extracted cards against their source documentation.

For each card, fetch its evidence_pointer URL, ask an LLM to classify the
card's claim against the doc, and write a verdict JSON. With --apply, also
rewrite cards whose verdict is inferred-beyond-source or unsupported (using
the model's suggested_fix when available).

This is the standing verify-after-extract pipeline stage. Run it on
cards_staging/ after extraction, before promotion to cards/.

Usage:
  uv run python scripts/verify_cards.py
  uv run python scripts/verify_cards.py --cards-dir cards_staging --apply
  uv run python scripts/verify_cards.py --only sklearn-cv-splitter-instance-breaks-fold-comparison
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import anthropic
import httpx
from dotenv import load_dotenv

from agentic_insights.schema import Card, load_card, load_cards, save_card

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


VERIFICATION_PROMPT = """You are verifying extracted knowledge cards against their source documentation. Be strict — confidently-wrong cards are worse than no cards.

## Source documentation (fetched verbatim from {SOURCE_URL})

---DOC START---
{DOC_CONTENT}
---DOC END---

## Cards to verify (from this same source)

{CARDS_TABLE}

## Classification rubric

For each card, evaluate whether the source doc supports the card's CLAIM + evidence_summary + anti_pattern. Use these verdicts:

- "verbatim-supported": doc directly states the claim (word-level or trivial paraphrase). High confidence.
- "faithful-paraphrase": doc supports the meaning in different words; intent preserved.
- "inferred-beyond-source": doc supports a WEAKER version; card overstates. Examples: card uses "silently", "always", "never", or specific numbers absent from doc; card asserts a negative result the doc doesn't establish.
- "unsupported": doc doesn't mention this or contradicts it.

Be strict. If you find yourself saying "well the doc kind of implies it" — that's inferred-beyond-source.

For inferred-beyond-source and unsupported, propose a corrected claim + evidence_summary + anti_pattern that matches what the doc actually says. Use null for suggested_fix only if the card is unsalvageable.

## Output

Return a JSON array, one object per card, in the same order. No prose, no markdown fences:

[
  {"card_id": "...", "verdict": "...", "doc_quote": "verbatim quote from doc", "issues": ["..."], "suggested_fix": null OR {"claim": "...", "evidence_summary": "...", "anti_pattern": "..."}}
]
"""


# Map github.com browse URLs to raw.githubusercontent.com so we get the file body
_BROWSE_TO_RAW_RE = re.compile(r"^https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$")


def _to_fetchable(url: str) -> str:
    m = _BROWSE_TO_RAW_RE.match(url)
    if m:
        owner, repo, ref, path = m.groups()
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
    return url


def fetch_doc(url: str, cache_dir: Path) -> str:
    """Fetch a doc, cached on disk by URL hash so repeat runs don't re-fetch."""
    import hashlib

    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    cached = cache_dir / f"{key}.txt"
    if cached.exists():
        return cached.read_text(encoding="utf-8")
    cache_dir.mkdir(parents=True, exist_ok=True)
    fetchable = _to_fetchable(url)
    resp = httpx.get(fetchable, follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    text = resp.text
    cached.write_text(text, encoding="utf-8")
    return text


def _cards_table(cards: list[Card]) -> str:
    """Build the per-card block for the verification prompt."""
    blocks = []
    for c in cards:
        blocks.append(
            f"### [{c.id}]\n"
            f"claim: {c.claim}\n"
            f"evidence_summary: {c.evidence_summary}\n"
            f"anti_pattern: {c.anti_pattern or '(none)'}"
        )
    return "\n\n".join(blocks)


def verify_batch(
    cards: list[Card],
    source_url: str,
    doc_content: str,
    *,
    client,
    model: str,
) -> list[dict[str, Any]]:
    """Verify all cards from one source doc in a single LLM call."""
    prompt = VERIFICATION_PROMPT
    prompt = prompt.replace("{SOURCE_URL}", source_url)
    prompt = prompt.replace("{DOC_CONTENT}", doc_content)
    prompt = prompt.replace("{CARDS_TABLE}", _cards_table(cards))

    message = client.messages.create(
        model=model,
        max_tokens=8000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in message.content if b.type == "text").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Model returned non-JSON output for batch {source_url}:\n{text[:500]}\n\n{e}") from e
    if not isinstance(data, list):
        raise SystemExit(f"Expected JSON array, got {type(data).__name__}: {text[:200]}")
    return data


def apply_fix(card_path: Path, suggested_fix: dict[str, Any]) -> None:
    """Rewrite a card's claim/evidence_summary/anti_pattern in place."""
    c = load_card(card_path)
    updated = Card(
        id=c.id,
        trigger_context=c.trigger_context,
        claim=suggested_fix.get("claim", c.claim),
        evidence_summary=suggested_fix.get("evidence_summary", c.evidence_summary),
        evidence_pointer=c.evidence_pointer,
        anti_pattern=suggested_fix.get("anti_pattern", c.anti_pattern),
        source_repo=c.source_repo,
        tags=c.tags,
    )
    save_card(updated, card_path)


def main() -> int:
    p = argparse.ArgumentParser(description="Verify extracted cards against source docs.")
    p.add_argument("--cards-dir", default="cards_staging")
    p.add_argument("--reports-dir", default="verification_reports")
    p.add_argument("--cache-dir", default=".verify_cache")
    p.add_argument("--model", default="anthropic/claude-sonnet-4.5")
    p.add_argument("--only", nargs="*", default=None, help="verify only these card ids")
    p.add_argument(
        "--skip-tags",
        nargs="*",
        default=[],
        help="skip cards carrying any of these tags (e.g. --skip-tags hand-written)",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="rewrite cards whose verdict is inferred-beyond-source / unsupported with suggested_fix",
    )
    args = p.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY required. Set in .env or shell.")

    cards = load_cards(Path(args.cards_dir))
    if args.only:
        cards = [c for c in cards if c.id in set(args.only)]
    if args.skip_tags:
        skip = set(args.skip_tags)
        cards = [c for c in cards if not (skip & set(c.tags))]
    if not cards:
        print("No cards to verify.", file=sys.stderr)
        return 0
    print(f"Verifying {len(cards)} cards from {args.cards_dir}...", file=sys.stderr)

    # Group by evidence_pointer URL — one fetch + one LLM call per source doc
    by_source: dict[str, list[Card]] = defaultdict(list)
    for c in cards:
        if not c.evidence_pointer:
            print(f"  ⚠ skip {c.id}: no evidence_pointer", file=sys.stderr)
            continue
        by_source[c.evidence_pointer].append(c)

    client = anthropic.Anthropic(
        base_url="https://openrouter.ai/api",
        api_key=api_key,
    )
    cache_dir = Path(args.cache_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    counts = {"verbatim-supported": 0, "faithful-paraphrase": 0, "inferred-beyond-source": 0, "unsupported": 0}
    applied = 0
    failed = 0

    for source_url, batch in by_source.items():
        print(f"\n  source: {source_url}  ({len(batch)} cards)", file=sys.stderr)
        try:
            doc = fetch_doc(source_url, cache_dir)
        except Exception as e:
            print(f"    ✗ fetch failed: {e}", file=sys.stderr)
            failed += len(batch)
            continue

        verdicts = verify_batch(batch, source_url, doc, client=client, model=args.model)
        verdict_by_id = {v["card_id"]: v for v in verdicts}

        for c in batch:
            v = verdict_by_id.get(c.id)
            if not v:
                print(f"    ⚠ no verdict returned for {c.id}", file=sys.stderr)
                continue
            verdict = v.get("verdict", "unknown")
            counts[verdict] = counts.get(verdict, 0) + 1
            print(f"    [{verdict:>22s}] {c.id}", file=sys.stderr)
            (reports_dir / f"{c.id}.json").write_text(json.dumps(v, indent=2))

            if args.apply and verdict in ("inferred-beyond-source", "unsupported"):
                fix = v.get("suggested_fix")
                if fix and isinstance(fix, dict):
                    apply_fix(Path(args.cards_dir) / f"{c.id}.json", fix)
                    applied += 1
                    print(f"      → rewritten", file=sys.stderr)

    print(f"\n=== Verification summary ===", file=sys.stderr)
    for verdict, n in counts.items():
        print(f"  {verdict:>22s}: {n}", file=sys.stderr)
    if failed:
        print(f"  {'fetch failures':>22s}: {failed}", file=sys.stderr)
    if args.apply:
        print(f"  {'cards rewritten':>22s}: {applied}", file=sys.stderr)
    print(f"  reports written to {reports_dir}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
