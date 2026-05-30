#!/usr/bin/env python3
"""Extract prior-knowledge cards from a source doc using Claude Sonnet.

Reads a documentation file from disk, asks the model to extract cards in the
project schema, validates each card, and writes one JSON per card to an output
directory (default `cards_staging/`). Caller reviews staging output before
promoting cards into `cards/`.

Usage:
  uv run python scripts/extract_cards.py \\
    --input path/to/doc.rst \\
    --source-repo scikit-learn/scikit-learn \\
    --source-url https://scikit-learn.org/stable/common_pitfalls.html \\
    [--output-dir cards_staging] \\
    [--max-cards 12] \\
    [--dry-run]

`--source-url` populates `evidence_pointer` on every extracted card.
`--dry-run` prints to stdout without writing files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

from agentic_insights.schema import Card, load_cards, save_card

# Load .env from the project root if present. Hook scripts may inherit env from
# the parent shell, but interactive runs of this extractor often won't.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


EXTRACTION_PROMPT = """You are extracting prior-knowledge cards from open-source documentation.

A "card" encodes one non-obvious convention or pitfall that would change a competent agent's next action if surfaced at the right moment. The corpus this card joins is read by Claude / GPT-class agents in coding sessions; the bar is high.

## Card schema

```json
{
  "id": "kebab-case-slug-of-the-claim",
  "trigger_context": "natural-language description of WHEN this prior applies — the moment of decision. Used for embedding retrieval.",
  "claim": "ONE sentence: the thing the agent should know or do.",
  "evidence_summary": "Short rationale (~1-3 sentences). Explain WHY the convention exists with reference to a specific failure mode or constraint. Include quantitative anchors when available. Do NOT just restate the claim.",
  "evidence_pointer": "",
  "anti_pattern": "ONE concrete failure mode this card prevents — a scenario, not a negation of the claim. Empty string if no clean anti-pattern applies.",
  "source_repo": "owner/repo",
  "tags": ["1-4 short tags"]
}
```

## Counterfactual bar (critical)

REJECT cards that frontier models already do reliably without prompting:
- "Use type hints." — known.
- "Write docstrings." — known.
- "Use a virtual environment." — known.
- "Pin dependencies." — usually known.
- Any generic "follow PEP 8" / "write tests" / "use descriptive names" — known.

KEEP cards where the agent stops short, misses a compound step, or misjudges a tradeoff:
- A multi-part claim where everyone gets part 1 right but skips parts 2-3.
- A non-obvious interaction between two features (e.g. "X+Y produces silent breakage").
- A specific failure mode you'd only know from experience (e.g. "fork-mode multiprocessing inherits CUDA context").
- A convention with a measurable threshold (e.g. "below ~2k samples").

## Trigger context: be precise

WEAK: "When doing sklearn work."
STRONG: "When fitting a sklearn Pipeline that contains both a feature selector and a target-leakage-prone transform."

The trigger is what retrieval matches against — it must describe the situation, not the domain.

## Evidence summary: WHY not WHAT

WEAK: "Set timeouts on HTTP requests." (restates claim)
STRONG: "requests has no default timeout — a stalled server hangs the call forever, which silently wedges batch jobs that look like they're still running."

## Source fidelity (critical — confidently-wrong cards are worse than no card)

Anchor every claim to what the doc ACTUALLY SAYS. Specifically:

- If you state a behavior ("X does Y"), the doc must directly state Y. Don't infer Y from
  related statements.
- If you cite a number ("0.5-1.0pp", "~16 bytes", "100MB"), the doc must contain that number
  (or one you can directly compute from numbers it contains). Don't estimate.
- If you state a failure mode ("relative paths silently don't work"), the doc must describe
  that failure mode. Don't extrapolate a negative result from the doc's positive statements.

When the doc is suggestive but not definitive (e.g., "this assumes same directory; otherwise use the full path"), STATE WHAT THE DOC SAYS and explicitly flag what it does NOT specify. A card that says "doc says X; the case Y is unspecified, verify before relying" is more useful than a confident overstatement of X-implies-not-Y.

If you find yourself adding "silently", "always", "never", or specific numbers that aren't in the doc, STOP and either delete the claim or weaken it to match the doc.

## House-style vs portable wisdom

If the doc is a CODEBASE'S OWN STYLE GUIDE (TIGER STYLE, a single team's coding rules, a project's strict CONTRIBUTING section), distinguish:

- **Portable principle**: a claim that generalizes (e.g., "split compound assertions for debuggability" — holds anywhere assertions are used).
- **House style**: a claim correct WITHIN this codebase's chosen conventions but noise elsewhere (e.g., "70-line function limit" — only true if the codebase opted in).

For house-style cards, `trigger_context` MUST gate on codebase-opt-in signals. Phrase as: "Working in a codebase that documents [the specific discipline] (e.g., [convention/codebase name]). Signals: [what to look for in the codebase to confirm opt-in]." Add a `house-style` tag.

Without scoping, these cards fire on arbitrary repos and train users to ignore the surface. The whole value of the system is surfacing the right prior at the right moment — a generic codebase-style rule firing on a random repo is the textbook false positive.

If the underlying principle is portable, you may instead REFORMULATE as a portable card and leave the codebase-specific rule as one example in the evidence_summary.

## Existing corpus — DO NOT duplicate these claims

The corpus already contains the cards listed below. Skip any card whose claim
or trigger semantically overlaps with an existing one. If you have a sharper
quantitative anchor or a narrower trigger that adds *new* counterfactual signal
over an existing card, surface that as a NEW card with a clearly distinct id —
but explain the differentiation in the evidence_summary so a reviewer can see
the lift.

{existing_corpus_block}

## Output format

Return a JSON array. No prose before or after, no markdown fences. Each element is a card matching the schema above. The caller will set `evidence_pointer` and `source_repo` — you may leave them blank or fill the obvious value.

If the doc is procedural (how to set up dev env, how to run tests, contributor etiquette) and yields no counterfactual priors, return `[]`. Returning [] is honest and preferred to padding. Returning [] is also the right answer when every plausible card is already covered by the existing corpus.

Aim for between 0 and {max_cards} cards per doc. Quality over quantity. A doc with 3 excellent cards is better than 8 mediocre ones.

## Source documentation

Repo: {source_repo}
URL: {source_url}

---DOC START---
{doc_content}
---DOC END---

Now extract. JSON array only."""


def _slugify(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")[:80]


def _build_existing_corpus_block(existing: list[Card]) -> str:
    if not existing:
        return "(none yet — this is an early extraction pass)"
    lines = []
    for c in existing:
        lines.append(f"- [{c.id}] {c.claim}")
        lines.append(f"    trigger: {c.trigger_context}")
    return "\n".join(lines)


def _render_prompt(
    *,
    source_repo: str,
    source_url: str,
    doc_content: str,
    max_cards: int,
    existing_corpus_block: str,
) -> str:
    """Substitute placeholders explicitly. Avoids str.format() interpreting the
    JSON-schema example's `{` and `}` as format directives."""
    out = EXTRACTION_PROMPT
    out = out.replace("{source_repo}", source_repo)
    out = out.replace("{source_url}", source_url)
    out = out.replace("{doc_content}", doc_content)
    out = out.replace("{max_cards}", str(max_cards))
    out = out.replace("{existing_corpus_block}", existing_corpus_block)
    return out


def extract(
    doc_content: str,
    *,
    source_repo: str,
    source_url: str,
    max_cards: int,
    model: str,
    existing_cards: list[Card] | None = None,
) -> list[dict[str, Any]]:
    """Run the extraction LLM call and return raw card dicts (pre-validation).

    Routes through OpenRouter's Anthropic-compatible endpoint. The anthropic
    SDK is kept; only the base_url and credentials change.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Either export it in your shell, "
            "or put it in .env at the project root."
        )
    client = anthropic.Anthropic(
        base_url="https://openrouter.ai/api",
        api_key=api_key,
    )
    rendered = _render_prompt(
        source_repo=source_repo,
        source_url=source_url,
        doc_content=doc_content,
        max_cards=max_cards,
        existing_corpus_block=_build_existing_corpus_block(existing_cards or []),
    )
    message = client.messages.create(
        model=model,
        max_tokens=8000,
        messages=[{"role": "user", "content": rendered}],
    )
    text = "".join(block.text for block in message.content if block.type == "text").strip()

    # The model is told to emit JSON only, but be forgiving if it wraps in ```
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Model returned non-JSON output:\n{text[:500]}\n\nError: {e}") from e
    if not isinstance(data, list):
        raise SystemExit(f"Expected JSON array, got {type(data).__name__}: {text[:200]}")
    return data


def validate(raw: dict[str, Any], *, source_repo: str, source_url: str) -> Card | str:
    """Return a Card on success, or a string describing why the card was rejected."""
    required = ("trigger_context", "claim", "evidence_summary")
    for f in required:
        v = raw.get(f)
        if not isinstance(v, str) or not v.strip():
            return f"missing/empty required field: {f}"

    # Soft anti-fabrication: reject if evidence_summary just restates claim
    claim = raw["claim"].lower().strip().rstrip(".")
    evidence = raw["evidence_summary"].lower().strip()
    if evidence.startswith(claim) and len(evidence) - len(claim) < 30:
        return "evidence_summary appears to restate claim with no added 'why'"

    card_id = raw.get("id") or _slugify(raw["claim"])
    if not card_id:
        return "could not derive id from claim"

    tags = raw.get("tags") or []
    if not isinstance(tags, list):
        tags = []
    tags_tuple = tuple(str(t) for t in tags if isinstance(t, str))

    return Card(
        id=card_id,
        trigger_context=raw["trigger_context"].strip(),
        claim=raw["claim"].strip(),
        evidence_summary=raw["evidence_summary"].strip(),
        evidence_pointer=source_url,
        anti_pattern=str(raw.get("anti_pattern") or "").strip(),
        source_repo=source_repo,
        tags=tags_tuple,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Extract cards from a doc.")
    p.add_argument("--input", required=True, help="Path to the source doc file")
    p.add_argument("--source-repo", required=True, help="e.g. scikit-learn/scikit-learn")
    p.add_argument("--source-url", required=True, help="canonical URL for evidence_pointer")
    p.add_argument("--output-dir", default="cards_staging", help="staging dir to write cards into")
    p.add_argument(
        "--existing-cards-dirs",
        nargs="*",
        default=["cards", "cards_staging"],
        help="dirs whose existing cards should be shown to the model as 'do not duplicate' context",
    )
    p.add_argument("--max-cards", type=int, default=12)
    p.add_argument(
        "--model",
        default="anthropic/claude-sonnet-4.5",
        help="OpenRouter model slug (verify available slugs at https://openrouter.ai/api/v1/models)",
    )
    p.add_argument("--dry-run", action="store_true", help="print to stdout, don't write files")
    args = p.parse_args()

    existing: list[Card] = []
    for d in args.existing_cards_dirs:
        if Path(d).exists():
            existing.extend(load_cards(Path(d)))
    if existing:
        print(f"Loaded {len(existing)} existing cards as dedup context.", file=sys.stderr)

    doc = Path(args.input).read_text()
    raw_cards = extract(
        doc,
        source_repo=args.source_repo,
        source_url=args.source_url,
        max_cards=args.max_cards,
        model=args.model,
        existing_cards=existing,
    )

    print(f"Model returned {len(raw_cards)} raw cards.", file=sys.stderr)
    accepted: list[Card] = []
    rejected: list[tuple[dict, str]] = []
    for raw in raw_cards:
        result = validate(raw, source_repo=args.source_repo, source_url=args.source_url)
        if isinstance(result, Card):
            accepted.append(result)
        else:
            rejected.append((raw, result))

    if rejected:
        print(f"\nRejected {len(rejected)} cards:", file=sys.stderr)
        for raw, reason in rejected:
            short = (raw.get("claim") or "<no claim>")[:60]
            print(f"  - [{reason}] {short}", file=sys.stderr)

    print(f"\nAccepted {len(accepted)} cards:", file=sys.stderr)
    for c in accepted:
        print(f"  + {c.id}", file=sys.stderr)

    if args.dry_run:
        print(json.dumps([asdict(c) for c in accepted], indent=2))
        return 0

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for c in accepted:
        path = out / f"{c.id}.json"
        save_card(c, path)
    print(f"\nWrote {len(accepted)} cards to {out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
