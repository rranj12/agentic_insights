"""Card schema and IO. Kept domain-agnostic so tier-2 ML-experiment priors fit
the same model as tier-1 coding conventions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Card:
    id: str
    trigger_context: str
    """Natural-language description of when this prior applies. Embeddings match against this field."""

    claim: str
    """The thing the agent should do, or the fact it should know. One sentence."""

    evidence_summary: str
    """Short inline rationale the agent can act on without dereferencing. Include quantitative anchors when available (e.g. 'overfits below ~2k samples')."""

    evidence_pointer: str
    """Deeper source: commit SHA, PR link, doc anchor, experiment ID. May be empty for hand-written cards."""

    anti_pattern: str
    """The failure mode this card prevents. Empty string if not applicable."""

    source_repo: str
    """Origin of the card. May be a repo slug, a paper id, or 'hand-written'."""

    tags: tuple[str, ...] = field(default_factory=tuple)
    """Optional structured tags for filtering (language, framework, domain). Added when NL trigger_context underperforms."""


def save_card(card: Card, path: Path) -> None:
    path.write_text(json.dumps(asdict(card), indent=2, sort_keys=True) + "\n")


def load_card(path: Path) -> Card:
    data = json.loads(path.read_text())
    data["tags"] = tuple(data.get("tags") or ())
    return Card(**data)


def load_cards(directory: Path) -> list[Card]:
    return [load_card(p) for p in sorted(directory.glob("*.json"))]
