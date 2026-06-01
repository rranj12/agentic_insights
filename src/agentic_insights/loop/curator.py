"""Self-improvement curator — turn accumulated eval stats into proposed corpus
actions, without touching a single card.

Pipeline: stats/*.jsonl  ->  per-card metrics  ->  decision rules  ->  Proposals.

Decision rules (each card-level rule is gated by n_applicable >= n_floor; cards
below the floor are reported as `insufficient_data`, never acted on):

  DEMOTE   mean_div_applicable < demote_below      frontier model already nails it
  PROMOTE  mean_div_applicable >= promote_at        validated load-bearing card
           and mean_quality   >= promote_quality
  REWRITE  mean_div_applicable >= promote_at         good signal, poor delivery, or
           and mean_quality   <  rewrite_quality     judge mis-reads the card
           OR mean_calib_gap  >= rewrite_calib_gap
  RETARGET mean_div_distractor >= retarget_distractor trigger too broad (false positives)
  MERGE    co-surface on >= merge_min_shared tasks    redundancy — flagged for review,
           and claim/trigger Jaccard >= merge_min_sim no merged content drafted

PROMOTE / DEMOTE / REWRITE are mutually exclusive (threshold-partitioned on the
applicable-divergence axis). RETARGET is orthogonal and may accompany any of
them. MERGE is cross-card and detect-and-flag only.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Literal

from agentic_insights.schema import Card, load_cards
from agentic_insights.stats import read_events

Action = Literal[
    "promote", "demote", "rewrite", "retarget", "merge", "keep", "insufficient_data"
]


@dataclass(frozen=True)
class Thresholds:
    """Decision cutoffs. Defaults derive from the tier-1/tier-2 bimodal
    observed-divergence distribution (two modes at <=0.2 and >=0.6)."""

    demote_below: float = 0.2
    promote_at: float = 0.6
    promote_quality: float = 0.6
    rewrite_quality: float = 0.5
    rewrite_calib_gap: float = 0.4
    retarget_distractor: float = 0.4
    merge_min_shared: int = 3
    merge_min_sim: float = 0.3


@dataclass(frozen=True)
class CardMetrics:
    card_id: str
    n_applicable: int
    n_distractor: int
    mean_div_applicable: float | None
    mean_div_distractor: float | None
    mean_quality: float | None
    mean_calib_gap: float | None
    applicable_task_ids: tuple[str, ...]
    snapshot_ids: tuple[str, ...]


@dataclass(frozen=True)
class Proposal:
    card_id: str
    action: Action
    reason: str
    metrics: CardMetrics
    suggested_change: str = ""
    partner_card_id: str = ""  # only for `merge`
    shared_task_ids: tuple[str, ...] = field(default_factory=tuple)


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def aggregate_card(card_id: str, stats_dir: Path) -> CardMetrics:
    """Reduce one card's full stats history to the metrics the rules need.

    Only eval-outcome events (those carrying observed_divergence) count;
    hook-time surfacing events with no judge fields are ignored. Events are
    partitioned positive vs. distractor by `extra.labelled_applicable`."""
    events = [e for e in read_events(card_id, root=stats_dir) if e.observed_divergence is not None]

    applicable = [e for e in events if e.extra.get("labelled_applicable") is True]
    distractor = [e for e in events if e.extra.get("labelled_applicable") is False]

    calib_gaps = [
        abs(e.judge_predicted_divergence - e.observed_divergence)
        for e in events
        if e.judge_predicted_divergence is not None and e.observed_divergence is not None
    ]
    return CardMetrics(
        card_id=card_id,
        n_applicable=len(applicable),
        n_distractor=len(distractor),
        mean_div_applicable=_mean([e.observed_divergence for e in applicable]),  # type: ignore[misc]
        mean_div_distractor=_mean([e.observed_divergence for e in distractor]),  # type: ignore[misc]
        mean_quality=_mean([e.quality_score for e in applicable if e.quality_score is not None]),
        mean_calib_gap=_mean(calib_gaps),
        applicable_task_ids=tuple(sorted({e.task_id for e in applicable if e.task_id})),
        snapshot_ids=tuple(sorted({str(e.extra.get("snapshot_id", "")) for e in events} - {""})),
    )


def _card_level_proposals(m: CardMetrics, t: Thresholds, n_floor: int) -> list[Proposal]:
    if m.n_applicable < n_floor:
        return [
            Proposal(
                card_id=m.card_id,
                action="insufficient_data",
                reason=f"n_applicable={m.n_applicable} < n_floor={n_floor}",
                metrics=m,
            )
        ]

    out: list[Proposal] = []
    div = m.mean_div_applicable or 0.0
    qual = m.mean_quality
    gap = m.mean_calib_gap

    # Primary, divergence-partitioned action (at most one fires).
    if div < t.demote_below:
        out.append(
            Proposal(
                m.card_id, "demote",
                reason=f"mean_div_applicable={div:.2f} < {t.demote_below} — frontier "
                "agent already produces the fix without this card",
                metrics=m,
                suggested_change="Archive or downweight; re-check via a both-branch run.",
            )
        )
    elif div >= t.promote_at and qual is not None and qual >= t.promote_quality:
        out.append(
            Proposal(
                m.card_id, "promote",
                reason=f"mean_div_applicable={div:.2f} >= {t.promote_at} and "
                f"mean_quality={qual:.2f} >= {t.promote_quality} — validated load-bearing card",
                metrics=m,
                suggested_change="Keep; consider boosting retrieval weight / marking validated.",
            )
        )
    elif div >= t.promote_at and (
        (qual is not None and qual < t.rewrite_quality)
        or (gap is not None and gap >= t.rewrite_calib_gap)
    ):
        why = []
        if qual is not None and qual < t.rewrite_quality:
            why.append(f"mean_quality={qual:.2f} < {t.rewrite_quality}")
        if gap is not None and gap >= t.rewrite_calib_gap:
            why.append(f"mean_calib_gap={gap:.2f} >= {t.rewrite_calib_gap}")
        out.append(
            Proposal(
                m.card_id, "rewrite",
                reason=f"mean_div_applicable={div:.2f} >= {t.promote_at} but " + " and ".join(why)
                + " — strong signal, weak delivery or judge mis-reads it",
                metrics=m,
                suggested_change="Sharpen claim/evidence wording so the judge calibrates and "
                "the surfaced action lands; rewrite mints a new card_id.",
            )
        )

    # Orthogonal: false-positive surfacing on distractor contexts.
    if m.mean_div_distractor is not None and m.mean_div_distractor >= t.retarget_distractor:
        out.append(
            Proposal(
                m.card_id, "retarget",
                reason=f"mean_div_distractor={m.mean_div_distractor:.2f} >= "
                f"{t.retarget_distractor} — trigger_context too broad, fires on wrong contexts",
                metrics=m,
                suggested_change="Narrow trigger_context / add opt-in tags so it stops surfacing "
                "on unrelated tasks.",
            )
        )

    if not out:
        out.append(
            Proposal(
                m.card_id, "keep",
                reason=f"mean_div_applicable={div:.2f} in stable band — no action",
                metrics=m,
            )
        )
    return out


_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(card: Card) -> set[str]:
    text = f"{card.trigger_context} {card.claim}".lower()
    return set(_TOKEN.findall(text))


def _merge_proposals(
    metrics: dict[str, CardMetrics], cards: dict[str, Card], t: Thresholds
) -> list[Proposal]:
    """Flag card pairs that co-surface on shared tasks AND have similar
    claim/trigger text. Detect-and-flag only — no merged content drafted."""
    out: list[Proposal] = []
    ids = sorted(metrics)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            shared = set(metrics[a].applicable_task_ids) & set(metrics[b].applicable_task_ids)
            if len(shared) < t.merge_min_shared:
                continue
            if a not in cards or b not in cards:
                continue
            ta, tb = _tokens(cards[a]), _tokens(cards[b])
            union = ta | tb
            sim = len(ta & tb) / len(union) if union else 0.0
            if sim < t.merge_min_sim:
                continue
            out.append(
                Proposal(
                    card_id=a,
                    action="merge",
                    reason=f"co-surfaces with {b} on {len(shared)} shared tasks; "
                    f"claim/trigger Jaccard={sim:.2f} >= {t.merge_min_sim}",
                    metrics=metrics[a],
                    partner_card_id=b,
                    shared_task_ids=tuple(sorted(shared)),
                    suggested_change=f"Review {a} and {b} for redundancy; merge by hand if they "
                    "encode the same prior.",
                )
            )
    return out


def analyze(
    *,
    stats_dir: Path,
    cards_dir: Path | None = None,
    n_floor: int = 10,
    thresholds: Thresholds | None = None,
) -> list[Proposal]:
    """Read every card's stats and return proposals. Pure — no writes."""
    t = thresholds or Thresholds()
    card_ids = sorted(p.stem for p in stats_dir.glob("*.jsonl"))
    metrics = {cid: aggregate_card(cid, stats_dir) for cid in card_ids}

    proposals: list[Proposal] = []
    for cid in card_ids:
        proposals.extend(_card_level_proposals(metrics[cid], t, n_floor))

    cards: dict[str, Card] = {}
    if cards_dir is not None and cards_dir.exists():
        cards = {c.id: c for c in load_cards(cards_dir)}
    # Merge candidates only among cards that cleared the n-floor.
    eligible = {
        cid: m for cid, m in metrics.items() if m.n_applicable >= n_floor
    }
    proposals.extend(_merge_proposals(eligible, cards, t))
    return proposals


# Ordering for reports — actionable first, no-ops last.
_ACTION_ORDER = ["promote", "demote", "rewrite", "retarget", "merge", "keep", "insufficient_data"]


def proposals_to_dict(
    proposals: list[Proposal], *, n_floor: int, thresholds: Thresholds
) -> dict:
    """JSON-serializable proposal report with lineage and a summary count."""
    counts = Counter(p.action for p in proposals)
    return {
        "n_floor": n_floor,
        "thresholds": asdict(thresholds),
        "summary": {a: counts.get(a, 0) for a in _ACTION_ORDER if counts.get(a, 0)},
        "proposals": [
            {
                "card_id": p.card_id,
                "action": p.action,
                "reason": p.reason,
                "suggested_change": p.suggested_change,
                "partner_card_id": p.partner_card_id,
                "shared_task_ids": list(p.shared_task_ids),
                "metrics": asdict(p.metrics),
            }
            for p in sorted(proposals, key=lambda p: (_ACTION_ORDER.index(p.action), p.card_id))
        ],
    }


def render_markdown(report: dict) -> str:
    lines = ["# Corpus self-improvement proposals (propose-only)", ""]
    lines.append(f"- n_floor: **{report['n_floor']}**")
    summary = ", ".join(f"{a}={n}" for a, n in report["summary"].items()) or "(none)"
    lines.append(f"- summary: {summary}")
    lines.append("")
    lines.append("> Nothing in `cards/` was modified. Each item below is a proposal for review.")
    lines.append("")
    current = None
    for p in report["proposals"]:
        if p["action"] != current:
            current = p["action"]
            lines.append(f"## {current.upper()}")
            lines.append("")
        m = p["metrics"]
        head = f"### `{p['card_id']}`"
        if p["partner_card_id"]:
            head += f"  ⇄  `{p['partner_card_id']}`"
        lines.append(head)
        lines.append(f"- **why:** {p['reason']}")
        if p["suggested_change"]:
            lines.append(f"- **suggested:** {p['suggested_change']}")
        lines.append(
            f"- metrics: n_appl={m['n_applicable']} n_distr={m['n_distractor']} "
            f"div_appl={_fmt(m['mean_div_applicable'])} div_distr={_fmt(m['mean_div_distractor'])} "
            f"quality={_fmt(m['mean_quality'])} calib_gap={_fmt(m['mean_calib_gap'])}"
        )
        if m["snapshot_ids"]:
            lines.append(f"- lineage: snapshots {', '.join(m['snapshot_ids'])}")
        lines.append("")
    return "\n".join(lines)


def _fmt(v: float | None) -> str:
    return f"{v:.2f}" if v is not None else "—"
