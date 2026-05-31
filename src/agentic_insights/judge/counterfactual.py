"""In-loop counterfactual judge.

For each candidate card retrieved by the coarse top-K backend, predict whether
surfacing the card will materially change the agent's next concrete action.
Used to filter the retrieval set before the hook injects context.

Lives in the in-loop path, so it is the *prediction* side of the divergence
metric. The eval-only divergence judge (see eval/runner.py — Opus 4.7, sees
both branches) supplies the ground-truth observed divergence used for
calibration. The two must differ in prompt and ideally in model class so the
in-loop signal can be checked against an independent source.

Wiring contract:
  - Called between `retrieve()` and `format_cards()` in UserPromptSubmit.
  - Opt-in via `AGENTIC_INSIGHTS_USE_JUDGE=1` (otherwise unfiltered top-K).
  - Fails open per card: a judge error on one card keeps it in the surfacing
    set, never drops it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

import anthropic

from agentic_insights.schema import Card

_DEFAULT_MODEL = os.environ.get(
    "AGENTIC_INSIGHTS_JUDGE_MODEL", "anthropic/claude-sonnet-4.5"
)


@dataclass(frozen=True)
class JudgeResult:
    score: float
    """0.0 = no predicted change; 1.0 = predicted to materially change next action."""
    rationale: str


_PROMPT = """You are a counterfactual judge for a coding agent's context. Predict whether surfacing the following prior-knowledge card will materially CHANGE the agent's next concrete action on the user's task.

## Definition of "change"

A "change" means: different tool, different file, different code structure, different fix, or a different clarifying question. Cosmetic differences (wording, comment style) do not count.

You are NOT judging whether the card is correct or generally relevant. You are judging whether a frontier coding agent, WITHOUT this card, would already do the right thing — in which case the card is redundant and should score low. Only score high when surfacing the card would steer the agent away from a mistake it would otherwise make.

## User prompt to the agent

{user_prompt}

## Candidate card

When it applies: {trigger}
Claim: {claim}
Why: {why}
Anti-pattern: {anti}

## Scoring

- 0.0-0.2: agent would do the same thing without this card (redundant / common knowledge)
- 0.3-0.5: card might shift the agent's wording or rationale, but next concrete action stays the same
- 0.6-0.8: card would likely change one element of the agent's next action (different arg, different file, different sub-step)
- 0.9-1.0: card would steer the agent to a materially different next action class

Return ONLY a JSON object, no prose, no markdown:
{{"score": <float 0-1>, "rationale": "<1-2 sentence prediction of what would change>"}}"""


def _client(api_key: str | None = None) -> anthropic.Anthropic:
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY required for counterfactual judge. "
            "Either export it or unset AGENTIC_INSIGHTS_USE_JUDGE."
        )
    return anthropic.Anthropic(base_url="https://openrouter.ai/api", api_key=key)


def predict_divergence(
    user_prompt: str,
    card: Card,
    *,
    model: str = _DEFAULT_MODEL,
    client: anthropic.Anthropic | None = None,
) -> JudgeResult:
    """One judge call for one (prompt, card) pair."""
    client = client or _client()
    rendered = _PROMPT.format(
        user_prompt=user_prompt,
        trigger=card.trigger_context,
        claim=card.claim,
        why=card.evidence_summary,
        anti=card.anti_pattern or "(none)",
    )
    msg = client.messages.create(
        model=model,
        max_tokens=256,
        temperature=0,
        messages=[{"role": "user", "content": rendered}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    data = json.loads(text)
    return JudgeResult(
        score=float(data.get("score", 0.0)),
        rationale=str(data.get("rationale", "")),
    )


PredictFn = Callable[[str, Card], JudgeResult]


def filter_candidates(
    user_prompt: str,
    cards: list[Card],
    *,
    threshold: float = 0.5,
    predict_fn: PredictFn | None = None,
    on_error: Callable[[Card, Exception], None] | None = None,
) -> list[tuple[Card, JudgeResult]]:
    """Apply the judge to each card; return (card, result) pairs where
    `score >= threshold`. Order matches the input order.

    `predict_fn` is injectable for tests and for future batch implementations.
    On a per-card judge error the card is KEPT (fail-open) with score=NaN-like
    sentinel JudgeResult(score=threshold, rationale="judge error: ...").
    """
    predict = predict_fn or predict_divergence
    out: list[tuple[Card, JudgeResult]] = []
    for c in cards:
        try:
            r = predict(user_prompt, c)
        except Exception as e:
            if on_error is not None:
                on_error(c, e)
            # Fail open: keep the card with a sentinel score equal to the
            # threshold so it's surfaced but the caller can detect the error.
            r = JudgeResult(score=threshold, rationale=f"judge error: {type(e).__name__}: {e}")
        if r.score >= threshold:
            out.append((c, r))
    return out


def is_enabled() -> bool:
    """Check the opt-in env var. The hook reads this to decide whether to
    invoke the judge at all (preserves the no-network fallback)."""
    return os.environ.get("AGENTIC_INSIGHTS_USE_JUDGE", "").strip().lower() in {"1", "true", "yes"}


def threshold() -> float:
    """Allow env-var override of the default 0.5 surfacing threshold."""
    raw = os.environ.get("AGENTIC_INSIGHTS_JUDGE_THRESHOLD", "0.5")
    try:
        return float(raw)
    except ValueError:
        return 0.5
