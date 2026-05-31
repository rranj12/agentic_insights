"""Tests for the in-loop counterfactual judge.

LLM-facing predict_divergence is covered indirectly via the runner smoke
pass; here we exercise filter_candidates (the only branch with non-trivial
behavior — threshold, fail-open, ordering) and the env-var helpers."""

from __future__ import annotations

import pytest

from agentic_insights.judge import counterfactual as J
from agentic_insights.schema import Card


def _card(cid: str) -> Card:
    return Card(
        id=cid,
        trigger_context=f"when doing {cid}",
        claim=f"do {cid}",
        evidence_summary=f"because {cid}",
        evidence_pointer="",
        anti_pattern="",
        source_repo="test",
        tags=(),
    )


def test_filter_candidates_drops_below_threshold() -> None:
    cards = [_card("a"), _card("b"), _card("c")]
    scores = {"a": 0.9, "b": 0.3, "c": 0.7}

    def fake_predict(prompt: str, card: Card) -> J.JudgeResult:
        return J.JudgeResult(score=scores[card.id], rationale="mock")

    out = J.filter_candidates("p", cards, threshold=0.5, predict_fn=fake_predict)
    kept_ids = [c.id for c, _ in out]
    # 'b' has score 0.3 < 0.5 → dropped. Order preserved for the others.
    assert kept_ids == ["a", "c"]


def test_filter_candidates_preserves_input_order() -> None:
    cards = [_card("x"), _card("y"), _card("z")]

    def fake_predict(prompt: str, card: Card) -> J.JudgeResult:
        return J.JudgeResult(score=0.6, rationale="")

    out = J.filter_candidates("p", cards, threshold=0.5, predict_fn=fake_predict)
    assert [c.id for c, _ in out] == ["x", "y", "z"]


def test_filter_candidates_fails_open_on_error() -> None:
    cards = [_card("ok"), _card("boom"), _card("also_ok")]

    def fake_predict(prompt: str, card: Card) -> J.JudgeResult:
        if card.id == "boom":
            raise RuntimeError("network down")
        return J.JudgeResult(score=0.9, rationale="")

    seen_errors: list[tuple[str, str]] = []

    def on_error(card: Card, e: Exception) -> None:
        seen_errors.append((card.id, type(e).__name__))

    out = J.filter_candidates(
        "p", cards, threshold=0.5, predict_fn=fake_predict, on_error=on_error
    )
    kept_ids = [c.id for c, _ in out]
    # boom kept despite the error (fail-open)
    assert kept_ids == ["ok", "boom", "also_ok"]
    assert seen_errors == [("boom", "RuntimeError")]
    # Rationale flagged
    boom_result = [r for c, r in out if c.id == "boom"][0]
    assert boom_result.rationale.startswith("judge error:")


def test_filter_candidates_empty_input() -> None:
    assert J.filter_candidates("p", [], threshold=0.5, predict_fn=lambda *a: None) == []


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", True),
        ("true", True),
        ("yes", True),
        ("TRUE", True),
        ("0", False),
        ("false", False),
        ("", False),
        ("anything-else", False),
    ],
)
def test_is_enabled_env_var(monkeypatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("AGENTIC_INSIGHTS_USE_JUDGE", value)
    assert J.is_enabled() is expected


def test_is_enabled_unset(monkeypatch) -> None:
    monkeypatch.delenv("AGENTIC_INSIGHTS_USE_JUDGE", raising=False)
    assert J.is_enabled() is False


def test_threshold_default_and_override(monkeypatch) -> None:
    monkeypatch.delenv("AGENTIC_INSIGHTS_JUDGE_THRESHOLD", raising=False)
    assert J.threshold() == 0.5
    monkeypatch.setenv("AGENTIC_INSIGHTS_JUDGE_THRESHOLD", "0.7")
    assert J.threshold() == 0.7
    monkeypatch.setenv("AGENTIC_INSIGHTS_JUDGE_THRESHOLD", "not-a-number")
    assert J.threshold() == 0.5
