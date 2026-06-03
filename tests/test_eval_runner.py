"""Tests for eval/runner.py — the deterministic pieces (aggregation,
run_one_task with mocked LLM callables). The LLM-facing _agent_call and
_judge_call are not exercised here; they're contract-thin and covered by
the end-to-end smoke pass."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from agentic_insights.schema import Card

# eval/runner.py is not a package (intentionally — eval/ is the conventional
# directory for harness scripts, not importable code). Load it as a module
# for tests.
_RUNNER_PATH = Path(__file__).resolve().parent.parent / "eval" / "runner.py"
_spec = importlib.util.spec_from_file_location("eval_runner", _RUNNER_PATH)
runner = importlib.util.module_from_spec(_spec)
sys.modules["eval_runner"] = runner
_spec.loader.exec_module(runner)


def _card(cid: str, trigger: str = "test trigger") -> Card:
    return Card(
        id=cid,
        trigger_context=trigger,
        claim=f"claim for {cid}",
        evidence_summary=f"why for {cid}",
        evidence_pointer="",
        anti_pattern="",
        source_repo="test",
        tags=(),
    )


def test_parse_judge_json_plain_and_fenced() -> None:
    assert runner._parse_judge_json('{"score": 0.7}') == {"score": 0.7}
    assert runner._parse_judge_json('```json\n{"score": 0.2}\n```') == {"score": 0.2}


def test_parse_judge_json_tolerates_prose_wrapper() -> None:
    """The Opus 4.7 divergence judge's documented 1/35 flake: a sentence wraps
    the JSON object. Brace-extraction must recover it instead of crashing."""
    wrapped = (
        'Here is my assessment of the divergence:\n'
        '{"score": 0.0, "channel": "text", "rationale": "identical"}\n'
        'Both actions are the same.'
    )
    assert runner._parse_judge_json(wrapped) == {
        "score": 0.0,
        "channel": "text",
        "rationale": "identical",
    }


def test_parse_judge_json_raises_when_no_object() -> None:
    import pytest as _pytest

    with _pytest.raises(json.JSONDecodeError):
        runner._parse_judge_json("no json at all here")


def test_run_one_task_returns_scored_result_with_mocked_callables(monkeypatch) -> None:
    cards = [_card("c1"), _card("c2")]
    # Force retrieval to a deterministic pick by stubbing it out.
    monkeypatch.setattr(runner, "retrieve", lambda q, cs, k: cards[:1])

    task = {
        "id": "pos-mock",
        "prompt": "do the thing",
        "applicable_card_ids": ["c1"],
        "is_distractor": False,
    }

    calls: list[str] = []

    def agent_fn(system: str, user: str) -> str:
        calls.append(user)
        # Distinguish the two branches by length of user prompt
        return "action_no_cards" if "<prior-insights" not in user else "action_with_cards"

    def divergence_fn(prompt: str) -> dict[str, Any]:
        return {"score": 0.7, "channel": "tool", "rationale": "different tool"}

    def quality_fn(prompt: str) -> dict[str, Any]:
        return {"score": 0.85, "rationale": "addresses applicable prior"}

    r = runner.run_one_task(
        task,
        cards,
        k=1,
        agent_fn=agent_fn,
        divergence_fn=divergence_fn,
        quality_fn=quality_fn,
    )
    assert r.error == ""
    assert r.surfaced_card_ids == ["c1"]
    assert r.action_no_cards == "action_no_cards"
    assert r.action_with_cards == "action_with_cards"
    assert r.divergence_score == 0.7
    assert r.quality_score == 0.85


def test_run_one_task_applies_in_loop_judge_when_provided(monkeypatch) -> None:
    """With the judge enabled, low-divergence cards must be filtered out
    before surfacing, and the per-card predictions land in the TaskResult."""
    cards = [_card("hi"), _card("lo"), _card("mid")]
    monkeypatch.setattr(runner, "retrieve", lambda q, cs, k: cards)

    from agentic_insights.judge.counterfactual import JudgeResult

    pred_table = {"hi": 0.9, "lo": 0.1, "mid": 0.6}

    def in_loop(prompt: str, card) -> JudgeResult:
        return JudgeResult(score=pred_table[card.id], rationale=card.id)

    r = runner.run_one_task(
        {"id": "t", "prompt": "p", "is_distractor": False, "applicable_card_ids": []},
        cards,
        k=3,
        agent_fn=lambda s, u: "act",
        divergence_fn=lambda p: {"score": 0.5, "channel": "tool"},
        quality_fn=lambda p: {"score": 0.5},
        in_loop_judge_fn=in_loop,
        judge_threshold=0.5,
    )
    assert r.surfaced_card_ids == ["hi", "mid"]
    assert r.judge_filtered_out == ["lo"]
    # Predictions are recorded for ALL candidates (kept and dropped), so
    # the calibration plot has both populations.
    assert r.judge_predictions == {"hi": 0.9, "lo": 0.1, "mid": 0.6}


def test_run_one_task_catches_exceptions(monkeypatch) -> None:
    monkeypatch.setattr(runner, "retrieve", lambda q, cs, k: [])

    def agent_fn(s: str, u: str) -> str:
        raise RuntimeError("api down")

    r = runner.run_one_task(
        {"id": "t", "prompt": "p", "is_distractor": False, "applicable_card_ids": []},
        [],
        k=3,
        agent_fn=agent_fn,
        divergence_fn=lambda p: {"score": 0.0},
        quality_fn=lambda p: {"score": 0.0},
    )
    assert r.error.startswith("RuntimeError")
    assert r.surfaced_card_ids == []


def _result(
    *,
    task_id: str,
    is_distractor: bool,
    applicable: list[str],
    surfaced: list[str],
    divergence: float,
    quality: float,
    error: str = "",
):
    return runner.TaskResult(
        task_id=task_id,
        is_distractor=is_distractor,
        applicable_card_ids=applicable,
        surfaced_card_ids=surfaced,
        action_no_cards="a",
        action_with_cards="b",
        divergence_score=divergence,
        divergence_channel="tool",
        divergence_rationale="",
        quality_score=quality,
        quality_rationale="",
        elapsed_s=0.1,
        error=error,
    )


def test_aggregate_metrics_baseline_shape() -> None:
    results = [
        # Positives with surfacing — 2 of 3 have label overlap
        _result(
            task_id="p1",
            is_distractor=False,
            applicable=["c1"],
            surfaced=["c1", "c2"],
            divergence=0.8,
            quality=0.9,
        ),
        _result(
            task_id="p2",
            is_distractor=False,
            applicable=["c3"],
            surfaced=["c3"],
            divergence=0.6,
            quality=0.7,
        ),
        _result(
            task_id="p3",
            is_distractor=False,
            applicable=["c4"],
            surfaced=["c1", "c2"],  # no label overlap
            divergence=0.2,
            quality=0.5,
        ),
        # Distractor with cards surfaced (current top-k always returns) — abstention fails
        _result(
            task_id="d1",
            is_distractor=True,
            applicable=[],
            surfaced=["c1"],
            divergence=0.1,
            quality=0.6,
        ),
        # Distractor with no cards surfaced (e.g., after judge filter lands)
        _result(
            task_id="d2",
            is_distractor=True,
            applicable=[],
            surfaced=[],
            divergence=0.0,
            quality=0.6,
        ),
    ]
    m = runner.aggregate(results)
    assert m.n_tasks == 5
    assert m.n_positive == 3
    assert m.n_distractor == 2
    assert m.n_failed == 0

    # Surfacing precision = mean(div*qual) over positives with surfacing
    # = mean(0.8*0.9, 0.6*0.7, 0.2*0.5) = (0.72 + 0.42 + 0.10) / 3 ≈ 0.413
    assert m.surfacing_precision == pytest.approx((0.72 + 0.42 + 0.10) / 3, abs=1e-6)

    # Abstention precision = distractors with 0 surfaced / total distractors = 1/2
    assert m.abstention_precision == pytest.approx(0.5)
    assert m.abstention_recall == pytest.approx(0.5)

    # Label overlap = 2/3 (p1 and p2 hit labelled cards; p3 did not)
    assert m.label_overlap_rate == pytest.approx(2 / 3)


def test_aggregate_metrics_zero_division_safety() -> None:
    m = runner.aggregate([])
    assert m.n_tasks == 0
    assert m.surfacing_precision == 0.0
    assert m.abstention_precision == 0.0
    assert m.abstention_recall == 0.0
    assert m.label_overlap_rate == 0.0


def test_aggregate_counts_errors_separately() -> None:
    results = [
        _result(
            task_id="ok",
            is_distractor=False,
            applicable=["c1"],
            surfaced=["c1"],
            divergence=0.5,
            quality=0.8,
        ),
        _result(
            task_id="bad",
            is_distractor=False,
            applicable=["c1"],
            surfaced=[],
            divergence=0.0,
            quality=0.0,
            error="RuntimeError: api down",
        ),
    ]
    m = runner.aggregate(results)
    assert m.n_failed == 1
    assert m.n_positive == 1  # only the non-error one
