"""Tests for the self-improvement curator — synthetic stats hitting each
decision branch plus the n-floor gate. No LLM calls; pure aggregation + rules."""

from __future__ import annotations

from pathlib import Path

from agentic_insights.loop.curator import (
    Thresholds,
    analyze,
    proposals_to_dict,
    render_markdown,
)
from agentic_insights.schema import Card, save_card
from agentic_insights.stats import record_eval_outcome


def _events(
    stats_dir: Path,
    card_id: str,
    *,
    n: int,
    div: float,
    quality: float = 0.8,
    predicted: float | None = None,
    applicable: bool = True,
    task_prefix: str = "t",
) -> None:
    for i in range(n):
        record_eval_outcome(
            card_id,
            session_id="test",
            task_id=f"{task_prefix}-{i}",
            eval_pass_id="test-pass",
            judge_predicted_divergence=predicted,
            observed_divergence=div,
            quality_score=quality,
            extra={"labelled_applicable": applicable, "is_distractor": not applicable},
            root=stats_dir,
        )


def _one(proposals, action):
    return [p for p in proposals if p.action == action]


def test_below_floor_is_insufficient_data(tmp_path: Path) -> None:
    _events(tmp_path, "card-thin", n=2, div=0.9)
    [p] = analyze(stats_dir=tmp_path, n_floor=3)
    assert p.action == "insufficient_data"
    assert p.metrics.n_applicable_tasks == 2


def test_floor_counts_distinct_tasks_not_reruns(tmp_path: Path) -> None:
    # Same task re-measured across 10 passes is NOT 10 independent observations.
    for _ in range(10):
        record_eval_outcome(
            "card-rerun",
            session_id="s",
            task_id="only-one-task",
            eval_pass_id="p",  # eval_pass_id irrelevant; task_id is the unit
            judge_predicted_divergence=None,
            observed_divergence=0.9,
            quality_score=0.9,
            extra={"labelled_applicable": True, "is_distractor": False},
            root=tmp_path,
        )
    [p] = analyze(stats_dir=tmp_path, n_floor=3)
    assert p.action == "insufficient_data"
    assert p.metrics.n_applicable_tasks == 1
    assert p.metrics.n_applicable_events == 10


def test_reruns_denoise_but_dont_let_one_task_dominate(tmp_path: Path) -> None:
    # Task A re-run 5× at 0.9, task B once at 0.3. Flat mean would be ~0.80
    # (5*0.9+0.3)/6; two-level weights tasks equally -> (0.9+0.3)/2 = 0.60.
    for _ in range(5):
        record_eval_outcome(
            "card-2", session_id="s", task_id="A", eval_pass_id="p",
            judge_predicted_divergence=None, observed_divergence=0.9, quality_score=0.8,
            extra={"labelled_applicable": True}, root=tmp_path,
        )
    record_eval_outcome(
        "card-2", session_id="s", task_id="B", eval_pass_id="p",
        judge_predicted_divergence=None, observed_divergence=0.3, quality_score=0.8,
        extra={"labelled_applicable": True}, root=tmp_path,
    )
    [p] = analyze(stats_dir=tmp_path, n_floor=2)
    assert p.metrics.n_applicable_tasks == 2
    assert p.metrics.mean_div_applicable == 0.6


def test_demote_low_divergence(tmp_path: Path) -> None:
    _events(tmp_path, "card-known", n=4, div=0.1)
    props = analyze(stats_dir=tmp_path, n_floor=3)
    assert _one(props, "demote")
    assert not _one(props, "promote")


def test_promote_high_divergence_and_quality(tmp_path: Path) -> None:
    _events(tmp_path, "card-good", n=4, div=0.8, quality=0.9)
    props = analyze(stats_dir=tmp_path, n_floor=3)
    assert _one(props, "promote")


def test_rewrite_on_low_quality(tmp_path: Path) -> None:
    _events(tmp_path, "card-poor", n=4, div=0.8, quality=0.3)
    props = analyze(stats_dir=tmp_path, n_floor=3)
    assert _one(props, "rewrite")
    assert not _one(props, "promote")


def test_rewrite_on_calibration_gap(tmp_path: Path) -> None:
    # quality between rewrite (0.5) and promote (0.6) so only the calib gap fires.
    _events(tmp_path, "card-miscal", n=4, div=0.8, quality=0.55, predicted=0.1)
    props = analyze(stats_dir=tmp_path, n_floor=3)
    [r] = _one(props, "rewrite")
    assert r.metrics.mean_calib_gap is not None and r.metrics.mean_calib_gap >= 0.4


def test_retarget_accompanies_primary_action(tmp_path: Path) -> None:
    _events(tmp_path, "card-broad", n=4, div=0.8, quality=0.9, task_prefix="pos")
    _events(tmp_path, "card-broad", n=4, div=0.6, applicable=False, task_prefix="distr")
    props = analyze(stats_dir=tmp_path, n_floor=3)
    assert _one(props, "promote")
    assert _one(props, "retarget")


def test_keep_in_stable_band(tmp_path: Path) -> None:
    _events(tmp_path, "card-mid", n=4, div=0.4, quality=0.8)
    [p] = analyze(stats_dir=tmp_path, n_floor=3)
    assert p.action == "keep"


def _card(cid: str, text: str) -> Card:
    return Card(
        id=cid, trigger_context=text, claim=text, evidence_summary="", evidence_pointer="",
        anti_pattern="", source_repo="test", tags=(),
    )


def test_merge_flags_similar_cosurfacing_pair(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir()
    save_card(_card("ca", "always set request timeout to avoid hangs"), cards_dir / "ca.json")
    save_card(_card("cb", "set request timeout to avoid hangs always"), cards_dir / "cb.json")
    # both clear the floor and co-surface on the same 4 tasks
    _events(stats_dir, "ca", n=4, div=0.7, task_prefix="shared")
    _events(stats_dir, "cb", n=4, div=0.7, task_prefix="shared")
    props = analyze(stats_dir=stats_dir, cards_dir=cards_dir, n_floor=3)
    merges = _one(props, "merge")
    assert merges
    assert merges[0].partner_card_id == "cb"
    assert len(merges[0].shared_task_ids) == 4


def test_merge_skipped_when_dissimilar(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir()
    save_card(_card("ca", "always set request timeout to avoid hangs"), cards_dir / "ca.json")
    save_card(_card("cb", "standardize features before gradient descent training"), cards_dir / "cb.json")
    _events(stats_dir, "ca", n=4, div=0.7, task_prefix="shared")
    _events(stats_dir, "cb", n=4, div=0.7, task_prefix="shared")
    props = analyze(stats_dir=stats_dir, cards_dir=cards_dir, n_floor=3)
    assert not _one(props, "merge")


def test_report_serialization_and_markdown(tmp_path: Path) -> None:
    _events(tmp_path, "card-good", n=4, div=0.8, quality=0.9)
    _events(tmp_path, "card-thin", n=1, div=0.8)
    t = Thresholds()
    props = analyze(stats_dir=tmp_path, n_floor=3, thresholds=t)
    report = proposals_to_dict(props, n_floor=3, thresholds=t)
    assert report["summary"].get("promote") == 1
    assert report["n_floor"] == 3
    md = render_markdown(report)
    assert "PROMOTE" in md
    assert "card-good" in md
    assert "Nothing in `cards/` was modified" in md
