import concurrent.futures
import json
from pathlib import Path

from agentic_insights.stats import (
    SurfacingEvent,
    read_events,
    record_eval_outcome,
    record_surfacing,
)


def test_record_surfacing_appends_event(tmp_path: Path) -> None:
    record_surfacing("ci-pin", "sess-1", "UserPromptSubmit", root=tmp_path)
    events = read_events("ci-pin", root=tmp_path)
    assert len(events) == 1
    e = events[0]
    assert e.card_id == "ci-pin"
    assert e.session_id == "sess-1"
    assert e.hook_event == "UserPromptSubmit"
    assert e.judge_predicted_divergence is None
    assert e.observed_divergence is None


def test_record_eval_outcome_includes_judge_fields(tmp_path: Path) -> None:
    record_eval_outcome(
        "mock-db",
        "sess-2",
        task_id="t1",
        eval_pass_id="pass-001",
        judge_predicted_divergence=0.8,
        observed_divergence=0.65,
        quality_score=0.9,
        action_outcome="agent picked late fusion",
        root=tmp_path,
    )
    [e] = read_events("mock-db", root=tmp_path)
    assert e.judge_predicted_divergence == 0.8
    assert e.observed_divergence == 0.65
    assert e.quality_score == 0.9
    assert e.task_id == "t1"
    assert e.eval_pass_id == "pass-001"


def test_multiple_appends_preserve_order(tmp_path: Path) -> None:
    for i in range(5):
        record_surfacing("c", f"s{i}", "PreToolUse", root=tmp_path)
    events = read_events("c", root=tmp_path)
    assert [e.session_id for e in events] == [f"s{i}" for i in range(5)]


def test_malformed_line_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text(
        '{"ts": 1, "card_id": "broken", "session_id": "ok", "hook_event": "UserPromptSubmit"}\n'
        "this is not json\n"
        '{"ts": 2, "card_id": "broken", "session_id": "also-ok", "hook_event": "PreToolUse"}\n'
    )
    events = read_events("broken", root=tmp_path)
    assert len(events) == 2
    assert {e.session_id for e in events} == {"ok", "also-ok"}


def test_card_id_with_slash_is_sanitized(tmp_path: Path) -> None:
    record_surfacing("ns/with/slashes", "s", "UserPromptSubmit", root=tmp_path)
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    assert "/" not in files[0].name


def test_concurrent_appends_produce_valid_jsonl(tmp_path: Path) -> None:
    """20 parallel record_surfacing calls must yield 20 well-formed JSON lines.
    O_APPEND atomicity below PIPE_BUF protects the invariant."""

    def _go(i: int) -> None:
        record_surfacing("hot", f"sess-{i}", "PreToolUse", root=tmp_path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        list(ex.map(_go, range(20)))

    text = (tmp_path / "hot.jsonl").read_text()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) == 20
    for line in lines:
        json.loads(line)  # raises if torn
