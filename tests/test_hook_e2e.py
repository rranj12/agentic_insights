"""End-to-end tests for the hook entrypoints — pipe JSON to stdin, parse JSON stdout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_insights.schema import Card, save_card

REPO_ROOT = Path(__file__).resolve().parent.parent
USER_PROMPT_HOOK = REPO_ROOT / ".venv" / "bin" / "agentic-insights-user-prompt-submit"
PRE_TOOL_HOOK = REPO_ROOT / ".venv" / "bin" / "agentic-insights-pre-tool-use"


def _make_corpus(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_card(
        Card(
            id="ci-pinning",
            trigger_context="editing CI yaml in a python repo",
            claim="pin tool versions in CI; don't use latest",
            evidence_summary="floating tags broke 3 builds in Q4 2025",
            evidence_pointer="github.com/example/repo/pull/123",
            anti_pattern="actions/setup-python@latest",
            source_repo="example/repo",
        ),
        directory / "ci-pinning.json",
    )
    save_card(
        Card(
            id="mock-db",
            trigger_context="writing integration tests for migrations",
            claim="integration tests must hit a real database",
            evidence_summary="mocked tests passed but prod migration failed",
            evidence_pointer="",
            anti_pattern="mocking the database in migration tests",
            source_repo="example/repo",
        ),
        directory / "mock-db.json",
    )


def _run_hook(hook_path: Path, payload: dict, env_overrides: dict | None = None) -> dict:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    result = subprocess.run(
        [str(hook_path)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        env=env,
        timeout=15,
    )
    assert result.returncode == 0, f"hook exited {result.returncode}\nstderr: {result.stderr.decode()}"
    out = result.stdout.decode().strip() or "{}"
    return json.loads(out)


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    return tmp_path / "state"


@pytest.fixture
def cards_dir(tmp_path: Path) -> Path:
    d = tmp_path / "cards"
    _make_corpus(d)
    return d


@pytest.fixture
def stats_dir(tmp_path: Path) -> Path:
    return tmp_path / "stats"


@pytest.fixture
def hook_env(cards_dir: Path, session_dir: Path, stats_dir: Path) -> dict:
    return {
        "AGENTIC_INSIGHTS_CARDS_DIR": str(cards_dir),
        "AGENTIC_INSIGHTS_STATE_DIR": str(session_dir),
        "AGENTIC_INSIGHTS_STATS_DIR": str(stats_dir),
        "AGENTIC_INSIGHTS_LOG_DIR": str(session_dir / "logs"),
    }


def test_user_prompt_submit_emits_stats_event(hook_env: dict, stats_dir: Path) -> None:
    """Every surfaced card must produce a SurfacingEvent in stats/<card_id>.jsonl."""
    _run_hook(
        USER_PROMPT_HOOK,
        {
            "session_id": "stats-test",
            "hook_event_name": "UserPromptSubmit",
            "prompt": "update the CI yaml to use the latest python action",
        },
        hook_env,
    )
    f = stats_dir / "ci-pinning.jsonl"
    assert f.exists(), "expected stats file for surfaced card"
    line = f.read_text().strip().splitlines()[0]
    event = json.loads(line)
    assert event["card_id"] == "ci-pinning"
    assert event["session_id"] == "stats-test"
    assert event["hook_event"] == "UserPromptSubmit"
    # judge fields are absent at hook time
    assert event["judge_predicted_divergence"] is None


def test_user_prompt_submit_injects_relevant_card(hook_env: dict) -> None:
    out = _run_hook(
        USER_PROMPT_HOOK,
        {
            "session_id": "s1",
            "cwd": "/tmp/anywhere",
            "hook_event_name": "UserPromptSubmit",
            "prompt": "update the CI yaml to use the latest python action",
        },
        hook_env,
    )
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "ci-pinning" in ctx
    assert "pin tool versions" in ctx


def test_user_prompt_submit_empty_prompt_yields_no_context(hook_env: dict) -> None:
    out = _run_hook(
        USER_PROMPT_HOOK,
        {"session_id": "s1", "hook_event_name": "UserPromptSubmit", "prompt": ""},
        hook_env,
    )
    assert "hookSpecificOutput" not in out


def test_user_prompt_submit_no_corpus_yields_no_context(tmp_path: Path) -> None:
    env = {
        "AGENTIC_INSIGHTS_CARDS_DIR": str(tmp_path / "missing"),
        "AGENTIC_INSIGHTS_STATE_DIR": str(tmp_path / "state"),
    }
    out = _run_hook(
        USER_PROMPT_HOOK,
        {"session_id": "s1", "hook_event_name": "UserPromptSubmit", "prompt": "anything"},
        env,
    )
    assert "hookSpecificOutput" not in out


def test_user_prompt_submit_malformed_input_fails_open(hook_env: dict) -> None:
    result = subprocess.run(
        [str(USER_PROMPT_HOOK)],
        input=b"this is not json",
        capture_output=True,
        env={**os.environ, **hook_env},
        timeout=15,
    )
    assert result.returncode == 0
    parsed = json.loads(result.stdout.decode() or "{}")
    assert "hookSpecificOutput" not in parsed


def test_pre_tool_use_signature_change_triggers_retrieval(hook_env: dict) -> None:
    first = _run_hook(
        PRE_TOOL_HOOK,
        {
            "session_id": "s2",
            "hook_event_name": "PreToolUse",
            "tool_name": "Edit",
            "tool_input": {"file_path": ".github/workflows/ci.yaml"},
        },
        hook_env,
    )
    assert "hookSpecificOutput" in first

    same_sig = _run_hook(
        PRE_TOOL_HOOK,
        {
            "session_id": "s2",
            "hook_event_name": "PreToolUse",
            "tool_name": "Edit",
            "tool_input": {"file_path": ".github/workflows/other.yaml"},
        },
        hook_env,
    )
    # same category + extension + tail → suppressed
    assert "hookSpecificOutput" not in same_sig

    diff_sig = _run_hook(
        PRE_TOOL_HOOK,
        {
            "session_id": "s2",
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            # tokens "integration" and "tests" lexically match the mock-db card
            "tool_input": {"command": "pytest tests/integration/test_migrations.py"},
        },
        hook_env,
    )
    # category shifted → re-retrieves and finds mock-db
    assert "hookSpecificOutput" in diff_sig
    assert "mock-db" in diff_sig["hookSpecificOutput"]["additionalContext"]


def test_pre_tool_use_missing_tool_name_yields_no_context(hook_env: dict) -> None:
    out = _run_hook(
        PRE_TOOL_HOOK,
        {"session_id": "s3", "hook_event_name": "PreToolUse", "tool_input": {}},
        hook_env,
    )
    assert "hookSpecificOutput" not in out


def test_pre_tool_use_empty_stdin_fails_open() -> None:
    result = subprocess.run(
        [str(PRE_TOOL_HOOK)],
        input=b"",
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0


@pytest.mark.parametrize("body", [b"[1,2,3]", b'"a string"', b"null", b"42"])
def test_non_object_json_root_fails_open(body: bytes) -> None:
    """Regression: stress test found that non-dict JSON roots used to crash with
    exit 1 + empty stdout because the handler called `.get()` on a non-dict."""
    for hook in (USER_PROMPT_HOOK, PRE_TOOL_HOOK):
        result = subprocess.run(
            [str(hook)], input=body, capture_output=True, timeout=15
        )
        assert result.returncode == 0, f"{hook.name} crashed on {body!r}: {result.stderr.decode()}"
        parsed = json.loads(result.stdout.decode() or "{}")
        assert "hookSpecificOutput" not in parsed


def test_malformed_card_in_corpus_fails_open(tmp_path: Path) -> None:
    """A bad JSON file in the cards dir must not propagate an exception out
    of the hook — corpus load failures fall through to no-context."""
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "bad.json").write_text("{ this is not json")
    save_card(
        Card(
            id="ok",
            trigger_context="editing CI yaml",
            claim="pin tool versions",
            evidence_summary="floating tags broke builds",
            evidence_pointer="",
            anti_pattern="",
            source_repo="hand-written",
        ),
        cards / "ok.json",
    )
    env = {
        "AGENTIC_INSIGHTS_CARDS_DIR": str(cards),
        "AGENTIC_INSIGHTS_STATE_DIR": str(tmp_path / "state"),
    }
    out = _run_hook(
        USER_PROMPT_HOOK,
        {"session_id": "bad", "hook_event_name": "UserPromptSubmit", "prompt": "edit ci yaml"},
        env,
    )
    assert "hookSpecificOutput" not in out


def test_state_save_is_atomic_under_concurrency(tmp_path: Path) -> None:
    """20 parallel PreToolUse calls against same session_id must leave the
    state file parseable as JSON."""
    import concurrent.futures

    cards = tmp_path / "cards"
    _make_corpus(cards)
    state_dir = tmp_path / "state"
    env = {
        "AGENTIC_INSIGHTS_CARDS_DIR": str(cards),
        "AGENTIC_INSIGHTS_STATE_DIR": str(state_dir),
    }
    payload = json.dumps(
        {
            "session_id": "concurrent",
            "hook_event_name": "PreToolUse",
            "tool_name": "Edit",
            "tool_input": {"file_path": "x.yaml"},
        }
    ).encode()

    def _go() -> int:
        r = subprocess.run(
            [str(PRE_TOOL_HOOK)],
            input=payload,
            capture_output=True,
            env={**os.environ, **env},
            timeout=15,
        )
        return r.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        rcs = list(ex.map(lambda _: _go(), range(20)))
    assert all(rc == 0 for rc in rcs)

    state_file = state_dir / "concurrent.json"
    assert state_file.exists()
    json.loads(state_file.read_text())  # parses without error


def test_hooks_complete_under_latency_budget(hook_env: dict) -> None:
    """Smoke check that day-1 retrieval is fast. Loose bound; tighten when judge lands."""
    import time

    start = time.time()
    _run_hook(
        USER_PROMPT_HOOK,
        {"session_id": "lat", "hook_event_name": "UserPromptSubmit", "prompt": "edit ci yaml"},
        hook_env,
    )
    elapsed = time.time() - start
    assert elapsed < 2.0, f"hook took {elapsed:.2f}s, budget is 2s"
