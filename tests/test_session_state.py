import json
from pathlib import Path

import pytest

from agentic_insights.hook import session_state as ss


@pytest.fixture(autouse=True)
def _isolate_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ss, "_STATE_DIR", tmp_path)


def test_load_missing_returns_empty_state() -> None:
    s = ss.load_state("sess-1")
    assert s.session_id == "sess-1"
    assert s.last_signature == ""
    assert s.last_surfaced_ids == []


def test_save_roundtrip() -> None:
    s = ss.load_state("sess-2")
    s.last_signature = "bash||"
    s.last_surfaced_ids = ["c1", "c2"]
    s.recent_tools = ["Bash", "Edit"]
    s.save()

    s2 = ss.load_state("sess-2")
    assert s2.last_signature == "bash||"
    assert s2.last_surfaced_ids == ["c1", "c2"]
    assert s2.recent_tools == ["Bash", "Edit"]
    assert s2.updated_at > 0


def test_safe_session_id_sanitizes_path_traversal() -> None:
    sid = "../../etc/passwd"
    s = ss.load_state(sid)
    s.save()
    # the written file must live inside the state dir — no escape possible
    assert s.path().resolve().is_relative_to(ss._STATE_DIR.resolve())
    safe = ss._safe_session_id(sid)
    assert "/" not in safe  # separator escape would let it write outside _STATE_DIR


def test_load_with_corrupt_file_returns_empty_state(tmp_path: Path) -> None:
    (tmp_path / "bad.json").write_text("not json {")
    # _STATE_DIR is tmp_path; load with id "bad"
    s = ss.load_state("bad")
    assert s.last_signature == ""


def test_compute_signature_changes_on_category_shift() -> None:
    a = ss.compute_signature("Bash", {"command": "ls"}, [])
    b = ss.compute_signature("Edit", {"file_path": "x.py"}, [])
    assert a != b


def test_compute_signature_changes_on_extension_shift() -> None:
    a = ss.compute_signature("Edit", {"file_path": "x.py"}, [])
    b = ss.compute_signature("Edit", {"file_path": "x.yaml"}, [])
    assert a != b


def test_compute_signature_stable_for_same_inputs() -> None:
    a = ss.compute_signature("Bash", {"command": "ls"}, ["Read", "Read"])
    b = ss.compute_signature("Bash", {"command": "different command"}, ["Read", "Read"])
    # signature ignores command content, only tool category + ext + recent tail
    assert a == b


def test_compute_signature_handles_missing_extension() -> None:
    sig = ss.compute_signature("Read", {"file_path": "Makefile"}, [])
    assert sig == "read|"


def test_mcp_tool_category() -> None:
    sig = ss.compute_signature("mcp__github__create_issue", {}, [])
    assert sig.startswith("mcp|")
