from pathlib import Path

from agentic_insights.schema import Card, load_card, save_card


def test_roundtrip(tmp_path: Path) -> None:
    card = Card(
        id="test-001",
        trigger_context="when editing CI yaml in a python repo",
        claim="pin tool versions in CI; don't use 'latest'",
        evidence_summary="floating tags broke 3 builds in repo X in Q4 2025.",
        evidence_pointer="github.com/example/repo/pull/123",
        anti_pattern="using actions/setup-python@latest",
        source_repo="example/repo",
    )
    path = tmp_path / "test-001.json"
    save_card(card, path)
    loaded = load_card(path)
    assert loaded == card
