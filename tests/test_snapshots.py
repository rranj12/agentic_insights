from pathlib import Path

from agentic_insights.schema import Card, save_card
from agentic_insights.snapshots import create_snapshot, list_snapshots, load_manifest


def _seed(cards_dir: Path, stats_dir: Path) -> None:
    cards_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    save_card(
        Card(
            id="c1",
            trigger_context="editing CI yaml",
            claim="pin tool versions",
            evidence_summary="builds break with floating tags",
            evidence_pointer="",
            anti_pattern="",
            source_repo="hand-written",
        ),
        cards_dir / "c1.json",
    )
    (stats_dir / "c1.jsonl").write_text(
        '{"ts":1,"card_id":"c1","session_id":"x","hook_event":"UserPromptSubmit"}\n'
    )


def test_snapshot_copies_cards_and_stats(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    stats = tmp_path / "stats"
    _seed(cards, stats)
    snapshots = tmp_path / "snapshots"

    manifest = create_snapshot(cards, stats, snapshot_root=snapshots, note="baseline")

    snap_dir = snapshots / manifest.snapshot_id
    assert (snap_dir / "cards" / "c1.json").exists()
    assert (snap_dir / "stats" / "c1.jsonl").exists()
    assert manifest.card_count == 1
    assert manifest.cards_sha and manifest.stats_sha
    assert manifest.cards_sha != manifest.stats_sha


def test_snapshot_id_changes_when_content_changes(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    stats = tmp_path / "stats"
    _seed(cards, stats)
    snapshots = tmp_path / "snapshots"

    m1 = create_snapshot(cards, stats, snapshot_root=snapshots)
    save_card(
        Card(
            id="c2",
            trigger_context="writing tests",
            claim="hit real db",
            evidence_summary="mocks lied",
            evidence_pointer="",
            anti_pattern="",
            source_repo="hand-written",
        ),
        cards / "c2.json",
    )
    m2 = create_snapshot(cards, stats, snapshot_root=snapshots)
    assert m1.snapshot_id != m2.snapshot_id
    assert m1.cards_sha != m2.cards_sha


def test_list_snapshots_returns_chronological(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    stats = tmp_path / "stats"
    _seed(cards, stats)
    snapshots = tmp_path / "snapshots"

    create_snapshot(cards, stats, snapshot_root=snapshots)
    save_card(
        Card(
            id="c2",
            trigger_context="x",
            claim="y",
            evidence_summary="z",
            evidence_pointer="",
            anti_pattern="",
            source_repo="hand-written",
        ),
        cards / "c2.json",
    )
    create_snapshot(cards, stats, snapshot_root=snapshots)

    ms = list_snapshots(snapshots)
    assert len(ms) == 2
    assert ms[0].snapshot_id < ms[1].snapshot_id


def test_load_manifest_roundtrip(tmp_path: Path) -> None:
    cards = tmp_path / "cards"
    stats = tmp_path / "stats"
    _seed(cards, stats)
    snapshots = tmp_path / "snapshots"
    m = create_snapshot(cards, stats, snapshot_root=snapshots, note="hi")
    loaded = load_manifest(snapshots / m.snapshot_id)
    assert loaded == m
