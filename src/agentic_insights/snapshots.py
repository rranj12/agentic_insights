"""Corpus snapshots — frozen copies of `cards/` + `stats/` taken before each
eval pass. Eval results are reported against a snapshot id, so re-running an
eval against an older corpus is always possible.

Snapshot layout:
  corpus_snapshots/<snapshot_id>/
    cards/
    stats/
    manifest.json   # {snapshot_id, created_at, cards_sha, stats_sha, card_count}

snapshot_id format: `<UTC ISO date>__<8-hex content sha>` — both
timestamp-sortable and content-addressed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

_SNAPSHOT_ROOT = Path(os.environ.get("AGENTIC_INSIGHTS_SNAPSHOT_DIR", "corpus_snapshots"))


@dataclass(frozen=True)
class SnapshotManifest:
    snapshot_id: str
    created_at: str
    cards_sha: str
    stats_sha: str
    card_count: int


def _sha_of_tree(root: Path) -> str:
    """Stable content hash over all files in a tree, ordered by relative path."""
    if not root.exists():
        return hashlib.sha256(b"").hexdigest()
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            h.update(rel.encode())
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def create_snapshot(
    cards_dir: Path,
    stats_dir: Path,
    *,
    snapshot_root: Path | None = None,
    note: str = "",
) -> SnapshotManifest:
    """Copy current cards/ + stats/ into a new snapshot directory and write manifest.

    Returns the manifest. The snapshot_id is stable for the same content
    even when invoked at different times — the time prefix makes them sortable.
    """
    snapshot_root = snapshot_root or _SNAPSHOT_ROOT
    cards_sha = _sha_of_tree(cards_dir)
    stats_sha = _sha_of_tree(stats_dir)
    content_sha = hashlib.sha256((cards_sha + stats_sha).encode()).hexdigest()[:8]
    ts = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    snapshot_id = f"{ts}__{content_sha}"

    dest = snapshot_root / snapshot_id
    dest.mkdir(parents=True, exist_ok=True)

    if cards_dir.exists():
        shutil.copytree(cards_dir, dest / "cards", dirs_exist_ok=True)
    else:
        (dest / "cards").mkdir(exist_ok=True)
    if stats_dir.exists():
        shutil.copytree(stats_dir, dest / "stats", dirs_exist_ok=True)
    else:
        (dest / "stats").mkdir(exist_ok=True)

    card_count = sum(1 for _ in (dest / "cards").glob("*.json"))
    manifest = SnapshotManifest(
        snapshot_id=snapshot_id,
        created_at=ts,
        cards_sha=cards_sha,
        stats_sha=stats_sha,
        card_count=card_count,
    )
    payload = {**asdict(manifest), "note": note}
    (dest / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    return manifest


def load_manifest(snapshot_dir: Path) -> SnapshotManifest:
    data = json.loads((snapshot_dir / "manifest.json").read_text())
    return SnapshotManifest(
        snapshot_id=data["snapshot_id"],
        created_at=data["created_at"],
        cards_sha=data["cards_sha"],
        stats_sha=data["stats_sha"],
        card_count=int(data["card_count"]),
    )


def list_snapshots(snapshot_root: Path | None = None) -> list[SnapshotManifest]:
    snapshot_root = snapshot_root or _SNAPSHOT_ROOT
    if not snapshot_root.exists():
        return []
    out: list[SnapshotManifest] = []
    for d in sorted(snapshot_root.iterdir()):
        if d.is_dir() and (d / "manifest.json").exists():
            out.append(load_manifest(d))
    return out
