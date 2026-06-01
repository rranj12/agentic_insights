"""Run the corpus self-improvement curator and write a proposal report.

Propose-only: reads stats/, never mutates cards/. Writes
loop/proposals/<run_id>.{json,md} for human review.

    uv run python scripts/run_self_improvement.py                 # n_floor=10 (honest default)
    uv run python scripts/run_self_improvement.py --n-floor 5      # demo floor; fires on thin data
    uv run python scripts/run_self_improvement.py --cards-dir cards_tier2 --stats-dir stats
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_insights.loop.curator import (  # noqa: E402
    analyze,
    proposals_to_dict,
    render_markdown,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats-dir", type=Path, default=Path("stats"))
    ap.add_argument("--cards-dir", type=Path, default=Path("cards"),
                    help="card source for merge-candidate claim similarity")
    ap.add_argument("--n-floor", type=int, default=10,
                    help="min applicable eval events before a card is acted on")
    ap.add_argument("--out-dir", type=Path, default=Path("loop/proposals"))
    args = ap.parse_args()

    from agentic_insights.loop.curator import Thresholds

    thresholds = Thresholds()
    proposals = analyze(
        stats_dir=args.stats_dir,
        cards_dir=args.cards_dir,
        n_floor=args.n_floor,
        thresholds=thresholds,
    )
    report = proposals_to_dict(proposals, n_floor=args.n_floor, thresholds=thresholds)

    run_id = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"{run_id}.json"
    md_path = args.out_dir / f"{run_id}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md_path.write_text(render_markdown(report))

    summary = ", ".join(f"{a}={n}" for a, n in report["summary"].items()) or "(no actions)"
    print(f"n_floor={args.n_floor}  ->  {summary}", file=sys.stderr)
    print(f"wrote {json_path}", file=sys.stderr)
    print(f"wrote {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
