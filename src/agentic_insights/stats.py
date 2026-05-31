"""Per-card surfacing stats. Append-only JSONL keyed by card_id.

Stats are mutable corpus state, deliberately separated from immutable card
content. Card rewrites create new card_ids; old ids stay in history. Stats
files survive across snapshots and inform promote / demote / merge / rewrite
decisions once per-card sample size crosses the n-floor.

Two write paths:
  - hook-time `record_surfacing(...)` writes a partial event (no judge fields
    yet) so we can observe surfacing volume even without the eval harness.
  - eval-time `record_eval_outcome(...)` appends the counterfactual + quality
    judge results for a previously-surfaced card on a specific task.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

_STATS_DIR = Path(os.environ.get("AGENTIC_INSIGHTS_STATS_DIR", "stats"))


HookEvent = Literal["UserPromptSubmit", "PreToolUse"]


@dataclass(frozen=True)
class SurfacingEvent:
    """Hook-time event — one written per (card, surfacing). Judge fields blank
    until the eval harness fills them in via `record_eval_outcome`."""

    ts: float
    card_id: str
    session_id: str
    hook_event: str
    task_id: str = ""
    eval_pass_id: str = ""
    judge_predicted_divergence: float | None = None
    observed_divergence: float | None = None
    quality_score: float | None = None
    action_outcome: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _path_for(card_id: str, root: Path | None = None) -> Path:
    root = root or _STATS_DIR
    # card_id may have a slash if you go to tiered ids later; play safe today
    safe = card_id.replace("/", "_")
    return root / f"{safe}.jsonl"


def record_surfacing(
    card_id: str,
    session_id: str,
    hook_event: HookEvent,
    *,
    task_id: str = "",
    eval_pass_id: str = "",
    root: Path | None = None,
) -> None:
    """Hook-time append. Best-effort; failures must not break the hook caller."""
    event = SurfacingEvent(
        ts=time.time(),
        card_id=card_id,
        session_id=session_id,
        hook_event=hook_event,
        task_id=task_id,
        eval_pass_id=eval_pass_id,
    )
    _append(card_id, event, root=root)


def record_eval_outcome(
    card_id: str,
    session_id: str,
    *,
    task_id: str,
    eval_pass_id: str,
    judge_predicted_divergence: float | None,
    observed_divergence: float,
    quality_score: float,
    action_outcome: str = "",
    hook_event: HookEvent = "UserPromptSubmit",
    extra: dict[str, Any] | None = None,
    root: Path | None = None,
) -> None:
    """Eval-harness append. Fills the judge fields for a card that was
    actually run through both branches. `judge_predicted_divergence` may be
    None for baseline passes that run before the in-loop counterfactual
    judge exists."""
    event = SurfacingEvent(
        ts=time.time(),
        card_id=card_id,
        session_id=session_id,
        hook_event=hook_event,
        task_id=task_id,
        eval_pass_id=eval_pass_id,
        judge_predicted_divergence=judge_predicted_divergence,
        observed_divergence=observed_divergence,
        quality_score=quality_score,
        action_outcome=action_outcome,
        extra=extra or {},
    )
    _append(card_id, event, root=root)


def _append(card_id: str, event: SurfacingEvent, root: Path | None) -> None:
    target = _path_for(card_id, root=root)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(asdict(event), sort_keys=True)
    # Single small JSON-line write to an O_APPEND file. On POSIX, writes
    # ≤ PIPE_BUF (4096) are atomic w.r.t. concurrent appenders, which
    # protects the JSONL invariant under parallel hook invocations.
    if len(line) + 1 >= 4096:
        # Pathological case: truncate the extra dict rather than risk a torn
        # line. Should never happen with normal hook payloads.
        truncated = SurfacingEvent(
            **{**asdict(event), "extra": {"_truncated": True}}
        )
        line = json.dumps(asdict(truncated), sort_keys=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_events(card_id: str, root: Path | None = None) -> list[SurfacingEvent]:
    """Load a card's full stats history. Skips malformed lines."""
    path = _path_for(card_id, root=root)
    if not path.exists():
        return []
    events: list[SurfacingEvent] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append(
                SurfacingEvent(
                    ts=float(data.get("ts") or 0.0),
                    card_id=str(data.get("card_id") or ""),
                    session_id=str(data.get("session_id") or ""),
                    hook_event=str(data.get("hook_event") or ""),
                    task_id=str(data.get("task_id") or ""),
                    eval_pass_id=str(data.get("eval_pass_id") or ""),
                    judge_predicted_divergence=_opt_float(data.get("judge_predicted_divergence")),
                    observed_divergence=_opt_float(data.get("observed_divergence")),
                    quality_score=_opt_float(data.get("quality_score")),
                    action_outcome=str(data.get("action_outcome") or ""),
                    extra=dict(data.get("extra") or {}),
                )
            )
    return events


def _opt_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
