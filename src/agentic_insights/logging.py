"""Structured JSONL trace logger. Every retrieval + judge decision goes here so
failures and surfacing decisions can be debugged after the fact."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

_LOG_DIR = Path(os.environ.get("AGENTIC_INSIGHTS_LOG_DIR", "logs"))


def log_event(kind: str, payload: dict[str, Any]) -> None:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), "kind": kind, **payload}
    with (_LOG_DIR / "trace.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
