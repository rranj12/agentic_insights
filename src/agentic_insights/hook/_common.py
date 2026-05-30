"""Shared plumbing for hook entrypoints: stdin parsing, fail-open wrapper,
output formatting, cards directory resolution."""

from __future__ import annotations

import json
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentic_insights.logging import log_event
from agentic_insights.schema import Card, load_cards


def read_hook_input() -> dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    parsed = json.loads(raw.lstrip("﻿"))  # tolerate UTF-8 BOM
    return parsed if isinstance(parsed, dict) else {}


def cards_dir(input_payload: dict[str, Any]) -> Path:
    env = os.environ.get("AGENTIC_INSIGHTS_CARDS_DIR")
    if env:
        return Path(env)
    cwd = input_payload.get("cwd") or os.getcwd()
    return Path(cwd) / "cards"


def stats_dir(input_payload: dict[str, Any]) -> Path:
    env = os.environ.get("AGENTIC_INSIGHTS_STATS_DIR")
    if env:
        return Path(env)
    cwd = input_payload.get("cwd") or os.getcwd()
    return Path(cwd) / "stats"


def load_corpus(input_payload: dict[str, Any]) -> list[Card]:
    d = cards_dir(input_payload)
    if not d.exists():
        return []
    return load_cards(d)


def emit_context(text: str, hook_event_name: str) -> None:
    """Write the canonical JSON output. Empty text → still exit 0 with no context."""
    if not text:
        sys.stdout.write("{}\n")
        return
    payload = {
        "hookSpecificOutput": {
            "hookEventName": hook_event_name,
            "additionalContext": text,
        },
        "suppressOutput": True,
    }
    sys.stdout.write(json.dumps(payload) + "\n")


def run_safely(
    hook_event_name: str,
    handler: Callable[[dict[str, Any]], str],
) -> int:
    """Wrap a handler so any exception fails open (no context, exit 0).

    The hook channel is best-effort: a broken hook must not break the user's session.
    Failures are logged for debugging.
    """
    payload: dict[str, Any] = {}
    try:
        try:
            payload = read_hook_input()
        except Exception as e:
            log_event(
                "hook_error",
                {"event": hook_event_name, "stage": "read_input", "error": str(e)},
            )
            sys.stdout.write("{}\n")
            return 0
        try:
            text = handler(payload)
        except Exception as e:
            session_id = ""
            if isinstance(payload, dict):
                session_id = str(payload.get("session_id") or "")
            log_event(
                "hook_error",
                {
                    "event": hook_event_name,
                    "stage": "handler",
                    "error": str(e),
                    "trace": traceback.format_exc(limit=4),
                    "session_id": session_id,
                },
            )
            sys.stdout.write("{}\n")
            return 0
        try:
            emit_context(text, hook_event_name)
        except Exception as e:
            log_event("hook_error", {"event": hook_event_name, "stage": "emit", "error": str(e)})
            sys.stdout.write("{}\n")
        return 0
    except BaseException:
        # absolute last-resort guard — anything we missed lands here and we still exit 0
        sys.stdout.write("{}\n")
        return 0
