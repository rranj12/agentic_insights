"""Per-session state for the hook. Each hook invocation is a fresh process,
so cross-call state lives on disk keyed by session_id."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


_STATE_DIR = Path(
    os.environ.get(
        "AGENTIC_INSIGHTS_STATE_DIR",
        str(Path.home() / ".cache" / "agentic-insights" / "sessions"),
    )
)


def _safe_session_id(sid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", sid)[:128] or "unknown"


@dataclass
class SessionState:
    session_id: str
    last_signature: str = ""
    last_surfaced_ids: list[str] = field(default_factory=list)
    recent_tools: list[str] = field(default_factory=list)
    updated_at: float = 0.0

    def path(self) -> Path:
        return _STATE_DIR / f"{_safe_session_id(self.session_id)}.json"

    def save(self) -> None:
        """Atomic write: dump to a sibling .tmp and rename. Avoids torn JSON
        when two PreToolUse invocations race on the same session."""
        self.updated_at = time.time()
        target = self.path()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(asdict(self), indent=2))
        os.replace(tmp, target)


def load_state(session_id: str) -> SessionState:
    path = _STATE_DIR / f"{_safe_session_id(session_id)}.json"
    if not path.exists():
        return SessionState(session_id=session_id)
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return SessionState(session_id=session_id)
    return SessionState(
        session_id=data.get("session_id", session_id),
        last_signature=data.get("last_signature", ""),
        last_surfaced_ids=list(data.get("last_surfaced_ids") or []),
        recent_tools=list(data.get("recent_tools") or []),
        updated_at=float(data.get("updated_at") or 0.0),
    )


def compute_signature(tool_name: str, tool_input: dict, recent_tools: list[str]) -> str:
    """Trigger signature for PreToolUse refresh decisions.

    Shifts when:
      - tool category changes (Bash vs Edit/Write vs Read vs MCP)
      - file extension changes (.py vs .yaml vs .md)

    `recent_tools` is accepted for symmetry / future use but does not currently
    contribute — including the tail caused the signature to churn on every call
    (since the current tool is appended after the check).
    """
    del recent_tools  # reserved for future use; see docstring
    category = _tool_category(tool_name)
    file_ext = _file_ext(tool_input)
    return f"{category}|{file_ext}"


def _tool_category(name: str) -> str:
    if name.startswith("mcp__"):
        return "mcp"
    if name in ("Edit", "Write", "NotebookEdit"):
        return "edit"
    if name in ("Read", "Glob", "Grep"):
        return "read"
    if name == "Bash":
        return "bash"
    return name.lower()


def _file_ext(tool_input: dict) -> str:
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not isinstance(path, str) or "." not in path:
        return ""
    return path.rsplit(".", 1)[-1].lower()
