#!/usr/bin/env python3
"""Manual smoke test for day-1-2 exit criteria.

Pipes realistic prompts to the UserPromptSubmit hook and a tool-call sequence
to the PreToolUse hook, then reports:
  - which cards surfaced per prompt
  - whether the expected card was among the surfaced set
  - that signature-gated PreToolUse correctly suppresses on no-shift
  - that stats sidecar entries were written

State and stats are isolated to /tmp/smoke-* so the run doesn't pollute the
real corpus stats. Cards are read from the real cards/ directory.

Run: uv run python scripts/smoke_test.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
# Load project .env so OPENAI_API_KEY (and friends) propagate to the hook
# subprocess via the env dict passed below.
load_dotenv(REPO_ROOT / ".env")
UPS_HOOK = REPO_ROOT / ".venv" / "bin" / "agentic-insights-user-prompt-submit"
PTU_HOOK = REPO_ROOT / ".venv" / "bin" / "agentic-insights-pre-tool-use"

SMOKE_STATE = Path("/tmp/smoke-state")
SMOKE_STATS = Path("/tmp/smoke-stats")
SMOKE_LOGS = Path("/tmp/smoke-logs")

# (prompt, expected_card_id). Each prompt is shaped to look like a realistic
# user request that the hand-written card was authored for.
UPS_TESTS: list[tuple[str, str]] = [
    (
        "write a python worker that polls 50 external API endpoints in a loop and stores responses",
        "always-set-http-request-timeout",
    ),
    (
        "make this pytorch training run reproducible — set the seed and lock down RNG",
        "experiment-reproducibility-full-seeding",
    ),
    (
        "set up an sklearn pipeline that scales features and runs PCA before training",
        "fit-preprocessing-on-train-split-only",
    ),
    (
        "I'm writing an LLM judge to do pairwise A/B comparisons between two model outputs",
        "llm-as-judge-eval-bias-controls",
    ),
    (
        "commit my jupyter notebook with the experiment results and the checkpoint file",
        "no-large-binaries-in-git-history",
    ),
]

# PreToolUse sequence — same session_id. Picks tool calls whose query tokens
# overlap with cards in the current corpus so the signature gate's behavior
# (refresh on shift, suppress on no-shift) can be observed via the surfacing
# bit. The first call must match a card; otherwise correct-abstention would
# read as "didn't refresh".
PTU_SEQUENCE: list[tuple[dict, bool, str]] = [
    # (call, expected_to_surface_anything, note)
    (
        {"tool_name": "Bash", "tool_input": {"command": "git add notebook.ipynb"}},
        True,
        "first call: should refresh (sig empty→bash|) and surface no-large-binaries",
    ),
    (
        {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'add notebook'"}},
        False,
        "same signature (bash|) → suppressed by gate",
    ),
    (
        {"tool_name": "Edit", "tool_input": {"file_path": "preprocessing.py"}},
        True,
        "category shift (bash→edit|py) → refresh, surfaces preprocessing card",
    ),
]


def _env() -> dict[str, str]:
    return {
        **os.environ,
        "AGENTIC_INSIGHTS_CARDS_DIR": str(REPO_ROOT / "cards"),
        "AGENTIC_INSIGHTS_STATE_DIR": str(SMOKE_STATE),
        "AGENTIC_INSIGHTS_STATS_DIR": str(SMOKE_STATS),
        "AGENTIC_INSIGHTS_LOG_DIR": str(SMOKE_LOGS),
    }


def _run(hook: Path, payload: dict) -> dict:
    result = subprocess.run(
        [str(hook)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        env=_env(),
        timeout=10,
    )
    if result.returncode != 0:
        return {"_error": f"exit {result.returncode}: {result.stderr.decode()}"}
    body = result.stdout.decode().strip() or "{}"
    return json.loads(body)


def _surfaced_ids(out: dict) -> list[str]:
    ctx = out.get("hookSpecificOutput", {}).get("additionalContext", "")
    return sorted(
        line.split("]")[0].lstrip("[")
        for line in ctx.splitlines()
        if line.startswith("[") and "]" in line
    )


def run_ups_tests() -> tuple[int, int]:
    print(f"\n— UserPromptSubmit: {len(UPS_TESTS)} prompts —\n")
    passed = 0
    for i, (prompt, expected) in enumerate(UPS_TESTS):
        out = _run(
            UPS_HOOK,
            {
                "session_id": f"smoke-ups-{i}",
                "cwd": str(REPO_ROOT),
                "hook_event_name": "UserPromptSubmit",
                "prompt": prompt,
            },
        )
        if "_error" in out:
            print(f"  ✗ {prompt[:62]}\n      {out['_error']}")
            continue
        ids = _surfaced_ids(out)
        hit = expected in ids
        mark = "✓" if hit else "✗"
        print(f"  {mark} {prompt[:62]}")
        print(f"      surfaced: {ids or '(none)'}")
        if not hit:
            print(f"      expected: {expected}")
        passed += int(hit)
    return passed, len(UPS_TESTS)


def run_ptu_tests() -> tuple[int, int]:
    print(f"\n— PreToolUse: signature-gated refresh ({len(PTU_SEQUENCE)} calls) —\n")
    passed = 0
    sid = "smoke-ptu"
    for i, (call, expect_surface, note) in enumerate(PTU_SEQUENCE):
        out = _run(
            PTU_HOOK,
            {
                "session_id": sid,
                "cwd": str(REPO_ROOT),
                "hook_event_name": "PreToolUse",
                **call,
            },
        )
        if "_error" in out:
            print(f"  ✗ call {i}: {out['_error']}")
            continue
        surfaced = bool(out.get("hookSpecificOutput"))
        ok = surfaced == expect_surface
        mark = "✓" if ok else "✗"
        descr = f"{call['tool_name']}({list(call['tool_input'].values())[0]})"
        print(f"  {mark} {descr}: surfaced={surfaced} expected={expect_surface}")
        print(f"      ({note})")
        passed += int(ok)
    return passed, len(PTU_SEQUENCE)


def check_stats_sidecar() -> None:
    print(f"\n— Stats sidecar ({SMOKE_STATS}) —\n")
    if not SMOKE_STATS.exists():
        print("  ✗ no stats directory created")
        return
    files = sorted(SMOKE_STATS.glob("*.jsonl"))
    print(f"  {len(files)} card stats file(s) written")
    for f in files:
        lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
        # spot-check one line parses and has expected shape
        first = json.loads(lines[0])
        ok = "card_id" in first and "session_id" in first and "hook_event" in first
        mark = "✓" if ok else "✗"
        print(f"  {mark} {f.name}: {len(lines)} event(s)")


def main() -> int:
    if SMOKE_STATE.exists():
        shutil.rmtree(SMOKE_STATE)
    if SMOKE_STATS.exists():
        shutil.rmtree(SMOKE_STATS)

    ups_pass, ups_total = run_ups_tests()
    ptu_pass, ptu_total = run_ptu_tests()
    check_stats_sidecar()

    total_pass = ups_pass + ptu_pass
    total = ups_total + ptu_total
    print(f"\n{'-' * 60}")
    print(f"  {total_pass}/{total} checks passed")
    return 0 if total_pass == total else 1


if __name__ == "__main__":
    sys.exit(main())
