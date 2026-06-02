"""Tests for the tier-3 re-anchoring logic in scripts/verify_cards.py.

`reanchor` is the one new mechanism tier-3 adds: given a paper's line-numbered
full text and the verifier's quote, find the L-number whose line actually
contains the quote — never trusting the model's cited number. Pure string
logic, no paperclip/network. The loader mirrors test_eval_runner.py since
scripts/ is intentionally not an importable package."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_VERIFY_PATH = Path(__file__).resolve().parent.parent / "scripts" / "verify_cards.py"
_spec = importlib.util.spec_from_file_location("verify_cards", _VERIFY_PATH)
verify = importlib.util.module_from_spec(_spec)
sys.modules["verify_cards"] = verify
_spec.loader.exec_module(verify)


# A synthetic paper: an abstract that shares a few words with the quote, and a
# methods line that contains the long verbatim run. The abstract comes first.
_DOC = "\n".join(
    [
        "L11:We study single cell multimodal epigenomic data and its many uses.",
        "L12:Recent developments enable single cell multimodal epigenomic profiling across cells.",
        "L18:A key innovation is that by performing convolution over ordered feature space it "
        "adopts a more appropriate inference bias than fully connected layers.",
        "L40:Unrelated discussion of training time and parameter counts and runtime.",
    ]
)


def test_reanchor_prefers_longest_overlap_not_first_occurrence() -> None:
    # The quote is the methods sentence; "single cell multimodal epigenomic" also
    # appears earlier in the abstract (L11/L12). The methods line L18 must win.
    quote = (
        "by performing convolution over ordered feature space it adopts a more "
        "appropriate inference bias than fully connected layers"
    )
    assert verify.reanchor(_DOC, quote) == 18


def test_reanchor_matches_through_paraphrase_join() -> None:
    # Model quotes often join fragments with ellipses; a contiguous window of the
    # quote still lives verbatim on the line.
    quote = "Recent developments enable single cell ... profiling across cells"
    assert verify.reanchor(_DOC, quote) == 12


def test_reanchor_strips_echoed_line_prefix() -> None:
    # Models sometimes echo the "L18:" prefix into the quote; it must not defeat
    # the match.
    quote = "L18: by performing convolution over ordered feature space it adopts"
    assert verify.reanchor(_DOC, quote) == 18


def test_reanchor_returns_none_on_miss() -> None:
    assert verify.reanchor(_DOC, "this phrase appears nowhere in the document") is None


def test_reanchor_returns_none_on_empty_quote() -> None:
    assert verify.reanchor(_DOC, "") is None


def test_paper_pointer_regex_extracts_doc_id() -> None:
    m = verify._PAPER_PTR_RE.match("https://citations.gxl.ai/papers/bio_abc123#L42")
    assert m is not None
    assert m.group("doc") == "bio_abc123"
    assert m.group("line") == "42"
    # Non-paper URLs (tier-1/tier-2 doc sources) must not match.
    assert verify._PAPER_PTR_RE.match("https://github.com/owner/repo/blob/main/x.py") is None
