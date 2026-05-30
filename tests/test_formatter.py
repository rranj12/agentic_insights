from agentic_insights.hook.formatter import format_card, format_cards
from agentic_insights.schema import Card


def _card(**overrides) -> Card:
    base = dict(
        id="c1",
        trigger_context="editing CI yaml",
        claim="pin tool versions",
        evidence_summary="floating tags broke 3 builds in Q4",
        evidence_pointer="github.com/example/repo/pull/123",
        anti_pattern="using @latest",
        source_repo="example/repo",
    )
    base.update(overrides)
    return Card(**base)


def test_format_card_includes_required_fields() -> None:
    text = format_card(_card())
    for needle in [
        "[c1]",
        "example/repo",
        "When: editing CI yaml",
        "Claim: pin tool versions",
        "Why: floating tags broke 3 builds",
        "Avoid: using @latest",
        "Source: github.com/example/repo/pull/123",
    ]:
        assert needle in text, f"missing {needle!r} in:\n{text}"


def test_format_card_omits_blank_optional_fields() -> None:
    text = format_card(_card(anti_pattern="", evidence_pointer=""))
    assert "Avoid:" not in text
    assert "Source:" not in text
    assert "Why:" in text


def test_format_cards_empty_returns_empty_string() -> None:
    assert format_cards([]) == ""


def test_format_cards_wraps_in_tag_block() -> None:
    out = format_cards([_card(), _card(id="c2")])
    assert out.startswith("<prior-insights")
    assert out.rstrip().endswith("</prior-insights>")
    assert "[c1]" in out and "[c2]" in out
