from app.textnorm import normalize_for_match, quote_in_text


def test_line_breaks_and_spaces_collapse() -> None:
    assert quote_in_text(
        "rated capacity of 220,000 units per year", "rated capacity of 220,000 units per\nyear"
    )


def test_hyphenated_line_break_is_joined() -> None:
    assert quote_in_text("replace the filter", "replace the fil-\nter now")


def test_curly_quotes_ligatures_and_soft_hyphens() -> None:
    assert normalize_for_match("“ﬁlter”") == '"filter"'
    assert quote_in_text("membrane", "mem­brane")


def test_no_fuzzy_matching() -> None:
    assert not quote_in_text("capacity of 230,000 units", "capacity of 220,000 units")


def test_empty_quote_never_matches() -> None:
    assert not quote_in_text("   ", "anything")
