"""Stage 4.3, rule 11 (as amended by D-007) and the answer format of SPEC.md:59: direct answer
first, then supporting detail, citations as locators (D-019) built in code, then what the
documents do not cover. The full rule 11 check (every shown statement has a verified
citation) is completed by the IsSUP code check in 4.4."""

from __future__ import annotations

from app.graph.nodes import DraftStatement, ResolvedSource, render_answer


def src(tag: str, chunk_id: str | None, locator: str | None) -> ResolvedSource:
    return ResolvedSource(tag=tag, chunk_id=chunk_id, quote="q", locator=locator)


def test_statements_keep_their_order_and_each_ends_with_its_locators() -> None:
    statements = [
        DraftStatement("Thirty days.", [src("C1", "a", "[a.pdf, p.2]")]),
        DraftStatement("It starts on signing.", [src("C2", "b", "[b.docx, § Terms]")]),
    ]
    assert render_answer(statements, []) == (
        "Thirty days. [a.pdf, p.2]\nIt starts on signing. [b.docx, § Terms]"
    )


def test_a_locator_cited_twice_in_one_statement_is_shown_once() -> None:
    s = DraftStatement("Claim.", [src("C1", "a", "[a.pdf, p.2]"), src("C2", "b", "[a.pdf, p.2]")])
    assert render_answer([s], []) == "Claim. [a.pdf, p.2]"


def test_conflicting_sources_are_both_cited() -> None:  # SPEC.md:59
    s = DraftStatement(
        "The sources disagree: one says 30 days, the other 60.",
        [src("C1", "a", "[a.pdf, p.2]"), src("C2", "b", "[a.pdf, p.7]")],
    )
    assert render_answer([s], []).endswith("[a.pdf, p.2] [a.pdf, p.7]")


def test_what_is_not_covered_comes_last() -> None:
    s = DraftStatement("Thirty days.", [src("C1", "a", "[a.pdf, p.2]")])
    out = render_answer([s], ["the start date", "the penalty"])
    assert out == (
        "Thirty days. [a.pdf, p.2]\nThe documents do not cover: the start date; the penalty."
    )


def test_a_statement_without_a_valid_source_gets_no_invented_locator() -> None:
    s = DraftStatement("Claim.", [src("C9", None, None)])
    assert render_answer([s], []) == "Claim."  # 4.4's code check counts it unsupported


def test_nothing_to_say_renders_as_none() -> None:
    assert render_answer([], []) is None


def test_not_covered_restating_question_dropped() -> None:  # T04 (D-060)
    s = DraftStatement("Thirty days.", [src("C1", "a", "[a.pdf, p.2]")])
    out = render_answer([s], ["How long is the warranty?"], question="how long is the warranty")
    assert out == "Thirty days. [a.pdf, p.2]"
    kept = render_answer([s], ["the penalty"], question="how long is the warranty")
    assert kept.endswith("The documents do not cover: the penalty.")
