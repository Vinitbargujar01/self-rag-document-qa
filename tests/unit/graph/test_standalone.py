"""Phase 5 Task 3 (D-064): every node after analyze_query reads the question through
asked(state): the standalone question when condensing made one, else the user's words. With
no standalone question every prompt is exactly what it was before Phase 5 (cache keys)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app.graph import nodes
from app.graph.nodes import (
    BatchRelevance,
    ComparisonSplit,
    DraftStatement,
    GeneratedAnswer,
    ResolvedSource,
    SupportDecision,
    TagDecision,
    UseDecision,
    fallback,
    generate_from_context,
    generate_messages,
    is_relevant,
    is_sup,
    is_use,
    isrel_batch_messages,
    issup_call_messages,
    isuse_messages,
    retrieve,
    revise_answer,
    revise_messages,
    rewrite_messages,
    rewrite_question,
    split_comparison,
    split_messages,
)
from app.graph.state import GLOBAL_FIELDS, PER_PASS_FIELDS, asked, initial_state, reset_pass
from app.retrieval.naive import ChunkRecord
from app.retrieval.overview import OverviewPick
from tests.conftest import FakeAnswerBackend

TYPED = "And how often is it replaced?"
STANDALONE = "How often is the filter cartridge replaced?"
CHUNK = ChunkRecord(
    "k1", "u1", "c1", "d1", "a.pdf", 0, "The filter cartridge is replaced every 6 months.",
    "k1", ("S",), 2, None, None,
)  # fmt: skip
STATEMENT = DraftStatement(
    "The cartridge is replaced every 6 months.",
    [ResolvedSource("C1", "k1", "replaced every 6 months", "[a.pdf, p.2]")],
)


def respond(schema, messages):
    """A minimal valid answer for every schema the nodes use."""
    return {
        "BatchRelevance": lambda: BatchRelevance(
            decisions=[TagDecision(tag="C1", is_relevant=True)]
        ),
        "GeneratedAnswer": lambda: GeneratedAnswer(statements=[], not_covered=[]),
        "SupportDecision": lambda: SupportDecision(
            issup="fully_supported", unsupported_claims=[], unsupported_statements=[]
        ),
        "UseDecision": lambda: UseDecision(isuse="useful", reason="r"),
        "RewriteDecision": lambda: nodes.RewriteDecision(retrieval_query="q", reason="r"),
        "ComparisonSplit": lambda: ComparisonSplit(targets=[]),
    }[schema.__name__]()


def full_state(**extra) -> dict:
    return {
        **initial_state(TYPED, owner_id="u1", collection_id="c1"),
        "docs": [CHUNK],
        "relevant_docs": [CHUNK],
        "statements": [STATEMENT],
        "unsupported_claims": ["a claim"],
        "answer": "The cartridge is replaced every 6 months. [a.pdf, p.2]",
        "issup": "partially_supported",
        **extra,
    }


NODES = {
    "is_relevant": lambda llm, s: is_relevant(s, llm=llm, mode="batched", workers=1),
    "generate_from_context": lambda llm, s: generate_from_context(s, llm=llm),
    "is_sup": lambda llm, s: is_sup(s, llm=llm),
    "revise_answer": lambda llm, s: revise_answer(s, llm=llm),
    "is_use": lambda llm, s: is_use(s, llm=llm),
    "rewrite_question": lambda llm, s: rewrite_question(s, llm=llm),
    "split_comparison": lambda llm, s: split_comparison(s, llm=llm, max_targets=4),
}

# What each node sends today for the user's question (the pre-Phase-5 builders).
EXPECTED = {
    "is_relevant": lambda q: isrel_batch_messages(q, [CHUNK]),
    "generate_from_context": lambda q: generate_messages(q, [CHUNK]),
    "is_sup": lambda q: issup_call_messages(q, [STATEMENT], [CHUNK]),
    "revise_answer": lambda q: revise_messages(q, [STATEMENT], ["a claim"], [CHUNK]),
    "is_use": lambda q: isuse_messages(q, full_state()["answer"]),
    "rewrite_question": lambda q: rewrite_messages(q, [q], "no_support"),
    "split_comparison": lambda q: split_messages(q),
}


def test_standalone_question_is_global() -> None:
    assert "standalone_question" in GLOBAL_FIELDS
    assert "standalone_question" not in PER_PASS_FIELDS
    assert "standalone_question" not in reset_pass()


def test_asked_prefers_the_standalone_question() -> None:
    state = initial_state(TYPED, owner_id="u1", collection_id="c1")
    assert asked(state) == TYPED
    assert asked({**state, "standalone_question": STANDALONE}) == STANDALONE
    assert asked({**state, "standalone_question": ""}) == TYPED


@pytest.mark.parametrize("name", sorted(NODES))
def test_every_node_uses_the_standalone_question(answer_llm, name) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    # as analyze_query sets them after condensing (Task 4): the first search is the standalone one
    state = full_state(standalone_question=STANDALONE, retrieval_query=STANDALONE,
                       queries_tried=[STANDALONE])  # fmt: skip
    NODES[name](llm, state)
    assert backend.calls, f"{name} made no call"
    sent = "\n".join(text for _, messages in backend.calls for _, text in messages)
    assert STANDALONE in sent and TYPED not in sent


@pytest.mark.parametrize("name", sorted(NODES))
def test_no_history_prompts_are_unchanged(answer_llm, name) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    NODES[name](llm, full_state())
    assert backend.calls[0][1] == EXPECTED[name](TYPED)


def test_fallback_not_found_names_the_standalone_query() -> None:
    state = {**initial_state(TYPED, owner_id="u1", collection_id="c1"),
             "standalone_question": STANDALONE, "queries_tried": []}  # fmt: skip
    out = fallback(state, max_revisions=2)
    assert out["answer_kind"] == "not_found"
    assert STANDALONE in out["answer"] and TYPED not in out["answer"]


def test_a_not_covered_item_restating_the_standalone_question_is_dropped() -> None:
    state = {**initial_state(TYPED, owner_id="u1", collection_id="c1"),
             "standalone_question": STANDALONE, "verified_statements": [STATEMENT],
             "verified_not_covered": [STANDALONE, "the cost"]}  # fmt: skip
    out = fallback(state, max_revisions=2)
    assert "the cost" in out["answer"] and STANDALONE not in out["answer"]


def test_overview_pick_uses_the_standalone_question(monkeypatch) -> None:
    seen = []

    def pick(question, docs, embedder, **kw):
        seen.append(question)
        return OverviewPick("search", [], "test")

    monkeypatch.setattr(nodes, "pick_summaries", pick)
    overview = nodes.OverviewPaths(lambda *a: [], None, 0.5, 0.1, 3)

    class NoSearch:
        def search(self, *a, **kw):
            return []

    state = {**initial_state(TYPED, owner_id="u1", collection_id="c1"),
             "standalone_question": STANDALONE, "intent": "overview"}  # fmt: skip
    retrieve(state, retriever=NoSearch(), k=5, overview=overview)
    assert seen == [STANDALONE]


# ------------------------------------------------------------------------- scan

GRAPH = Path(__file__).resolve().parents[3] / "app" / "graph"
ALLOWED = {"analyze_query", "condense", "asked"}  # condense: the user's words (D-064)


def question_reads(path: Path) -> dict[str, list[int]]:
    """Functions that read state["question"] or state.get("question"), with line numbers."""
    hits: dict[str, list[int]] = {}
    for fn in ast.walk(ast.parse(path.read_text("utf-8"))):
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            sub = (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "state"
                and isinstance(node.slice, ast.Constant)
                and node.slice.value == "question"
            )
            get = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "state"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "question"
            )
            if sub or get:
                hits.setdefault(fn.name, []).append(node.lineno)
    return hits


def test_nodes_read_the_question_only_through_asked() -> None:
    for path in sorted(GRAPH.glob("*.py")):
        stray = {f: lines for f, lines in question_reads(path).items() if f not in ALLOWED}
        assert stray == {}, f"{path.name}: read the question with asked(state): {stray}"


def test_the_question_scan_catches_a_planted_read(tmp_path) -> None:
    planted = tmp_path / "x.py"
    planted.write_text(
        "def node(state):\n    a = state['question']\n    return state.get('question')\n",
        "utf-8",
    )
    assert question_reads(planted) == {"node": [2, 3]}
