"""Stage 4.1: chat answered from the database, retrieval with retrieval_query (rule 1), and
the compiled graph. Mocked LLM and a fixed retriever: no network, no model."""

from __future__ import annotations

from langgraph.graph.state import CompiledStateGraph

from app.graph.build import GraphDeps, build_graph
from app.graph.nodes import (
    BatchRelevance,
    GeneratedAnswer,
    Source,
    Statement,
    SupportDecision,
    TagDecision,
    UseDecision,
    chat_answer,
    retrieve,
)
from app.graph.state import initial_state
from app.retrieval.naive import ChunkRecord
from tests.conftest import FakeAnswerBackend


def rec(cid: str, file_name: str = "a.pdf") -> ChunkRecord:
    return ChunkRecord(
        cid, "u1", "c1", "d1", file_name, 0, f"text {cid}", cid, ("S",), 2, None, None
    )


class FixedRetriever:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.calls: list[tuple[str, str, str, int]] = []

    def search(self, owner_id, collection_id, query, k):
        self.calls.append((owner_id, collection_id, query, k))
        return [(rec(i), 1.0 / (n + 1)) for n, i in enumerate(self.ids[:k])]


DOCS = [
    {"id": "d1", "file_name": "a.pdf", "status": "ready"},
    {"id": "d2", "file_name": "b.docx", "status": "processing"},
]


class DocList:
    def __init__(self, docs=DOCS) -> None:
        self.docs = docs
        self.calls: list[tuple[str, str]] = []

    def __call__(self, owner_id, collection_id):
        self.calls.append((owner_id, collection_id))
        return self.docs


def by_intent(table: dict[str, str]):
    """The fake analyzer: the intent comes from the question text. The fake IsREL grader
    (4.2) says every chunk is relevant; the fake generator (4.3) cites C1."""

    def respond(schema, messages):
        if schema is GeneratedAnswer:
            return schema(
                statements=[Statement(text="Stub.", sources=[Source(tag="C1", quote="text")])],
                not_covered=[],
            )
        if schema is BatchRelevance:
            n = messages[-1][1].count("</document>")
            return schema(decisions=[TagDecision(tag=f"C{i}", is_relevant=True)
                                     for i in range(1, n + 1)])  # fmt: skip
        return schema(
            intent=next(i for q, i in table.items() if q in messages[-1][1]), reason="stub"
        )

    return respond


INTENTS = {"Hello": "chat", "notice period": "lookup", "Summarize": "overview"}


def graph(answer_llm, retriever=None, docs=None, **build):
    llm, backend = answer_llm(FakeAnswerBackend(respond=by_intent(INTENTS)))
    retriever = retriever or FixedRetriever(["c1", "c2", "c3", "c4", "c5", "c6"])
    docs = docs or DocList()
    deps = GraphDeps(llm=llm, retriever=retriever, list_documents=docs, k=5)
    return build_graph(deps, **build), backend, retriever, docs


# ------------------------------------------------------------------------ chat answer


def test_chat_answer_lists_the_documents_and_names_its_database_source() -> None:
    docs = DocList()
    update = chat_answer(initial_state("Hello!", owner_id="u1", collection_id="c1"),
                         list_documents=docs)  # fmt: skip
    assert docs.calls == [("u1", "c1")]
    answer = update["answer"]
    assert "2 documents" in answer and "a.pdf (ready)" in answer and "b.docx (processing)" in answer
    assert "database" in answer.casefold()  # D-007: chat answers name their source
    assert update["citations"] == [] and update["trace"][0]["node"] == "chat_answer"
    assert update["trace"][0]["tokens"] == 0  # no LLM call


def test_chat_answer_lists_only_the_selected_documents() -> None:
    state = initial_state("Hello!", owner_id="u1", collection_id="c1", doc_ids=["d2"])
    answer = chat_answer(state, list_documents=DocList())["answer"]
    assert "1 document" in answer and "b.docx" in answer and "a.pdf" not in answer


def test_chat_answer_for_an_empty_collection() -> None:
    state = initial_state("Hello!", owner_id="u1", collection_id="c1")
    answer = chat_answer(state, list_documents=DocList([]))["answer"]
    assert "no documents" in answer.casefold() and "database" in answer.casefold()


# --------------------------------------------------------------------------- retrieve


def test_retrieve_searches_with_the_retrieval_query_not_the_question() -> None:  # rule 1
    retriever = FixedRetriever(["c1", "c2"])
    state = {**initial_state("original?", owner_id="u1", collection_id="c1"),
             "retrieval_query": "rewritten query", "intent": "lookup"}  # fmt: skip
    update = retrieve(state, retriever=retriever, k=5)
    assert retriever.calls == [("u1", "c1", "rewritten query", 5)]
    assert [c.chunk_id for c in update["docs"]] == ["c1", "c2"]
    assert update["rerank_scores"] == [1.0, 0.5]
    assert "question" not in update and "retrieval_query" not in update
    assert update["trace"][0]["node"] == "retrieve" and update["trace"][0]["decision"] == "2 chunks"


def test_overview_and_comparison_say_their_own_path_comes_in_4_8() -> None:
    state = {**initial_state("q?", owner_id="u1", collection_id="c1"), "intent": "comparison"}
    reason = retrieve(state, retriever=FixedRetriever(["c1"]), k=5)["trace"][0]["reason"]
    assert "4.8" in reason


# ------------------------------------------------------------------------------ graph


def test_the_4_3_graph_compiles_its_nodes_with_a_conditional_edge(answer_llm) -> None:
    app, _, _, _ = graph(answer_llm, last_node="generate_from_context")
    assert isinstance(app, CompiledStateGraph)
    drawn = app.get_graph()
    assert set(drawn.nodes) == {"__start__", "analyze_query", "chat_answer", "retrieve",
                                "is_relevant", "generate_from_context", "__end__"}  # fmt: skip
    edges = {(e.source, e.target) for e in drawn.edges}
    assert {("retrieve", "is_relevant"), ("is_relevant", "generate_from_context"),
            ("generate_from_context", "__end__")} <= edges  # fmt: skip
    conditional = {(e.source, e.target) for e in drawn.edges if e.conditional}
    assert conditional == {("analyze_query", "chat_answer"), ("analyze_query", "retrieve")}


def test_a_chat_question_is_answered_from_the_database_with_one_llm_call(answer_llm) -> None:
    app, backend, retriever, docs = graph(answer_llm)
    out = app.invoke(initial_state("Hello there", owner_id="u1", collection_id="c1"))
    assert out["intent"] == "chat" and "a.pdf (ready)" in out["answer"]
    assert len(backend.calls) == 1 and out["llm_calls"] == 1  # the analyzer only
    assert retriever.calls == [] and docs.calls == [("u1", "c1")]
    assert [e["node"] for e in out["trace"]] == ["analyze_query", "chat_answer"]


def test_a_lookup_question_retrieves_with_the_users_question(answer_llm) -> None:  # rule 1
    app, _, retriever, docs = graph(answer_llm, last_node="generate_from_context")
    q = "What is the notice period?"
    out = app.invoke(initial_state(q, owner_id="u1", collection_id="c1"))
    assert retriever.calls == [("u1", "c1", q, 5)] and docs.calls == []
    assert out["question"] == out["retrieval_query"] == q
    assert len(out["docs"]) == 5 and len(out["relevant_docs"]) == 5
    assert out["llm_calls"] == 3  # analyze + one batched IsREL call + one generate call
    assert [e["node"] for e in out["trace"]] == ["analyze_query", "retrieve", "is_relevant",
                                                 "generate_from_context"]  # fmt: skip
    assert out["statements"][0].sources[0].chunk_id == "c1"
    assert out["answer"] == "Stub. [a.pdf, p.2]"


def test_the_4_2_graph_stops_after_is_relevant_and_never_generates(answer_llm) -> None:
    app, backend, _, _ = graph(answer_llm, last_node="is_relevant")
    out = app.invoke(initial_state("What is the notice period?", owner_id="u1",
                                   collection_id="c1"))  # fmt: skip
    assert "generate_from_context" not in set(app.get_graph().nodes)
    assert [name for name, _ in backend.calls] == ["AnalyzeDecision", "BatchRelevance"]
    assert out["llm_calls"] == 2 and out["trace"][-1]["node"] == "is_relevant"


def test_the_4_1_graph_stops_after_retrieve_and_never_grades(answer_llm) -> None:
    app, backend, _, _ = graph(answer_llm, last_node="retrieve")
    out = app.invoke(initial_state("What is the notice period?", owner_id="u1",
                                   collection_id="c1"))  # fmt: skip
    assert "is_relevant" not in set(app.get_graph().nodes)
    assert [name for name, _ in backend.calls] == ["AnalyzeDecision"] and out["llm_calls"] == 1
    assert [e["node"] for e in out["trace"]] == ["analyze_query", "retrieve"]


def test_per_chunk_mode_is_wired_from_the_deps(answer_llm) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=lambda schema, messages: (
        schema(intent="lookup", reason="s") if schema.__name__ == "AnalyzeDecision"
        else schema(is_relevant=True))))  # fmt: skip
    deps = GraphDeps(llm=llm, retriever=FixedRetriever(["c1", "c2", "c3"]),
                     list_documents=DocList(), k=5, grading_mode="per_chunk")  # fmt: skip
    app = build_graph(deps, last_node="is_relevant")
    out = app.invoke(initial_state("q?", owner_id="u1", collection_id="c1"))
    assert [n for n, _ in backend.calls].count("ChunkRelevance") == 3 and out["llm_calls"] == 4


def test_one_compiled_graph_answers_many_questions(answer_llm) -> None:  # compile once
    app, backend, _, _ = graph(answer_llm, last_node="generate_from_context")
    first = app.invoke(initial_state("Summarize the file", owner_id="u1", collection_id="c1"))
    second = app.invoke(initial_state("Hello", owner_id="u1", collection_id="c1"))
    assert (first["intent"], second["intent"]) == ("overview", "chat")
    assert [e["node"] for e in second["trace"]] == ["analyze_query", "chat_answer"]  # fresh state
    assert len(backend.calls) == 4  # analyze + IsREL + generate, then analyze for the chat


def test_graph_deps_carry_the_revision_cap_and_the_call_limit(answer_llm) -> None:  # D-002
    llm, _ = answer_llm()
    deps = GraphDeps(llm=llm, retriever=FixedRetriever([]), list_documents=DocList(), k=5)
    assert (deps.max_revisions, deps.max_llm_calls) == (2, 20)


# ------------------------------------------------------------ the 4.6 graph (default)


def checking(issup_verdicts, isuse="useful"):
    """Fake LLM for the full graph: analyze/IsREL/generate as above; IsSUP answers come from
    `issup_verdicts` in order (verdict, unsupported S-tags); IsUSE answers `isuse`."""
    base, verdicts, seen = by_intent(INTENTS), list(issup_verdicts), []
    # each revision changes the text: an unchanged answer would be answered from the cache

    def respond(schema, messages):
        if schema is SupportDecision:
            issup, tags = verdicts.pop(0)
            return schema(issup=issup, unsupported_claims=["c"] if tags else [],
                          unsupported_statements=tags)  # fmt: skip
        if schema is UseDecision:
            return schema(isuse=isuse, reason="stub")
        if schema is GeneratedAnswer:  # two statements, so one unsupported is a partial
            revisions = sum("Unsupported claims:" in str(m) for _, m in seen)  # earlier revises
            seen.append((schema, messages))
            second = f"Two (rev {revisions})." if "Unsupported claims:" in str(messages) else "Two."
            return schema(statements=[
                Statement(text="One.", sources=[Source(tag="C1", quote="text")]),
                Statement(text=second, sources=[Source(tag="C2", quote="text c2")]),
            ], not_covered=[])  # fmt: skip
        return base(schema, messages)

    return respond


def full_graph(answer_llm, respond):
    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    deps = GraphDeps(llm=llm, retriever=FixedRetriever(["c1", "c2"]), list_documents=DocList(),
                     k=5)  # fmt: skip
    return build_graph(deps), backend


Q = "What is the notice period?"


def test_the_default_graph_wires_is_sup_revise_and_is_use(answer_llm) -> None:
    app, _ = full_graph(answer_llm, checking([]))
    drawn = app.get_graph()
    assert {"is_sup", "revise_answer", "is_use"} <= set(drawn.nodes)
    edges = {(e.source, e.target) for e in drawn.edges}
    assert {("generate_from_context", "is_sup"), ("revise_answer", "is_sup"),
            ("is_use", "__end__")} <= edges  # fmt: skip
    conditional = {(e.source, e.target) for e in drawn.edges if e.conditional}
    assert {("is_sup", "is_use"), ("is_sup", "revise_answer"), ("is_sup", "__end__")} <= conditional


def test_a_fully_supported_answer_is_checked_for_use_and_gets_confidence(answer_llm) -> None:
    app, backend = full_graph(answer_llm, checking([("fully_supported", [])]))
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    assert [e["node"] for e in out["trace"]][-3:] == ["generate_from_context", "is_sup", "is_use"]
    assert out["issup"] == "fully_supported" and out["isuse"] == "useful"
    assert out["confidence"] == "high"  # two distinct cited chunks (c1, c2)
    assert out["answer"] == "One. [a.pdf, p.2]\nTwo. [a.pdf, p.2]" and out["llm_calls"] == 5


def test_a_partial_answer_is_revised_at_most_twice_then_stops(answer_llm) -> None:  # D-002
    partial = ("partially_supported", ["S1"])
    app, backend = full_graph(answer_llm, checking([partial, partial, partial]))
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    path = [e["node"] for e in out["trace"]]
    assert path[4:] == ["is_sup", "revise_answer", "is_sup", "revise_answer", "is_sup"]
    assert out["revise_tries"] == 2 and "is_use" not in path
    assert out.get("confidence") is None  # 4.7 decides confidence after a cap


def test_a_revision_that_fixes_the_answer_goes_on_to_is_use(answer_llm) -> None:
    app, _ = full_graph(answer_llm, checking([("partially_supported", ["S1"]),
                                              ("fully_supported", [])]))  # fmt: skip
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    assert [e["node"] for e in out["trace"]][-3:] == ["revise_answer", "is_sup", "is_use"]
    assert out["revise_tries"] == 1 and out["isuse"] == "useful"


def test_no_support_stops_without_revising(answer_llm) -> None:  # 4.7 adds the rewrite
    app, _ = full_graph(answer_llm, checking([("no_support", [])]))
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    assert [e["node"] for e in out["trace"]][-1] == "is_sup" and out["issup"] == "no_support"
    assert out["answer"] is None  # nothing verified, nothing covered: no answer shown
