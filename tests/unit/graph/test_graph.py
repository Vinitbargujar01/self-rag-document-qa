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
        self.doc_ids_seen: list[list[str] | None] = []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.calls.append((owner_id, collection_id, query, k))
        self.doc_ids_seen.append(doc_ids)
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


def test_overview_without_summaries_wired_runs_the_lookup_search() -> None:  # 4.8 landed
    state = {**initial_state("q?", owner_id="u1", collection_id="c1"), "intent": "overview"}
    update = retrieve(state, retriever=FixedRetriever(["c1"]), k=5)
    assert [c.chunk_id for c in update["docs"]] == ["c1"]
    assert "4.8" not in update["trace"][0]["reason"]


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
    assert {"is_sup", "revise_answer", "is_use", "rewrite_question", "fallback",
            "split_comparison"} <= set(drawn.nodes)  # fmt: skip
    edges = {(e.source, e.target) for e in drawn.edges}
    assert {("generate_from_context", "is_sup"), ("revise_answer", "is_sup"),
            ("rewrite_question", "retrieve"), ("split_comparison", "retrieve"),
            ("fallback", "__end__")} <= edges  # fmt: skip
    conditional = {(e.source, e.target) for e in drawn.edges if e.conditional}
    assert {("analyze_query", "split_comparison"),
            ("is_relevant", "generate_from_context"), ("is_relevant", "rewrite_question"),
            ("is_relevant", "fallback"),
            ("is_sup", "is_use"), ("is_sup", "revise_answer"), ("is_sup", "rewrite_question"),
            ("is_sup", "fallback"),
            ("is_use", "__end__"), ("is_use", "rewrite_question"), ("is_use", "fallback")
            } <= conditional  # fmt: skip


def test_a_fully_supported_answer_is_checked_for_use_and_gets_confidence(answer_llm) -> None:
    app, backend = full_graph(answer_llm, checking([("fully_supported", [])]))
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    assert [e["node"] for e in out["trace"]][-3:] == ["generate_from_context", "is_sup", "is_use"]
    assert out["issup"] == "fully_supported" and out["isuse"] == "useful"
    assert out["confidence"] == "high"  # two distinct cited chunks (c1, c2)
    assert out["answer"] == "One. [a.pdf, p.2]\nTwo. [a.pdf, p.2]" and out["llm_calls"] == 5


def test_a_partial_answer_is_revised_at_most_twice_then_falls_back_medium(answer_llm) -> None:
    partial = ("partially_supported", ["S1"])  # D-002, owner decision 1 (D-060)
    app, backend = full_graph(answer_llm, checking([partial, partial, partial]))
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    path = [e["node"] for e in out["trace"]]
    assert path[4:] == ["is_sup", "revise_answer", "is_sup", "revise_answer", "is_sup",
                        "fallback"]  # fmt: skip
    assert out["revise_tries"] == 2 and "is_use" not in path
    assert out["confidence"] == "medium" and out["answer_kind"] == "partial"
    assert out["answer"] == "Two (rev 1). [a.pdf, p.2]"  # the last pass's verified statement


def test_a_revision_that_fixes_the_answer_goes_on_to_is_use(answer_llm) -> None:
    app, _ = full_graph(answer_llm, checking([("partially_supported", ["S1"]),
                                              ("fully_supported", [])]))  # fmt: skip
    out = app.invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    assert [e["node"] for e in out["trace"]][-3:] == ["revise_answer", "is_sup", "is_use"]
    assert out["revise_tries"] == 1 and out["isuse"] == "useful"


def test_no_support_rewrites_without_revising(answer_llm) -> None:  # SPEC.md:40
    out, path, _ = run(answer_llm, scripted(issup=["no_support", "fully_supported"]))
    assert "revise_answer" not in path and path.count("rewrite_question") == 1
    assert path[path.index("rewrite_question") + 1] == "retrieve"
    assert out["rewrite_tries"] == 1 and out["answer_kind"] == "verified"


def test_retrieve_passes_the_selected_documents() -> None:  # D-051 deadline (4.8)
    retriever = FixedRetriever(["c1"])
    state = {**initial_state("q?", owner_id="u1", collection_id="c1", doc_ids=["d1"]),
             "intent": "lookup"}  # fmt: skip
    retrieve(state, retriever=retriever, k=5)
    assert retriever.doc_ids_seen == [["d1"]]


# ------------------------------------------------- 4.7 and 4.8 full paths (D-060)


class PassRetriever:
    """Different chunks for every search, so no LLM answer is ever served from the cache."""

    def __init__(self, per_search: int = 2) -> None:
        self.n, self.per_search, self.queries = 0, per_search, []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.queries.append(query)
        self.n += 1
        ids = [f"p{self.n}x{i}" for i in range(min(k, self.per_search))]
        return [(rec(i), 1.0) for i in ids]


def scripted(isrel=(), issup=(), isuse=(), targets=None):
    """Fake LLM: answers per schema from scripts, in order; the last value repeats."""
    from app.graph.nodes import ComparisonSplit, RewriteDecision, Target

    scripts = {"isrel": list(isrel), "issup": list(issup), "isuse": list(isuse)}
    counter = {"rewrite": 0}

    def take(name, default):
        s = scripts[name]
        return s.pop(0) if len(s) > 1 else (s[0] if s else default)

    def respond(schema, messages):
        if schema.__name__ == "AnalyzeDecision":
            q = messages[-1][1]
            intent = (
                "comparison" if "Compare" in q else "overview" if "Summarize" in q else "lookup"
            )
            return schema(intent=intent, reason="stub")
        if schema is BatchRelevance:
            n = messages[-1][1].count("</document>")
            keep = take("isrel", True)
            return schema(decisions=[TagDecision(tag=f"C{i}", is_relevant=keep)
                                     for i in range(1, n + 1)])  # fmt: skip
        if schema is GeneratedAnswer:
            return schema(statements=[Statement(text="One.", sources=[Source(tag="C1",
                          quote="text")])], not_covered=[])  # fmt: skip
        if schema is SupportDecision:
            verdict = take("issup", "fully_supported")
            return schema(issup=verdict, unsupported_claims=[], unsupported_statements=[])
        if schema is UseDecision:
            return schema(isuse=take("isuse", "useful"), reason="stub")
        if schema is RewriteDecision:
            counter["rewrite"] += 1
            return schema(retrieval_query=f"rewritten {counter['rewrite']}", reason="stub")
        if schema is ComparisonSplit:
            names = targets or ["A", "B"]
            return schema(targets=[Target(name=t, sub_question=f"about {t}?") for t in names])
        raise AssertionError(schema)

    return respond


def run(answer_llm, respond, question=Q, retriever=None, **deps_extra):
    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    retriever = retriever or PassRetriever()
    deps = GraphDeps(llm=llm, retriever=retriever, list_documents=DocList(), k=5, **deps_extra)
    out = build_graph(deps).invoke(initial_state(question, owner_id="u1", collection_id="c1"),
                                   {"recursion_limit": 50})  # fmt: skip
    return out, [e["node"] for e in out["trace"]], retriever


def test_zero_relevant_then_relevant_is_verified(answer_llm) -> None:  # rule 2
    out, path, retriever = run(answer_llm, scripted(isrel=[False, True]))
    assert path[:5] == ["analyze_query", "retrieve", "is_relevant", "rewrite_question", "retrieve"]
    assert retriever.queries == [Q, "rewritten 1"]  # rule 1: the first search is the question
    assert out["answer_kind"] == "verified" and out["isuse"] == "useful"


def test_zero_relevant_twice_ends_not_found(answer_llm) -> None:  # Review Focus 1
    out, path, _ = run(answer_llm, scripted(isrel=[False]))
    assert path.count("rewrite_question") == 2 and path[-1] == "fallback"
    assert out["answer_kind"] == "not_found" and out["confidence"] == "low"
    assert "rewritten 1" in out["answer"] and "rewritten 2" in out["answer"] and Q in out["answer"]
    assert out["llm_calls"] == 6  # analyze + 3 IsREL + 2 rewrites


def test_not_useful_rewrites_then_falls_back_low(answer_llm) -> None:
    out, path, _ = run(answer_llm, scripted(isuse=["not_useful"]))
    assert path.count("rewrite_question") == 2 and path[-1] == "fallback"
    assert out["answer_kind"] == "partial" and out["confidence"] == "low"
    assert out["answer"].startswith("One.")  # verified statements only (rule 3)


def test_the_call_limit_is_never_passed(answer_llm) -> None:  # rule 13
    scripts = [
        scripted(isrel=[False]),
        scripted(issup=["no_support"]),
        scripted(issup=["partially_supported"]),
        scripted(isuse=["not_useful"]),
        scripted(
            issup=[
                "partially_supported",
                "partially_supported",
                "partially_supported",
                "no_support",
            ]
        ),  # fmt: skip
    ]
    for limit in (20, 8, 5):
        for respond in scripts:
            for question in (Q, "Compare A and B"):  # comparison spends one split call
                out, path, _ = run(answer_llm, respond, question=question, max_llm_calls=limit)
                assert out["llm_calls"] <= limit, (limit, path)
                assert path[-1] in {"is_use", "fallback"}, path


def test_overview_end_to_end_uses_the_summaries(answer_llm) -> None:
    from app.ingestion.embed import FakeEmbedder
    from app.retrieval.overview import OverviewPaths, SummaryDoc

    doc = SummaryDoc("d1", "u1", "c1", "a.pdf", [(0, "One text about a.", [{"page": 1}])])
    paths = OverviewPaths(lambda o, c, d: [doc], FakeEmbedder(), min_score=0.0, margin=0.0,
                          per_doc=5)  # fmt: skip
    out, path, retriever = run(answer_llm, scripted(), question="Summarize a.pdf", overview=paths)
    assert retriever.queries == [] and out["docs"][0].chunk_id == "sum:d1:0"
    assert out["answer"] == "One. [a.pdf, p.1]" and out["answer_kind"] == "verified"


def test_comparison_end_to_end_searches_each_target(answer_llm) -> None:
    out, path, retriever = run(answer_llm, scripted(), question="Compare A and B")
    assert path[:3] == ["analyze_query", "split_comparison", "retrieve"]
    assert retriever.queries == ["about A?", "about B?"]
    assert len(out["docs"]) == 4 and out["answer_kind"] == "verified"


def test_confidence_describes_the_pass_that_is_shown(answer_llm) -> None:  # review finding 2
    """Pass 1: 2 cited chunks, fully supported, not useful. Pass 2: 1 cited chunk, useful.
    The answer shown is pass 2's, so confidence must be medium, not pass 1's high."""
    from app.graph.nodes import RewriteDecision

    uses, drafts = ["not_useful", "useful"], []

    def respond(schema, messages):
        if schema.__name__ == "AnalyzeDecision":
            return schema(intent="lookup", reason="stub")
        if schema is BatchRelevance:
            n = messages[-1][1].count("</document>")
            return schema(decisions=[TagDecision(tag=f"C{i}", is_relevant=True)
                                     for i in range(1, n + 1)])  # fmt: skip
        if schema is GeneratedAnswer:
            drafts.append(1)
            n = 2 if len(drafts) == 1 else 1  # pass 1 cites 2 chunks, pass 2 cites 1
            return schema(statements=[Statement(text=f"S{i}.", sources=[Source(
                tag=f"C{i}", quote="text")]) for i in range(1, n + 1)], not_covered=[])  # fmt: skip
        if schema is SupportDecision:
            return schema(issup="fully_supported", unsupported_claims=[],
                          unsupported_statements=[])  # fmt: skip
        if schema is UseDecision:
            return schema(isuse=uses.pop(0), reason="stub")
        if schema is RewriteDecision:
            return schema(retrieval_query="rewritten", reason="stub")
        raise AssertionError(schema)

    out, path, _ = run(answer_llm, respond)
    assert path.count("rewrite_question") == 1 and out["isuse"] == "useful"
    assert out["answer"] == "S1. [a.pdf, p.2]"
    assert out["confidence"] == "medium"  # one cited chunk in the shown answer
    assert [s.text for s in out["verified_statements"]] == ["S1."]  # citations follow it


def test_per_chunk_grading_never_passes_the_call_limit(answer_llm) -> None:  # review finding 3
    from app.graph.nodes import ChunkRelevance

    base = scripted(issup=["no_support"])

    def respond(schema, messages):
        if schema is ChunkRelevance:
            return schema(is_relevant=True)
        return base(schema, messages)

    for limit in (20, 12, 9):
        out, path, _ = run(answer_llm, respond, retriever=PassRetriever(per_search=5),
                           max_llm_calls=limit, grading_mode="per_chunk")  # fmt: skip
        assert out["llm_calls"] <= limit, (limit, out["llm_calls"], path)


# ------------------------------------------------------------------ Phase 5 (D-064)


def test_graph_deps_default_to_raise_on_condense_errors(answer_llm) -> None:
    llm, _ = answer_llm()
    deps = GraphDeps(llm=llm, retriever=FixedRetriever([]), list_documents=DocList(), k=5)
    assert (deps.condense_on_error, deps.condense_max_chars) == ("raise", 500)


def test_the_graph_condenses_a_follow_up_and_searches_the_standalone_question(answer_llm) -> None:
    from app.graph.nodes import AnalyzeDecision, CondenseDecision

    def respond(schema, messages):
        if schema is CondenseDecision:
            return CondenseDecision(standalone_question="What does code E-7 mean?", reason="r")
        return AnalyzeDecision(intent="lookup", reason="r")

    llm, _ = answer_llm(FakeAnswerBackend(respond=respond))
    retriever = FixedRetriever(["c1"])
    deps = GraphDeps(llm=llm, retriever=retriever, list_documents=DocList(), k=5)
    app = build_graph(deps, last_node="retrieve")
    out = app.invoke(initial_state("And that one?", owner_id="u1", collection_id="c1",
                                   chat_history=[("user", "q"), ("assistant", "a")]))  # fmt: skip
    assert out["question"] == "And that one?"  # the user's words stay (rule 1)
    assert out["standalone_question"] == out["retrieval_query"] == "What does code E-7 mean?"
    assert [q for _, _, q, _ in retriever.calls] == ["What does code E-7 mean?"]


def test_graph_passes_continue_to_the_condense_step(answer_llm) -> None:
    from app.graph.nodes import AnalyzeDecision, CondenseDecision

    def respond(schema, messages):
        if schema is CondenseDecision:
            raise ValueError("output did not parse")
        return AnalyzeDecision(intent="lookup", reason="r")

    llm, _ = answer_llm(FakeAnswerBackend(respond=respond))
    deps = GraphDeps(llm=llm, retriever=FixedRetriever(["c1"]), list_documents=DocList(), k=5,
                     condense_on_error="continue")  # fmt: skip
    out = build_graph(deps, last_node="retrieve").invoke(
        initial_state(
            "And that one?",
            owner_id="u1",
            collection_id="c1",
            chat_history=[("user", "q"), ("assistant", "a")],
        )  # fmt: skip
    )
    assert out["trace"][0]["decision"] == "failed" and out["retrieval_query"] == "And that one?"


# ------------------------------------- pre-Phase-7 review: "verified" is earned (rule 3)


def run_fresh(answer_llm, respond, question=Q, **deps_extra):
    """run() without the shared LLM cache: these tests loop over scripts, and the same
    prompt from an earlier script must not be replayed."""
    llm, _ = answer_llm(FakeAnswerBackend(respond=respond), llm_cache_enabled=False)
    deps = GraphDeps(llm=llm, retriever=PassRetriever(), list_documents=DocList(), k=5,
                     **deps_extra)  # fmt: skip
    out = build_graph(deps).invoke(initial_state(question, owner_id="u1", collection_id="c1"),
                                   {"recursion_limit": 50})  # fmt: skip
    return out, [e["node"] for e in out["trace"]]


TRUST_SCRIPTS = {
    "zero relevant": dict(isrel=[False]),
    "never supported": dict(issup=["no_support"]),
    "always partial": dict(issup=["partially_supported"]),
    "never useful": dict(isuse=["not_useful"]),
    "partial then none": dict(issup=["partially_supported"] * 3 + ["no_support"]),
    "partial then full": dict(issup=["partially_supported", "fully_supported"]),
    "supported": dict(),
}


def test_verified_always_means_supported_and_useful(answer_llm) -> None:
    """Every script, every call limit, lookup and comparison: an answer is labelled verified
    only after IsSUP said fully supported and IsUSE said useful; every other end is partial
    or not found from the fallback (Review Focus 1)."""
    seen = set()
    for name, script in TRUST_SCRIPTS.items():
        for limit in (20, 8, 5):
            for question in (Q, "Compare A and B"):
                out, path = run_fresh(answer_llm, scripted(**script), question=question,
                                      max_llm_calls=limit)  # fmt: skip
                case = (name, limit, question)
                seen.add(out["answer_kind"])
                if out["answer_kind"] == "verified":
                    assert path[-1] == "is_use", case
                    assert (out["issup"], out["isuse"]) == ("fully_supported", "useful"), case
                else:
                    assert path[-1] == "fallback", case
                    assert out["answer_kind"] in {"partial", "not_found"}, case
    assert seen == {"verified", "partial", "not_found"}


def test_a_never_supported_answer_is_never_verified(answer_llm) -> None:
    out, path, _ = run(answer_llm, scripted(issup=["no_support"]))
    assert out["answer_kind"] == "not_found" and path[-1] == "fallback"
    assert "is_use" not in path


def test_a_failed_condense_still_needs_issup_and_isuse(answer_llm) -> None:  # Review Focus 2
    from app.graph.nodes import CondenseDecision

    def condense_fails(script):
        inner = scripted(**script)

        def respond(schema, messages):
            if schema is CondenseDecision:
                raise ValueError("output did not parse")
            return inner(schema, messages)

        return respond

    history = [("user", "q"), ("assistant", "a")]
    for script, expected in ((dict(issup=["no_support"]), "not_found"), (dict(), "verified")):
        llm, _ = answer_llm(
            FakeAnswerBackend(respond=condense_fails(script)), llm_cache_enabled=False
        )
        deps = GraphDeps(llm=llm, retriever=PassRetriever(), list_documents=DocList(), k=5,
                         condense_on_error="continue")  # fmt: skip
        out = build_graph(deps).invoke(
            initial_state(
                "And that one?", owner_id="u1", collection_id="c1", chat_history=history
            ),  # fmt: skip
            {"recursion_limit": 50},
        )
        assert out["trace"][0]["decision"] == "failed"
        assert out["answer_kind"] == expected


def test_the_context_builder_shapes_what_the_generator_sees(answer_llm) -> None:
    """Review finding 2 (D-046, D-051): with a context builder in the deps, the relevant
    chunks become the built context (here: one added neighbor) that generation, IsSUP and
    revision resolve against, and the trace says so."""
    seen, calls = [], []

    def build_context(owner_id, collection_id, relevant):
        calls.append((owner_id, collection_id, [c.chunk_id for c in relevant]))
        return [*relevant, rec("c9")]

    inner = scripted()

    def respond(schema, messages):
        if schema in (GeneratedAnswer, SupportDecision):
            seen.append((schema.__name__, messages[-1][1]))
        return inner(schema, messages)

    llm, _ = answer_llm(FakeAnswerBackend(respond=respond), llm_cache_enabled=False)
    deps = GraphDeps(llm=llm, retriever=FixedRetriever(["c1", "c2"]), list_documents=DocList(),
                     k=5, context=build_context)  # fmt: skip
    out = build_graph(deps).invoke(initial_state(Q, owner_id="u1", collection_id="c1"))
    assert calls == [("u1", "c1", ["c1", "c2"])]
    assert [c.chunk_id for c in out["relevant_docs"]] == ["c1", "c2", "c9"]
    [generator] = [text for name, text in seen if name == "GeneratedAnswer"]
    assert "text c9" in generator  # IsSUP is shown only cited passages (issup_messages)
    entry = next(e for e in out["trace"] if e["node"] == "is_relevant")
    assert entry["decision"] == "2 of 2 relevant" and "context: 3 chunks" in entry["reason"]
