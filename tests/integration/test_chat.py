"""Phase 5 Task 5 (D-064): the chat service. The real compiled graph with a fake LLM and an
in-memory retriever; conversations in a real SQLite file. No network, no embeddings."""

from __future__ import annotations

import pytest

from app.chat import (
    ChatService,
    DocumentNotInCollectionError,
    citations_from,
    lookup_from_records,
)
from app.graph.build import GraphDeps, build_graph
from app.graph.nodes import (
    AnalyzeDecision,
    BatchRelevance,
    CondenseDecision,
    DraftStatement,
    GeneratedAnswer,
    ResolvedSource,
    Source,
    Statement,
    SupportDecision,
    TagDecision,
    UseDecision,
)
from app.retrieval.naive import ChunkRecord
from app.storage.chats import ChatStore, ConversationNotFoundError
from app.storage.db import Database
from tests.conftest import FakeAnswerBackend
from tests.unit.test_chats import add_collection

CHUNK = ChunkRecord(
    "k1", "u1", "c1", "d1", "pump.docx", 0,
    "Warning W-12 means the seal is worn. Replace the seal kit SK-3 within one week.",
    "k1", ("Warnings",), None, None, None,
)  # fmt: skip
DOCS = {("u1", "c1"): [{"id": "d1", "file_name": "pump.docx", "status": "ready"}],
        ("u1", "c2"): [{"id": "d9", "file_name": "other.md", "status": "ready"}],
        ("u2", "c3"): [{"id": "d5", "file_name": "theirs.md", "status": "ready"}]}  # fmt: skip

GOOD = Statement(text="Warning W-12 means the seal is worn.",
                 sources=[Source(tag="C1", quote="the seal is worn")])  # fmt: skip
BAD = Statement(text="The pump must be scrapped.",
                sources=[Source(tag="C1", quote="Replace the seal kit SK-3")])  # fmt: skip


class Retriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.queries.append(query)
        return [(CHUNK, 1.0)]


class Script:
    """Fake model answers by schema; records every condense prompt it is sent."""

    def __init__(self, statements, flagged=(), standalone="How is the worn seal fixed?"):
        self.statements, self.flagged, self.standalone = statements, list(flagged), standalone
        self.condense_prompts: list[str] = []

    def __call__(self, schema, messages):
        name = schema.__name__
        if schema is CondenseDecision:
            self.condense_prompts.append(messages[-1][1])
            return CondenseDecision(standalone_question=self.standalone, reason="r")
        if schema is AnalyzeDecision:
            return AnalyzeDecision(intent="lookup", reason="r")
        if schema is BatchRelevance:
            return BatchRelevance(decisions=[TagDecision(tag="C1", is_relevant=True)])
        if schema is GeneratedAnswer:
            return GeneratedAnswer(statements=self.statements, not_covered=[])
        if schema is SupportDecision:
            issup = "partially_supported" if self.flagged else "fully_supported"
            claims = ["scrapped"] if self.flagged else []
            return SupportDecision(
                issup=issup, unsupported_claims=claims, unsupported_statements=self.flagged
            )
        if schema is UseDecision:
            return UseDecision(isuse="useful", reason="r")
        if name == "RewriteDecision":  # rule 2: zero support leads to a rewrite first
            return schema(retrieval_query="another query", reason="r")
        raise AssertionError(name)


@pytest.fixture
def make(tmp_path, answer_llm, settings):
    def build(script: Script, **deps_kw):
        db = Database(tmp_path / "app.sqlite")
        for owner, cid in (("u1", "c1"), ("u1", "c2"), ("u2", "c3")):
            add_collection(db, owner, cid)
        store = ChatStore(db, document_exists=lambda owner, doc: True)
        llm, backend = answer_llm(FakeAnswerBackend(respond=script))
        retriever = Retriever()
        deps = GraphDeps(llm=llm, retriever=retriever, k=5, condense_on_error="continue",
                         list_documents=lambda o, c: DOCS.get((o, c), []), **deps_kw)  # fmt: skip
        service = ChatService(
            store, build_graph(deps), settings, lookup_from_records([CHUNK]),
            list_documents=lambda o, c: DOCS.get((o, c), []),
        )  # fmt: skip
        return service, store, backend, retriever

    return build


def test_two_turn_conversation_condenses_the_follow_up(make) -> None:
    script = Script([GOOD])
    service, store, _, retriever = make(script)
    conv = service.start("u1", "c1", "What does warning W-12 mean?")
    first = service.ask("u1", conv, "What does warning W-12 mean?")
    assert first.answer_kind == "verified" and script.condense_prompts == []  # no history yet
    assert first.llm_calls == 5  # analyze, IsREL, generate, IsSUP, IsUSE
    second = service.ask("u1", conv, "How is it fixed?")
    [prompt] = script.condense_prompts
    assert "user: What does warning W-12 mean?" in prompt
    assert "assistant: Warning W-12 means the seal is worn." in prompt  # turn 1's answer
    assert second.standalone_question == "How is the worn seal fixed?"
    assert second.llm_calls == 6  # + the condense call
    assert retriever.queries == ["What does warning W-12 mean?", "How is the worn seal fixed?"]
    turns = store.turns("u1", conv)
    assert [t.role for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[2].content == "How is it fixed?"  # the user's words are stored (rule 1)
    assert turns[2].standalone_question == "How is the worn seal fixed?"


def test_the_reply_carries_citations_from_the_verified_statements(make) -> None:
    service, store, _, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")
    assert reply.citations == [{"document_id": "d1", "file_name": "pump.docx",
                                "locator": "[pump.docx, § Warnings]",
                                "quote": "the seal is worn"}]  # fmt: skip
    assert store.turns("u1", conv)[1].citations == [{**reply.citations[0], "deleted": False}]


def test_no_issup_rejected_statement_reaches_the_history(make) -> None:
    script = Script([GOOD, BAD], flagged=["S2"])
    service, store, _, _ = make(script, max_revisions=0)  # partial -> fallback at once
    conv = service.start("u1", "c1", "q")
    first = service.ask("u1", conv, "What does warning W-12 mean?")
    assert first.answer_kind == "partial"
    stored = store.turns("u1", conv)[1].content
    assert GOOD.text in stored and BAD.text not in stored
    service.ask("u1", conv, "And then?")
    [prompt] = script.condense_prompts
    assert GOOD.text in prompt and BAD.text not in prompt


def test_not_found_answer_is_not_used_as_history(make) -> None:
    script = Script([])  # nothing to say: the graph ends in a not-found answer
    service, _, _, _ = make(script)
    conv = service.start("u1", "c1", "q")
    first = service.ask("u1", conv, "What does warning W-99 mean?")
    assert first.answer_kind == "not_found"
    service.ask("u1", conv, "And W-98?")
    [prompt] = script.condense_prompts
    assert "user: What does warning W-99 mean?" in prompt and "assistant:" not in prompt


def test_title_is_the_first_question_cut_to_60(make) -> None:
    service, store, _, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "x" * 75)
    assert store.conversation("u1", conv)["title"] == "x" * 60


def test_ask_in_another_owners_conversation_is_refused(make) -> None:
    service, store, backend, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "q")
    with pytest.raises(ConversationNotFoundError):
        service.ask("u2", conv, "What does warning W-12 mean?")
    assert backend.calls == [] and store.turns("u1", conv) == []


def test_doc_ids_outside_the_collection_are_refused(make) -> None:
    service, store, backend, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "q")
    for bad in (["d5"], ["d9"], ["d1", "d9"]):  # another owner's; another collection's
        with pytest.raises(DocumentNotInCollectionError, match="d[59]"):
            service.ask("u1", conv, "What does warning W-12 mean?", doc_ids=bad)
    assert backend.calls == [] and store.turns("u1", conv) == []
    assert service.ask("u1", conv, "What does W-12 mean?", doc_ids=["d1"]).answer_kind


def test_citations_come_from_verified_statements_by_chunk_id() -> None:
    """The best pass's chunks may be gone from relevant_docs after a later pass (D-060)."""
    source = ResolvedSource("C1", "k1", "the seal is worn", "[x]")
    verified = [DraftStatement("A.", [source, source])]  # the same quote twice: one citation
    state = {"answer_kind": "verified", "verified_statements": verified, "relevant_docs": []}
    assert citations_from(state, "u1", lookup_from_records([CHUNK])) == [
        {
            "document_id": "d1",
            "file_name": "pump.docx",
            "locator": "[x]",
            "quote": "the seal is worn",
        }  # fmt: skip
    ]
    assert citations_from({**state, "answer_kind": "not_found"}, "u1",
                          lookup_from_records([CHUNK])) == []  # fmt: skip
    assert citations_from(state, "u2", lookup_from_records([CHUNK])) == []  # owner filter


# ------------------------------------------------------------------ Phase 6: streaming


def test_ask_stream_sends_each_trace_entry_before_the_reply(make) -> None:
    service, store, _, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "q")
    events = list(service.ask_stream("u1", conv, "What does warning W-12 mean?"))
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "reply" and set(kinds[:-1]) == {"trace"}
    reply = events[-1][1]
    assert [e for kind, e in events[:-1]] == reply.trace  # the same entries, in order
    assert [e["node"] for _, e in events[:-1]][:1] == ["analyze_query"]
    assert reply.answer_kind == "verified"
    assert len(store.turns("u1", conv)) == 2


def test_the_reply_comes_only_after_the_exchange_is_stored(make) -> None:
    service, store, _, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "q")
    for kind, _ in service.ask_stream("u1", conv, "What does warning W-12 mean?"):
        if kind == "trace":
            assert store.turns("u1", conv) == []
        else:
            assert len(store.turns("u1", conv)) == 2


def test_an_error_in_the_graph_stores_nothing_and_is_raised(make) -> None:
    class Boom(Script):
        def __call__(self, schema, messages):
            if schema is GeneratedAnswer:
                raise ValueError("generator broke")
            return super().__call__(schema, messages)

    service, store, _, _ = make(Boom([GOOD]))
    conv = service.start("u1", "c1", "q")
    seen = []
    with pytest.raises(ValueError, match="generator broke"):
        for kind, _ in service.ask_stream("u1", conv, "What does warning W-12 mean?"):
            seen.append(kind)
    assert "reply" not in seen and store.turns("u1", conv) == []


def test_a_chunk_deleted_during_the_question_keeps_its_citation() -> None:
    """Review finding 3: the document is deleted while the question runs, so the lookup at
    the end misses the chunk; the citation comes from the pass's own record (this owner's
    only) and reads back as "document deleted"."""
    source = ResolvedSource("C1", "k1", "the seal is worn", "[x]")
    state = {"answer_kind": "verified", "verified_statements": [DraftStatement("A.", [source])],
             "relevant_docs": [CHUNK], "docs": [CHUNK]}  # fmt: skip
    empty = lookup_from_records([])
    assert citations_from(state, "u1", empty) == [
        {
            "document_id": "d1",
            "file_name": "pump.docx",
            "locator": "[x]",
            "quote": "the seal is worn",
        }  # fmt: skip
    ]
    assert citations_from(state, "u2", empty) == []  # never another owner's record


# ------------------------------------------- Phase 8 Task 6 (D-075): the question's time limit


class Ticker:
    """A fake clock shared by the chat service and the graph."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class TimedScript(Script):
    """Every model call takes `step` seconds on the shared fake clock."""

    def __init__(self, clock: Ticker, step: float, statements) -> None:
        super().__init__(statements)
        self.clock, self.step, self.calls = clock, step, []

    def __call__(self, schema, messages):
        self.clock.t += self.step
        self.calls.append(schema.__name__)
        return super().__call__(schema, messages)


def timed(make, step: float):
    clock = Ticker()
    script = TimedScript(clock, step, [GOOD])
    service, store, backend, _ = make(script, clock=clock)
    service.clock = clock
    return service, store, script, clock


class Spy:
    def __init__(self, graph) -> None:
        self.graph, self.starts = graph, []

    def stream(self, state, **kw):
        self.starts.append(dict(state))
        return self.graph.stream(state, **kw)


def test_chat_sets_the_deadline_from_settings(make, settings) -> None:
    service, store, script, clock = timed(make, step=0.0)
    service.graph = Spy(service.graph)
    conv = service.start("u1", "c1", "q")
    service.ask("u1", conv, "What does warning W-12 mean?")
    [start] = service.graph.starts
    assert start["deadline_at"] == 1000.0 + settings.question_time_limit_seconds
    assert start["time_limit_s"] == settings.question_time_limit_seconds == 180.0


def test_a_question_with_time_to_spare_is_answered_as_usual(make) -> None:
    service, store, script, clock = timed(make, step=10.0)
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")
    assert reply.answer_kind == "verified" and reply.llm_calls == 5


def test_a_question_that_runs_out_of_time_says_so_and_stores_it(make) -> None:
    service, store, script, clock = timed(make, step=100.0)  # 1100 (analyze), 1200 (IsREL)
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")
    assert reply.answer_kind == "timeout" and reply.confidence == "low"
    assert reply.answer.startswith("This question took longer than the time limit (180 s)")
    assert script.calls == ["AnalyzeDecision", "BatchRelevance"]  # no generate, no support check
    assert store.turns("u1", conv)[1].content == reply.answer
    assert reply.citations == []


def test_time_up_after_verification_keeps_what_was_verified(make) -> None:
    service, store, script, clock = timed(make, step=50.0)  # IsSUP ends at 200 s, after the 180 s
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")
    assert reply.answer_kind == "partial" and GOOD.text in reply.answer
    assert reply.citations and "time limit reached" in reply.trace[-1]["reason"]
    # every statement passed the support check; the answer says only the last check is missing
    assert "supported by the documents" in reply.answer and "usefulness check" in reply.answer


# ------------------------------------------- Phase 8 follow-up Task 2 (D-076): the call policy


def test_a_deadline_passing_during_generate_ends_in_the_fallback_not_an_error(make) -> None:
    """Review Focus 1: generate ends exactly at the deadline, so the support check is refused
    before it is sent; the question ends in the fallback with the too-slow message."""
    service, store, script, clock = timed(make, step=60.0)  # 1060, 1120, 1180 = the deadline
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")  # must not raise
    assert reply.answer_kind == "timeout"
    assert reply.answer.startswith("This question took longer than the time limit (180 s)")
    assert script.calls == ["AnalyzeDecision", "BatchRelevance", "GeneratedAnswer"]  # no IsSUP
    assert store.turns("u1", conv)[1].content == reply.answer


def test_a_question_without_a_deadline_is_unchanged(make, settings) -> None:
    """Review Focus 5: the evaluation runners start from initial_state with no deadline and no
    override; however late the clock is, nothing is refused and the full path runs."""
    from app.graph.state import initial_state

    service, store, script, clock = timed(make, step=1000.0)  # every call takes 1000 s
    state = initial_state("What does warning W-12 mean?", owner_id="u1", collection_id="c1")
    out = service.graph.invoke(state)
    assert out["answer_kind"] == "verified" and out["llm_calls"] == 5
    assert script.calls == ["AnalyzeDecision", "BatchRelevance", "GeneratedAnswer",
                            "SupportDecision", "UseDecision"]  # fmt: skip


def test_retries_zero_in_the_state_reaches_every_model_call(make) -> None:
    from app.graph.state import initial_state
    from app.llm import current_call_policy

    seen = []

    class Recording(TimedScript):
        def __call__(self, schema, messages):
            policy = current_call_policy()
            seen.append(None if policy is None else policy.max_retries)
            return super().__call__(schema, messages)

    clock = Ticker()
    script = Recording(clock, 0.0, [GOOD])
    service, store, backend, _ = make(script, clock=clock)
    state = initial_state("What does warning W-12 mean?", owner_id="u1", collection_id="c1",
                          max_llm_retries=0)  # fmt: skip
    out = service.graph.invoke(state)
    assert out["answer_kind"] == "verified"
    assert seen == [0, 0, 0, 0, 0]


def test_per_chunk_grading_threads_see_the_policy(make) -> None:
    """Review Focus 4: the grading pool's worker threads do not inherit the context by
    themselves; each chunk's call must still run under the question's policy."""
    from app.graph.nodes import ChunkRelevance
    from app.graph.state import initial_state
    from app.llm import current_call_policy

    seen = []

    class PerChunk(TimedScript):
        def __call__(self, schema, messages):
            if schema is ChunkRelevance:
                policy = current_call_policy()
                seen.append(None if policy is None else policy.max_retries)
                return ChunkRelevance(is_relevant=True)
            return super().__call__(schema, messages)

    clock = Ticker()
    script = PerChunk(clock, 0.0, [GOOD])
    service, store, backend, _ = make(script, clock=clock, grading_mode="per_chunk",
                                      grading_workers=2)  # fmt: skip
    state = initial_state("What does warning W-12 mean?", owner_id="u1", collection_id="c1",
                          max_llm_retries=0)  # fmt: skip
    service.graph.invoke(state)
    assert seen == [0]  # one chunk, graded in a worker thread, under the policy


# (a leak test lives in tests/unit/test_call_policy.py: LangGraph runs each node in a copy of
# the context, so a leak could not be seen from here)


# ------------------------------------------- Phase 8 follow-up Task 5 (D-076): a deleted source


def test_an_answer_citing_a_document_deleted_during_the_question_is_not_stored(make) -> None:
    """The document is deleted after the answer was written and before it is stored: the reply
    is still returned, but nothing is stored (the delete's cleanup already ran) and the
    conversation counts one removed answer."""
    exists = [True]

    class Deleting(Script):
        def __call__(self, schema, messages):
            if schema is GeneratedAnswer:
                exists[0] = False  # the owner deletes the document mid-question
            return super().__call__(schema, messages)

    service, store, _, _ = make(Deleting([GOOD]))
    store._document_exists = lambda owner, doc: exists[0]
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")
    assert reply.answer.startswith("Warning W-12 means the seal is worn.")
    assert reply.message_id is None
    assert store.turns("u1", conv) == []
    assert store.conversation("u1", conv)["removed_answers"] == 1


def test_an_answer_citing_existing_documents_is_stored_as_before(make) -> None:
    service, store, _, _ = make(Script([GOOD]))
    conv = service.start("u1", "c1", "q")
    reply = service.ask("u1", conv, "What does warning W-12 mean?")
    assert reply.message_id is not None and len(store.turns("u1", conv)) == 2
    assert store.conversation("u1", conv)["removed_answers"] == 0


def test_a_node_refused_after_sending_requests_still_counts_them(make) -> None:
    """Final review Minor 4: condense ran (1 call), then the time limit stopped the analysis. The
    reply counts the call that was made and the trace says where time ran out."""
    from app.graph.state import initial_state

    service, store, script, clock = timed(make, step=181.0)
    history = [("user", "What is W-12?"), ("assistant", "A seal warning.")]
    state = initial_state("How is it fixed?", owner_id="u1", collection_id="c1",
                          chat_history=history, deadline_at=clock() + 180.0,
                          time_limit_s=180.0)  # fmt: skip
    out = service.graph.invoke(state)
    assert out["answer_kind"] == "timeout"
    assert script.calls == ["CondenseDecision"]  # analysis was refused: nothing more was sent
    assert out["llm_calls"] == 1
    stopped = [e for e in out["trace"] if e["decision"] == "time_up"]
    assert stopped and stopped[0]["node"] == "analyze_query"  # the first step that ran out of time


def test_the_question_runs_with_the_settings_recursion_limit(make, settings) -> None:
    """Pre-Phase-9 review (D-079): the app passes settings.recursion_limit, not LangGraph's 25."""
    service, _, _, _ = make(Script([GOOD]))
    service.settings = settings.model_copy(update={"recursion_limit": 2})
    conv = service.start("u1", "c1", "What does warning W-12 mean?")
    from langgraph.errors import GraphRecursionError

    with pytest.raises(GraphRecursionError):
        service.ask("u1", conv, "What does warning W-12 mean?")
