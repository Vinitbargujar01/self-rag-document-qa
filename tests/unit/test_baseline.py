"""Phase 2 naive pipeline: retrieval over stored vectors (D-037), locators (D-019, D-029),
citation checks in code (rule 17), citations on answers (rule 11), follow-ups (rule 1),
document text as data (rule 19)."""

from __future__ import annotations

import re

import pytest

from app.baseline import BaselineAnswer, Citation, answer_question, build_messages, format_locator
from app.config import get_settings
from app.ingestion.embed import FakeEmbedder
from app.prompts import DATA_NOT_INSTRUCTIONS
from app.retrieval.naive import ChunkRecord, IndexMismatchError, NaiveRetriever, ScopeError
from app.storage.vectors import InMemoryVectorStore
from tests.conftest import FakeAnswerBackend


def chunk(cid, file, text, *, section=("Doc",), page=None, lines=(None, None), **scope):
    return ChunkRecord(
        chunk_id=cid,
        owner_id=scope.get("owner", "local"),
        collection_id=scope.get("col", "c1"),
        document_id=f"d-{file}",
        file_name=file,
        chunk_index=0,
        text=text,
        embed_text=text,
        section_path=tuple(section),
        page=page,
        line_start=lines[0],
        line_end=lines[1],
    )


CHUNKS = [
    chunk("c-pdf", "report.pdf", "Revenue grew to 48 credits in the year.", page=3),
    chunk("c-docx", "manual.docx", "Open the supply valve fully.", section=("M", "Errors", "E1")),
    chunk("c-md", "notes.md", "The lake froze early.", section=("N", "Winter"), lines=(10, 12)),
    chunk("c-txt", "log.txt", "2025-12-15 meter reading 240000.", section=("l",), lines=(12, 13)),
]
BY_ID = {c.chunk_id: c for c in CHUNKS}


def store_of(chunks) -> InMemoryVectorStore:
    """Stored vectors, as ingestion left them (the retriever never re-embeds chunks)."""
    store, emb = InMemoryVectorStore(), FakeEmbedder()
    for c in chunks:
        meta = {"owner_id": c.owner_id, "collection_id": c.collection_id, "document_id": "d"}
        store.upsert(c.collection_id, [c.chunk_id], emb.embed_documents([c.embed_text]), [meta])
    return store


def retriever_of(chunks=CHUNKS, records=None) -> NaiveRetriever:
    return NaiveRetriever(store_of(chunks), list(records or chunks), FakeEmbedder())


class SpyRetriever:
    def __init__(self) -> None:
        self.inner = retriever_of()
        self.calls: list[tuple[str, int]] = []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.calls.append((query, k))
        return self.inner.search(owner_id, collection_id, query, k)


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.documents_embedded = 0

    def embed_documents(self, texts):
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


def ids_in(messages) -> list[str]:
    return re.findall(r'<document id="([^"]+)"', messages[-1][1])


def cite_everything(schema, messages):
    """Cites every chunk it was shown, quoting the first 4 words of each."""
    cites = [
        Citation(chunk_id=i, quote=" ".join(BY_ID[i].text.split()[:4])) for i in ids_in(messages)
    ]
    return BaselineAnswer(answer="An answer.", citations=cites, not_found=False)


def ask(answer_llm, respond=None, question="How much did revenue grow?", k=4):
    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    result = answer_question(question, [], SpyRetriever(), llm, "local", "c1", k=k)
    return result, backend, llm


# ----------------------------------------------------------------------- locators


@pytest.mark.parametrize(
    ("cid", "expected"),
    [
        ("c-pdf", "[report.pdf, p.3]"),
        ("c-docx", "[manual.docx, § M > Errors > E1]"),
        ("c-md", "[notes.md, § N > Winter]"),
        ("c-txt", "[log.txt, lines 12–13]"),
    ],
)
def test_locator_per_format(cid: str, expected: str) -> None:
    assert format_locator(BY_ID[cid]) == expected


# ---------------------------------------------------------------------- retrieval


def test_retriever_ranks_stored_vectors_and_returns_k() -> None:
    hits = retriever_of().search("local", "c1", CHUNKS[1].embed_text, k=2)
    assert len(hits) == 2
    assert hits[0][0].chunk_id == "c-docx"
    assert hits[0][1] >= hits[1][1]


def test_retriever_never_embeds_chunks() -> None:
    """D-037: only the question is embedded; chunk vectors come from the Phase 1 index."""
    embedder = CountingEmbedder()
    NaiveRetriever(store_of(CHUNKS), CHUNKS, embedder).search("local", "c1", "valve", k=4)
    assert embedder.documents_embedded == 0


def test_retriever_filters_by_owner_and_collection() -> None:
    others = [
        chunk("x1", "a.pdf", "Revenue grew to 48 credits.", page=1, owner="other"),
        chunk("x2", "b.pdf", "Revenue grew to 48 credits.", page=1, col="c2"),
    ]
    hits = retriever_of(CHUNKS + others).search("local", "c1", "Revenue grew to 48.", k=50)
    assert {c.chunk_id for c, _ in hits} == set(BY_ID)


def test_retriever_refuses_an_out_of_scope_id_from_the_store() -> None:
    """Defense in depth (rule 20): even if the vector store leaked, nothing is returned."""
    leaked = chunk("x1", "a.pdf", "Revenue grew to 48 credits.", page=1, owner="other")

    class LeakyStore:
        def query(self, owner_id, collection_id, vector, k, document_ids=None):
            return [("x1", 0.99)]

    retriever = NaiveRetriever(LeakyStore(), CHUNKS + [leaked], FakeEmbedder())
    with pytest.raises(ScopeError):
        retriever.search("local", "c1", "Revenue", k=5)


def test_retriever_refuses_a_vector_without_a_chunk_record() -> None:
    with pytest.raises(IndexMismatchError):
        retriever_of(CHUNKS, records=CHUNKS[1:]).search("local", "c1", CHUNKS[0].text, k=4)


def test_top_k_default_comes_from_config(answer_llm) -> None:
    assert get_settings().baseline_top_k == 5
    llm, _ = answer_llm()
    spy = SpyRetriever()
    answer_question("Any question?", [], spy, llm, "local", "c1")
    assert spy.calls == [("Any question?", 5)]


# ---------------------------------------------------------------------- citations


def test_every_cited_chunk_has_a_locator(answer_llm) -> None:
    result, _, _ = ask(answer_llm, respond=cite_everything)
    assert len(result.citations) == 4
    for c in result.citations:
        assert c.in_context and c.quote_found
        assert c.file_name == BY_ID[c.chunk_id].file_name
        assert c.locator == format_locator(BY_ID[c.chunk_id])


def test_bad_citations_are_flagged_not_removed(answer_llm) -> None:
    def respond(schema, messages):
        return BaselineAnswer(
            answer="An answer.",
            citations=[
                Citation(chunk_id="nope", quote="anything at all"),
                Citation(chunk_id="c-pdf", quote="Open the supply valve"),  # other chunk's text
            ],
            not_found=False,
        )

    result, _, _ = ask(answer_llm, respond=respond)
    unknown, wrong = result.citations
    assert not unknown.in_context and unknown.locator is None
    assert wrong.in_context and not wrong.quote_found and wrong.locator == "[report.pdf, p.3]"


def test_not_found_is_passed_through(answer_llm) -> None:
    def respond(schema, messages):
        return BaselineAnswer(answer="The documents do not say.", citations=[], not_found=True)

    result, _, _ = ask(answer_llm, respond=respond)
    assert result.not_found and result.citations == []


# ------------------------------------------------------------------ prompt and calls


def test_messages_wrap_each_chunk_as_data() -> None:
    messages = build_messages("A question?", [], CHUNKS)
    assert messages[0][0] == "system" and DATA_NOT_INSTRUCTIONS in messages[0][1]
    human = messages[-1][1]
    assert ids_in(messages) == [c.chunk_id for c in CHUNKS]  # score order kept
    for c in CHUNKS:
        assert c.text in human
    assert human.count("</document>") == len(CHUNKS)


def test_follow_up_history_goes_to_prompt_but_not_to_retrieval(answer_llm) -> None:
    history = [("user", "What does error E1 mean?"), ("assistant", "It means low pressure.")]
    llm, backend = answer_llm()
    spy = SpyRetriever()
    question = "And what should I do about it?"
    result = answer_question(question, history, spy, llm, "local", "c1", k=3)
    assert spy.calls == [(question, 3)]
    assert result.retrieval_query == question
    human = backend.calls[0][1][-1][1]
    assert "What does error E1 mean?" in human and "It means low pressure." in human


def test_one_call_per_question_and_rerun_is_a_cache_hit(answer_llm) -> None:
    llm, backend = answer_llm()
    first = answer_question("Q one?", [], SpyRetriever(), llm, "local", "c1", k=2)
    second = answer_question("Q one?", [], SpyRetriever(), llm, "local", "c1", k=2)
    assert len(backend.calls) == 1 and backend.calls[0][0] == "BaselineAnswer"
    assert llm.requests_sent == 1
    assert not first.cached and second.cached
    assert first.chunk_ids == second.chunk_ids
