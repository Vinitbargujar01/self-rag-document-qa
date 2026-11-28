"""The app's services, built once per process (Phase 6, D-066).

One key holder, one LLM client (shared by ingestion and the graph, so a key change reaches
summaries and every graph node), the ingestion service with summaries only on request, live
retrievers, the overview path over stored summaries, the graph compiled once (SPEC.md:63) and
the chat service. Startup sends no request.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.chat import ChatService
from app.config import Settings
from app.graph.build import GraphDeps, build_graph
from app.ingestion.service import IngestionService, build_service
from app.keys import ApiKeys
from app.llm import GeminiBackend, LLMClient, UsageStore
from app.retrieval.build import build_retriever
from app.retrieval.live import LiveKeywordRetriever, LiveVectorRetriever, chunk_lookup
from app.retrieval.overview import OverviewPaths, service_summaries
from app.storage.chats import ChatStore


def graph_deps_from_settings(
    settings: Settings, *, llm, retriever, list_documents, overview
) -> GraphDeps:
    """Every value from settings, as the closed runners use them (`eval/group3_demo.py`
    group3_deps); condensing goes on with the user's question on an error (D-064)."""
    return GraphDeps(
        llm=llm,
        retriever=retriever,
        list_documents=list_documents,
        k=settings.rerank_keep,
        grading_mode=settings.grading_mode,
        grading_workers=settings.max_llm_concurrency,
        isrel_prompt=settings.isrel_prompt,
        generate_prompt=settings.generate_prompt,
        issup_prompt=settings.issup_prompt,
        max_revisions=settings.max_revisions,
        max_rewrites=settings.max_rewrites,
        max_llm_calls=settings.max_llm_calls_per_question,
        overview=overview,
        comparison_k=settings.comparison_k,
        max_comparison_targets=settings.max_comparison_targets,
        condense_on_error="continue",
        condense_max_chars=settings.condense_max_chars,
    )


@dataclass
class AppServices:
    settings: Settings
    keys: ApiKeys
    llm: LLMClient
    ingestion: IngestionService
    retriever: object
    graph: object
    chats: ChatService


def build_app_services(
    settings: Settings,
    *,
    ingestion: IngestionService | None = None,
    llm: LLMClient | None = None,
    keys: ApiKeys | None = None,
) -> AppServices:
    keys = keys or ApiKeys()
    if llm is None:
        llm = LLMClient(
            settings,
            UsageStore(settings.usage_db_path),
            GeminiBackend(settings.llm_timeout_seconds),
            keys=keys,
        )
    ingestion = ingestion or build_service(settings, auto_summarize=False, llm=llm)
    db_path = settings.storage_dir / "app.sqlite"
    retriever = build_retriever(
        settings,
        LiveVectorRetriever(db_path, ingestion.vectors, ingestion.embedder),
        LiveKeywordRetriever(db_path),
    )
    overview = OverviewPaths(
        service_summaries(ingestion),
        ingestion.embedder,
        min_score=settings.overview_min_score,
        margin=settings.overview_margin,
        per_doc=settings.overview_sentences_per_doc,
    )
    graph = build_graph(
        graph_deps_from_settings(
            settings,
            llm=llm,
            retriever=retriever,
            list_documents=ingestion.list_documents,
            overview=overview,
        )
    )
    chats = ChatService(
        ChatStore(ingestion.db),
        graph,
        settings,
        chunk_lookup(db_path),
        list_documents=ingestion.list_documents,
    )
    return AppServices(settings, keys, llm, ingestion, retriever, graph, chats)
