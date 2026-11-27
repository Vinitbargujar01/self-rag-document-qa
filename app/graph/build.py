"""The Self-RAG graph, compiled once per set of dependencies (SPEC.md:63).

Stage 4.6: START -> analyze_query -> (chat_answer | retrieve -> is_relevant ->
generate_from_context -> is_sup -> (is_use | revise_answer -> is_sup | stop)) -> END.
Stage 4.7 replaces "stop" with rewrite and fallback. `last_node` builds an earlier stage's
graph for its finished demo script: "retrieve" is 4.1 (no IsREL call, D-052), "is_relevant"
is 4.2 (no generation), "generate_from_context" is 4.3 (no checks).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.baseline import Retriever
from app.graph.nodes import (
    GradingMode,
    ListDocuments,
    analyze_query,
    chat_answer,
    generate_from_context,
    is_relevant,
    is_sup,
    is_use,
    retrieve,
    revise_answer,
)
from app.graph.routing import route_after_analyze, route_after_is_sup
from app.graph.state import GraphState
from app.llm import LLMClient


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMClient
    retriever: Retriever
    list_documents: ListDocuments
    k: int  # chunks kept per search (settings.rerank_keep)
    grading_mode: GradingMode = "batched"  # settings.grading_mode (D-001)
    grading_workers: int = 2  # settings.max_llm_concurrency (rule 12)
    max_revisions: int = 2  # settings.max_revisions, global per question (D-002)
    max_llm_calls: int = 20  # settings.max_llm_calls_per_question (rule 13)


def build_graph(
    deps: GraphDeps,
    last_node: Literal["retrieve", "is_relevant", "generate_from_context", "is_use"] = "is_use",
) -> CompiledStateGraph:
    g = StateGraph(GraphState)
    g.add_node("analyze_query", partial(analyze_query, llm=deps.llm))
    g.add_node("chat_answer", partial(chat_answer, list_documents=deps.list_documents))
    g.add_node("retrieve", partial(retrieve, retriever=deps.retriever, k=deps.k))
    g.add_edge(START, "analyze_query")
    g.add_conditional_edges(
        "analyze_query", route_after_analyze, {"chat": "chat_answer", "retrieve": "retrieve"}
    )
    g.add_edge("chat_answer", END)
    if last_node == "retrieve":
        g.add_edge("retrieve", END)
        return g.compile()
    g.add_node(
        "is_relevant",
        partial(is_relevant, llm=deps.llm, mode=deps.grading_mode, workers=deps.grading_workers),
    )
    g.add_edge("retrieve", "is_relevant")
    if last_node == "is_relevant":
        g.add_edge("is_relevant", END)
        return g.compile()
    g.add_node("generate_from_context", partial(generate_from_context, llm=deps.llm))
    g.add_edge("is_relevant", "generate_from_context")
    if last_node == "generate_from_context":
        g.add_edge("generate_from_context", END)
        return g.compile()
    g.add_node("is_sup", partial(is_sup, llm=deps.llm))
    g.add_node("revise_answer", partial(revise_answer, llm=deps.llm))
    g.add_node("is_use", partial(is_use, llm=deps.llm))
    g.add_edge("generate_from_context", "is_sup")
    after_is_sup = partial(
        route_after_is_sup, max_revisions=deps.max_revisions, max_llm_calls=deps.max_llm_calls
    )
    g.add_conditional_edges(
        "is_sup", after_is_sup, {"is_use": "is_use", "revise_answer": "revise_answer", "stop": END}
    )
    g.add_edge("revise_answer", "is_sup")
    g.add_edge("is_use", END)
    return g.compile()
