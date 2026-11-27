"""The Self-RAG graph, compiled once per set of dependencies (SPEC.md:63).

Stage 4.1: START -> analyze_query -> (chat_answer | retrieve) -> END. Later stages add
grading, generation and the checks after retrieve.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.baseline import Retriever
from app.graph.nodes import ListDocuments, analyze_query, chat_answer, retrieve
from app.graph.routing import route_after_analyze
from app.graph.state import GraphState
from app.llm import LLMClient


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMClient
    retriever: Retriever
    list_documents: ListDocuments
    k: int  # chunks kept per search (settings.rerank_keep)


def build_graph(deps: GraphDeps) -> CompiledStateGraph:
    g = StateGraph(GraphState)
    g.add_node("analyze_query", partial(analyze_query, llm=deps.llm))
    g.add_node("chat_answer", partial(chat_answer, list_documents=deps.list_documents))
    g.add_node("retrieve", partial(retrieve, retriever=deps.retriever, k=deps.k))
    g.add_edge(START, "analyze_query")
    g.add_conditional_edges(
        "analyze_query", route_after_analyze, {"chat": "chat_answer", "retrieve": "retrieve"}
    )
    g.add_edge("chat_answer", END)
    g.add_edge("retrieve", END)
    return g.compile()
