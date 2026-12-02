"""The Self-RAG graph, compiled once per set of dependencies (SPEC.md:63).

Full graph (stage 4.8, D-060): START -> analyze_query -> chat_answer -> END, or
[split_comparison ->] retrieve -> is_relevant -> (generate_from_context | rewrite_question |
fallback); generate_from_context -> is_sup -> (is_use | revise_answer -> is_sup |
rewrite_question | fallback); is_use -> (END | rewrite_question | fallback);
rewrite_question -> retrieve; fallback -> END (SPEC.md:40).

`last_node` builds an earlier stage's graph for its finished demo script: "retrieve" is 4.1
(no IsREL call, D-052), "is_relevant" is 4.2 (no generation), "generate_from_context" is 4.3
(no checks). Those graphs send comparison questions straight to retrieve, as they ran.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.baseline import Retriever
from app.graph.nodes import (
    CondenseOnError,
    GeneratePrompt,
    GradingMode,
    IsrelPrompt,
    IssupPrompt,
    ListDocuments,
    analyze_query,
    chat_answer,
    fallback,
    generate_from_context,
    is_relevant,
    is_sup,
    is_use,
    retrieve,
    revise_answer,
    rewrite_question,
    split_comparison,
)
from app.graph.routing import (
    route_after_analyze,
    route_after_is_relevant,
    route_after_is_sup,
    route_after_is_use,
)
from app.graph.state import GraphState, TraceEntry, policy_from_state
from app.llm import DeadlineReachedError, LLMClient, call_policy
from app.retrieval.context import ContextBuilder
from app.retrieval.overview import OverviewPaths


def pass_calls(grading_mode: str, k: int) -> int:
    """Room a rewrite pass needs (D-062 review fix): per_chunk IsREL makes one call per chunk,
    and a rewrite pass always runs one lookup search of k chunks."""
    return 3 + (1 if grading_mode == "batched" else k)


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMClient
    retriever: Retriever
    list_documents: ListDocuments
    k: int  # chunks kept per search (settings.rerank_keep)
    grading_mode: GradingMode = "batched"  # settings.grading_mode (D-001)
    grading_workers: int = 2  # settings.max_llm_concurrency (rule 12)
    isrel_prompt: IsrelPrompt = 1  # closed stages ran v1; new runs pass settings.isrel_prompt
    generate_prompt: GeneratePrompt = 1  # same rule; new runs pass settings.generate_prompt
    issup_prompt: IssupPrompt = 1  # same rule; new runs pass settings.issup_prompt (D-063)
    max_revisions: int = 2  # settings.max_revisions, global per question (D-002)
    max_rewrites: int = 2  # settings.max_rewrites, one shared cap (SPEC.md:40)
    max_llm_calls: int = 20  # settings.max_llm_calls_per_question (rule 13)
    overview: OverviewPaths | None = None  # stored summaries (4.8); None = lookup search
    comparison_k: int = 3  # settings.comparison_k
    max_comparison_targets: int = 4  # settings.max_comparison_targets
    # D-064: runners and demos keep "raise" (D-043); only the chat service passes "continue"
    condense_on_error: CondenseOnError = "raise"
    condense_max_chars: int = 500  # settings.condense_max_chars
    # D-046/D-051: neighbor expansion + context budget on the relevant chunks; None = the
    # relevant chunks as graded (closed runners and older tests); the app wires the builder
    context: ContextBuilder | None = None
    # D-075: the clock the question's time limit is read from; the chat service sets the deadline
    clock: Callable[[], float] = time.monotonic


def build_graph(
    deps: GraphDeps,
    last_node: Literal["retrieve", "is_relevant", "generate_from_context", "is_use"] = "is_use",
) -> CompiledStateGraph:
    full = last_node == "is_use"
    g = StateGraph(GraphState)

    def add_node(name: str, fn) -> None:
        """Every node runs under the question's call policy (D-076). The policy is set and
        reset inside this one call on this thread (a context variable set in the streaming
        generator would be gone on the next step). A node whose model call is refused because
        time ran out returns no update: the routers already send a timed-out question to the
        fallback, which shows what was verified or says it took too long."""

        def run(state: GraphState) -> dict:
            start = time.perf_counter()
            with call_policy(policy_from_state(state, deps.clock)) as tally:
                try:
                    return fn(state)
                except DeadlineReachedError:
                    # The step was stopped by the time limit. What it had already sent still
                    # counts, and the trace says where time ran out (D-076).
                    entry = TraceEntry(
                        node=name, decision="time_up", duration_ms=round(
                            (time.perf_counter() - start) * 1000, 1),
                        reason="the question's time limit was reached during this step",
                        tokens=0, cost=0.0, cached=False, waited_s=0.0,
                    )  # fmt: skip
                    return {
                        "llm_calls": state.get("llm_calls", 0) + tally.count,
                        "trace": [entry],
                    }

        g.add_node(name, run)

    add_node(
        "analyze_query",
        partial(
            analyze_query,
            llm=deps.llm,
            on_condense_error=deps.condense_on_error,
            max_chars=deps.condense_max_chars,
        ),  # fmt: skip
    )
    add_node("chat_answer", partial(chat_answer, list_documents=deps.list_documents))
    add_node(
        "retrieve",
        partial(
            retrieve,
            retriever=deps.retriever,
            k=deps.k,
            overview=deps.overview if full else None,
            comparison_k=deps.comparison_k,
        ),
    )
    g.add_edge(START, "analyze_query")
    after_analyze = {"chat": "chat_answer", "retrieve": "retrieve", "split": "retrieve"}
    if full:
        add_node(
            "split_comparison",
            partial(split_comparison, llm=deps.llm, max_targets=deps.max_comparison_targets),
        )
        g.add_edge("split_comparison", "retrieve")
        after_analyze["split"] = "split_comparison"
    g.add_conditional_edges("analyze_query", route_after_analyze, after_analyze)
    g.add_edge("chat_answer", END)
    if last_node == "retrieve":
        g.add_edge("retrieve", END)
        return g.compile()
    add_node(
        "is_relevant",
        partial(
            is_relevant,
            llm=deps.llm,
            mode=deps.grading_mode,
            workers=deps.grading_workers,
            prompt=deps.isrel_prompt,
            context=deps.context,
        ),
    )
    g.add_edge("retrieve", "is_relevant")
    if last_node == "is_relevant":
        g.add_edge("is_relevant", END)
        return g.compile()
    add_node(
        "generate_from_context",
        partial(generate_from_context, llm=deps.llm, prompt=deps.generate_prompt),
    )
    if last_node == "generate_from_context":
        g.add_edge("is_relevant", "generate_from_context")
        g.add_edge("generate_from_context", END)
        return g.compile()
    caps = {
        "max_rewrites": deps.max_rewrites,
        "max_llm_calls": deps.max_llm_calls,
        "room": pass_calls(deps.grading_mode, deps.k),
        "now": deps.clock,
    }
    add_node("is_sup", partial(is_sup, llm=deps.llm, prompt=deps.issup_prompt))
    add_node("revise_answer", partial(revise_answer, llm=deps.llm))
    add_node("is_use", partial(is_use, llm=deps.llm))
    add_node("rewrite_question", partial(rewrite_question, llm=deps.llm))
    add_node("fallback", partial(fallback, max_revisions=deps.max_revisions, now=deps.clock))
    g.add_conditional_edges(
        "is_relevant",
        partial(route_after_is_relevant, **caps),
        {"generate": "generate_from_context", "rewrite": "rewrite_question",
         "fallback": "fallback"},
    )  # fmt: skip
    g.add_edge("generate_from_context", "is_sup")
    g.add_conditional_edges(
        "is_sup",
        partial(route_after_is_sup, max_revisions=deps.max_revisions, **caps),
        {"is_use": "is_use", "revise_answer": "revise_answer",
         "rewrite": "rewrite_question", "fallback": "fallback"},
    )  # fmt: skip
    g.add_edge("revise_answer", "is_sup")
    g.add_conditional_edges(
        "is_use",
        partial(route_after_is_use, **caps),
        {"end": END, "rewrite": "rewrite_question", "fallback": "fallback"},
    )
    g.add_edge("rewrite_question", "retrieve")
    g.add_edge("fallback", END)
    return g.compile()
