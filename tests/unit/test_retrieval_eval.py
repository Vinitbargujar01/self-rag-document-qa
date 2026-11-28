"""Phase 3 retrieval eval harness (D-044): hit@k and MRR@5 on the final ranked 5, MRR@10,
context size, the per-question change against the Phase 2 baseline, and the gate."""

from __future__ import annotations

import json

import pytest

from app.retrieval.naive import ChunkRecord
from eval.retrieval_eval import (
    baseline_from_phase2,
    compare,
    eval_rows,
    gate,
    summarize,
    write_rows,
)
from eval.schema import Fact, GoldenQuestion


def chunk(n: int) -> ChunkRecord:
    text = " ".join(["word"] * n)  # n words, so the fake token count is n
    return ChunkRecord(f"p{n}", "local", "c1", "d1", "r.pdf", n, text, text, ("R",), n, None, None)


FACTS = {
    f"F{n}": Fact(id=f"F{n}", file="r.pdf", page=n, evidence="evidence text") for n in range(1, 13)
}


def text_of(qid: str) -> str:
    return f"Question {qid}?"


class FixedRetriever:
    """Returns a fixed ranking per question id (pages in rank order)."""

    def __init__(self, pages_by_id: dict[str, list[int]]) -> None:
        self.pages_by_query = {text_of(k): v for k, v in pages_by_id.items()}
        self.calls: list[tuple[str, int]] = []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.calls.append((query, k))
        return [(chunk(p), 1.0 / (i + 1)) for i, p in enumerate(self.pages_by_query[query][:k])]


def q(qid: str, qtype: str, facts: list[str]) -> GoldenQuestion:
    return GoldenQuestion(id=qid, type=qtype, question=text_of(qid), expected_answer="x",
                          fact_ids=facts, should_refuse=not facts)  # fmt: skip


RANKINGS = {
    "A": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # F1 at rank 1
    "B": [2, 3, 4, 5, 6, 1, 7, 8, 9, 10],  # F1 at rank 6: a miss at 5, still counts in MRR@10
    "C": [2, 1, 3, 4, 5, 6, 7, 8, 9, 10],  # F1 at rank 2
    "U": [1, 2, 3, 4, 5],
}
QUESTIONS = [
    q("A", "answerable", ["F1"]),
    q("B", "follow_up", ["F1"]),
    q("C", "answerable", ["F1", "F12"]),  # F12 is never retrieved: not all facts
    q("U", "unanswerable", []),
]


def rows() -> list[dict]:
    return eval_rows(
        QUESTIONS,
        retriever=FixedRetriever(RANKINGS),
        owner_id="local",
        collection_id="c1",
        facts_by_id=FACTS,
        count_tokens=lambda text: len(text.split()),
    )


def by_id(items: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in items}


# ---------------------------------------------------------------- per-question rows


def test_only_questions_with_facts_are_scored() -> None:
    assert [r["id"] for r in rows()] == ["A", "B", "C"]


def test_retriever_is_asked_for_10_ranks() -> None:
    retriever = FixedRetriever(RANKINGS)
    eval_rows(QUESTIONS, retriever=retriever, owner_id="local", collection_id="c1",
              facts_by_id=FACTS, count_tokens=len)  # fmt: skip
    assert retriever.calls == [(text_of("A"), 10), (text_of("B"), 10), (text_of("C"), 10)]


def test_hit_and_mrr_at_5_read_only_the_final_5() -> None:
    b = by_id(rows())["B"]
    assert b["first_rank"] == 6
    assert b["hit_at_5"] is False
    assert b["rr_at_5"] == 0.0
    assert b["rr_at_10"] == 1 / 6


def test_hits_at_1_3_5_and_rr_for_a_rank_2_fact() -> None:
    c = by_id(rows())["C"]
    assert (c["hit_at_1"], c["hit_at_3"], c["hit_at_5"]) == (False, True, True)
    assert c["rr_at_5"] == 0.5 and c["rr_at_10"] == 0.5


def test_all_facts_at_5_needs_every_fact() -> None:
    r = by_id(rows())
    assert r["A"]["all_facts_at_5"] is True
    assert r["C"]["all_facts_at_5"] is False


def test_context_is_the_final_5_with_its_token_count() -> None:
    a = by_id(rows())["A"]
    assert a["context_chunk_ids"] == ["p1", "p2", "p3", "p4", "p5"]
    assert a["context_chunks"] == 5
    # tokens are counted on the block the generator is sent, not the bare body (step 7)
    from app.baseline import format_document

    assert a["context_tokens"] == sum(len(format_document(chunk(n)).split()) for n in range(1, 6))
    assert a["all_facts_context"] is True


# ------------------------------------------------------------------------- summary


def test_summary_overall_and_per_type() -> None:
    s = summarize(rows())
    overall = s["overall"]
    assert overall["n"] == 3 and overall["hits_at_5"] == 2
    assert overall["rr5_sum"] == 1.5
    assert overall["mrr_at_5"] == 0.5
    assert overall["mrr_at_10"] == (1 + 1 / 6 + 0.5) / 3
    assert s["by_type"]["answerable"]["hits_at_5"] == 2
    assert s["by_type"]["follow_up"]["hits_at_5"] == 0


# ---------------------------------------------------------- Phase 2 baseline rows


def test_baseline_rr_at_5_comes_from_the_stored_rank() -> None:
    stored = [
        {"id": "X", "type": "answerable", "hit_at_5": True, "reciprocal_rank": 0.2},
        {"id": "Y", "type": "follow_up", "hit_at_5": False, "reciprocal_rank": 1 / 6},
        {"id": "Z", "type": "overview", "hit_at_5": False, "reciprocal_rank": 0.0},
    ]
    base = by_id(baseline_from_phase2(stored))
    assert base["X"]["first_rank"] == 5 and base["X"]["rr_at_5"] == 0.2
    assert base["Y"]["first_rank"] == 6 and base["Y"]["rr_at_5"] == 0.0
    assert base["Y"]["rr_at_10"] == 1 / 6
    assert base["Z"]["first_rank"] is None and base["Z"]["rr_at_10"] == 0.0


def test_compare_lists_gained_lost_and_rank_changes() -> None:
    base = [
        {"id": "A", "type": "answerable", "first_rank": 3, "hit_at_5": True},
        {"id": "B", "type": "follow_up", "first_rank": 2, "hit_at_5": True},
        {"id": "C", "type": "answerable", "first_rank": None, "hit_at_5": False},
    ]
    diff = compare(rows(), base)
    assert diff["gained"] == ["C"]
    assert diff["lost"] == ["B"]
    assert diff["rank_changes"] == [("A", 3, 1), ("B", 2, 6), ("C", None, 2)]


# ---------------------------------------------------------------------------- gate


def summary_with(hits_by_type: dict[str, int], rr5_sum: float) -> dict:
    n = 75
    return {
        "overall": {"n": n, "hits_at_5": sum(hits_by_type.values()), "rr5_sum": rr5_sum,
                    "mrr_at_5": rr5_sum / n, "mrr_at_10": rr5_sum / n},
        "by_type": {t: {"hits_at_5": h} for t, h in hits_by_type.items()},
    }  # fmt: skip


BASE_TYPES = {"answerable": 47, "trap": 7, "comparison": 7, "follow_up": 4, "overview": 3}
BASE = summary_with(BASE_TYPES, 60.65)


def test_gate_fails_for_the_baseline_itself() -> None:
    verdict = gate(BASE, BASE, {"A13": False, "P10": False})
    assert verdict["passed"] is False
    assert verdict["checks"] == {"hits_at_5_min_69": False, "no_type_drops": True,
                                 "mrr_at_5_not_lower": True}  # fmt: skip


def test_gate_passes_at_69_with_no_drop() -> None:
    new = summary_with({**BASE_TYPES, "answerable": 48}, 60.65)
    verdict = gate(new, BASE, {"A13": True, "P10": False})
    assert verdict["passed"] is True
    assert verdict["fixes_still_needed_for_72"] == 3
    assert verdict["watched_hits"] == {"A13": True, "P10": False}


def test_gate_fails_when_one_type_drops_even_if_overall_rises() -> None:
    new = summary_with({**BASE_TYPES, "answerable": 49, "overview": 2}, 61.0)
    verdict = gate(new, BASE, {})
    assert verdict["passed"] is False and verdict["checks"]["no_type_drops"] is False
    assert verdict["type_drops"] == {"overview": (3, 2)}


def test_gate_fails_when_mrr_at_5_drops() -> None:
    new = summary_with({**BASE_TYPES, "answerable": 49}, 60.6)
    assert gate(new, BASE, {})["checks"]["mrr_at_5_not_lower"] is False


def test_gate_reports_the_d040_numbers() -> None:
    new = summary_with({**BASE_TYPES, "answerable": 49, "follow_up": 6}, 63.75)
    d040 = gate(new, BASE, {})["d040"]
    assert d040 == {"hit_at_5": 72 / 75, "hit_at_5_target_met": True,
                    "mrr_at_5": 0.85, "mrr_at_5_target_met": True}  # fmt: skip


# ---------------------------------------------------------------------- results file


def test_results_go_to_a_phase3_file(tmp_path) -> None:
    (tmp_path / "baseline_retrieval.jsonl").write_text("untouched\n", "utf-8")
    path = write_rows(tmp_path, "vector", rows())
    assert path == tmp_path / "phase3_vector.jsonl"
    assert [json.loads(line)["id"] for line in path.read_text("utf-8").splitlines()] == [
        "A",
        "B",
        "C",
    ]
    assert (tmp_path / "baseline_retrieval.jsonl").read_text("utf-8") == "untouched\n"


# ------------------------------------------------------------------- configurations


def test_named_configs_set_mode_and_reranker_explicitly() -> None:
    from app.config import Settings
    from eval.retrieval_eval import CONFIGS, config_settings

    assert list(CONFIGS) == [
        "vector",
        "keyword",
        "hybrid",
        "vector_rerank",
        "hybrid_rerank",
        "hybrid_rerank_ctx",
        "hybrid_expand",
        "hybrid_expand_budget",
        "hybrid_kw4_expand_budget",
    ]
    base = Settings(retrieval_mode="hybrid", reranker="cross_encoder")  # defaults ignored
    assert config_settings(base, "vector").retrieval_mode == "vector"
    assert config_settings(base, "vector").reranker == "none"
    assert config_settings(base, "keyword").retrieval_mode == "keyword"
    assert config_settings(base, "hybrid").retrieval_mode == "hybrid"
    assert config_settings(base, "hybrid").reranker == "none"


def test_build_retriever_follows_retrieval_mode() -> None:
    from app.config import Settings
    from app.retrieval.hybrid import HybridRetriever
    from eval.retrieval_eval import build_retriever

    vector, keyword = FixedRetriever({}), FixedRetriever({})
    assert build_retriever(Settings(retrieval_mode="vector"), vector, keyword) is vector
    assert build_retriever(Settings(retrieval_mode="keyword"), vector, keyword) is keyword
    hybrid = build_retriever(Settings(retrieval_mode="hybrid", rrf_k=30), vector, keyword)
    assert isinstance(hybrid, HybridRetriever)
    assert (hybrid.vector, hybrid.keyword) == (vector, keyword)
    assert (hybrid.candidates, hybrid.rrf_k) == (25, 30)
    kw4 = build_retriever(Settings(retrieval_mode="hybrid", fts_candidates=4), vector, keyword)
    assert (kw4.candidates, kw4.keyword_candidates) == (25, 4)


# --------------------------------------------------------------- step 5: reranker


def test_rerank_configs_use_the_cross_encoder() -> None:
    from app.config import Settings
    from eval.retrieval_eval import CONFIGS, config_settings

    assert {"vector_rerank", "hybrid_rerank"} <= set(CONFIGS)
    v = config_settings(Settings(), "vector_rerank")
    h = config_settings(Settings(), "hybrid_rerank")
    assert (v.retrieval_mode, v.reranker) == ("vector", "cross_encoder")
    assert (h.retrieval_mode, h.reranker) == ("hybrid", "cross_encoder")


def test_build_retriever_wraps_the_base_in_the_reranker() -> None:
    from app.config import Settings
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.rerank import RerankingRetriever
    from eval.retrieval_eval import build_retriever

    vector, keyword, scorer = FixedRetriever({}), FixedRetriever({}), object()
    s = Settings(retrieval_mode="vector", reranker="cross_encoder")
    r = build_retriever(s, vector, keyword, scorer)
    assert isinstance(r, RerankingRetriever)
    assert (r.base, r.scorer, r.candidates) == (vector, scorer, 25)
    h = build_retriever(s.model_copy(update={"retrieval_mode": "hybrid"}), vector, keyword, scorer)
    assert isinstance(h.base, HybridRetriever)
    with pytest.raises(ValueError, match="scorer"):
        build_retriever(s, vector, keyword)
    assert (
        build_retriever(Settings(retrieval_mode="vector", reranker="none"), vector, keyword, scorer)
        is vector
    )


def test_rows_record_seconds_per_question() -> None:
    ticks = iter([0.0, 0.5, 1.0, 1.25, 2.0, 4.0])  # start/end per question
    out = eval_rows(QUESTIONS, retriever=FixedRetriever(RANKINGS), owner_id="local",
                    collection_id="c1", facts_by_id=FACTS, count_tokens=len,
                    clock=lambda: next(ticks))  # fmt: skip
    assert [r["seconds"] for r in out] == [0.5, 0.25, 2.0]
    overall = summarize(out)["overall"]
    assert overall["seconds_p50"] == 0.5
    assert overall["seconds_p95"] == pytest.approx(1.85)  # sorted 0.25, 0.5, 2.0; linear


def test_compare_lists_rank_drops_of_baseline_hits() -> None:
    base = [
        {"id": "A", "type": "answerable", "first_rank": 1, "hit_at_5": True},
        {"id": "B", "type": "follow_up", "first_rank": 1, "hit_at_5": True},
        {"id": "C", "type": "answerable", "first_rank": 4, "hit_at_5": True},
    ]
    # now: A rank 1 (same), B rank 6 (lost), C rank 2 (better)
    assert compare(rows(), base)["rank_drops"] == [("B", 1, 6)]


def test_hybrid_rerank_ctx_scores_embed_text() -> None:
    from app.config import Settings
    from eval.retrieval_eval import CONFIGS, build_retriever, config_settings

    assert "hybrid_rerank_ctx" in CONFIGS
    s = config_settings(Settings(), "hybrid_rerank_ctx")
    assert (s.retrieval_mode, s.reranker, s.reranker_text) == (
        "hybrid",
        "cross_encoder",
        "embed_text",
    )
    r = build_retriever(s, FixedRetriever({}), FixedRetriever({}), object())
    assert r.text_field == "embed_text"
    for name in ("vector_rerank", "hybrid_rerank"):
        assert config_settings(Settings(), name).reranker_text == "text"


# ---------------------------------------------------------- step 6: neighbor expansion


def test_hits_are_read_before_expansion_and_facts_on_the_context() -> None:
    def add_page_12(final5):
        return [*final5, chunk(12)]

    out = by_id(
        eval_rows(
            QUESTIONS,
            retriever=FixedRetriever(RANKINGS),
            owner_id="local",
            collection_id="c1",
            facts_by_id=FACTS,
            count_tokens=lambda t: 1,
            build_context=add_page_12,
        )  # fmt: skip
    )
    c = out["C"]  # facts F1 (rank 2) and F12 (never retrieved)
    assert c["hit_at_5"] is True and c["rr_at_5"] == 0.5  # unchanged by the context
    assert c["all_facts_at_5"] is False
    assert c["all_facts_context"] is True  # F12 arrived with the context
    assert c["context_chunks"] == 6 and c["context_tokens"] == 6


def test_hybrid_expand_config() -> None:
    from app.config import Settings
    from eval.retrieval_eval import config_settings

    s = config_settings(Settings(), "hybrid_expand")
    assert (s.retrieval_mode, s.reranker, s.neighbor_expansion, s.neighbor_window) == (
        "hybrid",
        "none",
        True,
        1,
    )
    assert config_settings(Settings(), "hybrid").neighbor_expansion is False


# --------------------------------------------- Phase 4 step 0a: keyword pool (D-047)


def test_kw4_config_is_hybrid_expand_budget_with_a_keyword_pool_of_4() -> None:
    from app.config import Settings
    from eval.retrieval_eval import config_settings

    s = config_settings(Settings(), "hybrid_kw4_expand_budget")
    assert (s.retrieval_mode, s.reranker, s.neighbor_expansion, s.context_budget) == (
        "hybrid",
        "none",
        True,
        True,
    )
    assert (s.hybrid_candidates, s.fts_candidates) == (25, 4)


def test_other_configs_keep_a_keyword_pool_of_25_whatever_the_default() -> None:
    from app.config import Settings
    from eval.retrieval_eval import CONFIGS, config_settings

    base = Settings(fts_candidates=4)
    for name in CONFIGS:
        if name != "hybrid_kw4_expand_budget":
            assert config_settings(base, name).fts_candidates == 25, name


PROBE_FACTS = {
    "F1": Fact(id="F1", file="r.pdf", page=1, evidence="evidence text"),
    "F7": Fact(id="F7", file="r.pdf", page=7, evidence="evidence text"),
}


def test_probe_rows_give_the_first_rank_per_retriever_within_25() -> None:
    from eval.retrieval_eval import PROBE_DEPTH, Probe, probe_rows

    assert PROBE_DEPTH == 25
    probes = [
        Probe(id="X1", question=text_of("X1"), fact_id="F1"),
        Probe(id="X2", question=text_of("X2"), fact_id="F7"),
    ]
    a = FixedRetriever({"X1": [1, 2], "X2": [2, 3]})  # X2: F7 never found
    b = FixedRetriever({"X1": [3, 4, 5, 6, 7, 8, 1], "X2": [7]})  # X1 at 7, X2 at 1
    out = probe_rows(probes, {"a": a, "b": b}, PROBE_FACTS, owner_id="local", collection_id="c1")
    assert a.calls == [(text_of("X1"), 25), (text_of("X2"), 25)]
    assert [(r["id"], r["fact_id"], r["ranks"]) for r in out] == [
        ("X1", "F1", {"a": 1, "b": 7}),
        ("X2", "F7", {"a": None, "b": 1}),
    ]


def test_probe_report_compares_the_phase3_columns_with_the_kw4_config() -> None:
    from eval.retrieval_eval import CONFIGS, PROBE_CONFIGS

    assert PROBE_CONFIGS == ("keyword", "vector", "hybrid", "hybrid_kw4_expand_budget")
    assert set(PROBE_CONFIGS) <= set(CONFIGS)


def test_probe_report_counts_the_top_5_per_retriever() -> None:
    from eval.retrieval_eval import format_probe_report, probe_top5

    out = [
        {"id": "X1", "question": "q1?", "fact_id": "F1", "ranks": {"a": 1, "b": 7}},
        {"id": "X2", "question": "q2?", "fact_id": "F7", "ranks": {"a": None, "b": 5}},
    ]
    assert probe_top5(out) == {"a": 1, "b": 1}
    report = format_probe_report(out)
    assert "X1" in report and "q2?" in report and " - " in report
    assert "top 5: a 1/2  b 1/2" in report


def test_the_probe_file_has_12_probes_with_known_facts() -> None:
    from app.config import Settings
    from eval.retrieval_eval import load_probes
    from eval.schema import load_facts, load_golden

    s = Settings()
    probes = load_probes(s.corpus_dir.parent / "paraphrase_probes.jsonl")
    facts = {f.id for f in load_facts(s.corpus_dir / "facts.json")}
    assert len(probes) == 12 and len({p.id for p in probes}) == 12
    assert {p.fact_id for p in probes} <= facts
    golden_ids = {g.id for g in load_golden(s.golden_path)}
    assert not {p.id for p in probes} & golden_ids  # probe ids never clash with golden ids


# ------------------------------------------------------------ step 8: --config all


def test_comparison_table_has_one_row_per_config_with_the_gate() -> None:
    from eval.retrieval_eval import format_table

    s = summarize(rows())
    base = summarize(rows())
    verdict = gate(s, base, {})
    table = format_table([("vector", s, verdict), ("hybrid", s, {**verdict, "passed": True})])
    lines = table.split("\n\n")[0].splitlines()  # the main section, one row per config
    vector_rows = [line for line in lines if line.startswith("vector ")]
    hybrid_rows = [line for line in lines if line.startswith("hybrid ")]
    assert len(vector_rows) == 1 and len(hybrid_rows) == 1
    vector_row, hybrid_row = vector_rows[0], hybrid_rows[0]
    assert "2/3" in vector_row and "0.5000" in vector_row and vector_row.rstrip().endswith("FAIL")
    assert hybrid_row.rstrip().endswith("PASS")
    assert "all-facts in context by type" in table


def test_build_retriever_lives_in_app_retrieval() -> None:  # D-051: before Phase 6
    from app.retrieval.build import build_retriever as app_build
    from eval.retrieval_eval import build_retriever as eval_build

    assert app_build is eval_build  # one function; eval keeps its import for old scripts
    assert app_build.__module__ == "app.retrieval.build"
