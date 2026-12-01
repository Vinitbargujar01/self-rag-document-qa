"""Phase 7 (D-069): arms, the answer, judge and retrieval stages, scoring and the hand check.
Fake LLM and fake retrievers: no network, no model."""

from __future__ import annotations

import dataclasses

from app.config import get_settings
from app.retrieval.naive import ChunkRecord
from eval.phase7 import ARMS, SUBSET_IDS, arm_config, arm_deps, arm_questions
from eval.schema import load_golden

SETTINGS = get_settings()
GOLDEN = load_golden(SETTINGS.golden_path)


def rec(i: int, doc: str = "d1") -> ChunkRecord:
    return ChunkRecord(f"{doc}-{i}", "u1", "c1", doc, f"{doc}.txt", i, f"text {i}", f"text {i}",
                       ("S",), None, i, i)  # fmt: skip


class Fixed:
    def __init__(self, ids=("d1-1",)) -> None:
        self.ids = ids

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        return [(rec(int(i.split("-")[1])), 1.0) for i in self.ids][:k]


def deps_for(name: str, records=None):
    return arm_deps(
        ARMS[name], SETTINGS, llm=object(), vector=Fixed(), keyword=Fixed(),
        records=records or [rec(i) for i in range(4)], list_documents=lambda o, c: [],
        overview=None, count_tokens=lambda text: 10,
    )  # fmt: skip


# ------------------------------------------------------------------------- Task 2: arms


def test_five_arms_match_the_table() -> None:
    table = {
        "selfrag_vector": ("vector", False, 2, 2, False),
        "selfrag_full": ("hybrid", True, 2, 2, False),
        "abl_no_context": ("hybrid", False, 2, 2, True),
        "abl_no_revision": ("hybrid", True, 0, 2, True),
        "abl_no_rewrite": ("hybrid", True, 2, 0, True),
    }
    assert {
        n: (a.retrieval_mode, a.context, a.max_revisions, a.max_rewrites, a.subset)
        for n, a in ARMS.items()
    } == table


def test_subset_is_30_holdout_plus_demo() -> None:
    assert len(SUBSET_IDS) == len(set(SUBSET_IDS)) == 30
    order = [q.id for q in GOLDEN]
    assert list(SUBSET_IDS) == [i for i in order if i in SUBSET_IDS]  # golden order
    assert {"F05", "F06", "F07", "A22", "T07"} <= set(SUBSET_IDS)
    assert len(arm_questions(ARMS["abl_no_context"], GOLDEN)) == 30
    assert len(arm_questions(ARMS["selfrag_full"], GOLDEN)) == 83


def test_vector_arm_has_vector_retrieval_and_no_context() -> None:
    config = arm_config(deps_for("selfrag_vector"))
    assert config == {"retriever": "Fixed", "context": False, "max_revisions": 2,
                      "max_rewrites": 2}  # fmt: skip


def test_full_arm_context_adds_neighbors() -> None:
    deps = deps_for("selfrag_full")
    assert arm_config(deps)["retriever"] == "HybridRetriever" and deps.context is not None
    built = deps.context("u1", "c1", [rec(2)])
    assert [c.chunk_id for c in built] == ["d1-1", "d1-2", "d1-3"]


def test_each_ablation_changes_one_setting() -> None:
    full = arm_config(deps_for("selfrag_full"))
    for name in ("abl_no_context", "abl_no_revision", "abl_no_rewrite"):
        config = arm_config(deps_for(name))
        assert sum(config[k] != full[k] for k in full) == 1, name


# ------------------------------------------------------------- Task 3: the answer stage

from app.chat import lookup_from_records  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.nodes import CondenseDecision, DraftStatement, ResolvedSource  # noqa: E402
from eval.baseline_run import read_rows  # noqa: E402
from eval.phase7 import citation_rows, pass_union, run_arm_answers, timing  # noqa: E402
from eval.schema import Turn  # noqa: E402
from tests.conftest import FakeAnswerBackend  # noqa: E402
from tests.unit.graph.test_graph import DocList, scripted  # noqa: E402

RECORDS = [rec(i) for i in range(4)]
Q1 = GOLDEN[0].model_copy(update={"id": "Q1", "history": []})
FQ = GOLDEN[0].model_copy(update={
    "id": "FQ", "type": "follow_up", "question": "And that?",
    "history": [Turn(role="user", content="q"), Turn(role="assistant", content="a")],
})  # fmt: skip


def responder():
    inner = scripted()

    def respond(schema, messages):
        if schema is CondenseDecision:
            return CondenseDecision(standalone_question="What about that thing?", reason="r")
        return inner(schema, messages)

    return respond


def setup(answer_llm, backend=None, max_llm_calls=20):
    llm, backend = answer_llm(backend or FakeAnswerBackend(respond=responder()),
                              llm_cache_enabled=False)  # fmt: skip
    deps = deps_for("selfrag_full")
    deps = dataclasses.replace(deps, llm=llm, retriever=Fixed(("d1-1", "d1-2")),
                               list_documents=DocList(), max_llm_calls=max_llm_calls)  # fmt: skip
    return llm, backend, build_graph(deps)


def answers(answer_llm, tmp_path, questions, **kw):
    llm, backend, graph = setup(answer_llm, kw.pop("backend", None))
    report = run_arm_answers(
        questions, arm=ARMS["selfrag_full"], graph=graph, llm=llm,
        lookup=lookup_from_records(RECORDS), owner_id="u1", collection_id="c1",
        results_dir=tmp_path, max_requests=kw.pop("max_requests", 100), max_llm_calls=20,
        dry_run=kw.pop("dry_run", False),
    )  # fmt: skip
    return report, read_rows(tmp_path / "selfrag_full" / "answers.jsonl"), llm, backend


def test_rows_carry_scoring_fields(answer_llm, tmp_path) -> None:
    report, [row], _, _ = answers(answer_llm, tmp_path, [Q1])
    assert report.done == ["Q1"]
    keys = ("id", "type", "question", "standalone_question", "answer", "answer_kind",
            "confidence", "not_found", "should_refuse", "llm_calls", "cached", "path",
            "trace", "cost", "citations", "latency_ms", "waited_s", "processing_ms")  # fmt: skip
    assert [k for k in keys if k not in row] == []
    assert row["answer_kind"] == "verified" and row["not_found"] is False
    assert row["citations"] and all(c["in_context"] and c["quote_found"] for c in row["citations"])


def test_followups_start_with_condense_and_store_the_standalone_question(
    answer_llm, tmp_path
) -> None:
    _, [row], _, backend = answers(answer_llm, tmp_path, [FQ])
    assert backend.calls[0][0] == "CondenseDecision"
    assert row["standalone_question"] == "What about that thing?" and row["history_turns"] == 2


def test_citations_are_checked_against_chunk_text() -> None:
    good = ResolvedSource("C1", "d1-1", "text 1", "[d1.txt]")
    bad = ResolvedSource("C1", "d1-1", "words the chunk never had", "[d1.txt]")
    missing = ResolvedSource("C2", "gone", "text 9", "[x]")
    rows = citation_rows([DraftStatement("A.", [good, bad, missing])],
                         lookup_from_records(RECORDS), "u1", {"d1-1"})  # fmt: skip
    assert [(c["quote_found"], c["in_context"]) for c in rows] == [
        (True, True),
        (False, True),
        (False, False),
    ]


def test_in_context_uses_the_union_of_passes() -> None:
    states = [{"relevant_docs": [rec(1)]}, {"relevant_docs": []}, {"relevant_docs": [rec(2)]}]
    assert pass_union(states) == {"d1-1", "d1-2"}


def test_summary_citations_resolve() -> None:
    summary = ChunkRecord("sum:d1:0", "u1", "c1", "d1", "d1.txt", 0, "A log of events.",
                          "A log of events.", (), None, None, None)  # fmt: skip
    rows = citation_rows([DraftStatement("A.", [ResolvedSource("C1", "sum:d1:0", "log of",
                                                               "[d1.txt]")])],
                         lookup_from_records([summary]), "u1", {"sum:d1:0"})  # fmt: skip
    assert rows[0]["quote_found"] and rows[0]["in_context"]


def test_processing_time_excludes_waits() -> None:
    trace = [{"waited_s": 1.5}, {"waited_s": 0}, {"waited_s": None}, {}]
    assert timing(4000.0, trace) == {"latency_ms": 4000.0, "waited_s": 1.5,
                                     "processing_ms": 2500.0}  # fmt: skip


def test_resume_skips_done_ids_and_the_cap_is_never_passed(answer_llm, tmp_path) -> None:
    q2 = Q1.model_copy(update={"id": "Q2", "question": Q1.question + " again"})
    report, rows, llm, _ = answers(answer_llm, tmp_path, [Q1, q2], max_requests=24)
    assert report.done == ["Q1"] and report.stopped == "cap"  # 5 sent + 20 reserved > 24
    assert llm.requests_sent <= 24
    report2, rows2, _, _ = answers(answer_llm, tmp_path, [Q1, q2], max_requests=100)
    assert report2.already_done == ["Q1"] and report2.done == ["Q2"]
    assert [r["id"] for r in rows2] == ["Q1", "Q2"]


def test_failures_go_to_one_shared_ledger(answer_llm, tmp_path) -> None:
    backend = FakeAnswerBackend(respond=responder(), fail_calls={1})
    report, rows, _, _ = answers(answer_llm, tmp_path, [Q1], backend=backend)
    assert report.failed == ["Q1"] and rows == []
    assert (tmp_path / "failures.jsonl").exists()
    assert not (tmp_path / "selfrag_full" / "baseline_failures.jsonl").exists()


def test_dry_run_sends_nothing(answer_llm, tmp_path) -> None:
    report, rows, llm, backend = answers(answer_llm, tmp_path, [Q1, FQ], dry_run=True)
    assert backend.calls == [] and rows == [] and llm.requests_sent == 0
    assert report.would_send == 2 * 20  # each: 1 known call + 19 reserved


# ------------------------------------------------------ Task 4: judge and retrieval stages

from eval.baseline_run import ANSWERS_FILE, JUDGED_FILE, RETRIEVAL_FILE  # noqa: E402
from eval.phase7 import run_arm_judge, run_arm_retrieval  # noqa: E402


def test_judge_uses_the_arm_folder_and_judge_1(answer_llm, tmp_path) -> None:
    answers(answer_llm, tmp_path, [Q1])
    llm, backend = answer_llm(FakeAnswerBackend(), llm_cache_enabled=False)
    report = run_arm_judge([Q1], arm=ARMS["selfrag_full"], llm=llm, results_dir=tmp_path,
                           max_requests=5)  # fmt: skip
    [row] = read_rows(tmp_path / "selfrag_full" / "judged.jsonl")
    assert report.done == ["Q1"] and row["prompt_version"] == "judge-1"
    assert backend.calls[0][0] == "JudgeVerdict" and row["self_judged"] is True


def test_baseline_file_names_unchanged() -> None:
    assert (ANSWERS_FILE, JUDGED_FILE, RETRIEVAL_FILE) == (
        "baseline_answers.jsonl", "baseline_judged.jsonl", "baseline_retrieval.jsonl"
    )  # fmt: skip


def test_followup_retrieval_uses_the_standalone_question(tmp_path) -> None:
    class Recording(Fixed):
        def __init__(self):
            super().__init__(("d1-1",))
            self.queries = []

        def search(self, owner_id, collection_id, query, k, doc_ids=None):
            self.queries.append(query)
            return super().search(owner_id, collection_id, query, k, doc_ids)

    q = FQ.model_copy(update={"fact_ids": [GOLDEN[0].fact_ids[0]]})
    rows = [{"id": "FQ", "standalone_question": "What about that thing?"}]
    retriever = Recording()
    from eval.schema import load_facts

    facts = {f.id: f for f in load_facts(SETTINGS.corpus_dir / "facts.json")}
    out = run_arm_retrieval([q], rows, arm=ARMS["selfrag_full"], retriever=retriever,
                            owner_id="u1", collection_id="c1", facts_by_id=facts,
                            results_dir=tmp_path)  # fmt: skip
    assert retriever.queries[0] == "What about that thing?"  # [1]: the D-037 diagnostic
    assert out[0]["retrieval_query"] == "What about that thing?"
    assert (tmp_path / "selfrag_full" / "retrieval.jsonl").exists()


# ------------------------------------------------------------ Task 5: scoring and report

import json  # noqa: E402

import pytest  # noqa: E402

from eval.phase7 import compare, delta_label, score_arm, targets_table  # noqa: E402

RESULTS = SETTINGS.golden_path.parent / "results"


def arow(qid, qtype="answerable", not_found=False, should_refuse=False, cached=0, **kw):
    return {"id": qid, "type": qtype, "not_found": not_found, "should_refuse": should_refuse,
            "citations": [{"in_context": True, "quote_found": True}], "latency_ms": 5000.0,
            "processing_ms": 4000.0, "waited_s": 1.0, "cached": cached, "llm_calls": 5,
            "cost": 0.001, "confidence": "medium", "trace": [], **kw}  # fmt: skip


def jrow(qid, verdict="correct", qtype="answerable"):
    refuse = qtype == "unanswerable"  # as run_judge writes it (copied from the answer row)
    return {"id": qid, "type": qtype, "verdict": verdict, "premise_rejected": None,
            "not_found": refuse, "should_refuse": refuse}  # fmt: skip


def test_score_arm_on_a_tiny_fixture() -> None:
    answers = [arow("A1"), arow("A2", cached=3), arow("U1", "unanswerable", True, True)]
    judged = [jrow("A1"), jrow("A2", "incorrect"), jrow("U1", "correct", "unanswerable")]
    retrieval = [{"id": "A1", "hit_at_5": True, "reciprocal_rank": 1.0},
                 {"id": "A2", "hit_at_5": False, "reciprocal_rank": 0.0}]  # fmt: skip
    s = score_arm(answers, judged, retrieval)
    assert s["overall"]["passed"] == 2 and s["overall"]["n"] == 3
    assert s["overall"]["hit_at_5"] == 0.5
    assert s["llm_calls"] == {"median": 5, "max": 5}
    assert s["processing_latency"]["used"] == 2  # A2 had cached calls: left out
    assert s["confidence_accuracy"]["medium"] == {"passed": 2, "n": 3}


def test_missing_rows_are_not_refusals() -> None:
    answers = [arow("A1")]
    s = score_arm(answers, [], [])
    assert s["refusal"]["false_refusals"] == 0
    assert s["missing"]["judged"] == ["A1"] and s["overall"]["judged"] == 0


def test_latency_uses_processing_time_of_uncached_rows() -> None:
    answers = [arow("A1", processing_ms=1000.0), arow("A2", processing_ms=3000.0),
               arow("A3", processing_ms=99_000.0, cached=2)]  # fmt: skip
    s = score_arm(answers, [jrow("A1"), jrow("A2"), jrow("A3")], [])
    assert s["processing_latency"]["p95"] <= 3000.0 and s["waited_s"]["total"] == 3.0


def test_targets_table_has_every_d040_target() -> None:
    s = score_arm([arow("A1")], [jrow("A1")], [{"id": "A1", "hit_at_5": True,
                                                "reciprocal_rank": 1.0}])  # fmt: skip
    rows = targets_table(s, agreement=0.9)
    names = [r["metric"] for r in rows]
    for metric in ("hit@5", "MRR", "follow-up hit@5", "pass overall", "pass answerable",
                   "should-refuse refused", "false refusals", "citation validity",
                   "latency p95 (s)", "LLM calls median", "judge agreement"):  # fmt: skip
        assert metric in names, metric
    agreement = next(r for r in rows if r["metric"] == "judge agreement")
    assert agreement["met"] is True and agreement["target"] == ">= 0.85"


def test_small_deltas_are_marked_within_noise() -> None:
    assert delta_label(20, 22) == "within noise (+2)"
    assert delta_label(20, 17) == "-3"
    table = compare({"selfrag_full": {"overall": {"passed": 20, "n": 30}},
                     "abl_no_context": {"overall": {"passed": 19, "n": 30}}})  # fmt: skip
    assert "19/30" in table and "within noise" in table


def test_naive_rescore_equals_the_stored_baseline_scores() -> None:
    files = [RESULTS / n for n in ("baseline_answers.jsonl", "baseline_judged.jsonl",
                                   "baseline_retrieval.jsonl", "baseline_scores.json")]  # fmt: skip
    if not all(f.exists() for f in files):
        pytest.skip("the stored Phase 2 results are git-ignored and absent here")
    rows = [read_rows(f) for f in files[:3]]
    stored = json.loads(files[3].read_text("utf-8"))
    s = score_arm(*rows)
    assert {k: s[k] for k in stored} == stored


def test_collect_scores_reads_arm_folders_and_adds_the_30_subset(tmp_path) -> None:
    from eval.phase7 import collect_scores

    arm = tmp_path / "selfrag_full"
    arm.mkdir()
    ids = [SUBSET_IDS[0], "ZZ1"]
    (arm / "answers.jsonl").write_text("".join(json.dumps(arow(i)) + "\n" for i in ids))
    (arm / "judged.jsonl").write_text("".join(json.dumps(jrow(i)) + "\n" for i in ids))
    scores = collect_scores(tmp_path, baseline_dir=tmp_path / "none")
    assert set(scores) == {"selfrag_full", "selfrag_full@30"}
    assert scores["selfrag_full"]["overall"]["n"] == 2
    assert scores["selfrag_full@30"]["overall"]["n"] == 1


# ------------------------------------------------------------------- Task 6: hand check

from eval.phase7 import TYPES, agreement, handcheck_sample, read_filled, write_blind  # noqa: E402


def test_sample_is_stratified_and_repeatable() -> None:
    rows = [arow(q.id, q.type) for q in GOLDEN]
    first = handcheck_sample(rows)
    assert first == handcheck_sample(rows) and len(first) == len(set(first)) == 20
    types = {r["id"]: r["type"] for r in rows}
    assert {types[i] for i in first} == set(TYPES)  # every type is in the sample
    assert handcheck_sample(rows, seed=1) != first


def test_blind_file_hides_the_judge(tmp_path) -> None:
    rows = [arow(GOLDEN[0].id, answer="The answer.")]
    path = tmp_path / "blind.md"
    write_blind(path, [GOLDEN[0].id], rows, GOLDEN)
    text = path.read_text("utf-8")
    assert GOLDEN[0].question in text and GOLDEN[0].expected_answer in text
    assert "The answer." in text and "verdict:" in text
    assert "correct" not in text.replace("correct / partial / incorrect", "")


def test_agreement_counts_matching_verdicts(tmp_path) -> None:
    path = tmp_path / "blind.md"
    write_blind(path, ["A1", "A2"], [arow("A1", answer="x"), arow("A2", answer="y")],
                [GOLDEN[0].model_copy(update={"id": "A1"}),
                 GOLDEN[0].model_copy(update={"id": "A2"})])  # fmt: skip
    text = path.read_text("utf-8").replace("verdict: \n", "verdict: correct\n", 1)
    text = text.replace("verdict: \n", "verdict: partial\n", 1)
    path.write_text(text, "utf-8")
    filled = read_filled(path)
    assert filled == {"A1": "correct", "A2": "partial"}
    assert agreement(filled, [jrow("A1", "correct"), jrow("A2", "incorrect")]) == 0.5


# ------------------------------------------------- Task 9: fixes from the 7.1 review

from eval.phase7 import exit_code, recorded_run, report_lines  # noqa: E402


def test_unanswered_questions_are_missing_and_targets_incomplete() -> None:  # finding 1
    answers = [arow("A1"), arow("U1", "unanswerable", True, True)]
    judged = [jrow("A1"), jrow("U1", "correct", "unanswerable")]
    s = score_arm(answers, judged, [], expected_ids=["A1", "U1", "U2"])
    assert s["missing"]["no_answer"] == ["U2"]
    rows = {r["metric"]: r for r in targets_table(s)}
    assert rows["should-refuse refused"]["met"] is None  # 1/1 answered, but U2 never ran
    assert all(r["met"] is None for r in rows.values())


def test_comparison_marks_incomplete_arms_and_adds_noise_deltas() -> None:  # findings 1, 6
    full = {"overall": {"passed": 70, "n": 83}, "missing": {"no_answer": []}}
    vector = {"overall": {"passed": 68, "n": 83}, "missing": {"no_answer": []}}
    short = {"overall": {"passed": 20, "n": 28}, "missing": {"no_answer": ["X1", "X2"]}}
    table = compare({"selfrag_full": full, "selfrag_vector": vector, "abl_no_context": short,
                     "selfrag_full@30": {"overall": {"passed": 22, "n": 30},
                                         "missing": {"no_answer": []}}})  # fmt: skip
    assert "within noise (-2)" in table  # vector vs full on the same 83
    assert "incomplete (2 missing)" in table  # the ablation is not compared


def test_retrieval_skips_questions_without_an_answer(tmp_path) -> None:  # finding 2
    q = FQ.model_copy(update={"fact_ids": [GOLDEN[0].fact_ids[0]]})
    from eval.schema import load_facts

    facts = {f.id: f for f in load_facts(SETTINGS.corpus_dir / "facts.json")}
    out = run_arm_retrieval([q], [], arm=ARMS["selfrag_full"], retriever=Fixed(),
                            owner_id="u1", collection_id="c1", facts_by_id=facts,
                            results_dir=tmp_path)  # fmt: skip
    assert out == []


def test_an_interrupted_run_still_counts_its_requests(tmp_path) -> None:  # finding 3
    from eval.phase7 import phase_sent

    class Counter:
        requests_sent = 10

    llm = Counter()

    def boom():
        llm.requests_sent += 7
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        recorded_run(tmp_path, "selfrag_full answers", llm, boom)
    assert phase_sent(tmp_path) == 7


def test_a_skipped_question_gives_exit_code_1() -> None:  # finding 5 (D-043)
    from eval.baseline_run import RunReport

    assert exit_code(RunReport("s", stopped="cap")) == 0
    assert exit_code(RunReport("s", failed=["U3"])) == 1
    assert exit_code(RunReport("s", stopped="failure", failed=["U3"])) == 1


def test_report_prints_waits_and_held_back_counts_per_type() -> None:  # finding 7
    answers = [arow("A03"), arow("A1")]
    s = score_arm(answers, [jrow("A03"), jrow("A1")], [], expected_ids=["A03", "A1"])
    text = "\n".join(report_lines({"selfrag_full": s}))
    assert "rate-limit wait" in text and "2.0" in text  # total waited_s
    assert "held-back" in text and "answerable 1/1" in text


# ------------------------------------------- judge-3 for traps (D-071)

from eval.phase7 import reset_trap_verdicts  # noqa: E402

TQ = GOLDEN[0].model_copy(update={"id": "TQ", "type": "trap", "history": []})
TR = GOLDEN[0].model_copy(  # a trap whose right answer is a refusal (T02): judge-3 graded it wrong
    update={"id": "TR", "type": "trap", "should_refuse": True, "history": []}
)


def judged_rows(tmp_path, name="judged.jsonl"):
    return read_rows(tmp_path / "selfrag_full" / name)


def test_judge_uses_judge_3_only_for_traps_that_are_not_refusals(answer_llm, tmp_path) -> None:
    answers(answer_llm, tmp_path, [Q1, TQ, TR])
    llm, backend = answer_llm(FakeAnswerBackend(), llm_cache_enabled=False)
    run_arm_judge([Q1, TQ, TR], arm=ARMS["selfrag_full"], llm=llm, results_dir=tmp_path,
                  max_requests=10)  # fmt: skip
    versions = {r["id"]: r["prompt_version"] for r in judged_rows(tmp_path)}
    assert versions == {"Q1": "judge-1", "TQ": "judge-3", "TR": "judge-1"}


def test_reset_moves_only_trap_rows_with_the_wrong_judge_and_is_repeatable(tmp_path) -> None:
    import json

    def row(i, typ, version, refuse=False):
        return {"id": i, "type": typ, "prompt_version": version, "should_refuse": refuse,
                "verdict": "correct"}  # fmt: skip

    folder = tmp_path / "selfrag_full"
    folder.mkdir()
    rows = [
        row("Q1", "answerable", "judge-1"),
        row("TQ", "trap", "judge-1"),  # should have judge-3: moved
        row("T9", "trap", "judge-3"),  # right: stays
        row("TR", "trap", "judge-3", refuse=True),  # should have judge-1: moved
        row("TS", "trap", "judge-1", refuse=True),  # right: stays
    ]
    (folder / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert reset_trap_verdicts(tmp_path, ARMS["selfrag_full"]) == ["TQ", "TR"]
    assert [r["id"] for r in judged_rows(tmp_path)] == ["Q1", "T9", "TS"]
    aside = "judged_replaced_traps.jsonl"
    assert [r["id"] for r in judged_rows(tmp_path, aside)] == ["TQ", "TR"]
    assert reset_trap_verdicts(tmp_path, ARMS["selfrag_full"]) == []  # nothing left to move
    assert [r["id"] for r in judged_rows(tmp_path, aside)] == ["TQ", "TR"]


def test_after_a_reset_only_the_moved_traps_are_judged_again(answer_llm, tmp_path) -> None:
    answers(answer_llm, tmp_path, [Q1, TQ])
    llm, backend = answer_llm(FakeAnswerBackend(), llm_cache_enabled=False)
    arm = ARMS["selfrag_full"]
    run_arm_judge([Q1, TQ], arm=arm, llm=llm, results_dir=tmp_path, max_requests=10)
    path = tmp_path / "selfrag_full" / "judged.jsonl"  # make the trap row look like old data
    path.write_text(path.read_text().replace('"judge-3"', '"judge-1"'))
    assert reset_trap_verdicts(tmp_path, arm) == ["TQ"]
    llm2, backend2 = answer_llm(FakeAnswerBackend(), llm_cache_enabled=False)
    report = run_arm_judge([Q1, TQ], arm=arm, llm=llm2, results_dir=tmp_path, max_requests=10)
    assert report.done == ["TQ"] and report.already_done == ["Q1"]
    assert len(backend2.calls) == 1


def test_the_cli_has_a_reset_traps_stage() -> None:
    from scripts.run_phase7 import STAGES

    assert "reset-traps" in STAGES
