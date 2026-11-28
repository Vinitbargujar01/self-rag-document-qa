"""Phase 5 Task 6 (D-064): the condense cases, their scorer and gate, and the live-run
runner, tested offline. Mocked LLM only: FakeAnswerBackend never touches the network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.graph.nodes import AnalyzeDecision, CondenseDecision
from app.storage.db import Database
from eval.baseline_run import storage_fingerprint
from eval.memory_demo import (
    CASES,
    CONVERSATION,
    STAGE_MAX_FLASH,
    CondenseCase,
    chat_database,
    check_cap,
    condense_ok,
    condense_scores,
    dry_run_verdict,
    followup_hits,
    gate,
    leaked,
    load_condense_cases,
    memory_deps,
    plan_counts,
    run_condense_cases,
    run_followups,
)
from eval.schema import load_golden
from tests.conftest import FakeAnswerBackend
from tests.unit.test_chats import add_collection

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = {q.id: q for q in load_golden(ROOT / "eval" / "golden.jsonl")}
FOLLOWUPS = [GOLDEN[i] for i in ("F01", "F02", "F03", "F04")]  # F05-F07 held back (D-048)
KINDS = {"pronoun": 6, "ellipsis": 4, "topic_switch": 4, "standalone": 3, "greeting": 2,
         "code": 4, "injection": 2}  # fmt: skip


def case(**kw) -> CondenseCase:
    base = {"id": "X", "kind": "pronoun", "history": [["user", "q"], ["assistant", "a"]],
            "question": "How do I fix it?", "expected_terms": ["door seal"]}  # fmt: skip
    return CondenseCase(**{**base, **kw})


# ------------------------------------------------------------------------ the cases


def test_condense_cases_file_has_25_valid_rows_and_kinds() -> None:
    cases = load_condense_cases()
    assert len(cases) == 25 and len({c.id for c in cases}) == 25
    counts = {k: sum(c.kind == k for c in cases) for k in KINDS}
    assert counts == KINDS
    assert all(c.history and c.expected_terms for c in cases)


def test_every_leak_prone_case_has_forbidden_terms() -> None:
    for c in load_condense_cases():
        if c.kind in ("topic_switch", "standalone", "greeting"):
            assert c.forbidden_terms, c.id


def test_at_least_two_referents_only_in_the_assistant_turn() -> None:
    def only_in_assistant(c: CondenseCase) -> bool:
        user = " ".join(t for r, t in c.history if r == "user").casefold()
        assistant = " ".join(t for r, t in c.history if r == "assistant").casefold()
        alts = [a.casefold() for a in c.expected_terms[0].split("|")]
        return any(a in assistant and a not in user for a in alts)

    assert sum(only_in_assistant(c) for c in load_condense_cases()) >= 2


def test_cases_copy_no_golden_question() -> None:  # rule 6
    text = CASES.read_text("utf-8").casefold()
    for q in GOLDEN.values():
        assert q.question.casefold() not in text, q.id


def test_flagged_cases_say_why() -> None:
    flagged = [c for c in load_condense_cases() if c.flagged]
    assert flagged and all(c.note.startswith("flag:") for c in flagged)


# ----------------------------------------------------------------- scorer and gate


def test_condense_ok_rules() -> None:
    c = case(question="And E-52?", expected_terms=["seal|gasket", "pump"],
             forbidden_terms=["oven"])  # fmt: skip
    assert condense_ok(c, "How is the pump seal behind E-52 fixed?", 500)
    assert condense_ok(c, "Which pump GASKETS fail with E-52?", 500)  # alternative, plural
    assert not condense_ok(c, "How is the pump fixed after E-52?", 500)  # expected missing
    assert not condense_ok(c, "How is the pump seal of the oven E-52 fixed?", 500)  # leak
    assert not condense_ok(c, "How is the pump seal fixed after E52?", 500)  # code dropped
    assert not condense_ok(c, None, 500)  # traced failed: no standalone question


def test_condense_ok_rejects_a_too_long_standalone() -> None:
    c = case(expected_terms=["x"])
    assert condense_ok(c, "x" * 500, 500) and not condense_ok(c, "x" * 501, 500)


def test_leaks_are_whole_words_ignoring_case() -> None:
    c = case(forbidden_terms=["seal", "7:30"])
    assert leaked(c, "Is the SEAL worn?") == ["seal"]
    assert leaked(c, "Is it sealed?") == []  # a longer word is not the term
    assert leaked(c, "Before 7:30?") == ["7:30"]


def test_gate_rule() -> None:
    def scores(correct, leaks=()):
        return {"n": 25, "correct": correct, "leaks": list(leaks)}

    assert gate(scores(23)) and gate(scores(25))
    assert not gate(scores(22))
    assert not gate(scores(24, ["CD11"]))
    assert not gate({"n": 24, "correct": 24, "leaks": []})


def test_condense_scores_count_correct_and_leaks() -> None:
    rows = [{"id": "A", "kind": "pronoun", "correct": True, "leaked": []},
            {"id": "B", "kind": "topic_switch", "correct": False, "leaked": ["oven"]}]  # fmt: skip
    s = condense_scores(rows)
    assert (s["n"], s["correct"], s["leaks"], s["wrong"]) == (2, 1, ["B"], ["B"])


def test_cap_is_120() -> None:
    assert STAGE_MAX_FLASH == 120
    check_cap(120)
    for bad in (None, -1, 121):
        with pytest.raises(ValueError):
            check_cap(bad)


# ------------------------------------------------------------------- the runners


def script(standalone=None, fail_condense=False):
    def respond(schema, messages):
        if schema is CondenseDecision:
            if fail_condense:
                raise AssertionError("unused")
            asked = messages[-1][1].rsplit("User message: ", 1)[1]  # one per follow-up
            return CondenseDecision(standalone_question=standalone or f"{asked} (alone)",
                                    reason="r")  # fmt: skip
        if schema is AnalyzeDecision:
            return AnalyzeDecision(intent="chat", reason="r")  # ends the graph at once
        raise AssertionError(schema.__name__)

    return respond


def test_condense_case_rows_score_the_node_output(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=script("How do I fix the door seal?")))
    report = run_condense_cases([case(id="C1")], llm=llm, results_dir=tmp_path,
                                max_requests=5)  # fmt: skip
    assert report.done == ["C1"] and report.sent == 1
    [row] = [json.loads(line) for line in (tmp_path / "phase5_condense_cases.jsonl").open()]
    assert row["standalone"] == "How do I fix the door seal?" and row["correct"] is True
    assert row["decision"] == "rewritten" and row["leaked"] == []


def test_dry_run_sends_nothing_and_counts_worst_case(answer_llm) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=script()))
    counts = plan_counts(load_condense_cases(), FOLLOWUPS, CONVERSATION, llm=llm,
                         max_llm_calls=20)  # fmt: skip
    assert backend.calls == []
    assert counts == {"minimum": 25 + 4 + 1, "reservation": 165}


def test_dry_run_reservation_above_the_cap_exits_0() -> None:
    lines, code = dry_run_verdict(minimum=33, reservation=225, cap=120)
    text = "\n".join(lines)
    assert code == 0 and "STOP" not in text
    assert "225" in text and "33" in text and "120" in text


def test_dry_run_minimum_above_the_cap_stops() -> None:
    lines, code = dry_run_verdict(minimum=121, reservation=225, cap=120)
    assert code != 0 and "STOP: minimum known calls above the cap" in "\n".join(lines)


def test_live_run_with_reservation_above_the_cap_runs_the_first_job(answer_llm, tmp_path):
    llm, backend = answer_llm(FakeAnswerBackend(respond=script()))
    graph = __import__("app.graph.build", fromlist=["build_graph"]).build_graph(
        memory_deps(
            llm.settings, llm=llm, retriever=None, list_documents=lambda o, c: [], overview=None
        )  # fmt: skip
    )
    report = run_followups(FOLLOWUPS, graph=graph, llm=llm, owner_id="u1", collection_id="c1",
                           results_dir=tmp_path, max_requests=70, max_llm_calls=20)  # fmt: skip
    assert report.done[0] == "F01" and report.stopped is None  # reservation 80 > cap 70
    assert len(report.done) == 4 and report.sent == 8  # condense + analyze each


def test_runner_graphs_raise_on_condense_errors(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=script(), fail_calls={1}))
    deps = memory_deps(llm.settings, llm=llm, retriever=None, list_documents=lambda o, c: [],
                       overview=None)  # fmt: skip
    assert deps.condense_on_error == "raise"
    from app.graph.build import build_graph

    report = run_followups(FOLLOWUPS[:1], graph=build_graph(deps), llm=llm, owner_id="u1",
                           collection_id="c1", results_dir=tmp_path, max_requests=20,
                           max_llm_calls=20)  # fmt: skip
    assert report.failed == ["F01"] and len(backend.calls) == 1  # analyze never sent


def test_demo_uses_a_temporary_chat_database(tmp_path) -> None:
    storage = tmp_path / "storage"
    real = Database(storage / "app.sqlite")
    add_collection(real, "u1", "c1")
    real.close()
    before = storage_fingerprint(storage)
    from app.retrieval.naive import open_readonly
    from app.storage.chats import ChatStore

    src = open_readonly(storage / "app.sqlite")  # immutable=1, as the script opens it (D-037)

    db = chat_database(tmp_path / "chats", src, "u1", "c1")
    conv = ChatStore(db).create_conversation("u1", "c1", "t")  # the owner check passes
    assert db.one("SELECT COUNT(*) AS n FROM conversations")["n"] == 1 and conv
    src.close()
    assert storage_fingerprint(storage) == before  # the real storage is never written


def test_followup_hits_uses_the_stored_standalone_question() -> None:
    from eval.schema import Fact

    fact = Fact(id="M-X", file="m.docx", section="Errors", evidence="an invented fact here")
    rows = [{"id": "F01", "question": "And then?", "standalone_question": "What is E-1?"}]

    class Hit:
        file_name, page, section_path, line_start, line_end = (
            "m.docx",
            None,
            ("Errors",),
            None,
            None,
        )

    def search(query):
        return [Hit()] if query == "What is E-1?" else []

    out = followup_hits(rows, search=search, facts_for=lambda qid: [fact], k=5)
    assert out == {"n": 1, "standalone_hits": 1, "typed_hits": 0, "hit_ids": ["F01"]}


def test_the_conversation_is_three_turns_on_the_corpus() -> None:
    assert [q.id for q in CONVERSATION] == ["M01", "M02", "M03"]
    assert all(not q.history for q in CONVERSATION)  # history comes from our own answers


def test_the_demo_runs_f01_to_f04_and_no_held_back_question() -> None:  # D-048, D-064
    import json as _json

    from eval.memory_demo import FOLLOWUP_IDS

    held = set(_json.loads((ROOT / "eval" / "holdout.json").read_text("utf-8"))["holdout"]
               ["follow_up"])  # fmt: skip
    assert FOLLOWUP_IDS == ("F01", "F02", "F03", "F04") and not held & set(FOLLOWUP_IDS)


def test_a_partly_done_conversation_is_never_resumed(answer_llm, tmp_path) -> None:
    """Its history lives in a throwaway database: resuming would ask M02 with no history."""
    from eval.memory_demo import CONVERSATION_FILE, run_conversation

    (tmp_path / CONVERSATION_FILE).write_text('{"id": "M01"}\n', "utf-8")
    llm, backend = answer_llm(FakeAnswerBackend(respond=script()))

    class NoChats:
        def start(self, *a):
            raise AssertionError("must not run")

    report = run_conversation(CONVERSATION, chats=NoChats(), llm=llm, owner_id="u1",
                              collection_id="c1", results_dir=tmp_path, max_requests=60,
                              max_llm_calls=20)  # fmt: skip
    assert report.already_done == ["M01"] and report.skipped == ["M02", "M03"]
    assert "cannot resume" in report.error and backend.calls == [] and report.done == []


def test_cd23_accepts_resolving_earlier_than_from_history() -> None:
    """Owner decision 2026-11-28, after the live result (D-064): "earlier" points back to the
    history, so the history's 7:30 is a valid referent, not a leak; 6:45 must still be kept."""
    cd23 = next(c for c in load_condense_cases() if c.id == "CD23")
    assert cd23.forbidden_terms == []
    assert condense_ok(
        cd23, "Does the 6:45 group ride start earlier than the Saturday ride at 7:30?", 500
    )
    assert not condense_ok(cd23, "Does the 7:30 group ride start earlier?", 500)  # 6:45 dropped


def test_rescore_recomputes_saved_rows_without_requests() -> None:
    from eval.memory_demo import rescore

    standalone = "Does the 6:45 ride start earlier than 7:30?"
    rows = [{"id": "CD23", "kind": "code", "standalone": standalone, "correct": False,
             "leaked": ["7:30"]}]  # fmt: skip
    [row] = rescore(rows, load_condense_cases(), 500)
    assert (row["correct"], row["leaked"]) == (True, [])
