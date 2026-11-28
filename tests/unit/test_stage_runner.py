"""Stage 4.2 additions to the shared runner loop (eval/baseline_run.py `_run`, D-052):
a job may need several LLM calls (the dry run and the cap count every uncached one), and a
Gemma parse failure can be recorded as a result row with its own stop limit. D-043 is
unchanged for everything else. Mocked LLM only."""

from __future__ import annotations

import json
from types import SimpleNamespace

from pydantic import BaseModel

from app.llm import StructuredOutputError
from eval.baseline_run import CallSpec, RunReport, _Job, _run
from tests.conftest import FakeAnswerBackend, ProviderError


class Out(BaseModel):
    ok: bool


class Backend(FakeAnswerBackend):
    """Call n raises StructuredOutputError if n in parse_fail, a 503 if n in fail_503."""

    def __init__(self, parse_fail=(), fail_503=()) -> None:
        super().__init__()
        self.parse_fail, self.fail_503 = set(parse_fail), set(fail_503)

    def invoke_structured(self, model, schema, messages, temperature):
        self.calls.append((schema.__name__, messages))
        n = len(self.calls)
        if n in self.parse_fail:
            raise StructuredOutputError("structured output did not parse: bad")
        if n in self.fail_503:
            raise ProviderError()
        return schema(ok=True), 10, 2


def msgs(text: str):
    return [("human", text)]


def single_job(llm, i: int, parse_rows: bool = False) -> _Job:
    def call() -> dict:
        _, info = llm.structured("isrel", Out, msgs(f"q{i}"), "v")
        return {"id": f"j{i}", "parse_ok": True, "cached": info.cached}

    def failed(exc) -> dict:
        return {"id": f"j{i}", "parse_ok": False, "error": str(exc), "cached": False}

    return _Job(
        SimpleNamespace(id=f"j{i}"),
        msgs(f"q{i}"),
        call,
        on_parse_failure=failed if parse_rows else None,
    )


def double_job(llm, i: int) -> _Job:
    specs = [
        CallSpec("analyze", Out, msgs(f"a{i}"), "v"),
        CallSpec("isrel", Out, msgs(f"b{i}"), "v"),
    ]

    def call() -> dict:
        infos = [llm.structured(s.role, s.schema, s.messages, s.version)[1] for s in specs]
        return {"id": f"j{i}", "cached": sum(x.cached for x in infos)}

    return _Job(SimpleNamespace(id=f"j{i}"), specs[0].messages, call, needs=specs)


def run(llm, jobs, tmp_path, **kw) -> RunReport:
    defaults = {"max_requests": 100, "dry_run": False, "summary_snapshot": None}
    return _run(
        "t",
        jobs,
        RunReport("t"),
        llm=llm,
        role="isrel",
        schema=Out,
        version="v",
        out=tmp_path / "rows.jsonl",
        **{**defaults, **kw},
    )


def rows(tmp_path) -> list[dict]:
    path = tmp_path / "rows.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_dry_run_counts_every_uncached_call_of_a_job(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(Backend())
    llm.structured("analyze", Out, msgs("a1"), "v")  # warm the cache for job 1's first call
    report = run(llm, [double_job(llm, 1), double_job(llm, 2)], tmp_path, dry_run=True)
    assert (report.cached, report.would_send) == (1, 3)
    assert len(backend.calls) == 1  # the dry run sent nothing


def test_the_cap_counts_all_uncached_calls_of_the_next_job(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(Backend())
    report = run(llm, [double_job(llm, 1), double_job(llm, 2)], tmp_path, max_requests=3)
    assert report.stopped == "cap" and report.sent == 2 and report.done == ["j1"]
    assert len(backend.calls) == 2  # job 2 needs 2 more: 2 + 2 > 3, so it never starts


def test_a_parse_failure_becomes_a_row_until_the_limit(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(Backend(parse_fail={1, 3}))
    jobs = [single_job(llm, i, parse_rows=True) for i in range(1, 5)]
    report = run(llm, jobs, tmp_path, parse_failure_limit=2)
    assert [(r["id"], r["parse_ok"]) for r in rows(tmp_path)] == [
        ("j1", False),
        ("j2", True),
        ("j3", False),
    ]
    assert report.parse_failed == ["j1", "j3"] and report.stopped == "parse_failures"
    assert report.sent == 3 and report.failed == []  # not an outage: no D-043 failure


def test_a_limit_of_one_stops_at_the_first_parse_failure(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(Backend(parse_fail={2}))
    jobs = [single_job(llm, i, parse_rows=True) for i in range(1, 4)]
    report = run(llm, jobs, tmp_path, parse_failure_limit=1)
    assert [r["id"] for r in rows(tmp_path)] == ["j1", "j2"] and report.stopped == "parse_failures"


def test_without_a_limit_a_parse_failure_still_ends_the_run(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(Backend(parse_fail={1}))
    report = run(llm, [single_job(llm, i, parse_rows=True) for i in (1, 2)], tmp_path)
    assert report.stopped == "failure" and report.failed == ["j1"] and rows(tmp_path) == []


def test_a_503_keeps_the_d043_rule_when_parse_rows_are_on(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(Backend(fail_503={1}))
    jobs = [single_job(llm, i, parse_rows=True) for i in (1, 2)]
    report = run(llm, jobs, tmp_path, parse_failure_limit=2)
    assert report.failed == ["j1"] and report.stopped is None  # skipped, then went on
    assert [r["id"] for r in rows(tmp_path)] == ["j2"] and report.parse_failed == []


# ------------------------------------------------- group 2: worst-case extra calls (D-058)


def test_worst_extra_calls_count_in_the_dry_run(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(Backend())
    job = double_job(llm, 1)
    job.worst_extra = 5  # calls that depend on results (revise, IsUSE) and can't be listed
    report = run(llm, [job], tmp_path, dry_run=True)
    assert report.would_send == 2 + 5 and report.cached == 0  # extras are never cached


def test_the_cap_counts_worst_extra_calls_before_a_job_starts(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(Backend())
    job = double_job(llm, 1)
    job.worst_extra = 5
    report = run(llm, [job], tmp_path, max_requests=6)
    assert report.stopped == "cap" and backend.calls == []  # 2 + 5 > 6


def test_a_job_that_needs_no_call_counts_none(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(Backend())
    job = _Job(SimpleNamespace(id="j1"), [], lambda: {"id": "j1", "cached": 0}, needs=[])
    report = run(llm, [job], tmp_path, dry_run=True)
    assert report.would_send == 0
