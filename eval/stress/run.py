"""The stress test (D-083): 100 questions through the app's own chat service, on the five
benchmark files plus the six files of `docs.py`, in a folder of its own.

- `prepare`: builds that folder (local embeddings, 0 requests).
- `retrieval`: is the needed text among the passages found for each question? (0 requests)
- `answers`: asks the questions (live). Every question goes through ChatService as in the app.
- Grading is code (`grade`), so it costs nothing; every failure is then read by a person.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from app.config import PROJECT_ROOT, Settings, get_settings
from app.storage.chats import Turn
from app.textnorm import normalize_for_match
from eval.stress.docs import STRESS_DOCS

FOLDER = PROJECT_ROOT / "eval" / "results" / "stress"
QUESTIONS = Path(__file__).with_name("questions.jsonl")
COLLECTION = "benchmark"  # the seeded collection; the six files are added to it
# Says that something is missing or not so (for questions the documents cannot answer).
DECLINES = re.compile(
    r"\b(do(es)? not|don't|doesn't|not (in|stated|mentioned|specified|covered|listed|provided)"
    r"|no (information|mention)|cannot|is not|are not|only)\b",
    re.IGNORECASE,
)


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def mixed_order(questions: list[dict]) -> list[dict]:
    """One question of each category in turn, so a run that stops early still covers them all."""
    seen: Counter = Counter()
    ranked = []
    for q in questions:
        ranked.append((seen[q["category"]], q))
        seen[q["category"]] += 1
    return [q for _, q in sorted(ranked, key=lambda pair: pair[0])]


def grade(question: dict, answer: str, answer_kind: str | None) -> tuple[bool, str]:
    """(passed, why not). `answer`: every `must` pattern is in it; `refuse`: not found, or it
    says so; `chat`: answered from the app's records. No `must_not` pattern may appear."""
    for bad in question["must_not"]:
        if re.search(bad, answer, re.IGNORECASE):
            return False, f"has /{bad}/"
    kind = question["kind"]
    if kind == "refuse":
        ok = answer_kind in ("not_found", None) or bool(DECLINES.search(answer))
        return ok, "" if ok else "answered a question the documents do not answer"
    if kind == "answer" and answer_kind not in ("verified", "partial"):
        return False, f"no verified answer ({answer_kind})"
    if kind == "chat" and answer_kind is not None:
        return False, f"not treated as chat ({answer_kind})"
    missing = [m for m in question["must"] if not re.search(m, answer, re.IGNORECASE)]
    return not missing, f"missing /{'/, /'.join(missing)}/" if missing else ""


def stress_settings(folder: Path = FOLDER) -> Settings:
    base = get_settings()
    return base.model_copy(
        update={
            "storage_dir": folder / "app",
            # the shared daily counter stays (D-066); saved answers are this test's own
            "llm_cache_path": folder / "llm_cache.sqlite",
            # An exception to D-043 (owner, 2026-12-22), for an on-and-off overload: the app
            # itself retries 3 times. Every retry counts; `worst_case` reserves room for them.
            "max_llm_retries": 2,
            "circuit_cooldown_seconds": 60.0,
        }
    )


def worst_case(settings: Settings) -> int:
    """The most requests one question can send, every retry included."""
    return settings.max_llm_calls_per_question * (1 + settings.max_llm_retries)


def prepare(settings: Settings, source: Path) -> dict:
    """The seeded benchmark files plus the six new ones. Repeatable: what exists is kept."""
    from app.wiring import build_app_services
    from scripts.seed_app_storage import seed

    if not settings.storage_dir.exists():
        seed(source, settings.storage_dir)
    services = build_app_services(settings)
    owner = settings.default_owner_id
    cid = services.ingestion.get_or_create_collection(owner, COLLECTION)
    for name, build in STRESS_DOCS.items():
        names = {d["file_name"] for d in services.ingestion.list_documents(owner, cid)}
        if name not in names:
            up = services.ingestion.upload(owner, cid, name, build())
            status = services.ingestion.run_job(up.document_id)
            if status != "ready":
                raise RuntimeError(f"{name}: {status}")
    return {"services": services, "owner": owner, "collection": cid}


def check_retrieval(env: dict, questions: list[dict], settings: Settings) -> list[dict]:
    """For each question with evidence: which evidence is missing from the five passages found,
    and from the context the model would get if all five were relevant. 0 requests."""
    services, rows = env["services"], []
    for q in questions:
        if not q["evidence"] or q["history"]:  # follow-ups are searched with a rewritten question
            continue
        hits = services.retriever.search(
            env["owner"], env["collection"], q["question"], settings.rerank_keep
        )
        found = [c for c, _ in hits]
        context = services.context(env["owner"], env["collection"], found)
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "missing_found": missing(q["evidence"], found),
                "missing_context": missing(q["evidence"], context),
                "files": [c.file_name for c in found],
            }
        )
    return rows


def missing(evidence: list[str], chunks) -> list[str]:
    text = normalize_for_match(" ".join(c.text for c in chunks))
    return [e for e in evidence if normalize_for_match(e) not in text]


@dataclass
class RunReport:
    answered: int = 0
    failed: list[str] = field(default_factory=list)
    stopped: str | None = None


def run_answers(
    env: dict,
    questions: list[dict],
    out: Path,
    *,
    max_requests: int,
    sent: Callable[[], int],
    reserve: int,
    max_failures: int = 5,
    wait: Callable[[], None] = lambda: None,
) -> RunReport:
    """Asks every question not answered yet. A question starts only when its worst case
    (`reserve` requests) still fits, so `max_requests` is never passed. A provider error skips
    its question and waits; two in a row or `max_failures` in all end the run (D-043)."""
    done = {r["id"] for r in read_rows(out)}
    report, in_a_row, start = RunReport(), 0, sent()
    chats = env["services"].chats
    for q in mixed_order(questions):
        if q["id"] in done:
            continue
        if sent() - start + reserve > max_requests:
            report.stopped = "request limit"
            break
        conv = chats.start(env["owner"], env["collection"], q["question"])
        for asked, answered in q["history"]:
            chats.store.add_exchange(
                env["owner"],
                conv,
                Turn("user", asked),
                Turn("assistant", answered, answer_kind="verified"),
            )
        before, t = sent(), time.monotonic()
        try:
            reply = chats.ask(env["owner"], conv, q["question"])
        except Exception as exc:  # noqa: BLE001 - recorded; the stop rules decide
            report.failed.append(f"{q['id']}: {type(exc).__name__}: {exc}"[:300])
            in_a_row += 1
            if in_a_row >= 2 or len(report.failed) >= max_failures:
                report.stopped = "provider errors"
                break
            wait()  # the client refuses calls during its pause; that is not a new failure
            continue
        in_a_row = 0
        report.answered += 1
        passed, why = grade(q, reply.answer, reply.answer_kind)
        row = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "answer": reply.answer,
            "answer_kind": reply.answer_kind,
            "confidence": reply.confidence,
            "standalone": reply.standalone_question,
            "passed": passed,
            "why": why,
            "requests": sent() - before,
            "seconds": round(time.monotonic() - t, 1),
            "trace": reply.trace,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def score(rows: list[dict], questions: list[dict]) -> list[str]:
    """One line per category and one per failure, graded again with the current questions."""
    by_id = {q["id"]: q for q in questions}
    totals, good, bad = Counter(), Counter(), []
    for r in rows:
        ok, why = grade(by_id[r["id"]], r["answer"], r["answer_kind"])
        totals[r["category"]] += 1
        good[r["category"]] += ok
        if not ok:
            bad.append(f"{r['id']} {r['category']}: {r['question']} | {why}\n    -> {r['answer']}")
    lines = [f"{c:18} {good[c]:3} of {n}" for c, n in totals.items()]
    return [*lines, f"{'all':18} {sum(good.values()):3} of {len(rows)}", *bad]
