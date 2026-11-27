"""Stage 4.2 D-022 judge test (D-052), tested offline; scripts/demo_isrel.py wires it.

gemma-4-31b-it judges the stored Phase 2 baseline answers (no new answers are generated) of
the owner's 10 usable hand-checked questions (D-048) with judge-2 (told the question type).
judge-1 on Gemma was removed from stage 4.2 (D-053, owner option A): only judge-2 can run.
A parse failure is a result row, and the run stops at the first one (owner decision 3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.llm import LLMClient
from app.prompts import JUDGE2_VERSION
from eval.analyze_demo import _pending
from eval.baseline_run import RunReport, _check_live, _Job, _run, read_rows
from eval.judge import JudgeVerdict, judge2_messages
from eval.schema import GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
HANDCHECK_PATH = ROOT / "eval" / "judge_handcheck.json"
D022_JUDGE_MODEL = "gemma-4-31b-it"
JUDGE_PARSE_LIMIT = 1
N_VERDICTS = 10
JUDGE1_AGREEMENT_ON_THE_10 = 8  # flash-lite judge-1 vs the owner (T05 and O04 differ)

Version = Literal["judge-2"]
_VERSIONS = {"judge-2": (judge2_messages, JUDGE2_VERSION)}  # D-053: judge-1 is not in 4.2


class OwnerVerdict(BaseModel):
    id: str
    verdict: Literal["correct", "partial", "incorrect"]
    premise_rejected: bool | None


def load_owner_verdicts(path: Path = HANDCHECK_PATH) -> dict[str, OwnerVerdict]:
    data = json.loads(Path(path).read_text("utf-8"))
    return {v["id"]: OwnerVerdict.model_validate(v) for v in data["verdicts"]}


def results_file(version: Version) -> str:
    return f"phase4_2_{version.replace('-', '')}.jsonl"


def run_judge_test(
    questions: list[GoldenQuestion],
    *,
    version: Version,
    llm: LLMClient,
    answers_path: Path,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
) -> RunReport:
    """One judge call per question on its stored baseline answer (the judge role's model)."""
    if version not in _VERSIONS:
        raise ValueError(f"{version} is not part of stage 4.2 (D-053); only judge-2 runs")
    _check_live(llm, max_requests, dry_run)
    build, prompt_version = _VERSIONS[version]
    answers = {r["id"]: r["answer"] for r in read_rows(Path(answers_path))}
    missing = [q.id for q in questions if q.id not in answers]
    if missing:
        raise KeyError(f"no stored baseline answer for: {', '.join(missing)}")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out, report = results_dir / results_file(version), RunReport(version)
    jobs = []
    for q in _pending(questions, out, report):
        messages = build(q, answers[q.id])
        base = {
            "id": q.id,
            "type": q.type,
            "version": prompt_version,
            "model": llm.model_for("judge"),
        }

        def call(messages=messages, base=base) -> dict:
            v, info = llm.structured(
                "judge", JudgeVerdict, messages, prompt_version, label=f"4.2 {prompt_version}"
            )
            return {
                **base,
                "verdict": v.verdict,
                "premise_rejected": v.premise_rejected,
                "reason": v.reason,
                "parsed": True,
                "cached": info.cached,
                "input_tokens": info.input_tokens,
                "output_tokens": info.output_tokens,
            }

        def failed(exc, base=base) -> dict:
            return {
                **base,
                "verdict": None,
                "premise_rejected": None,
                "parsed": False,
                "error": str(exc)[:300],
                "cached": False,
            }

        jobs.append(_Job(q, messages, call, on_parse_failure=failed))
    return _run(
        version,
        jobs,
        report,
        llm=llm,
        role="judge",
        schema=JudgeVerdict,
        version=prompt_version,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=None,
        parse_failure_limit=JUDGE_PARSE_LIMIT,
    )


def agreement(rows: list[dict], owner: dict[str, OwnerVerdict]) -> dict:
    """Verdict agreement with the owner; an unparsed row disagrees."""
    agree = [r["id"] for r in rows if r["parsed"] and r["verdict"] == owner[r["id"]].verdict]
    return {
        "n": len(rows),
        "parsed": sum(r["parsed"] for r in rows),
        "agree": len(agree),
        "disagree": [r["id"] for r in rows if r["id"] not in agree],
        "trap_premise_empty": [
            r["id"]
            for r in rows
            if r["parsed"] and r["type"] == "trap" and r["premise_rejected"] is None
        ],
    }


def d022_decision(judge2: dict) -> dict:
    """D-022 as approved (D-052): gemma-4-31b-it becomes the judge only if judge-2 parsed all
    10, agreed with the owner on at least 8 (judge-1 on flash-lite today), and left no trap's
    premise_rejected empty."""
    checks = {
        "complete": judge2["n"] == N_VERDICTS,
        "parses_10_of_10": judge2["parsed"] == N_VERDICTS,
        "agrees_on_8_or_more": judge2["agree"] >= JUDGE1_AGREEMENT_ON_THE_10,
        "no_trap_premise_empty": not judge2["trap_premise_empty"],
    }
    return {"adopt_gemma_judge": all(checks.values()), "checks": checks}
