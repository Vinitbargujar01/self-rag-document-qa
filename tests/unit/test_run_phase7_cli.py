"""Phase 7 CLI guards (D-069): live runs need retries 0 and a cap that fits today's budget and
the phase's 2,000 stop; the dry run prints what the owner approves. No storage, no network."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from app.config import get_settings
from eval.baseline_run import RunReport
from eval.phase7 import PHASE_MAX, check_live_run, dry_run_lines, phase_sent, record_sent

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_phase7.py"


def cli():
    spec = importlib.util.spec_from_file_location("run_phase7", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def settings(**kw):
    return get_settings().model_copy(update={"max_llm_retries": 0, **kw})


def test_live_needs_retries_0(tmp_path) -> None:
    with pytest.raises(ValueError, match="SELFRAG_MAX_LLM_RETRIES=0"):
        check_live_run(settings(max_llm_retries=3), 10, requests_today=0, budget=450,
                       results_dir=tmp_path)  # fmt: skip
    with pytest.raises(ValueError, match="--max-requests"):
        check_live_run(settings(), None, requests_today=0, budget=450, results_dir=tmp_path)


def test_cap_over_remaining_budget_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="remaining today"):
        check_live_run(settings(), 400, requests_today=100, budget=450, results_dir=tmp_path)
    check_live_run(settings(), 350, requests_today=100, budget=450, results_dir=tmp_path)


def test_the_phase_stops_at_2000(tmp_path) -> None:
    record_sent(tmp_path, "selfrag_full answers", PHASE_MAX - 50)
    assert phase_sent(tmp_path) == PHASE_MAX - 50
    with pytest.raises(ValueError, match="2000"):
        check_live_run(settings(), 51, requests_today=0, budget=450, results_dir=tmp_path)


def test_dry_run_prints_the_plan() -> None:
    report = RunReport("selfrag_full answers", already_done=["A1"], cached=2, would_send=60)
    lines, code = dry_run_lines(report, jobs=5, cap=400)
    text = "\n".join(lines)
    assert "already answered 1" in text and "cached 2" in text
    assert "minimum known calls 3" in text and "reservation (worst case) 60" in text
    assert code == 0
    _, stop = dry_run_lines(report, jobs=5, cap=2)
    assert stop == 1


def test_unknown_arm_or_stage_refused() -> None:
    parser = cli().build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--arm", "nope", "--stage", "answers", "--dry-run"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--arm", "selfrag_full", "--stage", "nope", "--dry-run"])
    args = parser.parse_args(["--arm", "selfrag_full", "--stage", "answers", "--dry-run"])
    assert args.arm == "selfrag_full" and args.dry_run
