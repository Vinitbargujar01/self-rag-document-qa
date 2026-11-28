"""Rule 14: no domain words outside config and the benchmark. Every Python file under app/
except app/config.py is scanned for the benchmark's names and codes (the detector of
tests/unit/test_baseline_prompts.py)."""

from __future__ import annotations

from pathlib import Path

from tests.unit.test_baseline_prompts import found_terms

APP = Path(__file__).resolve().parents[2] / "app"
# Words the detector takes from the benchmark (capitalized mid-sentence there, e.g. a numbered
# "Scope" or "Line") that are plain code vocabulary in app/: line ranges (D-019), the search
# scope, OCR, and the summary's passage tags S1, S2, ... (app/ingestion/summarize.py).
GENERIC = {"line", "scope", "ocr", "s1"}


def domain_words_in(root: Path, allowed: set[str]) -> dict[str, set[str]]:
    hits = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel not in allowed and (terms := found_terms(path.read_text("utf-8")) - GENERIC):
            hits[rel] = terms
    return hits


def test_app_code_has_no_benchmark_names_or_codes() -> None:
    assert domain_words_in(APP, allowed={"config.py"}) == {}


def test_the_scan_catches_a_planted_name(tmp_path) -> None:
    (tmp_path / "graph").mkdir()
    (tmp_path / "graph" / "x.py").write_text('HINT = "ask about Velmora"\n', "utf-8")
    (tmp_path / "config.py").write_text('NAME = "Velmora"\n', "utf-8")
    assert domain_words_in(tmp_path, allowed={"config.py"}) == {"graph/x.py": {"velmora"}}
