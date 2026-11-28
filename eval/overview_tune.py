"""Stage 4.8 (D-060): set the overview thresholds offline, with no LLM request.

    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python -m eval.overview_tune

Reads the stored summaries read-only (immutable SQLite), embeds the hand-written probes in
eval/overview_probes.jsonl with the local BGE model, prints each probe's document scores and
the (min_score, margin) pairs that put the most probes in their labelled mode. Held-back
golden questions are never used (D-048).
"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.ingestion.embed import BgeEmbedder
from app.retrieval.naive import open_readonly
from app.retrieval.overview import SummaryDoc, document_scores, sqlite_summaries

ROOT = Path(__file__).resolve().parent.parent
PROBES = ROOT / "eval" / "overview_probes.jsonl"


def load_probes(path: Path = PROBES) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def stored_summaries(db: Path, owner_id: str, collection_name: str) -> list[SummaryDoc]:
    con = open_readonly(db)
    cid = con.execute(
        "SELECT id FROM collections WHERE owner_id = ? AND name = ?", (owner_id, collection_name)
    ).fetchone()["id"]
    docs = sqlite_summaries(con)(owner_id, cid, None)
    con.close()
    return docs


def mode_for(scores: list[float], min_score: float, margin: float) -> tuple[str, int]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    best, second = scores[order[0]], scores[order[1]] if len(order) > 1 else -1.0
    if best < min_score:
        return "collection", -1
    return ("document", order[0]) if best - second >= margin else ("search", -1)


def correct(probe: dict, docs: list[SummaryDoc], scores, min_score, margin) -> bool:
    mode, i = mode_for(scores, min_score, margin)
    if mode != probe["mode"]:
        return False
    return mode != "document" or docs[i].file_name == probe["file_name"]


def main() -> int:
    settings = get_settings()
    docs = stored_summaries(settings.storage_dir / "app.sqlite", "local", "benchmark")
    print("documents with a done summary:", ", ".join(d.file_name for d in docs))
    probes = load_probes()
    emb = BgeEmbedder(settings.embedding_model)
    table = [(p, document_scores(p["question"], docs, emb)) for p in probes]
    for p, scores in table:
        ranked = sorted(zip(docs, scores, strict=True), key=lambda ds: -ds[1])
        shown = ", ".join(f"{d.file_name.split('_')[0]} {s:.3f}" for d, s in ranked)
        print(f"{p['id']} [{p['mode']}] {shown}")
    grid = []
    for mi in range(30, 96):
        for ma in range(0, 41):
            min_score, margin = mi / 100, ma / 200
            n = sum(correct(p, docs, s, min_score, margin) for p, s in table)
            grid.append((n, min_score, margin))
    best_n = max(g[0] for g in grid)
    best = [g for g in grid if g[0] == best_n]
    print(f"best: {best_n} of {len(probes)} probes in their labelled mode")
    mins = sorted({g[1] for g in best})
    margins = sorted({g[2] for g in best})
    print(
        f"min_score range {mins[0]:.2f} to {mins[-1]:.2f}; "
        f"margin range {margins[0]:.3f} to {margins[-1]:.3f}"
    )
    mid = best[len(best) // 2]
    print(f"suggested (middle of the best set): min_score={mid[1]:.2f} margin={mid[2]:.3f}")
    for p, s in table:
        if not correct(p, docs, s, mid[1], mid[2]):
            print(f"  miss at suggested: {p['id']} -> {mode_for(s, mid[1], mid[2])[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
