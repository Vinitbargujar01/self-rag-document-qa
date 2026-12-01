"""Download the local models once (free, from Hugging Face) so tests and ingestion run offline.

    uv run python scripts/fetch_models.py

Downloads BAAI/bge-small-en-v1.5 (~130 MB) into ~/.cache/huggingface.

The reranker (Phase 3 step 4, owner approval required) is fetched separately, with the
network on for that one command only:

    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=0 \\
        uv run python scripts/fetch_models.py --reranker

It downloads only the files in RERANKER_FILES (safetensors weights, config, tokenizer),
never pytorch_model.bin or the onnx folder, into
~/.cache/huggingface/hub/models--BAAI--bge-reranker-base, and prints every file, its size,
the total and the commit hash. It exits 1 if a .bin file or an onnx folder is present.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion.embed import EMBEDDER_FILE_PATTERNS  # noqa: E402

# Exact names, no wildcards. A name the repo does not have is simply not downloaded.
RERANKER_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
]


def fetch_embedder() -> int:
    model = get_settings().embedding_model
    path = snapshot_download(model, allow_patterns=EMBEDDER_FILE_PATTERNS)
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    print(f"{model}: {size / 1e6:.0f} MB at {path}")
    return 0


def fetch_reranker() -> int:
    model = get_settings().reranker_model
    path = Path(snapshot_download(model, allow_patterns=RERANKER_FILES))
    files = sorted(p for p in path.rglob("*") if p.is_file())
    for p in files:
        print(f"  {p.relative_to(path).as_posix():<28} {p.stat().st_size:>14,} bytes")
    total = sum(p.stat().st_size for p in files)
    print(f"{model}: {len(files)} files, {total:,} bytes ({total / 1e6:.0f} MB)")
    print(f"commit: {path.name}")
    print(f"path: {path}")
    missing = [n for n in RERANKER_FILES if not (path / n).exists()]
    if missing:
        print(f"not in the repo (skipped): {missing}")
    forbidden = [
        p.relative_to(path).as_posix()
        for p in path.rglob("*")
        if p.suffix == ".bin" or "onnx" in p.relative_to(path).parts
    ]
    if forbidden:
        print(f"STOP: forbidden files present: {forbidden}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", action="store_true", help="fetch the reranker only")
    args = parser.parse_args()
    return fetch_reranker() if args.reranker else fetch_embedder()


if __name__ == "__main__":
    raise SystemExit(main())
