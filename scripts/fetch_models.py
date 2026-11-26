"""Download the local models once (free, from Hugging Face) so tests and ingestion run offline.

    uv run python scripts/fetch_models.py

Downloads BAAI/bge-small-en-v1.5 (~130 MB) into ~/.cache/huggingface. The reranker is
fetched in Phase 3, after its own approval.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download  # noqa: E402

from app.config import get_settings  # noqa: E402


def main() -> None:
    model = get_settings().embedding_model
    path = snapshot_download(model, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    print(f"{model}: {size / 1e6:.0f} MB at {path}")


if __name__ == "__main__":
    main()
