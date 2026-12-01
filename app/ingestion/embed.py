"""Embedders: the local BGE model, and a deterministic fake for tests (no model needed)."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Protocol

# The files scripts/fetch_models.py downloads for the embedder; the start-up check looks for
# exactly these, so a freshly fetched model always passes it (D-075).
EMBEDDER_FILE_PATTERNS = ["*.json", "*.txt", "*.safetensors"]
MODELS_MISSING = "Local models are missing. Run: uv run python scripts/fetch_models.py"


class ModelsMissingError(RuntimeError):
    """The local embedding model is not in the Hugging Face cache."""


def ensure_local_models(model_name: str) -> None:
    """Fail fast and plainly when the embedding model was never fetched (Phase 8, D-075).
    Looks in the local cache only (no network, nothing is loaded); a new user gets one line
    that names the fix instead of a stack trace from the first upload or question."""
    from huggingface_hub import snapshot_download

    try:
        folder = Path(
            snapshot_download(
                model_name, allow_patterns=EMBEDDER_FILE_PATTERNS, local_files_only=True
            )
        )
    except Exception as exc:  # noqa: BLE001 - any failure means the model is not usable here
        raise ModelsMissingError(MODELS_MISSING) from exc
    # An interrupted download can leave a folder with some files; it needs the settings and
    # the weights to be usable (D-076).
    if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
        raise ModelsMissingError(MODELS_MISSING)


# BGE v1.5 recommends this instruction for short retrieval queries (not for passages).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class BgeEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self._model = None
        self.dim = 384

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
            self.dim = self._model.get_embedding_dimension()
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([BGE_QUERY_INSTRUCTION + text])[0]


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic, fast, and similar texts score higher."""

    def __init__(self, dim: int = 64) -> None:
        self.name = f"fake-hash-{dim}"
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
