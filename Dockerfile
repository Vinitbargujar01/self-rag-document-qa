# Self-RAG Document Q&A in one container (Phase 9, D-080).
#   docker compose up --build        then open http://localhost:8501 and enter your own key.
# The API listens on the container's own 127.0.0.1 (its host and token rules are unchanged);
# only the UI port is published, and only to this computer (compose.yaml).
FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

# A non-root user owns the data folder (the volume copies its owner) and the model cache.
RUN useradd --create-home --uid 1000 selfrag \
 && mkdir -p /data /opt/hf \
 && chown selfrag:selfrag /data /opt/hf

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1

# Dependencies first, so a code change does not reinstall them. Linux gets the CPU build of
# torch from the lockfile (no NVIDIA libraries).
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .

# The app reads the local model from this cache only, offline; the key is never set here.
ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/opt/hf \
    SELFRAG_STORAGE_DIR=/data \
    SELFRAG_USAGE_DB_PATH=/data/llm.sqlite

USER selfrag

# The embedding model (BGE-small, about 130 MB) is downloaded once, here, at build time.
RUN HF_HUB_OFFLINE=0 python scripts/fetch_models.py

ENV HF_HUB_OFFLINE=1

EXPOSE 8501
CMD ["/app/docker/start.sh"]
