# Phase 9 design: delivery (Docker, README, publishing)

Status: draft for the owner's approval (2026-12-05; builder check done, its findings folded in). Spec: docs/SPEC.md working agreement,
phase 9 ("Docker, and a README with architecture, setup and evaluation results"); D-075 (one
user per install, people run their own copy with their own key); D-077 (4) (publishing the
repository is planned inside Phase 9, the owner's yes before any push).

## Intent and the why
The app is finished and reviewed (D-079). Phase 9 makes it something another person can read
and run. Owner's choice (2026-12-04): the GitHub page serves **both** kinds of reader:
1. **Someone judging the work** (recruiter, developer): what the app does, how it works, and
   the measured results, including the misses, in the first screens of the README.
2. **Someone who wants to try it**: install Docker, one command, open the browser, paste their
   own Gemini key.

## Goals
- G1. `docker compose up --build` on a clean machine starts the app; the UI is at
  http://localhost:8501; the user enters a key in the existing key panel (D-066).
- G2. The image works with no network for everything except Gemini: the BGE model is inside the
  image; uploading and indexing a file needs no key and sends 0 requests.
- G3. Documents and chats survive `docker compose down` / `up` (a named volume).
- G4. A README that a judging reader understands in five minutes and a trying reader follows
  without help; every number in it is copied from a tracked report (`docs/learning/phase-7.md`
  and friends) and checked against it.
- G5. The repository is ready to be public: no secrets, no personal paths in the current files,
  a license, and a fresh clone builds and passes the offline tests.
- G6. Published to GitHub as a public repository under `Vinitbargujar01`, **by the owner in
  Terminal** (`.claude/settings.json` denies `git push`), after the phase is approved and merged.

## Non-goals
- No change to app behaviour, prompts, graph, retrieval or the security rules of the API.
- No prebuilt image in a registry (Docker Hub, GHCR): users build locally. Can be added later.
- No CI (GitHub Actions): a new service; offer it after publishing if the owner wants it.
- No fixes for the recorded quality misses (D-072, D-074, D-078); the README reports them.
- No history rewrite (see "Personal data" below).
- No new runtime libraries. Build-time only: the official `uv` binary in the Dockerfile (uv is
  already the project's tool) and the PyTorch CPU package index (owner's yes, 2A).

## Anti-goals (a failure even if it works)
- The API port reachable from outside the container, or its 127.0.0.1/token rules loosened.
- A key anywhere in the image, the compose file, logs or the volume.
- README numbers that differ from the reports, or a README that hides the missed targets.
- An image that downloads a model on first start, or that needs a GPU.
- A Mac setup that changes: `uv sync`, the lockfile's macOS packages, `scripts/run_app.sh` and the
  1520 offline tests stay as they are.

## Constraints
- CLAUDE.md: one branch (`phase-9-delivery`, owner's yes), staged list before every commit,
  no Gemini requests without a stated maximum and a yes, learning mode (goal, glossary,
  `docs/learning/phase-9.md` with checkpoint questions).
- Python 3.11, the existing `uv.lock`; `HF_HUB_OFFLINE=1` at runtime.
- Free tier: Google may use what is sent with a free key; the README warns about private files.

## Approaches considered (owner picked 1A and 2A, 2026-12-04)
**How it runs.**
- **1A (picked): one container** running the API (127.0.0.1:8765 inside the container, as today)
  and the UI (listening on the container's network, published to the host's 127.0.0.1:8501
  only). The API's host and token rules stay untouched, since the UI calls it from inside the
  same container.
- 1B: two containers. Rejected: the API would have to accept another host and share the token
  across containers, which is more security code for no gain to a single user.

**Image size.**
- **2A (picked): CPU-only PyTorch on Linux.** The lockfile gets the official PyTorch CPU index
  for `sys_platform == 'linux'` only (`[tool.uv.sources]` + an explicit `[[tool.uv.index]]`);
  macOS resolution is unchanged. The first estimate was 1.5 to 2.5 GB; **measured in Task 5:
  about 3.5 GB on disk** (the Python packages alone are 2.2 GB, torch 693 MB).
- 2B: keep PyPI torch: 43 NVIDIA packages on Linux (a rough estimate of 6 to 8 GB, never
  measured). Rejected for download size.

## Design

### 9.1 Docker
- **Dockerfile** (repo root): `python:3.11-slim` base; `uv` copied from its official image at a
  pinned version; `uv sync --frozen --no-dev` (dependencies first, then the code, for layer
  caching); BGE fetched at build time with `scripts/fetch_models.py` into a fixed `HF_HOME`
  inside the image; runtime env `HF_HUB_OFFLINE=1`, `SELFRAG_STORAGE_DIR=/data` and
  **`SELFRAG_USAGE_DB_PATH=/data/llm.sqlite`** (builder check: the daily request counter
  defaults to `<project>/storage/llm.sqlite`, `app/config.py:180`, which in a container is
  outside the volume, not writable by the non-root user, and lost on `down`; the setting moves
  it into the volume with no code change, so the 450 stop survives restarts); runs as a
  non-root user; no `ENV` or `ARG` holding a key.
- **Architectures (Claude's call):** the image must build on `linux/arm64` (Docker on Apple
  Silicon, the owner's Mac) and `linux/amd64` (most other machines). The `[tool.uv.sources]`
  markers use `sys_platform` and, if needed, `platform_machine` (the CPU index names x86_64
  wheels `+cpu`, arm64 wheels without a suffix). Both are resolved in the lockfile; arm64 is
  built and run natively, amd64 is built once under emulation. **Fallback rule:** if the CPU
  index has no torch 2.15.0 for Python 3.11 on either architecture, stop and ask the owner
  (changing torch's version would change the Mac lock, an anti-goal).
- **Start script** for the container (new file, e.g. `docker/start.sh`): creates the empty app
  folder on first start (`seed_app_storage.py --or-empty` has no `storage/` to copy, so it is
  empty), starts the API on 127.0.0.1:8765 with the key variables unset, waits for `/health`
  with the token, starts Streamlit with `--server.address 0.0.0.0` (the command-line flag
  overrides `.streamlit/config.toml`, which stays 127.0.0.1 for the Mac), and exits when either
  process exits so Docker sees the failure. `run_app.sh` is not reused: it needs `lsof`, `open`
  and `uv run`, and its port checks make no sense in a container.
- **compose.yaml**: one service; `ports: "127.0.0.1:8501:8501"` (host-only); named volume
  `selfrag-data:/data`; `init: true` so `docker compose down` stops both processes cleanly; a
  healthcheck on Streamlit's `/_stcore/health`; no `env_file`, no key variable.
- **.dockerignore**: `.env*` (except `.env.example`), `/storage`, `/appdata`, `.venv`, `.git`,
  `eval/results`, caches, `.claude`, `.superpowers`, `.vscode`; tests and docs are not needed in
  the image. `eval/*.py` must stay in: `scripts/seed_app_storage.py:23` imports
  `eval.baseline_run`.
- **Key:** only through the UI key panel (memory only, D-066). The `.env` fallback of
  `run_app.sh --env-key` is not offered in Docker (a key in a compose file is the easiest one to
  leak); Mac users keep it.

### 9.2 README
Order (judging reader first, trying reader second):
1. One paragraph: what it is, what makes it different (every answer verified before it is shown,
   citations checked in code, a reflection trace), and a screenshot of the UI.
2. Quick start with Docker (4 steps), then how to get a free Gemini key, the daily limit the app
   enforces (stops at 450 of 500) and the free-tier privacy warning.
3. How it works: a Mermaid diagram of the graph (GitHub renders Mermaid; no new tool), one line
   per node, the routing caps, and where data lives (SQLite + FTS5, Chroma, local BGE).
4. Evaluation results: the Phase 7 table (`selfrag_full` 73/83 vs naive 69 vs vector-only 70;
   hit@5, MRR, held-back 13/18), the D-040 targets met (13 of 16) and **the three missed** (pass
   overall 73 vs 75, overview 0.60 vs 0.70, judge agreement 0.80 vs 0.85), and how the numbers
   were made (self-judged by the same model family, synthetic corpus, hand check written by
   Claude, D-072).
5. Known limits and recorded gaps: the daily counter is per install (running the Mac app and
   Docker with the same key gives two counters against one Google limit), RAGAS not run, LangSmith supported by a flag but off,
   single user without login, English only, no OCR, the empty-conversation gap (D-079), soft
   question deadline.
6. Run without Docker (uv, `fetch_models.py`, `run_app.sh`), tests and lint commands.
7. Project layout, how it was built (phases, `docs/learning/`, `docs/decisions.md`; built with
   Claude Code, stated plainly), license.

### 9.3 Making the repository public
- Remove the two personal paths in current files (`docs/learning/phase-8.md:107`,
  `docs/plans/phase-5.md:19`); re-scan the whole history for key-shaped strings (2026-12-04: all
  12 are `AIzaFAKE…` test keys) and for emails (only the GitHub no-reply address).
- Add a `LICENSE` file: **MIT** (owner, 2026-12-05), copyright line with the owner's name as
  in the git author (`Vinit Bargujar`); the README's license line says MIT.
- Repository: **`Vinitbargujar01/self-rag-document-qa`** (owner, 2026-12-05), URL
  `https://github.com/Vinitbargujar01/self-rag-document-qa`; used in the README's clone command
  and links.
- **Fresh-clone check before publishing:** `git clone` the merged `main` into a scratch folder,
  run the offline tests there, and `docker compose up --build` from it.
- Publishing, after the phase is approved and merged: the owner runs one `gh repo create
  … --public --source . --push` command in Terminal (push `main` only), then `gh repo view` and
  a look at the rendered README.

### Checks (each a command)
- Offline suite on the Mac unchanged and passing; ruff clean; spec OK.
- New offline tests (static, no Docker needed): `.dockerignore` excludes secrets and runtime
  data; compose publishes only `127.0.0.1:8501`, has no key variable or `env_file`; the
  Dockerfile sets `HF_HUB_OFFLINE=1`, a non-root user and no key; the start script unsets the
  key variables and binds the API to 127.0.0.1; `.streamlit/config.toml` still says 127.0.0.1.
- After `uv lock`, the macOS packages and their versions are unchanged (compare
  `uv export` for macOS before and after); `uv sync` on the Mac changes nothing. (The lockfile
  diff itself is large: torch splits into two entries, `resolution-markers` change, and the
  NVIDIA and triton packages leave.)
- The daily counter lives in the volume: a static test checks the Dockerfile sets
  `SELFRAG_USAGE_DB_PATH` under `/data`, and the down/up check shows `llm.sqlite` survives.
- Docker checks (network for the build only, 0 Gemini requests): build succeeds; image size
  reported; `curl 127.0.0.1:8501/_stcore/health` ok; port 8765 not reachable from the host; no
  key variable in the container's environment; the container starts and indexes an upload with
  `network_mode: none` (proves the model is inside); data survives down/up.
- README: every number checked against its source by a listed grep; links resolve.
- Optional live check by the owner (a stated maximum, a separate yes): key in the Docker UI,
  one summary and one question.

## Personal data (Claude's call, owner can override)
Old commits keep the two paths; they show only the Mac user name, which matches the public
GitHub name. Rewriting history would change every commit hash that the docs cite, so the
current files are cleaned and history is left alone. `.claude/settings.json` stays public: it
only holds the project's guardrails (deny reading `.env`, deny `git push`).

## Left to the builder
Exact base image tag and uv version; whether the start script is bash or Python; healthcheck
timings; README wording and screenshot; the exact glossary terms; how the static tests parse
YAML (no new library: read it as text if PyYAML is not already installed).
