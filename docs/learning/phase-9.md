# Phase 9: Delivery (Docker, README, publishing)

Plan: [../plans/phase-9.md](../plans/phase-9.md), design: [../plans/phase-9-design.md](../plans/phase-9-design.md). Decision: D-080.

## Goal (5 sentences)
Phase 9 makes the finished app something other people can read and run. Docker packs the app, its Python packages and the local BGE model into one image, so `docker compose up --build` starts it on any machine with Docker, and the only thing the user supplies is their own Gemini key in the UI. The README tells a judging reader what the app does, how it works and what was measured, including the three missed targets, and tells a trying reader how to start it. The repository is cleaned (no personal paths, no keys, an MIT license) and checked from a fresh clone before the owner publishes it as a public GitHub repository. App behaviour, prompts, the graph and the API's security rules do not change.

## New terms
Docker image, container, volume, Docker Compose, `.dockerignore`, port publishing, package index (CPU wheel), start script, init process, Mermaid, MIT license, fresh clone (see the glossary).

## Group 9.1: Docker (built and checked 2026-12-05, 0 Gemini requests)

Commits: `211e056` (Task 1), `e638e90` (Task 2), `5aa7de9` (Task 3), `f70502b` (Task 4); Task 5 findings and fixes are in the group commit.

### (a) What was built
- **CPU-only PyTorch on Linux** (`pyproject.toml`, `uv.lock`): torch is a direct dependency (`>=2.15.0,<2.16`) with Linux taking `2.15.0+cpu` from PyTorch's CPU index; the lock lost every NVIDIA package and triton. The Mac's installed packages are identical before and after (`uv pip freeze` diff empty).
- **`Dockerfile` and `.dockerignore`**: `python:3.11-slim-bookworm`, uv 0.13.10, the locked packages, the BGE model fetched at build time into `/opt/hf`, a non-root user `selfrag` who owns `/data`, the project's Python first on `PATH`, `HF_HUB_OFFLINE=1`, no key anywhere, no uv cache left in the image.
- **`docker/start.sh`**: unsets the key variables, creates an empty app folder on the first start, removes the old token, starts the API on the container's own `127.0.0.1:8765`, waits until it is healthy, starts the UI on `0.0.0.0:8501`, and exits when either program stops.
- **`compose.yaml`**: one service `app`, image `self-rag-document-qa:local`, port `127.0.0.1:8501:8501` only, volume `selfrag-data:/data`, `init: true`, a Python health check with a 90 s start period; no environment, no env file.
- **`scripts/docker_smoke.py`**: uploads a small unique file, waits until it is indexed, deletes it; 0 requests. A line for it and for `docker compose up --build` in `CLAUDE.md`.
- **`tests/unit/test_docker_files.py`** (25 tests) and **`tests/integration/test_docker_smoke.py`** (7 tests).

### (b) Why this design
One container keeps the API where it is today (reachable only from inside, with its host and token rules unchanged), so Docker adds no security code; only the UI port is opened, and only to this computer. The model is baked in, so the image never downloads anything at run time and works with no network. The daily request counter lives in the volume, so the 450-request stop survives a restart. The start script removes the stale token first, because the volume keeps the last run's token and the UI would otherwise read it before the API writes a new one.

### (c) How to run
    docker compose up --build            # then open http://localhost:8501 and enter your own key
    docker compose exec app python scripts/docker_smoke.py     # SMOKE OK, 0 requests
    docker compose down                  # keeps your data;  down -v  also deletes it

### (d) Test, lint and Docker check output (2026-12-05)
- Offline suite: **1552 passed, 2 deselected** (1520 at the start); ruff and format clean; spec OK; `uv lock --check` OK; `docker compose config -q` valid; `docker build --check`: no warnings.
- **Size:** 3.48 GB on disk (arm64), 3.66 GB (amd64). The plan's estimate (1.5 to 2.5 GB) was too low: the Python packages are 2.2 GB (torch 693 MB, pyarrow 156, transformers 129, kubernetes 126). The first build was **5.84 GB** because uv's download cache (1.76 GB) stayed in the layer: found by measuring, fixed test first (`UV_NO_CACHE=1`).
- **Started:** healthy after about 15 s; UI `GET /_stcore/health` -> `ok` from the host; API port 8765 from the host: not reachable (`http 000`).
- **No key:** `env | grep -c -E "GOOGLE_API_KEY|GEMINI_API_KEY"` in the container -> `0`; none in the image's own environment either; programs run as `selfrag`.
- **Smoke check:** `SMOKE OK`, twice in a row (the second run reuses the collection); memory 547 MiB after an upload (Docker has 8 GB here).
- **No network** (`docker run --network none`, name resolution fails inside): `SMOKE OK`, so the model really is in the image.
- **Restart:** a document and its chunks survived `docker compose down` and `up`; the API token was new (`pNveV6...` then `n0WFqB...`); `llm.sqlite` (the counter) present in the volume.
- **Crash:** `docker compose kill` while a 41-passage PDF was indexing: after the restart it showed `processing` for a moment, the log said "1 jobs recovered", and 20 s later it was `ready` with 41 chunks.
- **Effective Streamlit settings in the container:** `maxUploadSize = 50`, `gatherUsageStats = false`, `primaryColor = "#4F46E5"`; log lines mentioning an uploaded file name: 0.
- **Stop logic** (stand-in programs in the real base image, bash 5.2): UI exits 0 -> container exits 1; UI crashes 3 -> 3; API crashes 7 -> 7; `docker stop` -> exits 143 in under a second.
- **amd64** (built under emulation): build succeeded; `import torch` in it prints `2.15.0+cpu`. Only arm64 was run as a full app; the README must say so.
- Cleaned up: test volume, offline test volume and the amd64 image removed.

### (e) Design rules covered
Docker does not touch the code paths that rules 19 (document text is data) and 20 (no cross-user retrieval) test, so their tests are unchanged. The API's token and host rules (D-066) are untouched, and a test keeps `.streamlit/config.toml` at 127.0.0.1. Rule 21: the container log holds no file name (0 lines). The key rules of D-066: no key in the image, compose file or environment (static tests plus the live `env` check).

### (f) What to check by hand
1. Open http://localhost:8501 in a browser after `docker compose up --build`: the page loads with the Clean Pro theme, the upload box says 50 MB, and the key panel is there.
2. Enter nothing, upload one of the sample files from `eval/corpus/` (through the UI, never opened in an editor): it becomes `ready` with no key.
3. `docker compose down`, then `up` again: the file is still listed.
4. `docker compose logs` shows only `URL: http://localhost:8501` and no "External URL" line. (The first run printed your public IP there; the review found that Streamlit had asked a third party, checkip.amazonaws.com, for it on every start, and `--browser.serverAddress localhost` now stops that.) The port is published to 127.0.0.1 only: `curl` from another device on your network to your IP and port 8501 fails.

### (g) Fresh review of the group (2026-12-05, read-only reviewer on the most capable model)
Verdict "with fixes": no Critical; every plan Review Focus item (stale token, volume owner, stop during processing, Streamlit config, memory) and every anti-goal held.
- **Important, fixed test first:** Streamlit contacted checkip.amazonaws.com on every start (headless + address 0.0.0.0) and wrote the user's public IP in the log. Test `test_start_script_streamlit_does_not_look_up_the_public_ip` RED, then `--browser.serverAddress localhost` GREEN; rebuilt, started with no network: log shows only `URL: http://localhost:8501`, 0 External URL lines, smoke check OK. The report's wording about it ("only its own message") was wrong and is corrected; (e)'s rule numbers were also wrong and are corrected.
- **Minor, deferred (the owner decides which to fix):** (1) trap installed only after the UI starts, so a `down` during the API wait skips the clean stop; (2) a dead API prints "did not start in time" and loses its exit code, and the "90 s" wait is not a true deadline; (3) a graceful `down` can outlast Docker's 10 s grace while a large PDF is indexing (consider `stop_grace_period: 30s`; only `kill` was measured, not `down` mid-job); (4) the model is downloaded again after every code change and its revision is not pinned; (5) editing `README.md` invalidates the 2.2 GB dependency layer; (6) `.dockerignore` matches `.env`, `.DS_Store` only at the project root, and does not mirror `*.sqlite`/`*.db` (a nested `.env` would enter the image); (7) some static tests are looser than they look and the stop logic was verified by hand only; (8) a failed delete in the smoke script can hide the first error; (10) the health check sees only the UI.

## Group 9.2: README and publishing prep (not started)

### (a) What was built
### (b) Why this design
### (c) How to run
### (d) Test and lint output, history scan, fresh-clone check
### (e) Design rules covered
### (f) What to check by hand

## Phase summary and checkpoint questions (written at the end of the phase)
