# Phase 9 (Delivery) Implementation Plan

> **For agentic workers:** Execution needs the owner's explicit exception for Phase 9 (the
> standing rule allows only TDD and verification-before-completion; earlier phases got
> executing-plans and one requesting-code-review per group by exception). Once granted: use
> superpowers:executing-plans task by task, with superpowers:test-driven-development on every
> code task and superpowers:verification-before-completion before every "done"; the per-group
> fresh reviews use superpowers:requesting-code-review. Steps use checkbox (`- [ ]`) syntax.
> Any step that says commit, branch, merge or push: stop and ask the owner.

**Revision 2 (2026-12-05, owner: "review the plan and refine it"):** checked against the code;
torch made a direct dependency (Task 1), `HF_HOME` fixed for build and runtime, the smoke check
keeps one `smoke-check` collection (no collection delete exists), service and image names
pinned, fresh-clone rule for tests that need ignored data, model-first note for tests, scan
and history checks tightened, CLAUDE.md command line added.

**Revision 3 (2026-12-05, owner: "review again"):** venv on the container's `PATH` (Tasks 3, 5 and
8 call bare `python`), Task 1's tests all written before the code, fresh-clone check now also
fetches the model into an empty cache, README daily-stop number sourced from `app/config.py`,
healthcheck start period, Docker-running and disk check, CLAUDE.md edit flagged for the owner,
network and 0-request statements made consistent. **Verified, not just read (2026-12-05):** the
CPU wheels exist for both processor types; the lock change works on a scratch copy and leaves the
Mac's 143 packages unchanged; Docker 29 and buildx run, 22 GB disk free, 8 GB for Docker.

**Goal:** Anyone can judge the project from its README and run their own copy with
`docker compose up --build`, and the repository is ready to publish as
`Vinitbargujar01/self-rag-document-qa` (MIT).

**Architecture:** Two groups on branch `phase-9-delivery`, each ending with a fresh review and
the owner's approval: 9.1 Docker (one container: API on the container's 127.0.0.1, UI published
to the host's 127.0.0.1:8501; CPU-only PyTorch on Linux; BGE inside the image; one named volume
`/data`), 9.2 README and publishing (README, MIT license, public-repo hygiene, fresh-clone
check). Publishing itself is Task 11, run by the owner after the merge. App behaviour does not
change.

**Tech Stack:** Docker 29 / Compose, `python:3.11-slim`, uv (official binary, pinned), PyTorch
CPU index (Linux only), Mermaid (rendered by GitHub), pytest, `gh`. No new runtime libraries.
Tests may use PyYAML (6.0.4, already installed as a dependency of a dependency) and `tomllib`.

**Spec:** [phase-9-design.md](phase-9-design.md) (read it first), SPEC.md (working agreement,
phase 9), CLAUDE.md, D-066, D-075, D-077, D-079.

## Global Constraints
- Offline tests: `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q` (1520 passed, 2 deselected at the start).
- Lint: `uv run ruff check --no-cache . && uv run ruff format --check .`; spec: `uv run python scripts/check_spec.py`.
- 0 Gemini requests anywhere in this phase except the optional Step 3 of Task 8 ("8b": its maximum stated first, its own yes, the owner runs it).
- Network is used only by `uv lock` and `uv sync` (Tasks 1 and 8), `docker build` (Tasks 5 and 8), the model download in Task 8 (Step 1b) and the publish (Task 11); never with a key in the environment.
- Never touch `storage/`, `eval/results/`, `eval/corpus/` (CLAUDE.md), `appdata/` or `.env`.
- The Mac setup is unchanged: same installed packages (`uv pip freeze` equal before and after), `scripts/run_app.sh` and `.streamlit/config.toml` (`address = "127.0.0.1"`) untouched.
- API inside the container: `127.0.0.1:8765`, host and token rules unchanged (`app/api/main.py:53`, `:123-135`). Host port: `127.0.0.1:8501` only.
- Compose service name `app`, image name `self-rag-document-qa:local` (Task 5 and Task 8 commands use both).
- Settings defaults in `app/config.py` stay unchanged (`tests/unit/test_config.py:147` pins `usage_db_path`); the container changes them only through `SELFRAG_*` environment variables.
- Container env: `HF_HOME=/opt/hf`, `HF_HUB_OFFLINE=1`, `SELFRAG_STORAGE_DIR=/data`, `SELFRAG_USAGE_DB_PATH=/data/llm.sqlite`; no `GOOGLE_API_KEY`/`GEMINI_API_KEY` anywhere in Dockerfile, compose file or start script except as `env -u`/`unset`.
- Repo URL `https://github.com/Vinitbargujar01/self-rag-document-qa`; license MIT, `Copyright (c) 2026 Vinit Bargujar`.
- Commits: stage, show `git status --short` and the staged list, wait for the owner's OK.

## Review Focus
1. **A stale token after a restart:** `/data/.token` from the last run survives in the volume;
   if the UI reads it before the API writes a fresh one, every UI call fails 403. Expected: the
   start script removes `.token` before starting the API and waits for `/health` with the new
   one (as `run_app.sh:44` does). Static test in Task 3; restart check in Task 5.
2. **The volume is owned by root:** a new named volume copies the ownership of the image's
   `/data`; if the image has no `/data` owned by the non-root user, the first write fails.
   Expected: the Dockerfile creates `/data` owned by that user. Static test in Task 2; write
   check in Task 5.
3. **`docker compose down` while a document is processing:** expected: on the next start the
   existing recovery (`create_from_env`, `app/api/main.py:458`) finishes it or marks it failed;
   it never stays "processing". Check in Task 5.
4. **The Streamlit config missing from the image:** without `.streamlit/config.toml` in the
   working directory, the upload limit falls back to 200 MB (the server allows 50), usage
   statistics are sent and the theme is lost. Expected: the config is copied and the working
   directory is the project root. Static test in Task 2; check in Task 5.
5. **A small Docker memory limit:** expected: the README states the measured memory (Task 5,
   `docker stats`) and a minimum; an out-of-memory exit shows up as the container stopping,
   which the healthcheck and `docker compose ps` make visible. README test in Task 6.

---

## Group 9.1: Docker (0 Gemini requests)

### Task 0: Branch, docs, decision
**Files:** Create `docs/learning/phase-9.md`; Modify `docs/learning/glossary.md`, `docs/decisions.md`, `docs/PROGRESS.md`; add `docs/plans/phase-9-design.md`, `docs/plans/phase-9.md`.

- [ ] **Step 1:** Ask the owner for a yes to create `phase-9-delivery` from `main` (`17f3f12` or later); create it.
- [ ] **Step 2:** `docs/learning/phase-9.md`: goal in 5 sentences or fewer, new terms, empty sections (a)-(g) per group.
- [ ] **Step 3:** Glossary, one line each: Docker image, container, volume, Docker Compose, `.dockerignore`, port publishing, package index (CPU wheel), start script / entrypoint, init process, Mermaid, MIT license, fresh clone.
- [ ] **Step 4:** D-080: Phase 9 design approved (owner 2026-12-05, "approve"); owner picks 1A, 2A, MIT, `self-rag-document-qa`; builder-check call (counter moved to `/data`); links both plan files. PROGRESS RESUME HERE line.
- [ ] **Step 5:** Full suite, lint, spec; stage; show list; commit after OK.

### Task 1: CPU-only PyTorch on Linux
**Files:** Modify `pyproject.toml`, `uv.lock`; Test `tests/unit/test_docker_files.py` (new, shared by Tasks 1-4).

- [ ] **Step 1:** Record the Mac baseline: `uv pip freeze > <scratchpad>/freeze-before.txt`.
- [ ] **Step 2:** Tests: `test_torch_is_a_direct_dependency` (a `[project].dependencies` entry starting with `torch` and pinning `>=2.15.0,<2.16`); `test_linux_torch_comes_from_the_cpu_index`: `tomllib` reads `pyproject.toml`; `tool.uv.sources.torch` has `index == "pytorch-cpu"` and a marker containing `sys_platform == 'linux'`; `tool.uv.index` has an entry named `pytorch-cpu`, url `https://download.pytorch.org/whl/cpu`, `explicit = true`. Test `test_lock_has_no_gpu_packages`: `uv.lock` contains no `name = "nvidia-` and no `name = "triton"`. RED.
- [ ] **Step 3:** torch is today only a dependency of `sentence-transformers` (`uv.lock:2214`), and `[tool.uv.sources]` applies only to direct dependencies, so first add `"torch>=2.15.0,<2.16"` to `[project].dependencies` (not a new library: the locked version, made direct; recorded in D-080). Then add the source and index; run `uv lock` without `--upgrade` (network: PyPI and the PyTorch index). **Already proven on a scratch copy (2026-12-05, repo untouched):** with exactly `[tool.uv.sources] torch = { index = "pytorch-cpu", marker = "sys_platform == 'linux'" }` and an explicit index `https://download.pytorch.org/whl/cpu`, `uv lock` succeeds; the lock keeps `torch 2.15.0` for the Mac and adds `torch 2.15.0+cpu` for Linux; the NVIDIA and triton entries disappear (0 left); `uv sync --frozen --no-dev --dry-run` lists the same 143 packages before and after; no `platform_machine` marker is needed (the CPU index has `2.15.0+cpu` wheels for cp311 on both `manylinux_2_28_aarch64` and `manylinux_2_28_x86_64`). The task repeats these checks in the real repo.
- [ ] **Step 4:** GREEN; `uv sync` then `uv pip freeze > <scratchpad>/freeze-after.txt`; `diff` the two: empty. `uv lock --check`: ok. Full suite, lint.
- **Fallback rule:** if `uv lock` cannot keep torch 2.15.0 for Python 3.11 on both `linux/arm64` and `linux/amd64`, or the freeze diff is not empty, revert `pyproject.toml` and `uv.lock` and stop for the owner.
- [ ] **Step 5:** Stage; show list; commit after OK.

### Task 2: Dockerfile and .dockerignore
**Files:** Create `Dockerfile`, `.dockerignore`; Test `tests/unit/test_docker_files.py`.

**Interfaces:** Produces an image whose working directory is the project root (`/app`), user `selfrag` (non-root), `/data` owned by it, BGE under `HF_HOME=/opt/hf`, command `docker/start.sh` (Task 3).

- [ ] **Step 1:** Tests (read the files as text): `test_dockerignore_keeps_secrets_and_data_out` (lines include `.env`, `.env.*`, `!.env.example`, `storage`, `appdata`, `.venv`, `.git`, `eval/results`, `.claude`, `.superpowers`, `.vscode`; and no line that would exclude `eval/*.py`, `scripts`, `app` or `.streamlit`); `test_dockerfile_runtime_env` (`HF_HOME=/opt/hf`, `HF_HUB_OFFLINE=1`, `SELFRAG_STORAGE_DIR=/data`, `SELFRAG_USAGE_DB_PATH=/data/llm.sqlite`; `HF_HOME` is set before the `fetch_models.py` line, so the build writes where the app reads: `ensure_local_models`, `app/ingestion/embed.py:21`, looks in the cache only); `test_dockerfile_has_no_key` (no `GOOGLE_API_KEY`/`GEMINI_API_KEY` in any `ENV` or `ARG` line); `test_dockerfile_runs_as_non_root_with_data_owned` (a `USER` line that is not root; `/data` created and `chown`ed to that user before `USER`); `test_dockerfile_bakes_the_model` (a `RUN` calls `scripts/fetch_models.py`); `test_dockerfile_puts_the_venv_on_path` (an `ENV PATH` line starts with `/app/.venv/bin`, so the bare `python` and `uvicorn` in the start script and in Tasks 5 and 8 are the project's); `test_dockerfile_copies_streamlit_config` (`.streamlit` copied; `WORKDIR /app`). RED.
- [ ] **Step 2:** Write the Dockerfile: base `python:3.11-slim` (pinned tag), `COPY --from=ghcr.io/astral-sh/uv:<pinned>`, `uv sync --frozen --no-dev --no-install-project` on `pyproject.toml` + `uv.lock` first, then the code; `fetch_models.py` with `HF_HUB_OFFLINE=0` at build only; `ENV` lines above plus `PATH=/app/.venv/bin:$PATH`; `UV_PYTHON_DOWNLOADS=never` (use the image's Python 3.11); non-root user with a home folder (Streamlit writes to `~/.streamlit`); `EXPOSE 8501`; `CMD ["docker/start.sh"]`. GREEN.
- [ ] **Step 3:** Full suite, lint. Stage; show list; commit after OK (or together with Task 3 if the owner prefers one Docker commit).

### Task 3: Start script
**Files:** Create `docker/start.sh` (executable); Test `tests/unit/test_docker_files.py`.

**Interfaces:** Consumes `scripts/seed_app_storage.py --dest /data --or-empty`, `app.api.main:create_from_env`, `app/ui/streamlit_app.py` (reads `SELFRAG_STORAGE_DIR`, `SELFRAG_API_URL`). Produces: API `127.0.0.1:8765`, UI `0.0.0.0:8501`; exit code non-zero when either process exits.

- [ ] **Step 1:** Tests: `test_start_script_unsets_keys` (`unset GOOGLE_API_KEY GEMINI_API_KEY` or `env -u` on both process lines); `test_start_script_binds_api_to_loopback` (`--host 127.0.0.1 --port 8765`; no `0.0.0.0` on the uvicorn line); `test_start_script_ui_listens_for_docker` (`--server.address 0.0.0.0 --server.port 8501`); `test_start_script_removes_stale_token_before_api` (the `rm -f` of `.token` comes before the uvicorn line; Review Focus 1); `test_start_script_parses` (`bash -n docker/start.sh` returns 0); `test_streamlit_config_still_local` (`.streamlit/config.toml` `server.address == "127.0.0.1"`). RED.
- [ ] **Step 2:** Write `docker/start.sh` (`set -euo pipefail`): seed if `/data/app.sqlite` is missing; `rm -f /data/.token`; start the API in the background with the venv's `uvicorn --factory app.api.main:create_from_env` (no `uv run` at runtime); wait up to 60 s for `/health` with the token (Python one-liner with `httpx`, no curl in the image); start Streamlit with `SELFRAG_API_URL=http://127.0.0.1:8765`; `wait -n`, then stop the other and exit with the first's code. GREEN.
- [ ] **Step 3:** Full suite, lint. Stage; show list; commit after OK.

### Task 4: Compose file and container smoke check
**Files:** Create `compose.yaml`, `scripts/docker_smoke.py`; Modify `CLAUDE.md` (Commands: one line each for `docker compose up --build` and the smoke command; this edits the owner's instruction file, so the staged list calls it out and the owner confirms it); Test `tests/unit/test_docker_files.py`, `tests/integration/test_docker_smoke.py`.

**Interfaces:** `scripts/docker_smoke.py [--url http://127.0.0.1:8765] [--folder /data]`: reads the token, uses the collection named `smoke-check` (creates it if `GET /collections` does not list it; the API has no collection delete, so one empty collection stays), uploads a generated 3-paragraph text file (no domain words, rule 14), waits until it is `ready` (timeout 120 s), deletes that document (`DELETE /documents/{id}`), prints `SMOKE OK` and exits 0; any failure prints one line and exits 1. Sends no Gemini request (no summary, no question). Function `run_smoke(client: httpx.Client, token: str) -> None` raises `SmokeError` on failure; the CLI reads the token from `<folder>/.token` and builds the client (base URL `--url`, so the Host header is 127.0.0.1). The test passes `tests/api_helpers.TOKEN` and the client from `build_client(...)`.

- [ ] **Step 1:** Tests: `test_compose_publishes_only_loopback_8501` (`yaml.safe_load`: one service named `app`, image `self-rag-document-qa:local`; `ports == ["127.0.0.1:8501:8501"]`); `test_compose_has_no_key_or_env_file` (no `env_file`, no key variable in `environment`); `test_compose_volume_and_init` (`selfrag-data:/data`, top-level volume `selfrag-data`, `init: true`, a healthcheck on `/_stcore/health` that runs a `python -c` one-liner, because `python:3.11-slim` has no `curl`, with a `start_period` of at least 60 s, since the model loads on the first start). Integration test `test_smoke_against_the_test_app`: `run_smoke(client, TOKEN)` against the in-process test app (`tests/api_helpers.build_client`, fake embeddings) passes and leaves no document; run twice, it reuses `smoke-check` (no 409); `test_smoke_reports_a_wrong_token`: `run_smoke(client, "wrong")` raises `SmokeError`. RED.
- [ ] **Step 2:** Write `compose.yaml` and `scripts/docker_smoke.py`. GREEN.
- [ ] **Step 3:** Full suite, lint. Stage; show list; commit after OK.

### Task 5: Docker checks (manual commands, 0 Gemini requests)
Record every command's output in `docs/learning/phase-9.md` (group 9.1, d).

- [ ] **Step 0:** `docker info` answers (Docker Desktop is running) and at least 10 GB of disk is free (`df -h .`); otherwise stop and tell the owner.
- [ ] **Step 1:** `docker compose build` (native arm64): succeeds; `docker image ls` size recorded. **Measured 2026-12-05:** 3.48 GB on disk (arm64), 3.66 GB (amd64); the plan's target of 2.5 GB was an estimate and too low: the Python packages alone are 2.2 GB (torch 693 MB). The first build was 5.84 GB because uv's download cache stayed in the layer; fixed test first (`UV_NO_CACHE=1`).
- [ ] **Step 2:** `docker compose up -d`; `docker compose ps` healthy; `curl -sf http://127.0.0.1:8501/_stcore/health` → `ok`; `curl -s -m 3 http://127.0.0.1:8765/health` fails (not published).
- [ ] **Step 3:** `docker compose exec app sh -c 'env | grep -c -E "GOOGLE_API_KEY|GEMINI_API_KEY"'` → `0`; `docker compose exec app python scripts/docker_smoke.py` → `SMOKE OK`; `docker stats --no-stream` memory recorded (Review Focus 5).
- [ ] **Step 4:** No network: `docker run -d --name selfrag-offline --network none -v selfrag-offline:/data <image>`, wait for healthy, then `docker exec selfrag-offline python scripts/docker_smoke.py` → `SMOKE OK` (the model is inside); `docker rm -f selfrag-offline` and `docker volume rm selfrag-offline`.
- [ ] **Step 5:** Restart and persistence: create a collection and upload a file in the UI (browser), `docker compose down`, `up -d`: the document is listed, `/data/llm.sqlite` exists, UI calls work (fresh token; Review Focus 1). Then upload a larger file, `docker compose down` while it is processing, `up -d`: it ends `ready` or `failed`, not `processing` (Review Focus 3; if it finishes before the `down`, record that and use the largest file the corpus has, uploaded through the UI, never opened in an editor). Check upload box says 50 MB and the Clean Pro theme shows (Review Focus 4).
- [ ] **Step 6:** amd64 under emulation: `docker buildx build --platform linux/amd64 -t selfrag:amd64 .` succeeds; `docker run --rm --platform linux/amd64 selfrag:amd64 python -c "import torch, sentence_transformers; print(torch.__version__)"` prints `2.15.0+cpu`. If the emulated run (not the build) crashes, record it as "not verified under emulation" and go on: the build succeeding is the check, and the README says amd64 is built but only arm64 was run.
- [ ] **Step 7:** `docker compose down -v` (removes the test documents and the `smoke-check` collection; Task 8b starts from an empty volume).

### Close group 9.1
- [ ] Report sections (a)-(f) for 9.1 in `phase-9.md`; full suite, lint, spec.
- [ ] One fresh review of the group diff (superpowers:requesting-code-review, read-only), focus: the anti-goals of the design and Review Focus 1-5. Fix Important findings test first.
- [ ] Stage; show list; commit after OK. Owner approves group 9.1.

---

## Group 9.2: README and publishing prep (0 Gemini requests, except optional Task 8b)

### Task 6: README
**Files:** Modify `README.md`; Create `docs/images/app.png` (screenshot); Test `tests/unit/test_readme.py`.

- [ ] **Step 1:** Tests: `test_readme_sections_in_order` (headings, in order: what it is, quick start with Docker, Gemini key and privacy, how it works, evaluation results, known limits, run without Docker, tests, project layout, how it was built, license); `test_readme_numbers_match_the_reports`: for each pair in `FACTS = [("73/83", "docs/learning/phase-7.md"), ("13 of 16", ...), ("0.60", ...), ("0.80", ...), ("13/18", ...), ("450 of 500", "app/config.py"), ("50 MB", "docs/decisions.md")]` (checked on 2026-12-05: each string is in its source; the builder lists every number the README states, with its source; the app's own rule in `app/config.py:68` is the source for the daily stop, not `CLAUDE.md`, which is about Claude Code) the string is in both files; `test_readme_graph_lists_every_node`: the names matched by `add_node\(\s*"(\w+)"` in `app/graph/build.py` all appear inside the README's ```` ```mermaid ```` block; `test_readme_local_links_resolve`: every relative link and image path exists in the repo; `test_readme_repo_url_and_license` (the clone URL from Global Constraints; "MIT"); `test_readme_states_the_gaps` (mentions RAGAS, LangSmith, judge agreement, single user, the free-tier privacy warning, the per-install counter, memory needed); `test_readme_tests_need_the_model_first` (the tests section runs `scripts/fetch_models.py` before `pytest`: the `tokenizer` fixture, `tests/conftest.py:64`, loads BGE's tokenizer from the local cache). RED.
- [ ] **Step 2:** Write the README per the design (9.2, order and content). The quick start ends with "try it": the Docker app starts empty, so it points to the 5 synthetic sample documents in `eval/corpus/` (upload them through the UI; never open them in an editor) and lists 3 example questions copied from `eval/golden.jsonl`; a test checks each named file exists and each example question is in the golden set. Results are copied from `docs/learning/phase-7.md`; the missed targets are stated as they are (D-072).
- [ ] **Step 3:** Screenshot: the owner takes one of an existing conversation in the Mac app (`scripts/run_app.sh`, no key needed to view, 0 requests), checks that no key or private text is visible, and saves it as `docs/images/app.png`. GREEN.
- [ ] **Step 4:** Full suite, lint. Stage; show list; commit after OK.

### Task 7: Public-repo hygiene and license
**Files:** Create `LICENSE`; Modify `docs/learning/phase-8.md:107`, `docs/plans/phase-5.md:19`; Test `tests/unit/test_repo_hygiene.py` (extend).

- [ ] **Step 1:** Tests: `test_license_is_mit` (`LICENSE` starts with `MIT License`, contains `Copyright (c) 2026 Vinit Bargujar`); `test_no_personal_paths_in_tracked_files` (`git ls-files`, minus `eval/corpus/` (CLAUDE.md) and files that are not UTF-8 text: no Mac home-folder path; the test builds the search string from two pieces (`"/Us" + "ers/"`) so neither the test file nor these plan files contain it and trip the test themselves; today exactly the two lines this task fixes); `test_no_real_keys_in_tracked_files` (no match for `AIza[0-9A-Za-z_-]{20,}` that does not start with `AIzaFAKE`); `test_no_large_tracked_files` (every tracked file under 5 MB). RED.
- [ ] **Step 2:** Add `LICENSE` (standard MIT text); replace the two paths with project-relative wording. GREEN.
- [ ] **Step 3:** History scan (read-only): `git log --all -p | grep -oE "AIza[0-9A-Za-z_-]{20,}" | grep -vc "^AIzaFAKE"` → `0`; `git log --all --format='%ae%n%ce' | sort -u` → only the GitHub no-reply address (author and committer). Record both in `phase-9.md`.
- [ ] **Step 4:** Full suite, lint. Stage; show list; commit after OK.

### Task 8: Fresh-clone check
- [ ] **Step 1:** `git clone <repo> <scratchpad>/fresh` (branch `phase-9-delivery`); in it: `uv sync`, offline suite, lint. A clone has no `storage/`, `appdata/` or `eval/results/` (all ignored). **Expected:** the same pass count minus tests that skip with a stated reason (as `tests/unit/test_check_demo.py:35` does); **any test that fails** because ignored data is missing is a stranger's first experience: fix it test first (skip with a reason) before going on, and record it.
- [ ] **Step 1b:** The clone passes only because the BGE model is cached on this Mac (`~/.cache/huggingface`), which a stranger does not have. Repeat the model step as the README says it: in the clone, `HF_HOME=<scratchpad>/empty-hf HF_HUB_OFFLINE=0 uv run python scripts/fetch_models.py` (network, about 130 MB), then the suite with that `HF_HOME` and `HF_HUB_OFFLINE=1`: same result.
- [ ] **Step 2:** `docker compose -p selfrag-fresh up -d --build` in the clone; health `ok`; `docker compose -p selfrag-fresh exec app python scripts/docker_smoke.py` → `SMOKE OK`; `down -v`. Record in `phase-9.md`.
- [ ] **Step 3 (8b, optional, its own yes; the owner runs it):** in the Docker UI, enter a key; make the summary of `px114_maintenance_log.txt` (the UI shows its maximum before sending) and ask one question. **Maximum stated before the yes:** summary maximum from `/summary-estimate` + 80 for the question (20 calls x 4 attempts); typical about 8. Check: answer verified with a citation; `docker compose exec app python scripts/usage.py` shows the count in the volume.

### Task 9: Close Phase 9
- [ ] Report (a)-(g) in `docs/learning/phase-9.md`: 3 checkpoint questions, answers withheld; PROGRESS; D-080 results.
- [ ] Full suite, lint, spec; one fresh review of the group 9.2 diff (requesting-code-review, read-only); fix Important findings test first.
- [ ] Stage; show list; commit after OK. Owner approves Phase 9; merge `--no-ff` into `main` on the owner's separate yes.

### Task 10: Pre-publish check on `main`
- [ ] On merged `main`: offline suite, lint, spec; `git status` clean; `git branch` lists the branches that would be pushed (only `main` is pushed).

### Task 11: Publish (the owner runs it in Terminal; its own yes)
- [ ] **Step 1:** Owner runs: `gh repo create Vinitbargujar01/self-rag-document-qa --public --description "Self-RAG document Q&A: every answer verified, with checked citations" --source . --remote origin --push` (pushes the current branch, `main`).
- [ ] **Step 2:** Checks: `gh repo view Vinitbargujar01/self-rag-document-qa --json visibility,defaultBranchRef` → `PUBLIC`, `main`; `git ls-remote origin` lists only `main`; the owner opens the page: README, Mermaid diagram and screenshot render.
- [ ] **Step 3:** PROGRESS line "published" + URL; stage; show list; commit after OK; owner runs `git push`.
