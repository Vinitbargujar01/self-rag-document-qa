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
- **Minor, fixed on the owner's word ("do them", 2026-12-05), each test first:**
  (1) the stop handler is installed before anything starts (`test_a_stop_signal_while_waiting_for_the_api_stops_it`: SIGTERM during the API wait -> exit 143, API stopped);
  (2) a dead API is reported with its own status ("The API stopped before it was ready (status 7)"), and the wait is a real deadline from `$SECONDS` (`API_WAIT_SECONDS`, default 90; the plan said 60, 90 was chosen for a first start on a slow machine) (`test_a_dead_api_is_reported_with_its_own_exit_code`, `test_an_api_that_never_answers_times_out_and_is_stopped`);
  (3) `stop_grace_period: 30s` in `compose.yaml` (`test_compose_gives_a_running_job_time_to_stop`); measured: `docker compose stop` while a 41-passage PDF was indexing took 1 s, exit 143, and the file was `ready` after the restart, so the longer period is a margin and was not needed in this run;
  (6) `.dockerignore` now matches `.env`, `.env.*`, `.DS_Store`, `*.sqlite*` and `*.db` at any depth (`test_dockerignore_matches_secrets_and_databases_at_any_depth`); checked with a real `docker build` on stray files: nested `.env`, `.env.local`, `.env.production`, databases and `.DS_Store` stay out, `.env.example` and `app/storage` (code) stay in.
- **Minor, left as they are (recorded):** (4) the model is downloaded again after every code change and its revision is not pinned; (5) editing `README.md` invalidates the 2.2 GB dependency layer; (7) some static tests are looser than they look, and the stop logic after the UI starts (`wait -n`) was verified by hand in the container's bash 5.2, not by a test, because macOS's bash 3.2 lacks it; (8) a failed delete in the smoke script can hide the first error; (10) the health check sees only the UI (the script exits when the API exits).

## Group 9.2: README and publishing prep (built, reviewed and fixed 2026-12-05; 7 Gemini requests, all in the owner's live check 8b)

### (a) What was built
- **Task 7 (done first: it does not depend on the README, and the README's license check needs the file):** `LICENSE` (MIT, `Copyright (c) 2026 Vinit Bargujar`); the two Mac home-folder paths removed from tracked files (`docs/learning/phase-8.md` one `cd` command, `docs/plans/phase-5.md` a plan-file path); four guard tests in `tests/unit/test_repo_hygiene.py` (license text, no home-folder path in tracked files, no real Google key in tracked files, no tracked file over 5 MB).
- **Task 6:** `README.md` (11 sections in order: what it does, Docker quick start with 2 sample files and 3 benchmark questions, key and privacy, how it works with a Mermaid graph of all 11 nodes, results with the 3 missed targets, known limits, run without Docker, tests, layout, how it was built, license) and 17 static tests in `tests/unit/test_readme.py` (each results row is compared row by row with the Phase 7 table; the limits are compared with `Settings`; the diagram lists every node and keeps its loop and exit edges; the privacy text names what is really sent; links resolve; the sample files and questions exist in `eval/`). The 3 questions come from `eval/golden.jsonl` (A01, A09, C01); the sample files are named only, never opened. Status: all 17 pass. The screenshot `docs/images/app.png` (2940x1533, 388 KB) is the owner's capture of the running app, cropped by Claude with a one-off Pillow script to remove the browser's tab and bookmarks bars (personal tabs) and one half-cut line; it shows the sources, the step chips and the opened reflection trace, with an empty key box; it does not show the confidence badge, so the README's alt text does not claim it. The owner may replace it with a fuller shot.
### (b) Why this design
The repository will be public, so a stranger must find no secrets, no machine-specific paths and a clear license. The checks are tests, so a later edit cannot quietly undo them. History is not rewritten: old commits keep the two paths (they show only the Mac user name), because rewriting would change every commit hash the docs cite.
### (c) How to run
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest tests/unit/test_repo_hygiene.py -q
### (d) Test and lint output, history scan, fresh-clone check
- Task 7 tests: 2 failed first (no `LICENSE`, two paths), then 8 passed in the file; the key and size guards pass because nothing breaks them.
- **History scan (read-only, 2026-12-05, 125 commits, all branches):** key-shaped strings: 12, all `AIzaFAKE...` test keys, **0 real**; author and committer emails: only the GitHub no-reply address; a `.env` file ever committed: none.
- **Fresh clone (Task 8, 2026-12-05, 0 Gemini requests; commit `d24de9c`, branch `phase-9-delivery`, cloned into an empty scratch folder with an empty model cache):**
  - the clone has 264 tracked files, no `.env`, no `storage/`;
  - README steps in order: `uv sync` ok; `scripts/fetch_models.py` into an empty `HF_HOME` downloaded BGE-small (134 MB, about 7 s); `HF_HUB_OFFLINE=1 uv run pytest -q` -> **1571 passed, 2 skipped, 2 deselected** (the 2 skips are by design: `test_check_demo` needs the benchmark `storage/` and `test_phase7` needs the stored Phase 2 results, both git-ignored local data; the working copy runs them, which is why it shows 1573 passed); ruff check and format clean; spec hash OK;
  - `scripts/run_app.sh` in the clone (no storage to seed from): UI health `ok` after about 10 s, API `/health` 200 with the token and 403 without it, an empty `appdata/` created, clean shutdown on SIGTERM, ports 8501 and 8765 free again, no error lines in the log;
  - Docker from the clone: `docker compose build` ok (152 s, image 3.48 GB), healthy, `SMOKE OK`, 0 key variables in the container, `down -v` left no test volume.
  - **Live check 8b (the owner's own yes, "yes, run 8b, maximum 84"; the owner ran it in Terminal and typed the key in the UI; Claude sent nothing):** **7 requests sent, 0 blocked** (maximum stated: 84). `docker compose up --build`: the log says "0 Gemini requests sent", key source none, and shows only `URL: http://localhost:8501`. The key check sent no generation request. Collection `test` created, `px114_maintenance_log.txt` uploaded: ready, 1 part. Summary: the button said "at most 4 requests" (the worst case with retries; I had said "1", the typical number), then "summary done". Question "What is recorded in the PX114 maintenance log?": **Verified answer, confidence medium**; 11 statements, each cited to `px114_maintenance_log.txt, lines 1-12` with its quote; `is_sup` fully_supported (11 of 11 passed the code check and the model check); `is_use` useful; 6 steps; a banner "a rate limit slowed 'Writing an answer from the passages' by 4.8 s" (read wrongly at first as a free-tier rate-limit wait: the container log shows it was the 4.8 s back-off before the retry below). Request log (`usage.py --attempts`, 2026-12-04 23:10 to 23:12 PT): summary map ok; analyze_query ok; is_relevant ok; **generate_from_context failed once with HTTP 503 UNAVAILABLE ("This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."; the app logged "retryable error ... backing off 4.8 s")** and the app's built-in bounded retry, one attempt, succeeded about 9 s after the failure started; is_sup ok; is_use ok. That is 6 calls plus 1 retry = 7. The container log of the whole session (read by the owner's screenshot) shows only collection and document ids in its access lines (no file name: rule 21 held with real use), the Google requests without any key in the URL, and no error besides that one warning. The counter kept in the volume shows 7 for the key. The owner ends the test with `docker compose down -v` (deletes the test data and the in-memory key).
  - **Found by the live check:** (1) a new install has no collection and the upload box appears only after one is created, but the quick start did not say so: fixed test first (`test_readme_quick_start_matches_the_docker_files` RED, then GREEN; the README now says it); (2) the answer card shows 11 identical source chips (one per cited statement) because the whole log is one passage: cosmetic, recorded, not changed.
  - Not done: no non-Mac machine was available, so amd64 and Windows runs remain unverified (the README says so for amd64 and, since the review, that the no-Docker route was run on macOS only).
### (e) Design rules covered
D-066 (no key in git) is now a test over every tracked file. Rule 21 (no file name in logs) is unchanged. The README follows CLAUDE.md: no file in `eval/corpus` was opened (the sample files are only named and checked for existence), `.env` was never read, and the optional live check was not run.
### (f) What to check by hand
1. Read the README's "Your Gemini key and your privacy" section and the Results table once (they are the parts a stranger will trust most).
2. Open `docs/images/app.png`: no key, no browser tabs or bookmarks, no private text.
3. `git ls-files | wc -l` and `git log --all --format='%ae%n%ce' | sort -u`: only the GitHub no-reply address appears.
4. After publishing: the repository page shows the README, the Mermaid graph and the screenshot, and GitHub lists the license as MIT.
### (g) Fresh review of the group (2026-12-05, read-only reviewer on the most capable model; range `5f0a794..d24de9c` plus the staged Task 8 note)
Verdict "with fixes": no code defect; the README understated what is sent to Google and overstated three claims. Every finding was checked against the code or the stored results before it was acted on.
- **Critical, fixed test first:** the privacy text said a summary sends "the first part of a document". `plan_batches` puts every passage into at most 12 calls, so **the whole text** is sent; follow-ups also send earlier chat turns (3 exchanges, 1,000 characters each) and all retrieved passages are graded. Test `test_readme_privacy_says_what_is_really_sent` RED, then the text rewritten GREEN. (I had written the first version from memory of the design, not from `summarize.py`: that is the flaw.)
- **Important, fixed test first:** (2) the third example was said to "find that the documents disagree"; the stored answer (`selfrag_full`, C01) states both values with sources and never says they disagree (the hand check also lists C01 as judge-too-lenient): reworded to what was measured; (3) the row "refused when it should" was mislabelled: `refusal_accuracy = mean(not_found == should_refuse)` over all 83 questions, so a false refusal counts against it: renamed; (4) "What it does" promised a refusal when the question rests on something the documents contradict, while the limits admit T07: now "usually says so (5 of 7 trap questions passed)" and the limit describes the one measured failure.
- **Minor, fixed:** the 180 s limit is soft (D-075): said so; latency and ablation reading added (rate-limit waits 46 s p95; "no effect shown"); confidence-badge caveat added; the README now says the no-Docker route was run on macOS only (the Task 8 note had wrongly said the README already did).
- **Test gaps, fixed (each mutation-checked where marked):** table rows compared row by row with the report (swapping two MRR values now fails; marked); limits compared with `Settings` (50 MB, 50 documents, 450 of 500, 2/2/20/180); the diagram's loop and exit edges (removing `revise_answer --> is_sup` now fails; marked); privacy needles instead of the word "private".
- **Minor, left as they are (recorded):** some numbers still have no test of their own (16 of 20, 3 of 5, "5 model calls", "130 MB"); the hygiene tests read the working-tree files of tracked paths, not the committed blobs, and skip binary files; no test compares the README's example answers with `expected_answer`.
- **Recorded, no change:** old commits still contain the Mac user name in four removed lines (a recorded decision, no history rewrite; the name equals the public GitHub name).
- **Declined-to-judge items, my rulings:** history rewrite (stands: D-080 call); `.claude/settings.json` public (stands: D-080 call); amd64 not run as a full app (stands: stated in the README); a human redoing the hand check (the owner's, D-072); whether Google's terms are still current (the README links them and says to check; I read them on 2026-12-05); the screenshot's "benchmark" collection (cosmetic); whether the three examples reproduce exactly in a live Docker run (would spend requests; not done).
- Suite after the fixes: **1579 passed, 2 deselected**; ruff and format clean; spec OK; `uv lock --check` OK; `docker compose config -q` valid.

## Phase summary and checkpoint questions (2026-12-05)

### Built
- **Docker:** CPU-only PyTorch on Linux (direct dependency, CPU index), a `Dockerfile` (non-root user, the BGE model baked in, no key anywhere, no uv cache), `docker/start.sh` (stale token removed, API first, UI second, exits with the failing program's code), `compose.yaml` (one service, UI port on 127.0.0.1 only, the `selfrag-data` volume, 30 s stop grace), `scripts/docker_smoke.py`, a `.dockerignore` that works at any depth.
- **Delivery:** `README.md` for two readers (Docker quick start with sample files and questions, privacy and key, the graph, results with the three missed targets, known limits), `docs/images/app.png`, an MIT `LICENSE`, public-repo hygiene tests, and a clean history scan.
- **Numbers:** image 3.48 GB (arm64) / 3.66 GB (amd64); healthy in about 15 s; 547 MiB in use after an upload; offline suite **1579 passed, 2 deselected** (1520 at the start of the phase); a fresh clone passes with an empty model cache (1571 passed, 2 skipped by design); **7 Gemini requests** in the whole phase (all in the owner's live check 8b, maximum 84; one was a retry after a Google 503).

### Why
The project had to be runnable and judgeable by strangers without leaking a key, opening the API or hiding the misses: one container keeps the API private, the key stays in the UI's memory, and the README states what was measured, what missed and what is sent to Google.

### How to run
    docker compose up --build      # http://localhost:8501, enter your own key
    docker compose exec app python scripts/docker_smoke.py   # SMOKE OK, 0 requests
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q

### Test and lint output (2026-12-05)
`1579 passed, 2 deselected`; `All checks passed!`; `224 files already formatted`; `OK: SPEC.md matches the approved version`; `docker compose config -q` valid; `docker build --check` no warnings (group 9.1).

### Rules covered
No key in git, image or compose file (D-066, tests plus real `env` check); API host and token rules unchanged; rule 21 (no file name in logs); CLAUDE.md rules for `eval/corpus`, `.env`, live runs and commits.

### Manual checks
Group 9.1 section (f) and group 9.2 section (f).

### Left open (owner)
Phase 9 is approved (2026-12-05, "I approve Phase 9"); the checkpoint answers were written by Claude Code at the owner's request (2026-12-05); still open: the merge into `main` (`--no-ff`, a separate yes); the publish command (the owner runs it in Terminal); replacing the screenshot with a fuller one if wanted.

### Checkpoint questions (answers withheld)
1. `docker/start.sh` deletes `/data/.token` before it starts the API, although the volume keeps the file between runs. What would the user see in the UI if it did not, and why?
2. The review found that the README said a summary sends "the first part of a document" to Gemini. Which function showed it was the whole text, why does the difference matter on the free tier, and what did the fix include besides the new wording?
3. `.gitignore` already excluded `.env`, yet a nested `.env` could still have entered the Docker image. Why, and which patterns fixed it?

### Checkpoint answers (written by Claude Code at the owner's request, 2026-12-05; not answered by the owner)
Rechecked at the owner's request on 2026-12-05 against the code and by test: answer 1 corrected (see its last sentence), answer 2 made more precise (chat history), answer 3 confirmed by a build with the old file.
1. The API writes a new random token into `/data/.token` every run (`write_token`, called in the API's startup factory, `app/api/main.py:399` and `:457`), and the volume keeps the old file between runs. A UI session that read the old file would send an old token, and the new API rejects it with HTTP 403 ("missing or wrong app token", `app/api/main.py:125`) on every call: list documents, upload, ask. Because the UI client reads the file once per browser session and keeps the token (`app/ui/streamlit_app.py:89`, `app/ui/client.py:38`), it would stay broken until the session restarted. **Precisely, in this script that would not happen even without the deletion:** the API writes the new token before it starts listening, and the script starts the UI only after a health check with the file's token succeeds, so the UI would already find the new token. The deletion is a guard that does not depend on that ordering: the file then exists only once this run's API has written it, so "the file exists" is real evidence that the API got that far, and a later change to the order (for example starting both programs together) cannot make the UI pick up a stale token. A static test checks that the removal comes before the API starts (`test_start_script_removes_stale_token_before_api`). (First version of this answer said the health check would "also fail on a stale token": wrong reason, it fails only because the server is not listening yet; corrected on the recheck.)
2. The function is `plan_batches` in `app/ingestion/summarize.py`, together with the loop that sends each batch (about lines 102 to 113): it puts every passage of the document into at most 12 batches (`max_summary_map_calls`), drops none, and sends each batch's full text to Gemini. On the free tier Google's terms say it may use that content to improve its products, that human reviewers may read it, and that sensitive or personal information should not be submitted. So a reader who believed "only the first part" could press **Summarize** on a private document and send all of it. Besides the new wording, the fix added the two other things that are sent (earlier chat turns whenever the conversation already has some (the condense step, `app/graph/nodes.py:187`; the last 3 exchanges, each turn cut to 1,000 characters, `app/chat.py:133`); and all retrieved passages, which are graded, not only the ones used), and a test (`test_readme_privacy_says_what_is_really_sent`) that failed first and now also fails if "first part" returns. The cause was a claim written from memory of the design instead of from the code, which is why the review checked each claim against the code.
3. Git and Docker read their ignore files differently. In `.gitignore` a pattern without a slash such as `.env` matches at any depth, so git ignored a nested `.env`. In `.dockerignore` a pattern matches from the project root only, so `.env` covered just `./.env`, and `COPY . .` would have copied `sub/.env` into the image. The fix added the any-depth patterns `**/.env`, `**/.env.*`, `!**/.env.example`, `**/*.sqlite*`, `**/*.db` and `**/.DS_Store`, and a test checks they are listed. A real `docker build` on stray files confirmed that nested `.env` files and databases stay out while `.env.example` and the code folder `app/storage` stay in. Rechecked with the pre-fix file from commit `82d8590`: a real build let `./docker/.env` and `./sub/.env.local` into the image (the root `.env` was excluded), and `git check-ignore` shows git ignores both.
