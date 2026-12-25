# Self-RAG Document Q&A

Ask questions about your own PDF, Word, Markdown and text files. The app answers only from your
documents, shows the passages it used, and says "not found" when the documents do not contain
the answer. It checks its own work before it answers: this is the Self-RAG idea, built as a
[LangGraph](https://github.com/langchain-ai/langgraph) loop around Google Gemini.

![The app showing a verified answer with its source and the reflection trace, and the question box below](docs/images/app.png)

## What it does

- **Upload** PDF, DOCX, Markdown or text files (up to 50 MB each, up to 50 documents per collection).
  Files are split into passages that keep their page numbers and headings, and indexed on your own computer.
- **Ask** a question, a follow-up, a comparison between two documents, or "summarize this document".
- **Get an answer with sources.** Every claim points to a document, a page or section, and a short quote.
  A confidence badge and the full reflection trace (each step the system took) are shown with the answer
  (on the benchmark the confidence label does not separate passes from failures, so treat it as a hint).
- **Get a refusal when it should.** If the documents do not contain the answer, the app says so instead of
  guessing. If the question rests on something they contradict, it usually says so (5 of 7 trap questions passed).
- **Keep your data.** Documents, chats and the search index live in a folder on your computer (or a Docker volume).

## Quick start with Docker

You need Docker (with Compose) and your own [Gemini API key](https://aistudio.google.com/apikey) (the free tier is enough).

    git clone https://github.com/Vinitbargujar01/self-rag-document-qa.git
    cd self-rag-document-qa
    docker compose up --build

The first build takes a few minutes and produces an image of about 3.48 GB (the local embedding model
and PyTorch are inside it). When it says the UI is up, open <http://localhost:8501> and paste your key
into the key panel. The key stays in the app's memory only.

A new install has no collections, and the upload box appears only once one exists: in the sidebar type a name under
**New collection name** (for example `demo`) and press **Create**.

To try it, upload two of the sample files from this repository's `eval/corpus/` folder (use the upload box; do not edit them):

- `halcyon7_user_manual.docx`
- `velmora_annual_report_2025.pdf`

Then ask, one at a time:

> When and where was Velmora Dynamics founded?

> What is the maximum inlet water temperature for the Halcyon-7?

> Compare the warranty stated in the user manual with the one in the annual report.

The first answers "2009, in Port Senna." The second answers "41 degrees Celsius". The third states both values, each
with its source: 3 years in the manual, and 5 years in the report for units sold after 1 July 2025. In the benchmark it
did not point out that the two documents disagree.

Check the running container without spending any request: `docker compose exec app python scripts/docker_smoke.py` prints `SMOKE OK`.
Stop it with `docker compose down` (your documents stay in the `selfrag-data` volume; `docker compose down -v` deletes them).

Memory use was 547 MiB after an upload in the checks I ran.

## Your Gemini key and your privacy

- The key is typed into the UI and kept **in memory only**. It is not written to disk, not put in the image,
  and not read from any file or environment variable inside Docker. Restarting the container forgets it.
- Your documents are processed on your computer. The local model makes the embeddings; nothing about
  the search index leaves it.
- What is sent to Gemini: your question; earlier chat turns whenever the conversation already has some (the last 3 exchanges, each
  cut to 1,000 characters); the passages the search finds, all of which are graded for relevance, not only the ones
  used in the answer; and, when you press **Summarize** on a document, the whole text of that document. Under Google's
  [Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms) (effective March 23, 2026; read on
  2026-12-05), on the free tier Google may use that content and the answers to provide, improve and develop
  its products, and human reviewers may read it (with your account, key and project removed first).
  Google itself says not to submit sensitive, confidential or personal information to the free tier, so do not
  upload anything private unless you accept that. With a paid key, Google says it does not use your prompts or
  responses to improve its products (it keeps logs for a limited time to detect misuse). In the EEA,
  Switzerland and the UK the paid-tier rules apply to the free tier as well. The terms can change: check them.
- The app counts its own requests and stops at **450 of 500** per day (the free limit for the model it uses);
  the count resets at midnight Pacific time.
- Only the UI port is published, and only to `127.0.0.1`. The API inside the container is not reachable from outside it.

## How it works

Each question runs through a graph. Retrieval is hybrid (vector search plus keyword search), and
the answer is graded before it is shown:

```mermaid
flowchart TD
    Q([question]) --> analyze_query
    analyze_query -->|chat| chat_answer
    analyze_query -->|comparison| split_comparison
    analyze_query -->|otherwise| retrieve
    split_comparison --> retrieve
    retrieve --> is_relevant
    is_relevant -->|relevant passages| generate_from_context
    is_relevant -->|none| rewrite_question
    generate_from_context --> is_sup
    is_sup -->|fully supported| is_use
    is_sup -->|partly supported| revise_answer
    revise_answer --> is_sup
    is_sup -->|not supported| rewrite_question
    is_use -->|useful| A([answer with sources])
    is_use -->|not useful| rewrite_question
    rewrite_question --> retrieve
    chat_answer --> A
    is_relevant -->|limits reached| fallback
    is_sup -->|limits reached| fallback
    is_use -->|limits reached| fallback
    fallback --> N([not found / partly answered])
```

- `is_relevant` keeps only passages that bear on the question.
- `is_sup` checks that every claim in the draft is supported by those passages; a partly supported draft is revised.
- `is_use` checks that the answer actually addresses the question.
- `rewrite_question` searches again with a better query when nothing useful was found.
- Limits keep it bounded: at most 2 rewrites, 2 revisions and 20 model calls per question, and a soft limit of 180 seconds (the retries of a call in progress can run past it); then `fallback` gives a "not found" or "partly answered" result.

Stack: Python 3.11, LangGraph, Gemini (`gemini-3.5-flash-lite`), local BGE-small embeddings, Chroma, SQLite with FTS5, FastAPI and Streamlit.

## Results

Measured on a benchmark of 83 questions written for five synthetic documents (answerable, unanswerable, trap, overview,
comparison and follow-up questions), with a model grading the answers. Three systems were compared:

| metric | naive RAG | Self-RAG, vector only | Self-RAG, full |
|---|---|---|---|
| questions passed | 69/83 | 70/83 | **73/83** |
| right passage in the top 5 (hit@5) | 0.91 | 0.95 | **1.00** |
| MRR | 0.81 | 0.86 | **0.91** |
| right refuse-or-answer decision (refusal accuracy) | 0.88 | 0.95 | **1.00** |
| citations valid | 1.00 | 1.00 | 1.00 |

The full system met 13 of 16 targets. Three were **not met**:

- Passed 73/83; the target was 75/83.
- Overview questions: 0.60 passed (3 of 5); the target was 0.70.
- Agreement between the grading model and a hand check: 0.80 (16 of 20); the target was 0.85.

On 18 held-back questions that were not used during development it passed 13/18. The median question used 5 model calls, and the
slowest 5% took 16.8 s of processing. That figure leaves out the waits the free tier's rate limit forced (46 s per
question at the 95th percentile during the run). Switching off revision or rewrite on a 30-question subset changed nothing
measurable; the report's reading is "no effect shown", not "no effect". Details, every missed question and the
ablations are in [docs/learning/phase-7.md](docs/learning/phase-7.md).

## Known limits

- **Self-judged.** The grader and the answering model are the same model family. There is no RAGAS or other independent grader.
- **Small and partly seen.** 83 questions were used while building the system; only the 18 held-back ones were unseen, and 18 is small.
- **The hand check was not a human's.** The agreement figure (0.80) compares the grader with a check written by Claude, not by a person.
- **No LangSmith.** Tracing to an outside service is off; the reflection trace in the UI is the only trace.
- **English only**, and no OCR: scanned pages without text are reported, not read.
- **There is no login.** It is a single-user app meant for your own computer; do not expose its port to a network.
- **The daily limit is per install.** The 450-request count lives in your data folder (or Docker volume), so a second install does not share it.
  The `smoke-check` collection the Docker check creates is test data you can delete.
- **Docker image platforms.** The image was run as a full app on arm64 (Apple silicon). An amd64 image was built and PyTorch imported in it,
  but the whole app was not run there.
- **Google's free tier is sometimes busy.** It can answer a request with a temporary `503 UNAVAILABLE` error
  (it did for 5 of the 39 requests sent in the two Docker checks of the last phase). The app retries a call up to 3 times with waiting in
  between and, if that fails too, shows Google's message and pauses calls to that model for 5 minutes. Ask again a little later.
- **A wrong-premise failure.** In one benchmark case (T07) the answer gave the right headcount without saying the
  premise was false. One fix was tried and not adopted (D-062); another is still open (D-063).

## Run without Docker

You need Python 3.11 and [uv](https://docs.astral.sh/uv/).

    uv sync
    uv run python scripts/fetch_models.py     # one-time download of the BGE-small model, about 130 MB
    scripts/run_app.sh                         # API on 127.0.0.1:8765, UI on http://127.0.0.1:8501

Enter your key in the UI key panel. Your data goes in an `appdata/` folder. This route was run on macOS only; the
script needs a bash shell and `lsof`. On other systems use the Docker route above.

## Tests

The tests run offline and send no Gemini request. They need the embedding model in your local cache first:

    uv run python scripts/fetch_models.py
    HF_HUB_OFFLINE=1 uv run pytest -q
    uv run ruff check . && uv run ruff format --check .

## Project layout

- `app/` the code: `graph/` (the Self-RAG loop), `ingestion/`, `retrieval/`, `storage/`, `api/`, `ui/`, `config.py`, prompts in one module
- `tests/` offline unit and integration tests; `tests/live/` tests that spend Gemini requests (off by default)
- `eval/` the benchmark: `golden.jsonl`, the synthetic documents in `corpus/`, and the scoring code
- `scripts/` helper commands (`fetch_models.py`, `run_app.sh`, `usage.py`, `docker_smoke.py`)
- `docker/`, `Dockerfile`, `compose.yaml` the container setup
- `docs/` the spec ([docs/SPEC.md](docs/SPEC.md)), decisions ([docs/decisions.md](docs/decisions.md)), plans and phase reports

## How it was built

I built this project in nine phases with Claude Code. Each phase had a written plan, tests written first, a stop for my approval,
and a report with what was measured. Every design choice and every result, including the ones that missed their
targets, is recorded in [docs/decisions.md](docs/decisions.md) and the reports under [docs/learning/](docs/learning/).

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Vinit Bargujar.
