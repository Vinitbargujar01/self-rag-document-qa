# Glossary

One line per concept, added in the phase where it first appears.

## Phase 0
- **RAG (retrieval-augmented generation):** answer a question by first fetching relevant passages from your documents, then letting the LLM answer from those passages only.
- **Self-RAG:** RAG where the system grades its own steps (are the chunks relevant? is the answer supported? is it useful?) and retries or refuses instead of trusting the first answer.
- **LangGraph:** a library for writing an LLM workflow as a state machine: nodes (functions) read and update a shared state, and edges decide which node runs next.
- **Chunk:** a short piece of a document (here about 400 tokens) that is embedded and retrieved as one unit.
- **Token:** the unit models count text in, roughly three quarters of an English word.
- **Embedding:** a vector of numbers that represents a text's meaning, so similar texts have nearby vectors.
- **Context window (of an embedder):** the most tokens a model reads at once; BGE-small reads 512 and silently cuts off the rest.
- **Synthetic corpus:** documents we invent on purpose, so every fact and its page are known and nothing private goes to the provider.
- **Golden set:** questions with known correct answers and sources, used to score the system.
- **Unanswerable question:** the documents don't contain the answer; the right behavior is to say so.
- **Trap (false-premise) question:** the question assumes something false ("why did the plant close?"); the right answer corrects the premise.
- **Source conflict:** two documents state different facts; the answer must say so and cite both.
- **Hit rate (hit@k):** share of questions where a correct source page appears in the top k retrieved chunks.
- **MRR (mean reciprocal rank):** average of 1/rank of the first correct source (1st = 1.0, 2nd = 0.5, missing = 0).
- **Normalization (for quote matching):** making text comparable (same quotes, spaces, no soft hyphens) before an exact substring check.
- **RPM / RPD:** requests per minute / per day, the rate limits of the free tier.
- **Shadow cost:** what a call would cost at paid prices, logged even though the free tier charges $0.
- **Lockfile (uv.lock):** the exact versions of every installed package, so the environment can be rebuilt identically.
- **TPM (tokens per minute, input):** Gemini's free tier counts only *input* tokens against this limit; RPD resets at midnight Pacific time, and limits apply per project.
- **Daily budget:** our own stop line below the provider's daily limit (90%, so 450 of 500), so a run never hits the hard wall mid-question.
- **Newer information (`newer_info`):** two sources give dated values for the same thing; answer with the newest, mention the older as superseded, cite both. Without dates it is a **conflict**: state both, pick neither.
- **Rubric:** a points checklist for grading an answer that can't be matched word for word (e.g. a multi-document synthesis).
- **Response cache:** stored LLM outputs keyed by everything that affects them (model, prompt, temperature, schema), so an identical rerun costs no request.

## Phase 1
- **Magic bytes:** the first bytes of a file that identify its real format (`%PDF-` for PDF, `PK` for zip/DOCX), checked instead of trusting the file name.
- **Zip bomb:** a tiny archive that expands to a huge size; caught by comparing declared uncompressed size to file size.
- **Chunk prefix:** the document title and section path prepended to a chunk before embedding, so the vector "knows" where the text came from.
- **Chunk overlap:** the end of one chunk repeated at the start of the next, so a fact split across a boundary is still retrievable.
- **Stable chunk id:** an id computed from the content (a hash), so re-processing the same document produces the same ids instead of duplicates.
- **Idempotent:** doing a step twice has the same result as doing it once (upsert, or delete-then-insert).
- **Checkpoint / resume:** saving the last finished step of a job so a retry continues from there instead of starting over.
- **FTS5 / BM25:** SQLite's full-text search engine and the keyword relevance score it uses.
- **Map-reduce summary:** summarize parts separately (map), then combine the partial summaries (reduce).
- **Sliding-window rate limiter:** counts requests and tokens sent in the last 60 seconds and waits when the next one would exceed the limit.
- **Exponential backoff:** after an error, wait 4 s, then 8 s, then 16 s ... before retrying, so an overloaded service gets room to recover.
- **Circuit breaker:** after repeated failures, stop calling the service for a while and fail immediately, instead of wasting requests on an outage.
- **HTTP 429 vs 503:** 429 means "you're over your limit"; 503 means "the service is overloaded right now". Both are retried with backoff.
- **Attempt log:** one database row per request actually sent (or blocked before sending), with its time, size, outcome and error, so failures can be analysed afterwards instead of guessed.
- **Selection effect:** a pattern that appears because of which cases get observed, not because of the cases themselves; here, successes are cached and never re-sent, so retries only ever send the calls that failed before.
