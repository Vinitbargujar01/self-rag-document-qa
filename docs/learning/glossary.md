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

## Phase 2
- **Naive RAG:** retrieve once, generate once, with no grading, verification, rewriting or fallback.
- **Baseline:** a deliberately simple system measured first, so every later improvement has a number to beat.
- **Top-k:** the k chunks with the highest similarity scores; the baseline uses k = 5.
- **Dry run:** a run that computes what it would do (how many requests it would send) and sends nothing.
- **Request cap:** a hard maximum of requests one command may send; failed attempts count, cache hits don't.
- **LLM-as-judge:** a model scores an answer against a reference answer instead of a person doing it.
- **Self-judged:** the judge is the same model as the generator, so it may share the generator's blind spots.
- **Agreement rate:** the share of cases where the judge and a person give the same verdict; with 15 cases it is only a rough estimate.
- **False refusal:** saying "not in the documents" when the documents do contain the answer.
- **p50 / p95 latency:** the median response time, and the time that 95% of responses stay under.
- **Read-only, immutable SQLite:** opening a database so it can't be written (`mode=ro`) and without touching its lock files (`immutable=1`).
- **WAL (write-ahead log):** SQLite's side file of recent writes; an immutable reader ignores it, so it must be empty first.
- **Fingerprint:** a set of file hashes taken before and after a run; any difference proves something was written.

## Phase 3
- **BM25:** a keyword score that rewards rare query words appearing often in a chunk, scaled for chunk length.
- **FTS5 MATCH:** SQLite's full-text search query; `chunks_fts MATCH '"a" OR "b"'` finds chunks containing those words.
- **RRF (reciprocal rank fusion):** merges ranked lists by adding 1/(k + rank) per list, so only ranks matter, not raw scores.
- **Cross-encoder (reranker):** a model that reads the question and one chunk together and scores how well the chunk answers it.
- **Neighbor expansion:** adding the chunks just before and after a retrieved chunk in the same document, for context cut at chunk edges.
- **Context budget:** a maximum number of tokens of retrieved text passed on; here counted in BGE tokens, not Gemini tokens.
- **MRR@k:** the mean of 1/rank of the first correct chunk within the top k, and 0 when none is in the top k.
- **MMR (maximal marginal relevance):** picks chunks that are relevant but not near-copies of chunks already picked.

## Phase 4
- **Graph state:** the shared dictionary every node reads and updates; here a TypedDict with `total=False`, so every field is optional.
- **Node:** one small function in the graph: it gets the state and returns only the fields it changes (a partial update).
- **Reducer:** how LangGraph merges a node's update into a field; `trace` uses `operator.add`, so new entries are appended instead of replacing the list.
- **Conditional edge:** an edge whose next node is chosen at run time by a routing function (`route_after_<node>`) that returns a label.
- **Compiled graph:** the runnable object `StateGraph.compile()` returns; built once and reused for every question.
- **Intent:** what kind of request a question is (chat, lookup, overview, comparison); it decides which path the graph takes.
- **Per-pass vs global field:** per-pass fields belong to one retrieval pass and are cleared before a rewrite; global fields live for the whole question.
- **Grader case:** a labeled example (input plus the expected decision) used to measure one grader's accuracy.
- **Trace entry:** one record per node run: node, decision, reason, time, tokens and cost, shown to the user.
- **List-wise (batched) grading:** one LLM call judges a whole list of chunks and returns one decision per chunk.
- **Per-chunk grading:** one LLM call per chunk; the calls can run side by side.
- **Thread pool:** a fixed number of worker threads that run tasks side by side; here it runs per-chunk grading calls, 2 at a time.
- **Parse rate:** the share of calls whose structured output could be read into the expected schema.
- **Recall (of relevant chunks):** of the chunks that really are relevant, the share the grader kept.
- **Tag escaping:** rewriting tag-like text inside a document (`</document>` becomes `&lt;/document>`) so it can't end or fake the tag around it.
- **Structured statement:** one claim of an answer plus the chunk tags and exact quotes that back it.
- **Rendering in code:** the program, not the model, builds the answer text and its citations from the structured output, so every citation can be checked.
- **Unverified answer:** an answer produced before the support check (IsSUP) has passed it; it is never shown as verified (rule 3).
- **Cache peek:** reading a cached LLM answer without sending a request, so a dry run knows the next prompt exactly.
- **Code check:** a deterministic test that needs no model, here: is the cited tag real and is the quote really in that chunk.
- **Claim-level support:** each claim is judged against the passages it cites, not the answer as a whole.
- **Verified statement:** a statement that passed both the code check and the LLM support check; only these are shown.
- **Revision loop:** fix the unsupported claims, then check the answer again, at most twice per question.
- **Usefulness check:** whether the verified answer actually addresses what the question asked.
- **Rewrite loop:** when a pass finds nothing relevant, supported or useful, write a new search query and try again, at most twice per question.
- **Fallback:** the last step when the caps are reached: show only what was verified, or say clearly that nothing was found.
- **Not-found message:** a fixed answer that says the documents did not answer the question and lists what was searched.
- **Summary match:** choosing which stored document summary an overview question is about, by comparing embeddings in code.
- **Query splitting:** turning a comparison question into one smaller question per thing being compared.
- **Sub-question:** one of those smaller questions; each is searched on its own and the results are merged.
- **Premise correction:** when a question assumes something the documents contradict, the answer says what the documents state instead, with a citation, rather than calling the fact missing.
- **Condensing:** rewriting a follow-up question into one that can be understood without the earlier turns of the chat.
- **Standalone question:** the result of condensing; search, grading and generation use it, while the user's own words are kept and shown.
- **Conversation:** one chat thread inside a collection, with its turns stored in order; a collection can have several.
- **History window:** the few most recent turns of a conversation that the condense step is allowed to see.
- **Chat store:** the code that saves and reads conversations and their turns in SQLite, always filtered by owner.

## Phase 6
- **API endpoint:** one URL plus method (for example `GET /collections`) that the server answers.
- **ASGI server (uvicorn):** the program that runs the FastAPI app and handles the network connections.
- **SSE (server-sent events):** a response that stays open and sends named events as they happen, such as one trace step at a time.
- **Raw-body upload:** the file's bytes sent as the whole request body, with no form encoding.
- **SecretStr:** a pydantic string type that hides its value when printed or logged.
- **Key id:** a short hash of an API key, used to name and count it without revealing the key.
- **Drive-by request:** a request that another web page makes to your local server through your browser.
- **Host header check:** refusing requests addressed to any host name except 127.0.0.1 or localhost.
- **Streamlit rerun:** Streamlit runs the whole script again on every click; `session_state` keeps values across reruns.
- **AppTest:** Streamlit's tool for running a UI script in tests without a browser.
- **Contrast ratio:** how distinguishable text is from its background; 4.5:1 is the minimum for normal text.

## Phase 7
- **Arm:** one setup of the system measured on the same questions (for example Self-RAG with vector search).
- **Ablation:** the full system with one part switched off, to see what that part contributes.
- **Held-back score:** the score on the 18 questions kept out of all tuning (D-048), the fair "unseen" score.
- **Self-judged:** the judge model is the same model family as the generator, so its verdicts may be generous.
- **Processing latency:** a question's time without the rate limiter's waiting.
- **Reservation:** the requests a run sets aside for a question's worst case (up to the 20-call limit), so the cap is never passed.
- **Hand check:** a person reads a sample of the system's answers and gives their own verdicts without seeing the judge's, so the judge can be compared with a human reading. Here the verdicts were written by Claude (D-072).
- **Premise rejected:** for a trap question (one built on a false assumption), the judge's yes or no on whether the answer says the assumption is wrong; a trap passes only with a correct verdict and this set to yes (D-038).
- **judge-3:** the judge prompt for trap questions that are not refusals; it accepts a rejected premise only when the answer says so, not when it merely says the documents do not cover the topic (D-071).
- **Cache hit across arms:** a model call whose exact prompt was already answered in another arm's run, so it costs no request; this is why the ablations sent so few.

## Phase 8
- **Deadline:** the clock time after which a question stops starting new model calls and shows what is verified so far (180 s by default).
- **Cache scope:** which file a cache lives in; the app uses its own cache file so clearing it never touches the benchmark's saved answers.
- **Feedback signal:** a thumbs up or down a user gives an answer, stored with that answer's trace.
- **Quick check:** an on-demand test of one uploaded document: the app writes a few questions from its summary, answers them, and shows which were answered, partly answered or not found.

## Phase 8 follow-up
- **Call policy:** the deadline and the retry count that apply to the model calls of one graph step (carried in the question's state and set around that step), so the model client can stop starting retries once time is up.
- **Deadline (call level):** the point after which the model client starts no new attempt, backoff sleep or rate-limit wait for the question; a call already in flight can still finish, which is why the bound is about two minutes and not zero.

## Pre-Phase-9 review
- **Race condition:** a bug that appears only when two things run at the same moment, such as two uploads both checking "is this file new?" before either one saves it.
- **Transaction (write lock):** a group of database steps that run as one, so no other writer can slip in between a check and the write that depends on it.
- **Recursion limit:** LangGraph's maximum number of steps in one graph run, a safety net against endless loops (LangGraph's default is 25; the app's setting is 50).
- **Redaction:** replacing a secret (here, an API key) with `***` in logs and error messages before anyone sees them.

## Phase 9
- **Docker image:** a sealed, read-only package holding the app, its Python packages and the model files, built once from a `Dockerfile` and started the same way on any machine.
- **Container:** a running copy of an image, isolated from the rest of the computer; stopping it throws away everything not stored in a volume.
- **Volume:** a folder Docker keeps outside the container (here `selfrag-data`, mounted at `/data`), so documents, chats and the request counter survive a restart.
- **Docker Compose:** a small file (`compose.yaml`) that records how to run the container (ports, volume, health check), so one command starts it.
- **`.dockerignore`:** a list of files Docker must not copy into the image, here secrets (`.env`), runtime data and caches.
- **Port publishing:** making a container's port reachable from the host; `127.0.0.1:8501:8501` means only this computer can open it.
- **Package index (CPU wheel):** a server that hands out Python packages; PyTorch's CPU index serves the smaller `+cpu` build of torch without the NVIDIA GPU libraries.
- **Start script:** the file the container runs first (`docker/start.sh`); it starts the API, waits until it is healthy, then starts the UI.
- **Init process:** a tiny first process (`init: true`) that forwards stop signals and cleans up, so `docker compose down` stops both programs cleanly.
- **Mermaid:** a text format for diagrams that GitHub draws inside a README.
- **MIT license:** a short permissive license: anyone may use, copy and change the code if they keep the copyright line.
- **Fresh clone:** a new copy of the repository made with `git clone`, containing only tracked files; it shows what a stranger gets.
