# SPEC (source of truth)

Saved verbatim in Phase 0. Change only with the owner's approval; record every change in
docs/decisions.md and refresh docs/SPEC.sha256 (checked by `uv run python scripts/check_spec.py`).

<inputs>
LLM provider: google (Gemini free tier, via the langchain-google-genai package). I already have a Google AI Studio API key; I will put it in .env myself.
Embeddings: local model on my Mac (for example BGE-small via sentence-transformers); no embedding API
Typical documents: PDFs and Word files of 10 to 300 pages (reports, manuals, notes)
Document languages: English only
Scale: up to 50 documents per collection
Users: just me, running locally
My machine: Mac (macOS), no dedicated GPU assumed
My experience: comfortable with Python basics, new to LangGraph and RAG evaluation
Budget: free only. Use free tiers and local models; tell me before anything that could cost money. A purchased key may be used; the same per-key daily cap, rate pacing and per-question call limit apply.
Web search fallback: no
</inputs>

<spec>
In Phase 0, save this spec and the filled inputs verbatim to docs/SPEC.md. It is the source of truth. Change it only with my approval, and record every change in docs/decisions.md.

<product>
Upload flow: create a collection; upload PDF, DOCX, TXT or MD files; see a status per document (processing, ready, failed) and a parse report; list and delete documents.
Chat flow: pick a collection (optionally specific documents) and ask questions, including follow-ups. Each answer is verified before it is shown and carries citations (file, page, short quote), a confidence label and a reflection trace. When the documents do not support an answer, the app says so.
The app works for ANY documents: no domain-specific words in code or prompts. Every record carries an owner id from day one. If there are several users, add simple login in Phase 6.
</product>

<architecture>
A LangGraph state machine, adapted from a basic prototype I studied (you do not have its code). Nodes:
1. analyze_query: structured {intent: chat | lookup | overview | comparison}. Retrieve by default. chat covers greetings and questions about the app or the collection; answer those from the database (for example the document list), never from model knowledge. From Phase 5 this node also rewrites a follow-up into a standalone question.
2. retrieve: lookup = hybrid search in the selected collection; overview = the stored document summaries; comparison = one sub-question per document or part, each retrieved separately.
3. is_relevant (IsREL): one structured decision per chunk {is_relevant: bool}, run in parallel. Loose, topic-level judgment.
4. generate_from_context: uses ONLY relevant chunks and returns structured statements, each with chunk ids and an exact supporting quote.
5. is_sup (IsSUP): first a code check (each chunk id exists and each quote appears in its chunk; failures count as unsupported), then a strict claim-level LLM check {issup: fully_supported | partially_supported | no_support, unsupported_claims: [str]}.
6. revise_answer: fixes or removes only the unsupported claims, then returns to is_sup.
7. is_use (IsUSE): {isuse: useful | not_useful, reason}.
8. rewrite_question: writes a new retrieval_query, stored separately from the user's question, keeping names, numbers and codes exactly. Triggered by zero relevant chunks, no support, or not useful. It never sees an unverified answer.
9. fallback: returns only the verified statements and says what the documents do not cover; if nothing is verified, a clear not-found message.
10. web_search (optional, off by default): one capped try after rewrites fail; results are untrusted, labeled as web, and go through the same checks.
Routing: fully_supported -> is_use; partially_supported -> revise_answer (cap 2); no_support, zero relevant chunks or not_useful -> rewrite_question (one shared cap of 2); any cap or the per-question LLM call limit -> fallback. The recursion limit is only a safety net.
State: a TypedDict with total=False and an initial_state() factory. Fields: question, retrieval_query, collection_id, owner_id, intent, docs, relevant_docs, statements, answer, issup, unsupported_claims, isuse, use_reason, rewrite_tries, revise_tries, llm_calls, trace. Decide and document which fields reset on each retrieval pass and which are global.
Trace: one entry per node with node, decision, reason, duration_ms, tokens and cost. Stream trace events live; send the answer only after verification.
Confidence: high = fully supported with strong rerank scores; medium = fully supported with weak scores, or a partial answer; low = fallback. Set the score thresholds from the benchmark. Never use the model's own claim of confidence.
</architecture>

<ingestion>
- Validate by content (magic bytes), not extension. Configurable limits on size, pages and decompression ratio (a DOCX is a zip archive). Store files under random names.
- SHA-256 per file to skip duplicate uploads within a collection.
- Parse with a timeout, keeping page numbers and headings. Report pages with no text (scanned); OCR is optional.
- Structure-aware chunks of about 500 to 1000 tokens with 10 to 15 percent overlap. Prepend the document title and section path to each chunk before embedding. Stable chunk ids.
- Chunk metadata: owner id, collection id, document id, file name, page, section path, chunk index.
- Per-document summary, built map-reduce over sections; every summary sentence keeps the pages it came from, so overview answers can cite pages.
- A background job per document with status, safe retry after a crash, and rate-limit backoff for embedding calls.
- Storage per collection: Chroma for vectors; SQLite FTS5 for keywords (rank_bm25 only if FTS5 is missing); SQLite for records, summaries and chats. Store the embedding model, chunk settings and pipeline version per collection; changing them means re-indexing.
- Delete removes the file, chunks, vectors, keyword rows and summary. Every query filters by owner and collection.
</ingestion>

<retrieval_and_answers>
Hybrid search with reciprocal rank fusion, a switchable reranker over the top 20 to 30 candidates (keep 4 to 6), neighbor-chunk expansion, MMR-style diversity, and a context budget with the strongest chunks first and last. Optionally skip LLM relevance grading when rerank scores are clearly high or low, but only if the benchmark shows no quality loss. Answer format: direct answer first, then supporting detail, citations as [file, p.N], then what the documents do not cover. When sources conflict, say so and cite both.
</retrieval_and_answers>

<coding_style>
Python 3.11 with type hints. One node = one small function: state in, partial update out. Decisions are Pydantic models with Literal fields, called through llm.with_structured_output(Model) at temperature 0. All prompts in one prompts module, written for any domain; all settings and MAX_* limits in one config module. logging, not print. Routing functions are named route_after_<node>, return string labels, and are wired with add_conditional_edges. Compile the graph once.
</coding_style>

<design_rules>
Each rule needs a test and an entry in docs/decisions.md. Rules 1 to 14 fix flaws I found in the prototype.
1. The user's question and the search query are separate fields; the first search uses the user's question.
2. Zero relevant chunks lead to a rewrite, not straight to a not-found answer.
3. An unverified answer is never shown as verified.
4. The web path is capped, off by default, labeled as web, and checked like documents.
5. Revision targets unsupported_claims and keeps natural language, never a list of quotes.
6. Grader prompts use general rules, never words copied from test questions.
7. A schema field description never contradicts the prompt that uses it.
8. The generation prompt uses only the context, cites sources, and says when the context is not enough. Prompt templates are tested for broken string concatenation.
9. Per-pass and global state are defined; the rewriter never sees an unverified answer.
10. Indexes persist and ingestion is idempotent.
11. Every answer carries citations.
12. Chunk grading runs in parallel.
13. Caps: 2 rewrites, 2 revisions, 1 web try, plus a per-question LLM call limit.
14. No domain words outside config and the benchmark; state fields are optional.
15. Relevance is judged loosely and support strictly.
16. The grader model is configurable; IsSUP may use a different model from the generator.
17. Every citation is verified in code.
18. Overview and comparison questions use their own retrieval paths.
19. Document and web text are data, never instructions: a test uploads a file with injected instructions.
20. One user can never retrieve another user's chunks: a test proves it.
21. Deleting a document leaves nothing behind: a test proves it.
22. Every grader has labeled test cases and a reported accuracy.
Also list flaws and gaps you find that these rules miss.
</design_rules>

<testing_and_evaluation>
- The default test run calls no paid API: mocked-LLM unit tests (routing, citation checks, chunking, prompts), integration tests with fake deterministic embeddings, and security tests (rules 19 to 21, plus malformed and oversized uploads).
- Grader cases: 20 to 30 labeled cases per grader in JSONL, with an opt-in live run that reports accuracy.
- Benchmark: in Phase 0, create a small synthetic corpus (3 to 5 documents of different kinds, with invented facts you record) and 40+ questions with expected answers and source pages: answerable, unanswerable, trap, overview, comparison and follow-up. I review it. Add real documents later if I provide them.
- Metrics, deterministic first: hit rate and MRR of the source page, citation validity, refusal accuracy, latency p50 and p95, LLM calls and cost per question. Then RAGAS with a judge model different from the generator, and I read 20 judged answers.
- After the Phase 2 baseline, propose a numeric target for each metric and get my approval. Compare naive RAG, Self-RAG, and Self-RAG with hybrid search, rerank and expansion, with ablations.
- For uploaded documents: generated test questions as a quick check, and user feedback stored with the trace.
</testing_and_evaluation>

<stack>
Python 3.11, uv with a lockfile, LangGraph, LangChain provider packages, Chroma, SQLite (records, FTS5, summaries, chats), a switchable reranker (local cross-encoder or API), PyMuPDF or pypdf, python-docx, FastAPI with streaming and background tasks, Streamlit, RAGAS, LangSmith, pytest, ruff, Docker. Models: a Gemini Flash model on the free tier for graders and generation (confirm the current free model names and limits from Google's documentation); a local embedding model (BGE-small via sentence-transformers) so that no embedding API is needed; a stronger generator is optional later. Confirm current library APIs from documentation before pinning anything. Provider, models and stores sit behind config and small interfaces, so I can switch to OpenAI or Anthropic later.
</stack>
</spec>

<working_agreement>
1. Plan mode first. No code until I approve the plan. Every phase in the plan has acceptance criteria that a command can check (a test, a script, a curl call).
2. One phase at a time, each on its own git branch. Stop at the end of each phase and wait for my approval before merging.
3. Phases:
   0 Setup: scaffold, git, .gitignore, .env.example, config, docs/SPEC.md, a short CLAUDE.md, docs/PROGRESS.md, synthetic benchmark and golden set.
   1 Ingestion: collections, upload, validate, hash, parse, chunk, embed, index, summaries, status, list, delete.
   2 Baseline: naive RAG per collection, scored on the benchmark; propose metric targets.
   3 Retrieval: hybrid search, reranker, neighbor expansion, context budget; measure each.
   4 Self-RAG graph, one stage at a time, each with tests, a demo script and my approval: 4.1 analyze_query and routing; 4.2 parallel grading; 4.3 generation with structured citations; 4.4 IsSUP with the code check; 4.5 targeted revision; 4.6 IsUSE; 4.7 rewrite loop and fallback; 4.8 overview and comparison paths; 4.9 optional web path.
   5 Memory: chat history per collection and follow-up condensing.
   6 API and UI: FastAPI streaming; Streamlit with upload, list, delete, collection choice, chat, citations, confidence and trace; login if there are several users.
   7 Evaluation: the full comparison and ablations.
   8 Hardening: security tests, limits, timeouts, retries with backoff, tracing, cost log.
   9 Delivery: Docker, and a README with architecture, setup and evaluation results.
4. CLAUDE.md stays short: stack, commands, the rule to read docs/SPEC.md and docs/PROGRESS.md at the start of every session, and the learning-mode rules. Update docs/PROGRESS.md at the end of every phase (done, decisions, next step, open questions).
5. If something is unclear or blocks you, ask me instead of guessing. Never change the spec silently.
6. Make small, reviewable changes. Before calling a phase done, run the tests and lint and show the output.
</working_agreement>

<phase_report>
At the end of each phase: (a) what you built, (b) why this design, (c) how to run it, (d) test and lint output, (e) design rules covered, (f) what I should check by hand, (g) three checkpoint questions on this phase's concepts, with answers withheld until I reply.
</phase_report>

<learning_mode>
Before coding a phase, explain its goal in five sentences or fewer. Define each new concept in one line when it first appears, and add it to docs/learning/glossary.md. Save each phase report to docs/learning/phase-N.md. If I get a checkpoint question wrong, explain it again a different way before moving on.
</learning_mode>

<limits>
- No secrets in code. Provide .env.example and a .gitignore that excludes .env and storage. I create .env myself. Never read, print or commit .env; the app reads the key from the environment at runtime. In Phase 6 the owner may also enter a key in the UI. The API holds it in process memory only (never on disk, in logs, traces, the database or git), checks it with a model listing before use, and counts requests per key with the same daily cap.
- Tell me the estimated cost before any paid job that is large or repeated (evaluation, embedding a big file, web search).
- No libraries, services or abstractions beyond this spec without my approval.
- Free-tier constraints: expect rate limits. Retry with exponential backoff, keep a low concurrency limit for parallel grading, keep the per-question LLM call cap configurable and low, and show me in the trace whenever a rate limit slows a request. Free-tier content may be used by the provider, so the benchmark uses only synthetic documents.
</limits>
