# Phase 8 follow-up: a firmer question limit and the deferred findings

Plan: [../plans/phase-8-followup.md](../plans/phase-8-followup.md). Decision: D-076. Builds on [phase-8.md](phase-8.md) (the Phase 8 report, with the two code reviews whose findings this follow-up resolves).

## Goal (5 sentences)
The 180 s limit on a question was soft: it was checked only between steps, so on a slow day one call's retries could push a question minutes past it. This follow-up carries a per-call policy (the question's deadline and a retry count) to the model client, so that once time is up no new retry, backoff or rate-limit wait starts; a question then ends in the fallback within about two minutes of its limit. The quick check also runs without retries, so its maximum is 61 requests everywhere (the app and the live script). Twelve of the 19 Minor findings the Phase 8 reviews deferred are fixed, each test first; seven stay recorded. Everything is offline: 0 Gemini requests and no live step.

## New terms
Call policy, deadline (see the glossary).

## Spike result (2026-12-01, a scratch file; the repo was untouched)
A context variable set by the caller before `graph.stream` or `graph.invoke` reaches every node. A context variable set inside a generator that the API iterates through a thread pool is visible on the first step, `UNSET` on the second, and resetting it fails ("created in a different Context"). The API streams answers exactly that way, so the policy is set and reset inside each graph node's own call, from the graph state, never in `ask_stream`.

## Group A: the call policy

### Task 1 (offline, 0 requests): the call policy in the model client
- `app/llm.py`: `CallPolicy` (the seconds left before the question's deadline, and a retry count that replaces the setting), the context manager `call_policy(...)` and `DeadlineReachedError`. `LLMClient.structured` reads the policy **after** the cache lookup (a cached answer costs nothing, so an expired deadline does not refuse it). Before each attempt it raises `DeadlineReachedError` once no time is left (nothing is sent, nothing is counted against the quota); before a backoff sleep it raises when the sleep would pass the deadline, so it never sleeps past it. A deadline stop is not a provider failure: it does not open the circuit breaker. With no policy the behaviour is exactly as before (the existing client tests pass unchanged).
- The policy is set and reset in one call on one thread, so it cannot leak to the next step, the next question or another thread (a background summary sees none).
- Tests: `tests/unit/test_call_policy.py` (10); six behaviours mutation-checked (the retry count, the attempt check, the backoff check, the cache order, the reset, the breaker).

### Task 2 (offline, 0 requests): the policy from the graph state, set per node
- `app/graph/state.py`: the optional state field `max_llm_retries` and `policy_from_state(state, clock)`, which builds the policy from the question's `deadline_at` (the seconds left, read from the clock) and its retry count. A state with neither (every evaluation runner) gets **no policy**, so those runs are exactly as before.
- `app/graph/build.py`: every node is registered through one helper that runs it under `call_policy(policy_from_state(...))`, set and reset inside the node's own call (the spike showed a policy set in the streaming generator is gone on the second step). A node whose model call is refused because time ran out returns an empty update; the routers already send a timed-out question to the fallback, so it ends with what was verified or the "took too long" message, never an error.
- `app/graph/nodes.py`: per-chunk grading hands each worker thread its own copy of the context, so each chunk's call still runs under the question's policy.
- One earlier test changed: the Task 6 "time up after verification keeps the verified answer" scenario now uses 50 s per call instead of 70 s. With 70 s the support check would start after the deadline, and it is now refused (the question ends in "took too long"); with 50 s the support check starts in time and finishes after it, so the verified statements are kept. New tests cover a deadline passing exactly during generate, no deadline meaning no change, retries 0 reaching all five calls, per-chunk threads, and no leak out of a question.

## Group B: twelve of the nineteen Minor findings
(filled in as the tasks are done)

## Checkpoint questions
(three questions, answers withheld, at the end of the follow-up)
