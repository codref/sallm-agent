# Plan: raising the quality of sallm-agent

**Status:** all four phases are done, see [Progress](#progress). One decision is [still open](#decisions).  
**Date:** 2026-12-25  
**Baseline:** version 0.2.7, commit `82d9bf0` plus the uncommitted `identity` / `turn_notes` / `drain_extracts` work.  
**Related:** [how-the-agent-works.md](how-the-agent-works.md), [self-healing-optimize.md](self-healing-optimize.md), [oversized-briefings.md](oversized-briefings.md)

---

## Summary

The core design is sound: SQLite as the source of truth, a rebuildable vector index, a visible receipt, and one tool protocol. The weak spots are at the edges. When a tool prints too much, an embedder is down or a model call fails, the agent can lose the question, the answer or the whole turn.

Recommended order:

1. **Phase 0:** run the existing tests automatically on every push.
2. **Phase 1:** stop losing turns. Eight defects, most of them small fixes.
3. **Phase 2:** measure answer quality over full turns, then improve memory against that measure.
4. **Phase 3:** add what host applications need: streaming, cancellation, tool approval, memory management.
5. **Phase 4:** packaging, observability and documentation.

If only one thing gets done, do Phase 1.

---

## Progress

Fixed in the working tree on 2026-12-25, each with a regression test where one is possible. [CHANGELOG.md](../CHANGELOG.md) has the details.

All items of Phases 0 to 4 are done.

Some things turned out differently from the plan:

- **Corrections (2.7)** were tested with `gemma4` e4b and e2b. Asking for the outdated fact in the extraction reply broke its JSON often enough to lose new facts, so a separate short question does it. On 44 examples with default sampling it found 106 of 108 corrections and wrongly replaced 12 of 156 facts, most of them near misses such as a second flight to the same city.
- **Extraction (1.8)**: marking the new messages apart from the earlier ones raised the share of new facts that were kept from 17 to 25 of 30 on e4b, and from 15 to 29 of 30 on e2b.
- **Timeouts (1.7)**: LiteLLM drops the timeout, API key and headers for Ollama embeddings and always retries OpenAI ones, so the embedder works around both.

- **Schemas (2.8)** are used for extraction and ingest, not for the controller. With a schema, e4b kept 41 of 42 facts instead of 36, and e2b 34 instead of 25. For the controller it made e4b think although thinking was off, and 7 of 30 decisions were lost.
- **Token ratio (2.10)**: Italian measured about the same as English on Gemma, close to 4 characters per token. Logs and numbers are the real problem: an estimate was 27% too low there. The ratio is corrected downwards only.

- **Cancellation (3.3)** ends the turn at once, also while the model is writing. Measured on the local server: GPU load went from 94% to 0. This needs streamed replies, so `ollama/` models are always streamed inside a turn.
- **Full tool output (3.9)** is on by default with `state_path`. The reading tool is not listed in the system prompt, which has to stay the same from call to call. The mark in the cut result names it.
- **Shared memory (3.10)** shares facts, not messages, and only between agents that name the same `shared_memory`. Without a name, several users in one state file would see each other's facts.
- **Forgetting (3.6)** also removes the indexed text of the messages a fact came from; otherwise retrieval would bring it straight back. It is not a secure wipe.
- **A new defect** turned up on the way: a session id such as `..` made `clear()` delete the folder that holds the state file. It is fixed.

### What the evaluation found

`sallm eval` ([guide](evaluate.md)) showed eight defects that reading the code had missed. All are fixed. F29 to F32 came from sessions of 200 turns and from larger models.

| # | Finding |
|---|---------|
| F25 | With `ollama/` models and `think` not set, the model could think unseen until its budget was used up. The answer came back empty without a warning, and the next turn then answered the old question. |
| F26 | Both Gemma models write `calc --expression 4821 * 379` without quotes. The call failed, and the model often made up a result. A rule in the system prompt did not help; accepting the unquoted form did. |
| F27 | Gemma sometimes writes a tool call in its own form, which was shown to the user as the answer. |
| F28 | A fact and the message it came from took two of the four retrieval slots. |
| F29 | A correction replaced one stored fact, but the same fact is often stored in several wordings, for example when the agent repeats it. In one session, 8 of 9 corrected codes still had the old value stored as current. |
| F30 | Small models believed an outdated memory passage more than the conversation or a note before the passage. With the outdated passage alone in memory, e4b gave the old value in 25 of 40 answers although the correction was in the conversation. Saying that the passage is older cut that to 1 of 20. Moving the "out of date" note behind the passage raised right answers from 100 to 120 of 120 on three models. |
| F31 | `remember()` often merged a page of notes into one or two facts and dropped details, because its instruction was written for shell history. With an instruction for notes, e4b keeps 128 of 128 details instead of 120, e2b 128 instead of 123, and `bonsai-2:9b` 46 of 64 instead of 37. |
| F32 | `bonsai-2:27b` writes `<function=run>` with plain command lines inside, which was not read as a tool call. |

### Results

14 scenarios, three times each, with `gemma4` e4b (the default model) and e2b:

| | e4b: 0.2.7 | e4b: before 2.8 to 2.13 | e4b: now | e2b: 0.2.7 | e2b: before 2.8 to 2.13 | e2b: now |
|---|---:|---:|---:|---:|---:|---:|
| Answer score | 89% | 96% | 99% | 79% | 88% | 97% |
| Answers fully right | 88% | 96% | 99% | 75% | 86% | 96% |
| Said "not known" although told | 5% | 1% | 0% | 3% | 4% | 0% |
| Model calls per turn | 3.2 | 3.3 | 2.6 | 3.1 | 3.3 | 2.3 |
| Prompt tokens per turn | 2,615 | 2,450 | 1,912 | 2,544 | 2,451 | 1,892 |
| Reply tokens per turn | 408 | 341 | 195 | 525 | 454 | 213 |
| Invented answers | 1 of 18 | 0 of 18 | 0 of 18 | 2 of 18 | 0 of 18 | 2 of 18 |

- e2b gained most. On e4b the last changes left the score about level and mainly cut the cost: a quarter fewer model calls.
- Differences of two or three points are within the noise of three runs.
- e2b still invents an answer now and then when the session never held one. This did not improve.
- Now and then e4b reports a wrong total although `calc` returned the right one.
- The larger models score 99% to 100%; see [Models compared](evaluate.md#models-compared).
- `think` stays unset by default. Turning it off scored 94% instead of 98% on e2b, and the same on e4b.

### Growing sessions

Sessions of 200 turns in which door codes are told, corrected and asked for ([table](evaluate.md#growing-sessions)). Prompt size stays flat once the history window is full, so the cost of a turn does not grow with the session.

After each of two sessions with e4b, every corrected code was asked for once more:

| | Before F29 and F30 | Now |
|---|---:|---:|
| Right during the session | 76 of 78 | 78 of 78 |
| Corrected codes right at the end | 18 of 20 | 20 of 20 |
| Corrected codes with the old value still stored as current | 8 of 20 | 1 of 20 |

A third session, run only with the current code, was right throughout as well.

`top_k` stays at 4. Eight passages scored the same 99%.

What remains:

- A fact that hardly resembles the question can miss the four passages. "The water filter is packed too" is not always found for "what have I packed".
- `bonsai-2:9b` still drops facts from longer notes. `remember(index_raw=True)` also stores the original text and makes up for that.

The current results are stored in [baselines/](baselines/) for `sallm eval --compare`.

The findings below describe the code before these fixes.

---

## What was checked

- The 221 offline tests pass in about 43 s. The end-to-end tests, which need live models, were not run.
- The agent, turn loop, prompt, memory, state and tool modules were read closely. The optimizer, tracing, metrics and CLI were only skimmed.
- Suspected defects were reproduced with small scripts using a fake model and embedder. The **Evidence** column says which findings were reproduced and which come from reading the code.

---

## Findings

### Turns that are lost or damaged

| # | Finding | Evidence |
|---|---------|----------|
| F1 | A large tool result pushes the user's question out of the prompt. With 200,000 characters of output, the next model call held the system text, the turn notes and a cut-off tool result, but no question. | Reproduced |
| F2 | Tool output has no size limit. All 200,213 characters went into SQLite and are reloaded on every resume. The prompt keeps only the beginning, so an error message at the end is lost. | Reproduced |
| F3 | If the embedder fails, `ask()` raises after the answer was already generated. The answer is neither returned nor stored. A failed extraction call takes the same path. | Embedder reproduced, extraction read |
| F4 | Reopening a session that has unindexed chunks raises when the embedder is down, so the session cannot be opened at all. | Reproduced |
| F5 | If the model call fails, the user message stays stored without a reply. The next prompt then has two user messages in a row. | Reproduced |
| F6 | A tool that prints bytes that are not UTF-8 raises `UnicodeDecodeError` out of the runner. | Reproduced |
| F7 | Tools inherit the host's standard input. A tool that reads it consumed the next line meant for the chat. | Reproduced |
| F8 | On timeout only the direct child is killed. A process it had started kept running. | Reproduced |
| F9 | No request timeout is set, so LiteLLM's default applies: 600 s per chat request in the installed 1.101.0. On OpenAI-compatible servers a failed connection was also tried three times, so a stalled server could block a turn for far longer. | Reproduced with a blocked network |

### Memory quality

| # | Finding | Evidence |
|---|---------|----------|
| F10 | One fact was stored three times over three turns, because each extraction rereads the last six messages. Reworded copies also get their own vectors and compete for the four retrieval slots. | Rows reproduced, vectors read |
| F11 | Search always returns the nearest chunks, however unrelated. The "miss flush" in queue mode needs zero hits, so it cannot fire once a session has anything indexed. | Reproduced |
| F12 | Retrieved memory repeats text that is already in the recent history, spending the budget twice. | Reproduced |
| F13 | Three queued extraction jobs sent three identical prompts, because the job's own message id is ignored. Older turns in the queue are never read. | Reproduced |
| F14 | Extraction runs before the answer is stored, so it does not see the current answer until a later turn. | Reproduced |
| F15 | `remember()` cuts its input at 8,000 characters. The result does not say so. | Reproduced |
| F16 | Nothing replaces an outdated fact. "The code is now X" sits beside the old one with equal weight. | Read |
| F17 | The HyDE call drops the API key, the headers and the thinking setting. The embedder has no API key option. A failed retrieval is swallowed and appears nowhere. | HyDE reproduced, rest read |
| F18 | Repeated `push` actions grow the skill stack without limit: 20 alternating pushes gave a depth of 21. | Reproduced |

### Engineering

| # | Finding | Evidence |
|---|---------|----------|
| F19 | The only workflow builds and publishes. It never runs the tests. | Read |
| F20 | No linter, type checker or coverage is configured, there is no `py.typed` marker, and no dependency has a minimum version. | Read |
| F21 | There are two tool loops, [turn.py](../src/sallm/turn.py) and `legacy_ask.py`. The second lacks the repeat-failure guard, the soft step limit and the cleanup of tool blocks in the last answer. | Read |
| F22 | Schema upgrades only add tables. Adding a column to an existing table is not supported. | Read |
| F23 | Trace export sends each event from the turn's own thread, with a 2 s timeout. A stalled collector slows every step. Failed tools are exported with status OK. | Read |
| F24 | Documentation has drifted; see [Phase 4](#phase-4-packaging-observability-and-documentation). | Read |

---

## Rules to keep

Any change below should respect what makes the library distinctive:

- Raw messages stay canonical, and the vector index stays rebuildable.
- Every loss or fallback shows up in the receipt. Silent failure counts as a bug.
- Tools remain command-line programs. No Pydantic or DSPy.
- `ask()` never runs the optimizer.
- The start of the prompt stays identical between turns, so servers can reuse their cache.
- Defaults suit a 4B model on a local machine.

---

## Phase 0: automatic checks

Small, and it protects everything after it.

| Item | Change | Done when |
|------|--------|-----------|
| 0.1 | Add a workflow that runs the offline tests on push and pull request, on Python 3.12 and 3.13. | A failing test blocks the merge |
| 0.2 | Make the publish workflow depend on the tests, and on the tag matching the version in `pyproject.toml`. | A release cannot ship with failing tests |
| 0.3 | Add Ruff with a modest rule set. Add type checking for the public modules first. | Both run in the workflow |
| 0.4 | Set minimum versions for the five dependencies and test against those minimums. | The workflow has a "lowest versions" job |

---

## Phase 1: stop losing turns

Each item gets a regression test that reproduces the finding first.

| Item | Fixes | Change | Done when |
|------|-------|--------|-----------|
| 1.1 | F1 | In `compile_prompt_messages`, reserve room for the current question before anything else in the history. Trim tool results before dropping messages. | The question is in every model call of its turn, whatever the tools print |
| 1.2 | F2 | Limit each tool result, with an optional limit per `CliTool`. Keep the beginning and the end, and say how much was cut. | A 200,000-character result is stored and shown within the limit |
| 1.3 | F3, F14 | Store the answer first, then index and extract. Failures there become entries in `result["warnings"]`, the receipt and the trace. | With the embedder down, the user still gets the answer |
| 1.4 | F4, F17 | Treat failed indexing on open, failed retrieval and a failed controller call as recorded fallbacks. The controller already has one for unreadable JSON. | A session opens and answers without the embedder, and the receipt says so |
| 1.5 | F5 | Mark a turn that failed, and leave its message out of the next prompt or pair it with a short note. | No two user questions in a row after an error |
| 1.6 | F6, F7, F8 | Run tools with closed standard input, tolerant decoding and their own process group, and kill the whole group on timeout. Add optional `env` and `cwd` to `CliTool`. | All three probes pass |
| 1.7 | F9, F17 | Add a request timeout and a small retry count for connection errors to the model and embedding profiles. Pass credentials to the embedder and HyDE. | A stalled server ends the turn with a clear error |
| 1.8 | F13 | Read the messages around each job's own message id, and merge neighbouring jobs into one call. | Three queued turns yield facts from all three |

---

## Phase 2: measure quality, then improve memory

### 2A. Measure first

Today `sallm optimize` scores single model calls. The controller, retrieval and extraction are never scored together, and the only full-turn data set with expected answers is one briefing with six questions.

- **2.1 `sallm eval`:** run scripted sessions through the real `Agent.ask` and score the answers. The scorer in [qa_trace_score.py](../tests/qa_trace_score.py) is a good start and should move into the package.
- **2.2 Wider scenarios:** recall after long filler, a corrected fact, a question with no answer in memory, oversized tool output, multi-step tools, Italian text, code.
- **2.3 Report per run:** answer score, false denials, invented answers, whether the right source was retrieved, model calls per turn, tokens and time.
- **2.4 Record a baseline** before changing any behaviour below, on the default model and one smaller model.

This also gives the [self-healing spec](self-healing-optimize.md) the full-turn measurement it lists as missing.

### 2B. Improve against the baseline

| Item | Fixes | Change |
|------|-------|--------|
| 2.5 | F11, F12 | Leave out hits already visible in the history, collapse near-duplicates and add a minimum score. Tune the score with 2.1, since it depends on the embedding model. |
| 2.6 | F22 | Add real, ordered schema migrations. Needed before 2.7. |
| 2.7 | F10, F16 | Give facts a status and a replacement link. Merge repeats, let a newer fact replace an older one, and keep both rows for provenance. |
| 2.8 | | Request JSON that follows a schema for the controller, extraction and ingest. `json_mode` currently only turns thinking off. LiteLLM's Ollama adapter already accepts a schema; check `sallm-server` before relying on it. Keep the current parser as the fallback. |
| 2.9 | F15 | Split long `remember()` input into several calls and report how many parts were read. |
| 2.10 | | Compare estimated tokens with the counts the server reports, and adjust the ratio per model. Four characters per token undercounts Italian and code, as [server.py](../src/sallm/server.py) notes. Show both numbers in the receipt. |
| 2.11 | | Skip the controller call when `converse` is the only skill and query rewriting is off. It then supplies little beyond the goal, so this saves one model call per turn. |
| 2.12 | F18 | Pushing a skill that is already on the stack returns to it, and depth is capped. |
| 2.13 | | Apply `Skill.max_steps` and `budget_overrides`, which are declared but ignored, or remove them. |

---

## Phase 3: what could be added for host applications

Ordered by value to someone embedding the library.

| Item | Addition | Why |
|------|----------|-----|
| 3.1 | **Tool approval:** a `before_tool` callback that can allow, deny or rewrite a command | The Linux history example already ships a `bash_run` tool, and the library gives the host no way to stop a command |
| 3.2 | **Progress events and streaming:** `ask(on_event=...)` for steps, tools and answer text | On a local 4B model the user waits through several calls with no sign of progress. Text must be held back until it is clearly not a tool call |
| 3.3 | **Cancellation and a time limit per turn**, checked between steps and passed on to running tools | A user cannot stop a turn cleanly today |
| 3.4 | **One tool loop:** run the in-memory mode through `TurnRunner` and delete the copy (F21) | Every loop fix must currently be written twice. Do this before 3.2 and 3.3 |
| 3.5 | **`Agent.close()` and `with Agent(...)`** | Databases stay open until the process ends |
| 3.6 | **Memory management:** list, correct, forget and export memories; list and delete sessions | `clear()` is all or nothing, and the guide tells hosts not to touch the database |
| 3.7 | **Typed results:** a `TypedDict` for the `ask()` result and `py.typed` | Editors and type checkers can help. The result stays a plain dict |
| 3.8 | **Usage hook per agent**, beside the process-wide one | Two agents in one process share a single hook today |
| 3.9 | **Full tool output on demand:** save the uncut result and offer a small read tool | Builds on 1.2, so trimming loses nothing |
| 3.10 | **Shared memory across sessions**, opt-in, with the source session shown | Useful for facts about the user. Needs 2.7 and 3.6 first |
| 3.11 | **Async wrapper** | Only if a real host needs it. Threads work for now |

---

## Phase 4: packaging, observability and documentation

- **4.1 `sallm doctor`:** check that the server answers, both models are present, the embedding size matches and the data folder is writable. Print the exact fix for each problem.
- **4.2 Traces:** send from a background queue, mark failed tools as errors, and use the real package version instead of the fixed `0.1.0` (F23).
- **4.3 Metrics server:** listen on this machine only by default, with a `--metrics-host` option. The Docker setup scrapes from a container and will need that option.
- **4.4 Start-up:** `import sallm` took 1.2 s, nearly all of it LiteLLM, which also tries to download a price list from GitHub when imported. Import it on the first model call, and use its bundled price list by default (`LITELLM_LOCAL_MODEL_COST_MAP`), since this is a local-first library.
- **4.5 Lance store:** seven broad exception handlers in [lance.py](../src/sallm/memory/lance.py) hide the original error. Log it, and record when hybrid search falls back to dense.
- **4.6 Documentation fixes:**
  - The README, the optimize guide and the small chat example refer to `profile.json`, `profile-cpu.json` and `profile-gemma.json`, which are not in the repository.
  - [how-the-agent-works.md](how-the-agent-works.md) puts the goal in the system text and memory before the history. The code now places both after the history.
  - [agent-instructions.md](agent-instructions.md) assumes the package is not on PyPI, although a publish workflow exists.
  - `soft_max_steps`, `pin_skill`, `identity`, `turn_notes` and `drain_extracts()` are not documented.
- **4.7 Changelog**, plus a short contributing guide covering the offline and live tests.
- **4.8 Remove tracked editor files:** `.idea/` is ignored but still committed.

---

## Order and dependencies

| Release | Contents | Depends on |
|---------|----------|------------|
| 0.2.8 | Phase 0 and Phase 1 | Committing the current work first |
| 0.3.0 | 2.1 to 2.13 | Phase 1, so failures do not distort the baseline |
| 0.4.0 | 3.1 to 3.8 | 3.4 first; 3.6 needs 2.7 |
| 0.5.0 | 3.9, 3.10, rest of Phase 4 | 1.2, 2.7, 3.6 |

The documentation fixes (4.6) and 4.8 depend on nothing and can go into any release.

---

## Not planned

- Pydantic, DSPy or a general plugin system.
- Python functions as tools. The command-line contract keeps tools isolated and testable.
- Replacing the transcript with summaries by default.
- A second vector backend, until someone needs one. The `VectorStore` contract is enough.

---

## How to tell it worked

- No reproduced finding in F1 to F8 can be triggered, and each has a test.
- The current question is present in every model call.
- With the embedder off, every turn still returns an answer and a warning.
- The full-turn score is at or above the baseline after each Phase 2 change, with fewer invented answers on questions memory cannot answer.
- Model calls per simple turn drop when only one skill is registered.

---

## Decisions

The recommendations were followed. Changing the default of the first one is still open.

1. **Tool environment.** Tools inherit every environment variable, including API keys. Passing only a chosen list is safer but would break tools that rely on inherited values. Recommendation: keep inheriting in 0.2.8, add `CliTool.env`, and change the default in 0.4.0 with a notice.
2. **In-memory mode.** Keep it as a thin mode of the single loop, or require `state_path`? Recommendation: keep it, since plain `sallm chat` and many tests use it.
3. **Outdated facts.** Replace them automatically, or only when the user corrects something explicitly? Recommendation: explicit corrections first, and widen only if the evaluation supports it.
