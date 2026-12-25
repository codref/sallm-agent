# Agent instructions: integrate `sallm` into a project

Copy this file into the consuming project's agent context (e.g. `.cursor/rules/`, `AGENTS.md`, or a skill). Follow it when adding or changing code that uses **sallm-agent**.

---

## What this library is

`sallm` is a **minimal tool-calling agent** for **local small LLMs** (default: Gemma 4 4B via Ollama).

It keeps long sessions predictable with:

- **SQLite** — canonical raw messages, goals, skill stack, chunks
- **LanceDB** — rebuildable vector index (not source of truth)
- **Skills** — session modes (prompt fragment + optional tool subset)
- **ContextReceipt** — visible token budget for each turn

It is **not** an invisible RAG black box. Do not wrap it in layers that hide receipts, invent memory stores, or replace the message transcript with summaries by default.

Python: `>=3.12`. Package name: `sallm-agent`. Import package: `sallm`.

---

## Prerequisites (host)

Before coding against `sallm`, ensure:

```bash
ollama pull gemma4:e4b-it-qat
ollama pull qwen3-embedding:0.6b
# Ollama listening at http://localhost:11434 (default)
```

Without Ollama + these models, `agent.ask(...)` will fail at runtime.

---

## Install into the project

```bash
# released version from PyPI
uv add sallm-agent

# or the current main branch
uv add git+https://github.com/codref/sallm-agent.git
# or path during local development
uv add --editable /path/to/sallm-agent

# pip
pip install "sallm-agent @ git+https://github.com/codref/sallm-agent.git"
```

Core deps pulled in: `litellm`, `openai`, `httpx`, `typer`, `rich`, `peewee`, `lancedb`.  
There is **no** DSPy or Pydantic dependency — do not add them “for sallm.”

Ignore / do not commit runtime state:

```
.sallm/
*.db
```

---

## Default integration pattern (durable session)

Always prefer durable state for real apps. Resume = same `state_path` + `session_id`.

```python
from pathlib import Path

from sallm import Agent, RetrievalConfig, Skill, SkillRegistry
from sallm.tools import CliTool, builtin_tools

DATA = Path(".sallm")
DATA.mkdir(exist_ok=True)

agent = Agent(
    tools=builtin_tools(("calc", "echo")),  # or "all" / "none" / custom CliTool map
    state_path=DATA / "state.db",
    vector_path=DATA / "vectors",
    session_id="demo",
    retrieval=RetrievalConfig(
        memory_gate=True,
        search_mode="dense",  # or "hybrid"
        use_instruct=True,
        use_rewrite=False,
        use_hyde=False,
    ),
    # optional: model="ollama/gemma4:e4b-it-qat",
    # optional: api_base="http://localhost:11434",
    # optional: max_steps=5,          # hard limit of tool rounds in one turn
    # optional: soft_max_steps=3,     # after this many, the model is told to wrap up
    # optional: identity="You are Bishop, the lab assistant.",  # replaces the default opening line
    # optional: tool_output_chars=8000,
    # optional: replace_corrected=False,  # keep facts the user has corrected
    # optional: before_tool=check,    # allow, refuse or replace each tool call
    # optional: turn_timeout=120,     # seconds a turn may take
)

result = agent.ask("Remember the code is PURPLE-42.")
answer = result["answer"]
receipt = result["receipt"]  # ContextReceipt as dict — keep for debugging/UI
goal = result["goal"]
stack = result["stack"]      # list[{"skill", "depth", "note"}]
```

### `ask()` return shape

| Key | Meaning |
|-----|---------|
| `answer` | Final assistant text |
| `steps` | ReAct / tool steps for the turn |
| `metrics` | Token/usage summary |
| `receipt` | Prompt budget breakdown (or `None`) |
| `goal` | Current session goal string. Empty when the controller had nothing to decide (one skill, no query rewriting); `Agent(always_control=True)` always sets it |
| `stack` | Active skill frames |
| `warnings` | Parts that failed without stopping the turn, e.g. `"retrieval: ConnectError: …"`. Empty when all went well |
| `stopped` | Present only if the turn stopped early |

`ask()` also takes:

| Argument | Meaning |
|----------|---------|
| `images` | `ImageMention` values to show with the question (`@path` in the text works too) |
| `turn_notes` | Text for this turn only (date, location, UI state). The model sees it; history, memory and facts never do |
| `pin_skill` | Use this skill for the turn instead of the controller’s choice |
| `timeout` | Seconds this turn may take, instead of `Agent(turn_timeout=…)` |
| `on_event` | A function that gets the progress of the turn, instead of `Agent(on_event=…)`; see [Showing progress](#showing-progress) |

If the model call fails, `ask()` raises. The session stays usable: the question is kept, with a short note in place of the answer. The embedder being down is not an error, only a warning.

The result is a plain dict. For editors and type checkers it is typed as `sallm.TurnResult`.

### Showing progress

```python
def show(event):
    if event["type"] == "text":
        print(event["text"], end="", flush=True)
    elif event["type"] == "discard":
        print("\r(using a tool)")
    elif event["type"] == "tool_start":
        print("$", " ".join(event["command"]))

result = agent.ask(text, on_event=show)
```

| `type` | Fields | When |
|--------|--------|------|
| `status` | `stage`: `control`, `memory`, `model` (with `step`) or `facts` | A stage begins. `facts` comes after the answer |
| `thinking` | `step` | The model reasons before it replies |
| `text` | `text`, `step` | The next piece of the reply. Tool calls are never part of it |
| `discard` | `step` | Drop the text of this step: a tool call followed, or the reply is requested again |
| `tool_start` | `name`, `command` | A tool starts |
| `tool_end` | also `returncode`, `observation`, `refused` | It ended |
| `answer` | `text` | The stored answer. Show this one in the end; it can differ from the streamed text |

The function is called in the thread that called `ask()`. If it raises, `warnings` says so and the turn goes on without events.

### Stopping a turn

```python
from sallm import TurnCancelled, TurnTimeout

try:
    result = agent.ask(text, timeout=120)
except TurnTimeout:
    ...  # took longer than 120 s
except TurnCancelled:
    ...  # another thread called agent.cancel()
```

- `agent.cancel()` may be called from any thread. Running tools are killed and `ask()` ends at once, also while the model is writing.
- Replies of `ollama/` models are streamed inside a turn, so the server stops working too. With other providers that needs `on_event`; otherwise the server may finish the reply nobody waits for.
- Both exceptions are `TurnStopped`. The question stays in the session with a note, as after a failed model call, and so do the tool steps that ran.
- If the answer is already there when the turn is stopped, `ask()` returns it. Indexing and fact extraction are left for a later turn, and `warnings` says so.

### Lifecycle rules

- Construct **one** `Agent` per session (or reuse after restart with same paths/ids).
- Call `agent.ask(text)` for each user turn — do not manually append to `agent.messages` for durable mode.
- Call `agent.remember(text, source=…)` to **preload meaning** into session memory (LLM interprets the block into English facts, indexes them). Ingest stays out of the recent-history window. Input is read in parts of 8,000 characters, up to 8 parts (one LLM call each).
- `agent.remember()` and `agent.drain_extracts()` are not turns: `cancel()` does not stop them.
- An agent runs one turn at a time. A second `ask()` meanwhile raises `RuntimeError`.
- Call `agent.close()` when done, or use `with Agent(...) as agent:`. Pending work waits in the state file. A `vector_store` or `trace` you passed in stays open.
- `agent.clear()` wipes the session in SQLite + vectors and resets to root skill `converse`.
- With `extract_mode="queue"`, call `agent.drain_extracts()` after delivering the answer: it runs the postponed fact extraction and returns how many turns were read.
- Without `state_path`, the agent keeps the transcript in memory and sends all of it (optionally trimmed). Prefer `state_path` for anything longer than a few turns. `remember()` requires durable state.

### `remember()` — meaning-first ingest

Use when the app has source text that should be searchable later in **ordinary English** (e.g. shell-history blocks). Raw argv/log lines often fail dense retrieval; `remember` runs an ingest LLM prompt, stores grounded facts, and indexes those.

```python
agent = Agent(
    tools={},
    state_path=".sallm/state.db",
    vector_path=".sallm/vectors",
    session_id="ops",
)
info = agent.remember(
    "docker login\nssh deploy@203.0.113.10\n",
    source="zsh_history:1200-1210",
)
# info["facts"], info["fact_texts"], info["message_id"]
# later:
agent.ask("What remote host did I use after docker login?")
```

| Key | Meaning |
|-----|---------|
| `message_id` | Canonical ingest message id |
| `facts` / `fact_texts` | Grounded English units written |
| `repeated` | Facts that were already known |
| `parts` | How many parts the input was read in |
| `skipped_chars` | Characters beyond the last part: stored, but not read for facts |
| `warnings` | Parts that failed. It raises only if every part did |
| `raw_chunks` | Only if `index_raw=True`, which also makes the original text searchable. Use it when no detail may be lost: small models can leave a fact out |
| `usage` | Ingest LLM usage |

`remember_many([...])` batches strings or `{text, source}` dicts. Do **not** poke SQLite/Lance from app code.

The ingest prompt defaults to built-in `INGEST_INSTRUCTION`. Override via compiled profile keys `instructions.ingest` / `demonstrations.ingest` (alias `remember` accepted). Optimize offline with `sallm optimize --task ingest`.

---

### Managing memory

```python
for m in agent.memories():
    print(m.id, m.text, m.session)

agent.correct_memory(3, "The badge number is 5520.")
report = agent.forget_memory(3, erase_messages=True)
data = agent.export_memory()          # plain data for json.dump
agent.sessions()                      # every session in the state file
agent.delete_session("old-session")   # for the own one use agent.clear()
```

- `forget_memory(id)` removes the fact, the older facts it had replaced, and the indexed text of the messages it came from. The messages stay in the history, so the agent can still read them there while they are recent. `erase_messages=True` replaces their text, and the replies to them, by a note.
- The same thing can be remembered twice in other words. Look at `memories()` again after forgetting something.
- Another `Agent` that has the same session open keeps erased messages until it is opened again.
- **This is not a secure wipe.** Old pages of the SQLite file and old versions of the LanceDB files can still hold the text. So can traces and logs.
- Call these between turns, not during one. `sallm.list_sessions(state_path)` works without an agent.

### Sharing facts between sessions

```python
Agent(state_path="state.db", session_id="friday", shared_memory="user-17", ...)
```

Agents with the same state file and the same `shared_memory` name share their facts. Messages stay in their own session. A fact from another session is marked with that session, in the prompt and in the receipt. It is off by default.

- **Use one name per person.** Everything told under a name can be repeated to anybody who uses it.
- `clear()` and `delete_session()` keep shared facts. Remove those with `forget_memory()`, or all of them with `delete_session("shared:user-17")` on an agent that does not use them.
- Facts learned before the option was turned on stay in their session.

### Using it from asyncio

```python
from sallm import AsyncAgent

async with AsyncAgent(Agent(...)) as agent:
    result = await agent.ask(text)
    async for event in agent.stream(text):   # the events above, then {"type": "result", "result": …}
        ...
```

The agent runs in a thread of its own. Cancelling the task stops the turn. `before_tool` may be an `async def` function. `await agent.run(lambda a: a.memories())` reaches the other methods.

---

## Public API (use these)

```python
from sallm import (
    Agent,
    AsyncAgent,
    CliTool,
    CompiledProfile,
    ContextReceipt,
    EmbeddingProfile,
    LanceVectorStore,
    Memory,
    ModelProfile,
    Prompt,
    RememberResult,
    RetrievalConfig,
    Skill,
    SkillRegistry,
    ToolCall,
    ToolResult,
    TurnCancelled,
    TurnResult,
    TurnStopped,
    TurnTimeout,
    VectorHit,
    VectorQuery,
    VectorRecord,
    VectorStore,
    list_sessions,
    DEFAULT_MODEL,
    DEFAULT_API_BASE,
)
from sallm.tools import builtin_tools
```

Do **not** import private modules (`turn`, `facts`, `control`, etc.) from app code unless extending the library itself.

---

## Skills

Skills are **modes**, not tools. Default skill is always `converse` (auto-registered).

```python
skills = SkillRegistry([
    Skill(
        name="calc_only",
        description="User wants math; use calc tool only.",
        prompt="Active skill: calc_only.\nSolve with the calc tool; keep answers short.",
        tools=("calc",),  # None = all Agent tools
    ),
    # converse is added automatically if omitted
])

agent = Agent(
    tools=builtin_tools(("calc", "echo")),
    skills=skills,
    state_path=".sallm/state.db",
    session_id="math",
)
```

| Field | Role |
|-------|------|
| `name` | Must match controller routing |
| `description` | Shown to the controller each turn |
| `prompt` | Injected into system prompt while active |
| `tools` | Subset of registered tools (`None` = all) |
| `max_steps` / `budget_overrides` | Used instead of the agent’s own while the skill is active |

Do not confuse skills with tools. Tools are CLI subprocesses invoked via `` ```run `` blocks.

---

## Custom tools

Tools are **CLI processes**, not Python callables.

Contract:

| Rule | Detail |
|------|--------|
| Identity | Tool name = first argv token the model uses |
| Help | Binary must support `--help` |
| Args | CLI flags only (no JSON blobs) |
| Intermediate | stdout may start with `[intermediate]` for multi-round |

```python
from sallm import Agent, CliTool

my_tool = CliTool(
    name="weather",
    argv=["/usr/local/bin/my-weather"],
    summary="Get weather. Flags: --city CITY",
)

agent = Agent(
    tools={"weather": my_tool, **builtin_tools(("echo",))},
    state_path=".sallm/state.db",
    session_id="ops",
)
```

Model invokes tools like:

````markdown
```run
calc --expression "2**10"
```
````

Shipped builtins: `echo`, `calc`, `dig` via `builtin_tools(...)`.

Optional `CliTool` fields:

| Field | Meaning |
|-------|---------|
| `max_output_chars` | Longest output kept; the middle is cut out. Default: `Agent(tool_output_chars=…)`, else the size of the prompt budget. `0` = no limit |
| `env` | Variables to add or change; `None` as a value removes one. **Tools inherit the host’s environment, API keys included**, so remove what a tool should not see |
| `cwd` | Working directory |

**Looking up what was cut.** With `state_path`, the uncut result is saved in `tool_output/<session>/` beside the state file, and the mark in the cut result tells the model how to search it: `read_output --id 1 --find TEXT` or `--start N`. The last 20 long results of a session are kept, up to 5 million characters each, and `clear()` removes them. `Agent(keep_tool_output=False)` turns it off, for example when tools print secrets.

A tool gets no standard input. On a timeout it is stopped together with every process it started.

### Approving tool calls

Tools run as your user, and the model decides what they get. For a tool that can change something, pass a check:

```python
from sallm import ToolCall

def check(call: ToolCall):
    if call.name != "bash_run":
        return True
    if "rm" in call.args[-1].split():
        return "deleting files is not allowed"
    return ask_the_user(call.command)

agent = Agent(tools=TOOLS, before_tool=check)
```

| Return | Effect |
|--------|--------|
| `True` | Run it |
| `False` or a text | Refuse it. The model is told so, with the text as the reason |
| A list, such as `["bash_run", "--command", "ls"]` | Run this instead. The model sees the command that ran |
| Anything else, or an exception | Refuse it, with an entry in `warnings` |

- All calls of a step are checked before the first one runs.
- A refused call is not asked about again in the same turn. A changed one is.
- The time spent in the check does not count toward the time limit of the turn.
- A ```file payload is a path in `call.args`; the file can be read during the check.
- Refused calls have `"refused": True` in `steps[…]["tool_calls"]`.

The check sees the command line, not what the tool does with it. Looking for forbidden words, as above, is easy to get around: for a tool that runs shell commands, ask the user or allow a short list.

In the terminal, `sallm chat --approve` asks before each call. `sallm.cli.approve.TerminalApproval` does the same for your own program.

---

## Retrieval knobs

`RetrievalConfig` (or constructor aliases):

| Knob | Typical default | Notes |
|------|-----------------|-------|
| `memory_gate` | `True` | Skip indexing low-value chatter |
| `search_mode` | `"dense"` | or `"hybrid"` |
| `use_instruct` | `True` | Qwen instruct-prefixed queries |
| `use_rewrite` | `False` | Extra LLM rewrite — costlier |
| `use_hyde` | `False` | Hypothetical doc — costlier |

CLI-equivalent labels: `raw` \| `instruct` \| `rewrite` \| `hyde` \| `rewrite+hyde`.

Token budgets live on `ModelProfile` (Gemma defaults) and are overlaid from compiled profile `budgets` when that JSON is loaded:

| Budget | Default | Role |
|--------|---------|------|
| `prompt_budget` | 4096 | Soft cap for compiled prompt |
| `recent_history_tokens` | 1800 | Verbatim recent transcript |
| `retrieval_tokens` | 800 | Cap for injected vector hits |

Requests to the model and the embedder are configured on `ModelProfile` and `EmbeddingProfile`:

| Field | Default | Role |
|-------|---------|------|
| `request_timeout` | 600 s chat, 120 s embedding | A request that takes longer fails. It is not repeated |
| `request_retries` | 2 | Extra tries after a refused connection, a rate limit or a 5xx answer |
| `api_key`, `extra_headers` | — | The embedder uses the chat model’s unless it has its own, but only on the same `api_base` |
| `min_similarity` (embedding) | 0.25 for qwen3-embedding:0.6b, else off | Hits below this cosine similarity are not retrieved. Measure before setting it for another model |

The same `budgets` object can set `native_run_tool: true` for models trained on native function calling
(e.g. gpt-6-luna behind a LiteLLM proxy). Given tools only as ```run text, such models often reply with
empty content: they try to call a function that was never offered and the provider drops the call. With
the flag on, ReAct calls also offer one native `run` function, and its calls are folded back into a
```run block in the reply (`sallm.tools.native`), so the runner and transcript are unchanged. Control and
extraction (JSON) calls never get it.

**Important:** A huge single user turn (briefing/transcript) is stored and indexed, but may **drop out of the recent-history window**. Later answers depend on retrieval under the 800-token cap. Do not assume “it was said once → it stays in the prompt forever.” Prefer short durable facts, or raise budgets / `top_k` deliberately and measure via `receipt`.

---

## Vector store contract (optional swap)

Default: `LanceVectorStore` beside `state_path`.

To plug another backend, implement `VectorStore`: `upsert` / `search` / `delete_session` / `close` using `VectorRecord`, `VectorQuery`, `VectorHit` (`sallm.memory.types`). Pass `vector_store=...` into `Agent`. Do not change agent call sites for a backend swap.

A store may also have `delete(ids)`. Without it, forgetting one memory embeds the whole session again.

SQLite keeps chunk text + `indexed` flags; Lance can be rebuilt after a crash.

---

## Profiles / offline optimize

Neutral JSON profiles live under `sallm/profiles/`. Chat/runtime **loads** a profile; it does **not** optimize at startup.

```bash
uv run sallm optimize --dataset data/cases.jsonl --profile path/to/profile.json --task converse --teacher ollama_chat/gemma4:e4b-it-qat --out path/to/profile.opt.json
```

Load via `compiled_profile=CompiledProfile(...)` only when the project already has a compiled artifact. Do not run optimize in request paths.

---

## CLI (smoke / debug)

```bash
uv run sallm chat \
  --state-path .sallm/state.db \
  --vector-path .sallm/vectors \
  --session long1 \
  --retrieval-query instruct \
  --search dense \
  --memory-gate \
  --extract waterfall \
  --tools echo,calc
```

Slash commands: `/help`, `/clear`, `/history`, `/prompt`, `/state`, `/stack`, `/memory`, `/facts`, `/correct ID TEXT`, `/forget ID [all]`, `/context`, `/quit`.

`--approve` asks before each tool call, `--turn-timeout 120` limits a turn, and Ctrl-C stops the running turn.

`sallm doctor` checks the server, both models, the context length and the state file, and prints the command that fixes a problem. It exits with 1 if something is wrong. `sallm sessions --state-path …` lists the stored sessions, and `--export ID` or `--delete ID` works on one of them.

Use the CLI to verify Ollama + retrieval before wiring the library into the app.

---

## Turn pipeline (mental model)

```text
user → persist raw message (SQLite)
  → goal/skill control (small JSON LLM call, skipped with a single skill)
  → vector retrieve (embed + LanceDB)
  → budgeted prompt + ReAct ```run tools
  → persist answer
  → index chunks + extract grounded facts
```

Derived facts must cite source message ids. Vectors are a rebuildable index, not canonical history.

---

## Do / don't for implementing agents

**Do**

- Use `state_path` + `session_id` for any multi-turn product surface
- Surface `result["receipt"]` (and optionally `goal` / `stack`) in logs or debug UI
- Pass `before_tool` when a tool can change or send something
- Log `result["warnings"]`: the user got an answer, but something behind it needs attention
- Register project-specific `Skill`s with clear controller `description`s
- Add tools as CLI binaries/`CliTool` entries with `--help` and flag args
- Keep `.sallm/` out of git
- Keep answers inspectable: prefer retrieval + receipt over silent summarization

**Don't**

- Call `ask()` without Ollama models available in prod/dev docs
- Treat LanceDB as the source of truth
- Stuff entire meeting transcripts into every follow-up and expect them in-prompt
- Introduce Pydantic/DSPy wrappers “because agents usually use them”
- Optimize prompts on every request
- Bypass `Agent` to poke SQLite/Lance unless writing library extensions or migrations
- Leave out `state_path` for hour-scale sessions

---

## Minimal checklist for a PR that adds sallm

1. Dependency on `sallm-agent` declared; Python ≥ 3.12
2. Ollama models documented in README / runbook
3. Durable paths + stable `session_id` strategy
4. Tools/skills registered for the product domain
5. `.sallm/` (or chosen data dir) gitignored
6. At least one smoke path: library `ask()` or `sallm chat --script …`
7. Failures / empty answers inspectable via `receipt` + `/memory`-style debugging

---

## Further reading (upstream repo)

- `README.md` — setup, library snippet, CLI
- `docs/how-the-agent-works.md` — stage-by-stage + budgets
- `docs/skills.md` — skill stack and controller actions
- `docs/oversized-briefings.md` — long transcript failure mode
- `docs/optimize-prompts.md` — offline profile tuning
