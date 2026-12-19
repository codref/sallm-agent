<p align="center">
  <img src="docs/sallm-logo.png" alt="SALLM logo" width="160" />
</p>

# sallm-agent

Minimal tool-calling agent (`sallm`) for **local small LLMs** (default: Gemma 4 4B via Ollama).

**Focus:** keep context predictable over long sessions — durable SQLite state, LanceDB retrieval, a skill stack, and a visible `ContextReceipt` that explains token spend.

Not an invisible RAG black box: raw messages stay canonical; vectors are a rebuildable index; derived facts must cite source message ids.

## Setup

```bash
ollama pull gemma4:e4b-it-qat
ollama pull qwen3-embedding:0.6b

uv sync --extra dev
```

Core deps include `peewee` (SQLite ORM) and `lancedb` (vector index). There is **no** DSPy/Pydantic dependency.

## Examples

- [`examples/imap_inbox/`](examples/imap_inbox/) — durable IMAP inbox Q&A (CLI tools + long-session recall). See the docstring in `agent.py`.
- [`examples/linux_history/`](examples/linux_history/) — durable bash/zsh history Q&A + live `bash_run` (usage-story inference). See the docstring in `agent.py`.
- [`examples/small_chat/`](examples/small_chat/) — inject a CompiledProfile at runtime; model comes from the profile’s `target_model` (`--profile path.json`). Example profiles: `profile.json`, `profile-cpu.json`, `profile-gemma.json` (not under `src/sallm/profiles/`).

## Turn pipeline

```
user → persist raw message
  → goal/skill control (small JSON call)
  → vector retrieve (Qwen embed + LanceDB)
  → budgeted prompt + ReAct ```run tools
  → persist answer
  → extract grounded facts + index chunks
```

## Library

```python
from sallm import Agent, RetrievalConfig, Skill, SkillRegistry
from sallm.tools import builtin_tools

agent = Agent(
    tools=builtin_tools(("calc", "echo")),
    state_path="/tmp/sallm/state.db",
    vector_path="/tmp/sallm/vectors",
    session_id="demo",
    retrieval=RetrievalConfig(
        memory_gate=True,
        search_mode="dense",  # or "hybrid"
        use_instruct=True,
        use_rewrite=False,
        use_hyde=False,
    ),
)
result = agent.ask("Remember the code is PURPLE-42.")
print(result["answer"])
print(result["receipt"])  # ContextReceipt as dict
print(result["goal"], result["stack"])
```

Resume by reusing `state_path` + `session_id`.

**Preload memory (meaning-first):** `agent.remember(text, source="…")` runs an ingest LLM prompt, stores English facts for retrieval, and does **not** fill the recent-history window. Use for shell-history blocks and other raw dumps that should answer ordinary-English questions later. See [docs/agent-instructions.md](docs/agent-instructions.md).

**Tool-call dialects:** models trained on native function calling often mix their own call format into a ```run block (Qwen's `<tool_call><function=…>` XML, Hermes JSON, command lines in `<tool_call>` tags, or a ```run block closed with `</function></tool_call>`). `sallm.tools.calls.read_calls(text, tool_names)` reads all of them in one pass: it returns the commands, the prose, the shapes it repaired and any unknown tool names. The turn loop runs repaired calls in canonical ```run form and records them that way. A reply whose call cannot be read gets one nudge naming what was found, and the broken text is never kept as an example. Past assistant turns are cleaned the same way when the prompt is built, so an old broken call in the history does not teach the model to repeat it. Each repair emits a `call_repaired` trace event.

**Usage hook:** `sallm.llm.set_usage_hook(fn)` calls `fn(event)` once for every LLM call, in the calling thread. The event holds `model`, `api_base`, `usage` (prompt, completion, total and reasoning tokens), `elapsed_ms`, `finish_reason`, `ok` and `error` (the exception class name). It also fires when a call raises. Exceptions raised inside the hook are logged and swallowed. Use it to keep a token ledger. Each step's `tool_calls` entry also carries `elapsed_ms`, the wall time of that tool's subprocess.

### VectorStore contract

Implement `upsert` / `search` / `delete_session` / `close` (see `sallm.memory.types.VectorStore`). Default: `LanceVectorStore`. A future **pgvector** adapter can satisfy the same dataclasses (`VectorRecord`, `VectorQuery`, `VectorHit`) without changing the agent.

SQLite stores chunk text + `indexed` flags; LanceDB is rebuilt from those rows after a crash.

### Skills

Default skill is `converse`. Register more with `SkillRegistry` (name, description, prompt fragment, optional tool subset).

### Compiled profiles

Neutral JSON under `sallm/profiles/` (instructions + demos + budgets). Offline:

```bash
uv run sallm optimize \
  --dataset examples/small_chat/opt_cases.jsonl \
  --profile examples/small_chat/profile.json \
  --task converse \
  --teacher ollama_chat/gemma4:e4b-it-qat \
  --out examples/small_chat/profile.opt.json
```

`sallm chat` never optimizes at startup; it only loads a profile.

## CLI

```bash
# Durable long session (recommended)
uv run sallm chat \
  --state-path .sallm/state.db \
  --vector-path .sallm/vectors \
  --session long1 \
  --retrieval-query instruct \
  --search dense \
  --memory-gate \
  --extract waterfall \
  --tools echo,calc

uv run sallm chat --show-prompt
uv run sallm chat --script tests/fixtures/sample_conversation.txt
```

Slash commands: `/help`, `/clear`, `/history`, `/prompt`, `/state`, `/stack`, `/memory`, `/context`, `/quit`.

### Tool contract

| Rule | Detail |
|------|--------|
| Identity | Tool name = first argv token |
| Help | Every tool supports `--help` |
| Args | CLI flags only (no JSON blobs) |
| Intermediate | stdout may start with `[intermediate]` |

````markdown
```run
calc --expression "2**10"
```
````

Shipped tools: `echo`, `calc`, `dig`.

### Legacy context optimizers

Still available without durable state: `--context max-messages|summarize`. Prefer `--state-path` + retrieval for hour-scale sessions.

## Tests

```bash
uv run pytest tests/ -v
# E2E needs Ollama + gemma4:e4b-it-qat (+ qwen3-embedding:0.6b for stack memory)
```

## Limits

Retrieval improves grounding; it does **not** guarantee the model never invents facts. Source-tagged memory and `ContextReceipt` make misses inspectable.

## How it works

Walkthrough with an example, stage-by-stage flow, token-budget simulation, and hypothesis checks: [docs/how-the-agent-works.md](docs/how-the-agent-works.md).

When a script turn (briefing / transcript) is larger than the history budget: [docs/oversized-briefings.md](docs/oversized-briefings.md).

Offline prompt/parameter tuning: [docs/optimize-prompts.md](docs/optimize-prompts.md).

Self-healing via optimize (plan / spec only): [docs/self-healing-optimize.md](docs/self-healing-optimize.md).

Skills (selection, stack, tools): [docs/skills.md](docs/skills.md).

## License

[MIT](LICENSE)
