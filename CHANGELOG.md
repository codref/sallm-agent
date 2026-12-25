# Changelog

## Unreleased

Fixes for the 24 findings in [docs/enhancement-plan.md](docs/enhancement-plan.md), and its Phases 2 to 4.

### Evaluation

- `sallm eval` plays scripted sessions through the real agent and scores the answers: memory, corrections, unknown answers, tools, skills, Italian, code. It reports false denials, invented answers, whether the source was in the prompt, and the cost per turn, and compares two runs. 14 scenarios are built in, and you can write your own. See [docs/evaluate.md](docs/evaluate.md).
- `sallm eval --long 150` plays one long session and shows whether answers, prompt size and speed hold up as it grows. `--prompt-budget` tests longer prompts.

### Control for the host

- Progress: `ask(on_event=...)` or `Agent(on_event=...)` reports each stage, each tool and the answer as it is written. Tool calls are never shown as text. `sallm chat` uses it.
- `AsyncAgent` for asyncio, with `ask()`, `stream()` and an async `before_tool`.
- `Agent(on_usage=...)` reports the LLM calls of one agent. `set_usage_hook` still covers the whole process.
- `TurnResult` and `RememberResult` describe the returned dicts for type checkers.
- Tool approval: `Agent(before_tool=check)` allows, refuses or replaces every tool call. A check that fails refuses the call. `sallm chat --approve` asks in the terminal.
- `agent.cancel()` stops the running turn from another thread and kills its tools, at once, also while the model is writing. Ollama models stop generating.
- Time limit per turn: `ask(timeout=...)`, `Agent(turn_timeout=...)`, `sallm chat --turn-timeout`. Requests and tools get only the time that is left.
- `ask()` raises `TurnCancelled` or `TurnTimeout` for a stopped turn. An answer that already exists is returned, and the follow-up work is done on a later turn.
- `Agent.close()` and `with Agent(...) as agent:`.
- Ctrl-C in `sallm chat` stops the turn instead of ending the program.
- The Linux history example asks before `bash_run` runs a command. `--yes` turns that off, and a `--script` never asks.

### Turns are no longer lost

- The current question is in every model call of its turn, however much the tools print.
- The answer is stored before indexing and fact extraction. If those fail, or retrieval or the controller call does, the turn still returns its answer, and `result["warnings"]`, the receipt and the trace say what failed. The skipped work is done on a later turn.
- A session opens while the embedder is down.
- When the model call fails, `ask()` still raises, but the question gets a short note in place of the answer, so the next prompt never has two questions in a row.
- `ollama/` models always go through Ollama's chat route. Without a `think` setting they used the older one, where a model could think unseen until its budget was gone and the answer came back empty.
- A reply lost to thinking is tried once more without it. An answer that stays empty is a warning, and the history keeps a note in its place, so the next turn does not answer the old question.
- Requests time out (600 s for chat, 120 s for embeddings), are not repeated after a timeout, and are tried twice more after connection errors. New profile fields: `request_timeout`, `request_retries`.
- The embedder and HyDE send the API key and extra headers.

### Tools

- With `state_path`, the uncut output of a long tool result is kept beside the state file, and the model can search it with `read_output`. `Agent(keep_tool_output=False)` turns it off.
- Tool output is limited and cut in the middle: `CliTool.max_output_chars`, `Agent(tool_output_chars=...)`, by default the size of the prompt budget. `tool_calls` entries have `cut_chars`.
- Tools get no standard input, may print any bytes, and are stopped together with the processes they started.
- New `CliTool.env` and `CliTool.cwd`.
- `calc` and `echo` accept values without quotes, such as `calc --expression 4821 * 379`. Small models rarely quote them, and made up a result when the call failed.
- When another tool fails for that reason, the result shown to the model says to use quotes.
- Tool calls in Gemma's own form (`<|tool_call>call:…`) are run instead of being shown as the answer. So are `<function=run>` calls with plain command lines inside, as `bonsai-2:27b` writes them.

### Memory

- `memories()`, `correct_memory()`, `forget_memory()`, `export_memory()`, `sessions()`, `delete_session()` and `sallm.list_sessions()`. In the chat: `/facts`, `/correct`, `/forget`. In the shell: `sallm sessions`.
- Shared memory, off by default: agents with the same `shared_memory` name and state file share their facts, and each fact names its session.
- A session id such as `..` could make `clear()` delete the folder of the state file. Session folders now have to lie in their own place.
- Each turn is read once for facts, and queued turns are all read, up to three per call.
- A repeated fact is stored once. A fact the user corrects is replaced in retrieval and kept in SQLite. This can take one more short model call, plus one per outdated fact; `Agent(replace_corrected=False)` turns it off.
- A correction replaces every stored wording of the old fact, not just one, and an outdated value the agent repeats by mistake is not stored again.
- A memory passage older than the conversation in the prompt says so. Small models often believed it more than a correction in the conversation.
- Unrelated passages, repeats and text already in the recent history are no longer sent as memory. The receipt lists them under `skipped_memory`.
- `remember()` keeps the details of notes and documents as separate facts. Its instruction was written for shell history, so a page of notes often became one or two merged facts.
- `remember()` reads long input in up to 8 parts and reports `parts`, `skipped_chars`, `repeated` and `warnings`.
- A fact and the short message it came from no longer take two of the retrieval slots.
- Fact extraction asks Ollama models for JSON that follows a schema (`ModelProfile.json_schema`). A reply that cannot be read is a warning and is read again on a later turn, instead of counting as "no facts".
- Memory ids are shown to the model in 8 characters instead of 64.

### Budgets and skills

- Token estimates follow the counts the server reports. The receipt has both, `total_tokens` and `prompt_tokens`, and the ratio in `chars_per_token`.
- `sallm optimize` measures fact extraction with the same schema as the agent, and a reply lost to thinking fails one case instead of stopping the search.
- `Skill.max_steps` and `Skill.budget_overrides` now work. They were declared but ignored.
- The controller is not called when it has nothing to decide, which saves one model call per turn. `Agent(always_control=True)` brings it back.
- Going back to a skill on the stack no longer adds a frame, and the stack holds at most 8.

### Changed behaviour to check when upgrading

- **State files are upgraded to schema 5 on first open, and earlier versions refuse to open them afterwards.** Copy the state file first if you may need to go back.
- With a single skill and no query rewriting, `result["goal"]` is now empty, because the controller no longer runs. Use `Agent(always_control=True)` if you show or store the goal.
- **Metrics are served on 127.0.0.1 instead of all interfaces.** Prometheus in a container, as in `docker-compose.yml`, needs `--metrics-host 0.0.0.0`, `SALLM_METRICS_HOST=0.0.0.0` for the examples, or `start_server(host="0.0.0.0")`.
- LiteLLM is imported at the first model call, and its price list is no longer downloaded (`LITELLM_LOCAL_MODEL_COST_MAP`, unless you set it). `import sallm` takes 0.1 s instead of 1 s.
- Inside a turn, replies of `ollama/` models are streamed. Model and embedding requests run in a helper thread. A `trace`, `on_usage` or `on_event` function is still called in the thread of `ask()`.
- Session ids beginning with `shared:` are reserved.
- A `Skill` with an unknown key in `budget_overrides`, or `max_steps` below 1, raises `ValueError`.
- A second `ask()` on an agent that is still running a turn raises `RuntimeError`.
- Tools that read standard input now get an empty one.
- Tool output beyond the limit is not in the history. Set the limit to `0` to keep everything.
- `sallm.legacy_ask` is gone. Without `state_path` the agent uses the same tool loop as with it.
- `otlp_http_sink` sends in the background. A process that must not lose spans can call `flush()` on it.

### Project

- `sallm doctor` checks the server, the models, the context length and the state file, and prints the command that fixes a problem.
- [CONTRIBUTING.md](CONTRIBUTING.md), and the editor settings in `.idea/` are no longer in the repository.
- Tests, Ruff and mypy run on every push and before publishing, on Python 3.12 and 3.13 and with the lowest allowed dependency versions.
- Dependencies have minimum versions. `openai` and `httpx`, which LiteLLM already brings, are now listed.
- The package ships type information (`py.typed`).
