# Evaluating the agent

`sallm eval` plays scripted sessions through the real `Agent.ask` and scores the answers. It covers what `sallm optimize` cannot, because that scores single model calls: memory, retrieval, corrections, tools and skills working together over a whole session.

Use it before and after a change to a prompt, a budget, a model or the library itself.

```bash
uv run sallm eval --repeat 3 --out before.json
```

```bash
uv run sallm eval --repeat 3 --out after.json --compare before.json
```

Results for the default model and for `gemma4:e2b` are stored in [baselines/](baselines/), from three runs each:

```bash
uv run sallm eval --repeat 3 --compare docs/baselines/gemma4-e4b.json
```

It needs the chat model and the embedding model. Each scenario runs in a fresh session in a temporary folder, so your own sessions are not touched.

---

## What the numbers mean

| Line | Meaning |
|------|---------|
| answer score | Share of the checks that passed, averaged over the questions |
| answers fully right | Share of the questions where every check passed |
| said 'not known' although told | The session held the answer, but the agent said it does not know |
| invented an answer | The session never held the answer, but the agent gave one |
| source was in the prompt | The message or fact that holds the answer reached the model, through memory or the recent history |
| model calls, tokens and seconds per turn | Cost, including the controller, fact extraction and correction checks. Embedding calls are not counted |
| failed turns, warnings | Turns that raised, and entries in `result["warnings"]` |

The source line tells you where to look. If the source was missing, retrieval is at fault. If it was there and the answer is still wrong, the model or the prompt is.

Models sample, so the same scenario can pass once and fail the next time. With one run, a difference of a few answers means nothing. Use `--repeat 3` or more, and look at the questions listed as better or worse rather than at the total alone.

Answers are checked by looking for words, not by a second model. A right answer in unexpected words counts as wrong, so read the failed ones: they are printed, and `--out` keeps every answer.

---

## Options

| Option | Use |
|--------|-----|
| `--list` | Show the scenarios |
| `--only recall,italian` | Run some of them, by id or tag |
| `--scenarios my-scenarios/` | Run your own |
| `--script chat.txt --expect answers.jsonl` | Score a chat script, one message per line |
| `--model`, `--profile`, `--think`, `--extract`, `--retrieval-query`, `--search`, `--top-k` | The setup to test |
| `--compare earlier.json` | Show the differences from an earlier run |
| `--long 150` | One long session instead of the scenarios, see below |
| `--prompt-budget 16384` | Longer prompts; the history and memory budgets grow in proportion |
| `--fail-under 0.8` | Exit with 1 below this score |

---

## Growing sessions

```bash
uv run sallm eval --long 150
```

This plays one session of 150 turns. Every fifth turn tells the agent a door code or corrects one, every fifth asks for one, and the rest is ordinary talk. All codes look alike, so the right one has to be found among more and more similar ones. The script is the same every time.

A second table shows each quarter of the session: right answers, how often the source was in the prompt and how often it came from memory, the largest prompt, and the median seconds per turn. In a healthy setup the last two stay flat while the session grows.

Measured with 200 turns:

| Model | Prompt budget | Right | Largest prompt, first → last quarter | Seconds per turn, first → last quarter |
|---|---:|---:|---:|---:|
| `gemma4:e4b` | 4,096 (default) | 39 of 39 | 2,205 → 2,241 | 1.3 → 1.9 |
| `gemma4:e4b` | 16,384 | 39 of 39 | 6,386 → 6,915 | 1.4 → 1.8 |
| `gemma4:e4b` | 28,000 | 39 of 39 | 4,446 → 11,442 | 1.8 → 2.1 |
| `gemma4:26b` | 4,096 (default) | 39 of 39 | 2,161 → 2,227 | 8.4 → 9.5 |
| `bonsai-2:27b` | 16,384 | 38 of 39 | 5,274 → 7,842 | 4.6 → 6.3 |

- The default budget was enough here. Longer prompts did not find more, because memory brings back what the history no longer holds.
- The 26B was slow because another model shared the two 16 GB cards and part of it ran from main memory. With both cards free it took 2.3 s per turn in the scenarios below.

---

## Models compared

The 14 scenarios, twice per model, on two 16 GB cards:

| Model | Score | Fully right | Prompt tokens per turn | Reply tokens per turn | Seconds per turn |
|---|---:|---:|---:|---:|---:|
| `gemma4:e4b` (default) | 98% | 96% | 1,908 | 195 | 1.6 |
| `gemma4:26b` | 100% | 99% | 2,002 | 252 | 2.3 |
| `qwen4:35b-a3b` | 100% | 100% | 1,991 | 137 | 1.9 |
| `bonsai-2:27b` | 99% | 99% | 1,948 | 175 | 3.4 |
| `bonsai-2:9b` | 96% | 95% | 1,943 | 421 | 2.7 |
| `qwen3.5:4b` | 98% | 97% | 2,009 | 423 | 2.8 |

- No model invented an answer, and no turn failed.
- With two runs, differences of two or three points are noise. The scenarios are nearly solved by every model, so they say little about which one is best at harder work.
- `bonsai-2:9b` and `qwen3.5:4b` think a lot and often use up the 1,024 reply tokens before they answer. The retry without thinking saves the turn. Raise `max_output_tokens` or set `think=False` for them.

---

## Writing a scenario

One JSON file per scenario:

```json
{
  "id": "moved-meeting",
  "description": "The user moves a meeting.",
  "tags": ["correction"],
  "turns": [
    {"user": "The review is on Monday."},
    {"user": ["Reply only with OK.\n\n", {"passage": "canals"}]},
    {"user": "The review moved to Thursday."},
    {"reopen": true},
    {"user": "When is the review?",
     "expect": {"contains": ["Thursday"], "source": "Thursday"}},
    {"user": "Who runs it?", "expect": {"unknown": true}}
  ]
}
```

A turn is one of:

| Turn | Effect |
|------|--------|
| `{"user": text}` | `Agent.ask`, optionally with `expect` |
| `{"remember": text, "label": "notes"}` | `Agent.remember`, with an optional source |
| `{"reopen": true}` | Close the session and open it again |

A check:

| Key | Passes if |
|-----|-----------|
| `contains` | The answer has every item. An item that is a list needs one of its spellings, as in `[["2 pm", "14:00"]]` |
| `absent` | The answer has none of these |
| `unknown` | The answer says that this is not known |
| `tool`, `no_tool` | This tool ran without an error, or no tool ran |
| `skill` | This skill is active after the turn |
| `source` | Not scored. Words of the message or fact that holds the answer |

Numbers must stand alone: `42` is not found in `1420`. Case, line breaks and Markdown marks do not matter.

Text can be a list of parts. `{"passage": "canals"}` inserts a text from `_passages.json` in the same folder, and `{"repeat": "line {i}\n", "times": 3000}` repeats one. To move something out of the recent history, put more than `recent_history_tokens` (1800 by default, about 7,200 characters) between the fact and the question.

Other keys of a scenario: `tools` (`echo`, `calc`, `dig`, or `show_file` to read the texts under `files`), `skills` (a list of [skills](skills.md)), and `agent` (extra `Agent` arguments, such as `{"max_steps": 3}`).

---

## From Python

A host can test its own agent, with its own tools and prompts:

```python
from sallm import Agent
from sallm.evaluation import load_scenarios, run_suite, summarize_runs

def make_agent(**kwargs):
    return Agent(**{**kwargs, "tools": MY_TOOLS, "system": MY_PROMPT})

runs = run_suite(load_scenarios("my-scenarios"), repeats=3, make_agent=make_agent)
print(summarize_runs(runs)["score"])
```

`kwargs` holds the session, the state path and the scenario's tools and skills. Pass them on, apart from what you replace.
