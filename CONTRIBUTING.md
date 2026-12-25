# Contributing

## Set up

```bash
uv sync --extra dev
```

Python 3.12 or newer. The offline tests need no model and no network.

## Checks

These run on every push ([tests.yml](.github/workflows/tests.yml)) and should pass before a pull request:

```bash
uv run pytest -q --ignore-glob='tests/test_e2e*'
```

```bash
uv run ruff check src tests
```

```bash
uv run mypy
```

CI also runs the tests with the oldest versions of the dependencies that `pyproject.toml` allows. If you use a newer function of a dependency, raise its lower bound.

## Tests with a real model

They need a local Ollama server with `gemma4:e4b-it-qat` and `qwen3-embedding:0.6b`. Check that first:

```bash
uv run sallm doctor
```

```bash
uv run pytest -q tests/test_e2e*.py
```

These tests depend on what the model writes, so a single failure can be chance. Run it again before looking for a bug.

## When a change can affect answers

Anything that touches prompts, retrieval, extraction, budgets or the turn loop needs the evaluation, before and after:

```bash
uv run sallm eval -n 3 --compare docs/baselines/gemma4-e4b.json
```

With three runs, differences of two or three points are noise. See [docs/evaluate.md](docs/evaluate.md).

## Rules of the code base

- Raw messages in SQLite are the source of truth. The vector index can be deleted and built again.
- Whatever is left out, cut or failed is visible: in the `ContextReceipt`, or in the `warnings` of the result.
- The start of the prompt stays the same from call to call, so that a local server can reuse its cache.
- Defaults are chosen for a 4B model on one's own computer.
- Plain dataclasses and dicts; no Pydantic, no DSPy.
- A change of the database layout raises `SCHEMA_VERSION` and gets a step in `state/migrations.py` and a test with an old file.
- Note what users will see in [CHANGELOG.md](CHANGELOG.md) under *Unreleased*.
