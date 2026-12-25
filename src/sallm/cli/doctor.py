"""sallm doctor — check that the server, the models and the data folder are usable."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from sallm.messages import DEFAULT_API_BASE, DEFAULT_MODEL

console = Console()

OK, WARN, FAIL = "ok", "warning", "problem"
_MARKS = {OK: "[green]✓[/]", WARN: "[yellow]![/]", FAIL: "[red]✗[/]"}


@dataclass
class Check:
    state: str
    text: str
    #: What to do about it.
    fix: str = ""


def _local_name(model: str) -> str | None:
    """The model's name on an Ollama server, or None for other providers."""
    provider, _, name = model.partition("/")
    return name if provider in ("ollama", "ollama_chat") else None


def _served_models(api_base: str) -> set[str]:
    with urllib.request.urlopen(f"{api_base.rstrip('/')}/api/tags", timeout=5) as resp:
        return {m["name"] for m in json.load(resp).get("models") or []}


def check_server(api_base: str, models: list[str]) -> list[Check]:
    """The Ollama server and the models it needs. Nothing to do for hosted models."""
    names = [name for name in map(_local_name, models) if name]
    if not names:
        return []
    try:
        served = _served_models(api_base)
    except (OSError, ValueError, KeyError) as exc:
        reason = getattr(exc, "reason", exc)
        return [
            Check(FAIL, f"no Ollama server at {api_base}: {reason}", "ollama serve   (or pass --api-base)")
        ]
    checks = [Check(OK, f"server at {api_base} answers and has {len(served)} models")]
    for name in names:
        full = name if ":" in name else f"{name}:latest"
        if full in served:
            checks.append(Check(OK, f"{name} is installed"))
        else:
            checks.append(Check(FAIL, f"{name} is not installed", f"ollama pull {name}"))
    return checks


def check_chat(model: str, api_base: str) -> Check:
    from sallm.llm import complete
    from sallm.models import resolve_model_profile

    profile = resolve_model_profile(model, api_base=api_base)
    started = time.perf_counter()
    try:
        reply = complete(
            model=profile.model,
            messages=[{"role": "user", "content": "Reply with the word ready."}],
            api_base=profile.api_base,
            max_tokens=1024,
            timeout=300,
            retries=0,
        )
    except Exception as exc:  # noqa: BLE001 - every failure is the finding
        return Check(FAIL, f"{model} did not answer: {type(exc).__name__}: {str(exc)[:300]}")
    seconds = time.perf_counter() - started
    if not (reply.get("content") or "").strip():
        return Check(WARN, f"{model} answered with an empty text", "try another model, or think=False")
    return Check(OK, f"{model} answered in {seconds:.1f} s")


def check_embedding(model: str, api_base: str, dimensions: int) -> Check:
    from sallm.memory.embedding import LiteLLMEmbedder
    from sallm.models import resolve_embedding_profile

    profile = resolve_embedding_profile(
        model, api_base=api_base, dimensions=dimensions, request_retries=0
    )
    try:
        LiteLLMEmbedder(profile).embed("ready")
    except ValueError as exc:
        size = str(exc).split()[2] if str(exc).startswith("embedding length") else ""
        return Check(
            FAIL, f"{model}: {exc}", f"use --embedding-dimensions {size}" if size else ""
        )
    except Exception as exc:  # noqa: BLE001
        return Check(FAIL, f"{model} gave no embedding: {type(exc).__name__}: {str(exc)[:300]}")
    return Check(OK, f"{model} gives {dimensions} numbers per text")


def check_window(model: str, api_base: str) -> Check | None:
    from sallm import server
    from sallm.models import resolve_model_profile

    profile = resolve_model_profile(model, api_base=api_base)
    name = _local_name(profile.model)
    window = server.served_window(profile.api_base, profile.model) if name else None
    needed = profile.prompt_budget + profile.max_output_tokens
    if window is None:
        if name is None:
            return None
        return Check(
            WARN,
            f"the server does not say how long its context is; a turn needs up to {needed} tokens",
            f"OLLAMA_CONTEXT_LENGTH={needed + server.WINDOW_SPARE} ollama serve",
        )
    if window < needed + server.WINDOW_SPARE:
        return Check(
            WARN,
            f"the context of {window} tokens is short; budgets are cut to fit (wanted {needed})",
            "serve the model with a longer context",
        )
    return Check(OK, f"context of {window} tokens; a turn needs up to {needed}")


def check_state(state_path: str) -> list[Check]:
    """The state file, opened read-only: nothing is created or upgraded."""
    from sallm.state.models import SCHEMA_VERSION

    path = Path(state_path)
    if not path.exists():
        folder = path.parent
        while not folder.exists():
            folder = folder.parent
        if folder.is_dir() and os.access(folder, os.W_OK):
            return [Check(OK, f"{path} does not exist yet and can be created")]
        return [Check(FAIL, f"{folder} cannot be written to", "choose another --state-path")]
    try:
        db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            row = db.execute("SELECT value FROM schemameta WHERE key = 'version'").fetchone()
            state = db.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            db.close()
    except sqlite3.Error as exc:
        return [Check(FAIL, f"{path} is not a sallm state file: {exc}", "choose another --state-path")]
    checks = []
    if state != "ok":
        checks.append(Check(FAIL, f"{path} is damaged: {state}", "restore it from a backup"))
    if not (os.access(path, os.W_OK) and os.access(path.parent, os.W_OK)):
        checks.append(Check(FAIL, f"{path} or its folder is read-only", "change the permissions"))
    version = int(row[0]) if row else 0
    if version > SCHEMA_VERSION:
        checks.append(
            Check(FAIL, f"{path} was written by a newer sallm", "pip install -U sallm-agent")
        )
    elif version < SCHEMA_VERSION:
        checks.append(Check(OK, f"{path} is upgraded when it is next opened"))
    return checks or [Check(OK, f"{path} is fine")]


def register(app: typer.Typer) -> None:
    @app.command("doctor")
    def doctor_cmd(
        model: str = typer.Option(DEFAULT_MODEL, "--model", "-m"),
        api_base: str = typer.Option(DEFAULT_API_BASE, "--api-base"),
        embedding_model: str = typer.Option("ollama/qwen3-embedding:0.6b", "--embedding-model"),
        embedding_dimensions: int = typer.Option(1024, "--embedding-dimensions"),
        state_path: str = typer.Option(None, "--state-path", help="Also check this state file"),
    ):
        """Check the server, the models and the data folder, and say how to fix problems."""
        failed = False

        def show(check: Check | None) -> bool:
            nonlocal failed
            if check is None:
                return True
            failed = failed or check.state == FAIL
            console.print(f"{_MARKS[check.state]} {escape(check.text)}", highlight=False, soft_wrap=True)
            if check.fix:
                console.print(f"  → {escape(check.fix)}", highlight=False, soft_wrap=True)
            return check.state != FAIL

        server = check_server(api_base, [model, embedding_model])
        missing = " ".join(c.text for c in server if not show(c))
        reachable = "no Ollama server" not in missing

        def usable(name: str) -> bool:
            local = _local_name(name)
            return local is None or (reachable and f"{local} is not installed" not in missing)

        if usable(model):
            show(check_chat(model, api_base))
            show(check_window(model, api_base))
        if usable(embedding_model):
            show(check_embedding(embedding_model, api_base, embedding_dimensions))
        if state_path:
            for check in check_state(state_path):
                show(check)
        if failed:
            raise typer.Exit(1)
