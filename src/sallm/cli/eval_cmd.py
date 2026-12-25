"""sallm eval — scripted sessions through the real agent, with scored answers."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from sallm.messages import DEFAULT_API_BASE, DEFAULT_MODEL

console = Console()

#: Summary lines: key, label, format.
_ROWS = (
    ("score", "answer score", "{:.0%}"),
    ("right", "answers fully right", "{:.0%}"),
    ("false_denials", "said 'not known' although told", "{:.0%}"),
    ("invented", "invented an answer", "{:.0%}"),
    ("source_found", "source was in the prompt", "{:.0%}"),
    ("calls_per_turn", "model calls per turn", "{:.2f}"),
    ("prompt_tokens_per_turn", "prompt tokens per turn", "{:.0f}"),
    ("completion_tokens_per_turn", "reply tokens per turn", "{:.0f}"),
    ("seconds_per_turn", "seconds per turn", "{:.1f}"),
    ("errors", "failed turns", "{:d}"),
    ("warnings", "warnings", "{:d}"),
)


def _show(value, fmt: str) -> str:
    return "–" if value is None else fmt.format(value)


def print_summary(summary: dict, before: dict | None = None) -> None:
    table = Table(show_header=before is not None, box=None)
    table.add_column("")
    if before is not None:
        table.add_column("before", justify="right")
    table.add_column("now", justify="right")
    rows = [(label, summary.get(key), (before or {}).get(key), fmt) for key, label, fmt in _ROWS]
    old_tags = (before or {}).get("by_tag") or {}
    rows += [
        (f"  score: {tag}", value, old_tags.get(tag), "{:.0%}")
        for tag, value in summary["by_tag"].items()
    ]
    for label, value, old, fmt in rows:
        cells = [_show(old, fmt)] if before is not None else []
        table.add_row(label, *cells, _show(value, fmt))
    console.print(table)


def print_growth(rows: list[dict]) -> None:
    table = Table(box=None, title="As the session grows", title_justify="left")
    for title in ("turns", "right", "source in prompt", "from memory", "largest prompt", "s per turn", "warnings"):
        table.add_column(title, justify="right")
    for row in rows:
        asked = row["questions"]
        table.add_row(
            row["turns"], f"{row['right']}/{asked}", f"{row['source_found']}/{asked}",
            f"{row['from_memory']}/{asked}", f"{row['largest_prompt']}",
            f"{row['median_seconds']:.1f}", str(row["warnings"] + row["errors"]),
        )  # fmt: skip
    console.print()
    console.print(table)


def _print_run(run) -> None:
    checked = [t for t in run.turns if t.quality is not None]
    right = sum(t.quality == 1.0 for t in checked)
    colour = "green" if right == len(checked) else "yellow"
    seconds = sum(t.seconds for t in run.turns)
    console.print(f"[{colour}]{right}/{len(checked)}[/] {run.scenario}  [dim]{seconds:.0f}s[/]")
    for turn in run.turns:
        if turn.error:
            console.print(f"    [red]turn {turn.number} failed:[/] {turn.error}", highlight=False)
        elif turn.failed:
            where = f" (source: {turn.source})" if turn.source else ""
            answer = " ".join(turn.answer.split())[:140]
            console.print(f"    {'; '.join(turn.failed)}{where}", highlight=False, markup=False)
            console.print(f"      {turn.text[:90]} → {answer}", highlight=False, markup=False)


def register(app: typer.Typer) -> None:
    @app.command("eval")
    def eval_cmd(
        scenarios: str = typer.Option(
            "", "--scenarios", help="Scenario .json file or folder. Default: the built-in ones"
        ),
        only: str = typer.Option(
            "", "--only", help="Run only these scenario ids or tags, separated by commas"
        ),
        script: str = typer.Option("", "--script", help="Chat script, one message per line"),
        expect: str = typer.Option("", "--expect", help="JSONL with the answers for --script"),
        model: str = typer.Option(DEFAULT_MODEL, "--model", "-m"),
        api_base: str = typer.Option(DEFAULT_API_BASE, "--api-base"),
        profile_path: str = typer.Option("", "--profile", help="CompiledProfile JSON"),
        embedding_model: str = typer.Option("ollama/qwen3-embedding:0.6b", "--embedding-model"),
        embedding_dimensions: int = typer.Option(1024, "--embedding-dimensions"),
        retrieval_query: str = typer.Option("instruct", "--retrieval-query"),
        search: str = typer.Option("dense", "--search"),
        extract: str = typer.Option("waterfall", "--extract", help="waterfall | queue"),
        top_k: int = typer.Option(4, "--top-k"),
        think: str = typer.Option("", "--think", help="false | true | low | medium | high"),
        repeat: int = typer.Option(1, "--repeat", "-n", min=1, help="Runs of each scenario"),
        out: str = typer.Option("", "--out", help="Write all answers and totals to this JSON"),
        baseline: str = typer.Option("", "--compare", help="JSON of an earlier run (--out)"),
        fail_under: float = typer.Option(
            0.0, "--fail-under", help="Exit with 1 if the answer score (0 to 1) is lower"
        ),
        long: int = typer.Option(
            0, "--long", help="Instead of the scenarios, one session of this many turns"
        ),
        prompt_budget: int = typer.Option(
            0, "--prompt-budget", help="Tokens of the longest prompt; history and memory scale along"
        ),
        list_only: bool = typer.Option(False, "--list", help="List the scenarios and stop"),
    ):
        """Score the agent on scripted sessions: memory, tools, corrections, unknown answers."""
        from sallm.evaluation import (
            builtin_scenarios,
            compare,
            growth,
            load_scenarios,
            load_script,
            long_scenario,
            run_suite,
            summarize_runs,
        )
        from sallm.models import resolve_embedding_profile, resolve_model_profile
        from sallm.prompt import DEFAULT_PROFILE_PATH, CompiledProfile
        from sallm.server import scale_prompt

        try:
            if script:
                if not expect:
                    raise typer.BadParameter("--script needs --expect")
                chosen = [load_script(script, expect)]
            elif long:
                chosen = [long_scenario(long)]
            else:
                chosen = load_scenarios(scenarios) if scenarios else builtin_scenarios()
            before = (
                json.loads(Path(baseline).read_text(encoding="utf-8"))["summary"]
                if baseline
                else None
            )
        except (OSError, ValueError, KeyError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if only:
            names = {name.strip() for name in only.split(",") if name.strip()}
            unknown = names - {x for s in chosen for x in (s.id, *s.tags)}
            if unknown:
                raise typer.BadParameter(f"no scenario or tag named {', '.join(sorted(unknown))}")
            chosen = [s for s in chosen if names & {s.id, *s.tags}]
        if list_only:
            for scenario in chosen:
                console.print(
                    f"[cyan]{scenario.id}[/] ({', '.join(scenario.tags)}): {scenario.description}"
                )
            return

        settings = {
            "model": model,
            "extract_mode": extract,
            "retrieval_mode": retrieval_query,
            "search_mode": search,
            "think": think or None,
        }
        compiled = CompiledProfile.load(
            Path(profile_path) if profile_path else DEFAULT_PROFILE_PATH
        )
        if prompt_budget:
            settings["prompt_budget"] = prompt_budget
            before_scaling = compiled.apply_budgets(resolve_model_profile(model))
            scaled = scale_prompt(before_scaling, prompt_budget)
            for key in ("prompt_budget", "recent_history_tokens", "retrieval_tokens"):
                compiled.budgets[key] = getattr(scaled, key)
        options = {
            **{k: v for k, v in settings.items() if k != "prompt_budget"},
            "api_base": api_base,
            "embedding_profile": resolve_embedding_profile(
                embedding_model, api_base=api_base, dimensions=embedding_dimensions, top_k=top_k
            ),
            "compiled_profile": compiled,
        }
        console.print(f"{len(chosen)} scenarios × {repeat} on [cyan]{model}[/]")
        started = datetime.now(timezone.utc)
        try:
            runs = run_suite(chosen, options, repeats=repeat, on_run=_print_run)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        summary = summarize_runs(runs)
        console.print()
        print_summary(summary, before)
        if long:
            summary["growth"] = growth(runs)
            print_growth(summary["growth"])
        if before is not None:
            diff = compare(summary, before)
            old, new = diff["score"]
            console.print(f"\n{diff['shared']} questions in both runs", highlight=False)
            if diff["shared"]:
                console.print(f"score on those: {old:.0%} → {new:.0%}", highlight=False)
            for name, colour in (("better", "green"), ("worse", "red")):
                for key, (a, b) in diff[name].items():
                    console.print(f"  [{colour}]{name}[/] {key}: {a:.0%} → {b:.0%}", highlight=False)
        if out:
            try:
                installed = version("sallm-agent")
            except PackageNotFoundError:
                installed = "unknown"
            data = {
                "version": installed,
                "started": started.isoformat(timespec="seconds"),
                "repeats": repeat,
                "settings": {**settings, "embedding_model": embedding_model, "top_k": top_k},
                "summary": summary,
                "runs": [asdict(run) for run in runs],
            }
            Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")
            console.print(f"\nwritten to {out}", highlight=False)
        if (summary["score"] or 0.0) < fail_under:
            raise typer.Exit(1)
