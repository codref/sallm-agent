"""sallm sessions — list, export and delete stored sessions. Needs no model."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def _when(stamp: float) -> str:
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")


def register(app: typer.Typer) -> None:
    @app.command("sessions")
    def sessions_cmd(
        state_path: str = typer.Option(..., "--state-path", help="The SQLite state file"),
        vector_path: str = typer.Option(None, "--vector-path", help="Default: vectors beside it"),
        export: str = typer.Option(None, "--export", help="Print this session as JSON"),
        delete: str = typer.Option(None, "--delete", help="Delete this session for good"),
        yes: bool = typer.Option(False, "--yes", help="Delete without asking"),
    ):
        """List the sessions in a state file, or export or delete one."""
        from sallm.memories import delete_stored_session, export_session, list_sessions

        if not Path(state_path).is_file():
            raise typer.BadParameter(f"there is no state file {state_path}")
        found = {s.id: s for s in list_sessions(state_path)}
        wanted = export if export is not None else delete
        if export is not None and delete is not None:
            raise typer.BadParameter("--export and --delete cannot be combined")
        if wanted is not None and wanted not in found:
            raise typer.BadParameter(f"there is no session {wanted!r} in {state_path}")
        if export is not None:
            typer.echo(json.dumps(export_session(state_path, export), indent=2, ensure_ascii=False))
        elif delete is not None:
            info = found[delete]
            if not yes:
                typer.confirm(
                    f"Delete {delete!r} with {info.messages} messages and {info.facts} facts?",
                    abort=True,
                )
            delete_stored_session(state_path, delete, vector_path=vector_path)
            console.print(f"deleted {escape(delete)}")
        elif not found:
            console.print("no sessions")
        else:
            table = Table(box=None)
            for column in ("session", "last used", "messages", "facts", "goal"):
                table.add_column(column, justify="right" if column in ("messages", "facts") else "left")
            for s in found.values():
                table.add_row(
                    escape(s.id), _when(s.updated_at), str(s.messages), str(s.facts), escape(s.goal[:60])
                )
            console.print(table)
