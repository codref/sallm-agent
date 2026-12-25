"""Keeping tool results that are too long for the conversation, so the model can look them up."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from .tools import CliTool, ToolResult

logger = logging.getLogger(__name__)

READ_OUTPUT = "read_output"
#: Results kept per session, and characters kept of each.
KEEP_RESULTS = 20
KEEP_CHARS = 5_000_000


class ToolOutputs:
    """Uncut results of one session, one text file each. The folder is made when needed."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.tool = CliTool(
            name=READ_OUTPUT,
            argv=[sys.executable, "-m", "sallm.tools.read_output", "--folder", str(folder)],
            summary="Read a tool result that was cut. Flags: --id N, --start N, --find TEXT",
            max_output_chars=0,  # it limits itself
        )

    def _ids(self) -> list[int]:
        if not self.folder.is_dir():
            return []
        return sorted(int(p.stem) for p in self.folder.glob("*.txt") if p.stem.isdigit())

    def __bool__(self) -> bool:
        return bool(self._ids())

    def save(self, result: ToolResult) -> int | None:
        """Keep a result before it is cut. Returns its number, or None if that failed."""
        text = result.stdout or ""
        if result.stderr:
            text += f"\n[stderr]\n{result.stderr}" if text else result.stderr
        try:
            ids = self._ids()
            number = (ids[-1] if ids else 0) + 1
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / f"{number}.txt").write_text(text[:KEEP_CHARS], encoding="utf-8")
            for old in ids[: max(0, len(ids) + 1 - KEEP_RESULTS)]:
                (self.folder / f"{old}.txt").unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("could not keep a long tool result: %s", exc)
            return None
        return number
