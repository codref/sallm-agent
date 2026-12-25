"""show_file: prints a text file of the scenario (its working directory is their folder)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="show_file", description="Print a text file.")
    parser.add_argument("--name", "-n", required=True, help="File name, e.g. notes.txt")
    name = parser.parse_args(argv).name
    folder = Path.cwd().resolve()
    path = (folder / name).resolve()
    if path.parent != folder or not path.is_file():
        names = ", ".join(sorted(p.name for p in folder.iterdir()))
        print(f"no file named {name!r}. Files: {names}", file=sys.stderr)
        return 1
    sys.stdout.write(path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
