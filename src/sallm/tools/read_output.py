"""read_output — read the part of a long tool result that was cut out of the conversation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CHARS = 3000
_MOST_CHARS = 6000
_MATCHES = 8
_AROUND = 200


def find(text: str, wanted: str) -> str:
    """Passages around *wanted* with their positions."""
    low, needle = text.lower(), wanted.lower()
    parts: list[str] = []
    at = low.find(needle)
    total = low.count(needle)
    while at >= 0 and len(parts) < _MATCHES:
        start, end = max(0, at - _AROUND), min(len(text), at + len(needle) + _AROUND)
        parts.append(f"[at {at}]\n{text[start:end].strip()}")
        at = low.find(needle, end)
    if not parts:
        return f"'{wanted}' is not in this output ({len(text)} characters)."
    more = "" if total <= len(parts) else f"\n[{total} matches in all; --start reads on from a position]"
    return "\n".join(parts) + more


def read(text: str, start: int, chars: int) -> str:
    start = max(0, start)
    if start >= len(text):
        return f"There are only {len(text)} characters."
    end = min(len(text), start + max(1, min(chars, _MOST_CHARS)))
    rest = f"\n[next: --start {end}]" if end < len(text) else "\n[end of the output]"
    return f"[characters {start} to {end} of {len(text)}]\n{text[start:end]}{rest}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="read_output", description="Read a tool result that was cut in the conversation."
    )
    parser.add_argument("--folder", required=True, help=argparse.SUPPRESS)
    parser.add_argument("--id", type=int, required=True, help="Number of the result")
    parser.add_argument("--start", type=int, default=0, help="First character to read")
    parser.add_argument("--chars", type=int, default=_CHARS, help=f"How many, up to {_MOST_CHARS}")
    parser.add_argument("--find", nargs="+", help="Show the places with this text instead")
    args = parser.parse_args(argv)
    path = Path(args.folder) / f"{args.id}.txt"
    if not path.is_file():
        print(f"Error: result {args.id} is no longer kept. Run the tool again.")
        return 1
    text = path.read_text(encoding="utf-8")
    print(find(text, " ".join(args.find)) if args.find else read(text, args.start, args.chars))
    return 0


if __name__ == "__main__":
    sys.exit(main())
