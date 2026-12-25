"""Read tool calls out of a reply, whatever dialect the model wrote them in.

sallm's protocol is a ```run block. Models trained on native function calling mix in what they
were trained on: Qwen's ``<tool_call><function=…>`` XML, Hermes JSON, command lines inside
``<tool_call>`` tags, Gemma's ``<|tool_call>call:…`` tokens, or a ```run block that is closed with ``</function></tool_call>`` instead of
a fence. Instead of one regex per shape, :func:`read_calls` walks the reply once:

* an **opener** (```` ```run ````, ``<tool_call>``, ``<function=``) starts a call region;
* a region ends at its own closer, at the closing tags a model used instead, at the next opener,
  or at the end of the text; closing tags left after it are dropped;
* the body is read as XML parameters, JSON, or command lines;
* text outside call regions is prose (```file blocks stay in it, so ``@name`` refs still work).

The result knows its commands, the prose, which shapes it repaired, and which commands name a tool
that is not registered, so the turn loop can run, nudge precisely, and keep only the canonical
form (prose + one ```run block) in the history.
"""

from __future__ import annotations

import difflib
import re
import shlex
from dataclasses import dataclass, field

from .runner import (
    _BARE_TOOL_NAME_RE,
    _STRAY_TAG_RE,
    _XML_FUNCTION_RE,
    _XML_PARAM_RE,
    _bare_command_lines,
    _call_commands,
    _parse_json_call,
    split_run_line,
)

FENCE = "```"

# ```file blocks are payloads, never calls: their bodies are skipped while scanning.
_FILE_BLOCK_RE = re.compile(r"```file[ \t]+[A-Za-z0-9_.-]+[ \t]*\n.*?```", re.DOTALL | re.IGNORECASE)
_OPENER_RE = re.compile(r"```run\b[ \t]*\n?|<tool_call>|<function=", re.IGNORECASE)
_FENCE_RE = re.compile(r"```")
_TOOL_CALL_END_RE = re.compile(r"<tool_call>|</tool_call>", re.IGNORECASE)
_FUNCTION_END_RE = re.compile(r"</function>", re.IGNORECASE)
# Closing tags written after (or instead of) a region's own closer.
_CLOSERS_RE = re.compile(
    r"(?:\s*(?:</tool_calls?>|</function>|</parameter>|</run>))+", re.IGNORECASE
)
_LONE_FENCE_RE = re.compile(r"[ \t]*\n?[ \t]*```(?!\w)")
_STRAY_LINE_RE = re.compile(
    r"^[ \t]*(?:</tool_calls?>|</function>|</parameter>|</run>)[ \t]*$\n?",
    re.IGNORECASE | re.MULTILINE,
)
# Gemma 4's own form, with its arguments or with a command line copied from sallm's protocol:
#   <|tool_call>call:NAME{key:<|"|>text<|"|>,other:5}<tool_call|>
#   <|tool_call>call:NAME --flag value >
_GEMMA_ARGS = r'(?:<\|"\|>.*?<\|"\|>|[^{}<]|<(?!\|"\|>))*?'
_GEMMA_CALL_RE = re.compile(
    r"<\|tool_call\|?>\s*(?:call:\s*)?([\w.-]+)"
    rf"(?:\s*\{{(?P<args>{_GEMMA_ARGS})(?:\}}|\Z)|(?P<line>[^\n]*?)(?=<\|?/?tool_call|```|\n|\Z))"
    r"\s*(?:<tool_call\|>|<\|?/tool_call\|?>|```(?!\w))?",
    re.DOTALL,
)
_GEMMA_ARG_RE = re.compile(r'([\w-]+)\s*:\s*(?:<\|"\|>(.*?)<\|"\|>|([^,]*))', re.DOTALL)
_GEMMA_OPEN_RE = re.compile(r"<\|tool_call\|?>")
_GEMMA_CLOSE_RE = re.compile(r"</?tool_call\|>|<\|/tool_call\|?>")
_BLANK_RUNS_RE = re.compile(r"\n{3,}")


@dataclass
class CallReading:
    """What :func:`read_calls` found in one reply."""

    text: str
    prose: str = ""
    commands: list[list[str]] = field(default_factory=list)
    #: Commands from ```run blocks, and from ``<tool_call>`` / ``<function=`` markup.
    fence_commands: list[list[str]] = field(default_factory=list)
    markup_commands: list[list[str]] = field(default_factory=list)
    #: Shapes seen, in order: ``fence``, ``fence_unclosed``, ``tool_call``, ``function``,
    #: ``json``, ``closers`` (closing tags with no opener, or after a fence).
    shapes: list[str] = field(default_factory=list)
    #: Commands whose tool is not registered: ``(name, [suggestions])``.
    unknown: list[tuple[str, list[str]]] = field(default_factory=list)

    @property
    def shape(self) -> str:
        return "+".join(self.shapes)

    @property
    def has_markup(self) -> bool:
        """Any call syntax at all (a clean ```run block included)."""
        return bool(self.shapes)

    @property
    def repaired(self) -> bool:
        """Call syntax other than sallm's own closed ```run fence."""
        return any(s != "fence" for s in self.shapes)

    @property
    def answer(self) -> str:
        """Prose without ```file payloads: what a user may see as a final answer."""
        return _tidy(_FILE_BLOCK_RE.sub("", self.prose))

    def canonical(self) -> str:
        """Prose plus one ```run block: sallm's own protocol, as the history keeps it."""
        if not self.commands:
            return self.prose
        block = f"{FENCE}run\n" + "\n".join(shlex.join(argv) for argv in self.commands) + f"\n{FENCE}"
        return f"{self.prose}\n\n{block}" if self.prose else block


_SHAPE_WORDS = {
    "fence": "a ```run block",
    "fence_unclosed": "a ```run block that was never closed with ```",
    "tool_call": "<tool_call> tags",
    "function": "<function=…> markup",
    "json": "a JSON tool call",
    "closers": "closing tags such as </function> or </tool_call>",
}


def describe(reading: "CallReading") -> str:
    """The shapes of *reading* in words, for a nudge."""
    words = [_SHAPE_WORDS.get(s, s) for s in reading.shapes]
    if not words:
        return "no tool call"
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def clean_history_text(text: str, *, action: bool, unreadable: str = "") -> str:
    """An assistant message as the history should show it: unchanged when it is clean; a tool step
    (*action*: tool results follow it) in canonical form; any other reply without call markup."""
    reading = read_calls(text)
    if not reading.repaired:
        return text
    if action and reading.commands:
        return reading.canonical()
    return reading.answer or unreadable


def _tidy(text: str) -> str:
    return _BLANK_RUNS_RE.sub("\n\n", text).strip()


def _file_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _FILE_BLOCK_RE.finditer(text)]


def _inside(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in spans)


def _next_opener(text: str, pos: int, spans) -> re.Match | None:
    while True:
        m = _OPENER_RE.search(text, pos)
        if m is None or not _inside(m.start(), spans):
            return m
        pos = m.end()


def _first(*matches: re.Match | None) -> re.Match | None:
    found = [m for m in matches if m is not None]
    return min(found, key=lambda m: m.start()) if found else None


def _fence_lines(body: str, *, closed: bool) -> tuple[list[list[str]], str]:
    """Command lines of a ```run body. A closed fence takes every line (unknown names are reported
    by the runner); an unclosed one stops at the first line that is not command-shaped, and that
    line and the rest go back to prose."""
    commands: list[list[str]] = []
    lines = body.splitlines(keepends=True)
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line or line.startswith("#") or _STRAY_TAG_RE.match(line):
            continue
        argv = split_run_line(line)
        if not argv:
            continue
        if not closed and not _BARE_TOOL_NAME_RE.match(argv[0]):
            return commands, "".join(lines[i:])
        commands.append(argv)
    return commands, ""


def _markup_commands(body: str) -> tuple[list[list[str]], str]:
    """Commands of a ``<tool_call>`` / ``<function=`` body, and the dialect it was in."""
    stripped = body.strip()
    if stripped.startswith(("{", "[")):
        return _parse_json_call(stripped), "json"
    commands: list[list[str]] = []
    found = False
    for fn in _XML_FUNCTION_RE.finditer(body):
        found = True
        params = [(m.group(1).strip(), m.group(2).strip("\n")) for m in _XML_PARAM_RE.finditer(fn.group(2))]
        name = fn.group(1).strip(" .\t\n")
        if name == "run" and not params and fn.group(2).strip():
            commands.extend(_bare_command_lines(fn.group(2)))  # as in a ```run block
        else:
            commands.extend(_call_commands(name, params))
    if found:
        return commands, "function"
    return _bare_command_lines(body), "tool_call"


def _suggest(name: str, known: list[str]) -> list[str]:
    return difflib.get_close_matches(name, known, n=3, cutoff=0.5)


def _gemma_call(match: re.Match) -> str:
    """A Gemma 4 call in the markup the reader below knows."""
    name, args, line = match.group(1), match.group("args"), match.group("line")
    if args is None:
        return f"<tool_call>{name}{(line or '').rstrip(' >`')}</tool_call>"
    params = "".join(
        f"<parameter={m.group(1)}>{m.group(2) if m.group(2) is not None else m.group(3).strip()}"
        "</parameter>"
        for m in _GEMMA_ARG_RE.finditer(args)
    )
    return f"<function={name}>{params}</function>"


def _without_gemma_tokens(text: str) -> str:
    """*text* with Gemma 4 calls in known markup; ```file payloads stay as they are."""
    if "<|" not in text and "|>" not in text:
        return text
    out, pos = [], 0
    for start, end in [*_file_spans(text), (len(text), len(text))]:
        part = _GEMMA_CALL_RE.sub(_gemma_call, text[pos:start])
        part = _GEMMA_OPEN_RE.sub("<tool_call>", part)  # nothing readable after it
        out += [_GEMMA_CLOSE_RE.sub("", part), text[start:end]]
        pos = end
    return "".join(out)


def read_calls(text, tool_names=None) -> CallReading:
    """Read every tool call in *text*. *tool_names* (any iterable of registered names) enables the
    unknown-tool report; without it nothing is checked against a registry.

    A ```run block (closed or not) wins: when one is present, calls written in other dialects in
    the same reply are dropped from ``commands`` (they are usually the same call written twice),
    but their markup is still removed from the prose.
    """
    text = text or ""
    reading = CallReading(text=text)
    text = _without_gemma_tokens(text)
    spans = _file_spans(text)
    prose: list[str] = []
    fence_cmds: list[list[str]] = []
    markup_cmds: list[list[str]] = []
    pos = 0
    while True:
        m = _next_opener(text, pos, spans)
        if m is None:
            prose.append(text[pos:])
            break
        prose.append(text[pos : m.start()])
        opener = m.group(0).lower()
        start = m.end()
        if opener.startswith(FENCE):
            fence_end = _FENCE_RE.search(text, start)
            tag_end = _TOOL_CALL_END_RE.search(text, start)
            # Closing tags before the fence end the block (the model's own closer); the XML form
            # inside a fence still ends at the fence, since only </tool_call> cuts it short.
            if tag_end is not None and tag_end.group(0).lower() == "</tool_call>" and (
                fence_end is None or tag_end.start() < fence_end.start()
            ):
                body, end = text[start : tag_end.start()], tag_end.start()
                closed = True
                reading.shapes.append("fence_unclosed")
                reading.shapes.append("closers")
            elif fence_end is not None:
                body, end = text[start : fence_end.start()], fence_end.end()
                closed = True
                reading.shapes.append("fence")
            else:
                body, end = text[start:], len(text)
                closed = False
                reading.shapes.append("fence_unclosed")
            if "<function=" in body.lower() or body.strip().startswith(("{", "<tool_call>")):
                cmds, dialect = _markup_commands(re.sub(r"</?tool_call>", "", body, flags=re.I))
                reading.shapes.append(dialect)
                leftover = ""
            else:
                cmds, leftover = _fence_lines(body, closed=closed)
                if "</function>" in body.lower() and "closers" not in reading.shapes:
                    reading.shapes.append("closers")
            fence_cmds.extend(cmds)
            if leftover:
                prose.append("\n" + leftover)
        else:
            if opener == "<tool_call>":
                stop = _TOOL_CALL_END_RE.search(text, start)
                body_start = start
            else:  # <function=NAME> without the wrapper: the whole call up to </function>
                stop = _FUNCTION_END_RE.search(text, start)
                body_start = m.start()
            if stop is None:
                body, end = text[body_start:], len(text)
            elif opener == "<tool_call>":
                body = text[body_start : stop.start()]
                # A closing tag is consumed; another opener starts the next region.
                end = stop.end() if stop.group(0).lower() == "</tool_call>" else stop.start()
            else:
                body, end = text[body_start : stop.end()], stop.end()
            cmds, dialect = _markup_commands(body)
            reading.shapes.append(dialect)
            markup_cmds.extend(cmds)
        closers = _CLOSERS_RE.match(text, end)
        if closers:
            end = closers.end()
            if opener.startswith(FENCE):
                lone = _LONE_FENCE_RE.match(text, end)
                if lone:
                    end = lone.end()
        pos = end
    joined = "".join(prose)
    if _STRAY_LINE_RE.search(joined):
        reading.shapes.append("closers")
        joined = _STRAY_LINE_RE.sub("", joined)
    reading.prose = _tidy(joined)
    reading.fence_commands = fence_cmds
    reading.markup_commands = markup_cmds
    reading.commands = fence_cmds or markup_cmds
    # De-duplicate shape names, keeping order.
    reading.shapes = list(dict.fromkeys(reading.shapes))
    if tool_names is not None:
        known = sorted({str(n) for n in tool_names})
        for argv in reading.commands:
            if argv and argv[0] not in known:
                reading.unknown.append((argv[0], _suggest(argv[0], known)))
    return reading
