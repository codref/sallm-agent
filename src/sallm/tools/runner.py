"""CLI tool runner: tools are subprocesses, invoked via ```run blocks."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from sallm import limits
from sallm.limits import TurnLimit

# Tools return this prefix when more rounds are required before a final answer.
INTERMEDIATE_PREFIX = "[intermediate]"

# Same-line (` ```run calc -e '2**8' ``` `) or multiline; small models mix both.
_RUN_BLOCK_RE = re.compile(r"```run[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)

# Multiline payloads: ```file name ... ``` referenced as @name in ```run argv.
_FILE_NAME = r"[A-Za-z0-9_.-]+"
_FILE_BLOCK_RE = re.compile(
    rf"```file[ \t]+({_FILE_NAME})[ \t]*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_FILE_REF_RE = re.compile(rf"^@({_FILE_NAME})$")

# Native tool-call markup some models (Qwen, Hermes-style templates) fall back to when the
# provider was sent no tool schemas, so it stays in the reply text:
#   <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
#   <tool_call>{"name": "NAME", "arguments": {...}}</tool_call>
# A cut-off reply may lack the closing tag.
#   <tool_call>NAME --flag value</tool_call>   (a command line; some models close with <tool_call>)
_STRAY_TAG_RE = re.compile(r"^</?[\w=.-]+>$")
_BARE_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_XML_FUNCTION_RE = re.compile(
    r"<function=([^>\s]+)\s*>(.*?)(?:</function>|\Z)", re.DOTALL | re.IGNORECASE
)
_XML_PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)\s*>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|\Z)",
    re.DOTALL | re.IGNORECASE,
)
# Keys whose value is already command-line text rather than one flag's value.
_RAW_ARG_KEYS = ("args", "arguments", "argv", "command", "commands", "cmd")
# The native ``run`` function (sallm.tools.native.RUN_TOOL) carries whole command lines.
_RUN_FUNCTION = "run"

DEFAULT_TIMEOUT = 60

# Commands of one step that run at the same time.
MAX_PARALLEL = 8

# What argparse, click and clap say when a value with spaces was not quoted. Small models read
# that as "the tool is broken" and make up a result.
_UNQUOTED_RE = re.compile(
    r"unrecognized arguments|unexpected (?:extra )?argument|too many (?:positional )?arguments",
    re.IGNORECASE,
)
UNQUOTED_HINT = "If a value has spaces, put it in quotes and run the tool again: --flag 'two words'"

# After a tool is killed: how long to wait for the rest of its output.
_KILL_GRACE = 1.0


@dataclass
class CliTool:
    """A registered CLI tool: name maps to an argv prefix (executable + fixed args)."""

    name: str
    argv: list[str]
    summary: str = ""
    # Seconds before the run is killed; None uses the caller's timeout (DEFAULT_TIMEOUT).
    timeout: float | None = None
    # Longest output kept, in characters; longer output keeps its beginning and end.
    # None uses the Agent's limit, 0 means no limit.
    max_output_chars: int | None = None
    # Extra environment variables on top of the inherited ones; a None value removes one.
    env: dict[str, str | None] | None = None
    # Working directory; None = the host's.
    cwd: str | None = None


@dataclass
class ToolResult:
    """Outcome of one subprocess tool run."""

    name: str
    # What the model asked for: [name, ...user args]
    command: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    error: str | None = None  # set when the command never ran (unknown tool, etc.)
    elapsed_ms: float = 0.0  # wall time of the subprocess (0 when it never ran)
    cut_chars: int = 0  # characters removed from stdout and stderr (see clip_result)
    hint: str = ""  # added to the observation of a failed call
    refused: bool = False  # the host's ``before_tool`` did not allow it

    @property
    def observation(self) -> str:
        if self.error:
            return self.error
        out = (self.stdout or "").strip()
        err = (self.stderr or "").strip()
        if self.returncode != 0:
            parts = [f"Error: exit {self.returncode}"]
            if out:
                parts.append(out)
            if err:
                parts.append(err)
            if self.hint:
                parts.append(self.hint)
            return "\n".join(parts)
        return out if out else (err or "")

    @property
    def intermediate(self) -> bool:
        return is_intermediate(self.observation)


def clip_middle(text: str, limit: int, note: str = "") -> tuple[str, int]:
    """*text* within *limit* characters, and how many were cut.

    Keeps the beginning and the end: the end is where errors and totals are. *note* is added
    to the mark that stands for the missing part.
    """
    text = text or ""
    if limit <= 0 or len(text) <= limit:
        return text, 0
    marker = "\n… [{} characters cut" + note.replace("{", "{{").replace("}", "}}") + "] …\n"
    room = limit - len(marker.format(len(text)))
    if room < 2:
        return text[:limit], len(text) - limit
    head = (room * 3 + 4) // 5
    tail = room - head
    cut = len(text) - head - tail
    return text[:head] + marker.format(cut) + text[len(text) - tail :], cut


def clip_result(result: ToolResult, limit: int, note: str = "") -> ToolResult:
    """Clip a result's stdout and stderr to *limit* characters each, in place."""
    result.stdout, cut_out = clip_middle(result.stdout, limit, note)
    result.stderr, cut_err = clip_middle(result.stderr, limit, note)
    result.cut_chars += cut_out + cut_err
    return result


def is_intermediate(observation):
    """True if a tool result is an intermediate step (not a finished result)."""
    text = str(observation or "").lstrip()
    return text.lower().startswith(INTERMEDIATE_PREFIX)


def intermediate(message):
    """Build an intermediate tool observation string."""
    message = str(message or "").strip()
    if is_intermediate(message):
        return message
    return f"{INTERMEDIATE_PREFIX} {message}".rstrip()


def normalize_registry(tools) -> dict[str, CliTool]:
    """Accept a dict or list of CliTool and return {name: CliTool}."""
    if not tools:
        return {}
    if isinstance(tools, dict):
        out = {}
        for key, value in tools.items():
            if isinstance(value, CliTool):
                out[value.name] = value
            else:
                raise TypeError(f"tools[{key!r}] must be a CliTool, got {type(value)}")
        return out
    out = {}
    for item in tools:
        if not isinstance(item, CliTool):
            raise TypeError(f"expected CliTool, got {type(item)}")
        out[item.name] = item
    return out


def tool_descriptions(tools: dict[str, CliTool]) -> str:
    """One-line summaries for the system prompt."""
    if not tools:
        return "(none)"
    lines = []
    for name, tool in tools.items():
        summary = (tool.summary or "").strip() or "no description"
        lines.append(f"- {name}: {summary}")
    return "\n".join(lines)


def split_run_line(line: str) -> list[str]:
    """Split one ```run line into argv.

    Prefer shlex (handles double-quoted values). On unclosed quotes
    (common with apostrophes like Tom's), fall back to whitespace split
    so the whole line is not treated as a single unknown tool name.
    """
    line = (line or "").strip()
    if not line:
        return []
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def parse_run_blocks(text) -> list[list[str]]:
    """Extract argv lists from ```run blocks (one command per line), closed or not.

    With no ```run block, ``<tool_call>`` markup (see :func:`parse_tool_calls`) is read instead.
    See :func:`sallm.tools.calls.read_calls`.
    """
    from .calls import read_calls

    return read_calls(text).commands


def has_tool_call_markup(text) -> bool:
    """True if *text* holds tool-call syntax other than a closed ```run block: ``<tool_call>``,
    ``<function=``, their stray closing tags, or an unclosed ```run fence."""
    from .calls import read_calls

    return read_calls(text).repaired


def _flag_args(key: str, value) -> list[str]:
    """One parameter as argv: ``--key value``; true → bare flag; false/None → nothing."""
    key = str(key).strip()
    if not key:
        return []
    flag = key if key.startswith("-") else f"--{key}"
    if value is None or value is False:
        return []
    if value is True:
        return [flag]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_flag_args(key, item))
        return out
    if isinstance(value, dict):
        return [flag, json.dumps(value, ensure_ascii=False)]
    return [flag, str(value)]


def _call_commands(name: str, params: list[tuple[str, object]]) -> list[list[str]]:
    """argv lists for one native call: ``name`` + its parameters as flags.

    The ``run`` function and raw-argument keys (``args``, ``command`` …) carry command-line text,
    which is split like a ```run line instead of becoming a flag.
    """
    name = (name or "").strip()
    if not name:
        return []
    raw_lines: list[str] = []
    flags: list[str] = []
    for key, value in params:
        if str(key).strip().lower() in _RAW_ARG_KEYS and isinstance(value, (str, list)):
            text = "\n".join(map(str, value)) if isinstance(value, list) else value
            raw_lines.extend(line.strip() for line in text.splitlines() if line.strip())
        else:
            flags.extend(_flag_args(key, value))
    if name == _RUN_FUNCTION:
        return [argv for argv in (split_run_line(line) for line in raw_lines) if argv]
    argv = [name]
    for line in raw_lines:
        argv.extend(split_run_line(line))
    return [argv + flags]


def _parse_json_call(body: str) -> list[list[str]]:
    try:
        data = json.loads(body)
    except ValueError:
        return []
    calls = data if isinstance(data, list) else [data]
    commands: list[list[str]] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        inner = call.get("function")
        fn = inner if isinstance(inner, dict) else call
        name = fn.get("name") or ""
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"args": args}
        params = list(args.items()) if isinstance(args, dict) else []
        commands.extend(_call_commands(str(name), params))
    return commands


def parse_tool_calls(text) -> list[list[str]]:
    """argv lists from native ``<tool_call>`` markup left in a reply's text.

    Models trained on native function calling (Qwen's XML form, Hermes' JSON form) sometimes
    write their call into the content when the request offered no tool schemas. Each call maps
    to ``name --key value …``; parameter names are used as flags as written.
    """
    from .calls import read_calls

    return read_calls(text).markup_commands


def _bare_command_lines(body: str) -> list[list[str]]:
    """Command lines written straight into a ``<tool_call>`` body (``toolname --flag v``).

    Stray tags (``</run>``) are skipped; a body with any line that does not start with a
    lowercase tool-style name is prose, not commands, and gives nothing.
    """
    commands: list[list[str]] = []
    for line in (body or "").splitlines():
        line = line.strip()
        if not line or _STRAY_TAG_RE.match(line):
            continue
        argv = split_run_line(line)
        if not argv or not _BARE_TOOL_NAME_RE.match(argv[0]):
            return []
        commands.append(argv)
    return commands


def normalize_tool_calls(text) -> str:
    """Rewrite any tool-call dialect as prose plus one ```run block, so the transcript (and the
    model, on the next step) sees sallm's own protocol. A clean ```run block, or nothing
    parseable, is returned unchanged."""
    from .calls import read_calls

    reading = read_calls(text)
    if not reading.repaired or not reading.commands:
        return text or ""
    return reading.canonical()


def strip_tool_call_markup(text) -> str:
    """*text* without tool calls of any dialect (``<tool_call>``, ``<function=…>``, ```run)."""
    from .calls import read_calls

    return read_calls(text).prose


def parse_file_blocks(text) -> dict[str, str]:
    """Extract `` ```file <name> `` bodies (last block wins per name)."""
    text = text or ""
    out: dict[str, str] = {}
    for match in _FILE_BLOCK_RE.finditer(text):
        out[match.group(1)] = match.group(2)
    return out


def duplicate_file_blocks(text) -> list[str]:
    """Names declared by two or more ```file blocks with different bodies."""
    seen: dict[str, str] = {}
    dupes: list[str] = []
    for match in _FILE_BLOCK_RE.finditer(text or ""):
        name, body = match.group(1), match.group(2)
        if name in seen and seen[name] != body and name not in dupes:
            dupes.append(name)
        seen.setdefault(name, body)
    return dupes


@dataclass
class PreparedRun:
    """Parsed ```run commands with ```file payloads materialized to temp paths."""

    commands: list[list[str]] = field(default_factory=list)
    error: str | None = None
    _temps: list[str] = field(default_factory=list, repr=False)

    def cleanup(self) -> None:
        for path in self._temps:
            try:
                os.unlink(path)
            except OSError:
                pass
        self._temps.clear()


def _rewrite_file_refs(
    commands: list[list[str]], paths: dict[str, str]
) -> tuple[list[list[str]], list[str]]:
    """Replace ``@name`` argv tokens with absolute paths. Return missing names."""
    missing: list[str] = []
    rewritten: list[list[str]] = []
    for argv in commands:
        new_argv: list[str] = []
        for arg in argv:
            m = _FILE_REF_RE.match(arg)
            if not m:
                new_argv.append(arg)
                continue
            name = m.group(1)
            if name not in paths:
                if name not in missing:
                    missing.append(name)
                new_argv.append(arg)
            else:
                new_argv.append(paths[name])
        rewritten.append(new_argv)
    return rewritten, missing


def prepare_commands(text) -> PreparedRun:
    """Parse ```run and ```file fences; write file bodies to temps; rewrite ``@name``.

    Callers must always invoke :meth:`PreparedRun.cleanup` (typically in ``finally``).
    When ``error`` is set, do not run ``commands`` — surface the error as a tool
    observation instead.
    """
    files = parse_file_blocks(text)
    commands = parse_run_blocks(text)
    if not commands and not files:
        return PreparedRun()

    dupes = duplicate_file_blocks(text)
    if dupes:
        names = ", ".join(f"```file {n}" for n in dupes)
        return PreparedRun(
            commands=commands,
            error=(
                f"Error: nothing ran: {names} appears more than once with "
                "different content, so every @ref would get only the last one. "
                "Give each payload its own name (```file a / ```file b) and "
                "reference @a / @b, then run the commands again."
            ),
        )

    temps: list[str] = []
    paths: dict[str, str] = {}
    try:
        for name, body in files.items():
            fd, path = tempfile.mkstemp(prefix="sallm-file-", suffix=".md")
            temps.append(path)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(body)
            paths[name] = str(Path(path).resolve())

        rewritten, missing = _rewrite_file_refs(commands, paths)
        if missing:
            for path in temps:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            names = ", ".join(f"@{n}" for n in missing)
            return PreparedRun(
                commands=commands,
                error=(
                    f"Error: unknown file ref(s) {names}. "
                    "Emit a ```file <name> block with the payload, then "
                    "reference it as @<name> in the ```run line."
                ),
            )
        return PreparedRun(commands=rewritten, _temps=temps)
    except Exception:
        for path in temps:
            try:
                os.unlink(path)
            except OSError:
                pass
        raise


class _Running:
    """Tool processes of one batch, so an interrupted turn can stop all of them."""

    def __init__(self):
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()
        self._stopped = False

    def add(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(proc)
            stopped = self._stopped
        if stopped:
            _kill_group(proc)

    def discard(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(proc)

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            procs = list(self._procs)
        for proc in procs:
            _kill_group(proc)


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill a tool and everything it started (the tool leads its own process group)."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _tool_env(tool: CliTool) -> dict[str, str] | None:
    if not tool.env:
        return None
    env = dict(os.environ)
    for key, value in tool.env.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = str(value)
    return env


def run_tool(
    tool: CliTool,
    extra_args=None,
    timeout=DEFAULT_TIMEOUT,
    command=None,
    *,
    _running: _Running | None = None,
) -> ToolResult:
    """Run one CliTool as a subprocess with optional extra argv.

    The tool gets no standard input, so it cannot read what the user types to the host.
    It leads its own process group; a timeout kills the whole group. Output that is not
    UTF-8 is decoded with replacement characters.
    """
    extra_args = list(extra_args or [])
    full_argv = list(tool.argv) + extra_args
    display = list(command) if command is not None else [tool.name, *extra_args]
    running = _running or _Running()
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(
            full_argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=_tool_env(tool),
            cwd=tool.cwd,
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:  # ValueError: a null byte in an argument
        return ToolResult(
            name=tool.name,
            command=display,
            error=f"Error running tool '{tool.name}': {exc}",
            returncode=-1,
        )
    running.add(proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        try:
            proc.communicate(timeout=_KILL_GRACE)
        except subprocess.TimeoutExpired:
            # A process that left the group still holds the output pipe; do not wait for it.
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()
        return ToolResult(
            name=tool.name,
            command=display,
            error=f"Error: tool '{tool.name}' timed out after {timeout:g}s",
            returncode=-1,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    except BaseException:  # the host interrupted the turn (Ctrl-C)
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        running.discard(proc)
    return ToolResult(
        name=tool.name,
        command=display,
        stdout=stdout or "",
        stderr=stderr or "",
        returncode=proc.returncode,
        elapsed_ms=(time.perf_counter() - started) * 1000,
        hint=UNQUOTED_HINT if proc.returncode and _UNQUOTED_RE.search(stderr or "") else "",
    )


def help_text(tool: CliTool, timeout=DEFAULT_TIMEOUT) -> str:
    """Fetch --help stdout for a tool."""
    result = run_tool(tool, ["--help"], timeout=timeout)
    return result.observation


def _run_one_command(
    registry: dict[str, CliTool], argv: list[str], timeout, running: _Running, turn: TurnLimit
) -> ToolResult:
    if not argv:
        return ToolResult(name="", error="Error: empty command", returncode=-1)
    name = argv[0]
    tool = registry.get(name)
    if tool is None:
        import difflib

        available = ", ".join(registry) or "(none)"
        close = difflib.get_close_matches(name, list(registry), n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        return ToolResult(
            name=name,
            command=argv,
            error=f"Error: unknown tool '{name}'.{hint} Available: {available}",
            returncode=-1,
        )
    if turn.cancelled or turn.remaining() == 0.0:  # it was waiting for a free worker
        return ToolResult(
            name=name, command=argv, error="Error: not run, the turn was stopped", returncode=-1
        )
    return run_tool(
        tool,
        argv[1:],
        timeout=turn.cap(tool.timeout or timeout),
        command=argv,
        _running=running,
    )


def run_many(
    registry: dict[str, CliTool],
    commands: list[list[str]],
    timeout=DEFAULT_TIMEOUT,
) -> list[ToolResult]:
    """Run parsed commands; concurrent when there is more than one.

    Inside a turn, tools get no more time than the turn has left, and cancelling it stops them.
    """
    if not commands:
        return []
    running = _Running()
    turn = limits.current()
    with turn.stopping(running.stop):
        return _run_batch(registry, commands, timeout, running, turn)


def _run_batch(registry, commands, timeout, running: _Running, turn: TurnLimit) -> list[ToolResult]:
    if len(commands) == 1:
        return [_run_one_command(registry, commands[0], timeout, running, turn)]

    results: list[ToolResult | None] = [None] * len(commands)
    pool = ThreadPoolExecutor(max_workers=min(len(commands), MAX_PARALLEL))
    try:
        futures = {
            pool.submit(_run_one_command, registry, cmd, timeout, running, turn): i
            for i, cmd in enumerate(commands)
        }
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
    except BaseException:
        # Interrupted: without this, leaving would wait for every tool to finish.
        pool.shutdown(wait=False, cancel_futures=True)
        running.stop()
        raise
    finally:
        pool.shutdown(wait=True)
    return list(results)  # type: ignore[arg-type]


def format_observations(results: list[ToolResult]) -> str:
    """Format subprocess results for the conversation (fed back to the model)."""
    blocks = []
    for r in results:
        display = shlex.join(r.command) if r.command else (r.name or "?")
        blocks.append(f"$ {display}\n{r.observation}")
    return "\n\n".join(blocks)
