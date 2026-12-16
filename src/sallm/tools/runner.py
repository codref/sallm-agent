"""CLI tool runner: tools are subprocesses, invoked via ```run blocks."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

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
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BODY_RE = re.compile(
    r"<tool_call>(.*?)(?=<tool_call>|</tool_call>|\Z)", re.DOTALL | re.IGNORECASE
)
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


@dataclass
class CliTool:
    """A registered CLI tool: name maps to an argv prefix (executable + fixed args)."""

    name: str
    argv: list[str]
    summary: str = ""
    # Seconds before the run is killed; None uses the caller's timeout (DEFAULT_TIMEOUT).
    timeout: float | None = None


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
            return "\n".join(parts)
        return out if out else (err or "")

    @property
    def intermediate(self) -> bool:
        return is_intermediate(self.observation)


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
    """Extract argv lists from ```run fenced blocks (one command per line).

    With no ```run block, ``<tool_call>`` markup (see :func:`parse_tool_calls`) is read instead.
    """
    text = text or ""
    commands: list[list[str]] = []
    for match in _RUN_BLOCK_RE.finditer(text):
        body = match.group(1)
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            argv = split_run_line(line)
            if argv:
                commands.append(argv)
    if not commands:
        commands = parse_tool_calls(text)
    return commands


def has_tool_call_markup(text) -> bool:
    """True if *text* holds native tool-call markup (``<tool_call>`` / ``<function=``)."""
    lowered = (text or "").lower()
    return "<tool_call>" in lowered or "<function=" in lowered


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
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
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
    text = text or ""
    commands: list[list[str]] = []
    # Each opener starts a body that ends at the next tag of either kind, so models that
    # write ``<tool_call>`` as the closing tag too still give one body per call.
    bodies = [m.group(1) for m in _TOOL_CALL_BODY_RE.finditer(text)]
    if not bodies and "<function=" in text.lower():
        bodies = [text]  # a bare <function=…> without the <tool_call> wrapper
    for body in bodies:
        stripped = body.strip()
        if stripped.startswith(("{", "[")):
            commands.extend(_parse_json_call(stripped))
            continue
        found = False
        for fn in _XML_FUNCTION_RE.finditer(body):
            found = True
            params = [
                (m.group(1).strip(), m.group(2).strip("\n"))
                for m in _XML_PARAM_RE.finditer(fn.group(2))
            ]
            commands.extend(_call_commands(fn.group(1), params))
        if not found:
            commands.extend(_bare_command_lines(body))
    return commands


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
    """Rewrite ``<tool_call>`` markup as one ```run block, so the transcript (and the model,
    on the next step) sees sallm's own protocol. Text with a ```run block, or nothing
    parseable, is returned unchanged."""
    text = text or ""
    if _RUN_BLOCK_RE.search(text) or not has_tool_call_markup(text):
        return text
    commands = parse_tool_calls(text)
    if not commands:
        return text
    prose = strip_tool_call_markup(text)
    block = "```run\n" + "\n".join(shlex.join(argv) for argv in commands) + "\n```"
    return f"{prose}\n\n{block}" if prose else block


def strip_tool_call_markup(text) -> str:
    """*text* without ``<tool_call>`` blocks (or a bare ``<function=…>`` call)."""
    text = _TOOL_CALL_RE.sub("", text or "")
    text = _XML_FUNCTION_RE.sub("", text)
    return text.strip()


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


def run_tool(
    tool: CliTool,
    extra_args=None,
    timeout=DEFAULT_TIMEOUT,
    command=None,
) -> ToolResult:
    """Run one CliTool as a subprocess with optional extra argv."""
    extra_args = list(extra_args or [])
    full_argv = list(tool.argv) + extra_args
    display = list(command) if command is not None else [tool.name, *extra_args]
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            full_argv,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return ToolResult(
            name=tool.name,
            command=display,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            returncode=proc.returncode,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(
            name=tool.name,
            command=display,
            error=f"Error: tool '{tool.name}' timed out after {timeout}s",
            returncode=-1,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    except OSError as exc:
        return ToolResult(
            name=tool.name,
            command=display,
            error=f"Error running tool '{tool.name}': {exc}",
            returncode=-1,
        )


def help_text(tool: CliTool, timeout=DEFAULT_TIMEOUT) -> str:
    """Fetch --help stdout for a tool."""
    result = run_tool(tool, ["--help"], timeout=timeout)
    return result.observation


def _run_one_command(
    registry: dict[str, CliTool], argv: list[str], timeout
) -> ToolResult:
    if not argv:
        return ToolResult(name="", error="Error: empty command", returncode=-1)
    name = argv[0]
    tool = registry.get(name)
    if tool is None:
        available = ", ".join(registry) or "(none)"
        return ToolResult(
            name=name,
            command=argv,
            error=f"Error: unknown tool '{name}'. Available: {available}",
            returncode=-1,
        )
    return run_tool(tool, argv[1:], timeout=tool.timeout or timeout, command=argv)


def run_many(
    registry: dict[str, CliTool],
    commands: list[list[str]],
    timeout=DEFAULT_TIMEOUT,
) -> list[ToolResult]:
    """Run parsed commands; concurrent when there is more than one."""
    if not commands:
        return []
    if len(commands) == 1:
        return [_run_one_command(registry, commands[0], timeout)]

    results: list[ToolResult | None] = [None] * len(commands)
    with ThreadPoolExecutor(max_workers=len(commands)) as pool:
        futures = {
            pool.submit(_run_one_command, registry, cmd, timeout): i
            for i, cmd in enumerate(commands)
        }
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
    return list(results)  # type: ignore[arg-type]


def format_observations(results: list[ToolResult]) -> str:
    """Format subprocess results for the conversation (fed back to the model)."""
    blocks = []
    for r in results:
        display = shlex.join(r.command) if r.command else (r.name or "?")
        blocks.append(f"$ {display}\n{r.observation}")
    return "\n\n".join(blocks)
