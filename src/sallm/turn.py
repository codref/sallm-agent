"""One agent turn: control → retrieve → ReAct → extract/index (or enqueue)."""

from __future__ import annotations

import logging
import re
import time

from sallm import limits
from sallm import metrics as metrics_mod
from sallm.approval import ToolCall, decide
from sallm.context import TokenRatio
from sallm.outputs import READ_OUTPUT
from sallm.events import Events
from sallm.control import ControlDecision
from sallm.llm import complete
from sallm.messages import assistant, user
from sallm.models import react_kwargs
from sallm.receipt import compile_prompt_messages
from sallm.prompt import (
    MALFORMED_TOOL_ANSWER,
    MALFORMED_TOOL_DETAIL,
    MALFORMED_TOOL_NUDGE,
    NO_TOOLS_NUDGE,
    REPEAT_FAILURE_ERROR,
    TOOL_REFUSED_ERROR,
    UNREADABLE_CALL_TEXT,
)
from sallm.tools import (
    ToolResult,
    clip_result,
    format_observations,
    prepare_commands,
    run_many,
)
from sallm.tools.calls import describe, read_calls


_log = logging.getLogger("sallm.turn")

#: Failures of the same call per turn before further identical calls are refused.
REPEAT_FAILURE_LIMIT = 2

_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def call_key(argv) -> tuple:
    """Identity of a tool call for the repeat-failure guard.

    Tool name, positional args in order, and ``--flag value`` pairs as a set,
    leaving out flags with a numeric value (``--max-chars 30000``, timeouts):
    changing a limit does not make a failing call a different call.
    """
    argv = list(argv or [])
    if not argv:
        return ()
    positional, pairs = [], set()
    i = 1
    while i < len(argv):
        tok = str(argv[i])
        if tok.startswith("--"):
            name, eq, inline = tok.partition("=")
            if eq:
                value = inline
            elif i + 1 < len(argv) and not str(argv[i + 1]).startswith("--"):
                value = str(argv[i + 1])
                i += 1
            else:
                value = None
            if value is None or not _NUMBER_RE.match(value):
                pairs.add((name, value))
        else:
            positional.append(tok)
        i += 1
    return (str(argv[0]), tuple(positional), frozenset(pairs))


def _last_line(text: str, limit: int = 200) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    line = lines[-1] if lines else "unknown error"
    return line if len(line) <= limit else line[: limit - 1] + "…"


def strip_tool_fences(text: str) -> str:
    """Drop tool calls of any dialect (```run, ``<tool_call>``, ``<function=``, closed or cut off)
    and ```file blocks from a final answer."""
    return read_calls(text).answer


def read_step(agent, content, tools):
    """Read one model reply. A call in another dialect (or a ```run block closed with
    ``</tool_call>``) becomes the canonical ```run form, so it runs and the history keeps
    teaching sallm's protocol. Returns ``(content, reading)``."""
    reading = read_calls(content, list(tools) if tools else None)
    if tools and reading.repaired and reading.commands:
        _log.info(
            "session %s: repaired tool call (%s)", getattr(agent, "session_id", "?"), reading.shape
        )
        tr = getattr(agent, "trace", None)
        if tr is not None and hasattr(tr, "call_repaired"):
            tr.call_repaired(reading.shape, reading.commands)
        content = reading.canonical()
    return content, reading


def malformed_nudge(prompt, reading, tools) -> str:
    """The one nudge for a reply whose call could not be run: the format, plus what was found."""
    if not tools:
        return getattr(prompt, "NO_TOOLS_NUDGE", NO_TOOLS_NUDGE)
    base = getattr(prompt, "MALFORMED_TOOL_NUDGE", MALFORMED_TOOL_NUDGE)
    detail = getattr(prompt, "MALFORMED_TOOL_DETAIL", MALFORMED_TOOL_DETAIL)
    if not detail:
        return base
    return f"{detail.format(what=describe(reading))}\n{base}"


def needs_malformed_nudge(reading, tools) -> bool:
    """Call syntax nothing ran: broken markup with tools, or any call when there are none."""
    return bool(reading.repaired) if tools else reading.has_markup


def unreadable_text(prompt) -> str:
    return getattr(prompt, "UNREADABLE_CALL_TEXT", UNREADABLE_CALL_TEXT)


def apply_stack_decision(repo, session_id: str, decision: ControlDecision, registry):
    """Mutate persisted skill stack from a validated control decision."""
    known = set(registry.names())
    skill = decision.skill if decision.skill in known else repo.active_skill(session_id)
    action = decision.action
    if action == "push" and skill != repo.active_skill(session_id):
        repo.enter_skill(session_id, skill)
    elif action == "replace":
        repo.replace_skill(session_id, skill)
    elif action == "pop":
        repo.pop_skill(session_id)
    # keep: no stack change
    if decision.goal:
        repo.set_goal(session_id, decision.goal)
    return repo.active_skill(session_id)


class TurnRunner:
    """Owns the ReAct loop for one ask(); Agent holds durable wiring.

    ``view`` returns ``(messages, receipt)`` for the next model call. By default the
    prompt is compiled under the profile's budgets.
    """

    def __init__(self, agent, view=None):
        self.agent = agent
        self._view = view or self._budgeted_view

    # The active skill can change budgets and steps; an agent stand-in may lack these.
    @property
    def _profile(self):
        return getattr(self.agent, "turn_profile", None) or self.agent.profile

    @property
    def _max_steps(self) -> int:
        return int(getattr(self.agent, "turn_max_steps", None) or self.agent.max_steps)

    @property
    def _token_ratio(self) -> TokenRatio:
        ratio = getattr(self.agent, "token_ratio", None)
        if ratio is None:
            ratio = self.agent.token_ratio = TokenRatio()
        return ratio

    @property
    def _events(self) -> Events:
        events = getattr(self.agent, "events", None)
        return events if events is not None else Events(None, lambda *_: None)

    def _complete(self, messages, turn_metrics, *, max_tokens=None):
        cap = (
            max_tokens
            if max_tokens is not None
            else self._profile.max_output_tokens
        )
        limits.current().check()
        kwargs = react_kwargs(self._profile, max_tokens=cap)
        self.agent.last_prompt = list(messages)
        events = self._events
        events.model_call()
        if events:
            kwargs["on_delta"] = events.on_delta
        result = complete(
            model=self.agent.model,
            messages=messages,
            api_base=self.agent.api_base,
            **kwargs,
        )
        limits.current().check_cancelled()  # a reply that came just too late is still used
        step_metrics = metrics_mod.from_llm_result(result)
        turn_metrics = metrics_mod.add_usage(turn_metrics, step_metrics)
        counted = step_metrics["prompt_tokens"]
        if counted and self.agent.last_receipt is not None:
            self.agent.last_receipt.prompt_tokens = counted
        if not kwargs.get("run_tool"):  # its definition is not in ``messages``
            self._token_ratio.observe(messages, counted)
        tr = self.agent.trace
        if tr is not None:
            tr.llm(
                model=self.agent.model,
                metrics=step_metrics,
                content=result.get("content") or "",
                reasoning=result.get("reasoning"),
                messages=messages,
            )
        return result, step_metrics, turn_metrics

    def _output_limit(self, tool) -> int:
        """Longest output kept for ``tool``: its own limit, the agent's, or the prompt budget."""
        for limit in (
            getattr(tool, "max_output_chars", None),
            getattr(self.agent, "tool_output_chars", None),
        ):
            if limit is not None:
                return int(limit)
        return int(self._profile.prompt_budget) * 4

    @property
    def _outputs(self):
        return getattr(self.agent, "outputs", None)

    def _clip(self, result, tools):
        """Cut a long result. The whole of it is kept in a file, if the agent does that."""
        limit = self._output_limit(tools.get(result.name))
        note = ""
        too_long = limit > 0 and max(len(result.stdout), len(result.stderr)) > limit
        if too_long and self._outputs is not None:
            number = self._outputs.save(result)
            if number is not None:
                note = f"; to see them: {READ_OUTPUT} --id {number} --find TEXT, or --start N"
                tools.setdefault(READ_OUTPUT, self._outputs.tool)
        return clip_result(result, limit, note)

    def _run_tools(self, commands, tools):
        tr = self.agent.trace
        started = time.perf_counter()
        events = self._events
        for command in commands:
            events.send("tool_start", name=command[0] if command else "", command=list(command))
        results = [self._clip(r, tools) for r in run_many(tools, commands)]
        for r in results:
            self._tool_ended(r)
        if tr is None:
            return results
        batch_ms = (time.perf_counter() - started) * 1000
        per = batch_ms / max(len(results), 1)
        for r in results:
            tr.tool(
                name=r.name,
                command=r.command,
                observation=r.observation,
                stdout=r.stdout,
                stderr=r.stderr,
                returncode=r.returncode,
                intermediate=r.intermediate,
                elapsed_ms=r.elapsed_ms or per,
            )
        return results

    def _tool_ended(self, r: ToolResult) -> None:
        self._events.send(
            "tool_end",
            name=r.name,
            command=list(r.command),
            returncode=r.returncode,
            observation=r.observation,
            refused=r.refused,
        )

    def _prepare_and_run_tools(self, content, tools):
        """Materialize ```file refs, run tools, always cleanup temps."""
        prepared = prepare_commands(content)
        try:
            if prepared.error:
                return [
                    ToolResult(
                        name="file",
                        command=[],
                        error=prepared.error,
                        returncode=-1,
                    )
                ]
            if not prepared.commands:
                return []
            return self._run_guarded(prepared.commands, tools)
        finally:
            prepared.cleanup()

    def _repeat_limit(self):
        try:
            return int(getattr(self.agent, "repeat_failure_limit", REPEAT_FAILURE_LIMIT) or 0)
        except (TypeError, ValueError):
            return REPEAT_FAILURE_LIMIT

    def _approve(self, cmd, tools):
        """``(command to run, None)``, or ``(None, result)`` when the host refuses the call."""
        callback = getattr(self.agent, "before_tool", None)
        own = self._outputs is not None and tools.get(cmd[0] if cmd else "") is self._outputs.tool
        if callback is None or not cmd or cmd[0] not in tools or own:
            return cmd, None
        denied = self.__dict__.setdefault("_denied", {})
        reason = denied.get(tuple(cmd))
        if reason is None:
            call = ToolCall(
                name=cmd[0],
                args=list(cmd[1:]),
                tool=tools[cmd[0]],
                session_id=getattr(self.agent, "session_id", "") or "",
            )
            turn = limits.current()
            with turn.paused():
                decision = decide(callback, call)
            turn.check()
            if decision.command is not None:
                return decision.command, None
            if decision.problem:
                self.agent._warn("before_tool", decision.problem)
            # The same call is not asked about again in this turn.
            reason = denied[tuple(cmd)] = decision.reason
        text = getattr(self.agent.prompt, "TOOL_REFUSED_ERROR", TOOL_REFUSED_ERROR)
        result = ToolResult(
            name=cmd[0],
            command=list(cmd),
            error=text.format(reason=f" ({reason})" if reason else ""),
            returncode=-1,
            refused=True,
        )
        self._tool_ended(result)
        tr = self.agent.trace
        if tr is not None:
            tr.tool(
                name=result.name,
                command=result.command,
                observation=result.observation,
                returncode=result.returncode,
            )
        return None, result

    def _run_guarded(self, commands, tools):
        """Run commands, refusing any that already failed ``repeat_failure_limit``
        times this turn (same tool and arguments, numeric flags ignored) and any the
        host's ``before_tool`` does not allow. All are checked before the first one runs."""
        limits.current().check()
        limit = self._repeat_limit()
        failures = self.__dict__.setdefault("_failures", {})
        refused: dict[int, ToolResult] = {}
        to_run = []
        for i, cmd in enumerate(commands):
            seen = failures.get(call_key(cmd))
            if limit > 0 and seen and seen[0] >= limit:
                text = getattr(self.agent.prompt, "REPEAT_FAILURE_ERROR", REPEAT_FAILURE_ERROR)
                refused[i] = ToolResult(
                    name=cmd[0] if cmd else "",
                    command=list(cmd),
                    error=text.format(count=seen[0], last=seen[1]),
                    returncode=-1,
                )
                tr = self.agent.trace
                if tr is not None and hasattr(tr, "repeat_refused"):
                    tr.repeat_refused(list(cmd), seen[0])
            else:
                allowed, denial = self._approve(cmd, tools)
                if denial is not None:
                    refused[i] = denial
                else:
                    to_run.append((i, cmd, allowed))
        ran = self._run_tools([allowed for _, _, allowed in to_run], tools) if to_run else []
        for (i, cmd, _), result in zip(to_run, ran):
            if result.error or result.returncode != 0:
                key = call_key(cmd)
                count = failures.get(key, (0, ""))[0] + 1
                failures[key] = (count, _last_line(result.observation))
            refused[i] = result
        return [refused[i] for i in range(len(commands))]

    def _record_action(self, content, result, step_metrics, results):
        observation = format_observations(results)
        pending = any(r.intermediate for r in results)
        follow = observation
        if self.agent.multi_step and not pending:
            follow = observation + "\n" + self.agent.prompt.REMAINING_NUDGE
        self.agent.messages.append(assistant(content))
        self.agent.messages.append(
            user(self.agent.prompt.RESULTS_PREFIX + follow)
        )
        # Persist to SQLite when a repository is present.
        repo = self.agent.repo
        if repo is not None:
            repo.append_message(
                self.agent.session_id, role="assistant", content=content, kind="tool"
            )
            repo.append_message(
                self.agent.session_id,
                role="user",
                content=self.agent.prompt.RESULTS_PREFIX + follow,
                kind="tool",
            )
        return {
            "kind": "action",
            "raw": content,
            "reasoning": result.get("reasoning"),
            "commands": [list(r.command) for r in results],
            "tool_calls": [
                {
                    "action": r.name,
                    "action_input": " ".join(r.command[1:]),
                    "observation": r.observation,
                    "intermediate": r.intermediate,
                    "returncode": r.returncode,
                    "refused": r.refused,
                    "cut_chars": r.cut_chars,
                    "elapsed_ms": round(getattr(r, "elapsed_ms", 0.0) or 0.0, 1),
                }
                for r in results
            ],
            "observation": observation,
            "intermediate": pending,
            "metrics": step_metrics,
        }

    def _soft_limit(self):
        soft = self.agent.soft_max_steps
        try:
            soft = int(soft or 0)
        except (TypeError, ValueError):
            soft = 0
        if soft <= 0 or soft >= self._max_steps:
            return 0
        return soft

    def _budgeted_view(self):
        view, receipt = compile_prompt_messages(
            profile=self._profile,
            prompt=self.agent.prompt,
            recent_messages=self.agent.messages,
            hits=self.agent._last_hits,
            spare_hits=getattr(self.agent, "_last_spares", None),
            chars_per_token=self._token_ratio.value,
        )
        receipt.skipped_memory[:0] = getattr(self.agent, "_last_skipped", None) or []
        return view, receipt

    def _nudge(self, text, steps):
        self.agent.messages.append(user(text))
        steps.append({"kind": "nudge", "raw": text})
        tr = self.agent.trace
        if tr is not None:
            tr.nudge(text)

    def run_react(self, prompt_messages, tools, turn_metrics):
        """Existing ReAct loop over an already-compiled prompt view.

        ``max_steps`` is the hard stop: after it no tool runs and the model
        must reply in plain text. ``soft_max_steps`` (optional) nudges the
        model to wrap up and emits a ``step_limit`` trace event, then the
        loop continues.
        """
        steps = []
        # Not in the list of tools the model gets, which would change the start of the prompt:
        # the mark in a cut result says how to use it.
        tools = dict(tools or {})
        if tools and self._outputs:
            tools.setdefault(READ_OUTPUT, self._outputs.tool)
        self._failures = {}
        self._denied = {}
        acted = False
        awaiting_continue = False
        soft = self._soft_limit()
        soft_fired = False
        tool_steps = 0
        malformed_nudged = False
        for _ in range(self._max_steps):
            # Rebuild view each iteration from full transcript + last receipt memory.
            view, receipt = self._view()
            self.agent.last_receipt = receipt
            result, step_metrics, turn_metrics = self._complete(view, turn_metrics)
            content, reading = read_step(self.agent, result.get("content") or "", tools)
            if reading.commands or awaiting_continue or needs_malformed_nudge(reading, tools):
                self._events.discard()  # what was shown of this reply is not the answer
            results = (
                self._prepare_and_run_tools(content, tools) if tools else []
            )

            if results:
                step = self._record_action(content, result, step_metrics, results)
                steps.append(step)
                acted = True
                tool_steps += 1
                if step["intermediate"]:
                    self._nudge(self.agent.prompt.CONTINUE_NUDGE, steps)
                    awaiting_continue = True
                    continue
                awaiting_continue = False
                if soft and not soft_fired and tool_steps >= soft:
                    soft_fired = True
                    tr = self.agent.trace
                    if tr is not None:
                        tr.step_limit("soft", tool_steps, self._max_steps)
                    self._nudge(
                        self.agent.prompt.SOFT_LIMIT_NUDGE.format(
                            steps=tool_steps, limit=self._max_steps
                        ),
                        steps,
                    )
                if self.agent.multi_step:
                    continue
                break

            if awaiting_continue:
                nudge = self.agent.prompt.EARLY_ANSWER_NUDGE
                self.agent.messages.append(user(nudge))
                steps.append(
                    {
                        "kind": "rejected",
                        "raw": content,
                        "nudge": nudge,
                        "metrics": step_metrics,
                    }
                )
                tr = self.agent.trace
                if tr is not None:
                    tr.rejected(content, nudge=nudge)
                continue

            if needs_malformed_nudge(reading, tools):
                # A tool call nothing could run (or any call when the turn has no tools):
                # ask once for a ```run block / a plain answer; after that, never hand the
                # raw markup to the user. The broken reply is not kept as an example.
                _log.warning(
                    "session %s: unparseable tool call (%s, %s): %r",
                    getattr(self.agent, "session_id", "?"),
                    reading.shape,
                    "nudging" if not malformed_nudged else "giving up",
                    content[:600],
                )
                if not malformed_nudged:
                    malformed_nudged = True
                    nudge = malformed_nudge(self.agent.prompt, reading, tools)
                    self.agent.messages.append(
                        assistant(reading.answer or unreadable_text(self.agent.prompt))
                    )
                    self.agent.messages.append(user(nudge))
                    steps.append(
                        {
                            "kind": "rejected",
                            "raw": content,
                            "nudge": nudge,
                            "metrics": step_metrics,
                        }
                    )
                    tr = self.agent.trace
                    if tr is not None:
                        tr.rejected(content, nudge=nudge)
                    continue
                content = reading.answer or getattr(
                    self.agent.prompt, "MALFORMED_TOOL_ANSWER", MALFORMED_TOOL_ANSWER
                )
            elif reading.has_markup:
                content = reading.answer or content

            steps.append(
                {
                    "kind": "final",
                    "raw": content,
                    "answer": content,
                    "reasoning": result.get("reasoning"),
                    "metrics": step_metrics,
                }
            )
            return content, steps, turn_metrics, None

        if acted:
            # Hard stop: no more tools. One plain-text wrap-up; any tool
            # fences it still emits are dropped so the user never gets a
            # ```run block as the answer.
            tr = self.agent.trace
            if tr is not None:
                tr.step_limit("hard", tool_steps, self._max_steps)
            self._nudge(
                self.agent.prompt.HARD_LIMIT_NUDGE.format(steps=tool_steps),
                steps,
            )
            view, receipt = self._view()
            self.agent.last_receipt = receipt
            result, step_metrics, turn_metrics = self._complete(view, turn_metrics)
            answer = strip_tool_fences(result.get("content") or "")
            if not answer:
                answer = (
                    f"I stopped after {tool_steps} tool steps (the step limit) "
                    "before finishing. Tell me how to continue."
                )
            steps.append(
                {
                    "kind": "final",
                    "raw": result.get("content") or "",
                    "answer": answer,
                    "reasoning": result.get("reasoning"),
                    "metrics": step_metrics,
                }
            )
            return answer, steps, turn_metrics, "max_steps"

        fallback = "(no tool call produced)"
        steps.append({"kind": "final", "raw": fallback, "answer": fallback})
        return fallback, steps, turn_metrics, "max_steps"
