"""One agent turn: control → retrieve → ReAct → extract/index (or enqueue)."""

from __future__ import annotations

import re
import time

from sallm import metrics as metrics_mod
from sallm.control import ControlDecision
from sallm.llm import complete
from sallm.messages import assistant, user
from sallm.models import react_kwargs
from sallm.receipt import compile_prompt_messages
from sallm.prompt import MALFORMED_TOOL_NUDGE
from sallm.tools import (
    ToolResult,
    format_observations,
    has_tool_call_markup,
    normalize_tool_calls,
    prepare_commands,
    run_many,
    strip_tool_call_markup,
)


_TOOL_FENCE_RE = re.compile(r"```(?:run|file)\b.*?(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def strip_tool_fences(text: str) -> str:
    """Drop ```run / ```file blocks and ``<tool_call>`` markup (closed or cut off) from a final
    answer."""
    return strip_tool_call_markup(_TOOL_FENCE_RE.sub("", text or ""))


def apply_stack_decision(repo, session_id: str, decision: ControlDecision, registry):
    """Mutate persisted skill stack from a validated control decision."""
    known = set(registry.names())
    skill = decision.skill if decision.skill in known else repo.active_skill(session_id)
    action = decision.action
    if action == "push" and skill != repo.active_skill(session_id):
        repo.push_skill(session_id, skill)
    elif action == "replace":
        repo.replace_skill(session_id, skill)
    elif action == "pop":
        repo.pop_skill(session_id)
    # keep: no stack change
    if decision.goal:
        repo.set_goal(session_id, decision.goal)
    return repo.active_skill(session_id)


class TurnRunner:
    """Owns the ReAct loop for one ask(); Agent holds durable wiring."""

    def __init__(self, agent):
        self.agent = agent

    def _complete(self, messages, turn_metrics, *, max_tokens=None):
        cap = (
            max_tokens
            if max_tokens is not None
            else self.agent.profile.max_output_tokens
        )
        kwargs = react_kwargs(self.agent.profile, max_tokens=cap)
        self.agent.last_prompt = list(messages)
        result = complete(
            model=self.agent.model,
            messages=messages,
            api_base=self.agent.api_base,
            **kwargs,
        )
        step_metrics = metrics_mod.from_llm_result(result)
        turn_metrics = metrics_mod.add_usage(turn_metrics, step_metrics)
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

    def _run_tools(self, commands, tools):
        tr = self.agent.trace
        if tr is None:
            return run_many(tools, commands)
        started = time.perf_counter()
        results = run_many(tools, commands)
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
                elapsed_ms=per,
            )
        return results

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
            return self._run_tools(prepared.commands, tools)
        finally:
            prepared.cleanup()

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
        if soft <= 0 or soft >= int(self.agent.max_steps):
            return 0
        return soft

    def _view(self):
        return compile_prompt_messages(
            profile=self.agent.profile,
            prompt=self.agent.prompt,
            recent_messages=self.agent.messages,
            hits=self.agent._last_hits,
        )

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
        acted = False
        awaiting_continue = False
        soft = self._soft_limit()
        soft_fired = False
        tool_steps = 0
        malformed_nudged = False
        for _ in range(self.agent.max_steps):
            # Rebuild view each iteration from full transcript + last receipt memory.
            view, receipt = self._view()
            self.agent.last_receipt = receipt
            result, step_metrics, turn_metrics = self._complete(view, turn_metrics)
            content = result.get("content") or ""
            if tools:
                # Native <tool_call> markup becomes a ```run block, so it runs and the
                # transcript keeps teaching the text protocol.
                content = normalize_tool_calls(content)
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
                        tr.step_limit("soft", tool_steps, self.agent.max_steps)
                    self._nudge(
                        self.agent.prompt.SOFT_LIMIT_NUDGE.format(
                            steps=tool_steps, limit=self.agent.max_steps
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

            if tools and has_tool_call_markup(content):
                # A tool call nothing could parse: ask once for a ```run block; after
                # that, never hand the raw markup to the user.
                if not malformed_nudged:
                    malformed_nudged = True
                    nudge = getattr(
                        self.agent.prompt, "MALFORMED_TOOL_NUDGE", MALFORMED_TOOL_NUDGE
                    )
                    self.agent.messages.append(assistant(content))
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
                content = strip_tool_fences(content) or (
                    "I tried to call a tool but the call was malformed. "
                    "Ask again and I will retry."
                )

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
                tr.step_limit("hard", tool_steps, self.agent.max_steps)
            self._nudge(
                self.agent.prompt.HARD_LIMIT_NUDGE.format(steps=tool_steps),
                steps,
            )
            result, step_metrics, turn_metrics = self._complete(
                self._view()[0], turn_metrics
            )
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
