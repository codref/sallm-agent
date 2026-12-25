"""Agent prompt templates — render and inspect; do not call the LLM or run tools."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from sallm.models import ModelProfile, coerce_think, think_on

# Opening line of SYSTEM; a host replaces it with ``Agent(identity=...)``.
DEFAULT_IDENTITY = "You are a helpful assistant."

SYSTEM = """You are a helpful assistant.

Default behavior: answer the user directly in plain text.
Do not run tools for greetings, identity questions, opinions, explanations,
or anything you can answer from your own knowledge.

Tools are small command-line programs. To use them, reply with a fenced run block
containing one command per line (shell-style flags, no JSON):

```run
toolname --flag value
another --flag value
```

For large or multiline payloads, put the body in a ```file name block and pass
@name as a flag value (for example --content-file @note). Do not paste long
text into a ```run line.
Each payload needs its own name: two ```file blocks with the same name in one
reply are refused (use ```file a and ```file b, then @a and @b).

Multiple lines run as concurrent processes in one step.
If you are unsure of a tool's flags, run `toolname --help` inside a ```run block first.
Never invent tool output. After finished tool results, reply in short plain text.

{multi_step_policy}

Available tools:
{tools}
"""

MULTI_STEP_ON = """Multi-step mode is ON.
If the user asked for several sequential operations, run one tool (or one batch) at a time.
After each tool result, finish the rest of that user request in the same reply
(report the observation, then any recall/plain-text parts). Do not stop at only
the tool result. If a tool result starts with [intermediate], run that tool again.
Do not invent tool output."""

MULTI_STEP_OFF = """Multi-step mode is OFF.
Prefer a single ```run block when possible.
Exception: if a tool result starts with [intermediate], you must run that tool again
until you get a final (non-intermediate) result — then answer in plain text.
Do not invent tool output."""

CONTINUE_NUDGE = (
    "The previous tool result was intermediate (not finished). "
    "Emit another ```run block to call the same or next required tool. "
    "Do not give a final answer yet."
)

EARLY_ANSWER_NUDGE = (
    "You replied with text before the tool work finished. "
    "An intermediate tool result is still pending. "
    "Emit a ```run block now. Do not answer the user yet."
)

MALFORMED_TOOL_NUDGE = (
    "Tools are only called with a ```run block: one command per line, closed with ```, and no "
    "<tool_call> or </function> tags, e.g.\n```run\ntoolname --flag \"value\"\n```\n"
    "Emit the ```run block now, or answer the user in plain text."
)

NO_TOOLS_NUDGE = (
    "Your reply tried to call a tool, but no tools are available in this conversation, so "
    "nothing ran. Answer the user in plain text now, without <tool_call> markup or ```run "
    "blocks. If you cannot answer without a tool, say so briefly."
)

# Appended to MALFORMED_TOOL_NUDGE: what the reply held, in words (never the raw markup, so the
# history does not keep a broken example).
MALFORMED_TOOL_DETAIL = "Your reply had {what}, but no command line I could run."

# The history keeps this in place of a reply whose tool call could not be read.
UNREADABLE_CALL_TEXT = "(tool call could not be read)"

# The history keeps this in place of an answer when a turn failed, so the next question does
# not follow this one directly.
FAILED_TURN_TEXT = "(This turn failed before I could answer.)"

# The same for a turn that was cancelled or ran out of time.
STOPPED_TURN_TEXT = "(This turn was stopped before I could answer.)"

# Stands in the history for an answer that came back empty.
EMPTY_ANSWER_TEXT = "(I gave no answer to this.)"

# Final answer when a reply was still only tool markup after the nudge.
MALFORMED_TOOL_ANSWER = (
    "I tried to call a tool but the call was malformed. Ask again and I will retry."
)

RESULTS_PREFIX = "Tool results:\n"
TURN_NOTES_PREFIX = "[Turn notes]\n"
VISION_INSTRUCTION = """Images may appear in two places. Treat them differently.

Question: an image on a user message is part of what they are asking.
Answer from what is visible there. Name boxes, arrows, labels, and colors
you can actually see. If a label is unreadable, say so. Do not invent steps,
hosts, or numbers that are not in the image or the text.

Context: an image under [Retrieved memory] is an earlier diagram brought
back for this turn. Use it as background. Do not treat it as a new upload.
If both a question image and a context image are present, compare them
only when the user asked for a comparison.

Answer the question. Do not describe the whole image unless they asked
for a description. Do not run tools to interpret the image."""

CAPTION_INSTRUCTION = """Describe this image in one or two sentences for later search.
Name the kind of figure (diagram, screenshot, chart, photo) and the
visible structure (boxes, arrows, labels, colors).
Copy readable labels verbatim.
Do not guess hidden meaning. Do not answer a question. Plain text only."""

VISION_CONTROL_NOTE = """retrieval_query: a short phrase from the caption when the user refers to an
earlier diagram, "the figure", "like this", or "the one from before".
Use "" when they are only asking about the image on this turn and nothing
earlier is needed. Do not put file paths or @ tokens in retrieval_query."""

SOFT_LIMIT_NUDGE = (
    "You have used {steps} tool steps; the hard stop is at {limit}. "
    "If you can answer the user now, do it. If the work really is not done, "
    "continue, but do not repeat calls that already worked or failed the "
    "same way."
)

HARD_LIMIT_NUDGE = (
    "Step limit reached ({steps} tool steps). No more tools will run. "
    "Reply to the user in short plain text: what you did, what is still "
    "left, and what you need from them. Do not emit ```run or ```file blocks."
)

TOOL_REFUSED_ERROR = (
    "Error: not run. This call was not allowed{reason}. Do not try it again or look for a way "
    "around it. Go on without it, or tell the user what you wanted to run and why."
)

REPEAT_FAILURE_ERROR = (
    "Error: not run. This call already failed {count} times this turn "
    "(last error: {last}). Repeating it will fail the same way. Use what you "
    "already have, try a different source or approach, or tell the user it "
    "is not reachable."
)

REMAINING_NUDGE = (
    "If the user's last request has anything left besides this tool "
    "(recall, remind, a second fact), do that now using [Retrieved memory] "
    "when present. Otherwise one short sentence with the result."
)

def _instruction(compiled: CompiledProfile | None, key: str, fallback: str) -> str:
    if compiled is not None:
        text = str(compiled.instructions.get(key) or "").strip()
        if text:
            return text
    return fallback


def vision_instruction(compiled: CompiledProfile | None = None) -> str:
    return _instruction(compiled, "vision", VISION_INSTRUCTION)


def caption_instruction(compiled: CompiledProfile | None = None) -> str:
    return _instruction(compiled, "caption", CAPTION_INSTRUCTION)


def vision_control_rules(compiled: CompiledProfile | None = None) -> str:
    return _instruction(compiled, "vision_control", VISION_CONTROL_NOTE)


# Packaged empty baseline (same default as `sallm chat` / `sallm optimize`).
DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parent / "profiles" / "gemma4-e4b-v1.json"
)


class CompiledProfile:
    """Neutral JSON artifact from the offline optimizer (no DSPy objects)."""

    def __init__(
        self,
        target_model: str,
        instructions: dict,
        demonstrations: dict,
        budgets: dict,
        metadata: dict,
    ):
        self.target_model = target_model
        self.instructions = instructions
        self.demonstrations = demonstrations
        self.budgets = budgets
        self.metadata = metadata

    @classmethod
    def load(cls, path: str | Path) -> "CompiledProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            target_model=data.get("target_model") or "",
            instructions=dict(data.get("instructions") or {}),
            demonstrations=dict(data.get("demonstrations") or {}),
            budgets=dict(data.get("budgets") or {}),
            metadata=dict(data.get("metadata") or {}),
        )

    def apply_budgets(self, profile: ModelProfile) -> ModelProfile:
        """Overlay JSON ``budgets`` onto a ModelProfile. Unknown keys ignored."""
        allowed = {f.name for f in fields(ModelProfile)} - {
            "model",
            "api_base",
            "api_key",
            "extra_headers",
            "version",
        }
        updates: dict[str, Any] = {}
        for key, value in (self.budgets or {}).items():
            if key not in allowed or value is None:
                continue
            if key == "think":
                updates[key] = coerce_think(value)
            elif key == "think_hint":
                text = str(value).strip()
                updates[key] = text or None
            elif key in ("temperature", "request_timeout", "chars_per_token"):
                updates[key] = float(value)
            elif key in ("native_run_tool", "json_schema"):
                if not isinstance(value, bool):
                    raise ValueError(f"budgets.{key} must be true or false")
                updates[key] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                updates[key] = int(value)
            else:
                updates[key] = value
        if not updates:
            return profile
        return replace(profile, **updates)


class Prompt:
    """Visible agent prompt templates — build system text and named nudges."""

    SYSTEM = SYSTEM
    MULTI_STEP_ON = MULTI_STEP_ON
    MULTI_STEP_OFF = MULTI_STEP_OFF
    CONTINUE_NUDGE = CONTINUE_NUDGE
    EARLY_ANSWER_NUDGE = EARLY_ANSWER_NUDGE
    MALFORMED_TOOL_NUDGE = MALFORMED_TOOL_NUDGE
    NO_TOOLS_NUDGE = NO_TOOLS_NUDGE
    MALFORMED_TOOL_ANSWER = MALFORMED_TOOL_ANSWER
    MALFORMED_TOOL_DETAIL = MALFORMED_TOOL_DETAIL
    UNREADABLE_CALL_TEXT = UNREADABLE_CALL_TEXT
    REPEAT_FAILURE_ERROR = REPEAT_FAILURE_ERROR
    TOOL_REFUSED_ERROR = TOOL_REFUSED_ERROR
    RESULTS_PREFIX = RESULTS_PREFIX
    REMAINING_NUDGE = REMAINING_NUDGE
    SOFT_LIMIT_NUDGE = SOFT_LIMIT_NUDGE
    HARD_LIMIT_NUDGE = HARD_LIMIT_NUDGE

    def __init__(
        self,
        *,
        tools_text: str = "",
        multi_step: bool = True,
        extra: str | None = None,
        skill_prompt: str = "",
        goal: str = "",
        compiled: CompiledProfile | None = None,
        think=None,
        think_hint: str | None = None,
        identity: str | None = None,
        notes: str | None = None,
    ):
        self.tools_text = tools_text or "(none)"
        self.multi_step = multi_step
        self.extra = (extra or "").strip() or None
        self.skill_prompt = (skill_prompt or "").strip()
        self.goal = (goal or "").strip()
        self.compiled = compiled
        self.think = think
        self.think_hint = (think_hint or "").strip() or None
        self.identity = (identity or "").strip() or None
        self.notes = (notes or "").strip() or None

    def policy(self) -> str:
        return self.MULTI_STEP_ON if self.multi_step else self.MULTI_STEP_OFF

    def system(self, *, vision: bool = False, include_turn: bool = True) -> str:
        """Full system text.

        ``include_turn=False`` leaves out the parts that change from turn to
        turn (the goal, host notes and the vision instruction), so the system message stays
        byte-identical across a session and the server can reuse its KV cache.
        Those parts then go in ``turn_notes()``, placed after the history.
        """
        converse_extra = ""
        if self.compiled and self.compiled.instructions.get("converse"):
            converse_extra = str(self.compiled.instructions["converse"]).strip()
        converse_demos = ""
        if self.compiled:
            converse_demos = str(
                self.compiled.demonstrations.get("converse") or ""
            ).strip()
        if converse_extra and converse_demos:
            converse_extra = f"{converse_extra}\nExamples:\n{converse_demos}"
        elif converse_demos and not converse_extra:
            converse_extra = f"Examples:\n{converse_demos}"
        base = self.SYSTEM.format(
            tools=self.tools_text,
            multi_step_policy=self.policy(),
        )
        parts = []
        if self.identity:
            # Who the agent is comes first and replaces the stock opening line.
            parts.append(self.identity)
            base = base.removeprefix(DEFAULT_IDENTITY).lstrip()
        if self.extra:
            parts.append(self.extra.rstrip())
        if self.skill_prompt:
            parts.append(self.skill_prompt)
        if self.goal and include_turn:
            parts.append(f"Current goal: {self.goal}")
        if self.notes and include_turn:
            parts.append(self.notes)
        parts.append(base)
        # Converse last so the compiled instruction is what the student sees
        # after the generic "skip tools if you already know" SYSTEM block.
        if converse_extra:
            parts.append(converse_extra)
        # Only when thinking is on — models that need a short "keep the
        # trace off the answer" nudge put it in budgets.think_hint.
        if think_on(self.think) and self.think_hint:
            parts.append(self.think_hint)
        if vision and include_turn:
            parts.append(vision_instruction(self.compiled))
        return "\n\n".join(parts)

    def turn_notes(self, *, vision: bool = False) -> str:
        """Per-turn text left out of ``system(include_turn=False)``."""
        parts = []
        if self.goal:
            parts.append(f"Current goal: {self.goal}")
        if self.notes:
            parts.append(self.notes)
        if vision:
            parts.append(vision_instruction(self.compiled))
        if not parts:
            return ""
        return TURN_NOTES_PREFIX + "\n\n".join(parts)

    def as_dict(self) -> dict:
        return {
            "identity": self.identity,
            "extra": self.extra,
            "multi_step": self.multi_step,
            "policy": self.policy(),
            "tools_text": self.tools_text,
            "skill_prompt": self.skill_prompt,
            "goal": self.goal,
            "system": self.system(),
            "continue_nudge": self.CONTINUE_NUDGE,
            "early_answer_nudge": self.EARLY_ANSWER_NUDGE,
            "results_prefix": self.RESULTS_PREFIX,
            "chars": {
                "system": len(self.system()),
                "policy": len(self.policy()),
                "tools_text": len(self.tools_text),
                "extra": len(self.extra or ""),
            },
        }

    def preview(self) -> str:
        d = self.as_dict()
        lines = [
            f"=== Prompt preview ({d['chars']['system']} chars system) ===",
            f"multi_step: {d['multi_step']}",
            f"goal: {self.goal or '(none)'}",
            "",
            f"--- full system ({d['chars']['system']} chars) ---",
            d["system"],
            "",
            "--- nudges ---",
            f"CONTINUE_NUDGE ({len(self.CONTINUE_NUDGE)} chars):",
            self.CONTINUE_NUDGE,
            "",
            f"EARLY_ANSWER_NUDGE ({len(self.EARLY_ANSWER_NUDGE)} chars):",
            self.EARLY_ANSWER_NUDGE,
            "",
            f"RESULTS_PREFIX: {self.RESULTS_PREFIX!r}",
        ]
        return "\n".join(lines)
