"""Native ``run`` function for models trained on native function calling.

sallm's tool protocol is text: the model writes a ```run block and the runner parses it. Some hosted
models (e.g. gpt-6-luna behind a LiteLLM proxy) are trained to call functions instead: with tools only
described in the prompt they try to call one that was never offered, the provider drops the call and
the reply arrives with empty ``content`` (or the model says it has no tool access).

With ``ModelProfile.native_run_tool`` on, ReAct calls also offer :data:`RUN_TOOL`, and
:func:`fold_run_calls` turns the model's calls back into a ```run block in the reply text, so the
runner, the transcript and everything downstream see the usual text protocol.
"""

from __future__ import annotations

import json

FENCE = "```"

RUN_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "run",
        "description": (
            "Run the available CLI tools: the same commands you would put in a ```run block, one "
            "command per line. The output comes back in the next message. To answer the user "
            "instead, reply with text and do not call this."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "commands": {
                    "type": "string",
                    "description": 'Command lines, one per line, e.g. calc -e "2**8"',
                }
            },
            "required": ["commands"],
        },
    },
}


def _command_lines(name: str, arguments: str) -> list[str]:
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        args = None
    if name == RUN_TOOL["function"]["name"]:
        if isinstance(args, dict):
            commands = args.get("commands")
            text = "\n".join(map(str, commands)) if isinstance(commands, list) else str(commands or "")
        else:
            text = arguments or ""
    else:
        # A name that was not offered (providers usually prevent it): read it as the tool itself.
        rest = (args.get("args") or args.get("arguments") or "") if isinstance(args, dict) else (arguments or "")
        text = f"{name} {rest}".strip()
    return [line for line in text.splitlines() if line.strip()]


def fold_run_calls(content: str | None, tool_calls) -> str:
    """*content* plus a ```run block holding the commands of *tool_calls* (LiteLLM / OpenAI shape:
    items with ``.function.name`` and ``.function.arguments``). No calls: *content* unchanged."""
    text = (content or "").strip() if tool_calls else (content or "")
    lines: list[str] = []
    for call in tool_calls or []:
        fn = getattr(call, "function", None)
        if fn is None and isinstance(call, dict):
            fn = call.get("function")
        if fn is None:
            continue
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
        arguments = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "")
        lines.extend(_command_lines(name or "", arguments or ""))
    if not lines:
        return text
    block = f"{FENCE}run\n" + "\n".join(lines) + f"\n{FENCE}"
    return f"{text}\n\n{block}" if text else block
