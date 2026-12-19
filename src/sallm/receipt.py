"""ContextReceipt and budgeted prompt assembly."""

from __future__ import annotations

from dataclasses import dataclass, field

from pathlib import Path

from sallm.attachments import content_parts
from sallm.context import estimate_tokens
from sallm.memory.types import VectorHit
from sallm.messages import assistant, system, user
from sallm.models import ModelProfile
from sallm.prompt import RESULTS_PREFIX

# Marks the user message that starts a turn (set by Agent.ask).
TURN_QUESTION_KEY = "sallm_turn_question"
# Marks the per-turn context message built by compile_prompt_messages.
TURN_CONTEXT_KEY = "sallm_turn_context"


@dataclass
class SectionSpend:
    name: str
    tokens: int
    included: bool = True
    note: str = ""


@dataclass
class ContextReceipt:
    """Public explanation of what entered the prompt and why."""

    profile: str
    profile_version: str
    budget: int
    sections: list[SectionSpend] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    omitted_messages: int = 0
    fallbacks: list[str] = field(default_factory=list)
    total_tokens: int = 0

    def as_dict(self) -> dict:
        return {
            "profile": self.profile,
            "profile_version": self.profile_version,
            "budget": self.budget,
            "total_tokens": self.total_tokens,
            "omitted_messages": self.omitted_messages,
            "fallbacks": list(self.fallbacks),
            "sections": [
                {
                    "name": s.name,
                    "tokens": s.tokens,
                    "included": s.included,
                    "note": s.note,
                }
                for s in self.sections
            ],
            "retrieved": list(self.retrieved),
        }


def _fit(text: str, budget: int) -> tuple[str, int, bool]:
    if budget <= 0 or not text:
        return "", 0, bool(text)
    tokens = estimate_tokens(text)
    if tokens <= budget:
        return text, tokens, False
    cut = max(1, budget * 4)
    trimmed = text[:cut].rstrip() + "…"
    return trimmed, estimate_tokens(trimmed), True


def _stable_system(prompt) -> str:
    """System text without per-turn parts, for Prompt-likes that support it."""
    try:
        return prompt.system(include_turn=False)
    except TypeError:
        return prompt.system()


def _turn_notes(prompt, *, vision: bool) -> str:
    fn = getattr(prompt, "turn_notes", None)
    return fn(vision=vision) if fn is not None else ""


def _message_text(msg: dict) -> str:
    content = msg.get("content") or ""
    return content if isinstance(content, str) else ""


def _turn_start(rest: list[dict]) -> int | None:
    """Index of this turn's question in ``rest``.

    The Agent marks it with TURN_QUESTION_KEY. Without a mark, the newest user
    message that is not a tool result.
    """
    for index in range(len(rest) - 1, -1, -1):
        if rest[index].get(TURN_QUESTION_KEY):
            return index
    for index in range(len(rest) - 1, -1, -1):
        msg = rest[index]
        if (msg.get("role") or "user") == "user" and not _message_text(
            msg
        ).startswith(RESULTS_PREFIX):
            return index
    return None


def _stable_start(costs: list[int], budget: int, step: int) -> int | None:
    """First message to keep so the history fits ``budget``, moving in steps.

    Candidate starts are the first message after each multiple of ``step``
    tokens. These depend only on earlier messages, which never change, so the
    start stays put while the history grows and then jumps by about ``step``
    tokens at once. Between jumps the prompt start is identical and the server
    reuses its KV cache. None when not even the last step fits.
    """
    total = sum(costs)
    if total <= budget:
        return 0
    step = max(1, int(step))
    cum = 0
    bucket = 0
    suffix = total
    for index, cost in enumerate(costs):
        current = cum // step
        if current > bucket:
            bucket = current
            if suffix <= budget:
                return index
        cum += cost
        suffix -= cost
    return None


def _newest_first(rest: list[dict], budget: int, image_tokens: int):
    """Keep the newest messages that fit; trim the newest one if it alone is too big."""
    kept: list[dict] = []
    hist_tokens = 0
    charged_question = False
    for msg in reversed(rest):
        content = _message_text(msg)
        extra = 0
        if _question_attachments(msg) and not charged_question:
            extra = image_tokens
            charged_question = True
        t = estimate_tokens(content) + 2 + extra
        if hist_tokens + t > budget and kept:
            break
        if hist_tokens + t > budget and not kept:
            content, t, _ = _fit(content, max(0, budget - extra))
            t += extra
            kept.append(_copy_message(msg, content))
            hist_tokens += t
            break
        kept.append(_copy_message(msg, content))
        hist_tokens += t
    kept.reverse()
    return kept, hist_tokens


def compile_prompt_messages(
    *,
    profile: ModelProfile,
    prompt,  # Prompt-like: .system(), optionally .turn_notes()
    recent_messages: list[dict],
    hits: list[VectorHit],
    retrieval_budget: int | None = None,
    history_budget: int | None = None,
) -> tuple[list[dict], ContextReceipt]:
    """Assemble the prompt under the profile budget, cache-friendly.

    Order: system (same for the whole session) → history (only grows, and is
    dropped from the front in steps) → one turn-context message (retrieved
    memory, goal, vision notes) → this turn's question and its tool steps.

    Everything that changes between turns comes after the history, so a
    server with prefix caching (llama.cpp, Ollama, vLLM) only recomputes the
    newest messages instead of the whole conversation.
    """
    receipt = ContextReceipt(
        profile=profile.model,
        profile_version=profile.version,
        budget=profile.prompt_budget,
    )
    messages: list[dict] = []

    sys_text = _stable_system(prompt)
    sys_text, sys_tok, sys_trim = _fit(sys_text, profile.prompt_budget)
    messages.append(system(sys_text))
    receipt.sections.append(
        SectionSpend("system", sys_tok, True, "trimmed" if sys_trim else "")
    )
    used = sys_tok
    notes_text = _turn_notes(prompt, vision=False)
    notes_tok = estimate_tokens(notes_text)
    used += notes_tok

    r_budget = (
        retrieval_budget
        if retrieval_budget is not None
        else profile.retrieval_tokens
    )
    r_budget = min(r_budget, max(0, profile.prompt_budget - used))
    mem_parts = []
    for h in hits:
        mem_parts.append(
            f"[mem id={h.id} source={h.source_id or '-'} score={h.score:.3f}]\n{h.text}"
        )
        receipt.retrieved.append(
            {
                "id": h.id,
                "source_id": h.source_id,
                "score": h.score,
                "chars": len(h.text),
            }
        )
    mem_text = ""
    if mem_parts:
        mem_text = "[Retrieved memory]\n" + "\n---\n".join(mem_parts)
        mem_text, mem_tok, mem_trim = _fit(mem_text, r_budget)
        if mem_text:
            used += mem_tok
            receipt.sections.append(
                SectionSpend(
                    "retrieval", mem_tok, True, "trimmed" if mem_trim else ""
                )
            )
        else:
            receipt.sections.append(SectionSpend("retrieval", 0, False, "no budget"))
    else:
        receipt.sections.append(SectionSpend("retrieval", 0, False, "no hits"))

    h_budget = (
        history_budget
        if history_budget is not None
        else profile.recent_history_tokens
    )
    h_budget = min(h_budget, max(0, profile.prompt_budget - used))
    rest = list(recent_messages)
    if rest and rest[0].get("role") == "system":
        rest = rest[1:]
    rest = _clean_history(rest, prompt)
    image_tokens = int(profile.image_tokens or 0)
    image_extra = image_tokens if any(_question_attachments(m) for m in rest) else 0
    costs = [estimate_tokens(_message_text(m)) + 2 for m in rest]
    step = int(getattr(profile, "history_step_tokens", 0) or 0) or max(
        1, h_budget // 4
    )
    start = _stable_start(costs, h_budget - image_extra, step)
    if start is not None:
        kept = [_copy_message(m, _message_text(m)) for m in rest[start:]]
        hist_tokens = sum(costs[start:]) + image_extra
    else:
        kept, hist_tokens = _newest_first(rest, h_budget, image_tokens)
    omitted = max(0, len(rest) - len(kept))
    receipt.omitted_messages = omitted
    used += hist_tokens

    # The turn context goes right before this turn's question, so it is the
    # first thing that differs from the previous turn's prompt.
    q_index = _turn_start(rest)
    if q_index is None:
        at = len(kept)
    else:
        at = max(0, q_index - omitted)
    context_at = 1 + at
    messages.extend(kept[:at])
    messages.append(
        {"role": "user", "content": mem_text, TURN_CONTEXT_KEY: True}
    )
    messages.extend(kept[at:])

    question, context, dropped = choose_images(messages, hits)
    vision = question is not None or context is not None
    if vision:
        if hasattr(prompt, "turn_notes"):
            vision_notes = _turn_notes(prompt, vision=True)
            used += estimate_tokens(vision_notes) - notes_tok
            notes_text = vision_notes
            notes_tok = estimate_tokens(vision_notes)
        else:
            sys_text, sys_tok, sys_trim = _fit(
                prompt.system(vision=True), profile.prompt_budget
            )
            messages[0] = system(sys_text)
            used += sys_tok - receipt.sections[0].tokens
            receipt.sections[0] = SectionSpend(
                "system", sys_tok, True, "trimmed" if sys_trim else ""
            )
    messages[context_at] = {
        "role": "user",
        "content": "\n\n".join(part for part in (mem_text, notes_text) if part),
        TURN_CONTEXT_KEY: True,
    }
    messages, context_tokens = _apply_images(
        messages, question, context, profile.image_tokens, context_at=context_at
    )
    if not messages[context_at].get("content"):
        del messages[context_at]
    if notes_text:
        receipt.sections.append(SectionSpend("turn_notes", notes_tok, True, ""))
    if context_tokens:
        used += context_tokens
        for index, section in enumerate(receipt.sections):
            if section.name == "retrieval":
                note = section.note
                if note in ("", "no hits", "no budget"):
                    note = "image"
                else:
                    note = f"{note} image"
                receipt.sections[index] = SectionSpend(
                    "retrieval",
                    section.tokens + context_tokens,
                    True,
                    note,
                )
                break
    hist_note = f"omitted={omitted}" if omitted else ""
    if dropped:
        names = ",".join(dropped)
        hist_note = f"{hist_note} dropped_images={names}".strip()
    receipt.sections.append(
        SectionSpend(
            "history",
            hist_tokens,
            True,
            hist_note,
        )
    )
    receipt.total_tokens = used
    if used > profile.prompt_budget:
        receipt.fallbacks.append("over_budget_estimate")
    return messages, receipt


def _question_attachments(msg: dict) -> list[dict]:
    out = []
    for item in msg.get("attachments") or []:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        if (item.get("role") or "question") == "context":
            continue
        out.append(item)
    return out


def _context_attachments(msg: dict) -> list[dict]:
    out = []
    for item in msg.get("attachments") or []:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        if (item.get("role") or "question") == "context":
            out.append(item)
    return out


def _clean_history(rest: list[dict], prompt) -> list[dict]:
    """Past assistant replies as the model should see them: a tool call written in another dialect
    (or a ```run block closed with ``</tool_call>``) in canonical ```run form, and markup that
    leaked into an answer removed. A history of broken calls teaches the model to keep making
    them; clean messages are left as they are, so the prompt prefix stays stable."""
    from sallm.tools.calls import clean_history_text  # noqa: PLC0415

    results_prefix = getattr(prompt, "RESULTS_PREFIX", "Tool results:")
    unreadable = getattr(prompt, "UNREADABLE_CALL_TEXT", "(tool call could not be read)")
    out: list[dict] = []
    for index, msg in enumerate(rest):
        text = msg.get("content")
        if msg.get("role") != "assistant" or not isinstance(text, str) or not text:
            out.append(msg)
            continue
        nxt = rest[index + 1] if index + 1 < len(rest) else None
        action = bool(
            nxt
            and nxt.get("role") == "user"
            and isinstance(nxt.get("content"), str)
            and nxt["content"].startswith(results_prefix)
        )
        clean = clean_history_text(text, action=action, unreadable=unreadable)
        out.append(msg if clean == text else {**msg, "content": clean})
    return out


def _copy_message(msg: dict, content: str) -> dict:
    role = msg.get("role") or "user"
    if role == "assistant":
        out = assistant(content)
    elif role == "system":
        out = system(content)
    else:
        out = user(content)
    attachments = msg.get("attachments")
    if attachments:
        out["attachments"] = list(attachments)
    return out


def _hit_image(hit: VectorHit) -> dict | None:
    meta = hit.metadata or {}
    if meta.get("modality") != "image":
        return None
    path = meta.get("path") or ""
    if not path or not Path(path).is_file():
        return None
    return {
        "id": meta.get("attachment_id") or hit.id,
        "role": "context",
        "path": path,
        "mime": meta.get("mime") or "image/png",
        "filename": (
            str(meta.get("filename") or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
            or Path(path).name
        ),
        "caption": hit.text,
    }


def _image_filename(att: dict) -> str:
    name = str(att.get("filename") or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    if name:
        return name
    path = str(att.get("path") or "")
    return Path(path).name if path else ""


def _current_turn_contexts(messages: list[dict]) -> list[dict]:
    """Context images on the newest user message. Older turns are left alone."""
    for msg in reversed(messages):
        if (msg.get("role") or "user") != "user" or msg.get(TURN_CONTEXT_KEY):
            continue
        content = msg.get("content") or ""
        if isinstance(content, str) and content.startswith("[Retrieved memory]"):
            continue
        return _context_attachments(msg)
    return []


def choose_images(messages: list[dict], hits: list[VectorHit]):
    """Newest question image, one context image, and filenames left out.

    A context image attached on this turn wins over a retrieved image with
    the same filename, so a redrawn diagram replaces its previous pixels.
    """
    question = None
    context_from_msg = None
    dropped: list[str] = []
    for index, msg in enumerate(messages):
        for att in _question_attachments(msg):
            if question is not None:
                dropped.append(question[1].get("filename") or "image")
            question = (index, att)
        for att in _context_attachments(msg):
            if context_from_msg is not None:
                dropped.append(context_from_msg[1].get("filename") or "image")
            context_from_msg = (index, att)
    qid = question[1].get("id") if question else None
    retrieved = None
    for hit in hits or []:
        att = _hit_image(hit)
        if att is None or att.get("id") == qid:
            continue
        if retrieved is None:
            retrieved = att
        else:
            dropped.append(att.get("filename") or "image")
    fresh = None
    if retrieved is not None:
        retrieved_name = _image_filename(retrieved)
        for att in _current_turn_contexts(messages):
            name = _image_filename(att)
            if name and name == retrieved_name:
                fresh = att
    if fresh is not None:
        context = fresh
        name = _image_filename(fresh)
        dropped = [item for item in dropped if item != name]
    elif retrieved is not None:
        context = retrieved
        if context_from_msg is not None and context_from_msg[1].get("id") != retrieved.get(
            "id"
        ):
            dropped.append(context_from_msg[1].get("filename") or "image")
    else:
        context = context_from_msg[1] if context_from_msg else None
    return question, context, [name for name in dropped if name]


def _plain(msg: dict) -> dict:
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = ""
    role = msg.get("role") or "user"
    if role == "assistant":
        return assistant(content)
    if role == "system":
        return system(content)
    return user(content)


def _apply_images(messages, question, context, image_tokens: int, *, context_at=None):
    """Return LLM messages (no attachment side channel) and context image tokens.

    ``context_at`` is the index of the turn-context message; a context image
    goes there. Without it, the first ``[Retrieved memory]`` message, or a new
    one after the system message.
    """
    q_index = question[0] if question else None
    q_att = question[1] if question else None
    out = []
    retrieval_at = context_at
    for index, msg in enumerate(messages):
        content = msg.get("content") or ""
        if not isinstance(content, str):
            content = ""
        if (
            retrieval_at is None
            and msg.get("role") == "user"
            and content.startswith("[Retrieved memory]")
        ):
            retrieval_at = len(out)
        if q_index is not None and index == q_index and q_att is not None:
            out.append(
                {
                    "role": msg.get("role") or "user",
                    "content": content_parts(content, [q_att]),
                }
            )
        else:
            out.append(_plain(msg))
    context_tokens = 0
    if context is not None:
        context_tokens = int(image_tokens or 0)
        caption = (context.get("caption") or "").strip()
        label = context.get("filename") or "image"
        if retrieval_at is None:
            text = "[Retrieved memory]\n"
            if caption:
                text += caption
            else:
                text += f"[image {label}]"
            out.insert(1, {"role": "user", "content": content_parts(text, [context])})
        else:
            host = out[retrieval_at]
            text = host.get("content") or ""
            if not isinstance(text, str):
                text = ""
            if not text.startswith("[Retrieved memory]"):
                head = "[Retrieved memory]\n" + (caption or f"[image {label}]")
                text = f"{head}\n\n{text}" if text else head
            out[retrieval_at] = {
                "role": "user",
                "content": content_parts(text, [context]),
            }
    return out, context_tokens


def hydrate_llm_messages(messages, *, prompt, profile):
    """Attach question and context images for the legacy in-memory loop."""
    question, context, _dropped = choose_images(messages, [])
    view = list(messages)
    if (question is not None or context is not None) and view and view[0].get("role") == "system":
        view[0] = system(prompt.system(vision=True))
    rendered, _tokens = _apply_images(
        view, question, context, getattr(profile, "image_tokens", 0)
    )
    return rendered
