"""Minimal skill registry and stack frames."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .models import ModelProfile, coerce_think

#: What ``Skill.budget_overrides`` can change while the skill is active.
SKILL_BUDGETS = frozenset(
    {
        "prompt_budget",
        "recent_history_tokens",
        "history_step_tokens",
        "retrieval_tokens",
        "max_output_tokens",
        "think",
        "temperature",
    }
)


@dataclass(frozen=True)
class Skill:
    """A skill is a prompt fragment + optional tool subset and budget overrides."""

    name: str
    description: str
    prompt: str = ""
    tools: tuple[str, ...] | None = None  # None = all registered tools
    # Tool steps allowed in one turn; None = the Agent's ``max_steps``.
    max_steps: int | None = None
    # ModelProfile fields that differ while this skill is active (see SKILL_BUDGETS).
    budget_overrides: dict = field(default_factory=dict)
    # False = never offered to the controller; reachable only by pinning
    # (``Agent.ask(pin_skill=...)``, e.g. a host slash command).
    auto_select: bool = True

    def __post_init__(self):
        unknown = set(self.budget_overrides) - SKILL_BUDGETS
        if unknown:
            raise ValueError(
                f"skill {self.name!r}: cannot override {', '.join(sorted(unknown))}; "
                f"choose from {', '.join(sorted(SKILL_BUDGETS))}"
            )
        if self.max_steps is not None and int(self.max_steps) < 1:
            raise ValueError(f"skill {self.name!r}: max_steps must be at least 1")

    def apply_budgets(self, profile: ModelProfile) -> ModelProfile:
        """``profile`` with this skill's overrides."""
        if not self.budget_overrides:
            return profile
        values = dict(self.budget_overrides)
        if "think" in values:
            values["think"] = coerce_think(values["think"])
        return replace(profile, **values)


@dataclass(frozen=True)
class SkillFrame:
    skill: str
    depth: int
    note: str = ""


CONVERSE = Skill(
    name="converse",
    description="Default conversational skill: answer the user, use tools when needed.",
    prompt=(
        "Active skill: converse.\n"
        "Stay helpful and concise. Prefer plain-text answers unless a tool is required."
    ),
)


class SkillRegistry:
    def __init__(self, skills: list[Skill] | None = None):
        self._skills: dict[str, Skill] = {}
        self.version = 0
        for s in skills or [CONVERSE]:
            self.register(s)
        if "converse" not in self._skills:
            self.register(CONVERSE)

    def register(self, skill: Skill):
        self._skills[skill.name] = skill
        self.version += 1

    def unregister(self, name: str) -> bool:
        """Drop *name*; ``converse`` cannot be removed."""
        if name == "converse" or name not in self._skills:
            return False
        del self._skills[name]
        self.version += 1
        return True

    def __contains__(self, name: object) -> bool:
        return name in self._skills

    def get(self, name: str) -> Skill:
        if name not in self._skills:
            raise KeyError(f"unknown skill {name!r}")
        return self._skills[name]

    def names(self) -> list[str]:
        return sorted(self._skills)

    def selectable(self) -> list[str]:
        """Names the controller may choose."""
        return [name for name in self.names() if self._skills[name].auto_select]

    def descriptions(self) -> str:
        lines = []
        for name in self.names():
            s = self._skills[name]
            if not s.auto_select:
                continue
            lines.append(f"- {s.name}: {s.description}")
        return "\n".join(lines)

    def resolve_tools(
        self, skill_name: str, available: dict
    ) -> dict:
        """Subset the tool registry for the active skill (or all if unrestricted)."""
        skill = self.get(skill_name)
        if skill.tools is None:
            return dict(available)
        return {k: available[k] for k in skill.tools if k in available}
