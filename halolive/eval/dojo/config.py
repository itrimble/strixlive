# SPDX-License-Identifier: Apache-2.0
"""Scenarios, avatar prompts and the live system-prompt stack the dojo reproduces."""

from __future__ import annotations

import os
import re
import tempfile
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
# Live adds the current minute. A fixed one keeps "before" and "after" prompts identical apart from the change.
FROZEN_TIME = "Current local date and time: Wednesday, December 23, 2026 at 10:00 AM CST."
_PROMPT_LOCK = threading.Lock()


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    opener: str
    goal: str
    topic: str
    twists: tuple[str, ...] = ()
    events: tuple[dict[str, Any], ...] = ()
    held_out: bool = False
    bench_row: int | None = None
    forbid_letter: str = ""  # applies to the avatar's first reply
    allow_url: bool = False
    long_ok: bool = False
    max_words: int = 0  # per reply, when the person asked for a limit
    max_turns: int = 12

    def event_at(self, turn: int) -> dict[str, Any] | None:
        return next((e for e in self.events if int(e["turn"]) == turn), None)


def load_scenarios(path: Path | None = None) -> list[Scenario]:
    import yaml

    rows = yaml.safe_load((path or Path(__file__).with_name("scenarios.yaml")).read_text(encoding="utf-8"))
    out = []
    for row in rows["scenarios"]:
        row = dict(row)
        row["twists"] = tuple(row.get("twists") or rows["default_twists"])
        row["events"] = tuple(row.get("events") or ())
        out.append(Scenario(**row))
    return out


@dataclass(frozen=True)
class PromptSet:
    """The prompt texts a change may target: ``base``, ``hangout`` and ``persona:<name>``."""

    base: str
    hangout: str
    personas: dict[str, str]
    moods: dict[str, str] = field(default_factory=dict)
    temperature: float = 0.7
    max_tokens: int = 256

    def targets(self) -> list[str]:
        return ["base", *(["hangout"] if self.hangout else []), *(f"persona:{n}" for n in self.personas)]

    def get(self, target: str) -> str:
        return self.personas[target[8:]] if target.startswith("persona:") else getattr(self, target)

    def with_text(self, target: str, text: str) -> "PromptSet":
        if target not in self.targets():
            raise KeyError(target)
        if target.startswith("persona:"):
            return replace(self, personas={**self.personas, target[8:]: text})
        return replace(self, **{target: text})

    def bench_suffix(self, avatar: str) -> str:
        return "\n\n".join(p for p in (self.base, self.hangout, self.personas[avatar]) if p)


def live_base_prompt() -> str:
    """The system prompt ``bin/run-strix.sh`` sends to the gateway at start-up."""
    m = re.search(r'"system_prompt": "(.*?)",\n', (REPO / "bin" / "run-strix.sh").read_text(encoding="utf-8"))
    if not m:
        raise RuntimeError("bin/run-strix.sh no longer contains a system_prompt")
    return m.group(1)


def load_prompts(avatars: tuple[str, str], *, brain_mode: str = "hangout", moods: dict[str, str] | None = None) -> PromptSet:
    from halolive.engine.entities import entities_dir
    from halolive.s2s.duplex_router import hangout_system_hint

    personas = {n: (entities_dir() / n / "persona.md").read_text(encoding="utf-8").strip() for n in avatars}
    hint = hangout_system_hint() if brain_mode == "hangout" else ""
    return PromptSet(base=live_base_prompt(), hangout=hint, personas=personas, moods=moods or {})


def avatar_system_prompt(prompts: PromptSet, name: str) -> str:
    """Build the avatar's system prompt with the live code, minus the private profile and saved memory."""
    from halolive.engine import server
    from halolive.mind import memory

    head = f"{prompts.base}\n\n{prompts.hangout}".strip()
    payload = {"messages": [{"role": "system", "content": f"{head} {FROZEN_TIME}"}, {"role": "user", "content": ""}]}
    with _PROMPT_LOCK, tempfile.TemporaryDirectory() as tmp:
        persona = Path(tmp) / "persona.md"
        persona.write_text(prompts.personas[name], encoding="utf-8")
        old_env = os.environ.get("HALOLIVE_PERSONA_PATH")
        old_path, old_mood = memory._ACTIVE_PERSONA_PATH, memory._ACTIVE_MOOD
        os.environ["HALOLIVE_PERSONA_PATH"] = str(Path(tmp) / "no-profile.md")
        try:
            memory.set_active_persona_path(str(persona))
            memory.set_active_mood(prompts.moods.get(name, "warm"))
            server._inject_runtime_context(payload, entity=name, no_memory=True)
        finally:
            memory._ACTIVE_PERSONA_PATH, memory._ACTIVE_MOOD = old_path, old_mood
            if old_env is None:
                os.environ.pop("HALOLIVE_PERSONA_PATH", None)
            else:
                os.environ["HALOLIVE_PERSONA_PATH"] = old_env
    return payload["messages"][0]["content"]


def user_system_prompt(prompts: PromptSet, name: str, scenario: Scenario) -> str:
    return (
        "You are playing the PERSON on a live video call with an AI avatar. You are not the assistant. "
        "Your name is Ian and the avatar already knows that. "
        f"Borrow this character's temperament, but not their job of helping:\n{prompts.personas[name]}\n\n"
        f"Why you called: {scenario.goal}\n"
        "Talk like a real person on a call: one or two short sentences, plain words, no markdown. "
        "React to what the avatar actually said. Push back, ask, or add something of your own; "
        "do not flatter the avatar and do not just agree. "
        "Once you have what you called for and at least three exchanges have passed, reply with only [END]."
    )
