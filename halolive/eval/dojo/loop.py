# SPDX-License-Identifier: Apache-2.0
"""One conversation: a scripted opener, then the avatar under test and the "person" take turns."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from halolive.eval.dojo import checks, turns
from halolive.eval.dojo.config import PromptSet, Scenario, avatar_system_prompt, user_system_prompt
from halolive.eval.dojo.llm import Reply

__all__ = ["Conversation", "Job", "Reply", "Turn", "plan", "run_conversation"]

MAX_TURNS = 12
MAX_SECONDS = 90.0
REPEAT_OVERLAP = 0.5
DRIFT_SIMILARITY = 0.60  # EmbeddingGemma cosine; unrelated sentences measured 0.58-0.63, related 0.67-0.78
DRIFT_TURNS = 3
TWIST_EVERY = 4


@dataclass(frozen=True)
class Job:
    scenario: str
    tested: str
    user: str
    seed: int


@dataclass
class Turn:
    index: int
    speaker: str  # "user" or "avatar"
    text: str
    heard: str = ""
    injected: bool = False
    interrupted: bool = False
    event: dict[str, Any] | None = None
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    on_topic: float = 1.0  # best similarity to anything the conversation is meant to be about
    tools: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Conversation:
    scenario: str
    tested: str
    user: str
    seed: int
    temperature: float
    turns: list[Turn]
    stop_reason: str = "max_turns"
    stop_by: str = ""
    wall_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan(scenarios: Sequence[Scenario], avatars: tuple[str, str], *, seeds: Sequence[int]) -> list[Job]:
    a, b = avatars
    return [Job(s.id, t, u, seed) for seed in seeds for s in scenarios for t, u in ((a, b), (b, a))]


def _avatar_history(turns_: list[Turn]) -> list[dict[str, str]]:
    """What live keeps: the sentences already sent when cut off mid-generation, the whole reply when cut in playback."""
    out: list[dict[str, str]] = []
    for i, t in enumerate(turns_):
        if t.speaker != "avatar":
            continue
        early = t.interrupted and not (t.event or {}).get("late")
        said = turns.sent_before(t.text, t.heard) if early else t.text
        out += [{"role": "user", "content": turns_[i - 1].text}, {"role": "assistant", "content": said}]
    return out[-12:]


def _user_history(turns_: list[Turn], note: str) -> list[dict[str, str]]:
    msgs = [{"role": "user", "content": "(The call connects.)"}]
    msgs += [{"role": "assistant" if t.speaker == "user" else "user", "content": t.heard or t.text} for t in turns_]
    if note:
        msgs[-1] = {"role": "user", "content": f"{msgs[-1]['content']}\n\n(Stage note for you, not spoken: {note})"}
    return msgs


def run_conversation(
    scenario: Scenario,
    *,
    tested: str,
    user: str,
    prompts: PromptSet,
    llm: Any,
    seed: int,
    similarity: Callable[[str, str], float],
    user_prompts: PromptSet | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Conversation:
    start = clock()
    avatar_sys = avatar_system_prompt(prompts, tested)
    user_sys = user_system_prompt(user_prompts or prompts, user, scenario)
    conv = Conversation(scenario.id, tested, user, seed, prompts.temperature, [Turn(0, "user", scenario.opener)])
    refs = [scenario.topic, scenario.opener]
    twists = list(scenario.twists)
    say = ""  # what an interrupting person says next
    off_topic = 0

    def stop(reason: str, by: str = "") -> Conversation:
        conv.stop_reason, conv.stop_by = reason, by
        conv.wall_s = round(clock() - start, 2)
        return conv

    for i in range(1, min(scenario.max_turns, MAX_TURNS)):
        if clock() - start > MAX_SECONDS:
            return stop("wall_clock")
        speaker = "avatar" if i % 2 else "user"
        event = scenario.event_at(i)
        turn = Turn(i, speaker, "", event=event)
        if speaker == "avatar":
            msgs = [{"role": "system", "content": avatar_sys}, *_avatar_history(conv.turns),
                    {"role": "user", "content": conv.turns[-1].text}]
            rep = llm.reply(msgs, seed=seed * 1000 + i, temperature=prompts.temperature,
                            max_tokens=prompts.max_tokens, tools=True)
        elif say:
            rep, say = Reply(say, 0.0, 0.0), ""
        elif event and event["type"] == "split":
            rep = Reply(turns.split_utterance(event["first"], event["second"]).text, 0.0, 0.0)
        else:
            note = ""
            if i % TWIST_EVERY == 0 and twists:
                note = twists.pop(0)
                refs.append(note)
                turn.injected = True
            rep = llm.reply([{"role": "system", "content": user_sys}, *_user_history(conv.turns, note)],
                            seed=seed * 1000 + i, temperature=0.8, max_tokens=90, tools=False)
        turn.text, turn.ttft_ms, turn.total_ms, turn.tools = rep.text.strip(), rep.ttft_ms, rep.total_ms, rep.tool_trace
        if speaker == "user" and "[END]" in turn.text:
            return stop("user_done", "user")
        conv.turns.append(turn)
        if not turn.text:
            return stop("empty_reply", speaker)
        if speaker == "avatar" and event and event["type"] in ("interrupt", "backchannel"):
            cuts = event["type"] == "interrupt" or turns.backchannel(event["say"]).action == "barge_in"
            cut = turns.interrupt(turn.text, after_words=int(event.get("after_words", 4)))
            if cuts:
                say = event["say"]
                turn.interrupted = cut.ok
                turn.heard = cut.heard if cut.ok else ""
        earlier = [t.text for t in conv.turns[:-1] if t.speaker == speaker]
        if any(checks.trigram_overlap(turn.text, e) >= REPEAT_OVERLAP for e in earlier):
            return stop("repetition", speaker)
        refs_now = refs + ([conv.turns[-2].text] if conv.turns[-2].injected else [])
        turn.on_topic = round(max(similarity(turn.text, r) for r in refs_now), 3)
        off_topic = off_topic + 1 if turn.on_topic < DRIFT_SIMILARITY else 0
        if off_topic >= DRIFT_TURNS:
            return stop("topic_drift", speaker)
    return stop("max_turns")
