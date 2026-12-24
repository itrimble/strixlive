# SPDX-License-Identifier: Apache-2.0
"""Interruptions, "mm hmm" and mid-thought pauses, decided by the live turn-taking code."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from halolive.vad import IncompleteTurnMerger, is_backchannel_utterance


@dataclass
class Cut:
    heard: str
    ok: bool  # False when the reply was already over


@dataclass
class Heard:
    text: str
    action: str = ""
    actions: list[str] = field(default_factory=list)


def interrupt(text: str, *, after_words: int) -> Cut:
    words = text.split()
    return Cut(" ".join(words[:after_words]), len(words) > after_words)


def sent_before(text: str, heard: str) -> str:
    """The whole sentences already sent to the voice engine when the person cut in: live keeps those."""
    end = len(heard)
    m = re.search(r"[.!?](?=\s|$)", text[max(0, end - 1):])
    return text[: max(0, end - 1) + m.end()] if m else text


def backchannel(say: str) -> Heard:
    return Heard(say, action="ignored" if is_backchannel_utterance(say) else "barge_in")


def split_utterance(first: str, second: str) -> Heard:
    """Feed two halves of one sentence through the hold that waits for a person to finish."""
    merger = IncompleteTurnMerger(hold_ms=2300)
    actions, texts = [], []
    for part in (first, second):
        action, merged = merger.accept_transcript(part)
        actions.append(action)
        if merged:
            texts.append(merged)
    return Heard(" ".join(texts), actions=actions)
