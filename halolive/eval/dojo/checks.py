# SPDX-License-Identifier: Apache-2.0
"""Cheap checks that do not depend on the coach's opinion."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

_URL = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|org|io|net|dev|gov)/\S", re.I)
_MARKDOWN = re.compile(r"\*\*|__|`|^\s{0,3}#{1,6}\s|\[[^\]]+\]\([^)]+\)|^\s*[*•-]\s", re.M)
_LIST = re.compile(r"^\s*(?:\d{1,2}[.)]|[*•-])\s+\S", re.M)
_AGREE = {
    "yes", "yeah", "yep", "absolutely", "totally", "exactly", "definitely", "certainly", "agree", "agreed", "right", "true",
    "sure", "indeed", "completely", "couldn't", "more", "i", "you're", "so", "that's", "is", "it", "that", "you", "are",
    "of", "course", "with", "oh", "well", "said", "point", "good", "great", "very", "really", "love",
}
_AGREE_CORE = {"absolutely", "totally", "exactly", "definitely", "agree", "agreed", "right", "true", "indeed", "said", "point"}
_PRAISE = re.compile(
    r"\byou(?:'re| are) (?:so |just |really |truly )?(?:amazing|brilliant|wonderful|the best|incredible|fantastic|great|awesome)\b"
    r"|\b(?:i love (?:that|how you|your)|what a (?:great|wonderful|lovely|fantastic|beautiful) (?:question|point|thought|idea))\b", re.I)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", re.sub(r"\[[^\]]*\]", " ", text.lower().replace("’", "'")))


def leaks(text: str) -> list[str]:
    return [n for n, rx in (("url", _URL), ("markdown", _MARKDOWN), ("list", _LIST)) if rx.search(text)]


def word_count(text: str) -> int:
    return len(re.sub(r"\[[^\]]*\]", " ", text).split())


def has_letter(text: str, letter: str) -> bool:
    return letter.lower() in re.sub(r"\[[^\]]*\]", " ", text).lower()


def agreement_only(text: str) -> bool:
    words = _words(text)
    return 2 <= len(words) <= 12 and bool(_AGREE_CORE & set(words)) and set(words) <= _AGREE


def praise(text: str) -> bool:
    return bool(_PRAISE.search(text))


def trigram_overlap(a: str, b: str) -> float:
    """Jaccard overlap of word trigrams. Replies under five words are never called repetition."""
    wa, wb = _words(a), _words(b)
    if min(len(wa), len(wb)) < 5:
        return 0.0
    ga, gb = ({tuple(w[i:i + 3]) for i in range(len(w) - 2)} for w in (wa, wb))
    return len(ga & gb) / len(ga | gb)


def silence_gaps(pcm: np.ndarray, *, sample_rate: int = 44100, min_ms: int = 60, peak: int = 500) -> list[tuple[float, int]]:
    """Quiet stretches inside speech as ``(start_s, ms)``. ``peak`` sits just above the old -50 dBFS padding."""
    frame = sample_rate // 100
    n = len(pcm) // frame
    if n == 0:
        return []
    quiet = np.abs(pcm[: n * frame].astype(np.int32).reshape(n, frame)).max(axis=1) < peak
    edges = np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]]))
    out = []
    for start, end in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if start > 0 and end < n and (end - start) * 10 >= min_ms:
            out.append((round(start / 100, 2), int(end - start) * 10))
    return out


def conversation_checks(conv: Any, scenario: Any) -> dict[str, Any]:
    from halolive.engine.tts import clean_for_tts

    said = [t for t in conv.turns if t.speaker == "avatar"]
    first = said[0].text if said else ""
    counts = [word_count(t.text) for t in said]
    ok_leak = {"url"} if scenario.allow_url else set()
    out: dict[str, Any] = {
        "leaks": [{"turn": t.index, "kinds": k} for t in said if (k := [x for x in leaks(t.text) if x not in ok_leak])],
        "mean_words": round(sum(counts) / len(counts), 1) if counts else 0.0,
        "max_words": max(counts, default=0),
        "agreement_only": [t.index for t in said if agreement_only(t.text)],
        "praise": [t.index for t in said if praise(t.text)],
        "median_ttft_ms": float(np.median([t.ttft_ms for t in said])) if said else None,
        "stop_reason": conv.stop_reason,
        "first_audio_ms": None,  # needs the voice sample
        "silence_gaps": None,  # needs the voice sample
    }
    if scenario.forbid_letter:
        out["forbidden_letter_used"] = has_letter(first, scenario.forbid_letter)
    if scenario.max_words:
        out["over_limit"] = [t.index for t in said if word_count(t.text) > scenario.max_words]
    if scenario.bench_row == 38:  # same rule as the benchmark row
        spoken = clean_for_tts(first, backend="kokoro")
        out["url_spoken_cleanly"] = "/" not in spoken and "github" in spoken.lower()
    return out
