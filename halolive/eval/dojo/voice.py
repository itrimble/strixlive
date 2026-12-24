# SPDX-License-Identifier: Apache-2.0
"""Play finished practice conversations through the live engine and measure what a listener would hear.

This switches the live avatar, so it only runs with ``--allow-live-switch`` and always switches back.
"""

from __future__ import annotations

import json
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from halolive.eval.dojo import checks, safety

BLOCK_S = 0.4
RATE = 44100
FIRST_AUDIO_LIMIT_MS = 800
LATE_LIMIT_MS = 100
PAUSE_LIMIT_MS = 400  # shorter quiet stretches are ordinary pauses between sentences


class Engine:
    def __init__(self, url: str = "http://127.0.0.1:8791") -> None:
        self.url = url

    def health(self) -> dict[str, Any]:
        return json.load(urllib.request.urlopen(self.url + "/health", timeout=10))

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=60))

    def next_block(self) -> tuple[bool, np.ndarray]:
        from halolive.engine.interface import unpack_sal1

        flags, _rgb, pcm = unpack_sal1(urllib.request.urlopen(self.url + "/v1/live/next_chunk", timeout=20).read())
        return bool(flags & 1), np.frombuffer(pcm, "<i2")


def listen(engine: Any, text: str, *, clock: Callable[[], float] = time.monotonic,
           sleep: Callable[[float], None] = time.sleep, limit_s: float = 40.0) -> dict[str, Any]:
    """Speak one reply and take a block every 400 ms, as a browser does."""
    engine.post("/v1/live/barge_in", {})
    before = engine.health()["tts"].get("last_tts_total_ms")
    t0 = clock()
    engine.post("/v1/live/speak", {"text": text})
    blocks: list[tuple[bool, np.ndarray]] = []
    late: list[int] = []
    start: float | None = None
    tail = 0
    while clock() - t0 < limit_s:
        if start is not None:
            wait = start + (len(blocks) - 1) * BLOCK_S - clock()
            if wait > 0:
                sleep(wait)
        speech, pcm = engine.next_block()
        now = clock()
        if start is None:
            if not speech:
                continue
            start = now
        elif now > start + len(blocks) * BLOCK_S:
            late.append(round((now - start - len(blocks) * BLOCK_S) * 1000))
        blocks.append((speech, pcm))
        tail = 0 if speech else tail + 1
        if tail >= 4 and engine.health()["tts"].get("last_tts_total_ms") != before:
            break
    while blocks and not blocks[-1][0]:
        blocks.pop()
    audio = np.concatenate([p for _, p in blocks]) if blocks else np.zeros(0, dtype="<i2")
    return {
        "speak_to_audio_ms": round((start - t0) * 1000) if start is not None else None,
        "filler_blocks": sum(not s for s, _ in blocks),
        "late_ms": late,
        "long_pauses": [g for g in checks.silence_gaps(audio) if g[1] >= PAUSE_LIMIT_MS],
        "audio": audio,
    }


def hear_person(text: str) -> dict[str, Any]:
    """Speak the person's line with a stock voice and run live turn detection and tone analysis on it."""
    from halolive.engine.kokoro_voice import synthesize_pcm
    from halolive.engine.prosody import analyze_user_prosody
    from halolive.turn_detector import get_smart_turn_detector
    from halolive.vad import HaloVAD

    _, pcm = synthesize_pcm(text)
    raw = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
    vad, cuts = HaloVAD(), 0
    padded = raw + b"\x00" * 64000
    for pos in range(0, len(padded), 640):
        cuts += sum(kind == "utterance" for kind, _ in vad.push_pcm(padded[pos:pos + 640]))
    turn = get_smart_turn_detector().predict(np.asarray(pcm, dtype=np.float32))
    return {"utterances": cuts, "smart_turn_available": turn["available"], "smart_turn_complete": turn["complete"],
            "tone": analyze_user_prosody(np.asarray(pcm, dtype=np.float32)).get("tone")}


def run_sample(conversations: list[dict[str, Any]], out: Path, *, engine: Any, health: Callable[[], dict[str, Any]],
               person: Callable[[str], dict[str, Any]] = hear_person, **timing: Any) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    original = engine.health()["entity"]
    replies: list[dict[str, Any]] = []
    people: list[dict[str, Any]] = []
    try:
        for n, conv in enumerate(conversations, 1):
            safety.assert_no_live_call(health)
            engine.post("/v1/live/switch", {"entity": conv["tested"]})
            tts = engine.health().get("tts_backend")
            for t in conv["turns"]:
                if t["speaker"] == "user":
                    people.append({"scenario": conv["scenario"], "turn": t["index"], **person(t["text"])})
                    continue
                if not t["text"].strip():
                    continue
                safety.wait_until_cool()
                safety.assert_no_live_call(health)
                got = listen(engine, t["text"], **timing)
                audio = got.pop("audio")
                with wave.open(str(out / f"{n:02d}-{conv['scenario']}-{conv['tested']}-{t['index']:02d}.wav"), "wb") as w:
                    w.setparams((1, 2, RATE, 0, "NONE", ""))
                    w.writeframes(audio.tobytes())
                heard = got["speak_to_audio_ms"]
                replies.append({"scenario": conv["scenario"], "avatar": conv["tested"], "turn": t["index"], "tts": tts, **got,
                                "first_audio_ms": round(heard + t["ttft_ms"]) if heard is not None else None})
    finally:
        engine.post("/v1/live/barge_in", {})
        engine.post("/v1/live/switch", {"entity": original})
    return {"replies": replies, "people": people, "restored": engine.health()["entity"] == original, **summarize(replies, people)}


def summarize(replies: list[dict[str, Any]], people: list[dict[str, Any]]) -> dict[str, str]:
    timed = [r["first_audio_ms"] for r in replies if r["first_audio_ms"] is not None]
    fast = sum(ms < FIRST_AUDIO_LIMIT_MS for ms in timed)
    stalled = sum(bool(r["filler_blocks"]) for r in replies)
    late = sum(any(ms >= LATE_LIMIT_MS for ms in r["late_ms"]) for r in replies)
    paused = sum(bool(r["long_pauses"]) for r in replies)
    smart = [p for p in people if p["smart_turn_available"]]
    whole = sum(p["utterances"] == 1 for p in people)
    return {
        "first_audio": f"{fast} of {len(replies)} replies, median {round(float(np.median(timed)))} ms" if timed else "no audio heard",
        "gaps": f"{stalled} of {len(replies)} replies stalled; {late} had audio {LATE_LIMIT_MS} ms or more late; "
        f"{paused} had a pause of {PAUSE_LIMIT_MS} ms or more, which can be normal between sentences",
        "smart_turn": (f"judged {sum(p['smart_turn_complete'] for p in smart)} of {len(smart)} lines finished; " if smart else "Smart Turn unavailable; ")
        + f"voice detection heard {whole} of {len(people)} lines as one piece",
    }
