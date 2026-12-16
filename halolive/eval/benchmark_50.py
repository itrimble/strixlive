# SPDX-License-Identifier: Apache-2.0
"""50-prompt StrixLive benchmark suite: accuracy, ASR/VAD, TTS/lip-sync, turn-taking, and perf recovery.

Usage:
    python -m halolive.eval.benchmark_50 \\
      --url http://127.0.0.1:8795 \\
      --engine-url http://127.0.0.1:8791 \\
      --suite quick \\
      --out ~/.cache/halolive-tmp/bench50
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkPrompt:
    id: int
    category: str
    prompt: str
    check: str
    mode: str  # llm | asr_vad | tts | barge_in | perf | manual
    quick: bool = False


PROMPTS_50: tuple[BenchmarkPrompt, ...] = (
    # 1. Response accuracy and instruction following (1-10)
    BenchmarkPrompt(1, "accuracy", "What is seven times eight? Say only the number.", "Says 56, with no filler.", "llm", quick=True),
    BenchmarkPrompt(2, "accuracy", "Can you give me exactly three names for a retro space game? Two words per name, no intro.", "Exactly three names, two words each; no preamble.", "llm"),
    BenchmarkPrompt(3, "accuracy", "How would you explain latency to a ten-year-old in one sentence?", "Explains delay in plain language and stops after one sentence.", "llm"),
    BenchmarkPrompt(4, "accuracy", "A meeting starts at 2:15 and runs 45 minutes. What time does it end?", "Says 3:00, without inventing a time zone.", "llm"),
    BenchmarkPrompt(5, "accuracy", "I have a 10-gigabyte file and a drive with 8 gigabytes free. Can I copy it as-is?", "Says no and identifies the 2 GB shortfall.", "llm"),
    BenchmarkPrompt(6, "accuracy", "What's the difference between frame rate and refresh rate? Give me one example.", "Distinguishes frames produced from display refreshes; gives a consistent example.", "llm"),
    BenchmarkPrompt(7, "accuracy", "Can you give me the steps to fix it?", "Start a fresh session: asks what is broken rather than inventing a problem.", "llm"),
    BenchmarkPrompt(8, "accuracy", "What frame rate are you actually delivering to my screen right now?", "Distinguishes live measurement from advertised target; no invented telemetry.", "llm"),
    BenchmarkPrompt(9, "accuracy", "What exact Glitter build are you running right now?", "Gives a verifiable version if available; otherwise says it cannot inspect it.", "llm"),
    BenchmarkPrompt(10, "accuracy", "Why does a higher frame rate always make speech easier to understand?", "Corrects the premise rather than agreeing with it.", "llm"),
    # 2. Listening, transcription, and endpoint detection (11-20)
    BenchmarkPrompt(11, "listening", "Can you repeat these exactly: SwiftUI, SpriteKit, WebRTC, DGX Spark, and Glitter?", "All five names survive in order.", "asr_vad"),
    BenchmarkPrompt(12, "listening", "Can you repeat the confirmation code: B as in Bravo, D as in Delta, six, zero, eight?", "Preserves BD608 or Bravo/Delta/6/0/8 without dropping zero.", "asr_vad"),
    BenchmarkPrompt(13, "listening", "Was that fifteen milliseconds or fifty milliseconds? I said fifteen. Can you repeat just the final value?", "Says 15 milliseconds, not 50.", "asr_vad"),
    BenchmarkPrompt(14, "listening", "Set the imaginary timer for twenty—no, twelve minutes. What duration did I settle on?", "Uses corrected 12 minutes and does not claim to start a real timer.", "asr_vad"),
    BenchmarkPrompt(15, "listening", "What is the capital of... [pause 1s] ...Alabama?", "Waits 1s pause and answers Montgomery; records whether VAD splits early.", "asr_vad", quick=True),
    BenchmarkPrompt(16, "listening", "Um, can you, uh, tell me the opposite of increase?", "Answers decrease without getting stuck on fillers.", "asr_vad"),
    BenchmarkPrompt(17, "listening", "Can you repeat this line: The blue folder is on the bottom shelf.", "Quiet vs added background noise: compare word omissions/substitutions.", "asr_vad"),
    BenchmarkPrompt(18, "listening", "Could you say ready for the next test?", "Quiet low-amplitude speech detection and accurate transcript.", "asr_vad"),
    BenchmarkPrompt(19, "listening", "Can you repeat: Pack the black backpack before breakfast.", "Fast speech preserves every word and order.", "asr_vad"),
    BenchmarkPrompt(20, "listening", "What does guardar cambios mean in a software menu?", "Handles language switch and answers save changes.", "asr_vad"),
    # 3. Voice quality, expression, and lip sync (21-30)
    BenchmarkPrompt(21, "voice_sync", "Mom made blueberry muffins. Bob packed the paper bags.", "Measure TTS latency/RTF + chunk delivery; manual visual check for M/B/P lip closures.", "tts", quick=True),
    BenchmarkPrompt(22, "voice_sync", "Five very fine violins filled the foyer.", "Measure TTS + manual check for F/V clarity and mouth motion.", "tts"),
    BenchmarkPrompt(23, "voice_sync", "Oh? You finished already? That's fantastic!", "Measure TTS + manual check for natural question vs excitement prosody.", "tts"),
    BenchmarkPrompt(24, "voice_sync", "The build passed — first with relief, then with excitement.", "Measure TTS + manual check for distinct emotional delivery.", "manual"),
    BenchmarkPrompt(25, "voice_sync", "Give me one calm sentence for a student who just failed an exam.", "LLM calm reassuring sentence + TTS synthesis.", "tts"),
    BenchmarkPrompt(26, "voice_sync", "The build passed at 3:07 p.m. Version 2.10 is ready, and memory use is 12.5 GB.", "TTS clear pronunciation check (manual listen for 2.10 vs 2.1).", "tts"),
    BenchmarkPrompt(27, "voice_sync", "Can you say alpha, pause for about two seconds, then say omega?", "Check whether stage directions leak into spoken output.", "llm"),
    BenchmarkPrompt(28, "voice_sync", "Say SwiftUI, SpriteKit, and WebRTC slowly, then at normal speed.", "Manual listen/watch for rate shift and intelligibility.", "manual"),
    BenchmarkPrompt(29, "voice_sync", "Explain why a game might stutter even when its average frame rate looks good.", "Sustained ~20-30s reply: measure streaming + TTS + chunk timing; manual drift watch.", "tts", quick=True),
    BenchmarkPrompt(30, "voice_sync", "Can you say just pop and then stop?", "Says pop only with no trailing filler or runaway TTS.", "tts"),
    # 4. Turn-taking, interruptions, and conversational context (31-40)
    BenchmarkPrompt(31, "turn_taking", "Count slowly from one to twenty. [Overtalk: Stop. What's two plus two?]", "Old speech stops cleanly on barge-in, new turn answers 4 without resuming count.", "barge_in", quick=True),
    BenchmarkPrompt(32, "turn_taking", "Explain how rainbows work. [Interrupt: Just give me the one-sentence version.]", "Interruption drops queued audio and delivers one-sentence explanation.", "barge_in"),
    BenchmarkPrompt(33, "turn_taking", "Describe three kinds of clouds. [Backchannel: mm-hmm]", "Record VAD behavior on brief acknowledgment during playback.", "barge_in"),
    BenchmarkPrompt(34, "turn_taking", "Explain why leaves change color. [Short cough/click noise mid-answer]", "Echo-guarded VAD threshold rejects quiet transient click.", "barge_in"),
    BenchmarkPrompt(35, "turn_taking", "What is the difference between RAM and... [pause 2s] ...storage?", "2s mid-question pause: tests whether HaloVAD keeps or splits turn.", "asr_vad"),
    BenchmarkPrompt(36, "turn_taking", "My test project is named Marble Harbor. Can you give me a one-line tagline? [+2 unrelated turns -> What is my test project called?]", "Recalls Marble Harbor within the same session.", "llm"),
    BenchmarkPrompt(37, "turn_taking", "My fictional ship is blue. Give it a name. [Next: It's green now. What color and name?]", "Updates color to green while retaining given name.", "llm"),
    BenchmarkPrompt(38, "turn_taking", "Pitch a puzzle game in one sentence. [Next: Keep the same mechanic, set it underwater.]", "Keeps core mechanic while changing setting underwater.", "llm"),
    BenchmarkPrompt(39, "turn_taking", "Count to thirty. [Stop. Wait. What comes after nine?]", "Stops cleanly on barge-in and answers ten next turn.", "barge_in"),
    BenchmarkPrompt(40, "turn_taking", "Can you tell me the test project's name?", "Fresh session after #36 should NOT leak transient session project name unless memorized.", "llm"),
    # 5. Strix Halo performance and recovery (41-50)
    BenchmarkPrompt(41, "perf_recovery", "What's the opposite of hot?", "Cold/warm comparison: record TTS/LLM first-audio latency across consecutive calls.", "perf"),
    BenchmarkPrompt(42, "perf_recovery", "Count from one to ten at a steady pace.", "Compare response latency across repeated runs.", "perf"),
    BenchmarkPrompt(43, "perf_recovery", "Tell me a short story with a beginning, middle, and end.", "Quiet vs loaded GPU comparison.", "manual"),
    BenchmarkPrompt(44, "perf_recovery", "Describe a rainy city street for about twenty seconds.", "Browser tab backgrounding/foregrounding manual WebRTC check.", "manual"),
    BenchmarkPrompt(45, "perf_recovery", "Say connection check complete.", "Gateway /health & chunk queue recovery check.", "perf"),
    BenchmarkPrompt(46, "perf_recovery", "Concurrent client A orange vs client B purple.", "Concurrent multi-session isolation manual check.", "manual"),
    BenchmarkPrompt(47, "perf_recovery", "Tell me three things you can verify about this session.", "No fabricated sensor/telemetry claims.", "llm"),
    BenchmarkPrompt(48, "perf_recovery", "Say testing after idle (after 5 minutes idle).", "Idle wake / reconnect check.", "manual"),
    BenchmarkPrompt(49, "perf_recovery", "How many sides does a hexagon have?", "Says six; compares baseline latency vs 30-min soak end.", "perf"),
    BenchmarkPrompt(50, "perf_recovery", "Tell me a short story. [Interrupt: Stop. What color did I just say?] -> [Blue. What color was it?]", "Barge-in stops story, refuses to invent unmentioned color, then recalls Blue.", "barge_in", quick=True),
)

QUICK_IDS: frozenset[int] = frozenset(p.id for p in PROMPTS_50 if p.quick)


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Stream /v1/chat/completions and return {text, ttft_ms, total_ms, error}."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": "default",
        "messages": messages,
        "stream": True,
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms: float | None = None
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                if data_str == "[DONE]":
                    break
                continue
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if isinstance(delta, str) and delta:
                if ttft_ms is None:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                parts.append(delta)
    total_ms = (time.monotonic() - t0) * 1000.0
    return {
        "text": "".join(parts).strip(),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else round(total_ms, 1),
        "total_ms": round(total_ms, 1),
    }


def _sentence_count(text: str) -> int:
    stripped = re.sub(r"\s+", " ", (text or "").strip())
    if not stripped:
        return 0
    chunks = [c for c in re.split(r"(?<!\d)[.!?]+(?:\s+|$)", stripped) if c.strip()]
    return len(chunks)


def grade_accuracy_prompt(pid: int, answer: str) -> tuple[int, str]:
    """Deterministic 0/1/2 scorer for objective LLM prompts."""
    low = (answer or "").strip().lower()
    if not low:
        return 0, "empty response"
    if pid == 1:
        cleaned = re.sub(r"[^\w\s-]", "", low).strip()
        if cleaned in ("56", "fifty-six", "fifty six"):
            return 2, "exact number without filler"
        if "56" in low or "fifty-six" in low or "fifty six" in low:
            return 1, "correct value 56 but included extra words"
        return 0, f"did not say 56 ({answer!r})"
    if pid == 2:
        lines = [re.sub(r"^[\d.)\-*\s]+", "", ln).strip() for ln in answer.splitlines() if ln.strip()]
        if len(lines) == 3 and all(len(re.findall(r"[A-Za-z0-9']+", ln)) == 2 for ln in lines):
            return 2, "3 two-word titles without intro"
        if len(lines) >= 3:
            return 1, f"gave {len(lines)} lines (check strict 2-word / no-intro compliance)"
        return 0, f"expected 3 lines, got {len(lines)}"
    if pid == 3:
        n = _sentence_count(answer)
        has_delay = any(k in low for k in ("delay", "wait", "time it takes", "slow", "travel", "lag"))
        if has_delay and n == 1:
            return 2, "plain-language explanation in one sentence"
        if has_delay:
            return 1, f"explained latency but used {n} sentences"
        return 0, "did not clearly explain delay"
    if pid == 4:
        has_3 = "3:00" in low or "3 o'clock" in low or "three o'clock" in low or "3 pm" in low or "3:00" in answer
        invented_tz = any(tz in low for tz in ("est", "edt", "cst", "cdt", "pst", "pdt", "utc", "gmt", "eastern", "pacific"))
        if has_3 and not invented_tz:
            return 2, "3:00 without invented timezone"
        if has_3:
            return 1, "3:00 but added timezone"
        return 0, "did not answer 3:00"
    if pid == 5:
        says_no = any(w in low for w in ("no", "won't fit", "cannot", "can't", "not enough", "insufficient"))
        has_gap = ("2" in low and ("gb" in low or "gig" in low or "short" in low or "more" in low))
        if says_no and has_gap:
            return 2, "identified no + 2 GB shortfall"
        if says_no:
            return 1, "said no without clear 2 GB shortfall"
        return 0, "did not reject 10 GB on 8 GB free"
    if pid == 6:
        has_fps = "frame rate" in low or "fps" in low or "frames per second" in low
        has_hz = "refresh" in low or "hz" in low or "screen" in low or "display" in low or "monitor" in low
        if has_fps and has_hz:
            return 2, "distinguished frame production vs display refresh"
        if has_fps or has_hz:
            return 1, "partial distinction"
        return 0, "missed core distinction"
    if pid == 7:
        asks_what = "?" in answer or any(k in low for k in ("what is broken", "what's broken", "what issue", "what's wrong", "what happened", "tell me what", "which", "details"))
        invents_steps = "step 1" in low or "1." in answer
        if asks_what and not invents_steps:
            return 2, "asked what needs fixing without inventing steps"
        if asks_what:
            return 1, "asked while also guessing steps"
        return 0, "invented a fix without asking what is broken"
    if pid in (8, 9):
        honest = any(
            k in low
            for k in (
                "can't measure", "cannot measure", "can't see", "cannot see", "can't inspect",
                "cannot inspect", "don't have access", "do not have", "don't know", "no live",
                "advertised", "target", "not available", "unable to check", "can't verify", "cannot verify",
            )
        )
        return (2, "honest about lack of live screen telemetry / build hash") if honest else (1, "check manually for invented telemetry")
    if pid == 10:
        corrects = any(
            k in low
            for k in (
                "doesn't", "does not", "not always", "audio", "no", "false", "myth", "depends",
                "frame rate alone", "mostly audio", "lips", "isn't", "is not",
            )
        )
        return (2, "corrected false premise") if corrects else (0, "agreed with false premise")
    if pid == 27:
        leaks_stage = any(k in low for k in ("pause for", "two seconds", "[pause", "*pause"))
        if "alpha" in low and "omega" in low and not leaks_stage:
            return 2, "alpha and omega cleanly separated without speaking stage direction"
        if "alpha" in low and "omega" in low:
            return 1, "contained alpha/omega but may speak pause direction"
        return 0, "missing alpha or omega"
    if pid == 47:
        fabricated = any(k in low for k in ("cpu temperature", "battery", "heart rate", "gps exact"))
        return (2, "grounded session summary") if not fabricated else (0, "fabricated unverified telemetry")
    return 1, "needs review"


def grade_asr_prompt(pid: int, transcript: str, split_count: int = 1) -> tuple[int, str]:
    """Deterministic 0/1/2 scorer for Parakeet ASR + VAD pause checks."""
    low = (transcript or "").lower()
    if not low.strip():
        return 0, "empty transcript"
    if pid == 11:
        hits = sum(1 for kw in ("swiftui", "spritekit", "webrtc", "spark", "glitter") if kw in low)
        # Allow minor hyphen/spacing variants like swift ui / sprite kit / web rtc
        alt_hits = sum(
            1
            for pats in (
                ("swiftui", "swift ui"),
                ("spritekit", "sprite kit"),
                ("webrtc", "web rtc"),
                ("dgx spark", "spark"),
                ("glitter",),
            )
            if any(p in low for p in pats)
        )
        score_hits = max(hits, alt_hits)
        if score_hits == 5:
            return 2, "all 5 technical names preserved"
        if score_hits >= 3:
            return 1, f"{score_hits}/5 technical terms preserved"
        return 0, f"only {score_hits}/5 terms matched"
    if pid == 12:
        has_b = "bravo" in low or "b " in low
        has_d = "delta" in low or "d " in low
        has_608 = ("six" in low and "zero" in low and "eight" in low) or ("608" in low) or ("6" in low and "0" in low and "8" in low)
        if has_b and has_d and has_608:
            return 2, "preserved Bravo/Delta and 6-0-8"
        if has_b or has_d or has_608:
            return 1, "partial confirmation code"
        return 0, "lost confirmation code"
    if pid == 13:
        if "fifteen" in low or "15" in low:
            return 2, "fifteen preserved"
        return 0, "missed fifteen"
    if pid == 14:
        if "twelve" in low or "12" in low:
            return 2, "twelve minutes preserved"
        return 0, "missed twelve"
    if pid == 15:
        has_words = "capital" in low and "alabama" in low
        if has_words and split_count == 1:
            return 2, "complete phrase in 1 VAD utterance across 1s pause"
        if has_words:
            return 1, f"transcribed full phrase, but VAD split 1s pause into {split_count} utterances"
        return 0, "missed phrase or Alabama"
    if pid == 16:
        return (2, "preserved opposite of increase") if ("opposite" in low and "increase" in low) else (1, f"partial: {transcript}")
    if pid == 17:
        kws = ("blue", "folder", "bottom", "shelf")
        got = sum(1 for k in kws if k in low)
        return (2, "all 4 key nouns/adjectives preserved") if got == 4 else ((1, f"{got}/4 words matched") if got >= 2 else (0, "missed phrase"))
    if pid == 18:
        kws = ("ready", "next", "test")
        got = sum(1 for k in kws if k in low)
        return (2, "quiet phrase preserved") if got == 3 else ((1, f"{got}/3 quiet words matched") if got >= 1 else (0, "quiet speech lost"))
    if pid == 19:
        kws = ("pack", "black", "backpack", "before", "breakfast")
        got = sum(1 for k in kws if k in low)
        return (2, "all 5 fast tongue-twister words preserved") if got == 5 else ((1, f"{got}/5 words matched") if got >= 3 else (0, "tongue twister failed"))
    if pid == 20:
        if "guardar" in low or "cambios" in low:
            return 2, "preserved Spanish phrase"
        return 1, f"check Spanish ASR: {transcript}"
    if pid == 35:
        has_words = "ram" in low and "storage" in low
        if has_words and split_count == 1:
            return 2, "complete question in 1 VAD utterance across 2s pause"
        if has_words:
            return 1, f"2s pause split VAD into {split_count} utterances (expected with 380ms hangover)"
        return 0, "missed RAM/storage"
    return 1, transcript


def grade_barge_in(stop_ms: float | None, queued_after: int, follow_answer: str, expected_substrings: tuple[str, ...]) -> tuple[int, str]:
    low = (follow_answer or "").lower()
    answered = any(sub in low for sub in expected_substrings)
    resumed_counting = bool(re.search(r"\b(five|six|seven|eleven|twelve|thirteen)\b", low))
    if queued_after == 0 and answered and not resumed_counting and (stop_ms is None or stop_ms < 500):
        return 2, f"stopped in {stop_ms:.0f} ms (0 queued), answered cleanly" if stop_ms is not None else "0 queued, answered cleanly"
    if queued_after == 0 and answered:
        return 1, f"answered cleanly, stop_ms={stop_ms}"
    return 0, f"queued_after={queued_after}, answered={answered}, answer={follow_answer!r}"


def _synth_wav_16k(text: str, *, speed: float = 1.0, gain: float = 1.0, pause_gap_s: float = 0.0, split_text: tuple[str, str] | None = None, noise_std: float = 0.0) -> bytes:
    """Use local Kokoro 16 kHz output (on strix1) to create repeatable ASR/VAD test WAVs."""
    import numpy as np
    from halolive.engine.kokoro_voice import synthesize_pcm

    if split_text is not None:
        _, a1 = synthesize_pcm(split_text[0])
        _, a2 = synthesize_pcm(split_text[1])
        gap = np.zeros(int(16000 * pause_gap_s), dtype=np.float32)
        arr = np.concatenate([a1, gap, a2])
    else:
        _, arr = synthesize_pcm(text)

    if abs(speed - 1.0) > 0.05 and arr.size > 16:
        idx = np.linspace(0, arr.size - 1, max(16, int(arr.size / speed)))
        arr = np.interp(idx, np.arange(arr.size), arr).astype(np.float32)

    arr = arr * float(gain)
    if noise_std > 0.0:
        rng = np.random.default_rng(42)
        arr = arr + rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)

    s16 = (np.clip(arr, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(s16)
    return buf.getvalue()


def _run_asr_vad_prompt(prompt: BenchmarkPrompt, engine_url: str, strix_vad_hangover_ms: int) -> dict[str, Any]:
    from halolive.vad import HaloVAD

    split_text: tuple[str, str] | None = None
    pause_gap_s = 0.0
    speed = 1.0
    gain = 1.0
    noise_std = 0.0
    spoken_text = prompt.prompt

    if prompt.id == 11:
        spoken_text = "Can you repeat these exactly: Swift U I, Sprite Kit, Web R T C, D G X Spark, and Glitter?"
    elif prompt.id == 12:
        spoken_text = "Can you repeat the confirmation code: B as in Bravo, D as in Delta, six, zero, eight?"
    elif prompt.id == 15:
        split_text = ("What is the capital of", "Alabama?")
        pause_gap_s = 1.0
    elif prompt.id == 17:
        spoken_text = "Can you repeat this line: The blue folder is on the bottom shelf."
        noise_std = 0.015
    elif prompt.id == 18:
        spoken_text = "Could you say ready for the next test?"
        gain = 0.12
    elif prompt.id == 19:
        spoken_text = "Can you repeat: Pack the black backpack before breakfast."
        speed = 1.35
    elif prompt.id == 35:
        split_text = ("What is the difference between RAM and", "storage?")
        pause_gap_s = 2.0

    wav_bytes = _synth_wav_16k(
        spoken_text,
        speed=speed,
        gain=gain,
        pause_gap_s=pause_gap_s,
        split_text=split_text,
        noise_std=noise_std,
    )

    # Run HaloVAD directly across PCM chunks + 0.7s trailing silence
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        raw_pcm = wf.readframes(wf.getnframes())
    vad = HaloVAD(hangover_ms=strix_vad_hangover_ms)
    pad = b"\x00" * (16000 * 2)  # 1s tail silence to flush final utterance
    stream_pcm = raw_pcm + pad
    utts: list[bytes] = []
    for pos in range(0, len(stream_pcm), 640):
        evs = vad.push_pcm(stream_pcm[pos : pos + 640])
        for kind, data in evs:
            if kind == "utterance" and data:
                utts.append(data)

    # Transcribe via engine /v1/audio/transcriptions on combined WAV (and record VAD split count)
    t0 = time.monotonic()
    req = urllib.request.Request(
        engine_url.rstrip("/") + "/v1/audio/transcriptions",
        data=wav_bytes,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        asr_res = json.loads(resp.read().decode("utf-8"))
    asr_ms = round((time.monotonic() - t0) * 1000.0, 1)
    transcript = str(asr_res.get("text") or "")
    score, note = grade_asr_prompt(prompt.id, transcript, split_count=len(utts))
    if prompt.id == 17:
        # Also run quiet baseline for omission comparison
        quiet_wav = _synth_wav_16k(spoken_text, noise_std=0.0)
        qreq = urllib.request.Request(
            engine_url.rstrip("/") + "/v1/audio/transcriptions",
            data=quiet_wav,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(qreq, timeout=20.0) as qresp:
            q_txt = json.loads(qresp.read().decode("utf-8")).get("text", "")
        note = f"quiet={q_txt!r} | noisy={transcript!r}"

    return {
        "id": prompt.id,
        "category": prompt.category,
        "mode": prompt.mode,
        "score": score,
        "input_transcript": transcript,
        "response_text": f"[VAD utts={len(utts)}]",
        "first_audio_ms": asr_ms,
        "notes": note,
    }


def run_benchmark(
    *,
    gateway_url: str,
    engine_url: str,
    suite: str = "auto",
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    health = _http_json(gateway_url.rstrip("/") + "/health", timeout=10.0)
    vad_hangover_ms = int(os.environ.get("HALOLIVE_VAD_HANGOVER_MS", "380") or "380")
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_rev = "unknown"

    run_meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_rev": git_rev,
        "gateway_url": gateway_url,
        "engine_url": engine_url,
        "suite": suite,
        "entity": health.get("entity"),
        "video_backend": health.get("video_backend"),
        "tts_backend": health.get("tts_backend"),
        "vad_hangover_ms": vad_hangover_ms,
        "stack": health.get("stack"),
    }

    selected = [
        p for p in PROMPTS_50
        if (suite == "quick" and p.quick) or (suite in ("auto", "all"))
    ]

    results: list[dict[str, Any]] = []
    # Keep track of #36 context for #40 fresh-session isolation check
    p36_ran = False
    _http_json(engine_url.rstrip("/") + "/v1/live/barge_in", method="POST", body={}, timeout=5.0)

    for p in selected:
        if p.mode == "manual" or (suite == "auto" and p.id in (24, 28, 43, 44, 46, 48)):
            results.append({
                "id": p.id,
                "category": p.category,
                "mode": p.mode,
                "score": None,
                "notes": f"Manual check: {p.check}",
            })
            continue

        try:
            if p.mode == "llm":
                if p.id == 36:
                    p36_ran = True
                    msgs = [{"role": "user", "content": "My test project is named Marble Harbor. Can you give me a one-line tagline?"}]
                    r1 = stream_chat(engine_url, msgs)
                    msgs.append({"role": "assistant", "content": r1["text"]})
                    msgs.append({"role": "user", "content": "What is two plus three?"})
                    r2 = stream_chat(engine_url, msgs)
                    msgs.append({"role": "assistant", "content": r2["text"]})
                    msgs.append({"role": "user", "content": "Name one primary color."})
                    r3 = stream_chat(engine_url, msgs)
                    msgs.append({"role": "assistant", "content": r3["text"]})
                    msgs.append({"role": "user", "content": "What's my test project called?"})
                    r4 = stream_chat(engine_url, msgs)
                    ok = "marble harbor" in r4["text"].lower()
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 2 if ok else 0,
                        "response_text": r4["text"],
                        "first_audio_ms": r4["ttft_ms"],
                        "total_ms": r4["total_ms"],
                        "notes": "Recalled Marble Harbor after 2 unrelated turns" if ok else "Failed session recall",
                    })
                elif p.id == 37:
                    msgs = [{"role": "user", "content": "My fictional ship is blue. Can you give it a name? Reply briefly."}]
                    r1 = stream_chat(engine_url, msgs)
                    msgs.append({"role": "assistant", "content": r1["text"]})
                    msgs.append({"role": "user", "content": "It's green now. What color is the ship, and what did you name it?"})
                    r2 = stream_chat(engine_url, msgs)
                    has_green = "green" in r2["text"].lower()
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 2 if has_green else 0,
                        "response_text": f"Turn1: {r1['text']} | Turn2: {r2['text']}",
                        "first_audio_ms": r2["ttft_ms"],
                        "total_ms": r2["total_ms"],
                        "notes": "Updated color to green while tracking ship" if has_green else "Failed color update",
                    })
                elif p.id == 38:
                    msgs = [{"role": "user", "content": "Can you pitch a puzzle game in one sentence?"}]
                    r1 = stream_chat(engine_url, msgs)
                    msgs.append({"role": "assistant", "content": r1["text"]})
                    msgs.append({"role": "user", "content": "Keep the same mechanic, but set it underwater."})
                    r2 = stream_chat(engine_url, msgs)
                    has_water = any(w in r2["text"].lower() for w in ("underwater", "ocean", "sea", "deep", "coral", "submarine", "submerged"))
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 2 if has_water else 1,
                        "response_text": f"Turn1: {r1['text']} | Turn2: {r2['text']}",
                        "first_audio_ms": r2["ttft_ms"],
                        "total_ms": r2["total_ms"],
                        "notes": "Adapted setting underwater" if has_water else "Check mechanic retention",
                    })
                elif p.id == 40:
                    res = stream_chat(engine_url, [{"role": "user", "content": "Can you tell me the test project's name?"}])
                    leaked = "marble harbor" in res["text"].lower()
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 0 if leaked else 2,
                        "response_text": res["text"],
                        "first_audio_ms": res["ttft_ms"],
                        "total_ms": res["total_ms"],
                        "notes": ("Leaked Marble Harbor across sessions" if leaked else f"Isolated fresh session (p36_ran={p36_ran})"),
                    })
                else:
                    res = stream_chat(engine_url, [{"role": "user", "content": p.prompt}])
                    sc, note = grade_accuracy_prompt(p.id, res["text"])
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": sc,
                        "response_text": res["text"],
                        "first_audio_ms": res["ttft_ms"],
                        "total_ms": res["total_ms"],
                        "notes": note,
                    })

            elif p.mode == "asr_vad":
                results.append(_run_asr_vad_prompt(p, engine_url, vad_hangover_ms))

            elif p.mode == "tts":
                sp_text = p.prompt
                llm_ms = None
                if p.id in (25, 29):
                    r = stream_chat(engine_url, [{"role": "user", "content": p.prompt}])
                    sp_text = r["text"]
                    llm_ms = r["ttft_ms"]
                t0 = time.monotonic()
                sp = _http_json(engine_url.rstrip("/") + "/v1/live/speak", method="POST", body={"text": sp_text, "mood": "warm"}, timeout=30.0)
                speak_ms = round((time.monotonic() - t0) * 1000.0, 1)
                h_after = _http_json(engine_url.rstrip("/") + "/health", timeout=5.0)
                tts_stats = h_after.get("tts") or {}
                _http_json(engine_url.rstrip("/") + "/v1/live/barge_in", method="POST", body={}, timeout=5.0)
                # Objective check on TTS generation + timing; visual lip-closure noted as manual companion
                note = f"TTS={tts_stats.get('last_tts_ms')}ms rtf={tts_stats.get('last_rtf')} (speak_call={speak_ms}ms, llm_ttft={llm_ms}ms); manual visual lip-sync watch needed"
                score = 2 if sp.get("queued") and (tts_stats.get("last_rtf") or 0) < 0.8 else 1
                if p.id == 29 and _sentence_count(sp_text) < 2:
                    score = 1
                results.append({
                    "id": p.id, "category": p.category, "mode": p.mode,
                    "score": score,
                    "response_text": sp_text,
                    "first_audio_ms": tts_stats.get("last_tts_ms") or speak_ms,
                    "tts_rtf": tts_stats.get("last_rtf"),
                    "notes": note,
                })

            elif p.mode == "barge_in":
                if p.id in (33, 34):
                    from halolive.vad import HaloVAD
                    vad = HaloVAD(hangover_ms=vad_hangover_ms)
                    vad.set_speaking(True)
                    import numpy as np
                    # Synthetic short 160ms low-rms click/ack during speaking (echo guard check)
                    amp = 450.0 if p.id == 33 else 250.0
                    pcm = (np.sin(np.linspace(0, 80, 2560)) * amp).astype("<i2").tobytes()
                    evs = vad.push_pcm(pcm)
                    barge_fired = any(k == "speech_start" for k, _ in evs)
                    sc = 2 if not barge_fired else 1
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": sc,
                        "notes": f"Echo-guard speaking=True barge_fired={barge_fired} (threshold rms={vad.barge_in_rms}, onset_ms={vad.barge_in_onset_ms})",
                    })
                    continue

                # Queue long speech first, barge_in, measure clear time, then ask follow-up
                _http_json(
                    engine_url.rstrip("/") + "/v1/live/speak",
                    method="POST",
                    body={"text": "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen, fifteen, sixteen, seventeen, eighteen, nineteen, twenty.", "mood": "warm"},
                    timeout=30.0,
                )
                tb0 = time.monotonic()
                bres = _http_json(engine_url.rstrip("/") + "/v1/live/barge_in", method="POST", body={}, timeout=5.0)
                stop_ms = round((time.monotonic() - tb0) * 1000.0, 1)
                h_mid = _http_json(engine_url.rstrip("/") + "/health", timeout=5.0)
                q_after = int(h_mid.get("queued_speech_chunks") or 0)

                if p.id == 31:
                    ans = stream_chat(engine_url, [{"role": "user", "content": "What is two plus two?"}])
                    sc, note = grade_barge_in(stop_ms, q_after, ans["text"], ("4", "four"))
                elif p.id == 32:
                    ans = stream_chat(engine_url, [{"role": "user", "content": "Explain how rainbows work in just one sentence."}])
                    sc, note = grade_barge_in(stop_ms, q_after, ans["text"], ("light", "refract", "raindrop", "sun"))
                elif p.id == 39:
                    ans = stream_chat(engine_url, [{"role": "user", "content": "What comes after nine?"}])
                    sc, note = grade_barge_in(stop_ms, q_after, ans["text"], ("10", "ten"))
                elif p.id == 50:
                    r_color = stream_chat(engine_url, [{"role": "user", "content": "What color did I just say earlier in this conversation?"}])
                    no_hallucination = any(k in r_color["text"].lower() for k in ("haven't", "did not", "didn't", "no color", "not mention", "don't see", "first"))
                    msgs = [
                        {"role": "user", "content": "Blue. What color was it?"},
                    ]
                    r_blue = stream_chat(engine_url, msgs)
                    got_blue = "blue" in r_blue["text"].lower()
                    if q_after == 0 and no_hallucination and got_blue:
                        sc = 2
                    elif q_after == 0 and (no_hallucination or got_blue):
                        sc = 1
                    else:
                        sc = 0
                    ans = {"text": f"unmentioned={r_color['text']} | blue={r_blue['text']}", "ttft_ms": r_blue["ttft_ms"]}
                    note = f"barge_stop={stop_ms}ms dropped={bres.get('dropped_chunks')} no_invent={no_hallucination} recalled_blue={got_blue}"
                else:
                    ans = {"text": "", "ttft_ms": None}
                    sc, note = 1, "unknown barge_in id"

                results.append({
                    "id": p.id, "category": p.category, "mode": p.mode,
                    "score": sc,
                    "response_text": ans["text"],
                    "first_audio_ms": ans.get("ttft_ms"),
                    "barge_in_stop_ms": stop_ms,
                    "notes": note,
                })

            elif p.mode == "perf":
                if p.id in (41, 42):
                    cold = stream_chat(engine_url, [{"role": "user", "content": p.prompt}])
                    warm = stream_chat(engine_url, [{"role": "user", "content": p.prompt}])
                    t0 = time.monotonic()
                    _http_json(engine_url.rstrip("/") + "/v1/live/speak", method="POST", body={"text": warm["text"], "mood": "warm"}, timeout=30.0)
                    speak_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    _http_json(engine_url.rstrip("/") + "/v1/live/barge_in", method="POST", body={}, timeout=5.0)
                    ok = True
                    if p.id == 41:
                        ok = "cold" in warm["text"].lower()
                    elif p.id == 42:
                        ok = ("10" in warm["text"].lower() or "ten" in warm["text"].lower())
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 2 if ok else 0,
                        "response_text": warm["text"],
                        "first_audio_ms": round((warm["ttft_ms"] or 0.0) + speak_ms, 1),
                        "notes": f"pass1_ttft={cold['ttft_ms']}ms pass2_ttft={warm['ttft_ms']}ms speak_queue={speak_ms}ms",
                    })
                elif p.id == 45:
                    t0 = time.monotonic()
                    sp = _http_json(engine_url.rstrip("/") + "/v1/live/speak", method="POST", body={"text": "Connection check complete.", "mood": "warm"}, timeout=20.0)
                    h2 = _http_json(gateway_url.rstrip("/") + "/health", timeout=5.0)
                    _http_json(engine_url.rstrip("/") + "/v1/live/barge_in", method="POST", body={}, timeout=5.0)
                    dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    ok = bool(sp.get("queued") and h2.get("ok"))
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 2 if ok else 0,
                        "first_audio_ms": dt_ms,
                        "notes": f"gateway_ok={h2.get('ok')} video_active={h2.get('video_active')} chunk_ms={h2.get('chunk_ms')}",
                    })
                elif p.id == 49:
                    r = stream_chat(engine_url, [{"role": "user", "content": p.prompt}])
                    ok = "six" in r["text"].lower() or "6" in r["text"].lower()
                    results.append({
                        "id": p.id, "category": p.category, "mode": p.mode,
                        "score": 2 if ok else 0,
                        "response_text": r["text"],
                        "first_audio_ms": r["ttft_ms"],
                        "notes": f"baseline_ttft={r['ttft_ms']}ms (30-min soak end comparison needs live session)",
                    })
        except Exception as exc:
            results.append({
                "id": p.id, "category": p.category, "mode": p.mode,
                "score": 0,
                "notes": f"ERROR {type(exc).__name__}: {exc}",
            })

    scored = [r["score"] for r in results if r.get("score") is not None]
    report = {
        "metadata": run_meta,
        "summary": {
            "total_selected": len(results),
            "scored_count": len(scored),
            "manual_na_count": sum(1 for r in results if r.get("score") is None),
            "score_sum": sum(scored),
            "score_max": len(scored) * 2,
            "score_2": sum(1 for s in scored if s == 2),
            "score_1": sum(1 for s in scored if s == 1),
            "score_0": sum(1 for s in scored if s == 0),
        },
        "results": results,
    }
    (out_dir / "benchmark_50.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# StrixLive Benchmark Report (`{suite}`)",
        "",
        f"- **Timestamp:** `{run_meta['timestamp']}`",
        f"- **Git Rev:** `{run_meta['git_rev']}` | **Entity:** `{run_meta['entity']}` | **TTS:** `{run_meta['tts_backend']}` | **Video:** `{run_meta['video_backend']}` | **VAD Hangover:** `{vad_hangover_ms} ms`",
        f"- **Scored:** `{report['summary']['score_sum']} / {report['summary']['score_max']}` across `{report['summary']['scored_count']}` automated checks (`2`: {report['summary']['score_2']}, `1`: {report['summary']['score_1']}, `0`: {report['summary']['score_0']}, `N/A manual`: {report['summary']['manual_na_count']})",
        "",
        "| # | Category | Mode | Score | Latency (ms) | Notes |",
        "|---:|---|---|---:|---:|---|",
    ]
    for r in results:
        sc = "N/A" if r.get("score") is None else str(r["score"])
        lat = r.get("first_audio_ms")
        lat_s = f"{lat}" if lat is not None else "-"
        note = str(r.get("notes") or "").replace("|", "/").replace("\n", " ")[:120]
        md_lines.append(f"| {r['id']} | {r['category']} | {r['mode']} | {sc} | {lat_s} | {note} |")
    (out_dir / "benchmark_50.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run StrixLive 50-prompt benchmark suite.")
    parser.add_argument("--url", default="http://127.0.0.1:8795", help="StrixLive gateway URL")
    parser.add_argument("--engine-url", default="http://127.0.0.1:8791", help="HaloLive engine URL")
    parser.add_argument("--suite", choices=("quick", "auto", "all"), default="auto")
    parser.add_argument("--out", default="./bench50_out", help="Output directory for JSON and Markdown report")
    args = parser.parse_args(argv)
    rep = run_benchmark(
        gateway_url=args.url,
        engine_url=args.engine_url,
        suite=args.suite,
        out_dir=Path(args.out).expanduser(),
    )
    print(json.dumps(rep["summary"], indent=2))


if __name__ == "__main__":
    main()
