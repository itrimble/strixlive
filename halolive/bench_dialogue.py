# SPDX-License-Identifier: Apache-2.0
"""Multi-turn live dialogue latency benchmark for Halo Live + SparkLive gateway.

Measures ASR (Parakeet), LLM TTFT, Segment-0 TTS, exact wire latency to first
lip-synced speaking frame (flags & 1 on /ws/stream?paired=1), idle frames
emitted before speech onset, full bridge turn time, and AvatarForcing FPS.

Usage:
    python -m halolive.bench_dialogue
    python -m halolive.bench_dialogue --gateway http://127.0.0.1:8790 --engine http://127.0.0.1:8791
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import aiohttp

DEFAULT_PROMPTS = [
    "Hi there, can you hear me?",
    "What is two plus two?",
    "Tell me one quick joke.",
    "What is the fastest way to make coffee?",
]

VOICE_PROMPT = "Hey, tell me one fun fact about Mars."


def _pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _build_voice_probe_wav(text: str = VOICE_PROMPT) -> bytes:
    """Synthesize a clean 16 kHz mono spoken WAV on CPU without touching ROCm GPU."""
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    ffmpeg = shutil.which("ffmpeg")
    if espeak:
        with tempfile.TemporaryDirectory() as tmp:
            raw_wav = Path(tmp) / "raw.wav"
            out_wav = Path(tmp) / "out16k.wav"
            try:
                subprocess.run(
                    [espeak, "-s", "165", "-w", str(raw_wav), text],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
                if ffmpeg:
                    subprocess.run(
                        [
                            ffmpeg,
                            "-y",
                            "-i",
                            str(raw_wav),
                            "-ar",
                            "16000",
                            "-ac",
                            "1",
                            "-sample_fmt",
                            "s16",
                            str(out_wav),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
                    return out_wav.read_bytes()
                return raw_wav.read_bytes()
            except Exception:
                pass
    return _pcm16_to_wav(b"\x00\x00" * 16000, 16000)


async def _drain_ws(ws: aiohttp.ClientWebSocketResponse, cws: aiohttp.ClientWebSocketResponse, seconds: float) -> int:
    """Continuously drain paired WS frames and /ws/call events while idle refills."""
    deadline = time.monotonic() + seconds
    drained = 0
    while time.monotonic() < deadline:
        try:
            msg = await ws.receive(timeout=0.04)
            if msg.type == aiohttp.WSMsgType.BINARY:
                drained += 1
        except asyncio.TimeoutError:
            pass
        while True:
            try:
                await cws.receive(timeout=0.005)
            except asyncio.TimeoutError:
                break
    return drained


async def run_benchmark(
    *,
    gateway: str,
    engine: str,
    audio_turn: bool = True,
) -> dict[str, Any]:
    gw = gateway.rstrip("/")
    eng = engine.rstrip("/")
    # Build the CPU voice probe WAV before opening any WebSocket streams.
    voice_wav = _build_voice_probe_wav(VOICE_PROMPT) if audio_turn else b""
    turns: list[tuple[str, bytes | None]] = [(p, None) for p in DEFAULT_PROMPTS]
    if audio_turn:
        turns.append((VOICE_PROMPT, voice_wav))

    results: list[dict[str, Any]] = []
    async with aiohttp.ClientSession() as sess:
        async with sess.ws_connect(f"{gw}/ws/stream?paired=1") as ws:
            async with sess.ws_connect(f"{gw}/ws/call") as cws:
                await _drain_ws(ws, cws, 0.8)

                for idx, (prompt, wav_bytes) in enumerate(turns, start=1):
                    asr_ms: float | None = None
                    turn_text = prompt
                    if wav_bytes is not None:
                        t_asr = time.monotonic()
                        async with sess.post(
                            f"{eng}/v1/audio/transcriptions",
                            data=wav_bytes,
                            headers={"Content-Type": "audio/wav"},
                        ) as ar:
                            asr_data = await ar.json()
                        asr_ms = round((time.monotonic() - t_asr) * 1000, 1)
                        heard = str(asr_data.get("text") or "").strip()
                        if heard:
                            turn_text = heard

                    t0 = time.monotonic()
                    first_token_ms: float | None = None
                    seg0_speak_ms: float | None = None
                    done_ev = asyncio.Event()

                    async def _watch_call() -> None:
                        nonlocal first_token_ms, seg0_speak_ms
                        while not done_ev.is_set():
                            try:
                                m = await cws.receive(timeout=0.03)
                            except asyncio.TimeoutError:
                                continue
                            if m.type != aiohttp.WSMsgType.TEXT:
                                continue
                            ev = json.loads(m.data)
                            dt = round((time.monotonic() - t0) * 1000, 1)
                            etype = ev.get("type")
                            if etype == "assistant.text_delta" and first_token_ms is None:
                                first_token_ms = dt
                            elif etype == "assistant.speak_segment" and ev.get("index") == 0:
                                seg0_speak_ms = dt

                    watch_task = asyncio.create_task(_watch_call())
                    post_task = asyncio.create_task(
                        sess.post(f"{gw}/v1/bridge/turn", json={"text": turn_text})
                    )

                    first_audio_wire_ms: float | None = None
                    idle_frames = 0
                    while time.monotonic() - t0 < 12.0:
                        try:
                            msg = await ws.receive(timeout=0.5)
                        except asyncio.TimeoutError:
                            continue
                        if msg.type == aiohttp.WSMsgType.BINARY and len(msg.data) >= 10 and msg.data[0] == 0x03:
                            _seq, flags, _pcm_len = struct.unpack_from("<IBI", msg.data, 1)
                            if flags & 1:
                                first_audio_wire_ms = round((time.monotonic() - t0) * 1000, 1)
                                break
                            idle_frames += 1

                    resp = await post_task
                    body = await resp.json()
                    await asyncio.sleep(0.05)
                    done_ev.set()
                    await watch_task

                    async with sess.get(f"{eng}/health") as hr:
                        eh = await hr.json()
                    af_stats = ((eh.get("models") or {}).get("avatarforcing") or {}).get("last_stats") or {}

                    rec = {
                        "turn": idx,
                        "kind": "voice_sim" if wav_bytes is not None else "text",
                        "prompt": turn_text,
                        "asr_ms": asr_ms,
                        "llm_ttft_ms": first_token_ms,
                        "seg0_speak_ms": seg0_speak_ms,
                        "first_audio_wire_ms": first_audio_wire_ms,
                        "total_voice_ms": round(first_audio_wire_ms + (asr_ms or 0.0), 1)
                        if first_audio_wire_ms is not None
                        else None,
                        "idle_frames": idle_frames,
                        "bridge_total_ms": body.get("elapsed_ms"),
                        "af_fps": af_stats.get("fps"),
                        "reply": body.get("reply_text"),
                    }
                    results.append(rec)

                    await sess.post(f"{gw}/api/barge-in", json={})
                    await _drain_ws(ws, cws, 1.0)

    wires = [r["first_audio_wire_ms"] for r in results if r["first_audio_wire_ms"] is not None]
    warm_wires = [
        r["first_audio_wire_ms"]
        for r in results[1:]
        if r["first_audio_wire_ms"] is not None
    ]
    totals = [r["total_voice_ms"] for r in results if r["total_voice_ms"] is not None]
    return {
        "gateway": gw,
        "engine": eng,
        "turns": results,
        "summary": {
            "count": len(results),
            "median_first_audio_wire_ms": round(statistics.median(wires), 1) if wires else None,
            "median_warm_wire_ms": round(statistics.median(warm_wires), 1) if warm_wires else None,
            "max_first_audio_wire_ms": round(max(wires), 1) if wires else None,
            "median_total_voice_ms": round(statistics.median(totals), 1) if totals else None,
            "max_idle_frames": max((r["idle_frames"] for r in results), default=0),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Halo Live multi-turn dialogue latency benchmark")
    parser.add_argument("--gateway", default="http://127.0.0.1:8790")
    parser.add_argument("--engine", default="http://127.0.0.1:8791")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--audio-turn", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    with urllib.request.urlopen(f"{args.gateway.rstrip('/')}/health", timeout=5) as r:
        h = json.loads(r.read().decode())
    if not h.get("ok"):
        raise RuntimeError(f"Gateway not healthy: {h}")

    report = asyncio.run(
        run_benchmark(gateway=args.gateway, engine=args.engine, audio_turn=args.audio_turn)
    )
    for r in report["turns"]:
        asr_str = f"asr={r['asr_ms']:.1f}ms " if r["asr_ms"] is not None else ""
        print(
            f"[turn {r['turn']} {r['kind']}] {asr_str}"
            f"ttft={r['llm_ttft_ms']}ms seg0={r['seg0_speak_ms']}ms "
            f"wire={r['first_audio_wire_ms']}ms (idle={r['idle_frames']}f) "
            f"af={r['af_fps']}fps | {r['reply']!r}"
        )
    print("SUMMARY:", json.dumps(report["summary"]))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
