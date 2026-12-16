# SPDX-License-Identifier: Apache-2.0
"""Benchmark Kyutai Moshika/Moshi 7B streaming S2S (optionally paired with AvatarForcing) on ROCm.

Usage:
    python -m halolive.s2s.bench_moshi --quant none --steps 50
    python -m halolive.s2s.bench_moshi --quant int8 --steps 50 --with-avatarforcing
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from halolive.s2s.moshi_brain import (
    DEFAULT_MOSHI_REPO,
    MOSHI_FRAME_SAMPLES,
    MOSHI_SAMPLE_RATE,
    MoshiBrain,
)


def _synth_prompt_24k(text: str = "Hey, how are you doing today?") -> np.ndarray:
    """Create 2s of 24 kHz mono spoken audio via espeak-ng + ffmpeg (fallback silence)."""
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    ffmpeg = shutil.which("ffmpeg")
    if espeak and ffmpeg:
        with tempfile.TemporaryDirectory() as tmp:
            raw_wav = Path(tmp) / "raw.wav"
            wav24 = Path(tmp) / "out24.wav"
            try:
                subprocess.run(
                    [espeak, "-s", "160", "-w", str(raw_wav), text],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-i",
                        str(raw_wav),
                        "-ar",
                        str(MOSHI_SAMPLE_RATE),
                        "-ac",
                        "1",
                        "-sample_fmt",
                        "s16",
                        str(wav24),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
                with wave.open(str(wav24), "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            except Exception:
                pass
    return np.zeros(MOSHI_SAMPLE_RATE * 2, dtype=np.float32)


def run_benchmark(
    *,
    repo: str = DEFAULT_MOSHI_REPO,
    quant: str = "none",
    compile_lm: bool = False,
    steps: int = 50,
    with_avatarforcing: bool = False,
    avatar_image: str = "",
    wav_out: str = "",
) -> dict[str, Any]:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    brain = MoshiBrain(repo=repo, quant=quant, compile_lm=compile_lm)
    warm_s = brain.warmup(steps=6)

    af_runner: Any = None
    af_block_times: list[float] = []
    if with_avatarforcing:
        from halolive.video.avatarforcing import AvatarForcingRunner

        img = avatar_image or os.environ.get("HALOLIVE_AVATAR_IMAGE") or "avatar-face.png"
        af_runner = AvatarForcingRunner(nfe=6, compile_flow="default", compile_decoder="default")
        af_runner.set_reference(img)
        af_runner.prime(decode=False)
        wa_warm, _ = af_runner.silence_slice(0, af_runner.block_frames)
        for _ in range(2):
            af_runner.step_block(wa_warm, block_idx=0)
        af_runner.prime(decode=False)

    prompt_pcm = _synth_prompt_24k()
    # Pad prompt to ~2s, followed by 2s+ trailing silence so Moshika responds verbally.
    n_prompt_frames = max(25, (len(prompt_pcm) + MOSHI_FRAME_SAMPLES - 1) // MOSHI_FRAME_SAMPLES)
    total_steps = max(steps, n_prompt_frames + 25)
    padded_prompt = np.zeros(total_steps * MOSHI_FRAME_SAMPLES, dtype=np.float32)
    padded_prompt[: min(len(prompt_pcm), len(padded_prompt))] = prompt_pcm[: len(padded_prompt)]

    step_times: list[float] = []
    out_audio_chunks: list[np.ndarray] = []
    text_pieces: list[str] = []
    block_pcm24: list[np.ndarray] = []

    for i in range(total_steps):
        frame = padded_prompt[i * MOSHI_FRAME_SAMPLES : (i + 1) * MOSHI_FRAME_SAMPLES]
        out_pcm, piece, dt_ms = brain.step_frame_24k(frame, sync_timing=True)
        step_times.append(dt_ms)
        out_audio_chunks.append(out_pcm)
        if piece:
            text_pieces.append(piece)

        if af_runner is not None:
            block_pcm24.append(out_pcm)
            if len(block_pcm24) == 5:  # 5 * 80 ms = 400 ms (10 video frames @ 25 fps)
                from scipy.signal import resample_poly

                cat24 = np.concatenate(block_pcm24)
                block_pcm24.clear()
                t_af = time.monotonic()
                pcm16 = resample_poly(cat24, 2, 3).astype(np.float32, copy=False)
                feats = af_runner.encode_audio_16k(pcm16)
                _rgb, _st = af_runner.step_block(feats[:, :10, :], block_idx=i // 5)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                af_block_times.append((time.monotonic() - t_af) * 1000.0)

    out_all = np.concatenate(out_audio_chunks)
    out_rms = float(np.sqrt(np.mean(out_all * out_all))) if out_all.size else 0.0
    if wav_out and out_all.size:
        s16 = (np.clip(out_all, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
        with wave.open(wav_out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(MOSHI_SAMPLE_RATE)
            wf.writeframes(s16)

    peak_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    )
    med_ms = round(statistics.median(step_times), 2)
    sorted_t = sorted(step_times)
    p95_ms = round(sorted_t[min(len(sorted_t) - 1, int(0.95 * len(sorted_t)))], 2)

    af_med_ms = round(statistics.median(af_block_times), 2) if af_block_times else None
    combined_400ms = round(med_ms * 5 + (af_med_ms or 0.0), 2)
    result = {
        "repo": repo,
        "quant": quant,
        "compile_lm": compile_lm,
        "load_s": brain.load_s,
        "warmup_s": warm_s,
        "steps": total_steps,
        "median_step_ms": med_ms,
        "p95_step_ms": p95_ms,
        "realtime_factor": round(med_ms / 80.0, 3),
        "realtime_ok": med_ms < 80.0,
        "af_block_median_ms": af_med_ms,
        "combined_400ms_window_ms": combined_400ms,
        "combined_realtime_ok": combined_400ms < 400.0,
        "peak_vram_gb": peak_gb,
        "output_rms": round(out_rms, 5),
        "text": "".join(text_pieces).strip(),
        "amd_verified": False,
    }
    brain.close()
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark Kyutai Moshika/Moshi 7B on ROCm")
    parser.add_argument("--repo", default=DEFAULT_MOSHI_REPO)
    parser.add_argument("--quant", default="none", choices=("none", "int8"))
    parser.add_argument("--compile", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--with-avatarforcing", action="store_true")
    parser.add_argument("--avatar-image", default="")
    parser.add_argument("--wav-out", default="")
    args = parser.parse_args(argv)

    res = run_benchmark(
        repo=args.repo,
        quant=args.quant,
        compile_lm=bool(args.compile),
        steps=args.steps,
        with_avatarforcing=args.with_avatarforcing,
        avatar_image=args.avatar_image,
        wav_out=args.wav_out,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
