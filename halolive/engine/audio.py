# SPDX-License-Identifier: Apache-2.0
"""PCM helpers shared by the synthetic backends and the ROCm voice path.

Kokoro emits 24 kHz float audio. SAL1 wants 44.1 kHz s16le, one video frame
per 1764 samples. Frames stay a solid color until FlashHead has a measured chunk.
"""

from __future__ import annotations

import io
import wave

from halolive.engine.interface import (
    FRAME_BYTES,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    EngineError,
    MediaChunk,
    pack_sal1,
)

MAX_FRAMES_PER_CHUNK = 24
KOKORO_RATE = 24000
PARAKEET_RATE = 16000


def wav_to_mono_float(wav: bytes) -> tuple[list[float], int]:
    """Decode a PCM WAV. Returns samples in -1..1 and the source rate."""
    if len(wav) < 44:
        raise EngineError("wav is shorter than a header")
    try:
        with wave.open(io.BytesIO(wav), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except wave.Error as exc:
        raise EngineError(f"wav decode failed: {exc}") from exc
    if width != 2:
        raise EngineError(f"wav sample width {width} is unsupported; need 16-bit PCM")
    if channels < 1 or rate <= 0:
        raise EngineError("wav has no channels or a zero sample rate")
    count = len(frames) // (2 * channels)
    mono: list[float] = []
    for i in range(count):
        acc = 0
        for ch in range(channels):
            off = (i * channels + ch) * 2
            acc += int.from_bytes(frames[off : off + 2], "little", signed=True)
        mono.append((acc / channels) / 32768.0)
    return mono, rate


def resample_linear(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    if src_rate <= 0 or dst_rate <= 0:
        raise EngineError("sample rate must be positive")
    if not samples or src_rate == dst_rate:
        return list(samples)
    out_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    if len(samples) == 1:
        return [samples[0]] * out_len
    last = len(samples) - 1
    out: list[float] = []
    for i in range(out_len):
        pos = i * last / (out_len - 1) if out_len > 1 else 0.0
        left = int(pos)
        right = min(left + 1, last)
        frac = pos - left
        out.append(samples[left] * (1.0 - frac) + samples[right] * frac)
    return out


def floats_to_s16(samples: list[float]) -> bytes:
    out = bytearray(len(samples) * 2)
    for i, sample in enumerate(samples):
        clipped = max(-1.0, min(1.0, sample))
        value = int(round(clipped * 32767.0))
        out[i * 2 : i * 2 + 2] = int(value).to_bytes(2, "little", signed=True)
    return bytes(out)


def chunks_from_pcm(
    pcm: bytes,
    *,
    backend: str,
    note: str,
    frame_color: tuple[int, int, int] = (32, 64, 128),
) -> list[MediaChunk]:
    """Pack s16le 44.1 kHz audio into SAL1 chunks of at most 24 frames.

    The picture is a flat color. lip_sync stays false.
    """
    if len(pcm) % 2 != 0:
        raise EngineError("pcm length must be even")
    frame_bytes = SAMPLES_PER_FRAME * 2
    if len(pcm) < frame_bytes:
        pcm = pcm + bytes(frame_bytes - len(pcm))
    n_frames = (len(pcm) + frame_bytes - 1) // frame_bytes
    pad = n_frames * frame_bytes - len(pcm)
    if pad:
        pcm = pcm + bytes(pad)
    pixel = bytes(frame_color)
    one_frame = pixel * (FRAME_BYTES // 3)
    chunks: list[MediaChunk] = []
    for start in range(0, n_frames, MAX_FRAMES_PER_CHUNK):
        count = min(MAX_FRAMES_PER_CHUNK, n_frames - start)
        piece = pcm[start * frame_bytes : (start + count) * frame_bytes]
        frames = [one_frame] * count
        chunks.append(
            MediaChunk(
                sal1=pack_sal1(frames, piece, speech=True),
                speech=True,
                lip_sync=False,
                backend=backend,
                amd_verified=False,
                note=note,
                n_frames=count,
            )
        )
    return chunks


def at_rate(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    return resample_linear(samples, src_rate, dst_rate)


def samples_for_sal1(samples: list[float], src_rate: int) -> bytes:
    return floats_to_s16(resample_linear(samples, src_rate, SAMPLE_RATE))
