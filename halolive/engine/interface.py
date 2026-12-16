# SPDX-License-Identifier: Apache-2.0
"""Engine contract and the SAL1 chunk layout SparkLive's gateway already parses.

SAL1, from Glitter `avatar_server.cpp` (little-endian):

    0  magic b"SAL1"
    4  flags u32   (1 = speech, 0 = idle)
    8  rgb_len u32
    12 pcm_len u32
    16 rgb bytes, then pcm s16le

Video frames are 512x512 RGB24. Audio is 44100 Hz mono s16le, 1764 samples
per 40 ms frame, which is one video frame at 25 fps.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Protocol

MAGIC = b"SAL1"
FRAME_W = 512
FRAME_H = 512
FRAME_BYTES = FRAME_W * FRAME_H * 3
SAMPLE_RATE = 44100
FPS = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 1764


class EngineError(RuntimeError):
    status = 400


class BackendNotReady(EngineError):
    """The selected backend cannot run this call. The ROCm skeleton always raises this for inference."""

    status = 501


@dataclass(frozen=True)
class MediaChunk:
    sal1: bytes
    speech: bool
    lip_sync: bool
    backend: str
    amd_verified: bool
    note: str
    n_frames: int = 1


class EngineBackend(Protocol):
    name: str

    def health(self) -> dict[str, Any]: ...

    def speak(self, text: str, *, mood: str = "warm") -> dict[str, Any]: ...

    def barge_in(self) -> dict[str, Any]: ...

    def next_chunk(self) -> MediaChunk: ...

    def transcribe(self, wav: bytes) -> dict[str, Any]: ...


def pack_sal1(frames: list[bytes], pcm: bytes, *, speech: bool) -> bytes:
    for frame in frames:
        if len(frame) != FRAME_BYTES:
            raise EngineError(f"frame is {len(frame)} bytes, expected {FRAME_BYTES}")
    if len(pcm) % 2 != 0:
        raise EngineError("pcm length must be even (s16le)")
    rgb = b"".join(frames)
    flags = 1 if speech else 0
    header = MAGIC + struct.pack("<III", flags, len(rgb), len(pcm))
    return header + rgb + pcm


def unpack_sal1(blob: bytes) -> tuple[int, bytes, bytes]:
    if len(blob) < 16 or blob[:4] != MAGIC:
        raise EngineError("chunk is not SAL1")
    flags, rgb_len, pcm_len = struct.unpack_from("<III", blob, 4)
    body = blob[16:]
    if len(body) < rgb_len + pcm_len:
        raise EngineError("truncated SAL1 chunk")
    rgb = body[:rgb_len]
    pcm = body[rgb_len : rgb_len + pcm_len]
    if rgb_len % FRAME_BYTES != 0:
        raise EngineError("rgb length is not a whole number of 512x512 frames")
    return flags, rgb, pcm


def require_unverified(health: dict[str, Any]) -> None:
    """Refuse to serve a backend that claims this repository verified AMD."""
    if health.get("amd_verified"):
        raise EngineError("refusing to serve a backend that sets amd_verified")
    caps = health.get("capabilities") or {}
    if caps.get("lip_sync") and health.get("video_backend") not in (
        "avatarforcing",
        "flashhead_lite",
    ):
        raise EngineError("refusing to serve a backend that claims lip_sync before a Strix measurement")
