# SPDX-License-Identifier: Apache-2.0
"""Single-thread AvatarForcing worker producing sample-locked 10-frame SAL1 chunks.

Runs on one dedicated background thread so ``torch.compile`` dynamo caches stay
thread-local and GPU execution never contends across threads.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from halolive.engine.interface import (
    FPS,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    MediaChunk,
    pack_sal1,
)
from halolive.video.avatarforcing import DEFAULT_BLOCK_FRAMES, shaped_pink_noise

log = logging.getLogger("halolive.avatarforcing")

BLOCK_FRAMES = DEFAULT_BLOCK_FRAMES  # 10 frames = 400 ms @ 25 fps
BLOCK_PCM44_BYTES = BLOCK_FRAMES * SAMPLES_PER_FRAME * 2  # 10 * 1764 * 2 = 35280 bytes
BLOCK_PCM16_SAMPLES = BLOCK_FRAMES * (16000 // FPS)  # 10 * 640 = 6400 samples


class VideoBlockRunner(Protocol):
    block_frames: int

    def encode_audio_16k(self, pcm_16k: np.ndarray) -> Any: ...

    def silence_slice(self, phase: int, length: int) -> tuple[Any, int]: ...

    def step_block(
        self, avatar_wa_10: Any, *, block_idx: int = 0, sync_timing: bool = False
    ) -> tuple[np.ndarray, Any]: ...


@dataclass(eq=False)
class SpeechStream:
    """One streamed reply; holds audio that does not yet fill a 400 ms block."""

    generation: int
    pcm44: bytes = b""
    pcm16: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    closed: bool = False


class AvatarForcingWorker:
    """Thread-safe speech-to-SAL1 queue backed by an ``AvatarForcingRunner``.

    Caller enqueues ``enqueue_speech(pcm_44k_s16le, pcm_16k_f32)``; the worker
    encodes audio features and emits 10-frame (400 ms) lip-synced ``MediaChunk``
    items onto ``_out_chunks``. When no speech is queued, ``next_chunk()``
    returns animated idle chunks (``speech=False``) generated from pink-noise
    room-tone features (or the most recent cached idle chunk if the GPU is busy).
    """

    def __init__(
        self,
        runner_factory: Callable[[], VideoBlockRunner],
        *,
        max_idle_chunks: int = 1,
        max_speech_chunks: int = 64,
        idle_mode: str = "loop",
        idle_blocks: int = 6,
        idle_clip_provider: Callable[[], tuple[str, list[bytes]] | None] | None = None,
        idle_clip_interval_s: float = 12.0,
    ) -> None:
        self._runner_factory = runner_factory
        self._max_idle_chunks = max_idle_chunks
        self._max_speech_chunks = max_speech_chunks
        self._idle_mode = "live" if (idle_mode or "").strip().lower() == "live" else "loop"
        self._idle_blocks = max(1, int(idle_blocks))
        self._idle_clip_provider = idle_clip_provider
        self._idle_clip_interval_s = max(0.0, float(idle_clip_interval_s))

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._generation = 0
        self._inset_joins = os.environ.get("HALOLIVE_AF_INSET_JOINS", "0") == "1"
        self._flow_settle = os.environ.get("HALOLIVE_AF_FLOW_SETTLE", "1") != "0"
        self._flow_onset = os.environ.get("HALOLIVE_AF_FLOW_ONSET", "1") != "0"
        self._in_speech_utterance = False
        self._speech_in: deque[tuple[int, bytes, np.ndarray]] = deque()
        self._speech_out: deque[tuple[int, MediaChunk]] = deque()
        self._idle_out: deque[MediaChunk] = deque(maxlen=max_idle_chunks)
        self._idle_loop: list[MediaChunk] = []
        self._idle_loop_idx = 0
        self._idle_loop_first_frame: np.ndarray | None = None
        self._last_emitted_frame: np.ndarray | None = None
        self._settle_chunk: MediaChunk | None = None
        self._motion_out: deque[tuple[str, MediaChunk]] = deque()
        self._active_clip: str | None = None
        self._pending_ref_image: str | None = None
        self._last_idle_chunk: MediaChunk | None = None
        self._last_idle_clip_at: float = time.monotonic()
        self._fetching_idle_clip: bool = False
        self._rendering_speech = False
        self._tts_active = 0
        self._open_streams: list[SpeechStream] = []
        self._reactive_enabled = os.environ.get("HALOLIVE_AF_REACTIVE_LISTEN", "1").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        self._listen_in: deque[tuple[float, np.ndarray, np.ndarray | None]] = deque(maxlen=4)
        self._listen_out: deque[MediaChunk] = deque(maxlen=3)
        self._reactive_blocks = 0
        self._last_reactive_ms: float | None = None
        self._last_reactive_at: float = 0.0

        self._wake = threading.Event()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._init_error: Exception | None = None

        self._silence_phase = 0
        self._block_idx = 0
        self.last_stats: dict[str, Any] | None = None

        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="halolive-avatarforcing"
        )
        self._thread.start()

    def wait_ready(self, timeout: float = 300.0) -> None:
        if not self._ready.wait(timeout=timeout):
            raise RuntimeError("AvatarForcing worker timed out during startup")
        if self._init_error is not None:
            raise RuntimeError(f"AvatarForcing worker init failed: {self._init_error}") from self._init_error

    @contextmanager
    def prioritize_tts(self):
        """Yield idle GPU rendering while Kokoro synthesizes speech."""
        with self._lock:
            self._tts_active += 1
        try:
            yield
        finally:
            with self._lock:
                self._tts_active = max(0, self._tts_active - 1)
                self._cv.notify_all()
            self._wake.set()

    def enqueue_speech(
        self,
        pcm_44k: bytes,
        pcm_16k: np.ndarray,
        *,
        note: str = "AvatarForcing 25 fps lip-sync",
    ) -> int:
        """Queue one complete utterance for lip-synced rendering; returns total speech frames.

        The tail is padded to a whole block, so pieces of a longer reply must go through
        ``begin_speech_stream`` instead or each piece ends in audible silence.
        """
        pcm_44k, arr16 = self._pad_to_blocks(pcm_44k, pcm_16k)
        with self._lock:
            self._append_speech_locked(pcm_44k, arr16, note)
        self._wake.set()
        return len(pcm_44k) // BLOCK_PCM44_BYTES * BLOCK_FRAMES

    @staticmethod
    def _pad_to_blocks(pcm_44k: bytes, pcm_16k: np.ndarray) -> tuple[bytes, np.ndarray]:
        if len(pcm_44k) % 2 != 0:
            raise ValueError("pcm_44k byte length must be even")
        # Pad 44.1 kHz PCM to a whole number of 10-frame (400 ms) blocks so
        # every SAL1 chunk is sample-locked.
        rem44 = len(pcm_44k) % BLOCK_PCM44_BYTES
        if rem44:
            pcm_44k = pcm_44k + bytes(BLOCK_PCM44_BYTES - rem44)
        n_blocks = max(1, len(pcm_44k) // BLOCK_PCM44_BYTES)
        pcm_44k = pcm_44k or bytes(BLOCK_PCM44_BYTES)
        need16 = n_blocks * BLOCK_PCM16_SAMPLES
        arr16 = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr16.size < need16:
            # Pad with -50 dBFS pink noise instead of digital zeros (zeros are OOD for wav2vec2).
            tail16 = shaped_pink_noise(need16 - arr16.size, sample_rate=16000, level_dbfs=-50.0)
            arr16 = np.concatenate([arr16, tail16]).astype(np.float32, copy=False)
        else:
            arr16 = arr16[:need16]

        return pcm_44k, arr16

    def _append_speech_locked(self, pcm_44k: bytes, arr16: np.ndarray, note: str) -> None:
        self._settle_chunk = None
        self._motion_out.clear()
        self._active_clip = None
        self._speech_in.append((self._generation, pcm_44k, arr16))
        if hasattr(self, "_listen_in"):
            self._listen_in.clear()
        if hasattr(self, "_listen_out"):
            self._listen_out.clear()
        self._last_note = note
        self._cv.notify_all()

    def begin_speech_stream(self) -> SpeechStream:
        """Start one reply whose audio arrives in pieces; close it with ``end_speech_stream``."""
        with self._lock:
            return SpeechStream(generation=self._generation)

    def enqueue_speech_stream(
        self,
        stream: SpeechStream,
        pcm_44k: bytes,
        pcm_16k: np.ndarray,
        *,
        note: str = "AvatarForcing 25 fps lip-sync",
    ) -> int:
        """Queue the whole blocks available so far and carry the remainder into the next piece."""
        if len(pcm_44k) % 2 != 0:
            raise ValueError("pcm_44k byte length must be even")
        with self._lock:
            if stream.closed or stream.generation != self._generation:
                return 0
            stream.pcm44 += pcm_44k
            stream.pcm16 = np.concatenate(
                [stream.pcm16, np.asarray(pcm_16k, dtype=np.float32).reshape(-1)]
            )
            n_blocks = len(stream.pcm44) // BLOCK_PCM44_BYTES
            if n_blocks == 0:
                return 0
            cut44 = n_blocks * BLOCK_PCM44_BYTES
            cut16 = n_blocks * BLOCK_PCM16_SAMPLES
            ready44, ready16 = self._pad_to_blocks(stream.pcm44[:cut44], stream.pcm16[:cut16])
            stream.pcm44 = stream.pcm44[cut44:]
            stream.pcm16 = stream.pcm16[cut16:]
            if stream not in self._open_streams:
                self._open_streams.append(stream)
            self._append_speech_locked(ready44, ready16, note)
        self._wake.set()
        return n_blocks * BLOCK_FRAMES

    def end_speech_stream(
        self, stream: SpeechStream, *, note: str = "AvatarForcing 25 fps lip-sync"
    ) -> int:
        """Flush the remainder, padded once, and let the avatar settle back to idle."""
        frames = 0
        with self._lock:
            started = stream in self._open_streams
            if started:
                self._open_streams.remove(stream)
            live = not stream.closed and stream.generation == self._generation
            stream.closed = True
            # A started reply always gets a final block: it is what triggers the settle to idle.
            if live and (stream.pcm44 or started):
                tail44, tail16 = self._pad_to_blocks(stream.pcm44, stream.pcm16)
                self._append_speech_locked(tail44, tail16, note)
                frames = len(tail44) // BLOCK_PCM44_BYTES * BLOCK_FRAMES
            self._cv.notify_all()
        self._wake.set()
        return frames

    def set_reactive_listening(self, enabled: bool) -> None:
        with self._lock:
            self._reactive_enabled = bool(enabled)
            if not self._reactive_enabled:
                self._listen_in.clear()
                self._listen_out.clear()
            self._cv.notify_all()
        self._wake.set()

    def push_user_listen_audio(
        self,
        pcm_16k: np.ndarray,
        *,
        user_frame_rgb: np.ndarray | None = None,
    ) -> bool:
        """Feed ~400 ms of live 16 kHz user mic PCM (+ optional face crop) for reactive listening."""
        arr16 = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr16.size < 1600:
            return False
        if arr16.size < BLOCK_PCM16_SAMPLES:
            pad = shaped_pink_noise(BLOCK_PCM16_SAMPLES - arr16.size, sample_rate=16000, level_dbfs=-55.0)
            arr16 = np.concatenate([arr16, pad]).astype(np.float32, copy=False)
        else:
            arr16 = arr16[-BLOCK_PCM16_SAMPLES:].astype(np.float32, copy=False)
        frame_copy = (
            np.asarray(user_frame_rgb, dtype=np.uint8).copy()
            if user_frame_rgb is not None and np.asarray(user_frame_rgb).ndim == 3
            else None
        )
        with self._lock:
            if (
                not self._reactive_enabled
                or self._stop.is_set()
                or self._speech_in
                or self._speech_out
                or self._rendering_speech
                or self._tts_active > 0
            ):
                return False
            self._listen_in.append((time.monotonic(), arr16, frame_copy))
            self._cv.notify_all()
        self._wake.set()
        return True

    def reactive_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(self._reactive_enabled),
                "blocks": int(self._reactive_blocks),
                "last_ms": self._last_reactive_ms,
                "queued": len(self._listen_out),
            }

    @property
    def active_clip(self) -> str | None:
        with self._lock:
            return self._active_clip

    def set_idle_clip_interval(self, interval_s: float) -> None:
        with self._lock:
            self._idle_clip_interval_s = max(0.0, float(interval_s))
            self._cv.notify_all()

    @staticmethod
    def _record_chunk_tail(chunk: MediaChunk) -> np.ndarray | None:
        from halolive.engine.interface import FRAME_BYTES

        offset = 16 + max(0, int(chunk.n_frames) - 1) * FRAME_BYTES
        if len(chunk.sal1) >= offset + FRAME_BYTES:
            return np.frombuffer(memoryview(chunk.sal1)[offset : offset + FRAME_BYTES], dtype=np.uint8).copy()
        return None

    @staticmethod
    def _smooth_blend_frames(src_flat: np.ndarray, dst_bytes: bytes, n_frames: int) -> list[bytes]:
        if n_frames <= 0:
            return []
        src = src_flat.astype(np.float32)
        dst = np.frombuffer(dst_bytes, dtype=np.uint8).astype(np.float32)
        if src.size != dst.size:
            return []
        out: list[bytes] = []
        for k in range(1, n_frames + 1):
            t = k / float(n_frames + 1)
            alpha = t * t * (3.0 - 2.0 * t)
            blended = np.clip(src * (1.0 - alpha) + dst * alpha, 0.0, 255.0).round().astype(np.uint8)
            out.append(blended.tobytes())
        return out

    def _join_anchors_locked(
        self, *, allow_motion_preempt: bool = False
    ) -> tuple[int, np.ndarray, MediaChunk] | None:
        """Snapshot immutable buffers under the lock so optical-flow alignment runs lock-free."""
        if (
            self._stop.is_set()
            or self._idle_mode != "loop"
            or not self._idle_loop
            or self._last_emitted_frame is None
            or self._settle_chunk is not None
            or (not allow_motion_preempt and bool(self._motion_out))
            or self._pending_ref_image is not None
            or self._speech_in
            or self._speech_out
            or self._rendering_speech
            or self._tts_active
        ):
            return None
        return self._generation, self._last_emitted_frame, self._idle_loop[self._idle_loop_idx]

    def enqueue_motion_clip(
        self,
        frames_rgb24: list[bytes],
        clip_id: str,
        *,
        smooth_bridge: int = 5,
        pose_matched: bool = False,
        preempt_motion: bool = False,
    ) -> int:
        """Queue pre-rendered 512x512 RGB24 frames as 10-frame silent SAL1 chunks.

        When ``HALOLIVE_AF_INSET_JOINS=1`` and ``pose_matched=True`` for supported listening/reaction
        clips, align up to 9 inward frames at both ends to the last emitted frame and next idle block.
        Otherwise fall back to interior thinning when block alignment runs so return tails are kept.
        """
        if not frames_rgb24:
            return 0
        from halolive.engine.interface import FRAME_BYTES, FRAME_H, FRAME_W
        from halolive.video.pose_match import extract_frame_pose, pose_distance

        seq: list[bytes] = list(frames_rgb24)
        bridge = 2 if pose_matched else max(0, int(smooth_bridge))
        def _build_chunks(
            frame_seq: list[bytes], *, entry_count: int = 0, exit_count: int = 0
        ) -> tuple[list[bytes], list[tuple[str, MediaChunk]]]:
            padded = frame_seq
            rem = len(padded) % BLOCK_FRAMES
            if rem:
                if pose_matched and len(padded) > BLOCK_FRAMES:
                    # Drop interior frames to hit block boundary so smooth entry & return-to-neutral tail stay intact.
                    n_cur = len(padded)
                    start_keep = min(entry_count, max(0, n_cur - BLOCK_FRAMES))
                    tail_keep = max(4, exit_count + 2)
                    lo = start_keep if start_keep > 0 else 1
                    hi = n_cur - tail_keep
                    if hi - lo < rem:
                        lo = 1
                        hi = max(lo, n_cur - 2)
                    span = hi - lo
                    if span >= rem and rem > 0:
                        drop_idxs = {lo + (i * span) // rem for i in range(rem)}
                        padded = [f for idx, f in enumerate(padded) if idx not in drop_idxs]
                    else:
                        padded = padded[: len(padded) - rem]
                else:
                    padded.extend([padded[-1]] * (BLOCK_FRAMES - rem))
            silence44 = b"\x00" * BLOCK_PCM44_BYTES
            built: list[tuple[str, MediaChunk]] = []
            for idx in range(0, len(padded), BLOCK_FRAMES):
                blk = padded[idx : idx + BLOCK_FRAMES]
                built.append(
                    (
                        clip_id,
                        MediaChunk(
                            sal1=pack_sal1(blk, silence44, speech=False),
                            speech=False,
                            lip_sync=True,
                            backend="rocm",
                            amd_verified=False,
                            note=f"motion:{clip_id}",
                            n_frames=BLOCK_FRAMES,
                        ),
                    )
                )
            return padded, built

        inset_mode = (
            getattr(self, "_inset_joins", False)
            and pose_matched
            and (
                clip_id in {"smile", "idle-curious", "idle-think", "idle-warm"}
                # A recorded chuckle can have the same neutral bookends as a smile.
                # Keep the existing path for short or unaligned imported laughs.
                or (clip_id == "laugh" and len(seq) >= 2 * BLOCK_FRAMES and len(seq) % BLOCK_FRAMES == 0)
            )
        )
        if inset_mode:
            from halolive.video import clip_joins

            if len(seq) % BLOCK_FRAMES:
                log.warning("inset_joins skip clip=%s reason=bad_len frames=%d", clip_id, len(seq))
                return 0
            for attempt in range(2):
                with self._lock:
                    anchors = self._join_anchors_locked(allow_motion_preempt=preempt_motion)
                    if anchors is None:
                        blockers = {
                            "stop": self._stop.is_set(),
                            "idle_mode": self._idle_mode,
                            "idle_loop_len": len(self._idle_loop),
                            "has_last_emitted": self._last_emitted_frame is not None,
                            "has_settle": self._settle_chunk is not None,
                            "motion_out_len": len(self._motion_out),
                            "pending_ref": self._pending_ref_image,
                            "speech_in": len(self._speech_in),
                            "speech_out": len(self._speech_out),
                            "rendering_speech": self._rendering_speech,
                            "tts_active": self._tts_active,
                        }
                if anchors is None:
                    log.warning("inset_joins skip clip=%s reason=anchors_none attempt=%d blockers=%s", clip_id, attempt, blockers)
                    return 0
                _, previous, following = anchors
                if following.speech or following.sal1[:4] != b"SAL1":
                    log.warning("inset_joins skip clip=%s reason=non_idle_following", clip_id)
                    return 0
                first = following.sal1[16 : 16 + FRAME_BYTES]
                try:
                    joined = clip_joins.inset_joins(seq, previous.tobytes(), first)
                except (ImportError, AttributeError):
                    log.exception("The optional reaction join requires OpenCV with DIS support")
                    return 0
                if not joined:
                    log.warning(
                        "inset_joins skip clip=%s reason=distance_or_empty d_in=%.2f d_out=%.2f",
                        clip_id,
                        clip_joins._center_luma_diff(previous.tobytes(), seq[0]),
                        clip_joins._center_luma_diff(first, seq[-1]),
                    )
                    return 0
                padded, chunks = _build_chunks(joined)
                with self._lock:
                    now = self._join_anchors_locked(allow_motion_preempt=preempt_motion)
                    if (
                        now is not None
                        and now[0] == anchors[0]
                        and now[1] is anchors[1]
                        and now[2] is anchors[2]
                    ):
                        self._motion_out.clear()
                        self._motion_out.extend(chunks)
                        self._active_clip = clip_id
                        self._last_idle_clip_at = time.monotonic()
                        self._cv.notify_all()
                        self._wake.set()
                        return len(padded)
                    # Only retry once if an idle chunk ticked forward within the same generation.
                    if now is None or now[0] != anchors[0] or attempt == 1:
                        log.warning("inset_joins skip clip=%s reason=anchor_changed attempt=%d", clip_id, attempt)
                        return 0
            return 0

        entry_count = 0
        exit_count = 0
        if bridge > 0 or pose_matched:
            with self._lock:
                prev_flat = (
                    self._last_emitted_frame
                    if self._last_emitted_frame is not None
                    else self._idle_loop_first_frame
                )
                home_flat = self._idle_loop_first_frame

            entry: list[bytes] = []
            if prev_flat is not None and prev_flat.size == FRAME_H * FRAME_W * 3:
                if pose_matched:
                    p_prev = extract_frame_pose(prev_flat.reshape(FRAME_H, FRAME_W, 3))
                    p_first = extract_frame_pose(
                        np.frombuffer(seq[0], dtype=np.uint8).reshape(FRAME_H, FRAME_W, 3)
                    )
                    d_in = pose_distance(p_prev, p_first)
                    if d_in >= 0.45:
                        entry = self._smooth_blend_frames(prev_flat, seq[0], 2)
                else:
                    entry = self._smooth_blend_frames(prev_flat, seq[0], bridge)

            exit_frames: list[bytes] = []
            if home_flat is not None and home_flat.size == FRAME_H * FRAME_W * 3:
                last_src = np.frombuffer(seq[-1], dtype=np.uint8)
                if last_src.size == home_flat.size:
                    if pose_matched:
                        p_last = extract_frame_pose(last_src.reshape(FRAME_H, FRAME_W, 3))
                        p_home = extract_frame_pose(home_flat.reshape(FRAME_H, FRAME_W, 3))
                        d_out = pose_distance(p_last, p_home)
                        if d_out >= 0.45:
                            exit_frames = self._smooth_blend_frames(last_src, home_flat.tobytes(), 2)
                    else:
                        exit_frames = self._smooth_blend_frames(last_src, home_flat.tobytes(), bridge)
            entry_count = len(entry)
            exit_count = len(exit_frames)
            seq = entry + seq + exit_frames

        padded, chunks = _build_chunks(seq, entry_count=entry_count, exit_count=exit_count)
        with self._lock:
            self._motion_out.clear()
            self._motion_out.extend(chunks)
            self._active_clip = clip_id
            self._last_idle_clip_at = time.monotonic()
            self._cv.notify_all()
        self._wake.set()
        return len(padded)

    def _maybe_schedule_idle_clip_locked(self) -> None:
        if (
            self._idle_clip_provider is None
            or self._idle_clip_interval_s <= 0.0
            or self._stop.is_set()
        ):
            return
        now = time.monotonic()
        if (
            self._fetching_idle_clip
            or self._motion_out
            or self._speech_in
            or self._speech_out
            or self._rendering_speech
            or (now - self._last_idle_clip_at) < self._idle_clip_interval_s
        ):
            return
        self._fetching_idle_clip = True

        def _worker_fetch() -> None:
            try:
                provided = self._idle_clip_provider() if self._idle_clip_provider else None
                if not provided or self._stop.is_set():
                    with self._lock:
                        self._last_idle_clip_at = time.monotonic()
                    return
                if len(provided) == 3:
                    cid, frames, pose_matched = provided
                else:
                    cid, frames = provided
                    pose_matched = False
                with self._lock:
                    if self._speech_in or self._speech_out or self._rendering_speech or self._motion_out:
                        self._last_idle_clip_at = time.monotonic()
                        return
                self.enqueue_motion_clip(frames, cid, pose_matched=bool(pose_matched))
            except Exception:
                with self._lock:
                    self._last_idle_clip_at = time.monotonic()
            finally:
                with self._lock:
                    self._fetching_idle_clip = False

        threading.Thread(target=_worker_fetch, daemon=True, name="halolive-idle-clip").start()

    def reload_reference(self, image_path: str) -> None:
        """Request worker thread to swap portrait reference and rebuild idle loop."""
        with self._lock:
            self._pending_ref_image = str(image_path)
            self._motion_out.clear()
            self._settle_chunk = None
            self._active_clip = None
            self._in_speech_utterance = False
            self._cv.notify_all()
        self._wake.set()

    def barge_in(self) -> int:
        """Drop all pending speech PCM and unplayed speech SAL1 chunks."""
        with self._lock:
            self._generation += 1
            dropped = len(self._speech_in) + len(self._speech_out)
            self._open_streams.clear()
            self._speech_in.clear()
            self._speech_out.clear()
            if hasattr(self, "_listen_in"):
                self._listen_in.clear()
            if hasattr(self, "_listen_out"):
                self._listen_out.clear()
            self._motion_out.clear()
            self._active_clip = None
            self._settle_chunk = None
            self._in_speech_utterance = False
            self._cv.notify_all()
        self._wake.set()
        return dropped

    def queued_speech_chunks(self) -> int:
        with self._lock:
            return len(self._speech_out)

    def next_chunk(self, *, timeout: float = 15.0) -> MediaChunk:
        """Return next speech SAL1 chunk if queued, else an animated idle chunk."""
        wait_deadline = time.monotonic() + min(timeout, 2.5)
        with self._cv:
            while not self._stop.is_set():
                gen = self._generation
                while self._speech_out and self._speech_out[0][0] != gen:
                    self._speech_out.popleft()
                while self._speech_in and self._speech_in[0][0] != gen:
                    self._speech_in.popleft()
                if self._speech_out:
                    _g, chunk = self._speech_out.popleft()
                    self._motion_out.clear()
                    self._active_clip = None
                    self._last_idle_clip_at = time.monotonic()
                    self._last_emitted_frame = self._record_chunk_tail(chunk)
                    self._cv.notify_all()
                    self._wake.set()
                    return chunk
                # Wait briefly for pending speech rendering instead of stacking an
                # idle chunk ahead of speech in the gateway playback queue.
                if self._speech_in or self._rendering_speech or self._open_streams:
                    rem = wait_deadline - time.monotonic()
                    if rem > 0:
                        self._cv.wait(timeout=min(rem, 0.05))
                        continue
                break
            if self._motion_out:
                clip_id, chunk = self._motion_out.popleft()
                self._active_clip = clip_id
                self._last_emitted_frame = self._record_chunk_tail(chunk)
                return chunk
            if getattr(self, "_listen_out", None):
                chunk = self._listen_out.popleft()
                self._active_clip = "reactive:listen"
                self._last_idle_clip_at = time.monotonic()
                self._last_emitted_frame = self._record_chunk_tail(chunk)
                self._wake.set()
                return chunk
            self._active_clip = None
            if self._settle_chunk is not None:
                chunk = self._settle_chunk
                self._settle_chunk = None
                self._idle_loop_idx = 0
                self._last_idle_chunk = chunk
                self._last_emitted_frame = self._record_chunk_tail(chunk)
                return chunk
            if self._idle_loop:
                self._maybe_schedule_idle_clip_locked()
                chunk = self._idle_loop[self._idle_loop_idx]
                self._idle_loop_idx = (self._idle_loop_idx + 1) % len(self._idle_loop)
                self._last_idle_chunk = chunk
                self._last_emitted_frame = self._record_chunk_tail(chunk)
                return chunk
            if self._idle_out:
                chunk = self._idle_out.popleft()
                self._last_idle_chunk = chunk
                self._last_emitted_frame = self._record_chunk_tail(chunk)
                self._wake.set()
                return chunk
            if self._last_idle_chunk is not None:
                self._wake.set()
                self._last_emitted_frame = self._record_chunk_tail(self._last_idle_chunk)
                return self._last_idle_chunk

        # Startup cold path: wait briefly for first idle chunk to finish rendering.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.wait_ready(timeout=max(0.1, deadline - time.monotonic()))
            with self._lock:
                if self._speech_out:
                    _g, chunk = self._speech_out.popleft()
                    return chunk
                if self._idle_loop:
                    chunk = self._idle_loop[self._idle_loop_idx]
                    self._idle_loop_idx = (self._idle_loop_idx + 1) % len(self._idle_loop)
                    self._last_idle_chunk = chunk
                    return chunk
                if self._idle_out:
                    chunk = self._idle_out.popleft()
                    self._last_idle_chunk = chunk
                    return chunk
            self._wake.set()
            time.sleep(0.02)
        raise TimeoutError("AvatarForcing worker produced no chunks before timeout")

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            self._cv.notify_all()
        self._wake.set()
        self._thread.join(timeout=5.0)

    def _run_loop(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_device(0)
        except Exception:
            pass
        try:
            runner = self._runner_factory()
        except Exception as exc:
            self._init_error = exc
            self._ready.set()
            log.exception("AvatarForcing worker init failed")
            return

        try:
            self._build_idle_state(runner)
        except Exception as exc:
            self._init_error = exc
            self._ready.set()
            log.exception("AvatarForcing worker initial idle block failed")
            return

        self._ready.set()

        while not self._stop.is_set():
            speech_item = None
            listen_item = None
            need_idle = False
            reload_ref: str | None = None
            with self._lock:
                gen = self._generation
                if self._pending_ref_image:
                    reload_ref = self._pending_ref_image
                    self._pending_ref_image = None
                while self._speech_in and self._speech_in[0][0] != gen:
                    self._speech_in.popleft()
                if self._speech_in and len(self._speech_out) < self._max_speech_chunks:
                    speech_item = self._speech_in.popleft()
                    self._rendering_speech = True
                elif (
                    self._reactive_enabled
                    and self._listen_in
                    and self._tts_active == 0
                    and len(self._listen_out) < 2
                ):
                    now_m = time.monotonic()
                    while self._listen_in and (now_m - self._listen_in[0][0]) > 1.8:
                        self._listen_in.popleft()
                    if self._listen_in:
                        listen_item = self._listen_in.popleft()
                elif (
                    self._idle_mode == "live"
                    and self._tts_active == 0
                    and len(self._idle_out) < self._max_idle_chunks
                ):
                    need_idle = True

            if reload_ref is not None and hasattr(runner, "set_reference"):
                try:
                    runner.set_reference(reload_ref)
                    if hasattr(runner, "prime"):
                        runner.prime(decode=False)
                    self._build_idle_state(runner)
                except Exception:
                    log.exception("Failed to reload AvatarForcing portrait %s", reload_ref)
                continue

            if speech_item is not None:
                try:
                    item_gen, pcm44, pcm16 = speech_item
                    self._process_speech(runner, item_gen, pcm44, pcm16)
                finally:
                    with self._lock:
                        self._rendering_speech = False
                        self._cv.notify_all()
                continue

            if listen_item is not None:
                try:
                    _ts, user_pcm16, user_rgb = listen_item
                    chunk = self._render_reactive_listen_block(runner, user_pcm16, user_rgb)
                    if chunk is not None:
                        with self._lock:
                            if not self._speech_in and not self._speech_out:
                                self._listen_out.append(chunk)
                                self._cv.notify_all()
                except Exception:
                    log.debug("Reactive listen block skipped", exc_info=True)
                continue

            if need_idle:
                chunk = self._render_idle_block(runner)
                with self._lock:
                    # Only cache idle if no speech arrived while rendering
                    self._idle_out.append(chunk)
                    self._last_idle_chunk = chunk
                continue

            self._wake.wait(timeout=0.5)
            self._wake.clear()

    def _render_reactive_listen_block(
        self,
        runner: VideoBlockRunner,
        user_pcm16: np.ndarray,
        user_frame_rgb: np.ndarray | None = None,
    ) -> MediaChunk | None:
        t0 = time.perf_counter()
        wa_avatar, self._silence_phase = runner.silence_slice(self._silence_phase, BLOCK_FRAMES)
        user_wa = runner.encode_audio_16k(user_pcm16)
        if user_wa.shape[1] < BLOCK_FRAMES:
            tail, _ = runner.silence_slice(0, BLOCK_FRAMES - user_wa.shape[1])
            import torch

            user_wa = torch.cat([user_wa, tail], dim=1)
        user_wa = user_wa[:, :BLOCK_FRAMES, :]
        user_motion = None
        if user_frame_rgb is not None and hasattr(runner, "encode_user_frame_motion"):
            try:
                user_motion = runner.encode_user_frame_motion(
                    user_frame_rgb, repeat_frames=BLOCK_FRAMES
                )
            except Exception:
                user_motion = None
        try:
            rgb_u8, st = runner.step_block(
                wa_avatar,
                user_wa_10=user_wa,
                user_motion_10=user_motion,
                reactive=True,
                block_idx=self._block_idx,
            )
        except TypeError:
            # Backward compatibility with mock test runners that lack reactive kwargs.
            rgb_u8, st = runner.step_block(wa_avatar, block_idx=self._block_idx)
        self._block_idx += 1
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with self._lock:
            self._reactive_blocks += 1
            self._last_reactive_ms = elapsed_ms
            self._last_reactive_at = time.monotonic()
        self.last_stats = {
            "total_s": getattr(st, "total_s", None),
            "fps": getattr(st, "fps", None),
            "decode_s": getattr(st, "decode_s", None),
            "flow_s": getattr(st, "flow_s", None),
            "reactive": True,
        }
        frames = [rgb_u8[i].tobytes() for i in range(BLOCK_FRAMES)]
        silence44 = b"\x00" * BLOCK_PCM44_BYTES
        return MediaChunk(
            sal1=pack_sal1(frames, silence44, speech=False),
            speech=False,
            lip_sync=True,
            backend="rocm",
            amd_verified=False,
            note="reactive:listen",
            n_frames=BLOCK_FRAMES,
        )

    def _process_speech(
        self, runner: VideoBlockRunner, item_gen: int, pcm44: bytes, pcm16: np.ndarray
    ) -> None:
        n_blocks = len(pcm44) // BLOCK_PCM44_BYTES
        feats = runner.encode_audio_16k(pcm16)
        need_frames = n_blocks * BLOCK_FRAMES
        if feats.shape[1] < need_frames:
            tail, self._silence_phase = runner.silence_slice(
                self._silence_phase, need_frames - feats.shape[1]
            )
            import torch

            feats = torch.cat([feats, tail], dim=1)
        feats = feats[:, :need_frames, :]
        shift = int(getattr(runner, "audio_shift_frames", 0) or 0)
        if shift > 0 and feats.shape[1] > 1:
            import torch

            k = min(shift, feats.shape[1])
            pad = feats[:, :1, :].repeat(1, k, 1)
            feats = torch.cat([pad, feats[:, :-k, :]], dim=1)
        elif shift < 0 and feats.shape[1] > 1:
            import torch

            k = min(-shift, feats.shape[1])
            pad = feats[:, -1:, :].repeat(1, k, 1)
            feats = torch.cat([feats[:, k:, :], pad], dim=1)

        for b in range(n_blocks):
            with self._lock:
                while (
                    self._tts_active > 0
                    and len(self._speech_out) >= 2
                    and item_gen == self._generation
                    and not self._stop.is_set()
                ):
                    self._cv.wait(timeout=0.05)
                if item_gen != self._generation or self._stop.is_set():
                    return
            wa_blk = feats[:, b * BLOCK_FRAMES : (b + 1) * BLOCK_FRAMES, :]
            rgb_u8, st = runner.step_block(wa_blk, block_idx=self._block_idx)
            self._block_idx += 1
            self.last_stats = {
                "total_s": getattr(st, "total_s", None),
                "fps": getattr(st, "fps", None),
                "decode_s": getattr(st, "decode_s", None),
                "flow_s": getattr(st, "flow_s", None),
            }
            frames = [rgb_u8[i].tobytes() for i in range(BLOCK_FRAMES)]
            if b == 0 and not getattr(self, "_in_speech_utterance", False):
                with self._lock:
                    onset_prev = self._last_emitted_frame
                    use_flow_onset = bool(getattr(self, "_flow_onset", False))
                if use_flow_onset and onset_prev is not None:
                    from halolive.video.clip_joins import inset_entry_join

                    frames = inset_entry_join(frames, onset_prev.tobytes(), count=4)
                self._in_speech_utterance = True
            pcm_slice = pcm44[b * BLOCK_PCM44_BYTES : (b + 1) * BLOCK_PCM44_BYTES]
            chunk = MediaChunk(
                sal1=pack_sal1(frames, pcm_slice, speech=True),
                speech=True,
                lip_sync=True,
                backend="rocm",
                amd_verified=False,
                note="AvatarForcing 25 fps lip-sync",
                n_frames=BLOCK_FRAMES,
            )
            with self._lock:
                if item_gen != self._generation:
                    return
                self._speech_out.append((item_gen, chunk))
                self._cv.notify_all()
            if b == n_blocks - 1:
                with self._lock:
                    need_settle = (
                        self._idle_mode == "loop"
                        and self._idle_loop_first_frame is not None
                        and not self._speech_in
                        and not self._open_streams
                        and item_gen == self._generation
                    )
                    dst_frame = self._idle_loop_first_frame
                    use_flow_settle = bool(getattr(self, "_flow_settle", False))
                if need_settle and dst_frame is not None:
                    src = np.asarray(rgb_u8[-1], dtype=np.uint8).reshape(-1)
                    if src.size == dst_frame.size:
                        if use_flow_settle:
                            from halolive.video.clip_joins import flow_bridge

                            blend_frames = flow_bridge(src.tobytes(), dst_frame.tobytes(), BLOCK_FRAMES)
                        else:
                            blend_frames = self._smooth_blend_frames(src, dst_frame.tobytes(), BLOCK_FRAMES)
                        silence44 = b"\x00" * BLOCK_PCM44_BYTES
                        settle = MediaChunk(
                            sal1=pack_sal1(blend_frames, silence44, speech=False),
                            speech=False,
                            lip_sync=True,
                            backend="rocm",
                            amd_verified=False,
                            note="AvatarForcing flow-aligned speech-to-idle settle"
                            if use_flow_settle
                            else "AvatarForcing CPU smoothstep speech-to-idle settle",
                            n_frames=BLOCK_FRAMES,
                        )
                        with self._lock:
                            if not self._speech_in and item_gen == self._generation:
                                self._settle_chunk = settle
                with self._lock:
                    turn_done = (
                        not self._speech_in
                        and not self._open_streams
                        and item_gen == self._generation
                    )
                if turn_done:
                    self._in_speech_utterance = False
                    if hasattr(runner, "maybe_reanchor_idle"):
                        runner.maybe_reanchor_idle(threshold=600)

    def _render_idle_frames(self, runner: VideoBlockRunner) -> tuple[list[bytes], MediaChunk]:
        wa_blk, self._silence_phase = runner.silence_slice(self._silence_phase, BLOCK_FRAMES)
        rgb_u8, st = runner.step_block(wa_blk, block_idx=self._block_idx)
        self._block_idx += 1
        self.last_stats = {
            "total_s": getattr(st, "total_s", None),
            "fps": getattr(st, "fps", None),
            "decode_s": getattr(st, "decode_s", None),
            "flow_s": getattr(st, "flow_s", None),
        }
        frames = [rgb_u8[i].tobytes() for i in range(BLOCK_FRAMES)]
        silence44 = b"\x00" * BLOCK_PCM44_BYTES
        chunk = MediaChunk(
            sal1=pack_sal1(frames, silence44, speech=False),
            speech=False,
            lip_sync=True,
            backend="rocm",
            amd_verified=False,
            note="AvatarForcing idle pink-noise room tone",
            n_frames=BLOCK_FRAMES,
        )
        return frames, chunk

    def _build_idle_state(self, runner: VideoBlockRunner) -> None:
        if self._idle_mode == "live":
            _frames0, idle0 = self._render_idle_frames(runner)
            with self._lock:
                self._idle_out.clear()
                self._idle_out.append(idle0)
                self._last_idle_chunk = idle0
            return
        rendered = [self._render_idle_frames(runner) for _ in range(self._idle_blocks)]
        loop_chunks = [chunk for _frames, chunk in rendered]
        silence44 = b"\x00" * BLOCK_PCM44_BYTES
        for frames, _chunk in reversed(rendered):
            loop_chunks.append(
                MediaChunk(
                    sal1=pack_sal1(frames[::-1], silence44, speech=False),
                    speech=False,
                    lip_sync=True,
                    backend="rocm",
                    amd_verified=False,
                    note="AvatarForcing idle pink-noise ping-pong loop",
                    n_frames=BLOCK_FRAMES,
                )
            )
        first_frame_bytes = rendered[0][0][0]
        with self._lock:
            self._idle_loop = loop_chunks
            self._idle_loop_idx = 0
            self._idle_loop_first_frame = np.frombuffer(first_frame_bytes, dtype=np.uint8).copy()
            self._last_idle_chunk = loop_chunks[0]

    def _render_idle_block(self, runner: VideoBlockRunner) -> MediaChunk:
        _frames, chunk = self._render_idle_frames(runner)
        return chunk
