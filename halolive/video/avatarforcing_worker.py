# SPDX-License-Identifier: Apache-2.0
"""Single-thread AvatarForcing worker producing sample-locked 10-frame SAL1 chunks.

Runs on one dedicated background thread so ``torch.compile`` dynamo caches stay
thread-local and GPU execution never contends across threads.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Protocol

import numpy as np

from halolive.engine.interface import (
    FPS,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    MediaChunk,
    pack_sal1,
)
from halolive.video.avatarforcing import DEFAULT_BLOCK_FRAMES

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
        """Queue speech PCM for lip-synced rendering; returns total speech frames."""
        if len(pcm_44k) % 2 != 0:
            raise ValueError("pcm_44k byte length must be even")
        # Pad 44.1 kHz PCM to a whole number of 10-frame (400 ms) blocks so
        # every SAL1 chunk is sample-locked.
        rem44 = len(pcm_44k) % BLOCK_PCM44_BYTES
        if rem44:
            pcm_44k = pcm_44k + bytes(BLOCK_PCM44_BYTES - rem44)
        n_blocks = max(1, len(pcm_44k) // BLOCK_PCM44_BYTES)
        need16 = n_blocks * BLOCK_PCM16_SAMPLES
        arr16 = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr16.size < need16:
            arr16 = np.pad(arr16, (0, need16 - arr16.size))
        else:
            arr16 = arr16[:need16]

        with self._lock:
            gen = self._generation
            self._settle_chunk = None
            self._motion_out.clear()
            self._active_clip = None
            self._speech_in.append((gen, pcm_44k, arr16))
            self._last_note = note
            self._cv.notify_all()
        self._wake.set()
        return n_blocks * BLOCK_FRAMES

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

    def enqueue_motion_clip(
        self,
        frames_rgb24: list[bytes],
        clip_id: str,
        *,
        smooth_bridge: int = 5,
        pose_matched: bool = False,
    ) -> int:
        """Queue pre-rendered 512x512 RGB24 frames as 10-frame silent SAL1 chunks.

        When ``pose_matched=True`` (LivePortrait clips that enter and exit cleanly on
        the canonical neutral pose), skip full-frame cross-fades when entry/exit poses
        match closely, and trim excess frames rather than padding repeated frozen tails.
        """
        if not frames_rgb24:
            return 0
        from halolive.engine.interface import FRAME_H, FRAME_W
        from halolive.video.pose_match import extract_frame_pose, pose_distance

        seq: list[bytes] = list(frames_rgb24)
        bridge = 2 if pose_matched else max(0, int(smooth_bridge))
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
            seq = entry + seq + exit_frames

        padded = seq
        rem = len(padded) % BLOCK_FRAMES
        if rem:
            if pose_matched and len(padded) > BLOCK_FRAMES:
                # Trim tail to exact block boundary instead of repeating frozen frames.
                padded = padded[: len(padded) - rem]
            else:
                padded.extend([padded[-1]] * (BLOCK_FRAMES - rem))
        silence44 = b"\x00" * BLOCK_PCM44_BYTES
        chunks: list[tuple[str, MediaChunk]] = []
        for idx in range(0, len(padded), BLOCK_FRAMES):
            blk = padded[idx : idx + BLOCK_FRAMES]
            chunks.append(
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
            self._cv.notify_all()
        self._wake.set()

    def barge_in(self) -> int:
        """Drop all pending speech PCM and unplayed speech SAL1 chunks."""
        with self._lock:
            self._generation += 1
            dropped = len(self._speech_in) + len(self._speech_out)
            self._speech_in.clear()
            self._speech_out.clear()
            self._motion_out.clear()
            self._active_clip = None
            self._settle_chunk = None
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
                if self._speech_in or self._rendering_speech:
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

            if need_idle:
                chunk = self._render_idle_block(runner)
                with self._lock:
                    # Only cache idle if no speech arrived while rendering
                    self._idle_out.append(chunk)
                    self._last_idle_chunk = chunk
                continue

            self._wake.wait(timeout=0.5)
            self._wake.clear()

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
                        and item_gen == self._generation
                    )
                    dst_frame = self._idle_loop_first_frame
                if need_settle and dst_frame is not None:
                    src = np.asarray(rgb_u8[-1], dtype=np.uint8).reshape(-1).astype(np.float32)
                    dst = dst_frame.astype(np.float32)
                    if src.size == dst.size:
                        blend_frames: list[bytes] = []
                        for i in range(BLOCK_FRAMES):
                            t = (i + 1) / float(BLOCK_FRAMES + 1)
                            alpha = t * t * (3.0 - 2.0 * t)
                            frame = np.clip(src * (1.0 - alpha) + dst * alpha, 0.0, 255.0).round().astype(np.uint8)
                            blend_frames.append(frame.tobytes())
                        silence44 = b"\x00" * BLOCK_PCM44_BYTES
                        settle = MediaChunk(
                            sal1=pack_sal1(blend_frames, silence44, speech=False),
                            speech=False,
                            lip_sync=True,
                            backend="rocm",
                            amd_verified=False,
                            note="AvatarForcing CPU smoothstep speech-to-idle settle",
                            n_frames=BLOCK_FRAMES,
                        )
                        with self._lock:
                            if not self._speech_in and item_gen == self._generation:
                                self._settle_chunk = settle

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
