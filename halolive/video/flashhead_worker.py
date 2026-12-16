# SPDX-License-Identifier: Apache-2.0
"""Single-thread SoulX-FlashHead-Lite worker producing sample-locked 24-frame SAL1 chunks.

Runs on one dedicated background thread so ``torch.compile`` dynamo caches stay
thread-local and GPU execution never contends across threads.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Protocol

import numpy as np

from halolive.engine.interface import (
    FPS,
    SAMPLES_PER_FRAME,
    MediaChunk,
    pack_sal1,
)
from halolive.video.avatarforcing import shaped_pink_noise

log = logging.getLogger("halolive.flashhead_lite")

FH_BLOCK_FRAMES = 24  # 960 ms @ 25 fps (LTX-VAE 33 frames minus 9 overlap frames)
FH_BLOCK_PCM44_BYTES = FH_BLOCK_FRAMES * SAMPLES_PER_FRAME * 2  # 24 * 1764 * 2 = 84672 bytes
FH_BLOCK_PCM16_SAMPLES = FH_BLOCK_FRAMES * (16000 // FPS)  # 24 * 640 = 15360 samples


class FlashHeadRunnerProtocol(Protocol):
    block_frames: int

    def step_pcm16(
        self, pcm16: np.ndarray, *, sync_timing: bool = False
    ) -> tuple[np.ndarray, dict[str, Any]]: ...

    def step_idle(self) -> tuple[np.ndarray, dict[str, Any]]: ...

    def reset_state(self) -> None: ...


def _sharpen_frames_torch(frames_bhwc: Any, strength: float) -> Any:
    """Apply lightweight GPU 3x3 unsharp mask to (N, H, W, 3) float frames in [0, 255]."""
    if strength <= 0.0:
        return frames_bhwc
    import torch
    import torch.nn.functional as F

    x = frames_bhwc.to(dtype=torch.float32).permute(0, 3, 1, 2)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    blur = F.avg_pool2d(padded, kernel_size=3, stride=1, padding=0)
    sharpened = (x + float(strength) * (x - blur)).clamp(0.0, 255.0)
    return sharpened.permute(0, 2, 3, 1)


class FlashHeadLiteRunner:
    """Thin inference wrapper around ``SoulX-FlashHead`` (``Model_Lite`` + ``VAE_LTX``)."""

    def __init__(
        self,
        image_path: str,
        *,
        repo_dir: str | None = None,
        ckpt_dir: str | None = None,
        wav2vec_dir: str | None = None,
        sampling_steps: int | None = None,
        compile_model: bool | None = None,
        seed: int = 42,
    ) -> None:
        self.image_path = os.path.abspath(image_path)
        if not os.path.exists(self.image_path):
            raise FileNotFoundError(f"FlashHead avatar portrait not found: {self.image_path}")

        self.repo_dir = os.path.expanduser(
            repo_dir or os.environ.get("HALOLIVE_FH_REPO", "~/SoulX-FlashHead")
        )
        self.ckpt_dir = os.path.expanduser(
            ckpt_dir
            or os.environ.get(
                "HALOLIVE_FH_CKPT_DIR",
                "~/halolive-0.2/weights/flashhead/SoulX-FlashHead-1_3B",
            )
        )
        self.wav2vec_dir = os.path.expanduser(
            wav2vec_dir
            or os.environ.get(
                "HALOLIVE_WAV2VEC_DIR",
                "~/halolive-0.2/weights/avatarforcing/wav2vec2-base-960h",
            )
        )
        if sampling_steps is None:
            sampling_steps = int(os.environ.get("HALOLIVE_FH_STEPS", "2"))
        self.sampling_steps = max(1, int(sampling_steps))

        if compile_model is None:
            compile_env = os.environ.get("HALOLIVE_FH_COMPILE", "1").strip().lower()
            compile_model = compile_env not in ("0", "false", "off", "no")
        self.compile_model = bool(compile_model)
        self.seed = int(os.environ.get("HALOLIVE_FH_SEED", str(seed)))
        try:
            self.sharpen_strength = max(
                0.0, float(os.environ.get("HALOLIVE_FH_SHARPEN", "0.15"))
            )
        except ValueError:
            self.sharpen_strength = 0.15

        # Keep clean PyTorch + SDPA path without vLLM/FP8 dependencies.
        os.environ.setdefault("FLASHHEAD_LOSSY_ACCEL", "0")
        if self.repo_dir not in sys.path:
            sys.path.insert(0, self.repo_dir)

        prev_cwd = os.getcwd()
        try:
            # flash_head.inference opens flash_head/configs/infer_params.yaml via relative path.
            os.chdir(self.repo_dir)
            import flash_head.inference as fh_infer
            from flash_head.src.pipeline import flash_head_pipeline

            flash_head_pipeline.COMPILE_MODEL = self.compile_model
            flash_head_pipeline.COMPILE_VAE = self.compile_model

            self._fh_infer = fh_infer
            self.pipe = fh_infer.get_pipeline(
                world_size=1,
                ckpt_dir=self.ckpt_dir,
                model_type="lite",
                wav2vec_dir=self.wav2vec_dir,
            )
            # get_pipeline forces sample_steps=4 for non-pretrained; override cleanly here.
            fh_infer.infer_params["sample_steps"] = self.sampling_steps
            fh_infer.get_base_data(
                self.pipe,
                cond_image_path_or_dir=self.image_path,
                base_seed=self.seed,
                use_face_crop=False,
            )
            params = fh_infer.get_infer_params()
        finally:
            os.chdir(prev_cwd)

        self.sample_rate = int(params.get("sample_rate", 16000))
        self.tgt_fps = int(params.get("tgt_fps", FPS))
        self.cached_audio_duration = int(params.get("cached_audio_duration", 8))
        self.frame_num = int(params.get("frame_num", 33))
        self.motion_frames_num = int(params.get("motion_frames_num", 9))
        self.block_frames = self.frame_num - self.motion_frames_num  # 24
        self._slice_samples = self.block_frames * (self.sample_rate // self.tgt_fps)  # 15360

        self._audio_end_idx = self.cached_audio_duration * self.tgt_fps
        self._audio_start_idx = self._audio_end_idx - self.frame_num
        self._audio_maxlen = self.sample_rate * self.cached_audio_duration
        self._audio_dq: deque[float] = deque(
            [0.0] * self._audio_maxlen, maxlen=self._audio_maxlen
        )
        self._idle_step_idx = 0

    def warmup(self, rounds: int = 2) -> None:
        """Warm up torch.compile graphs on idle slices, then reset motion state."""
        for _ in range(max(1, rounds)):
            self.step_idle()
        self.reset_state()

    def step_pcm16(
        self, pcm16: np.ndarray, *, sync_timing: bool = False
    ) -> tuple[np.ndarray, dict[str, Any]]:
        import torch

        t0 = time.perf_counter()
        arr = np.asarray(pcm16, dtype=np.float32).reshape(-1)
        if len(arr) < self._slice_samples:
            arr = np.pad(arr, (0, self._slice_samples - len(arr)))
        elif len(arr) > self._slice_samples:
            arr = arr[: self._slice_samples]

        self._audio_dq.extend(arr.tolist())
        audio_array = np.asarray(self._audio_dq, dtype=np.float32)

        emb = self._fh_infer.get_audio_embedding(
            self.pipe,
            audio_array,
            self._audio_start_idx,
            self._audio_end_idx,
        )
        video = self._fh_infer.run_pipeline(self.pipe, emb)
        if sync_timing and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        new_frames = _sharpen_frames_torch(
            video[self.motion_frames_num :], self.sharpen_strength
        )
        rgb24 = new_frames.clamp(0, 255).to(torch.uint8).cpu().numpy()
        n_out = int(rgb24.shape[0])
        stats = {
            "backend": "flashhead_lite",
            "sampling_steps": self.sampling_steps,
            "compiled": self.compile_model,
            "frames": n_out,
            "total_s": round(elapsed, 4),
            "fps": round(n_out / max(elapsed, 1e-6), 2),
        }
        return rgb24, stats

    def step_idle(self) -> tuple[np.ndarray, dict[str, Any]]:
        noise = shaped_pink_noise(
            self._slice_samples,
            sample_rate=self.sample_rate,
            level_dbfs=-50.0,
            seed=42 + self._idle_step_idx,
        )
        self._idle_step_idx += 1
        return self.step_pcm16(noise)

    def reset_state(self) -> None:
        self._audio_dq = deque([0.0] * self._audio_maxlen, maxlen=self._audio_maxlen)
        self._idle_step_idx = 0
        self.pipe.reset_person_name()


class FlashHeadLiteWorker:
    """Thread-safe speech-to-SAL1 queue backed by a ``FlashHeadLiteRunner``."""

    def __init__(
        self,
        runner_factory: Callable[[], FlashHeadRunnerProtocol],
        *,
        idle_mode: str = "loop",
        idle_blocks: int = 2,
    ) -> None:
        self._runner_factory = runner_factory
        self._idle_mode = idle_mode
        self._idle_blocks = max(1, int(idle_blocks))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._generation = 0
        self._pending: queue.Queue[tuple[int, bytes, np.ndarray, str]] = queue.Queue()
        self._out_chunks: deque[tuple[int, MediaChunk]] = deque()
        self._settle_chunks: deque[MediaChunk] = deque()
        self._idle_loop: list[MediaChunk] = []
        self._idle_loop_seq: list[int] = [0]
        self._idle_loop_pos = 0
        self._last_speech_frame: np.ndarray | None = None
        self._was_speaking = False
        self._reset_needed = False

        self._tts_priority_depth = 0
        self._last_stats: dict[str, Any] = {}
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._stop = False
        self._runner: FlashHeadRunnerProtocol | None = None

        self._thread = threading.Thread(
            target=self._run_loop, name="halolive-flashhead-lite", daemon=True
        )
        self._thread.start()

    def wait_ready(self, timeout: float | None = None) -> None:
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("FlashHead-Lite worker did not finish warming up in time")
        if self._init_error is not None:
            raise RuntimeError(
                f"FlashHead-Lite worker failed to initialize: {self._init_error}"
            ) from self._init_error

    @property
    def last_stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_stats)

    def queued_speech_chunks(self) -> int:
        with self._lock:
            gen = self._generation
            out_n = sum(1 for g, _ in self._out_chunks if g == gen)
        return out_n + self._pending.qsize()

    @contextmanager
    def prioritize_tts(self):
        with self._lock:
            self._tts_priority_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._tts_priority_depth = max(0, self._tts_priority_depth - 1)
                self._cond.notify_all()

    def enqueue_speech(
        self,
        pcm_44k_s16le: bytes,
        pcm_16k_f32: np.ndarray,
        *,
        note: str = "Kokoro-82M + FlashHead-Lite 25 fps lip-sync",
    ) -> int:
        self.wait_ready()
        if not pcm_44k_s16le:
            return 0
        rem44 = len(pcm_44k_s16le) % FH_BLOCK_PCM44_BYTES
        if rem44:
            pcm_44k_s16le = pcm_44k_s16le + (b"\x00" * (FH_BLOCK_PCM44_BYTES - rem44))
        n_blocks = len(pcm_44k_s16le) // FH_BLOCK_PCM44_BYTES
        target_16k = n_blocks * FH_BLOCK_PCM16_SAMPLES
        arr16 = np.asarray(pcm_16k_f32, dtype=np.float32).reshape(-1)
        if len(arr16) < target_16k:
            arr16 = np.pad(arr16, (0, target_16k - len(arr16)))
        elif len(arr16) > target_16k:
            arr16 = arr16[:target_16k]
        with self._lock:
            gen = self._generation
        self._pending.put((gen, pcm_44k_s16le, arr16, note))
        with self._lock:
            self._cond.notify_all()
        return n_blocks * FH_BLOCK_FRAMES

    def barge_in(self) -> int:
        with self._lock:
            dropped = len(self._out_chunks) + self._pending.qsize()
            self._generation += 1
            self._out_chunks.clear()
            self._settle_chunks.clear()
            self._last_speech_frame = None
            self._was_speaking = False
            self._reset_needed = True
            while not self._pending.empty():
                try:
                    self._pending.get_nowait()
                except queue.Empty:
                    break
            self._cond.notify_all()
        return dropped

    def next_chunk(self) -> MediaChunk:
        self.wait_ready()
        with self._lock:
            gen = self._generation
            while self._out_chunks and self._out_chunks[0][0] != gen:
                self._out_chunks.popleft()
            if self._out_chunks:
                _, chunk = self._out_chunks.popleft()
                self._was_speaking = True
                return chunk

            # If an utterance just became queued in _pending, wait briefly so speech
            # starts cleanly without injecting a full 0.96s idle block ahead of it.
            if not self._pending.empty() and not self._stop:
                deadline = time.monotonic() + 2.0
                while (
                    not self._out_chunks
                    and not self._pending.empty()
                    and not self._stop
                    and time.monotonic() < deadline
                ):
                    rem = deadline - time.monotonic()
                    if rem > 0:
                        self._cond.wait(timeout=min(0.05, rem))
                while self._out_chunks and self._out_chunks[0][0] != self._generation:
                    self._out_chunks.popleft()
                if self._out_chunks:
                    _, chunk = self._out_chunks.popleft()
                    self._was_speaking = True
                    return chunk

            if self._was_speaking and not self._settle_chunks and self._last_speech_frame is not None:
                self._was_speaking = False
                self._enqueue_idle_settle_locked()

            if self._settle_chunks:
                return self._settle_chunks.popleft()

            return self._next_idle_chunk_locked()

    def shutdown(self) -> None:
        self._stop = True
        with self._lock:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _next_idle_chunk_locked(self) -> MediaChunk:
        if not self._idle_loop:
            raise RuntimeError("FlashHead-Lite idle loop is not initialized")
        seq = self._idle_loop_seq
        pos = self._idle_loop_pos % len(seq)
        self._idle_loop_pos = (pos + 1) % len(seq)
        return self._idle_loop[seq[pos]]

    def _enqueue_idle_settle_locked(self) -> None:
        anchor = self._last_speech_frame
        self._last_speech_frame = None
        if anchor is None or not self._idle_loop:
            return
        idle_chunk = self._next_idle_chunk_locked()
        sal1_body = idle_chunk.sal1[16:]
        idle_rgb_len = FH_BLOCK_FRAMES * 512 * 512 * 3
        idle_frames_arr = np.frombuffer(
            sal1_body[:idle_rgb_len], dtype=np.uint8
        ).reshape(FH_BLOCK_FRAMES, 512, 512, 3)

        blend_n = min(12, FH_BLOCK_FRAMES)
        frames: list[bytes] = []
        anchor_f = anchor.astype(np.float32)
        for i in range(FH_BLOCK_FRAMES):
            if i < blend_n:
                t = (i + 1) / float(blend_n)
                alpha = t * t * (3.0 - 2.0 * t)
                blended = ((1.0 - alpha) * anchor_f + alpha * idle_frames_arr[i].astype(np.float32))
                frames.append(np.clip(blended, 0.0, 255.0).astype(np.uint8).tobytes())
            else:
                frames.append(idle_frames_arr[i].tobytes())
        sal1 = pack_sal1(frames, b"\x00\x00" * (FH_BLOCK_PCM44_BYTES // 2), speech=False)
        self._settle_chunks.append(
            MediaChunk(
                sal1=sal1,
                speech=False,
                lip_sync=True,
                backend="rocm",
                amd_verified=False,
                note="FlashHead-Lite idle settle",
                n_frames=FH_BLOCK_FRAMES,
            )
        )

    def _build_idle_loop(self, runner: FlashHeadRunnerProtocol) -> None:
        chunks: list[MediaChunk] = []
        silence_pcm = b"\x00\x00" * (FH_BLOCK_PCM44_BYTES // 2)
        for idx in range(self._idle_blocks):
            rgb24, stats = runner.step_idle()
            frames = [np.ascontiguousarray(rgb24[f]).tobytes() for f in range(FH_BLOCK_FRAMES)]
            chunks.append(
                MediaChunk(
                    sal1=pack_sal1(frames, silence_pcm, speech=False),
                    speech=False,
                    lip_sync=True,
                    backend="rocm",
                    amd_verified=False,
                    note="FlashHead-Lite idle loop",
                    n_frames=FH_BLOCK_FRAMES,
                )
            )
            with self._lock:
                self._last_stats = stats
            log.info(
                "Idle loop block %d/%d warmed (%s, %s fps)",
                idx + 1,
                self._idle_blocks,
                stats.get("total_s"),
                stats.get("fps"),
            )
        runner.reset_state()
        n = len(chunks)
        seq = list(range(n)) + list(range(n - 2, 0, -1)) if n > 2 else list(range(n))
        with self._lock:
            self._idle_loop = chunks
            self._idle_loop_seq = seq
            self._idle_loop_pos = 0

    def _run_loop(self) -> None:
        try:
            runner = self._runner_factory()
            self._runner = runner
            self._build_idle_loop(runner)
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            log.exception("FlashHead-Lite worker init failed")
            return
        self._ready.set()

        while not self._stop:
            with self._lock:
                if self._reset_needed:
                    self._reset_needed = False
                    do_reset = True
                else:
                    do_reset = False
                pause_for_tts = self._tts_priority_depth > 0
            if do_reset:
                runner.reset_state()

            if pause_for_tts:
                with self._lock:
                    self._cond.wait(timeout=0.05)
                continue

            try:
                item = self._pending.get(timeout=0.05)
            except queue.Empty:
                continue

            gen, pcm44, arr16, note = item
            n_blocks = len(pcm44) // FH_BLOCK_PCM44_BYTES
            for b in range(n_blocks):
                if self._stop:
                    return
                with self._lock:
                    if gen != self._generation:
                        break
                p44 = pcm44[b * FH_BLOCK_PCM44_BYTES : (b + 1) * FH_BLOCK_PCM44_BYTES]
                p16 = arr16[b * FH_BLOCK_PCM16_SAMPLES : (b + 1) * FH_BLOCK_PCM16_SAMPLES]
                rgb24, stats = runner.step_pcm16(p16, sync_timing=True)
                frames = [np.ascontiguousarray(rgb24[f]).tobytes() for f in range(FH_BLOCK_FRAMES)]
                chunk = MediaChunk(
                    sal1=pack_sal1(frames, p44, speech=True),
                    speech=True,
                    lip_sync=True,
                    backend="rocm",
                    amd_verified=False,
                    note=note,
                    n_frames=FH_BLOCK_FRAMES,
                )
                with self._lock:
                    if gen != self._generation:
                        break
                    self._out_chunks.append((gen, chunk))
                    self._last_speech_frame = np.ascontiguousarray(rgb24[-1])
                    self._last_stats = stats
                    self._cond.notify_all()
            else:
                if self._pending.empty():
                    runner.reset_state()
