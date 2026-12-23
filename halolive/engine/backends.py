# SPDX-License-Identifier: Apache-2.0
"""Mock, CPU, and ROCm backends.

`mock` and `cpu` emit synthetic frames and a tone so the turn loop, barge-in,
and SAL1 wire format can be tested on a machine with no GPU. They do not run
Drama 3, FlashHead, Parakeet, or any other neural model.

`rocm` loads Parakeet and Kokoro on first use when HIP is visible. Without
that GPU the same methods raise BackendNotReady. A successful import is not a
measurement, and lip_sync stays false.
"""

from __future__ import annotations

import atexit
import io
import logging
import math
import os
import random
import socket
import struct
import threading
import wave
from pathlib import Path
from typing import Any

from halolive.engine.interface import (
    FPS,
    FRAME_BYTES,
    FRAME_H,
    FRAME_W,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    BackendNotReady,
    EngineBackend,
    EngineError,
    MediaChunk,
    pack_sal1,
)

log = logging.getLogger(__name__)

MOODS = ("warm", "curious", "playful", "excited", "soft", "thoughtful")

_MOOD_ALIASES = {
    "smile": "warm",
    "happy": "warm",
    "calm": "soft",
    "tender": "soft",
    "gentle": "soft",
    "quiet": "soft",
    "neutral": "warm",
    "think": "thoughtful",
    "thinking": "thoughtful",
    "reflective": "thoughtful",
    "pensive": "thoughtful",
    "intrigued": "curious",
    "wondering": "curious",
    "smug": "playful",
    "laugh": "playful",
    "amused": "playful",
    "teasing": "playful",
    "chuckle": "playful",
    "amped": "excited",
    "delighted": "excited",
    "enthusiastic": "excited",
    "energized": "excited",
}


def normalize_mood(raw: Any) -> str:
    """Map SparkLive mood/register dicts or alias strings onto Halo Live's MOODS."""
    if isinstance(raw, dict):
        for k in ("mood", "register", "voice_register", "tone", "name"):
            val = raw.get(k)
            if val is not None and str(val).strip():
                raw = val
                break
        else:
            raw = ""
    key = str(raw or "").strip().lower()
    if not key:
        return "warm"
    mapped = _MOOD_ALIASES.get(key, key)
    return mapped if mapped in MOODS else "warm"


_MOOD_TO_IDLE_CLIP: dict[str, str] = {
    "warm": "idle-warm",
    "curious": "idle-curious",
    "thoughtful": "idle-think",
    "playful": "idle-smug",
    "excited": "idle-amped",
    "soft": "idle-breath",
}

_MODEL_STATUS = {
    "drama3": {
        "role": "voice",
        "state": "not_loaded",
        "planned_backend": "undecided; Fish documents Drama 3 as NVIDIA-only",
        "amd_verified": False,
    },
    "flashhead": {
        "role": "video",
        "state": "not_loaded",
        "planned_backend": "PyTorch bf16/fp16 SDPA, skeleton only",
        "amd_verified": False,
    },
    "parakeet": {
        "role": "asr",
        "state": "not_loaded",
        "planned_backend": "NeMo PyTorch on ROCm, skeleton only",
        "amd_verified": False,
    },
    "ltx25": {"role": "avatar_motion", "state": "not_loaded", "amd_verified": False},
    "qwen_image": {"role": "portrait", "state": "not_loaded", "amd_verified": False},
    "sparkscore": {"role": "scorer", "state": "skipped", "amd_verified": False},
    "mind": {
        "role": "language",
        "state": "external",
        "planned_backend": "OpenAI-compatible HTTP endpoint",
        "amd_verified": False,
    },
}


def solid_frame(color: tuple[int, int, int]) -> bytes:
    return bytes(color) * (FRAME_W * FRAME_H)


def tone_pcm(n_frames: int, hz: float = 440.0, amplitude: int = 6000) -> bytes:
    n = SAMPLES_PER_FRAME * n_frames
    out = bytearray(n * 2)
    for i in range(n):
        sample = int(amplitude * math.sin(2.0 * math.pi * hz * i / SAMPLE_RATE))
        struct.pack_into("<h", out, i * 2, sample)
    return bytes(out)


def silence_pcm(n_frames: int) -> bytes:
    return b"\x00\x00" * (SAMPLES_PER_FRAME * n_frames)


def probe_torch() -> dict[str, Any]:
    """Import torch if it is installed. Does not run a kernel."""
    try:
        import torch
    except Exception as exc:  # ImportError on the CPU VM; other failures stay visible
        return {
            "torch_installed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "hip": None,
            "cuda_is_available": False,
            "amd_verified": False,
        }
    hip = getattr(getattr(torch, "version", None), "hip", None)
    available = False
    device_name = None
    error = None
    try:
        available = bool(torch.cuda.is_available())
        if available:
            device_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "torch_installed": True,
        "torch_version": getattr(torch, "__version__", ""),
        "hip": hip,
        "cuda_is_available": available,
        "device_name": device_name,
        "error": error,
        "amd_verified": False,
        "note": "torch.cuda.is_available() is how ROCm PyTorch exposes the GPU. It does not mean NVIDIA, and it does not mean a model has run.",
    }


class _SyntheticBackend:
    """Shared queue for mock and cpu. Media is generated in-process. No weights."""

    def __init__(self, name: str, note: str) -> None:
        self.name = name
        self.note = note
        self._lock = threading.Lock()
        self._generation = 0
        self._queue: list[tuple[int, MediaChunk]] = []
        self._entity = "default"
        self._mood = "warm"
        self._mood_pinned = False
        self._last_spoken: dict[str, Any] | None = None

    def list_entities(self) -> list[str]:
        return ["default"]

    def set_mood(self, mood: Any, *, trigger_clip: bool = False) -> dict[str, Any]:
        clean = normalize_mood(mood)
        self._mood = clean
        self._mood_pinned = clean != "warm"
        return {
            "ok": True,
            "entity": self._entity,
            "mood": self._mood,
            "directed": True,
            "amd_verified": False,
        }

    def switch_entity(self, entity: str) -> dict[str, Any] | None:
        clean = (entity or "default").strip().lower() or "default"
        if clean != "default":
            return None
        self._entity = "default"
        return {"ok": True, "entity": "default", "amd_verified": False}

    def health(self) -> dict[str, Any]:
        from halolive.mind.tools import tools_stack_summary

        t_sum = tools_stack_summary()
        with self._lock:
            queued = len(self._queue)
        return {
            "ok": True,
            "engine": "halolive",
            "hostname": socket.gethostname(),
            "backend": self.name,
            "amd_verified": False,
            "lip_sync": False,
            "tested_on": "cpu",
            "entity": self._entity,
            "available_entities": self.list_entities(),
            "mood": self._mood,
            "presence_ready": True,
            "queued_speech_chunks": queued,
            "latency": {"chunk_ms": None, "tts_ms": None, "tts_rtf": None},
            "sample_rate": SAMPLE_RATE,
            "fps": FPS,
            "frame": {"width": FRAME_W, "height": FRAME_H, "bytes": FRAME_BYTES},
            "capabilities": {
                "tts": False,
                "video": False,
                "stt": False,
                "lip_sync": False,
                "mock_media": True,
                "motion_forge": False,
                "ltx_video": False,
                "image_gen": False,
                "llm": False,
                "scorer": False,
                "voice_encode": False,
            },
            "models": _MODEL_STATUS,
            "last_spoken": self._last_spoken,
            "tools": {
                "total": t_sum["total_count"],
                "builtin": t_sum["builtin_count"],
                "mcp": t_sum["mcp_count"],
                "mcp_servers": t_sum["mcp_servers"],
            },
            "stack": {
                "host": f"{socket.gethostname()} ({self.name})",
                "face": "Synthetic (video disabled)",
                "voice": "Synthetic tone",
                "ears": "Mock ASR",
                "mind": "Not configured",
                "motion": "Not loaded",
                "camera": "Browser WebRTC",
                "mic": "Browser WebRTC",
                "tools": t_sum["summary"],
                "mcp": t_sum["mcp_summary"],
            },
            "torch": probe_torch(),
            "note": self.note,
        }

    def speak(self, text: str, *, mood: str = "warm") -> dict[str, Any]:
        from halolive.engine.tts import clean_for_tts

        spoken = (text or "").strip()
        if not spoken:
            raise EngineError("text is empty")
        mood = normalize_mood(mood)
        caption_text = clean_for_tts(spoken, backend="kokoro")
        duration_ms = max(800, int((len(caption_text) / 14.5) * 1000)) if caption_text else 0
        # Two frames keep the test payload small (about 1.5 MB of RGB).
        frames = [solid_frame((32, 64, 128)), solid_frame((48, 80, 144))]
        chunk = MediaChunk(
            sal1=pack_sal1(frames, tone_pcm(2), speech=True),
            speech=True,
            lip_sync=False,
            backend=self.name,
            amd_verified=False,
            note=self.note,
            n_frames=2,
        )
        with self._lock:
            generation = self._generation
            self._queue.append((generation, chunk))
            self._last_spoken = {"seq": generation + 1, "text": caption_text, "duration_ms": duration_ms}
        return {
            "ok": True,
            "queued": True,
            "mood": mood,
            "chars": len(spoken),
            "spoken_text": caption_text,
            "duration_ms": duration_ms,
            "backend": self.name,
            "lip_sync": False,
            "amd_verified": False,
            "note": self.note,
        }

    def play_pcm(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 24000,
        fmt: str = "s16le",
        mood: str = "warm",
    ) -> dict[str, Any]:
        mood = normalize_mood(mood)
        _pcm44, _pcm16 = _convert_pcm_rates(pcm_bytes, sample_rate=sample_rate, fmt=fmt)
        frames = [solid_frame((32, 64, 128)), solid_frame((48, 80, 144))]
        chunk = MediaChunk(
            sal1=pack_sal1(frames, tone_pcm(2), speech=True),
            speech=True,
            lip_sync=False,
            backend=self.name,
            amd_verified=False,
            note=self.note,
            n_frames=2,
        )
        with self._lock:
            generation = self._generation
            self._queue.append((generation, chunk))
        return {
            "ok": True,
            "queued": True,
            "chunks": 1,
            "mood": mood,
            "backend": self.name,
            "lip_sync": False,
            "amd_verified": False,
            "note": self.note,
        }

    def barge_in(self) -> dict[str, Any]:
        with self._lock:
            dropped = len(self._queue)
            self._generation += 1
            self._queue.clear()
            self._last_spoken = None
        return {
            "ok": True,
            "dropped_chunks": dropped,
            "backend": self.name,
            "lip_sync": False,
            "amd_verified": False,
        }

    def next_chunk(self) -> MediaChunk:
        with self._lock:
            generation = self._generation
            while self._queue and self._queue[0][0] != generation:
                self._queue.pop(0)
            if self._queue:
                _gen, chunk = self._queue.pop(0)
                return chunk
        return MediaChunk(
            sal1=pack_sal1([solid_frame((16, 18, 22))], silence_pcm(1), speech=False),
            speech=False,
            lip_sync=False,
            backend=self.name,
            amd_verified=False,
            note="synthetic idle frame",
            n_frames=1,
        )

    def transcribe(self, wav: bytes) -> dict[str, Any]:
        if len(wav) < 44:
            raise EngineError("wav is shorter than a header")
        return {
            "text": "mock transcript",
            "backend": self.name,
            "model": None,
            "lip_sync": False,
            "amd_verified": False,
            "note": "No ASR model is loaded. The bytes were accepted and not decoded.",
        }


class MockBackend(_SyntheticBackend):
    def __init__(self) -> None:
        super().__init__(
            "mock",
            "Synthetic audio and a solid-color face. No neural model is loaded.",
        )


class CpuBackend(_SyntheticBackend):
    def __init__(self) -> None:
        super().__init__(
            "cpu",
            "CPU stand-in with the same synthetic media as mock. No neural model is loaded. PyTorch is probed and not used for inference.",
        )


def video_choice() -> str:
    raw = os.environ.get("HALOLIVE_VIDEO", "none").strip().lower() or "none"
    if raw in ("flashhead-lite", "flashhead_lite", "flashhead"):
        return "flashhead_lite"
    return raw


class RocmBackend:
    """Parakeet ears, Kokoro voice, and optional lip-synced video (AvatarForcing or FlashHead-Lite).

    Without a HIP GPU, or without the packages, speak and transcribe raise
    BackendNotReady (HTTP 501). When ``HALOLIVE_VIDEO=avatarforcing`` or
    ``flashhead_lite`` and ``HALOLIVE_AVATAR_IMAGE`` are set, speech audio drives
    the selected worker producing 25 fps SAL1 chunks.
    """

    name = "rocm"

    def __init__(self) -> None:
        self._probe = probe_torch()
        self._lock = threading.Lock()
        self._generation = 0
        self._queue: list[tuple[int, MediaChunk]] = []
        self._loaded = {
            "parakeet": False,
            "kokoro": False,
            "tts": False,
            "avatarforcing": False,
            "flashhead_lite": False,
        }
        self._video_backend = video_choice()
        self._entity = "default"
        self._tts_manual_override = False
        from halolive.mind.memory import set_active_entity

        set_active_entity(self._entity)
        self._mood = "warm"
        self._mood_pinned = False
        self._speak_gen = 0
        self._last_spoken: dict[str, Any] | None = None
        self._af_worker: Any = None
        self._fh_worker: Any = None
        self._motion_forge: Any = None
        self._idle_clip_cache: dict[tuple[str, str, int], list[bytes]] = {}
        self._idle_clip_rr: int = 0
        self._last_idle_clip_id: str | None = None

    def invalidate_clip_cache(self, entity: str | None = None, clip_id: str | None = None) -> None:
        with self._lock:
            if entity is None and clip_id is None:
                self._idle_clip_cache.clear()
                return
            for k in list(self._idle_clip_cache.keys()):
                if (entity is None or k[0] == entity) and (clip_id is None or k[1] == clip_id):
                    self._idle_clip_cache.pop(k, None)

    def _get_motion_forge(self) -> Any:
        if self._motion_forge is None:
            from halolive.video.motion_forge import MotionForgeEngine

            self._motion_forge = MotionForgeEngine()
        return self._motion_forge

    def list_entities(self) -> list[str]:
        from halolive.engine.entities import list_entities as _list_entities

        return _list_entities()

    def set_mood(self, mood: Any, *, trigger_clip: bool = True) -> dict[str, Any]:
        from halolive.mind.memory import set_active_mood

        clean_mood = normalize_mood(mood)
        self._mood = clean_mood
        self._mood_pinned = clean_mood != "warm"
        set_active_mood(clean_mood)
        played_clip: str | None = None
        worker = self._af_worker if self._video_backend == "avatarforcing" else None
        if worker is not None and hasattr(worker, "set_idle_clip_interval"):
            default_iv = float(os.environ.get("HALOLIVE_IDLE_CLIP_INTERVAL_S", "12.0"))
            worker.set_idle_clip_interval(4.0 if self._mood_pinned else default_iv)
        if trigger_clip:
            if (
                worker is not None
                and hasattr(worker, "enqueue_motion_clip")
                and worker.queued_speech_chunks() == 0
            ):
                clip_id = _MOOD_TO_IDLE_CLIP.get(clean_mood, "idle-warm")
                try:
                    loaded = self._load_cached_clip_frames(self._entity, clip_id)
                    if loaded:
                        frames, pose_matched = loaded
                        queued = worker.enqueue_motion_clip(
                            frames,
                            clip_id,
                            pose_matched=pose_matched,
                            preempt_motion=True,
                        )
                        if queued:
                            played_clip = clip_id
                except Exception:
                    played_clip = None
        return {
            "ok": True,
            "entity": self._entity,
            "mood": self._mood,
            "clip": played_clip,
            "directed": True,
            "amd_verified": False,
        }

    def _load_cached_clip_frames(self, entity: str, clip_id: str) -> tuple[list[bytes], bool] | None:
        from halolive.video.motion_forge import read_mp4_rgb24

        forge = self._get_motion_forge()
        mp4 = forge.find_clip_mp4(entity, clip_id)
        if mp4 is None:
            return None
        try:
            mtime_ns = int(mp4.stat().st_mtime_ns)
        except OSError:
            mtime_ns = 0
        key = (entity, clip_id, mtime_ns)
        meta = forge.read_clip_meta(entity, clip_id)
        pose_matched = bool(meta.get("pose_matched") or meta.get("renderer") == "liveportrait")
        with self._lock:
            cached = self._idle_clip_cache.get(key)
        if cached is not None:
            return cached, pose_matched
        frames = read_mp4_rgb24(mp4, size=FRAME_W)
        if not frames:
            return None
        with self._lock:
            for old_k in [k for k in self._idle_clip_cache if k[0] == entity and k[1] == clip_id and k[2] != mtime_ns]:
                self._idle_clip_cache.pop(old_k, None)
            if len(self._idle_clip_cache) >= 12:
                oldest = next(iter(self._idle_clip_cache))
                self._idle_clip_cache.pop(oldest, None)
            self._idle_clip_cache[key] = frames
        return frames, pose_matched

    def _provide_idle_clip(self) -> tuple[str, list[bytes], bool] | None:
        entity = self._entity
        mood = self._mood
        primary = _MOOD_TO_IDLE_CLIP.get(mood, "idle-warm")
        candidates = (
            [primary, "idle-warm-b", "idle-breath", "idle-warm-c", "idle-warm-d"]
            if mood == "warm"
            else [primary, f"{primary}-b", f"{primary}-c", "idle-breath", "idle-warm"]
        )
        forge = self._get_motion_forge()
        available: list[str] = []
        for cid in candidates:
            if forge.find_clip_mp4(entity, cid) is not None and cid not in available:
                available.append(cid)
        if not available:
            return None
        with self._lock:
            pool = [c for c in available if c != self._last_idle_clip_id] if len(available) > 1 else available
            pick = random.choice(pool)
            self._last_idle_clip_id = pick
            self._idle_clip_rr += 1
        loaded = self._load_cached_clip_frames(entity, pick)
        if not loaded:
            return None
        frames, pose_matched = loaded
        return pick, frames, pose_matched

    def switch_entity(self, entity: str) -> dict[str, Any] | None:
        from halolive.engine.entities import resolve_entity, sync_entity_portraits_for_gateway
        from halolive.engine.tts import (
            set_active_tts_backend,
            set_kokoro_voice_override,
            set_voice_ref_override,
        )
        from halolive.mind.memory import set_active_entity, set_active_persona_path

        info = resolve_entity(entity)
        if info is None:
            return None
        try:
            sync_entity_portraits_for_gateway()
        except Exception:
            pass
        self._entity = str(info["entity"] or "default")
        set_active_entity(self._entity)
        with self._lock:
            self._idle_clip_cache.clear()
        set_voice_ref_override(info.get("voice_ref"))
        set_kokoro_voice_override(info.get("kokoro_voice"))
        if not self._tts_manual_override:
            ent_tts = info.get("tts")
            try:
                set_active_tts_backend(ent_tts if ent_tts else "auto")
            except BackendNotReady:
                pass
        set_active_persona_path(info.get("persona"))
        if self._af_worker is not None and info.get("portrait"):
            self._af_worker.reload_reference(str(info["portrait"]))
        # Pre-warm newly selected entity's TTS backend in the background so Turn #1 hits ~300-390 ms TTFA.
        if self._probe.get("cuda_is_available") and info.get("tts"):
            def _bg_warm_tts() -> None:
                try:
                    from halolive.engine.tts import warmup_tts

                    warmup_tts()
                    self._loaded["tts"] = True
                except Exception:
                    pass

            threading.Thread(target=_bg_warm_tts, daemon=True, name="halolive-tts-warm").start()
        return {
            "ok": True,
            "entity": self._entity,
            "portrait": info.get("portrait"),
            "voice_ref": info.get("voice_ref"),
            "kokoro_voice": info.get("kokoro_voice"),
            "tts": info.get("tts"),
            "persona": info.get("persona"),
            "amd_verified": False,
        }

    def set_tts(self, tts_name: str | None) -> dict[str, Any]:
        from halolive.engine.tts import normalize_tts_name, set_active_tts_backend

        self._tts_manual_override = bool(tts_name and normalize_tts_name(tts_name) != "auto")
        info = set_active_tts_backend(tts_name)
        return {
            "ok": True,
            "backend": self.name,
            "tts_backend": info["backend"],
            "tts": info,
            "amd_verified": False,
        }

    def _ensure_af_worker(self) -> Any:
        if self._af_worker is not None:
            self._af_worker.wait_ready()
            return self._af_worker

        image_path = os.environ.get("HALOLIVE_AVATAR_IMAGE", "").strip()
        if not image_path:
            raise BackendNotReady(
                "HALOLIVE_VIDEO=avatarforcing requires HALOLIVE_AVATAR_IMAGE to point to a portrait image."
            )
        if not self._probe.get("hip") or not self._probe.get("cuda_is_available"):
            raise BackendNotReady(
                "AvatarForcing on the rocm backend needs a HIP build of PyTorch and a visible GPU."
            )

        from halolive.video.avatarforcing import AvatarForcingRunner
        from halolive.video.avatarforcing_worker import AvatarForcingWorker

        nfe = int(os.environ.get("HALOLIVE_AF_NFE", "8"))
        a_cfg_scale = float(os.environ.get("HALOLIVE_AF_A_CFG", "3.5"))
        u_cfg_scale = float(os.environ.get("HALOLIVE_AF_U_CFG", "1.5"))
        sharpen = float(os.environ.get("HALOLIVE_AF_SHARPEN", "0.12"))
        closure_boost = float(os.environ.get("HALOLIVE_AF_CLOSURE_BOOST", "0.65"))
        audio_shift_frames = int(os.environ.get("HALOLIVE_AF_AUDIO_SHIFT", "0"))
        flow_dtype = os.environ.get("HALOLIVE_AF_FLOW_DTYPE", "bf16").strip().lower() or "bf16"
        decoder_dtype = os.environ.get("HALOLIVE_AF_DEC_DTYPE", "fp16").strip().lower() or "fp16"

        def _compile_arg(env_name: str, default: str) -> str | None:
            val = os.environ.get(env_name, default).strip()
            if val.lower() in ("", "0", "none", "off", "false"):
                return None
            return val

        compile_flow = _compile_arg("HALOLIVE_AF_COMPILE_FLOW", "default")
        compile_decoder = _compile_arg("HALOLIVE_AF_COMPILE_DECODER", "0")
        fast_decoder = os.environ.get("HALOLIVE_AF_FAST_DECODER", "1").strip() != "0"

        def _make_runner() -> AvatarForcingRunner:
            runner = AvatarForcingRunner(
                nfe=nfe,
                a_cfg_scale=a_cfg_scale,
                u_cfg_scale=u_cfg_scale,
                sharpen=sharpen,
                closure_boost=closure_boost,
                audio_shift_frames=audio_shift_frames,
                flow_dtype=flow_dtype,
                decoder_dtype=decoder_dtype,
                fast_decoder=fast_decoder,
                compile_flow=compile_flow,
                compile_decoder=compile_decoder,
            )
            runner.set_reference(image_path)
            runner.prime(decode=False)
            if compile_flow or compile_decoder:
                wa_warm, _ = runner.silence_slice(0, runner.block_frames)
                for _ in range(2):
                    runner.step_block(wa_warm, block_idx=0)
                runner.prime(decode=False)
            return runner

        idle_mode = os.environ.get("HALOLIVE_AF_IDLE_MODE", "loop").strip().lower() or "loop"
        idle_blocks = int(os.environ.get("HALOLIVE_AF_IDLE_BLOCKS", "6"))
        idle_clip_interval_s = float(os.environ.get("HALOLIVE_IDLE_CLIP_INTERVAL_S", "12.0"))
        with self._lock:
            if self._af_worker is None:
                self._af_worker = AvatarForcingWorker(
                    _make_runner,
                    idle_mode=idle_mode,
                    idle_blocks=idle_blocks,
                    idle_clip_provider=self._provide_idle_clip,
                    idle_clip_interval_s=idle_clip_interval_s,
                )
                atexit.register(self._af_worker.shutdown)
            worker = self._af_worker
        worker.wait_ready()
        self._loaded["avatarforcing"] = True
        return worker

    def push_user_listen_audio(
        self, pcm16_bytes: bytes, *, frame_b64: str | None = None
    ) -> dict[str, Any]:
        """Feed live 16 kHz s16le user mic audio (+ optional JPEG frame) into AvatarForcing reactive listening."""
        if self._video_backend != "avatarforcing" or self._af_worker is None:
            return {"ok": False, "queued": False, "reason": "avatarforcing_not_active"}
        if not pcm16_bytes or len(pcm16_bytes) < 3200:
            return {"ok": False, "queued": False, "reason": "audio_too_short"}
        import base64
        import numpy as np

        arr = np.frombuffer(pcm16_bytes[: len(pcm16_bytes) - (len(pcm16_bytes) % 2)], dtype="<i2").astype(
            np.float32
        ) / 32768.0
        rgb_frame: np.ndarray | None = None
        if frame_b64:
            try:
                raw_img = base64.b64decode(frame_b64.split(",", 1)[-1])
                import cv2

                buf = np.frombuffer(raw_img, dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception:
                rgb_frame = None
        queued = self._af_worker.push_user_listen_audio(arr, user_frame_rgb=rgb_frame)
        return {
            "ok": True,
            "queued": bool(queued),
            "reactive": self._af_worker.reactive_stats(),
        }

    def _ensure_fh_worker(self) -> Any:
        if self._fh_worker is not None:
            self._fh_worker.wait_ready()
            return self._fh_worker

        image_path = os.environ.get("HALOLIVE_AVATAR_IMAGE", "").strip()
        if not image_path:
            raise BackendNotReady(
                "HALOLIVE_VIDEO=flashhead_lite requires HALOLIVE_AVATAR_IMAGE to point to a portrait image."
            )
        if not self._probe.get("hip") or not self._probe.get("cuda_is_available"):
            raise BackendNotReady(
                "FlashHead-Lite on the rocm backend needs a HIP build of PyTorch and a visible GPU."
            )

        from halolive.video.flashhead_worker import FlashHeadLiteRunner, FlashHeadLiteWorker

        steps = int(os.environ.get("HALOLIVE_FH_STEPS", "2"))
        compile_env = os.environ.get("HALOLIVE_FH_COMPILE", "1").strip().lower()
        compile_model = compile_env not in ("0", "false", "off", "no")
        idle_mode = os.environ.get("HALOLIVE_FH_IDLE_MODE", "loop").strip().lower() or "loop"
        idle_blocks = int(os.environ.get("HALOLIVE_FH_IDLE_BLOCKS", "2"))

        def _make_runner() -> FlashHeadLiteRunner:
            runner = FlashHeadLiteRunner(
                image_path=image_path,
                sampling_steps=steps,
                compile_model=compile_model,
            )
            runner.warmup(rounds=2)
            return runner

        with self._lock:
            if self._fh_worker is None:
                self._fh_worker = FlashHeadLiteWorker(
                    _make_runner,
                    idle_mode=idle_mode,
                    idle_blocks=idle_blocks,
                )
                atexit.register(self._fh_worker.shutdown)
            worker = self._fh_worker
        worker.wait_ready()
        self._loaded["flashhead_lite"] = True
        return worker

    def _active_video_worker(self) -> Any | None:
        if self._video_backend == "avatarforcing":
            return self._ensure_af_worker()
        if self._video_backend == "flashhead_lite":
            return self._ensure_fh_worker()
        return None

    def warmup(self) -> None:
        try:
            from halolive.engine.entities import sync_entity_portraits_for_gateway

            sync_entity_portraits_for_gateway()
        except Exception:
            pass
        if self._video_backend in ("avatarforcing", "flashhead_lite"):
            self._active_video_worker()
            try:
                from halolive.engine.tts import active_tts_backend, warmup_tts

                info = warmup_tts()
                self._loaded["tts"] = True
                if info.get("backend") == "kokoro" or active_tts_backend() == "kokoro":
                    self._loaded["kokoro"] = True
            except BackendNotReady:
                pass
            try:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(16000)
                    handle.writeframes(b"\x00\x00" * 8000)
                self.transcribe(buf.getvalue())
            except BackendNotReady:
                pass

    def health(self) -> dict[str, Any]:
        from halolive.engine.tts import tts_health_info
        from halolive.video.avatarforcing import AVATARFORCING_SPEC
        from halolive.video.flashhead import checkpoint_spec
        from halolive.video.motion_forge import motion_forge_available

        mf_ready = motion_forge_available()

        hip = self._probe.get("hip")
        video_active = (
            self._video_backend == "avatarforcing" and self._loaded["avatarforcing"]
        ) or (
            self._video_backend == "flashhead_lite" and self._loaded["flashhead_lite"]
        )
        active_worker = (
            self._af_worker
            if self._video_backend == "avatarforcing"
            else (self._fh_worker if self._video_backend == "flashhead_lite" else None)
        )
        with self._lock:
            queued = (
                active_worker.queued_speech_chunks()
                if active_worker is not None
                else len(self._queue)
            )
        tts_info = tts_health_info()
        tts_ready = bool(self._loaded["tts"] or self._loaded["kokoro"])
        voice_ms_per_frame = None
        if tts_info.get("last_tts_ms") and tts_info.get("last_audio_s"):
            n_audio_frames = float(tts_info["last_audio_s"]) * FPS
            if n_audio_frames > 0:
                voice_ms_per_frame = round(float(tts_info["last_tts_ms"]) / n_audio_frames, 2)
        worker_stats = active_worker.last_stats if active_worker is not None else {}
        chunk_ms = None
        if isinstance(worker_stats, dict) and worker_stats.get("total_s") is not None:
            try:
                chunk_ms = round(float(worker_stats["total_s"]) * 1000.0, 1)
            except (TypeError, ValueError):
                chunk_ms = None
        hostname = socket.gethostname()
        nfe = os.environ.get("HALOLIVE_AF_NFE", "8").strip() or "8"
        flow_dt = os.environ.get("HALOLIVE_AF_FLOW_DTYPE", "bf16").strip().lower() or "bf16"
        a_cfg = os.environ.get("HALOLIVE_AF_A_CFG", "3.5").strip() or "3.5"
        if self._video_backend == "avatarforcing" and self._loaded["avatarforcing"]:
            face_label = f"AvatarForcing (NFE={nfe} {flow_dt}, cfg={a_cfg}, {FPS} fps)"
        elif self._video_backend == "avatarforcing":
            face_label = f"AvatarForcing (NFE={nfe} {flow_dt}, cfg={a_cfg}, initializing)"
        elif self._video_backend == "flashhead_lite" and self._loaded["flashhead_lite"]:
            face_label = f"SoulX-FlashHead-Lite (2-step, {FPS} fps)"
        elif self._video_backend == "flashhead_lite":
            face_label = "SoulX-FlashHead-Lite (initializing)"
        else:
            face_label = "Synthetic (video disabled)"
        t_backend = str(tts_info.get("backend") or "kokoro")
        if t_backend == "kokoro":
            k_voice = str(tts_info.get("kokoro_voice") or tts_info.get("voice") or "default")
            voice_label = f"Kokoro-82M ({k_voice})"
        elif t_backend == "chatterbox":
            voice_label = f"Chatterbox Turbo 350M ({self._entity})"
        elif t_backend == "qwen3":
            voice_label = f"Qwen3-TTS-0.6B-Base ({self._entity})"
        else:
            voice_label = f"{t_backend} ({tts_info.get('voice') or 'default'})"
        mind_url = os.environ.get("HALOLIVE_MIND_URL", "").strip()
        mind_model = os.environ.get("HALOLIVE_MIND_MODEL", "").strip() or "local LLM"
        if mind_url:
            mind_loc = "local" if ("127.0.0.1" in mind_url or "localhost" in mind_url) else "remote"
            mind_label = f"{mind_model} ({mind_loc})"
        else:
            mind_label = "Not configured"
        from halolive.engine.npu_sidecar import npu_stack_label, npu_status
        from halolive.mind.capabilities import load_capabilities
        from halolive.mind.embeddings import get_embedder
        from halolive.mind.tools import tools_stack_summary
        from halolive.s2s.duplex_router import active_brain_mode
        from halolive.turn_detector import smart_turn_status
        from halolive.video.liveportrait_forge import liveportrait_available

        caps_all = load_capabilities()
        npu_st = npu_status()
        npu_cfg = caps_all.get("npu") or {}
        pres_cfg = caps_all.get("presence") or {}
        st_info = smart_turn_status()
        stt_mode = os.environ.get("HALOLIVE_STT_BACKEND", "").strip().lower()
        if not stt_mode:
            stt_mode = str(npu_cfg.get("stt_mode") or "auto").strip().lower() if npu_cfg.get("enabled", True) else "parakeet"
        st_tag = " + Smart Turn v3" if (pres_cfg.get("smart_turn", True) and st_info.get("available")) else ""
        if stt_mode == "npu" and npu_st.get("has_asr"):
            ears_label = f"Whisper-V3-Turbo (XDNA2 NPU · 0% iGPU) + Silero VAD{st_tag}"
        elif npu_st.get("has_asr") and stt_mode == "auto":
            ears_label = f"Parakeet-TDT-0.6B-v3 (ROCm) + NPU fallback{st_tag}"
        else:
            ears_label = f"Parakeet-TDT-0.6B-v3 + Silero VAD{st_tag}"

        lp_ready = liveportrait_available()
        emb_st = get_embedder().status()
        if emb_st.get("enabled"):
            dim = emb_st.get("dim") or 768
            mem_label = f"SQLite FTS5 + {emb_st.get('model')} ({dim}d CPU)"
        else:
            mem_label = "SQLite FTS5"

        if lp_ready and mf_ready:
            motion_label = "LivePortrait + LTX-Video-0.9.8 (pose-matched)"
        elif lp_ready:
            motion_label = "LivePortrait (pose-matched)"
        elif mf_ready:
            motion_label = "LTX-Video-0.9.8-distilled (forward-only)"
        else:
            motion_label = "Not loaded"

        t_sum = tools_stack_summary()
        from halolive.video.portrait_gen import default_image_gen_dir, portrait_gen_available

        image_gen_ready = portrait_gen_available()
        pres_bits: list[str] = []
        if pres_cfg.get("reactive_listening", True) and self._video_backend == "avatarforcing":
            pres_bits.append("Reactive Listen")
        if pres_cfg.get("streaming_tts", True) and t_backend == "chatterbox":
            pres_bits.append("Stream TTS")
        if pres_cfg.get("visual_presence", True):
            pres_bits.append("CPU Gaze/Affect")
        if pres_cfg.get("prosody_affect", True):
            pres_bits.append("Prosody")
        b_mode = active_brain_mode()
        if b_mode != "cascade":
            pres_bits.append(f"Mode:{b_mode}")
        stack_info = {
            "host": f"{hostname} (Ryzen AI Max+ 395 · gfx1151)" if hip else f"{hostname} (cpu)",
            "face": face_label,
            "voice": voice_label + (" · streaming" if (t_backend == "chatterbox" and pres_cfg.get("streaming_tts", True)) else ""),
            "ears": ears_label,
            "mind": mind_label + (f" · {b_mode}" if b_mode != "cascade" else ""),
            "npu": npu_stack_label(),
            "presence": " · ".join(pres_bits) if pres_bits else "Standard",
            "memory": mem_label,
            "motion": motion_label,
            "camera": "Browser WebRTC",
            "mic": "Browser WebRTC",
            "tools": t_sum["summary"],
            "mcp": t_sum["mcp_summary"],
        }
        if image_gen_ready:
            stack_info["portrait_gen"] = f"{default_image_gen_dir().name} (on-demand subprocess)"
        return {
            "ok": True,
            "state": "ready" if video_active else "idle",
            "hostname": hostname,
            "device": "AMD Radeon 8060S (gfx1151)" if hip else "cpu",
            "engine": "halolive",
            "backend": self.name,
            "video_backend": self._video_backend,
            "tts_backend": tts_info["backend"],
            "tts": tts_info,
            "amd_verified": False,
            "lip_sync": video_active,
            "tested_on": "not_this_process",
            "presence_ready": video_active,
            "entity": self._entity,
            "available_entities": self.list_entities(),
            "active_clip": (
                active_worker.active_clip
                if active_worker is not None and hasattr(active_worker, "active_clip")
                else None
            ),
            "mood": self._mood,
            "queued_speech_chunks": queued,
            "last_spoken": self._last_spoken,
            "chunk_ms": chunk_ms,
            "voice_ms_per_frame": voice_ms_per_frame,
            "npu": npu_st,
            "latency": {
                "chunk_ms": chunk_ms,
                "tts_ms": tts_info.get("last_tts_ms"),
                "tts_rtf": tts_info.get("last_rtf"),
                "gpu_busy_pct": npu_st.get("gpu_busy_pct"),
            },
            "sample_rate": SAMPLE_RATE,
            "fps": FPS,
            "tools": {
                "total": t_sum["total_count"],
                "builtin": t_sum["builtin_count"],
                "mcp": t_sum["mcp_count"],
                "mcp_servers": t_sum["mcp_servers"],
            },
            "stack": stack_info,
            "capabilities": {
                "tts": tts_ready,
                "video": video_active,
                "stt": self._loaded["parakeet"],
                "lip_sync": video_active,
                "mock_media": False,
                "motion_forge": mf_ready,
                "ltx_video": mf_ready,
                "image_gen": image_gen_ready,
                "llm": bool(os.environ.get("HALOLIVE_MIND_URL", "").strip()),
                "scorer": False,
                "voice_encode": False,
            },
            "models": {
                "parakeet": {
                    "role": "asr",
                    "repo": "nvidia/parakeet-tdt-0.6b-v3",
                    "nemo": "3.0.0",
                    "state": "loaded" if self._loaded["parakeet"] else "not_loaded",
                    "cuda_graphs": False,
                    "amd_verified": False,
                    "measured_outside_this_repo": "strix1 2026-12-13, see STRIX_TEST.md",
                },
                "tts": {
                    "role": "voice",
                    "backend": tts_info["backend"],
                    "repo": tts_info["repo"],
                    "voice": tts_info["voice"],
                    "license": tts_info["license"],
                    "last_tts_ms": tts_info.get("last_tts_ms"),
                    "last_rtf": tts_info.get("last_rtf"),
                    "state": "loaded" if tts_ready else "not_loaded",
                    "amd_verified": False,
                },
                "kokoro": {
                    "role": "voice",
                    "repo": "hexgrad/Kokoro-82M",
                    "voice": tts_info["kokoro_voice"],
                    "speed": tts_info["kokoro_speed"],
                    "license": "Apache-2.0",
                    "state": "loaded" if self._loaded["kokoro"] else "not_loaded",
                    "amd_verified": False,
                    "measured_outside_this_repo": "strix1 2026-12-13, see STRIX_TEST.md",
                },
                "avatarforcing": {
                    "role": "video",
                    "state": "loaded" if self._loaded["avatarforcing"] else "not_loaded",
                    "enabled": self._video_backend == "avatarforcing",
                    "spec": AVATARFORCING_SPEC,
                    "last_stats": self._af_worker.last_stats if self._af_worker is not None else None,
                    "reactive_listen": self._af_worker.reactive_stats() if self._af_worker is not None else None,
                    "amd_verified": False,
                },
                "fish": {
                    "role": "voice",
                    "state": "optional_not_loaded",
                    "note": "S2-Pro and Drama 3 are not called. Set HALOLIVE_VOICE=kokoro.",
                    "amd_verified": False,
                },
                "flashhead": {
                    "role": "video",
                    "state": "loaded" if self._loaded["flashhead_lite"] else "not_loaded",
                    "enabled": self._video_backend == "flashhead_lite",
                    "spec": checkpoint_spec(),
                    "last_stats": self._fh_worker.last_stats if self._fh_worker is not None else None,
                    "amd_verified": False,
                },
                "motion_forge": {
                    "role": "motion",
                    "repo": "Lightricks/LTX-Video",
                    "state": "ready" if mf_ready else "not_loaded",
                    "amd_verified": False,
                },
            },
            "torch": self._probe,
            "target_arch": "gfx1151",
            "hip_build_detected": bool(hip),
            "note": (
                "ROCm backend loads Parakeet and Kokoro on first use when HIP is visible. "
                + (
                    f"{self._video_backend} 25 fps lip-sync enabled."
                    if self._video_backend in ("avatarforcing", "flashhead_lite")
                    else "Picture frames are flat color (set HALOLIVE_VIDEO=avatarforcing for live face)."
                )
            ),
        }

    def speak(self, text: str, *, mood: str = "warm") -> dict[str, Any]:
        from halolive.engine.kokoro_voice import synthesize
        from halolive.engine.tts import (
            active_tts_backend,
            clean_for_tts,
            extract_gesture_cue,
            split_streaming_clauses,
            streaming_tts_enabled,
            synthesize_pcm as tts_synthesize_pcm,
            synthesize_pcm_stream as tts_synthesize_pcm_stream,
            tts_health_info,
        )

        spoken = (text or "").strip()
        if not spoken:
            raise EngineError("text is empty")
        req_mood = normalize_mood(mood)
        if self._mood_pinned and req_mood == "warm":
            mood = self._mood
        else:
            mood = req_mood
            self._mood = mood
        cue = extract_gesture_cue(spoken)
        tts_name = active_tts_backend()
        cleaned = clean_for_tts(spoken, backend=tts_name)
        caption_text = clean_for_tts(spoken, backend="kokoro")
        if not cleaned:
            if cue and self._get_motion_forge().find_clip_mp4(self._entity, cue) is not None:
                try:
                    self.play_gesture(cue)
                except Exception:
                    pass
            return {
                "ok": True,
                "backend": self.name,
                "mood": mood,
                "queued_chunks": 0,
                "skipped": "stage_tag_only",
                "gesture": cue,
                "lip_sync": self._video_backend in ("avatarforcing", "flashhead_lite"),
                "amd_verified": False,
            }

        with self._lock:
            self._speak_gen += 1
            speak_gen = self._speak_gen

        worker = self._active_video_worker()
        if worker is not None:
            use_stream = streaming_tts_enabled(tts_name)
            first_max = max(24, int(os.environ.get("HALOLIVE_TTS_FIRST_CLAUSE_CHARS", "55")))
            clauses = (
                [cleaned]
                if use_stream
                else (
                    split_streaming_clauses(cleaned, first_max_chars=first_max)
                    if tts_name != "kokoro" and os.environ.get("HALOLIVE_TTS_CLAUSE_SPLIT", "1").strip() != "0"
                    else [cleaned]
                )
            )
            streamed_chunks = 0
            if use_stream:
                import queue as _queue

                first_q: _queue.Queue[tuple[str, Any]] = _queue.Queue(maxsize=1)
                # One continuous stream per reply where the worker supports it, so pieces are
                # not individually padded with silence.
                stream = worker.begin_speech_stream() if hasattr(worker, "begin_speech_stream") else None

                def _enqueue_piece(c44: bytes, c16: Any) -> int:
                    if not c44:
                        return 0
                    if stream is not None:
                        return worker.enqueue_speech_stream(stream, c44, c16)
                    return worker.enqueue_speech(c44, c16)

                def _should_stop() -> bool:
                    with self._lock:
                        return self._speak_gen != speak_gen

                def _bg_stream() -> None:
                    sent_first = False
                    try:
                        with worker.prioritize_tts():
                            for idx, (c44, c16) in enumerate(
                                tts_synthesize_pcm_stream(
                                    cleaned,
                                    mood=mood,
                                    backend=tts_name,
                                    should_stop=_should_stop,
                                )
                            ):
                                if _should_stop():
                                    break
                                n_frames = _enqueue_piece(c44, c16)
                                if idx == 0:
                                    sent_first = True
                                    first_q.put(("chunk", n_frames))
                        if not sent_first:
                            first_q.put(("empty", None))
                    except Exception as exc:
                        if not sent_first:
                            first_q.put(("error", exc))
                        else:
                            log.warning("Streaming TTS stopped mid-reply", exc_info=True)
                    finally:
                        if stream is not None:
                            worker.end_speech_stream(stream)

                threading.Thread(target=_bg_stream, daemon=True, name="halolive-tts-stream").start()
                kind, payload = first_q.get(timeout=45.0)
                if kind == "error":
                    # Graceful fallback to non-streaming synthesis if streaming fails.
                    use_stream = False
                    with worker.prioritize_tts():
                        pcm44, pcm16 = tts_synthesize_pcm(clauses[0], mood=mood, backend=tts_name)
                    total_frames = worker.enqueue_speech(pcm44, pcm16) if pcm44 else 0
                elif kind == "chunk" and payload is not None:
                    total_frames = int(payload)
                    streamed_chunks = 1
                else:
                    total_frames = 0
            else:
                with worker.prioritize_tts():
                    pcm44, pcm16 = tts_synthesize_pcm(clauses[0], mood=mood, backend=tts_name)
                total_frames = worker.enqueue_speech(pcm44, pcm16) if pcm44 else 0
            if not use_stream and len(clauses) > 1:
                tail_clauses = list(clauses[1:])

                def _bg_tail() -> None:
                    try:
                        for seg in tail_clauses:
                            with self._lock:
                                if self._speak_gen != speak_gen:
                                    return
                            with worker.prioritize_tts():
                                tail44, tail16 = tts_synthesize_pcm(seg, mood=mood, backend=tts_name)
                            with self._lock:
                                still_valid = self._speak_gen == speak_gen
                            if not still_valid:
                                return
                            if tail44:
                                worker.enqueue_speech(tail44, tail16)
                    except Exception:
                        pass

                threading.Thread(target=_bg_tail, daemon=True, name="halolive-tts-tail").start()
            self._loaded["tts"] = True
            if tts_name == "kokoro":
                self._loaded["kokoro"] = True
            info = tts_health_info()
            if use_stream and len(caption_text) > 0:
                duration_ms = max(800, int((len(caption_text) / 14.5) * 1000))
            elif total_frames > 0:
                base_ms = (total_frames / FPS) * 1000.0
                if len(clauses) > 1 and len(clauses[0]) > 0:
                    duration_ms = round(base_ms * (len(cleaned) / max(1, len(clauses[0]))))
                else:
                    duration_ms = round(base_ms)
            elif info.get("last_audio_s"):
                duration_ms = max(600, round(float(info["last_audio_s"]) * 1000.0))
            else:
                duration_ms = max(800, int((len(caption_text) / 14.5) * 1000))
            with self._lock:
                self._last_spoken = {"seq": speak_gen, "text": caption_text, "duration_ms": duration_ms}
            return {
                "ok": True,
                "queued": True,
                "frames": total_frames,
                "clauses": len(clauses),
                "streaming": bool(use_stream),
                "streamed_chunks": streamed_chunks,
                "mood": mood,
                "chars": len(cleaned),
                "spoken_text": caption_text,
                "duration_ms": duration_ms,
                "backend": self.name,
                "video_backend": self._video_backend,
                "tts_backend": tts_name,
                "voice": info["repo"],
                "lip_sync": True,
                "amd_verified": False,
                "note": f"{info['repo']} + {self._video_backend} 25 fps lip-sync",
            }

        chunks = synthesize(cleaned, mood=mood)
        info = tts_health_info()
        duration_ms = (
            max(600, round(float(info["last_audio_s"]) * 1000.0))
            if info.get("last_audio_s")
            else max(800, int((len(caption_text) / 14.5) * 1000))
        )
        with self._lock:
            generation = self._generation
            for chunk in chunks:
                self._queue.append((generation, chunk))
            self._loaded["kokoro"] = True
            self._last_spoken = {"seq": speak_gen, "text": caption_text, "duration_ms": duration_ms}
        return {
            "ok": True,
            "queued": True,
            "chunks": len(chunks),
            "mood": mood,
            "chars": len(cleaned),
            "spoken_text": caption_text,
            "duration_ms": duration_ms,
            "backend": self.name,
            "voice": "hexgrad/Kokoro-82M",
            "lip_sync": False,
            "amd_verified": False,
            "note": chunks[0].note,
        }

    def play_pcm(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 24000,
        fmt: str = "s16le",
        mood: str = "warm",
    ) -> dict[str, Any]:
        from halolive.engine.audio import chunks_from_pcm

        mood = normalize_mood(mood)
        pcm44, pcm16 = _convert_pcm_rates(pcm_bytes, sample_rate=sample_rate, fmt=fmt)
        worker = self._active_video_worker()
        if worker is not None:
            note = f"Direct PCM + {self._video_backend} 25 fps lip-sync"
            frames = worker.enqueue_speech(pcm44, pcm16, note=note)
            return {
                "ok": True,
                "queued": True,
                "frames": frames,
                "mood": mood,
                "backend": self.name,
                "video_backend": self._video_backend,
                "lip_sync": True,
                "amd_verified": False,
                "note": note,
            }
        chunks = chunks_from_pcm(pcm44, backend=self.name, note="Direct PCM audio")
        with self._lock:
            generation = self._generation
            for chunk in chunks:
                self._queue.append((generation, chunk))
        return {
            "ok": True,
            "queued": True,
            "chunks": len(chunks),
            "mood": mood,
            "backend": self.name,
            "lip_sync": False,
            "amd_verified": False,
            "note": chunks[0].note,
        }

    def barge_in(self) -> dict[str, Any]:
        dropped_af = self._af_worker.barge_in() if self._af_worker is not None else 0
        dropped_fh = self._fh_worker.barge_in() if self._fh_worker is not None else 0
        with self._lock:
            dropped = len(self._queue) + dropped_af + dropped_fh
            self._generation += 1
            self._speak_gen += 1
            self._queue.clear()
            self._last_spoken = None
        return {
            "ok": True,
            "dropped_chunks": dropped,
            "backend": self.name,
            "lip_sync": bool(self._loaded["avatarforcing"] or self._loaded["flashhead_lite"]),
            "amd_verified": False,
        }

    def next_chunk(self) -> MediaChunk:
        worker = self._active_video_worker()
        if worker is not None:
            return worker.next_chunk()
        with self._lock:
            generation = self._generation
            while self._queue and self._queue[0][0] != generation:
                self._queue.pop(0)
            if self._queue:
                _generation, chunk = self._queue.pop(0)
                return chunk
        raise BackendNotReady(
            "No speech chunk is queued. No video backend is active. lip_sync is false."
        )

    def transcribe(self, wav: bytes, *, backend: str | None = None) -> dict[str, Any]:
        from halolive.engine.hip_nemo import transcribe_wav
        from halolive.engine.npu_sidecar import npu_status, npu_transcribe_wav
        from halolive.mind.capabilities import load_capabilities

        mode = str(backend or "").strip().lower()
        if not mode:
            mode = os.environ.get("HALOLIVE_STT_BACKEND", "").strip().lower()
        if not mode:
            npu_cfg = load_capabilities().get("npu") or {}
            mode = str(npu_cfg.get("stt_mode") or "auto").strip().lower() if npu_cfg.get("enabled", True) else "parakeet"
        if mode not in ("auto", "npu", "parakeet"):
            mode = "auto"

        if mode == "npu":
            return npu_transcribe_wav(wav)

        try:
            result = transcribe_wav(wav)
            self._loaded["parakeet"] = True
            return result
        except Exception:
            if mode == "auto" and npu_status().get("has_asr"):
                return npu_transcribe_wav(wav)
            raise

    def ltx_prompts(self) -> dict[str, Any]:
        return self._get_motion_forge().list_prompts()

    def encode_prompt(self, prompt: str) -> dict[str, Any]:
        return self._get_motion_forge().encode_prompt(prompt)

    def motion_clips(self, entity: str | None = None) -> dict[str, Any]:
        return self._get_motion_forge().list_clips(entity or self._entity)

    def forge_gesture(self, body: dict[str, Any]) -> dict[str, Any]:
        from contextlib import nullcontext

        from halolive.engine.entities import resolve_entity
        from halolive.video.motion_forge import motion_forge_available

        if not motion_forge_available():
            raise BackendNotReady("LTX-Video weights are not downloaded on this host.")

        cid = str(body.get("id") or body.get("gesture") or "custom_motion").strip()
        entity = str(body.get("entity") or self._entity or "default").strip().lower() or "default"
        prompt = str(body.get("prompt") or "").strip()
        image_path = str(body.get("image_path") or "").strip()
        if not image_path:
            info = resolve_entity(entity)
            if info and info.get("portrait"):
                image_path = str(info["portrait"])
        if not image_path:
            image_path = os.environ.get("HALOLIVE_AVATAR_IMAGE", "").strip()
        if not image_path or not Path(image_path).is_file():
            raise EngineError(f"portrait image not found for entity {entity!r}")

        seed = int(body.get("seed") or 42)
        num_frames = int(body.get("frames") or 49)
        one_shot = bool(body.get("one_shot", True))
        export_mp4_path = body.get("export_mp4_path")
        return_b64_mp4 = bool(body.get("return_b64_mp4"))
        steps = int(body["steps"]) if body.get("steps") is not None else None

        worker = self._active_video_worker() if self._video_backend == "avatarforcing" else None
        gpu_guard = worker.prioritize_tts() if worker is not None and hasattr(worker, "prioritize_tts") else nullcontext()
        with gpu_guard:
            res = self._get_motion_forge().forge_clip(
                clip_id=cid,
                entity=entity,
                image_path=image_path,
                prompt=prompt,
                seed=seed,
                num_frames=num_frames,
                one_shot=one_shot,
                export_mp4_path=str(export_mp4_path) if export_mp4_path else None,
                return_b64_mp4=return_b64_mp4,
                steps=steps,
            )
            self.invalidate_clip_cache(entity, cid)
            return res

    def motion_v2_status(self, entity: str | None = None) -> dict[str, Any]:
        from halolive.video.liveportrait_forge import list_performances, liveportrait_available

        ent = str(entity or self._entity or "default").strip().lower() or "default"
        clips_data = self._get_motion_forge().list_clips(ent)
        all_clips = list(clips_data.get("standard") or []) + list((clips_data.get("dynamic") or {}).get("clips") or [])
        return {
            "ok": True,
            "entity": ent,
            "liveportrait_ready": liveportrait_available(),
            "performances": list_performances(),
            "clips": all_clips,
            "amd_verified": False,
        }

    def import_motion_performance(self, body: dict[str, Any]) -> dict[str, Any]:
        from halolive.video.liveportrait_forge import import_performance

        return import_performance(
            title=str(body.get("title") or body.get("clip_id") or "custom"),
            category=str(body.get("category") or "gestures"),
            clip_id=str(body.get("clip_id") or ""),
            file_path=str(body.get("file_path") or ""),
            b64_mp4=str(body.get("b64_mp4") or ""),
            animation_region=str(body.get("animation_region") or "all"),
            take=int(body.get("take") or 1),
        )

    def render_motion_v2(self, body: dict[str, Any]) -> dict[str, Any]:
        from contextlib import nullcontext

        from halolive.video.liveportrait_forge import render_liveportrait_clip

        ent = str(body.get("entity") or self._entity or "default").strip().lower() or "default"
        cid = str(body.get("clip_id") or body.get("gesture") or "wink").strip()
        renderer = str(body.get("renderer") or "liveportrait").strip().lower()
        if renderer == "ltx":
            return self.forge_gesture({**body, "entity": ent, "id": cid})
        worker = self._active_video_worker() if self._video_backend == "avatarforcing" else None
        gpu_guard = worker.prioritize_tts() if worker is not None and hasattr(worker, "prioritize_tts") else nullcontext()
        with gpu_guard:
            res = render_liveportrait_clip(
                entity=ent,
                clip_id=cid,
                performance_id=str(body.get("performance_id") or ""),
                driving_path=str(body.get("driving_path") or ""),
                variant=str(body.get("variant") or "lp_v1"),
                driving_multiplier=float(body.get("driving_multiplier") or 1.0),
                animation_region=str(body.get("animation_region") or ""),
                activate=bool(body.get("activate", True)),
                force_cpu=bool(body.get("force_cpu", False)),
            )
            self.invalidate_clip_cache(ent, cid)
            return res

    def select_motion_variant(self, body: dict[str, Any]) -> dict[str, Any]:
        ent = str(body.get("entity") or self._entity or "default").strip().lower() or "default"
        cid = str(body.get("clip_id") or "").strip()
        var = str(body.get("variant") or "").strip()
        res = self._get_motion_forge().select_variant(ent, cid, var)
        self.invalidate_clip_cache(ent, cid)
        return res

    def rollback_motion_clip(self, body: dict[str, Any]) -> dict[str, Any]:
        ent = str(body.get("entity") or self._entity or "default").strip().lower() or "default"
        cid = str(body.get("clip_id") or "").strip()
        res = self._get_motion_forge().rollback_clip(ent, cid)
        self.invalidate_clip_cache(ent, cid)
        return res

    def play_gesture(self, gesture: str) -> dict[str, Any]:
        clean = (gesture or "").strip()
        if not clean:
            raise EngineError("gesture is empty")
        loaded = self._load_cached_clip_frames(self._entity, clean)
        if loaded is None:
            raise EngineError(f"motion clip {clean!r} not found for entity {self._entity!r}")
        frames, pose_matched = loaded
        worker = self._active_video_worker()
        if worker is None or not hasattr(worker, "enqueue_motion_clip"):
            raise BackendNotReady("No active video worker for gesture playback")
        speech_busy = False
        if hasattr(worker, "queued_speech_chunks") and worker.queued_speech_chunks() > 0:
            speech_busy = True
        elif hasattr(worker, "_speech_in") and bool(getattr(worker, "_speech_in", None)):
            speech_busy = True
        n = worker.enqueue_motion_clip(
            frames,
            clean,
            pose_matched=pose_matched,
            preempt_motion=True,
        )
        return {
            "ok": True,
            "entity": self._entity,
            "gesture": clean,
            "status": "skipped" if not n else ("preempted_by_speech" if speech_busy else "queued"),
            "playing": bool(n) and not speech_busy,
            "pose_matched": pose_matched,
            "frames": n,
            "amd_verified": False,
        }


def _convert_pcm_rates(pcm_bytes: bytes, *, sample_rate: int, fmt: str) -> tuple[bytes, Any]:
    """Decode mono PCM bytes and resample to (44.1 kHz s16le bytes, 16 kHz f32 array)."""
    if sample_rate <= 0:
        raise EngineError("sample_rate must be positive")
    clean_fmt = (fmt or "s16le").strip().lower()
    if clean_fmt not in ("s16le", "f32le"):
        raise EngineError(f"unsupported PCM format {fmt!r}; expected s16le or f32le")
    width = 2 if clean_fmt == "s16le" else 4
    if not pcm_bytes or len(pcm_bytes) % width != 0:
        raise EngineError("pcm payload is empty or misaligned")

    from halolive.engine.audio import floats_to_s16, resample_linear

    try:
        import numpy as np
        from scipy.signal import resample_poly

        if clean_fmt == "s16le":
            arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        else:
            arr = np.frombuffer(pcm_bytes, dtype="<f4").astype(np.float32)
        if sample_rate == SAMPLE_RATE:
            arr44 = arr
        else:
            g44 = math.gcd(sample_rate, SAMPLE_RATE)
            arr44 = resample_poly(arr, SAMPLE_RATE // g44, sample_rate // g44)
        if sample_rate == 16000:
            arr16 = arr
        else:
            g16 = math.gcd(sample_rate, 16000)
            arr16 = resample_poly(arr, 16000 // g16, sample_rate // g16)
        pcm44 = (np.clip(arr44, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
        pcm16 = np.ascontiguousarray(arr16, dtype=np.float32)
        return pcm44, pcm16
    except ImportError:
        if clean_fmt == "s16le":
            samples = [
                int.from_bytes(pcm_bytes[i : i + 2], "little", signed=True) / 32768.0
                for i in range(0, len(pcm_bytes), 2)
            ]
        else:
            samples = list(struct.unpack(f"<{len(pcm_bytes) // 4}f", pcm_bytes))
        pcm44 = floats_to_s16(resample_linear(samples, sample_rate, SAMPLE_RATE))
        pcm16 = resample_linear(samples, sample_rate, 16000)
        return pcm44, pcm16


def open_backend(name: str) -> EngineBackend:
    key = (name or "mock").strip().lower()
    if key == "mock":
        return MockBackend()
    if key == "cpu":
        return CpuBackend()
    if key == "rocm":
        return RocmBackend()
    raise EngineError(f"unknown backend {name!r}; expected mock, cpu, or rocm")
