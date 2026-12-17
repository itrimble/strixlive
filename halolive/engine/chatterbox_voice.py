# SPDX-License-Identifier: Apache-2.0
"""Chatterbox Turbo (350M) voice synthesis with cached speaker conditionals."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from halolive.engine.interface import BackendNotReady
from halolive.engine.qwen3_voice import trim_speech_silence
from halolive.engine.tts import (
    clean_for_tts,
    default_chatterbox_dir,
    default_voice_ref_path,
    resample_24k_to_44k_16k,
)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"model": None, "ref_key": None}

_MOOD_SAMPLING: dict[str, tuple[float, float]] = {
    "warm": (0.78, 0.95),
    "curious": (0.85, 0.95),
    "playful": (0.90, 0.95),
    "excited": (0.92, 0.96),
    "soft": (0.68, 0.92),
    "thoughtful": (0.72, 0.93),
}


def _load_model() -> Any:
    with _LOCK:
        model = _CACHE["model"]
        ref_path = default_voice_ref_path()
        ref_key: tuple[str, float] | None = None
        if ref_path.is_file():
            ref_key = (str(ref_path), ref_path.stat().st_mtime)

        if model is None:
            try:
                import torch
                from chatterbox.tts_turbo import ChatterboxTurboTTS
            except ImportError as exc:
                raise BackendNotReady(
                    "chatterbox-tts is not installed in this Python environment."
                ) from exc

            if not torch.cuda.is_available():
                raise BackendNotReady(
                    "Chatterbox Turbo requires a visible ROCm/CUDA GPU."
                )

            ckpt_dir = default_chatterbox_dir()
            if (ckpt_dir / "t3_turbo_v1.safetensors").is_file():
                model = ChatterboxTurboTTS.from_local(str(ckpt_dir), "cuda")
            else:
                model = ChatterboxTurboTTS.from_pretrained("cuda")

            # pyloudnorm returns float64, which fails float32 mel_filter matmul on ROCm.
            orig_norm = model.norm_loudness
            model.norm_loudness = (
                lambda wav, sr, target_lufs=-27: np.asarray(
                    orig_norm(wav, sr, target_lufs), dtype=np.float32
                )
            )
            _CACHE["model"] = model
            _CACHE["ref_key"] = None

        if ref_key is not None and _CACHE["ref_key"] != ref_key:
            model.prepare_conditionals(str(ref_path), exaggeration=0.0, norm_loudness=True)
            _CACHE["ref_key"] = ref_key
        elif ref_key is None and model.conds is None:
            raise BackendNotReady(
                f"Chatterbox Turbo reference audio not found: {ref_path}"
            )
        return model


def synthesize_pcm(text: str, *, mood: str = "warm") -> tuple[bytes, np.ndarray]:
    """Synthesize cleaned speech via Chatterbox Turbo -> (44.1 kHz s16le, 16 kHz f32)."""
    cleaned = clean_for_tts(text, backend="chatterbox")
    if not cleaned:
        return b"", np.zeros(0, dtype=np.float32)

    import torch

    temp, top_p = _MOOD_SAMPLING.get(mood, _MOOD_SAMPLING["warm"])
    model = _load_model()

    with _LOCK, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        wav_t = model.generate(
            cleaned,
            temperature=temp,
            top_p=top_p,
            repetition_penalty=1.2,
        )
    wav_np = wav_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if os.environ.get("HALOLIVE_TTS_TRIM_SILENCE", "1").strip() != "0":
        wav_np = trim_speech_silence(wav_np, sr=24000)
    return resample_24k_to_44k_16k(wav_np)
