# SPDX-License-Identifier: Apache-2.0
"""Kokoro-82M voice. Default on the ROCm backend.

hexgrad/Kokoro-82M and the kokoro package are Apache-2.0. Audio is 24 kHz.
``KPipeline(..., device='cuda')`` uses the HIP device when ROCm PyTorch reports
``torch.cuda.is_available()``.

Fish Speech S2-Pro and Drama 3 stay optional and are not called. Fish documents
Drama 3 as NVIDIA-only, and S2-Pro's ROCm path is their Docker image, which
strix1 could not run (podman only, and it was not attempted).

An independent script on strix1 on 2026-12-13, using kokoro 0.9.4 and voice
af_heart, measured warm time-to-first-audio of 0.38–0.47 s. This module has
not been executed on AMD.
"""

from __future__ import annotations

import contextlib
import os
import re
from typing import Any

from halolive.engine.audio import KOKORO_RATE, PARAKEET_RATE, chunks_from_pcm, resample_linear, samples_for_sal1
from halolive.engine.interface import BackendNotReady, MediaChunk, SAMPLE_RATE

KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_VERSION = "0.9.4"
DEFAULT_VOICE = "af_heart"
_PIPELINE: Any = None
_VOICE_CACHE: dict[str, Any] = {}
_STAGE_TAG_RE = re.compile(r"\[[^\]]{1,40}\]")
_MD_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+\.)\s+")
_MD_BOLD_RE = re.compile(r"(\*\*|__)(.*?)\1")
_MD_ITALIC_RE = re.compile(r"(?<!\w)\*([^\*\n]+?)\*(?!\w)")


def clean_tts_text(text: str) -> str:
    """Strip SparkLive vocal tags and markdown syntax before Kokoro TTS."""
    cleaned = _STAGE_TAG_RE.sub(" ", text or "")
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", " ", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_BOLD_RE.sub(r"\2", cleaned)
    cleaned = _MD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "")
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def voice_choice() -> str:
    return os.environ.get("HALOLIVE_VOICE", "kokoro").strip().lower() or "kokoro"


def synthesize(text: str, *, mood: str) -> list[MediaChunk]:
    choice = voice_choice()
    if choice not in ("kokoro", "fish", "fish-s2-pro", "drama3", "s2-pro"):
        raise BackendNotReady(f"unknown HALOLIVE_VOICE {choice!r}")
    if choice != "kokoro":
        raise BackendNotReady(
            "Fish S2-Pro and Drama 3 are optional and not loaded. "
            "HALOLIVE_VOICE=kokoro is the working default. "
            "Drama 3 is documented by Fish as NVIDIA-only. S2-Pro's ROCm image was not run on strix1."
        )
    samples = _kokoro_samples(text)
    pcm = samples_for_s16(samples)
    note = (
        f"Kokoro-82M voice {os.environ.get('HALOLIVE_KOKORO_VOICE', DEFAULT_VOICE)} "
        f"at {KOKORO_RATE} Hz, resampled to 44100. Mood {mood} is recorded and does not "
        "select a Kokoro voice. Frames are a flat color. FlashHead has not run. "
        "This Kokoro call has not been timed inside Halo Live on AMD."
    )
    return chunks_from_pcm(pcm, backend="rocm", note=note)


def samples_for_s16(samples: list[float]) -> bytes:
    return samples_for_sal1(samples, KOKORO_RATE)


def synthesize_pcm(text: str) -> tuple[bytes, Any]:
    """Synthesize ``text`` once and return ``(pcm_44100_s16le, pcm_16000_f32)``."""
    import numpy as np

    arr24 = _kokoro_array(text)
    try:
        from scipy.signal import resample_poly

        arr44 = resample_poly(arr24, 147, 80)  # 24000 * 147 / 80 == 44100
        arr16 = resample_poly(arr24, 2, 3)  # 24000 * 2 / 3 == 16000
        pcm44 = (np.clip(arr44, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
        pcm16 = np.ascontiguousarray(arr16, dtype=np.float32)
    except ImportError:
        samples = arr24.tolist()
        pcm44 = samples_for_s16(samples)
        pcm16 = np.asarray(
            resample_linear(samples, KOKORO_RATE, PARAKEET_RATE), dtype=np.float32
        )
    if len(pcm44) % 2 != 0:
        pcm44 += b"\x00"
    assert SAMPLE_RATE == 44100
    return pcm44, pcm16


def parse_voice_blend(spec: str) -> list[tuple[str, float]]:
    """Parse ``'em_alex:0.55+am_onyx:0.45'`` or ``'am_onyx'`` into normalized weights."""
    clean = (spec or DEFAULT_VOICE).strip()
    if not clean:
        return [(DEFAULT_VOICE, 1.0)]
    parts: list[tuple[str, float]] = []
    for raw in clean.split("+"):
        token = raw.strip()
        if not token:
            continue
        if ":" in token:
            name_part, weight_part = token.split(":", 1)
            name = name_part.strip()
            try:
                weight = float(weight_part.strip())
            except ValueError:
                weight = 1.0
        else:
            name = token
            weight = 1.0
        if name and weight > 0.0:
            parts.append((name, weight))
    if not parts:
        return [(DEFAULT_VOICE, 1.0)]
    total = sum(w for _n, w in parts)
    return [(n, w / total) for n, w in parts]


def _resolve_voice(pipeline: Any, voice_spec: str) -> Any:
    clean = (voice_spec or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    if "+" not in clean and ":" not in clean:
        return clean
    if clean in _VOICE_CACHE:
        return _VOICE_CACHE[clean]
    components = parse_voice_blend(clean)
    if len(components) == 1:
        return components[0][0]
    blended = None
    for name, weight in components:
        tensor = pipeline.load_voice(name)
        if blended is None:
            blended = tensor.float().clone() * weight
        else:
            blended = blended + tensor.to(device=blended.device).float() * weight
    _VOICE_CACHE[clean] = blended
    return blended


def _kokoro_array(text: str) -> Any:
    import numpy as np
    import torch

    from halolive.engine.tts import default_kokoro_voice

    cleaned = clean_tts_text(text)
    if not cleaned:
        raise BackendNotReady("Kokoro text empty after stripping stage tags")
    pipeline = _load()
    voice_spec = default_kokoro_voice()
    voice = _resolve_voice(pipeline, voice_spec)
    try:
        speed = max(0.6, min(1.5, float(os.environ.get("HALOLIVE_KOKORO_SPEED", "1.0"))))
    except ValueError:
        speed = 1.0
    use_fp16 = os.environ.get("HALOLIVE_KOKORO_FP16", "1").strip() != "0" and bool(torch.cuda.is_available())
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()
    pieces: list[Any] = []
    try:
        # Disable MIOpen (cudnn) during Kokoro Conv1d so variable sentence lengths
        # do not trigger 15-25s MIOpen solver searches on every new utterance.
        with torch.backends.cudnn.flags(enabled=False), amp_ctx:
            generator = pipeline(cleaned, voice=voice, speed=speed)
            for _graphemes, _phonemes, audio in generator:
                arr = (
                    audio.detach().float().cpu().numpy()
                    if hasattr(audio, "detach")
                    else np.asarray(audio, dtype=np.float32)
                )
                arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                if arr.size:
                    pieces.append(arr)
    except TypeError as exc:
        raise BackendNotReady(f"Kokoro pipeline rejected the call: {exc}") from exc
    if not pieces:
        raise BackendNotReady("Kokoro returned no audio")
    if len(pieces) == 1:
        return np.ascontiguousarray(pieces[0], dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


def _kokoro_samples(text: str) -> list[float]:
    return _kokoro_array(text).tolist()


def _as_floats(audio: Any) -> list[float]:
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    try:
        import numpy as np
    except ImportError as exc:
        raise BackendNotReady("numpy is required for Kokoro audio. Install the rocm extra.") from exc
    array = np.asarray(audio, dtype=np.float32).reshape(-1)
    return array.tolist()


def _load() -> Any:
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    try:
        import torch
        from kokoro import KPipeline
    except ImportError as exc:
        raise BackendNotReady(
            "Kokoro is not installed. Install the rocm extra (kokoro==0.9.4) and espeak-ng. "
            "See STRIX_TEST.md."
        ) from exc
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        raise BackendNotReady(
            "Kokoro on the rocm backend needs a HIP build of PyTorch and a visible GPU."
        )
    try:
        pipeline = KPipeline(lang_code="a", repo_id=KOKORO_REPO, device="cuda")
    except TypeError:
        pipeline = KPipeline(lang_code="a", device="cuda")
    _wrap_stft_inverse_fp32(pipeline, torch)
    _PIPELINE = pipeline
    return pipeline


def _wrap_stft_inverse_fp32(pipeline: Any, torch: Any) -> None:
    """Force fp32 in Kokoro's iSTFT so fp16 autocast avoids ComplexHalf fallback."""
    model = getattr(pipeline, "model", None)
    decoder = getattr(model, "decoder", None)
    generator = getattr(decoder, "generator", None)
    stft = getattr(generator, "stft", None)
    orig_inv = getattr(stft, "inverse", None)
    if stft is None or orig_inv is None or getattr(orig_inv, "_halolive_fp32", False):
        return

    def _inv_fp32(mag: Any, phase: Any) -> Any:
        with torch.amp.autocast("cuda", enabled=False):
            return orig_inv(mag.float(), phase.float())

    _inv_fp32._halolive_fp32 = True  # type: ignore[attr-defined]
    stft.inverse = _inv_fp32
