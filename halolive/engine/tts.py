# SPDX-License-Identifier: Apache-2.0
"""Pluggable local TTS router for Halo Live (Chatterbox Turbo, Qwen3-TTS, Kokoro-82M)."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from halolive.engine.interface import BackendNotReady
from halolive.engine.speech_norm import normalize_for_speech

CHATTERBOX_PARALINGUISTIC_TAGS = (
    "chuckle",
    "laugh",
    "sigh",
    "gasp",
    "cough",
    "groan",
    "sniff",
    "shush",
    "clear throat",
)
_CHATTERBOX_TAG_ALIASES: dict[str, str] = {
    "chuckles": "chuckle",
    "chuckling": "chuckle",
    "laughs": "laugh",
    "laughing": "laugh",
    "sighs": "sigh",
    "sighing": "sigh",
    "gasps": "gasp",
    "gasping": "gasp",
    "coughs": "cough",
    "groans": "groan",
    "sniffs": "sniff",
}
_CHATTERBOX_TAG_SET = set(CHATTERBOX_PARALINGUISTIC_TAGS)
_BRACKET_TAG_RE = re.compile(r"\[([^\]\n]{1,32})\]")
_ANGLE_TAG_RE = re.compile(r"<[^>\n]{1,32}>")
_GESTURE_CUES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:\[|\()\s*(?:warm\s+smile|smiles?|smiling|happy)\s*(?:\]|\))", re.IGNORECASE), "smile"),
    (re.compile(r"(?:\[|\()\s*(?:laughs?|laughing|chuckles?|chuckling|giggles?)\s*(?:\]|\))", re.IGNORECASE), "laugh"),
    (re.compile(r"(?:\[|\()\s*(?:nods?|nodding|agrees?)\s*(?:\]|\))", re.IGNORECASE), "nod"),
    (re.compile(r"(?:\[|\()\s*(?:head[- ]?shake|shakes?\s+head)\s*(?:\]|\))", re.IGNORECASE), "head-shake"),
    (re.compile(r"(?:\[|\()\s*(?:waves?|waving)\s*(?:\]|\))", re.IGNORECASE), "wave"),
    (re.compile(r"(?:\[|\()\s*(?:winks?|winking)\s*(?:\]|\))", re.IGNORECASE), "wink"),
    (re.compile(r"(?:\[|\()\s*(?:shrugs?|shrugging)\s*(?:\]|\))", re.IGNORECASE), "shrug"),
    (re.compile(r"(?:\[|\()\s*(?:thumbs[- ]?up)\s*(?:\]|\))", re.IGNORECASE), "thumbs-up"),
)

_PAREN_STAGE_RE = re.compile(
    r"\((?:warmly|softly|gently|playfully|excited|excitedly|happily|calmly|curiously|thoughtfully|enthusiastically|laughing|chuckles?|sighs?|smiles?|whispering|pauses?)\)",
    re.IGNORECASE,
)
_PAUSE_TAG_RE = re.compile(
    r"(?:"
    r"\[\s*(?:pause(?:\s+for)?(?:\s+about)?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?|(\d+(?:\.\d+)?)\s*-?\s*(?:s|sec|secs|second|seconds)\s+pause|pause)\s*\]"
    r"|\(\s*(?:pause(?:\s+for)?(?:\s+about)?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?|pauses?(?:\s+for)?(?:\s+about)?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?|pause)\s*\)"
    r"|<break\b[^>]*time=[\"']?(\d+(?:\.\d+)?)\s*(?:s|ms)?[\"']?[^>]*/?>"
    r")",
    re.IGNORECASE,
)


def split_pause_segments(text: str) -> list[tuple[str, float]]:
    """Split text on explicit pause tags into [(segment_text, trailing_pause_seconds)]."""
    src = text or ""
    matches = list(_PAUSE_TAG_RE.finditer(src))
    if not matches:
        return [(src, 0.0)]
    out: list[tuple[str, float]] = []
    pos = 0
    for m in matches:
        chunk = src[pos : m.start()].strip()
        raw_num = next((g for g in m.groups() if g is not None), None)
        if raw_num is not None:
            try:
                dur = float(raw_num)
                if "ms" in m.group(0).lower() and "<break" in m.group(0).lower():
                    dur /= 1000.0
            except ValueError:
                dur = 2.0
        else:
            dur = 2.0
        dur = max(0.2, min(4.0, dur))
        out.append((chunk, dur))
        pos = m.end()
    tail = src[pos:].strip()
    if tail:
        out.append((tail, 0.0))
    return out

_STATS_LOCK = threading.Lock()
_LAST_STATS: dict[str, Any] = {
    "backend": None,
    "last_tts_ms": None,
    "last_audio_s": None,
    "last_rtf": None,
}
_RUNTIME_TTS_OVERRIDE: str | None = None
_RUNTIME_VOICE_REF_OVERRIDE: str | None = None
_RUNTIME_KOKORO_VOICE_OVERRIDE: str | None = None


def set_voice_ref_override(path: str | None) -> None:
    global _RUNTIME_VOICE_REF_OVERRIDE
    with _STATS_LOCK:
        clean = (path or "").strip()
        _RUNTIME_VOICE_REF_OVERRIDE = clean or None


def set_kokoro_voice_override(voice: str | None) -> None:
    global _RUNTIME_KOKORO_VOICE_OVERRIDE
    with _STATS_LOCK:
        clean = (voice or "").strip()
        _RUNTIME_KOKORO_VOICE_OVERRIDE = clean or None


def default_kokoro_voice() -> str:
    with _STATS_LOCK:
        override = _RUNTIME_KOKORO_VOICE_OVERRIDE
    if override:
        return override
    return os.environ.get("HALOLIVE_KOKORO_VOICE", "af_heart").strip() or "af_heart"


def default_voice_ref_path() -> Path:
    with _STATS_LOCK:
        override = _RUNTIME_VOICE_REF_OVERRIDE
    if override:
        return Path(os.path.expanduser(override))
    raw = os.environ.get("HALOLIVE_VOICE_REF", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path.home() / ".config" / "halolive" / "voice_ref.wav"


def default_chatterbox_dir() -> Path:
    raw = os.environ.get("HALOLIVE_CHATTERBOX_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path(__file__).resolve().parents[2] / "weights" / "chatterbox-turbo"


def default_qwen3_dir() -> Path:
    raw = os.environ.get("HALOLIVE_QWEN3_TTS_MODEL", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    repo_06b = Path(__file__).resolve().parents[2] / "weights" / "qwen3-tts" / "Qwen3-TTS-12Hz-0.6B-Base"
    if repo_06b.is_dir():
        return repo_06b
    local_17b = Path.home() / "models" / "media" / "Qwen-Qwen3-TTS-12Hz-1.7B-Base"
    if (local_17b / "config.json").is_file():
        return local_17b
    return repo_06b


def _chatterbox_available() -> bool:
    ckpt = default_chatterbox_dir()
    ref = default_voice_ref_path()
    return (ckpt / "t3_turbo_v1.safetensors").is_file() and ref.is_file()


def _qwen3_available() -> bool:
    model_dir = default_qwen3_dir()
    ref = default_voice_ref_path()
    tf457 = Path(__file__).resolve().parents[2] / "tf457"
    return (model_dir / "config.json").is_file() and tf457.is_dir() and ref.is_file()


def normalize_tts_name(name: str | None) -> str:
    val = (name or "").strip().lower()
    if val in ("", "auto"):
        return "auto"
    if val in ("chatterbox", "chatterbox-turbo", "chatterbox_turbo", "turbo"):
        return "chatterbox"
    if val in ("qwen3", "qwen3-tts", "qwen3_tts", "qwen"):
        return "qwen3"
    if val in ("kokoro", "kokoro-82m", "kokoro_82m"):
        return "kokoro"
    return val


def active_tts_backend(requested: str | None = None) -> str:
    if requested is not None:
        raw: str | None = requested
    else:
        with _STATS_LOCK:
            raw = _RUNTIME_TTS_OVERRIDE
        if raw is None:
            raw = os.environ.get("HALOLIVE_TTS", "auto")
    choice = normalize_tts_name(raw)
    if choice == "auto":
        if _chatterbox_available():
            return "chatterbox"
        if _qwen3_available():
            return "qwen3"
        return "kokoro"
    if choice in ("chatterbox", "qwen3", "kokoro"):
        return choice
    raise BackendNotReady(
        f"Unknown HALOLIVE_TTS={choice!r}; expected auto, chatterbox, qwen3, or kokoro."
    )


def set_active_tts_backend(requested: str | None) -> dict[str, Any]:
    """Set or clear the in-process runtime TTS backend override and return current info."""
    global _RUNTIME_TTS_OVERRIDE
    choice = normalize_tts_name(requested)
    if choice not in ("auto", "chatterbox", "qwen3", "kokoro"):
        raise BackendNotReady(
            f"Unknown TTS backend {choice!r}; expected auto, chatterbox, qwen3, or kokoro."
        )
    with _STATS_LOCK:
        _RUNTIME_TTS_OVERRIDE = None if choice == "auto" else choice
    return tts_health_info()


def extract_gesture_cue(text: str) -> str | None:
    """Return canonical motion clip id matching the first stage cue in text, if any."""
    raw = str(text or "")
    for pat, clip_id in _GESTURE_CUES:
        if pat.search(raw):
            return clip_id
    return None


def split_first_clause(
    text: str,
    *,
    min_clause_chars: int = 18,
    min_total_chars: int = 48,
) -> list[str]:
    """Split a multi-sentence or multi-clause utterance after clause 1 for lower first-audio latency."""
    clean = " ".join(str(text or "").split()).strip()
    if len(clean) < min_total_chars:
        return [clean] if clean else []
    best_end = -1
    for sep in (". ", "! ", "? ", ", ", "; ", ": ", " — ", " - "):
        pos = clean.find(sep, min_clause_chars)
        if pos != -1 and (len(clean) - (pos + len(sep))) >= 14:
            cand = pos + (1 if sep[0] in (".", "!", "?", ",", ";", ":") else 0)
            if best_end == -1 or cand < best_end:
                best_end = cand
    if best_end == -1:
        return [clean]
    head = clean[:best_end].strip()
    tail = clean[best_end:].lstrip(" ,;:-—").strip()
    if len(head) < min_clause_chars or len(tail) < 12:
        return [clean]
    return [head, tail]


def split_streaming_clauses(
    text: str,
    *,
    first_max_chars: int = 55,
    next_max_chars: int = 120,
    min_clause_chars: int = 18,
) -> list[str]:
    """Chunk speech so clause 0 completes quickly (<=first_max_chars when punctuated) and tail streams."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return []
    first_cap = max(24, int(first_max_chars))
    next_cap = max(48, int(next_max_chars))
    if len(clean) <= first_cap:
        return [clean]

    seps = (". ", "! ", "? ", "; ", ": ", ", ", " — ", " - ")
    out: list[str] = []
    rem = clean
    first = True
    while rem:
        cap = first_cap if first else next_cap
        if len(rem) <= cap:
            out.append(rem)
            break
        best_end = -1
        for sep in seps:
            pos = rem.find(sep, min_clause_chars)
            if pos != -1 and pos <= cap and (len(rem) - (pos + len(sep))) >= 12:
                cand = pos + (1 if sep[0] in (".", "!", "?", ",", ";", ":") else 0)
                if first:
                    if best_end == -1 or cand < best_end:
                        best_end = cand
                else:
                    if cand > best_end:
                        best_end = cand
        if best_end == -1:
            if len(rem) > cap + 24:
                ws = rem.rfind(" ", min_clause_chars, cap + 1)
                if ws != -1 and (len(rem) - ws) >= 12:
                    best_end = ws
        if best_end == -1:
            out.append(rem)
            break
        head = rem[:best_end].strip()
        tail = rem[best_end:].lstrip(" ,;:-—").strip()
        if len(head) < min_clause_chars or len(tail) < 12:
            out.append(rem)
            break
        out.append(head)
        rem = tail
        first = False
    return out


def clean_for_tts(text: str, backend: str | None = None) -> str:
    """Clean LLM text for the selected TTS backend, keeping Chatterbox native cues only for Chatterbox."""
    resolved = active_tts_backend(backend)
    raw = str(text or "")
    raw = _ANGLE_TAG_RE.sub(" ", raw)
    raw = _PAREN_STAGE_RE.sub(" ", raw)

    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1).strip().lower()
        canonical = _CHATTERBOX_TAG_ALIASES.get(inner, inner)
        if resolved == "chatterbox" and canonical in _CHATTERBOX_TAG_SET:
            return f" [{canonical}] "
        return " "

    cleaned = _BRACKET_TAG_RE.sub(_replace_bracket, raw)
    if os.environ.get("HALOLIVE_TTS_NORM", "1").strip() != "0":
        saved_tags: list[str] = []

        def _stash_cb_tag(m: re.Match[str]) -> str:
            idx = len(saved_tags)
            saved_tags.append(m.group(0))
            return f"__CB_TAG_{idx}__"

        cleaned = _BRACKET_TAG_RE.sub(_stash_cb_tag, cleaned)
        cleaned = normalize_for_speech(cleaned)
        for idx, tag in enumerate(saved_tags):
            cleaned = cleaned.replace(f"__CB_TAG_{idx}__", tag)

    cleaned = cleaned.replace("**", "").replace("*", "").replace("`", "")
    cleaned = re.sub(r"^\s*[,;:!?.—-]+\s*", "", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned


def polish_speech_audio(
    wav: np.ndarray,
    *,
    sample_rate: int = 24000,
    target_rms_db: float = -20.0,
    peak_limit_db: float = -1.0,
    add_room_tone: bool = True,
    room_tone_db: float = -54.0,
    fixed_gain: float | None = None,
) -> np.ndarray:
    """Gentle loudness leveling + subtle room-tone continuity for natural studio presence.

    Levels active speech RMS toward ``target_rms_db`` (clamped to +-6 dB gain so
    whispers/soft lines stay gentle), applies soft-knee peak limiting at
    ``peak_limit_db``, and adds an imperceptible 1/f room-tone floor so pauses
    between clauses never sound vacuum-gated. When ``fixed_gain`` is provided
    (for multi-chunk streaming), applies a uniform gain across chunks so seams
    never experience a loudness step.
    """
    mono = np.asarray(wav, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono
    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
    if fixed_gain is not None:
        gain = max(0.5, min(2.0, float(fixed_gain)))
        mono = mono * gain
    else:
        # Active-sample RMS ignores digital silence so quiet gaps don't over-boost gain.
        active = mono[np.abs(mono) > 0.008]
        if active.size >= max(160, int(0.02 * sample_rate)):
            rms = float(np.sqrt(np.mean(active * active) + 1e-12))
            target_rms = 10.0 ** (target_rms_db / 20.0)
            gain = target_rms / max(rms, 1e-6)
            gain = max(0.5, min(2.0, gain))  # +-6 dB cap
            mono = mono * gain
    peak_limit = 10.0 ** (peak_limit_db / 20.0)
    peak = float(np.max(np.abs(mono)))
    if peak > peak_limit:
        # Soft-knee tanh limiting above 0.75 * peak_limit preserves transient warmth.
        knee = peak_limit * 0.75
        excess = np.maximum(0.0, np.abs(mono) - knee)
        headroom = max(1e-4, peak_limit - knee)
        shaped = knee + headroom * np.tanh(excess / headroom)
        mono = np.sign(mono) * np.where(np.abs(mono) > knee, shaped, np.abs(mono))
    if add_room_tone and mono.size >= 64:
        rng = np.random.default_rng(int(mono.size) & 0xFFFF)
        white = rng.standard_normal(mono.size).astype(np.float32)
        # Lightweight 1-pole low-pass approximates pink room tone in <0.1 ms.
        tone = np.empty_like(white)
        acc = 0.0
        for i in range(0, min(white.size, 256)):
            acc = 0.92 * acc + 0.08 * float(white[i])
            tone[i] = acc
        if white.size > 256:
            # Vectorized short-block smoothing for the rest
            k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
            tone[256:] = np.convolve(white[256:], k, mode="same")
        t_rms = float(np.sqrt(np.mean(tone * tone) + 1e-12))
        target_floor = 10.0 ** (room_tone_db / 20.0)
        mono = mono + tone * (target_floor / max(t_rms, 1e-9))
    return np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)


def _audio_polish_enabled() -> bool:
    if os.environ.get("HALOLIVE_AUDIO_POLISH", "1").strip() == "0":
        return False
    try:
        from halolive.mind.capabilities import load_capabilities

        pres = load_capabilities().get("presence") or {}
        return bool(pres.get("audio_polish", True))
    except Exception:
        return True


def resample_24k_to_44k_16k(
    wav_24k: np.ndarray, *, fixed_gain: float | None = None
) -> tuple[bytes, np.ndarray]:
    """Convert 24 kHz mono float32 waveform to (44.1 kHz s16le bytes, 16 kHz float32 array)."""
    from scipy.signal import resample_poly

    mono = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return b"", np.zeros(0, dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
    if _audio_polish_enabled():
        mono = polish_speech_audio(mono, sample_rate=24000, fixed_gain=fixed_gain)
    mono = np.clip(mono, -1.0, 1.0)

    pcm_44k = resample_poly(mono, 147, 80).astype(np.float32, copy=False)
    pcm_44k_s16 = (np.clip(pcm_44k, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    pcm_16k = resample_poly(mono, 2, 3).astype(np.float32, copy=False)
    return pcm_44k_s16, pcm_16k


def _synth_single_segment(resolved: str, cleaned: str, *, mood: str) -> tuple[bytes, np.ndarray]:
    if resolved == "chatterbox":
        from halolive.engine.chatterbox_voice import synthesize_pcm as cb_synth

        return cb_synth(cleaned, mood=mood)
    if resolved == "qwen3":
        from halolive.engine.qwen3_voice import synthesize_pcm as q3_synth

        return q3_synth(cleaned, mood=mood)
    from halolive.engine.kokoro_voice import synthesize_pcm as ko_synth

    return ko_synth(cleaned)


def _trim_edge_silence_pair(
    pcm44: bytes,
    pcm16: np.ndarray,
    *,
    trim_leading: bool,
    trim_trailing: bool,
    keep_ms: float = 35.0,
    threshold_db: float = -40.0,
) -> tuple[bytes, np.ndarray]:
    """Trim leading/trailing silence on a 44.1 kHz / 16 kHz pair for tight [pause Ns] splicing."""
    wav = np.asarray(pcm16, dtype=np.float32).reshape(-1)
    n16 = int(wav.size)
    n44 = len(pcm44) // 2
    if n16 < int(0.12 * 16000) or n44 <= 0 or (not trim_leading and not trim_trailing):
        return pcm44, wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return pcm44, wav

    win = max(1, int(0.010 * 16000))
    hop = max(1, int(0.0025 * 16000))
    if n16 <= win:
        return pcm44, wav

    sq = np.square(wav, dtype=np.float32)
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    idx = np.arange(0, n16 - win + 1, hop)
    rms = np.sqrt(np.maximum(0.0, (csum[idx + win] - csum[idx]) / float(win)))
    thr = max(0.008, peak * (10.0 ** (threshold_db / 20.0)))
    active = np.where(rms >= thr)[0]
    if active.size == 0:
        return pcm44, wav

    keep16 = max(0, int(round(keep_ms * 16000.0 / 1000.0)))
    first_samp = int(idx[int(active[0])])
    last_samp = int(idx[int(active[-1])] + win)

    start16 = max(0, first_samp - keep16) if trim_leading else 0
    end16 = min(n16, last_samp + keep16) if trim_trailing else n16
    if end16 - start16 < int(0.06 * 16000):
        return pcm44, wav
    if start16 == 0 and end16 == n16:
        return pcm44, wav

    start44 = max(0, min(n44, int(round((start16 / float(n16)) * n44))))
    end44 = max(start44, min(n44, int(round((end16 / float(n16)) * n44))))
    return pcm44[start44 * 2 : end44 * 2], wav[start16:end16].copy()


def synthesize_pcm(
    text: str,
    *,
    mood: str = "warm",
    backend: str | None = None,
) -> tuple[bytes, np.ndarray]:
    resolved = active_tts_backend(backend)
    segments = split_pause_segments(text)

    t0 = time.perf_counter()
    if len(segments) == 1 and segments[0][1] == 0.0:
        cleaned = clean_for_tts(segments[0][0], backend=resolved)
        if not cleaned:
            return b"", np.zeros(0, dtype=np.float32)
        pcm44, pcm16 = _synth_single_segment(resolved, cleaned, mood=mood)
    else:
        pcm44_parts: list[bytes] = []
        pcm16_parts: list[np.ndarray] = []
        after_pause = False
        for seg_text, pause_s in segments:
            cleaned = clean_for_tts(seg_text, backend=resolved)
            if cleaned:
                s44, s16 = _synth_single_segment(resolved, cleaned, mood=mood)
                if s44 or getattr(s16, "size", 0) > 0:
                    s44, s16 = _trim_edge_silence_pair(
                        s44,
                        s16,
                        trim_leading=after_pause,
                        trim_trailing=(pause_s > 0.0),
                    )
                if s44:
                    pcm44_parts.append(s44)
                if getattr(s16, "size", 0) > 0:
                    pcm16_parts.append(s16)
            if pause_s > 0.0:
                n44 = int(round(pause_s * 44100.0))
                n16 = int(round(pause_s * 16000.0))
                if n44 > 0:
                    pcm44_parts.append(b"\x00" * (n44 * 2))
                if n16 > 0:
                    pcm16_parts.append(np.zeros(n16, dtype=np.float32))
            after_pause = pause_s > 0.0
        if not pcm44_parts:
            return b"", np.zeros(0, dtype=np.float32)
        pcm44 = b"".join(pcm44_parts)
        pcm16 = np.concatenate(pcm16_parts) if pcm16_parts else np.zeros(0, dtype=np.float32)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    audio_s = (len(pcm44) / 2.0) / 44100.0 if pcm44 else 0.0
    rtf = (dt_ms / 1000.0) / max(audio_s, 1e-6) if audio_s > 0.0 else None

    with _STATS_LOCK:
        _LAST_STATS["backend"] = resolved
        _LAST_STATS["last_tts_ms"] = round(dt_ms, 1)
        _LAST_STATS["last_audio_s"] = round(audio_s, 3)
        _LAST_STATS["last_rtf"] = round(rtf, 3) if rtf is not None else None
    return pcm44, pcm16


def streaming_tts_enabled(backend: str | None = None) -> bool:
    """Return True when true token-chunk streaming TTS is active for the selected backend."""
    if os.environ.get("HALOLIVE_TTS_STREAMING", "1").strip() == "0":
        return False
    resolved = active_tts_backend(backend)
    if resolved != "chatterbox":
        return False
    try:
        from halolive.mind.capabilities import load_capabilities

        pres = load_capabilities().get("presence") or {}
        return bool(pres.get("streaming_tts", True))
    except Exception:
        return True


def synthesize_pcm_stream(
    text: str,
    *,
    mood: str = "warm",
    backend: str | None = None,
    should_stop: Any = None,
):
    """Yield ``(pcm44_bytes, pcm16_f32)`` chunks incrementally when supported, else single chunk."""
    resolved = active_tts_backend(backend)
    segments = split_pause_segments(text)
    t0 = time.perf_counter()
    first_chunk_ms: float | None = None
    total_bytes = 0

    if resolved == "chatterbox" and streaming_tts_enabled("chatterbox") and len(segments) == 1 and segments[0][1] == 0.0:
        from halolive.engine.chatterbox_voice import synthesize_pcm_stream as cb_stream

        cleaned = clean_for_tts(segments[0][0], backend="chatterbox")
        if not cleaned:
            return
        for pcm44, pcm16 in cb_stream(cleaned, mood=mood, should_stop=should_stop):
            if should_stop is not None and should_stop():
                break
            if pcm44:
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                total_bytes += len(pcm44)
                yield pcm44, pcm16
        dt_ms = (time.perf_counter() - t0) * 1000.0
        audio_s = (total_bytes / 2.0) / 44100.0 if total_bytes else 0.0
        rtf = (dt_ms / 1000.0) / max(audio_s, 1e-6) if audio_s > 0.0 else None
        with _STATS_LOCK:
            _LAST_STATS["backend"] = resolved
            _LAST_STATS["last_tts_ms"] = round(first_chunk_ms if first_chunk_ms is not None else dt_ms, 1)
            _LAST_STATS["last_tts_total_ms"] = round(dt_ms, 1)
            _LAST_STATS["last_audio_s"] = round(audio_s, 3)
            _LAST_STATS["last_rtf"] = round(rtf, 3) if rtf is not None else None
            _LAST_STATS["streaming"] = True
        return

    pcm44, pcm16 = synthesize_pcm(text, mood=mood, backend=resolved)
    with _STATS_LOCK:
        _LAST_STATS["streaming"] = False
    if pcm44:
        yield pcm44, pcm16


def warmup_tts() -> dict[str, Any]:
    resolved = active_tts_backend()
    if resolved == "chatterbox" and streaming_tts_enabled("chatterbox"):
        # Pass 1 loads weights + compiles MIOpen kernels; pass 2 records true warm streaming TTFA.
        for _chunk in synthesize_pcm_stream("Ready to talk whenever you are.", mood="warm", backend=resolved):
            pass
        for _chunk in synthesize_pcm_stream("Hello there, ready when you are.", mood="warm", backend=resolved):
            pass
    else:
        synthesize_pcm("Hello.", mood="warm", backend=resolved)
    return tts_health_info()


def tts_health_info() -> dict[str, Any]:
    resolved = active_tts_backend()
    with _STATS_LOCK:
        stats = dict(_LAST_STATS)
    kokoro_voice = default_kokoro_voice()
    try:
        kokoro_speed = float(os.environ.get("HALOLIVE_KOKORO_SPEED", "1.0").strip() or "1.0")
    except ValueError:
        kokoro_speed = 1.0

    ref_path = default_voice_ref_path()
    if resolved == "chatterbox":
        repo = "ResembleAI/chatterbox-turbo"
        voice = ref_path.name if ref_path.is_file() else "builtin"
        lic = "MIT"
    elif resolved == "qwen3":
        repo = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
        voice = ref_path.name if ref_path.is_file() else "unset"
        lic = "Apache-2.0"
    else:
        repo = "hexgrad/Kokoro-82M"
        voice = f"{kokoro_voice}@{kokoro_speed:.2f}"
        lic = "Apache-2.0"

    return {
        "backend": resolved,
        "repo": repo,
        "voice": voice,
        "voice_ref": str(ref_path) if ref_path.is_file() else None,
        "kokoro_voice": kokoro_voice,
        "kokoro_speed": kokoro_speed,
        "license": lic,
        "last_tts_ms": stats.get("last_tts_ms"),
        "last_tts_total_ms": stats.get("last_tts_total_ms"),
        "last_audio_s": stats.get("last_audio_s"),
        "last_rtf": stats.get("last_rtf"),
        "streaming": bool(stats.get("streaming", False)),
    }
