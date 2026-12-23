# SPDX-License-Identifier: Apache-2.0
"""CPU acoustic prosody / emotion cue extractor + active avatar backchanneling controller.

Runs in <2 ms on Zen 5 CPU (0% GPU, zero external weights) over incoming 16 kHz user
speech PCM/WAV to surface vocal energy, pitch expressiveness, speaking cadence, and
laughter bursts into the 35B system hint and mood controller.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np

from halolive.turn_detector import pcm16_or_wav_to_float16k

SAMPLE_RATE = 16000


def _estimate_f0_hz(frame: np.ndarray, *, sr: int = SAMPLE_RATE) -> float | None:
    """Fast autocorrelation fundamental-frequency estimator in [75 Hz, 420 Hz]."""
    if frame.size < 320:
        return None
    centered = frame - float(np.mean(frame))
    energy = float(np.dot(centered, centered))
    if energy < 1e-4:
        return None
    min_lag = max(1, int(sr / 420.0))
    max_lag = min(frame.size - 1, int(sr / 75.0))
    if max_lag <= min_lag:
        return None
    # FFT autocorrelation for speed
    n_fft = 1 << (frame.size * 2 - 1).bit_length()
    spec = np.fft.rfft(centered, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    if ac[0] <= 1e-8:
        return None
    seg = ac[min_lag : max_lag + 1]
    best_rel = int(np.argmax(seg))
    peak = float(seg[best_rel]) / float(ac[0])
    if peak < 0.35:
        return None
    return float(sr) / float(min_lag + best_rel)


def analyze_user_prosody(audio: bytes | np.ndarray) -> dict[str, Any]:
    """Analyze 16 kHz user speech PCM/WAV into compact prosody features & tone label."""
    t0 = time.perf_counter()
    wav = pcm16_or_wav_to_float16k(audio)
    dur_s = wav.size / float(SAMPLE_RATE)
    if wav.size < 3200:
        return {
            "tone": "calm",
            "confidence": 0.0,
            "suggested_mood": None,
            "rms_dbfs": -60.0,
            "f0_median_hz": None,
            "f0_range_st": 0.0,
            "burst_rate_hz": 0.0,
            "dur_s": round(dur_s, 3),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 30 ms frames, 15 ms hop
    win = 480
    hop = 240
    n_frames = max(1, (wav.size - win) // hop + 1)
    rms_list: list[float] = []
    f0_list: list[float] = []
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + win]
        r = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        rms_list.append(r)
        if r >= 0.015:
            f0 = _estimate_f0_hz(seg)
            if f0 is not None:
                f0_list.append(f0)

    rms_arr = np.asarray(rms_list, dtype=np.float32)
    active_mask = rms_arr >= max(0.012, float(np.percentile(rms_arr, 85)) * 0.22)
    active_rms = rms_arr[active_mask] if np.any(active_mask) else rms_arr
    mean_rms = float(np.mean(active_rms))
    rms_dbfs = round(20.0 * math.log10(max(mean_rms, 1e-6)), 1)
    rms_cv = float(np.std(active_rms) / max(mean_rms, 1e-6))

    # Count envelope peaks (syllable/laugh bursts per second of active speech)
    active_s = max(0.25, float(np.sum(active_mask)) * (hop / float(SAMPLE_RATE)))
    thresh = max(0.015, mean_rms * 1.15)
    above = rms_arr > thresh
    onsets = int(np.sum(above[1:] & (~above[:-1]))) + (1 if above[0] else 0)
    burst_rate = round(onsets / active_s, 2)

    f0_median: float | None = None
    f0_range_st = 0.0
    if len(f0_list) >= 3:
        f0_arr = np.asarray(f0_list, dtype=np.float32)
        f0_median = round(float(np.median(f0_arr)), 1)
        p10 = float(np.percentile(f0_arr, 15))
        p90 = float(np.percentile(f0_arr, 85))
        if p10 > 0.0 and p90 > p10:
            f0_range_st = round(12.0 * math.log2(p90 / p10), 2)

    tone = "calm"
    confidence = 0.35
    suggested_mood: str | None = None
    cues: list[str] = []

    if rms_dbfs <= -31.0 and f0_range_st < 3.5:
        tone = "quiet"
        confidence = 0.68
        suggested_mood = "soft"
        cues.append("soft volume")
    elif burst_rate >= 4.4 and rms_cv >= 0.42 and dur_s >= 0.6:
        tone = "laughing"
        confidence = 0.72
        suggested_mood = "playful"
        cues.append("rhythmic bursts")
    elif rms_dbfs >= -17.5 and (f0_range_st >= 5.5 or burst_rate >= 3.6):
        tone = "excited"
        confidence = 0.76
        suggested_mood = "excited"
        cues.append("high energy")
        if f0_range_st >= 5.5:
            cues.append("expressive pitch")
    elif burst_rate >= 4.2 and dur_s >= 1.2:
        tone = "rushed"
        confidence = 0.62
        suggested_mood = "curious"
        cues.append("brisk pace")
    elif rms_dbfs >= -16.0 and rms_cv >= 0.38:
        tone = "emphatic"
        confidence = 0.64
        suggested_mood = "curious"
        cues.append("strong emphasis")
    elif dur_s >= 1.4 and burst_rate <= 1.8 and f0_range_st <= 2.4 and rms_dbfs <= -25.0:
        tone = "tired"
        confidence = 0.60
        suggested_mood = "soft"
        cues.append("slow flat cadence")

    return {
        "tone": tone,
        "confidence": round(confidence, 2),
        "suggested_mood": suggested_mood,
        "cues": cues,
        "rms_dbfs": rms_dbfs,
        "rms_cv": round(rms_cv, 3),
        "f0_median_hz": f0_median,
        "f0_range_st": f0_range_st,
        "burst_rate_hz": burst_rate,
        "dur_s": round(dur_s, 3),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def format_prosody_hint(res: dict[str, Any] | None) -> str:
    """Format a compact 35B system_hint tag when vocal affect is clearly non-neutral."""
    if not isinstance(res, dict):
        return ""
    tone = str(res.get("tone") or "calm").strip().lower()
    conf = float(res.get("confidence") or 0.0)
    if tone == "calm" or conf < 0.55:
        return ""
    cues = [str(c) for c in (res.get("cues") or []) if str(c).strip()]
    detail = f" ({', '.join(cues)})" if cues else ""
    return f"[Caller voice tone: {tone}{detail} — match energy naturally without commenting robotically on tone]"


class BackchannelController:
    """Decides when to trigger a non-interrupting listening nod during long user turns."""

    def __init__(self, *, min_speech_s: float = 3.5, cooldown_s: float = 7.5) -> None:
        self.min_speech_s = float(min_speech_s)
        self.cooldown_s = float(cooldown_s)
        self._lock = threading.Lock()
        self._speech_started_at = 0.0
        self._last_cue_at = 0.0
        self._triggers = 0
        self._last_cue: str | None = None

    def on_speech_start(self) -> None:
        with self._lock:
            if self._speech_started_at <= 0.0:
                self._speech_started_at = time.monotonic()

    def on_turn_committed(self) -> None:
        with self._lock:
            self._speech_started_at = 0.0

    def maybe_trigger_on_incomplete_pause(self, *, utterance_dur_s: float = 0.0) -> str | None:
        """Return a silent listening gesture ('nod') when user pauses mid-thought after speaking."""
        now = time.monotonic()
        with self._lock:
            elapsed = (now - self._speech_started_at) if self._speech_started_at > 0.0 else 0.0
            spoken_s = max(elapsed, float(utterance_dur_s))
            if spoken_s < self.min_speech_s:
                return None
            if (now - self._last_cue_at) < self.cooldown_s:
                return None
            self._last_cue_at = now
            self._triggers += 1
            self._last_cue = "nod"
            return "nod"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "triggers": self._triggers,
                "last_cue": self._last_cue,
                "min_speech_s": self.min_speech_s,
                "cooldown_s": self.cooldown_s,
            }


_PROSODY_LOCK = threading.Lock()
_LAST_PROSODY: dict[str, Any] = {}
_BACKCHANNEL = BackchannelController()


def record_last_prosody(res: dict[str, Any]) -> None:
    with _PROSODY_LOCK:
        _LAST_PROSODY.clear()
        _LAST_PROSODY.update(res)


def last_prosody_status() -> dict[str, Any]:
    with _PROSODY_LOCK:
        return dict(_LAST_PROSODY)


def get_backchannel_controller() -> BackchannelController:
    return _BACKCHANNEL
