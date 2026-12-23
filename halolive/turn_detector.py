# SPDX-License-Identifier: Apache-2.0
"""Pipecat Smart Turn v3.2 CPU ONNX end-of-turn detector (0% GPU).

Runs the ~8 MB INT8 ``smart-turn-v3.2-cpu.onnx`` model on Zen 5 CPU over an
8-second Whisper 80-mel log-spectrogram window (~10-20 ms per pause) to
distinguish true conversational completion from mid-thought pauses.

Falls back cleanly when the ONNX model file or ``onnxruntime`` is absent.
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
MAX_SECONDS = 8
MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS  # 128000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
N_FRAMES = 800  # 128000 / 160

_MEL_FILTERS_CACHE: np.ndarray | None = None
_HANN_WINDOW_CACHE: np.ndarray | None = None


def default_smart_turn_model_path() -> Path:
    raw = os.environ.get("HALOLIVE_SMART_TURN_MODEL", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[1] / "weights" / "smart-turn-v3" / "smart-turn-v3.2-cpu.onnx"


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels = (freqs - f_min) / f_sp
    log_mask = freqs >= min_log_hz
    mels = np.where(log_mask, min_log_mel + np.log(np.maximum(freqs, 1e-10) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def _whisper_mel_filters(
    *, sample_rate: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS
) -> np.ndarray:
    """Slaney-normalized 80-mel filterbank matching WhisperFeatureExtractor."""
    global _MEL_FILTERS_CACHE
    if _MEL_FILTERS_CACHE is not None and _MEL_FILTERS_CACHE.shape == (n_mels, n_fft // 2 + 1):
        return _MEL_FILTERS_CACHE

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    min_mel = float(_hz_to_mel_slaney(np.array([0.0]))[0])
    max_mel = float(_hz_to_mel_slaney(np.array([sample_rate / 2.0]))[0])
    mel_pts = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / np.maximum(hz_pts[2 : n_mels + 2] - hz_pts[:n_mels], 1e-12)
    weights *= enorm[:, None]
    out = weights.astype(np.float32)
    _MEL_FILTERS_CACHE = out
    return out


def whisper_log_mel_8s(audio_16k: np.ndarray) -> np.ndarray:
    """Compute ``(1, 80, 800)`` float32 Whisper log-mel features (last 8s, left-zero-padded).

    Smart Turn v3 expects the tail of the utterance aligned to the RIGHT edge of the
    8-second window (left-padded with zeros if shorter than 8 seconds).
    """
    global _HANN_WINDOW_CACHE
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if wav.size > MAX_SAMPLES:
        wav = wav[-MAX_SAMPLES:]
    elif wav.size < MAX_SAMPLES:
        padded = np.zeros(MAX_SAMPLES, dtype=np.float32)
        if wav.size > 0:
            padded[MAX_SAMPLES - wav.size :] = wav
        wav = padded

    # Reflect-pad by N_FFT // 2 to match center=True STFT in WhisperFeatureExtractor.
    pad = N_FFT // 2
    wav_pad = np.pad(wav, (pad, pad), mode="reflect")
    # Frame via stride_tricks -> (N_FRAMES + 1, N_FFT), drop trailing frame -> N_FRAMES.
    n_avail = (wav_pad.size - N_FFT) // HOP_LENGTH + 1
    n_use = min(N_FRAMES, n_avail)
    shape = (n_use, N_FFT)
    strides = (wav_pad.strides[0] * HOP_LENGTH, wav_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav_pad, shape=shape, strides=strides)

    if _HANN_WINDOW_CACHE is None or _HANN_WINDOW_CACHE.size != N_FFT:
        # Periodic Hann window matching torch.hann_window(N_FFT)
        _HANN_WINDOW_CACHE = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
    windowed = frames * _HANN_WINDOW_CACHE[None, :]
    spec = np.fft.rfft(windowed, n=N_FFT, axis=1)
    magnitudes = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)  # (T, 201)

    mel_fb = _whisper_mel_filters()  # (80, 201)
    mel_spec = mel_fb @ magnitudes.T  # (80, T)
    if mel_spec.shape[1] < N_FRAMES:
        full = np.zeros((N_MELS, N_FRAMES), dtype=np.float32)
        full[:, N_FRAMES - mel_spec.shape[1] :] = mel_spec
        mel_spec = full

    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return np.ascontiguousarray(log_spec[None, :, :], dtype=np.float32)


def pcm16_or_wav_to_float16k(audio: bytes | np.ndarray) -> np.ndarray:
    """Accept raw 16 kHz s16le PCM bytes, WAV bytes, or float32 numpy array -> 16 kHz f32."""
    if isinstance(audio, np.ndarray):
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size > 0 and np.max(np.abs(arr)) > 2.0:
            arr = arr / 32768.0
        return arr
    raw = bytes(audio or b"")
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if raw[:4] == b"RIFF" and len(raw) >= 44:
        import io
        import wave

        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                nch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
                if nch > 1:
                    arr = arr.reshape(-1, nch).mean(axis=1)
                if sr != SAMPLE_RATE and arr.size > 0:
                    from scipy.signal import resample_poly

                    g = math.gcd(sr, SAMPLE_RATE)
                    arr = resample_poly(arr, SAMPLE_RATE // g, sr // g).astype(np.float32)
                return arr
        except Exception:
            pass
    even = len(raw) - (len(raw) % 2)
    if even <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw[:even], dtype="<i2").astype(np.float32) / 32768.0


class SmartTurnV3Detector:
    """CPU ONNX runner for Pipecat Smart Turn v3.2."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        threshold: float | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser() if model_path else default_smart_turn_model_path()
        self.threshold = float(
            threshold
            if threshold is not None
            else os.environ.get("HALOLIVE_SMART_TURN_THRESHOLD", "0.50")
        )
        self.num_threads = max(
            1,
            int(
                num_threads
                if num_threads is not None
                else os.environ.get("HALOLIVE_SMART_TURN_THREADS", "4")
            ),
        )
        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = "input_features"
        self._load_error: str | None = None
        self._calls = 0
        self._complete_count = 0
        self._incomplete_count = 0
        self._last_ms: float | None = None
        self._last_prob: float | None = None

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            if not self.model_path.is_file():
                self._load_error = f"model missing: {self.model_path}"
                return False
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.num_threads
                opts.inter_op_num_threads = 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                if hasattr(opts, "add_session_config_entry"):
                    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = sess.get_inputs()[0].name
                self._session = sess
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                return False

    @property
    def available(self) -> bool:
        return self._session is not None or self.model_path.is_file()

    def predict(self, audio: bytes | np.ndarray, *, threshold: float | None = None) -> dict[str, Any]:
        """Predict whether the speaker has completed their turn.

        Returns ``{"available": bool, "complete": bool, "probability": float | None,
        "latency_ms": float | None, "model": str}``.
        """
        thr = self.threshold if threshold is None else float(threshold)
        if not self._ensure_loaded():
            return {
                "available": False,
                "complete": True,
                "probability": None,
                "latency_ms": None,
                "model": self.model_path.name,
                "error": self._load_error,
            }

        t0 = time.perf_counter()
        wav = pcm16_or_wav_to_float16k(audio)
        if wav.size < 1600:
            return {
                "available": True,
                "complete": True,
                "probability": 1.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "model": self.model_path.name,
                "reason": "too_short",
            }
        feats = whisper_log_mel_8s(wav)
        with self._lock:
            out = self._session.run(None, {self._input_name: feats})
        raw_val = float(np.asarray(out[0]).reshape(-1)[0])
        # Smart Turn v3.2 ONNX includes a trailing Sigmoid node; clamp safely in [0, 1].
        if raw_val < 0.0 or raw_val > 1.0:
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, raw_val))))
        else:
            prob = raw_val
        complete = bool(prob >= thr)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            self._calls += 1
            if complete:
                self._complete_count += 1
            else:
                self._incomplete_count += 1
            self._last_ms = dt_ms
            self._last_prob = round(prob, 4)
        return {
            "available": True,
            "complete": complete,
            "probability": round(prob, 4),
            "threshold": thr,
            "latency_ms": dt_ms,
            "model": self.model_path.name,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": self.available,
                "loaded": self._session is not None,
                "model": self.model_path.name,
                "model_path": str(self.model_path),
                "threshold": self.threshold,
                "threads": self.num_threads,
                "calls": self._calls,
                "complete": self._complete_count,
                "incomplete": self._incomplete_count,
                "last_ms": self._last_ms,
                "last_prob": self._last_prob,
                "error": self._load_error,
            }


_DETECTOR_LOCK = threading.Lock()
_DETECTOR: SmartTurnV3Detector | None = None


def get_smart_turn_detector() -> SmartTurnV3Detector:
    global _DETECTOR
    with _DETECTOR_LOCK:
        if _DETECTOR is None:
            _DETECTOR = SmartTurnV3Detector()
        return _DETECTOR


def smart_turn_status() -> dict[str, Any]:
    return get_smart_turn_detector().status()
