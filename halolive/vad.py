# SPDX-License-Identifier: Apache-2.0
"""Low-latency 16 kHz voice activity detection for SparkLive voice calls.

Uses CPU Silero VAD (ONNX, 32 ms frames) when available and falls back to a
tightened RMS energy detector (20 ms frames). Both cut SparkLive's default
560 ms silence hangover down to ~288-300 ms while keeping a pre-roll cushion.
"""

from __future__ import annotations

import math
import os
import re
import struct
from collections import deque
from typing import Any, Callable


def _build_silero_session_options(ort_mod: Any) -> Any:
    """Create 1-thread ONNXRuntime options with busy-wait spinning disabled."""
    opts = ort_mod.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    if hasattr(opts, "add_session_config_entry"):
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return opts


class HaloVAD:
    """Drop-in replacement for SparkLive ``EnergyVAD`` on 16 kHz int16 PCM."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        mode: str | None = None,
        hangover_ms: int | None = None,
        onset_ms: int | None = None,
        pre_roll_ms: int | None = None,
        silero_threshold: float | None = None,
        silero_min_rms: float | None = None,
        rms_threshold: float | None = None,
        barge_in_onset_ms: int | None = None,
        barge_in_threshold: float | None = None,
        barge_in_rms: float | None = None,
        min_utterance_voiced_ms: int | None = None,
        max_utterance_s: float | None = None,
        scorer: Callable[[Any], float] | None = None,
        reset_cb: Callable[[], None] | None = None,
        **_ignored: Any,
    ) -> None:
        self.sample_rate = int(sample_rate)
        if self.sample_rate != 16000:
            raise ValueError(f"HaloVAD requires 16000 Hz audio, got {self.sample_rate}")

        self.hangover_ms = int(
            hangover_ms if hangover_ms is not None else os.environ.get("HALOLIVE_VAD_HANGOVER_MS", "550")
        )
        self.onset_ms = int(
            onset_ms if onset_ms is not None else os.environ.get("HALOLIVE_VAD_ONSET_MS", "128")
        )
        self.pre_roll_ms = int(
            pre_roll_ms if pre_roll_ms is not None else os.environ.get("HALOLIVE_VAD_PREROLL_MS", "224")
        )
        self.silero_threshold = float(
            silero_threshold
            if silero_threshold is not None
            else os.environ.get("HALOLIVE_VAD_THRESHOLD", "0.50")
        )
        self.silero_min_rms = float(
            silero_min_rms
            if silero_min_rms is not None
            else os.environ.get("HALOLIVE_VAD_MIN_RMS", "180.0")
        )
        self.rms_threshold = float(
            rms_threshold
            if rms_threshold is not None
            else os.environ.get("HALOLIVE_VAD_RMS_THRESHOLD", "380.0")
        )
        self.barge_in_onset_ms = int(
            barge_in_onset_ms
            if barge_in_onset_ms is not None
            else os.environ.get("HALOLIVE_VAD_BARGE_IN_ONSET_MS", "224")
        )
        self.barge_in_threshold = float(
            barge_in_threshold
            if barge_in_threshold is not None
            else os.environ.get("HALOLIVE_VAD_BARGE_IN_THRESHOLD", "0.70")
        )
        self.barge_in_rms = float(
            barge_in_rms
            if barge_in_rms is not None
            else os.environ.get("HALOLIVE_VAD_BARGE_IN_RMS", "600.0")
        )
        self.min_utterance_voiced_ms = int(
            min_utterance_voiced_ms
            if min_utterance_voiced_ms is not None
            else os.environ.get("HALOLIVE_VAD_MIN_VOICED_MS", "128")
        )
        self.max_utterance_s = float(
            max_utterance_s
            if max_utterance_s is not None
            else os.environ.get("HALOLIVE_VAD_MAX_S", "20.0")
        )

        req_mode = (mode if mode is not None else os.environ.get("HALOLIVE_VAD_MODE", "auto")).strip().lower()
        self._scorer = scorer
        self._reset_cb = reset_cb
        self._silero_model: Any = None
        self._torch: Any = None
        self._np: Any = None

        if self._scorer is not None:
            self.backend = "silero"
        elif req_mode == "energy":
            self.backend = "energy"
        elif req_mode in ("auto", "silero"):
            loaded = self._try_load_silero()
            if loaded:
                self.backend = "silero"
            elif req_mode == "silero":
                raise RuntimeError("HALOLIVE_VAD_MODE=silero requested, but silero-vad/onnxruntime failed to load")
            else:
                self.backend = "energy"
        else:
            raise ValueError(f"unknown VAD mode {req_mode!r}; expected auto, silero, or energy")

        self.frame_ms = 32 if self.backend == "silero" else 20
        self.frame_samples = int(self.sample_rate * self.frame_ms / 1000)
        self.frame_bytes = self.frame_samples * 2
        self.onset_frames = max(1, round(self.onset_ms / self.frame_ms))
        self.barge_in_onset_frames = max(self.onset_frames, round(self.barge_in_onset_ms / self.frame_ms))
        self.hangover_frames = max(1, round(self.hangover_ms / self.frame_ms))
        self.pre_roll_frames = max(1, round(self.pre_roll_ms / self.frame_ms))
        self.min_utterance_voiced_frames = min(
            self.onset_frames,
            max(1, round(self.min_utterance_voiced_ms / self.frame_ms)),
        )
        self.max_frames = max(1, int(self.max_utterance_s * 1000 / self.frame_ms))

        self._residual = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=self.pre_roll_frames)
        self._active = False
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0
        self._utt_frames: list[bytes] = []
        self._utt_voiced_frames = 0
        self._utt_peak_rms = 0.0
        self._utt_max_prob = 0.0
        self.last_rms = 0.0
        self.last_prob = 0.0
        self.last_utterance_stats: dict[str, float] = {}

    def _try_load_silero(self) -> bool:
        try:
            import numpy as np
            import onnxruntime as ort
            import torch
            from silero_vad import load_silero_vad

            orig_session_options = ort.SessionOptions
            ort.SessionOptions = lambda: _build_silero_session_options(  # type: ignore[assignment]
                types_ns := type("_Ort", (), {"SessionOptions": orig_session_options})
            )
            try:
                model = load_silero_vad(onnx=True)
            finally:
                ort.SessionOptions = orig_session_options  # type: ignore[assignment]
        except Exception:
            return False
        self._np = np
        self._torch = torch
        self._silero_model = model
        self._reset_cb = getattr(model, "reset_states", None)
        return True

    def _silero_prob(self, frame: bytes) -> float:
        if self._scorer is not None:
            import numpy as np

            arr = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            return float(self._scorer(arr))
        arr = self._np.frombuffer(frame, dtype="<i2").astype(self._np.float32) / 32768.0
        tensor = self._torch.from_numpy(arr)
        return float(self._silero_model(tensor, self.sample_rate).item())

    @staticmethod
    def _frame_rms(frame: bytes) -> float:
        n = len(frame) // 2
        if n <= 0:
            return 0.0
        samples = struct.unpack(f"<{n}h", frame)
        acc = 0.0
        for s in samples:
            acc += s * s
        return math.sqrt(acc / n)

    def set_speaking(self, speaking: bool) -> None:
        """Notify VAD whether the avatar/TTS playback path is currently active (echo-guarded)."""
        flag = bool(speaking)
        if flag and not self._speaking and not self._active:
            # Drop any pre-speech ambient run so echo onset starts from zero.
            self._speech_run = 0
        self._speaking = flag

    def _score_frame(self, frame: bytes) -> tuple[bool, float, float]:
        rms = self._frame_rms(frame)
        self.last_rms = rms
        if not self._active and self._speaking:
            if self.backend == "silero":
                prob = self._silero_prob(frame)
                self.last_prob = prob
                return (rms >= self.barge_in_rms and prob >= self.barge_in_threshold), rms, prob
            self.last_prob = 0.0
            return (rms >= max(self.rms_threshold, self.barge_in_rms)), rms, 0.0
        if not self._active:
            if self.backend == "silero":
                prob = self._silero_prob(frame)
                self.last_prob = prob
                return (rms >= self.silero_min_rms and prob >= self.silero_threshold), rms, prob
            self.last_prob = 0.0
            return (rms >= self.rms_threshold), rms, 0.0
        if self.backend == "silero":
            prob = self._silero_prob(frame)
            self.last_prob = prob
            return (rms >= (0.6 * self.silero_min_rms) and prob >= self.silero_threshold), rms, prob
        self.last_prob = 0.0
        return (rms >= self.rms_threshold), rms, 0.0

    def _reset_model(self) -> None:
        if self._reset_cb is not None:
            try:
                self._reset_cb()
            except Exception:
                pass

    def reset(self) -> None:
        self._residual.clear()
        self._pre_roll.clear()
        self._active = False
        self._speech_run = 0
        self._silence_run = 0
        self._utt_frames.clear()
        self._utt_voiced_frames = 0
        self._utt_peak_rms = 0.0
        self._utt_max_prob = 0.0
        self._reset_model()

    def push_pcm(self, pcm_bytes: bytes) -> list[tuple[str, bytes]]:
        """Feed arbitrary-size 16 kHz int16 PCM; returns ('speech_start', b'') | ('utterance', raw_pcm)."""
        events: list[tuple[str, bytes]] = []
        self._residual.extend(pcm_bytes)
        while len(self._residual) >= self.frame_bytes:
            frame = bytes(self._residual[: self.frame_bytes])
            del self._residual[: self.frame_bytes]
            voiced, rms, prob = self._score_frame(frame)
            if not self._active:
                self._pre_roll.append(frame)
                if voiced:
                    self._speech_run += 1
                    required = self.barge_in_onset_frames if self._speaking else self.onset_frames
                    if self._speech_run >= required:
                        self._active = True
                        self._silence_run = 0
                        self._utt_frames = list(self._pre_roll)
                        self._utt_voiced_frames = self._speech_run
                        self._utt_peak_rms = rms
                        self._utt_max_prob = prob
                        events.append(("speech_start", b""))
                else:
                    self._speech_run = 0
            else:
                self._utt_frames.append(frame)
                if rms > self._utt_peak_rms:
                    self._utt_peak_rms = rms
                if prob > self._utt_max_prob:
                    self._utt_max_prob = prob
                if voiced:
                    self._utt_voiced_frames += 1
                    self._silence_run = 0
                else:
                    self._silence_run += 1
                if self._silence_run >= self.hangover_frames or len(self._utt_frames) >= self.max_frames:
                    raw = b"".join(self._utt_frames)
                    self.last_utterance_stats = {
                        "dur_ms": round(len(self._utt_frames) * self.frame_ms, 1),
                        "voiced_ms": round(self._utt_voiced_frames * self.frame_ms, 1),
                        "peak_rms": round(self._utt_peak_rms, 1),
                        "max_prob": round(self._utt_max_prob, 3),
                    }
                    voiced_frames = self._utt_voiced_frames
                    self._active = False
                    self._speech_run = 0
                    self._silence_run = 0
                    self._utt_frames = []
                    self._utt_voiced_frames = 0
                    self._utt_peak_rms = 0.0
                    self._utt_max_prob = 0.0
                    self._pre_roll.clear()
                    self._reset_model()
                    if voiced_frames >= self.min_utterance_voiced_frames:
                        events.append(("utterance", raw))
        return events


_DANGLING_END_WORDS = frozenset(
    {
        "of",
        "is",
        "are",
        "was",
        "were",
        "and",
        "or",
        "to",
        "for",
        "between",
        "with",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "than",
        "that",
        "which",
        "because",
        "but",
        "so",
        "from",
        "about",
        "as",
        "into",
        "through",
        "by",
        "equals",
        "called",
        "named",
    }
)


_BACKCHANNEL_PHRASES = frozenset(
    {
        "mm",
        "mm hmm",
        "mmhmm",
        "mhm",
        "uh huh",
        "uhhuh",
        "yeah",
        "yep",
        "yes",
        "ok",
        "okay",
        "right",
        "sure",
        "got it",
        "i see",
        "cool",
    }
)


def is_backchannel_utterance(text: str) -> bool:
    """Return True when a short transcript during speech is only a conversational backchannel."""
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", str(text or ""))]
    if not words or len(words) > 3:
        return False
    return " ".join(words) in _BACKCHANNEL_PHRASES


def is_incomplete_utterance(text: str) -> bool:
    """Return True when an utterance ends on a clear dangling clause/preposition across a pause."""
    raw = (text or "").strip()
    if not raw:
        return False
    words = re.findall(r"[A-Za-z0-9']+", raw)
    if len(words) < 2:
        return False
    if raw.endswith((",", "—", "...", "…")):
        return True
    return words[-1].lower() in _DANGLING_END_WORDS


class IncompleteTurnMerger:
    """Hold one incomplete clause up to ``hold_ms`` (default 2.3s) so 1-2s pauses merge before LLM turn."""

    def __init__(self, *, hold_ms: int | None = None) -> None:
        self.hold_ms = max(
            0,
            int(
                hold_ms
                if hold_ms is not None
                else os.environ.get("HALOLIVE_INCOMPLETE_HOLD_MS", "2300")
            ),
        )
        self.pending_text: str = ""
        self.has_held: bool = False

    def accept_transcript(self, text: str) -> tuple[str, str | None]:
        clean = (text or "").strip()
        if not clean:
            return ("empty", None)
        merged = f"{self.pending_text} {clean}".strip() if self.pending_text else clean
        if self.hold_ms > 0 and not self.has_held and is_incomplete_utterance(merged):
            self.pending_text = merged
            self.has_held = True
            return ("hold", None)
        self.pending_text = ""
        self.has_held = False
        return ("commit", merged)

    def flush_timeout(self) -> str | None:
        out = self.pending_text.strip() or None
        self.pending_text = ""
        self.has_held = False
        return out

    def reset(self) -> None:
        self.pending_text = ""
        self.has_held = False
