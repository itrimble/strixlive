# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS-12Hz-0.6B-Base client backed by a persistent tf457 subprocess worker."""

from __future__ import annotations

import atexit
import base64
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from halolive.engine.interface import BackendNotReady
from halolive.engine.tts import (
    clean_for_tts,
    default_qwen3_dir,
    default_voice_ref_path,
    resample_24k_to_44k_16k,
)

_LOCK = threading.Lock()
_PROC: subprocess.Popen[str] | None = None
_PROC_KEY: tuple[str, str, str, bool] | None = None


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _read_json_line(proc: subprocess.Popen[str]) -> dict[str, Any] | None:
    """Read stdout lines until EOF, skipping blank lines and library warning banners."""
    if proc.stdout is None:
        return None
    while True:
        raw = proc.stdout.readline()
        if raw == "":
            return None
        line = raw.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed


def shutdown() -> None:
    global _PROC, _PROC_KEY
    with _LOCK:
        proc = _PROC
        _PROC = None
        _PROC_KEY = None
    _terminate_proc(proc)


def _ensure_worker() -> subprocess.Popen[str]:
    global _PROC, _PROC_KEY
    with _LOCK:
        model_dir = default_qwen3_dir()
        ref_wav = default_voice_ref_path()
        if not (model_dir / "config.json").is_file():
            raise BackendNotReady(f"Qwen3-TTS model directory not found: {model_dir}")
        if not ref_wav.is_file():
            raise BackendNotReady(f"Qwen3-TTS reference WAV not found: {ref_wav}")

        ref_txt_path = ref_wav.with_suffix(".txt")
        ref_txt = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.is_file() else ""
        use_xvec = os.environ.get("HALOLIVE_QWEN3_XVEC", "0").strip() == "1"
        if not ref_txt:
            use_xvec = True
        key = (str(model_dir), str(ref_wav), ref_txt, use_xvec)

        if _PROC is not None and _PROC.poll() is None:
            if _PROC_KEY == key:
                return _PROC
            old = _PROC
            _PROC = None
            _PROC_KEY = None
            _terminate_proc(old)

        repo_root = Path(__file__).resolve().parents[2]
        tf457 = repo_root / "tf457"
        env = dict(os.environ)
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{tf457}:{prev_pp}" if prev_pp else str(tf457)
        env["ROCBLAS_USE_HIPBLASLT"] = env.get("HALOLIVE_QWEN3_HIPBLASLT", "0")

        cmd = [
            sys.executable,
            "-m",
            "halolive.engine._qwen3_worker",
            "--model-dir",
            str(model_dir),
            "--ref-wav",
            str(ref_wav),
            "--ref-txt",
            ref_txt,
        ]
        if use_xvec:
            cmd.append("--xvec")

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            env=env,
        )
        info = _read_json_line(proc)
        if info is None:
            _terminate_proc(proc)
            raise BackendNotReady("Qwen3-TTS worker exited before becoming ready")
        if not info.get("ready"):
            _terminate_proc(proc)
            raise BackendNotReady(f"Qwen3-TTS worker failed init: {info}")

        _PROC = proc
        _PROC_KEY = key
        atexit.register(shutdown)
        return proc


def trim_speech_silence(
    arr: np.ndarray,
    sr: int = 24000,
    *,
    pre_roll_ms: float = 25.0,
    post_roll_ms: float = 50.0,
    threshold_db: float = -40.0,
) -> np.ndarray:
    """Trim excessive leading/trailing silence (e.g. Qwen3 xvec=1 ~400 ms onset lag) without clipping speech."""
    wav = np.asarray(arr, dtype=np.float32).reshape(-1)
    if wav.size < int(0.2 * sr):
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return wav

    win = max(1, int(0.010 * sr))
    hop = max(1, int(0.0025 * sr))
    if wav.size <= win:
        return wav

    sq = np.square(wav, dtype=np.float32)
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    idx = np.arange(0, wav.size - win + 1, hop)
    rms = np.sqrt(np.maximum(0.0, (csum[idx + win] - csum[idx]) / float(win)))
    thr = max(0.008, peak * (10.0 ** (threshold_db / 20.0)))
    active = np.where(rms >= thr)[0]
    if active.size == 0:
        return wav

    first_samp = int(idx[int(active[0])])
    last_samp = int(idx[int(active[-1])] + win)
    start = max(0, first_samp - int(pre_roll_ms * sr / 1000.0))
    end = min(wav.size, last_samp + int(post_roll_ms * sr / 1000.0))
    if end - start < int(0.15 * sr):
        return wav

    out = wav[start:end].copy()
    if start > 0:
        fade_in = min(int(0.008 * sr), out.size // 4)
        if fade_in > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_in, dtype=np.float32) / float(fade_in)))
            out[:fade_in] *= ramp
    if end < wav.size:
        fade_out = min(int(0.012 * sr), out.size // 4)
        if fade_out > 1:
            ramp = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_out, dtype=np.float32) / float(fade_out)))
            out[-fade_out:] *= ramp
    return out


def synthesize_pcm(text: str, *, mood: str = "warm") -> tuple[bytes, np.ndarray]:
    del mood
    cleaned = clean_for_tts(text, backend="qwen3")
    if not cleaned:
        return b"", np.zeros(0, dtype=np.float32)

    proc = _ensure_worker()
    with _LOCK:
        if proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            raise BackendNotReady("Qwen3-TTS worker is not running")
        proc.stdin.write(json.dumps({"text": cleaned}) + "\n")
        proc.stdin.flush()
        resp = _read_json_line(proc)

    if resp is None:
        raise BackendNotReady("Qwen3-TTS worker returned EOF")
    if not resp.get("ok"):
        raise BackendNotReady(f"Qwen3-TTS synthesis failed: {resp.get('error')}")
    arr = np.frombuffer(base64.b64decode(resp["f32_b64"]), dtype=np.float32).copy()
    if os.environ.get("HALOLIVE_QWEN3_TRIM_SILENCE", "1").strip() != "0":
        arr = trim_speech_silence(arr, sr=24000)
    return resample_24k_to_44k_16k(arr)
