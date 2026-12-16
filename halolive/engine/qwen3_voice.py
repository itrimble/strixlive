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


def shutdown() -> None:
    global _PROC
    with _LOCK:
        proc = _PROC
        _PROC = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _ensure_worker() -> subprocess.Popen[str]:
    global _PROC
    with _LOCK:
        if _PROC is not None and _PROC.poll() is None:
            return _PROC

        model_dir = default_qwen3_dir()
        ref_wav = default_voice_ref_path()
        if not (model_dir / "config.json").is_file():
            raise BackendNotReady(f"Qwen3-TTS model directory not found: {model_dir}")
        if not ref_wav.is_file():
            raise BackendNotReady(f"Qwen3-TTS reference WAV not found: {ref_wav}")

        ref_txt_path = ref_wav.with_suffix(".txt")
        ref_txt = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.is_file() else ""
        use_xvec = os.environ.get("HALOLIVE_QWEN3_XVEC", "1").strip() != "0"

        repo_root = Path(__file__).resolve().parents[2]
        tf457 = repo_root / "tf457"
        env = dict(os.environ)
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{tf457}:{prev_pp}" if prev_pp else str(tf457)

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
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            proc.kill()
            raise BackendNotReady("Qwen3-TTS worker exited before becoming ready")
        info = json.loads(ready_line)
        if not info.get("ready"):
            proc.kill()
            raise BackendNotReady(f"Qwen3-TTS worker failed init: {info}")

        _PROC = proc
        atexit.register(shutdown)
        return proc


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
        resp_line = proc.stdout.readline().strip()

    if not resp_line:
        raise BackendNotReady("Qwen3-TTS worker returned EOF")
    resp: dict[str, Any] = json.loads(resp_line)
    if not resp.get("ok"):
        raise BackendNotReady(f"Qwen3-TTS synthesis failed: {resp.get('error')}")
    arr = np.frombuffer(base64.b64decode(resp["f32_b64"]), dtype=np.float32).copy()
    return resample_24k_to_44k_16k(arr)
