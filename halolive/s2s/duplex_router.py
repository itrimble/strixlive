# SPDX-License-Identifier: Apache-2.0
"""Optional Full-Duplex Hangout & Omni Brain Router (Pillar 7).

Provides three live conversational modes selectable in Settings without disturbing
the default 81-tool Cascade mode:
- ``cascade`` (default): Full Qwen3.5-35B-A3B + 81 tools + RAG + memory + NPU hybrid.
- ``hangout``: Low-latency conversational hangout profile (snappy 1-2 sentence replies,
  shorter VAD turn gap, reactive listening + streaming TTS prioritized over heavy tool plans).
- ``omni``: Optional full-duplex S2S bridge targeting either an external local Omni server
  (``HALOLIVE_OMNI_URL``, e.g. Qwen3-Omni / MiniCPM-o 4.5 OpenAI-compatible audio endpoint)
  or native Moshi (``halolive.s2s.moshi_brain``) when installed, with clean fallback to hangout.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any

VALID_BRAIN_MODES = ("cascade", "hangout", "omni")

_LOCK = threading.Lock()
_STATS: dict[str, Any] = {
    "omni_calls": 0,
    "omni_fallbacks": 0,
    "last_omni_ms": None,
    "last_omni_error": None,
}


def active_brain_mode() -> str:
    env_mode = os.environ.get("HALOLIVE_BRAIN_MODE", "").strip().lower()
    if env_mode in VALID_BRAIN_MODES:
        return env_mode
    try:
        from halolive.mind.capabilities import load_capabilities

        pres = load_capabilities().get("presence") or {}
        mode = str(pres.get("brain_mode") or "cascade").strip().lower()
        if mode in VALID_BRAIN_MODES:
            return mode
    except Exception:
        pass
    return "cascade"


def omni_endpoint_url() -> str:
    return os.environ.get("HALOLIVE_OMNI_URL", "").strip().rstrip("/")


def moshi_installed() -> bool:
    return importlib.util.find_spec("moshi") is not None


def hangout_system_hint() -> str:
    """Compact directive appended in Hangout mode for rapid, natural banter."""
    return (
        "[Hangout mode: Keep responses brisk, warm, and natural — 1 to 2 short spoken sentences. "
        "Avoid invoking heavy multi-step tools unless explicitly asked; prioritize fast conversational flow.]"
    )


def duplex_status() -> dict[str, Any]:
    mode = active_brain_mode()
    url = omni_endpoint_url()
    has_moshi = moshi_installed()
    omni_ready = bool(url) or has_moshi
    with _LOCK:
        stats = dict(_STATS)
    return {
        "brain_mode": mode,
        "valid_modes": list(VALID_BRAIN_MODES),
        "omni_url": url or None,
        "moshi_installed": has_moshi,
        "omni_ready": omni_ready,
        "effective_mode": mode if (mode != "omni" or omni_ready) else "hangout",
        "stats": stats,
        "amd_verified": False,
    }


def try_omni_audio_turn(
    audio_wav: bytes,
    *,
    system_prompt: str = "",
    timeout_s: float = 12.0,
) -> dict[str, Any] | None:
    """Call an OpenAI-compatible local Omni audio-to-audio endpoint if configured.

    Returns ``{"text": str, "pcm_b64": str | None, "sample_rate": int, "latency_ms": float}``
    on success, or ``None`` when unavailable so the gateway cleanly falls back to Hangout cascade.
    """
    url = omni_endpoint_url()
    if not url or not audio_wav:
        with _LOCK:
            _STATS["omni_fallbacks"] = int(_STATS["omni_fallbacks"]) + 1
        return None

    model_name = os.environ.get("HALOLIVE_OMNI_MODEL", "qwen3-omni").strip() or "qwen3-omni"
    b64_wav = base64.b64encode(audio_wav).decode("ascii")
    payload = {
        "model": model_name,
        "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "pcm16"},
        "messages": [
            *(
                [{"role": "system", "content": system_prompt}]
                if system_prompt.strip()
                else []
            ),
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": b64_wav, "format": "wav"},
                    }
                ],
            },
        ],
        "max_tokens": 160,
        "temperature": 0.7,
    }
    endpoint = f"{url}/v1/chat/completions" if not url.endswith("/chat/completions") else url
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        text = str(msg.get("content") or "").strip()
        audio_obj = msg.get("audio") or {}
        pcm_b64 = str(audio_obj.get("data") or "").strip() or None
        transcript = str(audio_obj.get("transcript") or "").strip()
        if not text and transcript:
            text = transcript
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with _LOCK:
            _STATS["omni_calls"] = int(_STATS["omni_calls"]) + 1
            _STATS["last_omni_ms"] = dt_ms
            _STATS["last_omni_error"] = None
        if not text and not pcm_b64:
            return None
        return {
            "text": text,
            "pcm_b64": pcm_b64,
            "sample_rate": int(audio_obj.get("sample_rate") or 24000),
            "latency_ms": dt_ms,
            "model": model_name,
        }
    except Exception as exc:
        with _LOCK:
            _STATS["omni_fallbacks"] = int(_STATS["omni_fallbacks"]) + 1
            _STATS["last_omni_error"] = f"{type(exc).__name__}: {exc}"
        return None
