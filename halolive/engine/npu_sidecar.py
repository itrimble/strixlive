# SPDX-License-Identifier: Apache-2.0
"""AMD XDNA2 NPU sidecar client for FastFlowLM (flm) OpenAI-compatible HTTP APIs.

Designed around the physical XDNA2 8-column partition ceiling on Strix Halo:
keep one vision+text model (``qwen3.5:2b``) and one ASR model
(``whisper-v3:turbo``) resident on the NPU so background memory summaries,
proactive briefings, camera frame descriptions, and zero-iGPU Whisper STT
never contend with AvatarForcing or the main 35B iGPU LLM.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from typing import Any

from halolive.engine.interface import BackendNotReady

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)

_CACHE_LOCK = threading.RLock()
_STATUS_CACHE: dict[str, dict[str, Any]] = {}
_GPU_BUSY_GLOB = "/sys/class/drm/card*/device/gpu_busy_percent"

_TELEM_LOCK = threading.RLock()
_TELEM: dict[str, Any] = {
    "chat_calls": 0,
    "vision_calls": 0,
    "briefing_calls": 0,
    "asr_calls": 0,
    "errors": 0,
    "last_op": None,
    "last_ms": None,
    "last_at": None,
}


def _record_telem(op: str, elapsed_ms: float, *, ok: bool = True) -> None:
    key = {
        "chat": "chat_calls",
        "vision": "vision_calls",
        "briefing": "briefing_calls",
        "asr": "asr_calls",
    }.get(op, "chat_calls")
    with _TELEM_LOCK:
        _TELEM[key] = int(_TELEM[key]) + 1
        if not ok:
            _TELEM["errors"] = int(_TELEM["errors"]) + 1
        _TELEM["last_op"] = op
        _TELEM["last_ms"] = round(float(elapsed_ms), 1)
        _TELEM["last_at"] = round(time.time(), 3)


def npu_telemetry() -> dict[str, Any]:
    with _TELEM_LOCK:
        total = (
            int(_TELEM["chat_calls"])
            + int(_TELEM["vision_calls"])
            + int(_TELEM["briefing_calls"])
            + int(_TELEM["asr_calls"])
        )
        return {
            "total_calls": total,
            "chat_calls": int(_TELEM["chat_calls"]),
            "vision_calls": int(_TELEM["vision_calls"]),
            "briefing_calls": int(_TELEM["briefing_calls"]),
            "asr_calls": int(_TELEM["asr_calls"]),
            "errors": int(_TELEM["errors"]),
            "last_op": _TELEM["last_op"],
            "last_ms": _TELEM["last_ms"],
            "last_at": _TELEM["last_at"],
        }


def read_gpu_busy_pct() -> int | None:
    """Read AMD Radeon sysfs GPU utilization percentage when available."""
    try:
        for path in sorted(glob.glob(_GPU_BUSY_GLOB)):
            try:
                raw = open(path, "r", encoding="utf-8").read().strip()
                val = int(raw)
                if 0 <= val <= 100:
                    return val
            except Exception:
                continue
    except Exception:
        pass
    return None


def _clean_base(raw: str) -> str:
    base = str(raw or "").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def npu_base_url() -> str:
    flag = os.environ.get("HALOLIVE_NPU_ENABLED", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return ""
    return _clean_base(os.environ.get("HALOLIVE_NPU_URL", ""))


def npu_llm_model() -> str:
    return os.environ.get("HALOLIVE_NPU_LLM_MODEL", "qwen3.5:2b").strip() or "qwen3.5:2b"


def npu_asr_model() -> str:
    return os.environ.get("HALOLIVE_NPU_ASR_MODEL", "whisper-v3:turbo").strip() or "whisper-v3:turbo"


def reset_npu_cache() -> None:
    with _CACHE_LOCK:
        _STATUS_CACHE.clear()
    with _TELEM_LOCK:
        _TELEM.update(
            {
                "chat_calls": 0,
                "vision_calls": 0,
                "briefing_calls": 0,
                "asr_calls": 0,
                "errors": 0,
                "last_op": None,
                "last_ms": None,
                "last_at": None,
            }
        )


def _strip_thinking(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", str(text or ""))
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    return cleaned.strip()


def _matches_model(models: list[str], target: str, kind: str) -> bool:
    t_low = target.strip().lower()
    t_norm = t_low.replace(":", "-")
    for m in models:
        m_low = m.strip().lower()
        m_norm = m_low.replace(":", "-")
        if not m_low:
            continue
        if m_low == t_low or m_norm == t_norm or t_low in m_low or t_norm in m_norm:
            return True
    if kind == "asr":
        return any("whisper" in m.lower() for m in models)
    if kind == "llm":
        return any(("whisper" not in m.lower() and "embed" not in m.lower()) for m in models)
    return False


def npu_status(*, force: bool = False, url: str | None = None) -> dict[str, Any]:
    """Probe and cache FastFlowLM NPU server model availability."""
    base = _clean_base(url) if url is not None else npu_base_url()
    llm_m = npu_llm_model()
    asr_m = npu_asr_model()
    now = time.monotonic()

    if not base:
        return {
            "configured": False,
            "reachable": False,
            "url": "",
            "models": [],
            "active_models": [],
            "llm_model": llm_m,
            "asr_model": asr_m,
            "has_llm": False,
            "has_asr": False,
            "last_error": None,
            "checked_at": 0.0,
            "telemetry": npu_telemetry(),
            "gpu_busy_pct": read_gpu_busy_pct(),
        }

    with _CACHE_LOCK:
        cached = _STATUS_CACHE.get(base)
        if cached is not None and not force:
            ttl = 15.0 if cached.get("reachable") else 30.0
            if (now - float(cached.get("checked_at") or 0.0)) < ttl:
                out = dict(cached)
                out["telemetry"] = npu_telemetry()
                out["gpu_busy_pct"] = read_gpu_busy_pct()
                return out

    probe_timeout = max(0.2, float(os.environ.get("HALOLIVE_NPU_PROBE_TIMEOUT_S", "0.6")))
    models: list[str] = []
    is_flm = False
    reachable = False
    last_err: str | None = None

    try:
        req = urllib.request.Request(f"{base}/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=probe_timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for item in payload["data"]:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("id") or "").strip()
                if mid:
                    models.append(mid)
                if str(item.get("backend") or "").strip().lower() == "flm" or str(item.get("owned_by") or "").strip().lower() == "fastflowlm":
                    is_flm = True
        reachable = True
    except Exception as exc:
        last_err = f"{type(exc).__name__}: {exc}"

    has_llm = reachable and _matches_model(models, llm_m, "llm")
    # FastFlowLM /v1/models lists its LLM catalog and omits side-loaded -a whisper ASR models.
    has_asr = reachable and (_matches_model(models, asr_m, "asr") or (is_flm and bool(asr_m)))
    active_models: list[str] = []
    if has_llm:
        active_models.append(llm_m)
    if has_asr:
        active_models.append(asr_m)

    snap = {
        "configured": True,
        "reachable": reachable,
        "url": base,
        "models": models,
        "active_models": active_models,
        "llm_model": llm_m,
        "asr_model": asr_m,
        "has_llm": has_llm,
        "has_asr": has_asr,
        "last_error": last_err,
        "checked_at": time.monotonic(),
    }
    with _CACHE_LOCK:
        _STATUS_CACHE[base] = dict(snap)
    snap["telemetry"] = npu_telemetry()
    snap["gpu_busy_pct"] = read_gpu_busy_pct()
    return snap


def npu_stack_label() -> str:
    """Short human-readable summary for /v1/health stack['npu']."""
    st = npu_status()
    if not st["configured"]:
        return "Not configured"
    if not st["reachable"]:
        return "Standby (FastFlowLM offline)"
    active: list[str] = []
    if st["has_llm"]:
        active.append(st["llm_model"])
    if st["has_asr"]:
        active.append(st["asr_model"])
    joined = " + ".join(active) if active else (", ".join(st["models"][:2]) or "connected")
    telem = st.get("telemetry") or {}
    total = int(telem.get("total_calls") or 0)
    if total > 0:
        last_ms = telem.get("last_ms")
        last_txt = f" · last {float(last_ms) / 1000.0:.1f}s" if last_ms is not None else ""
        return f"XDNA2 NPU · {joined} (FastFlowLM · {total} call{'s' if total != 1 else ''}{last_txt})"
    return f"XDNA2 NPU · {joined} (FastFlowLM)"


def npu_chat(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 220,
    temperature: float = 0.1,
    model: str | None = None,
    timeout_s: float | None = None,
    url: str | None = None,
    _op: str = "chat",
) -> str | None:
    """Run a non-streaming chat completion against the FastFlowLM NPU server."""
    base = _clean_base(url) if url is not None else npu_base_url()
    if not base:
        return None
    mdl = (model or "").strip() or npu_llm_model()
    tmo = float(timeout_s if timeout_s is not None else os.environ.get("HALOLIVE_NPU_TIMEOUT_S", "15.0"))
    body = {
        "model": mdl,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=tmo) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = str((((raw.get("choices") or [{}])[0].get("message") or {}).get("content")) or "")
        cleaned = _strip_thinking(content)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _record_telem(_op, elapsed_ms, ok=bool(cleaned))
        return cleaned or None
    except Exception:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _record_telem(_op, elapsed_ms, ok=False)
        return None


def _as_image_data_uri(image_b64: str) -> str:
    s = str(image_b64 or "").strip()
    if not s:
        return ""
    if s.startswith("data:image/"):
        return s
    try:
        head = base64.b64decode(s[:32], validate=False)
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif head.startswith(b"RIFF") and b"WEBP" in head[:16]:
            mime = "image/webp"
        else:
            mime = "image/jpeg"
    except Exception:
        mime = "image/jpeg"
    return f"data:{mime};base64,{s}"


def npu_describe_image(
    image_b64: str,
    prompt: str = "Describe what you see concisely in 1-2 factual sentences.",
    *,
    max_tokens: int = 140,
    model: str | None = None,
    timeout_s: float | None = None,
    url: str | None = None,
) -> str | None:
    """Describe a webcam or screen image on the NPU vision model (zero iGPU load)."""
    data_uri = _as_image_data_uri(image_b64)
    if not data_uri:
        return None
    clean_prompt = str(prompt or "").strip() or "Describe what you see concisely in 1-2 factual sentences."
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": clean_prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }
    ]
    return npu_chat(
        messages,
        max_tokens=max_tokens,
        temperature=0.1,
        model=model,
        timeout_s=timeout_s or 20.0,
        url=url,
        _op="vision",
    )


def npu_polish_briefing(
    raw_text: str,
    *,
    kind: str = "morning",
    timeout_s: float | None = None,
    url: str | None = None,
) -> str | None:
    """Rewrite a deterministic status report into natural spoken briefing prose on NPU."""
    clean_in = str(raw_text or "").strip()
    if not clean_in:
        return None
    sys_msg = (
        "Rewrite these exact facts into 2 to 3 natural, concise spoken sentences for a voice briefing. "
        "Keep every temperature, gigabyte number, count, project name, and event time exact. "
        "Do not invent facts, and use plain prose with zero markdown, bullets, or emojis."
    )
    out = npu_chat(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Kind: {kind}\nFacts: {clean_in}"},
        ],
        max_tokens=160,
        temperature=0.2,
        timeout_s=timeout_s or 12.0,
        url=url,
        _op="briefing",
    )
    if not out:
        return None
    if len(out) < 12 or len(out) > (len(clean_in) * 2.5 + 120):
        return None
    return out


def _wav_duration_seconds(wav: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0:
                return frames / float(rate)
    except Exception:
        pass
    return 0.0


def npu_transcribe_wav(
    wav: bytes,
    *,
    model: str | None = None,
    language: str = "",
    timeout_s: float | None = None,
    url: str | None = None,
) -> dict[str, Any]:
    """Transcribe a WAV clip via FastFlowLM Whisper-V3-Turbo on XDNA2 NPU."""
    if not wav or len(wav) < 44:
        raise BackendNotReady("wav payload is empty or shorter than a WAV header")
    base = _clean_base(url) if url is not None else npu_base_url()
    if not base:
        raise BackendNotReady("HALOLIVE_NPU_URL is not configured for NPU transcription.")

    mdl = (model or "").strip() or npu_asr_model()
    tmo = float(timeout_s if timeout_s is not None else 30.0)
    boundary = f"----HaloLiveNPU{uuid.uuid4().hex}"

    parts: list[bytes] = []
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"{mdl}\r\n"
        ).encode("utf-8")
    )
    if language.strip():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="language"\r\n\r\n'
                f"{language.strip()}\r\n"
            ).encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(wav)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(parts)

    req = urllib.request.Request(
        f"{base}/v1/audio/transcriptions",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=tmo) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _record_telem("asr", elapsed_ms, ok=False)
        err_msg = ""
        try:
            err_msg = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            err_msg = str(exc)
        raise BackendNotReady(f"NPU Whisper HTTP {exc.code}: {err_msg}") from exc
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _record_telem("asr", elapsed_ms, ok=False)
        raise BackendNotReady(f"NPU Whisper sidecar unavailable at {base}: {exc}") from exc

    elapsed = time.perf_counter() - started
    _record_telem("asr", elapsed * 1000.0, ok=True)
    try:
        parsed = json.loads(raw_body)
        text = str(parsed.get("text") or "").strip() if isinstance(parsed, dict) else raw_body.strip()
    except Exception:
        text = raw_body.strip()

    return {
        "text": text,
        "backend": "npu",
        "model": mdl,
        "device": "xdna2_npu",
        "seconds": round(elapsed, 4),
        "audio_seconds": round(_wav_duration_seconds(wav), 4),
        "lip_sync": False,
        "amd_verified": False,
    }
