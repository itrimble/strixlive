# SPDX-License-Identifier: Apache-2.0
"""Turn latency ring buffer and read-only host GPU/RAM telemetry."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .avatar import get_runtime_backend
from .common import _http_get_json, pkg_fn

_LATENCY_LOCK = threading.Lock()
_RECENT_LATENCIES_MS: deque[float] = deque(maxlen=10)


def record_turn_latency(ms: float) -> None:
    """Append one observed turn latency in milliseconds to the in-process ring buffer."""
    val = round(float(ms), 1)
    with _LATENCY_LOCK:
        _RECENT_LATENCIES_MS.append(val)


def get_latency_history(limit: int = 5) -> dict[str, Any]:
    """Return up to ``limit`` most recent turn latency measurements in milliseconds."""
    cap = max(1, min(10, int(limit or 5)))
    with _LATENCY_LOCK:
        recent = list(_RECENT_LATENCIES_MS)[-cap:]
    return {"ok": True, "measurements_ms": recent, "count": len(recent)}



# ---------------------------------------------------------------------------
# Read-only host hardware telemetry (`get_lab_status`)
# ---------------------------------------------------------------------------

_HOST_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _parse_amdgpu_top_json(raw_json: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw_json)
    except Exception:
        return None
    devs = data.get("devices") if isinstance(data, dict) else None
    if not isinstance(devs, list) or not devs or not isinstance(devs[0], dict):
        return None
    d = devs[0]
    sensors = d.get("Sensors") or {}
    act = d.get("gpu_activity") or {}
    vram = d.get("VRAM") or {}
    info = d.get("Info") or {}

    def _val(obj: Any, key: str) -> float | None:
        item = obj.get(key) if isinstance(obj, dict) else None
        if isinstance(item, dict) and item.get("value") is not None:
            try:
                return float(item["value"])
            except (TypeError, ValueError):
                return None
        return None

    gtt_total_mib = _val(vram, "Total GTT")
    gtt_used_mib = _val(vram, "Total GTT Usage")
    gtt_free_mib = (gtt_total_mib - gtt_used_mib) if (gtt_total_mib is not None and gtt_used_mib is not None) else None
    vram_total_mib = _val(vram, "Total VRAM")
    vram_used_mib = _val(vram, "Total VRAM Usage")

    power = _val(sensors, "Average Power")
    if power is None:
        power = _val(sensors, "GFX Power")
    if power is None:
        power = _val(sensors, "Input Power")

    return {
        "source": "amdgpu_top",
        "rocm_version": data.get("ROCm version"),
        "device_name": info.get("DeviceName"),
        "asic": info.get("ASIC Name"),
        "gpu_util_pct": _val(act, "GFX"),
        "gpu_edge_temp_c": _val(sensors, "Edge Temperature"),
        "cpu_temp_c": _val(sensors, "CPU Tctl"),
        "power_watts": power,
        "sclk_mhz": _val(sensors, "GFX_SCLK"),
        "gtt_total_gib": round(gtt_total_mib / 1024.0, 2) if gtt_total_mib is not None else None,
        "gtt_used_gib": round(gtt_used_mib / 1024.0, 2) if gtt_used_mib is not None else None,
        "gtt_free_gib": round(max(0.0, gtt_free_mib) / 1024.0, 2) if gtt_free_mib is not None else None,
        "vram_total_mib": round(vram_total_mib, 1) if vram_total_mib is not None else None,
        "vram_used_mib": round(vram_used_mib, 1) if vram_used_mib is not None else None,
    }


def _parse_rocm_smi_json(raw_json: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(data, dict) or not data:
        return None
    card = next((v for v in data.values() if isinstance(v, dict)), None)
    if not card:
        return None

    def _num(patterns: tuple[str, ...]) -> float | None:
        for k, v in card.items():
            kl = k.lower()
            if all(p in kl for p in patterns):
                m = re.search(r"-?\d+(?:\.\d+)?", str(v))
                if m:
                    return float(m.group(0))
        return None

    v_total_b = _num(("vram", "total", "memory"))
    v_used_b = _num(("vram", "used"))
    g_total_b = _num(("gtt", "total", "memory"))
    g_used_b = _num(("gtt", "used"))
    gib = float(1024**3)
    mib = float(1024**2)

    return {
        "source": "rocm-smi",
        "gpu_util_pct": _num(("gpu", "use")),
        "gpu_edge_temp_c": _num(("temp", "edge")) or _num(("temperature",)),
        "cpu_temp_c": None,
        "power_watts": _num(("power",)),
        "gtt_total_gib": round(g_total_b / gib, 2) if g_total_b is not None else None,
        "gtt_used_gib": round(g_used_b / gib, 2) if g_used_b is not None else None,
        "gtt_free_gib": round(max(0.0, g_total_b - g_used_b) / gib, 2) if (g_total_b and g_used_b is not None) else None,
        "vram_total_mib": round(v_total_b / mib, 1) if v_total_b is not None else None,
        "vram_used_mib": round(v_used_b / mib, 1) if v_used_b is not None else None,
    }


def _parse_lab_gpu_text(raw_text: str) -> dict[str, Any] | None:
    clean = _ANSI_ESCAPE_RE.sub("", raw_text or "")
    if not clean.strip():
        return None
    out: dict[str, Any] = {"source": "lab-gpu"}
    if m := re.search(r"GPU busy.*?(\d+(?:\.\d+)?)%", clean):
        out["gpu_util_pct"] = float(m.group(1))
    if m := re.search(r"Power.*?(\d+(?:\.\d+)?)\s*W\b", clean):
        out["power_watts"] = float(m.group(1))
    if m := re.search(r"edge\s+(\d+(?:\.\d+)?)°", clean):
        out["gpu_edge_temp_c"] = float(m.group(1))
    if m := re.search(r"CPU\s+(\d+(?:\.\d+)?)°", clean):
        out["cpu_temp_c"] = float(m.group(1))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*GiB\s+of\s+(\d+(?:\.\d+)?)\s*GiB\s+shared\s*·\s*(\d+(?:\.\d+)?)\s*GiB\s+free", clean):
        out["gtt_used_gib"] = float(m.group(1))
        out["gtt_total_gib"] = float(m.group(2))
        out["gtt_free_gib"] = float(m.group(3))
    return out if len(out) > 1 else None


def _parse_proc_meminfo(raw_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    tot_kb = avail_kb = None
    for line in (raw_text or "").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                tot_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    if tot_kb:
        out["ram_total_gib"] = round(tot_kb / (1024.0 * 1024.0), 2)
    if avail_kb:
        out["ram_available_gib"] = round(avail_kb / (1024.0 * 1024.0), 2)
    return out


def _read_proc_meminfo() -> dict[str, float]:
    try:
        return _parse_proc_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _run_cmd_capture(argv: list[str], *, timeout_s: float = 2.5) -> str | None:
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout
    except Exception:
        pass
    return None


def _collect_local_lab_metrics() -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if shutil.which("amdgpu_top"):
        raw = _run_cmd_capture(["amdgpu_top", "-J", "-n", "1"], timeout_s=2.5)
        parsed = _parse_amdgpu_top_json(raw or "")
        if parsed:
            metrics.update(parsed)
    if not metrics and shutil.which("rocm-smi"):
        raw = _run_cmd_capture(
            ["rocm-smi", "--showuse", "--showtemp", "--showpower", "--showmeminfo", "vram", "gtt", "--json"],
            timeout_s=2.5,
        )
        parsed = _parse_rocm_smi_json(raw or "")
        if parsed:
            metrics.update(parsed)
    lab_gpu = shutil.which("lab-gpu")
    if not metrics and lab_gpu:
        raw = _run_cmd_capture([lab_gpu, "--once"], timeout_s=3.0)
        parsed = _parse_lab_gpu_text(raw or "")
        if parsed:
            metrics.update(parsed)
    metrics.update(_read_proc_meminfo())

    backend, eng_url = get_runtime_backend()
    if backend is not None and hasattr(backend, "health"):
        try:
            h = backend.health()
            metrics["engine"] = {
                "entity": h.get("entity"),
                "mood": h.get("mood"),
                "video_backend": h.get("video_backend"),
                "tts_backend": h.get("tts_backend"),
                "chunk_ms": (h.get("latency") or {}).get("chunk_ms"),
            }
        except Exception:
            pass
    elif eng_url:
        try:
            h = _http_get_json(f"{eng_url}/health", timeout=1.0)
            metrics["engine"] = {
                "entity": h.get("entity"),
                "mood": h.get("mood"),
                "video_backend": h.get("video_backend"),
                "tts_backend": h.get("tts_backend"),
                "chunk_ms": (h.get("latency") or {}).get("chunk_ms"),
            }
        except Exception:
            pass
    return metrics


def _collect_remote_lab_metrics(host: str) -> dict[str, Any]:
    remote_cmd = (
        "python3 -c '"
        "import json, shutil, subprocess; "
        "out = {}; "
        "p = shutil.which(\"amdgpu_top\"); "
        "out[\"amdgpu_top\"] = subprocess.run([p, \"-J\", \"-n\", \"1\"], capture_output=True, text=True, timeout=2.5).stdout if p else \"\"; "
        "out[\"meminfo\"] = open(\"/proc/meminfo\").read() if __import__(\"os\").path.exists(\"/proc/meminfo\") else \"\"; "
        "print(json.dumps(out))'"
    )
    raw = _run_cmd_capture(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", host, remote_cmd],
        timeout_s=3.5,
    )
    if not raw:
        return {}
    try:
        blob = json.loads(raw)
    except Exception:
        return {}
    metrics: dict[str, Any] = {}
    parsed = _parse_amdgpu_top_json(str(blob.get("amdgpu_top") or ""))
    if parsed:
        metrics.update(parsed)
    metrics.update(_parse_proc_meminfo(str(blob.get("meminfo") or "")))
    return metrics


def get_lab_status(host: str = "") -> dict[str, Any]:
    """Return a bounded read-only hardware/thermal/memory snapshot for a Strix host."""
    local_host = socket.gethostname()
    local_short = local_host.split(".", 1)[0].lower()
    req_host = (host or "").strip()
    if req_host and not _HOST_RE.fullmatch(req_host):
        return {"ok": False, "host": req_host, "error": "invalid host name"}

    is_local = (not req_host) or req_host.lower() in ("local", "self", local_host.lower(), local_short)
    target_host = local_host if is_local else req_host

    metrics = (
        pkg_fn("_collect_local_lab_metrics", _collect_local_lab_metrics)()
        if is_local
        else pkg_fn("_collect_remote_lab_metrics", _collect_remote_lab_metrics)(target_host)
    )
    if not metrics:
        return {
            "ok": False,
            "host": target_host,
            "error": f"Unable to collect hardware telemetry from {target_host}.",
        }

    parts: list[str] = [f"Host {target_host}"]
    if metrics.get("gpu_util_pct") is not None:
        parts.append(f"GPU {metrics['gpu_util_pct']:.0f}%")
    if metrics.get("power_watts") is not None:
        parts.append(f"{metrics['power_watts']:.0f} W")
    temps: list[str] = []
    if metrics.get("gpu_edge_temp_c") is not None:
        temps.append(f"GPU {metrics['gpu_edge_temp_c']:.0f}°C")
    if metrics.get("cpu_temp_c") is not None:
        temps.append(f"CPU {metrics['cpu_temp_c']:.0f}°C")
    if temps:
        parts.append(" / ".join(temps))
    if metrics.get("gtt_free_gib") is not None and metrics.get("gtt_total_gib") is not None:
        parts.append(f"GTT {metrics['gtt_free_gib']:.1f} GiB free of {metrics['gtt_total_gib']:.1f} GiB")
    elif metrics.get("ram_available_gib") is not None and metrics.get("ram_total_gib") is not None:
        parts.append(f"RAM {metrics['ram_available_gib']:.1f} GiB free of {metrics['ram_total_gib']:.1f} GiB")

    return {
        "ok": True,
        "host": target_host,
        "local": is_local,
        "summary": " · ".join(parts),
        **metrics,
    }


