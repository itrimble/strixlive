# SPDX-License-Identifier: Apache-2.0
"""In-process lightweight async timers with spoken alert callback."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
import uuid
from typing import Any, Callable

from .avatar import get_runtime_backend

# ---------------------------------------------------------------------------
# Lightweight in-process local timers with spoken alerts
# ---------------------------------------------------------------------------

_TIMER_LOCK = threading.Lock()
_TIMERS: dict[str, dict[str, Any]] = {}
_TIMER_COUNTER = 0
_MAX_TIMERS = 20
_TIMER_SPEAK_CALLBACK: Callable[[str, dict[str, Any]], None] | None = None


def set_timer_speak_callback(fn: Callable[[str, dict[str, Any]], None] | None) -> None:
    """Override timer expiration delivery callback (intended for unit tests)."""
    global _TIMER_SPEAK_CALLBACK
    with _TIMER_LOCK:
        _TIMER_SPEAK_CALLBACK = fn


def _deliver_timer_alert(info: dict[str, Any]) -> None:
    label = str(info.get("label") or "").strip()
    secs = float(info.get("seconds") or 0)
    secs_str = f"{int(secs)} second" if secs == int(secs) else f"{secs:.1f} second"
    msg = f"Timer finished: {label}." if label else f"Your {secs_str} timer is done."

    with _TIMER_LOCK:
        cb = _TIMER_SPEAK_CALLBACK
    if cb is not None:
        cb(msg, info)
        return

    backend, eng_url = get_runtime_backend()
    if eng_url:
        try:
            body = json.dumps({"text": msg, "mood": "warm"}).encode("utf-8")
            req = urllib.request.Request(
                f"{eng_url}/v1/live/speak",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=4.0).read()
            return
        except Exception:
            pass
    if backend is not None and hasattr(backend, "speak"):
        try:
            backend.speak(msg, mood="warm")
        except Exception:
            pass


def set_timer(seconds: float, label: str = "") -> dict[str, Any]:
    """Start a real countdown timer (1–86400 s) with a spoken alert when it expires."""
    global _TIMER_COUNTER
    try:
        dur = float(seconds)
    except (TypeError, ValueError):
        return {"ok": False, "error": "seconds must be a number"}
    if dur <= 0 or dur > 86400:
        return {"ok": False, "error": "seconds must be between 0 and 86400"}
    clean_label = (label or "").strip()[:80]

    with _TIMER_LOCK:
        if len(_TIMERS) >= _MAX_TIMERS:
            return {"ok": False, "error": f"too many active timers (limit {_MAX_TIMERS})"}
        _TIMER_COUNTER += 1
        tid = f"t{_TIMER_COUNTER}"
        now = time.monotonic()
        info: dict[str, Any] = {
            "id": tid,
            "label": clean_label,
            "seconds": round(dur, 2),
            "created_mono": now,
            "fires_mono": now + dur,
            "nonce": uuid.uuid4().hex[:8],
        }

        def _on_fire() -> None:
            with _TIMER_LOCK:
                entry = _TIMERS.pop(tid, None)
            if entry is not None:
                _deliver_timer_alert(info)

        timer = threading.Timer(dur, _on_fire)
        timer.daemon = True
        info["timer"] = timer
        _TIMERS[tid] = info
        timer.start()

    return {
        "ok": True,
        "id": tid,
        "label": clean_label or None,
        "seconds": round(dur, 2),
        "remaining_s": round(dur, 2),
    }


def list_timers() -> dict[str, Any]:
    """Return all currently active countdown timers with remaining seconds."""
    now = time.monotonic()
    with _TIMER_LOCK:
        items = []
        for tid, entry in list(_TIMERS.items()):
            rem = max(0.0, float(entry["fires_mono"]) - now)
            items.append(
                {
                    "id": tid,
                    "label": entry["label"] or None,
                    "seconds": entry["seconds"],
                    "remaining_s": round(rem, 1),
                }
            )
    return {"ok": True, "count": len(items), "timers": items}


def cancel_timer(id_or_label: str) -> dict[str, Any]:
    """Cancel one active timer matching an ID (e.g. 't1') or label."""
    target = (id_or_label or "").strip()
    if not target:
        return {"ok": False, "error": "id_or_label is required"}
    low = target.lower()
    removed: list[dict[str, Any]] = []
    with _TIMER_LOCK:
        matched_ids: list[str] = []
        if target in _TIMERS:
            matched_ids.append(target)
        else:
            for tid, entry in _TIMERS.items():
                lbl = str(entry.get("label") or "").lower()
                if lbl and (lbl == low or low in lbl):
                    matched_ids.append(tid)
        for tid in matched_ids:
            entry = _TIMERS.pop(tid, None)
            if entry is not None:
                t_obj = entry.get("timer")
                if t_obj is not None:
                    t_obj.cancel()
                removed.append({"id": tid, "label": entry.get("label") or None})
    if not removed:
        return {"ok": False, "error": f"No active timer matching {target!r}."}
    return {"ok": True, "canceled": removed, "count": len(removed)}


def clear_all_timers() -> int:
    """Cancel and clear all in-process timers (used on shutdown and in unit tests)."""
    with _TIMER_LOCK:
        entries = list(_TIMERS.values())
        _TIMERS.clear()
    for entry in entries:
        t_obj = entry.get("timer")
        if t_obj is not None:
            t_obj.cancel()
    return len(entries)


