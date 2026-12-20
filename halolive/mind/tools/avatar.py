# SPDX-License-Identifier: Apache-2.0
"""Runtime backend registration and avatar self-control tools."""

from __future__ import annotations

import threading
from typing import Any

# ---------------------------------------------------------------------------
# Runtime engine binding for in-process avatar self-control & timer speech
# ---------------------------------------------------------------------------

_BACKEND_LOCK = threading.Lock()
_RUNTIME_BACKEND: Any | None = None
_RUNTIME_ENGINE_URL: str = ""


def register_runtime_backend(backend: Any | None, *, engine_url: str = "") -> None:
    """Bind the live engine backend instance for avatar self-control and timer alerts."""
    global _RUNTIME_BACKEND, _RUNTIME_ENGINE_URL
    with _BACKEND_LOCK:
        _RUNTIME_BACKEND = backend
        _RUNTIME_ENGINE_URL = (engine_url or "").strip().rstrip("/")


def get_runtime_backend() -> tuple[Any | None, str]:
    with _BACKEND_LOCK:
        return _RUNTIME_BACKEND, _RUNTIME_ENGINE_URL


def play_gesture(gesture: str) -> dict[str, Any]:
    """Trigger a forged LTX-Video / LivePortrait motion clip on the active entity."""
    clean = (gesture or "").strip()
    if not clean:
        return {"ok": False, "available": False, "error": "gesture name is required"}
    backend, _url = get_runtime_backend()
    if backend is None:
        return {
            "ok": False,
            "available": False,
            "gesture": clean,
            "error": "No live avatar engine is attached right now.",
        }
    entity = str(getattr(backend, "_entity", "default") or "default")
    available_clips: list[str] = []
    if hasattr(backend, "motion_clips"):
        try:
            mc = backend.motion_clips(entity)
            for item in (mc.get("standard") or []):
                if isinstance(item, dict) and item.get("ready") and item.get("id"):
                    available_clips.append(str(item["id"]))
            for item in ((mc.get("dynamic") or {}).get("clips") or []):
                if isinstance(item, dict) and item.get("ready", True) and item.get("id"):
                    available_clips.append(str(item["id"]))
        except Exception:
            available_clips = []

    if not hasattr(backend, "play_gesture"):
        return {
            "ok": False,
            "available": False,
            "entity": entity,
            "gesture": clean,
            "available_clips": available_clips,
            "error": "Active engine backend does not support motion clip playback.",
        }

    candidates = [clean]
    alt = clean.replace("_", "-")
    if alt != clean:
        candidates.append(alt)

    last_err = ""
    for cand in candidates:
        try:
            res = backend.play_gesture(cand)
            if isinstance(res, dict):
                return {**res, "available": True}
            return {"ok": True, "available": True, "entity": entity, "gesture": cand}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    return {
        "ok": False,
        "available": False,
        "entity": entity,
        "gesture": clean,
        "available_clips": available_clips,
        "error": last_err or f"Motion clip {clean!r} is not forged for {entity}.",
    }


def set_mood(mood: str) -> dict[str, Any]:
    """Update the active avatar's mood so UI pill, context, and idle clips stay in sync."""
    from halolive.mind.memory import set_active_mood

    raw = (mood or "").strip().lower()
    if not raw:
        return {"ok": False, "error": "mood is required"}
    allowed = {"warm", "curious", "thoughtful", "playful", "excited", "soft"}
    clean = raw if raw in allowed else "warm"
    backend, _url = get_runtime_backend()
    if backend is not None and hasattr(backend, "set_mood"):
        try:
            res = backend.set_mood(clean, trigger_clip=True)
            if isinstance(res, dict):
                return res
        except Exception as exc:
            return {"ok": False, "mood": clean, "error": f"{type(exc).__name__}: {exc}"}
    set_active_mood(clean)
    if backend is not None:
        try:
            backend._mood = clean
            backend._mood_pinned = clean != "warm"
        except Exception:
            pass
    return {"ok": True, "mood": clean, "entity": getattr(backend, "_entity", "default") if backend else "default"}


def switch_entity(entity: str) -> dict[str, Any]:
    """Switch the active avatar persona when explicitly requested by the user."""
    clean = (entity or "").strip().lower()
    if not clean:
        return {"ok": False, "error": "entity name is required"}
    backend, _url = get_runtime_backend()
    if backend is None or not hasattr(backend, "switch_entity"):
        return {"ok": False, "entity": clean, "error": "No active engine backend available to switch personas."}
    available = backend.list_entities() if hasattr(backend, "list_entities") else []
    try:
        switched = backend.switch_entity(clean)
    except Exception as exc:
        return {"ok": False, "entity": clean, "available_entities": available, "error": f"{type(exc).__name__}: {exc}"}
    if switched is None:
        return {
            "ok": False,
            "entity": clean,
            "available_entities": available,
            "error": f"Unknown persona {clean!r}. Available: {', '.join(available) or 'default'}.",
        }
    return switched if isinstance(switched, dict) else {"ok": True, "entity": clean}


