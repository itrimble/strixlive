# SPDX-License-Identifier: Apache-2.0
"""VBD Voice (coding_voiceby_default / Handy / ~/.voice-stack) bridge for hands-free control."""

from __future__ import annotations

import os
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from halolive.mind.capabilities import load_capabilities
from halolive.mind.narration import set_stage_card

_LOCK = threading.RLock()
_QUEUE: list[dict[str, Any]] = []
_SPEAK_CB: Callable[[str], Any] | None = None


def set_vbd_speak_callback(cb: Callable[[str], Any] | None) -> None:
    global _SPEAK_CB
    with _LOCK:
        _SPEAK_CB = cb


def _voice_stack_dir() -> Path:
    raw = os.environ.get("HALOLIVE_VOICE_STACK_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".voice-stack"


def vbd_status() -> dict[str, Any]:
    caps = load_capabilities()
    enabled = bool((caps.get("narration") or {}).get("vbd_voice_bridge", False))
    vs_dir = _voice_stack_dir()
    cfg_path = vs_dir / "config.toml"
    relay_url = os.environ.get("VOICE_RELAY_URL", "").strip() or "http://127.0.0.1:18762"
    stack_server = "http://127.0.0.1:18761"
    stack_reachable = False
    if enabled:
        try:
            with urllib.request.urlopen(f"{stack_server}/health", timeout=0.6) as resp:
                stack_reachable = resp.status == 200
        except Exception:
            stack_reachable = False

    with _LOCK:
        pending_count = len(_QUEUE)

    return {
        "ok": True,
        "enabled": enabled,
        "voice_stack_dir": str(vs_dir),
        "voice_stack_configured": cfg_path.is_file(),
        "voice_stack_server": stack_server,
        "voice_stack_reachable": stack_reachable,
        "relay_url": relay_url,
        "pending_dictations": pending_count,
        "handy_hotkey": "Hold Left Command (Mac) or tap to toggle",
        "webhook_path": "/v1/vbd/dictate",
    }


def ingest_dictation(
    text: str,
    *,
    auto_send: bool = False,
    source: str = "vbd_handy",
    speak_reply: str = "",
) -> dict[str, Any]:
    """Accept dictated text from Handy / VBD Voice and queue it for live UI or voice execution."""
    clean = str(text or "").strip()
    if not clean:
        return {"ok": False, "error": "text is required"}
    caps = load_capabilities()
    enabled = bool((caps.get("narration") or {}).get("vbd_voice_bridge", False))
    if not enabled:
        return {
            "ok": False,
            "error": "VBD Voice bridge is disabled — enable it in Access -> Voice & Narration",
        }

    item = {
        "id": f"vbd_{uuid.uuid4().hex[:8]}",
        "text": clean[:4000],
        "auto_send": bool(auto_send),
        "source": str(source or "vbd_handy")[:48],
        "created_at": round(time.time(), 2),
    }
    with _LOCK:
        _QUEUE.append(item)
        if len(_QUEUE) > 40:
            del _QUEUE[:-40]
        cb = _SPEAK_CB

    set_stage_card(
        "note",
        f"Voice Dictation ({item['source']})",
        f"> {clean}",
        spoken_summary=speak_reply or f"Received voice input: {clean[:100]}",
        metadata={"dictation_id": item["id"], "auto_send": bool(auto_send)},
    )
    if speak_reply and cb is not None:
        try:
            cb(speak_reply)
        except Exception:
            pass
    return {"ok": True, "queued": True, "item": item}


def poll_dictations(*, clear: bool = False) -> dict[str, Any]:
    with _LOCK:
        items = list(_QUEUE)
        if clear:
            _QUEUE.clear()
    return {"ok": True, "count": len(items), "items": items}
