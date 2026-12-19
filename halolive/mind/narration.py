# SPDX-License-Identifier: Apache-2.0
"""Plain-English narration card state shared between tools, tutor slides, and the live UI stage."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

_LOCK = threading.RLock()
_ACTIVE_CARD: dict[str, Any] | None = None
_HISTORY: list[dict[str, Any]] = []


def set_stage_card(
    kind: str,
    title: str,
    markdown_body: str,
    *,
    spoken_summary: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Set the active split-stage narration or lesson card and record it in short history."""
    global _ACTIVE_CARD
    clean_kind = str(kind or "note").strip().lower() or "note"
    if clean_kind not in ("diff", "error", "plan", "slide", "quiz", "agent", "note"):
        clean_kind = "note"
    card = {
        "ok": True,
        "id": f"card_{uuid.uuid4().hex[:8]}",
        "kind": clean_kind,
        "title": str(title or "StrixLive Stage").strip()[:140],
        "body": str(markdown_body or "").strip()[:8000],
        "spoken_summary": str(spoken_summary or "").strip()[:600],
        "metadata": dict(metadata or {}),
        "updated_at": round(time.time(), 2),
    }
    with _LOCK:
        _ACTIVE_CARD = card
        _HISTORY.append(dict(card))
        if len(_HISTORY) > 25:
            del _HISTORY[:-25]
    return dict(card)


def get_stage_card() -> dict[str, Any]:
    with _LOCK:
        if _ACTIVE_CARD is None:
            return {"ok": True, "active": False, "card": None}
        return {"ok": True, "active": True, "card": dict(_ACTIVE_CARD)}


def clear_stage_card() -> dict[str, Any]:
    global _ACTIVE_CARD
    with _LOCK:
        _ACTIVE_CARD = None
    return {"ok": True, "active": False, "card": None}


def list_stage_history(limit: int = 10) -> list[dict[str, Any]]:
    cap = max(1, min(25, int(limit or 10)))
    with _LOCK:
        return [dict(c) for c in _HISTORY[-cap:]][::-1]
