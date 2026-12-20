# SPDX-License-Identifier: Apache-2.0
"""Smart camera-vision query routing helpers for StrixLive cascade turns."""

from __future__ import annotations

import re

_VISUAL_QUERY_RE = re.compile(
    r"\b(?:can you see(?: me)?|do you see|what do you see|see what|look at (?:me|this|that|behind)|"
    r"look behind|what am i (?:holding(?:\s+up)?|wearing)|hold(?:ing)?\s+up|what'?s in my hand|what is in my hand|"
    r"what is this|what'?s this|what color|what shape|read this|recognize this|"
    r"my shirt|my face|my glasses|my desk|my room|my background|behind me|"
    r"in my hand|on (?:the )?camera|webcam)\b",
    re.IGNORECASE,
)


_SCREEN_QUERY_RE = re.compile(
    r"\b(?:on my screen|look at my screen|my screen|this screen|see my screen|what'?s on my screen|"
    r"this error|that error|read this error|my terminal|my code|this window|this page|"
    r"what'?s open|what is open|my browser|my ide|my editor|shared screen|screen share)\b",
    re.IGNORECASE,
)


def should_attach_camera(user_text: str, mode: str = "smart") -> bool:
    """Return True when the user turn should include a fresh webcam frame."""
    clean_mode = (mode or "smart").strip().lower()
    if clean_mode == "off":
        return False
    if clean_mode == "always":
        return True
    return bool(_VISUAL_QUERY_RE.search(user_text or ""))


def should_attach_screen(user_text: str, mode: str = "smart") -> bool:
    """Return True when the user turn asks about screen/window/terminal/IDE contents."""
    clean_mode = (mode or "smart").strip().lower()
    if clean_mode == "off":
        return False
    if clean_mode == "always":
        return True
    return bool(_SCREEN_QUERY_RE.search(user_text or ""))


_should_attach_camera = should_attach_camera
