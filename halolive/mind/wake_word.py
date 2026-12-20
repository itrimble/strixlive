# SPDX-License-Identifier: Apache-2.0
"""Always-on ambient wake-word and standby gate for hands-free voice turns."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any

from halolive.mind.capabilities import load_capabilities, update_capabilities

DEFAULT_WAKE_WORDS: tuple[str, ...] = ("hey amanda", "amanda", "hey halo", "halo", "hey strix")
DEFAULT_SLEEP_PHRASES: tuple[str, ...] = (
    "go to sleep",
    "standby",
    "stand by",
    "stop listening",
    "mute yourself",
)


def _parse_wake_words() -> tuple[str, ...]:
    raw = os.environ.get("HALOLIVE_WAKE_WORDS", "").strip()
    if raw:
        parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
        if parts:
            return tuple(sorted(set(parts), key=len, reverse=True))
    return tuple(sorted(DEFAULT_WAKE_WORDS, key=len, reverse=True))


class WakeWordGate:
    """Thread-safe wake/standby gate wrapping voice transcript ingestion."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        phrases: tuple[str, ...] | None = None,
        active_window_s: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._enabled_override = enabled
        self._phrases = tuple(sorted({p.strip().lower() for p in (phrases or _parse_wake_words()) if p.strip()}, key=len, reverse=True))
        env_win = float(os.environ.get("HALOLIVE_WAKE_WINDOW_S", "25") or "25")
        self._window_s = max(3.0, min(300.0, float(active_window_s if active_window_s is not None else env_win)))
        self._awake_until: float = 0.0
        self._last_phrase: str | None = None
        self._last_heard_at: float = 0.0

    def is_enabled(self) -> bool:
        with self._lock:
            if self._enabled_override is not None:
                return bool(self._enabled_override)
        env_val = os.environ.get("HALOLIVE_WAKE_MODE", "").strip().lower()
        if env_val in ("1", "true", "on", "yes"):
            return True
        if env_val in ("0", "false", "off", "no"):
            return False
        caps = load_capabilities()
        return bool((caps.get("narration") or {}).get("ambient_wake_mode", False))

    def configure(
        self,
        *,
        enabled: bool | None = None,
        phrases: list[str] | tuple[str, ...] | None = None,
        window_s: float | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self._enabled_override = bool(enabled)
                if not enabled:
                    self._awake_until = 0.0
            if phrases is not None:
                cleaned = tuple(sorted({str(p).strip().lower() for p in phrases if str(p).strip()}, key=len, reverse=True))
                if cleaned:
                    self._phrases = cleaned
            if window_s is not None:
                self._window_s = max(3.0, min(300.0, float(window_s)))
        if persist and enabled is not None:
            update_capabilities({"narration": {"ambient_wake_mode": bool(enabled)}})
        return self.status()

    def reset(self) -> None:
        with self._lock:
            self._awake_until = 0.0
            self._last_phrase = None

    def status(self, now: float | None = None) -> dict[str, Any]:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            enabled = self.is_enabled()
            rem = max(0.0, round(self._awake_until - ts, 1)) if self._awake_until > ts else 0.0
            state = "open" if not enabled else ("awake" if rem > 0.0 else "standby")
            return {
                "ok": True,
                "enabled": enabled,
                "state": state,
                "awake_remaining_s": rem,
                "active_window_s": self._window_s,
                "phrases": list(self._phrases),
                "sleep_phrases": list(DEFAULT_SLEEP_PHRASES),
                "last_phrase": self._last_phrase,
            }

    def filter_transcript(self, text: str, now: float | None = None) -> dict[str, Any]:
        raw = str(text or "").strip()
        ts = time.monotonic() if now is None else float(now)
        if not self.is_enabled():
            return {"accepted": bool(raw), "text": raw, "state": "open", "matched_phrase": None}
        if not raw:
            return {"accepted": False, "text": "", "state": self.status(now=ts)["state"], "matched_phrase": None}

        low = raw.lower().strip()
        clean_punct = re.sub(r"^[\s,.!?—-]+|[\s,.!?—-]+$", "", low)
        for sp in DEFAULT_SLEEP_PHRASES:
            if clean_punct == sp or clean_punct.endswith(sp) or sp in clean_punct:
                if len(clean_punct) <= len(sp) + 18:
                    with self._lock:
                        self._awake_until = 0.0
                        self._last_phrase = sp
                    return {"accepted": False, "text": "", "state": "standby", "matched_phrase": sp}

        matched: str | None = None
        stripped = raw
        for phrase in self._phrases:
            pat = re.compile(rf"(?:^|\b){re.escape(phrase)}(?:\b|[,.:!?—-])", re.IGNORECASE)
            m = pat.search(raw)
            if m:
                matched = phrase
                # Prefer removing leading wake invocation (plus any short filler like "hi"/"uh")
                if m.start() <= 12:
                    stripped = raw[m.end() :]
                else:
                    stripped = (raw[: m.start()] + " " + raw[m.end() :]).strip()
                stripped = re.sub(r"^[\s,.:!?—-]+", "", stripped).strip()
                break

        with self._lock:
            self._last_heard_at = ts
            if matched is not None:
                self._awake_until = ts + self._window_s
                self._last_phrase = matched
                if stripped:
                    return {"accepted": True, "text": stripped, "state": "awake", "matched_phrase": matched}
                return {"accepted": False, "text": "", "state": "wake_only", "matched_phrase": matched}

            if self._awake_until >= ts:
                self._awake_until = ts + self._window_s
                return {"accepted": True, "text": raw, "state": "awake", "matched_phrase": None}

        return {"accepted": False, "text": "", "state": "standby", "matched_phrase": None}


_GATE_LOCK = threading.Lock()
_GATE: WakeWordGate | None = None


def get_wake_gate() -> WakeWordGate:
    global _GATE
    with _GATE_LOCK:
        if _GATE is None:
            _GATE = WakeWordGate()
        return _GATE


def reset_wake_gate(*, enabled: bool | None = None, window_s: float | None = None) -> WakeWordGate:
    global _GATE
    with _GATE_LOCK:
        _GATE = WakeWordGate(enabled=enabled, active_window_s=window_s)
        return _GATE


def wake_status() -> dict[str, Any]:
    return get_wake_gate().status()


def set_wake_config(
    *,
    enabled: bool | None = None,
    phrases: list[str] | tuple[str, ...] | None = None,
    window_s: float | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    return get_wake_gate().configure(enabled=enabled, phrases=phrases, window_s=window_s, persist=persist)
