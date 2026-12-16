# SPDX-License-Identifier: Apache-2.0
"""Persistent local memory and user persona loader for Halo Live."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

_MEM_LOCK = threading.Lock()
_MAX_FACTS = 100
_ACTIVE_PERSONA_PATH: Path | None = None
_ACTIVE_MOOD: str = "warm"


def set_active_persona_path(path: str | None) -> None:
    """Override the active persona markdown file cleanly across entity switches."""
    global _ACTIVE_PERSONA_PATH
    with _MEM_LOCK:
        clean = (path or "").strip()
        _ACTIVE_PERSONA_PATH = Path(clean).expanduser() if clean else None


def set_active_mood(mood: str | None) -> None:
    """Record current avatar mood so system-prompt injection stays aligned."""
    global _ACTIVE_MOOD
    with _MEM_LOCK:
        clean = (mood or "warm").strip().lower()
        _ACTIVE_MOOD = clean or "warm"


def default_memory_path() -> Path:
    raw = os.environ.get("HALOLIVE_MEMORY_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "halolive-sparklive" / "memory.json"


def default_persona_path() -> Path:
    raw = os.environ.get("HALOLIVE_PERSONA_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config" / "halolive" / "persona.md"


def _read_memory_unlocked(target: Path) -> dict[str, str]:
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, str] = {}
    for k, v in raw.items():
        ks = str(k).strip()[:80]
        vs = str(v).strip()[:400]
        if ks and vs:
            clean[ks] = vs
    return clean


def _write_memory_unlocked(target: Path, data: dict[str, str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".memory-", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_memory(path: Path | None = None) -> dict[str, str]:
    """Load persisted facts from JSON, returning {} if missing or invalid."""
    target = path or default_memory_path()
    with _MEM_LOCK:
        return _read_memory_unlocked(target)


def remember_fact(key: str, value: str, *, path: Path | None = None) -> dict[str, Any]:
    """Store or update a persistent fact across sessions."""
    clean_k = str(key or "").strip()[:80]
    clean_v = str(value or "").strip()[:400]
    if not clean_k or not clean_v:
        return {"ok": False, "error": "both key and value are required"}
    target = path or default_memory_path()
    with _MEM_LOCK:
        data = _read_memory_unlocked(target)
        # Update case-insensitive match in place if it already exists.
        existing = next((k for k in data if k.lower() == clean_k.lower()), None)
        if existing and existing != clean_k:
            del data[existing]
        data[clean_k] = clean_v
        while len(data) > _MAX_FACTS:
            oldest = next(iter(data))
            del data[oldest]
        _write_memory_unlocked(target, data)
        return {"ok": True, "key": clean_k, "value": clean_v, "total": len(data)}


def forget_fact(key: str, *, path: Path | None = None) -> dict[str, Any]:
    """Remove a persisted fact matching ``key`` (case-insensitive)."""
    clean_k = str(key or "").strip()
    if not clean_k:
        return {"ok": False, "error": "key is required"}
    target = path or default_memory_path()
    with _MEM_LOCK:
        data = _read_memory_unlocked(target)
        match = next((k for k in data if k.lower() == clean_k.lower()), None)
        if match is None:
            return {"ok": True, "removed": False, "key": clean_k}
        del data[match]
        _write_memory_unlocked(target, data)
        return {"ok": True, "removed": True, "key": match}


def recall_memory(query: str = "", *, path: Path | None = None) -> dict[str, Any]:
    """Retrieve persisted facts, optionally filtered by query tokens."""
    target = path or default_memory_path()
    with _MEM_LOCK:
        data = _read_memory_unlocked(target)
    clean_q = str(query or "").strip().lower()
    if not clean_q or len(data) <= 10:
        return {"ok": True, "facts": data, "count": len(data)}
    tokens = [tok for tok in clean_q.split() if tok]
    matched = {
        k: v
        for k, v in data.items()
        if any(tok in k.lower() or tok in v.lower() for tok in tokens)
    }
    return {"ok": True, "facts": matched, "count": len(matched)}


def load_context_block(
    *,
    memory_path: Path | None = None,
    persona_path: Path | None = None,
) -> str:
    """Format user profile, active avatar persona, mood, and memory.json for system-prompt injection."""
    with _MEM_LOCK:
        override_persona = _ACTIVE_PERSONA_PATH
        active_mood = _ACTIVE_MOOD
    base_path = default_persona_path()
    selected_persona = persona_path or override_persona
    parts: list[str] = []

    if base_path.is_file():
        try:
            user_text = base_path.read_text(encoding="utf-8", errors="replace").strip()[:2000]
            if user_text:
                parts.append(f"User profile:\n{user_text}")
        except OSError:
            pass

    if selected_persona is not None and selected_persona != base_path and selected_persona.is_file():
        try:
            avatar_text = selected_persona.read_text(encoding="utf-8", errors="replace").strip()[:2000]
            if avatar_text:
                parts.append(
                    "Active avatar persona (who YOU are — do not address the user by this name):\n"
                    f"{avatar_text}"
                )
        except OSError:
            pass

    if active_mood and active_mood != "warm":
        parts.append(
            f"Current mood: {active_mood}. Match this emotional tone naturally in your spoken responses."
        )
    facts = load_memory(path=memory_path)
    if facts:
        lines = [f"- {k}: {v}" for k, v in list(facts.items())[:40]]
        parts.append("Saved facts:\n" + "\n".join(lines))
    return "\n\n".join(parts)


_AUTO_MEM_EXCLUDE_RE = re.compile(
    r"\b(?:test|fictional|imaginary|pretend|hypothetically|benchmark|example|for a game|story)\b",
    re.IGNORECASE,
)
_NAME_RE = re.compile(r"\bmy name is ([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b")
_LIVE_RE = re.compile(r"\bi live in ([A-Za-z0-9 ,.-]{2,50}?)(?:[.!;\n]|$)", re.IGNORECASE)
_FAV_RE = re.compile(
    r"\bmy favorite ([a-z][a-z0-9 -]{1,28}) is ([^.!?\n]{2,60}?)(?:[.!;\n]|$)", re.IGNORECASE
)
_REL_RE = re.compile(
    r"\b(?:my|My)\s+(?i:dog|cat|pet|wife|husband|partner)(?:'s name)?\s+is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)
_PREF_RE = re.compile(r"\bi prefer ([^.!?\n]{3,80}?)(?:[.!;\n]|$)", re.IGNORECASE)


def extract_durable_facts_from_turn(user_text: str) -> list[tuple[str, str]]:
    """Conservatively extract durable personal user facts from a single user message."""
    raw = (user_text or "").strip()
    if not raw or len(raw) > 500:
        return []
    if _AUTO_MEM_EXCLUDE_RE.search(raw):
        return []

    found: list[tuple[str, str]] = []
    # Scan declarative segments only (ignore pure questions).
    for segment in re.split(r"(?<=[.!?])\s+|\n+", raw):
        seg = segment.strip()
        if not seg or seg.endswith("?"):
            continue
        m_name = _NAME_RE.search(seg)
        if m_name:
            found.append(("user_name", m_name.group(1).strip()))
        m_live = _LIVE_RE.search(seg)
        if m_live:
            found.append(("home_location", m_live.group(1).strip(" ,.")))
        m_fav = _FAV_RE.search(seg)
        if m_fav:
            raw_topic = re.sub(r"[^a-z0-9]+", "_", m_fav.group(1).strip().lower()).strip("_")
            val = m_fav.group(2).strip(" ,.")
            if raw_topic and val:
                found.append((f"favorite_{raw_topic}", val))
        m_rel = _REL_RE.search(seg)
        if m_rel:
            rel_word = re.search(r"\b(dog|cat|pet|wife|husband|partner)\b", m_rel.group(0), re.IGNORECASE)
            if rel_word:
                found.append((f"{rel_word.group(1).lower()}_name", m_rel.group(1).strip()))
        m_pref = _PREF_RE.search(seg)
        if m_pref:
            found.append(("user_preference", m_pref.group(1).strip(" ,.")))
    return found


def maybe_auto_remember_turn(
    user_text: str, *, path: Path | None = None
) -> list[tuple[str, str]]:
    """Persist conservatively extracted durable facts when HALOLIVE_AUTO_MEMORY != '0'."""
    if os.environ.get("HALOLIVE_AUTO_MEMORY", "1").strip() == "0":
        return []
    facts = extract_durable_facts_from_turn(user_text)
    for k, v in facts:
        remember_fact(k, v, path=path)
    return facts
