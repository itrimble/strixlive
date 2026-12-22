# SPDX-License-Identifier: Apache-2.0
"""Durable SQLite + FTS5 + semantic embedding persistent & episodic memory for StrixLive."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from halolive.mind.embeddings import (
    blob_to_vec,
    calibrated_similarity,
    get_embedder,
    vec_to_blob,
)

_MEM_LOCK = threading.Lock()
_MAX_FACTS = 100
_ACTIVE_PERSONA_PATH: Path | None = None
_ACTIVE_MOOD: str = "warm"
_ACTIVE_ENTITY: str = "default"
_ACTIVE_SESSION_ID: str = ""

_SESSION_BUFFERS: dict[str, dict[str, Any]] = {}
_PRIVATE_SESSIONS: set[str] = set()
_SESSION_PRIVACY_GEN: dict[str, int] = {}
_DELETED_SESSION_IDS: set[str] = set()

_VALID_CATEGORIES = ("personal", "preference", "person_place", "project", "relationship")
_OBJECT_QUALIFIERS = frozenset({
    "grinder", "machine", "maker", "pot", "mug", "cup", "shop", "table",
    "roaster", "filter", "scale", "kettle", "mill", "bag", "bean", "beans", "pod", "pods",
})
_TOPIC_STOPWORDS = frozenset({
    "the", "a", "an", "my", "fact", "facts", "memory", "memories", "saved",
    "stored", "that", "about", "user", "what", "with", "little", "some",
    "preferred", "preference", "prefer", "favorite", "fav", "mention", "earlier",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _relative_age_label(iso_str: str) -> str:
    if not iso_str:
        return "recently"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta_s = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
    except Exception:
        return "recently"
    if delta_s < 120:
        return "just now"
    if delta_s < 3600:
        return f"{int(delta_s // 60)}m ago"
    if delta_s < 86400:
        return f"{int(delta_s // 3600)}h ago"
    days = int(delta_s // 86400)
    if days == 1:
        return "yesterday"
    if days < 30:
        return f"{days}d ago"
    return iso_str[:10]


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


def _mint_session_id_unlocked(entity: str | None = None) -> str:
    ent = re.sub(r"[^a-z0-9_-]+", "", str(entity or _ACTIVE_ENTITY or "default").strip().lower()) or "default"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ent}-{stamp}-{uuid.uuid4().hex[:6]}"


def start_new_session(entity: str | None = None) -> str:
    """Start a fresh distinct session ID for the active (or specified) entity."""
    global _ACTIVE_ENTITY, _ACTIVE_SESSION_ID
    with _MEM_LOCK:
        if entity is not None:
            clean = re.sub(r"[^a-z0-9_-]+", "", str(entity or "default").strip().lower())
            _ACTIVE_ENTITY = clean or "default"
        _ACTIVE_SESSION_ID = _mint_session_id_unlocked(_ACTIVE_ENTITY)
        _PRIVATE_SESSIONS.discard(_ACTIVE_SESSION_ID)
        return _ACTIVE_SESSION_ID


def set_active_entity(entity: str | None) -> str:
    """Record the active avatar persona slug for scoped facts & episodic history."""
    global _ACTIVE_ENTITY, _ACTIVE_SESSION_ID
    with _MEM_LOCK:
        clean = re.sub(r"[^a-z0-9_-]+", "", str(entity or "default").strip().lower()) or "default"
        if clean != _ACTIVE_ENTITY:
            _ACTIVE_ENTITY = clean
            _ACTIVE_SESSION_ID = ""
        return _ACTIVE_ENTITY


def active_entity() -> str:
    with _MEM_LOCK:
        return _ACTIVE_ENTITY or "default"


def set_active_session_id(session_id: str | None) -> str:
    global _ACTIVE_SESSION_ID
    with _MEM_LOCK:
        _ACTIVE_SESSION_ID = str(session_id or "").strip()[:120]
        return _ACTIVE_SESSION_ID


def active_session_id() -> str:
    global _ACTIVE_SESSION_ID
    with _MEM_LOCK:
        if not _ACTIVE_SESSION_ID:
            _ACTIVE_SESSION_ID = _mint_session_id_unlocked(_ACTIVE_ENTITY)
        return _ACTIVE_SESSION_ID


def default_memory_path() -> Path:
    """Legacy JSON path (checked for one-time migration into durable SQLite)."""
    raw = os.environ.get("HALOLIVE_MEMORY_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "halolive-sparklive" / "memory.json"


def default_memory_db_path() -> Path:
    """Durable SQLite memory path outside ~/.cache so cache clears keep memories."""
    raw = os.environ.get("HALOLIVE_MEMORY_DB", "").strip()
    if raw:
        return Path(raw).expanduser()
    legacy_env = os.environ.get("HALOLIVE_MEMORY_PATH", "").strip()
    if legacy_env:
        p = Path(legacy_env).expanduser()
        return p.with_suffix(".sqlite") if p.suffix == ".json" else p
    return Path.home() / ".local" / "share" / "halolive" / "memory.sqlite"


def default_persona_path() -> Path:
    raw = os.environ.get("HALOLIVE_PERSONA_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config" / "halolive" / "persona.md"


def _resolve_db_and_mirror(path: Path | None) -> tuple[Path, Path | None, Path | None]:
    """Return ``(db_path, json_mirror_path, legacy_import_json_path)``."""
    if path is None:
        db_p = default_memory_db_path()
        legacy = default_memory_path()
        mirror = legacy if legacy.suffix == ".json" and os.environ.get("HALOLIVE_MEMORY_PATH", "").strip() else None
        return db_p, mirror, legacy
    p = Path(path).expanduser()
    if p.suffix.lower() == ".json":
        return p.with_suffix(".sqlite"), p, p
    return p, None, None


def _backup_corrupt_file(target: Path) -> Path | None:
    if not target.exists():
        return None
    stamp = int(time.time() * 1000)
    backup = target.with_name(f"{target.name}.corrupt.{stamp}")
    try:
        os.replace(target, backup)
        return backup
    except OSError:
        return None


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT NOT NULL DEFAULT 'shared',
            category TEXT NOT NULL DEFAULT 'personal',
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            source_session_id TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_accessed_at TEXT NOT NULL,
            deleted_at TEXT DEFAULT NULL,
            embedding BLOB DEFAULT NULL,
            embed_model TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_scope_key
        ON facts(scope, lower(key))
        WHERE deleted_at IS NULL
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE NOT NULL,
            entity TEXT NOT NULL DEFAULT 'default',
            started_at TEXT NOT NULL,
            ended_at TEXT NOT NULL,
            summary TEXT NOT NULL,
            open_loops TEXT NOT NULL DEFAULT '',
            topics TEXT NOT NULL DEFAULT '',
            turn_count INTEGER NOT NULL DEFAULT 0,
            private INTEGER NOT NULL DEFAULT 0,
            deleted_at TEXT DEFAULT NULL,
            embedding BLOB DEFAULT NULL,
            embed_model TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts
        USING fts5(key, value, category, tokenize='porter unicode61')
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts
        USING fts5(summary, open_loops, topics, tokenize='porter unicode61')
        """
    )
    conn.commit()


def _open_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        _init_schema(conn)
        return conn
    except sqlite3.DatabaseError:
        try:
            conn.close()  # type: ignore[possibly-undefined]
        except Exception:
            pass
        _backup_corrupt_file(db_path)
        for suffix in ("-wal", "-shm"):
            side = Path(str(db_path) + suffix)
            if side.exists():
                try:
                    side.unlink()
                except OSError:
                    pass
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        _init_schema(conn)
        return conn


def _sync_fact_fts(conn: sqlite3.Connection, row_id: int, key: str | None, value: str | None, category: str | None) -> None:
    conn.execute("DELETE FROM facts_fts WHERE rowid = ?", (row_id,))
    if key is not None and value is not None:
        conn.execute(
            "INSERT INTO facts_fts(rowid, key, value, category) VALUES (?, ?, ?, ?)",
            (row_id, key, value, category or "personal"),
        )


def _sync_episode_fts(conn: sqlite3.Connection, row_id: int, summary: str | None, open_loops: str | None, topics: str | None) -> None:
    conn.execute("DELETE FROM episodes_fts WHERE rowid = ?", (row_id,))
    if summary is not None:
        conn.execute(
            "INSERT INTO episodes_fts(rowid, summary, open_loops, topics) VALUES (?, ?, ?, ?)",
            (row_id, summary, open_loops or "", topics or ""),
        )


def _import_json_if_needed(conn: sqlite3.Connection, import_json: Path | None) -> None:
    if import_json is None or not import_json.is_file():
        return
    if conn.execute("SELECT value FROM meta WHERE key = 'migrated_json_path'").fetchone():
        return
    try:
        raw_text = import_json.read_text(encoding="utf-8")
        raw = json.loads(raw_text)
    except Exception:
        _backup_corrupt_file(import_json)
        return
    if not isinstance(raw, dict):
        _backup_corrupt_file(import_json)
        return

    now = _utc_now_iso()
    for k, v in raw.items():
        ks = str(k).strip()[:80]
        vs = str(v).strip()[:400]
        if not ks or not vs:
            continue
        existing = conn.execute(
            "SELECT id FROM facts WHERE scope = 'shared' AND lower(key) = lower(?) AND deleted_at IS NULL",
            (ks,),
        ).fetchone()
        if existing:
            continue
        cur = conn.execute(
            """
            INSERT INTO facts(scope, category, key, value, created_at, updated_at, last_accessed_at)
            VALUES ('shared', 'personal', ?, ?, ?, ?, ?)
            """,
            (ks, vs, now, now, now),
        )
        _sync_fact_fts(conn, int(cur.lastrowid), ks, vs, "personal")
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('migrated_json_path', ?)",
        (str(import_json),),
    )
    conn.commit()


def _write_json_mirror_unlocked(conn: sqlite3.Connection, mirror_path: Path | None) -> None:
    if mirror_path is None:
        return
    rows = conn.execute(
        "SELECT key, value FROM facts WHERE deleted_at IS NULL ORDER BY updated_at ASC, id ASC"
    ).fetchall()
    data = {str(r["key"]): str(r["value"]) for r in rows}
    mirror_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f"{mirror_path}.{os.getpid()}.tmp"
    with open(tmp_name, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp_name, mirror_path)
    # Mark this mirror path as already tracked so subsequent calls never re-import our own mirror as shared rows.
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('migrated_json_path', ?)",
        (str(mirror_path),),
    )
    conn.commit()


def _normalize_scope(scope: str | None, entity: str | None = None) -> str:
    s = str(scope or "shared").strip().lower()
    if s in ("", "shared", "global", "user", "all"):
        return "shared"
    if s in ("avatar", "persona", "entity"):
        return re.sub(r"[^a-z0-9_-]+", "", (entity or _ACTIVE_ENTITY or "default").lower()) or "default"
    clean = re.sub(r"[^a-z0-9_-]+", "", s)
    return clean or "shared"


def _normalize_category(category: str | None, key: str = "") -> str:
    cat = str(category or "").strip().lower()
    if cat in _VALID_CATEGORIES:
        return cat
    lk = key.lower()
    if lk.startswith("preference_") or "prefer" in lk or "favorite_" in lk:
        return "preference"
    if any(w in lk for w in ("dog", "cat", "pet", "wife", "husband", "partner", "location", "city", "home")):
        return "person_place"
    if "project" in lk or "repo" in lk:
        return "project"
    return "personal"


def _infer_scope(scope: str | None, category: str) -> str:
    if scope:
        return _normalize_scope(scope)
    if category == "relationship":
        return _normalize_scope("avatar")
    return "shared"


def _max_facts_limit(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key = 'max_facts'").fetchone()
    if row is not None:
        try:
            return max(10, int(row["value"]))
        except (TypeError, ValueError):
            pass
    return _MAX_FACTS


def _async_embed_fact(db_path: Path, fact_id: int, text: str) -> None:
    def _worker() -> None:
        try:
            emb = get_embedder()
            vec = emb.encode_document(text)
            if vec is None:
                return
            blob = vec_to_blob(vec)
            model_name = emb.active_model_name()
            with _MEM_LOCK:
                conn = _open_db(db_path)
                try:
                    conn.execute(
                        "UPDATE facts SET embedding = ?, embed_model = ? WHERE id = ? AND deleted_at IS NULL",
                        (blob, model_name, fact_id),
                    )
                    conn.commit()
                finally:
                    conn.close()
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True, name="halolive-mem-embed").start()


def _async_embed_episode(db_path: Path, ep_id: int, text: str) -> None:
    def _worker() -> None:
        try:
            emb = get_embedder()
            vec = emb.encode_document(text)
            if vec is None:
                return
            blob = vec_to_blob(vec)
            model_name = emb.active_model_name()
            with _MEM_LOCK:
                conn = _open_db(db_path)
                try:
                    conn.execute(
                        "UPDATE episodes SET embedding = ?, embed_model = ? WHERE id = ? AND deleted_at IS NULL",
                        (blob, model_name, ep_id),
                    )
                    conn.commit()
                finally:
                    conn.close()
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True, name="halolive-ep-embed").start()


def _retention_cutoff_iso_unlocked(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = 'retention_days'").fetchone()
    if row is None:
        return None
    try:
        days = int(row["value"])
    except (TypeError, ValueError):
        return None
    if days <= 0:
        return None
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")


def _ts_gte_cutoff(ts_str: str, cutoff_iso: str | None) -> bool:
    if not cutoff_iso:
        return True
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        cut = datetime.fromisoformat(cutoff_iso.replace("Z", "+00:00"))
        if cut.tzinfo is None:
            cut = cut.replace(tzinfo=timezone.utc)
        return dt >= cut
    except Exception:
        return True


def _is_auto_memory_enabled_unlocked(conn: sqlite3.Connection) -> bool:
    auto_env = os.environ.get("HALOLIVE_AUTO_MEMORY", "1").strip() != "0"
    row = conn.execute("SELECT value FROM meta WHERE key = 'auto_memory_enabled'").fetchone()
    if row is None:
        return auto_env
    return str(row["value"]) != "0"


def _preference_subject(key: str) -> str | None:
    """Return normalized subject word if ``key`` is a pure preference/favorite key without object qualifiers."""
    words = [w for w in re.findall(r"[a-z0-9]+", str(key or "").lower()) if w]
    if not words:
        return None
    if any(w in _OBJECT_QUALIFIERS for w in words):
        return None
    is_pref = (
        words[0] in ("preference", "favorite", "fav", "preferred")
        or words[-1] in ("preference", "pref")
    )
    if not is_pref:
        return None
    sig = [w for w in words if w not in ("preference", "prefer", "preferred", "favorite", "fav", "pref") and w not in _TOPIC_STOPWORDS]
    return sig[0] if sig else None


def _text_matches_terms(text: str, phrases: list[str], token_sets: list[list[str]]) -> bool:
    low = str(text or "").lower()
    if not low:
        return False
    for ph in phrases:
        if ph and ph in low:
            return True
    words = set(re.findall(r"[a-z0-9]+", low))
    for toks in token_sets:
        if toks and all(t in words for t in toks):
            return True
    return False


def _scrub_episode_text(text: str, phrases: list[str], token_sets: list[list[str]]) -> str:
    raw = str(text or "").strip()
    if not raw or not _text_matches_terms(raw, phrases, token_sets):
        return raw
    kept_sentences: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+|;\s*", raw):
        s = sent.strip()
        if not s:
            continue
        if not _text_matches_terms(s, phrases, token_sets):
            kept_sentences.append(s)
            continue
        # Try clause-level pruning inside a compound sentence so unrelated details survive.
        had_lead_subject = re.match(r"^(The caller|The user|User|Caller|You|He|She)\b", s, re.IGNORECASE)
        clauses = re.split(r"\s*,\s*|\s+\b(?:and|but)\b\s+", s, flags=re.IGNORECASE)
        kept_clauses = [
            c.strip(" .")
            for c in clauses
            if c.strip() and not _text_matches_terms(c, phrases, token_sets)
        ]
        if kept_clauses:
            rebuilt = "; ".join(kept_clauses)
            if had_lead_subject and re.match(r"^(?:is|was|has|had|are|were|prefers|wants|needs|plans|will)\b", rebuilt, re.IGNORECASE):
                rebuilt = f"{had_lead_subject.group(1)} {rebuilt}"
            if rebuilt[-1] not in ".!?":
                rebuilt += "."
            kept_sentences.append(rebuilt)
    return " ".join(kept_sentences).strip()


def load_memory(path: Path | None = None, *, entity: str | None = None) -> dict[str, str]:
    """Load active persisted facts as ``{key: value}`` (compat helper)."""
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    ent = (entity or active_entity() or "default").strip().lower()
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            cutoff = _retention_cutoff_iso_unlocked(conn)
            rows = conn.execute(
                """
                SELECT key, value, updated_at FROM facts
                WHERE deleted_at IS NULL AND (scope = 'shared' OR scope = ?)
                ORDER BY updated_at DESC, id DESC
                """,
                (ent,),
            ).fetchall()
            return {
                str(r["key"]): str(r["value"])
                for r in rows
                if _ts_gte_cutoff(str(r["updated_at"]), cutoff)
            }
        finally:
            conn.close()


def remember_fact(
    key: str,
    value: str,
    *,
    category: str = "",
    scope: str = "",
    session_id: str = "",
    allow_private: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """Store or update a persistent fact across sessions with timestamps & FTS5."""
    clean_k = str(key or "").strip()[:80]
    clean_v = str(value or "").strip()[:400]
    if not clean_k or not clean_v:
        return {"ok": False, "error": "both key and value are required"}

    cat = _normalize_category(category, clean_k)
    sc = _infer_scope(scope, cat)
    now = _utc_now_iso()
    db_path, mirror, import_json = _resolve_db_and_mirror(path)

    with _MEM_LOCK:
        sid = (session_id or _ACTIVE_SESSION_ID or "").strip()
        if not allow_private and sid and sid in _PRIVATE_SESSIONS:
            return {"ok": False, "blocked": True, "reason": "session_private", "key": clean_k}

        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            existing = conn.execute(
                "SELECT id FROM facts WHERE scope = ? AND lower(key) = lower(?) AND deleted_at IS NULL",
                (sc, clean_k),
            ).fetchone()
            if existing is not None:
                fid = int(existing["id"])
                conn.execute(
                    """
                    UPDATE facts
                    SET key = ?, value = ?, category = ?, updated_at = ?, last_accessed_at = ?,
                        embedding = NULL, embed_model = ''
                    WHERE id = ?
                    """,
                    (clean_k, clean_v, cat, now, now, fid),
                )
            else:
                cur = conn.execute(
                    """
                    INSERT INTO facts(scope, category, key, value, source_session_id, created_at, updated_at, last_accessed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sc, cat, clean_k, clean_v, str(sid)[:120], now, now, now),
                )
                fid = int(cur.lastrowid)
            _sync_fact_fts(conn, fid, clean_k, clean_v, cat)

            # Collapse equivalent preference aliases in the same scope (e.g. preference_coffee_* vs coffee_preference).
            subj = _preference_subject(clean_k)
            if subj is not None:
                same_scope_rows = conn.execute(
                    "SELECT id, key FROM facts WHERE scope = ? AND deleted_at IS NULL AND id != ?",
                    (sc, fid),
                ).fetchall()
                for ar in same_scope_rows:
                    if _preference_subject(str(ar["key"])) == subj:
                        aid = int(ar["id"])
                        conn.execute("UPDATE facts SET deleted_at = ? WHERE id = ?", (now, aid))
                        _sync_fact_fts(conn, aid, None, None, None)

            # Evict oldest updated facts if capacity exceeded (never alphabetically).
            limit = _max_facts_limit(conn)
            overflow = conn.execute(
                "SELECT COUNT(*) AS n FROM facts WHERE deleted_at IS NULL"
            ).fetchone()
            total = int(overflow["n"]) if overflow else 0
            if total > limit:
                drop_n = total - limit
                victims = conn.execute(
                    """
                    SELECT id FROM facts
                    WHERE deleted_at IS NULL
                    ORDER BY updated_at ASC, id ASC
                    LIMIT ?
                    """,
                    (drop_n,),
                ).fetchall()
                for vr in victims:
                    vid = int(vr["id"])
                    conn.execute("UPDATE facts SET deleted_at = ? WHERE id = ?", (now, vid))
                    _sync_fact_fts(conn, vid, None, None, None)

            conn.commit()
            _write_json_mirror_unlocked(conn, mirror)
            cnt_row = conn.execute("SELECT COUNT(*) AS n FROM facts WHERE deleted_at IS NULL").fetchone()
            final_total = int(cnt_row["n"]) if cnt_row else 0
        finally:
            conn.close()

    if get_embedder().status().get("enabled"):
        _async_embed_fact(db_path, fid, f"{clean_k.replace('_', ' ')}: {clean_v}")

    return {
        "ok": True,
        "id": fid,
        "key": clean_k,
        "value": clean_v,
        "scope": sc,
        "category": cat,
        "total": final_total,
    }


def forget_fact(
    key: str = "",
    *,
    fact_id: int | None = None,
    scope: str | None = None,
    entity: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Soft-delete persisted fact(s) scoped safely to active avatar/shared, scrubbing buffers & episodes."""
    clean_k = str(key or "").strip()
    if not clean_k and fact_id is None:
        return {"ok": False, "error": "key or fact_id is required"}

    db_path, mirror, import_json = _resolve_db_and_mirror(path)
    now = _utc_now_iso()
    removed_keys: list[str] = []

    with _MEM_LOCK:
        ent = re.sub(r"[^a-z0-9_-]+", "", str(entity or _ACTIVE_ENTITY or "default").strip().lower()) or "default"
        if scope:
            allowed_scopes: tuple[str, ...] = (_normalize_scope(scope, ent),)
        else:
            allowed_scopes = ("shared", ent) if ent != "shared" else ("shared",)
        placeholders = ",".join("?" for _ in allowed_scopes)

        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            rows: list[sqlite3.Row] = []
            if fact_id is not None:
                if scope:
                    rows = conn.execute(
                        f"SELECT id, key, value, scope FROM facts WHERE id = ? AND scope IN ({placeholders}) AND deleted_at IS NULL",
                        (int(fact_id), *allowed_scopes),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, key, value, scope FROM facts WHERE id = ? AND deleted_at IS NULL",
                        (int(fact_id),),
                    ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT id, key, value, scope FROM facts WHERE scope IN ({placeholders}) AND lower(key) = lower(?) AND deleted_at IS NULL",
                    (*allowed_scopes, clean_k),
                ).fetchall()
                # Also remove equivalent preference aliases in allowed_scopes when deleting an exact preference key.
                subj = _preference_subject(clean_k)
                if subj is not None:
                    seen_ids = {int(r["id"]) for r in rows}
                    extra_rows = conn.execute(
                        f"SELECT id, key, value, scope FROM facts WHERE scope IN ({placeholders}) AND deleted_at IS NULL",
                        allowed_scopes,
                    ).fetchall()
                    for er in extra_rows:
                        if int(er["id"]) not in seen_ids and _preference_subject(str(er["key"])) == subj:
                            rows.append(er)
                            seen_ids.add(int(er["id"]))
                # Scoped topic / token match (never crossing into other avatars, never hitting unrelated compound objects).
                if not rows:
                    tokens = [
                        t
                        for t in re.findall(r"[a-z0-9]+", clean_k.lower())
                        if len(t) >= 3 and t not in _TOPIC_STOPWORDS
                    ]
                    if tokens:
                        query_tok_set = set(tokens)
                        candidates = conn.execute(
                            f"SELECT id, key, value, scope FROM facts WHERE scope IN ({placeholders}) AND deleted_at IS NULL",
                            allowed_scopes,
                        ).fetchall()
                        for cand in candidates:
                            key_words = set(re.findall(r"[a-z0-9]+", str(cand["key"]).lower()))
                            # Protect distinct compound nouns (e.g. 'coffee_grinder') during broad topic delete ('coffee').
                            extra_objs = (key_words & _OBJECT_QUALIFIERS) - query_tok_set
                            if extra_objs:
                                continue
                            hay_words = set(
                                re.findall(
                                    r"[a-z0-9]+",
                                    f"{cand['key']} {cand['value']}".lower().replace("_", " "),
                                )
                            )
                            if all(tok in hay_words for tok in tokens) or (
                                len(tokens) >= 2
                                and sum(tok in hay_words for tok in tokens) >= max(2, len(tokens) - 1)
                            ):
                                rows.append(cand)
            if not rows:
                return {"ok": True, "removed": False, "key": clean_k}

            phrases: list[str] = []
            token_sets: list[list[str]] = []
            affected_scopes: set[str] = set()
            for r in rows:
                rid = int(r["id"])
                rkey = str(r["key"])
                rval = str(r["value"])
                rscope = str(r["scope"])
                affected_scopes.add(rscope)
                conn.execute("UPDATE facts SET deleted_at = ? WHERE id = ?", (now, rid))
                _sync_fact_fts(conn, rid, None, None, None)
                removed_keys.append(rkey)
                if len(rval.strip()) >= 3:
                    phrases.append(rval.strip().lower())
                val_toks = [
                    t
                    for t in re.findall(r"[a-z0-9]+", rval.lower())
                    if len(t) >= 3 and t not in _TOPIC_STOPWORDS
                ]
                if val_toks:
                    token_sets.append(val_toks[:5])
                key_toks = [
                    t
                    for t in re.findall(r"[a-z0-9]+", rkey.lower())
                    if len(t) >= 3 and t not in _TOPIC_STOPWORDS and t not in _OBJECT_QUALIFIERS
                ]
                if len(tokens_q := [
                    t for t in re.findall(r"[a-z0-9]+", clean_k.lower())
                    if len(t) >= 3 and t not in _TOPIC_STOPWORDS
                ]) == 1 and tokens_q[0] not in _OBJECT_QUALIFIERS:
                    token_sets.append(tokens_q)
                elif key_toks:
                    token_sets.append(key_toks)

            # Scrub deleted fact mentions from active episodes in allowed scopes.
            ep_rows = conn.execute(
                "SELECT id, entity, summary, open_loops, topics FROM episodes WHERE deleted_at IS NULL"
            ).fetchall()
            for er in ep_rows:
                ep_ent = str(er["entity"]).lower()
                if "shared" not in affected_scopes and ep_ent not in affected_scopes and ep_ent != ent:
                    continue
                new_sum = _scrub_episode_text(str(er["summary"]), phrases, token_sets)
                new_loops = _scrub_episode_text(str(er["open_loops"]), phrases, token_sets)
                raw_topics = [t.strip() for t in str(er["topics"]).split(",") if t.strip()]
                kept_topics = [t for t in raw_topics if not _text_matches_terms(t, phrases, token_sets)]
                new_topics = ", ".join(kept_topics)
                if (
                    new_sum != str(er["summary"])
                    or new_loops != str(er["open_loops"])
                    or new_topics != str(er["topics"])
                ):
                    eid = int(er["id"])
                    if not new_sum and not new_loops:
                        conn.execute("UPDATE episodes SET deleted_at = ? WHERE id = ?", (now, eid))
                        _sync_episode_fts(conn, eid, None, None, None)
                    else:
                        conn.execute(
                            """
                            UPDATE episodes
                            SET summary = ?, open_loops = ?, topics = ?, embedding = NULL, embed_model = ''
                            WHERE id = ?
                            """,
                            (new_sum, new_loops, new_topics, eid),
                        )
                        _sync_episode_fts(conn, eid, new_sum, new_loops, new_topics)

            # Scrub matching buffered conversation turns before future summarization.
            for bsid, buf in list(_SESSION_BUFFERS.items()):
                bent = str(buf.get("entity") or "").lower()
                if "shared" not in affected_scopes and bent not in affected_scopes and bent != ent:
                    continue
                turns = list(buf.get("turns") or [])
                filtered = [
                    (u, a)
                    for (u, a) in turns
                    if not _text_matches_terms(f"{u} {a}", phrases, token_sets)
                ]
                if len(filtered) != len(turns):
                    buf["turns"] = filtered
                    if len(filtered) < 2 and buf.get("timer") is not None:
                        buf["timer"].cancel()
                        buf["timer"] = None

            conn.commit()
            _write_json_mirror_unlocked(conn, mirror)
        finally:
            conn.close()

    out: dict[str, Any] = {
        "ok": True,
        "removed": True,
        "key": removed_keys[0],
    }
    if len(removed_keys) > 1:
        out["removed_keys"] = removed_keys
    return out


def _fts5_query_expr(query: str) -> str:
    tokens = [re.sub(r"[^a-z0-9_]", "", t.lower()) for t in re.findall(r"[a-zA-Z0-9_]+", query)]
    tokens = [t for t in tokens if len(t) >= 2]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"*' for t in tokens[:8])


def _backfill_embeddings_unlocked(conn: sqlite3.Connection, *, entity: str) -> None:
    emb = get_embedder()
    if not emb.status().get("enabled"):
        return
    active_model = emb.active_model_name()

    missing_facts = conn.execute(
        """
        SELECT id, key, value FROM facts
        WHERE deleted_at IS NULL AND (scope = 'shared' OR scope = ?)
          AND (embedding IS NULL OR embed_model != ?)
        LIMIT 32
        """,
        (entity, active_model),
    ).fetchall()
    if missing_facts:
        texts = [f"{str(r['key']).replace('_', ' ')}: {r['value']}" for r in missing_facts]
        vecs = emb.encode_texts(texts, is_query=False)
        if vecs is not None:
            model_used = emb.active_model_name()
            for r, vec in zip(missing_facts, vecs):
                conn.execute(
                    "UPDATE facts SET embedding = ?, embed_model = ? WHERE id = ?",
                    (vec_to_blob(vec), model_used, int(r["id"])),
                )
            conn.commit()

    missing_eps = conn.execute(
        """
        SELECT id, summary, open_loops, topics FROM episodes
        WHERE deleted_at IS NULL AND entity = ?
          AND (embedding IS NULL OR embed_model != ?)
        LIMIT 16
        """,
        (entity, active_model),
    ).fetchall()
    if missing_eps:
        texts = [f"{r['summary']} {r['open_loops']} {r['topics']}".strip() for r in missing_eps]
        vecs = emb.encode_texts(texts, is_query=False)
        if vecs is not None:
            model_used = emb.active_model_name()
            for r, vec in zip(missing_eps, vecs):
                conn.execute(
                    "UPDATE episodes SET embedding = ?, embed_model = ? WHERE id = ?",
                    (vec_to_blob(vec), model_used, int(r["id"])),
                )
            conn.commit()


def search_memory(
    query: str = "",
    *,
    entity: str | None = None,
    top_k: int = 8,
    include_episodes: bool = True,
    path: Path | None = None,
) -> dict[str, Any]:
    """Hybrid FTS5 + cosine-embedding + recency search across facts and episodes."""
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    ent = (entity or active_entity() or "default").strip().lower()
    clean_q = str(query or "").strip()

    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            cutoff = _retention_cutoff_iso_unlocked(conn)
            fact_rows = conn.execute(
                """
                SELECT id, scope, category, key, value, source_session_id,
                       created_at, updated_at, last_accessed_at, embedding, embed_model
                FROM facts
                WHERE deleted_at IS NULL AND (scope = 'shared' OR scope = ?)
                ORDER BY updated_at DESC, id DESC
                """,
                (ent,),
            ).fetchall()
            fact_rows = [r for r in fact_rows if _ts_gte_cutoff(str(r["updated_at"]), cutoff)]
            ep_rows = (
                [
                    r
                    for r in conn.execute(
                        """
                        SELECT id, session_id, entity, started_at, ended_at, summary,
                               open_loops, topics, turn_count, embedding, embed_model
                        FROM episodes
                        WHERE deleted_at IS NULL AND entity = ?
                        ORDER BY ended_at DESC, id DESC
                        """,
                        (ent,),
                    ).fetchall()
                    if _ts_gte_cutoff(str(r["ended_at"]), cutoff)
                ]
                if include_episodes
                else []
            )

            if clean_q and (fact_rows or ep_rows):
                _backfill_embeddings_unlocked(conn, entity=ent)
                if fact_rows:
                    fact_rows = [
                        r
                        for r in conn.execute(
                            """
                            SELECT id, scope, category, key, value, source_session_id,
                                   created_at, updated_at, last_accessed_at, embedding, embed_model
                            FROM facts
                            WHERE deleted_at IS NULL AND (scope = 'shared' OR scope = ?)
                            ORDER BY updated_at DESC, id DESC
                            """,
                            (ent,),
                        ).fetchall()
                        if _ts_gte_cutoff(str(r["updated_at"]), cutoff)
                    ]
                if ep_rows:
                    ep_rows = [
                        r
                        for r in conn.execute(
                            """
                            SELECT id, session_id, entity, started_at, ended_at, summary,
                                   open_loops, topics, turn_count, embedding, embed_model
                            FROM episodes
                            WHERE deleted_at IS NULL AND entity = ?
                            ORDER BY ended_at DESC, id DESC
                            """,
                            (ent,),
                        ).fetchall()
                        if _ts_gte_cutoff(str(r["ended_at"]), cutoff)
                    ]

            fts_fact_ranks: dict[int, float] = {}
            fts_ep_ranks: dict[int, float] = {}
            fts_expr = _fts5_query_expr(clean_q) if clean_q else ""
            if fts_expr:
                try:
                    for fr in conn.execute(
                        "SELECT rowid, bm25(facts_fts) AS rank FROM facts_fts WHERE facts_fts MATCH ? LIMIT 40",
                        (fts_expr,),
                    ).fetchall():
                        rank = float(fr["rank"])
                        fts_fact_ranks[int(fr["rowid"])] = 1.0 / (1.0 + abs(rank))
                except sqlite3.OperationalError:
                    pass
                if include_episodes:
                    try:
                        for er in conn.execute(
                            "SELECT rowid, bm25(episodes_fts) AS rank FROM episodes_fts WHERE episodes_fts MATCH ? LIMIT 20",
                            (fts_expr,),
                        ).fetchall():
                            rank = float(er["rank"])
                            fts_ep_ranks[int(er["rowid"])] = 1.0 / (1.0 + abs(rank))
                    except sqlite3.OperationalError:
                        pass
        finally:
            conn.close()

    q_vec = None
    embed_kind = ""
    if clean_q:
        emb = get_embedder()
        st = emb.status()
        if st.get("enabled"):
            embed_kind = str(st.get("kind") or "")
            q_vec = emb.encode_query(clean_q)

    tokens = [t for t in re.findall(r"[a-z0-9]{2,}", clean_q.lower())]
    scored_facts: list[tuple[float, dict[str, Any]]] = []
    for r in fact_rows:
        fid = int(r["id"])
        item = {
            "id": fid,
            "scope": str(r["scope"]),
            "category": str(r["category"]),
            "key": str(r["key"]),
            "value": str(r["value"]),
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
            "age": _relative_age_label(str(r["updated_at"])),
        }
        if not clean_q:
            scored_facts.append((1.0, item))
            continue
        hay = f"{item['key']} {item['value']} {item['category']}".lower().replace("_", " ")
        lex = fts_fact_ranks.get(fid, 0.0)
        sub = 1.0 if tokens and all(tok in hay for tok in tokens) else (
            0.5 * (sum(tok in hay for tok in tokens) / max(1, len(tokens))) if tokens else 0.0
        )
        sem = calibrated_similarity(q_vec, blob_to_vec(r["embedding"]), embed_kind) if q_vec is not None else 0.0
        # Require either genuine lexical/FTS hit OR semantic match above calibrated floor.
        if lex == 0.0 and sub < 0.34 and sem <= 0.12:
            continue
        score = max(lex, sub) * 0.55 + sem * 0.65
        item["score"] = round(score, 4)
        scored_facts.append((score, item))

    if clean_q:
        scored_facts.sort(key=lambda pair: (pair[0], pair[1]["updated_at"]), reverse=True)
    matched_facts = [item for _, item in scored_facts[:top_k]]

    scored_eps: list[tuple[float, dict[str, Any]]] = []
    for r in ep_rows:
        eid = int(r["id"])
        ep_item = {
            "id": eid,
            "session_id": str(r["session_id"]),
            "entity": str(r["entity"]),
            "started_at": str(r["started_at"]),
            "ended_at": str(r["ended_at"]),
            "summary": str(r["summary"]),
            "open_loops": str(r["open_loops"]),
            "topics": str(r["topics"]),
            "turn_count": int(r["turn_count"]),
            "age": _relative_age_label(str(r["ended_at"])),
        }
        if not clean_q:
            scored_eps.append((1.0, ep_item))
            continue
        hay = f"{ep_item['summary']} {ep_item['open_loops']} {ep_item['topics']}".lower()
        lex = fts_ep_ranks.get(eid, 0.0)
        sub = 0.6 * (sum(tok in hay for tok in tokens) / max(1, len(tokens))) if tokens else 0.0
        sem = calibrated_similarity(q_vec, blob_to_vec(r["embedding"]), embed_kind) if q_vec is not None else 0.0
        if lex == 0.0 and sub < 0.30 and sem <= 0.12:
            continue
        score = max(lex, sub) * 0.50 + sem * 0.70
        ep_item["score"] = round(score, 4)
        scored_eps.append((score, ep_item))

    if clean_q:
        scored_eps.sort(key=lambda pair: (pair[0], pair[1]["ended_at"]), reverse=True)
    matched_eps = [item for _, item in scored_eps[: max(3, top_k // 2)]]

    return {
        "ok": True,
        "entity": ent,
        "facts": {f["key"]: f["value"] for f in matched_facts},
        "items": matched_facts,
        "episodes": matched_eps,
        "count": len(matched_facts),
        "episode_count": len(matched_eps),
        "embedder": get_embedder().status(),
    }


def recall_memory(
    query: str = "",
    *,
    entity: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Retrieve persisted facts and past episodes, strictly filtered when ``query`` is set."""
    res = search_memory(query, entity=entity, top_k=50 if not query else 12, include_episodes=True, path=path)
    return {
        "ok": True,
        "facts": res["facts"],
        "items": res["items"],
        "episodes": res["episodes"],
        "count": res["count"],
    }


def list_episodes(
    *,
    entity: str | None = None,
    limit: int = 20,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    ent = (entity or active_entity() or "default").strip().lower()
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            cutoff = _retention_cutoff_iso_unlocked(conn)
            rows = conn.execute(
                """
                SELECT id, session_id, entity, started_at, ended_at, summary, open_loops, topics, turn_count
                FROM episodes
                WHERE deleted_at IS NULL AND entity = ?
                ORDER BY ended_at DESC, id DESC
                LIMIT ?
                """,
                (ent, max(1, int(limit))),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "session_id": str(r["session_id"]),
                    "entity": str(r["entity"]),
                    "started_at": str(r["started_at"]),
                    "ended_at": str(r["ended_at"]),
                    "summary": str(r["summary"]),
                    "open_loops": str(r["open_loops"]),
                    "topics": str(r["topics"]),
                    "turn_count": int(r["turn_count"]),
                    "age": _relative_age_label(str(r["ended_at"])),
                }
                for r in rows
                if _ts_gte_cutoff(str(r["ended_at"]), cutoff)
            ]
        finally:
            conn.close()


def save_episode(
    *,
    session_id: str,
    entity: str,
    summary: str,
    open_loops: str = "",
    topics: str = "",
    started_at: str = "",
    ended_at: str = "",
    turn_count: int = 0,
    path: Path | None = None,
) -> dict[str, Any]:
    clean_sum = str(summary or "").strip()[:1200]
    clean_sid = str(session_id or "").strip()[:120]
    ent = _normalize_scope(entity)
    if not clean_sum or not clean_sid:
        return {"ok": False, "error": "session_id and summary are required"}

    now = _utc_now_iso()
    start_ts = started_at or now
    end_ts = ended_at or now
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)

    with _MEM_LOCK:
        if clean_sid in _DELETED_SESSION_IDS:
            return {"ok": False, "skipped": True, "reason": "episode_deleted", "session_id": clean_sid}
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            existing = conn.execute(
                "SELECT id, deleted_at FROM episodes WHERE session_id = ?",
                (clean_sid,),
            ).fetchone()
            if existing is not None:
                if existing["deleted_at"] is not None:
                    _DELETED_SESSION_IDS.add(clean_sid)
                    return {"ok": False, "skipped": True, "reason": "episode_deleted", "session_id": clean_sid}
                eid = int(existing["id"])
                conn.execute(
                    """
                    UPDATE episodes
                    SET entity = ?, ended_at = ?, summary = ?, open_loops = ?, topics = ?,
                        turn_count = ?, embedding = NULL, embed_model = ''
                    WHERE id = ?
                    """,
                    (ent, end_ts, clean_sum, open_loops[:400], topics[:240], int(turn_count), eid),
                )
            else:
                cur = conn.execute(
                    """
                    INSERT INTO episodes(session_id, entity, started_at, ended_at, summary, open_loops, topics, turn_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_sid, ent, start_ts, end_ts, clean_sum, open_loops[:400], topics[:240], int(turn_count)),
                )
                eid = int(cur.lastrowid)
            _sync_episode_fts(conn, eid, clean_sum, open_loops, topics)
            conn.commit()
        finally:
            conn.close()

    if get_embedder().status().get("enabled"):
        _async_embed_episode(db_path, eid, f"{clean_sum} {open_loops} {topics}".strip())

    return {"ok": True, "id": eid, "session_id": clean_sid, "entity": ent}


def delete_episode(episode_id: int, *, path: Path | None = None) -> dict[str, Any]:
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    now = _utc_now_iso()
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            row = conn.execute(
                "SELECT id, session_id FROM episodes WHERE id = ? AND deleted_at IS NULL",
                (int(episode_id),),
            ).fetchone()
            if row is None:
                return {"ok": True, "removed": False}
            sid = str(row["session_id"])
            _DELETED_SESSION_IDS.add(sid)
            buf = _SESSION_BUFFERS.pop(sid, None)
            if buf and buf.get("timer") is not None:
                buf["timer"].cancel()
            conn.execute("UPDATE episodes SET deleted_at = ? WHERE id = ?", (now, int(episode_id)))
            _sync_episode_fts(conn, int(episode_id), None, None, None)
            conn.commit()
            return {"ok": True, "removed": True, "id": int(episode_id), "session_id": sid}
        finally:
            conn.close()


def get_memory_settings(*, path: Path | None = None) -> dict[str, Any]:
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            rows = {str(r["key"]): str(r["value"]) for r in conn.execute("SELECT key, value FROM meta").fetchall()}
        finally:
            conn.close()
        sid = _ACTIVE_SESSION_ID or _mint_session_id_unlocked(_ACTIVE_ENTITY)
        priv = sid in _PRIVATE_SESSIONS
    auto_env = os.environ.get("HALOLIVE_AUTO_MEMORY", "1").strip() != "0"
    auto_db = rows.get("auto_memory_enabled")
    auto_enabled = auto_env if auto_db is None else (auto_db != "0")
    try:
        retention_days = int(rows.get("retention_days") or "0")
    except ValueError:
        retention_days = 0
    return {
        "auto_memory_enabled": auto_enabled,
        "session_private": priv,
        "session_id": sid,
        "retention_days": retention_days,
        "max_facts": _MAX_FACTS,
    }


def update_memory_settings(
    *,
    auto_memory_enabled: bool | None = None,
    session_private: bool | None = None,
    retention_days: int | None = None,
    session_id: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    global _ACTIVE_SESSION_ID
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            if auto_memory_enabled is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('auto_memory_enabled', ?)",
                    ("1" if auto_memory_enabled else "0",),
                )
            if retention_days is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('retention_days', ?)",
                    (str(max(0, int(retention_days))),),
                )
            conn.commit()
        finally:
            conn.close()
        if auto_memory_enabled is False:
            for buf in _SESSION_BUFFERS.values():
                tmr = buf.get("timer")
                if tmr is not None:
                    tmr.cancel()
            _SESSION_BUFFERS.clear()
        if session_id:
            sid = str(session_id).strip()
        else:
            if not _ACTIVE_SESSION_ID:
                _ACTIVE_SESSION_ID = _mint_session_id_unlocked(_ACTIVE_ENTITY)
            sid = _ACTIVE_SESSION_ID
        if session_private is True:
            _PRIVATE_SESSIONS.add(sid)
            _SESSION_PRIVACY_GEN[sid] = _SESSION_PRIVACY_GEN.get(sid, 0) + 1
            buf = _SESSION_BUFFERS.pop(sid, None)
            if buf and buf.get("timer") is not None:
                buf["timer"].cancel()
        elif session_private is False:
            _PRIVATE_SESSIONS.discard(sid)
            _SESSION_PRIVACY_GEN[sid] = _SESSION_PRIVACY_GEN.get(sid, 0) + 1
    return get_memory_settings(path=path)


def is_session_private(session_id: str | None = None) -> bool:
    with _MEM_LOCK:
        sid = (session_id or _ACTIVE_SESSION_ID or "").strip()
        return bool(sid and sid in _PRIVATE_SESSIONS)


def set_session_private(private: bool, *, session_id: str | None = None) -> dict[str, Any]:
    return update_memory_settings(session_private=bool(private), session_id=session_id)


def _fallback_episode_summary(turns: list[tuple[str, str]]) -> tuple[str, str, str]:
    users = [u.strip() for u, _ in turns if u.strip()]
    if len(users) <= 3:
        selected = users
        summary = "Discussed: " + "; ".join(u[:120] for u in selected)
    else:
        salient_re = re.compile(
            r"\b(?:bug|error|issue|fail|disappear|flicker|deadline|moved|remember|forget|ferry)\b",
            re.IGNORECASE,
        )
        picks: list[int] = [0, 1]
        mid_candidates = [i for i in range(2, len(users) - 1) if salient_re.search(users[i])]
        if not mid_candidates:
            mid_candidates = [len(users) // 2]
        elif len(mid_candidates) > 3:
            step = len(mid_candidates) / 3.0
            mid_candidates = [mid_candidates[int(k * step)] for k in range(3)]
        for idx in mid_candidates[:3]:
            if idx not in picks:
                picks.append(idx)
        if (len(users) - 1) not in picks:
            picks.append(len(users) - 1)
        selected = [users[i][:95] for i in picks]
        omitted = max(0, len(users) - len(selected))
        summary = "Discussed: " + "; ".join(selected)
        if omitted:
            summary += f" (+{omitted} more)"
    last_u = users[-1][:140] if users else ""
    open_loop = f"Last topic: {last_u}" if last_u else ""
    topics = ", ".join(sorted(set(re.findall(r"[A-Za-z][a-zA-Z0-9_-]{3,}", " ".join(users))))[:8])
    return summary[:600], open_loop[:240], topics[:180]


def summarize_session_now(
    *,
    session_id: str | None = None,
    entity: str | None = None,
    mind_url: str = "",
    model: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    """Summarize buffered conversation turns into an episodic memory entry."""
    global _ACTIVE_SESSION_ID
    explicit_sid = session_id is not None and bool(str(session_id).strip())
    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            auto_ok = _is_auto_memory_enabled_unlocked(conn)
        finally:
            conn.close()
        ent = _normalize_scope("avatar", entity) if entity else (_ACTIVE_ENTITY or "default")
        if explicit_sid:
            sid = str(session_id).strip()
        else:
            if not _ACTIVE_SESSION_ID:
                _ACTIVE_SESSION_ID = _mint_session_id_unlocked(ent)
            sid = _ACTIVE_SESSION_ID
        if not auto_ok:
            return {"ok": False, "reason": "auto_memory_disabled", "session_id": sid}
        if sid in _PRIVATE_SESSIONS:
            return {"ok": False, "reason": "session_private", "session_id": sid}
        if sid in _DELETED_SESSION_IDS:
            return {"ok": False, "reason": "episode_deleted", "session_id": sid}
        priv_gen = _SESSION_PRIVACY_GEN.get(sid, 0)
        buf = _SESSION_BUFFERS.get(sid)
        if not buf or not buf.get("turns"):
            return {"ok": False, "reason": "no_buffered_turns", "session_id": sid}
        turns = list(buf["turns"])
        started_at = str(buf.get("started_at") or _utc_now_iso())

    url = (mind_url or os.environ.get("HALOLIVE_MIND_URL", "")).strip()
    mdl = (model or os.environ.get("HALOLIVE_MIND_MODEL", "")).strip() or "default"
    summary_text = ""
    open_loops = ""
    topics = ""
    summarizer = "fallback"

    if len(turns) >= 1:
        transcript = "\n".join(
            f"User: {u[:350]}\nAssistant: {a[:350]}" for u, a in turns[-12:]
        )
        prompt = (
            "Summarize this voice conversation in 1-2 crisp sentences for future continuity, "
            "noting any unfinished goal or open question.\n"
            "Return strict JSON: {\"summary\": \"...\", \"open_loops\": \"...\", \"topics\": \"tag1, tag2\"}.\n\n"
            f"{transcript}"
        )

        # Prefer XDNA2 NPU sidecar (qwen3.5:2b) so background summarization leaves iGPU at 0% contention.
        try:
            from halolive.engine.npu_sidecar import npu_chat, npu_status
            from halolive.mind.capabilities import load_capabilities

            npu_cfg = load_capabilities().get("npu") or {}
            if npu_cfg.get("enabled", True) and npu_cfg.get("memory_summaries", True) and npu_status().get("has_llm"):
                raw_npu = npu_chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=220,
                    temperature=0.1,
                    timeout_s=15.0,
                )
                if raw_npu:
                    m_npu = re.search(r"\{.*\}", raw_npu, re.DOTALL)
                    if m_npu:
                        parsed_npu = json.loads(m_npu.group(0))
                        summary_text = str(parsed_npu.get("summary") or "").strip()
                        open_loops = str(parsed_npu.get("open_loops") or "").strip()
                        topics = str(parsed_npu.get("topics") or "").strip()
                        if summary_text:
                            summarizer = "npu"
        except Exception:
            pass

        if not summary_text and url:
            endpoint = url.rstrip("/")
            if not endpoint.endswith("/chat/completions"):
                endpoint = f"{endpoint}/chat/completions"
            try:
                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(
                        {
                            "model": mdl,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.1,
                            "max_tokens": 220,
                            "stream": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                raw = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                m = re.search(r"\{.*\}", raw, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    summary_text = str(parsed.get("summary") or "").strip()
                    open_loops = str(parsed.get("open_loops") or "").strip()
                    topics = str(parsed.get("topics") or "").strip()
                    if summary_text:
                        summarizer = "mind"
            except Exception:
                pass

    if not summary_text:
        summary_text, open_loops, topics = _fallback_episode_summary(turns)
        summarizer = "fallback"

    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            auto_ok_now = _is_auto_memory_enabled_unlocked(conn)
        finally:
            conn.close()
        if (
            not auto_ok_now
            or sid in _PRIVATE_SESSIONS
            or _SESSION_PRIVACY_GEN.get(sid, 0) != priv_gen
            or sid in _DELETED_SESSION_IDS
        ):
            return {"ok": False, "reason": "session_private_or_disabled", "session_id": sid}

    saved = save_episode(
        session_id=sid,
        entity=ent,
        summary=summary_text,
        open_loops=open_loops,
        topics=topics,
        started_at=started_at,
        ended_at=_utc_now_iso(),
        turn_count=len(turns),
        path=path,
    )
    if saved.get("ok"):
        saved["summarizer"] = summarizer
        if not explicit_sid:
            with _MEM_LOCK:
                buf_cur = _SESSION_BUFFERS.pop(sid, None)
                if buf_cur and buf_cur.get("timer") is not None:
                    buf_cur["timer"].cancel()
                if _ACTIVE_SESSION_ID == sid:
                    _ACTIVE_SESSION_ID = _mint_session_id_unlocked(ent)
    return saved


def record_conversation_turn(
    user_text: str,
    assistant_text: str,
    *,
    session_id: str | None = None,
    entity: str | None = None,
    no_memory: bool = False,
    path: Path | None = None,
) -> None:
    """Buffer a completed turn and schedule non-blocking episodic summarization after idle."""
    global _ACTIVE_SESSION_ID
    u = str(user_text or "").strip()
    a = str(assistant_text or "").strip()
    if no_memory or not u:
        return
    if _PRIVACY_TURN_RE.search(u):
        set_session_private(True, session_id=session_id)
        return

    db_path, _mirror, import_json = _resolve_db_and_mirror(path)
    with _MEM_LOCK:
        conn = _open_db(db_path)
        try:
            _import_json_if_needed(conn, import_json)
            if not _is_auto_memory_enabled_unlocked(conn):
                return
        finally:
            conn.close()
        ent = _normalize_scope("avatar", entity) if entity else (_ACTIVE_ENTITY or "default")
        if session_id and str(session_id).strip():
            sid = str(session_id).strip()
        else:
            if not _ACTIVE_SESSION_ID:
                _ACTIVE_SESSION_ID = _mint_session_id_unlocked(ent)
            sid = _ACTIVE_SESSION_ID
        if sid in _PRIVATE_SESSIONS or sid in _DELETED_SESSION_IDS:
            return
        buf = _SESSION_BUFFERS.setdefault(
            sid,
            {
                "entity": ent,
                "started_at": _utc_now_iso(),
                "turns": [],
                "timer": None,
            },
        )
        buf["turns"].append((u, a))
        if len(buf["turns"]) > 30:
            buf["turns"] = buf["turns"][-30:]
        old_timer = buf.get("timer")
        if old_timer is not None:
            old_timer.cancel()

        idle_s = float(os.environ.get("HALOLIVE_EPISODE_IDLE_S", "45.0") or "45.0")
        if len(buf["turns"]) >= 2 and idle_s > 0.0:
            timer = threading.Timer(
                idle_s,
                lambda: summarize_session_now(session_id=sid, entity=ent),
            )
            timer.daemon = True
            buf["timer"] = timer
            timer.start()


def load_context_block(
    *,
    memory_path: Path | None = None,
    persona_path: Path | None = None,
    query: str = "",
    entity: str | None = None,
    include_memory: bool = True,
) -> str:
    """Format profile, active persona, mood, relevant+recent facts, and past conversations."""
    with _MEM_LOCK:
        override_persona = _ACTIVE_PERSONA_PATH
        active_mood = _ACTIVE_MOOD
        ent = (entity or _ACTIVE_ENTITY or "default").strip().lower()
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

    if not include_memory:
        return "\n\n".join(parts)

    # Combine query-relevant facts/episodes with recent facts/episodes.
    recent_res = search_memory("", entity=ent, top_k=40, path=memory_path)
    selected_items: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    if query:
        rel_res = search_memory(query, entity=ent, top_k=8, path=memory_path)
        for item in rel_res["items"]:
            seen_ids.add(item["id"])
            selected_items.append(item)
    for item in recent_res["items"]:
        if item["id"] not in seen_ids and len(selected_items) < 40:
            seen_ids.add(item["id"])
            selected_items.append(item)

    if selected_items:
        lines = [f"- {it['key']}: {it['value']} ({it['scope']}, {it['age']})" for it in selected_items]
        parts.append("Saved facts:\n" + "\n".join(lines))

    selected_eps: list[dict[str, Any]] = []
    seen_ep_ids: set[int] = set()
    if query:
        for ep in search_memory(query, entity=ent, top_k=4, path=memory_path)["episodes"]:
            seen_ep_ids.add(ep["id"])
            selected_eps.append(ep)
    for ep in recent_res["episodes"][:3]:
        if ep["id"] not in seen_ep_ids and len(selected_eps) < 4:
            seen_ep_ids.add(ep["id"])
            selected_eps.append(ep)

    if selected_eps:
        ep_lines = []
        has_open_loop = False
        for ep in selected_eps:
            line = f"- [{ep['started_at'][:10]} · {ep['age']}] {ep['summary']}"
            if ep.get("open_loops"):
                has_open_loop = True
                line += f" Open loop: {ep['open_loops']}"
            ep_lines.append(line)
        parts.append("Past conversations:\n" + "\n".join(ep_lines))
        if has_open_loop and not is_session_private():
            parts.append(
                "Continuity note: On a casual greeting or check-in, you may naturally ask one brief follow-up about an open loop above; skip it if the user asks a specific unrelated question."
            )

    return "\n\n".join(parts)


_AUTO_MEM_EXCLUDE_RE = re.compile(
    r"\b(?:test|fictional|imaginary|pretend|hypothetically|benchmark|example|for a game|story)\b",
    re.IGNORECASE,
)
_NEGATION_EXCLUDE_RE = re.compile(
    r"\b(?:forget|don't remember|do not remember|don't save|do not save|"
    r"stop remembering|don't keep|do not keep|erase|delete|remove that|"
    r"off the record)\b",
    re.IGNORECASE,
)
_PRIVACY_TURN_RE = re.compile(
    r"\b(?:don't remember this conversation|do not remember this conversation|off the record|don't record this)\b",
    re.IGNORECASE,
)
_NAME_RE = re.compile(r"(?i:\bmy name is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b")
_LIVE_RE = re.compile(r"\bi live in ([A-Za-z0-9 ,.-]{2,50}?)(?:[.!;\n]|$)", re.IGNORECASE)
_FAV_RE = re.compile(
    r"\bmy favorite ([a-z][a-z0-9 -]{1,28}) is ([^.!?\n]{2,60}?)(?:[.!;\n]|$)", re.IGNORECASE
)
_REL_RE = re.compile(
    r"(?i:\bmy\s+(dog|cat|pet|wife|husband|partner)(?:'s name)?\s+is(?:\s+(?:named|called))?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)
_PREF_RE = re.compile(r"\bi prefer ([^.!?\n]{3,80}?)(?:[.!;\n]|$)", re.IGNORECASE)

_PREF_STOPWORDS = {"to", "the", "a", "an", "that", "this", "for", "with", "in", "on", "my", "more", "less"}


def _preference_key(val: str) -> str:
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", val)]
    sig = [w for w in words if w not in _PREF_STOPWORDS][:3] or words[:3]
    slug = "_".join(sig)[:48].strip("_")
    return f"preference_{slug}" if slug else "user_preference"


def extract_durable_facts_from_turn(user_text: str) -> list[tuple[str, str]]:
    """Conservatively extract durable personal user facts from a single user message."""
    raw = (user_text or "").strip()
    if not raw or len(raw) > 500:
        return []
    if _AUTO_MEM_EXCLUDE_RE.search(raw) or _NEGATION_EXCLUDE_RE.search(raw) or _PRIVACY_TURN_RE.search(raw):
        return []

    found: list[tuple[str, str]] = []
    # Scan declarative segments only (ignore pure questions or forget/negation commands).
    for segment in re.split(r"(?<=[.!?])\s+|\n+", raw):
        seg = segment.strip()
        if not seg or seg.endswith("?") or _NEGATION_EXCLUDE_RE.search(seg):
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
            found.append((f"{m_rel.group(1).lower()}_name", m_rel.group(2).strip()))
        m_pref = _PREF_RE.search(seg)
        if m_pref:
            pref_val = m_pref.group(1).strip(" ,.")
            found.append((_preference_key(pref_val), pref_val))
    return found


def maybe_auto_remember_turn(
    user_text: str, *, path: Path | None = None, session_id: str = ""
) -> list[tuple[str, str]]:
    """Persist conservatively extracted durable facts unless auto-memory or privacy disables it."""
    if os.environ.get("HALOLIVE_AUTO_MEMORY", "1").strip() == "0":
        return []
    settings = get_memory_settings(path=path)
    if not settings.get("auto_memory_enabled", True) or is_session_private(session_id or None):
        return []
    facts = extract_durable_facts_from_turn(user_text)
    for k, v in facts:
        remember_fact(k, v, session_id=session_id, path=path)
    return facts
