# SPDX-License-Identifier: Apache-2.0
"""SQLite FTS5 full-text pre-index for fast (<15 ms) read-only project lookups."""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_INDEX_LOCK = threading.Lock()
_BG_STARTED = False
_INDEX_EXTS = (".md", ".txt", ".rst", ".toml", ".yaml", ".yml")
_ROOT_EXTRA_EXTS = (".json",)
_DENY_DIRS = {
    "node_modules",
    "__pycache__",
    "weights",
    "venv",
    "tf457",
    "third_party",
    "build",
    "dist",
    "target",
    "deriveddata",
}
_DENY_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".crt", ".der", ".token")
_DENY_SUBSTRINGS = (
    "secret",
    "credential",
    "password",
    "id_rsa",
    "id_ed25519",
    "apikey",
    "api_key",
    "auth_token",
    "tax",
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def default_index_path() -> Path:
    raw = os.environ.get("HALOLIVE_PROJECTS_INDEX_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "halolive-sparklive" / "projects_fts.sqlite"


def _default_projects_root() -> Path:
    raw = os.environ.get("HALOLIVE_PROJECTS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    nas = Path("/mnt/nas/projects")
    if nas.is_dir():
        return nas
    return Path.home() / "projects"


def _is_denied(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        low = part.lower()
        if part.startswith("."):
            return True
        if low in _DENY_DIRS:
            return True
        if any(tok in low for tok in _DENY_SUBSTRINGS):
            return True
    if rel_parts:
        last_low = rel_parts[-1].lower()
        if last_low.endswith(_DENY_SUFFIXES):
            return True
    return False


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS files ("
        "path TEXT PRIMARY KEY, "
        "project TEXT NOT NULL, "
        "mtime REAL NOT NULL, "
        "size INTEGER NOT NULL)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5("
        "path, project, content, tokenize='porter unicode61')"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS shared_files ("
        "key TEXT PRIMARY KEY, "
        "folder_id TEXT NOT NULL, "
        "path TEXT NOT NULL, "
        "mtime REAL NOT NULL, "
        "size INTEGER NOT NULL)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS shared_docs USING fts5("
        "key, folder_id, path, content, tokenize='porter unicode61')"
    )
    return conn


def build_or_refresh_index(
    root: Path | None = None,
    db_path: Path | None = None,
    *,
    max_depth: int = 3,
    max_file_bytes: int = 128_000,
    max_files: int = 12_000,
    max_files_per_project: int = 30,
) -> dict[str, Any]:
    """Incrementally index non-sensitive docs/configs inside projects root into SQLite FTS5."""
    base = (root or _default_projects_root()).expanduser()
    if not base.is_dir():
        return {"ok": False, "error": f"projects root not found: {base}", "indexed": 0}
    base = base.resolve()
    target_db = db_path or default_index_path()

    t0 = time.monotonic()
    seen: dict[str, tuple[str, float, int, Path]] = {}
    per_proj_counts: dict[str, int] = {}
    for cur_root, dirs, files in os.walk(base, followlinks=False):
        cur_path = Path(cur_root)
        try:
            rel_dir = cur_path.relative_to(base).parts
        except ValueError:
            dirs[:] = []
            continue
        proj = rel_dir[0] if rel_dir else "."
        if proj != "." and per_proj_counts.get(proj, 0) >= max_files_per_project:
            dirs[:] = []
            continue
        if len(rel_dir) >= max_depth:
            dirs[:] = []
        else:
            kept: list[str] = []
            for d in sorted(dirs):
                if _is_denied((*rel_dir, d)):
                    continue
                kept.append(d)
            dirs[:] = kept

        for fname in sorted(files):
            if len(seen) >= max_files:
                break
            if proj != "." and per_proj_counts.get(proj, 0) >= max_files_per_project:
                break
            rel_parts = (*rel_dir, fname)
            if _is_denied(rel_parts):
                continue
            low_name = fname.lower()
            allowed_ext = low_name.endswith(_INDEX_EXTS) or (
                len(rel_parts) <= 2 and low_name.endswith(_ROOT_EXTRA_EXTS)
            )
            if not allowed_ext:
                continue
            fpath = cur_path / fname
            try:
                resolved = fpath.resolve()
                if not resolved.is_relative_to(base):
                    continue
                st = resolved.stat()
                if st.st_size <= 0 or st.st_size > max_file_bytes:
                    continue
            except OSError:
                continue
            rel_str = "/".join(rel_parts)
            seen[rel_str] = (proj, float(st.st_mtime), int(st.st_size), resolved)
            per_proj_counts[proj] = per_proj_counts.get(proj, 0) + 1
        if len(seen) >= max_files:
            break

    added = 0
    updated = 0
    removed = 0
    with _INDEX_LOCK:
        conn = _connect(target_db)
        try:
            existing = {
                row[0]: (float(row[1]), int(row[2]))
                for row in conn.execute("SELECT path, mtime, size FROM files")
            }
            gone = [p for p in existing if p not in seen]
            for p in gone:
                conn.execute("DELETE FROM files WHERE path = ?", (p,))
                conn.execute("DELETE FROM docs WHERE path = ?", (p,))
                removed += 1

            for rel_str, (proj, mtime, size, resolved) in seen.items():
                prev = existing.get(rel_str)
                if prev is not None and abs(prev[0] - mtime) < 1e-6 and prev[1] == size:
                    continue
                try:
                    raw = resolved.read_bytes()
                    if b"\x00" in raw[:2048]:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except OSError:
                    continue
                if prev is not None:
                    conn.execute("DELETE FROM docs WHERE path = ?", (rel_str,))
                    updated += 1
                else:
                    added += 1
                conn.execute(
                    "INSERT OR REPLACE INTO files(path, project, mtime, size) VALUES (?, ?, ?, ?)",
                    (rel_str, proj, mtime, size),
                )
                conn.execute(
                    "INSERT INTO docs(path, project, content) VALUES (?, ?, ?)",
                    (rel_str, proj, text),
                )
            conn.commit()
            total = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        finally:
            conn.close()

    return {
        "ok": True,
        "db": str(target_db),
        "total": total,
        "added": added,
        "updated": updated,
        "removed": removed,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
    }


def index_ready(db_path: Path | None = None) -> bool:
    target = db_path or default_index_path()
    if not target.is_file():
        return False
    try:
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=1.0)
        try:
            row = conn.execute("SELECT COUNT(*) FROM files").fetchone()
            return bool(row and int(row[0]) > 0)
        finally:
            conn.close()
    except Exception:
        return False


def _fts_query_variants(clean_q: str) -> list[str]:
    tokens = _TOKEN_RE.findall(clean_q)
    if not tokens:
        return []
    quoted = [f'"{tok}"' for tok in tokens[:8]]
    if len(quoted) == 1:
        return [quoted[0]]
    return [" AND ".join(quoted), " OR ".join(quoted)]


def search_fts(
    query: str,
    project: str = "",
    max_hits: int = 15,
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]] | None:
    """Query pre-built FTS5 index; returns None if index is absent/empty."""
    target = db_path or default_index_path()
    if not target.is_file():
        return None
    variants = _fts_query_variants(query)
    if not variants:
        return None

    cap = max(1, min(25, int(max_hits or 15)))
    clean_proj = (project or "").strip().strip("/")
    try:
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=2.0)
        try:
            has_rows = conn.execute("SELECT 1 FROM files LIMIT 1").fetchone()
            if not has_rows:
                return None
            rows: list[Any] = []
            order_expr = (
                "bm25(docs) + CASE "
                "WHEN lower(path) LIKE '%/readme.md' OR lower(path) = 'readme.md' OR lower(path) = 'projects.md' THEN -6.0 "
                "WHEN lower(path) LIKE '%/port_plan.md' THEN -2.0 "
                "WHEN lower(path) LIKE '%/research.md' THEN 3.0 "
                "ELSE 0.0 END"
            )
            for fts_q in variants:
                if clean_proj:
                    sql = (
                        "SELECT path, snippet(docs, 2, '', '', ' ... ', 20) "
                        "FROM docs WHERE docs MATCH ? AND (project = ? OR path LIKE ?) "
                        f"ORDER BY {order_expr} LIMIT ?"
                    )
                    rows = conn.execute(sql, (fts_q, clean_proj, f"{clean_proj}/%", cap)).fetchall()
                else:
                    sql = (
                        "SELECT path, snippet(docs, 2, '', '', ' ... ', 20) "
                        f"FROM docs WHERE docs MATCH ? ORDER BY {order_expr} LIMIT ?"
                    )
                    rows = conn.execute(sql, (fts_q, cap)).fetchall()
                if rows:
                    break
        finally:
            conn.close()
    except Exception:
        return None

    return [
        {
            "path": str(path),
            "line": 0,
            "text": re.sub(r"\s+", " ", str(snip or "")).strip()[:160],
        }
        for path, snip in rows
    ]


def build_shared_folder_index(
    folders: list[dict[str, Any]],
    db_path: Path | None = None,
    *,
    max_depth: int = 4,
    max_file_bytes: int = 128_000,
    max_files_per_folder: int = 600,
) -> dict[str, Any]:
    """Incrementally index user-shared folders with mode=='index' into shared_docs FTS5."""
    target_db = db_path or default_index_path()
    t0 = time.monotonic()
    seen: dict[str, tuple[str, str, float, int, Path]] = {}
    for item in folders:
        if not isinstance(item, dict) or str(item.get("mode") or "") != "index":
            continue
        fid = str(item.get("id") or "").strip()
        raw_p = str(item.get("path") or "").strip()
        if not fid or not raw_p:
            continue
        base = Path(raw_p).expanduser()
        if not base.is_dir():
            continue
        base = base.resolve()
        count_here = 0
        for cur_root, dirs, files in os.walk(base, followlinks=False):
            cur_path = Path(cur_root)
            try:
                rel_dir = cur_path.relative_to(base).parts
            except ValueError:
                dirs[:] = []
                continue
            if len(rel_dir) >= max_depth:
                dirs[:] = []
            else:
                dirs[:] = sorted(d for d in dirs if not _is_denied((*rel_dir, d)))
            for fname in sorted(files):
                low = fname.lower()
                if not low.endswith((*_INDEX_EXTS, ".json", ".py", ".sh")):
                    continue
                rel_parts = (*rel_dir, fname)
                if _is_denied(rel_parts):
                    continue
                fp = cur_path / fname
                try:
                    if fp.is_symlink():
                        continue
                    resolved = fp.resolve()
                    if not resolved.is_relative_to(base):
                        continue
                    st = resolved.stat()
                except OSError:
                    continue
                if st.st_size <= 0 or st.st_size > max_file_bytes:
                    continue
                rel_str = "/".join(rel_parts)
                key = f"{fid}::{rel_str}"
                seen[key] = (fid, rel_str, float(st.st_mtime), int(st.st_size), resolved)
                count_here += 1
                if count_here >= max_files_per_folder:
                    dirs[:] = []
                    break

    with _INDEX_LOCK:
        conn = _connect(target_db)
        try:
            existing = {
                row[0]: (float(row[1]), int(row[2]))
                for row in conn.execute("SELECT key, mtime, size FROM shared_files")
            }
            for k in [key for key in existing if key not in seen]:
                conn.execute("DELETE FROM shared_files WHERE key = ?", (k,))
                conn.execute("DELETE FROM shared_docs WHERE key = ?", (k,))
            added = 0
            for key, (fid, rel_str, mtime, size, resolved) in seen.items():
                prev = existing.get(key)
                if prev is not None and abs(prev[0] - mtime) < 1e-6 and prev[1] == size:
                    continue
                try:
                    raw = resolved.read_bytes()
                    if b"\x00" in raw[:2048]:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except OSError:
                    continue
                if prev is not None:
                    conn.execute("DELETE FROM shared_docs WHERE key = ?", (key,))
                else:
                    added += 1
                conn.execute(
                    "INSERT OR REPLACE INTO shared_files(key, folder_id, path, mtime, size) VALUES (?, ?, ?, ?, ?)",
                    (key, fid, rel_str, mtime, size),
                )
                conn.execute(
                    "INSERT INTO shared_docs(key, folder_id, path, content) VALUES (?, ?, ?, ?)",
                    (key, fid, rel_str, text),
                )
            conn.commit()
            total = int(conn.execute("SELECT COUNT(*) FROM shared_files").fetchone()[0])
        finally:
            conn.close()
    return {"ok": True, "db": str(target_db), "total": total, "added": added, "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1)}


def search_shared_fts(
    query: str,
    folder_id: str = "",
    max_hits: int = 10,
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query indexed shared_docs table across user-shared folders."""
    target = db_path or default_index_path()
    if not target.is_file():
        return []
    variants = _fts_query_variants(query)
    if not variants:
        return []
    cap = max(1, min(20, int(max_hits or 10)))
    clean_fid = str(folder_id or "").strip()
    try:
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=2.0)
        try:
            has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='shared_docs'").fetchone()
            if not has_table:
                return []
            rows: list[Any] = []
            for fts_q in variants:
                if clean_fid:
                    rows = conn.execute(
                        "SELECT folder_id, path, snippet(shared_docs, 3, '', '', ' ... ', 20) "
                        "FROM shared_docs WHERE shared_docs MATCH ? AND folder_id = ? ORDER BY bm25(shared_docs) LIMIT ?",
                        (fts_q, clean_fid, cap),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT folder_id, path, snippet(shared_docs, 3, '', '', ' ... ', 20) "
                        "FROM shared_docs WHERE shared_docs MATCH ? ORDER BY bm25(shared_docs) LIMIT ?",
                        (fts_q, cap),
                    ).fetchall()
                if rows:
                    break
        finally:
            conn.close()
    except Exception:
        return []
    return [
        {
            "folder_id": str(fid),
            "path": str(path),
            "text": re.sub(r"\s+", " ", str(snip or "")).strip()[:200],
        }
        for fid, path, snip in rows
    ]


def start_background_index_refresh() -> None:
    """Warm up/refresh the SQLite FTS5 project index in a background daemon thread once."""
    global _BG_STARTED
    with _INDEX_LOCK:
        if _BG_STARTED:
            return
        _BG_STARTED = True

    def _worker() -> None:
        try:
            build_or_refresh_index()
        except Exception:
            pass

    threading.Thread(
        target=_worker,
        daemon=True,
        name="halolive-projects-fts",
    ).start()
