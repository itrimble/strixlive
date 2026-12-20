# SPDX-License-Identifier: Apache-2.0
"""Read-only project workspace listing and search."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from halolive.mind.projects_index import search_fts

_DENY_DIR_NAMES = {"node_modules", "__pycache__", "weights", "venv", "tf457"}
_DENY_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".crt", ".der", ".token")
_DENY_SUBSTRINGS = ("secret", "credential", "password", "id_rsa", "id_ed25519", "apikey", "api_key", "auth_token")


def projects_root() -> Path:
    raw = os.environ.get("HALOLIVE_PROJECTS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    nas_projects = Path("/mnt/nas/projects")
    if nas_projects.is_dir():
        return nas_projects
    return Path.home() / "projects"


def _is_denied_path(rel_parts: tuple[str, ...]) -> bool:
    for idx, part in enumerate(rel_parts):
        low = part.lower()
        if not part:
            continue
        if part.startswith("."):
            return True
        if low in _DENY_DIR_NAMES:
            return True
        if "tax" in low:
            return True
        if low.endswith(_DENY_SUFFIXES):
            return True
        if any(sub in low for sub in _DENY_SUBSTRINGS):
            return True
        if idx == len(rel_parts) - 1 and low in ("env", ".env", "secrets.json", "credentials.json"):
            return True
    return False


def _safe_resolve(rel_path: str = "", *, root: Path | None = None) -> tuple[Path, Path]:
    base = (root or projects_root()).resolve()
    clean = str(rel_path or "").strip().lstrip("/")
    target = (base / clean).resolve() if clean else base
    if not target.is_relative_to(base):
        raise PermissionError("Access denied: path escapes projects root")
    if target != base:
        rel_parts = target.relative_to(base).parts
        if _is_denied_path(rel_parts):
            raise PermissionError("Access denied: protected or hidden path")
    return base, target


def list_projects(subdir: str = "", limit: int = 40, *, root: Path | None = None) -> dict[str, Any]:
    """List non-hidden directories and files in the read-only projects directory."""
    try:
        base, target = _safe_resolve(subdir, root=root)
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_dir():
        return {"ok": False, "error": f"Not a directory: {subdir or '.'}"}

    cap = max(1, min(80, int(limit or 40)))
    entries: list[dict[str, str]] = []
    try:
        children = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError as exc:
        return {"ok": False, "error": str(exc)}

    for child in children:
        try:
            resolved_child = child.resolve()
            if not resolved_child.is_relative_to(base):
                continue
            rel = resolved_child.relative_to(base)
            if _is_denied_path(rel.parts):
                continue
            kind = "dir" if resolved_child.is_dir() else "file"
            entries.append({"name": child.name, "path": str(rel), "kind": kind})
        except OSError:
            continue
        if len(entries) >= cap:
            break

    return {"ok": True, "root": str(base), "subdir": subdir or ".", "count": len(entries), "entries": entries}


def _python_search_projects(
    base: Path, target: Path, query: str, max_hits: int
) -> list[dict[str, Any]]:
    needle = query.lower()
    hits: list[dict[str, Any]] = []
    for cur_root, dirs, files in os.walk(target, followlinks=False):
        cur_path = Path(cur_root)
        # Prune denied subdirectories in place.
        kept_dirs: list[str] = []
        for d in dirs:
            cand = cur_path / d
            try:
                rel_d = cand.relative_to(base).parts
            except ValueError:
                continue
            if not _is_denied_path(rel_d):
                kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in files:
            fpath = cur_path / fname
            try:
                resolved = fpath.resolve()
                if not resolved.is_relative_to(base):
                    continue
                rel = resolved.relative_to(base)
                if _is_denied_path(rel.parts):
                    continue
                if resolved.stat().st_size > 256_000:
                    continue
                raw = resolved.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue

            per_file = 0
            for lineno, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    hits.append({"path": str(rel), "line": lineno, "text": line.strip()[:160]})
                    per_file += 1
                    if len(hits) >= max_hits:
                        return hits
                    if per_file >= 3:
                        break
    return hits


def _rg_common_flags(max_depth: int) -> list[str]:
    return [
        "--no-heading",
        "--line-number",
        "--ignore-case",
        "--fixed-strings",
        "--max-count",
        "3",
        "--max-depth",
        str(max_depth),
        "--max-filesize",
        "128K",
        "--glob",
        "!**/.*/**",
        "--glob",
        "!**/.*",
        "--glob",
        "!**/node_modules/**",
        "--glob",
        "!**/__pycache__/**",
        "--glob",
        "!**/weights/**",
        "--glob",
        "!**/venv/**",
        "--glob",
        "!**/third_party/**",
        "--glob",
        "!**/build/**",
        "--glob",
        "!**/dist/**",
        "--glob",
        "!**/target/**",
        "--glob",
        "!**/DerivedData/**",
        "--glob",
        "!**/*tax*/**",
        "--glob",
        "!**/*tax*",
        "--glob",
        "!**/*secret*",
        "--glob",
        "!**/*credential*",
        "--glob",
        "!**/*password*",
        "--glob",
        "!*.pem",
        "--glob",
        "!*.key",
    ]


def _run_rg_targets(
    rg_bin: str,
    base: Path,
    clean_q: str,
    targets: list[str],
    cap: int,
    *,
    max_depth: int,
    extra_flags: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not targets:
        return []
    cmd = [rg_bin, *_rg_common_flags(max_depth), *(extra_flags or []), clean_q, *targets]
    hits: list[dict[str, Any]] = []
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.5, check=False)
    for line in proc.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        try:
            resolved = Path(parts[0]).resolve()
            if not resolved.is_relative_to(base):
                continue
            rel = resolved.relative_to(base)
            if _is_denied_path(rel.parts):
                continue
        except OSError:
            continue
        hits.append(
            {
                "path": str(rel),
                "line": int(parts[1]) if parts[1].isdigit() else 0,
                "text": parts[2].strip()[:160],
            }
        )
        if len(hits) >= cap:
            break
    return hits


def search_projects(
    query: str,
    project: str = "",
    max_hits: int = 15,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Search text inside allowed project files (read-only)."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    try:
        base, target = _safe_resolve(project, root=root)
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.exists():
        return {"ok": False, "error": f"Project path not found: {project}"}

    cap = max(1, min(25, int(max_hits or 15)))
    if root is None:
        fts_hits = search_fts(clean_q, project=project, max_hits=cap)
        if fts_hits is not None and (fts_hits or not project.strip()):
            return {
                "ok": True,
                "source": "fts5",
                "query": clean_q,
                "project": project or ".",
                "count": len(fts_hits),
                "hits": fts_hits,
            }

    rg_bin = shutil.which("rg")
    hits: list[dict[str, Any]] = []
    if rg_bin:
        try:
            if project.strip():
                hits = _run_rg_targets(rg_bin, base, clean_q, [str(target)], cap, max_depth=4)
            else:
                # Root search fast path (avoids deep SMB crawl across 300+ folders):
                # 1) top-level files (e.g. PROJECTS.md), 2) name-matched project dirs, 3) top-level docs.
                needle_tokens = [tok for tok in re.split(r"[^a-z0-9]+", clean_q.lower()) if len(tok) >= 3]
                top_files: list[str] = []
                matched_dirs: list[str] = []
                for child in sorted(base.iterdir(), key=lambda p: p.name.lower()):
                    try:
                        resolved_c = child.resolve()
                        if not resolved_c.is_relative_to(base):
                            continue
                        rel = resolved_c.relative_to(base)
                        if _is_denied_path(rel.parts):
                            continue
                        if resolved_c.is_file() and resolved_c.stat().st_size <= 128_000:
                            top_files.append(str(resolved_c))
                        elif resolved_c.is_dir():
                            cname = resolved_c.name.lower()
                            if needle_tokens and any(tok in cname for tok in needle_tokens):
                                matched_dirs.append(str(resolved_c))
                    except OSError:
                        continue
                hits.extend(_run_rg_targets(rg_bin, base, clean_q, top_files, cap, max_depth=1))
                if len(hits) < cap and matched_dirs:
                    hits.extend(
                        _run_rg_targets(rg_bin, base, clean_q, matched_dirs[:8], cap - len(hits), max_depth=2)
                    )
                if not hits:
                    # Search top-level markdown docs (depth=2 across all allowed project folders) as fallback
                    hits.extend(
                        _run_rg_targets(
                            rg_bin,
                            base,
                            clean_q,
                            [str(base)],
                            cap,
                            max_depth=2,
                            extra_flags=["--glob", "*.md", "--glob", "*.txt"],
                        )
                    )
        except subprocess.TimeoutExpired:
            if not hits:
                return {"ok": False, "error": "project search timed out"}
        except OSError:
            hits = _python_search_projects(base, target, clean_q, cap)
    else:
        hits = _python_search_projects(base, target, clean_q, cap)

    def _doc_priority(hit: dict[str, Any]) -> tuple[int, str]:
        p = str(hit.get("path") or "").lower()
        name = Path(p).name
        if name in ("readme.md", "projects.md"):
            return (0, p)
        if name == "port_plan.md":
            return (1, p)
        if name == "research.md":
            return (3, p)
        return (2, p)

    hits.sort(key=_doc_priority)

    total_chars = 0
    trimmed: list[dict[str, Any]] = []
    for h in hits:
        entry_len = len(h["path"]) + len(h["text"]) + 16
        if total_chars + entry_len > 3500 and trimmed:
            break
        trimmed.append(h)
        total_chars += entry_len

    return {"ok": True, "query": clean_q, "project": project or ".", "count": len(trimmed), "hits": trimmed}


def read_project_file(
    path: str,
    start_line: int = 1,
    max_lines: int = 80,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Read a slice of lines from a non-sensitive text file inside the projects root."""
    clean_p = str(path or "").strip()
    if not clean_p:
        return {"ok": False, "error": "path is required"}
    try:
        base, target = _safe_resolve(clean_p, root=root)
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_file():
        return {"ok": False, "error": f"File not found: {clean_p}"}

    try:
        raw = target.read_bytes()
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    if b"\x00" in raw[:2048]:
        return {"ok": False, "error": "Binary file cannot be read as text"}

    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    start = max(1, int(start_line or 1))
    count = max(1, min(120, int(max_lines or 80)))
    sliced = lines[start - 1 : start - 1 + count]
    body = "\n".join(sliced)
    if len(body) > 6000:
        body = body[:6000] + "\n...[truncated]"
    return {
        "ok": True,
        "path": str(target.relative_to(base)),
        "start_line": start,
        "end_line": start + len(sliced) - 1 if sliced else start - 1,
        "total_lines": len(lines),
        "content": body,
    }


