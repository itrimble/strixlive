# SPDX-License-Identifier: Apache-2.0
"""Native Notion REST API and Obsidian Markdown vault knowledge/memory hooks."""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

NOTION_API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2025-09-03"

_DENY_SEG_TOKENS = (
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
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")


def _notion_keyfile_path() -> Path:
    raw = os.environ.get("HALOLIVE_NOTION_KEY_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config" / "notion" / "api_key"


def _notion_token() -> str:
    from halolive.mind.connectors import resolve_api_key

    tok = resolve_api_key("NOTION_API_KEY", ("NOTION_TOKEN",))
    if tok:
        return tok
    kf = _notion_keyfile_path()
    if kf.is_file():
        try:
            return kf.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
    return ""


def get_notion_config() -> dict[str, Any]:
    from halolive.mind.connectors import load_connectors_store

    st = load_connectors_store().get("notion") or {}
    wp = str(st.get("write_policy") or "ask").strip().lower()
    if wp not in ("block", "ask", "allow"):
        wp = "ask"
    return {
        "default_page_id": str(st.get("default_page_id") or "").strip(),
        "write_policy": wp,
        "has_token": bool(_notion_token()),
    }


def _notion_request(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 6.0) -> dict[str, Any]:
    tok = _notion_token()
    if not tok:
        raise RuntimeError("Notion API token not configured")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{NOTION_API_BASE}{path}",
        data=data,
        method=method.upper(),
        headers={
            "Authorization": f"Bearer {tok}",
            "Notion-Version": NOTION_VERSION,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            err_body = json.loads(exc.read(1024).decode("utf-8", errors="replace"))
            msg = str(err_body.get("message") or err_body.get("code") or f"HTTP {exc.code}")
        except Exception:
            msg = f"HTTP {exc.code}"
        raise RuntimeError(f"Notion API error ({exc.code}): {msg}") from exc


def _rich_text_plain(items: Any) -> str:
    if not isinstance(items, list):
        return ""
    return "".join(str(x.get("plain_text") or (x.get("text") or {}).get("content") or "") for x in items if isinstance(x, dict))


def _notion_item_title(item: dict[str, Any]) -> str:
    if isinstance(item.get("title"), list):
        t = _rich_text_plain(item["title"]).strip()
        if t:
            return t
    props = item.get("properties")
    if isinstance(props, dict):
        for p in props.values():
            if isinstance(p, dict) and p.get("type") == "title":
                t = _rich_text_plain(p.get("title")).strip()
                if t:
                    return t
        for p in props.values():
            if isinstance(p, dict) and isinstance(p.get("title"), list):
                t = _rich_text_plain(p.get("title")).strip()
                if t:
                    return t
    return str(item.get("id") or "Untitled")


def _notion_enabled() -> bool:
    from halolive.mind.capabilities import load_capabilities

    kc = load_capabilities().get("knowledge_connectors") or {}
    return bool(kc.get("notion", True))


def notion_test_connection() -> dict[str, Any]:
    if not _notion_token():
        return {"ok": False, "error": "Notion integration token not configured"}
    try:
        me = _notion_request("GET", "/users/me", timeout=5.0)
        sr = _notion_request("POST", "/search", {"page_size": 3}, timeout=5.0)
        bot = me.get("bot") if isinstance(me.get("bot"), dict) else {}
        return {
            "ok": True,
            "user": str(me.get("name") or me.get("id") or "Notion Bot"),
            "workspace": str(bot.get("workspace_name") or ""),
            "sample_count": len(sr.get("results") or []),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def notion_search(query: str = "", limit: int = 8) -> dict[str, Any]:
    """Search Notion pages and databases accessible to the configured integration."""
    if not _notion_enabled():
        return {"ok": False, "error": "Notion connector is disabled in Connectors settings"}
    if not _notion_token():
        return {"ok": False, "error": "Notion integration token not configured"}
    cap = max(1, min(20, int(limit or 8)))
    payload: dict[str, Any] = {"page_size": cap}
    clean_q = str(query or "").strip()
    if clean_q:
        payload["query"] = clean_q
    try:
        data = _notion_request("POST", "/search", payload)
        items = []
        for raw in (data.get("results") or [])[:cap]:
            if not isinstance(raw, dict):
                continue
            items.append(
                {
                    "id": str(raw.get("id") or ""),
                    "object": str(raw.get("object") or "page"),
                    "title": _notion_item_title(raw),
                    "url": str(raw.get("url") or ""),
                    "last_edited_time": str(raw.get("last_edited_time") or ""),
                }
            )
        return {"ok": True, "query": clean_q, "count": len(items), "results": items}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _render_block_line(block: dict[str, Any]) -> str:
    btype = str(block.get("type") or "")
    inner = block.get(btype) if isinstance(block.get(btype), dict) else {}
    txt = _rich_text_plain(inner.get("rich_text"))
    if btype == "heading_1":
        return f"# {txt}"
    if btype == "heading_2":
        return f"## {txt}"
    if btype == "heading_3":
        return f"### {txt}"
    if btype == "bulleted_list_item":
        return f"- {txt}"
    if btype == "numbered_list_item":
        return f"1. {txt}"
    if btype == "to_do":
        mark = "x" if inner.get("checked") else " "
        return f"- [{mark}] {txt}"
    if btype in ("quote", "callout"):
        return f"> {txt}"
    if btype == "code":
        lang = str(inner.get("language") or "")
        return f"```{lang}\n{txt}\n```"
    if btype == "child_page":
        return f"[Child Page] {inner.get('title') or ''}"
    return txt


def notion_read_page(page_id: str) -> dict[str, Any]:
    """Read a Notion page's title and text blocks."""
    if not _notion_enabled():
        return {"ok": False, "error": "Notion connector is disabled in Connectors settings"}
    clean_id = re.sub(r"[^a-zA-Z0-9-]", "", str(page_id or "").strip())
    if not clean_id:
        return {"ok": False, "error": "page_id is required"}
    try:
        page = _notion_request("GET", f"/pages/{clean_id}")
        blocks = _notion_request("GET", f"/blocks/{clean_id}/children?page_size=60")
        lines = []
        for blk in blocks.get("results") or []:
            if isinstance(blk, dict):
                line = _render_block_line(blk).strip()
                if line:
                    lines.append(line)
        content = "\n".join(lines)[:8000]
        return {
            "ok": True,
            "id": str(page.get("id") or clean_id),
            "title": _notion_item_title(page),
            "url": str(page.get("url") or ""),
            "content": content,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _paragraph_blocks(text: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for para in [p.strip() for p in str(text or "").splitlines() if p.strip()]:
        for idx in range(0, len(para), 1900):
            chunk = para[idx : idx + 1900]
            blocks.append(
                {
                    "object": "block",
                    "type": "paragraph",
                    "paragraph": {"rich_text": [{"type": "text", "text": {"content": chunk}}]},
                }
            )
    if not blocks:
        blocks.append(
            {
                "object": "block",
                "type": "paragraph",
                "paragraph": {"rich_text": [{"type": "text", "text": {"content": str(text or "")[:1900]}}]},
            }
        )
    return blocks[:50]


def notion_append_note(text: str, page_id: str = "", title: str = "") -> dict[str, Any]:
    """Append a note block to a Notion page or create a child note page (write-policy gated)."""
    from halolive.mind.capabilities import get_approval_queue

    if not _notion_enabled():
        return {"ok": False, "error": "Notion connector is disabled in Connectors settings"}
    clean_text = str(text or "").strip()
    if not clean_text:
        return {"ok": False, "error": "text is required"}
    cfg = get_notion_config()
    if not cfg["has_token"]:
        return {"ok": False, "error": "Notion integration token not configured"}
    target_id = re.sub(r"[^a-zA-Z0-9-]", "", str(page_id or "").strip() or cfg["default_page_id"])
    if not target_id:
        return {"ok": False, "error": "page_id or Notion Default Memory Page ID is required"}

    pol = cfg["write_policy"]
    if pol == "block":
        return {"ok": False, "blocked": True, "error": "Notion writes are blocked by connector policy (Read-Only)"}
    if pol == "ask":
        summary = f"Write Notion note '{title.strip()}'" if title.strip() else f"Append note to Notion page {target_id}"
        dec = get_approval_queue().request_approval(
            "notion_append_note",
            summary,
            source="notion",
            arguments={"page_id": target_id, "title": title.strip()[:80], "preview": clean_text[:180]},
        )
        if not dec.get("approved"):
            return {"ok": False, "denied": True, "error": "User denied Notion write"}

    blocks = _paragraph_blocks(clean_text)
    try:
        clean_title = str(title or "").strip()[:180]
        if clean_title:
            created = _notion_request(
                "POST",
                "/pages",
                {
                    "parent": {"page_id": target_id},
                    "properties": {"title": [{"type": "text", "text": {"content": clean_title}}]},
                    "children": blocks,
                },
            )
            return {"ok": True, "action": "created_page", "id": created.get("id", ""), "url": created.get("url", ""), "title": clean_title}
        res = _notion_request("PATCH", f"/blocks/{target_id}/children", {"children": blocks})
        return {"ok": True, "action": "appended", "page_id": target_id, "blocks_added": len(res.get("results") or blocks)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ---- Obsidian Markdown Vault Hooks ----


def get_obsidian_config() -> dict[str, Any]:
    from halolive.mind.connectors import load_connectors_store

    st = load_connectors_store().get("obsidian") or {}
    env_vault = os.environ.get("HALOLIVE_OBSIDIAN_VAULT", "").strip()
    vpath = env_vault or str(st.get("vault_path") or "").strip()
    folder = str(st.get("notes_folder") or "StrixLive").strip().strip("/\\") or "StrixLive"
    wp = str(st.get("write_policy") or "ask").strip().lower()
    if wp not in ("block", "ask", "allow"):
        wp = "ask"
    return {"vault_path": vpath, "notes_folder": folder, "write_policy": wp}


def _obsidian_enabled() -> bool:
    from halolive.mind.capabilities import load_capabilities

    kc = load_capabilities().get("knowledge_connectors") or {}
    return bool(kc.get("obsidian", True))


def _is_denied_vault_parts(parts: tuple[str, ...]) -> bool:
    for part in parts:
        low = part.lower()
        if not part or part.startswith("."):
            return True
        if any(tok in low for tok in _DENY_SEG_TOKENS):
            return True
    return False


def _validated_vault_root() -> tuple[Path | None, str | None]:
    from halolive.mind.capabilities import is_restricted_folder_path

    cfg = get_obsidian_config()
    raw = cfg["vault_path"]
    if not raw:
        return None, "Obsidian vault path is not configured"
    bad = is_restricted_folder_path(raw)
    if bad:
        return None, bad
    root = Path(raw).expanduser()
    if not root.is_dir():
        return None, f"Obsidian vault folder not found: {raw}"
    return root.resolve(), None


def _safe_vault_resolve(vault_root: Path, rel: str) -> Path:
    clean = str(rel or "").strip().replace("\\", "/")
    if not clean or clean.startswith("/") or ".." in Path(clean).parts:
        raise ValueError("Invalid Obsidian note path")
    candidate = (vault_root / clean).resolve()
    try:
        rel_parts = candidate.relative_to(vault_root).parts
    except ValueError as exc:
        raise ValueError("Note path escapes Obsidian vault root") from exc
    if not rel_parts or _is_denied_vault_parts(rel_parts):
        raise ValueError("Access to hidden or sensitive Obsidian path is denied")
    return candidate


def _extract_frontmatter_and_tags(text: str) -> tuple[list[str], str]:
    tags: list[str] = []
    body = text
    if text.startswith("---\n") or text.startswith("---\r\n"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = text[4:end]
            body = text[end + 4 :].lstrip("\r\n")
            for line in fm.splitlines():
                m = re.match(r"^\s*tags\s*:\s*\[([^\]]+)\]", line)
                if m:
                    tags.extend(t.strip().strip("'\"#") for t in m.group(1).split(",") if t.strip())
                elif re.match(r"^\s*-\s+([A-Za-z0-9_/-]+)\s*$", line):
                    tags.append(line.strip()[2:].strip())
    for inline in re.findall(r"(?:^|\s)#([A-Za-z][A-Za-z0-9_/-]{1,40})", body):
        if inline not in tags:
            tags.append(inline)
    return tags[:20], body


def obsidian_test_connection() -> dict[str, Any]:
    root, err = _validated_vault_root()
    if root is None:
        return {"ok": False, "error": err or "Obsidian vault not configured"}
    note_count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and not _is_denied_vault_parts((d,))]
        for fn in filenames:
            if fn.lower().endswith(".md") and not fn.startswith(".") and not _is_denied_vault_parts((fn,)):
                note_count += 1
                if note_count >= 5000:
                    break
        if note_count >= 5000:
            break
    return {
        "ok": True,
        "vault_path": str(root),
        "note_count": note_count,
        "has_obsidian_dir": (root / ".obsidian").is_dir(),
    }


def _iter_vault_notes(vault_root: Path, max_files: int = 4000):
    seen = 0
    for dirpath, dirnames, filenames in os.walk(vault_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and not _is_denied_vault_parts((d,))]
        for fn in filenames:
            if not fn.lower().endswith(".md") or fn.startswith("."):
                continue
            p = Path(dirpath) / fn
            try:
                rel_parts = p.relative_to(vault_root).parts
            except ValueError:
                continue
            if _is_denied_vault_parts(rel_parts):
                continue
            yield p, "/".join(rel_parts)
            seen += 1
            if seen >= max_files:
                return


def obsidian_search(query: str, max_hits: int = 8) -> dict[str, Any]:
    """Search Markdown notes in the configured Obsidian vault."""
    if not _obsidian_enabled():
        return {"ok": False, "error": "Obsidian connector is disabled in Connectors settings"}
    root, err = _validated_vault_root()
    if root is None:
        return {"ok": False, "error": err or "Obsidian vault not configured"}
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{2,}", clean_q)]
    if not tokens:
        tokens = [clean_q.lower()]
    cap = max(1, min(20, int(max_hits or 8)))
    scored: list[tuple[int, dict[str, Any]]] = []
    for p, rel_str in _iter_vault_notes(root):
        try:
            if p.stat().st_size > 512_000:
                continue
            raw = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        tags, body = _extract_frontmatter_and_tags(raw)
        low_path = rel_str.lower()
        low_tags = " ".join(tags).lower()
        low_body = body.lower()
        score = 0
        for tok in tokens:
            if tok in p.stem.lower():
                score += 6
            elif tok in low_path:
                score += 4
            if tok in low_tags:
                score += 3
            if tok in low_body:
                score += 2
        if score == 0:
            continue
        first_hit_pos = min((low_body.find(t) for t in tokens if t in low_body), default=0)
        start = max(0, first_hit_pos - 60)
        snippet = " ".join(body[start : start + 240].split())
        title = p.stem
        for line in body.splitlines()[:6]:
            if line.startswith("# "):
                title = line[2:].strip() or title
                break
        scored.append((score, {"path": rel_str, "title": title, "tags": tags, "snippet": snippet}))
    scored.sort(key=lambda x: -x[0])
    hits = [item for _, item in scored[:cap]]
    return {"ok": True, "query": clean_q, "count": len(hits), "results": hits}


def obsidian_read_note(note_path: str) -> dict[str, Any]:
    """Read an Obsidian Markdown note by relative path or [[WikiLink]] note name."""
    if not _obsidian_enabled():
        return {"ok": False, "error": "Obsidian connector is disabled in Connectors settings"}
    root, err = _validated_vault_root()
    if root is None:
        return {"ok": False, "error": err or "Obsidian vault not configured"}
    clean = str(note_path or "").strip()
    if clean.startswith("[[") and clean.endswith("]]"):
        clean = clean[2:-2].split("|", 1)[0].split("#", 1)[0].strip()
    if not clean:
        return {"ok": False, "error": "note_path is required"}

    target: Path | None = None
    for cand_rel in (clean, f"{clean}.md") if not clean.lower().endswith(".md") else (clean,):
        try:
            cand = _safe_vault_resolve(root, cand_rel)
            if cand.is_file():
                target = cand
                break
        except ValueError:
            return {"ok": False, "error": f"Blocked unsafe Obsidian note path: {note_path!r}"}

    if target is None and "/" not in clean and "\\" not in clean:
        stem_want = Path(clean).stem.lower()
        for p, _ in _iter_vault_notes(root):
            if p.stem.lower() == stem_want:
                target = p
                break

    if target is None or not target.is_file():
        return {"ok": False, "error": f"Obsidian note not found: {note_path}"}

    raw = target.read_text(encoding="utf-8", errors="replace")
    tags, body = _extract_frontmatter_and_tags(raw)
    wikilinks = []
    for wl in _WIKILINK_RE.findall(body):
        w = wl.strip()
        if w and w not in wikilinks:
            wikilinks.append(w)
    title = target.stem
    for line in body.splitlines()[:6]:
        if line.startswith("# "):
            title = line[2:].strip() or title
            break
    rel_out = "/".join(target.relative_to(root).parts)
    return {
        "ok": True,
        "path": rel_out,
        "title": title,
        "tags": tags,
        "wikilinks": wikilinks[:30],
        "content": raw[:8000],
    }


def _slug_filename(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _-]+", "", str(title or "").strip()).strip()
    s = re.sub(r"\s+", "-", s).strip("-")
    return (s[:72] or "note")


def obsidian_write_note(
    title: str,
    content: str,
    folder: str = "",
    tags: list[str] | None = None,
    append: bool = False,
) -> dict[str, Any]:
    """Create or append a Markdown note inside the Obsidian vault (write-policy gated)."""
    from halolive.mind.capabilities import get_approval_queue

    if not _obsidian_enabled():
        return {"ok": False, "error": "Obsidian connector is disabled in Connectors settings"}
    root, err = _validated_vault_root()
    if root is None:
        return {"ok": False, "error": err or "Obsidian vault not configured"}
    clean_title = str(title or "").strip()
    clean_body = str(content or "").strip()
    if not clean_title or not clean_body:
        return {"ok": False, "error": "title and content are required"}

    cfg = get_obsidian_config()
    target_folder = str(folder or "").strip().strip("/\\") or cfg["notes_folder"]
    fname = _slug_filename(clean_title) + ".md"
    rel_path = f"{target_folder}/{fname}" if target_folder else fname
    try:
        target = _safe_vault_resolve(root, rel_path)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    pol = cfg["write_policy"]
    if pol == "block":
        return {"ok": False, "blocked": True, "error": "Obsidian writes are blocked by connector policy (Read-Only)"}
    if pol == "ask":
        dec = get_approval_queue().request_approval(
            "obsidian_write_note",
            f"{'Append to' if append else 'Write'} Obsidian note {rel_path}",
            source="obsidian",
            arguments={"path": rel_path, "append": bool(append), "preview": clean_body[:180]},
        )
        if not dec.get("approved"):
            return {"ok": False, "denied": True, "error": "User denied Obsidian note write"}

    target.parent.mkdir(parents=True, exist_ok=True)
    if append and target.is_file():
        existing = target.read_text(encoding="utf-8", errors="replace").rstrip()
        combined = f"{existing}\n\n{clean_body}\n"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(combined, encoding="utf-8")
        tmp.replace(target)
        return {"ok": True, "action": "appended", "path": rel_path}

    clean_tags = [re.sub(r"[^A-Za-z0-9_/-]+", "", str(t).lstrip("#")) for t in (tags or []) if str(t).strip()]
    today = _dt.date.today().isoformat()
    tag_line = f"tags: [{', '.join(clean_tags)}]\n" if clean_tags else ""
    md = (
        f"---\n"
        f"title: \"{clean_title.replace(chr(34), chr(39))}\"\n"
        f"created: {today}\n"
        f"source: strixlive\n"
        f"{tag_line}"
        f"---\n\n"
        f"# {clean_title}\n\n"
        f"{clean_body}\n"
    )
    tmp = target.with_suffix(".tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(target)
    return {"ok": True, "action": "written", "path": rel_path}
