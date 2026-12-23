# SPDX-License-Identifier: Apache-2.0
"""Capabilities, permissions, shared-folder RAG rules, search toggles, and approval queue."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_CAPABILITIES_PATH = Path.home() / ".config" / "halolive" / "capabilities.json"

_LOCK = threading.RLock()
_RESTRICTED_TOKENS = (".ssh", ".gnupg", ".aws", "agent-keys", "tax")
_RESTRICTED_EXACT = {"/", "/etc", "/usr", "/bin", "/sbin", "/var", "/system", "/library", "/root", "/proc", "/dev"}


def capabilities_path() -> Path:
    raw = os.environ.get("HALOLIVE_CAPABILITIES_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_CAPABILITIES_PATH


def _default_projects_entry() -> dict[str, Any]:
    raw = os.environ.get("HALOLIVE_PROJECTS_DIR", "").strip()
    if raw:
        p = str(Path(raw).expanduser())
    elif Path("/mnt/nas/projects").is_dir():
        p = "/mnt/nas/projects"
    else:
        p = str(Path.home() / "projects")
    return {
        "id": "projects-root",
        "label": "Projects Workspace",
        "path": p,
        "mode": "index",
        "tags": ["code", "docs"],
    }


def _default_config() -> dict[str, Any]:
    return {
        "permissions": {
            "web_search": True,
            "local_files": True,
            "camera_vision": True,
            "memory": True,
            "computer_use": "read_only",
            "coding_agents": "ask",
            "destructive_policy": "ask",
            "bash_access": "ask",
            "personal_comms": "read_only",
            "screen_context": True,
            "proactive_alerts": True,
        },
        "search_providers": {
            "brave_mcp": True,
            "brave_api": True,
            "exa": True,
            "tavily": True,
            "serper": True,
            "ddgs_fallback": True,
        },
        "shared_folders": [_default_projects_entry()],
        "mcp_policies": {
            "shared-brain": {"enabled": True, "write_policy": "block"},
            "fleet-machines": {"enabled": True, "write_policy": "block"},
            "brave-search": {"enabled": True, "write_policy": "block"},
            "cua-driver": {"enabled": True, "write_policy": "ask"},
        },
        "narration": {
            "plain_english_card": True,
            "vbd_voice_bridge": False,
            "ambient_wake_mode": False,
            "backchannel_pass": False,
        },
        "knowledge_connectors": {
            "notion": True,
            "obsidian": True,
        },
        "npu": {
            "enabled": True,
            "memory_summaries": True,
            "proactive_briefings": True,
            "vision_offload": "off",
            "stt_mode": "auto",
        },
        "presence": {
            "reactive_listening": True,
            "smart_turn": True,
            "streaming_tts": True,
            "visual_presence": True,
            "ambient_npu_glance": True,
            "prosody_affect": True,
            "active_backchannel": True,
            "audio_polish": True,
            "webgl_enhance": True,
            "webgl_sharpness": 0.34,
            "ambient_backdrop": True,
            "backdrop_theme": "auto",
            "brain_mode": "cascade",
        },
        "project_progress": {},
    }


def _slugify(raw: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (raw or "").strip().lower()).strip("-")
    return slug[:48] or fallback


def is_restricted_folder_path(raw_path: str) -> str | None:
    """Return reason string if folder path points at sensitive system or credential directories."""
    clean = str(raw_path or "").strip()
    if not clean:
        return "Folder path is required"
    try:
        resolved = str(Path(clean).expanduser().resolve())
    except Exception:
        resolved = clean
    low = resolved.lower().rstrip("/") or "/"
    if low in _RESTRICTED_EXACT:
        return f"System root path {resolved!r} cannot be shared"
    parts = [p.lower() for p in Path(resolved).parts]
    for tok in _RESTRICTED_TOKENS:
        if any(tok in part for part in parts):
            return f"Sensitive directory matching {tok!r} cannot be shared"
    return None


def _normalize_folder(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    raw_path = str(entry.get("path") or "").strip()
    if not raw_path or is_restricted_folder_path(raw_path):
        return None
    label = str(entry.get("label") or Path(raw_path).name or "Folder").strip()[:80]
    fid = _slugify(str(entry.get("id") or label or Path(raw_path).name), fallback="folder")
    mode = str(entry.get("mode") or "read_only").strip().lower()
    if mode not in ("off", "read_only", "index"):
        mode = "read_only"
    tags = [str(t).strip()[:32] for t in (entry.get("tags") or []) if str(t).strip()][:8]
    return {"id": fid, "label": label, "path": raw_path, "mode": mode, "tags": tags}


def _merge_defaults(raw: Any) -> dict[str, Any]:
    cfg = _default_config()
    if not isinstance(raw, dict):
        return cfg

    if isinstance(raw.get("permissions"), dict):
        for k, v in raw["permissions"].items():
            if k in cfg["permissions"]:
                if k in ("web_search", "local_files", "camera_vision", "memory", "screen_context", "proactive_alerts"):
                    cfg["permissions"][k] = bool(v)
                elif k == "personal_comms" and str(v).lower() in ("off", "read_only", "ask"):
                    cfg["permissions"][k] = str(v).lower()
                elif k == "computer_use" and str(v).lower() in ("off", "read_only", "ask"):
                    cfg["permissions"][k] = str(v).lower()
                elif k == "coding_agents" and str(v).lower() in ("off", "ask", "allow"):
                    cfg["permissions"][k] = str(v).lower()
                elif k == "destructive_policy" and str(v).lower() in ("block", "ask", "allow"):
                    cfg["permissions"][k] = str(v).lower()
                elif k == "bash_access" and str(v).lower() in ("off", "ask", "full"):
                    cfg["permissions"][k] = str(v).lower()

    if isinstance(raw.get("search_providers"), dict):
        for k, v in raw["search_providers"].items():
            if k in cfg["search_providers"]:
                cfg["search_providers"][k] = bool(v)

    if isinstance(raw.get("shared_folders"), list):
        folders: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for item in raw["shared_folders"]:
            norm = _normalize_folder(item)
            if norm is None:
                continue
            fid = norm["id"]
            if fid in seen_ids:
                fid = f"{fid}-{len(folders) + 1}"
                norm["id"] = fid
            seen_ids.add(fid)
            folders.append(norm)
        cfg["shared_folders"] = folders

    if isinstance(raw.get("mcp_policies"), dict):
        for srv, pol in raw["mcp_policies"].items():
            if not isinstance(srv, str) or not srv.strip() or not isinstance(pol, dict):
                continue
            wp = str(pol.get("write_policy") or "block").strip().lower()
            if wp not in ("block", "ask", "allow"):
                wp = "block"
            cfg["mcp_policies"][srv.strip()] = {
                "enabled": bool(pol.get("enabled", True)),
                "write_policy": wp,
            }

    if isinstance(raw.get("narration"), dict):
        for k, v in raw["narration"].items():
            if k in cfg["narration"]:
                cfg["narration"][k] = bool(v)

    if isinstance(raw.get("knowledge_connectors"), dict):
        for k, v in raw["knowledge_connectors"].items():
            if k in cfg["knowledge_connectors"]:
                cfg["knowledge_connectors"][k] = bool(v)

    if isinstance(raw.get("npu"), dict):
        for k, v in raw["npu"].items():
            if k in ("enabled", "memory_summaries", "proactive_briefings"):
                cfg["npu"][k] = bool(v)
            elif k == "vision_offload" and str(v).strip().lower() in ("off", "camera", "all"):
                cfg["npu"]["vision_offload"] = str(v).strip().lower()
            elif k == "stt_mode" and str(v).strip().lower() in ("auto", "npu", "parakeet"):
                cfg["npu"]["stt_mode"] = str(v).strip().lower()

    if isinstance(raw.get("presence"), dict):
        for k, v in raw["presence"].items():
            if k in (
                "reactive_listening",
                "smart_turn",
                "streaming_tts",
                "visual_presence",
                "ambient_npu_glance",
                "prosody_affect",
                "active_backchannel",
                "audio_polish",
                "webgl_enhance",
                "ambient_backdrop",
            ):
                cfg["presence"][k] = bool(v)
            elif k == "brain_mode" and str(v).strip().lower() in ("cascade", "hangout", "omni"):
                cfg["presence"]["brain_mode"] = str(v).strip().lower()
            elif k == "webgl_sharpness":
                try:
                    cfg["presence"]["webgl_sharpness"] = round(max(0.0, min(0.65, float(v))), 2)
                except (TypeError, ValueError):
                    pass
            elif k == "backdrop_theme" and str(v).strip().lower() in (
                "auto",
                "morning",
                "afternoon",
                "evening",
                "night",
                "obsidian",
            ):
                cfg["presence"]["backdrop_theme"] = str(v).strip().lower()

    if isinstance(raw.get("project_progress"), dict):
        prog: dict[str, dict[str, Any]] = {}
        for k, v in list(raw["project_progress"].items())[:100]:
            if isinstance(k, str) and k.strip() and isinstance(v, dict):
                prog[k.strip()[:64]] = {
                    "project": str(v.get("project") or k)[:80],
                    "summary": str(v.get("summary") or "")[:400],
                    "next_step": str(v.get("next_step") or "")[:240],
                    "updated_at": float(v.get("updated_at") or time.time()),
                }
        cfg["project_progress"] = prog

    return cfg


def load_capabilities(path: Path | None = None) -> dict[str, Any]:
    target = path or capabilities_path()
    with _LOCK:
        if not target.is_file():
            return _default_config()
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return _default_config()
        return _merge_defaults(data)


def save_capabilities(cfg: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    target = path or capabilities_path()
    clean = _merge_defaults(cfg)
    with _LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        return clean


def update_capabilities(patch: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    if not isinstance(patch, dict):
        return load_capabilities(path)
    with _LOCK:
        cur = load_capabilities(path)
        for sec in ("permissions", "search_providers", "narration", "knowledge_connectors", "npu", "presence"):
            if isinstance(patch.get(sec), dict):
                cur[sec] = {**cur.get(sec, {}), **patch[sec]}
        if isinstance(patch.get("mcp_policies"), dict):
            merged_mcp = dict(cur.get("mcp_policies") or {})
            for srv, pol in patch["mcp_policies"].items():
                if isinstance(srv, str) and isinstance(pol, dict):
                    merged_mcp[srv] = {**(merged_mcp.get(srv) or {}), **pol}
            cur["mcp_policies"] = merged_mcp
        if isinstance(patch.get("shared_folders"), list):
            cur["shared_folders"] = patch["shared_folders"]
        return save_capabilities(cur, path)


def upsert_shared_folder(entry: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    raw_path = str((entry or {}).get("path") or "").strip()
    bad = is_restricted_folder_path(raw_path)
    if bad:
        return {"ok": False, "error": bad}
    norm = _normalize_folder(entry)
    if norm is None:
        return {"ok": False, "error": "Invalid shared folder definition"}
    with _LOCK:
        cur = load_capabilities(path)
        folders = [f for f in cur.get("shared_folders", []) if f.get("id") != norm["id"] and f.get("path") != norm["path"]]
        folders.append(norm)
        cur["shared_folders"] = folders
        saved = save_capabilities(cur, path)
    return {"ok": True, "folder": norm, "shared_folders": saved["shared_folders"]}


def remove_shared_folder(folder_id: str, path: Path | None = None) -> dict[str, Any]:
    target_id = str(folder_id or "").strip()
    if not target_id:
        return {"ok": False, "error": "id is required"}
    with _LOCK:
        cur = load_capabilities(path)
        before = len(cur.get("shared_folders", []))
        cur["shared_folders"] = [f for f in cur.get("shared_folders", []) if f.get("id") != target_id]
        if len(cur["shared_folders"]) == before:
            return {"ok": False, "error": f"Unknown folder id {target_id!r}"}
        saved = save_capabilities(cur, path)
    return {"ok": True, "removed": target_id, "shared_folders": saved["shared_folders"]}


def record_project_progress_state(
    project: str,
    summary: str,
    next_step: str = "",
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    slug = _slugify(project, fallback="")
    if not slug:
        return {"ok": False, "error": "project name is required"}
    clean_summary = str(summary or "").strip()[:400]
    clean_next = str(next_step or "").strip()[:240]
    if not clean_summary:
        return {"ok": False, "error": "summary is required"}
    with _LOCK:
        cur = load_capabilities(path)
        prog = dict(cur.get("project_progress") or {})
        item = {
            "project": str(project).strip()[:80],
            "summary": clean_summary,
            "next_step": clean_next,
            "updated_at": round(time.time(), 1),
        }
        prog[slug] = item
        cur["project_progress"] = prog
        save_capabilities(cur, path)
    return {"ok": True, "slug": slug, **item}


def get_project_progress_state(project: str = "", *, path: Path | None = None) -> dict[str, Any]:
    cur = load_capabilities(path)
    prog = dict(cur.get("project_progress") or {})
    if project.strip():
        slug = _slugify(project)
        hit = prog.get(slug)
        if hit is None:
            for k, v in prog.items():
                if project.strip().lower() in k or project.strip().lower() in str(v.get("project", "")).lower():
                    hit = {"slug": k, **v}
                    break
        if hit is None:
            return {"ok": True, "found": False, "project": project.strip()}
        return {"ok": True, "found": True, "slug": slug, **hit}
    ordered = sorted(
        [{"slug": k, **v} for k, v in prog.items()],
        key=lambda x: -float(x.get("updated_at") or 0.0),
    )
    return {"ok": True, "count": len(ordered), "projects": ordered[:25]}


def _has_keyfile_var(env_var: str) -> bool:
    if os.environ.get(env_var, "").strip():
        return True
    conn_raw = os.environ.get("HALOLIVE_CONNECTORS_PATH", "").strip()
    conn_file = Path(conn_raw).expanduser() if conn_raw else (Path.home() / ".config" / "halolive" / "connectors.json")
    if conn_file.is_file():
        try:
            cdata = json.loads(conn_file.read_text(encoding="utf-8"))
            if isinstance(cdata, dict) and isinstance(cdata.get("api_keys"), dict):
                if str(cdata["api_keys"].get(env_var) or "").strip():
                    return True
        except Exception:
            pass
    kdir = Path.home() / ".config" / "agent-keys"
    if not kdir.is_dir():
        return False
    for p in kdir.glob("*.env"):
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("export "):
                    s = s[7:].strip()
                if s.startswith(f"{env_var}=") and s.split("=", 1)[1].strip().strip("'\""):
                    return True
        except OSError:
            continue
    return False


def key_status() -> dict[str, bool]:
    """Return boolean availability of search/hub API keys (never key values)."""
    return {
        "brave": _has_keyfile_var("BRAVE_API_KEY"),
        "exa": _has_keyfile_var("EXA_API_KEY"),
        "tavily": _has_keyfile_var("TAVILY_API_KEY"),
        "serper": _has_keyfile_var("SERPER_API_KEY"),
        "github": _has_keyfile_var("GITHUB_MCP_TOKEN") or _has_keyfile_var("GITHUB_TOKEN"),
    }


def capabilities_snapshot(path: Path | None = None) -> dict[str, Any]:
    cfg = load_capabilities(path)
    perms = cfg["permissions"]
    exhausted_search: dict[str, str] = {}
    try:
        from halolive.mind.tools.search import exhausted_search_providers

        exhausted_search = exhausted_search_providers()
    except Exception:
        exhausted_search = {}
    active_flags = [
        bool(perms.get("web_search")),
        bool(perms.get("local_files")),
        bool(perms.get("camera_vision")),
        bool(perms.get("memory")),
        perms.get("computer_use", "off") != "off",
        perms.get("coding_agents", "off") != "off",
    ]
    return {
        "ok": True,
        "path": str(path or capabilities_path()),
        "enabled_count": sum(1 for x in active_flags if x),
        "total_count": len(active_flags),
        "keys": key_status(),
        "exhausted_search": exhausted_search,
        **cfg,
    }


class ApprovalQueue:
    """Thread-safe interactive approval queue for write/destructive MCP or shell/agent actions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self._events: dict[str, threading.Event] = {}
        self._results: dict[str, dict[str, Any]] = {}

    def request_approval(
        self,
        tool_name: str,
        summary: str,
        *,
        source: str = "mcp",
        arguments: dict[str, Any] | None = None,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        req_id = f"apr_{uuid.uuid4().hex[:8]}"
        ev = threading.Event()
        item = {
            "id": req_id,
            "tool": str(tool_name),
            "source": str(source),
            "summary": str(summary)[:320],
            "arguments": arguments or {},
            "created_at": round(time.time(), 2),
        }
        with self._lock:
            self._pending[req_id] = item
            self._events[req_id] = ev

        wait_s = max(0.05, float(timeout_s))
        signaled = ev.wait(timeout=wait_s)
        with self._lock:
            self._pending.pop(req_id, None)
            self._events.pop(req_id, None)
            res = self._results.pop(req_id, None)

        if not signaled or res is None:
            return {"ok": False, "id": req_id, "approved": False, "reason": "timed_out"}
        return res

    def list_pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._pending.values()]

    def resolve(self, approval_id: str, approved: bool, note: str = "") -> dict[str, Any] | None:
        aid = str(approval_id or "").strip()
        with self._lock:
            ev = self._events.get(aid)
            if ev is None:
                return None
            out = {
                "ok": bool(approved),
                "id": aid,
                "approved": bool(approved),
                "note": str(note or "")[:200],
                "resolved_at": round(time.time(), 2),
            }
            self._results[aid] = out
            ev.set()
            return out


_APPROVAL_LOCK = threading.Lock()
_APPROVAL_QUEUE: ApprovalQueue | None = None


def get_approval_queue() -> ApprovalQueue:
    global _APPROVAL_QUEUE
    with _APPROVAL_LOCK:
        if _APPROVAL_QUEUE is None:
            _APPROVAL_QUEUE = ApprovalQueue()
        return _APPROVAL_QUEUE


def reset_approval_queue() -> ApprovalQueue:
    global _APPROVAL_QUEUE
    with _APPROVAL_LOCK:
        _APPROVAL_QUEUE = ApprovalQueue()
        return _APPROVAL_QUEUE
