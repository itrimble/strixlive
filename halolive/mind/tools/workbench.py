# SPDX-License-Identifier: Apache-2.0
"""Shared folders RAG, project progress, narration cards, tutor mode, coding agents, and developer tools."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

from .common import _http_get_json, pkg_fn

def search_shared_folders(query: str, folder_id: str = "", max_hits: int = 8) -> dict[str, Any]:
    """Search across user-shared folders (course notes, docs, code) indexed in SQLite FTS5."""
    from halolive.mind.capabilities import load_capabilities
    from halolive.mind.projects_index import build_shared_folder_index, search_shared_fts

    caps = load_capabilities()
    if (caps.get("permissions") or {}).get("local_files") is False:
        return {"ok": False, "error": "Local file access is disabled in Access & Capabilities settings"}
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    folders = caps.get("shared_folders") or []
    hits = search_shared_fts(clean_q, folder_id=folder_id, max_hits=max_hits)
    if not hits:
        build_shared_folder_index(folders)
        hits = search_shared_fts(clean_q, folder_id=folder_id, max_hits=max_hits)
    return {"ok": True, "query": clean_q, "folder_id": folder_id or "all", "count": len(hits), "matches": hits}


def record_project_progress(project: str, summary: str, next_step: str = "") -> dict[str, Any]:
    from halolive.mind.capabilities import record_project_progress_state

    return record_project_progress_state(project, summary, next_step)


def get_project_progress(project: str = "") -> dict[str, Any]:
    from halolive.mind.capabilities import get_project_progress_state

    return get_project_progress_state(project)


def show_narration_card(kind: str, title: str, content: str, spoken_summary: str = "") -> dict[str, Any]:
    from halolive.mind.narration import set_stage_card

    return set_stage_card(kind, title, content, spoken_summary=spoken_summary)


def tutor_create_subject(name: str, description: str = "", folder_ids: list[str] | None = None) -> dict[str, Any]:
    from halolive.mind.tutor import create_subject

    return create_subject(name, description=description, folder_ids=folder_ids)


def tutor_generate_lesson(subject: str, topic: str, mode: str = "lesson") -> dict[str, Any]:
    from halolive.mind.tutor import generate_lesson

    return generate_lesson(subject, topic, mode=mode)


def tutor_present_slide(lesson_id: str, slide_index: int = 0) -> dict[str, Any]:
    from halolive.mind.tutor import present_slide

    return present_slide(lesson_id, slide_index)


def tutor_quiz_check(lesson_id: str, question_index: int = 0, answer_index: int = 0) -> dict[str, Any]:
    from halolive.mind.tutor import check_quiz_answer

    return check_quiz_answer(lesson_id, question_index, answer_index)


def dispatch_coding_agent_tool(repo_path: str, task: str, agent: str = "claude", branch_name: str = "") -> dict[str, Any]:
    from halolive.mind.agent_dispatcher import dispatch_coding_agent

    return dispatch_coding_agent(repo_path, task, agent=agent, branch_name=branch_name, run_async=True)


def get_coding_jobs_tool() -> dict[str, Any]:
    from halolive.mind.agent_dispatcher import list_jobs

    return list_jobs()


def search_huggingface(query: str, kind: str = "model", limit: int = 6) -> dict[str, Any]:
    """Query Hugging Face Hub public API for models, datasets, or Spaces."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    clean_kind = str(kind or "model").strip().lower()
    if clean_kind not in ("model", "dataset", "space"):
        clean_kind = "model"
    endpoint = {"model": "models", "dataset": "datasets", "space": "spaces"}[clean_kind]
    cap = max(1, min(10, int(limit or 6)))
    qs = urllib.parse.urlencode({"search": clean_q, "sort": "downloads", "direction": -1, "limit": cap})
    from halolive.mind.connectors import resolve_api_key

    headers: dict[str, str] = {"Accept": "application/json"}
    hf_tok = resolve_api_key("HF_TOKEN")
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"
    try:
        rows = pkg_fn("_http_get_json", _http_get_json)(
            f"https://huggingface.co/api/{endpoint}?{qs}", timeout=5.0, headers=headers
        )
        items = [
            {
                "id": str(r.get("id") or r.get("modelId") or ""),
                "downloads": int(r.get("downloads") or 0),
                "likes": int(r.get("likes") or 0),
                "pipeline_tag": str(r.get("pipeline_tag") or ""),
                "tags": [str(t) for t in (r.get("tags") or [])[:6]],
            }
            for r in (rows or [])[:cap]
            if isinstance(r, dict)
        ]
        return {"ok": True, "kind": clean_kind, "query": clean_q, "results": items}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}"}


def github_lookup(action: str = "search_repos", repo: str = "", query: str = "") -> dict[str, Any]:
    """Read-only GitHub API lookup for repositories, issues, and pull requests."""
    from halolive.mind.connectors import resolve_api_key

    act = str(action or "search_repos").strip().lower()
    headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
    tok = resolve_api_key("GITHUB_TOKEN", ("GITHUB_MCP_TOKEN",))
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        if act == "search_repos":
            q = str(query or repo or "").strip()
            if not q:
                return {"ok": False, "error": "query is required"}
            data = pkg_fn("_http_get_json", _http_get_json)(
                f"https://api.github.com/search/repositories?{urllib.parse.urlencode({'q': q, 'per_page': 6})}",
                timeout=5.0,
                headers=headers,
            )
            items = [
                {"full_name": r.get("full_name"), "stars": r.get("stargazers_count"), "description": str(r.get("description") or "")[:160], "url": r.get("html_url")}
                for r in (data.get("items") or [])[:6]
            ]
            return {"ok": True, "action": act, "results": items}
        clean_repo = str(repo or "").strip().strip("/")
        if "/" not in clean_repo:
            return {"ok": False, "error": "repo must be 'owner/name'"}
        if act in ("list_issues", "list_prs"):
            state_kind = "pulls" if act == "list_prs" else "issues"
            rows = pkg_fn("_http_get_json", _http_get_json)(
                f"https://api.github.com/repos/{clean_repo}/{state_kind}?per_page=8&state=open",
                timeout=5.0,
                headers=headers,
            )
            items = [
                {"number": r.get("number"), "title": str(r.get("title") or "")[:140], "state": r.get("state"), "user": ((r.get("user") or {}).get("login"))}
                for r in (rows or [])[:8]
                if isinstance(r, dict)
            ]
            return {"ok": True, "action": act, "repo": clean_repo, "items": items}
        return {"ok": False, "error": f"Unsupported action {act!r}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}"}


def run_approved_command(command: str, cwd: str = "") -> dict[str, Any]:
    """Execute a shell command governed by bash_access / destructive_policy."""
    from halolive.mind.capabilities import get_approval_queue, load_capabilities
    from halolive.mind.narration import set_stage_card

    cmd = str(command or "").strip()
    if not cmd:
        return {"ok": False, "error": "command is required"}
    caps = load_capabilities()
    perms = caps.get("permissions") or {}
    pol = str(perms.get("destructive_policy") or "ask").strip().lower()
    bash_mode = str(perms.get("bash_access") or "ask").strip().lower()
    if bash_mode == "off" or (pol == "block" and bash_mode != "full"):
        return {"ok": False, "blocked": True, "error": "Shell commands are blocked by Access & Capabilities policy"}
    if bash_mode != "full" and pol != "allow":
        dec = get_approval_queue().request_approval(
            "run_approved_command",
            f"Run shell command: {cmd[:180]}",
            source="terminal",
            arguments={"command": cmd[:240], "cwd": cwd or str(Path.cwd())},
        )
        if not dec.get("approved"):
            return {"ok": False, "denied": True, "error": "User did not approve terminal command"}
    work_dir = Path(cwd).expanduser().resolve() if cwd.strip() else Path.cwd()
    if not work_dir.is_dir():
        return {"ok": False, "error": f"Directory not found: {work_dir}"}
    run_timeout = 60.0 if bash_mode == "full" else 20.0
    proc = subprocess.run(["bash", "-lc", cmd], cwd=str(work_dir), capture_output=True, text=True, timeout=run_timeout)
    out = (proc.stdout or "")[-3000:]
    err = (proc.stderr or "")[-1500:]
    set_stage_card(
        "error" if proc.returncode != 0 else "note",
        f"Command exit {proc.returncode}: {cmd[:60]}",
        f"```bash\n$ {cmd}\n```\n\n```\n{(out + err).strip()[-2000:] or '(no output)'}\n```",
        spoken_summary=f"Command finished with exit code {proc.returncode}.",
    )
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "stdout": out, "stderr": err}


