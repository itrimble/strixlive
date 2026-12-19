# SPDX-License-Identifier: Apache-2.0
"""Isolated git-worktree coding-agent dispatcher (Claude Code & Codex CLI)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from halolive.mind.capabilities import get_approval_queue, load_capabilities
from halolive.mind.narration import set_stage_card

DEFAULT_WORKTREE_ROOT = Path.home() / ".cache" / "halolive-worktrees"
_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_PROCS: dict[str, subprocess.Popen[str]] = {}
_SPEAK_CB: Callable[[str], Any] | None = None


def set_speak_callback(cb: Callable[[str], Any] | None) -> None:
    global _SPEAK_CB
    with _LOCK:
        _SPEAK_CB = cb


def worktree_root() -> Path:
    raw = os.environ.get("HALOLIVE_WORKTREE_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_WORKTREE_ROOT


def _resolve_repo_path(repo_path: str) -> Path:
    raw = str(repo_path or "").strip()
    if not raw:
        p = Path.cwd()
    else:
        cand = Path(raw).expanduser()
        if cand.is_absolute():
            p = cand
        else:
            from halolive.mind.tools import projects_root

            p = projects_root() / raw
    return p.resolve()


def _find_agent_binary(agent: str) -> str | None:
    clean = (agent or "claude").strip().lower()
    if clean in ("claude", "claude-code"):
        for cand in (
            shutil.which("claude"),
            str(Path.home() / ".local" / "state" / "omarchy" / "agent-accounts" / "bin" / "claude"),
            str(Path.home() / ".local" / "bin" / "claude"),
        ):
            if cand and Path(cand).is_file():
                return cand
    elif clean in ("codex", "openai-codex"):
        for cand in (
            shutil.which("codex"),
            str(Path.home() / ".local" / "state" / "omarchy" / "agent-accounts" / "bin" / "codex"),
            str(Path.home() / ".local" / "bin" / "codex"),
        ):
            if cand and Path(cand).is_file():
                return cand
    return None


def _build_agent_cmd(agent: str, bin_path: str, task: str) -> list[str]:
    clean = (agent or "claude").strip().lower()
    if clean.startswith("codex"):
        return [bin_path, "exec", "--full-auto", task]
    return [bin_path, "-p", task]


def dispatch_coding_agent(
    repo_path: str,
    task: str,
    *,
    agent: str = "claude",
    branch_name: str = "",
    timeout_s: float = 300.0,
    run_async: bool = True,
    require_approval: bool | None = None,
) -> dict[str, Any]:
    """Launch Claude Code or Codex in a fresh git worktree and report completion verbally."""
    clean_task = str(task or "").strip()
    if not clean_task:
        return {"ok": False, "error": "task prompt is required"}

    caps = load_capabilities()
    mode = str((caps.get("permissions") or {}).get("coding_agents") or "ask").strip().lower()
    if mode == "off":
        return {"ok": False, "error": "Coding-agent dispatcher is disabled in Access & Capabilities settings"}

    resolved_repo = _resolve_repo_path(repo_path)
    if not resolved_repo.is_dir():
        return {"ok": False, "error": f"Repository not found: {resolved_repo}"}

    git_check = subprocess.run(
        ["git", "-C", str(resolved_repo), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if git_check.returncode != 0:
        return {"ok": False, "error": f"Not a git repository: {resolved_repo}"}

    clean_agent = "codex" if str(agent or "").strip().lower().startswith("codex") else "claude"
    bin_path = _find_agent_binary(clean_agent)
    if not bin_path:
        return {"ok": False, "error": f"Agent CLI '{clean_agent}' not installed on host"}

    should_ask = require_approval if require_approval is not None else (mode == "ask")
    if should_ask:
        dec = get_approval_queue().request_approval(
            f"dispatch_{clean_agent}",
            f"Run {clean_agent} in isolated worktree for {resolved_repo.name}: {clean_task[:140]}",
            source="coding_agents",
            arguments={"repo": str(resolved_repo), "agent": clean_agent, "task": clean_task[:200]},
        )
        if not dec.get("approved"):
            return {"ok": False, "denied": True, "error": f"User did not approve {clean_agent} launch"}

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    slug = re.sub(r"[^a-z0-9]+", "-", clean_task.lower()).strip("-")[:24] or "task"
    branch = branch_name.strip() or f"strix/{clean_agent}-{slug}-{job_id[-4:]}"
    wt_dir = worktree_root() / job_id
    wt_dir.parent.mkdir(parents=True, exist_ok=True)

    wt_add = subprocess.run(
        ["git", "-C", str(resolved_repo), "worktree", "add", "-b", branch, str(wt_dir)],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    if wt_add.returncode != 0:
        return {"ok": False, "error": f"git worktree failed: {(wt_add.stderr or wt_add.stdout).strip()[:240]}"}

    job = {
        "id": job_id,
        "agent": clean_agent,
        "repo": str(resolved_repo),
        "repo_name": resolved_repo.name,
        "branch": branch,
        "worktree": str(wt_dir),
        "task": clean_task[:400],
        "status": "running",
        "exit_code": None,
        "output_tail": "",
        "diff_stat": "",
        "error": "",
        "created_at": round(time.time(), 2),
        "finished_at": None,
    }
    with _LOCK:
        _JOBS[job_id] = job

    set_stage_card(
        "agent",
        f"Dispatched {clean_agent} on {resolved_repo.name}",
        f"- **Branch:** `{branch}`\n- **Worktree:** `{wt_dir}`\n- **Task:** {clean_task}",
        spoken_summary=f"Started {clean_agent} in an isolated worktree for {resolved_repo.name}.",
        metadata={"job_id": job_id, "status": "running"},
    )

    cmd = _build_agent_cmd(clean_agent, bin_path, clean_task)

    def _run_job() -> None:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(wt_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            with _LOCK:
                _PROCS[job_id] = proc
            out, _ = proc.communicate(timeout=max(5.0, float(timeout_s)))
            rc = int(proc.returncode or 0)
            diff = subprocess.run(
                ["git", "-C", str(wt_dir), "status", "--short"],
                capture_output=True,
                text=True,
                timeout=8.0,
            )
            diff_stat = (diff.stdout or "").strip()[:1200]
            status = "done" if rc == 0 else "stuck"
            tail = (out or "").strip()[-2400:]
            with _LOCK:
                job["status"] = status
                job["exit_code"] = rc
                job["output_tail"] = tail
                job["diff_stat"] = diff_stat
                job["finished_at"] = round(time.time(), 2)
                _PROCS.pop(job_id, None)

            spoken = (
                f"{clean_agent} finished on {resolved_repo.name} branch {branch}."
                if status == "done"
                else f"{clean_agent} hit exit code {rc} on {resolved_repo.name} and needs your eyes."
            )
            set_stage_card(
                "diff" if diff_stat else "agent",
                f"{clean_agent} ({status}) — {resolved_repo.name}",
                f"**Branch:** `{branch}` (exit `{rc}`)\n\n**Changed Files:**\n```\n{diff_stat or '(no uncommitted changes)'}\n```\n\n**Output Tail:**\n```\n{tail[-900:] or '(no output)'}\n```",
                spoken_summary=spoken,
                metadata={"job_id": job_id, "status": status, "branch": branch},
            )
            with _LOCK:
                cb = _SPEAK_CB
            if cb is not None:
                try:
                    cb(spoken)
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            if proc is not None:
                proc.kill()
            with _LOCK:
                job["status"] = "stuck"
                job["error"] = f"Timed out after {timeout_s}s"
                job["finished_at"] = round(time.time(), 2)
                _PROCS.pop(job_id, None)
            msg = f"{clean_agent} timed out on {resolved_repo.name}."
            set_stage_card("error", f"{clean_agent} timeout", msg, spoken_summary=msg, metadata={"job_id": job_id})
        except Exception as exc:
            with _LOCK:
                job["status"] = "failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["finished_at"] = round(time.time(), 2)
                _PROCS.pop(job_id, None)

    if run_async:
        threading.Thread(target=_run_job, daemon=True, name=f"strix-agent-{job_id}").start()
        return {"ok": True, "started": True, **dict(job)}
    _run_job()
    with _LOCK:
        return {"ok": job.get("status") == "done", **dict(job)}


def list_jobs() -> dict[str, Any]:
    with _LOCK:
        ordered = sorted([dict(j) for j in _JOBS.values()], key=lambda x: -float(x.get("created_at") or 0.0))
    return {"ok": True, "count": len(ordered), "jobs": ordered[:25]}


def get_job(job_id: str) -> dict[str, Any]:
    jid = str(job_id or "").strip()
    with _LOCK:
        job = _JOBS.get(jid)
        if job is None:
            return {"ok": False, "error": f"Unknown job {jid!r}"}
        return {"ok": True, "job": dict(job)}


def cancel_job(job_id: str) -> dict[str, Any]:
    jid = str(job_id or "").strip()
    with _LOCK:
        job = _JOBS.get(jid)
        proc = _PROCS.get(jid)
        if job is None:
            return {"ok": False, "error": f"Unknown job {jid!r}"}
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass
    with _LOCK:
        job["status"] = "cancelled"
        job["finished_at"] = round(time.time(), 2)
        _PROCS.pop(jid, None)
    return {"ok": True, "job": dict(job)}


def cleanup_job(job_id: str) -> dict[str, Any]:
    jid = str(job_id or "").strip()
    with _LOCK:
        job = _JOBS.get(jid)
        if job is None:
            return {"ok": False, "error": f"Unknown job {jid!r}"}
        repo = job["repo"]
        wt = job["worktree"]
    if Path(repo).is_dir() and Path(wt).exists():
        subprocess.run(["git", "-C", repo, "worktree", "remove", "--force", wt], capture_output=True, text=True, timeout=10.0)
    shutil.rmtree(wt, ignore_errors=True)
    with _LOCK:
        _JOBS.pop(jid, None)
    return {"ok": True, "cleaned": jid}
