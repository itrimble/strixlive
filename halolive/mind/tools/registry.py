# SPDX-License-Identifier: Apache-2.0
"""Dynamic tool schema registration, stack summary, and dispatcher."""

from __future__ import annotations

import json
from typing import Any, Callable

from halolive.mind.knowledge import (
    notion_append_note,
    notion_read_page,
    notion_search,
    obsidian_read_note,
    obsidian_search,
    obsidian_write_note,
)
from halolive.mind.memory import forget_fact, recall_memory, remember_fact, set_session_private
from .avatar import get_runtime_backend, play_gesture, set_mood, switch_entity
from .personal import (
    create_calendar_event,
    create_reminder,
    get_calendar_events,
    list_proactive_rules,
    list_recent_messages,
    list_reminders,
    read_email,
    schedule_briefing,
    search_emails,
    send_personal_message,
    trigger_briefing_now,
)
from .projects import list_projects, read_project_file, search_projects
from .schemas import TOOL_SCHEMAS
from .search import fetch_url, find_local_places, get_weather, web_search
from .telemetry import get_lab_status, get_latency_history
from .timers import cancel_timer, list_timers, set_timer
from .workbench import (
    dispatch_coding_agent_tool,
    get_coding_jobs_tool,
    get_project_progress,
    github_lookup,
    record_project_progress,
    run_approved_command,
    search_huggingface,
    search_shared_folders,
    show_narration_card,
    tutor_create_subject,
    tutor_generate_lesson,
    tutor_present_slide,
    tutor_quiz_check,
)

def all_tool_schemas() -> list[dict[str, Any]]:
    """Return built-in OpenAI tool schemas merged with connected read-only MCP tools."""
    from halolive.mind.mcp import get_mcp_manager

    return list(TOOL_SCHEMAS) + get_mcp_manager().openai_tools()


def tools_stack_summary() -> dict[str, Any]:
    """Return live tool counts and formatted Stack -> Tools / MCP labels for /health."""
    from halolive.mind.mcp import get_mcp_manager
    from halolive.mind.projects_index import index_ready

    builtin_names = [str((t.get("function") or {}).get("name") or "") for t in TOOL_SCHEMAS]
    builtin_count = len(builtin_names)
    mcp_st = get_mcp_manager().status()
    mcp_count = int(mcp_st.get("tool_count") or 0)
    connected = list(mcp_st.get("connected_servers") or [])
    total = builtin_count + mcp_count
    proj_lbl = "Projects FTS5" if index_ready() else "Projects"
    caps = f"Weather · Web · {proj_lbl} · Memory · Avatar · Lab · Timers"
    if connected:
        summary = f"{total} active ({builtin_count} built-in + {mcp_count} MCP: {', '.join(connected)})"
        mcp_parts = [
            f"{s['name']} ({s['tools']})"
            for s in (mcp_st.get("servers") or [])
            if s.get("connected")
        ]
        mcp_summary = ", ".join(mcp_parts) or ", ".join(connected)
    else:
        summary = f"{builtin_count} built-in ({caps})"
        mcp_summary = "None configured" if not mcp_st.get("configured") else "Configured (0 connected)"
    return {
        "builtin_count": builtin_count,
        "mcp_count": mcp_count,
        "total_count": total,
        "builtin_names": builtin_names,
        "mcp_configured": bool(mcp_st.get("configured")),
        "connected_mcp_servers": connected,
        "mcp_servers": mcp_st.get("servers") or [],
        "summary": summary,
        "mcp_summary": mcp_summary,
    }


def execute_tool(name: str, raw_args: str | dict[str, Any]) -> str:
    """Execute one named tool call with parsed JSON args and return compact JSON string."""
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            args = {}
        else:
            try:
                parsed = json.loads(text)
                args = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError as exc:
                return json.dumps({"ok": False, "error": f"invalid JSON arguments: {exc}"})
    else:
        args = {}

    dispatch = {
        "get_weather": lambda a: get_weather(str(a.get("location") or "")),
        "find_local_places": lambda a: find_local_places(str(a.get("query") or ""), str(a.get("location") or "")),
        "web_search": lambda a: web_search(
            str(a.get("query") or ""),
            int(a.get("max_results") or 5),
            provider=str(a.get("provider") or "auto"),
        ),
        "remember_fact": lambda a: remember_fact(
            str(a.get("key") or ""),
            str(a.get("value") or ""),
            category=str(a.get("category") or ""),
            scope=str(a.get("scope") or ""),
        ),
        "forget_fact": lambda a: forget_fact(str(a.get("key") or "")),
        "recall_memory": lambda a: recall_memory(str(a.get("query") or "")),
        "set_conversation_privacy": lambda a: set_session_private(bool(a.get("private", True))),
        "list_projects": lambda a: list_projects(str(a.get("subdir") or ""), int(a.get("limit") or 40)),
        "search_projects": lambda a: search_projects(
            str(a.get("query") or ""), str(a.get("project") or ""), int(a.get("max_hits") or 15)
        ),
        "read_project_file": lambda a: read_project_file(
            str(a.get("path") or ""), int(a.get("start_line") or 1), int(a.get("max_lines") or 80)
        ),
        "fetch_url": lambda a: fetch_url(
            str(a.get("url") or ""), int(a.get("max_chars") or 3500)
        ),
        "get_latency_history": lambda a: get_latency_history(int(a.get("limit") or 5)),
        "play_gesture": lambda a: play_gesture(str(a.get("gesture") or "")),
        "set_mood": lambda a: set_mood(str(a.get("mood") or "")),
        "switch_entity": lambda a: switch_entity(str(a.get("entity") or "")),
        "get_lab_status": lambda a: get_lab_status(str(a.get("host") or "")),
        "set_timer": lambda a: set_timer(float(a.get("seconds") or 0), str(a.get("label") or "")),
        "list_timers": lambda _a: list_timers(),
        "cancel_timer": lambda a: cancel_timer(str(a.get("id_or_label") or "")),
        "search_shared_folders": lambda a: search_shared_folders(
            str(a.get("query") or ""), str(a.get("folder_id") or ""), int(a.get("max_hits") or 8)
        ),
        "record_project_progress": lambda a: record_project_progress(
            str(a.get("project") or ""), str(a.get("summary") or ""), str(a.get("next_step") or "")
        ),
        "get_project_progress": lambda a: get_project_progress(str(a.get("project") or "")),
        "show_narration_card": lambda a: show_narration_card(
            str(a.get("kind") or "note"),
            str(a.get("title") or ""),
            str(a.get("content") or ""),
            str(a.get("spoken_summary") or ""),
        ),
        "tutor_create_subject": lambda a: tutor_create_subject(
            str(a.get("name") or ""),
            str(a.get("description") or ""),
            a.get("folder_ids") if isinstance(a.get("folder_ids"), list) else None,
        ),
        "tutor_generate_lesson": lambda a: tutor_generate_lesson(
            str(a.get("subject") or "General"),
            str(a.get("topic") or ""),
            str(a.get("mode") or "lesson"),
        ),
        "tutor_present_slide": lambda a: tutor_present_slide(
            str(a.get("lesson_id") or ""), int(a.get("slide_index") or 0)
        ),
        "tutor_quiz_check": lambda a: tutor_quiz_check(
            str(a.get("lesson_id") or ""), int(a.get("question_index") or 0), int(a.get("answer_index") or 0)
        ),
        "dispatch_coding_agent": lambda a: dispatch_coding_agent_tool(
            str(a.get("repo_path") or ""),
            str(a.get("task") or ""),
            str(a.get("agent") or "claude"),
            str(a.get("branch_name") or ""),
        ),
        "get_coding_jobs": lambda _a: get_coding_jobs_tool(),
        "search_huggingface": lambda a: search_huggingface(
            str(a.get("query") or ""), str(a.get("kind") or "model"), int(a.get("limit") or 6)
        ),
        "github_lookup": lambda a: github_lookup(
            str(a.get("action") or "search_repos"), str(a.get("repo") or ""), str(a.get("query") or "")
        ),
        "run_approved_command": lambda a: run_approved_command(
            str(a.get("command") or ""), str(a.get("cwd") or "")
        ),
        "get_calendar_events": lambda a: get_calendar_events(int(a.get("days") or 2)),
        "list_reminders": lambda a: list_reminders(str(a.get("filter") or "today")),
        "create_reminder": lambda a: create_reminder(
            str(a.get("title") or ""), str(a.get("due") or ""), str(a.get("list_name") or "")
        ),
        "list_recent_messages": lambda a: list_recent_messages(
            int(a.get("limit") or 8), str(a.get("channel") or "all")
        ),
        "send_personal_message": lambda a: send_personal_message(
            str(a.get("channel") or ""),
            str(a.get("recipient") or ""),
            str(a.get("body") or ""),
            str(a.get("subject") or ""),
        ),
        "schedule_briefing": lambda a: schedule_briefing(
            str(a.get("time_hhmm") or ""),
            str(a.get("kind") or "morning"),
            str(a.get("message") or ""),
            bool(a.get("enabled", True)),
        ),
        "list_proactive_rules": lambda _a: list_proactive_rules(),
        "trigger_briefing_now": lambda a: trigger_briefing_now(
            str(a.get("kind") or "morning"), speak=bool(a.get("speak", True))
        ),
        "search_emails": lambda a: search_emails(
            str(a.get("query") or ""), int(a.get("limit") or 8), bool(a.get("unread_only", False))
        ),
        "read_email": lambda a: read_email(str(a.get("message_id") or "")),
        "create_calendar_event": lambda a: create_calendar_event(
            str(a.get("subject") or ""),
            str(a.get("start") or ""),
            str(a.get("end") or ""),
            str(a.get("location") or ""),
        ),
        "notion_search": lambda a: notion_search(str(a.get("query") or ""), int(a.get("limit") or 8)),
        "notion_read_page": lambda a: notion_read_page(str(a.get("page_id") or "")),
        "notion_append_note": lambda a: notion_append_note(
            str(a.get("text") or ""), str(a.get("page_id") or ""), str(a.get("title") or "")
        ),
        "obsidian_search": lambda a: obsidian_search(str(a.get("query") or ""), int(a.get("max_hits") or 8)),
        "obsidian_read_note": lambda a: obsidian_read_note(str(a.get("note_path") or "")),
        "obsidian_write_note": lambda a: obsidian_write_note(
            str(a.get("title") or ""),
            str(a.get("content") or ""),
            str(a.get("folder") or ""),
            list(a.get("tags") or []) if isinstance(a.get("tags"), list) else None,
            bool(a.get("append", False)),
        ),
    }

    fn = dispatch.get(name)
    if fn is None:
        from halolive.mind.mcp import get_mcp_manager

        mcp_mgr = get_mcp_manager()
        if mcp_mgr.is_mcp_tool(name):
            try:
                out = mcp_mgr.call_tool(name, args)
            except Exception as exc:
                out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        else:
            out = {"ok": False, "error": f"unknown tool {name!r}"}
    else:
        try:
            out = fn(args)
        except Exception as exc:
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    encoded = json.dumps(out, ensure_ascii=False)
    if len(encoded) > 7000:
        encoded = json.dumps({"ok": True, "truncated": True, "summary": encoded[:6800]}, ensure_ascii=False)
    return encoded
