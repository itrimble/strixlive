# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible built-in tool schemas."""

from __future__ import annotations

from typing import Any

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather, temperature, wind, and 3-day forecast. Defaults to Gonzales, LA 70737 when location is omitted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City, state, or ZIP (optional; defaults to Gonzales, LA 70737)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_local_places",
            "description": "Find nearby restaurants, tacos, coffee shops, stores, or businesses near a city (defaults to Gonzales, LA 70737).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'tacos', 'sushi', 'hardware store'."},
                    "location": {"type": "string", "description": "City/state or ZIP (optional; defaults to Gonzales, LA 70737)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web ONLY for current news, live facts, or unknown real-world entities. "
                "Do NOT use for creative writing, math, coding knowledge, or brainstorming."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                    "max_results": {"type": "integer", "description": "Max results (1-6, default 5)."},
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "brave", "exa", "tavily", "serper"],
                        "description": "Optional specific search backend (defaults to auto cascade).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": (
                "MUST be called whenever the user says 'Remember that...', 'Save that...', or asks you to store "
                "a personal preference or fact across sessions. Never claim you remembered something without calling this tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short fact label, e.g. 'favorite_coffee' or 'dog_name'."},
                    "value": {"type": "string", "description": "Fact value to remember."},
                    "category": {
                        "type": "string",
                        "enum": ["personal", "preference", "person_place", "project", "relationship"],
                        "description": "Optional memory category (default inferred automatically).",
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["shared", "avatar"],
                        "description": "Use 'shared' for user facts across avatars, or 'avatar' for relationship/persona-specific memories.",
                    },
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget_fact",
            "description": "MUST be called whenever the user asks you to forget or remove a saved fact from memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Fact key or phrase describing the fact to delete."}
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Search persistent user facts, preferences, and summaries of past conversations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic, keyword, or question to recall (leave blank to list saved facts and recent conversations)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_conversation_privacy",
            "description": "Call whenever the user says 'Don't remember this conversation', 'Off the record', or wants memory paused for this call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "private": {"type": "boolean", "description": "True to pause saving facts or conversation summaries in this session."}
                },
                "required": ["private"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_projects",
            "description": "List projects or files inside Ian's read-only projects folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative subdirectory inside projects (blank for top level)."},
                    "limit": {"type": "integer", "description": "Max items to list (default 40)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_projects",
            "description": (
                "Search code or docs across Ian's read-only projects folder ONLY when asked about local projects, repos, or files. "
                "When inspecting a repository's current active stack or architecture, read README.md before historical research notes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text to search for."},
                    "project": {"type": "string", "description": "Optional subfolder/project name to narrow the search."},
                    "max_hits": {"type": "integer", "description": "Max matches (default 15)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_project_file",
            "description": "Read lines from a non-sensitive text file inside Ian's read-only projects folder (for example 'PROJECTS.md' or 'halolive-0.2/README.md').",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside projects folder."},
                    "start_line": {"type": "integer", "description": "1-based line number (default 1)."},
                    "max_lines": {"type": "integer", "description": "Number of lines to read (default 80, max 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Open and summarize a public HTTP/HTTPS web page or YouTube video link (title, channel, description, and captions when available).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http:// or https:// URL to read."},
                    "max_chars": {"type": "integer", "description": "Max characters of extracted text (default 3500)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_latency_history",
            "description": (
                "Retrieve recent session turn latency measurements in milliseconds. "
                "Call this tool whenever the user asks for recent latencies, turn latency, or the last few latency measurements."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of recent turn latencies to return (default 5)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_gesture",
            "description": "Play a forged facial expression or gesture clip on the avatar (e.g. 'smile', 'nod', 'wink', 'head-shake', 'wave').",
            "parameters": {
                "type": "object",
                "properties": {
                    "gesture": {"type": "string", "description": "Gesture clip name such as 'smile', 'nod', 'wink', 'head-shake', or 'wave'."}
                },
                "required": ["gesture"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_mood",
            "description": "Change the avatar's active mood expression ('warm', 'curious', 'thoughtful', 'playful', 'excited', or 'soft').",
            "parameters": {
                "type": "object",
                "properties": {
                    "mood": {
                        "type": "string",
                        "enum": ["warm", "curious", "thoughtful", "playful", "excited", "soft"],
                        "description": "Target mood for idle behavior and speech styling.",
                    }
                },
                "required": ["mood"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_entity",
            "description": "Switch the active avatar persona on stage (for example 'default', 'amanda', or 'velvet'). ONLY call when the user explicitly asks to switch avatars or personas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Target persona slug such as 'amanda', 'velvet', or 'default'."}
                },
                "required": ["entity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lab_status",
            "description": "Read-only host telemetry snapshot for a Strix machine (GPU busy %, power watts, edge/CPU temps, free GTT/RAM). Call when asked how warm/hot the machine is, power draw, GPU usage, or free VRAM/memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "Target hostname (optional; defaults to current host e.g. 'strix1')."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a real countdown timer that speaks an alert when it finishes. Do NOT call for hypothetical or imaginary timer questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "description": "Countdown duration in seconds (between 1 and 86400)."},
                    "label": {"type": "string", "description": "Optional short label such as 'tea' or 'stretch'."},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_timers",
            "description": "List active countdown timers and their remaining seconds.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_timer",
            "description": "Cancel an active countdown timer by timer ID (e.g. 't1') or label.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id_or_label": {"type": "string", "description": "Timer ID (like 't1') or label substring to cancel."}
                },
                "required": ["id_or_label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_shared_folders",
            "description": "Search user-shared folders (course notes, PDFs/Markdown, custom folders enabled in Access Settings).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search terms."},
                    "folder_id": {"type": "string", "description": "Optional shared folder id filter."},
                    "max_hits": {"type": "integer", "description": "Max results (default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_project_progress",
            "description": "Save where the user left off on a project so future calls recall the exact resume point.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Project name or folder."},
                    "summary": {"type": "string", "description": "Short summary of current status."},
                    "next_step": {"type": "string", "description": "Concrete next step when returning."},
                },
                "required": ["project", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_progress",
            "description": "Retrieve where the user left off across concurrent projects.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Optional project name (leave blank for all active projects)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_narration_card",
            "description": "Display a plain-English diff, error, plan, or code note card on stage alongside your spoken explanation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["diff", "error", "plan", "note"], "description": "Card type."},
                    "title": {"type": "string", "description": "Clear short card title."},
                    "content": {"type": "string", "description": "Written markdown/diff/plan shown on screen."},
                    "spoken_summary": {"type": "string", "description": "One-sentence plain-English takeaway."},
                },
                "required": ["kind", "title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_create_subject",
            "description": "Create or update a Tutor Mode study subject linked to optional shared course folders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Subject name, e.g. 'Cybersecurity', 'Linux', 'Networking'."},
                    "description": {"type": "string", "description": "Short focus description."},
                    "folder_ids": {"type": "array", "items": {"type": "string"}, "description": "Shared folder IDs for RAG grounding."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_generate_lesson",
            "description": "Generate an interactive Tutor Mode slide deck, speaker notes, and quiz on any subject/topic and present slide 1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Subject ID or name."},
                    "topic": {"type": "string", "description": "Lesson topic to teach or quiz."},
                    "mode": {"type": "string", "enum": ["lesson", "quiz", "lab"], "description": "Tutor format."},
                },
                "required": ["subject", "topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_present_slide",
            "description": "Move the active Tutor Mode lesson to a specific 0-based slide index and update speaker notes on stage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lesson_id": {"type": "string", "description": "Lesson ID."},
                    "slide_index": {"type": "integer", "description": "0-based slide index."},
                },
                "required": ["lesson_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_quiz_check",
            "description": "Check an answer for a Tutor Mode quiz question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lesson_id": {"type": "string", "description": "Lesson ID."},
                    "question_index": {"type": "integer", "description": "0-based question index."},
                    "answer_index": {"type": "integer", "description": "0-based chosen answer option index."},
                },
                "required": ["lesson_id", "question_index", "answer_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispatch_coding_agent",
            "description": "Launch Claude Code or Codex in an isolated git worktree on a project task (approval-gated). Reports verbally when done.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_path": {"type": "string", "description": "Repository path or relative project folder name."},
                    "task": {"type": "string", "description": "Clear coding task description."},
                    "agent": {"type": "string", "enum": ["claude", "codex"], "description": "Coding CLI to run (default 'claude')."},
                    "branch_name": {"type": "string", "description": "Optional git branch name."},
                },
                "required": ["repo_path", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_coding_jobs",
            "description": "List running or completed background coding-agent worktree jobs.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_huggingface",
            "description": "Look up open models, datasets, or Spaces on Hugging Face Hub.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Model or dataset query."},
                    "kind": {"type": "string", "enum": ["model", "dataset", "space"], "description": "Hub resource type."},
                    "limit": {"type": "integer", "description": "Max items (1-10, default 6)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_lookup",
            "description": "Read-only GitHub lookup for repositories, open issues, or pull requests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["search_repos", "list_issues", "list_prs"]},
                    "repo": {"type": "string", "description": "Repository 'owner/name' for issues/PRs."},
                    "query": {"type": "string", "description": "Search query for search_repos."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_approved_command",
            "description": "Execute a terminal shell command after explicit interactive user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run."},
                    "cwd": {"type": "string", "description": "Optional working directory."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_calendar_events",
            "description": "Read upcoming calendar events from Outlook Calendar (Microsoft Graph), Google Calendar, or Apple Calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "description": "Days ahead to inspect (1-14, default 2)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reminders",
            "description": "List Apple Reminders for today, overdue, upcoming, or all.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {"type": "string", "enum": ["today", "all", "overdue", "tomorrow", "upcoming"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": "Create a new Apple Reminder (requires personal_comms='ask' and interactive approval).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Reminder title."},
                    "due": {"type": "string", "description": "Optional due date/time string."},
                    "list_name": {"type": "string", "description": "Optional reminder list name."},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_recent_messages",
            "description": "List recent Outlook inbox emails, Gmail threads (via gog), or iMessage/SMS conversations (respects personal_comms policy).",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max items (1-15, default 8)."},
                    "channel": {"type": "string", "enum": ["all", "outlook", "gmail", "imessage", "email"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_personal_message",
            "description": "Send an Outlook email, Gmail message (via gog), or iMessage/SMS after explicit interactive approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["outlook", "gmail", "imessage", "sms", "email"]},
                    "recipient": {"type": "string", "description": "Email address, phone number, or handle."},
                    "body": {"type": "string", "description": "Message body text."},
                    "subject": {"type": "string", "description": "Optional email subject."},
                },
                "required": ["channel", "recipient", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_emails",
            "description": "Search Outlook inbox/emails or list unread emails via Microsoft Graph.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional search query (leave empty for recent inbox/unread)."},
                    "limit": {"type": "integer", "description": "Max messages (1-20, default 8)."},
                    "unread_only": {"type": "boolean", "description": "Only return unread messages when query is empty."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_email",
            "description": "Read the full body of a specific Outlook email by message ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string", "description": "Outlook message ID."},
                },
                "required": ["message_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Create an Outlook Calendar event (requires personal_comms='ask' and interactive approval).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Event title."},
                    "start": {"type": "string", "description": "Start ISO datetime YYYY-MM-DDTHH:MM."},
                    "end": {"type": "string", "description": "End ISO datetime YYYY-MM-DDTHH:MM."},
                    "location": {"type": "string", "description": "Optional location or meeting link."},
                },
                "required": ["subject", "start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_briefing",
            "description": "Schedule a daily proactive briefing or spoken reminder rule at HH:MM.",
            "parameters": {
                "type": "object",
                "properties": {
                    "time_hhmm": {"type": "string", "description": "24-hour time HH:MM, e.g. 07:30."},
                    "kind": {"type": "string", "enum": ["morning", "status", "reminder"]},
                    "message": {"type": "string", "description": "Optional custom message."},
                    "enabled": {"type": "boolean"},
                },
                "required": ["time_hhmm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_proactive_rules",
            "description": "Check scheduled proactive briefing rules, quiet hours, and recent daemon alerts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trigger_briefing_now",
            "description": "Compose and deliver a live status or morning briefing now.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["morning", "status"]},
                    "speak": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notion_search",
            "description": "Search Notion pages and databases accessible to your Notion integration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text (empty lists recent pages)."},
                    "limit": {"type": "integer", "description": "Max items (1-20, default 8)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notion_read_page",
            "description": "Read a Notion page's title and text blocks by page ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "page_id": {"type": "string", "description": "Notion page UUID or ID."},
                },
                "required": ["page_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notion_append_note",
            "description": "Append a note to a Notion page or create a child note page (respects Notion write policy).",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Note body text to save in Notion."},
                    "page_id": {"type": "string", "description": "Target parent/page ID (optional if default page is set)."},
                    "title": {"type": "string", "description": "Optional child page title; omit to append blocks directly."},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obsidian_search",
            "description": "Search Markdown notes, tags, and headings in the configured Obsidian vault.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or topic to find in Obsidian."},
                    "max_hits": {"type": "integer", "description": "Max matching notes (1-20, default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obsidian_read_note",
            "description": "Read an Obsidian Markdown note by relative path or [[WikiLink]] name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note_path": {"type": "string", "description": "Relative .md path or [[WikiLink]] note title."},
                },
                "required": ["note_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obsidian_write_note",
            "description": "Create or append a Markdown note in the Obsidian vault (respects Obsidian write policy).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Note title / filename."},
                    "content": {"type": "string", "description": "Markdown body text."},
                    "folder": {"type": "string", "description": "Optional subfolder inside vault."},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags list."},
                    "append": {"type": "boolean", "description": "Append to existing note instead of overwriting."},
                },
                "required": ["title", "content"],
            },
        },
    },
]


