# SPDX-License-Identifier: Apache-2.0
"""Live world, memory, avatar, telemetry, and developer tools for Halo Live's local LLM."""

from __future__ import annotations

from halolive.mind.knowledge import (
    notion_append_note,
    notion_read_page,
    notion_search,
    obsidian_read_note,
    obsidian_search,
    obsidian_write_note,
)
from halolive.mind.memory import forget_fact, recall_memory, remember_fact, set_session_private
from .avatar import get_runtime_backend, play_gesture, register_runtime_backend, set_mood, switch_entity
from .common import (
    DEFAULT_HOME_LAT,
    DEFAULT_HOME_LOCATION,
    DEFAULT_HOME_LON,
    DEFAULT_HOME_TZ,
    USER_AGENT,
    US_STATES,
    WMO_CODES,
    _http_get_json,
    _http_post_json,
    _strip_html,
)
from .projects import (
    _DENY_DIR_NAMES,
    _DENY_SUBSTRINGS,
    _DENY_SUFFIXES,
    _is_denied_path,
    _python_search_projects,
    _rg_common_flags,
    _run_rg_targets,
    _safe_resolve,
    list_projects,
    projects_root,
    read_project_file,
    search_projects,
)
from .registry import all_tool_schemas, execute_tool, tools_stack_summary
from .schemas import TOOL_SCHEMAS
from .search import (
    _PublicRedirectHandler,
    _extract_youtube_id,
    _http_get_text,
    _is_default_gonzales_la,
    _is_public_ip,
    _parse_obfuscated_ipv4,
    _query_nominatim,
    _search_api_fallback,
    _search_ddgs,
    _search_env_provider,
    _validate_public_url,
    clear_exhausted_providers,
    exhausted_search_providers,
    fetch_url,
    find_local_places,
    geocode_location,
    get_weather,
    search_brave,
    search_exa,
    search_serper,
    search_tavily,
    web_search,
)
from .telemetry import (
    _ANSI_ESCAPE_RE,
    _HOST_RE,
    _RECENT_LATENCIES_MS,
    _collect_local_lab_metrics,
    _collect_remote_lab_metrics,
    _parse_amdgpu_top_json,
    _parse_lab_gpu_text,
    _parse_proc_meminfo,
    _parse_rocm_smi_json,
    _read_proc_meminfo,
    _run_cmd_capture,
    get_lab_status,
    get_latency_history,
    record_turn_latency,
)
from .timers import (
    _TIMERS,
    cancel_timer,
    clear_all_timers,
    list_timers,
    set_timer,
    set_timer_speak_callback,
)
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
