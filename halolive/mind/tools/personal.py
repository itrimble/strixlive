# SPDX-License-Identifier: Apache-2.0
"""Tool wrappers for personal calendar/reminders/messages and proactive briefings."""

from __future__ import annotations

from typing import Any

from halolive.mind.personal import (
    create_calendar_event,
    create_reminder,
    get_calendar_events,
    list_recent_messages,
    list_reminders,
    read_email,
    search_emails,
    send_personal_message,
)
from halolive.mind.proactive import add_proactive_rule, proactive_status, trigger_briefing_now


def schedule_briefing(time_hhmm: str, kind: str = "morning", message: str = "", enabled: bool = True) -> dict[str, Any]:
    return add_proactive_rule(time_hhmm=time_hhmm, kind=kind, message=message, enabled=enabled)


def list_proactive_rules() -> dict[str, Any]:
    return proactive_status()


__all__ = [
    "create_calendar_event",
    "create_reminder",
    "get_calendar_events",
    "list_proactive_rules",
    "list_recent_messages",
    "list_reminders",
    "read_email",
    "schedule_briefing",
    "search_emails",
    "send_personal_message",
    "trigger_briefing_now",
]
