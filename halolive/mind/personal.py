# SPDX-License-Identifier: Apache-2.0
"""Personal Calendar, Reminders, Gmail (gog), and iMessage (imsg) connectors with Mac bridge fallback."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Any

from halolive.mind.capabilities import get_approval_queue, load_capabilities
from halolive.mind.narration import set_stage_card
from halolive.mind.outlook import (
    outlook_calendar_events,
    outlook_configured,
    outlook_create_event,
    outlook_list_emails,
    outlook_read_email,
    outlook_send_email,
)


def _bridge_config() -> tuple[str, str]:
    from halolive.mind.connectors import get_mac_bridge_config

    return get_mac_bridge_config()


def _comms_policy() -> str:
    caps = load_capabilities()
    pol = str((caps.get("permissions") or {}).get("personal_comms") or "read_only").strip().lower()
    if pol not in ("off", "read_only", "ask"):
        return "read_only"
    return pol


def _run_cli(argv: list[str], *, timeout_s: float = 5.0) -> tuple[int, str, str]:
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        return cp.returncode, (cp.stdout or "").strip(), (cp.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "", f"Command timed out: {argv[0]}"
    except OSError as exc:
        return 127, "", str(exc)


def _proxy_bridge(action: str, payload: dict[str, Any], *, timeout_s: float = 6.0) -> dict[str, Any]:
    base, tok = _bridge_config()
    if not base:
        return {"ok": False, "error": "Mac companion bridge not configured"}
    hdrs: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(
        f"{base}/bridge/personal/{action}",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(data, dict):
                return data
            return {"ok": True, "result": data}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(300).decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        return {"ok": False, "error": f"Mac bridge HTTP {exc.code}: {detail or exc.reason}"}
    except Exception as exc:
        return {"ok": False, "error": f"Mac companion bridge unreachable ({type(exc).__name__}). Start bin/strixlive-companion.py on your Mac."}


def _local_available() -> dict[str, bool]:
    is_mac = platform.system().lower() == "darwin"
    return {
        "outlook_graph": outlook_configured(),
        "macos": is_mac,
        "remindctl": bool(shutil.which("remindctl")),
        "gog": bool(shutil.which("gog")),
        "imsg": bool(shutil.which("imsg")),
        "calendar_osascript": is_mac and bool(shutil.which("osascript")),
    }


def personal_status() -> dict[str, Any]:
    bridge_url, _tok = _bridge_config()
    bridge_ok = False
    bridge_info: dict[str, Any] = {}
    if bridge_url:
        try:
            req = urllib.request.Request(f"{bridge_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.2) as r:
                bridge_ok = r.status == 200
                bridge_info = json.loads(r.read().decode("utf-8", errors="replace"))
        except Exception:
            bridge_ok = False
    return {
        "ok": True,
        "policy": _comms_policy(),
        "bridge_configured": bool(bridge_url),
        "bridge_reachable": bridge_ok,
        "bridge_tools": bridge_info.get("tools") if isinstance(bridge_info, dict) else None,
        "local_clis": _local_available(),
    }


def _not_configured_msg(need: str) -> dict[str, Any]:
    return {
        "ok": False,
        "needs_setup": True,
        "error": (
            f"{need} is unavailable on this host. Set HALOLIVE_MAC_BRIDGE_URL or run bin/strixlive-companion.py on your Mac."
        ),
    }


def _local_calendar_events(days: int) -> dict[str, Any]:
    d = max(1, min(14, int(days or 2)))
    if shutil.which("gog"):
        rc, out, err = _run_cli(["gog", "calendar", "events", f"--days={d}", "--json"], timeout_s=5.0)
        if rc == 0 and out:
            try:
                parsed = json.loads(out)
                events = parsed if isinstance(parsed, list) else (parsed.get("events") or parsed.get("items") or [])
                return {"ok": True, "source": "gog", "days": d, "events": events[:15]}
            except Exception:
                pass
        elif err and ("auth" in err.lower() or "config" in err.lower()):
            return {"ok": False, "needs_auth": True, "error": f"Google Calendar needs auth: run 'gog auth login' ({err[:160]})"}

    if platform.system().lower() == "darwin" and shutil.which("osascript"):
        script = (
            'tell application "Calendar"\n'
            "  set out to {}\n"
            "  set startD to (current date)\n"
            f"  set endD to startD + ({d} * days)\n"
            "  repeat with cal in calendars\n"
            "    set evs to (every event of cal whose start date >= startD and start date <= endD)\n"
            "    repeat with e in evs\n"
            '      copy ((summary of e) & "|" & ((start date of e) as string)) to end of out\n'
            "      if (count of out) >= 12 then exit repeat\n"
            "    end repeat\n"
            "    if (count of out) >= 12 then exit repeat\n"
            "  end repeat\n"
            "  return out\n"
            "end tell"
        )
        rc, out, err = _run_cli(["osascript", "-e", script], timeout_s=6.0)
        if rc == 0:
            items = []
            for row in [x.strip() for x in out.split(",") if x.strip()]:
                if "|" in row:
                    title, st = row.split("|", 1)
                    items.append({"title": title.strip(), "start": st.strip()})
                else:
                    items.append({"title": row, "start": ""})
            return {"ok": True, "source": "apple_calendar", "days": d, "events": items}
        return {"ok": False, "error": err or "Apple Calendar unavailable"}

    return _not_configured_msg("Outlook Calendar / Calendar access")


def get_calendar_events(days: int = 2) -> dict[str, Any]:
    pol = _comms_policy()
    if pol == "off":
        return {"ok": False, "blocked": True, "error": "Personal comms/calendar access is disabled in Access settings"}
    if outlook_configured():
        return outlook_calendar_events(days=days)
    bridge_url, _ = _bridge_config()
    if bridge_url:
        return _proxy_bridge("calendar", {"days": max(1, min(14, int(days or 2)))})
    return _local_calendar_events(days)


def create_calendar_event(subject: str, start: str, end: str, location: str = "") -> dict[str, Any]:
    clean_subj = str(subject or "").strip()
    if not clean_subj or not str(start or "").strip() or not str(end or "").strip():
        return {"ok": False, "error": "subject, start, and end ISO datetimes are required"}
    pol = _comms_policy()
    if pol != "ask":
        return {
            "ok": False,
            "blocked": True,
            "error": f"Creating calendar events requires Personal Comms policy 'ask' (currently '{pol}').",
        }
    approval = get_approval_queue().request_approval(
        "create_calendar_event",
        f"Create Outlook calendar event: {clean_subj} ({start} to {end})",
        source="personal",
        arguments={"subject": clean_subj, "start": start, "end": end, "location": location},
        timeout_s=45.0,
    )
    if not approval.get("approved"):
        return {"ok": False, "blocked": True, "approval": approval, "error": f"Event creation denied ({approval.get('reason', 'rejected')})"}
    if outlook_configured():
        res = outlook_create_event(clean_subj, start, end, location=location)
    else:
        bridge_url, _ = _bridge_config()
        if bridge_url:
            res = _proxy_bridge("create_event", {"subject": clean_subj, "start": start, "end": end, "location": location})
        else:
            res = _not_configured_msg("Outlook Calendar")
    if res.get("ok"):
        set_stage_card("personal", "Event Scheduled", f"{clean_subj}\n{start} -> {end}")
    return res


def _local_list_reminders(filter_kind: str = "today") -> dict[str, Any]:
    fk = str(filter_kind or "today").strip().lower()
    if fk not in ("today", "all", "overdue", "tomorrow", "upcoming"):
        fk = "today"
    if not shutil.which("remindctl"):
        return _not_configured_msg("Apple Reminders (remindctl)")
    rc, out, err = _run_cli(["remindctl", fk, "--json"], timeout_s=4.5)
    if rc != 0:
        if "authorize" in err.lower() or "denied" in err.lower() or "not determined" in err.lower():
            return {"ok": False, "needs_auth": True, "error": "Apple Reminders needs permission: run 'remindctl authorize' on Mac."}
        return {"ok": False, "error": err or out or "remindctl failed"}
    try:
        rows = json.loads(out) if out else []
    except Exception:
        rows = []
    items = [
        {
            "id": r.get("id"),
            "title": str(r.get("title") or "")[:140],
            "due": r.get("dueDate") or r.get("due"),
            "list": r.get("list") or r.get("listName"),
            "completed": bool(r.get("isCompleted") or r.get("completed")),
        }
        for r in (rows if isinstance(rows, list) else [])[:20]
        if isinstance(r, dict)
    ]
    return {"ok": True, "source": "remindctl", "filter": fk, "count": len(items), "reminders": items}


def list_reminders(filter_kind: str = "today") -> dict[str, Any]:
    pol = _comms_policy()
    if pol == "off":
        return {"ok": False, "blocked": True, "error": "Personal comms/reminders access is disabled in Access settings"}
    bridge_url, _ = _bridge_config()
    if bridge_url:
        return _proxy_bridge("reminders", {"filter": filter_kind})
    return _local_list_reminders(filter_kind)


def create_reminder(title: str, due: str = "", list_name: str = "") -> dict[str, Any]:
    clean_title = str(title or "").strip()
    if not clean_title:
        return {"ok": False, "error": "title is required"}
    pol = _comms_policy()
    if pol in ("off", "read_only"):
        return {
            "ok": False,
            "blocked": True,
            "error": f"Creating reminders is blocked while Personal Comms policy is '{pol}'. Set to 'ask' in Access settings.",
        }
    approval = get_approval_queue().request_approval(
        "create_reminder",
        f"Create reminder: {clean_title}" + (f" (due {due})" if due else ""),
        source="personal",
        arguments={"title": clean_title, "due": due, "list_name": list_name},
        timeout_s=45.0,
    )
    if not approval.get("approved"):
        return {"ok": False, "blocked": True, "approval": approval, "error": f"Reminder creation denied ({approval.get('reason', 'rejected')})"}

    bridge_url, _ = _bridge_config()
    if bridge_url:
        res = _proxy_bridge("create_reminder", {"title": clean_title, "due": due, "list_name": list_name})
    elif not shutil.which("remindctl"):
        return _not_configured_msg("Apple Reminders (remindctl)")
    else:
        argv = ["remindctl", "add", clean_title]
        if list_name.strip():
            argv.extend(["--list", list_name.strip()])
        if due.strip():
            argv.extend(["--due", due.strip()])
        argv.append("--json")
        rc, out, err = _run_cli(argv, timeout_s=5.0)
        if rc != 0:
            return {"ok": False, "error": err or out or "remindctl add failed"}
        res = {"ok": True, "source": "remindctl", "title": clean_title, "raw": out[:300]}

    if res.get("ok"):
        set_stage_card("personal", "Reminder Added", clean_title + (f" · Due: {due}" if due else ""))
    return res


def _local_recent_messages(limit: int = 8, channel: str = "all") -> dict[str, Any]:
    cap = max(1, min(15, int(limit or 8)))
    ch = str(channel or "all").strip().lower()
    messages: list[dict[str, Any]] = []
    errors: list[str] = []

    if ch in ("all", "imessage", "sms") and shutil.which("imsg"):
        rc, out, err = _run_cli(["imsg", "chats", "--limit", str(cap), "--json"], timeout_s=4.5)
        if rc == 0 and out:
            for line in out.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        messages.append({"channel": "imessage", **item})
                except Exception:
                    pass
        elif err:
            errors.append(f"imsg: {err[:120]}")

    if ch in ("all", "email", "gmail") and shutil.which("gog"):
        rc, out, err = _run_cli(["gog", "gmail", "search", "in:inbox", f"--max={cap}", "--json"], timeout_s=5.0)
        if rc == 0 and out:
            try:
                parsed = json.loads(out)
                rows = parsed if isinstance(parsed, list) else (parsed.get("threads") or parsed.get("messages") or [])
                for item in rows[:cap]:
                    if isinstance(item, dict):
                        messages.append({"channel": "gmail", **item})
            except Exception:
                pass
        elif err:
            errors.append(f"gog: {err[:120]}")

    if not messages and not shutil.which("imsg") and not shutil.which("gog"):
        return _not_configured_msg("Outlook / Messages (imsg, gog)")
    return {"ok": bool(messages) or not errors, "channel": ch, "count": len(messages[:cap]), "messages": messages[:cap], "notes": errors}


def list_recent_messages(limit: int = 8, channel: str = "all") -> dict[str, Any]:
    pol = _comms_policy()
    if pol == "off":
        return {"ok": False, "blocked": True, "error": "Personal comms access is disabled in Access settings"}
    ch = str(channel or "all").strip().lower()
    cap = max(1, min(15, int(limit or 8)))
    if ch in ("all", "outlook", "email") and outlook_configured():
        ol = outlook_list_emails(limit=cap)
        if ch in ("outlook", "email") or not _bridge_config()[0]:
            return ol
    bridge_url, _ = _bridge_config()
    if bridge_url:
        return _proxy_bridge("messages", {"limit": limit, "channel": channel})
    if outlook_configured() and ch in ("all", "outlook", "email"):
        return outlook_list_emails(limit=cap)
    return _local_recent_messages(limit=limit, channel=channel)


def search_emails(query: str = "", limit: int = 8, unread_only: bool = False) -> dict[str, Any]:
    pol = _comms_policy()
    if pol == "off":
        return {"ok": False, "blocked": True, "error": "Personal comms access is disabled in Access settings"}
    if outlook_configured():
        return outlook_list_emails(limit=limit, unread_only=unread_only, query=query)
    bridge_url, _ = _bridge_config()
    if bridge_url:
        return _proxy_bridge("search_emails", {"query": query, "limit": limit, "unread_only": unread_only})
    return _not_configured_msg("Outlook Mail")


def read_email(message_id: str) -> dict[str, Any]:
    pol = _comms_policy()
    if pol == "off":
        return {"ok": False, "blocked": True, "error": "Personal comms access is disabled in Access settings"}
    if outlook_configured():
        return outlook_read_email(message_id)
    bridge_url, _ = _bridge_config()
    if bridge_url:
        return _proxy_bridge("read_email", {"message_id": message_id})
    return _not_configured_msg("Outlook Mail")


def send_personal_message(channel: str, recipient: str, body: str, subject: str = "") -> dict[str, Any]:
    ch = str(channel or "").strip().lower()
    rec = str(recipient or "").strip()
    msg = str(body or "").strip()
    if not ch or not rec or not msg:
        return {"ok": False, "error": "channel, recipient, and body are required"}
    if ch not in ("outlook", "imessage", "sms", "email", "gmail"):
        return {"ok": False, "error": "channel must be outlook, imessage, sms, email, or gmail"}

    pol = _comms_policy()
    if pol != "ask":
        return {
            "ok": False,
            "blocked": True,
            "error": f"Sending messages requires Personal Comms policy 'ask' (currently '{pol}').",
        }

    approval = get_approval_queue().request_approval(
        "send_personal_message",
        f"Send {ch} to {rec}: {msg[:120]}",
        source="personal",
        arguments={"channel": ch, "recipient": rec, "subject": subject, "body": msg[:320]},
        timeout_s=45.0,
    )
    if not approval.get("approved"):
        return {"ok": False, "blocked": True, "approval": approval, "error": f"Message send denied ({approval.get('reason', 'rejected')})"}

    bridge_url, _ = _bridge_config()
    if ch in ("outlook", "email") and outlook_configured():
        res = outlook_send_email(rec, subject or "Message from StrixLive", msg)
    elif bridge_url:
        res = _proxy_bridge("send_message", {"channel": ch, "recipient": rec, "body": msg, "subject": subject})
    elif ch in ("imessage", "sms"):
        if not shutil.which("imsg"):
            return _not_configured_msg("imsg")
        rc, out, err = _run_cli(["imsg", "send", "--to", rec, "--text", msg], timeout_s=6.0)
        res = {"ok": rc == 0, "channel": ch, "recipient": rec, "output": out[:200], **({"error": err} if rc != 0 else {})}
    elif ch == "outlook":
        return _not_configured_msg("Outlook Mail")
    else:
        if not shutil.which("gog"):
            return _not_configured_msg("Outlook / gog")
        argv = ["gog", "gmail", "send", "--to", rec, "--subject", subject or "Message from StrixLive", "--body", msg]
        rc, out, err = _run_cli(argv, timeout_s=6.0)
        res = {"ok": rc == 0, "channel": "gmail", "recipient": rec, "output": out[:200], **({"error": err} if rc != 0 else {})}

    if res.get("ok"):
        set_stage_card("personal", f"Sent ({ch})", f"To: {rec}\n{msg[:200]}")
    return res
