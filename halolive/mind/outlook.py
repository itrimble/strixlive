# SPDX-License-Identifier: Apache-2.0
"""Microsoft Graph API connector for Outlook Mail & Calendar (compatible with ~/.outlook-mcp/)."""

from __future__ import annotations

import datetime as _dt
import html
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_GRAPH_BASE = "https://graph.microsoft.com/v1.0"
_HTML_STRIP_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)


def outlook_dir() -> Path:
    raw = os.environ.get("HALOLIVE_OUTLOOK_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".outlook-mcp"


def _read_json_file(p: Path) -> dict[str, Any]:
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_auth_state() -> dict[str, Any]:
    d = outlook_dir()
    cfg = _read_json_file(d / "config.json")
    creds = _read_json_file(d / "credentials.json")
    client_id = str(os.environ.get("OUTLOOK_CLIENT_ID") or cfg.get("client_id") or "").strip()
    client_secret = str(os.environ.get("OUTLOOK_CLIENT_SECRET") or cfg.get("client_secret") or "").strip()
    tenant = str(os.environ.get("OUTLOOK_TENANT_ID") or cfg.get("tenant_id") or "common").strip() or "common"
    access_token = str(os.environ.get("OUTLOOK_ACCESS_TOKEN") or creds.get("access_token") or "").strip()
    refresh_token = str(os.environ.get("OUTLOOK_REFRESH_TOKEN") or creds.get("refresh_token") or "").strip()
    return {
        "dir": d,
        "cfg": cfg,
        "creds": creds,
        "client_id": client_id,
        "client_secret": client_secret,
        "tenant": tenant,
        "access_token": access_token,
        "refresh_token": refresh_token,
    }


def outlook_configured() -> bool:
    """Return True when Outlook Graph credentials or OAuth tokens are present."""
    st = _load_auth_state()
    if st["access_token"]:
        return True
    return bool(st["client_id"] and st["refresh_token"])


def outlook_config_summary() -> dict[str, Any]:
    """Return non-secret Outlook OAuth configuration summary for UI display."""
    st = _load_auth_state()
    cid = st["client_id"]
    masked = f"{cid[:6]}…{cid[-4:]}" if len(cid) >= 12 else ("set" if cid else "")
    has_tokens = bool(st["access_token"] or (cid and st["refresh_token"]))
    return {
        "has_client_id": bool(cid),
        "client_id_preview": masked,
        "has_secret": bool(st["client_secret"]),
        "tenant_id": st["tenant"],
        "has_tokens": has_tokens,
        "dir": str(st["dir"]),
    }


def outlook_save_config(client_id: str, client_secret: str = "", tenant_id: str = "common") -> dict[str, Any]:
    """Save Azure App Registration client_id/tenant/secret cleanly to ~/.outlook-mcp/config.json."""
    cid = str(client_id or "").strip()
    if not cid:
        return {"ok": False, "error": "client_id is required"}
    ten = str(tenant_id or "").strip() or "common"
    sec = str(client_secret or "").strip()
    d = outlook_dir()
    cfg_path = d / "config.json"
    existing = _read_json_file(cfg_path)
    if not sec and existing.get("client_secret"):
        sec = str(existing["client_secret"])
    payload: dict[str, Any] = {"client_id": cid, "tenant_id": ten}
    if sec:
        payload["client_secret"] = sec
    _write_creds_atomic(cfg_path, payload)
    return {"ok": True, **outlook_config_summary()}


_OUTLOOK_SCOPES = (
    "https://graph.microsoft.com/Mail.ReadWrite "
    "https://graph.microsoft.com/Mail.Send "
    "https://graph.microsoft.com/Calendars.ReadWrite offline_access"
)


def outlook_auth_url(redirect_uri: str = "http://localhost") -> dict[str, Any]:
    """Build browser OAuth2 authorization URL using saved client_id & tenant."""
    st = _load_auth_state()
    if not st["client_id"]:
        return {"ok": False, "error": "Save an Azure App Client ID first"}
    redir = str(redirect_uri or "").strip() or "http://localhost"
    qs = urllib.parse.urlencode(
        {
            "client_id": st["client_id"],
            "response_type": "code",
            "redirect_uri": redir,
            "scope": _OUTLOOK_SCOPES,
            "response_mode": "query",
        }
    )
    url = f"https://login.microsoftonline.com/{urllib.parse.quote(st['tenant'])}/oauth2/v2.0/authorize?{qs}"
    return {"ok": True, "auth_url": url, "redirect_uri": redir}


def outlook_exchange_code(code_or_url: str, redirect_uri: str = "http://localhost") -> dict[str, Any]:
    """Exchange OAuth2 authorization code (or full pasted redirect URL) for Graph tokens."""
    st = _load_auth_state()
    if not st["client_id"]:
        return {"ok": False, "error": "Save an Azure App Client ID first"}
    raw = str(code_or_url or "").strip()
    if not raw:
        return {"ok": False, "error": "Authorization code or redirect URL is required"}
    code = raw
    if "code=" in raw:
        parsed = urllib.parse.urlparse(raw)
        q = urllib.parse.parse_qs(parsed.query)
        code = str((q.get("code") or [""])[0] or "")
        if not code:
            m = re.search(r"[?&]code=([^&]+)", raw)
            if m:
                code = urllib.parse.unquote(m.group(1))
    if not code:
        return {"ok": False, "error": "Could not extract authorization code from input"}

    redir = str(redirect_uri or "").strip() or "http://localhost"
    form: dict[str, str] = {
        "client_id": st["client_id"],
        "code": code,
        "redirect_uri": redir,
        "grant_type": "authorization_code",
        "scope": _OUTLOOK_SCOPES,
    }
    if st["client_secret"]:
        form["client_secret"] = st["client_secret"]
    token_url = f"https://login.microsoftonline.com/{urllib.parse.quote(st['tenant'])}/oauth2/v2.0/token"
    req = urllib.request.Request(
        token_url,
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(400).decode("utf-8", errors="replace")
        except Exception:
            detail = str(exc.reason)
        return {"ok": False, "error": f"Token exchange HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {"ok": False, "error": f"Token exchange failed: {type(exc).__name__}"}

    if not data.get("access_token"):
        return {"ok": False, "error": str(data.get("error_description") or "No access_token returned")}
    _write_creds_atomic(st["dir"] / "credentials.json", data)
    return {"ok": True, "status": "connected", **outlook_config_summary()}


def outlook_start_device_code() -> dict[str, Any]:
    """Initiate OAuth2 device-code flow (no az CLI needed)."""
    st = _load_auth_state()
    if not st["client_id"]:
        return {"ok": False, "error": "Save an Azure App Client ID first"}
    url = f"https://login.microsoftonline.com/{urllib.parse.quote(st['tenant'])}/oauth2/v2.0/devicecode"
    form = {"client_id": st["client_id"], "scope": _OUTLOOK_SCOPES}
    req = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(400).decode("utf-8", errors="replace")
        except Exception:
            detail = str(exc.reason)
        return {"ok": False, "error": f"Device code HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {"ok": False, "error": f"Device code failed: {type(exc).__name__}"}
    return {
        "ok": True,
        "verification_uri": str(data.get("verification_uri") or "https://microsoft.com/devicelogin"),
        "user_code": str(data.get("user_code") or ""),
        "device_code": str(data.get("device_code") or ""),
        "interval": int(data.get("interval") or 5),
        "expires_in": int(data.get("expires_in") or 900),
        "message": str(data.get("message") or ""),
    }


def outlook_poll_device_code(device_code: str) -> dict[str, Any]:
    """Poll OAuth2 token endpoint once for a pending device_code flow."""
    dc = str(device_code or "").strip()
    if not dc:
        return {"ok": False, "error": "device_code is required"}
    st = _load_auth_state()
    if not st["client_id"]:
        return {"ok": False, "error": "Missing Azure App Client ID"}
    form: dict[str, str] = {
        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        "client_id": st["client_id"],
        "device_code": dc,
    }
    if st["client_secret"]:
        form["client_secret"] = st["client_secret"]
    url = f"https://login.microsoftonline.com/{urllib.parse.quote(st['tenant'])}/oauth2/v2.0/token"
    req = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read(400).decode("utf-8", errors="replace")
            parsed = json.loads(body)
        except Exception:
            parsed = {}
        err_code = str(parsed.get("error") or "")
        if err_code in ("authorization_pending", "slow_down"):
            return {"ok": True, "status": "pending", "retry_reason": err_code}
        return {"ok": False, "error": str(parsed.get("error_description") or body or f"HTTP {exc.code}")}
    except Exception as exc:
        return {"ok": False, "error": f"Device poll failed: {type(exc).__name__}"}

    if data.get("access_token"):
        _write_creds_atomic(st["dir"] / "credentials.json", data)
        return {"ok": True, "status": "connected", **outlook_config_summary()}
    return {"ok": False, "error": str(data.get("error_description") or "No access_token in response")}


def outlook_test_connection() -> dict[str, Any]:
    """Verify Microsoft Graph connectivity and return Inbox totals."""
    res = _graph_request("GET", "/me/mailFolders/inbox", params={"$select": "displayName,totalItemCount,unreadItemCount"})
    if not res.get("ok"):
        return res
    d = res.get("data") or {}
    return {
        "ok": True,
        "status": "connected",
        "folder": str(d.get("displayName") or "Inbox"),
        "total": int(d.get("totalItemCount") or 0),
        "unread": int(d.get("unreadItemCount") or 0),
    }


def outlook_disconnect(*, clear_config: bool = False) -> dict[str, Any]:
    """Remove saved Outlook OAuth tokens (and optionally app config)."""
    d = outlook_dir()
    removed_creds = False
    removed_cfg = False
    for fname, flag in (("credentials.json", "creds"), ("config.json", "cfg")):
        if fname == "config.json" and not clear_config:
            continue
        p = d / fname
        if p.is_file():
            p.unlink()
            if flag == "creds":
                removed_creds = True
            else:
                removed_cfg = True
    return {"ok": True, "disconnected": True, "removed_credentials": removed_creds, "removed_config": removed_cfg}


def _write_creds_atomic(creds_path: Path, payload: dict[str, Any]) -> None:
    creds_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = creds_path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, creds_path)
    try:
        os.chmod(creds_path, 0o600)
    except OSError:
        pass


def _refresh_access_token() -> dict[str, Any]:
    with _LOCK:
        st = _load_auth_state()
        if not (st["client_id"] and st["refresh_token"]):
            return {"ok": False, "error": "Missing client_id or refresh_token in ~/.outlook-mcp/"}
        form: dict[str, str] = {
            "client_id": st["client_id"],
            "refresh_token": st["refresh_token"],
            "grant_type": "refresh_token",
            "scope": (
                "https://graph.microsoft.com/Mail.ReadWrite "
                "https://graph.microsoft.com/Mail.Send "
                "https://graph.microsoft.com/Calendars.ReadWrite offline_access"
            ),
        }
        if st["client_secret"]:
            form["client_secret"] = st["client_secret"]
        token_url = f"https://login.microsoftonline.com/{urllib.parse.quote(st['tenant'])}/oauth2/v2.0/token"
        req = urllib.request.Request(
            token_url,
            data=urllib.parse.urlencode(form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(320).decode("utf-8", errors="replace")
            except Exception:
                detail = str(exc.reason)
            return {"ok": False, "error": f"Token refresh HTTP {exc.code}: {detail}"}
        except Exception as exc:
            return {"ok": False, "error": f"Token refresh failed: {type(exc).__name__}"}

        new_tok = str(data.get("access_token") or "").strip()
        if not new_tok:
            return {"ok": False, "error": str(data.get("error_description") or "No access_token in refresh response")}

        merged = dict(st["creds"])
        merged.update(data)
        merged["access_token"] = new_tok
        if not merged.get("refresh_token") and st["refresh_token"]:
            merged["refresh_token"] = st["refresh_token"]
        if (st["dir"] / "config.json").is_file() or (st["dir"] / "credentials.json").is_file():
            _write_creds_atomic(st["dir"] / "credentials.json", merged)
        return {"ok": True, "access_token": new_tok}


def _strip_html_body(raw: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", str(raw or ""))
    plain = _HTML_STRIP_RE.sub(" ", html.unescape(cleaned))
    collapsed = re.sub(r"\s+", " ", plain).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", collapsed)


def _graph_request(
    method: str,
    path_or_url: str,
    *,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    st = _load_auth_state()
    token = st["access_token"]
    if not token and st["client_id"] and st["refresh_token"]:
        ref = _refresh_access_token()
        if not ref.get("ok"):
            return {"ok": False, "needs_auth": True, "error": str(ref.get("error") or "Outlook token refresh failed")}
        token = str(ref["access_token"])
    if not token:
        return {
            "ok": False,
            "needs_auth": True,
            "error": "Outlook not configured. Run ~/.gemini/skills/outlook/scripts/outlook-setup.sh to create ~/.outlook-mcp/.",
        }

    url = path_or_url if path_or_url.startswith("https://") else f"{_GRAPH_BASE}/{path_or_url.lstrip('/')}"
    if params:
        qs = urllib.parse.urlencode(params, safe=",$()'")
        url = f"{url}&{qs}" if "?" in url else f"{url}?{qs}"

    for attempt in range(2):
        hdrs: dict[str, str] = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            **(extra_headers or {}),
        }
        data_bytes: bytes | None = None
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
            data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data_bytes, headers=hdrs, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace").strip()
                if not raw_text:
                    return {"ok": True, "status": int(resp.status)}
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    return {"ok": True, "data": parsed}
                return {"ok": True, "data": {"value": parsed}}
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and attempt == 0 and st["client_id"] and st["refresh_token"]:
                ref = _refresh_access_token()
                if ref.get("ok"):
                    token = str(ref["access_token"])
                    continue
                return {"ok": False, "needs_auth": True, "error": str(ref.get("error") or "Outlook auth expired")}
            detail = ""
            try:
                err_body = exc.read(400).decode("utf-8", errors="replace")
                err_json = json.loads(err_body)
                detail = str(((err_json.get("error") or {}).get("message")) or err_body)
            except Exception:
                detail = str(exc.reason)
            return {"ok": False, "status": int(exc.code), "error": f"Outlook Graph HTTP {exc.code}: {detail[:220]}"}
        except Exception as exc:
            return {"ok": False, "error": f"Outlook Graph request failed ({type(exc).__name__}): {exc}"}
    return {"ok": False, "error": "Outlook Graph request failed"}


def _local_tz_name() -> str:
    return os.environ.get("HALOLIVE_TIMEZONE", "America/Chicago").strip() or "America/Chicago"


def outlook_calendar_events(days: int = 2, max_items: int = 15) -> dict[str, Any]:
    """Read upcoming Outlook Calendar events via Microsoft Graph /me/calendarView."""
    d = max(1, min(14, int(days or 2)))
    cap = max(1, min(25, int(max_items or 15)))
    now_utc = _dt.datetime.now(_dt.timezone.utc)
    end_utc = now_utc + _dt.timedelta(days=d)
    res = _graph_request(
        "GET",
        "/me/calendarView",
        params={
            "startDateTime": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endDateTime": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "$top": str(cap),
            "$orderby": "start/dateTime",
            "$select": "id,subject,start,end,location,isOnlineMeeting,onlineMeetingUrl,organizer",
        },
        extra_headers={"Prefer": f'outlook.timezone="{_local_tz_name()}"'},
    )
    if not res.get("ok"):
        return res
    rows = (res.get("data") or {}).get("value") or []
    events = []
    for ev in rows[:cap]:
        if not isinstance(ev, dict):
            continue
        start_obj = ev.get("start") or {}
        end_obj = ev.get("end") or {}
        loc_obj = ev.get("location") or {}
        org_obj = ((ev.get("organizer") or {}).get("emailAddress") or {})
        events.append(
            {
                "id": str(ev.get("id") or ""),
                "title": str(ev.get("subject") or "(No Title)")[:140],
                "start": str(start_obj.get("dateTime") or "")[:19],
                "end": str(end_obj.get("dateTime") or "")[:19],
                "timezone": str(start_obj.get("timeZone") or _local_tz_name()),
                "location": str(loc_obj.get("displayName") or "")[:100],
                "organizer": str(org_obj.get("name") or org_obj.get("address") or "")[:80],
            }
        )
    return {"ok": True, "source": "outlook_graph", "days": d, "count": len(events), "events": events}


def outlook_create_event(subject: str, start_iso: str, end_iso: str, location: str = "") -> dict[str, Any]:
    """Create a calendar event in the user's Outlook calendar."""
    clean_subj = str(subject or "").strip()
    if not clean_subj or not start_iso.strip() or not end_iso.strip():
        return {"ok": False, "error": "subject, start, and end ISO datetimes are required"}
    tz = _local_tz_name()
    body: dict[str, Any] = {
        "subject": clean_subj[:180],
        "start": {"dateTime": start_iso.strip(), "timeZone": tz},
        "end": {"dateTime": end_iso.strip(), "timeZone": tz},
    }
    if location.strip():
        body["location"] = {"displayName": location.strip()[:140]}
    res = _graph_request("POST", "/me/events", payload=body)
    if not res.get("ok"):
        return res
    ev = res.get("data") or {}
    return {
        "ok": True,
        "source": "outlook_graph",
        "id": str(ev.get("id") or ""),
        "subject": str(ev.get("subject") or clean_subj),
        "start": ((ev.get("start") or {}).get("dateTime") or start_iso),
        "end": ((ev.get("end") or {}).get("dateTime") or end_iso),
    }


def outlook_list_emails(limit: int = 8, unread_only: bool = False, query: str = "") -> dict[str, Any]:
    """List or search Outlook inbox/messages via Microsoft Graph."""
    cap = max(1, min(20, int(limit or 8)))
    q = str(query or "").strip()
    params: dict[str, str] = {
        "$top": str(cap),
        "$select": "id,subject,from,receivedDateTime,isRead,bodyPreview",
    }
    if q:
        safe_q = q.replace('"', "")
        params["$search"] = f'"{safe_q}"'
        endpoint = "/me/messages"
        extra = {"ConsistencyLevel": "eventual"}
    else:
        endpoint = "/me/mailFolders/inbox/messages"
        params["$orderby"] = "receivedDateTime desc"
        if unread_only:
            params["$filter"] = "isRead eq false"
        extra = None

    res = _graph_request("GET", endpoint, params=params, extra_headers=extra)
    if not res.get("ok"):
        return res
    rows = (res.get("data") or {}).get("value") or []
    items = []
    for m in rows[:cap]:
        if not isinstance(m, dict):
            continue
        frm = (m.get("from") or {}).get("emailAddress") or {}
        items.append(
            {
                "channel": "outlook",
                "id": str(m.get("id") or ""),
                "subject": str(m.get("subject") or "(No Subject)")[:140],
                "from": str(frm.get("address") or frm.get("name") or "")[:100],
                "from_name": str(frm.get("name") or "")[:80],
                "received_at": str(m.get("receivedDateTime") or "")[:19],
                "is_read": bool(m.get("isRead", True)),
                "snippet": str(m.get("bodyPreview") or "").strip()[:240],
            }
        )
    return {"ok": True, "source": "outlook_graph", "count": len(items), "messages": items}


def outlook_read_email(message_id: str) -> dict[str, Any]:
    """Fetch full decoded email subject/sender/body for a specific Outlook message ID."""
    mid = str(message_id or "").strip()
    if not mid:
        return {"ok": False, "error": "message_id is required"}
    res = _graph_request(
        "GET",
        f"/me/messages/{urllib.parse.quote(mid, safe='')}",
        params={"$select": "id,subject,from,toRecipients,receivedDateTime,isRead,body"},
    )
    if not res.get("ok"):
        return res
    m = res.get("data") or {}
    frm = (m.get("from") or {}).get("emailAddress") or {}
    to_list = [
        str(((r.get("emailAddress") or {}).get("address")) or "")
        for r in (m.get("toRecipients") or [])
        if isinstance(r, dict)
    ]
    body_obj = m.get("body") or {}
    content_type = str(body_obj.get("contentType") or "text").lower()
    raw_body = str(body_obj.get("content") or "")
    plain_body = _strip_html_body(raw_body) if content_type == "html" else raw_body.strip()
    return {
        "ok": True,
        "source": "outlook_graph",
        "id": str(m.get("id") or mid),
        "subject": str(m.get("subject") or ""),
        "from": str(frm.get("address") or frm.get("name") or ""),
        "from_name": str(frm.get("name") or ""),
        "to": [x for x in to_list if x],
        "received_at": str(m.get("receivedDateTime") or ""),
        "is_read": bool(m.get("isRead", True)),
        "body": plain_body[:3500],
    }


def outlook_send_email(recipient: str, subject: str, body: str) -> dict[str, Any]:
    """Send an Outlook email via Microsoft Graph /me/sendMail."""
    rec = str(recipient or "").strip()
    msg_body = str(body or "").strip()
    subj = str(subject or "").strip() or "Message from StrixLive"
    if not rec or not msg_body:
        return {"ok": False, "error": "recipient and body are required"}
    payload = {
        "message": {
            "subject": subj[:200],
            "body": {"contentType": "Text", "content": msg_body},
            "toRecipients": [{"emailAddress": {"address": rec}}],
        },
        "saveToSentItems": True,
    }
    res = _graph_request("POST", "/me/sendMail", payload=payload)
    if not res.get("ok"):
        return res
    return {"ok": True, "source": "outlook_graph", "channel": "outlook", "recipient": rec, "subject": subj}
