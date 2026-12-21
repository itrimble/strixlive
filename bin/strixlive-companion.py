#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""macOS Personal & Screen Companion Daemon for StrixLive.

Runs on Ian's Mac and optionally exposes an authenticated local/tailnet HTTP bridge for:
- Calendar (Google `gog calendar` or Apple Calendar via `osascript`)
- Reminders (`remindctl`)
- iMessage / SMS (`imsg`) & Gmail (`gog gmail`)
- Continuous background screen frame streaming (`screencapture` -> `/v1/local/screen/frame`)
- VBD Voice dictation relay (`~/.voice-stack` -> `/v1/vbd/dictate`)

Usage:
  python3 bin/strixlive-companion.py --strix-url http://strix1:8790 --share-screen --port 8796
"""

from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from halolive.mind.outlook import (
    outlook_calendar_events,
    outlook_configured,
    outlook_create_event,
    outlook_list_emails,
    outlook_read_email,
    outlook_send_email,
)
from halolive.mind.personal import (
    _local_available,
    _local_calendar_events,
    _local_list_reminders,
    _local_recent_messages,
    _run_cli,
)


def _front_window_info() -> tuple[str, str]:
    script = (
        'tell application "System Events"\n'
        "  set fp to first application process whose frontmost is true\n"
        "  set appName to name of fp\n"
        "  set winTitle to \"\"\n"
        "  try\n"
        "    set winTitle to name of front window of fp\n"
        "  end try\n"
        '  return appName & "|" & winTitle\n'
        "end tell"
    )
    rc, out, _ = _run_cli(["osascript", "-e", script], timeout_s=2.0)
    if rc == 0 and "|" in out:
        a, w = out.split("|", 1)
        return a.strip(), w.strip()
    return "", ""


def _capture_screen_jpeg_b64() -> str | None:
    with tempfile.TemporaryDirectory(prefix="strix_scr_") as td:
        raw_png = str(Path(td) / "screen.jpg")
        rc, _, _ = _run_cli(["screencapture", "-x", "-t", "jpg", raw_png], timeout_s=3.0)
        if rc != 0 or not Path(raw_png).is_file():
            return None
        # Downscale cleanly with sips to max 1280px wide to keep payloads small
        _run_cli(["sips", "-Z", "1280", raw_png], timeout_s=3.0)
        data = Path(raw_png).read_bytes()
        return base64.b64encode(data).decode("ascii")


def _post_json(url: str, payload: dict[str, Any], *, token: str = "", timeout_s: float = 4.0) -> int:
    hdrs = {"Content-Type": "application/json"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return int(r.status)


def _screen_loop(strix_url: str, interval_s: float, access_token: str, stop_ev: threading.Event) -> None:
    target = strix_url.rstrip("/") + "/v1/local/screen/frame"
    while not stop_ev.is_set():
        try:
            b64 = _capture_screen_jpeg_b64()
            if b64:
                app_name, win_title = _front_window_info()
                _post_json(
                    target,
                    {"image_b64": b64, "active_app": app_name, "window_title": win_title},
                    token=access_token,
                )
        except Exception:
            pass
        stop_ev.wait(max(1.0, interval_s))


class _CompanionHandler(BaseHTTPRequestHandler):
    token: str = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, status: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _authed(self) -> bool:
        if not self.token:
            return True
        auth = str(self.headers.get("Authorization") or "").strip()
        if not auth.lower().startswith("bearer "):
            return False
        return hmac.compare_digest(auth[7:].strip(), self.token)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"ok": True, "role": "strixlive_mac_companion", "tools": _local_available()})
            return
        self._send(404, {"ok": False, "error": f"no route {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authed():
            self._send(401, {"ok": False, "error": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(min(65536, max(0, length))) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        if self.path == "/bridge/personal/calendar":
            days = int(body.get("days") or 2)
            self._send(200, outlook_calendar_events(days=days) if outlook_configured() else _local_calendar_events(days))
            return
        if self.path == "/bridge/personal/create_event":
            self._send(
                200,
                outlook_create_event(
                    str(body.get("subject") or ""),
                    str(body.get("start") or ""),
                    str(body.get("end") or ""),
                    str(body.get("location") or ""),
                ),
            )
            return
        if self.path == "/bridge/personal/reminders":
            self._send(200, _local_list_reminders(str(body.get("filter") or "today")))
            return
        if self.path == "/bridge/personal/create_reminder":
            title = str(body.get("title") or "").strip()
            if not title:
                self._send(400, {"ok": False, "error": "title is required"})
                return
            argv = ["remindctl", "add", title]
            if str(body.get("list_name") or "").strip():
                argv.extend(["--list", str(body["list_name"]).strip()])
            if str(body.get("due") or "").strip():
                argv.extend(["--due", str(body["due"]).strip()])
            argv.append("--json")
            rc, out, err = _run_cli(argv, timeout_s=5.0)
            self._send(200 if rc == 0 else 400, {"ok": rc == 0, "output": out[:300], **({"error": err} if rc != 0 else {})})
            return
        if self.path == "/bridge/personal/messages":
            ch = str(body.get("channel") or "all").strip().lower()
            lim = int(body.get("limit") or 8)
            if ch in ("all", "outlook", "email") and outlook_configured():
                self._send(200, outlook_list_emails(limit=lim))
            else:
                self._send(200, _local_recent_messages(lim, ch))
            return
        if self.path == "/bridge/personal/search_emails":
            self._send(
                200,
                outlook_list_emails(
                    limit=int(body.get("limit") or 8),
                    unread_only=bool(body.get("unread_only", False)),
                    query=str(body.get("query") or ""),
                ),
            )
            return
        if self.path == "/bridge/personal/read_email":
            self._send(200, outlook_read_email(str(body.get("message_id") or "")))
            return
        if self.path == "/bridge/personal/send_message":
            ch = str(body.get("channel") or "").strip().lower()
            rec = str(body.get("recipient") or "").strip()
            msg = str(body.get("body") or "").strip()
            subj = str(body.get("subject") or "Message from StrixLive").strip()
            if not ch or not rec or not msg:
                self._send(400, {"ok": False, "error": "channel, recipient, body required"})
                return
            if ch in ("outlook", "email") and outlook_configured():
                self._send(200, outlook_send_email(rec, subj, msg))
            elif ch in ("imessage", "sms"):
                rc, out, err = _run_cli(["imsg", "send", "--to", rec, "--text", msg], timeout_s=6.0)
                self._send(200 if rc == 0 else 400, {"ok": rc == 0, "output": out[:300], **({"error": err} if rc != 0 else {})})
            else:
                rc, out, err = _run_cli(["gog", "gmail", "send", "--to", rec, "--subject", subj, "--body", msg], timeout_s=6.0)
                self._send(200 if rc == 0 else 400, {"ok": rc == 0, "output": out[:300], **({"error": err} if rc != 0 else {})})
            return
        self._send(404, {"ok": False, "error": f"no route {self.path}"})


def main() -> None:
    p = argparse.ArgumentParser(description="StrixLive Mac Personal & Screen Companion")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8796)
    p.add_argument("--token", default=os.environ.get("HALOLIVE_MAC_BRIDGE_TOKEN", ""))
    p.add_argument("--token-file", default=os.environ.get("HALOLIVE_MAC_BRIDGE_TOKEN_FILE", ""))
    p.add_argument("--strix-url", default=os.environ.get("STRIXLIVE_URL", "http://strix1:8790"))
    p.add_argument("--access-token", default=os.environ.get("HALOLIVE_ACCESS_TOKEN", ""))
    p.add_argument("--share-screen", action="store_true", help="Stream scaled macOS screen frames to StrixLive")
    p.add_argument("--screen-interval", type=float, default=3.0)
    args = p.parse_args()

    tok = str(args.token or "").strip()
    if not tok and str(args.token_file or "").strip():
        tf = Path(str(args.token_file)).expanduser()
        if tf.is_file():
            tok = tf.read_text(encoding="utf-8", errors="ignore").strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not tok:
        raise SystemExit("Refusing to bind companion beyond loopback without --token or --token-file.")

    _CompanionHandler.token = tok
    stop_ev = threading.Event()
    if args.share_screen:
        threading.Thread(
            target=_screen_loop,
            args=(args.strix_url, args.screen_interval, str(args.access_token or "").strip(), stop_ev),
            daemon=True,
            name="strix-mac-screen",
        ).start()

    srv = ThreadingHTTPServer((args.host, args.port), _CompanionHandler)
    print(json.dumps({"listening": f"http://{args.host}:{args.port}", "share_screen": bool(args.share_screen), "tools": _local_available()}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        srv.server_close()


if __name__ == "__main__":
    main()
