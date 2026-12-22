# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Jarvis OS upgrade: wake gate, proactive daemon, personal comms, screen vision, streaming TTS, and PWA/auth."""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen


def test_wake_word_gate_states_and_sleep_phrase(tmp_path, monkeypatch):
    from halolive.mind.wake_word import WakeWordGate

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.delenv("HALOLIVE_WAKE_MODE", raising=False)

    open_gate = WakeWordGate(enabled=False)
    res_open = open_gate.filter_transcript("What time is it?", now=100.0)
    assert res_open["accepted"] is True and res_open["state"] == "open"

    gate = WakeWordGate(enabled=True, active_window_s=20.0)
    blocked = gate.filter_transcript("just background chatter", now=100.0)
    assert blocked["accepted"] is False and blocked["state"] == "standby"

    inline = gate.filter_transcript("Hey Amanda, check strix1 thermals", now=105.0)
    assert inline["accepted"] is True
    assert inline["state"] == "awake"
    assert inline["matched_phrase"] == "hey amanda"
    assert inline["text"] == "check strix1 thermals"

    followup = gate.filter_transcript("And how much free memory?", now=115.0)
    assert followup["accepted"] is True and followup["text"] == "And how much free memory?"

    bare_wake = WakeWordGate(enabled=True, active_window_s=15.0)
    w_only = bare_wake.filter_transcript("Amanda.", now=200.0)
    assert w_only["accepted"] is False and w_only["state"] == "wake_only"
    assert bare_wake.filter_transcript("what is my next meeting?", now=205.0)["accepted"] is True

    slept = bare_wake.filter_transcript("go to sleep", now=206.0)
    assert slept["accepted"] is False and slept["state"] == "standby"
    assert bare_wake.filter_transcript("still talking", now=207.0)["accepted"] is False


def test_proactive_daemon_thermals_jobs_quiet_hours_and_schedule(tmp_path, monkeypatch):
    from halolive.mind.proactive import ProactiveDaemon, add_proactive_rule, is_quiet_hours

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setenv("HALOLIVE_SCHEDULES_PATH", str(tmp_path / "sched.json"))

    assert is_quiet_hours({"quiet_hours": {"start": "22:30", "end": "07:00"}}, _dt.datetime(2026, 12, 19, 23, 15)) is True
    assert is_quiet_hours({"quiet_hours": {"start": "22:30", "end": "07:00"}}, _dt.datetime(2026, 12, 19, 9, 0)) is False

    spoken: list[str] = []
    d = ProactiveDaemon()
    d.set_callbacks(speak_cb=lambda msg: spoken.append(msg), is_speaking_cb=lambda: False)

    # Scheduled rule fires once at matching HH:MM outside quiet hours
    add = add_proactive_rule(time_hhmm="08:05", kind="status", message="Check cluster", enabled=True, rule_id="r1")
    assert add["ok"] is True

    day_dt = _dt.datetime(2026, 12, 19, 8, 5)
    ev1 = d.poll_once(
        now_dt=day_dt,
        now_mono=100.0,
        lab_metrics={"ok": True, "host": "strix1", "gpu_edge_temp_c": 88.0, "gtt_free_gib": 6.0},
        jobs=[{"id": "job_1", "agent": "claude", "status": "running"}],
    )
    assert len(ev1) == 3  # schedule + thermal + memory
    assert len(spoken) == 3

    # Cooldown prevents immediate repeat thermal/memory alerts; job completion fires once
    ev2 = d.poll_once(
        now_dt=day_dt,
        now_mono=130.0,
        lab_metrics={"ok": True, "host": "strix1", "gpu_edge_temp_c": 90.0, "gtt_free_gib": 5.0},
        jobs=[{"id": "job_1", "agent": "claude", "status": "done", "returncode": 0}],
    )
    assert len(ev2) == 1 and ev2[0]["kind"] == "coding_job"
    assert "job_1 done" in ev2[0]["message"]

    # During quiet hours, alerts do not speak aloud
    spoken_before = len(spoken)
    night_dt = _dt.datetime(2026, 12, 19, 23, 30)
    d.poll_once(now_dt=night_dt, now_mono=2000.0, lab_metrics={"ok": True, "host": "strix1", "gpu_edge_temp_c": 92.0, "gtt_free_gib": 4.0}, jobs=[])
    assert len(spoken) == spoken_before


def test_personal_comms_policies_approval_and_bridge(tmp_path, monkeypatch):
    from halolive.mind import personal
    from halolive.mind.capabilities import get_approval_queue, reset_approval_queue, update_capabilities

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.delenv("HALOLIVE_MAC_BRIDGE_URL", raising=False)
    reset_approval_queue()

    update_capabilities({"permissions": {"personal_comms": "off"}})
    assert personal.list_reminders()["blocked"] is True
    assert personal.get_calendar_events()["blocked"] is True

    update_capabilities({"permissions": {"personal_comms": "read_only"}})
    # Write is still blocked under read_only
    assert personal.send_personal_message("imessage", "+15551234567", "hi")["blocked"] is True
    assert personal.create_reminder("Buy milk")["blocked"] is True

    # Remote Mac bridge mode delegates reads cleanly and gates writes through ApprovalQueue
    monkeypatch.setenv("HALOLIVE_MAC_BRIDGE_URL", "http://127.0.0.1:8796")
    monkeypatch.setattr(
        personal,
        "_proxy_bridge",
        lambda action, payload, **_kw: {"ok": True, "action": action, "payload": payload, "reminders": [{"title": "Ship release"}]},
    )
    rem = personal.list_reminders("today")
    assert rem["ok"] is True and rem["reminders"][0]["title"] == "Ship release"

    update_capabilities({"permissions": {"personal_comms": "ask"}})
    q = get_approval_queue()
    out_box: dict = {}

    def _run_send():
        out_box["res"] = personal.send_personal_message("imessage", "+15551234567", "Build is green!")

    th = threading.Thread(target=_run_send, daemon=True)
    th.start()
    pending = []
    for _ in range(40):
        pending = q.list_pending()
        if pending:
            break
        time.sleep(0.02)
    assert len(pending) == 1
    q.resolve(pending[0]["id"], True)
    th.join(timeout=3)
    assert out_box["res"]["ok"] is True and out_box["res"]["action"] == "send_message"


def test_streaming_tts_clauses_screen_vision_and_backchannel():
    from halolive.engine.tts import split_streaming_clauses
    from halolive.gateway_vision import _should_attach_camera, should_attach_screen
    from halolive.vad import is_backchannel_utterance

    text = "The build finished cleanly on strix1. GPU temperature is 58 degrees, and all 159 unit tests passed."
    clauses = split_streaming_clauses(text, first_max_chars=55, next_max_chars=80)
    assert len(clauses) >= 2
    assert len(clauses[0]) <= 55
    assert "strix1." in clauses[0]

    assert should_attach_screen("Look at my screen and explain this error", "smart") is True
    assert should_attach_screen("What is in my terminal right now?", "smart") is True
    assert should_attach_screen("What is 2 plus 2?", "smart") is False
    assert _should_attach_camera("What color cup am I holding up?", "smart") is True

    assert is_backchannel_utterance("mm-hmm") is True
    assert is_backchannel_utterance("Okay.") is True
    assert is_backchannel_utterance("okay stop counting") is False


def test_gateway_pwa_screen_ingest_and_bearer_auth(tmp_path, monkeypatch):
    from aiohttp import ClientSession, web

    from halolive.gateway_launcher import _install_strixlive_branding, rebrand_index_html

    fake_root = tmp_path / "sparklive"
    (fake_root / "web").mkdir(parents=True)
    (fake_root / "web" / "index.html").write_text(
        "<html><head><title>SparkLive</title><style></style></head><body><div id='pip'></div></body></html>",
        encoding="utf-8",
    )

    rebranded = rebrand_index_html((fake_root / "web" / "index.html").read_text(encoding="utf-8"))
    assert 'href="/manifest.webmanifest"' in rebranded
    assert "strixScreenBtn" in rebranded and "strixTopDock" in rebranded
    assert "strixDockToggle" in rebranded and "strixSideToggle" in rebranded and "strix-touch" in rebranded
    assert "strixCarBtn" not in rebranded and "strixStageBtn" not in rebranded
    assert "strixStageCard" in rebranded
    # Mobile/touch responsive selectors & viewport hooks
    for marker in ("100dvh", "body.drawer #pip", "pip-tools-open", "--strix-kb-offset", "visualViewport", "#dock .db"):
        assert marker in rebranded
    css_text = (Path(__file__).resolve().parent.parent / "halolive" / "ui" / "studio_overlay.css").read_text(encoding="utf-8")
    assert "#bar button" not in css_text and "#bar {" not in css_text

    monkeypatch.setenv("HALOLIVE_ACCESS_TOKEN", "secret-jarvis-tok")

    async def _run():
        app = web.Application()
        _install_strixlive_branding(app, fake_root, engine_url="")
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base = f"http://127.0.0.1:{port}"
        try:
            async with ClientSession() as sess:
                # Manifest + service worker accessible
                async with sess.get(f"{base}/manifest.webmanifest") as r:
                    assert r.status == 200
                    m = await r.json(content_type=None)
                    assert m["short_name"] == "StrixLive"
                async with sess.get(f"{base}/sw.js") as r:
                    assert r.status == 200

                # Screen frame upload + status
                async with sess.post(
                    f"{base}/v1/local/screen/frame",
                    json={"image_b64": "data:image/jpeg;base64,/9j/4AAQ", "active_app": "Terminal", "window_title": "zsh"},
                ) as r:
                    assert r.status == 200
                    d = await r.json()
                    assert d["ok"] is True
                async with sess.get(f"{base}/v1/local/screen/status") as r:
                    st = await r.json()
                    assert st["has_frame"] is True and st["active_app"] == "Terminal"

                # Simulated remote client via X-Forwarded-For requires token
                async with sess.get(f"{base}/", headers={"X-Forwarded-For": "100.64.0.9"}) as r:
                    assert r.status == 401
                async with sess.get(
                    f"{base}/",
                    headers={"X-Forwarded-For": "100.64.0.9", "Authorization": "Bearer secret-jarvis-tok"},
                ) as r:
                    assert r.status == 200
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_outlook_graph_mail_calendar_refresh_and_approval(tmp_path, monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from halolive.mind import personal
    from halolive.mind.capabilities import get_approval_queue, reset_approval_queue, update_capabilities

    ol_dir = tmp_path / ".outlook-mcp"
    ol_dir.mkdir()
    (ol_dir / "config.json").write_text(json.dumps({"client_id": "cid-1", "client_secret": "sec-1"}), encoding="utf-8")
    (ol_dir / "credentials.json").write_text(
        json.dumps({"access_token": "expired-tok", "refresh_token": "ref-1"}), encoding="utf-8"
    )
    monkeypatch.setenv("HALOLIVE_OUTLOOK_DIR", str(ol_dir))
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.delenv("HALOLIVE_MAC_BRIDGE_URL", raising=False)
    reset_approval_queue()
    update_capabilities({"permissions": {"personal_comms": "read_only"}})

    seen_auth: list[str] = []

    class _Resp:
        def __init__(self, status: int, body: dict):
            self.status = status
            self._raw = json.dumps(body).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self._raw

    def _fake_urlopen(req, timeout=8.0):
        url = req.full_url
        if "oauth2/v2.0/token" in url:
            return _Resp(200, {"access_token": "fresh-tok", "refresh_token": "ref-2"})
        auth = req.headers.get("Authorization", "")
        seen_auth.append(auth)
        if auth == "Bearer expired-tok":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs={}, fp=io.BytesIO(b'{"error":{"message":"expired"}}'))
        if "/me/calendarView" in url:
            return _Resp(
                200,
                {
                    "value": [
                        {
                            "id": "ev1",
                            "subject": "Architecture Review",
                            "start": {"dateTime": "2026-12-20T09:00:00", "timeZone": "America/Chicago"},
                            "end": {"dateTime": "2026-12-20T10:00:00", "timeZone": "America/Chicago"},
                            "location": {"displayName": "Teams"},
                            "organizer": {"emailAddress": {"name": "Ian"}},
                        }
                    ]
                },
            )
        if "/me/messages/" in url:
            return _Resp(
                200,
                {
                    "id": "m1",
                    "subject": "Strix Halo Spec",
                    "from": {"emailAddress": {"name": "Ada", "address": "ada@example.com"}},
                    "toRecipients": [{"emailAddress": {"address": "ian@example.com"}}],
                    "receivedDateTime": "2026-12-19T18:00:00Z",
                    "isRead": False,
                    "body": {"contentType": "html", "content": "<p>Meet at <b>2 PM</b>.</p>"},
                },
            )
        if "/me/mailFolders/inbox/messages" in url or "/me/messages?" in url:
            return _Resp(
                200,
                {
                    "value": [
                        {
                            "id": "m1",
                            "subject": "Strix Halo Spec",
                            "from": {"emailAddress": {"name": "Ada", "address": "ada@example.com"}},
                            "receivedDateTime": "2026-12-19T18:00:00Z",
                            "isRead": False,
                            "bodyPreview": "Meet at 2 PM.",
                        }
                    ]
                },
            )
        if "/me/sendMail" in url or "/me/events" in url:
            return _Resp(202, {})
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # Calendar read triggers 401 -> refreshes token -> retries with fresh-tok & persists it
    cal = personal.get_calendar_events(days=2)
    assert cal["ok"] is True and cal["source"] == "outlook_graph"
    assert cal["events"][0]["title"] == "Architecture Review"
    assert "Bearer expired-tok" in seen_auth and "Bearer fresh-tok" in seen_auth
    saved_creds = json.loads((ol_dir / "credentials.json").read_text(encoding="utf-8"))
    assert saved_creds["access_token"] == "fresh-tok" and saved_creds["refresh_token"] == "ref-2"

    # Search & read HTML email cleanly
    inbox = personal.search_emails(query="Strix Halo")
    assert inbox["ok"] is True and inbox["messages"][0]["from"] == "ada@example.com"
    msg = personal.read_email("m1")
    assert msg["ok"] is True and msg["body"] == "Meet at 2 PM."

    # Writes blocked under read_only
    assert personal.create_calendar_event("Sync", "2026-12-20T12:00", "2026-12-20T12:30")["blocked"] is True

    # Under 'ask', send_personal_message(channel="outlook") and create_calendar_event require ApprovalQueue
    update_capabilities({"permissions": {"personal_comms": "ask"}})
    q = get_approval_queue()
    out_box: dict = {}

    def _do_send():
        out_box["send"] = personal.send_personal_message("outlook", "ada@example.com", "Approved!", subject="Re: Spec")
        out_box["ev"] = personal.create_calendar_event("Team Sync", "2026-12-20T14:00", "2026-12-20T14:30")

    th = threading.Thread(target=_do_send, daemon=True)
    th.start()
    approved_ids: set[str] = set()
    deadline = time.monotonic() + 4.0
    while len(approved_ids) < 2 and time.monotonic() < deadline:
        for item in q.list_pending():
            if item["id"] not in approved_ids:
                approved_ids.add(item["id"])
                q.resolve(item["id"], True)
        time.sleep(0.02)
    th.join(timeout=3)
    assert out_box["send"]["ok"] is True and out_box["send"]["channel"] == "outlook"
    assert out_box["ev"]["ok"] is True and out_box["ev"]["source"] == "outlook_graph"


def test_connectors_catalog_oauth_bridge_and_http_routes(tmp_path, monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from halolive.engine.backends import MockBackend
    from halolive.engine.server import serve
    from halolive.mind import connectors, outlook, personal

    ol_dir = tmp_path / ".outlook-mcp"
    caps_path = tmp_path / "caps.json"
    conn_path = tmp_path / "connectors.json"
    monkeypatch.setenv("HALOLIVE_OUTLOOK_DIR", str(ol_dir))
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(caps_path))
    monkeypatch.setenv("HALOLIVE_CONNECTORS_PATH", str(conn_path))
    monkeypatch.delenv("HALOLIVE_MAC_BRIDGE_URL", raising=False)

    # Save Outlook app config via connectors API & verify secrets stay redacted
    cfg_res = connectors.configure_connector(
        "outlook",
        {"client_id": "12345678-aaaa-bbbb-cccc-1234567890ab", "client_secret": "super-secret-val", "tenant_id": "common"},
    )
    assert cfg_res["ok"] is True and cfg_res["has_client_id"] is True and cfg_res["has_secret"] is True

    # Configure Mac bridge live without env restart -> personal._bridge_config picks it up immediately
    br_res = connectors.configure_connector("mac_bridge", {"url": "http://100.64.0.10:8796/", "token": "br-tok"})
    assert br_res["ok"] is True
    assert personal._bridge_config() == ("http://100.64.0.10:8796", "br-tok")

    class _Resp:
        def __init__(self, body: dict):
            self._raw = json.dumps(body).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self._raw

    poll_n = {"i": 0}

    def _fake_urlopen(req, timeout=10.0):
        u = req.full_url
        if "oauth2/v2.0/devicecode" in u:
            return _Resp({"verification_uri": "https://microsoft.com/devicelogin", "user_code": "ABCD-1234", "device_code": "dc-1", "interval": 5, "expires_in": 900})
        if "oauth2/v2.0/token" in u:
            data_str = (req.data or b"").decode("utf-8")
            if "device_code" in data_str:
                poll_n["i"] += 1
                if poll_n["i"] == 1:
                    raise urllib.error.HTTPError(u, 400, "Bad Request", hdrs={}, fp=io.BytesIO(b'{"error":"authorization_pending"}'))
                return _Resp({"access_token": "dev-tok", "refresh_token": "dev-ref"})
            return _Resp({"access_token": "code-tok", "refresh_token": "code-ref"})
        if "/me/mailFolders/inbox" in u:
            return _Resp({"displayName": "Inbox", "totalItemCount": 42, "unreadItemCount": 5})
        if u.endswith("/health"):
            raise OSError("bridge offline")
        raise AssertionError(f"Unexpected URL: {u}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    dev = outlook.outlook_start_device_code()
    assert dev["ok"] is True and dev["user_code"] == "ABCD-1234"
    p1 = outlook.outlook_poll_device_code("dc-1")
    assert p1["ok"] is True and p1["status"] == "pending"
    p2 = outlook.outlook_poll_device_code("dc-1")
    assert p2["ok"] is True and p2["status"] == "connected"

    exch = outlook.outlook_exchange_code("http://localhost/?code=auth_xyz_123&session_state=1")
    assert exch["ok"] is True and exch["status"] == "connected"

    # Serve HTTP routes and check catalog never leaks secrets + exposes installed connectors
    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/v1/connectors", timeout=3) as r:
            raw_txt = r.read().decode("utf-8")
            assert "super-secret-val" not in raw_txt
            assert "code-tok" not in raw_txt
            cat = json.loads(raw_txt)
        ids = {c["id"]: c for c in cat["connectors"]}
        assert ids["outlook"]["status"] == "connected"
        assert "gmail" in ids and "firecrawl" in ids and "cua_driver" in ids and "ddgs_fallback" in ids
        assert "write_policy" in ids["cua_driver"]
        assert all("slug" in c and "enabled" in c and "toggleable" in c for c in cat["connectors"])

        tog = connectors.configure_connector("serper", {"enabled": False})
        assert tog["ok"] is True and tog["enabled"] is False
        ids2 = {c["id"]: c for c in connectors.connectors_catalog()["connectors"]}
        assert ids2["serper"]["enabled"] is False
        assert connectors.configure_connector("serper", {"enabled": True})["ok"] is True

        from halolive.gateway_launcher import rebrand_index_html
        ui_html = rebrand_index_html("<html><head><style></style></head><body></body></html>")
        assert "strix-switch" in ui_html and "strix-conn-ico" in ui_html and "strixConnSearch" in ui_html
        assert 'data-acc-tab="search"' not in ui_html
        for marker in ('data-acc-tab="av"', "strixAvMicTestBtn", "strixBashConfirmBtn", "data-conn-key-save", "strix-av-studio", "strixAvFitBtn", "strixAvMicEnableBtn", "object-fit: contain", "strix-pill.warn", "strixObsSaveBtn", "strixNotSaveBtn", "strixVoiceCountPill"):
            assert marker in ui_html
        assert ".strix-pill.ask" not in ui_html
        assert 'return "ask";' not in ui_html

        treq = Request(
            f"http://127.0.0.1:{port}/v1/connectors/test",
            data=json.dumps({"id": "outlook"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(treq, timeout=3) as r:
            tr = json.loads(r.read().decode("utf-8"))
        assert tr["ok"] is True and tr["total"] == 42 and tr["unread"] == 5

        disc = outlook.outlook_disconnect()
        assert disc["disconnected"] is True and not (ol_dir / "credentials.json").exists()
    finally:
        httpd.shutdown()


def test_byok_api_keys_ddgs_mcp_policy_and_full_bash(tmp_path, monkeypatch):
    from halolive.mind import capabilities, connectors
    from halolive.mind.tools import search as search_mod, workbench as wb_mod

    monkeypatch.setenv("HALOLIVE_OUTLOOK_DIR", str(tmp_path / ".outlook-mcp"))
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setenv("HALOLIVE_CONNECTORS_PATH", str(tmp_path / "connectors.json"))
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    secret_val = "tvly-super-secret-987654"
    res = connectors.configure_connector("tavily", {"api_key": secret_val})
    assert res["ok"] is True and res["saved"] is True
    assert res["source"] == "connectors"
    assert res["masked"] == "tvl…7654"
    assert secret_val not in json.dumps(res)
    assert connectors.resolve_api_key("TAVILY_API_KEY") == secret_val

    cat_json = json.dumps(connectors.connectors_catalog())
    assert secret_val not in cat_json
    ids = {c["id"]: c for c in json.loads(cat_json)["connectors"]}
    assert ids["tavily"]["key_spec"]["has_key"] is True
    assert ids["tavily"]["toggleable"] is True

    monkeypatch.setattr(
        search_mod,
        "_http_post_json",
        lambda url, body, **kw: {"results": [{"title": "Hit", "content": "Body", "url": "https://example.com"}]},
    )
    os_prev = os.environ.pop("TAVILY_API_KEY", None)
    try:
        sres = search_mod.search_tavily("strix halo")
        assert sres["ok"] is True and sres["results"][0]["title"] == "Hit"
    finally:
        if os_prev is not None:
            os.environ["TAVILY_API_KEY"] = os_prev

    clr = connectors.configure_connector("tavily", {"clear_key": True})
    assert clr["ok"] is True and clr["cleared"] is True

    assert connectors.configure_connector("ddgs_fallback", {"enabled": False})["enabled"] is False
    assert connectors.configure_connector("ddgs_fallback", {"enabled": True})["enabled"] is True

    wp = connectors.configure_connector("shared_brain", {"write_policy": "ask"})
    assert wp["ok"] is True and wp["write_policy"] == "ask"

    # Full bash permission & block rules
    capabilities.update_capabilities({"permissions": {"bash_access": "off", "destructive_policy": "ask"}})
    blk = wb_mod.run_approved_command("echo blocked", cwd=str(tmp_path))
    assert blk["ok"] is False and blk["blocked"] is True

    capabilities.update_capabilities({"permissions": {"bash_access": "full", "destructive_policy": "block"}})
    ok_full = wb_mod.run_approved_command("echo full-bash-ok", cwd=str(tmp_path))
    assert ok_full["ok"] is True and "full-bash-ok" in ok_full["stdout"]

    capabilities.update_capabilities({"permissions": {"bash_access": "ask", "destructive_policy": "block"}})
    blk2 = wb_mod.run_approved_command("echo blocked2", cwd=str(tmp_path))
    assert blk2["ok"] is False and blk2["blocked"] is True


def test_notion_and_obsidian_knowledge_connectors(tmp_path, monkeypatch):
    from halolive.mind import capabilities, connectors, knowledge
    from halolive.mind.tools.registry import TOOL_SCHEMAS, execute_tool

    monkeypatch.setenv("HALOLIVE_OUTLOOK_DIR", str(tmp_path / ".outlook-mcp"))
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setenv("HALOLIVE_CONNECTORS_PATH", str(tmp_path / "connectors.json"))
    monkeypatch.setenv("HALOLIVE_PROJECTS_INDEX_PATH", str(tmp_path / "proj.sqlite"))
    monkeypatch.setenv("HALOLIVE_NOTION_KEY_PATH", str(tmp_path / "no-notion-key"))
    monkeypatch.delenv("NOTION_API_KEY", raising=False)
    monkeypatch.delenv("NOTION_TOKEN", raising=False)
    monkeypatch.delenv("HALOLIVE_OBSIDIAN_VAULT", raising=False)

    # 1. Notion BYOK token, settings, search, read, write policies
    tok = "ntn_secret_demo_991122"
    ns = connectors.configure_connector("notion", {"api_key": tok})
    assert ns["ok"] is True and tok not in json.dumps(ns)
    assert connectors.configure_connector("notion", {"default_page_id": "page-default-1", "write_policy": "block"})["write_policy"] == "block"

    def _fake_notion(method, path, body=None, timeout=6.0):
        if path == "/users/me":
            return {"name": "Halo Bot", "bot": {"workspace_name": "Ian Lab"}}
        if path == "/search":
            return {
                "results": [
                    {
                        "id": "page-abc-123",
                        "object": "page",
                        "url": "https://notion.so/page-abc-123",
                        "last_edited_time": "2026-12-19T10:00:00Z",
                        "properties": {"Name": {"type": "title", "title": [{"plain_text": "StrixLive Architecture"}]}},
                    }
                ]
            }
        if path == "/pages/page-abc-123":
            return {"id": "page-abc-123", "url": "https://notion.so/page-abc-123", "properties": {"title": {"type": "title", "title": [{"plain_text": "StrixLive Architecture"}]}}}
        if "/blocks/page-abc-123/children" in path and method == "GET":
            return {"results": [{"type": "heading_1", "heading_1": {"rich_text": [{"plain_text": "Pipeline"}]}}, {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "AvatarForcing runs at 25 fps."}]}}]}
        if method == "PATCH":
            return {"results": [{"id": "blk-1"}]}
        if method == "POST" and path == "/pages":
            return {"id": "child-99", "url": "https://notion.so/child-99"}
        raise AssertionError(f"Unexpected notion call {method} {path}")

    monkeypatch.setattr(knowledge, "_notion_request", _fake_notion)
    nt = connectors.test_connector("notion")
    assert nt["ok"] is True and nt["workspace"] == "Ian Lab"
    nsr = json.loads(execute_tool("notion_search", {"query": "StrixLive"}))
    assert nsr["ok"] is True and nsr["results"][0]["title"] == "StrixLive Architecture"
    nrd = json.loads(execute_tool("notion_read_page", {"page_id": "page-abc-123"}))
    assert nrd["ok"] is True and "AvatarForcing runs at 25 fps." in nrd["content"]

    blocked_n = knowledge.notion_append_note("Remember ROCm flags")
    assert blocked_n["ok"] is False and blocked_n["blocked"] is True
    connectors.configure_connector("notion", {"write_policy": "allow"})
    app_n = json.loads(execute_tool("notion_append_note", {"text": "NFE=8 is fast"}))
    assert app_n["ok"] is True and app_n["action"] == "appended" and app_n["page_id"] == "page-default-1"

    # 2. Obsidian vault hooks + RAG + security guards
    vault = tmp_path / "ObsidianVault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / "Projects").mkdir()
    (vault / "Projects" / "Amanda Avatar.md").write_text(
        "---\ntags: [avatar, strix]\n---\n\n# Amanda Avatar\n\nUses LivePortrait joins and [[Voice Cloning]].\n",
        encoding="utf-8",
    )
    (vault / ".obsidian" / "workspace.md").write_text("hidden config secret_xyz", encoding="utf-8")
    (vault / "2025-tax-notes.md").write_text("tax private", encoding="utf-8")

    ob_cfg = connectors.configure_connector(
        "obsidian",
        {"vault_path": str(vault), "notes_folder": "StrixLive", "write_policy": "block", "index_in_rag": True},
    )
    assert ob_cfg["ok"] is True and ob_cfg["indexed"] is True
    assert any(f["id"] == "obsidian-vault" for f in capabilities.load_capabilities()["shared_folders"])

    ot = connectors.test_connector("obsidian")
    assert ot["ok"] is True and ot["note_count"] == 1 and ot["has_obsidian_dir"] is True

    osr = json.loads(execute_tool("obsidian_search", {"query": "LivePortrait"}))
    assert osr["ok"] is True and osr["count"] == 1 and osr["results"][0]["path"] == "Projects/Amanda Avatar.md"
    ord_wl = json.loads(execute_tool("obsidian_read_note", {"note_path": "[[Amanda Avatar]]"}))
    assert ord_wl["ok"] is True and "Voice Cloning" in ord_wl["wikilinks"]

    # Path traversal & sensitive files denied
    assert knowledge.obsidian_read_note("../secrets.md")["ok"] is False
    assert knowledge.obsidian_read_note(".obsidian/workspace.md")["ok"] is False
    assert knowledge.obsidian_read_note("2025-tax-notes.md")["ok"] is False

    # Write policy enforcement + frontmatter write + append
    assert knowledge.obsidian_write_note("Session Log", "First bullet")["blocked"] is True
    connectors.configure_connector("obsidian", {"write_policy": "allow"})
    ow = json.loads(execute_tool("obsidian_write_note", {"title": "Session Log", "content": "First bullet", "tags": ["lab"]}))
    assert ow["ok"] is True and ow["path"] == "StrixLive/Session-Log.md"
    ow2 = knowledge.obsidian_write_note("Session Log", "Second bullet", append=True)
    assert ow2["ok"] is True and ow2["action"] == "appended"
    saved_txt = (vault / "StrixLive" / "Session-Log.md").read_text(encoding="utf-8")
    assert "tags: [lab]" in saved_txt and "First bullet" in saved_txt and "Second bullet" in saved_txt

    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert {"notion_search", "notion_read_page", "notion_append_note", "obsidian_search", "obsidian_read_note", "obsidian_write_note"} <= schema_names


def test_tailscale_https_helper_and_mic_fallback(monkeypatch) -> None:
    """Verify Tailscale Serve HTTPS detection, HTML talkHere rewrite, and mic fallback."""
    from halolive import gateway_launcher

    sample = "https://strix1.tail3ca47a.ts.net (tailnet only)\n|-- / proxy http://127.0.0.1:8790\n"
    assert gateway_launcher._parse_tailscale_serve_url(sample) == "https://strix1.tail3ca47a.ts.net/"
    assert gateway_launcher._parse_tailscale_serve_url("No serve configured") == ""

    monkeypatch.setenv("HALOLIVE_HTTPS_URL", "https://strix1.tail3ca47a.ts.net")
    assert gateway_launcher._detect_tailscale_https_url() == "https://strix1.tail3ca47a.ts.net/"

    raw_html = (
        '<head></head><body><style></style>'
        'const talkHere = () => (S.health?.https_port ? `https://${window.location.hostname}:${S.health.https_port}/` : "");'
        '</body>'
    )
    rewritten = gateway_launcher.rebrand_index_html(raw_html)
    assert "S.health?.https_url ||" in rewritten
    assert "OverconstrainedError" in rewritten
    assert "strixHttpsBanner" in rewritten
    assert "enable Tailscale DNS" in rewritten
    assert "isMobileDevice" in rewritten
    assert "facingMode" in rewritten
    assert "pip-flip" in rewritten
    assert "autoCamTriedForCall" in rewritten

    mod_dir = Path(__file__).resolve().parent.parent / "halolive" / "ui" / "modules"
    mods = sorted(p.name for p in mod_dir.glob("*.js"))
    assert len(mods) == 7 and mods[0].startswith("01_") and mods[-1].startswith("07_")
    assert gateway_launcher._PIP_ENHANCE_JS.startswith("<script>\n(() => {")
