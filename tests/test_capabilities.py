# SPDX-License-Identifier: Apache-2.0
"""Tests for Capabilities settings, multi-provider search, shared folders RAG, and CUA/MCP approval gates."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen


def test_capabilities_store_and_folder_restrictions(tmp_path, monkeypatch):
    from halolive.mind.capabilities import (
        capabilities_snapshot,
        is_restricted_folder_path,
        remove_shared_folder,
        upsert_shared_folder,
        update_capabilities,
    )

    cap_file = tmp_path / "caps.json"
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(cap_file))

    assert is_restricted_folder_path("/etc") is not None
    assert is_restricted_folder_path(str(tmp_path / "2025-tax-return")) is not None
    assert is_restricted_folder_path(str(tmp_path / ".ssh")) is not None

    notes = tmp_path / "cyber-notes"
    notes.mkdir()
    res = upsert_shared_folder({"label": "Cyber Notes", "path": str(notes), "mode": "index"})
    assert res["ok"] is True
    assert res["folder"]["id"] == "cyber-notes"

    updated = update_capabilities({"permissions": {"web_search": False, "computer_use": "ask"}})
    assert updated["permissions"]["web_search"] is False
    assert updated["permissions"]["computer_use"] == "ask"

    snap = capabilities_snapshot()
    assert snap["enabled_count"] == 5
    assert snap["total_count"] == 6

    rm = remove_shared_folder("cyber-notes")
    assert rm["ok"] is True


def test_multi_provider_search_and_shared_folders_rag(tmp_path, monkeypatch):
    from halolive.mind import tools
    from halolive.mind.capabilities import update_capabilities, upsert_shared_folder

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setenv("HALOLIVE_PROJECTS_INDEX_PATH", str(tmp_path / "idx.sqlite"))

    calls: list[str] = []
    monkeypatch.setattr(tools, "search_brave", lambda q, n: (calls.append("brave"), {"ok": True, "provider": "brave", "query": q, "results": [{"title": "B", "snippet": "S", "url": "https://b.test"}]})[1])
    monkeypatch.setattr(tools, "search_exa", lambda q, n: (calls.append("exa"), {"ok": True, "provider": "exa", "query": q, "results": [{"title": "E", "snippet": "S", "url": "https://e.test"}]})[1])
    monkeypatch.setattr(tools, "search_tavily", lambda q, n: (calls.append("tavily"), {"ok": True, "provider": "tavily", "query": q, "results": [{"title": "T", "snippet": "S", "url": "https://t.test"}]})[1])
    monkeypatch.setattr(tools, "search_serper", lambda q, n: (calls.append("serper"), {"ok": True, "provider": "serper", "query": q, "results": [{"title": "G", "snippet": "S", "url": "https://g.test"}]})[1])

    res_auto = tools.web_search("strix halo")
    assert res_auto["provider"] == "brave"

    update_capabilities({"search_providers": {"brave_api": False}})
    res_tavily = tools.web_search("strix halo")
    assert res_tavily["provider"] == "tavily"

    res_exa = tools.web_search("strix halo", provider="exa")
    assert res_exa["provider"] == "exa"

    update_capabilities({"permissions": {"web_search": False}})
    disabled = tools.web_search("strix halo")
    assert disabled["ok"] is False

    # Shared folder RAG + secret exclusion
    docs = tmp_path / "course-docs"
    docs.mkdir()
    (docs / "wireguard.md").write_text("# WireGuard Tunnel\nAllowedIPs routes subnet traffic cleanly.\n")
    (docs / ".env").write_text("API_KEY=secret_should_never_index\n")
    upsert_shared_folder({"label": "Course Docs", "path": str(docs), "mode": "index"})

    found = tools.search_shared_folders("AllowedIPs")
    assert found["ok"] is True
    assert any("wireguard.md" in m["path"] for m in found["matches"])
    sec = tools.search_shared_folders("secret_should_never_index")
    assert sec["count"] == 0

    prog = tools.record_project_progress("halolive", "Finished Phase 1 UI", "Start Phase 2 tutor")
    assert prog["ok"] is True
    recalled = tools.get_project_progress("halolive")
    assert recalled["found"] is True
    assert "Phase 2" in recalled["next_step"]


def test_mcp_cua_ask_policy_and_capabilities_http_routes(tmp_path, monkeypatch):
    from halolive.engine.backends import MockBackend
    from halolive.engine.server import serve
    from halolive.mind.capabilities import reset_approval_queue, update_capabilities
    from halolive.mind.mcp import is_destructive_tool_name, reset_mcp_manager

    assert is_destructive_tool_name("click") is True
    assert is_destructive_tool_name("get_window_state") is False

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    reset_approval_queue()
    update_capabilities(
        {
            "permissions": {"computer_use": "ask"},
            "mcp_policies": {"cua-driver": {"enabled": True, "write_policy": "ask"}},
        }
    )

    mock_script = tmp_path / "cua_mock.py"
    mock_script.write_text(
        """import json, sys
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    m = req.get("method")
    if m == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif m == "notifications/initialized":
        continue
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "list_windows", "description": "Read open windows", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "click", "description": "Click UI coordinate", "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}}}}
        ]}}
    elif m == "tools/call":
        p = req.get("params") or {}
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"executed:{p.get('name')}"}]}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    cfg = tmp_path / "mcp.json"
    cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "cua-driver": {
                        "command": sys.executable,
                        "args": [str(mock_script)],
                        "allow_tools": ["list_windows", "click"],
                    }
                }
            }
        )
    )
    mgr = reset_mcp_manager(cfg)
    st = mgr.reload()
    assert st["connected_servers"] == ["cua-driver"]
    assert mgr.call_tool("mcp_cua-driver_list_windows", {})["ok"] is True

    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        # Spawn a CUA click that waits for HTTP approval resolve
        out_box: dict = {}

        def _invoke():
            out_box["res"] = mgr.call_tool("mcp_cua-driver_click", {"x": 10})

        wt = threading.Thread(target=_invoke, daemon=True)
        wt.start()
        pending = []
        for _ in range(40):
            with urlopen(f"http://127.0.0.1:{port}/v1/capabilities/approvals", timeout=3) as r:
                pending = json.loads(r.read()).get("pending") or []
            if pending:
                break
            time.sleep(0.05)
        assert len(pending) == 1

        req = Request(
            f"http://127.0.0.1:{port}/v1/capabilities/approvals/resolve",
            data=json.dumps({"id": pending[0]["id"], "approved": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=3) as r:
            assert json.loads(r.read())["approved"] is True
        wt.join(timeout=3)
        assert out_box["res"]["ok"] is True
        assert "executed:click" in out_box["res"]["content"]
    finally:
        httpd.shutdown()
        mgr.shutdown()


def test_exhausted_search_provider_tracked_and_skipped(tmp_path, monkeypatch):
    import io
    import urllib.error
    from halolive.mind import tools
    from halolive.mind.capabilities import capabilities_snapshot

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    tools.clear_exhausted_providers()

    serper_calls = {"n": 0}
    exa_calls = {"n": 0}

    def _fail_brave(_q, _n):
        return {"ok": False, "provider": "brave", "error": "no key"}

    def _fail_tavily(_q, _n):
        return {"ok": False, "provider": "tavily", "error": "no key"}

    def _exhaust_serper(_q, _n):
        serper_calls["n"] += 1
        raise urllib.error.HTTPError(
            "https://google.serper.dev/search",
            400,
            "Bad Request",
            hdrs={},
            fp=io.BytesIO(b'{"message":"Not enough credits","statusCode":400}'),
        )

    def _ok_exa(q, _n):
        exa_calls["n"] += 1
        return {"ok": True, "provider": "exa", "query": q, "results": [{"title": "E", "snippet": "S", "url": "https://e.test"}]}

    monkeypatch.setattr(tools, "search_brave", _fail_brave)
    monkeypatch.setattr(tools, "search_tavily", _fail_tavily)
    monkeypatch.setattr(tools, "search_serper", _exhaust_serper)
    monkeypatch.setattr(tools, "search_exa", _ok_exa)

    try:
        r1 = tools.web_search("strix halo")
        assert r1["provider"] == "exa"
        assert serper_calls["n"] == 1
        assert "serper" in tools.exhausted_search_providers()
        assert "serper" in capabilities_snapshot()["exhausted_search"]

        # Second auto search skips exhausted serper cleanly without calling it again
        r2 = tools.web_search("strix halo 2")
        assert r2["provider"] == "exa"
        assert serper_calls["n"] == 1
        assert exa_calls["n"] == 2
    finally:
        tools.clear_exhausted_providers()


def test_default_voice_prompt_strict_constraint_directives():
    from halolive.mind.agent import DEFAULT_VOICE_SYSTEM_PROMPT

    p = DEFAULT_VOICE_SYSTEM_PROMPT
    assert "valid JSON only" in p
    assert "exactly N words" in p
    assert "forbidden from using a specific letter" in p
    assert "simplified numeric fraction" in p
