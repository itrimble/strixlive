# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the local MCP client bridge (`halolive.mind.mcp`)."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from halolive.mind.mcp import (
    HttpMCPClient,
    is_destructive_tool_name,
    is_tool_allowed,
    load_mcp_config,
    reset_mcp_manager,
)
from halolive.mind.tools import all_tool_schemas, execute_tool, tools_stack_summary

_MOCK_STDIO_SERVER = r"""
import json, sys, time

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-notes", "version": "1.0"},
            },
        }
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "tools": [
                    {
                        "name": "search_notes",
                        "description": "Search Obsidian notes by keyword.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                    {
                        "name": "write_note",
                        "description": "Overwrite or create a note.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"title": {"type": "string"}},
                            "required": ["title"],
                        },
                    },
                    {
                        "name": "slow_query",
                        "description": "Intentionally slow read tool for timeout test.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        }
    elif method == "tools/call":
        params = msg.get("params") or {}
        tname = params.get("name")
        targs = params.get("arguments") or {}
        if tname == "slow_query":
            time.sleep(2.0)
            resp = {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"content": [{"type": "text", "text": "late"}]},
            }
        elif tname == "search_notes":
            resp = {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"content": [{"type": "text", "text": f"Found match for: {targs.get('query', '')}"}]},
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"content": [{"type": "text", "text": f"wrote {tname}"}], "isError": False},
            }
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown method"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def test_mcp_missing_and_empty_config_degrades_gracefully(tmp_path, monkeypatch):
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setenv("HALOLIVE_MCP_CONFIG", str(missing))
    assert load_mcp_config() == {}

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("HALOLIVE_MCP_CONFIG", str(empty))
    assert load_mcp_config() == {}

    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("HALOLIVE_MCP_CONFIG", str(bad))
    assert load_mcp_config() == {}

    mgr = reset_mcp_manager(missing)
    try:
        st = mgr.reload()
        assert st["configured"] is False
        assert st["tool_count"] == 0
        assert mgr.openai_tools() == []
    finally:
        reset_mcp_manager()


def test_mcp_read_only_safety_and_allowlist_rules():
    assert is_destructive_tool_name("write_note") is True
    assert is_destructive_tool_name("deleteFile") is True
    assert is_destructive_tool_name("search_notes") is False
    assert is_destructive_tool_name("output_stats") is False

    # Default read-only blocks write tools, allows read tools
    assert is_tool_allowed("search_notes") is True
    assert is_tool_allowed("write_note") is False
    assert is_tool_allowed("delete_item") is False

    # Deny list wins even on read tools
    assert is_tool_allowed("search_notes", deny_tools=["search_notes"]) is False

    # Explicit allowlist narrows tools and permits writes only unless allow_writes=False
    assert is_tool_allowed("search_notes", allow_tools=["write_note"]) is False
    assert is_tool_allowed("write_note", allow_tools=["write_note"]) is True
    assert is_tool_allowed("write_note", allow_tools=["write_note"], allow_writes=False) is False


def test_stdio_mcp_discovery_routing_and_timeout(tmp_path, monkeypatch):
    srv_script = tmp_path / "mock_mcp_srv.py"
    srv_script.write_text(_MOCK_STDIO_SERVER, encoding="utf-8")
    cfg_file = tmp_path / "mcp.json"
    cfg_file.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "notes": {
                        "command": sys.executable,
                        "args": [str(srv_script)],
                        "timeout_s": 0.25,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HALOLIVE_MCP_CONFIG", str(cfg_file))

    mgr = reset_mcp_manager(cfg_file)
    try:
        st = mgr.reload()
        assert st["configured"] is True
        assert st["connected_servers"] == ["notes"]
        assert st["servers"][0]["blocked_tools"] == ["write_note"]
        names = {s["function"]["name"] for s in mgr.openai_tools()}
        assert names == {"mcp_notes_search_notes", "mcp_notes_slow_query"}

        all_names = {s["function"]["name"] for s in all_tool_schemas()}
        assert "mcp_notes_search_notes" in all_names

        t_sum = tools_stack_summary()
        assert t_sum["mcp_count"] == 2
        assert t_sum["connected_mcp_servers"] == ["notes"]
        assert "MCP: notes" in t_sum["summary"]

        res = json.loads(execute_tool("mcp_notes_search_notes", {"query": "strix"}))
        assert res["ok"] is True
        assert "Found match for: strix" in res["content"]

        # Blocked write tool cannot be executed
        blocked = json.loads(execute_tool("mcp_notes_write_note", {"title": "bad"}))
        assert blocked["ok"] is False

        # Timeout test (~0.25s on 2.0s server tool)
        tout = json.loads(execute_tool("mcp_notes_slow_query", {}))
        assert tout["ok"] is False
        assert tout.get("timed_out") is True
    finally:
        reset_mcp_manager()


def test_http_mcp_client_json_and_sse():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            msg = json.loads(self.rfile.read(n).decode("utf-8"))
            method = msg.get("method")
            mid = msg.get("id")
            if method == "initialize":
                body = json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "sess-42")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif method == "tools/list":
                payload = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "tools": [{"name": "ping", "description": "Read ping", "inputSchema": {"type": "object"}}]
                    },
                }
                body = f"data: {json.dumps(payload)}\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif method == "tools/call":
                assert self.headers.get("Mcp-Session-Id") == "sess-42"
                payload = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {"content": [{"type": "text", "text": "pong"}]},
                }
                body = f"data: {json.dumps(payload)}\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = HttpMCPClient("http_srv", {"url": f"http://127.0.0.1:{port}/mcp", "timeout_s": 2.0})
        tools = client.connect()
        assert len(tools) == 1 and tools[0]["name"] == "ping"
        res = client.call_tool("ping", {})
        assert res["ok"] is True and res["content"] == "pong"
        client.close()
    finally:
        srv.shutdown()
        t.join(timeout=3)
        srv.server_close()


def test_destructive_keyword_blocks_submit_start_resume_run():
    from halolive.mind.mcp import is_destructive_tool_name, is_tool_allowed

    for blocked in ("submit_build", "start_fleet_run", "resume_fleet_run", "trigger_deploy", "cancel_job"):
        assert is_destructive_tool_name(blocked) is True
        assert is_tool_allowed(blocked) is False
    for safe in ("get_inventory", "get_host", "get_build_status", "bm_search", "bm_read", "bm_context"):
        assert is_destructive_tool_name(safe) is False
        assert is_tool_allowed(safe) is True

