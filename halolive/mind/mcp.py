# SPDX-License-Identifier: Apache-2.0
"""Lightweight local MCP (Model Context Protocol) client bridge for Halo Live.

Supports stdio subprocesses and Streamable HTTP / SSE MCP endpoints configured
via ``~/.config/halolive/mcp.json`` (or ``HALOLIVE_MCP_CONFIG``). Degrades
gracefully when unconfigured or disabled (``HALOLIVE_MCP=0``) and enforces a
default read-only safety gate so destructive/write tools stay blocked unless
explicitly allowlisted.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MCP_TIMEOUT_S = 4.0
DEFAULT_CONNECT_TIMEOUT_S = 8.0
DEFAULT_MCP_CONFIG_PATH = Path.home() / ".config" / "halolive" / "mcp.json"

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SANITIZE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_CUA_ACTION_TOOLS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "move_cursor",
        "drag",
        "scroll",
        "type_text",
        "press_key",
        "hotkey",
        "set_value",
        "invoke_menu",
        "launch_app",
        "kill_app",
        "set_window_frame",
        "bring_to_front",
        "browser_click",
        "browser_type",
        "browser_pointer",
        "browser_navigate",
        "browser_select",
        "browser_set_input_files",
        "clipboard_write",
        "run_steps",
        "run_script",
    }
)
_WRITE_KEYWORDS = frozenset(
    {
        "write",
        "delete",
        "remove",
        "create",
        "edit",
        "update",
        "move",
        "rename",
        "drop",
        "destroy",
        "exec",
        "execute",
        "shell",
        "bash",
        "eval",
        "put",
        "patch",
        "insert",
        "upsert",
        "append",
        "overwrite",
        "clear",
        "purge",
        "send",
        "publish",
        "deploy",
        "kill",
        "restart",
        "shutdown",
        "submit",
        "start",
        "resume",
        "cancel",
        "trigger",
        "run",
    }
)


def mcp_config_path() -> Path:
    raw = os.environ.get("HALOLIVE_MCP_CONFIG", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return DEFAULT_MCP_CONFIG_PATH


def is_destructive_tool_name(name: str) -> bool:
    """Return True if a tool name contains a write/destructive verb or GUI input action."""
    raw = (name or "").strip().lower()
    if raw in _CUA_ACTION_TOOLS:
        return True
    split = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", (name or "").strip()).lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", split) if tok]
    for tok in tokens:
        if tok in _WRITE_KEYWORDS:
            return True
        if tok.endswith("s") and len(tok) > 3 and tok[:-1] in _WRITE_KEYWORDS:
            return True
    return False


def _read_agent_keyfile_var(var_name: str) -> str:
    kdir = Path.home() / ".config" / "agent-keys"
    if not kdir.is_dir():
        return ""
    for p in sorted(kdir.glob("*.env")):
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("export "):
                    s = s[7:].strip()
                if s.startswith(f"{var_name}="):
                    return s.split("=", 1)[1].strip().strip("'\"")
        except OSError:
            continue
    return ""


def _expand_env_refs(value: str) -> str:
    def _lookup(m: re.Match[str]) -> str:
        name = m.group(1)
        try:
            from halolive.mind.connectors import resolve_api_key

            val = resolve_api_key(name)
            if val:
                return val
        except Exception:
            pass
        return os.environ.get(name) or _read_agent_keyfile_var(name)

    return _ENV_REF_RE.sub(_lookup, value)


def is_tool_allowed(
    tool_name: str,
    *,
    allow_tools: list[str] | set[str] | tuple[str, ...] | None = None,
    deny_tools: list[str] | set[str] | tuple[str, ...] | None = None,
    allow_writes: bool | None = None,
) -> bool:
    """Apply read-only default + explicit allowlist/denylist rules for MCP tools."""
    clean = (tool_name or "").strip()
    if not clean:
        return False
    deny_set = {str(x).strip() for x in (deny_tools or ()) if str(x).strip()}
    if clean in deny_set:
        return False

    allow_set = {str(x).strip() for x in (allow_tools or ()) if str(x).strip()}
    destructive = is_destructive_tool_name(clean)
    if allow_set:
        if clean not in allow_set:
            return False
        if allow_writes is False and destructive:
            return False
        return True

    if destructive and allow_writes is not True:
        return False
    return True


def sanitize_openai_tool_name(server_name: str, tool_name: str, *, used: set[str] | None = None) -> str:
    """Build a valid OpenAI function name ``mcp_<server>_<tool>`` <= 64 chars."""
    s_clean = _SANITIZE_NAME_RE.sub("_", (server_name or "srv").strip()).strip("_") or "srv"
    t_clean = _SANITIZE_NAME_RE.sub("_", (tool_name or "tool").strip()).strip("_") or "tool"
    base = f"mcp_{s_clean}_{t_clean}"[:64]
    if used is None:
        return base
    cand = base
    idx = 2
    while cand in used:
        suffix = f"_{idx}"
        cand = f"{base[: 64 - len(suffix)]}{suffix}"
        idx += 1
    used.add(cand)
    return cand


def _clean_input_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    out = dict(schema)
    out.setdefault("type", "object")
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    return out


def mcp_tool_to_openai_schema(
    server_name: str,
    tool_def: dict[str, Any],
    *,
    used_names: set[str] | None = None,
) -> dict[str, Any]:
    remote_name = str(tool_def.get("name") or "").strip()
    fn_name = sanitize_openai_tool_name(server_name, remote_name, used=used_names)
    desc = str(tool_def.get("description") or remote_name or "MCP tool").strip()
    if len(desc) > 480:
        desc = desc[:477].rstrip() + "..."
    params = _clean_input_schema(tool_def.get("inputSchema") or tool_def.get("parameters"))
    return {
        "type": "function",
        "function": {
            "name": fn_name,
            "description": f"[MCP:{server_name}] {desc}",
            "parameters": params,
        },
    }


def _extract_tool_result_text(result: Any) -> tuple[str, bool]:
    if not isinstance(result, dict):
        return str(result), False
    is_err = bool(result.get("isError"))
    content = result.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                itype = item.get("type")
                if itype == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif itype == "resource" and isinstance(item.get("resource"), dict):
                    res_text = item["resource"].get("text")
                    if isinstance(res_text, str):
                        parts.append(res_text)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            elif isinstance(item, str):
                parts.append(item)
    elif isinstance(content, str):
        parts.append(content)
    elif result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))

    text = "\n".join(p for p in parts if p).strip()
    if not text and result.get("structuredContent") is not None:
        text = json.dumps(result["structuredContent"], ensure_ascii=False)
    if not text:
        text = json.dumps(result, ensure_ascii=False)
    return text[:6000], is_err


def _clamp_timeout(raw: Any, default: float, *, low: float = 0.1, high: float = 30.0) -> float:
    try:
        val = float(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default
    if val != val:
        return default
    return max(low, min(high, val))


def load_mcp_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and normalize server definitions from mcp.json; return {} cleanly on miss."""
    if os.environ.get("HALOLIVE_MCP", "1").strip() == "0":
        return {}
    cfg_path = path or mcp_config_path()
    try:
        if not cfg_path.is_file():
            return {}
        raw_text = cfg_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return {}
        data = json.loads(raw_text)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    servers_raw = data.get("mcpServers")
    if not isinstance(servers_raw, dict):
        servers_raw = data.get("servers")
    if not isinstance(servers_raw, dict):
        return {}

    normalized: dict[str, dict[str, Any]] = {}
    for srv_name, entry in servers_raw.items():
        if not isinstance(srv_name, str) or not srv_name.strip() or not isinstance(entry, dict):
            continue
        if entry.get("enabled", True) is False or entry.get("disabled") is True:
            continue
        url = str(entry.get("url") or "").strip()
        cmd = str(entry.get("command") or "").strip()
        transport = str(entry.get("transport") or entry.get("type") or "").strip().lower()
        if not transport:
            transport = "http" if url else "stdio"
        if transport in ("stdio",) and not cmd:
            continue
        if transport in ("http", "sse", "streamable_http", "streamable-http") and not url:
            continue
        raw_args = entry.get("args") or []
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
        raw_env = entry.get("env") or {}
        env = {str(k): _expand_env_refs(str(v)) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        raw_hdrs = entry.get("headers") or {}
        hdrs = {str(k): _expand_env_refs(str(v)) for k, v in raw_hdrs.items()} if isinstance(raw_hdrs, dict) else {}
        allow_raw = entry.get("allow_tools")
        if allow_raw is None:
            allow_raw = entry.get("allowTools")
        deny_raw = entry.get("deny_tools")
        if deny_raw is None:
            deny_raw = entry.get("denyTools")
        allow_writes = entry.get("allow_writes")
        if allow_writes is None and "allowWrites" in entry:
            allow_writes = entry.get("allowWrites")

        normalized[srv_name.strip()] = {
            "name": srv_name.strip(),
            "transport": transport,
            "command": cmd,
            "args": args,
            "env": env,
            "url": url,
            "headers": hdrs,
            "timeout_s": _clamp_timeout(entry.get("timeout_s") or entry.get("timeout"), DEFAULT_MCP_TIMEOUT_S),
            "connect_timeout_s": _clamp_timeout(
                entry.get("connect_timeout_s"), DEFAULT_CONNECT_TIMEOUT_S, low=0.2, high=30.0
            ),
            "allow_tools": [str(x) for x in allow_raw] if isinstance(allow_raw, list) else [],
            "deny_tools": [str(x) for x in deny_raw] if isinstance(deny_raw, list) else [],
            "allow_writes": bool(allow_writes) if isinstance(allow_writes, bool) else None,
        }
    return normalized


class StdioMCPClient:
    """Thread-safe JSON-RPC 2.0 MCP client over subprocess stdio."""

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        self.name = name
        self.cfg = cfg
        self.timeout_s = float(cfg.get("timeout_s") or DEFAULT_MCP_TIMEOUT_S)
        self.connect_timeout_s = float(cfg.get("connect_timeout_s") or DEFAULT_CONNECT_TIMEOUT_S)
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._next_id = 0
        self._closed = False
        self.connected = False
        self.last_error: str | None = None
        self.tools: list[dict[str, Any]] = []

    def connect(self) -> list[dict[str, Any]]:
        cmd = [str(self.cfg["command"]), *(self.cfg.get("args") or [])]
        env = dict(os.environ)
        env.update(self.cfg.get("env") or {})
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._closed = False
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            daemon=True,
            name=f"halolive-mcp-{self.name}",
        )
        self._reader_thread.start()

        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "strixlive", "version": "0.2"},
            },
            timeout_s=self.connect_timeout_s,
        )
        self._notify("notifications/initialized", {})
        res = self._request("tools/list", {}, timeout_s=self.connect_timeout_s)
        raw_tools = res.get("tools") if isinstance(res, dict) else []
        if not isinstance(raw_tools, list):
            raw_tools = []
        self.tools = [t for t in raw_tools if isinstance(t, dict) and t.get("name")]
        self.connected = True
        self.last_error = None
        return self.tools

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout
        try:
            while not self._closed:
                line_b = stdout.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.lower().startswith("content-length:"):
                    try:
                        n_bytes = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        continue
                    while True:
                        hdr = stdout.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    body_b = stdout.read(n_bytes)
                    if not body_b:
                        break
                    line = body_b.decode("utf-8", errors="replace").strip()
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict) or "id" not in msg or msg["id"] is None:
                    continue
                try:
                    msg_id = int(msg["id"])
                except (TypeError, ValueError):
                    continue
                with self._pending_lock:
                    slot = self._pending.get(msg_id)
                if slot is not None:
                    ev, box = slot
                    box["msg"] = msg
                    ev.set()
        except Exception:
            pass
        finally:
            with self._pending_lock:
                for _mid, (ev, box) in list(self._pending.items()):
                    box.setdefault("error", "MCP server stream closed")
                    ev.set()

    def _send(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            proc.stdin.write(encoded)
            proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def _request(self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float) -> Any:
        ev = threading.Event()
        box: dict[str, Any] = {}
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = (ev, box)
        try:
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._send(payload)
            if not ev.wait(timeout=timeout_s):
                raise TimeoutError(f"MCP {self.name}.{method} timed out after {timeout_s:.2f}s")
            if "error" in box and "msg" not in box:
                raise RuntimeError(str(box["error"]))
            msg = box.get("msg") or {}
            if isinstance(msg, dict) and msg.get("error"):
                err = msg["error"]
                if isinstance(err, dict):
                    raise RuntimeError(str(err.get("message") or err))
                raise RuntimeError(str(err))
            return msg.get("result") if isinstance(msg, dict) else msg
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def call_tool(self, remote_name: str, arguments: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        eff_timeout = float(timeout_s) if timeout_s is not None else self.timeout_s
        try:
            res = self._request(
                "tools/call",
                {"name": remote_name, "arguments": arguments},
                timeout_s=eff_timeout,
            )
            text, is_err = _extract_tool_result_text(res)
            if is_err:
                return {"ok": False, "server": self.name, "tool": remote_name, "error": text}
            return {"ok": True, "server": self.name, "tool": remote_name, "content": text}
        except TimeoutError as exc:
            return {"ok": False, "server": self.name, "tool": remote_name, "error": str(exc), "timed_out": True}
        except Exception as exc:
            return {"ok": False, "server": self.name, "tool": remote_name, "error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        self._closed = True
        self.connected = False
        proc = self._proc
        self._proc = None
        if proc is not None:
            for stream_name in ("stdin", "stdout", "stderr"):
                st = getattr(proc, stream_name, None)
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)


class HttpMCPClient:
    """Bounded JSON-RPC 2.0 Streamable HTTP / SSE MCP client."""

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        self.name = name
        self.cfg = cfg
        self.url = str(cfg["url"])
        self.timeout_s = float(cfg.get("timeout_s") or DEFAULT_MCP_TIMEOUT_S)
        self.connect_timeout_s = float(cfg.get("connect_timeout_s") or DEFAULT_CONNECT_TIMEOUT_S)
        self._lock = threading.Lock()
        self._next_id = 0
        self._session_id: str | None = None
        self.connected = False
        self.last_error: str | None = None
        self.tools: list[dict[str, Any]] = []

    def _post_jsonrpc(self, payload: dict[str, Any], *, timeout_s: float, expect_reply: bool = True) -> Any:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "HaloLive-MCP/0.2",
            **(self.cfg.get("headers") or {}),
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self._session_id = sid.strip()
            if not expect_reply:
                return None
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read().decode("utf-8", errors="replace")
            if "text/event-stream" in ctype or raw.lstrip().startswith("data:") or "\ndata:" in raw:
                for line in raw.splitlines():
                    s = line.strip()
                    if not s.startswith("data:"):
                        continue
                    data_str = s[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        msg = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                        if msg.get("error"):
                            err = msg["error"]
                            raise RuntimeError(str(err.get("message") if isinstance(err, dict) else err))
                        return msg.get("result")
                return {}
            if not raw.strip():
                return {}
            msg = json.loads(raw)
            if isinstance(msg, dict) and msg.get("error"):
                err = msg["error"]
                raise RuntimeError(str(err.get("message") if isinstance(err, dict) else err))
            return msg.get("result") if isinstance(msg, dict) else msg

    def connect(self) -> list[dict[str, Any]]:
        with self._lock:
            self._next_id += 1
            init_id = self._next_id
        self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "strixlive", "version": "0.2"},
                },
            },
            timeout_s=self.connect_timeout_s,
        )
        try:
            self._post_jsonrpc(
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                timeout_s=min(2.0, self.connect_timeout_s),
                expect_reply=False,
            )
        except Exception:
            pass
        with self._lock:
            self._next_id += 1
            list_id = self._next_id
        res = self._post_jsonrpc(
            {"jsonrpc": "2.0", "id": list_id, "method": "tools/list", "params": {}},
            timeout_s=self.connect_timeout_s,
        )
        raw_tools = res.get("tools") if isinstance(res, dict) else []
        if not isinstance(raw_tools, list):
            raw_tools = []
        self.tools = [t for t in raw_tools if isinstance(t, dict) and t.get("name")]
        self.connected = True
        self.last_error = None
        return self.tools

    def call_tool(self, remote_name: str, arguments: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        eff_timeout = float(timeout_s) if timeout_s is not None else self.timeout_s
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
        try:
            res = self._post_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": remote_name, "arguments": arguments},
                },
                timeout_s=eff_timeout,
            )
            text, is_err = _extract_tool_result_text(res)
            if is_err:
                return {"ok": False, "server": self.name, "tool": remote_name, "error": text}
            return {"ok": True, "server": self.name, "tool": remote_name, "content": text}
        except TimeoutError as exc:
            return {"ok": False, "server": self.name, "tool": remote_name, "error": str(exc), "timed_out": True}
        except urllib.error.URLError as exc:
            timed_out = isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower()
            return {
                "ok": False,
                "server": self.name,
                "tool": remote_name,
                "error": str(exc),
                **({"timed_out": True} if timed_out else {}),
            }
        except Exception as exc:
            return {"ok": False, "server": self.name, "tool": remote_name, "error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        self.connected = False


class MCPManager:
    """Manages configured MCP servers, schema translation, and allowlisted routing."""

    def __init__(self, config_path: Path | None = None) -> None:
        self._config_path = config_path
        self._lock = threading.RLock()
        self._clients: dict[str, StdioMCPClient | HttpMCPClient] = {}
        self._schemas: list[dict[str, Any]] = []
        self._routes: dict[str, tuple[str, str, float]] = {}
        self._blocked: dict[str, list[str]] = {}
        self._errors: dict[str, str] = {}
        self._configured_servers: list[str] = []
        self._started = False
        self._starting = False
        self._startup_thread: threading.Thread | None = None

    def startup(self, *, background: bool = False) -> None:
        if background:
            with self._lock:
                if self._started or self._starting:
                    return
                self._starting = True

            def _bg() -> None:
                try:
                    self.reload()
                finally:
                    with self._lock:
                        self._starting = False

            t = threading.Thread(target=_bg, daemon=True, name="halolive-mcp-init")
            self._startup_thread = t
            t.start()
            return
        self.reload()

    def wait_ready(self, timeout_s: float = 10.0) -> None:
        t = self._startup_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)

    def reload(self) -> dict[str, Any]:
        from halolive.mind.capabilities import load_capabilities

        cfg_map = load_mcp_config(self._config_path)
        caps = load_capabilities()
        perms = caps.get("permissions") or {}
        search_p = caps.get("search_providers") or {}
        mcp_policies = caps.get("mcp_policies") or {}

        new_clients: dict[str, StdioMCPClient | HttpMCPClient] = {}
        new_schemas: list[dict[str, Any]] = []
        new_routes: dict[str, tuple[str, str, float, bool]] = {}
        new_blocked: dict[str, list[str]] = {}
        new_errors: dict[str, str] = {}
        used_names: set[str] = set()

        for srv_name, cfg in cfg_map.items():
            pol = mcp_policies.get(srv_name) if isinstance(mcp_policies.get(srv_name), dict) else {}
            if pol and pol.get("enabled") is False:
                continue
            if srv_name == "brave-search" and (perms.get("web_search") is False or search_p.get("brave_mcp") is False):
                continue
            if srv_name == "cua-driver" and str(perms.get("computer_use") or "read_only") == "off":
                continue

            write_policy = str(pol.get("write_policy") or "block").strip().lower()
            if srv_name == "cua-driver":
                cua_mode = str(perms.get("computer_use") or "read_only").strip().lower()
                if cua_mode == "read_only":
                    write_policy = "block"
                elif cua_mode == "ask":
                    write_policy = "ask"

            allow_writes_arg = cfg.get("allow_writes")
            if write_policy in ("ask", "allow"):
                allow_writes_arg = True

            transport = cfg["transport"]
            client: StdioMCPClient | HttpMCPClient
            if transport in ("http", "sse", "streamable_http", "streamable-http"):
                client = HttpMCPClient(srv_name, cfg)
            else:
                client = StdioMCPClient(srv_name, cfg)
            try:
                discovered = client.connect()
                new_clients[srv_name] = client
                blocked_here: list[str] = []
                for tdef in discovered:
                    remote_name = str(tdef.get("name") or "").strip()
                    if not remote_name:
                        continue
                    if not is_tool_allowed(
                        remote_name,
                        allow_tools=cfg.get("allow_tools"),
                        deny_tools=cfg.get("deny_tools"),
                        allow_writes=allow_writes_arg,
                    ):
                        blocked_here.append(remote_name)
                        continue
                    schema = mcp_tool_to_openai_schema(srv_name, tdef, used_names=used_names)
                    full_name = str(schema["function"]["name"])
                    needs_approval = bool(write_policy == "ask" and is_destructive_tool_name(remote_name))
                    new_schemas.append(schema)
                    new_routes[full_name] = (
                        srv_name,
                        remote_name,
                        float(cfg.get("timeout_s") or DEFAULT_MCP_TIMEOUT_S),
                        needs_approval,
                    )
                if blocked_here:
                    new_blocked[srv_name] = blocked_here
            except Exception as exc:
                new_errors[srv_name] = f"{type(exc).__name__}: {exc}"
                try:
                    client.close()
                except Exception:
                    pass

        with self._lock:
            old_clients = list(self._clients.values())
            self._clients = new_clients
            self._schemas = new_schemas
            self._routes = new_routes
            self._blocked = new_blocked
            self._errors = new_errors
            self._configured_servers = list(cfg_map.keys())
            self._started = True

        for old in old_clients:
            try:
                old.close()
            except Exception:
                pass
        return self.status()

    def openai_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._schemas)

    def is_mcp_tool(self, name: str) -> bool:
        with self._lock:
            return name in self._routes

    def call_tool(self, full_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            route = self._routes.get(full_name)
            client = self._clients.get(route[0]) if route else None
        if route is None or client is None:
            return {"ok": False, "error": f"MCP tool {full_name!r} is not connected"}
        srv_name, remote_name, timeout_s, needs_approval = route
        if needs_approval:
            from halolive.mind.capabilities import get_approval_queue

            summary = f"Allow {srv_name}.{remote_name}({json.dumps(arguments, ensure_ascii=False)[:180]})?"
            decision = get_approval_queue().request_approval(
                full_name,
                summary,
                source=f"mcp:{srv_name}",
                arguments=arguments,
            )
            if not decision.get("approved"):
                return {
                    "ok": False,
                    "denied": True,
                    "server": srv_name,
                    "tool": remote_name,
                    "reason": str(decision.get("reason") or "denied"),
                    "error": f"User did not approve {srv_name}.{remote_name}",
                }
        return client.call_tool(remote_name, arguments, timeout_s=timeout_s)

    def status(self) -> dict[str, Any]:
        with self._lock:
            servers: list[dict[str, Any]] = []
            counts: dict[str, int] = {}
            for srv_name, _remote, _to, _ask in self._routes.values():
                counts[srv_name] = counts.get(srv_name, 0) + 1
            for srv_name in self._configured_servers:
                connected = srv_name in self._clients and bool(self._clients[srv_name].connected)
                servers.append(
                    {
                        "name": srv_name,
                        "connected": connected,
                        "tools": counts.get(srv_name, 0),
                        "blocked_tools": list(self._blocked.get(srv_name, [])),
                        "error": self._errors.get(srv_name),
                    }
                )
            return {
                "configured": bool(self._configured_servers),
                "started": self._started,
                "tool_count": len(self._schemas),
                "servers": servers,
                "connected_servers": [s["name"] for s in servers if s["connected"]],
            }

    def shutdown(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._schemas.clear()
            self._routes.clear()
            self._started = False
        for client in clients:
            try:
                client.close()
            except Exception:
                pass


_MCP_LOCK = threading.Lock()
_MCP_MANAGER: MCPManager | None = None


def get_mcp_manager() -> MCPManager:
    global _MCP_MANAGER
    with _MCP_LOCK:
        if _MCP_MANAGER is None:
            _MCP_MANAGER = MCPManager()
            atexit.register(_MCP_MANAGER.shutdown)
        return _MCP_MANAGER


def reset_mcp_manager(config_path: Path | None = None) -> MCPManager:
    global _MCP_MANAGER
    with _MCP_LOCK:
        if _MCP_MANAGER is not None:
            _MCP_MANAGER.shutdown()
        _MCP_MANAGER = MCPManager(config_path=config_path)
        return _MCP_MANAGER
