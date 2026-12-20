# SPDX-License-Identifier: Apache-2.0
"""Unified connector inventory, configuration, and health checks for StrixLive UI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any

from halolive.mind.capabilities import _has_keyfile_var, key_status, load_capabilities, update_capabilities
from halolive.mind.outlook import (
    outlook_config_summary,
    outlook_configured,
    outlook_save_config,
    outlook_test_connection,
)

DEFAULT_CONNECTORS_PATH = Path.home() / ".config" / "halolive" / "connectors.json"
_LOCK = threading.RLock()


def connectors_path() -> Path:
    raw = os.environ.get("HALOLIVE_CONNECTORS_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_CONNECTORS_PATH


def load_connectors_store(path: Path | None = None) -> dict[str, Any]:
    p = path or connectors_path()
    base: dict[str, Any] = {
        "mac_bridge": {"url": "", "token": ""},
        "api_keys": {},
        "notion": {"default_page_id": "", "write_policy": "ask"},
        "obsidian": {"vault_path": "", "notes_folder": "StrixLive", "write_policy": "ask"},
    }
    if not p.is_file():
        return base
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if isinstance(raw.get("mac_bridge"), dict):
                base["mac_bridge"]["url"] = str(raw["mac_bridge"].get("url") or "").strip().rstrip("/")
                base["mac_bridge"]["token"] = str(raw["mac_bridge"].get("token") or "").strip()
            if isinstance(raw.get("api_keys"), dict):
                base["api_keys"] = {
                    str(k).strip(): str(v).strip()
                    for k, v in raw["api_keys"].items()
                    if str(k).strip() and str(v or "").strip()
                }
            if isinstance(raw.get("notion"), dict):
                nwp = str(raw["notion"].get("write_policy") or "ask").strip().lower()
                base["notion"]["default_page_id"] = str(raw["notion"].get("default_page_id") or "").strip()
                base["notion"]["write_policy"] = nwp if nwp in ("block", "ask", "allow") else "ask"
            if isinstance(raw.get("obsidian"), dict):
                owp = str(raw["obsidian"].get("write_policy") or "ask").strip().lower()
                base["obsidian"]["vault_path"] = str(raw["obsidian"].get("vault_path") or "").strip()
                base["obsidian"]["notes_folder"] = str(raw["obsidian"].get("notes_folder") or "StrixLive").strip() or "StrixLive"
                base["obsidian"]["write_policy"] = owp if owp in ("block", "ask", "allow") else "ask"
    except Exception:
        pass
    return base


def _save_connectors_store(data: dict[str, Any], path: Path | None = None) -> None:
    p = path or connectors_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, p)


def get_mac_bridge_config() -> tuple[str, str]:
    env_url = os.environ.get("HALOLIVE_MAC_BRIDGE_URL", "").strip().rstrip("/")
    env_tok = os.environ.get("HALOLIVE_MAC_BRIDGE_TOKEN", "").strip()
    if env_url:
        return env_url, env_tok
    st = load_connectors_store().get("mac_bridge") or {}
    return str(st.get("url") or "").strip().rstrip("/"), str(st.get("token") or "").strip() or env_tok


def _probe_mac_bridge(url: str) -> tuple[bool, dict[str, Any]]:
    if not url:
        return False, {}
    try:
        req = urllib.request.Request(f"{url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=1.2) as r:
            if r.status == 200:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
                return True, (data if isinstance(data, dict) else {})
    except Exception:
        pass
    return False, {}


def _detect_tailscale_serve_url() -> str:
    if not shutil.which("tailscale"):
        return ""
    try:
        cp = subprocess.run(["tailscale", "serve", "status"], capture_output=True, text=True, timeout=2.0, check=False)
        for line in (cp.stdout or "").splitlines():
            s = line.strip()
            if s.startswith("https://"):
                return s.split()[0]
    except Exception:
        pass
    return ""


def _read_agent_keyfile_var(env_var: str) -> str:
    kdir = Path.home() / ".config" / "agent-keys"
    if not kdir.is_dir():
        return ""
    for p in sorted(kdir.glob("*.env")):
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("export "):
                    s = s[7:].strip()
                if s.startswith(f"{env_var}="):
                    val = s.split("=", 1)[1].strip().strip("'\"")
                    if val:
                        return val
        except OSError:
            continue
    return ""


_API_KEY_SPECS: dict[str, dict[str, Any]] = {
    "brave": {
        "env": "BRAVE_API_KEY",
        "alt_envs": (),
        "label": "Brave Search API Key",
        "placeholder": "BSA...",
        "reload_mcp": True,
    },
    "exa": {
        "env": "EXA_API_KEY",
        "alt_envs": (),
        "label": "Exa API Key",
        "placeholder": "exa-...",
        "reload_mcp": False,
    },
    "tavily": {
        "env": "TAVILY_API_KEY",
        "alt_envs": (),
        "label": "Tavily API Key",
        "placeholder": "tvly-...",
        "reload_mcp": False,
    },
    "serper": {
        "env": "SERPER_API_KEY",
        "alt_envs": (),
        "label": "Serper API Key",
        "placeholder": "Serper X-API-KEY",
        "reload_mcp": False,
    },
    "firecrawl": {
        "env": "FIRECRAWL_API_KEY",
        "alt_envs": (),
        "label": "Firecrawl API Key",
        "placeholder": "fc-...",
        "reload_mcp": False,
    },
    "github": {
        "env": "GITHUB_TOKEN",
        "alt_envs": ("GITHUB_MCP_TOKEN",),
        "label": "GitHub Personal Access Token",
        "placeholder": "ghp_... or github_pat_...",
        "reload_mcp": False,
    },
    "huggingface": {
        "env": "HF_TOKEN",
        "alt_envs": (),
        "label": "Hugging Face Access Token",
        "placeholder": "hf_...",
        "reload_mcp": False,
    },
    "notion": {
        "env": "NOTION_API_KEY",
        "alt_envs": ("NOTION_TOKEN",),
        "label": "Notion Integration Token",
        "placeholder": "ntn_... or secret_...",
        "reload_mcp": False,
    },
}


def _notion_has_keyfile() -> bool:
    raw = os.environ.get("HALOLIVE_NOTION_KEY_PATH", "").strip()
    kf = Path(raw).expanduser() if raw else (Path.home() / ".config" / "notion" / "api_key")
    if kf.is_file():
        try:
            return bool(kf.read_text(encoding="utf-8", errors="ignore").strip())
        except OSError:
            return False
    return False


def _mask_secret(val: str) -> str:
    clean = str(val or "").strip()
    if not clean:
        return ""
    if len(clean) <= 8:
        return "••••"
    return f"{clean[:3]}…{clean[-4:]}"


def resolve_api_key(env_var: str, alt_envs: tuple[str, ...] = ()) -> str:
    """Resolve an API key from connectors.json first, then os.environ, then ~/.config/agent-keys."""
    names = (env_var, *alt_envs)
    stored = load_connectors_store().get("api_keys") or {}
    for name in names:
        v = str(stored.get(name) or "").strip()
        if v:
            return v
    for name in names:
        v = os.environ.get(name, "").strip()
        if v:
            return v
    for name in names:
        v = _read_agent_keyfile_var(name)
        if v:
            return v
    return ""


def api_key_meta(env_var: str, alt_envs: tuple[str, ...] = ()) -> dict[str, Any]:
    """Return non-secret key status + masked preview for one provider env var."""
    names = (env_var, *alt_envs)
    stored = load_connectors_store().get("api_keys") or {}
    for name in names:
        v = str(stored.get(name) or "").strip()
        if v:
            return {"has_key": True, "source": "connectors", "masked": _mask_secret(v)}
    for name in names:
        v = os.environ.get(name, "").strip()
        if v:
            return {"has_key": True, "source": "env", "masked": _mask_secret(v)}
    for name in names:
        v = _read_agent_keyfile_var(name)
        if v:
            return {"has_key": True, "source": "keyfile", "masked": _mask_secret(v)}
    return {"has_key": False, "source": "none", "masked": ""}


def hydrate_connector_api_keys() -> None:
    """Mirror persisted UI API keys into os.environ for tools and child processes."""
    stored = load_connectors_store().get("api_keys") or {}
    for k, v in stored.items():
        clean = str(v or "").strip()
        if clean and k:
            os.environ[k] = clean


def _key_spec_payload(cid: str) -> dict[str, Any] | None:
    spec = _API_KEY_SPECS.get(cid)
    if not spec:
        return None
    meta = api_key_meta(spec["env"], spec["alt_envs"])
    return {
        "env": spec["env"],
        "label": spec["label"],
        "placeholder": spec["placeholder"],
        **meta,
    }


def _find_cli_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for base in (
        Path.home() / ".local" / "state" / "omarchy" / "agent-accounts" / "bin" / name,
        Path.home() / ".local" / "bin" / name,
    ):
        if base.is_file():
            return str(base)
    return ""


def connectors_catalog() -> dict[str, Any]:
    """Return safe, live inventory of Personal, Search/Knowledge, and Dev/Desktop connectors."""
    from halolive.mind.mcp import get_mcp_manager
    from halolive.mind.tools.search import exhausted_search_providers
    from halolive.mind.vbd_bridge import vbd_status

    hydrate_connector_api_keys()
    caps = load_capabilities()
    perms = caps.get("permissions") or {}
    search_p = caps.get("search_providers") or {}
    keys = key_status()
    exhausted = exhausted_search_providers()
    mcp_map = {str(s.get("name")): s for s in (get_mcp_manager().status().get("servers") or []) if isinstance(s, dict)}

    ol_sum = outlook_config_summary()
    ol_ok = outlook_configured()
    bridge_url, bridge_tok = get_mac_bridge_config()
    bridge_up, bridge_health = _probe_mac_bridge(bridge_url)
    bridge_tools = bridge_health.get("tools") if isinstance(bridge_health.get("tools"), dict) else {}

    local_gog = bool(_find_cli_bin("gog"))
    local_rem = bool(_find_cli_bin("remindctl"))
    local_imsg = bool(_find_cli_bin("imsg"))

    items: list[dict[str, Any]] = []

    mcp_pols = caps.get("mcp_policies") or {}
    nar_cfg = caps.get("narration") or {}
    personal_on = str(perms.get("personal_comms") or "read_only") != "off"

    def _add(
        cid: str,
        name: str,
        category: str,
        status: str,
        detail: str,
        *,
        slug: str = "",
        enabled: bool | None = None,
        toggleable: bool = False,
        testable: bool = True,
        setup_hint: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        is_on = (status == "connected") if enabled is None else bool(enabled)
        row: dict[str, Any] = {
            "id": cid,
            "slug": slug or cid.replace("_", "-"),
            "name": name,
            "category": category,
            "status": status,
            "detail": detail,
            "enabled": is_on,
            "toggleable": toggleable,
            "testable": testable,
            "setup_hint": setup_hint,
        }
        if extra:
            row.update(extra)
        kspec = _key_spec_payload(cid)
        if kspec is not None:
            row["key_spec"] = kspec
        items.append(row)

    # 1. Personal & Comms
    if ol_ok:
        ol_status = "connected"
        ol_detail = f"Read & manage Outlook inbox and calendar via Microsoft Graph ({ol_sum['tenant_id']})"
    elif ol_sum["has_client_id"]:
        ol_status = "needs_auth"
        ol_detail = f"Azure app {ol_sum['client_id_preview']} saved — click to sign in with Microsoft"
    else:
        ol_status = "needs_setup"
        ol_detail = "Microsoft Graph OAuth2 mail and calendar (runs natively on strix1 & Mac)"
    _add(
        "outlook",
        "Outlook",
        "personal",
        ol_status,
        ol_detail,
        slug="microsoft-graph",
        enabled=personal_on and ol_ok,
        toggleable=True,
        setup_hint="Click Configure to sign in with Device Code or paste a redirect URL.",
        extra={"config": ol_sum, "policy": perms.get("personal_comms", "read_only")},
    )

    if bridge_url and bridge_up:
        br_status = "connected"
        br_detail = f"Connected to Mac companion at {bridge_url}"
    elif bridge_url:
        br_status = "error"
        br_detail = f"Mac bridge configured at {bridge_url} (currently unreachable)"
    else:
        br_status = "needs_setup"
        br_detail = "Proxy Apple Reminders, iMessage, gog, and live Mac screen frames"
    _add(
        "mac_bridge",
        "Mac Companion",
        "personal",
        br_status,
        br_detail,
        slug="strixlive-bridge",
        enabled=bool(bridge_url),
        toggleable=False,
        extra={"url": bridge_url, "has_token": bool(bridge_tok), "remote_tools": bridge_tools},
    )

    for cid, label, cli_name, has_loc, br_key, desc_idle, hint in (
        ("gmail", "Gmail & Calendar", "gog", local_gog, "gog", "Read and search Gmail threads and Google Calendar via gog", "Run 'gog auth login' on Mac and connect Companion Bridge"),
        ("reminders", "Apple Reminders", "remindctl", local_rem, "remindctl", "List and add macOS Reminders tasks via remindctl", "Run 'remindctl authorize' on Mac and connect Companion Bridge"),
        ("imessage", "iMessage & SMS", "imsg", local_imsg, "imsg", "Read recent chats and draft replies via imsg", "Grant Terminal Full Disk Access on Mac and connect Companion Bridge"),
    ):
        via_bridge = bool(bridge_up and bridge_tools.get(br_key))
        if via_bridge:
            st, det = "connected", f"{desc_idle} (active via Mac Bridge)"
        elif has_loc:
            st, det = "ready", desc_idle
        else:
            st, det = "not_installed", f"{desc_idle} (Mac CLI: {cli_name})"
        _add(
            cid,
            label,
            "personal",
            st,
            det,
            slug=cli_name,
            enabled=personal_on and (via_bridge or has_loc),
            toggleable=True,
            setup_hint=hint,
        )

    # 2. Search & Knowledge (already installed on strix1)
    b_mcp = mcp_map.get("brave-search") or {}
    b_wp = str((mcp_pols.get("brave-search") or {}).get("write_policy") or "block")
    b_meta = api_key_meta("BRAVE_API_KEY")
    b_enabled = bool(search_p.get("brave_api", True) or search_p.get("brave_mcp", True))
    if b_mcp.get("connected"):
        b_st, b_det = "connected", f"Live web search via Brave API & MCP ({b_mcp.get('tools', 0)} tools)"
    elif b_meta["has_key"] or keys.get("brave"):
        b_st, b_det = "ready", "Web search via Brave Search API"
    else:
        b_st, b_det = "needs_setup", "Web search via Brave Search API (add API key)"
    _add(
        "brave",
        "Brave Search",
        "search",
        b_st,
        b_det,
        slug="brave-search",
        enabled=b_enabled,
        toggleable=True,
        extra={"mcp_server": "brave-search", "write_policy": b_wp},
    )

    for cid, label, slug, env_name, desc, toggle_k in (
        ("exa", "Exa", "exa-ai", "EXA_API_KEY", "Neural web and research page search for AI agents", "exa"),
        ("tavily", "Tavily", "tavily-ai", "TAVILY_API_KEY", "Citation-focused web search for real-time answers", "tavily"),
        ("serper", "Serper", "google-serp", "SERPER_API_KEY", "Fast Google SERP organic search results", "serper"),
    ):
        t_on = bool(search_p.get(toggle_k, True))
        key_ok = bool(api_key_meta(env_name)["has_key"] or keys.get(cid))
        if exhausted.get(cid):
            st, det = "warning", f"{desc} — credits exhausted ({exhausted[cid]})"
        elif key_ok and t_on:
            st, det = "connected", desc
        elif key_ok:
            st, det = "ready", f"{desc} (paused)"
        else:
            st, det = "needs_setup", f"{desc} (add API key)"
        _add(cid, label, "search", st, det, slug=slug, enabled=bool(key_ok and t_on), toggleable=bool(key_ok), testable=True)

    fc_meta = api_key_meta("FIRECRAWL_API_KEY")
    has_firecrawl = bool(fc_meta["has_key"] or _has_keyfile_var("FIRECRAWL_API_KEY"))
    _add(
        "firecrawl",
        "Firecrawl",
        "search",
        "ready" if has_firecrawl else "needs_setup",
        "Web page Markdown crawling (API key ready)" if has_firecrawl else "Web page Markdown crawling (add API key)",
        slug="firecrawl-key",
        enabled=has_firecrawl,
        toggleable=False,
        testable=True,
    )

    ddgs_on = bool(search_p.get("ddgs_fallback", True))
    _add(
        "ddgs_fallback",
        "DuckDuckGo & Wiki",
        "search",
        "connected" if ddgs_on else "ready",
        "Keyless web & Wikipedia backup search",
        slug="ddgs-fallback",
        enabled=ddgs_on,
        toggleable=True,
        testable=False,
    )

    sb = mcp_map.get("shared-brain") or {}
    sb_pol = mcp_pols.get("shared-brain") or {}
    sb_en = bool(sb_pol.get("enabled", True))
    _add(
        "shared_brain",
        "Shared Brain",
        "search",
        "connected" if sb.get("connected") else ("error" if sb.get("error") else "needs_setup"),
        f"Persistent Obsidian & secondbrain memory ({sb.get('tools', 0)} tools active)" if sb.get("connected") else str(sb.get("error") or "SecondBrain MCP server"),
        slug="shared-brain-mcp",
        enabled=sb_en and bool(sb.get("connected")),
        toggleable=True,
        extra={"mcp_server": "shared-brain", "write_policy": str(sb_pol.get("write_policy") or "block")},
    )

    kc = caps.get("knowledge_connectors") or {}
    store = load_connectors_store()
    not_cfg = store.get("notion") or {}
    not_meta = api_key_meta("NOTION_API_KEY", ("NOTION_TOKEN",))
    not_has_key = bool(not_meta["has_key"] or _notion_has_keyfile())
    not_on = bool(kc.get("notion", True))
    if not_has_key and not_on:
        not_st, not_det = "connected", "Search, read & append Notion pages and databases"
    elif not_has_key:
        not_st, not_det = "ready", "Notion knowledgebase & memory (paused)"
    else:
        not_st, not_det = "needs_setup", "Search, read & append Notion pages (add integration token)"
    _add(
        "notion",
        "Notion",
        "search",
        not_st,
        not_det,
        slug="notion-api",
        enabled=bool(not_has_key and not_on),
        toggleable=True,
        testable=True,
        setup_hint="Create an internal integration at notion.so/my-integrations, paste its ntn_ token below, and share target pages with it.",
        extra={"default_page_id": not_cfg.get("default_page_id", ""), "write_policy": not_cfg.get("write_policy", "ask")},
    )

    from halolive.mind.knowledge import get_obsidian_config

    obs_cfg = get_obsidian_config()
    obs_vpath = obs_cfg["vault_path"]
    obs_valid = bool(obs_vpath and Path(obs_vpath).expanduser().is_dir())
    obs_on = bool(kc.get("obsidian", True))
    if obs_valid and obs_on:
        obs_st, obs_det = "connected", f"Obsidian Markdown vault at {obs_vpath}"
    elif obs_valid:
        obs_st, obs_det = "ready", f"Obsidian vault at {obs_vpath} (paused)"
    elif obs_vpath:
        obs_st, obs_det = "error", f"Obsidian vault path not found: {obs_vpath}"
    else:
        obs_st, obs_det = "needs_setup", "Search, read & write local Markdown notes in an Obsidian vault"
    _add(
        "obsidian",
        "Obsidian",
        "search",
        obs_st,
        obs_det,
        slug="obsidian-vault",
        enabled=bool(obs_valid and obs_on),
        toggleable=True,
        testable=True,
        setup_hint="Enter your Obsidian vault folder path (or /mnt/nas/... path on strix1) and click Save & Index Vault.",
        extra={
            "vault_path": obs_vpath,
            "notes_folder": obs_cfg["notes_folder"],
            "write_policy": obs_cfg["write_policy"],
        },
    )

    # 3. Dev, Agents & Desktop
    gh_bin = _find_cli_bin("gh")
    gh_ok = bool(api_key_meta("GITHUB_TOKEN", ("GITHUB_MCP_TOKEN",))["has_key"] or keys.get("github"))
    _add(
        "github",
        "GitHub",
        "dev",
        "connected" if gh_ok else ("ready" if gh_bin else "needs_setup"),
        "Search repos, inspect PRs & issues via GitHub API and gh CLI" if gh_ok else "GitHub CLI and token lookup",
        slug="github-cli",
        enabled=bool(gh_ok or gh_bin),
        toggleable=False,
    )

    hf_bin = _find_cli_bin("hf")
    hf_ok = bool(api_key_meta("HF_TOKEN")["has_key"])
    _add(
        "huggingface",
        "Hugging Face",
        "dev",
        "connected" if (hf_bin or hf_ok) else "ready",
        "Discover models, datasets, and GGUF weights via Hub API & hf CLI",
        slug="huggingface-hub",
        enabled=True,
        toggleable=False,
    )

    for cid, label, srv_name, desc in (
        ("cua_driver", "Computer Use", "cua-driver", "Control macOS/Linux UI and browser actions safely via Cua MCP"),
        ("fleet_machines", "Fleet Machines", "fleet-machines", "Inspect cluster machines, GPU thermals, and remote workloads"),
    ):
        s = mcp_map.get(srv_name) or {}
        pol = mcp_pols.get(srv_name) or {}
        en = bool(pol.get("enabled", True))
        _add(
            cid,
            label,
            "dev",
            "connected" if s.get("connected") else ("error" if s.get("error") else "needs_setup"),
            f"{desc} ({s.get('tools', 0)} tools)" if s.get("connected") else str(s.get("error") or desc),
            slug=srv_name,
            enabled=en and bool(s.get("connected")),
            toggleable=True,
            extra={"mcp_server": srv_name, "write_policy": str(pol.get("write_policy") or "block")},
        )

    has_claude = bool(_find_cli_bin("claude"))
    has_codex = bool(_find_cli_bin("codex"))
    ca_names = [n for n, ok in (("claude", has_claude), ("codex", has_codex)) if ok]
    ca_on = str(perms.get("coding_agents") or "ask") != "off"
    _add(
        "coding_agents",
        "Coding Agents",
        "dev",
        "connected" if (ca_names and ca_on) else ("ready" if ca_names else "not_installed"),
        f"Dispatch {', '.join(ca_names)} tasks in isolated git worktrees" if ca_names else "Claude Code / Codex worktree dispatcher",
        slug="claude-codex",
        enabled=bool(ca_names and ca_on),
        toggleable=bool(ca_names),
        testable=False,
    )

    vbd = vbd_status()
    vbd_on = bool(nar_cfg.get("vbd_voice_bridge", False))
    _add(
        "vbd_voice",
        "VBD Voice",
        "dev",
        "connected" if (vbd.get("voice_stack_reachable") and vbd_on) else ("ready" if vbd.get("voice_stack_configured") else "not_installed"),
        "Hands-free dictation and hotkey relay via ~/.voice-stack",
        slug="vbd-handy",
        enabled=vbd_on,
        toggleable=True,
        testable=False,
    )

    ts_url = _detect_tailscale_serve_url()
    has_ts = bool(shutil.which("tailscale"))
    _add(
        "tailscale",
        "Tailscale HTTPS",
        "dev",
        "connected" if ts_url else ("ready" if has_ts else "not_installed"),
        f"Tailnet HTTPS proxy active at {ts_url}" if ts_url else "Tailscale encrypted remote access",
        slug="tailscale-serve",
        enabled=bool(ts_url or has_ts),
        toggleable=False,
        testable=False,
        extra={"https_url": ts_url},
    )

    connected_n = sum(1 for row in items if row["status"] == "connected")
    return {"ok": True, "connected_count": connected_n, "total_count": len(items), "connectors": items}


def configure_connector(connector_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    cid = str(connector_id or "").strip().lower()
    if cid in _API_KEY_SPECS and (payload.get("clear_key") is True or "api_key" in payload):
        spec = _API_KEY_SPECS[cid]
        env_var = spec["env"]
        alt_envs = spec["alt_envs"]
        raw_key = "" if payload.get("clear_key") is True else str(payload.get("api_key") or "").strip()
        with _LOCK:
            cur = load_connectors_store()
            api_keys = dict(cur.get("api_keys") or {})
            if not raw_key:
                old_val = api_keys.pop(env_var, "")
                for alt in alt_envs:
                    api_keys.pop(alt, None)
                cur["api_keys"] = api_keys
                _save_connectors_store(cur)
                if old_val and os.environ.get(env_var) == old_val:
                    os.environ.pop(env_var, None)
                if spec["reload_mcp"]:
                    from halolive.mind.mcp import get_mcp_manager

                    threading.Thread(target=get_mcp_manager().reload, daemon=True, name="halolive-mcp-key").start()
                return {"ok": True, "id": cid, "cleared": True, **api_key_meta(env_var, alt_envs)}
            api_keys[env_var] = raw_key
            cur["api_keys"] = api_keys
            _save_connectors_store(cur)
        os.environ[env_var] = raw_key
        if cid in ("brave", "exa", "tavily", "serper"):
            from halolive.mind.tools.search import clear_exhausted_providers

            clear_exhausted_providers(cid)
            if cid == "brave":
                update_capabilities({"search_providers": {"brave_api": True, "brave_mcp": True}})
            else:
                update_capabilities({"search_providers": {cid: True}})
        if spec["reload_mcp"]:
            from halolive.mind.mcp import get_mcp_manager

            threading.Thread(target=get_mcp_manager().reload, daemon=True, name="halolive-mcp-key").start()
        return {"ok": True, "id": cid, "saved": True, **api_key_meta(env_var, alt_envs)}

    if "write_policy" in payload and cid in ("brave", "shared_brain", "cua_driver", "fleet_machines"):
        wp = str(payload.get("write_policy") or "block").strip().lower()
        if wp not in ("block", "ask", "allow"):
            return {"ok": False, "error": f"Invalid write_policy {wp!r}"}
        srv_name = {"brave": "brave-search", "shared_brain": "shared-brain", "cua_driver": "cua-driver", "fleet_machines": "fleet-machines"}[cid]
        update_capabilities({"mcp_policies": {srv_name: {"write_policy": wp}}})
        from halolive.mind.mcp import get_mcp_manager

        threading.Thread(target=get_mcp_manager().reload, daemon=True, name="halolive-mcp-policy").start()
        return {"ok": True, "id": cid, "write_policy": wp}

    if "enabled" in payload:
        on = bool(payload["enabled"])
        if cid == "brave":
            update_capabilities({"search_providers": {"brave_api": on, "brave_mcp": on}})
            from halolive.mind.mcp import get_mcp_manager

            threading.Thread(target=get_mcp_manager().reload, daemon=True, name="halolive-mcp-toggle").start()
            return {"ok": True, "id": cid, "enabled": on}
        if cid in ("exa", "tavily", "serper", "ddgs_fallback"):
            update_capabilities({"search_providers": {cid: on}})
            return {"ok": True, "id": cid, "enabled": on}
        if cid in ("shared_brain", "cua_driver", "fleet_machines"):
            srv_name = {"shared_brain": "shared-brain", "cua_driver": "cua-driver", "fleet_machines": "fleet-machines"}[cid]
            update_capabilities({"mcp_policies": {srv_name: {"enabled": on}}})
            from halolive.mind.mcp import get_mcp_manager

            threading.Thread(target=get_mcp_manager().reload, daemon=True, name="halolive-mcp-toggle").start()
            return {"ok": True, "id": cid, "enabled": on}
        if cid == "vbd_voice":
            update_capabilities({"narration": {"vbd_voice_bridge": on}})
            return {"ok": True, "id": cid, "enabled": on}
        if cid == "coding_agents":
            update_capabilities({"permissions": {"coding_agents": "ask" if on else "off"}})
            return {"ok": True, "id": cid, "enabled": on}
        if cid in ("outlook", "gmail", "reminders", "imessage"):
            update_capabilities({"permissions": {"personal_comms": "read_only" if on else "off"}})
            return {"ok": True, "id": cid, "enabled": on}
        if cid in ("notion", "obsidian"):
            update_capabilities({"knowledge_connectors": {cid: on}})
            return {"ok": True, "id": cid, "enabled": on}

    if cid == "notion":
        wp = str(payload.get("write_policy") or "").strip().lower()
        with _LOCK:
            cur = load_connectors_store()
            ncfg = dict(cur.get("notion") or {"default_page_id": "", "write_policy": "ask"})
            if "default_page_id" in payload:
                ncfg["default_page_id"] = str(payload.get("default_page_id") or "").strip()
            if wp:
                if wp not in ("block", "ask", "allow"):
                    return {"ok": False, "error": f"Invalid write_policy {wp!r}"}
                ncfg["write_policy"] = wp
            cur["notion"] = ncfg
            _save_connectors_store(cur)
        return {"ok": True, "id": cid, **ncfg}

    if cid == "obsidian":
        from halolive.mind.capabilities import is_restricted_folder_path, upsert_shared_folder

        wp = str(payload.get("write_policy") or "").strip().lower()
        vpath = str(payload.get("vault_path") or "").strip() if "vault_path" in payload else None
        if vpath:
            bad = is_restricted_folder_path(vpath)
            if bad:
                return {"ok": False, "error": bad}
        with _LOCK:
            cur = load_connectors_store()
            ocfg = dict(cur.get("obsidian") or {"vault_path": "", "notes_folder": "StrixLive", "write_policy": "ask"})
            if vpath is not None:
                ocfg["vault_path"] = vpath
            if "notes_folder" in payload:
                ocfg["notes_folder"] = str(payload.get("notes_folder") or "StrixLive").strip().strip("/\\") or "StrixLive"
            if wp:
                if wp not in ("block", "ask", "allow"):
                    return {"ok": False, "error": f"Invalid write_policy {wp!r}"}
                ocfg["write_policy"] = wp
            cur["obsidian"] = ocfg
            _save_connectors_store(cur)
        indexed = False
        final_vpath = str(ocfg.get("vault_path") or "").strip()
        if payload.get("index_in_rag") and final_vpath and Path(final_vpath).expanduser().is_dir():
            up = upsert_shared_folder({"id": "obsidian-vault", "label": "Obsidian Vault", "path": final_vpath, "mode": "index", "tags": ["obsidian", "notes"]})
            if up.get("ok"):
                from halolive.mind.projects_index import build_shared_folder_index

                threading.Thread(target=build_shared_folder_index, args=(up.get("shared_folders"),), daemon=True, name="halolive-obs-idx").start()
                indexed = True
        return {"ok": True, "id": cid, "indexed": indexed, **ocfg}

    if cid == "outlook":
        if "personal_comms" in payload:
            update_capabilities({"permissions": {"personal_comms": payload["personal_comms"]}})
        return outlook_save_config(
            str(payload.get("client_id") or ""),
            str(payload.get("client_secret") or ""),
            str(payload.get("tenant_id") or "common"),
        )
    if cid == "mac_bridge":
        with _LOCK:
            cur = load_connectors_store()
            url = str(payload.get("url") or "").strip().rstrip("/")
            tok = str(payload.get("token") or "").strip()
            cur["mac_bridge"]["url"] = url
            if "token" in payload:
                cur["mac_bridge"]["token"] = tok
            _save_connectors_store(cur)
        up, health = _probe_mac_bridge(url)
        return {"ok": True, "url": url, "reachable": up, "remote_tools": health.get("tools") if isinstance(health, dict) else {}}
    return {"ok": False, "error": f"Connector {cid!r} does not accept config updates here"}


def test_connector(connector_id: str) -> dict[str, Any]:
    cid = str(connector_id or "").strip().lower()
    if cid == "outlook":
        return outlook_test_connection()
    if cid == "mac_bridge":
        url, _ = get_mac_bridge_config()
        if not url:
            return {"ok": False, "error": "Mac Bridge URL not configured"}
        up, health = _probe_mac_bridge(url)
        return {"ok": up, "url": url, "tools": health.get("tools") if up else None, **({} if up else {"error": f"Unreachable at {url}"})}
    if cid in ("reminders", "gmail", "imessage"):
        from halolive.mind.personal import get_calendar_events, list_recent_messages, list_reminders

        if cid == "reminders":
            return list_reminders("today")
        if cid == "gmail":
            return list_recent_messages(limit=3, channel="gmail")
        return list_recent_messages(limit=3, channel="imessage")
    if cid == "firecrawl":
        meta = api_key_meta("FIRECRAWL_API_KEY")
        return {"ok": bool(meta["has_key"]), "provider": "firecrawl", "source": meta["source"], **({} if meta["has_key"] else {"error": "FIRECRAWL_API_KEY not configured"})}
    if cid in ("brave", "exa", "tavily", "serper"):
        from halolive.mind.tools.search import web_search

        res = web_search("Strix Halo", max_results=2, provider=cid)
        return {"ok": bool(res.get("ok")), "provider": cid, "count": len(res.get("results") or []), **({"error": res.get("error")} if not res.get("ok") else {})}
    if cid == "github":
        from halolive.mind.tools.workbench import github_lookup

        return github_lookup("search_repos", query="strixlive")
    if cid == "huggingface":
        from halolive.mind.tools.workbench import search_huggingface

        return search_huggingface("Qwen3-TTS", limit=2)
    if cid == "notion":
        from halolive.mind.knowledge import notion_test_connection

        return notion_test_connection()
    if cid == "obsidian":
        from halolive.mind.knowledge import obsidian_test_connection

        return obsidian_test_connection()
    if cid in ("shared_brain", "cua_driver", "fleet_machines"):
        from halolive.mind.mcp import get_mcp_manager

        srv_name = {"shared_brain": "shared-brain", "cua_driver": "cua-driver", "fleet_machines": "fleet-machines"}[cid]
        for s in get_mcp_manager().status().get("servers") or []:
            if s.get("name") == srv_name:
                return {"ok": bool(s.get("connected")), **s}
        return {"ok": False, "error": f"{srv_name} not configured"}
    return {"ok": False, "error": f"No live test available for {cid!r}"}
