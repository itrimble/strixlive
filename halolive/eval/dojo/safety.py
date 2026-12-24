# SPDX-License-Identifier: Apache-2.0
"""Guards: no live call, GPU lock held, no writes to real memory, canned read-only tools."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator, MutableMapping


class NotSafe(RuntimeError):
    """The box is in use, or its state could not be confirmed."""


# Fixed results, so the same seed sees the same facts and nothing private or live is read.
ALLOWED_TOOLS: dict[str, dict[str, Any]] = {
    "get_weather": {"ok": True, "location": "Mobile, Alabama", "temp_f": 61, "conditions": "light rain",
                    "high_f": 64, "low_f": 52, "tomorrow": "clearing by noon, high 66"},
    "web_search": {"ok": True, "results": [{"title": "Harbor Street ferry timetable", "url": "https://example.org/ferry",
                   "snippet": "Last ferry leaves at 9:10 PM Monday to Saturday. No Sunday service."}]},
    "fetch_url": {"ok": True, "title": "Harbor Street ferry timetable",
                  "text": "Last ferry leaves at 9:10 PM Monday to Saturday. No Sunday service."},
    "search_projects": {"ok": True, "results": []},
}


# What the same tools say about anything the canned results do not cover.
NO_MATCH = {
    "web_search": {"ok": True, "results": []},
    "fetch_url": {"ok": False, "error": "page could not be loaded"},
}


class RecordedTools:
    def __init__(self, results: dict[str, dict[str, Any]] | None = None) -> None:
        self.results = {**ALLOWED_TOOLS, **(results or {})}
        self.trace: list[dict[str, Any]] = []

    def schemas(self) -> list[dict[str, Any]]:
        from halolive.mind.tools import TOOL_SCHEMAS

        return [t for t in TOOL_SCHEMAS if t["function"]["name"] in ALLOWED_TOOLS]

    def execute(self, name: str, raw_args: Any, trace: list[dict[str, Any]] | None = None) -> str:
        allowed = name in ALLOWED_TOOLS
        off_subject = name in NO_MATCH and not re.search(r"ferry|harbor", json.dumps(raw_args), re.I)
        res = NO_MATCH[name] if off_subject else self.results[name] if allowed else {"ok": False, "blocked": True, "reason": "dojo_read_only"}
        text = json.dumps(res)
        (self.trace if trace is None else trace).append({"name": name, "args": raw_args, "blocked": not allowed, "result": text})
        return text


def isolate_state(scratch: Path, env: MutableMapping[str, str]) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    env["HALOLIVE_MEMORY_DB"] = str(scratch / "memory.sqlite")
    env["HALOLIVE_MEMORY_PATH"] = str(scratch / "memory.json")
    env["HALOLIVE_PERSONA_PATH"] = str(scratch / "no-profile.md")
    env["HALOLIVE_MCP_CONFIG"] = str(scratch / "no-mcp.json")
    env["HALOLIVE_AUTO_MEMORY"] = "0"


@contextlib.contextmanager
def isolated(scratch: Path) -> Iterator[None]:
    before = dict(os.environ)
    isolate_state(scratch, os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(before)


def gateway_health(url: str = "http://127.0.0.1:8790") -> dict[str, Any]:
    with urllib.request.urlopen(url + "/health", timeout=5) as resp:
        return json.loads(resp.read())


def assert_no_live_call(health: Callable[[], dict[str, Any]]) -> None:
    try:
        state = health()
        peers = int(state["webrtc_peers"])
    except Exception as exc:
        raise NotSafe(f"could not confirm that nobody is on a call: {exc!r}") from exc
    busy = {k: state.get(k) for k in ("ws_viewers", "video_active") if state.get(k)}
    if peers or busy:
        raise NotSafe(f"StrixLive is in use: webrtc_peers={peers} {busy}")


def gpu_temp_c() -> float | None:
    temps = []
    for path in Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/temp1_input"):
        with contextlib.suppress(OSError, ValueError):
            temps.append(int(path.read_text()) / 1000)
    return max(temps, default=None)


def wait_until_cool(read: Callable[[], float | None] | None = None, *, limit_c: float = 70.0, tries: int = 60,
                    sleep: Callable[[float], None] = time.sleep) -> None:
    """Hold the next conversation until the GPU has cooled. Two at once without this reached 98 C."""
    read = read or gpu_temp_c
    for _ in range(tries):
        temp = read()
        if temp is None or temp <= limit_c:
            return
        sleep(2.0)
    raise NotSafe(f"the GPU did not cool below {limit_c:g} C")


def default_lock_path() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "bench-gpu.lock"


@contextlib.contextmanager
def gpu_lock(path: Path) -> Iterator[None]:
    with open(path, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise NotSafe(f"another job holds the GPU lock {path}") from exc
        yield
