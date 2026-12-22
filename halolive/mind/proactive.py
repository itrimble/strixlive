# SPDX-License-Identifier: Apache-2.0
"""Proactive background daemon for morning briefings, GPU thermals, and job alerts."""

from __future__ import annotations

import datetime as _dt
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from halolive.mind.capabilities import load_capabilities
from halolive.mind.narration import set_stage_card

DEFAULT_SCHEDULES_PATH = Path.home() / ".config" / "halolive" / "schedules.json"


def schedules_path() -> Path:
    raw = os.environ.get("HALOLIVE_SCHEDULES_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_SCHEDULES_PATH


def _default_schedules() -> dict[str, Any]:
    return {
        "quiet_hours": {"start": "22:30", "end": "07:00"},
        "rules": [
            {
                "id": "morning_briefing",
                "kind": "morning",
                "time_hhmm": "07:30",
                "enabled": False,
                "message": "Morning briefing",
                "last_fired_date": "",
            }
        ],
    }


def _parse_hhmm(raw: str) -> int | None:
    s = str(raw or "").strip()
    if ":" not in s:
        return None
    parts = s.split(":", 1)
    try:
        hh, mm = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return None


def is_quiet_hours(cfg: dict[str, Any], now_dt: _dt.datetime | None = None) -> bool:
    qh = cfg.get("quiet_hours") or {}
    start_m = _parse_hhmm(str(qh.get("start") or "22:30"))
    end_m = _parse_hhmm(str(qh.get("end") or "07:00"))
    if start_m is None or end_m is None or start_m == end_m:
        return False
    dt = now_dt or _dt.datetime.now()
    cur_m = dt.hour * 60 + dt.minute
    if start_m < end_m:
        return start_m <= cur_m < end_m
    return cur_m >= start_m or cur_m < end_m


def load_schedules(path: Path | None = None) -> dict[str, Any]:
    p = path or schedules_path()
    base = _default_schedules()
    if not p.is_file():
        return base
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
    except Exception:
        return base
    if isinstance(raw.get("quiet_hours"), dict):
        base["quiet_hours"].update({k: str(v) for k, v in raw["quiet_hours"].items() if k in ("start", "end")})
    if isinstance(raw.get("rules"), list):
        base["rules"] = [r for r in raw["rules"] if isinstance(r, dict) and r.get("id")]
    return base


def _save_schedules(data: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    p = path or schedules_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return data


def compose_briefing_text(kind: str = "morning", *, custom_message: str = "") -> str:
    """Assemble a concise spoken briefing using live weather, GPU/lab, projects, and calendar/reminders."""
    from halolive.mind.tools.search import get_weather
    from halolive.mind.tools.telemetry import get_lab_status
    from halolive.mind.tools.workbench import get_project_progress

    parts: list[str] = []
    if kind == "morning":
        parts.append("Good morning.")
    elif custom_message:
        parts.append(custom_message.rstrip(".") + ".")
    else:
        parts.append("Here is your quick status briefing.")

    try:
        w = get_weather("")
        if isinstance(w, dict) and w.get("ok"):
            loc = w.get("location") or "outside"
            temp = w.get("temp_f")
            cond = w.get("conditions") or "clear"
            rain = w.get("rain_chance_pct")
            rain_txt = f" with a {rain}% chance of rain" if rain not in (None, 0) else ""
            parts.append(f"It is {temp} degrees and {cond} in {loc}{rain_txt}.")
    except Exception:
        pass

    try:
        lab = get_lab_status("")
        if isinstance(lab, dict) and lab.get("ok"):
            host = lab.get("host") or "strix1"
            temp_c = lab.get("gpu_edge_temp_c")
            gtt = lab.get("gtt_free_gib")
            bits = []
            if temp_c is not None:
                bits.append(f"GPU {round(float(temp_c))} degrees Celsius")
            if gtt is not None:
                bits.append(f"{round(float(gtt), 1)} gigabytes unified memory free")
            if bits:
                parts.append(f"{host} is healthy: {', '.join(bits)}.")
    except Exception:
        pass

    try:
        from halolive.mind.personal import get_calendar_events, list_reminders

        cal = get_calendar_events(days=1)
        if cal.get("ok") and cal.get("events"):
            ev0 = cal["events"][0]
            parts.append(f"Next on your calendar: {ev0.get('title', 'event')} at {ev0.get('start', 'today')}.")
        rem = list_reminders(filter_kind="today")
        if rem.get("ok") and rem.get("reminders"):
            cnt = len(rem["reminders"])
            first = rem["reminders"][0].get("title") or ""
            parts.append(f"You have {cnt} reminder{'s' if cnt != 1 else ''} today, starting with {first}.")
    except Exception:
        pass

    try:
        prog = get_project_progress("")
        if isinstance(prog, dict) and prog.get("ok") and prog.get("projects"):
            p0 = prog["projects"][0]
            nxt = str(p0.get("next_step") or p0.get("summary") or "").strip()
            if nxt:
                parts.append(f"Active project {p0.get('project')}: {nxt[:100]}.")
    except Exception:
        pass

    raw_text = " ".join(parts)
    if raw_text:
        try:
            from halolive.engine.npu_sidecar import npu_polish_briefing, npu_status

            npu_cfg = load_capabilities().get("npu") or {}
            if npu_cfg.get("enabled", True) and npu_cfg.get("proactive_briefings", True) and npu_status().get("has_llm"):
                polished = npu_polish_briefing(raw_text, kind=kind)
                if polished:
                    return polished
        except Exception:
            pass
    return raw_text


class ProactiveDaemon:
    """Background watcher for GPU thermals, memory pressure, coding jobs, and scheduled briefings."""

    def __init__(self, *, tick_s: float = 15.0) -> None:
        self._lock = threading.RLock()
        self._tick_s = max(1.0, float(tick_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._speak_cb: Callable[[str], Any] | None = None
        self._is_speaking_cb: Callable[[], bool] | None = None
        self._events: list[dict[str, Any]] = []
        self._cooldowns: dict[str, float] = {}
        self._last_job_states: dict[str, str] = {}
        self._last_lab_check_at: float = 0.0
        self._temp_warn_c = float(os.environ.get("HALOLIVE_PROACTIVE_TEMP_C", "85"))
        self._min_free_gib = float(os.environ.get("HALOLIVE_PROACTIVE_MIN_GTT_GIB", "8.0"))

    def set_callbacks(
        self,
        *,
        speak_cb: Callable[[str], Any] | None = None,
        is_speaking_cb: Callable[[], bool] | None = None,
    ) -> None:
        with self._lock:
            self._speak_cb = speak_cb
            self._is_speaking_cb = is_speaking_cb

    def start(self) -> None:
        if os.environ.get("HALOLIVE_PROACTIVE", "1").strip() == "0":
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="halolive-proactive")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop.wait(self._tick_s):
            try:
                self.poll_once()
            except Exception:
                pass

    def _emit_event(
        self,
        *,
        kind: str,
        title: str,
        message: str,
        speak: bool = True,
        force: bool = False,
        now_dt: _dt.datetime | None = None,
    ) -> dict[str, Any]:
        caps = load_capabilities()
        alerts_on = bool((caps.get("permissions") or {}).get("proactive_alerts", True))
        cfg = load_schedules()
        quiet = is_quiet_hours(cfg, now_dt=now_dt) and not force
        busy = False
        with self._lock:
            sp_cb = self._speak_cb
            chk_cb = self._is_speaking_cb
        if chk_cb is not None:
            try:
                busy = bool(chk_cb())
            except Exception:
                busy = False

        should_speak = bool(speak and (alerts_on or force) and not quiet and not busy and sp_cb is not None)
        ev = {
            "id": f"pro_{uuid.uuid4().hex[:8]}",
            "kind": kind,
            "title": title,
            "message": message,
            "spoken": False,
            "quiet_suppressed": bool(speak and quiet),
            "created_at": round(time.time(), 2),
        }
        set_stage_card("proactive", title, message, spoken_summary=message, metadata={"proactive_kind": kind})
        if should_speak:
            try:
                sp_cb(message)
                ev["spoken"] = True
            except Exception:
                ev["spoken"] = False
        with self._lock:
            self._events.append(ev)
            if len(self._events) > 30:
                del self._events[:-30]
        return ev

    def poll_once(
        self,
        *,
        now_dt: _dt.datetime | None = None,
        now_mono: float | None = None,
        lab_metrics: dict[str, Any] | None = None,
        jobs: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        fired: list[dict[str, Any]] = []
        dt = now_dt or _dt.datetime.now()
        mono = time.monotonic() if now_mono is None else float(now_mono)
        caps = load_capabilities()
        alerts_on = bool((caps.get("permissions") or {}).get("proactive_alerts", True))
        if not alerts_on:
            return fired

        # 1. Scheduled HH:MM briefings/nudges
        cfg = load_schedules()
        cur_hhmm = f"{dt.hour:02d}:{dt.minute:02d}"
        today_s = dt.strftime("%Y-%m-%d")
        changed = False
        for rule in cfg.get("rules") or []:
            if not rule.get("enabled"):
                continue
            if str(rule.get("time_hhmm") or "").strip() != cur_hhmm:
                continue
            if str(rule.get("last_fired_date") or "") == today_s:
                continue
            rule["last_fired_date"] = today_s
            changed = True
            kind = str(rule.get("kind") or "morning")
            msg = compose_briefing_text(kind, custom_message=str(rule.get("message") or ""))
            fired.append(
                self._emit_event(kind=f"schedule:{kind}", title="Scheduled Briefing", message=msg, speak=True, now_dt=dt)
            )
        if changed:
            _save_schedules(cfg)

        # 2. Coding-agent completion watcher
        try:
            if jobs is None:
                from halolive.mind.agent_dispatcher import list_jobs

                jobs = list_jobs().get("jobs") or []
            for j in jobs:
                jid = str(j.get("id") or "")
                st = str(j.get("status") or "")
                if not jid:
                    continue
                with self._lock:
                    prev = self._last_job_states.get(jid)
                    self._last_job_states[jid] = st
                if prev == "running" and st in ("done", "failed"):
                    agent_name = str(j.get("agent") or "coding agent")
                    rc = j.get("returncode")
                    msg = f"Your {agent_name} task {jid} {st}" + (f" with exit code {rc}." if rc is not None else ".")
                    fired.append(self._emit_event(kind="coding_job", title=f"Agent Job {st.title()}", message=msg, speak=True, now_dt=dt))
        except Exception:
            pass

        # 3. Thermal / RAM watchdog (every 60s unless injected in tests)
        if lab_metrics is not None or (mono - self._last_lab_check_at) >= 60.0:
            self._last_lab_check_at = mono
            try:
                if lab_metrics is None:
                    from halolive.mind.tools.telemetry import get_lab_status

                    lab_metrics = get_lab_status("")
                if isinstance(lab_metrics, dict) and lab_metrics.get("ok"):
                    temp_c = lab_metrics.get("gpu_edge_temp_c")
                    gtt_free = lab_metrics.get("gtt_free_gib")
                    host = str(lab_metrics.get("host") or "strix1")
                    if temp_c is not None and float(temp_c) >= self._temp_warn_c:
                        last_t = self._cooldowns.get("thermal", -1e9)
                        if (mono - last_t) >= 900.0:
                            self._cooldowns["thermal"] = mono
                            fired.append(
                                self._emit_event(
                                    kind="thermal",
                                    title="GPU Thermal Warning",
                                    message=f"Heads up: {host} GPU temperature reached {round(float(temp_c))} degrees Celsius.",
                                    speak=True,
                                    now_dt=dt,
                                )
                            )
                    if gtt_free is not None and float(gtt_free) < self._min_free_gib:
                        last_m = self._cooldowns.get("memory", -1e9)
                        if (mono - last_m) >= 900.0:
                            self._cooldowns["memory"] = mono
                            fired.append(
                                self._emit_event(
                                    kind="memory",
                                    title="Low Memory Warning",
                                    message=f"Heads up: {host} unified memory is down to {round(float(gtt_free), 1)} gigabytes free.",
                                    speak=True,
                                    now_dt=dt,
                                )
                            )
            except Exception:
                pass
        return fired

    def trigger_now(self, *, kind: str = "morning", custom_message: str = "", speak: bool = True) -> dict[str, Any]:
        msg = compose_briefing_text(kind, custom_message=custom_message)
        ev = self._emit_event(kind=f"manual:{kind}", title="StrixLive Briefing", message=msg, speak=speak, force=True)
        return {"ok": True, "event": ev, "message": msg}

    def status(self) -> dict[str, Any]:
        cfg = load_schedules()
        with self._lock:
            running = bool(self._thread is not None and self._thread.is_alive())
            recent = list(self._events[-15:])
        return {
            "ok": True,
            "daemon_running": running,
            "quiet_hours": cfg.get("quiet_hours"),
            "in_quiet_hours": is_quiet_hours(cfg),
            "rules": cfg.get("rules") or [],
            "recent_events": recent,
        }


_DAEMON_LOCK = threading.Lock()
_DAEMON: ProactiveDaemon | None = None


def get_proactive_daemon() -> ProactiveDaemon:
    global _DAEMON
    with _DAEMON_LOCK:
        if _DAEMON is None:
            _DAEMON = ProactiveDaemon()
        return _DAEMON


def reset_proactive_daemon() -> ProactiveDaemon:
    global _DAEMON
    with _DAEMON_LOCK:
        if _DAEMON is not None:
            _DAEMON.stop()
        _DAEMON = ProactiveDaemon()
        return _DAEMON


def proactive_status() -> dict[str, Any]:
    return get_proactive_daemon().status()


def add_proactive_rule(
    *,
    time_hhmm: str,
    kind: str = "morning",
    message: str = "",
    enabled: bool = True,
    rule_id: str = "",
) -> dict[str, Any]:
    if _parse_hhmm(time_hhmm) is None:
        return {"ok": False, "error": "time_hhmm must be HH:MM (24-hour)"}
    cfg = load_schedules()
    rid = rule_id.strip() or f"rule_{uuid.uuid4().hex[:8]}"
    rule = {
        "id": rid,
        "kind": str(kind or "morning").strip() or "morning",
        "time_hhmm": str(time_hhmm).strip(),
        "enabled": bool(enabled),
        "message": str(message or "").strip()[:240],
        "last_fired_date": "",
    }
    rules = [r for r in (cfg.get("rules") or []) if r.get("id") != rid]
    rules.append(rule)
    cfg["rules"] = rules
    _save_schedules(cfg)
    return {"ok": True, "rule": rule, "rules": rules}


def remove_proactive_rule(rule_id: str) -> dict[str, Any]:
    rid = str(rule_id or "").strip()
    cfg = load_schedules()
    before = len(cfg.get("rules") or [])
    cfg["rules"] = [r for r in (cfg.get("rules") or []) if r.get("id") != rid]
    _save_schedules(cfg)
    return {"ok": True, "removed": len(cfg["rules"]) < before, "rules": cfg["rules"]}


def trigger_briefing_now(kind: str = "morning", *, custom_message: str = "", speak: bool = True) -> dict[str, Any]:
    return get_proactive_daemon().trigger_now(kind=kind, custom_message=custom_message, speak=speak)
