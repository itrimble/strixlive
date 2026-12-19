# SPDX-License-Identifier: Apache-2.0
"""Live world, memory, and read-only projects tools for Halo Live's local LLM."""

from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from halolive.mind.memory import (
    forget_fact,
    recall_memory,
    remember_fact,
    set_session_private,
)
from halolive.mind.projects_index import search_fts

DEFAULT_HOME_LOCATION = "Gonzales, LA 70737"
DEFAULT_HOME_LAT = 30.23853
DEFAULT_HOME_LON = -90.9201
DEFAULT_HOME_TZ = "America/Chicago"
USER_AGENT = "HaloLive/0.2 (local personal assistant)"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", re.IGNORECASE | re.DOTALL)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_DENY_DIR_NAMES = {"node_modules", "__pycache__", "weights", "venv", "tf457"}
_DENY_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".crt", ".der", ".token")
_DENY_SUBSTRINGS = ("secret", "credential", "password", "id_rsa", "id_ed25519", "apikey", "api_key", "auth_token")

WMO_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}

US_STATES: dict[str, str] = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia",
}


def _http_get_json(url: str, *, timeout: float = 4.0, headers: dict[str, str] | None = None) -> Any:
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 4.0,
    headers: dict[str, str] | None = None,
) -> Any:
    hdrs = {"User-Agent": USER_AGENT, "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _is_default_gonzales_la(location: str) -> bool:
    low = (location or "").strip().lower()
    if not low or low in ("here", "home", "nearby", "current location", "local"):
        return True
    if "70737" in low:
        return True
    if "gonzales" in low and ("tx" not in low and "texas" not in low and "ca" not in low):
        if "la" in low or "louisiana" in low or "," not in low:
            return True
    return False


def geocode_location(location: str = "") -> dict[str, Any]:
    """Resolve a city/zip/state into coordinates, defaulting to Gonzales, LA 70737."""
    if _is_default_gonzales_la(location):
        return {
            "name": "Gonzales",
            "admin1": "Louisiana",
            "country": "United States",
            "latitude": DEFAULT_HOME_LAT,
            "longitude": DEFAULT_HOME_LON,
            "timezone": DEFAULT_HOME_TZ,
        }

    raw = location.strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    city = parts[0]
    hint_state = ""
    if len(parts) >= 2:
        st_tok = re.sub(r"\d+", "", parts[1]).strip()
        upper = st_tok.upper()
        hint_state = US_STATES.get(upper, st_tok).lower()

    qs = urllib.parse.urlencode({"name": city, "count": 8, "language": "en", "format": "json"})
    data = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{qs}", timeout=4.0)
    results = data.get("results") or []
    if not results and " " in city:
        # Retry with leading token if "City ST" was passed without a comma
        qs2 = urllib.parse.urlencode({"name": city.split()[0], "count": 8, "language": "en", "format": "json"})
        data = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{qs2}", timeout=4.0)
        results = data.get("results") or []
    if not results:
        raise ValueError(f"Could not find location {location!r}")

    chosen = results[0]
    if hint_state:
        for cand in results:
            admin1 = str(cand.get("admin1") or "").lower()
            country = str(cand.get("country") or "").lower()
            if hint_state in admin1 or hint_state in country:
                chosen = cand
                break
    return chosen


def get_weather(location: str = "") -> dict[str, Any]:
    """Fetch live weather and 3-day forecast via Open-Meteo (free, no key)."""
    loc = geocode_location(location)
    lat = float(loc["latitude"])
    lon = float(loc["longitude"])
    label = ", ".join(p for p in (loc.get("name"), loc.get("admin1")) if p) or DEFAULT_HOME_LOCATION

    qs = urllib.parse.urlencode(
        {
            "latitude": f"{lat:.5f}",
            "longitude": f"{lon:.5f}",
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "timezone": loc.get("timezone") or "auto",
            "forecast_days": 3,
        }
    )
    data = _http_get_json(f"https://api.open-meteo.com/v1/forecast?{qs}", timeout=4.0)
    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    rains = daily.get("precipitation_probability_max") or []
    dcodes = daily.get("weather_code") or []

    forecast = []
    for i, day in enumerate(dates[:3]):
        forecast.append(
            {
                "date": day,
                "high_f": highs[i] if i < len(highs) else None,
                "low_f": lows[i] if i < len(lows) else None,
                "rain_chance_pct": rains[i] if i < len(rains) else None,
                "conditions": WMO_CODES.get(int(dcodes[i]), "mixed") if i < len(dcodes) else "mixed",
            }
        )

    code = int(cur.get("weather_code", 0) or 0)
    return {
        "ok": True,
        "location": label,
        "temp_f": cur.get("temperature_2m"),
        "feels_like_f": cur.get("apparent_temperature"),
        "humidity_pct": cur.get("relative_humidity_2m"),
        "wind_mph": cur.get("wind_speed_10m"),
        "conditions": WMO_CODES.get(code, f"code {code}"),
        "today_high_f": highs[0] if highs else None,
        "today_low_f": lows[0] if lows else None,
        "rain_chance_pct": rains[0] if rains else None,
        "forecast_3d": forecast,
    }


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_HTML_TAG_RE.sub(" ", text or ""))).strip()


def search_brave(query: str, max_results: int = 5) -> dict[str, Any]:
    brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if not brave_key:
        return {"ok": False, "provider": "brave", "error": "BRAVE_API_KEY not configured"}
    qs = urllib.parse.urlencode({"q": query, "count": max_results})
    data = _http_get_json(
        f"https://api.search.brave.com/res/v1/web/search?{qs}",
        timeout=4.0,
        headers={"X-Subscription-Token": brave_key, "Accept": "application/json"},
    )
    items = [
        {
            "title": str(r.get("title") or "")[:120],
            "snippet": _strip_html(str(r.get("description") or ""))[:280],
            "url": str(r.get("url") or ""),
        }
        for r in ((data.get("web") or {}).get("results") or [])[:max_results]
    ]
    return {"ok": bool(items), "provider": "brave", "query": query, "results": items}


def search_exa(query: str, max_results: int = 5) -> dict[str, Any]:
    exa_key = os.environ.get("EXA_API_KEY", "").strip()
    if not exa_key:
        return {"ok": False, "provider": "exa", "error": "EXA_API_KEY not configured"}
    data = _http_post_json(
        "https://api.exa.ai/search",
        {"query": query, "numResults": max_results, "contents": {"text": {"maxCharacters": 400}}},
        timeout=4.0,
        headers={"x-api-key": exa_key, "Accept": "application/json"},
    )
    items = [
        {
            "title": str(r.get("title") or r.get("url") or "")[:120],
            "snippet": _strip_html(str(r.get("text") or ""))[:280],
            "url": str(r.get("url") or ""),
        }
        for r in (data.get("results") or [])[:max_results]
    ]
    return {"ok": bool(items), "provider": "exa", "query": query, "results": items}


def search_tavily(query: str, max_results: int = 5) -> dict[str, Any]:
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not tavily_key:
        return {"ok": False, "provider": "tavily", "error": "TAVILY_API_KEY not configured"}
    data = _http_post_json(
        "https://api.tavily.com/search",
        {"api_key": tavily_key, "query": query, "max_results": max_results, "search_depth": "basic"},
        timeout=4.5,
        headers={"Accept": "application/json"},
    )
    items = [
        {
            "title": str(r.get("title") or "")[:120],
            "snippet": _strip_html(str(r.get("content") or ""))[:280],
            "url": str(r.get("url") or ""),
        }
        for r in (data.get("results") or [])[:max_results]
    ]
    return {"ok": bool(items), "provider": "tavily", "query": query, "results": items}


def search_serper(query: str, max_results: int = 5) -> dict[str, Any]:
    serper_key = os.environ.get("SERPER_API_KEY", "").strip()
    if not serper_key:
        return {"ok": False, "provider": "serper", "error": "SERPER_API_KEY not configured"}
    data = _http_post_json(
        "https://google.serper.dev/search",
        {"q": query, "num": max_results},
        timeout=4.0,
        headers={"X-API-KEY": serper_key, "Accept": "application/json"},
    )
    items = [
        {
            "title": str(r.get("title") or "")[:120],
            "snippet": _strip_html(str(r.get("snippet") or ""))[:280],
            "url": str(r.get("link") or ""),
        }
        for r in (data.get("organic") or [])[:max_results]
    ]
    return {"ok": bool(items), "provider": "serper", "query": query, "results": items}


def _search_env_provider(query: str, max_results: int, provider: str = "auto") -> dict[str, Any] | None:
    from halolive.mind.capabilities import load_capabilities

    toggles = (load_capabilities().get("search_providers") or {})
    searx = os.environ.get("SEARXNG_URL", "").strip()
    if provider == "auto" and searx:
        qs = urllib.parse.urlencode({"q": query, "format": "json"})
        data = _http_get_json(f"{searx.rstrip('/')}/search?{qs}", timeout=3.5)
        items = [
            {
                "title": str(r.get("title") or "")[:120],
                "snippet": _strip_html(str(r.get("content") or ""))[:280],
                "url": str(r.get("url") or ""),
            }
            for r in (data.get("results") or [])[:max_results]
        ]
        if items:
            return {"ok": True, "provider": "searxng", "query": query, "results": items}

    chain: list[tuple[str, bool, Callable[[str, int], dict[str, Any]]]] = [
        ("brave", bool(toggles.get("brave_api", True)), search_brave),
        ("tavily", bool(toggles.get("tavily", True)), search_tavily),
        ("serper", bool(toggles.get("serper", True)), search_serper),
        ("exa", bool(toggles.get("exa", True)), search_exa),
    ]
    clean_prov = str(provider or "auto").strip().lower()
    if clean_prov and clean_prov != "auto":
        for pname, enabled, fn in chain:
            if pname == clean_prov:
                if not enabled:
                    return {"ok": False, "provider": pname, "error": f"Provider {pname} is disabled in settings"}
                try:
                    return fn(query, max_results)
                except Exception as exc:
                    return {"ok": False, "provider": pname, "error": f"{type(exc).__name__}"}
        return {"ok": False, "provider": clean_prov, "error": f"Unknown search provider {clean_prov!r}"}

    for _pname, enabled, fn in chain:
        if not enabled:
            continue
        try:
            res = fn(query, max_results)
            if res.get("ok") and res.get("results"):
                return res
        except Exception:
            continue
    return None


def _search_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS
    except ImportError:
        return []
    raw: Any = None
    # Query 'yahoo' first (~0.9-1.0s) instead of 'auto' (~4.4s trying failing scrapers).
    for q_try, backend in ((query, "yahoo"), (query, "auto")):
        try:
            raw = DDGS(timeout=4).text(q_try, max_results=max_results, backend=backend)
            if raw:
                break
        except Exception:
            raw = None
    out: list[dict[str, str]] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or item.get("snippet") or "").strip()
        href = str(item.get("href") or item.get("url") or "").strip()
        if title or body:
            out.append({"title": title[:120], "snippet": _strip_html(body)[:300], "url": href})
    return out[:max_results]


def _search_api_fallback(query: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    try:
        qs = urllib.parse.urlencode({"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"})
        ddg = _http_get_json(f"https://api.duckduckgo.com/?{qs}", timeout=3.5)
        abstract = str(ddg.get("AbstractText") or "").strip()
        if abstract:
            results.append(
                {
                    "title": str(ddg.get("Heading") or query)[:120],
                    "snippet": abstract[:320],
                    "url": str(ddg.get("AbstractURL") or ""),
                }
            )
        for topic in (ddg.get("RelatedTopics") or [])[:max_results]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(
                    {
                        "title": str(topic.get("Text"))[:80],
                        "snippet": str(topic.get("Text"))[:260],
                        "url": str(topic.get("FirstURL") or ""),
                    }
                )
    except Exception:
        pass

    if len(results) < max_results:
        try:
            qs = urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": max(1, min(3, max_results - len(results))),
                }
            )
            wiki = _http_get_json(f"https://en.wikipedia.org/w/api.php?{qs}", timeout=3.5)
            for item in ((wiki.get("query") or {}).get("search") or []):
                title = str(item.get("title") or "").strip()
                snippet = _strip_html(str(item.get("snippet") or ""))
                if title and snippet:
                    slug = urllib.parse.quote(title.replace(" ", "_"))
                    results.append(
                        {
                            "title": title[:120],
                            "snippet": snippet[:280],
                            "url": f"https://en.wikipedia.org/wiki/{slug}",
                        }
                    )
        except Exception:
            pass
    return results[:max_results]


def web_search(query: str, max_results: int = 5, provider: str = "auto") -> dict[str, Any]:
    """Search the live web for current news, facts, businesses, or technical info."""
    from halolive.mind.capabilities import load_capabilities

    caps = load_capabilities()
    if (caps.get("permissions") or {}).get("web_search") is False:
        return {"ok": False, "error": "Web search is disabled in Access & Capabilities settings"}

    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    limit = max(1, min(6, int(max_results or 5)))
    clean_prov = str(provider or "auto").strip().lower() or "auto"

    try:
        env_hit = _search_env_provider(clean_q, limit) if clean_prov == "auto" else _search_env_provider(clean_q, limit, provider=clean_prov)
        if env_hit is not None:
            return env_hit
    except Exception:
        pass

    if (caps.get("search_providers") or {}).get("ddgs_fallback", True):
        ddgs_hits = _search_ddgs(clean_q, limit)
        if ddgs_hits:
            return {"ok": True, "provider": "ddgs", "query": clean_q, "results": ddgs_hits}

        fallback_hits = _search_api_fallback(clean_q, limit)
        if fallback_hits:
            return {"ok": True, "provider": "ddg_wiki_api", "query": clean_q, "results": fallback_hits}

    return {"ok": False, "query": clean_q, "results": [], "error": "no search results returned"}


def _query_nominatim(clean_q: str, viewbox: str) -> list[dict[str, Any]]:
    places: list[dict[str, Any]] = []
    try:
        qs = urllib.parse.urlencode(
            {
                "q": clean_q,
                "format": "json",
                "limit": 6,
                "bounded": 1,
                "viewbox": viewbox,
                "addressdetails": 1,
            }
        )
        nom = _http_get_json(f"https://nominatim.openstreetmap.org/search?{qs}", timeout=4.0)
        for item in nom or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            disp = str(item.get("display_name") or "").strip()
            if name or disp:
                places.append(
                    {
                        "name": name or disp.split(",", 1)[0],
                        "type": str(item.get("type") or ""),
                        "address": disp[:180],
                    }
                )
    except Exception:
        pass
    return places


def find_local_places(query: str, location: str = "") -> dict[str, Any]:
    """Find nearby restaurants, stores, or places bounded around the user's location."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}

    loc = geocode_location(location)
    lat = float(loc["latitude"])
    lon = float(loc["longitude"])
    loc_label = ", ".join(p for p in (loc.get("name"), loc.get("admin1")) if p) or DEFAULT_HOME_LOCATION

    delta = 0.18
    viewbox = f"{lon - delta:.4f},{lat + delta:.4f},{lon + delta:.4f},{lat - delta:.4f}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        nom_fut = pool.submit(_query_nominatim, clean_q, viewbox)
        web_fut = pool.submit(web_search, f"{clean_q} near {loc_label}", 4)
        places = nom_fut.result()
        ws = web_fut.result()

    web_hits: list[dict[str, str]] = (ws.get("results") or []) if isinstance(ws, dict) else []

    return {
        "ok": bool(places or web_hits),
        "location": loc_label,
        "query": clean_q,
        "places": places[:6],
        "web_results": web_hits[:4],
    }


def projects_root() -> Path:
    raw = os.environ.get("HALOLIVE_PROJECTS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    nas_projects = Path("/mnt/nas/projects")
    if nas_projects.is_dir():
        return nas_projects
    return Path.home() / "projects"


def _is_denied_path(rel_parts: tuple[str, ...]) -> bool:
    for idx, part in enumerate(rel_parts):
        low = part.lower()
        if not part:
            continue
        if part.startswith("."):
            return True
        if low in _DENY_DIR_NAMES:
            return True
        if "tax" in low:
            return True
        if low.endswith(_DENY_SUFFIXES):
            return True
        if any(sub in low for sub in _DENY_SUBSTRINGS):
            return True
        if idx == len(rel_parts) - 1 and low in ("env", ".env", "secrets.json", "credentials.json"):
            return True
    return False


def _safe_resolve(rel_path: str = "", *, root: Path | None = None) -> tuple[Path, Path]:
    base = (root or projects_root()).resolve()
    clean = str(rel_path or "").strip().lstrip("/")
    target = (base / clean).resolve() if clean else base
    if not target.is_relative_to(base):
        raise PermissionError("Access denied: path escapes projects root")
    if target != base:
        rel_parts = target.relative_to(base).parts
        if _is_denied_path(rel_parts):
            raise PermissionError("Access denied: protected or hidden path")
    return base, target


def list_projects(subdir: str = "", limit: int = 40, *, root: Path | None = None) -> dict[str, Any]:
    """List non-hidden directories and files in the read-only projects directory."""
    try:
        base, target = _safe_resolve(subdir, root=root)
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_dir():
        return {"ok": False, "error": f"Not a directory: {subdir or '.'}"}

    cap = max(1, min(80, int(limit or 40)))
    entries: list[dict[str, str]] = []
    try:
        children = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError as exc:
        return {"ok": False, "error": str(exc)}

    for child in children:
        try:
            resolved_child = child.resolve()
            if not resolved_child.is_relative_to(base):
                continue
            rel = resolved_child.relative_to(base)
            if _is_denied_path(rel.parts):
                continue
            kind = "dir" if resolved_child.is_dir() else "file"
            entries.append({"name": child.name, "path": str(rel), "kind": kind})
        except OSError:
            continue
        if len(entries) >= cap:
            break

    return {"ok": True, "root": str(base), "subdir": subdir or ".", "count": len(entries), "entries": entries}


def _python_search_projects(
    base: Path, target: Path, query: str, max_hits: int
) -> list[dict[str, Any]]:
    needle = query.lower()
    hits: list[dict[str, Any]] = []
    for cur_root, dirs, files in os.walk(target, followlinks=False):
        cur_path = Path(cur_root)
        # Prune denied subdirectories in place.
        kept_dirs: list[str] = []
        for d in dirs:
            cand = cur_path / d
            try:
                rel_d = cand.relative_to(base).parts
            except ValueError:
                continue
            if not _is_denied_path(rel_d):
                kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in files:
            fpath = cur_path / fname
            try:
                resolved = fpath.resolve()
                if not resolved.is_relative_to(base):
                    continue
                rel = resolved.relative_to(base)
                if _is_denied_path(rel.parts):
                    continue
                if resolved.stat().st_size > 256_000:
                    continue
                raw = resolved.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue

            per_file = 0
            for lineno, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    hits.append({"path": str(rel), "line": lineno, "text": line.strip()[:160]})
                    per_file += 1
                    if len(hits) >= max_hits:
                        return hits
                    if per_file >= 3:
                        break
    return hits


def _rg_common_flags(max_depth: int) -> list[str]:
    return [
        "--no-heading",
        "--line-number",
        "--ignore-case",
        "--fixed-strings",
        "--max-count",
        "3",
        "--max-depth",
        str(max_depth),
        "--max-filesize",
        "128K",
        "--glob",
        "!**/.*/**",
        "--glob",
        "!**/.*",
        "--glob",
        "!**/node_modules/**",
        "--glob",
        "!**/__pycache__/**",
        "--glob",
        "!**/weights/**",
        "--glob",
        "!**/venv/**",
        "--glob",
        "!**/third_party/**",
        "--glob",
        "!**/build/**",
        "--glob",
        "!**/dist/**",
        "--glob",
        "!**/target/**",
        "--glob",
        "!**/DerivedData/**",
        "--glob",
        "!**/*tax*/**",
        "--glob",
        "!**/*tax*",
        "--glob",
        "!**/*secret*",
        "--glob",
        "!**/*credential*",
        "--glob",
        "!**/*password*",
        "--glob",
        "!*.pem",
        "--glob",
        "!*.key",
    ]


def _run_rg_targets(
    rg_bin: str,
    base: Path,
    clean_q: str,
    targets: list[str],
    cap: int,
    *,
    max_depth: int,
    extra_flags: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not targets:
        return []
    cmd = [rg_bin, *_rg_common_flags(max_depth), *(extra_flags or []), clean_q, *targets]
    hits: list[dict[str, Any]] = []
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.5, check=False)
    for line in proc.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        try:
            resolved = Path(parts[0]).resolve()
            if not resolved.is_relative_to(base):
                continue
            rel = resolved.relative_to(base)
            if _is_denied_path(rel.parts):
                continue
        except OSError:
            continue
        hits.append(
            {
                "path": str(rel),
                "line": int(parts[1]) if parts[1].isdigit() else 0,
                "text": parts[2].strip()[:160],
            }
        )
        if len(hits) >= cap:
            break
    return hits


def search_projects(
    query: str,
    project: str = "",
    max_hits: int = 15,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Search text inside allowed project files (read-only)."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    try:
        base, target = _safe_resolve(project, root=root)
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.exists():
        return {"ok": False, "error": f"Project path not found: {project}"}

    cap = max(1, min(25, int(max_hits or 15)))
    if root is None:
        fts_hits = search_fts(clean_q, project=project, max_hits=cap)
        if fts_hits is not None and (fts_hits or not project.strip()):
            return {
                "ok": True,
                "source": "fts5",
                "query": clean_q,
                "project": project or ".",
                "count": len(fts_hits),
                "hits": fts_hits,
            }

    rg_bin = shutil.which("rg")
    hits: list[dict[str, Any]] = []
    if rg_bin:
        try:
            if project.strip():
                hits = _run_rg_targets(rg_bin, base, clean_q, [str(target)], cap, max_depth=4)
            else:
                # Root search fast path (avoids deep SMB crawl across 300+ folders):
                # 1) top-level files (e.g. PROJECTS.md), 2) name-matched project dirs, 3) top-level docs.
                needle_tokens = [tok for tok in re.split(r"[^a-z0-9]+", clean_q.lower()) if len(tok) >= 3]
                top_files: list[str] = []
                matched_dirs: list[str] = []
                for child in sorted(base.iterdir(), key=lambda p: p.name.lower()):
                    try:
                        resolved_c = child.resolve()
                        if not resolved_c.is_relative_to(base):
                            continue
                        rel = resolved_c.relative_to(base)
                        if _is_denied_path(rel.parts):
                            continue
                        if resolved_c.is_file() and resolved_c.stat().st_size <= 128_000:
                            top_files.append(str(resolved_c))
                        elif resolved_c.is_dir():
                            cname = resolved_c.name.lower()
                            if needle_tokens and any(tok in cname for tok in needle_tokens):
                                matched_dirs.append(str(resolved_c))
                    except OSError:
                        continue
                hits.extend(_run_rg_targets(rg_bin, base, clean_q, top_files, cap, max_depth=1))
                if len(hits) < cap and matched_dirs:
                    hits.extend(
                        _run_rg_targets(rg_bin, base, clean_q, matched_dirs[:8], cap - len(hits), max_depth=2)
                    )
                if not hits:
                    # Search top-level markdown docs (depth=2 across all allowed project folders) as fallback
                    hits.extend(
                        _run_rg_targets(
                            rg_bin,
                            base,
                            clean_q,
                            [str(base)],
                            cap,
                            max_depth=2,
                            extra_flags=["--glob", "*.md", "--glob", "*.txt"],
                        )
                    )
        except subprocess.TimeoutExpired:
            if not hits:
                return {"ok": False, "error": "project search timed out"}
        except OSError:
            hits = _python_search_projects(base, target, clean_q, cap)
    else:
        hits = _python_search_projects(base, target, clean_q, cap)

    def _doc_priority(hit: dict[str, Any]) -> tuple[int, str]:
        p = str(hit.get("path") or "").lower()
        name = Path(p).name
        if name in ("readme.md", "projects.md"):
            return (0, p)
        if name == "port_plan.md":
            return (1, p)
        if name == "research.md":
            return (3, p)
        return (2, p)

    hits.sort(key=_doc_priority)

    total_chars = 0
    trimmed: list[dict[str, Any]] = []
    for h in hits:
        entry_len = len(h["path"]) + len(h["text"]) + 16
        if total_chars + entry_len > 3500 and trimmed:
            break
        trimmed.append(h)
        total_chars += entry_len

    return {"ok": True, "query": clean_q, "project": project or ".", "count": len(trimmed), "hits": trimmed}


def read_project_file(
    path: str,
    start_line: int = 1,
    max_lines: int = 80,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Read a slice of lines from a non-sensitive text file inside the projects root."""
    clean_p = str(path or "").strip()
    if not clean_p:
        return {"ok": False, "error": "path is required"}
    try:
        base, target = _safe_resolve(clean_p, root=root)
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_file():
        return {"ok": False, "error": f"File not found: {clean_p}"}

    try:
        raw = target.read_bytes()
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    if b"\x00" in raw[:2048]:
        return {"ok": False, "error": "Binary file cannot be read as text"}

    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    start = max(1, int(start_line or 1))
    count = max(1, min(120, int(max_lines or 80)))
    sliced = lines[start - 1 : start - 1 + count]
    body = "\n".join(sliced)
    if len(body) > 6000:
        body = body[:6000] + "\n...[truncated]"
    return {
        "ok": True,
        "path": str(target.relative_to(base)),
        "start_line": start,
        "end_line": start + len(sliced) - 1 if sliced else start - 1,
        "total_lines": len(lines),
        "content": body,
    }


def _is_public_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return False
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _parse_obfuscated_ipv4(host: str) -> str | None:
    """Detect hex (0x7f000001), octal (0177.0.0.1), or integer (2130706433) IPv4 forms."""
    h = host.strip()
    if re.fullmatch(r"0x[0-9a-f]+|\d+", h, re.IGNORECASE):
        try:
            val = int(h, 0)
            if 0 <= val <= 0xFFFFFFFF:
                return str(ipaddress.IPv4Address(val))
        except ValueError:
            pass
    parts = h.split(".")
    if 1 < len(parts) <= 4 and all(re.fullmatch(r"0x[0-9a-f]+|0[0-7]*|\d+", p, re.IGNORECASE) for p in parts):
        try:
            nums = [int(p, 0) for p in parts]
            if len(nums) == 4 and all(0 <= n <= 255 for n in nums):
                return ".".join(str(n) for n in nums)
            if all(n >= 0 for n in nums):
                val = 0
                for idx, n in enumerate(nums):
                    if idx == len(nums) - 1:
                        shift = (4 - len(nums)) * 8
                        val = (val << 8) | n if len(nums) == 4 else ((val << (8 * (4 - idx))) | n)
                    else:
                        val = (val << 8) | (n & 0xFF)
                return str(ipaddress.IPv4Address(val & 0xFFFFFFFF))
        except ValueError:
            pass
    return None


def _validate_public_url(url: str) -> tuple[bool, str]:
    clean = (url or "").strip()
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"unsupported URL scheme {parsed.scheme!r}; only http and https are allowed"
    host = (parsed.hostname or "").strip()
    if not host:
        return False, "URL has no host"
    low_host = host.lower()
    if low_host in ("localhost", "localhost.localdomain") or low_host.endswith(".local"):
        return False, f"blocked private or local host {host!r}"
    obf_ip = _parse_obfuscated_ipv4(host)
    if obf_ip is not None and not _is_public_ip(obf_ip):
        return False, f"blocked non-public IP literal {host!r} ({obf_ip})"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        return False, f"DNS resolution failed for {host!r}: {exc}"
    if not infos:
        return False, f"no addresses resolved for {host!r}"
    for info in infos:
        ip_str = str(info[4][0])
        if not _is_public_ip(ip_str):
            return False, f"blocked non-public IP address for {host!r}"
    return True, clean


class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        ok, err_or_url = _validate_public_url(newurl)
        if not ok:
            raise urllib.error.URLError(err_or_url)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_get_text(url: str, *, timeout: float = 6.0, max_bytes: int = 262144) -> str:
    opener = urllib.request.build_opener(_PublicRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    with opener.open(req, timeout=timeout) as resp:
        return resp.read(max_bytes).decode("utf-8", errors="replace")


def _extract_youtube_id(url: str) -> str | None:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host.endswith("youtu.be"):
        vid = parsed.path.strip("/").split("/", 1)[0]
        return vid or None
    if "youtube.com" in host:
        if parsed.path == "/watch":
            qs = urllib.parse.parse_qs(parsed.query)
            vals = qs.get("v")
            return vals[0] if vals and vals[0] else None
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                vid = parsed.path[len(prefix) :].split("/", 1)[0]
                return vid or None
    return None


def fetch_url(url: str, max_chars: int = 3500) -> dict[str, Any]:
    """Fetch a public HTTP/HTTPS web page or YouTube video metadata/captions safely."""
    ok, err_or_url = _validate_public_url(url)
    if not ok:
        return {"ok": False, "url": url, "error": err_or_url}
    clean_url = err_or_url
    cap = max(400, min(6000, int(max_chars or 3500)))

    yt_id = _extract_youtube_id(clean_url)
    title = ""
    author = ""
    if yt_id:
        try:
            oembed_qs = urllib.parse.urlencode({"url": clean_url, "format": "json"})
            meta = _http_get_json(f"https://www.youtube.com/oembed?{oembed_qs}", timeout=4.0)
            title = str(meta.get("title") or "")
            author = str(meta.get("author_name") or "")
        except Exception:
            pass

    page_html = _http_get_text(clean_url, timeout=6.0)
    if not title:
        m = _TITLE_RE.search(page_html)
        if m:
            title = _strip_html(m.group(1))

    if yt_id:
        desc = ""
        m_desc = re.search(r'"shortDescription":"((?:\\.|[^"\\])*)"', page_html)
        if m_desc:
            try:
                desc = json.loads(f'"{m_desc.group(1)}"')
            except Exception:
                desc = m_desc.group(1)
        transcript = ""
        m_cap = re.search(r'"captionTracks":\[\{"baseUrl":"(https://[^"]+)"', page_html)
        if m_cap:
            try:
                cap_url = m_cap.group(1).replace("\\u0026", "&")
                if _validate_public_url(cap_url)[0]:
                    cap_xml = _http_get_text(cap_url, timeout=4.0, max_bytes=131072)
                    transcript = _strip_html(cap_xml)
            except Exception:
                transcript = ""
        parts = [p for p in (f"Author: {author}" if author else "", desc, transcript) if p]
        content = "\n".join(parts)[:cap]
        return {
            "ok": True,
            "kind": "youtube",
            "video_id": yt_id,
            "url": clean_url,
            "title": title,
            "author": author,
            "content": content or title,
        }

    no_scripts = _SCRIPT_STYLE_RE.sub(" ", page_html)
    body = _strip_html(no_scripts)[:cap]
    return {
        "ok": True,
        "kind": "webpage",
        "url": clean_url,
        "title": title,
        "content": body,
    }


_LATENCY_LOCK = threading.Lock()
_RECENT_LATENCIES_MS: deque[float] = deque(maxlen=10)


def record_turn_latency(ms: float) -> None:
    """Append one observed turn latency in milliseconds to the in-process ring buffer."""
    val = round(float(ms), 1)
    with _LATENCY_LOCK:
        _RECENT_LATENCIES_MS.append(val)


def get_latency_history(limit: int = 5) -> dict[str, Any]:
    """Return up to ``limit`` most recent turn latency measurements in milliseconds."""
    cap = max(1, min(10, int(limit or 5)))
    with _LATENCY_LOCK:
        recent = list(_RECENT_LATENCIES_MS)[-cap:]
    return {"ok": True, "measurements_ms": recent, "count": len(recent)}


# ---------------------------------------------------------------------------
# Runtime engine binding for in-process avatar self-control & timer speech
# ---------------------------------------------------------------------------

_BACKEND_LOCK = threading.Lock()
_RUNTIME_BACKEND: Any | None = None
_RUNTIME_ENGINE_URL: str = ""


def register_runtime_backend(backend: Any | None, *, engine_url: str = "") -> None:
    """Bind the live engine backend instance for avatar self-control and timer alerts."""
    global _RUNTIME_BACKEND, _RUNTIME_ENGINE_URL
    with _BACKEND_LOCK:
        _RUNTIME_BACKEND = backend
        _RUNTIME_ENGINE_URL = (engine_url or "").strip().rstrip("/")


def get_runtime_backend() -> tuple[Any | None, str]:
    with _BACKEND_LOCK:
        return _RUNTIME_BACKEND, _RUNTIME_ENGINE_URL


def play_gesture(gesture: str) -> dict[str, Any]:
    """Trigger a forged LTX-Video / LivePortrait motion clip on the active entity."""
    clean = (gesture or "").strip()
    if not clean:
        return {"ok": False, "available": False, "error": "gesture name is required"}
    backend, _url = get_runtime_backend()
    if backend is None:
        return {
            "ok": False,
            "available": False,
            "gesture": clean,
            "error": "No live avatar engine is attached right now.",
        }
    entity = str(getattr(backend, "_entity", "default") or "default")
    available_clips: list[str] = []
    if hasattr(backend, "motion_clips"):
        try:
            mc = backend.motion_clips(entity)
            for item in (mc.get("standard") or []):
                if isinstance(item, dict) and item.get("ready") and item.get("id"):
                    available_clips.append(str(item["id"]))
            for item in ((mc.get("dynamic") or {}).get("clips") or []):
                if isinstance(item, dict) and item.get("ready", True) and item.get("id"):
                    available_clips.append(str(item["id"]))
        except Exception:
            available_clips = []

    if not hasattr(backend, "play_gesture"):
        return {
            "ok": False,
            "available": False,
            "entity": entity,
            "gesture": clean,
            "available_clips": available_clips,
            "error": "Active engine backend does not support motion clip playback.",
        }

    candidates = [clean]
    alt = clean.replace("_", "-")
    if alt != clean:
        candidates.append(alt)

    last_err = ""
    for cand in candidates:
        try:
            res = backend.play_gesture(cand)
            if isinstance(res, dict):
                return {**res, "available": True}
            return {"ok": True, "available": True, "entity": entity, "gesture": cand}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    return {
        "ok": False,
        "available": False,
        "entity": entity,
        "gesture": clean,
        "available_clips": available_clips,
        "error": last_err or f"Motion clip {clean!r} is not forged for {entity}.",
    }


def set_mood(mood: str) -> dict[str, Any]:
    """Update the active avatar's mood so UI pill, context, and idle clips stay in sync."""
    from halolive.mind.memory import set_active_mood

    raw = (mood or "").strip().lower()
    if not raw:
        return {"ok": False, "error": "mood is required"}
    allowed = {"warm", "curious", "thoughtful", "playful", "excited", "soft"}
    clean = raw if raw in allowed else "warm"
    backend, _url = get_runtime_backend()
    if backend is not None and hasattr(backend, "set_mood"):
        try:
            res = backend.set_mood(clean, trigger_clip=True)
            if isinstance(res, dict):
                return res
        except Exception as exc:
            return {"ok": False, "mood": clean, "error": f"{type(exc).__name__}: {exc}"}
    set_active_mood(clean)
    if backend is not None:
        try:
            backend._mood = clean
            backend._mood_pinned = clean != "warm"
        except Exception:
            pass
    return {"ok": True, "mood": clean, "entity": getattr(backend, "_entity", "default") if backend else "default"}


def switch_entity(entity: str) -> dict[str, Any]:
    """Switch the active avatar persona when explicitly requested by the user."""
    clean = (entity or "").strip().lower()
    if not clean:
        return {"ok": False, "error": "entity name is required"}
    backend, _url = get_runtime_backend()
    if backend is None or not hasattr(backend, "switch_entity"):
        return {"ok": False, "entity": clean, "error": "No active engine backend available to switch personas."}
    available = backend.list_entities() if hasattr(backend, "list_entities") else []
    try:
        switched = backend.switch_entity(clean)
    except Exception as exc:
        return {"ok": False, "entity": clean, "available_entities": available, "error": f"{type(exc).__name__}: {exc}"}
    if switched is None:
        return {
            "ok": False,
            "entity": clean,
            "available_entities": available,
            "error": f"Unknown persona {clean!r}. Available: {', '.join(available) or 'default'}.",
        }
    return switched if isinstance(switched, dict) else {"ok": True, "entity": clean}


# ---------------------------------------------------------------------------
# Read-only host hardware telemetry (`get_lab_status`)
# ---------------------------------------------------------------------------

_HOST_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _parse_amdgpu_top_json(raw_json: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw_json)
    except Exception:
        return None
    devs = data.get("devices") if isinstance(data, dict) else None
    if not isinstance(devs, list) or not devs or not isinstance(devs[0], dict):
        return None
    d = devs[0]
    sensors = d.get("Sensors") or {}
    act = d.get("gpu_activity") or {}
    vram = d.get("VRAM") or {}
    info = d.get("Info") or {}

    def _val(obj: Any, key: str) -> float | None:
        item = obj.get(key) if isinstance(obj, dict) else None
        if isinstance(item, dict) and item.get("value") is not None:
            try:
                return float(item["value"])
            except (TypeError, ValueError):
                return None
        return None

    gtt_total_mib = _val(vram, "Total GTT")
    gtt_used_mib = _val(vram, "Total GTT Usage")
    gtt_free_mib = (gtt_total_mib - gtt_used_mib) if (gtt_total_mib is not None and gtt_used_mib is not None) else None
    vram_total_mib = _val(vram, "Total VRAM")
    vram_used_mib = _val(vram, "Total VRAM Usage")

    power = _val(sensors, "Average Power")
    if power is None:
        power = _val(sensors, "GFX Power")
    if power is None:
        power = _val(sensors, "Input Power")

    return {
        "source": "amdgpu_top",
        "rocm_version": data.get("ROCm version"),
        "device_name": info.get("DeviceName"),
        "asic": info.get("ASIC Name"),
        "gpu_util_pct": _val(act, "GFX"),
        "gpu_edge_temp_c": _val(sensors, "Edge Temperature"),
        "cpu_temp_c": _val(sensors, "CPU Tctl"),
        "power_watts": power,
        "sclk_mhz": _val(sensors, "GFX_SCLK"),
        "gtt_total_gib": round(gtt_total_mib / 1024.0, 2) if gtt_total_mib is not None else None,
        "gtt_used_gib": round(gtt_used_mib / 1024.0, 2) if gtt_used_mib is not None else None,
        "gtt_free_gib": round(max(0.0, gtt_free_mib) / 1024.0, 2) if gtt_free_mib is not None else None,
        "vram_total_mib": round(vram_total_mib, 1) if vram_total_mib is not None else None,
        "vram_used_mib": round(vram_used_mib, 1) if vram_used_mib is not None else None,
    }


def _parse_rocm_smi_json(raw_json: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(data, dict) or not data:
        return None
    card = next((v for v in data.values() if isinstance(v, dict)), None)
    if not card:
        return None

    def _num(patterns: tuple[str, ...]) -> float | None:
        for k, v in card.items():
            kl = k.lower()
            if all(p in kl for p in patterns):
                m = re.search(r"-?\d+(?:\.\d+)?", str(v))
                if m:
                    return float(m.group(0))
        return None

    v_total_b = _num(("vram", "total", "memory"))
    v_used_b = _num(("vram", "used"))
    g_total_b = _num(("gtt", "total", "memory"))
    g_used_b = _num(("gtt", "used"))
    gib = float(1024**3)
    mib = float(1024**2)

    return {
        "source": "rocm-smi",
        "gpu_util_pct": _num(("gpu", "use")),
        "gpu_edge_temp_c": _num(("temp", "edge")) or _num(("temperature",)),
        "cpu_temp_c": None,
        "power_watts": _num(("power",)),
        "gtt_total_gib": round(g_total_b / gib, 2) if g_total_b is not None else None,
        "gtt_used_gib": round(g_used_b / gib, 2) if g_used_b is not None else None,
        "gtt_free_gib": round(max(0.0, g_total_b - g_used_b) / gib, 2) if (g_total_b and g_used_b is not None) else None,
        "vram_total_mib": round(v_total_b / mib, 1) if v_total_b is not None else None,
        "vram_used_mib": round(v_used_b / mib, 1) if v_used_b is not None else None,
    }


def _parse_lab_gpu_text(raw_text: str) -> dict[str, Any] | None:
    clean = _ANSI_ESCAPE_RE.sub("", raw_text or "")
    if not clean.strip():
        return None
    out: dict[str, Any] = {"source": "lab-gpu"}
    if m := re.search(r"GPU busy.*?(\d+(?:\.\d+)?)%", clean):
        out["gpu_util_pct"] = float(m.group(1))
    if m := re.search(r"Power.*?(\d+(?:\.\d+)?)\s*W\b", clean):
        out["power_watts"] = float(m.group(1))
    if m := re.search(r"edge\s+(\d+(?:\.\d+)?)°", clean):
        out["gpu_edge_temp_c"] = float(m.group(1))
    if m := re.search(r"CPU\s+(\d+(?:\.\d+)?)°", clean):
        out["cpu_temp_c"] = float(m.group(1))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*GiB\s+of\s+(\d+(?:\.\d+)?)\s*GiB\s+shared\s*·\s*(\d+(?:\.\d+)?)\s*GiB\s+free", clean):
        out["gtt_used_gib"] = float(m.group(1))
        out["gtt_total_gib"] = float(m.group(2))
        out["gtt_free_gib"] = float(m.group(3))
    return out if len(out) > 1 else None


def _parse_proc_meminfo(raw_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    tot_kb = avail_kb = None
    for line in (raw_text or "").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                tot_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    if tot_kb:
        out["ram_total_gib"] = round(tot_kb / (1024.0 * 1024.0), 2)
    if avail_kb:
        out["ram_available_gib"] = round(avail_kb / (1024.0 * 1024.0), 2)
    return out


def _read_proc_meminfo() -> dict[str, float]:
    try:
        return _parse_proc_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _run_cmd_capture(argv: list[str], *, timeout_s: float = 2.5) -> str | None:
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout
    except Exception:
        pass
    return None


def _collect_local_lab_metrics() -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if shutil.which("amdgpu_top"):
        raw = _run_cmd_capture(["amdgpu_top", "-J", "-n", "1"], timeout_s=2.5)
        parsed = _parse_amdgpu_top_json(raw or "")
        if parsed:
            metrics.update(parsed)
    if not metrics and shutil.which("rocm-smi"):
        raw = _run_cmd_capture(
            ["rocm-smi", "--showuse", "--showtemp", "--showpower", "--showmeminfo", "vram", "gtt", "--json"],
            timeout_s=2.5,
        )
        parsed = _parse_rocm_smi_json(raw or "")
        if parsed:
            metrics.update(parsed)
    lab_gpu = shutil.which("lab-gpu")
    if not metrics and lab_gpu:
        raw = _run_cmd_capture([lab_gpu, "--once"], timeout_s=3.0)
        parsed = _parse_lab_gpu_text(raw or "")
        if parsed:
            metrics.update(parsed)
    metrics.update(_read_proc_meminfo())

    backend, eng_url = get_runtime_backend()
    if backend is not None and hasattr(backend, "health"):
        try:
            h = backend.health()
            metrics["engine"] = {
                "entity": h.get("entity"),
                "mood": h.get("mood"),
                "video_backend": h.get("video_backend"),
                "tts_backend": h.get("tts_backend"),
                "chunk_ms": (h.get("latency") or {}).get("chunk_ms"),
            }
        except Exception:
            pass
    elif eng_url:
        try:
            h = _http_get_json(f"{eng_url}/health", timeout=1.0)
            metrics["engine"] = {
                "entity": h.get("entity"),
                "mood": h.get("mood"),
                "video_backend": h.get("video_backend"),
                "tts_backend": h.get("tts_backend"),
                "chunk_ms": (h.get("latency") or {}).get("chunk_ms"),
            }
        except Exception:
            pass
    return metrics


def _collect_remote_lab_metrics(host: str) -> dict[str, Any]:
    remote_cmd = (
        "python3 -c '"
        "import json, shutil, subprocess; "
        "out = {}; "
        "p = shutil.which(\"amdgpu_top\"); "
        "out[\"amdgpu_top\"] = subprocess.run([p, \"-J\", \"-n\", \"1\"], capture_output=True, text=True, timeout=2.5).stdout if p else \"\"; "
        "out[\"meminfo\"] = open(\"/proc/meminfo\").read() if __import__(\"os\").path.exists(\"/proc/meminfo\") else \"\"; "
        "print(json.dumps(out))'"
    )
    raw = _run_cmd_capture(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", host, remote_cmd],
        timeout_s=3.5,
    )
    if not raw:
        return {}
    try:
        blob = json.loads(raw)
    except Exception:
        return {}
    metrics: dict[str, Any] = {}
    parsed = _parse_amdgpu_top_json(str(blob.get("amdgpu_top") or ""))
    if parsed:
        metrics.update(parsed)
    metrics.update(_parse_proc_meminfo(str(blob.get("meminfo") or "")))
    return metrics


def get_lab_status(host: str = "") -> dict[str, Any]:
    """Return a bounded read-only hardware/thermal/memory snapshot for a Strix host."""
    local_host = socket.gethostname()
    local_short = local_host.split(".", 1)[0].lower()
    req_host = (host or "").strip()
    if req_host and not _HOST_RE.fullmatch(req_host):
        return {"ok": False, "host": req_host, "error": "invalid host name"}

    is_local = (not req_host) or req_host.lower() in ("local", "self", local_host.lower(), local_short)
    target_host = local_host if is_local else req_host

    metrics = _collect_local_lab_metrics() if is_local else _collect_remote_lab_metrics(target_host)
    if not metrics:
        return {
            "ok": False,
            "host": target_host,
            "error": f"Unable to collect hardware telemetry from {target_host}.",
        }

    parts: list[str] = [f"Host {target_host}"]
    if metrics.get("gpu_util_pct") is not None:
        parts.append(f"GPU {metrics['gpu_util_pct']:.0f}%")
    if metrics.get("power_watts") is not None:
        parts.append(f"{metrics['power_watts']:.0f} W")
    temps: list[str] = []
    if metrics.get("gpu_edge_temp_c") is not None:
        temps.append(f"GPU {metrics['gpu_edge_temp_c']:.0f}°C")
    if metrics.get("cpu_temp_c") is not None:
        temps.append(f"CPU {metrics['cpu_temp_c']:.0f}°C")
    if temps:
        parts.append(" / ".join(temps))
    if metrics.get("gtt_free_gib") is not None and metrics.get("gtt_total_gib") is not None:
        parts.append(f"GTT {metrics['gtt_free_gib']:.1f} GiB free of {metrics['gtt_total_gib']:.1f} GiB")
    elif metrics.get("ram_available_gib") is not None and metrics.get("ram_total_gib") is not None:
        parts.append(f"RAM {metrics['ram_available_gib']:.1f} GiB free of {metrics['ram_total_gib']:.1f} GiB")

    return {
        "ok": True,
        "host": target_host,
        "local": is_local,
        "summary": " · ".join(parts),
        **metrics,
    }


# ---------------------------------------------------------------------------
# Lightweight in-process local timers with spoken alerts
# ---------------------------------------------------------------------------

_TIMER_LOCK = threading.Lock()
_TIMERS: dict[str, dict[str, Any]] = {}
_TIMER_COUNTER = 0
_MAX_TIMERS = 20
_TIMER_SPEAK_CALLBACK: Callable[[str, dict[str, Any]], None] | None = None


def set_timer_speak_callback(fn: Callable[[str, dict[str, Any]], None] | None) -> None:
    """Override timer expiration delivery callback (intended for unit tests)."""
    global _TIMER_SPEAK_CALLBACK
    with _TIMER_LOCK:
        _TIMER_SPEAK_CALLBACK = fn


def _deliver_timer_alert(info: dict[str, Any]) -> None:
    label = str(info.get("label") or "").strip()
    secs = float(info.get("seconds") or 0)
    secs_str = f"{int(secs)} second" if secs == int(secs) else f"{secs:.1f} second"
    msg = f"Timer finished: {label}." if label else f"Your {secs_str} timer is done."

    with _TIMER_LOCK:
        cb = _TIMER_SPEAK_CALLBACK
    if cb is not None:
        cb(msg, info)
        return

    backend, eng_url = get_runtime_backend()
    if eng_url:
        try:
            body = json.dumps({"text": msg, "mood": "warm"}).encode("utf-8")
            req = urllib.request.Request(
                f"{eng_url}/v1/live/speak",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=4.0).read()
            return
        except Exception:
            pass
    if backend is not None and hasattr(backend, "speak"):
        try:
            backend.speak(msg, mood="warm")
        except Exception:
            pass


def set_timer(seconds: float, label: str = "") -> dict[str, Any]:
    """Start a real countdown timer (1–86400 s) with a spoken alert when it expires."""
    global _TIMER_COUNTER
    try:
        dur = float(seconds)
    except (TypeError, ValueError):
        return {"ok": False, "error": "seconds must be a number"}
    if dur <= 0 or dur > 86400:
        return {"ok": False, "error": "seconds must be between 0 and 86400"}
    clean_label = (label or "").strip()[:80]

    with _TIMER_LOCK:
        if len(_TIMERS) >= _MAX_TIMERS:
            return {"ok": False, "error": f"too many active timers (limit {_MAX_TIMERS})"}
        _TIMER_COUNTER += 1
        tid = f"t{_TIMER_COUNTER}"
        now = time.monotonic()
        info: dict[str, Any] = {
            "id": tid,
            "label": clean_label,
            "seconds": round(dur, 2),
            "created_mono": now,
            "fires_mono": now + dur,
            "nonce": uuid.uuid4().hex[:8],
        }

        def _on_fire() -> None:
            with _TIMER_LOCK:
                entry = _TIMERS.pop(tid, None)
            if entry is not None:
                _deliver_timer_alert(info)

        timer = threading.Timer(dur, _on_fire)
        timer.daemon = True
        info["timer"] = timer
        _TIMERS[tid] = info
        timer.start()

    return {
        "ok": True,
        "id": tid,
        "label": clean_label or None,
        "seconds": round(dur, 2),
        "remaining_s": round(dur, 2),
    }


def list_timers() -> dict[str, Any]:
    """Return all currently active countdown timers with remaining seconds."""
    now = time.monotonic()
    with _TIMER_LOCK:
        items = []
        for tid, entry in list(_TIMERS.items()):
            rem = max(0.0, float(entry["fires_mono"]) - now)
            items.append(
                {
                    "id": tid,
                    "label": entry["label"] or None,
                    "seconds": entry["seconds"],
                    "remaining_s": round(rem, 1),
                }
            )
    return {"ok": True, "count": len(items), "timers": items}


def cancel_timer(id_or_label: str) -> dict[str, Any]:
    """Cancel one active timer matching an ID (e.g. 't1') or label."""
    target = (id_or_label or "").strip()
    if not target:
        return {"ok": False, "error": "id_or_label is required"}
    low = target.lower()
    removed: list[dict[str, Any]] = []
    with _TIMER_LOCK:
        matched_ids: list[str] = []
        if target in _TIMERS:
            matched_ids.append(target)
        else:
            for tid, entry in _TIMERS.items():
                lbl = str(entry.get("label") or "").lower()
                if lbl and (lbl == low or low in lbl):
                    matched_ids.append(tid)
        for tid in matched_ids:
            entry = _TIMERS.pop(tid, None)
            if entry is not None:
                t_obj = entry.get("timer")
                if t_obj is not None:
                    t_obj.cancel()
                removed.append({"id": tid, "label": entry.get("label") or None})
    if not removed:
        return {"ok": False, "error": f"No active timer matching {target!r}."}
    return {"ok": True, "canceled": removed, "count": len(removed)}


def clear_all_timers() -> int:
    """Cancel and clear all in-process timers (used on shutdown and in unit tests)."""
    with _TIMER_LOCK:
        entries = list(_TIMERS.values())
        _TIMERS.clear()
    for entry in entries:
        t_obj = entry.get("timer")
        if t_obj is not None:
            t_obj.cancel()
    return len(entries)


def search_shared_folders(query: str, folder_id: str = "", max_hits: int = 8) -> dict[str, Any]:
    """Search across user-shared folders (course notes, docs, code) indexed in SQLite FTS5."""
    from halolive.mind.capabilities import load_capabilities
    from halolive.mind.projects_index import build_shared_folder_index, search_shared_fts

    caps = load_capabilities()
    if (caps.get("permissions") or {}).get("local_files") is False:
        return {"ok": False, "error": "Local file access is disabled in Access & Capabilities settings"}
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    folders = caps.get("shared_folders") or []
    hits = search_shared_fts(clean_q, folder_id=folder_id, max_hits=max_hits)
    if not hits:
        build_shared_folder_index(folders)
        hits = search_shared_fts(clean_q, folder_id=folder_id, max_hits=max_hits)
    return {"ok": True, "query": clean_q, "folder_id": folder_id or "all", "count": len(hits), "matches": hits}


def record_project_progress(project: str, summary: str, next_step: str = "") -> dict[str, Any]:
    from halolive.mind.capabilities import record_project_progress_state

    return record_project_progress_state(project, summary, next_step)


def get_project_progress(project: str = "") -> dict[str, Any]:
    from halolive.mind.capabilities import get_project_progress_state

    return get_project_progress_state(project)


def show_narration_card(kind: str, title: str, content: str, spoken_summary: str = "") -> dict[str, Any]:
    from halolive.mind.narration import set_stage_card

    return set_stage_card(kind, title, content, spoken_summary=spoken_summary)


def tutor_create_subject(name: str, description: str = "", folder_ids: list[str] | None = None) -> dict[str, Any]:
    from halolive.mind.tutor import create_subject

    return create_subject(name, description=description, folder_ids=folder_ids)


def tutor_generate_lesson(subject: str, topic: str, mode: str = "lesson") -> dict[str, Any]:
    from halolive.mind.tutor import generate_lesson

    return generate_lesson(subject, topic, mode=mode)


def tutor_present_slide(lesson_id: str, slide_index: int = 0) -> dict[str, Any]:
    from halolive.mind.tutor import present_slide

    return present_slide(lesson_id, slide_index)


def tutor_quiz_check(lesson_id: str, question_index: int = 0, answer_index: int = 0) -> dict[str, Any]:
    from halolive.mind.tutor import check_quiz_answer

    return check_quiz_answer(lesson_id, question_index, answer_index)


def dispatch_coding_agent_tool(repo_path: str, task: str, agent: str = "claude", branch_name: str = "") -> dict[str, Any]:
    from halolive.mind.agent_dispatcher import dispatch_coding_agent

    return dispatch_coding_agent(repo_path, task, agent=agent, branch_name=branch_name, run_async=True)


def get_coding_jobs_tool() -> dict[str, Any]:
    from halolive.mind.agent_dispatcher import list_jobs

    return list_jobs()


def search_huggingface(query: str, kind: str = "model", limit: int = 6) -> dict[str, Any]:
    """Query Hugging Face Hub public API for models, datasets, or Spaces."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    clean_kind = str(kind or "model").strip().lower()
    if clean_kind not in ("model", "dataset", "space"):
        clean_kind = "model"
    endpoint = {"model": "models", "dataset": "datasets", "space": "spaces"}[clean_kind]
    cap = max(1, min(10, int(limit or 6)))
    qs = urllib.parse.urlencode({"search": clean_q, "sort": "downloads", "direction": -1, "limit": cap})
    headers: dict[str, str] = {"Accept": "application/json"}
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"
    try:
        rows = _http_get_json(f"https://huggingface.co/api/{endpoint}?{qs}", timeout=5.0, headers=headers)
        items = [
            {
                "id": str(r.get("id") or r.get("modelId") or ""),
                "downloads": int(r.get("downloads") or 0),
                "likes": int(r.get("likes") or 0),
                "pipeline_tag": str(r.get("pipeline_tag") or ""),
                "tags": [str(t) for t in (r.get("tags") or [])[:6]],
            }
            for r in (rows or [])[:cap]
            if isinstance(r, dict)
        ]
        return {"ok": True, "kind": clean_kind, "query": clean_q, "results": items}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}"}


def github_lookup(action: str = "search_repos", repo: str = "", query: str = "") -> dict[str, Any]:
    """Read-only GitHub API lookup for repositories, issues, and pull requests."""
    act = str(action or "search_repos").strip().lower()
    headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
    tok = (os.environ.get("GITHUB_MCP_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        if act == "search_repos":
            q = str(query or repo or "").strip()
            if not q:
                return {"ok": False, "error": "query is required"}
            data = _http_get_json(
                f"https://api.github.com/search/repositories?{urllib.parse.urlencode({'q': q, 'per_page': 6})}",
                timeout=5.0,
                headers=headers,
            )
            items = [
                {"full_name": r.get("full_name"), "stars": r.get("stargazers_count"), "description": str(r.get("description") or "")[:160], "url": r.get("html_url")}
                for r in (data.get("items") or [])[:6]
            ]
            return {"ok": True, "action": act, "results": items}
        clean_repo = str(repo or "").strip().strip("/")
        if "/" not in clean_repo:
            return {"ok": False, "error": "repo must be 'owner/name'"}
        if act in ("list_issues", "list_prs"):
            state_kind = "pulls" if act == "list_prs" else "issues"
            rows = _http_get_json(
                f"https://api.github.com/repos/{clean_repo}/{state_kind}?per_page=8&state=open",
                timeout=5.0,
                headers=headers,
            )
            items = [
                {"number": r.get("number"), "title": str(r.get("title") or "")[:140], "state": r.get("state"), "user": ((r.get("user") or {}).get("login"))}
                for r in (rows or [])[:8]
                if isinstance(r, dict)
            ]
            return {"ok": True, "action": act, "repo": clean_repo, "items": items}
        return {"ok": False, "error": f"Unsupported action {act!r}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}"}


def run_approved_command(command: str, cwd: str = "") -> dict[str, Any]:
    """Execute a shell command ONLY after explicit user approval (or policy allow)."""
    from halolive.mind.capabilities import get_approval_queue, load_capabilities
    from halolive.mind.narration import set_stage_card

    cmd = str(command or "").strip()
    if not cmd:
        return {"ok": False, "error": "command is required"}
    caps = load_capabilities()
    pol = str((caps.get("permissions") or {}).get("destructive_policy") or "ask").strip().lower()
    if pol == "block":
        return {"ok": False, "blocked": True, "error": "Shell commands are blocked by Access & Capabilities policy"}
    if pol == "ask":
        dec = get_approval_queue().request_approval(
            "run_approved_command",
            f"Run shell command: {cmd[:180]}",
            source="terminal",
            arguments={"command": cmd[:240], "cwd": cwd or str(Path.cwd())},
        )
        if not dec.get("approved"):
            return {"ok": False, "denied": True, "error": "User did not approve terminal command"}
    work_dir = Path(cwd).expanduser().resolve() if cwd.strip() else Path.cwd()
    if not work_dir.is_dir():
        return {"ok": False, "error": f"Directory not found: {work_dir}"}
    proc = subprocess.run(["bash", "-lc", cmd], cwd=str(work_dir), capture_output=True, text=True, timeout=20.0)
    out = (proc.stdout or "")[-3000:]
    err = (proc.stderr or "")[-1500:]
    set_stage_card(
        "error" if proc.returncode != 0 else "note",
        f"Command exit {proc.returncode}: {cmd[:60]}",
        f"```bash\n$ {cmd}\n```\n\n```\n{(out + err).strip()[-2000:] or '(no output)'}\n```",
        spoken_summary=f"Command finished with exit code {proc.returncode}.",
    )
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "stdout": out, "stderr": err}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather, temperature, wind, and 3-day forecast. Defaults to Gonzales, LA 70737 when location is omitted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City, state, or ZIP (optional; defaults to Gonzales, LA 70737)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_local_places",
            "description": "Find nearby restaurants, tacos, coffee shops, stores, or businesses near a city (defaults to Gonzales, LA 70737).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'tacos', 'sushi', 'hardware store'."},
                    "location": {"type": "string", "description": "City/state or ZIP (optional; defaults to Gonzales, LA 70737)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web ONLY for current news, live facts, or unknown real-world entities. "
                "Do NOT use for creative writing, math, coding knowledge, or brainstorming."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                    "max_results": {"type": "integer", "description": "Max results (1-6, default 5)."},
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "brave", "exa", "tavily", "serper"],
                        "description": "Optional specific search backend (defaults to auto cascade).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": (
                "MUST be called whenever the user says 'Remember that...', 'Save that...', or asks you to store "
                "a personal preference or fact across sessions. Never claim you remembered something without calling this tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short fact label, e.g. 'favorite_coffee' or 'dog_name'."},
                    "value": {"type": "string", "description": "Fact value to remember."},
                    "category": {
                        "type": "string",
                        "enum": ["personal", "preference", "person_place", "project", "relationship"],
                        "description": "Optional memory category (default inferred automatically).",
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["shared", "avatar"],
                        "description": "Use 'shared' for user facts across avatars, or 'avatar' for relationship/persona-specific memories.",
                    },
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget_fact",
            "description": "MUST be called whenever the user asks you to forget or remove a saved fact from memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Fact key or phrase describing the fact to delete."}
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Search persistent user facts, preferences, and summaries of past conversations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic, keyword, or question to recall (leave blank to list saved facts and recent conversations)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_conversation_privacy",
            "description": "Call whenever the user says 'Don't remember this conversation', 'Off the record', or wants memory paused for this call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "private": {"type": "boolean", "description": "True to pause saving facts or conversation summaries in this session."}
                },
                "required": ["private"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_projects",
            "description": "List projects or files inside Ian's read-only projects folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative subdirectory inside projects (blank for top level)."},
                    "limit": {"type": "integer", "description": "Max items to list (default 40)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_projects",
            "description": (
                "Search code or docs across Ian's read-only projects folder ONLY when asked about local projects, repos, or files. "
                "When inspecting a repository's current active stack or architecture, read README.md before historical research notes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text to search for."},
                    "project": {"type": "string", "description": "Optional subfolder/project name to narrow the search."},
                    "max_hits": {"type": "integer", "description": "Max matches (default 15)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_project_file",
            "description": "Read lines from a non-sensitive text file inside Ian's read-only projects folder (for example 'PROJECTS.md' or 'halolive-0.2/README.md').",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside projects folder."},
                    "start_line": {"type": "integer", "description": "1-based line number (default 1)."},
                    "max_lines": {"type": "integer", "description": "Number of lines to read (default 80, max 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Open and summarize a public HTTP/HTTPS web page or YouTube video link (title, channel, description, and captions when available).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http:// or https:// URL to read."},
                    "max_chars": {"type": "integer", "description": "Max characters of extracted text (default 3500)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_latency_history",
            "description": (
                "Retrieve recent session turn latency measurements in milliseconds. "
                "Call this tool whenever the user asks for recent latencies, turn latency, or the last few latency measurements."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of recent turn latencies to return (default 5)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_gesture",
            "description": "Play a forged facial expression or gesture clip on the avatar (e.g. 'smile', 'nod', 'wink', 'head-shake', 'wave').",
            "parameters": {
                "type": "object",
                "properties": {
                    "gesture": {"type": "string", "description": "Gesture clip name such as 'smile', 'nod', 'wink', 'head-shake', or 'wave'."}
                },
                "required": ["gesture"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_mood",
            "description": "Change the avatar's active mood expression ('warm', 'curious', 'thoughtful', 'playful', 'excited', or 'soft').",
            "parameters": {
                "type": "object",
                "properties": {
                    "mood": {
                        "type": "string",
                        "enum": ["warm", "curious", "thoughtful", "playful", "excited", "soft"],
                        "description": "Target mood for idle behavior and speech styling.",
                    }
                },
                "required": ["mood"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_entity",
            "description": "Switch the active avatar persona on stage (for example 'default', 'amanda', or 'velvet'). ONLY call when the user explicitly asks to switch avatars or personas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Target persona slug such as 'amanda', 'velvet', or 'default'."}
                },
                "required": ["entity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lab_status",
            "description": "Read-only host telemetry snapshot for a Strix machine (GPU busy %, power watts, edge/CPU temps, free GTT/RAM). Call when asked how warm/hot the machine is, power draw, GPU usage, or free VRAM/memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "Target hostname (optional; defaults to current host e.g. 'strix1')."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a real countdown timer that speaks an alert when it finishes. Do NOT call for hypothetical or imaginary timer questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "description": "Countdown duration in seconds (between 1 and 86400)."},
                    "label": {"type": "string", "description": "Optional short label such as 'tea' or 'stretch'."},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_timers",
            "description": "List active countdown timers and their remaining seconds.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_timer",
            "description": "Cancel an active countdown timer by timer ID (e.g. 't1') or label.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id_or_label": {"type": "string", "description": "Timer ID (like 't1') or label substring to cancel."}
                },
                "required": ["id_or_label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_shared_folders",
            "description": "Search user-shared folders (course notes, PDFs/Markdown, custom folders enabled in Access Settings).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search terms."},
                    "folder_id": {"type": "string", "description": "Optional shared folder id filter."},
                    "max_hits": {"type": "integer", "description": "Max results (default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_project_progress",
            "description": "Save where the user left off on a project so future calls recall the exact resume point.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Project name or folder."},
                    "summary": {"type": "string", "description": "Short summary of current status."},
                    "next_step": {"type": "string", "description": "Concrete next step when returning."},
                },
                "required": ["project", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_progress",
            "description": "Retrieve where the user left off across concurrent projects.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Optional project name (leave blank for all active projects)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_narration_card",
            "description": "Display a plain-English diff, error, plan, or code note card on stage alongside your spoken explanation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["diff", "error", "plan", "note"], "description": "Card type."},
                    "title": {"type": "string", "description": "Clear short card title."},
                    "content": {"type": "string", "description": "Written markdown/diff/plan shown on screen."},
                    "spoken_summary": {"type": "string", "description": "One-sentence plain-English takeaway."},
                },
                "required": ["kind", "title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_create_subject",
            "description": "Create or update a Tutor Mode study subject linked to optional shared course folders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Subject name, e.g. 'Cybersecurity', 'Linux', 'Networking'."},
                    "description": {"type": "string", "description": "Short focus description."},
                    "folder_ids": {"type": "array", "items": {"type": "string"}, "description": "Shared folder IDs for RAG grounding."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_generate_lesson",
            "description": "Generate an interactive Tutor Mode slide deck, speaker notes, and quiz on any subject/topic and present slide 1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Subject ID or name."},
                    "topic": {"type": "string", "description": "Lesson topic to teach or quiz."},
                    "mode": {"type": "string", "enum": ["lesson", "quiz", "lab"], "description": "Tutor format."},
                },
                "required": ["subject", "topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_present_slide",
            "description": "Move the active Tutor Mode lesson to a specific 0-based slide index and update speaker notes on stage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lesson_id": {"type": "string", "description": "Lesson ID."},
                    "slide_index": {"type": "integer", "description": "0-based slide index."},
                },
                "required": ["lesson_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tutor_quiz_check",
            "description": "Check an answer for a Tutor Mode quiz question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lesson_id": {"type": "string", "description": "Lesson ID."},
                    "question_index": {"type": "integer", "description": "0-based question index."},
                    "answer_index": {"type": "integer", "description": "0-based chosen answer option index."},
                },
                "required": ["lesson_id", "question_index", "answer_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispatch_coding_agent",
            "description": "Launch Claude Code or Codex in an isolated git worktree on a project task (approval-gated). Reports verbally when done.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_path": {"type": "string", "description": "Repository path or relative project folder name."},
                    "task": {"type": "string", "description": "Clear coding task description."},
                    "agent": {"type": "string", "enum": ["claude", "codex"], "description": "Coding CLI to run (default 'claude')."},
                    "branch_name": {"type": "string", "description": "Optional git branch name."},
                },
                "required": ["repo_path", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_coding_jobs",
            "description": "List running or completed background coding-agent worktree jobs.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_huggingface",
            "description": "Look up open models, datasets, or Spaces on Hugging Face Hub.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Model or dataset query."},
                    "kind": {"type": "string", "enum": ["model", "dataset", "space"], "description": "Hub resource type."},
                    "limit": {"type": "integer", "description": "Max items (1-10, default 6)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_lookup",
            "description": "Read-only GitHub lookup for repositories, open issues, or pull requests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["search_repos", "list_issues", "list_prs"]},
                    "repo": {"type": "string", "description": "Repository 'owner/name' for issues/PRs."},
                    "query": {"type": "string", "description": "Search query for search_repos."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_approved_command",
            "description": "Execute a terminal shell command after explicit interactive user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run."},
                    "cwd": {"type": "string", "description": "Optional working directory."},
                },
                "required": ["command"],
            },
        },
    },
]


def all_tool_schemas() -> list[dict[str, Any]]:
    """Return built-in OpenAI tool schemas merged with connected read-only MCP tools."""
    from halolive.mind.mcp import get_mcp_manager

    return list(TOOL_SCHEMAS) + get_mcp_manager().openai_tools()


def tools_stack_summary() -> dict[str, Any]:
    """Return live tool counts and formatted Stack -> Tools / MCP labels for /health."""
    from halolive.mind.mcp import get_mcp_manager
    from halolive.mind.projects_index import index_ready

    builtin_names = [str((t.get("function") or {}).get("name") or "") for t in TOOL_SCHEMAS]
    builtin_count = len(builtin_names)
    mcp_st = get_mcp_manager().status()
    mcp_count = int(mcp_st.get("tool_count") or 0)
    connected = list(mcp_st.get("connected_servers") or [])
    total = builtin_count + mcp_count
    proj_lbl = "Projects FTS5" if index_ready() else "Projects"
    caps = f"Weather · Web · {proj_lbl} · Memory · Avatar · Lab · Timers"
    if connected:
        summary = f"{total} active ({builtin_count} built-in + {mcp_count} MCP: {', '.join(connected)})"
        mcp_parts = [
            f"{s['name']} ({s['tools']})"
            for s in (mcp_st.get("servers") or [])
            if s.get("connected")
        ]
        mcp_summary = ", ".join(mcp_parts) or ", ".join(connected)
    else:
        summary = f"{builtin_count} built-in ({caps})"
        mcp_summary = "None configured" if not mcp_st.get("configured") else "Configured (0 connected)"
    return {
        "builtin_count": builtin_count,
        "mcp_count": mcp_count,
        "total_count": total,
        "builtin_names": builtin_names,
        "mcp_configured": bool(mcp_st.get("configured")),
        "connected_mcp_servers": connected,
        "mcp_servers": mcp_st.get("servers") or [],
        "summary": summary,
        "mcp_summary": mcp_summary,
    }


def execute_tool(name: str, raw_args: str | dict[str, Any]) -> str:
    """Execute one named tool call with parsed JSON args and return compact JSON string."""
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            args = {}
        else:
            try:
                parsed = json.loads(text)
                args = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError as exc:
                return json.dumps({"ok": False, "error": f"invalid JSON arguments: {exc}"})
    else:
        args = {}

    dispatch = {
        "get_weather": lambda a: get_weather(str(a.get("location") or "")),
        "find_local_places": lambda a: find_local_places(str(a.get("query") or ""), str(a.get("location") or "")),
        "web_search": lambda a: web_search(
            str(a.get("query") or ""),
            int(a.get("max_results") or 5),
            provider=str(a.get("provider") or "auto"),
        ),
        "remember_fact": lambda a: remember_fact(
            str(a.get("key") or ""),
            str(a.get("value") or ""),
            category=str(a.get("category") or ""),
            scope=str(a.get("scope") or ""),
        ),
        "forget_fact": lambda a: forget_fact(str(a.get("key") or "")),
        "recall_memory": lambda a: recall_memory(str(a.get("query") or "")),
        "set_conversation_privacy": lambda a: set_session_private(bool(a.get("private", True))),
        "list_projects": lambda a: list_projects(str(a.get("subdir") or ""), int(a.get("limit") or 40)),
        "search_projects": lambda a: search_projects(
            str(a.get("query") or ""), str(a.get("project") or ""), int(a.get("max_hits") or 15)
        ),
        "read_project_file": lambda a: read_project_file(
            str(a.get("path") or ""), int(a.get("start_line") or 1), int(a.get("max_lines") or 80)
        ),
        "fetch_url": lambda a: fetch_url(
            str(a.get("url") or ""), int(a.get("max_chars") or 3500)
        ),
        "get_latency_history": lambda a: get_latency_history(int(a.get("limit") or 5)),
        "play_gesture": lambda a: play_gesture(str(a.get("gesture") or "")),
        "set_mood": lambda a: set_mood(str(a.get("mood") or "")),
        "switch_entity": lambda a: switch_entity(str(a.get("entity") or "")),
        "get_lab_status": lambda a: get_lab_status(str(a.get("host") or "")),
        "set_timer": lambda a: set_timer(float(a.get("seconds") or 0), str(a.get("label") or "")),
        "list_timers": lambda _a: list_timers(),
        "cancel_timer": lambda a: cancel_timer(str(a.get("id_or_label") or "")),
        "search_shared_folders": lambda a: search_shared_folders(
            str(a.get("query") or ""), str(a.get("folder_id") or ""), int(a.get("max_hits") or 8)
        ),
        "record_project_progress": lambda a: record_project_progress(
            str(a.get("project") or ""), str(a.get("summary") or ""), str(a.get("next_step") or "")
        ),
        "get_project_progress": lambda a: get_project_progress(str(a.get("project") or "")),
        "show_narration_card": lambda a: show_narration_card(
            str(a.get("kind") or "note"),
            str(a.get("title") or ""),
            str(a.get("content") or ""),
            str(a.get("spoken_summary") or ""),
        ),
        "tutor_create_subject": lambda a: tutor_create_subject(
            str(a.get("name") or ""),
            str(a.get("description") or ""),
            a.get("folder_ids") if isinstance(a.get("folder_ids"), list) else None,
        ),
        "tutor_generate_lesson": lambda a: tutor_generate_lesson(
            str(a.get("subject") or "General"),
            str(a.get("topic") or ""),
            str(a.get("mode") or "lesson"),
        ),
        "tutor_present_slide": lambda a: tutor_present_slide(
            str(a.get("lesson_id") or ""), int(a.get("slide_index") or 0)
        ),
        "tutor_quiz_check": lambda a: tutor_quiz_check(
            str(a.get("lesson_id") or ""), int(a.get("question_index") or 0), int(a.get("answer_index") or 0)
        ),
        "dispatch_coding_agent": lambda a: dispatch_coding_agent_tool(
            str(a.get("repo_path") or ""),
            str(a.get("task") or ""),
            str(a.get("agent") or "claude"),
            str(a.get("branch_name") or ""),
        ),
        "get_coding_jobs": lambda _a: get_coding_jobs_tool(),
        "search_huggingface": lambda a: search_huggingface(
            str(a.get("query") or ""), str(a.get("kind") or "model"), int(a.get("limit") or 6)
        ),
        "github_lookup": lambda a: github_lookup(
            str(a.get("action") or "search_repos"), str(a.get("repo") or ""), str(a.get("query") or "")
        ),
        "run_approved_command": lambda a: run_approved_command(
            str(a.get("command") or ""), str(a.get("cwd") or "")
        ),
    }

    fn = dispatch.get(name)
    if fn is None:
        from halolive.mind.mcp import get_mcp_manager

        mcp_mgr = get_mcp_manager()
        if mcp_mgr.is_mcp_tool(name):
            try:
                out = mcp_mgr.call_tool(name, args)
            except Exception as exc:
                out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        else:
            out = {"ok": False, "error": f"unknown tool {name!r}"}
    else:
        try:
            out = fn(args)
        except Exception as exc:
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    encoded = json.dumps(out, ensure_ascii=False)
    if len(encoded) > 7000:
        encoded = json.dumps({"ok": True, "truncated": True, "summary": encoded[:6800]}, ensure_ascii=False)
    return encoded
