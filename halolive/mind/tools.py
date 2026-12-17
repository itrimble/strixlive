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
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any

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


def _search_env_provider(query: str, max_results: int) -> dict[str, Any] | None:
    searx = os.environ.get("SEARXNG_URL", "").strip()
    if searx:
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

    brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if brave_key:
        qs = urllib.parse.urlencode({"q": query, "count": max_results})
        data = _http_get_json(
            f"https://api.search.brave.com/res/v1/web/search?{qs}",
            timeout=3.5,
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
        if items:
            return {"ok": True, "provider": "brave", "query": query, "results": items}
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


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the live web for current news, facts, businesses, or technical info."""
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"ok": False, "error": "query is required"}
    limit = max(1, min(6, int(max_results or 5)))

    try:
        env_hit = _search_env_provider(clean_q, limit)
        if env_hit is not None:
            return env_hit
    except Exception:
        pass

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
]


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
        "web_search": lambda a: web_search(str(a.get("query") or ""), int(a.get("max_results") or 5)),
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
    }

    fn = dispatch.get(name)
    if fn is None:
        out: dict[str, Any] = {"ok": False, "error": f"unknown tool {name!r}"}
    else:
        try:
            out = fn(args)
        except Exception as exc:
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    encoded = json.dumps(out, ensure_ascii=False)
    if len(encoded) > 7000:
        encoded = json.dumps({"ok": True, "truncated": True, "summary": encoded[:6800]}, ensure_ascii=False)
    return encoded
