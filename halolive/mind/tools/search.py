# SPDX-License-Identifier: Apache-2.0
"""Weather, web search cascade, local places, and SSRF-safe public URL/YouTube fetching."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .common import (
    DEFAULT_HOME_LAT,
    DEFAULT_HOME_LOCATION,
    DEFAULT_HOME_LON,
    DEFAULT_HOME_TZ,
    USER_AGENT,
    US_STATES,
    WMO_CODES,
    _SCRIPT_STYLE_RE,
    _TITLE_RE,
    _http_get_json,
    _http_post_json,
    _strip_html,
)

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



_EXHAUSTED_LOCK = threading.Lock()
_EXHAUSTED_PROVIDERS: dict[str, str] = {}
_CREDIT_ERR_TOKENS = ("credit", "quota", "insufficient", "exhausted", "billing", "plan limit", "exceeded")


def exhausted_search_providers() -> dict[str, str]:
    """Return a copy of search providers marked exhausted due to HTTP 400/402/403 credit errors."""
    with _EXHAUSTED_LOCK:
        return dict(_EXHAUSTED_PROVIDERS)


def clear_exhausted_providers(provider: str = "") -> None:
    """Clear exhausted status for one provider or all search providers."""
    with _EXHAUSTED_LOCK:
        if provider:
            _EXHAUSTED_PROVIDERS.pop(provider.strip().lower(), None)
        else:
            _EXHAUSTED_PROVIDERS.clear()


def _detect_credit_exhausted(pname: str, exc: BaseException) -> str | None:
    if isinstance(exc, urllib.error.HTTPError):
        code = int(getattr(exc, "code", 0) or 0)
        body = ""
        try:
            body = exc.read(512).decode("utf-8", errors="replace").lower()
        except Exception:
            body = ""
        if code == 402 or any(tok in body for tok in _CREDIT_ERR_TOKENS) or (pname == "serper" and code == 400):
            return f"HTTP {code}: credits exhausted"
        return None
    msg = str(exc).lower()
    if any(tok in msg for tok in _CREDIT_ERR_TOKENS):
        return f"{type(exc).__name__}: credits exhausted"
    return None


def _run_search_provider(pname: str, fn: Callable[[str, int], dict[str, Any]], query: str, max_results: int) -> dict[str, Any]:
    try:
        res = fn(query, max_results)
    except Exception as exc:
        reason = _detect_credit_exhausted(pname, exc)
        if reason:
            with _EXHAUSTED_LOCK:
                _EXHAUSTED_PROVIDERS[pname] = reason
            return {"ok": False, "provider": pname, "exhausted": True, "error": reason}
        raise
    if isinstance(res, dict):
        if res.get("ok") and res.get("results"):
            clear_exhausted_providers(pname)
        elif res.get("exhausted") or any(tok in str(res.get("error") or "").lower() for tok in _CREDIT_ERR_TOKENS):
            with _EXHAUSTED_LOCK:
                _EXHAUSTED_PROVIDERS[pname] = str(res.get("error") or "credits exhausted")[:120]
    return res


def search_brave(query: str, max_results: int = 5) -> dict[str, Any]:
    from halolive.mind.connectors import resolve_api_key

    brave_key = resolve_api_key("BRAVE_API_KEY")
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
    from halolive.mind.connectors import resolve_api_key

    exa_key = resolve_api_key("EXA_API_KEY")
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
    from halolive.mind.connectors import resolve_api_key

    tavily_key = resolve_api_key("TAVILY_API_KEY")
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
    from halolive.mind.connectors import resolve_api_key

    serper_key = resolve_api_key("SERPER_API_KEY")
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

    pkg = sys.modules.get("halolive.mind.tools")

    def _resolve(attr: str, fallback: Callable[[str, int], dict[str, Any]]) -> Callable[[str, int], dict[str, Any]]:
        fn = getattr(pkg, attr, None) if pkg is not None else None
        return fn if callable(fn) else fallback

    chain: list[tuple[str, bool, Callable[[str, int], dict[str, Any]]]] = [
        ("brave", bool(toggles.get("brave_api", True)), _resolve("search_brave", search_brave)),
        ("tavily", bool(toggles.get("tavily", True)), _resolve("search_tavily", search_tavily)),
        ("serper", bool(toggles.get("serper", True)), _resolve("search_serper", search_serper)),
        ("exa", bool(toggles.get("exa", True)), _resolve("search_exa", search_exa)),
    ]
    clean_prov = str(provider or "auto").strip().lower()
    if clean_prov and clean_prov != "auto":
        for pname, enabled, fn in chain:
            if pname == clean_prov:
                if not enabled:
                    return {"ok": False, "provider": pname, "error": f"Provider {pname} is disabled in settings"}
                try:
                    return _run_search_provider(pname, fn, query, max_results)
                except Exception as exc:
                    return {"ok": False, "provider": pname, "error": f"{type(exc).__name__}"}
        return {"ok": False, "provider": clean_prov, "error": f"Unknown search provider {clean_prov!r}"}

    exhausted = exhausted_search_providers()
    for pname, enabled, fn in chain:
        if not enabled or pname in exhausted:
            continue
        try:
            res = _run_search_provider(pname, fn, query, max_results)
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

