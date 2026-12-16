# SPDX-License-Identifier: Apache-2.0
"""Streaming client for `POST /v1/chat/completions`.

This is the mind Halo Live will call. It is the same protocol the vendored
SparkLive bridge already implements (`bridge/adapters.py`, `OpenAISSEAdapter`,
provider id `custom`). Keys stay in the request; this module does not store them.

No model is bundled. Point `base_url` at whatever local server is already running.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class MindError(RuntimeError):
    status = 502


def chat_completions_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise MindError("base_url is empty")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def iter_content_deltas(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str = "",
    timeout: float = 60.0,
    extra_payload: dict[str, Any] | None = None,
) -> Iterator[str]:
    if not model:
        raise MindError("model is empty")
    if not messages:
        raise MindError("messages is empty")
    url = chat_completions_url(base_url)
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if extra_payload:
        payload.update(extra_payload)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        response = urlopen(request, timeout=timeout)  # noqa: S310 — URL is the configured mind
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise MindError(f"mind HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise MindError(f"mind unreachable: {exc.reason}") from exc

    content_type = response.headers.get("Content-Type", "")
    try:
        if "text/event-stream" not in content_type:
            raw = response.read()
            yield from _deltas_from_json(raw)
            return
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data or data == "[DONE]":
                if data == "[DONE]":
                    break
                continue
            yield from _deltas_from_json(data.encode("utf-8"))
    finally:
        response.close()


def iter_sentences(deltas: Iterator[str], *, min_chars: int = 24) -> Iterator[str]:
    """Buffer streaming token deltas and yield speakable sentences/clauses."""
    buf = ""
    strong_ends = (".", "!", "?", "\n")
    soft_ends = (",", ";", ":")
    for delta in deltas:
        if not delta:
            continue
        buf += delta
        while True:
            cut = -1
            for idx, ch in enumerate(buf):
                if ch in strong_ends:
                    # Wait for trailing whitespace/end or at least avoid splitting decimals like 3.5
                    if ch == "." and idx + 1 < len(buf) and buf[idx + 1].isdigit():
                        continue
                    if idx + 1 >= min_chars or ch in ("!", "?", "\n"):
                        cut = idx + 1
                        break
                elif ch in soft_ends and idx + 1 >= max(min_chars, 40):
                    cut = idx + 1
                    break
            if cut == -1:
                break
            piece = buf[:cut].strip()
            buf = buf[cut:].lstrip()
            if piece:
                yield piece
    tail = buf.strip()
    if tail:
        yield tail


def complete_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str = "",
    timeout: float = 60.0,
) -> str:
    parts = list(
        iter_content_deltas(base_url, model, messages, api_key=api_key, timeout=timeout)
    )
    text = "".join(parts).strip()
    if not text:
        raise MindError("mind returned no text")
    return text


def _deltas_from_sse(body: str) -> Iterator[str]:
    for line in body.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            continue
        yield from _deltas_from_json(data.encode())


def _deltas_from_json(raw: bytes) -> Iterator[str]:
    try:
        obj: Any = json.loads(raw.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MindError(f"mind returned non-JSON: {exc}") from exc
    choices = obj.get("choices") if isinstance(obj, dict) else None
    if not choices:
        message = obj.get("error") if isinstance(obj, dict) else None
        raise MindError(f"mind response has no choices: {message or obj!r}"[:300])
    choice = choices[0]
    delta = choice.get("delta") or {}
    message = choice.get("message") or {}
    content = delta.get("content")
    if content is None:
        content = message.get("content")
    if content:
        yield str(content)
