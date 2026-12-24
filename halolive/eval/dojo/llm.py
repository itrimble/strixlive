# SPDX-License-Identifier: Apache-2.0
"""The local model, called through the same streaming tool loop live conversations use."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from halolive.eval.dojo.safety import RecordedTools


@dataclass
class Reply:
    text: str
    ttft_ms: float
    total_ms: float
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


class LocalLLM:
    def __init__(self, toolkit: RecordedTools) -> None:
        self.toolkit = toolkit

    def reply(
        self, messages: list[dict[str, Any]], *, seed: int, temperature: float, max_tokens: int = 256, tools: bool = False
    ) -> Reply:
        from halolive.eval.benchmark_50_v3 import _resolved_mind_endpoint
        from halolive.mind.agent import stream_chat_with_tools

        endpoint, model = _resolved_mind_endpoint()
        payload = {
            "model": model, "messages": messages, "stream": True, "seed": seed, "temperature": temperature,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
        }
        trace: list[dict[str, Any]] = []
        t0 = time.monotonic()
        first: float | None = None
        parts: list[str] = []
        for raw in stream_chat_with_tools(
            endpoint,
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
            payload,
            tools=self.toolkit.schemas() if tools else [],
            executor=lambda name, args: self.toolkit.execute(name, args, trace),
            timeout=60.0,
            no_memory=True,
        ):
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            choices = json.loads(line[5:]).get("choices") or []
            tok = (choices[0].get("delta") or {}).get("content") if choices else None
            if tok:
                first = first if first is not None else time.monotonic()
                parts.append(tok)
        end = time.monotonic()
        return Reply(
            "".join(parts).strip(), round(((first or end) - t0) * 1000, 1), round((end - t0) * 1000, 1),
            trace,
        )
