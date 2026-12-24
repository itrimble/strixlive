# SPDX-License-Identifier: Apache-2.0
"""Keep an interrupted exchange in the call's history.

The call bridge records a turn only when it finishes. A turn that is cut off would vanish, question
included, and the next reply would lose the subject. This follows the bridge's own broadcasts and
records what the person said plus whatever had already been sent to the voice engine.
"""

from __future__ import annotations

from typing import Any

MAX_MESSAGES = 24  # same cap as the bridge


class TurnMemory:
    def __init__(self, bridge: Any) -> None:
        self._bridge = bridge
        self._asked = ""
        self._spoken: list[str] = []

    def observe(self, payload: dict[str, Any]) -> None:
        """Call first thing in the broadcast hook, before anything is awaited."""
        kind, text = payload.get("type"), str(payload.get("text") or "").strip()
        if kind == "user.transcript":
            self.keep_unfinished()  # the turn before was replaced, or failed, without a barge-in
            self._asked = text
        elif kind == "assistant.speak_segment" and self._asked and text:
            self._spoken.append(text)
        elif kind == "assistant.turn_end":
            self._asked, self._spoken = "", []  # the bridge has recorded this one itself

    def keep_unfinished(self) -> None:
        """Record the open turn, if there is one. Never awaits, so the bridge cannot record it as well."""
        asked, spoken = self._asked, " ".join(self._spoken)
        self._asked, self._spoken = "", []
        history = getattr(self._bridge, "history", None)
        if not asked or history is None:
            return
        history.append({"role": "user", "content": asked})
        if spoken:
            history.append({"role": "assistant", "content": spoken})
        del history[:-MAX_MESSAGES]
        while history and history[0]["role"] == "assistant":
            del history[0]
