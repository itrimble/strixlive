# SPDX-License-Identifier: Apache-2.0
"""Keep an interrupted exchange in the call's history.

The call bridge records a turn only when it finishes. A turn that is cut off would vanish, question
included, and the next reply would lose the subject. This follows the bridge's own broadcasts and
records what the person said plus the sentences voiced so far. The bridge reports a sentence only once
all of it has been turned into speech, so one that is cut off while playing is tracked separately.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

MAX_MESSAGES = 24  # same cap as the bridge


class TurnMemory:
    def __init__(self, bridge: Any, *, audible: Callable[[], bool] = lambda: False) -> None:
        self._bridge = bridge
        self._audible = audible  # is the avatar speaking right now?
        self._voicing = ""  # the sentence being turned into speech
        self._asked = ""
        self._spoken: list[str] = []
        embodiment = getattr(bridge, "embodiment", None)
        if embodiment is not None:
            reset = embodiment.reset

            def reset_and_forget() -> None:
                reset()
                self._history_cleared()

            embodiment.reset = reset_and_forget  # the bridge calls this right after every history wipe
            plan_segment = embodiment.plan_segment

            def plan_and_note(*args: Any, **kwargs: Any) -> Any:
                plan = plan_segment(*args, **kwargs)
                self._voicing = str(plan.text or "").strip()
                return plan

            embodiment.plan_segment = plan_and_note  # called just before a sentence goes to the voice

    def _history_cleared(self) -> None:
        """What was cleared must not be written back later."""
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        # An avatar switch wipes the old conversation from inside the new turn, which stays.
        if task is None or task is not getattr(self._bridge, "_turn_task", None):
            self._asked, self._spoken, self._voicing = "", [], ""

    def observe(self, payload: dict[str, Any]) -> None:
        """Call first thing in the broadcast hook, before anything is awaited."""
        kind, text = payload.get("type"), str(payload.get("text") or "").strip()
        if kind == "user.transcript":
            self.keep_unfinished()  # the turn before was replaced, or failed, without a barge-in
            self._asked = text
        elif kind == "assistant.speak_segment":
            self._voicing = ""
            if self._asked and text:
                self._spoken.append(text)
        elif kind == "assistant.turn_end":
            self._asked, self._spoken, self._voicing = "", [], ""  # the bridge has recorded this one itself

    def keep_unfinished(self) -> None:
        """Record the open turn, if there is one. Never awaits, so the bridge cannot record it as well."""
        if self._voicing and self._audible():
            self._spoken.append(self._voicing)
        asked, spoken = self._asked, " ".join(self._spoken)
        self._asked, self._spoken, self._voicing = "", [], ""
        history = getattr(self._bridge, "history", None)
        if not asked or history is None:
            return
        history.append({"role": "user", "content": asked})
        if spoken:
            history.append({"role": "assistant", "content": spoken})
        del history[:-MAX_MESSAGES]
        while history and history[0]["role"] == "assistant":
            del history[0]
