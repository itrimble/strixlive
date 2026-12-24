# SPDX-License-Identifier: Apache-2.0
"""An interrupted exchange must stay in the conversation. Uses the real call bridge with a fake engine and model."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("aiohttp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "sparklive"))

from bridge.adapters import BotEvent  # noqa: E402
from bridge.call_session import VoiceCallBridge  # noqa: E402

from halolive import gateway_launcher  # noqa: E402

FIRST = "A heat pump moves warmth instead of making it. "
QUESTION = "How does a heat pump work?"


class _Resp:
    status = 200

    def __init__(self, slow=False):
        self.slow = slow

    async def __aenter__(self):
        if self.slow:
            await asyncio.sleep(30)
        return self

    async def __aexit__(self, *exc):
        return False

    def __await__(self):
        async def me():
            return self
        return me().__await__()

    async def json(self):
        return {"text": _Http.heard}

    async def text(self):
        return ""


class _Http:
    heard = ""
    slow_voice = False  # the real engine answers only when the whole sentence has been turned into speech
    sent: list[str] = []

    def post(self, url, *a, **k):
        speak = str(url).endswith("/v1/live/speak")
        if speak:
            _Http.sent.append(k["json"]["text"])
        return _Resp(slow=speak and _Http.slow_voice)

    get = post


class _Adapter:
    """Speaks ``parts``, then either finishes or hangs mid-reply until it is cancelled."""

    name = "fake"

    def __init__(self):
        self.parts, self.hang, self.seen = [FIRST], True, []

    async def stream_turn(self, user_text, *, history=None, **kw):
        self.seen.append([dict(m) for m in history or []] + [{"role": "user", "content": user_text}])
        for p in self.parts:
            yield BotEvent(kind="text_delta", text=p)
        if self.hang:
            await asyncio.sleep(30)
        yield BotEvent(kind="turn_end")

    async def notify_barge_in(self):
        pass

    async def close(self):
        pass


def _call(monkeypatch, scenario, hub=None):
    async def go():
        monkeypatch.setattr(gateway_launcher, "_fetch_last_spoken_duration_ms", lambda *a: 0)
        bridge = VoiceCallBridge("http://127.0.0.1:1", initial_config={"kind": "echo"})
        bridge.adapter = _Adapter()
        spoken = []

        async def session():
            return _Http()

        async def broadcast(payload):
            if payload.get("type") == "assistant.speak_segment":
                spoken.append(payload["text"])

        bridge._session, bridge.broadcast = session, broadcast
        gateway_launcher._install_cascade_hooks(bridge, hub)

        async def until(cond):
            for _ in range(200):
                if cond():
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("timed out")

        await asyncio.wait_for(scenario(SimpleNamespace(bridge=bridge, bot=bridge.adapter, spoken=spoken, until=until)), 10)

    asyncio.run(go())


def _finish(c, text):
    c.bot.parts, c.bot.hang = ["Yes, it does. "], False
    return c.bridge._launch_turn(text=text)


def test_question_and_spoken_part_survive_an_interruption(monkeypatch):
    async def run(c):
        c.bridge._launch_turn(text=QUESTION)
        await c.until(lambda: c.spoken)
        await c.bridge.barge_in(reason="mic_barge_in")
        await _finish(c, "Does it work in an old house?")
        sent = c.bot.seen[-1]
        assert [m["role"] for m in sent] == ["user", "assistant", "user"]
        assert sent[0]["content"] == QUESTION and FIRST.strip().rstrip(".") in sent[1]["content"]

    _call(monkeypatch, run)


def test_question_survives_when_nothing_was_spoken_yet(monkeypatch):
    async def run(c):
        c.bot.parts = []
        c.bridge._launch_turn(text=QUESTION)
        await c.until(lambda: c.bot.seen)
        await c.bridge.barge_in(reason="mic_barge_in")
        await _finish(c, "In an old house, I mean.")
        assert c.bot.seen[-1] == [{"role": "user", "content": QUESTION}, {"role": "user", "content": "In an old house, I mean."}]

    _call(monkeypatch, run)


def test_turn_replaced_without_a_barge_in_is_kept(monkeypatch):
    async def run(c):
        c.bridge._launch_turn(text=QUESTION)
        await c.until(lambda: c.spoken)
        await _finish(c, "And in winter?")
        assert c.bot.seen[-1][0]["content"] == QUESTION

    _call(monkeypatch, run)


def test_finished_turn_is_not_recorded_twice(monkeypatch):
    async def run(c):
        await _finish(c, QUESTION)
        await c.bridge.barge_in(reason="mic_barge_in")
        await c.bridge.barge_in(reason="mic_barge_in")
        await _finish(c, "Thanks.")
        assert [m["content"] for m in c.bridge.history if m["role"] == "user"] == [QUESTION, "Thanks."]

    _call(monkeypatch, run)


def test_clearing_history_also_clears_the_interrupted_turn(monkeypatch):
    async def run(c):
        c.bridge._launch_turn(text=QUESTION)
        await c.until(lambda: c.spoken)
        await c.bridge.update_config({"kind": "echo", "clear_history": True})
        assert c.bridge.history == []
        c.bridge.adapter = c.bot
        await _finish(c, "Hello again.")
        assert c.bot.seen[-1] == [{"role": "user", "content": "Hello again."}]

    _call(monkeypatch, run)


def test_spoken_turns_are_kept_too(monkeypatch):
    # The microphone path transcribes and launches on its own route, so it needs its own check.
    from bridge.call_session import pcm16k_to_wav

    from halolive import turn_detector

    monkeypatch.setattr(turn_detector, "get_smart_turn_detector", lambda: SimpleNamespace(available=False))
    wav = pcm16k_to_wav(b"\x00\x00" * 16000, 16000)

    async def run(c):
        monkeypatch.setattr(_Http, "heard", QUESTION)
        await c.bridge._launch_turn(audio_wav=wav)
        await c.until(lambda: c.spoken)
        await c.bridge.barge_in(reason="mic_barge_in")
        monkeypatch.setattr(_Http, "heard", "Does it work in an old house?")
        c.bot.hang = False
        await c.bridge._launch_turn(audio_wav=wav)
        await c.until(lambda: len(c.bot.seen) == 2)
        assert [m["role"] for m in c.bot.seen[-1]] == ["user", "assistant", "user"]
        assert c.bot.seen[-1][0]["content"] == QUESTION

    _call(monkeypatch, run)


def test_question_is_kept_when_the_reply_failed(monkeypatch):
    async def run(c):
        c.bot.parts, c.bot.hang = [], False
        await c.bridge._launch_turn(text=QUESTION)
        await _finish(c, "Are you there?")
        assert c.bot.seen[-1][0] == {"role": "user", "content": QUESTION}

    _call(monkeypatch, run)


def test_history_stays_capped_and_starts_with_the_person():
    from halolive.turn_memory import MAX_MESSAGES, TurnMemory

    bridge = SimpleNamespace(history=[{"role": r, "content": "x"} for r in ("user", "assistant")] * 12)
    memory = TurnMemory(bridge)
    memory.observe({"type": "user.transcript", "text": QUESTION})
    memory.keep_unfinished()
    assert len(bridge.history) <= MAX_MESSAGES and bridge.history[0]["role"] == "user"
    assert bridge.history[-1]["content"] == QUESTION


@pytest.mark.parametrize("in_flight", [False, True])
def test_clearing_from_the_call_page_forgets_the_unfinished_turn(monkeypatch, in_flight):
    # The page clears over its own socket, without a barge-in, so an open turn must not be written back later.
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from bridge import call_session

    async def run(c):
        monkeypatch.setattr(call_session, "VoiceCallBridge", lambda *a, **k: c.bridge)
        app = web.Application()
        call_session.mount_bridge_routes(app, engine_url="http://127.0.0.1:1")
        c.bot.hang = in_flight
        c.bot.parts = [FIRST] if in_flight else []
        turn = c.bridge._launch_turn(text=QUESTION)
        await (c.until(lambda: c.spoken) if in_flight else turn)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws/call")
            await ws.send_json({"type": "bridge.clear_history"})
            while (await ws.receive_json(timeout=3)).get("type") != "bridge.history_cleared":
                pass
            if in_flight:
                await c.bridge.barge_in(reason="mic_barge_in")
            await _finish(c, "Hello again.")
            assert c.bot.seen[-1] == [{"role": "user", "content": "Hello again."}]
            await ws.close()

    _call(monkeypatch, run)


def test_first_question_after_an_avatar_switch_is_kept(monkeypatch):
    # Switching avatar clears the old conversation from inside the new turn. That turn is not part of the old one.
    async def run(c):
        c.bridge.history.append({"role": "user", "content": "Old avatar."})
        c.bridge.minds = SimpleNamespace(get=lambda entity: None, keys_version=0)
        c.bridge._mind_sig = ("someone-else", None, 0)
        c.bridge._launch_turn(text=QUESTION)
        await c.until(lambda: c.spoken)
        await c.bridge.barge_in(reason="mic_barge_in")
        assert [m["content"] for m in c.bridge.history if m["role"] == "user"] == [QUESTION]

    _call(monkeypatch, run)


@pytest.mark.parametrize("audible", [True, False])
def test_a_sentence_cut_off_partway_is_kept_only_if_it_was_heard(monkeypatch, audible):
    monkeypatch.setattr(_Http, "slow_voice", True)
    monkeypatch.setattr(_Http, "sent", [])

    async def run(c):
        c.bridge._launch_turn(text=QUESTION)
        await c.until(lambda: _Http.sent)
        assert not c.spoken  # still being turned into speech, though the start may already be playing
        await c.bridge.barge_in(reason="mic_barge_in")
        kept = [(m["role"], m["content"]) for m in c.bridge.history]
        assert kept == [("user", QUESTION)] + ([("assistant", FIRST.strip())] if audible else [])

    _call(monkeypatch, run, hub=SimpleNamespace(_speech_prefilling=True, _last_broadcast_was_speaking=audible))
