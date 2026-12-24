# SPDX-License-Identifier: Apache-2.0
"""Hangout Dojo voice sample, against a fake engine."""

from __future__ import annotations

import numpy as np
import pytest

from halolive.eval.dojo.__main__ import main as dojo_main


class FakeEngine:
    """Plays a scripted list of blocks: True is speech, False is idle filler."""

    def __init__(self, blocks, fail_on=""):
        self.script, self.queue, self.entity, self.posts, self.spoken, self.fail_on = blocks, [], "amanda", [], 0, fail_on
        self.now = 0.0

    def health(self):
        return {"entity": self.entity, "tts_backend": "fake", "tts": {"last_tts_total_ms": self.spoken}}

    def post(self, path, body):
        self.posts.append(path)
        if path.endswith("/speak"):
            if self.fail_on == "speak":
                raise OSError("engine down")
            self.queue, self.spoken = list(self.script), self.spoken + 1
        if path.endswith("/switch"):
            self.entity = body["entity"]
        return {}

    def next_block(self):
        self.now += 0.1
        speech = self.queue.pop(0) if self.queue else False
        return speech, np.full(17640, 4000 if speech else 0, dtype="<i2")

    def sleep(self, s):
        self.now += s


def _voice_conv(avatar="velvet"):
    return {"scenario": "s1", "tested": avatar, "turns": [
        {"index": 0, "speaker": "user", "text": "Hi", "ttft_ms": 0}, {"index": 1, "speaker": "avatar", "text": "Hello.", "ttft_ms": 90}]}


def _person(_t):
    return {"utterances": 1, "smart_turn_available": True, "smart_turn_complete": True, "tone": "calm"}


def test_listener_reports_filler_and_first_audio():
    from halolive.eval.dojo import voice

    e = FakeEngine([False, True, True, False, True])
    got = voice.listen(e, "Hi", clock=lambda: e.now, sleep=e.sleep)
    assert got["filler_blocks"] == 1 and got["long_pauses"] == [(0.8, 400)] and got["speak_to_audio_ms"] == 200
    clean = FakeEngine([True, True, True])
    assert voice.listen(clean, "Hi", clock=lambda: clean.now, sleep=clean.sleep)["filler_blocks"] == 0


def test_voice_summary_does_not_call_a_pause_a_stall():
    from halolive.eval.dojo import voice

    r = {"first_audio_ms": 500, "filler_blocks": 0, "late_ms": [20], "long_pauses": [(1.0, 450)]}
    text = voice.summarize([r, {**r, "filler_blocks": 1, "late_ms": [150]}], [_person("")])["gaps"]
    assert text.startswith("1 of 2 replies stalled; 1 had audio") and "2 had a pause" in text


def test_voice_sample_switches_back_even_after_a_failure(tmp_path):
    from halolive.eval.dojo import voice

    e = FakeEngine([True, True])
    res = voice.run_sample([_voice_conv()], tmp_path, engine=e, health=lambda: {"webrtc_peers": 0}, person=_person,
                           clock=lambda: e.now, sleep=e.sleep)
    assert res["restored"] and e.entity == "amanda" and len(list(tmp_path.glob("*.wav"))) == 1
    assert res["first_audio"].startswith("1 of 1")
    broken = FakeEngine([], fail_on="speak")
    with pytest.raises(OSError):
        voice.run_sample([_voice_conv()], tmp_path, engine=broken, health=lambda: {"webrtc_peers": 0}, person=_person)
    assert broken.entity == "amanda"


def test_voice_mode_needs_explicit_permission(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with pytest.raises(SystemExit):
        dojo_main(["--voice-sample", "3", "--out", str(tmp_path)])
