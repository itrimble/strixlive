# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for HaloVAD (Silero ONNX wrapper and tightened EnergyVAD)."""

from __future__ import annotations

import struct

from halolive.vad import HaloVAD


def _pcm_frame(amplitude: int, samples: int) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def test_energy_vad_endpoints_around_300ms_hangover():
    assert HaloVAD(mode="energy").hangover_ms == 550
    vad = HaloVAD(mode="energy", hangover_ms=300, onset_ms=60, pre_roll_ms=100, rms_threshold=400.0)
    assert vad.backend == "energy"
    assert vad.hangover_frames == 15  # 15 * 20 ms = 300 ms (< SparkLive's 560 ms)

    loud = _pcm_frame(2000, 320)
    quiet = _pcm_frame(0, 320)

    # 3 loud frames (60 ms) trigger speech_start
    events = []
    for _ in range(3):
        events.extend(vad.push_pcm(loud))
    assert [e[0] for e in events] == ["speech_start"]

    # 14 quiet frames (280 ms) must not end the utterance yet
    for _ in range(14):
        assert vad.push_pcm(quiet) == []

    # 15th quiet frame (300 ms) emits utterance
    done = vad.push_pcm(quiet)
    assert len(done) == 1
    assert done[0][0] == "utterance"
    assert len(done[0][1]) > 0


def test_silero_vad_wrapper_onset_hangover_and_reset():
    probs: list[float] = []
    resets = {"count": 0}

    def _stub_scorer(_arr):
        return probs.pop(0) if probs else 0.0

    def _stub_reset():
        resets["count"] += 1

    vad = HaloVAD(
        mode="silero",
        hangover_ms=288,
        onset_ms=64,
        pre_roll_ms=128,
        min_utterance_voiced_ms=64,
        silero_threshold=0.5,
        scorer=_stub_scorer,
        reset_cb=_stub_reset,
    )
    assert vad.backend == "silero"
    assert vad.frame_samples == 512
    assert vad.hangover_frames == 9  # 9 * 32 ms = 288 ms

    frame = _pcm_frame(1000, 512)
    # 1 quiet pre-roll, 2 speech (64 ms), 1 speech middle, 9 quiet (288 ms)
    probs.extend([0.1, 0.9, 0.9, 0.85] + [0.05] * 9)

    all_events = []
    for _ in range(13):
        all_events.extend(vad.push_pcm(frame))

    assert [e[0] for e in all_events] == ["speech_start", "utterance"]
    # Included pre-roll + onset + active + hangover frames (> 10 frames)
    assert len(all_events[1][1]) >= 10 * 512 * 2
    assert resets["count"] == 1


def test_silero_min_rms_rejects_quiet_bleed():
    vad = HaloVAD(
        mode="silero",
        onset_ms=64,
        silero_threshold=0.5,
        silero_min_rms=180.0,
        scorer=lambda _arr: 0.95,
    )
    quiet_bleed = _pcm_frame(100, 512)
    events = []
    for _ in range(10):
        events.extend(vad.push_pcm(quiet_bleed))
    assert events == []


def test_speaking_echo_guard_blocks_short_bleed_but_allows_loud_barge_in():
    prob_state = {"val": 0.0}
    vad = HaloVAD(
        mode="silero",
        hangover_ms=128,
        onset_ms=128,
        pre_roll_ms=128,
        barge_in_onset_ms=224,
        barge_in_threshold=0.70,
        barge_in_rms=600.0,
        silero_threshold=0.50,
        silero_min_rms=180.0,
        min_utterance_voiced_ms=128,
        scorer=lambda _arr: prob_state["val"],
    )
    assert vad.barge_in_onset_frames == 7

    vad.set_speaking(True)

    # 5 frames at amplitude 350 (< 600 barge_in_rms) with high prob -> blocked
    prob_state["val"] = 0.85
    mid_bleed = _pcm_frame(350, 512)
    for _ in range(5):
        assert vad.push_pcm(mid_bleed) == []

    # 5 frames at amplitude 1500 (>= 600 RMS) but prob 0.60 (< 0.70) -> blocked
    prob_state["val"] = 0.60
    loud_frame = _pcm_frame(1500, 512)
    for _ in range(5):
        assert vad.push_pcm(loud_frame) == []

    # 7 consecutive frames at amplitude 1500 and prob 0.85 -> barge-in speech_start on 7th
    prob_state["val"] = 0.85
    for i in range(6):
        assert vad.push_pcm(loud_frame) == [], f"unexpected early trigger at frame {i}"
    started = vad.push_pcm(loud_frame)
    assert [e[0] for e in started] == ["speech_start"]

    # End speaking & finish utterance cleanly with quiet hangover frames
    vad.set_speaking(False)
    prob_state["val"] = 0.05
    quiet = _pcm_frame(0, 512)
    tail = []
    for _ in range(4):
        tail.extend(vad.push_pcm(quiet))
    assert [e[0] for e in tail] == ["utterance"]
    assert vad.last_utterance_stats["peak_rms"] == 1500.0
    assert vad.last_utterance_stats["max_prob"] == 0.85
    assert vad.last_utterance_stats["voiced_ms"] >= 224.0


def test_silero_session_options_disables_spinning():
    from halolive.vad import _build_silero_session_options

    class _FakeOpts:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.entries[key] = value

    class _FakeOrt:
        SessionOptions = _FakeOpts

    opts = _build_silero_session_options(_FakeOrt)
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1
    assert opts.entries == {
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
    }


def test_incomplete_turn_merger_holds_dangling_clauses_and_commits_controls():
    from halolive.vad import IncompleteTurnMerger, is_incomplete_utterance

    assert is_incomplete_utterance("For the build summary, the target operating system is") is True
    assert is_incomplete_utterance("Choose the smaller file: the first is 70 megabytes, and the second is") is True
    assert is_incomplete_utterance("What is the capital of?") is True
    assert is_incomplete_utterance("Which is smaller, 70 megabytes or 17 megabytes?") is False
    assert is_incomplete_utterance("Stop") is False

    merger = IncompleteTurnMerger(hold_ms=2300)
    assert merger.accept_transcript("For the build summary, the target operating system is") == ("hold", None)
    assert merger.accept_transcript("macOS. Which OS did I name?") == (
        "commit",
        "For the build summary, the target operating system is macOS. Which OS did I name?",
    )
    # Complete control utterance commits immediately with zero hold.
    assert merger.accept_transcript("Which is smaller, 70 megabytes or 17 megabytes?") == (
        "commit",
        "Which is smaller, 70 megabytes or 17 megabytes?",
    )
    assert merger.accept_transcript("Choose the smaller file, the first is") == ("hold", None)
    assert merger.flush_timeout() == "Choose the smaller file, the first is"
    merger.reset()
    assert merger.flush_timeout() is None
