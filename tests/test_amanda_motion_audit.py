# SPDX-License-Identifier: Apache-2.0
"""Reproducible audit tests for expression/mood preservation and gesture queue continuity."""

from __future__ import annotations

import collections
import threading
from pathlib import Path

import numpy as np
import pytest

from halolive.engine.backends import RocmBackend, normalize_mood
from halolive.engine.interface import FRAME_BYTES, FRAME_H, FRAME_W
from halolive.engine.qwen3_voice import trim_speech_silence
from halolive.video.avatarforcing import AvatarForcingRunner
from halolive.video.avatarforcing_worker import AvatarForcingWorker, BLOCK_FRAMES
from halolive.video.clip_joins import flow_bridge, inset_entry_join
from halolive.video.motion_forge import write_mp4_rgb24


class _DummyWorker(AvatarForcingWorker):
    def __init__(self, *, home_val: int = 20, prev_val: int = 240) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._wake = threading.Event()
        self._ready = threading.Event()
        self._ready.set()
        self._init_error = None
        self._stop = threading.Event()
        self._motion_out = collections.deque()
        self._speech_in = collections.deque()
        self._speech_out = collections.deque()
        self._rendering_speech = False
        self._generation = 0
        self._settle_chunk = None
        self._idle_loop = []
        self._idle_loop_idx = 0
        self._idle_out = collections.deque()
        self._last_idle_chunk = None
        self._last_emitted_frame = np.full(FRAME_BYTES, prev_val, dtype=np.uint8)
        self._idle_loop_first_frame = np.full(FRAME_BYTES, home_val, dtype=np.uint8)
        self._active_clip = None
        self._last_idle_clip_at = 0.0
        self._fetching_idle_clip = False
        self._idle_clip_provider = None
        self._idle_clip_interval_s = 0.0


def test_pose_matched_enqueue_preserves_return_to_neutral_frame(monkeypatch) -> None:
    """Interior trim preserves the exact return-to-neutral tail even when 2 entry blend frames prepend."""
    monkeypatch.setattr(
        "halolive.video.pose_match.extract_frame_pose",
        lambda arr: {"yaw": float(arr[0, 0, 0]) / 255.0, "pitch": 0.0, "roll": 0.0, "left_eye": 0.25, "right_eye": 0.25, "mouth": 0.02, "cx": 0.5, "cy": 0.45},
    )
    monkeypatch.setattr(
        "halolive.video.pose_match.pose_distance",
        lambda p1, p2: abs(p1["yaw"] - p2["yaw"]),
    )

    w = _DummyWorker(home_val=20, prev_val=240)
    # 60-frame clip starting away from prev_val (180 -> triggers d_in=0.23? wait prev=240, first=80 => d_in = 160/255 = 0.62 >= 0.45 -> 2 entry blend frames)
    # ending cleanly at home_val=20 (d_out=0.0 -> 0 exit blend frames; total = 62 frames before block alignment).
    frames: list[bytes] = []
    for i in range(60):
        val = int(round(80 - (60 * i / 59.0)))
        frames.append(np.full((FRAME_H, FRAME_W, 3), val, dtype=np.uint8).tobytes())
    target_last = np.frombuffer(frames[-1], dtype=np.uint8)
    assert int(target_last[0]) == 20

    total = w.enqueue_motion_clip(frames, "wink", pose_matched=True)
    assert total == 60
    assert total % BLOCK_FRAMES == 0

    last_chunk = w._motion_out[-1][1]
    last_frame_offset = 16 + (BLOCK_FRAMES - 1) * FRAME_BYTES
    emitted_tail = np.frombuffer(last_chunk.sal1[last_frame_offset : last_frame_offset + FRAME_BYTES], dtype=np.uint8)
    assert int(np.max(np.abs(emitted_tail.astype(np.int16) - target_last.astype(np.int16)))) == 0


def test_normalize_mood_preserves_distinct_registers_and_dicts() -> None:
    assert normalize_mood("excited") == "excited"
    assert normalize_mood("playful") == "playful"
    assert normalize_mood("soft") == "soft"
    assert normalize_mood("curious") == "curious"
    assert normalize_mood("thoughtful") == "thoughtful"
    assert normalize_mood("warm") == "warm"
    assert normalize_mood({"register": "excited"}) == "excited"
    assert normalize_mood({"voice_register": "playful"}) == "playful"
    assert normalize_mood({"tone": "delighted"}) == "excited"
    assert normalize_mood({"mood": "soft"}) == "soft"


def test_play_gesture_reports_queued_vs_speech_preempted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_MOTION_CLIPS_DIR", str(tmp_path / "clips"))
    write_mp4_rgb24(np.full((20, 64, 64, 3), 90, dtype=np.uint8), tmp_path / "clips" / "amanda" / "nod.mp4")

    b = RocmBackend()
    b._entity = "amanda"
    b._video_backend = "avatarforcing"
    w = _DummyWorker()
    b._af_worker = w

    r1 = b.play_gesture("nod")
    assert r1["status"] == "queued"
    assert r1["playing"] is True

    w._speech_out.append((0, object()))
    r2 = b.play_gesture("nod")
    assert r2["status"] == "preempted_by_speech"
    assert r2["playing"] is False


def test_flow_bridge_and_inset_entry_join_shapes_and_anchors() -> None:
    # Two subtly shifted textured frames so center luma delta falls in DIS flow range (2..22)
    base = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    for y in range(FRAME_H):
        base[y, :, 0] = (y * 255) // FRAME_H
        base[y, :, 1] = ((FRAME_H - y) * 255) // FRAME_H
    base[120:300, 160:350, 2] = 180
    shifted = np.roll(base, 8, axis=1)

    bridged = flow_bridge(base.tobytes(), shifted.tobytes(), n_frames=10)
    assert len(bridged) == 10
    assert all(len(f) == FRAME_BYTES for f in bridged)

    seq = [shifted.tobytes() for _ in range(10)]
    joined = inset_entry_join(seq, base.tobytes(), count=4)
    assert len(joined) == 10
    # Interior after count=4 stays untouched
    assert joined[4:] == seq[4:]


def test_maybe_reanchor_idle_only_when_threshold_reached() -> None:
    called = {"n": 0}
    runner = AvatarForcingRunner.__new__(AvatarForcingRunner)
    runner._prev_tail = object()
    runner._pos = 400
    runner.reanchor = lambda: called.__setitem__("n", called["n"] + 1)

    assert runner.maybe_reanchor_idle(threshold=600) is False
    assert called["n"] == 0

    runner._pos = 620
    assert runner.maybe_reanchor_idle(threshold=600) is True
    assert called["n"] == 1


def test_trim_speech_silence_shaves_leading_lag_without_clipping() -> None:
    sr = 24000
    lead = np.zeros(int(0.42 * sr), dtype=np.float32)
    t = np.arange(int(0.8 * sr), dtype=np.float32) / sr
    voice = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    tail = np.zeros(int(0.2 * sr), dtype=np.float32)
    full = np.concatenate([lead, voice, tail])

    trimmed = trim_speech_silence(full, sr=sr, pre_roll_ms=25.0, post_roll_ms=50.0)
    active = np.where(np.abs(trimmed) >= 0.01)[0]
    lead_after_ms = float(active[0]) * 1000.0 / sr
    assert lead_after_ms < 60.0
    assert trimmed.size < full.size
    assert float(np.max(np.abs(trimmed))) > 0.20


def test_qwen3_read_json_line_skips_warning_banners(tmp_path: Path, monkeypatch) -> None:
    import io
    from halolive.engine import qwen3_voice

    fake_proc = type(
        "_Proc",
        (),
        {
            "stdout": io.StringIO(
                "\n********\nWarning: flash-attn is not installed.\n********\n \n{\"ready\": true}\n"
            ),
            "poll": lambda self: None,
        },
    )()
    assert qwen3_voice._read_json_line(fake_proc) == {"ready": True}  # type: ignore[arg-type]

    model_dir = tmp_path / "qwen3"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_a.write_bytes(b"RIFF")
    wav_b.write_bytes(b"RIFF")

    spawned: list[list[str]] = []

    class _Spawned:
        def __init__(self, cmd: list[str]) -> None:
            spawned.append(cmd)
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("\nWarning banner\n{\"ready\": true}\n")
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(qwen3_voice, "default_qwen3_dir", lambda: model_dir)
    monkeypatch.setattr(qwen3_voice, "default_voice_ref_path", lambda: wav_a)
    monkeypatch.setattr(qwen3_voice.subprocess, "Popen", lambda cmd, **kw: _Spawned(cmd))
    qwen3_voice.shutdown()

    try:
        p1 = qwen3_voice._ensure_worker()
        p2 = qwen3_voice._ensure_worker()
        assert p1 is p2
        assert len(spawned) == 1

        monkeypatch.setattr(qwen3_voice, "default_voice_ref_path", lambda: wav_b)
        p3 = qwen3_voice._ensure_worker()
        assert p3 is not p1
        assert len(spawned) == 2
        assert str(wav_b) in spawned[1]
    finally:
        qwen3_voice.shutdown()


def test_inset_joins_retries_once_when_idle_tick_advances(monkeypatch) -> None:
    from halolive.engine.interface import MediaChunk, pack_sal1
    from halolive.video import clip_joins

    w = _DummyWorker(home_val=40, prev_val=40)
    w._idle_mode = "loop"
    w._inset_joins = True
    w._speech_out = collections.deque()
    w._speech_in = collections.deque()
    w._pending_ref_image = None
    w._tts_active = False

    frame_a = np.full((FRAME_H, FRAME_W, 3), 40, dtype=np.uint8).tobytes()
    frame_b = np.full((FRAME_H, FRAME_W, 3), 44, dtype=np.uint8).tobytes()
    silence44 = b"\x00" * (1764 * 2 * BLOCK_FRAMES)
    c0 = MediaChunk(
        sal1=pack_sal1([frame_a] * BLOCK_FRAMES, silence44, speech=False),
        speech=False,
        lip_sync=True,
        backend="rocm",
        amd_verified=False,
        note="idle",
        n_frames=BLOCK_FRAMES,
    )
    c1 = MediaChunk(
        sal1=pack_sal1([frame_b] * BLOCK_FRAMES, silence44, speech=False),
        speech=False,
        lip_sync=True,
        backend="rocm",
        amd_verified=False,
        note="idle",
        n_frames=BLOCK_FRAMES,
    )
    w._idle_loop = [c0, c1]
    w._idle_loop_idx = 0

    calls = {"n": 0}

    def fake_inset_joins(seq, prev, following, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            # Simulate an idle tick advancing during DIS flow while generation stays identical.
            w._idle_loop_idx = 1
        return list(seq)

    monkeypatch.setattr(clip_joins, "inset_joins", fake_inset_joins)

    seq = [frame_a] * 30
    queued = w.enqueue_motion_clip(seq, "smile", pose_matched=True)
    assert queued == 30
    assert calls["n"] == 2

    # Incrementing generation (e.g. speech/barge-in) must abort instead of queueing stale motion.
    calls["n"] = 0
    w._motion_out.clear()

    def preempt_inset_joins(seq, prev, following, **kw):
        calls["n"] += 1
        w._generation += 1
        return list(seq)

    monkeypatch.setattr(clip_joins, "inset_joins", preempt_inset_joins)
    assert w.enqueue_motion_clip(seq, "smile", pose_matched=True) == 0
    assert calls["n"] == 1


@pytest.mark.parametrize("clip_id", ["smile", "laugh"])
def test_inset_joins_preempts_idle_motion_only_when_explicit(monkeypatch, clip_id: str) -> None:
    from halolive.engine.interface import MediaChunk, pack_sal1
    from halolive.video import clip_joins

    w = _DummyWorker(home_val=40, prev_val=40)
    w._idle_mode = "loop"
    w._inset_joins = True
    w._speech_out = collections.deque()
    w._speech_in = collections.deque()
    w._pending_ref_image = None
    w._tts_active = False

    frame_a = np.full((FRAME_H, FRAME_W, 3), 40, dtype=np.uint8).tobytes()
    silence44 = b"\x00" * (1764 * 2 * BLOCK_FRAMES)
    c0 = MediaChunk(
        sal1=pack_sal1([frame_a] * BLOCK_FRAMES, silence44, speech=False),
        speech=False,
        lip_sync=True,
        backend="rocm",
        amd_verified=False,
        note="idle",
        n_frames=BLOCK_FRAMES,
    )
    w._idle_loop = [c0]
    w._idle_loop_idx = 0
    w._motion_out.append(("idle-warm", c0))

    monkeypatch.setattr(clip_joins, "inset_joins", lambda seq, prev, following, **kw: list(seq))
    seq = [frame_a] * 30

    # Background auto-idle must skip when _motion_out already holds a clip.
    assert w.enqueue_motion_clip(seq, clip_id, pose_matched=True, preempt_motion=False) == 0
    assert len(w._motion_out) == 1

    # Explicit user gesture/mood preempts the queued idle clip.
    assert w.enqueue_motion_clip(seq, clip_id, pose_matched=True, preempt_motion=True) == 30
    assert len(w._motion_out) == 3
    assert w._active_clip == clip_id

    # Speech priority still overrides preempt_motion=True.
    w._speech_out.append((w._generation, c0))
    assert w.enqueue_motion_clip(seq, clip_id, pose_matched=True, preempt_motion=True) == 0


def test_enqueue_speech_uses_pink_noise_tail_and_active_norm(monkeypatch) -> None:
    import types

    w = _DummyWorker(home_val=40, prev_val=40)
    w._active_clip = None
    w._last_note = ""
    # 1 block = 35280 bytes @ 44.1k, 6400 samples @ 16k; supply 1000 samples so tail is padded with pink noise
    pcm44 = b"\x01\x00" * 17640
    pcm16 = np.full(1000, 0.2, dtype=np.float32)
    frames = w.enqueue_speech(pcm44, pcm16)
    assert frames == 10
    _gen, _p44, padded16 = w._speech_in[-1]
    assert padded16.size == 6400
    tail = padded16[1000:]
    # Tail must be non-zero shaped pink noise (around -50 dBFS), not digital zeros
    rms_tail = float(np.sqrt(np.mean(np.square(tail))))
    assert 0.001 < rms_tail < 0.01

    # Verify AvatarForcingRunner.encode_audio_16k normalizes on active non-silent audio rather than dilated silence
    import torch

    captured: list[torch.Tensor] = []
    runner = AvatarForcingRunner.__new__(AvatarForcingRunner)
    runner.device = "cpu"
    runner.fps = 25
    runner.sample_rate = 16000
    runner.model = types.SimpleNamespace(
        audio_encoder=types.SimpleNamespace(
            inference=lambda t, seq_len=1: (captured.append(t), torch.zeros((1, seq_len, 512)))[1]
        )
    )
    speech = np.sin(np.linspace(0, 40 * np.pi, 3200, dtype=np.float32)) * 0.4
    long_padded = np.concatenate([speech, np.zeros(12800, dtype=np.float32)])
    runner.encode_audio_16k(long_padded)
    active_std = float(torch.std(captured[0][0, :3200]).item())
    # Standard deviation of active speech stays near ~1.0 rather than blowing up to >> 2.0
    assert 0.7 < active_std < 1.35


def test_imported_short_laughs_keep_the_existing_queue_path(monkeypatch) -> None:
    from halolive.video import clip_joins

    def unexpected_join(*args, **kwargs):
        raise AssertionError("Unmatched or unaligned laughs cannot use inset joins")

    monkeypatch.setattr(clip_joins, "inset_joins", unexpected_join)
    frame = bytes([40]) * FRAME_BYTES
    for count, matched, expected in [(49, False, 60), (10, True, 10), (39, True, 30)]:
        worker = _DummyWorker(home_val=40, prev_val=40)
        worker._inset_joins = True
        assert worker.enqueue_motion_clip([frame] * count, "laugh", pose_matched=matched) == expected
